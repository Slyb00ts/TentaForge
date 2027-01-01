// =============================================================================
// File: rounds.rs
// Description: Rounds of a Nano tensor group behind one another: the next one is queued before the host has read the picks of the last.
// Example: group.submit(&rows, &draws, 0)?; group.submit(&next, &draws, 1)?; let picks = group.collect(0)?;
// =============================================================================

//! The group has the embeddings in host memory, so a pass whose tokens are the picks of the pass before cannot begin by itself.
//! It is queued all the same, and every card waits in front of it for a word of the host. A thread of the group's own waits for
//! the picks, writes the rows of their embeddings and then that word. So between two passes lies this turn alone, and not what
//! the server does with the answers.

use super::draws::{drawn_at, drawn_rows};
use super::load::Embeddings;
use super::places::{HEADER, VOCABULARY, WIDTH, Work};
use super::{Best, GroupRow, Kind, NanoGroup, Rank, Sides, error};
use crate::driver::{Card, Event, PinnedBuffer};
use crate::emitter::kernels::nano_chain::ANSWER;
use crate::emitter::kernels::sampled_pick::{PARAMS_BYTES, SAMPLED_RECORD_BYTES};
use crate::engine::EngineError;
use crate::nano_arena::{ROUND_ROWS, SpanRow, SpanToken};
use crate::nano_group::serve::record;
use crate::sampled_picker::record_words;
use std::ops::Range;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;
use tenta_device::plugin::repr::SamplingParamsRepr;

/// Rounds that may be on the cards.
const ROUNDS: usize = 2;
/// Bytes of a row's embedding, and where the word lies that lets the cards go on.
const EMBEDDING: usize = 4 * WIDTH;
const WORD: usize = ROUND_ROWS * EMBEDDING;

fn held<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
    lock.lock().unwrap_or_else(PoisonError::into_inner)
}

/// What the cards leave of a round in host memory, and when it lies there.
struct Landed {
    /// By card: the word of a lost pass and the answers, a stretch a pass.
    back: Vec<PinnedBuffer>,
    ends: Vec<Event>,
    /// The parts of the scores on the cards that draw, by the card that they come from.
    copied: Vec<Event>,
    /// By card: the records of the rows that it drew, and when they lie there.
    records: Vec<PinnedBuffer>,
    drawn: Vec<Event>,
}

/// A round that is queued: what it leaves and what ran.
type Queued = (Arc<Landed>, Arc<Ran>);

/// The rows of a round, and which of them are drawn.
struct Ran {
    /// The rows of each pass.
    passes: Vec<Range<usize>>,
    drawn: Vec<bool>,
    /// Bytes of a pass's stretch, and how far its answers lie behind the word.
    stretch: usize,
    answers: usize,
}

impl Landed {
    fn events(&self, ran: &Ran) -> impl Iterator<Item = &Event> {
        let drawn = ran.drawn.contains(&true).then_some(&self.drawn);
        self.ends.iter().chain(drawn.into_iter().flatten())
    }

    /// Wait for the picks of a round, as the words of `GreedyPickRepr` or, for a drawn row, `SampledPickRepr`.
    fn picks(&self, ran: &Ran) -> Result<Vec<[u32; 4]>, EngineError> {
        for event in self.events(ran) {
            event.synchronize()?;
        }
        let word = |back: &PinnedBuffer, at: usize| {
            let bytes = back.as_slice().get(at..at + 4);
            let bytes = bytes.and_then(|bytes| bytes.try_into().ok());
            bytes.map_or(u32::MAX, u32::from_le_bytes)
        };
        let passes = 0..ran.passes.len();
        let mut lost = passes.flat_map(|pass| self.back.iter().map(move |back| (pass, back)));
        if lost.any(|(pass, back)| word(back, pass * ran.stretch) != 0) {
            return Err("a card of a Nano group waited too long for another".into());
        }
        let records = self.records.iter().map(PinnedBuffer::as_slice);
        let records: Vec<_> = records.map(record_words).collect();
        let rows = ran.passes.iter().enumerate();
        let rows = rows.flat_map(|(pass, rows)| rows.clone().map(move |row| (pass, rows, row)));
        let rows = rows.map(|(pass, rows, row)| {
            let own = row - rows.start;
            let at = pass * ran.stretch + ran.answers + ANSWER * own;
            let ranks = self.back.iter();
            let ranks = ranks.map(|back| [0, 4, 8, 12].map(|field| word(back, at + field)));
            let best = Best::of(&ranks.collect::<Vec<_>>());
            if !ran.drawn[row] {
                return record(&best);
            }
            let [card, own] = drawn_at(own, records.len());
            records[card][pass * drawn_rows(records.len()) + own]
        });
        Ok(rows.collect())
    }
}

struct Slot {
    /// By card: the headers of the passes.
    headers: Vec<PinnedBuffer>,
    /// The embeddings of the rows and the word behind them, whose address the cards have.
    embedded: Arc<Mutex<PinnedBuffer>>,
    word: u64,
    /// By card: how the rows are drawn that it draws for.
    params: Vec<PinnedBuffer>,
    landed: Arc<Landed>,
    ran: Option<Arc<Ran>>,
}

/// What the thread does in front of a round.
struct Turn {
    from: Arc<Landed>,
    ran: Arc<Ran>,
    tokens: Vec<SpanToken>,
    to: Arc<Mutex<PinnedBuffer>>,
    word: u32,
}

/// Write the embeddings of `tokens` for a round, where `picks` are those of the round before. A row without a token has no
/// number, so that no later row of its seat has a word.
fn embed(
    embeddings: &Embeddings,
    tokens: &[SpanToken],
    picks: &[[u32; 4]],
    to: &mut PinnedBuffer,
) -> Result<(), EngineError> {
    // the cards wait for these rows, so they are written where they are read
    let rooms = to.as_mut_slice()[..WORD].as_chunks_mut::<EMBEDDING>().0;
    for (token, to) in tokens.iter().zip(rooms) {
        let token = match token {
            SpanToken::Id(token) => Some(*token),
            SpanToken::Picked(row) => picks.get(*row as usize).map(|pick| pick[0]),
        };
        let token = token.filter(|&token| (token as usize) < VOCABULARY);
        match token {
            Some(token) => embeddings.rows(&[token], to)?,
            None => to.as_chunks_mut().0.fill(f32::NAN.to_le_bytes()),
        }
    }
    Ok(())
}

/// The thread that hands the picks of a round to the next.
struct Turns {
    asks: Option<Sender<Turn>>,
    asked: u32,
    /// The word of the last turn that is over.
    over: Arc<(Mutex<u32>, Condvar)>,
    thread: Option<JoinHandle<()>>,
}

impl Turns {
    fn new(embeddings: Arc<Embeddings>) -> Result<Self, EngineError> {
        let (asks, turns): (_, Receiver<Turn>) = channel();
        let over = Arc::new((Mutex::new(0), Condvar::new()));
        let told = Arc::clone(&over);
        let run = move || {
            for turn in turns {
                // a round that failed says so to who collects it. The cards go on in any case
                let picks = turn.from.picks(&turn.ran).unwrap_or_default();
                let mut to = held(&turn.to);
                let _ = embed(&embeddings, &turn.tokens, &picks, &mut to);
                let _ = to.store_word_release(WORD, turn.word);
                drop(to);
                *held(&told.0) = turn.word;
                told.1.notify_all();
            }
        };
        let thread = std::thread::Builder::new().name("nano-turns".into());
        Ok(Self {
            asks: Some(asks),
            asked: 0,
            over,
            thread: Some(thread.spawn(run).map_err(error)?),
        })
    }

    /// Wait until no turn reads what the last rounds left.
    fn settle(&self) {
        let over = held(&self.over.0);
        let waits = |over: &mut u32| *over != self.asked;
        drop(self.over.1.wait_while(over, waits));
    }
}

impl Drop for Turns {
    fn drop(&mut self) {
        self.asks = None;
        if let Some(thread) = self.thread.take() {
            // a thread that panicked has nothing to say here
            let _ = thread.join();
        }
    }
}

/// The rounds of a group.
pub(super) struct Rounds {
    slots: [Slot; ROUNDS],
    /// The slot of the round that was queued last.
    last: Option<usize>,
    turns: Turns,
}

impl Rounds {
    /// What the rounds register of host memory: for each of so many cards, and once for the group, where the embeddings are.
    pub fn price(places: &Work, ranks: usize) -> [Vec<u64>; 2] {
        let passes = places.most_passes(ROUND_ROWS);
        let drawn = passes * drawn_rows(ranks);
        let slot = [
            passes * HEADER,
            passes * NanoGroup::stretch_of(places),
            drawn * PARAMS_BYTES,
            drawn * SAMPLED_RECORD_BYTES,
        ];
        [&slot[..], &[WORD + 4]].map(|slot| {
            let slots = slot.repeat(ROUNDS).into_iter();
            slots.map(|bytes| bytes as u64).collect()
        })
    }

    /// None where a card does not wait for a word of the host.
    pub fn new(
        cards: &[Arc<Card>],
        embeddings: &Arc<Embeddings>,
        places: &Work,
    ) -> Result<Option<Self>, EngineError> {
        if cards.iter().any(|card| card.stream_wait_gate().is_err()) {
            return Ok(None);
        }
        let first = cards.first().ok_or("no Nano group")?;
        let pinned = |bytes: usize| {
            let made = cards.iter().map(|card| Ok(card.alloc_pinned(bytes)?));
            made.collect::<Result<Vec<_>, EngineError>>()
        };
        let events = || {
            let made = cards.iter().map(|card| Ok(card.create_event()?));
            made.collect::<Result<Vec<_>, EngineError>>()
        };
        let passes = places.most_passes(ROUND_ROWS);
        let stretch = NanoGroup::stretch_of(places);
        let drawn = passes * drawn_rows(cards.len());
        let slot = || {
            let (embedded, address) = first.alloc_pinned_mapped(WORD + 4)?;
            Ok::<_, EngineError>(Slot {
                headers: pinned(passes * HEADER)?,
                embedded: Arc::new(Mutex::new(embedded)),
                word: address + WORD as u64,
                params: pinned(drawn * PARAMS_BYTES)?,
                landed: Arc::new(Landed {
                    back: pinned(passes * stretch)?,
                    ends: events()?,
                    copied: events()?,
                    records: pinned(drawn * SAMPLED_RECORD_BYTES)?,
                    drawn: events()?,
                }),
                ran: None,
            })
        };
        Ok(Some(Self {
            slots: [slot()?, slot()?],
            last: None,
            turns: Turns::new(Arc::clone(embeddings))?,
        }))
    }
}

impl NanoGroup {
    /// Whether a round may be queued behind one whose picks the host has not read.
    pub(crate) const fn chains(&self) -> bool {
        self.rounds.is_some()
    }

    /// Queue a round, a row a seat, whose seats keep them. It returns before a card is done. `draws` names the rows whose picks
    /// are drawn, each under its own parameters. The other picks are greedy.
    ///
    /// # Errors
    /// Rows that their seats do not take next or a draw of no row, before any work. A later failure ends the group, whose cards
    /// have nothing on their way then.
    pub(crate) fn submit(
        &mut self,
        rows: &[SpanRow],
        draws: &[(u32, SamplingParamsRepr)],
        round: usize,
    ) -> Result<(), EngineError> {
        let mut rounds = self.rounds.take().ok_or("no rounds of a Nano group")?;
        let queued = self.queue_round(&mut rounds, rows, draws, round);
        self.rounds = Some(rounds);
        queued
    }

    fn queue_round(
        &mut self,
        rounds: &mut Rounds,
        rows: &[SpanRow],
        draws: &[(u32, SamplingParamsRepr)],
        round: usize,
    ) -> Result<(), EngineError> {
        self.stands()?;
        if rows.is_empty() || rows.len() > ROUND_ROWS || round >= ROUNDS {
            return Err("no such Nano round".into());
        }
        self.count_anew()?;
        let before = rounds.last.and_then(|last| {
            let slot = &rounds.slots[last];
            let ran = Arc::clone(slot.ran.as_ref()?);
            Some((last, (Arc::clone(&slot.landed), ran)))
        });
        let picked = rows.iter().filter_map(|row| match row.token {
            SpanToken::Picked(row) => Some(row as usize),
            SpanToken::Id(_) => None,
        });
        let picked = picked.max();
        let turn = match (picked, &before) {
            (None, _) => None,
            (Some(row), Some((last, (landed, ran)))) if *last != round && row < ran.drawn.len() => {
                Some((Arc::clone(landed), Arc::clone(ran)))
            }
            _ => return Err("a pick of no row of the Nano round before".into()),
        };
        let mut drawn = vec![false; rows.len()];
        for (row, _) in draws {
            *drawn.get_mut(*row as usize).ok_or("a draw of no row")? = true;
        }
        let own = self.round_rows(rows, |_| Ok(0))?;
        let queued = self.queue_rows(rounds, (rows, &own), draws, drawn, (round, before, turn));
        self.or_lost(queued)?;
        rounds.last = Some(round);
        // the room for the sums has another round's
        self.kept.clear();
        for row in own {
            self.seats_mut()
                .stands(row.seat, row.position + 1, row.to)?;
        }
        Ok(())
    }

    /// Queue the passes of a round that is admitted, behind the round `before`. Where `turn` names that one's picks, the cards wait for
    /// the host's word, and it comes whatever fails here.
    fn queue_rows(
        &mut self,
        rounds: &mut Rounds,
        (rows, own): (&[SpanRow], &[GroupRow]),
        draws: &[(u32, SamplingParamsRepr)],
        drawn: Vec<bool>,
        (round, before, turn): (usize, Option<(usize, Queued)>, Option<Queued>),
    ) -> Result<(), EngineError> {
        // no turn reads this slot's round any more, whose events are recorded again from here on
        rounds.turns.settle();
        let places = self.places;
        let stretch = self.stretch();
        let slot = &mut rounds.slots[round];
        if let Some(ran) = slot.ran.take() {
            for event in slot.landed.events(&ran) {
                event.synchronize()?;
            }
        }
        let passes = places.passes(own.iter().map(|row| row.position + 1));
        self.turn_names()?;
        let tokens = rows.iter().map(|row| row.token).collect::<Vec<_>>();
        let word = if turn.is_some() {
            rounds.turns.asked = rounds.turns.asked.wrapping_add(1);
            Some(rounds.turns.asked)
        } else {
            embed(&self.embeddings, &tokens, &[], &mut held(&slot.embedded))?;
            None
        };
        // the cards' room for scores may still be read by the round before
        let mut held_scores = before
            .as_ref()
            .filter(|(_, (_, ran))| ran.drawn.contains(&true))
            .map(|(_, (landed, _))| Arc::clone(landed));
        let mut queue = || {
            if let Some(word) = word {
                for rank in &self.ranks {
                    rank.stream.wait_word_at_least(slot.word, word)?;
                }
            }
            for (pass, rows) in passes.iter().enumerate() {
                let (first, own) = (rows.start, &own[rows.clone()]);
                let headers = self.headers(own)?;
                for (to, header) in slot.headers.iter_mut().zip(&headers) {
                    to.copy_in(pass * HEADER, header)?;
                }
                {
                    let embedded = held(&slot.embedded);
                    let sides = slot.headers.iter().zip(&slot.landed.back);
                    let sides = sides.map(|(header, back)| Sides {
                        header: (header, pass * HEADER),
                        embedded: (&embedded, first * EMBEDDING),
                        back: (back, pass * stretch),
                    });
                    let sides: Vec<_> = sides.collect();
                    let chooses = Self::chooses(own);
                    let exchanges = self.queue(Kind::Model, own.len(), &sides, chooses)?;
                    self.stamp = self.stamp.wrapping_add(exchanges as u32);
                }
                let asked = draws.iter().filter_map(|&(row, params)| {
                    let row = (row as usize).checked_sub(first)?;
                    (row < own.len()).then_some((row as u32, params))
                });
                let asked: Vec<_> = asked.collect();
                if !asked.is_empty() {
                    if let Some(landed) = &held_scores {
                        self.wait_for_others(&landed.drawn)?;
                    }
                    self.draw(slot, (pass, own.len()), &asked)?;
                    held_scores = Some(Arc::clone(&slot.landed));
                }
            }
            for (rank, end) in self.ranks.iter().zip(&slot.landed.ends) {
                end.record(Some(&rank.stream))?;
            }
            Ok::<_, EngineError>(())
        };
        let queued = queue();
        let ran = Arc::new(Ran {
            passes,
            drawn,
            stretch,
            answers: places.best - places.lost,
        });
        if let (Some(word), Some((from, ran))) = (word, turn) {
            let turn = Turn {
                from,
                ran,
                tokens,
                to: Arc::clone(&slot.embedded),
                word,
            };
            let asks = rounds.turns.asks.as_ref();
            if !asks.is_some_and(|asks| asks.send(turn).is_ok()) {
                // nobody else opens what the cards wait for
                held(&slot.embedded).store_word_release(WORD, word)?;
                return Err("the thread of turns is gone".into());
            }
        }
        queued?;
        slot.ran = Some(ran);
        Ok(())
    }

    /// Every card waits for the events of the others before what is queued next. Its own stream has its own in order.
    fn wait_for_others(&self, events: &[Event]) -> Result<(), EngineError> {
        for (n, rank) in self.ranks.iter().enumerate() {
            for (_, event) in events.iter().enumerate().filter(|&(from, _)| from != n) {
                rank.stream.wait_peer_event(event)?;
            }
        }
        Ok(())
    }

    /// Queue the draws of a pass's rows behind it: the parts of a row's scores go to the card that draws for it.
    fn draw(
        &self,
        slot: &mut Slot,
        (pass, rows): (usize, usize),
        asked: &[(u32, SamplingParamsRepr)],
    ) -> Result<(), EngineError> {
        let ranks = self.ranks.len();
        let part = 4 * VOCABULARY / ranks;
        let sums = asked.iter().map(|&(row, _)| row as usize);
        let sums: Vec<_> = sums
            .map(|row| (row, self.places.logits + row * part))
            .collect();
        self.gather(&sums)?;
        for (rank, copied) in self.ranks.iter().zip(&slot.landed.copied) {
            copied.record(Some(&rank.stream))?;
        }
        self.wait_for_others(&slot.landed.copied)?;
        let first = pass * drawn_rows(ranks);
        for (n, (rank, draws)) in self.ranks.iter().zip(&self.draws).enumerate() {
            let own = asked.iter().filter_map(|&(row, params)| {
                let [card, at] = drawn_at(row as usize, ranks);
                (card == n).then_some((at as u32, params))
            });
            let own: Vec<_> = own.collect();
            // the rows of the pass that lie on this card, drawn or not
            let rows = (rows + ranks - 1 - n) / ranks;
            if let Some(draw) = draws.picker.draw_of_round(&own, rows)? {
                let stream = &rank.stream;
                // every card's answers have every row's factor
                let factors = self.places.best + Rank::FACTOR + n * ANSWER;
                let factors = rank.work.address() + factors as u64;
                draws.scale(rank, rows, (factors, ranks * ANSWER))?;
                let at = first * PARAMS_BYTES;
                slot.params[n].copy_in(at, draw.params())?;
                let params = draws.picker.params_of(&draw)?;
                params.write_async(&slot.params[n], at, stream)?;
                let picker = &draws.picker;
                picker.queue_over(stream, draws.scores(), &draw, &draws.picked)?;
                let records = draws.picked.view(0, rows * SAMPLED_RECORD_BYTES)?;
                let at = first * SAMPLED_RECORD_BYTES;
                records.read_async(&slot.landed.records[n], at, stream)?;
            }
            slot.landed.drawn[n].record(Some(&rank.stream))?;
        }
        Ok(())
    }

    /// Whether every card is done with every round.
    pub(crate) fn all_done(&self) -> Result<bool, EngineError> {
        let slots = self.rounds.iter().flat_map(|rounds| &rounds.slots);
        for slot in slots {
            let Some(ran) = &slot.ran else { continue };
            for event in slot.landed.events(ran) {
                if !event.is_done()? {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    /// Wait for a round and answer its picks, as the words of `GreedyPickRepr`, those of a drawn row as the words of
    /// `SampledPickRepr`. A row whose seat met a value that is not finite answers no token.
    ///
    /// # Errors
    /// No such round, or a lost card.
    pub(crate) fn collect(&self, round: usize) -> Result<Vec<[u32; 4]>, EngineError> {
        let rounds = self.rounds.as_ref().ok_or("no rounds of a Nano group")?;
        let slot = rounds.slots.get(round).ok_or("no such Nano round")?;
        let ran = slot.ran.as_ref().ok_or("no such Nano round")?;
        self.stands()?;
        self.or_lost(slot.landed.picks(ran))
    }
}

/// The rows that a seat takes next, as those of a pass. `token` answers the token of a row that names a pick.
impl NanoGroup {
    pub(super) fn round_rows(
        &mut self,
        rows: &[SpanRow],
        token: impl Fn(u32) -> Result<u32, EngineError>,
    ) -> Result<Vec<GroupRow>, EngineError> {
        let mut own = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            self.admit(row.seat, row.position, 1)?;
            if rows[..index].iter().any(|other| other.seat == row.seat) {
                return Err("a Nano seat twice in a round".into());
            }
            let slot = self.seats()?.slot(row.seat)?;
            let left = self.left(row.seat, 1);
            own.push(GroupRow {
                seat: row.seat,
                token: match row.token {
                    SpanToken::Id(token) => token,
                    SpanToken::Picked(row) => token(row)?,
                },
                position: row.position,
                from: slot,
                to: slot,
                leaves: left.first().map_or(0, |(_, place)| place.at()),
            });
        }
        Ok(own)
    }
}
