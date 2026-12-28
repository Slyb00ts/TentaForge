// =============================================================================
// File: serve.rs
// Description: The words of a Nano tensor group: rounds of decode rows, rows that may be taken back, prompts and the scores of kept rows.
// Example: let picks = group.verify(&[SpanRun { seat, position, tokens: &[last, first, second] }])?; group.keep(&[(seat, 2)])?;
// =============================================================================

use super::places::{HEADS, KEPT_ROWS, VOCABULARY, record_bytes};
use super::seats::Seats;
use super::wide::{Wide, WideRun};
use super::{Best, GroupRow, NanoGroup, Rank};
use crate::driver::{Card, DeviceBuffer};
use crate::emitter::kernels::nano_chain::MOST_ROWS;
use crate::emitter::kernels::nemochonk::block::MOST_RUNS;
use crate::engine::EngineError;
use crate::engine::pages::PageTake;
use crate::nano_arena::{Readout, RowToken, SeatRows, SpanRow, SpanRun};
use crate::nano_seats::SeatMemory;
use std::ops::Range;
use std::sync::{Arc, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

/// A row whose sums the host may ask for: where they lie in a card's work, and what makes scores of them.
#[derive(Clone, Copy)]
pub(super) struct KeptRow {
    pub at: usize,
    pub factor: f32,
}

/// A chunk of a prompt call.
struct Chunk {
    seat: usize,
    tokens: Vec<RowToken>,
    /// How many rows have run, and the slot of the state behind them.
    ran: usize,
    slot: Option<usize>,
    /// The rows whose readouts stay, each with its place.
    left: Vec<(usize, Readout)>,
    /// How many rows lie before the state that stays behind the prompt, at least one, and the slot that takes it.
    keeps: Option<(usize, usize)>,
}

/// A prompt call that has not ended.
pub(super) struct Call {
    chunks: Vec<Chunk>,
    scored: Vec<usize>,
    /// The answers behind the scored chunks.
    best: Vec<Option<(Best, KeptRow)>>,
    /// The chunks and their rows of the wide pass that stopped between two layers, or none.
    stands: Vec<(usize, Range<usize>)>,
}

impl Call {
    fn is(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        self.scored == scored
            && self.chunks.len() == chunks.len()
            && self
                .chunks
                .iter()
                .zip(chunks)
                .all(|(own, other)| own.seat == other.seat && own.tokens == other.tokens)
    }
}

pub(super) fn record(best: &Best) -> [u32; 4] {
    if best.word == u32::MAX {
        return [u32::MAX, 0, f32::NEG_INFINITY.to_bits(), 0];
    }
    [best.word, VOCABULARY as u32, best.score.to_bits(), 0]
}

/// Where row `index` of a run leaves its readout, zero for nowhere. The places are those of the last rows.
fn place_of(left: &[(usize, Readout)], index: usize) -> u64 {
    let first = left.first().map_or(usize::MAX, |(row, _)| *row);
    let own = index.checked_sub(first).and_then(|at| left.get(at));
    own.map_or(0, |(_, place)| place.at())
}

/// The passes of runs of so many rows: each run whole in one pass, in their order.
fn passes_of(runs: &[usize]) -> Vec<Range<usize>> {
    let mut passes: Vec<Range<usize>> = Vec::new();
    let mut held = MOST_ROWS;
    for (index, &rows) in runs.iter().enumerate() {
        match passes.last_mut() {
            Some(last) if held + rows <= MOST_ROWS => {
                last.end += 1;
                held += rows;
            }
            _ => {
                passes.push(index..index + 1);
                held = rows;
            }
        }
    }
    passes
}

/// Where row `index` of a first pass stands in a window of so many positions: in one that a seat has, for the pass writes there.
const fn first_position(index: usize, window: usize) -> usize {
    if index < window { index } else { window - 1 }
}

/// The most rows whose sums lie past the passes of a call, where a prompt call with so many scored chunks may go on behind them.
const fn room_beside(asks: usize) -> usize {
    KEPT_ROWS - asks
}

/// Where the sums of a scored chunk of a prompt call lie among the kept rows: the last places, from the end on. The rounds that run
/// while the call stands keep theirs from the beginning.
const fn place_of_ask(ask: usize) -> usize {
    KEPT_ROWS - 1 - ask
}

impl NanoGroup {
    pub(super) fn seats(&self) -> Result<MutexGuard<'_, Seats>, EngineError> {
        Ok(self.seats.lock().unwrap_or_else(PoisonError::into_inner))
    }

    pub(super) fn seats_mut(&mut self) -> &mut Seats {
        self.seats.get_mut().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn card(&self, rank: usize) -> Option<&Arc<Card>> {
        self.ranks.get(rank).map(|rank| rank.work.card())
    }

    /// The bytes of a seat's state over all cards.
    pub(crate) fn page_bytes(&self) -> usize {
        record_bytes(HEADS)
    }

    /// The first card's cache.
    pub(crate) fn cache(&self) -> Option<&DeviceBuffer> {
        self.ranks.first().map(|rank| &rank.cache)
    }

    /// The blocks of the cache.
    pub(crate) fn pool(&self) -> Result<usize, EngineError> {
        Ok(self.seats()?.pool())
    }

    /// The host's account of the records.
    pub(crate) fn memory(&self) -> MutexGuard<'_, SeatMemory> {
        self.memory.lock().unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn memory_mut(&mut self) -> &mut SeatMemory {
        self.memory
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
    }

    pub(crate) fn position(&self, seat: usize) -> usize {
        self.seats().map_or(0, |seats| seats.position(seat))
    }

    /// Zero the slot on every card.
    fn clear(&self, slot: usize) -> Result<(), EngineError> {
        let bytes = record_bytes(HEADS / self.ranks.len());
        for rank in &self.ranks {
            let own = rank.records.view(slot * bytes, bytes)?;
            own.fill_async(0, &rank.stream)?;
        }
        Ok(())
    }

    /// The seat's record, zeroed where it is taken now.
    pub(crate) fn take(&self, seat: usize) -> Result<PageTake, EngineError> {
        let mut seats = self.seats()?;
        let taken = self.memory().take(seat)?.0;
        if matches!(taken, PageTake::Taken(_)) && !seats.holds(seat) {
            let slot = seats.hold(seat)?;
            self.clear(slot)?;
        }
        Ok(taken)
    }

    pub(crate) fn give_back(&mut self, seat: usize) -> Result<(), EngineError> {
        self.leave_prompt(seat)?;
        self.seats_mut().leave(seat)?;
        self.memory_mut().give_back(seat);
        Ok(())
    }

    /// Start the seat again at position zero.
    pub(crate) fn reset(&mut self, seat: usize) -> Result<(), EngineError> {
        self.leave_prompt(seat)?;
        self.seats_mut().begin(seat)?;
        let slot = self.seats()?.slot(seat)?;
        self.clear(slot)
    }

    /// Name the seat's cache blocks in the order of its positions. Only those that changed go to the cards, behind the passes that
    /// were queued before, and the host waits for none of them.
    ///
    /// # Errors
    /// Blocks that no seat has, before any work. A later failure ends the group: a card may have the names of before.
    pub(crate) fn place_seat(&mut self, seat: usize, blocks: &[u32]) -> Result<(), EngineError> {
        self.stands()?;
        let same = self.seats_mut().place(seat, blocks)?;
        let window = self.seats()?.window_blocks();
        let words: Vec<u8> = blocks[same..]
            .iter()
            .flat_map(|block| block.to_le_bytes())
            .collect();
        if words.is_empty() {
            return Ok(());
        }
        let queued = self.queue_names(seat, seat * window + same, &words, blocks);
        self.or_lost(queued)
    }

    /// Queue the names that changed to every card, the first of them to entry `first`.
    fn queue_names(
        &mut self,
        seat: usize,
        first: usize,
        words: &[u8],
        blocks: &[u32],
    ) -> Result<(), EngineError> {
        for rank in &mut self.ranks {
            #[cfg(test)]
            rank.refuses()?;
            let own = rank.blocks.view(4 * first, words.len())?;
            rank.names.put(&own, words, &rank.stream)?;
        }
        if let Some(wide) = &mut self.wide {
            wide.place_seat(seat, blocks)?;
        }
        Ok(())
    }

    /// The most rows of a prompt that run as one pass, or none where every row takes a decode row's jobs.
    pub(crate) fn run_rows(&self) -> usize {
        self.wide.as_ref().map_or(0, Wide::most)
    }

    /// Whether consecutive rows from a position on have room.
    pub(crate) fn takes(&self, first: usize, rows: usize) -> bool {
        let window = self.seats().map_or(0, |seats| seats.window());
        first + rows <= window
    }

    /// Let the driver build what it wants for a pass of every table before a seat is taken.
    pub(crate) fn first_passes(&mut self) -> Result<(), EngineError> {
        let slot = self.seats_mut().free()?;
        let window = self.seats()?.window();
        for rows in super::PASSES {
            let row = |index| GroupRow {
                seat: 0,
                token: 0,
                position: first_position(index, window),
                from: slot,
                to: slot,
                leaves: 0,
            };
            self.pass(&(0..rows).map(row).collect::<Vec<_>>())?;
        }
        self.seats_mut().give(slot);
        Ok(())
    }

    /// Wait for everything that a card was told.
    pub(crate) fn idle(&self) -> Result<(), EngineError> {
        for rank in &self.ranks {
            rank.stream.synchronize()?;
        }
        Ok(())
    }

    /// Keep the sums of a row of the last pass past the next one, as the kept row `index`.
    fn keep_sums(&self, row: usize, index: usize) -> Result<usize, EngineError> {
        let line = 4 * VOCABULARY / self.ranks.len();
        let to = self.places.kept + index * line;
        for rank in &self.ranks {
            let from = rank.work.view(self.places.logits + row * line, line)?;
            from.copy_to_async(&rank.work.view(to, line)?, &rank.stream)?;
        }
        Ok(to)
    }

    /// Run passes of these rows, and answer the best word of every one. The sums of all of them stay.
    ///
    /// # Errors
    /// More rows than the group keeps beside a prompt call that stands, before any work. A later failure ends the group.
    fn rows(&mut self, passes: &[Vec<GroupRow>]) -> Result<Vec<Best>, EngineError> {
        let before = passes.iter().rev().skip(1).map(Vec::len).sum::<usize>();
        let asks = self.call.as_ref().map_or(0, |call| call.scored.len());
        if before > room_beside(asks) {
            return Err("more kept rows than a Nano group holds".into());
        }
        let ran = self.run_passes(passes);
        self.or_lost(ran)
    }

    fn run_passes(&mut self, passes: &[Vec<GroupRow>]) -> Result<Vec<Best>, EngineError> {
        self.kept.clear();
        let line = 4 * VOCABULARY / self.ranks.len();
        let mut all = Vec::new();
        for (index, rows) in passes.iter().enumerate() {
            let best = self.pass(rows)?;
            let places = if index + 1 < passes.len() {
                let kept = (0..rows.len()).map(|row| self.keep_sums(row, all.len() + row));
                kept.collect::<Result<Vec<_>, _>>()?
            } else {
                (0..rows.len())
                    .map(|row| self.places.logits + row * line)
                    .collect()
            };
            let kept = places.into_iter().zip(&best);
            self.kept.extend(kept.map(|(at, best)| KeptRow {
                at,
                factor: best.factor,
            }));
            all.extend(best);
        }
        Ok(all)
    }

    /// A round of decode rows, a row a seat, whose seats keep them.
    pub(crate) fn step(&mut self, rows: &[SpanRow]) -> Result<Vec<[u32; 4]>, EngineError> {
        self.count_anew()?;
        let unread = |_| Err("a Nano group reads no pick that the host has not seen".into());
        let own = self.round_rows(rows, unread)?;
        let passes: Vec<_> = own.chunks(MOST_ROWS).map(<[_]>::to_vec).collect();
        let best = self.rows(&passes)?;
        for row in own {
            self.seats_mut()
                .stands(row.seat, row.position + 1, row.to)?;
        }
        Ok(best.iter().map(record).collect())
    }

    /// Whether the seat takes these rows next, before any work.
    pub(super) fn admit(
        &self,
        seat: usize,
        position: usize,
        rows: usize,
    ) -> Result<(), EngineError> {
        self.stands()?;
        let seats = self.seats()?;
        if self.reads(seat) || position != seats.position(seat) || !seats.takes(seat, rows) {
            return Err(EngineError(format!(
                "{rows} rows from position {position} on, which Nano seat {seat} does not take"
            )));
        }
        Ok(())
    }

    /// The next rows of some seats, which may be taken back: each has the bits of a decode row.
    pub(crate) fn verify(&mut self, runs: &[SpanRun<'_>]) -> Result<Vec<[u32; 4]>, EngineError> {
        self.count_anew()?;
        for (index, run) in runs.iter().enumerate() {
            self.admit(run.seat, run.position, run.tokens.len())?;
            let twice = runs[..index].iter().any(|other| other.seat == run.seat);
            if twice || !(1..=MOST_ROWS).contains(&run.tokens.len()) {
                return Err("a Nano verify that no pass takes".into());
            }
        }
        let mut own = Vec::with_capacity(runs.len());
        for run in runs {
            let left = self.left(run.seat, run.tokens.len());
            let seats = self.seats_mut();
            seats.forget(run.seat)?;
            let from = seats.slot(run.seat)?;
            let slots: Vec<_> = run
                .tokens
                .iter()
                .map(|_| seats.free())
                .collect::<Result<_, _>>()?;
            seats.tries(run.seat, slots.clone())?;
            let rows = run.tokens.iter().zip(slots).enumerate();
            own.push(
                rows.map(|(index, (&token, to))| GroupRow {
                    seat: run.seat,
                    token,
                    position: run.position + index,
                    from,
                    to,
                    leaves: place_of(&left, index),
                })
                .collect::<Vec<_>>(),
            );
        }
        let lengths: Vec<_> = own.iter().map(Vec::len).collect();
        let passes: Vec<_> = passes_of(&lengths)
            .into_iter()
            .map(|pass| own[pass].concat())
            .collect();
        let best = self.rows(&passes)?;
        Ok(best.iter().map(record).collect())
    }

    /// The seats keep the first rows of their runs, as many as each names.
    pub(crate) fn keep(&mut self, keeps: &[(usize, usize)]) -> Result<(), EngineError> {
        keeps
            .iter()
            .try_for_each(|&(seat, rows)| self.seats_mut().keep(seat, rows))
    }

    /// The seat stands where it stood before its last verify.
    pub(crate) fn drop_run(&mut self, seat: usize) {
        // no such seat has no run
        let _ = self.seats_mut().forget(seat);
    }

    pub(crate) fn goes_on(&self, chunks: &[SeatRows<'_>], scored: &[usize]) -> bool {
        self.call
            .as_ref()
            .is_some_and(|call| call.is(chunks, scored))
    }

    /// Whether a prompt call that has not ended names the seat.
    pub(crate) fn reads(&self, seat: usize) -> bool {
        let mut chunks = self.call.iter().flat_map(|call| &call.chunks);
        chunks.any(|chunk| chunk.seat == seat)
    }

    /// Give up the prompt call that names the seat.
    pub(crate) fn leave_prompt(&mut self, seat: usize) -> Result<(), EngineError> {
        if self.reads(seat) {
            self.give_up();
        }
        Ok(())
    }

    fn give_up(&mut self) {
        let call = self.call.take();
        if let Some(wide) = &mut self.wide {
            wide.forget();
        }
        let slots = call.into_iter().flat_map(|call| call.chunks);
        for chunk in slots {
            let kept = chunk.keeps.map(|(_, slot)| slot);
            for slot in chunk.slot.into_iter().chain(kept) {
                self.seats_mut().give(slot);
            }
        }
    }

    /// Run chunks of prompts, a seat each, or go on with the call that stopped. `scored` names the chunks whose last row's
    /// scores are kept. With a budget the call may stop between two passes or two
    /// layers of a wide one, and then none of its seats has moved. Whether it
    /// stopped is the answer.
    ///
    /// # Errors
    /// Rows that the seats do not take next, before any work, or a lost card. Nobody goes on with a call that failed: its seats stand
    /// where they stood before it.
    pub(crate) fn prompt(
        &mut self,
        chunks: &[SeatRows<'_>],
        scored: &[usize],
        budget: Option<Duration>,
    ) -> Result<bool, EngineError> {
        // the budget and the times of the layers begin behind the rounds that were queued
        self.idle()?;
        let asked = Instant::now();
        if !self.goes_on(chunks, scored) {
            self.give_up();
            self.count_anew()?;
            for (index, chunk) in chunks.iter().enumerate() {
                let first = self.position(chunk.seat);
                self.admit(chunk.seat, first, chunk.tokens.len())?;
                let twice = chunks[..index].iter().any(|own| own.seat == chunk.seat);
                let words = chunk
                    .tokens
                    .iter()
                    .all(|row| matches!(row, RowToken::Id(_)));
                if twice || chunk.tokens.is_empty() || !words {
                    return Err("a chunk that no Nano group takes".into());
                }
            }
            if !scored.is_sorted_by(|a, b| a < b) || scored.iter().any(|&own| own >= chunks.len()) {
                return Err("scores of no chunk of a Nano call".into());
            }
            if scored.len() > KEPT_ROWS / 2 {
                return Err("more scored chunks than a Nano call keeps the sums of".into());
            }
            let opened = chunks.iter().map(|chunk| Chunk {
                seat: chunk.seat,
                tokens: chunk.tokens.to_vec(),
                ran: 0,
                slot: None,
                left: self.left(chunk.seat, chunk.tokens.len()),
                keeps: None,
            });
            let mut chunks: Vec<_> = opened.collect();
            self.hand_out(&mut chunks);
            self.call = Some(Call {
                chunks,
                scored: scored.to_vec(),
                best: vec![None; scored.len()],
                stands: Vec::new(),
            });
        }
        let mut call = self.call.take().ok_or("no Nano prompt")?;
        let stopped = self.walk(&mut call, budget.map(|budget| (budget, asked)));
        self.call = Some(call);
        if stopped.is_err() {
            self.give_up();
        }
        if stopped? {
            return Ok(true);
        }
        let call = self.call.take().ok_or("no Nano prompt")?;
        for chunk in &call.chunks {
            let position = self.position(chunk.seat) + chunk.tokens.len();
            let slot = chunk.slot.ok_or("a chunk that did not run")?;
            let first = self.position(chunk.seat);
            self.seats_mut().stands(chunk.seat, position, slot)?;
            if let Some((before, slot)) = chunk.keeps {
                self.seats_mut().keeps(chunk.seat, first + before, slot);
            }
        }
        if self.wide.is_some() {
            for &chunk in &call.scored {
                self.seats_mut().ends_decoded(call.chunks[chunk].seat)?;
            }
        }
        self.call = Some(Call {
            chunks: Vec::new(),
            ..call
        });
        Ok(false)
    }

    /// Give the chunks of a call that opens a slot each for the state that their prompt keeps, where it lies behind one of their
    /// rows and a slot is left.
    fn hand_out(&mut self, chunks: &mut [Chunk]) {
        let beside = chunks.len();
        for chunk in chunks {
            let first = self.position(chunk.seat);
            let seats = self.seats_mut();
            let before = seats.asked(chunk.seat).and_then(|at| at.checked_sub(first));
            let before = before.filter(|before| (1..=chunk.tokens.len()).contains(before));
            chunk.keeps = before.zip(before.and_then(|_| seats.spare(beside)));
        }
    }

    /// Run the next rows of a call as a wide pass, which stops between two layers where it would last past `until`. The last row
    /// of a scored chunk is no part of one: its sums are a decode row's, whose pass has the words. The answer is whether the pass
    /// came to its end, and none where no row is left for one.
    fn wide(
        &mut self,
        call: &mut Call,
        until: Option<Instant>,
    ) -> Result<Option<bool>, EngineError> {
        let Some(mut wide) = self.wide.take() else {
            return Ok(None);
        };
        let ran = self.wide_rows(&mut wide, call, until);
        self.wide = Some(wide);
        ran
    }

    fn wide_rows(
        &mut self,
        wide: &mut Wide,
        call: &mut Call,
        until: Option<Instant>,
    ) -> Result<Option<bool>, EngineError> {
        if call.stands.is_empty() {
            let mut room = wide.most();
            for (index, chunk) in call.chunks.iter_mut().enumerate() {
                let end = chunk.tokens.len() - usize::from(call.scored.contains(&index));
                let count = end.saturating_sub(chunk.ran).min(room);
                if count == 0 || call.stands.len() == MOST_RUNS {
                    continue;
                }
                call.stands.push((index, chunk.ran..chunk.ran + count));
                chunk.ran += count;
                room -= count;
            }
        }
        if call.stands.is_empty() {
            return Ok(None);
        }
        let mut runs = Vec::with_capacity(call.stands.len());
        for (index, _) in &call.stands {
            let chunk = &mut call.chunks[*index];
            if chunk.slot.is_none() {
                chunk.slot = Some(self.seats_mut().free()?);
            }
        }
        for (index, own) in &call.stands {
            let chunk = &call.chunks[*index];
            let to = chunk.slot.ok_or("a chunk without a slot")?;
            // the first pass of a chunk begins behind the seat's own state, and leaves that as it is
            let from = if own.start > 0 {
                to
            } else {
                self.seats()?.slot(chunk.seat)?
            };
            let tokens = chunk.tokens[own.clone()].iter().map(|token| match token {
                RowToken::Id(token) => Ok(*token),
                _ => Err(EngineError::from("a picture's row in a Nano group")),
            });
            let left = chunk.left.iter().filter(|(row, _)| own.contains(row));
            runs.push(WideRun {
                seat: chunk.seat,
                first: self.position(chunk.seat) + own.start,
                tokens: tokens.collect::<Result<_, _>>()?,
                from,
                to,
                left: left.map(|(row, place)| (row - own.start, place)).collect(),
                keeps: chunk
                    .keeps
                    .filter(|(before, _)| own.contains(&(before - 1)))
                    .map(|(before, slot)| (before - own.start, slot)),
            });
        }
        let blocks = self.pool()?;
        let cards: Vec<_> = self.ranks.iter().map(Rank::wide).collect();
        let ended = wide.pass(
            (&cards, &self.embeddings, self.head.as_ref()),
            &runs,
            blocks,
            until,
        );
        let ended = self.or_lost(ended)?;
        drop(runs);
        if ended {
            call.stands.clear();
        }
        Ok(Some(ended))
    }

    /// The least time that the next pass of a call takes, by those before it, and none behind the last one.
    fn next(&self, call: &Call) -> Option<Duration> {
        let (mut wide, mut last) = (0, 0);
        for (index, chunk) in call.chunks.iter().enumerate() {
            let own = usize::from(call.scored.contains(&index));
            let left = chunk.tokens.len() - chunk.ran;
            last += left.min(own);
            wide += left.saturating_sub(own);
        }
        let own = self.wide.as_ref().filter(|_| wide > 0);
        let (rows, turn) = self.turn;
        match own {
            Some(own) => Some(own.first(wide)),
            None if wide + last == 0 => None,
            None => {
                let asked = (wide + last).min(MOST_ROWS) as f64;
                Some(turn.mul_f64((asked / rows as f64).max(0.25)))
            }
        }
    }

    /// The passes of a call that are left, as far as the budget goes. Whether some are left behind them is the answer.
    fn walk(
        &mut self,
        call: &mut Call,
        budget: Option<(Duration, Instant)>,
    ) -> Result<bool, EngineError> {
        self.kept.clear();
        let until = budget.map(|(budget, asked)| asked + budget);
        // the first piece of work runs whatever is left, so every call goes on
        let mut ran = false;
        loop {
            if ran
                && let Some(until) = until
                && let Some(next) = self.next(call)
                && Instant::now() + next > until
            {
                return Ok(true);
            }
            if let Some(ended) = self.wide(call, until)? {
                if !ended {
                    return Ok(true);
                }
                ran = true;
                continue;
            }
            let mut rows = Vec::with_capacity(MOST_ROWS);
            // the scored rows of the pass: which one, and of which ask
            let mut asks = Vec::new();
            // the chunks that end the pass in front of a state that is kept, and its slot
            let mut copies = Vec::new();
            for (index, chunk) in call.chunks.iter_mut().enumerate() {
                let mut count = (chunk.tokens.len() - chunk.ran).min(MOST_ROWS - rows.len());
                if count == 0 {
                    continue;
                }
                if let Some((before, slot)) = chunk.keeps
                    && (chunk.ran + 1..=chunk.ran + count).contains(&before)
                {
                    count = before - chunk.ran;
                    copies.push((index, slot));
                }
                let from = match chunk.slot {
                    Some(slot) => slot,
                    None => self.seats()?.slot(chunk.seat)?,
                };
                let to = match chunk.slot {
                    Some(slot) => slot,
                    None => *chunk.slot.insert(self.seats_mut().free()?),
                };
                let first = self.position(chunk.seat) + chunk.ran;
                let own = chunk.tokens[chunk.ran..chunk.ran + count].iter();
                for (index, token) in own.enumerate() {
                    let RowToken::Id(token) = *token else {
                        return Err("a picture's row in a Nano group".into());
                    };
                    rows.push(GroupRow {
                        seat: chunk.seat,
                        token,
                        position: first + index,
                        from,
                        to,
                        leaves: place_of(&chunk.left, chunk.ran + index),
                    });
                }
                chunk.ran += count;
                if chunk.ran == chunk.tokens.len()
                    && let Some(ask) = call.scored.iter().position(|&own| own == index)
                {
                    asks.push((rows.len() - 1, ask));
                }
            }
            if rows.is_empty() {
                return Ok(false);
            }
            let began = Instant::now();
            let best = self.pass(&rows)?;
            for (index, to) in copies {
                let from = call.chunks[index].slot.ok_or("a chunk without a slot")?;
                let copied = self.copy_slot(from, to);
                self.or_lost(copied)?;
            }
            for (row, ask) in asks {
                let kept = self.keep_sums(row, place_of_ask(ask));
                let at = self.or_lost(kept)?;
                let factor = best[row].factor;
                call.best[ask] = Some((best[row], KeptRow { at, factor }));
            }
            self.turn = (rows.len(), began.elapsed());
            ran = true;
        }
    }

    /// The greedy picks behind the scored chunks of the last prompt call, whose rows are the kept ones from now on.
    pub(crate) fn prompt_picks(&mut self) -> Result<Vec<[u32; 4]>, EngineError> {
        let best = self.call.take().map_or(Vec::new(), |call| call.best);
        let best: Option<Vec<_>> = best.into_iter().collect();
        let (best, kept): (Vec<_>, _) = best
            .ok_or("a scored chunk that did not run")?
            .into_iter()
            .unzip();
        self.kept = kept;
        Ok(best.iter().map(record).collect())
    }

    /// The scores of a kept row.
    ///
    /// # Errors
    /// A row that was not kept, or a card's refusal.
    pub(crate) fn scores(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        let kept = self
            .kept
            .get(row)
            .ok_or("scores of a row that no pass kept")?;
        let line = 4 * VOCABULARY / self.ranks.len();
        let mut scores = Vec::with_capacity(VOCABULARY);
        for rank in &self.ranks {
            let mut bytes = vec![0; line];
            rank.stream.synchronize()?;
            rank.work.view(kept.at, line)?.read(&mut bytes)?;
            let sums = bytes.as_chunks().0.iter().map(|&b| f32::from_le_bytes(b));
            scores.extend(sums.map(|sum| sum * kept.factor));
        }
        Ok(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rows of a verify or of a round that come before its last pass keep their sums where no prompt call has its own.
    #[test]
    fn a_call_that_stands_keeps_its_sums_beside_a_round() {
        const MOST_ASKS: usize = KEPT_ROWS / 2;
        for asks in 0..=MOST_ASKS {
            let rounds = 0..room_beside(asks);
            assert!((0..asks).all(|ask| !rounds.contains(&place_of_ask(ask))));
            // no round has more rows than two passes, and those of the last one stay where they are
            assert!(rounds.len() >= 2 * MOST_ROWS);
        }
    }

    /// A first pass writes to positions of its seat alone, however short the window is.
    #[test]
    fn the_first_passes_stay_inside_a_window() {
        for window in [16, 32, 48, 4096] {
            for rows in crate::nano_group::PASSES {
                assert!((0..rows).all(|index| first_position(index, window) < window));
            }
        }
    }

    /// A run is never cut, and a pass is full before the next begins where the runs allow it.
    #[test]
    fn runs_go_whole_into_passes() {
        assert_eq!(passes_of(&[4; 16]), [0..8, 8..16]);
        assert_eq!(passes_of(&[30, 3, 29, 1]), [0..1, 1..3, 3..4]);
        assert_eq!(passes_of(&[32, 32]), [0..1, 1..2]);
        assert!(passes_of(&[]).is_empty());
    }
}
