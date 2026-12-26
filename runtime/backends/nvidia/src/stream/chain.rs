// =============================================================================
// File: stream/chain.rs
// Description: Group 41's chained decode on NVIDIA's `Stream` engine: a decode round queued behind the round on the card,
//              its row words uploaded through pinned staging in the stream's order, its picks (greedy, or drawn under a
//              row's own parameters, ABI 70) copied into a pinned slot behind an event; a round whose tokens are the
//              previous round's picks (ABI 79) waits on a mapped host word before its first launch, and the stage word
//              lands its embedding and n-gram rows.
// Example: let flight = engine.chain_submit(&rows, Some(plan), &[], slot)?; let picks = engine.chain_collect(&flight, slot)?;
// =============================================================================

//! **A chained round** (ABI 44 group 41, ADR-0013 amendments of 2026-12-09 and 2026-12-10). A plain pass writes its
//! rows with synchronous copies and waits for the card; a chained round writes every row word through two pinned
//! regions ([`crate::row_staging::RowStaging`]) queued on the engine's stream, so the copies run after the round before
//! it and before its own launches, the decode graph and the greedy pick are queued behind them, the picks are copied
//! into the round's pinned slot, and an event closes it. Nothing is waited for at the submit.
//!
//! **A round given its tokens** (the side-reading chain of the amendment of 2026-12-09) is the plain decode pass's rows,
//! embedding, n-gram rows and table, so its picks are bit for bit the plain step's greedy picks.
//!
//! **A drawn row** (ABI 70) is picked by the plain step's own sampled kernel over the same head rows, launched behind the
//! greedy one: its parameter records go up through the staging with the row words, before a round behind begins to wait,
//! and its record is copied over the row's greedy one, so a slot holds one record a row whatever its kind. A drawn pick
//! feeds the round behind exactly as a greedy one does: the host collects it, looks its n-gram rows up and stages them.
//!
//! **A round behind one in flight** (ABI 79, `side-rows-behind`) reads its tokens from the round before, which this
//! engine embeds on the host: the token-dependent words (the stream's embedded rows and the n-gram rows) are the only
//! ones it cannot write at the submit. Its pass waits on a mapped host word ([`crate::driver::Stream::wait_word_at_least`])
//! before its first launch, and two copies from the round's pinned turn page into the stream and the n-gram rows follow
//! the wait. The stage word (`stage_side_rows_behind`, given the picks the host collected) embeds each token, writes the
//! page and stores the word, releasing the pass. The pass, its launches and its rows are the given round's: only when
//! the token-dependent words land moves. A round whose rows never land is released at its collect and fails.
//!
//! **What stands behind the wait is one recorded graph and a fixed few calls**, never a pass's kernels: the serving
//! thread that queues them is the one that stores the word, a stream's queue holds fewer launches than one pass makes, and
//! a launch that finds it full waits inside the driver for the card, which waits for the word. So a round goes behind only
//! where its count's graph stands at its reach ([`NvidiaStreamEngine::chains_behind`]); any other round is given its
//! tokens. Behind the wait stand the two copies of its page, the graph, the picks (the greedy launch; for a drawn round its
//! soft-cap pass, its own launch and a copy a run of drawn rows), the copy of the picks and the closing event; the drafter's
//! append, a launch or more a drafter layer, is queued once the word is stored.

use std::sync::PoisonError;

use tenta_device::plugin::repr::{SamplingParamsRepr, SideRowKey, StepSideRows};

use crate::driver::{Arg, Card, PinnedBuffer};
use crate::emitter::kernels::greedy_pick;
use crate::engine::{CardStepFlight, ChainPlan, EngineError, StepRow, fail};
use crate::row_staging::RowStaging;
use crate::sampled_picker::{DrawnRows, draw_params_bytes, record_words};

use super::graph::DecodeRoad;
use super::step::RoutedStreamPass;
use super::{NvidiaStreamEngine, R};

/// Bytes one pick record takes (token, candidates, value, reserved).
const PICK_BYTES: usize = 16;

/// Slack past a round's words in a staging region: the regions' alignment of each word.
const STAGING_SLACK: usize = 4096;

/// **The pinned memory a chained round goes through** (host memory, priced in the working set's host part by
/// [`chain_pinned_pieces`]).
pub(crate) struct ChainMemory {
    staging: RowStaging,
    picks: [PinnedBuffer; 2],
    /// The turn of a round behind one in flight; `None` where the card's open-time probe refused a stream wait.
    turn: Option<Turn>,
}

impl Drop for NvidiaStreamEngine {
    /// A round still waiting for its rows is released and the stream waited for before the chain's pinned memory (the
    /// word it waits on, the pages and staging its copies read) is freed with the engine's fields.
    fn drop(&mut self) {
        self.release_waiting_round();
        if let Err(error) = self.stream.synchronize() {
            eprintln!(
                "tenta-backend-nvidia stream engine dropped with its stream refusing a wait: {error}"
            );
        }
    }
}

/// **The host word a round behind waits on and its two pages** (one a pick slot).
struct Turn {
    word: PinnedBuffer,
    word_at: u64,
    pages: [PinnedBuffer; 2],
    /// The value the last round's wait was queued for.
    value: u32,
    waiting: Option<Waiting>,
}

/// **A round queued behind one in flight, waiting for its rows.**
struct Waiting {
    pick_slot: usize,
    rows: Vec<StepRow>,
    value: u32,
    staged: bool,
}

/// **The bytes of the chain's pinned buffers for `limits`**, in [`ChainMemory::new`]'s order: two staging regions, two pick
/// slots, the turn word and its two pages.
#[must_use]
pub(crate) fn chain_pinned_pieces(
    shape: &super::StreamEngineShape,
    limits: &crate::engine::EngineLimits,
    side_row_bytes: usize,
) -> Vec<u64> {
    let rows = limits.max_rows.min(super::STREAM_MAX_ROWS);
    let token_words = token_words_bytes(shape, rows, side_row_bytes);
    // a decode round's every row word: the token-dependent ones, the ids, positions and lengths, a seat's page, start and
    // count, and the table at every block, with every row's draw
    let region = token_words
        + rows * (12 + 12 + 4 * limits.max_blocks)
        + draw_params_bytes(rows)
        + STAGING_SLACK;
    let pick = rows * PICK_BYTES;
    vec![
        region as u64,
        region as u64,
        pick as u64,
        pick as u64,
        4,
        token_words as u64,
        token_words as u64,
    ]
}

/// The bytes of `rows` rows' token-dependent words: each row's embedding in every branch, then its n-gram rows.
fn token_words_bytes(
    shape: &super::StreamEngineShape,
    rows: usize,
    side_row_bytes: usize,
) -> usize {
    rows * (shape.stream_width() as usize * 4 + shape.table_heads as usize * side_row_bytes)
}

impl ChainMemory {
    /// The chain's buffers ([`chain_pinned_pieces`]); the turn only where `waits` (the card's stream wait probe passed).
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(card: &std::sync::Arc<Card>, pieces: &[u64], waits: bool) -> R<Self> {
        let [region, _, pick, _, _, page, _] = pieces else {
            return Err(EngineError("the chain's pinned pieces".into()));
        };
        let turn = if waits {
            let (word, word_at) = card.alloc_pinned_mapped(4).map_err(fail)?;
            Some(Turn {
                word,
                word_at,
                pages: [
                    card.alloc_pinned(*page as usize).map_err(fail)?,
                    card.alloc_pinned(*page as usize).map_err(fail)?,
                ],
                value: 0,
                waiting: None,
            })
        } else {
            None
        };
        Ok(Self {
            staging: RowStaging::new(card, *region as usize).map_err(fail)?,
            picks: [
                card.alloc_pinned(*pick as usize).map_err(fail)?,
                card.alloc_pinned(*pick as usize).map_err(fail)?,
            ],
            turn,
        })
    }
}

impl ChainMemory {
    /// **A row word uploaded through the staging** behind what is queued on `stream`; a word past the region is refused
    /// (a synchronous copy would race the round on the card).
    ///
    /// # Errors
    /// A word past the region, or a driver refusal.
    pub(crate) fn put(
        &mut self,
        view: &crate::driver::DeviceView<'_>,
        bytes: &[u8],
        stream: &crate::driver::Stream,
    ) -> R<()> {
        if !self.staging.fits(bytes.len()) {
            return Err(EngineError(format!(
                "a chained round's word of {} bytes past its staging region",
                bytes.len()
            )));
        }
        self.staging.put(view, bytes, stream).map_err(fail)
    }
}

impl NvidiaStreamEngine {
    /// The chain's buffers, locked.
    fn chain_memory(&self) -> std::sync::MutexGuard<'_, ChainMemory> {
        self.chain.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// **Whether this engine chains decode rounds**: no verify run is pending. A drafter's appends follow a chained
    /// round on the stream as they follow a plain pass, queued with no host write ([`super::super::dense_dflash`]'s
    /// dropped items set on the card), and a seat that drafts refuses a chained step by the shared rule
    /// (`DraftContexts::chain_refusal`).
    pub(crate) fn chains(&self) -> bool {
        !self.verify_pending()
    }

    /// **Whether a decode round of `rows` behind one in flight may read its tokens from that round's picks** (ABI 79): the
    /// card waits on a host word, and the round is one recorded graph ([`DecodeRoad::Replay`]). A round of any other road is
    /// given its tokens.
    pub(crate) fn chains_behind(&self, rows: &[StepRow]) -> bool {
        self.chains()
            && self.chain_memory().turn.is_some()
            && self.road_of(rows) == DecodeRoad::Replay
    }

    /// **Whether queueing a decode round of `rows` behind one in flight would make the host wait for the card**: a decode
    /// graph of its rows not recorded yet, or recorded at another reach (a capture or a retarget waits for the stream).
    pub(crate) fn chain_drains(&self, rows: &[StepRow]) -> bool {
        self.road_of(rows) == DecodeRoad::Record
    }

    /// **Queues a decode round of `rows` (one row a seat) and returns without waiting**: its row words uploaded in the
    /// stream's order, its decode pass and picks queued behind the round before it, the picks copied into pick slot `slot`,
    /// an event behind it all. `draws` names the rows drawn under their own parameters, ascending; every other row's pick
    /// is the greedy one. With `chain` every row reads its token from the previous round's pick (ABI 79):
    /// the pass waits for [`Self::chain_stage_behind`]. A chain that names a source for some rows and not others is
    /// refused (a side-reading round is given all its tokens or none).
    ///
    /// # Errors
    /// An engine that cannot chain, a refused pass (by name, with no effect), or a driver refusal.
    pub(crate) fn chain_submit(
        &mut self,
        rows: &[StepRow],
        chain: Option<&ChainPlan>,
        draws: &[(u32, SamplingParamsRepr)],
        slot: usize,
    ) -> R<CardStepFlight> {
        if !self.chains() {
            return Err(EngineError("this engine cannot chain decode rounds".into()));
        }
        let draw = self.sampler.draw_of_round(draws, rows.len())?;
        let behind = match chain {
            None => false,
            Some(plan)
                if plan.sources.len() == rows.len()
                    && plan.sources.iter().all(|source| {
                        *source != crate::emitter::kernels::elementwise::CHAIN_SOURCE_NONE
                    }) =>
            {
                true
            }
            Some(_) => {
                return Err(EngineError(
                    "a side-reading round reads every token from the previous picks or none".into(),
                ));
            }
        };
        if behind && !self.chains_behind(rows) {
            return Err(EngineError(format!(
                "a round of {} rows is not one recorded graph behind a host word: it is given its tokens",
                rows.len()
            )));
        }
        // a round behind waits for the one before it to be staged (the host stages it before it enqueues the next)
        if behind
            && self
                .chain_memory()
                .turn
                .as_ref()
                .and_then(|turn| turn.waiting.as_ref())
                .is_some_and(|waiting| !waiting.staged)
        {
            return Err(EngineError("a round already waits for its rows".into()));
        }
        // the seats the host holds plain let their drafter contexts go at once (the shared rule; a Stream model's
        // recurrent layers never rewind a seat)
        let beside_cut = self
            .pass_cut
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .is_some();
        if let Some(drafter) = self.shared_drafter_mut() {
            let mut seats: Vec<usize> = rows.iter().map(|row| row.slot as usize).collect();
            seats.dedup();
            drafter.chained_step_lets_go(&seats, rows.len(), false, beside_cut);
        }
        let card = std::sync::Arc::clone(&self._card);
        let start = card.create_event().map_err(fail)?;
        start.record(Some(&self.stream)).map_err(fail)?;
        self.chain_memory()
            .staging
            .begin(&self.stream)
            .map_err(fail)?;
        self.staged_puts.set(true);
        self.behind_rows.set(behind);
        let mut turned = false;
        let queued = (|| {
            let how = RoutedStreamPass {
                prompt: false,
                head: true,
            };
            let shape = self.put_pass(rows, 1, None, how, false)?;
            if let Some(draw) = &draw {
                self.chain_memory().put(
                    &self.sampler.params_of(draw)?,
                    draw.params(),
                    &self.stream,
                )?;
            }
            // the staging's fence before the turn, so it never waits for the stage word
            self.chain_memory()
                .staging
                .seal(&self.stream)
                .map_err(fail)?;
            if behind {
                self.queue_turn(rows, slot, shape.m as usize)?;
                turned = true;
            }
            self.launch_decode(&shape)?;
            self.queue_picks(shape.m as usize, draw.as_ref(), slot)?;
            self.last_per_seat = 1;
            self.last_seats = shape.m as usize;
            // the drafter appends the round's rows behind it, through its own staging, its seats' steps noted chained; a
            // round that waits for its rows is followed once they are staged ([`Self::chain_stage_behind`])
            if behind {
                Ok(())
            } else {
                self.drafter_follow(rows, true)
            }
        })();
        self.staged_puts.set(false);
        self.behind_rows.set(false);
        if let Err(error) = queued {
            // a turn this pass queued is released and forgotten, so nothing waits on the card for it
            if turned {
                self.release_waiting_round();
            }
            return Err(error);
        }
        let event = card.create_event().map_err(fail)?;
        event.record(Some(&self.stream)).map_err(fail)?;
        Ok(CardStepFlight::new(start, event, rows.len()))
    }

    /// **The wait of a round behind and its token-dependent copies**: the next value of the turn word, the wait for it,
    /// then the copies of the round's pinned page into the stream's rows and the n-gram rows.
    fn queue_turn(&self, rows: &[StepRow], slot: usize, m: usize) -> R<()> {
        let (stream_bytes, table_bytes) = self.token_word_split(m);
        let mut side = self.chain_memory();
        let Some(turn) = side.turn.as_mut() else {
            return Err(EngineError("no turn".into()));
        };
        let value = turn.value.wrapping_add(1);
        self.stream
            .wait_word_at_least(turn.word_at, value)
            .map_err(fail)?;
        turn.value = value;
        turn.waiting = Some(Waiting {
            pick_slot: slot,
            rows: rows.to_vec(),
            value,
            staged: false,
        });
        let page = &turn.pages[slot & 1];
        let b = &self.buffers;
        b.stream
            .view(0, stream_bytes)
            .and_then(|view| view.write_async(page, 0, &self.stream))
            .map_err(fail)?;
        if table_bytes > 0 {
            b.table_rows
                .view(0, table_bytes)
                .and_then(|view| view.write_async(page, stream_bytes, &self.stream))
                .map_err(fail)?;
        }
        Ok(())
    }

    /// The bytes of `m` rows' embedded stream and of their n-gram rows.
    fn token_word_split(&self, m: usize) -> (usize, usize) {
        (
            m * self.shape.stream_width() as usize * 4,
            m * self.shape.table_heads as usize * self.side_row_bytes,
        )
    }

    /// **Releases and forgets a round still waiting for its side rows** (its ticket abandoned, or its own submit failed):
    /// it runs on its page's stale rows, its answers never read.
    pub(crate) fn release_waiting_round(&self) {
        self.release_turn();
        if let Some(turn) = self.chain_memory().turn.as_mut() {
            turn.waiting = None;
        }
    }

    /// **Releases a round waiting for rows that will not land** (a collect before its stage): the word stored at its
    /// value, the round kept waiting and unstaged, so its collect fails.
    fn release_turn(&self) {
        let mut side = self.chain_memory();
        if let Some(turn) = side.turn.as_mut()
            && let Some(waiting) = turn.waiting.as_mut()
            && !waiting.staged
        {
            let _ = turn.word.store_word_release(0, waiting.value);
        }
    }

    /// **The picks of the round's `m` rows**, copied into pick slot `slot`'s pinned buffer: every row's greedy one, then
    /// `draw`'s over its rows, whose launch comes second because its soft-cap pass caps a drawn row in place.
    fn queue_picks(&self, m: usize, draw: Option<&DrawnRows>, slot: usize) -> R<()> {
        let (b, vocabulary) = (&self.buffers, self.shape.engine.vocabulary);
        let c = greedy_pick::launch_config(m as u32).ok_or("greedy pick launch")?;
        self.kernels.greedy.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(&b.logits),
                Arg::Ptr(&b.picked),
                Arg::U32(vocabulary),
            ],
            Some(&self.stream),
        )?;
        if let Some(draw) = draw {
            self.sampler
                .queue_over(&self.stream, (&b.logits, vocabulary), draw, &b.picked)?;
        }
        let side = self.chain_memory();
        b.picked
            .view(0, m * PICK_BYTES)
            .and_then(|view| view.read_async(&side.picks[slot & 1], 0, &self.stream))
            .map_err(fail)
    }

    /// **Lands the rows of the round waiting behind** (ABI 79, `stage_side_rows_behind`): `keys` one a row in its order
    /// (the shared book's: a row whose source pick was no token takes none, its pass reading token zero's rows and its
    /// record answered as no token by the host's book), `rows` their n-gram rows, `None` for a round none of whose rows
    /// takes one (every key `None`, `ChainedRounds::behind_takes_no_row`: no stage crosses for it, and every row reads
    /// token zero's rows). Each token is embedded into the round's page beside its n-gram rows, and the word is stored.
    /// Admitted whole before any effect. The drafter's append of the round's rows is queued behind it then.
    ///
    /// # Errors
    /// No round waiting, keys that are not its rows (by seat and position), side rows of another shape or missing a key,
    /// a token past the word table, or a driver refusal.
    pub(crate) fn chain_stage_behind(
        &mut self,
        keys: &[Option<SideRowKey>],
        rows: Option<&StepSideRows>,
    ) -> R<()> {
        if rows.is_none() && keys.iter().any(Option::is_some) {
            return Err(EngineError("side rows that miss a key".into()));
        }
        if rows.is_some_and(|rows| {
            rows.heads() != self.shape.table_heads
                || rows.row_bytes() as usize != self.side_row_bytes
        }) {
            return Err(EngineError(
                "side rows of another shape than the n-gram table's".into(),
            ));
        }
        let waiting_rows = {
            let side = self.chain_memory();
            let Some(waiting) = side.turn.as_ref().and_then(|turn| turn.waiting.as_ref()) else {
                return Err(EngineError("no chained round waits for its rows".into()));
            };
            if waiting.staged {
                return Err(EngineError(
                    "the waiting round's rows are staged already".into(),
                ));
            }
            waiting.rows.clone()
        };
        if keys.len() != waiting_rows.len()
            || keys.iter().zip(&waiting_rows).any(|(key, row)| {
                key.is_some_and(|key| {
                    key.slot != row.slot || key.position != u64::from(row.position)
                })
            })
        {
            return Err(EngineError(
                "side rows behind a round that are not its rows".into(),
            ));
        }
        let m = waiting_rows.len();
        let (stream_bytes, table_bytes) = self.token_word_split(m);
        let (hidden, branches) = (
            self.shape.engine.hidden as usize,
            self.shape.branches as usize,
        );
        let step_bytes = table_bytes / m.max(1);
        let mut page = Vec::with_capacity(stream_bytes + table_bytes);
        let mut values = vec![0_f32; hidden];
        let mut row_bytes = Vec::with_capacity(hidden * 4);
        for key in keys {
            self.embedding_row(key.map_or(0, |key| key.token), &mut values)?;
            row_bytes.clear();
            row_bytes.extend(values.iter().flat_map(|v| v.to_le_bytes()));
            for _ in 0..branches {
                page.extend_from_slice(&row_bytes);
            }
        }
        for key in keys {
            match key {
                Some(key) => page.extend_from_slice(
                    rows.and_then(|rows| rows.row_of(*key))
                        .ok_or_else(|| EngineError("side rows that miss a key".into()))?,
                ),
                None => page.extend(std::iter::repeat_n(0, step_bytes)),
            }
        }
        let mut side = self.chain_memory();
        let Some(turn) = side.turn.as_mut() else {
            return Err(EngineError("no turn".into()));
        };
        let Some(waiting) = turn.waiting.as_mut() else {
            return Err(EngineError("no chained round waits for its rows".into()));
        };
        let (slot, value) = (waiting.pick_slot & 1, waiting.value);
        turn.pages[slot].copy_in(0, &page).map_err(fail)?;
        turn.word.store_word_release(0, value).map_err(fail)?;
        if let Some(waiting) = turn.waiting.as_mut() {
            waiting.staged = true;
        }
        drop(side);
        self.drafter_follow(&waiting_rows, true)
    }

    /// **Waits for the round of `flight` and answers its pick records** from pick slot `slot`. A round still waiting for
    /// rows that never landed is released first and fails.
    ///
    /// # Errors
    /// A round whose rows never landed, a round that failed on the card, or a driver refusal.
    pub(crate) fn chain_collect(&self, flight: &CardStepFlight, slot: usize) -> R<Vec<[u32; 4]>> {
        let unlanded = {
            let side = self.chain_memory();
            side.turn
                .as_ref()
                .and_then(|turn| turn.waiting.as_ref())
                .is_some_and(|waiting| waiting.pick_slot & 1 == slot & 1 && !waiting.staged)
        };
        if unlanded {
            self.release_turn();
        }
        let waited = flight.wait().map_err(fail);
        {
            let mut side = self.chain_memory();
            if let Some(turn) = side.turn.as_mut()
                && turn
                    .waiting
                    .as_ref()
                    .is_some_and(|waiting| waiting.pick_slot & 1 == slot & 1)
            {
                turn.waiting = None;
            }
        }
        waited?;
        if unlanded {
            return Err(EngineError(
                "a chained round whose side rows never landed ran on rows of no token".into(),
            ));
        }
        let side = self.chain_memory();
        Ok(record_words(
            &side.picks[slot & 1].as_slice()[..PICK_BYTES * flight.rows()],
        ))
    }
}
