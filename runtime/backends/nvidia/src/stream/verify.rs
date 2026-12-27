// =============================================================================
// File: stream/verify.rs
// Description: Group 22 (`SpeculativeVerify`) on NVIDIA's `Stream` engine: a verify pass is a decode pass of its runs'
//              rows (each row its own decode row to the products, the attention, the indexer's scores and the head), the
//              recurrences walking each run from its seat's page to the seat's verify shadow (a page of the same arenas,
//              a record of `P`), the GDN inputs, the n-gram rows and the indexer's raw keys kept in one of two saved sets;
//              a commit adopts the shadow where the run is kept whole, else replays the kept rows onto the seat's page.
// Example: engine.verify_step(&runs)?; engine.commit_verified(&[(slot, kept)])?;
// =============================================================================

//! **The verify pass is a decode pass.** Its `m` rows (runs in order, each run's tokens in order) are `m` decode rows:
//! the products take the decode road's slices or the tiled road (the same bits at every row count), the attention is
//! the per-row decode attention (`PassAttention` with no prompt tiles: each row its own length and table row), the
//! indexer scores each row alone and the head answers every row. There is no group-origin check: the delta rule runs
//! the decode rule a row at a time (`delta_rule_runs_f32_in`), never the prompt's group form. So each verify row's
//! logits are its decode step's bits, alone or in any batch.
//!
//! **The recurrences walk runs.** The n-gram convolution, the GDN convolution and delta rule read a run's seat page
//! and write the run's own page: the seat's page for a run of one row (it folds in place, as a decode step), its
//! verify shadow otherwise, every later row of the run reading what the run wrote. The QSA indexer opens its blocks
//! by groups of consecutive runs of one length, each group as its own prompt pass would (its rows read the seat's
//! ring and their earlier rows' keys), its ring written to the run's own page.
//!
//! **The saved sets** ([`VERIFY_SAVED_SETS`] of them, the host's two calls of a wide round): each GDN layer's `mixed`,
//! `beta` and `alpha` rows, the n-gram layer's normed rows (its history's rows) and each QSA layer's raw indexer keys,
//! written by the pass in place of the step buffers. **A commit of `j` rows** adopts the shadow where `j` is the run
//! (no copy: the page ids swap, the seat's old page goes back) and the open block at the run's end began inside the
//! run (its ring slots are the shadow's); otherwise it replays the first `j` rows of the saved set onto the seat's page
//! (the same runs kernels with one page on both sides, the n-gram convolution and the ring's writes). `j = 0` keeps
//! the page as it was. Either way the page holds `j` ordinary steps' bits (every part but the ring slots of blocks
//! already closed, which nothing reads again).
//!
//! **vLLM's road, and the difference.** vLLM keeps `1 + k` GDN state slots a request and starts the next step from
//! slot `accepted - 1`; its verify runs kernels other than its plain decode, so its T=0 texts equal speculation off
//! only under its batch-invariant mode, and its proposal length is fixed. Here one shadow page (a record of `P`, taken
//! at the verify and given back at the commit) and a replay of the kept rows stand for the `k` slots, the verify rows
//! are the decode rows' own kernels and order (bit for bit, solo or batched), and the proposal length is the host's
//! round gate.

use std::collections::BTreeMap;
use std::sync::{Arc, PoisonError};

use super::step::{PassShape, RunGroup, VerifyPass, le_words, put_words};
use super::{NvidiaStreamEngine, R, StreamMixer};
use crate::driver::{Arg, Card, DeviceBuffer};
use crate::emitter::kernels::{stream_ngram, stream_qsa};
use crate::engine::pages::PageTake;
use crate::engine::{
    CUDA_POOL_BLOCK_POSITIONS, EngineError, EngineLimits, NO_STATE_PAGE, NO_STATE_PAGE_ROOM,
    SpeculativeRun, StepRow, VERIFY_MAX_TOKENS, VERIFY_SAVED_SETS, fail, verify_pass_rows,
};

/// **A verify pass's or a commit's runs, a column a field** (`u32` a run): the page a run reads, the page it writes,
/// its first row in the pass (or in its saved set) and its rows.
pub(crate) struct RunArrays {
    pub(crate) slots_in: DeviceBuffer,
    pub(crate) slots_out: DeviceBuffer,
    pub(crate) starts: DeviceBuffer,
    pub(crate) counts: DeviceBuffer,
}

impl RunArrays {
    fn new(card: &Arc<Card>, runs: usize) -> R<Self> {
        let words = || crate::engine::zeros(card, (4 * runs).max(16));
        Ok(Self {
            slots_in: words()?,
            slots_out: words()?,
            starts: words()?,
            counts: words()?,
        })
    }

    /// Writes `runs` (`(slot in, slot out, start, count)` each) from entry zero.
    fn write(&self, runs: &[(u32, u32, u32, u32)]) -> R<()> {
        if runs.is_empty() {
            return Ok(());
        }
        put_words(&self.slots_in, &le_words(runs.iter().map(|r| r.0)))?;
        put_words(&self.slots_out, &le_words(runs.iter().map(|r| r.1)))?;
        put_words(&self.starts, &le_words(runs.iter().map(|r| r.2)))?;
        put_words(&self.counts, &le_words(runs.iter().map(|r| r.3)))
    }
}

/// **One saved set**: the rows a verify pass keeps for its commit's replay, a row of the pass each.
pub(crate) struct SavedSet {
    /// Each GDN layer's convolution input (`[rows][channels]`, `f32`).
    pub(crate) mixed: Vec<DeviceBuffer>,
    /// Each GDN layer's `beta` and `alpha` (`[rows][value heads]`, `f32`).
    pub(crate) beta: Vec<DeviceBuffer>,
    pub(crate) alpha: Vec<DeviceBuffer>,
    /// The n-gram layer's normed rows (`[rows][stream width]`, `f32`): the history's rows.
    pub(crate) normed: DeviceBuffer,
    /// Each QSA layer's raw indexer keys (`[rows][index width]`, `f32`): the ring's rows.
    pub(crate) ik: Vec<DeviceBuffer>,
}

/// A seat whose run is verified and waits for its commit.
#[derive(Clone, Copy, Debug)]
struct Pending {
    first: u32,
    set: usize,
    start: u32,
    len: u32,
}

/// **The engine's verification**: its saved sets, the pass's and the replay's run arrays, the ring replay's pages and
/// positions, and the seats whose runs wait for their commits.
pub(crate) struct VerifyState {
    sets: Vec<SavedSet>,
    pass: RunArrays,
    replay: RunArrays,
    ring_pages: DeviceBuffer,
    ring_pos: DeviceBuffer,
    /// The rows a verify pass carries at most.
    rows: usize,
    /// The shadows the pending runs may hold at once (the `verify-lanes` seats).
    lanes: usize,
    pending: BTreeMap<u32, Pending>,
}

/// **The bytes of verification's fixed buffers** of an engine of `shape` over `limits`, one allocation each, in the order
/// [`NvidiaStreamEngine::enable_verify`] allocates them (the one list the working set prices): both saved sets, the pass's
/// and the replay's run arrays, the ring replay's pages and positions. Empty for an engine with no verify lane.
#[must_use]
pub(crate) fn verify_sizes(shape: &super::StreamEngineShape, limits: &EngineLimits) -> Vec<u64> {
    if limits.verify_lanes == 0 {
        return Vec::new();
    }
    let e = &shape.engine;
    let rows = verify_pass_rows(limits.max_rows.min(super::STREAM_MAX_ROWS)) as u64;
    let channels = u64::from(crate::engine::channels(e));
    let coefficients = u64::from(crate::engine::coefficient_rows(e));
    let gdn = (e.layers - e.attention_layers()) as u64;
    let qsa = e.attention_layers() as u64;
    let mut sizes = Vec::new();
    for _ in 0..VERIFY_SAVED_SETS {
        for _ in 0..gdn {
            sizes.extend([
                rows * channels * 4,
                rows * coefficients * 4,
                rows * coefficients * 4,
            ]);
        }
        sizes.push(rows * u64::from(shape.stream_width()) * 4);
        sizes.extend(std::iter::repeat_n(
            rows * u64::from(shape.index_width) * 4,
            qsa as usize,
        ));
    }
    // two run arrays of four words a run, then the ring replay's pages and positions
    let words = (4 * rows).max(16);
    sizes.extend(std::iter::repeat_n(words, 2 * 4 + 2));
    sizes
}

/// **Whether a run of `len` rows from `first` leaves its seat's ring whole in its shadow**: the open block at its end
/// began inside the run, so every ring slot a later step reads was written by the run.
const fn ring_whole_in_shadow(first: u32, len: u32) -> bool {
    let end = first + len;
    end / stream_qsa::INDEX_BLOCK_POSITIONS * stream_qsa::INDEX_BLOCK_POSITIONS >= first
}

impl NvidiaStreamEngine {
    /// **Allocates verification** (at the seal): both saved sets and the run arrays, the shadows' cap `lanes` (the pages
    /// past the seats' in every arena, [`crate::engine::pages::RecurrentPagePool::with_shadows`]). Zero lanes allocates
    /// nothing.
    ///
    /// # Errors
    /// More lanes than the arenas hold shadows for, or a driver refusal.
    pub(crate) fn enable_verify(&mut self, lanes: usize) -> R<()> {
        if lanes == 0 {
            return Ok(());
        }
        if lanes > self.limits.verify_lanes {
            return Err(EngineError(format!(
                "{lanes} verify lanes: the arenas hold {} shadows",
                self.limits.verify_lanes
            )));
        }
        // the verify graphs capture the saved sets' addresses, which are made again here
        self.verify_graphs.clear();
        let card = Arc::clone(&self._card);
        let mut sizes = verify_sizes(&self.shape, &self.limits).into_iter();
        let mut next = || -> R<DeviceBuffer> {
            let bytes = sizes.next().ok_or("verification's sizes")?;
            crate::engine::zeros(&card, bytes as usize)
        };
        let e = &self.shape.engine;
        let (gdn, qsa) = (e.layers - e.attention_layers(), e.attention_layers());
        let mut sets = Vec::with_capacity(VERIFY_SAVED_SETS);
        for _ in 0..VERIFY_SAVED_SETS {
            let (mut mixed, mut beta, mut alpha) = (
                Vec::with_capacity(gdn),
                Vec::with_capacity(gdn),
                Vec::with_capacity(gdn),
            );
            for _ in 0..gdn {
                mixed.push(next()?);
                beta.push(next()?);
                alpha.push(next()?);
            }
            let normed = next()?;
            let ik = (0..qsa).map(|_| next()).collect::<R<Vec<_>>>()?;
            sets.push(SavedSet {
                mixed,
                beta,
                alpha,
                normed,
                ik,
            });
        }
        let rows = verify_pass_rows(self.limits.max_rows.min(super::STREAM_MAX_ROWS));
        let (pass, replay) = (RunArrays::new(&card, rows)?, RunArrays::new(&card, rows)?);
        let (ring_pages, ring_pos) = (next()?, next()?);
        self.verify = Some(VerifyState {
            sets,
            pass,
            replay,
            ring_pages,
            ring_pos,
            rows,
            lanes,
            pending: BTreeMap::new(),
        });
        Ok(())
    }

    /// **The saved set a pass writes** (a verify pass's), `None` for every other pass.
    pub(super) fn saved(&self, s: &PassShape) -> Option<&SavedSet> {
        let set = s.verify.as_ref()?.set;
        self.verify.as_ref().and_then(|v| v.sets.get(set))
    }

    /// The verify pass's run arrays.
    pub(super) fn verify_arrays(&self) -> R<&RunArrays> {
        self.verify
            .as_ref()
            .map(|v| &v.pass)
            .ok_or_else(|| EngineError("verification is not enabled".into()))
    }

    /// **The bytes a seat's shadow takes as a record of `P`** (a page): a verify lane's once [`Self::enable_verify`] ran,
    /// or the page a cut prompt chunk walks its record in (ABI 80, `stream::cut`, the one budget's); zero outside the one
    /// budget. A seat holds one shadow at most, a verify run's or a cut's.
    pub(crate) fn shadow_record(&self) -> u64 {
        if self.is_one_budget() && (self.verify.is_some() || self.cut_kept.is_some()) {
            self.page_record as u64
        } else {
            0
        }
    }

    /// **Seat `slot`'s verify shadow, taken now where it holds none**: a page of the same arenas, mapped up to it under the
    /// one budget, never zeroed (the pass writes every part a commit reads).
    fn shadow_for(&self, slot: usize) -> R<u32> {
        let taken = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take_shadow(slot, &mut super::pool::StreamPages(self))?;
        match taken {
            PageTake::Taken(page) => Ok(page as u32),
            PageTake::NoPage => Err(EngineError(NO_STATE_PAGE.into())),
            PageTake::NoRoom => Err(EngineError(NO_STATE_PAGE_ROOM.into())),
        }
    }

    /// **Takes a shadow for each of `seats` that holds none, all or none of them**: `false`, those taken given back, where the
    /// card or the budget has no room for one. The figures of a refusal go to standard error: the word counted this room.
    ///
    /// # Errors
    /// Every shadow held, or a driver refusal; those taken given back.
    pub(crate) fn take_shadows(&self, seats: &[usize]) -> R<bool> {
        let mut taken = Vec::with_capacity(seats.len());
        for &seat in seats {
            if self.shadow_held(seat).is_some() {
                continue;
            }
            let Err(error) = self.shadow_for(seat) else {
                taken.push(seat);
                continue;
            };
            for &seat in &taken {
                self.give_shadow_back(seat);
            }
            if error.0 != NO_STATE_PAGE_ROOM {
                return Err(error);
            }
            eprintln!(
                "tenta-backend-nvidia verify_shadow=refused seat={seat} taken={} of={} {}",
                taken.len(),
                seats.len(),
                self.record_room_words()
            );
            return Ok(false);
        }
        Ok(true)
    }

    /// Gives back the shadows of `seats` that no pending run holds.
    pub(crate) fn give_unwaited_shadows(&self, seats: &[usize]) {
        let waits = |seat: usize| {
            self.verify
                .as_ref()
                .is_some_and(|state| state.pending.contains_key(&(seat as u32)))
        };
        for &seat in seats {
            if !waits(seat) {
                self.give_shadow_back(seat);
            }
        }
    }

    /// The verify shadows held now.
    pub(crate) fn shadows_held(&self) -> usize {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shadows_held()
    }

    /// The seat's verify shadow, if it holds one.
    pub(crate) fn shadow_held(&self, slot: usize) -> Option<u32> {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .shadow(slot)
    }

    fn give_shadow_back(&self, slot: usize) {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .give_back_shadow(slot);
    }

    /// **One verify pass over `runs`**, rows in run order then token order, every row's logits left for the head's
    /// readers (a row a seat: `logits_of(row)`). A run of one token folds its seat's page in place; a longer run writes
    /// its seat's shadow and is pending until [`Self::commit_verified`] or [`Self::cancel_verify`]. Everything is admitted
    /// before any effect (the runs, the seats, the positions, the pool's blocks, the staged side rows, the pages by count).
    ///
    /// # Errors
    /// Verification not enabled, a seat named twice or already pending, no free shadow, a run outside
    /// 1..=[`VERIFY_MAX_TOKENS`] tokens, more rows than a verify pass carries, a row past the engine's positions, the
    /// vocabulary or the pool, a row the host staged no side rows for, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn verify_step(&mut self, runs: &[SpeculativeRun]) -> R<()> {
        let Some(state) = self.verify.as_ref() else {
            return Err(EngineError("verification is not enabled".into()));
        };
        let total: usize = runs.iter().map(|run| run.tokens.len()).sum();
        if runs.is_empty() || total == 0 || total > state.rows || total > self.limits.logit_rows() {
            return Err(EngineError(format!(
                "{total} rows do not fit a verify pass of at most {}",
                state.rows.min(self.limits.logit_rows())
            )));
        }
        let mut named = std::collections::BTreeSet::new();
        for run in runs {
            if run.tokens.is_empty() || run.tokens.len() > VERIFY_MAX_TOKENS {
                return Err(EngineError(format!(
                    "a run of 1 to {VERIFY_MAX_TOKENS} tokens"
                )));
            }
            if run.slot as usize >= self.limits.seats {
                return Err(EngineError(format!(
                    "seat {} is outside the engine's",
                    run.slot
                )));
            }
            if !named.insert(run.slot) || state.pending.contains_key(&run.slot) {
                return Err(EngineError(format!(
                    "seat {} is named twice or already pending",
                    run.slot
                )));
            }
        }
        let used = |set: usize| state.pending.values().any(|p| p.set == set);
        let set = (0..VERIFY_SAVED_SETS)
            .find(|&set| !used(set))
            .ok_or_else(|| EngineError("two verify passes are still pending".into()))?;
        // the shadows by count: every run of more than one row holds one at the pass's end
        let long: Vec<usize> = runs
            .iter()
            .filter(|run| run.tokens.len() > 1)
            .map(|run| run.slot as usize)
            .collect();
        let new_shadows = long
            .iter()
            .filter(|&&slot| self.shadow_held(slot).is_none())
            .count();
        if self.shadows_held() + new_shadows > state.lanes {
            return Err(EngineError("no free verification lane".into()));
        }
        let rows: Vec<StepRow> = runs
            .iter()
            .flat_map(|run| {
                run.tokens
                    .iter()
                    .zip(run.first..)
                    .map(|(&token, position)| StepRow {
                        slot: run.slot,
                        token,
                        position,
                    })
            })
            .collect();
        let positions = (self.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize) as u32;
        for row in &rows {
            if row.position >= positions || row.token >= self.shape.engine.vocabulary {
                return Err(EngineError(format!(
                    "seat {}'s row at position {} (token {}) is past the engine's positions or vocabulary",
                    row.slot, row.position, row.token
                )));
            }
        }
        self.admit_blocks(&rows)?;
        let table_bytes = self.side_rows_of(&rows)?;
        let seats: Vec<usize> = runs.iter().map(|run| run.slot as usize).collect();
        if self.pages_missing(&seats) > self.free_pages() || new_shadows > self.free_shadows() {
            return Err(EngineError(NO_STATE_PAGE.into()));
        }
        // a cut prompt pass walking a run's seat is given up (ABI 80), its shadow back before a run takes one
        self.drop_cut_naming(seats.iter().copied());
        // the pages and shadows, taken now (admitted above)
        let mut entries = Vec::with_capacity(runs.len());
        let mut pending = Vec::with_capacity(long.len());
        let mut taken_now = Vec::with_capacity(long.len());
        let mut start = 0_u32;
        for run in runs {
            let page = self.page_for(run.slot as usize)?;
            let len = run.tokens.len() as u32;
            let out = if len == 1 {
                page
            } else {
                pending.push((
                    run.slot,
                    Pending {
                        first: run.first,
                        set,
                        start,
                        len,
                    },
                ));
                // a shadow refused for room gives back those this word took before it, so a refusal has no effect
                let held = self.shadow_held(run.slot as usize).is_some();
                match self.shadow_for(run.slot as usize) {
                    Ok(shadow) => {
                        if !held {
                            taken_now.push(run.slot as usize);
                        }
                        shadow
                    }
                    Err(error) => {
                        for slot in &taken_now {
                            self.give_shadow_back(*slot);
                        }
                        return Err(error);
                    }
                }
            };
            entries.push((page, out, start, len));
            start += len;
        }
        // the rows, the decode reach's table and the runs
        self.put_rows(&rows, &table_bytes)?;
        let max_blocks = self.limits.max_blocks;
        let reached = rows
            .iter()
            .map(|row| (row.position / CUDA_POOL_BLOCK_POSITIONS) as usize + 1)
            .max()
            .unwrap_or(1)
            .min(max_blocks);
        let reach = super::graph::decode_reach(reached, max_blocks);
        self.put_table(&rows, reach)?;
        self.verify_arrays()?.write(&entries)?;
        let lengths: Vec<u32> = runs.iter().map(|run| run.tokens.len() as u32).collect();
        let groups = RunGroup::of(&lengths);
        let key = super::graph::verify_graph_key(set, &groups);
        let shape = PassShape::verify(
            rows.iter().map(|row| row.position).collect(),
            reach as u32,
            VerifyPass {
                set,
                runs: runs.len() as u32,
                groups,
            },
        );
        self.drafter_before_pass(&rows, false)?;
        // a verify pass whose runs are of one length replays its recorded graph (`stream::graph`)
        self.launch_verify(&shape, key)?;
        self.stream.synchronize().map_err(fail)?;
        self.last_per_seat = 1;
        self.last_seats = rows.len();
        if let Some(state) = self.verify.as_mut() {
            state.pending.extend(pending);
        }
        // the drafter appends every verify row behind the pass and keeps of each run what its commit keeps
        self.drafter_follow(&rows, false)
    }

    /// Whether a verify run waits for its commit.
    pub(crate) fn verify_pending(&self) -> bool {
        self.verify.as_ref().is_some_and(|v| !v.pending.is_empty())
    }

    /// The shadows free by count.
    fn free_shadows(&self) -> usize {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free_shadows()
    }

    /// **Keeps `kept` rows of each named pending run** (`kept <= len`): the seat's page becomes the page after those rows,
    /// the shadow adopted where the whole run is kept and the ring stands whole in it, else the kept rows replayed from
    /// the saved set onto the page; the shadow goes back. A seat that is not pending (a run of one row) is refused before
    /// any effect.
    ///
    /// # Errors
    /// Verification not enabled, a seat not pending or named twice, `kept` past its run, or a driver refusal.
    pub(crate) fn commit_verified(&mut self, commits: &[(u32, usize)]) -> R<()> {
        let state = self
            .verify
            .as_ref()
            .ok_or_else(|| EngineError("verification is not enabled".into()))?;
        let mut seen = std::collections::BTreeSet::new();
        for &(slot, kept) in commits {
            let pending = state
                .pending
                .get(&slot)
                .ok_or_else(|| EngineError(format!("seat {slot} has no pending run")))?;
            if kept > pending.len as usize || !seen.insert(slot) {
                return Err(EngineError(format!(
                    "seat {slot} keeps {kept} of {} or is named twice",
                    pending.len
                )));
            }
        }
        // each set's replays: `(slot, page, pending, kept)`
        let mut replays: [Vec<(u32, u32, Pending, u32)>; VERIFY_SAVED_SETS] = Default::default();
        let mut adopted = Vec::new();
        for &(slot, kept) in commits {
            let pending = state.pending[&slot];
            let kept = kept as u32;
            if kept == 0 {
                continue;
            }
            if kept == pending.len && ring_whole_in_shadow(pending.first, pending.len) {
                adopted.push(slot);
            } else {
                let page = self
                    .page_held(slot as usize)
                    .ok_or_else(|| EngineError(format!("seat {slot} holds no page")))?;
                replays[pending.set].push((slot, page, pending, kept));
            }
        }
        for (set, runs) in replays.iter().enumerate() {
            if !runs.is_empty() {
                self.replay(set, runs)?;
            }
        }
        {
            let mut pages = self
                .state_pages
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            for &slot in &adopted {
                pages.adopt_shadow(slot as usize);
            }
            for &(slot, _) in commits {
                pages.give_back_shadow(slot as usize);
            }
        }
        if let Some(state) = self.verify.as_mut() {
            for &(slot, _) in commits {
                state.pending.remove(&slot);
            }
        }
        Ok(())
    }

    /// **Drops seat `slot`'s pending run** without keeping any of it: the seat's page is as it was before the run, its
    /// shadow goes back.
    pub(crate) fn cancel_verify(&mut self, slot: u32) {
        if let Some(state) = self.verify.as_mut()
            && state.pending.remove(&slot).is_some()
        {
            self.give_shadow_back(slot as usize);
        }
    }

    /// **The replay of saved set `set`'s kept rows onto their seats' pages** (`runs`: `(slot, page, pending, kept)`): each
    /// GDN layer's convolution and delta rule and the n-gram convolution over the kept rows with one page on both sides
    /// (a decode step's operations row by row), each QSA layer's ring written by its seat's kept rows. Waited for.
    fn replay(&self, set: usize, runs: &[(u32, u32, Pending, u32)]) -> R<()> {
        let state = self.verify.as_ref().ok_or("verification state")?;
        let saved = state.sets.get(set).ok_or("a saved set past the engine's")?;
        let arrays = &state.replay;
        let entries: Vec<(u32, u32, u32, u32)> = runs
            .iter()
            .map(|&(_, page, pending, kept)| (page, page, pending.start, kept))
            .collect();
        arrays.write(&entries)?;
        put_words(
            &state.ring_pages,
            &le_words(runs.iter().map(|&(_, page, _, _)| page)),
        )?;
        put_words(
            &state.ring_pos,
            &le_words(
                runs.iter()
                    .flat_map(|&(_, _, pending, kept)| pending.first..pending.first + kept),
            ),
        )?;
        let count = runs.len() as u32;
        let b = &self.buffers;
        let st = Some(&self.stream);
        let index_width = self.shape.index_width as usize * 4;
        let (mut gdn_at, mut qsa_at) = (0, 0);
        for (index, layer) in self.layers.iter().enumerate() {
            if index == self.shape.table_layer {
                // the n-gram history from the saved normed rows; the stream and gated rows it adds into are scratch
                let g = self
                    .ngram
                    .as_ref()
                    .ok_or("the n-gram layer is another stage's")?;
                let channels = self.shape.stream_width();
                let c = stream_ngram::conv_launch_config(count, channels)
                    .ok_or("n-gram conv launch")?;
                self.kernels.ngram_conv.launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(&b.gated),
                        Arg::Ptr(&saved.normed),
                        Arg::Ptr(&b.stream),
                        Arg::Ptr(&g.history),
                        Arg::Ptr(&g.history),
                        Arg::Ptr(&arrays.slots_in),
                        Arg::Ptr(&arrays.slots_out),
                        Arg::Ptr(&arrays.starts),
                        Arg::Ptr(&arrays.counts),
                        Arg::Ptr(&g.conv),
                        Arg::U32(channels),
                    ],
                    st,
                )?;
            }
            match &layer.mixer {
                StreamMixer::Gdn(gdn) => {
                    self.gdn_replay(gdn, saved, gdn_at, arrays, count)?;
                    gdn_at += 1;
                }
                StreamMixer::Qsa(qsa) => {
                    let ik = saved
                        .ik
                        .get(qsa_at)
                        .ok_or("a QSA layer past the saved set")?;
                    let mut at = 0;
                    for (entry, &(_, _, pending, kept)) in runs.iter().enumerate() {
                        let keys = ik
                            .view(
                                pending.start as usize * index_width,
                                kept as usize * index_width,
                            )
                            .map_err(fail)?;
                        let pos = state
                            .ring_pos
                            .view(at * 4, kept as usize * 4)
                            .map_err(fail)?;
                        let page = state.ring_pages.view(entry * 4, 4).map_err(fail)?;
                        let c = stream_qsa::ring_launch_config(1).ok_or("indexer ring launch")?;
                        self.kernels.index_ring.launch(
                            c.grid,
                            c.block,
                            c.dynamic_shared_bytes,
                            &[
                                Arg::View(&keys),
                                Arg::View(&pos),
                                Arg::View(&page),
                                Arg::Ptr(&qsa.index_ring),
                                Arg::U32(kept),
                            ],
                            st,
                        )?;
                        at += kept as usize;
                    }
                    qsa_at += 1;
                }
            }
        }
        self.stream.synchronize().map_err(fail)
    }
}
