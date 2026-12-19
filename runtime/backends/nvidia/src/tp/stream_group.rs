// =============================================================================
// File: stream_group.rs
// Description: The `Stream` engine as a tensor group (design A, ADR-0049 amendment of 2026-12-16): one rank engine a
//              card over its pieces by the shared rule (`stream::group::RankCut`), each mixer's and each routed block's
//              partial output all-reduced over the flag exchange, every pass run on every rank together; the head on
//              rank zero.
// Example: let group = TensorGroup::<NvidiaStreamEngine>::from_stream(&cards, &metadata, &shape, limits, ..)?;
// =============================================================================

//! **Every rank runs every pass.** A pass's rows are written to every rank (each embeds them on its own card from the
//! host's word table, every rank's n-gram layer reads the host's staged rows); each rank runs every layer, its mixer and
//! its routed block over its own heads, experts and shared rows, and meets the others at the exchange twice a layer.
//! Rank zero alone runs the final mix and the head, so a pick reads rank zero's logits. A seat's word (its table row,
//! its page, its reset) is every rank's; a snapshot is every rank's page in rank order.
//!
//! **What the group does not run yet, by name**: verification and a drafter, an image of a seat's blocks, a spill or a
//! host store, a chained round and a prompt pass cut by its layers; the group runs outside the one budget (a counted
//! exception, as the NVIDIA tensor group is).

use std::sync::Arc;

use tenta_device::plugin::repr::{SamplingParamsRepr, StepSideRows};
use tenta_execution_artifact::{DFlashShape, ResidentMetadata};

use super::{GroupRank, StopRecord, TensorGroup, card_name, exchange};
use crate::driver::Card;
use crate::emitter::kernels::recurrence::StateFormat;
use crate::engine::{EngineError, EngineLimits, EngineShape, SpeculativeRun, StepRow};
use crate::plugin::{StepEngine, WidePass};
use crate::stream::NvidiaStreamEngine;
use crate::stream::group::RankCut;
use crate::weight_fill::{Pull, Pulled};

type R<T> = Result<T, EngineError>;

/// **A rank's card finished and its exchange whole**: its stream synchronized, then its stop record read; a stopped
/// exchange is the rank's failure, by its record.
fn finished_whole(rank: &NvidiaStreamEngine) -> R<()> {
    rank.stream.synchronize().map_err(crate::engine::fail)?;
    match rank.exchange.borrow().as_ref() {
        Some(exchange) => exchange.check(),
        None => Ok(()),
    }
}

/// The refusal of a word the group has no part for.
fn group_refuses(what: &str) -> EngineError {
    EngineError(format!(
        "{what} is not built for the Stream engine's tensor group"
    ))
}

/// **The answer to every drafter word**: the group runs no verification yet, so no drafter attaches to it. The plan reads
/// the same words before it prices one ([`super::tensor_group_drafter_gap`]), so no start charges a rank for a drafter
/// this group never attaches.
pub(super) fn drafter_refused() -> EngineError {
    group_refuses("a drafter")
}

impl GroupRank for NvidiaStreamEngine {
    type Passes = ();

    fn rank_name(&self) -> String {
        card_name(&self._card)
    }

    fn drain(&self) -> R<()> {
        Ok(self._card.synchronize()?)
    }

    fn exchange_record(&self) -> Option<R<StopRecord>> {
        self.exchange
            .borrow()
            .as_ref()
            .map(|exchange| exchange.record())
    }
}

/// **The f32 elements one all-reduce of the group carries at most**: a wide pass's rows of the hidden width.
fn stream_exchange_capacity(shape: &EngineShape, limits: &EngineLimits) -> usize {
    let (_, wide) = crate::stream::wide_rows(limits);
    wide * shape.hidden as usize
}

/// **The card bytes a rank's exchange of a `qwen4-exp` group takes** (its flag group's areas at
/// [`stream_exchange_capacity`]), the exchange part of its placement.
pub(crate) fn stream_exchange_bytes(
    shape: &EngineShape,
    limits: &EngineLimits,
    ranks: usize,
) -> u64 {
    exchange::rank_bytes(stream_exchange_capacity(shape, limits), ranks)
}

impl TensorGroup<NvidiaStreamEngine> {
    /// **The group of a `qwen4-exp` model over `cards`** (rank `r` on `cards[r]`, 2 or 4 of them): each rank cut by
    /// [`RankCut::of`], its engine cut at its place and filled by `pull` (the rank's cut, a tensor's name and how it is
    /// pulled: the piece's bytes where the rank holds one, the record whole otherwise), its exchange attached and its wide
    /// rows mapped for good. The exchange carries the wire [`exchange::wire_for`] answers for `wanted`. Each rank's loaded
    /// figure is the bytes it pulled.
    ///
    /// # Errors
    /// What the rule refuses (by name), what a rank's engine refuses, or a driver refusal.
    pub(crate) fn from_stream(
        cards: &[Arc<Card>],
        metadata: &ResidentMetadata,
        engine: &EngineShape,
        (limits, state_format, kv_e4m3): (EngineLimits, StateFormat, bool),
        wanted: Option<exchange::ExchangeWire>,
        pull: &mut dyn FnMut(&RankCut, &str, Pull) -> R<Pulled>,
    ) -> R<Self> {
        let ranks = cards.len();
        let wire = exchange::wire_for(ranks, wanted);
        let exchanges =
            exchange::flag_group(cards, stream_exchange_capacity(engine, &limits), wire)?;
        let mut built = Vec::with_capacity(ranks);
        for (rank, (card, exchange)) in cards.iter().zip(exchanges).enumerate() {
            let cut = RankCut::of(metadata, engine, rank, ranks)?;
            let mut loaded = 0_u64;
            let mut engine = NvidiaStreamEngine::cut(
                card,
                metadata,
                engine,
                limits,
                state_format,
                (false, kv_e4m3),
                None,
                Some(&cut),
            )?
            .filled_with(&mut |name, wanted| {
                let pulled = pull(&cut, name, wanted)?;
                if let Pulled::Bytes(bytes) = &pulled {
                    loaded += bytes.len() as u64;
                }
                Ok(pulled)
            })?;
            *engine.exchange.borrow_mut() = Some(Box::new(exchange));
            let wide = engine.widest_word_rows();
            if !engine.tails.map_to(wide)? {
                return Err(EngineError(format!(
                    "rank {rank}'s card could not map its wide rows ({wide})"
                )));
            }
            built.push((engine, loaded));
        }
        Ok(Self::of(*engine, built, wire))
    }

    /// The rank that runs the head.
    fn head_rank(&self) -> &NvidiaStreamEngine {
        &self.ranks[0]
    }

    /// **A pass on every rank together** (`word` the one-card engine's on each), each rank's launches enqueued on its own
    /// worker, which then waits for its card and reads its exchange's stop record: the ranks meet at the exchange on their
    /// cards, and the call returns once every rank's pass finished whole. A rank whose exchange stopped (a wait past its
    /// bound, or another rank's) fails its call, and [`TensorGroup::together`] fences the group by name: a stopped
    /// exchange is never an answer, so no row, logit or state of a half reduction is read or committed.
    fn pass_together(
        &mut self,
        word: impl Fn(&mut NvidiaStreamEngine) -> R<()> + Send + Sync + 'static,
    ) -> R<()> {
        self.together(move |rank| {
            word(rank)?;
            finished_whole(rank)
        })
        .map(|_| ())
    }

    /// **A pass on every rank together, enqueued and not waited for** (a chunk run's passes but its last): the run's
    /// [`Self::settle`] reads every rank's stop record before the run answers.
    fn enqueue_together(
        &mut self,
        word: impl Fn(&mut NvidiaStreamEngine) -> R<()> + Send + Sync + 'static,
    ) -> R<()> {
        self.together(word).map(|_| ())
    }

    /// **Every rank's card finished and its exchange whole, read from the caller's thread** (before a pick or a logit
    /// row is read from rank zero): a stopped exchange fences the group, by the rank's own record.
    fn checked(&self) -> R<()> {
        self.live()?;
        for rank in &self.ranks {
            if let Err(why) = finished_whole(rank) {
                return Err(EngineError(self.fence.set(&why.0)));
            }
        }
        Ok(())
    }

    /// **Every rank's card finished and its exchange read** (before a pick reads rank zero's logits, and at a chunk run's
    /// end): a rank whose exchange stopped (a wait past its bound, or another rank's) fences the group, by name.
    fn settle(&mut self) -> R<()> {
        self.together(|rank| finished_whole(rank)).map(|_| ())
    }

    /// A seat's word on every rank, one after another (no rank meets another at the exchange).
    fn every(&self, word: impl Fn(&NvidiaStreamEngine) -> R<()>) -> R<()> {
        self.live()?;
        self.ranks.iter().try_for_each(word)
    }

    /// A seat's word on every rank that changes it.
    fn every_mut(&mut self, word: impl Fn(&mut NvidiaStreamEngine) -> R<()>) -> R<()> {
        self.live()?;
        self.ranks.iter_mut().try_for_each(word)
    }

    /// Each rank's engine, in rank order (a test reads them).
    pub(crate) fn rank_engines(&self) -> &[NvidiaStreamEngine] {
        &self.ranks
    }

    /// **The width every rank's attention accumulates in**, `None` where two ranks differ.
    pub(crate) fn stream_split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        let first = self.ranks.first()?.split_accumulate()?;
        self.ranks
            .iter()
            .all(|rank| rank.split_accumulate() == Some(first))
            .then_some(first)
    }
}

impl StepEngine for TensorGroup<NvidiaStreamEngine> {
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        self.every_mut(|rank| StepEngine::set_table_row(rank, slot, row))
    }

    fn reset_slot(&self, slot: usize) -> R<()> {
        self.every(|rank| StepEngine::reset_slot(rank, slot))
    }

    fn release_slot(&mut self, slot: usize) -> R<()> {
        self.every_mut(|rank| StepEngine::release_slot(rank, slot))
    }

    fn acquire_state(&self, slot: usize) -> R<()> {
        self.every(|rank| StepEngine::acquire_state(rank, slot))
    }

    /// Every rank's n-gram layer reads the host's staged rows.
    fn stage_side_rows(&mut self, rows: StepSideRows) -> R<()> {
        self.every_mut(|rank| StepEngine::stage_side_rows(rank, rows.clone()))
    }

    fn reads_side_rows(&self) -> bool {
        true
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.ranks
            .iter()
            .map(|rank| rank.pages_missing(seats))
            .max()
            .unwrap_or(0)
    }

    fn state_pages_free(&self) -> usize {
        self.ranks
            .iter()
            .map(NvidiaStreamEngine::free_pages)
            .min()
            .unwrap_or(0)
    }

    fn state_pages_spare(&self) -> usize {
        self.ranks
            .iter()
            .map(NvidiaStreamEngine::spare_pages)
            .min()
            .unwrap_or(0)
    }

    fn state_page_bytes(&self) -> u64 {
        self.snapshot_page_bytes()
    }

    /// A block of the one pool on every rank: its own key heads' keys and values and every QSA layer's indexer lane
    /// (whole on each rank, allocated beside its pools for every block,
    /// [`NvidiaStreamEngine::pool_block_bytes_with_lanes`]), so the pool's bytes are the ranks' sum.
    fn pool_block_bytes(&self) -> Option<u64> {
        self.ranks
            .iter()
            .map(NvidiaStreamEngine::pool_block_bytes_with_lanes)
            .sum::<Option<u64>>()
    }

    /// The least wide pass any rank holds (each mapped its wide rows for good).
    fn wide_pass_rows(&self) -> Option<usize> {
        self.ranks
            .iter()
            .map(NvidiaStreamEngine::wide_pass_rows)
            .min()
    }

    fn runs_wide_runs(&self) -> bool {
        true
    }

    fn step_wide(&mut self, rows: &[StepRow], pieces: &[usize], headless: bool) -> R<()> {
        let (rows, pieces) = (rows.to_vec(), pieces.to_vec());
        self.pass_together(move |rank| StepEngine::step_wide(rank, &rows, &pieces, headless))
    }

    /// The run's passes enqueued on every rank, then every rank settled once: a stopped exchange anywhere in the run
    /// fences the group before the run answers.
    fn step_wide_run(&mut self, passes: &[WidePass<'_>]) -> R<()> {
        for pass in passes {
            let (rows, pieces, headless) =
                (pass.rows.to_vec(), pass.pieces.to_vec(), pass.headless);
            self.enqueue_together(move |rank| {
                StepEngine::step_wide(rank, &rows, &pieces, headless)
            })?;
        }
        self.settle()
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let rows = rows.to_vec();
        self.pass_together(move |rank| StepEngine::step(rank, &rows, per_seat))
    }

    fn step_prompt(&mut self, rows: &[StepRow], per_seat: usize, headless: bool) -> R<()> {
        let rows = rows.to_vec();
        self.pass_together(move |rank| StepEngine::step_prompt(rank, &rows, per_seat, headless))
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let rows = rows.to_vec();
        self.pass_together(move |rank| StepEngine::step_headless(rank, &rows, per_seat))
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> R<()> {
        StepEngine::admit_group_origin(self.head_rank(), firsts)
    }

    fn logits(&self, row: usize) -> R<Vec<f32>> {
        self.checked()?;
        self.head_rank().logits_of(row)
    }

    /// **Every rank's decode graphs recorded ahead of any step**, each on its rank's worker (a recording runs nothing, so
    /// no rank waits on another's exchange), as the hybrid group records its own: a rank's pass is its launches with its
    /// exchange's among them, whose arguments are fixed for a row count and whose epoch is a word of its own flag block
    /// (`tp::exchange`), so a replay launches what the plain pass does. Answers rank 0's count.
    fn record_decode_graphs(&mut self, rows: usize) -> R<usize> {
        self.together(move |rank| rank.record_decode_graphs(rows))
            .map(|counts| counts.first().copied().unwrap_or(0))
    }

    fn greedy_picks(&mut self, rows: usize) -> R<Option<Vec<[u32; 4]>>> {
        self.checked()?;
        self.head_rank().greedy(rows).map(Some)
    }

    fn sampled_picks(&mut self, picks: &[(u32, SamplingParamsRepr)]) -> R<Option<Vec<[u32; 4]>>> {
        self.checked()?;
        self.ranks[0].sampled(picks).map(Some)
    }

    /// A seat's snapshot: every rank's page, in rank order.
    fn snapshot_page_bytes(&self) -> u64 {
        self.ranks
            .iter()
            .map(NvidiaStreamEngine::snapshot_bytes)
            .sum()
    }

    fn snapshot_slot(&self, slot: usize) -> R<Vec<u8>> {
        self.live()?;
        let mut page = Vec::with_capacity(self.snapshot_page_bytes() as usize);
        for rank in &self.ranks {
            page.extend(StepEngine::snapshot_slot(rank, slot)?);
        }
        Ok(page)
    }

    fn snapshot_slot_window(&self, slot: usize, offset: usize, window: &mut [u8]) -> R<()> {
        let page = self.snapshot_slot(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| page.get(offset..end))
            .ok_or_else(|| EngineError("a window past the snapshot page".into()))?;
        window.copy_from_slice(part);
        Ok(())
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> R<()> {
        self.live()?;
        if page.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(format!(
                "a snapshot page of {} bytes; the group's are {}",
                page.len(),
                self.snapshot_page_bytes()
            )));
        }
        let mut at = 0;
        for rank in &self.ranks {
            let bytes = rank.snapshot_bytes() as usize;
            StepEngine::restore_slot(rank, slot, &page[at..at + bytes])?;
            at += bytes;
        }
        Ok(())
    }

    /// None: every step runs at its enqueue, as each rank's.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn kv_image_bytes(&self, _blocks: usize) -> u64 {
        0
    }

    fn export_blocks(&self, _blocks: &[u32], _start: usize, _window: &mut [u8]) -> R<()> {
        Err(group_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> R<()> {
        Err(group_refuses("a spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> R<()> {
        Err(group_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> R<()> {
        Err(group_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> R<()> {
        Err(group_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: tenta_execution_artifact::DFlashEncoding,
        _image: &[u8],
    ) -> R<()> {
        Err(drafter_refused())
    }

    fn detach_dflash(&mut self) {}

    fn dflash_can_draft(&self, _slot: usize, _positions: usize) -> bool {
        false
    }

    fn dflash_block(&self) -> usize {
        0
    }

    fn dflash_start_at(&mut self, _slot: usize, _position: usize) {}

    fn dflash_draft(
        &mut self,
        _seat: u32,
        _anchor: u32,
        _want: usize,
        _held: &[usize],
    ) -> R<Vec<u32>> {
        Err(drafter_refused())
    }
}
