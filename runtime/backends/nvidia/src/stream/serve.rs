// =============================================================================
// File: stream/serve.rs
// Description: The serving step logic's engine calls (`plugin::StepEngine`) on the `Stream` engine: the step and prompt
//              words over its pass, the logits and the picks of each seat's last row, the seats' recurrent pages as
//              snapshot pages (every GDN layer's state and window, the n-gram layer's convolution history), the
//              seats' pages taken and given back, the host's staged side rows (ABI 78), and under the one byte budget the
//              pool device the shared manager backs the pool through and the pages as records of `P`; verification
//              (group 22) and the shared DFlash 2 drafter's words (`dflash.rs`). A host store granted at the seal
//              (role 19) takes the shared room road's spills; there is no key/value image.
// Example: let served = ServedModel::new(NvidiaResidentEngine::Stream(Box::new(engine)), &shape, &limits)?;
// =============================================================================

use super::NvidiaStreamEngine;
use super::step::RoutedStreamPass;
use crate::dense::LayeredDrafter;
use crate::driver::{Event, PinnedBuffer, PinnedPageMaker};
use crate::engine::{EngineError, SpeculativeRun, StepRow, fail};
use crate::plugin::StepEngine;
use crate::plugin::serving::SnapshotCopy;
use std::sync::Arc;
use tenta_execution_artifact::DFlashShape;

/// **The way of a snapshot page's copy** ([`NvidiaStreamEngine::queue_page`]).
#[derive(Clone, Copy)]
pub(super) enum PageWay {
    /// The seat's page into the host's.
    Out,
    /// The host's page into the seat's.
    In,
}

/// The refusal of a word the stream engine has no part for yet.
fn stream_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for the stream engine"))
}

impl NvidiaStreamEngine {
    /// **Seat `slot`'s snapshot page**: its card page's parts in [`Self::page_parts`]' order. A seat that holds no page
    /// answers zeros.
    fn snapshot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        self.stream.synchronize().map_err(fail)?;
        let page = self.page_held(slot);
        let mut out = Vec::with_capacity(self.snapshot_bytes() as usize);
        for (buffer, bytes) in self.page_parts() {
            let at = out.len();
            out.resize(at + bytes, 0);
            if let Some(page) = page {
                buffer
                    .view(page as usize * bytes, bytes)
                    .and_then(|view| view.read(&mut out[at..]))
                    .map_err(fail)?;
            }
        }
        debug_assert_eq!(out.len() as u64, self.snapshot_bytes());
        Ok(out)
    }

    /// **Seat `slot` restored from `page`** ([`Self::snapshot`]'s bytes), its page taken where it holds none.
    fn restore(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        if page.len() as u64 != self.snapshot_bytes() {
            return Err(EngineError(format!(
                "a snapshot page of {} bytes; the stream engine's are {}",
                page.len(),
                self.snapshot_bytes()
            )));
        }
        let card = page;
        let held = self.page_for(slot)?;
        self.stream.synchronize().map_err(fail)?;
        let mut at = 0;
        for (buffer, bytes) in self.page_parts() {
            buffer
                .view(held as usize * bytes, bytes)
                .and_then(|view| view.write(&card[at..at + bytes]))
                .map_err(fail)?;
            at += bytes;
        }
        Ok(())
    }

    /// The card ranges of page `page`, `(address, bytes)` a part in the snapshot's order.
    fn page_spots(&self, page: u32) -> Vec<(u64, u64)> {
        self.page_parts()
            .into_iter()
            .map(|(buffer, bytes)| {
                (
                    buffer.address() + u64::from(page) * bytes as u64,
                    bytes as u64,
                )
            })
            .collect()
    }

    /// What allocates page-locked host pages of `bytes` on this engine's card, from any thread.
    pub(super) fn page_maker(&self, bytes: u64) -> Result<PinnedPageMaker, EngineError> {
        let bytes =
            usize::try_from(bytes).map_err(|_| EngineError("a snapshot page's bytes".into()))?;
        Ok(self._card.pinned_page_maker(bytes))
    }

    /// **[`Self::snapshot`] or [`Self::restore`] of seat `slot` without waiting**: the same parts in the same order, between
    /// the seat's page and `host` from byte `offset` on (a span's stage has its part of the page there), on the engine's
    /// own stream, and the event recorded after them. The passes queued before this call run before the copies and those
    /// queued after it run after them, so a page read is the state at this call and a page written is what the next pass
    /// reads. On a failure the stream is drained first, so no copy is left running.
    ///
    /// Read synchronously, the page of Qwen4-35B-A3B (35,704,832 bytes) held the driver's thread 25 to 27 ms a published
    /// prompt on an RTX 3090 (`evidence/TF-P02-140/nvidia-publication-without-waiting-20261225.md`).
    ///
    /// # Errors
    /// A seat outside the engine's, a page that does not fit `host` at `offset` or a driver refusal.
    pub(super) fn queue_page(
        &self,
        slot: usize,
        way: PageWay,
        host: &PinnedBuffer,
        offset: usize,
    ) -> Result<Event, EngineError> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        if (offset as u64)
            .checked_add(self.snapshot_bytes())
            .is_none_or(|end| end > host.len() as u64)
        {
            return Err(EngineError(
                "the snapshot page does not fit the pinned buffer at its offset".into(),
            ));
        }
        let held = self.page_for(slot)? as usize;
        let queued = (|| {
            let mut at = offset;
            for (buffer, bytes) in self.page_parts() {
                let part = buffer.view(held * bytes, bytes).map_err(fail)?;
                match way {
                    PageWay::Out => part.read_async(host, at, &self.stream),
                    PageWay::In => part.write_async(host, at, &self.stream),
                }
                .map_err(fail)?;
                at += bytes;
            }
            let event = self._card.create_event().map_err(fail)?;
            event.record(Some(&self.stream)).map_err(fail)?;
            Ok(event)
        })();
        if queued.is_err() {
            let _ = self.stream.synchronize();
        }
        queued
    }
}

impl StepEngine for NvidiaStreamEngine {
    /// The seat's block-table row, kept on the host and written with each pass's rows; under the one budget the blocks it
    /// names past the mapped frontier mapped first (the shared manager backs them before, so this maps nothing then).
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        let width = self.limits.max_blocks;
        if slot >= self.limits.seats || row.len() > width {
            return Err(EngineError(format!(
                "a table row of {} blocks for seat {slot}; the engine holds {} seats of {width}",
                row.len(),
                self.limits.seats
            )));
        }
        self.map_pool_for(row)?;
        self.write_table_row(slot, row)
    }

    /// The seat's page zeroed: a step from position zero starts a new sequence. A prompt pass cut past position zero
    /// that walks the seat is given up (ABI 80); a cut from zero walked a zeroed record and goes on.
    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        // a reset gives up a cut that walks the seat (a truncation to zero, a restart): its call starts again
        self.drop_cut_naming([slot]);
        self.stream.synchronize().map_err(fail)?;
        self.reset(slot)
    }

    /// The seat's page given back (zeroed when it is next taken), a cut walking it given up.
    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.drop_cut_naming([slot]);
        self.stream.synchronize().map_err(fail)?;
        // a run still pending is dropped, its shadow back
        NvidiaStreamEngine::cancel_verify(self, slot as u32);
        self.release(slot)
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        self.page_for(slot).map(|_| ())
    }

    fn stage_side_rows(
        &mut self,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> Result<(), EngineError> {
        NvidiaStreamEngine::stage_side_rows(self, rows)
    }

    fn chain_supported(&self) -> bool {
        self.chains()
    }

    fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        self.chain_drains(rows)
    }

    fn draws_chained(&self) -> bool {
        true
    }

    fn submit_picks(
        &mut self,
        rows: &[StepRow],
        chain: Option<crate::engine::ChainPlan>,
        draws: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
        slot: usize,
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        self.chain_submit(rows, chain.as_ref(), draws, slot)
    }

    fn collect_picks(
        &self,
        flight: &crate::engine::CardStepFlight,
        slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        self.chain_collect(flight, slot)
    }

    fn step_done(&self, flight: &crate::engine::CardStepFlight) -> Result<bool, EngineError> {
        flight.is_complete().map_err(crate::engine::fail)
    }

    fn reads_side_rows(&self) -> bool {
        true
    }

    fn chains_behind(&self, rows: &[StepRow]) -> bool {
        NvidiaStreamEngine::chains_behind(self, rows)
    }

    fn release_rows_behind(&mut self) {
        self.release_waiting_round();
    }

    fn stage_side_rows_behind(
        &mut self,
        keys: &[Option<tenta_device::plugin::repr::SideRowKey>],
        rows: Option<&tenta_device::plugin::repr::StepSideRows>,
    ) -> Result<(), EngineError> {
        self.chain_stage_behind(keys, rows)
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.pages_missing(seats)
    }

    fn state_pages_free(&self) -> usize {
        self.free_pages()
    }

    fn state_pages_spare(&self) -> usize {
        self.spare_pages()
    }

    fn state_page_bytes(&self) -> u64 {
        self.snapshot_bytes()
    }

    fn state_records_still_wanted(&self, promised: &[usize]) -> u64 {
        self.records_still_wanted(promised)
    }

    /// The page arenas' mapped bytes: the one budget's records of `P` beside the blocks (zero outside it).
    /// The state pages mapped, the indexer lanes (mapped whole, outside a block's price) and the staging windows mapped.
    fn stored_lane_hold(&self) -> Option<(u64, usize, usize)> {
        Self::stored_lane_hold(self)
    }

    fn hold_store_lanes(
        &mut self,
        slots: usize,
        quiet: bool,
        extent: usize,
        next_id: &mut dyn FnMut() -> u64,
    ) -> Result<u64, EngineError> {
        Self::hold_store_lanes(self, slots, quiet, extent, next_id)
    }

    fn drop_store_lanes(&mut self) -> Result<(), EngineError> {
        Self::drop_store_lanes(self)
    }

    fn one_budget_state_mapped(&self) -> u64 {
        self.pages_mapped_bytes()
            + self.lanes_mapped_bytes()
            + self
                .kv
                .staged_windows()
                .map_or(0, |windows| windows.mapped_bytes())
    }

    /// **A block of the seat pool over the extents' arenas**: each QSA layer's key and value halves, the extents' bytes
    /// over their blocks. The indexer lanes are mapped whole at the start (`pool::lane_arena`) and counted with the state's
    /// records (`one_budget_state_mapped`), not in a block's price.
    fn pool_block_bytes(&self) -> Option<u64> {
        use crate::engine::pool_device::PoolEngine as _;
        let arenas = 2 * self.shape.stage_attention_layers();
        Some(
            (0..arenas)
                .map(|arena| self.arena_block_size(arena) as u64)
                .sum(),
        )
    }

    fn pool_mapped_blocks(&self) -> usize {
        self.pool_frontier
    }

    /// **This engine as the shared pool manager's device** (ADR-0069): its pools in extents and its indexer lanes mapped
    /// whole beside them, no scratch block, and its host store where the seal granted one.
    fn pool_device(
        &mut self,
        in_flight: tenta_pool_runtime::InFlight,
    ) -> crate::plugin::ServedPoolDevice<'_> {
        crate::plugin::ServedPoolDevice::Stream(crate::engine::pool_device::NvidiaPoolDevice::over(
            self, in_flight,
        ))
    }

    /// How the pool is backed in extents of the one byte budget (its card blocks alone), `None` for a fixed pool.
    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        crate::engine::pool_device::pool_extents_for(self)
    }

    /// The key and value pools' mapped bytes (the indexer lanes are the state's, `one_budget_state_mapped`).
    fn pool_mapped_bytes(&self, _block_bytes: u64) -> u64 {
        NvidiaStreamEngine::pool_mapped_bytes(self)
    }

    fn card_free_now(&self) -> Option<u64> {
        self._card.reported_free().ok()
    }

    fn trim_state_pages(&self) -> crate::plugin::error::NvidiaResult<usize> {
        self.trim_pages()
            .map_err(crate::plugin::engine_failed("engine-trim-state-pages"))
    }

    fn one_budget_fixed_slack(&self) -> u64 {
        self.fixed_slack()
    }

    /// The seat's page and its verify shadow where it holds them (the one budget's records of a seat; zero outside it).
    fn seat_record_bytes(&self, slot: usize) -> u64 {
        if !self.is_one_budget() {
            return 0;
        }
        let held = usize::from(self.page_held(slot).is_some())
            + usize::from(self.shadow_held(slot).is_some());
        held as u64 * self.snapshot_bytes()
    }

    fn next_state_page_map_bytes(&self) -> u64 {
        self.next_page_map_bytes()
    }

    fn verify_shadows_missing(&self, seats: &[usize]) -> usize {
        seats
            .iter()
            .filter(|&&seat| self.shadow_held(seat).is_none())
            .count()
    }

    fn cut_map_bytes(&self, seats: &[usize]) -> u64 {
        match StepEngine::verify_shadows_missing(self, seats) {
            pages if pages > 0 && self.cuts_prompt_passes() => {
                self.takes_map_bytes(pages + StepEngine::state_pages_missing(self, seats))
            }
            _ => 0,
        }
    }

    fn state_takes_map_bytes(&self, takes: usize) -> u64 {
        self.takes_map_bytes(takes)
    }

    fn state_verify_records_of(&self, promised: &[usize], seat: usize) -> u64 {
        self.verify_records_of(promised, seat)
    }

    fn state_draft(&self, seat: usize, drafts: bool) {
        self.draft_state(seat, drafts);
    }

    fn state_drafts(&self, seat: usize) -> bool {
        self.state_drafts_of(seat)
    }

    /// **Charges the engine's maps to its card's ledger** under `p` (the one budget); `None` outside it.
    fn join_device_ledger(
        &mut self,
        p: u64,
    ) -> crate::plugin::error::NvidiaResult<
        Option<std::sync::Arc<tenta_cache::device_ledger::Account>>,
    > {
        let granule = self.growable_granule_bytes();
        if granule == 0 {
            return Ok(None);
        }
        let account = std::sync::Arc::new(self._card.ledger().account(p, granule).map_err(
            |mismatch| crate::plugin::error::NvidiaRefusal::NotComputed(mismatch.to_string()),
        )?);
        self.attach_ledger(&account)
            .map_err(crate::plugin::engine_failed("engine-attach-ledger"))?;
        Ok(Some(account))
    }

    /// The chunk run's pass scratch: the wide words' bytes past the floor, whatever words the seat pool offers (a chunk
    /// run, not a seating, takes the record).
    fn pass_scratch_words(&self, _words: &[usize]) -> Option<tenta_pool_runtime::PassScratchWords> {
        NvidiaStreamEngine::pass_scratch_words(self)
    }

    fn pass_scratch_mapped(&self) -> u64 {
        self.tails.mapped_past_the_floor()
    }

    fn map_pass_scratch(&mut self, rows: usize) -> Result<bool, EngineError> {
        self.tails.map_to(rows)
    }

    fn zero_pass_scratch(&self) -> Result<(), EngineError> {
        self.tails.zero_past_the_floor()
    }

    fn unmap_pass_scratch(&mut self) -> Result<u64, EngineError> {
        self.tails.unmap_to_the_floor()
    }

    fn wide_pass_rows(&self) -> Option<usize> {
        Some(NvidiaStreamEngine::wide_pass_rows(self))
    }

    /// The staging windows of a whole history (`engine::staged_reads`): every block of the reach, a side and a lane a
    /// slot, whatever the cut (one window, no split records).
    fn staging_windows_bytes(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> u64 {
        self.kv
            .staged_windows()
            .map_or(0, |windows| windows.bytes(reach, cut))
    }

    fn staging_windows_reach(&self, promised: usize, through: usize) -> usize {
        self.kv
            .staged_windows()
            .map_or(promised, |windows| windows.reach_for(promised, through))
    }

    fn staging_windows_hold(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> bool {
        self.kv
            .staged_windows()
            .is_some_and(|windows| windows.holds(reach, cut))
    }

    fn staging_windows_mapped(&self) -> u64 {
        self.kv
            .staged_windows()
            .map_or(0, |windows| windows.mapped_bytes())
    }

    fn map_staging_windows(
        &mut self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> Result<bool, EngineError> {
        match self.kv.staged_windows_mut() {
            Some(windows) => windows.map(reach, cut),
            None => Ok(false),
        }
    }

    fn unmap_staging_windows(&mut self) -> Result<u64, EngineError> {
        self.staged_for = None;
        match self.kv.staged_windows_mut() {
            Some(windows) => windows.unmap(),
            None => Ok(0),
        }
    }

    fn step_wide(
        &mut self,
        rows: &[StepRow],
        pieces: &[usize],
        headless: bool,
    ) -> Result<(), EngineError> {
        self.wide_pass(rows, pieces, !headless)
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: false,
                head: true,
            },
        )
    }

    /// A prompt word runs the prompt delta rule, one row a seat included; a headless chunk computes no logits.
    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: true,
                head: !headless,
            },
        )
    }

    fn walks_a_cut(&self, seat: usize) -> bool {
        NvidiaStreamEngine::walks_a_cut(self, seat)
    }

    fn cut_pass_rows(&self, seat: usize) -> Option<usize> {
        Some(self.cut_rows_of(seat))
    }

    /// A pool of one lane only: the cut walks the seat's page in a verify shadow page.
    fn cuts_prompt_passes(&self, ring_lanes: bool) -> bool {
        !ring_lanes && NvidiaStreamEngine::cuts_prompt_passes(self)
    }

    fn step_prompt_cut(
        &mut self,
        rows: &[StepRow],
        pass_rows: usize,
        headless: bool,
        budget: std::time::Duration,
    ) -> Result<bool, EngineError> {
        self.prompt_pass_cut(rows, pass_rows, !headless, budget)
            .map(|step| step == super::cut::CutStep::Cut)
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            RoutedStreamPass {
                prompt: per_seat > 1,
                head: false,
            },
        )
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        let group = tenta_schedule::DELTA_GROUP_TOKENS as u32;
        match firsts.iter().find(|first| !first.is_multiple_of(group)) {
            None => Ok(()),
            Some(first) => Err(EngineError(format!(
                "group-origin: a prompt run of a recurrent model starts at position {first}, not a multiple of \
                 {group}"
            ))),
        }
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        self.logits_of(row)
    }

    /// The decode graphs of 1 to `rows` rows recorded at the seal (`graph.rs`), at most `SLICED_DECODE_ROWS`.
    fn record_decode_graphs(&mut self, rows: usize) -> Result<usize, EngineError> {
        NvidiaStreamEngine::record_decode_graphs(self, rows)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.greedy(rows).map(Some)
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.sampled(picks).map(Some)
    }

    fn snapshot_page_bytes(&self) -> u64 {
        self.snapshot_bytes()
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.snapshot(slot)
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        let page = self.snapshot(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| page.get(offset..end))
            .ok_or_else(|| EngineError("a window past the snapshot page".into()))?;
        window.copy_from_slice(part);
        Ok(())
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        // a record written over the seat gives up a cut walking it (ABI 80)
        self.drop_cut_naming([slot]);
        self.restore(slot, page)
    }

    fn snapshot_page_maker(&self) -> Result<Option<PinnedPageMaker>, EngineError> {
        self.page_maker(self.snapshot_bytes()).map(Some)
    }

    fn snapshot_slot_async(
        &self,
        slot: usize,
        into: &Arc<PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        self.queue_page(slot, PageWay::Out, into, 0)
            .map(|event| Some(SnapshotCopy::Card(event)))
    }

    fn restore_slot_async(
        &self,
        slot: usize,
        from: &Arc<PinnedBuffer>,
    ) -> Result<Option<SnapshotCopy>, EngineError> {
        // a record written over the seat gives up a cut walking it (ABI 80)
        self.drop_cut_naming([slot]);
        self.queue_page(slot, PageWay::In, from, 0)
            .map(|event| Some(SnapshotCopy::Card(event)))
    }

    /// None: the engine answers `defers_steps` false, so every step runs at its enqueue and none stays on the card.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    /// **Every QSA layer's keys of the blocks, then its values, then every layer's indexer lane of them**: a block's lane is
    /// written with its keys and read at every step past it, so an image without it would answer other tokens.
    fn kv_image_bytes(&self, blocks: usize) -> u64 {
        let layer = self.shape.kv_block_bytes() + self.shape.index_lane_bytes();
        blocks as u64 * self.shape.engine.attention_layers() as u64 * layer
    }

    /// One layer's keys and values of a block; the lanes past the layers are the resolve's own arenas
    /// ([`crate::engine::transfer::kv_pieces`]).
    fn kv_block_bytes(&self) -> (u64, u64) {
        (self.shape.kv_half_bytes(), self.shape.kv_half_bytes())
    }

    fn cached_layers(&self) -> usize {
        self.shape.engine.attention_layers()
    }

    /// The image's bytes read straight from the card's arenas, on one card under the one budget: a stage or a rank holds
    /// a part of every block and moves no image.
    fn export_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        if !self.is_one_budget() {
            return Err(stream_refuses(
                "a key/value export of a stage or a rank (it holds a part of every block)",
            ));
        }
        let limit = start
            .checked_add(window.len())
            .filter(|limit| *limit as u64 <= StepEngine::kv_image_bytes(self, blocks.len()))
            .ok_or_else(|| EngineError("a window past the key/value image".into()))?;
        if let Some(block) = blocks
            .iter()
            .find(|block| **block as usize >= self.limits.pool_blocks)
        {
            return Err(EngineError(format!(
                "pool block {block} is outside the card's {} blocks",
                self.limits.pool_blocks
            )));
        }
        use crate::engine::pool_device::PoolEngine as _;
        let mut at = 0;
        for (arena, buffer) in self.arena_buffers().into_iter().enumerate() {
            let one = self.arena_block_size(arena);
            for (first, count) in tenta_pool_runtime::transfer::block_runs(blocks) {
                let bytes = count * one;
                let (from, to) = (at.max(start), (at + bytes).min(limit));
                if from < to {
                    buffer
                        .view(first as usize * one + (from - at), to - from)
                        .and_then(|view| view.read(&mut window[from - start..to - start]))
                        .map_err(fail)?;
                }
                at += bytes;
            }
        }
        Ok(())
    }

    /// The card's transfer jobs lent for one word, on one card under the one budget.
    fn card_transfer(&mut self) -> Option<crate::engine::transfer::CardLender<'_>> {
        if !self.is_one_budget() {
            return None;
        }
        let resolve = crate::engine::pool_device::resolve_of(&*self);
        Some(crate::engine::transfer::CardLender {
            transfer: &mut self.transfer,
            card: &self._card,
            compute: &self.stream,
            resolve,
        })
    }

    /// The card ranges of the seat's page in the snapshot's order ([`NvidiaStreamEngine::page_parts`]).
    fn state_page_spots(&self, slot: usize) -> Option<Vec<(u64, u64)>> {
        self.page_held(slot).map(|page| self.page_spots(page))
    }

    /// The ranges of the page the seat takes for an image; a prompt pass cut that walks the seat is given up, as
    /// [`Self::restore_slot`] gives it up.
    fn take_state_page_spots(&self, slot: usize) -> Result<Vec<(u64, u64)>, EngineError> {
        self.drop_cut_naming([slot]);
        self.page_for(slot).map(|page| self.page_spots(page))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(EngineError(
            "a direct spill is a tensor group's road; the stream engine moves its blocks only through the shared room road"
                .into(),
        ))
    }

    /// **A host store's spills are the pool device's copies** (the shared room road): each spilled block's keys, values
    /// and indexer lanes, every arena of the device's geometry.
    fn spills_on_its_device(&self) -> bool {
        self.kv.streams()
    }

    /// **The store is read where it lies** ([`NvidiaStreamEngine::enable_store`]): no streaming ring, so the rings' room
    /// road asks nothing of it.
    fn reads_its_store_in_place(&self) -> bool {
        self.kv.reads_in_place()
    }

    /// The host store's registered bytes, its lanes with its keys and values (zero before the seal grants one).
    fn store_registered_bytes(&self) -> u64 {
        self.kv.host_bytes()
    }

    /// The saved sets and run arrays (`verify.rs`); the shadows are pages of the arenas the cut sized.
    fn enable_verify(&mut self, lanes: usize) -> Result<(), EngineError> {
        NvidiaStreamEngine::enable_verify(self, lanes)
    }

    /// A decode-class pass over the runs, the longer runs into their seats' shadows (`verify.rs`). The drafter notes where
    /// each run began, for its commit (a run of one row is committed by the host with no word to the engine).
    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        NvidiaStreamEngine::verify_step(self, runs)?;
        if let Some(drafter) = self.shared_drafter_mut() {
            for run in runs {
                if run.tokens.len() > 1 {
                    drafter.note_verify(run.slot as usize, run.first as usize);
                } else {
                    drafter.commit(run.slot as usize, 1);
                }
            }
        }
        Ok(())
    }

    /// The shadow adopted or the kept rows replayed (`verify.rs`); the drafter keeps each seat's context to what its
    /// commit kept.
    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
        NvidiaStreamEngine::commit_verified(self, commits)?;
        if let Some(drafter) = self.shared_drafter_mut() {
            for &(slot, kept) in commits {
                drafter.commit(slot as usize, kept);
            }
        }
        Ok(())
    }

    fn cancel_verify(&mut self, slot: u32) {
        NvidiaStreamEngine::cancel_verify(self, slot);
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.cancel(slot as usize);
        }
    }

    /// A seat's shadow page under the one budget (a record of `P`, taken at a verify and given back at its commit).
    fn one_budget_shadow_record(&self) -> u64 {
        self.shadow_record()
    }

    /// **A shared DFlash 2 drafter** (Qwen4's, `stream::dflash`) attaches as the program's child; any other is refused by
    /// name.
    fn attach_dflash(
        &mut self,
        shape: &DFlashShape,
        projections: tenta_execution_artifact::DFlashEncoding,
        image: &[u8],
    ) -> Result<(), EngineError> {
        crate::plugin::q8_projections_only(projections)?;
        self.attach_shared_drafter(shape, image)
    }

    fn detach_dflash(&mut self) {
        self.detach_shared_drafter();
    }

    fn dflash_chain_refusal(&self, slot: usize, position: usize) -> Option<&'static str> {
        self.shared_drafter()
            .and_then(|drafter| drafter.contexts().chain_refusal(slot, position, 0))
    }

    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        self.shared_drafter().is_some_and(|drafter| {
            let contexts = drafter.contexts();
            contexts.held(slot) == Some(positions) && contexts.window_opens(slot, positions)
        })
    }

    /// A block less its anchor.
    fn dflash_block(&self) -> usize {
        self.shared_drafter()
            .map_or(0, |drafter| drafter.shape().block_size - 1)
    }

    /// A seat attached to a prefix the drafter never saw: its context starts where the seat stands.
    fn dflash_start_at(&mut self, slot: usize, position: usize) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.start_at(slot, position);
        }
    }

    fn dflash_release(&mut self, slot: usize) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.release(slot);
        }
    }

    fn dflash_let_go(&mut self, slot: usize) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.let_go_for_good(slot);
        }
    }

    fn dflash_keep_fed(&mut self, slot: usize, on: bool) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.contexts_mut().keep_fed(slot, on);
        }
    }

    fn dflash_take_in(&mut self, slot: usize) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.take_in_let_go(slot);
        }
    }

    fn dflash_expect(&mut self, slot: usize, first: usize, tokens: &[u32], greedy: Option<&[u32]>) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter
                .contexts_mut()
                .expect_run(slot, first, tokens, greedy);
        }
    }

    fn dflash_expect_after(&mut self, slot: usize, position: usize, pick: u32) {
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter
                .contexts_mut()
                .expect_after_row(slot, position, pick);
        }
    }

    fn drafter_contexts_wanted(&self, promised: &[usize]) -> u64 {
        self.shared_drafter()
            .map_or(0, |drafter| drafter.record_bytes_wanted(promised))
    }

    fn back_drafter_contexts(&mut self, promised: &[usize]) -> bool {
        self.shared_drafter_mut()
            .is_none_or(|drafter| drafter.back_promised(promised))
    }

    fn drafter_leave_out(&mut self, seat: usize, out: bool) -> bool {
        self.shared_drafter_mut()
            .is_some_and(|drafter| drafter.leave_out(seat, out))
    }

    fn drafter_spare_context_bytes(&self) -> u64 {
        self.shared_drafter()
            .map_or(0, LayeredDrafter::spare_context_bytes)
    }

    /// The spare context extents given back, the waiting appends queued first (no extent an append will write is spare).
    fn give_back_drafter_contexts(&mut self) -> Result<u64, EngineError> {
        if self.drafter_spare_context_bytes() == 0 {
            return Ok(0);
        }
        let Self {
            drafter, stream, ..
        } = self;
        let Some(child) = drafter.as_deref_mut() else {
            return Ok(0);
        };
        child.drafter.queue_waiting(stream)?;
        let before = child.drafter.spare_context_bytes();
        child.drafter.give_back_spare_extents();
        Ok(before.saturating_sub(child.drafter.spare_context_bytes()))
    }

    /// The first ask of a round drafts every seat its last verify named, in passes of eight.
    fn dflash_drafts_one_seat_a_pass(&self) -> bool {
        false
    }

    fn dflash_draft(
        &mut self,
        seat: u32,
        anchor: u32,
        want: usize,
        held: &[usize],
    ) -> Result<Vec<u32>, EngineError> {
        let position = held
            .get(seat as usize)
            .copied()
            .ok_or_else(|| EngineError(format!("seat {seat} is outside the drafter's seats")))?;
        self.stream_draft(seat as usize, position, anchor, want)
    }
}
