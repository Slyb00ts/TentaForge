// =============================================================================
// File: dense_step.rs
// Description: The serving step logic's engine calls (`plugin::serving::StepEngine`) on the dense llama engine
//              (`dense::DenseEngine`): table rows, steps, logits and the key/value block images go to the engine;
//              it holds no recurrent state, so a seat's reset is a bounds check, its snapshot page is empty, a verify
//              pass is a decode step over the proposed rows, and only Gemma 4's program hosts a drafter (its DFlash
//              drafter, `dense_dflash.rs`).
// Example: let served = ServedModel::new(dense_engine, &shape, &limits)?;
// =============================================================================

//! **What a dense seat is.** Everything the engine keeps of a seat is its block-table row and the key/value blocks
//! the host maps into it, so a step from zero needs nothing zeroed and a snapshot page carries nothing: the page
//! answers are those of `Engine` with no delta layer (zero bytes, an empty page, any other page refused by size).
//! The key/value image is the one `Engine::export_blocks` writes, every layer's keys of the blocks then its values,
//! so a dense prefix crosses the host's tiers as a hybrid model's attention layers do.

use crate::dense::DenseEngine;
use crate::engine::{EngineError, SpeculativeRun, StepRow};
use crate::plugin::StepEngine;
use tenta_execution_artifact::{DFlashEncoding, DFlashShape};
use tenta_schedule::shared_kv::RowsRead;

impl StepEngine for DenseEngine {
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        Self::set_table_row(self, slot, row)
    }

    fn write_lane_origin(&mut self, region: usize, origin: u32) -> Result<(), EngineError> {
        Self::write_lane_origin(self, region, origin)
    }

    fn kv_lanes(&self) -> Option<&tenta_pool_runtime::KvLanes> {
        Self::kv_lanes(self)
    }

    fn table_block_positions(&self) -> usize {
        Self::table_block_positions(self)
    }

    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        self.check_seat(slot)
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        Self::step(self, rows, per_seat)
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        if headless {
            return StepEngine::step_headless(self, rows, per_seat);
        }
        Self::step_reading(self, rows, per_seat, RowsRead::Last)
    }

    /// A prompt chunk none of whose rows is read: the pass leaves out what only the head reads.
    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        Self::step_reading(self, rows, per_seat, RowsRead::None)
    }

    /// A kept pass on `seat` (ABI 80): its call goes on unprepared.
    fn walks_a_cut(&self, seat: usize) -> bool {
        self.cut_holds_seat(seat)
    }

    /// Gemma 4's program over a pool that streams no history; ring lanes are cut too.
    fn cuts_prompt_passes(&self, _ring_lanes: bool) -> bool {
        Self::cuts_prompt_passes(self)
    }

    /// Gemma 4's program cuts a lone prompt pass at a layer's end ([`DenseEngine::step_prompt_cut`]); a chunk wider than a
    /// pass runs its passes whole, as the uncut road does.
    fn step_prompt_cut(
        &mut self,
        rows: &[StepRow],
        pass_rows: usize,
        headless: bool,
        budget: std::time::Duration,
    ) -> Result<bool, EngineError> {
        if rows.len() > pass_rows {
            let passes = rows.len().div_ceil(pass_rows.max(1));
            for (at, pass) in rows.chunks(pass_rows.max(1)).enumerate() {
                StepEngine::step_prompt(self, pass, pass.len(), headless || at + 1 < passes)?;
            }
            return Ok(false);
        }
        let read = if headless {
            RowsRead::None
        } else {
            RowsRead::Last
        };
        Self::step_prompt_cut(self, rows, rows.len(), read, Some(budget)).map(|whole| !whole)
    }

    fn drop_prompt_cut(&mut self, slot: usize) {
        Self::drop_prompt_cut(self, slot);
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        Self::head_logits(self, row)
    }

    fn mixed_pass(&self) -> bool {
        Self::packs_prompt_runs(self)
    }

    fn step_runs(
        &mut self,
        runs: &[crate::engine::MixedRun<'_>],
        head_rows: &[u32],
    ) -> Result<(), EngineError> {
        Self::step_runs(self, runs, head_rows)
    }

    fn defers_steps(&self) -> bool {
        Self::defers_steps(self)
    }

    fn step_submit(
        &mut self,
        rows: &[StepRow],
    ) -> Result<crate::engine::CardStepFlight, EngineError> {
        Self::step_submit(self, rows)
    }

    fn step_done(&self, flight: &crate::engine::CardStepFlight) -> Result<bool, EngineError> {
        Self::step_done(self, flight)
    }

    fn step_collect(
        &mut self,
        flight: &crate::engine::CardStepFlight,
        into: &mut [&mut [f32]],
    ) -> Result<(), EngineError> {
        Self::step_collect(self, flight, into, crate::engine::LOGITS_COPY_THREADS)
    }

    fn chain_supported(&self) -> bool {
        Self::chain_supported(self)
    }

    fn chain_would_drain(&self, rows: &[StepRow]) -> bool {
        Self::chain_would_drain(self, rows)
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
        Self::submit_picks(
            self,
            rows,
            chain.map(|plan| (plan.previous_slot, plan.sources)),
            draws,
            slot,
        )
    }

    fn collect_picks(
        &self,
        flight: &crate::engine::CardStepFlight,
        slot: usize,
    ) -> Result<Vec<[u32; 4]>, EngineError> {
        Self::collect_picks(self, flight, slot)
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::head_picks(self, rows)
    }

    fn step_picks(&mut self, rows: &[StepRow]) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::step_picks(self, rows).map(Some)
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        Self::sampled_picks(self, picks).map(Some)
    }

    fn speculative_picks(
        &mut self,
        picks: &[crate::sampled_picker::JudgedRow],
    ) -> Result<Option<Vec<tenta_device::plugin::repr::SpeculativePickRepr>>, EngineError> {
        Self::speculative_picks(self, picks)
    }

    fn draft_under(
        &mut self,
        seat: usize,
        draw: Option<(usize, tenta_device::plugin::repr::SamplingParamsRepr)>,
    ) {
        self.layered_draft_under(seat, draw);
    }

    fn drawn_drafts(
        &self,
        walk: (usize, usize, u32),
        tokens: &[u32],
        out: &mut [tenta_device::plugin::repr::DraftProposalRepr],
    ) -> usize {
        self.layered_drawn(walk, tokens, out)
    }

    fn kv_e4m3(&self) -> bool {
        Self::kv_e4m3(self)
    }

    fn snapshot_page_bytes(&self) -> u64 {
        0
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        self.check_seat(slot)?;
        Ok(Vec::new())
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        self.check_seat(slot)?;
        crate::plugin::empty_page_window(offset, window)
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        self.check_seat(slot)?;
        if !page.is_empty() {
            return Err(EngineError("a snapshot page of another size".into()));
        }
        Ok(())
    }

    fn kv_image_bytes(&self, blocks: usize) -> u64 {
        Self::kv_image_bytes(self, blocks)
    }

    fn kv_block_bytes(&self) -> (u64, u64) {
        (self.pool_block_bytes(), self.pool_block_bytes())
    }

    fn cached_layers(&self) -> usize {
        Self::cached_layers(self)
    }

    fn export_blocks(
        &self,
        blocks: &[u32],
        start: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        Self::export_blocks(self, blocks, start, window)
    }

    /// **This engine as the shared pool manager's device** (ADR-0069): its growable pools in extents, no scratch block,
    /// and its host store where it streams; a pool backed in extents maps, trims and compacts through the shared roads
    /// alone, and a streamed pool spills into its store through them.
    fn pool_device(
        &mut self,
        in_flight: tenta_pool_runtime::InFlight,
    ) -> crate::plugin::ServedPoolDevice<'_> {
        crate::plugin::ServedPoolDevice::Dense(Self::pool_device(self, in_flight))
    }

    fn card_transfer(&mut self) -> Option<crate::engine::transfer::CardLender<'_>> {
        Some(Self::card_transfer(self))
    }

    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        Some(self.card().steps())
    }

    /// **How the pool is backed in extents of the one byte budget** (its card blocks alone), `None` for a fixed pool.
    fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        crate::engine::pool_device::pool_extents_for(self)
    }

    fn pool_mapped_blocks(&self) -> usize {
        Self::pool_mapped_blocks(self)
    }

    /// Placement reports include actual drafter backing alongside the
    /// target's blocks. Leave the block frontier and room decisions alone.
    fn pool_mapped_bytes(&self, block_bytes: u64) -> u64 {
        (self.pool_mapped_blocks() as u64)
            .saturating_mul(block_bytes)
            .saturating_add(self.layered_drafter_pool_mapped())
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(EngineError(
            "a direct spill is a tensor group's road; the dense engine moves its blocks only through the shared room road"
                .into(),
        ))
    }

    /// A streamed host store's spills, or the store that is the disk tier's ([`DenseEngine::store_is_the_tier`]).
    fn spills_on_its_device(&self) -> bool {
        self.kv_stream().streams() || Self::store_is_the_tier(self)
    }

    /// The store the dense engine opens as the key/value disk tier on a one-memory card with no host store (one depth,
    /// `engine::tier_store`, the hybrid engine's body).
    fn one_depth(&self) -> Result<Option<crate::engine::tier_store::OneDepth>, EngineError> {
        Self::one_depth(self)
    }

    fn open_store_as_the_tier(
        &mut self,
        table: &tenta_cache::BlockTable,
        ask: &tenta_pool_runtime::deep_queue::DiskStoreAsk,
        ring_most: u32,
    ) -> Result<(), EngineError> {
        Self::open_store_as_the_tier(self, table, ask, ring_most)
    }

    fn rings_carry(&self, longest: usize) -> bool {
        self.kv_stream()
            .rings_carry(self.stream_attention(), longest)
    }

    fn reads_its_store_in_place(&self) -> bool {
        self.kv_stream().reads_in_place()
    }

    fn stage_seat(&mut self, seat: Option<usize>) {
        Self::stage_seat(self, seat);
    }

    fn staged_pass_refusal(&self) -> Option<&'static str> {
        if self.runs_muse_glimmer() {
            return Some(crate::dense::muse_glimmer::MUSE_GLIMMER_STAGED_PASS_REFUSED);
        }
        self.runs_gemma4()
            .then_some(crate::dense::GEMMA4_STAGED_PASS_REFUSED)
    }

    /// A host store's registered bytes, and the tier's bounce and spill sets where the store is the tier.
    fn store_registered_bytes(&self) -> u64 {
        self.kv_stream().host_bytes() + self.bounce_bytes()
    }

    fn streaming_ring_bytes_for(
        &self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        self.kv_stream().ring_bytes_for(
            self.stream_attention(),
            streamed_blocks,
            part_rows,
            longest,
        )
    }

    fn streaming_part_rows_most(&self) -> u32 {
        self.kv_stream().part_rows_most()
    }

    fn make_streaming_rings(
        &mut self,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> Result<(), EngineError> {
        Self::make_streaming_rings(self, streamed_blocks, part_rows, longest)
    }

    fn drop_streaming_rings(&mut self) -> Result<(), EngineError> {
        Self::drop_streaming_rings(self)
    }

    fn streamed_device_bytes(&self) -> u64 {
        self.kv_stream().device_bytes()
    }

    /// A streamed pool's rings, tables and records, the pass scratch's rows past the floor and the staging windows: the
    /// one budget's records of `P` beside the blocks (the engine streams under the one budget alone, and holds no
    /// recurrent arena or drafter ring).
    fn one_budget_state_mapped(&self) -> u64 {
        self.kv_stream().device_bytes() + self.pass_scratch_mapped() + self.staging_windows_mapped()
    }

    fn pass_scratch_words(&self, words: &[usize]) -> Option<tenta_pool_runtime::PassScratchWords> {
        Self::pass_scratch_words(self, words)
    }

    fn pass_scratch_rows(&self) -> Option<usize> {
        Some(self.pass_rows())
    }

    fn pass_scratch_mapped(&self) -> u64 {
        Self::pass_scratch_mapped(self)
    }

    fn map_pass_scratch(&mut self, rows: usize) -> Result<bool, EngineError> {
        Self::map_pass_scratch(self, rows)
    }

    fn zero_pass_scratch(&self) -> Result<(), EngineError> {
        Self::zero_pass_scratch(self)
    }

    fn unmap_pass_scratch(&mut self) -> Result<u64, EngineError> {
        Self::unmap_pass_scratch(self)
    }

    fn staging_windows_bytes(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> u64 {
        Self::staging_windows_bytes(self, reach, cut)
    }

    fn staging_windows_hold(
        &self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> bool {
        Self::staging_windows_hold(self, reach, cut)
    }

    fn staging_windows_mapped(&self) -> u64 {
        Self::staging_windows_mapped(self)
    }

    fn map_staging_windows(
        &mut self,
        reach: usize,
        cut: crate::engine::staged_reads::StagingCut,
    ) -> Result<bool, EngineError> {
        Self::map_staging_windows(self, reach, cut)
    }

    fn unmap_staging_windows(&mut self) -> Result<u64, EngineError> {
        Self::unmap_staging_windows(self)
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        // Nothing to allocate: a verify pass is the ordinary decode step over the proposed rows.
        Ok(())
    }

    /// **A run's rows are decode rows**: row `i` of a run is a step of its seat at `first + i`, in the one pass with
    /// every other row, so each row's logits are the ordinary single step's, bit for bit, and the attention of a row
    /// reads the keys and values the rows before it wrote earlier in the same layer. The logits stay in run order. Gemma
    /// 4's drafter notes where each run began, for its commit.
    fn verify_step(&mut self, runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        let rows: Vec<StepRow> = runs
            .iter()
            .flat_map(|run| {
                run.tokens.iter().enumerate().map(|(i, &token)| StepRow {
                    slot: run.slot,
                    token,
                    position: run.first + i as u32,
                })
            })
            .collect();
        Self::step(self, &rows, 1)?;
        if let Some(drafter) = self.layered_drafter_mut() {
            for run in runs {
                // a run of one row is committed by the host with no word to the engine
                if run.tokens.len() > 1 {
                    drafter.note_verify(run.slot as usize, run.first as usize);
                } else {
                    drafter.commit(run.slot as usize, 1);
                }
            }
        }
        Ok(())
    }

    /// Nothing to replay: the dense seat keeps no state but its key/value rows, and the rows past the kept prefix
    /// are overwritten by the seat's next step (the pool cut is the host's). Gemma 4's drafter keeps its context to what
    /// each commit kept.
    fn commit_verified(&mut self, commits: &[(u32, usize)]) -> Result<(), EngineError> {
        for &(slot, _) in commits {
            self.check_seat(slot as usize)?;
        }
        if let Some(drafter) = self.layered_drafter_mut() {
            for &(slot, kept) in commits {
                drafter.commit(slot as usize, kept);
            }
        }
        Ok(())
    }

    fn cancel_verify(&mut self, slot: u32) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.cancel(slot as usize);
        }
    }

    /// **A layered program's DFlash drafter** attaches to its program: Gemma 4's (ADR-0016 amendment of 2026-12-07) and
    /// Muse Glimmer's (ADR-0016 amendment of 2026-12-19, its projections `Q4_K` or `Q8_0`); any other drafter, and any
    /// drafter of the Llama program, is refused by name.
    fn attach_dflash(
        &mut self,
        shape: &DFlashShape,
        projections: DFlashEncoding,
        image: &[u8],
    ) -> Result<(), EngineError> {
        self.attach_layered_drafter(shape, projections, image)
    }

    fn detach_dflash(&mut self) {
        self.detach_layered_drafter();
    }

    fn dflash_can_draft(&self, slot: usize, positions: usize) -> bool {
        self.layered_drafter().is_some_and(|drafter| {
            let contexts = drafter.contexts();
            contexts.held(slot) == Some(positions) && contexts.window_opens(slot, positions)
        })
    }

    /// A block less its anchor.
    fn dflash_block(&self) -> usize {
        self.layered_drafter()
            .map_or(0, |drafter| drafter.shape().block_size - 1)
    }

    /// A seat attached to a prefix the drafter never saw: its context starts where the seat stands.
    fn dflash_start_at(&mut self, slot: usize, position: usize) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.start_at(slot, position);
        }
    }

    fn dflash_release(&mut self, slot: usize) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.release(slot);
        }
    }

    fn dflash_cut_to(&mut self, slot: usize, positions: usize) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.cut_to(slot, positions);
        }
    }

    fn dflash_let_go(&mut self, slot: usize) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.let_go_for_good(slot);
        }
    }

    fn dflash_keep_fed(&mut self, slot: usize, on: bool) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.contexts_mut().keep_fed(slot, on);
        }
    }

    fn dflash_take_in(&mut self, slot: usize) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter.take_in_let_go(slot);
        }
    }

    fn dflash_chain_refusal(&self, slot: usize, position: usize) -> Option<&'static str> {
        self.layered_drafter()
            .and_then(|drafter| drafter.contexts().chain_refusal(slot, position, 0))
    }

    fn dflash_expect(&mut self, slot: usize, first: usize, tokens: &[u32], greedy: Option<&[u32]>) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter
                .contexts_mut()
                .expect_run(slot, first, tokens, greedy);
        }
    }

    fn dflash_expect_after(&mut self, slot: usize, position: usize, pick: u32) {
        if let Some(drafter) = self.layered_drafter_mut() {
            drafter
                .contexts_mut()
                .expect_after_row(slot, position, pick);
        }
    }

    fn drafter_contexts_wanted(&self, promised: &[usize]) -> u64 {
        self.layered_drafter_contexts_wanted(promised)
    }

    fn back_drafter_contexts(&mut self, promised: &[usize]) -> bool {
        self.back_layered_drafter_contexts(promised)
    }

    fn drafter_spare_context_bytes(&self) -> u64 {
        self.layered_drafter_spare_bytes()
    }

    /// Its seats rewind, so a cut copies no record; an attached drafter captures it in a slot of its own.
    fn cut_map_bytes(&self, _seats: &[usize]) -> u64 {
        match self.layered_drafter() {
            Some(drafter) if self.cuts_prompt_passes() => drafter.kept_slot_room(),
            _ => 0,
        }
    }

    fn drafter_leave_out(&mut self, seat: usize, out: bool) -> bool {
        self.layered_drafter_mut()
            .is_some_and(|drafter| drafter.leave_out(seat, out))
    }

    fn give_back_drafter_contexts(&mut self) -> Result<u64, EngineError> {
        self.give_back_layered_drafter_extents()
    }

    /// Gemma 4's first ask of a round drafts every seat its last verify named, in passes of eight.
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
        self.layered_draft(seat as usize, position, anchor, want)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::driver::Driver;
    use crate::engine::{CUDA_POOL_BLOCK_POSITIONS, EngineLimits};
    use crate::loader::GgufFile;
    use tenta_pool_runtime::transfer::{CopyDirection, StreamOf};

    fn bielik_file() -> &'static str {
        tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf")
    }

    /// The dense engine is a step engine the serving logic can hold behind the trait.
    #[test]
    fn the_dense_engine_is_a_step_engine() {
        const fn holds<E: StepEngine + ?Sized>() {}
        holds::<DenseEngine>();
        holds::<dyn StepEngine>();
        let _coerce: fn(&mut DenseEngine) -> &mut dyn StepEngine = |engine| engine;
    }

    /// Greedy on the host: the largest logit, the lowest index among equals (the engine's `greedy` rule).
    fn host_greedy(logits: &[f32]) -> u32 {
        let mut best = 0;
        for (i, &v) in logits.iter().enumerate() {
            if v > logits[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Prefills `prompt` on `slot` in one chunk and decodes `steps` greedy tokens through the trait, answering the
    /// tokens and the last step's logits.
    fn through_the_trait(
        engine: &mut dyn StepEngine,
        slot: u32,
        prompt: &[u32],
        steps: usize,
    ) -> (Vec<u32>, Vec<f32>) {
        engine.reset_slot(slot as usize).unwrap();
        let rows: Vec<StepRow> = (0..prompt.len())
            .map(|p| StepRow {
                slot,
                token: prompt[p],
                position: p as u32,
            })
            .collect();
        engine.step(&rows, rows.len()).unwrap();
        let mut logits = engine.logits(rows.len() - 1).unwrap();
        let mut tokens = vec![host_greedy(&logits)];
        for step in 0..steps {
            let row = StepRow {
                slot,
                token: tokens[step],
                position: (prompt.len() + step) as u32,
            };
            engine.step(&[row], 1).unwrap();
            logits = engine.logits(0).unwrap();
            tokens.push(host_greedy(&logits));
        }
        (tokens, logits)
    }

    /// **A dense build whose small buffer the card has no room for is refused by name, and leaves nothing on the
    /// card** (the reservation's room pre-check, which answers its own sentence and not the driver's out-of-memory
    /// code). The map of the build's ninth small buffer is made to refuse by the test's switch, so the reservation
    /// exists and holds eight mapped ranges, beside every large weight uploaded before it. The refusal is the build's
    /// own sentence of what the limits declare; **the card's own reading is back where it was** (the mapped ranges,
    /// the reservation and the large buffers all released: on a card that shares the host's memory, within the
    /// check's bound); and the same build then succeeds. No serving road reaches this on a card the host's plan
    /// admits.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Bielik 7B file"]
    fn a_small_buffer_the_card_refuses_is_the_builds_named_refusal() {
        let Ok(mut file) = GgufFile::open(bielik_file()) else {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        };
        let card = Driver::load().unwrap().open(0).unwrap();
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: 2,
            max_blocks: 2,
            max_rows: 32,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        // a first build, so the kernels' modules and the driver's own pools are in the reading already, and so the
        // reading is known to move with a build on this card (it answers zero where NVML answers nothing)
        let first_before = card.audit_before();
        let first = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
        let reading_moves = first_before.is_some_and(|before| card.audit_fall(before) > 0);
        drop(first);
        let mut file = GgufFile::open(bielik_file()).unwrap();
        let before = card.audit_before();
        let refused = {
            let _refuse = crate::engine::held::RefuseSmallMap::after(8);
            DenseEngine::from_gguf(&card, &mut file, limits, None)
        };
        let Err(error) = refused else {
            panic!("the build went through: the switch refused no small buffer");
        };
        eprintln!("the build's refusal: {}", error.0);
        assert!(
            error
                .0
                .starts_with("the card ran out of memory: these limits declare "),
            "{}",
            error.0
        );
        // nothing of the refused build is left on the card
        let left = before.map(|before| card.audit_fall(before));
        eprintln!(
            "left on the card after the refused build: {left:?} integrated={} reading_moves={reading_moves}",
            card.info().integrated
        );
        match left {
            // strictly under one granule of the small buffers' reservation: a mapped granule left behind fails it,
            // and a driver's own sub-granule noise does not
            Some(left) if card.info().integrated && reading_moves => assert!(
                left < crate::engine::held::GRANULE,
                "the refused build left {left} bytes on the card"
            ),
            Some(_) if card.info().integrated => {
                skipped!(
                    "what the refused build left: this process's card memory does not move with a build here"
                );
            }
            _ => eprintln!("a discrete card's fall, not asserted"),
        }
        let mut file = GgufFile::open(bielik_file()).unwrap();
        let engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
        assert!(engine.held_on_card_bytes().0 > 0);
    }

    /// **A dense engine whose captures are skipped answers the bits of one that replays its graphs** (a capture that
    /// does not get the card's gate in time is skipped and the step's kernels are launched directly: the same
    /// kernels in the same order). Two engines over the same file decode the same prompt and sixteen greedy tokens;
    /// one records and replays its decode graph, the other has every capture skipped by the test's switch and
    /// records none; the tokens and the last logits row are equal bit for bit.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Bielik 7B file"]
    fn a_dense_step_whose_capture_is_skipped_answers_the_replays_bits() {
        if GgufFile::open(bielik_file()).is_err() {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        }
        let card = Driver::load().unwrap().open(0).unwrap();
        let prompt: Vec<u32> = vec![
            1, 6_423, 12_031, 409, 22_317, 2_904, 351, 16_779, 28_725, 29_901,
        ];
        let steps = 16;
        let max_blocks = (prompt.len() + steps + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 32,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let run = |skipped: bool| {
            crate::driver::ffi::SKIP_CAPTURES.with(|skip| skip.set(skipped));
            let mut file = GgufFile::open(bielik_file()).unwrap();
            let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
            let table: Vec<u32> = (0..max_blocks as u32).collect();
            engine.set_table_row(0, &table).unwrap();
            let (tokens, logits) = through_the_trait(&mut engine, 0, &prompt, steps);
            let recorded = engine.recorded_graphs();
            crate::driver::ffi::SKIP_CAPTURES.with(|skip| skip.set(false));
            (
                tokens,
                logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                recorded,
            )
        };
        let (replayed_tokens, replayed_logits, replayed_graphs) = run(false);
        let (plain_tokens, plain_logits, plain_graphs) = run(true);
        eprintln!(
            "graphs recorded: {replayed_graphs} with captures, {plain_graphs} with every capture skipped; tokens \
             {replayed_tokens:?}"
        );
        assert!(replayed_graphs > 0, "the first engine replays a graph");
        assert_eq!(plain_graphs, 0, "the second engine's captures were skipped");
        assert_eq!(replayed_tokens, plain_tokens);
        assert_eq!(
            replayed_logits, plain_logits,
            "a skipped capture moved a bit"
        );
    }

    /// **A retarget whose capture is skipped launches the step's kernels directly, with the replay's bits, and never
    /// replays the graph at its old grid.** A prompt of 250 tokens and sixteen greedy steps cross the position where
    /// the decode attention's grid grows (a second split of 256 positions), so the recorded graph wants a retarget
    /// there. One engine records and retargets; the other records its graph with captures on, then has every capture
    /// skipped from the step before the grid grows: its retarget cannot be recorded, the steps past it are launched
    /// directly (counted), and the tokens and the last logits row are the first engine's bit for bit.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Bielik 7B file"]
    fn a_skipped_retarget_launches_directly_with_the_replays_bits() {
        if GgufFile::open(bielik_file()).is_err() {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        }
        let card = Driver::load().unwrap().open(0).unwrap();
        let prompt: Vec<u32> = (0..250_u32).map(|p| 1_000 + (p * 131) % 20_000).collect();
        let steps = 16;
        let max_blocks = (prompt.len() + steps + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats: 1,
            pool_blocks: max_blocks,
            max_blocks,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        // decodes the request, skipping every capture from the decode step `skip_from` on
        let run = |skip_from: Option<usize>| {
            let mut file = GgufFile::open(bielik_file()).unwrap();
            let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
            let table: Vec<u32> = (0..max_blocks as u32).collect();
            engine.set_table_row(0, &table).unwrap();
            let rows: Vec<StepRow> = (0..prompt.len())
                .map(|p| StepRow {
                    slot: 0,
                    token: prompt[p],
                    position: p as u32,
                })
                .collect();
            engine.step(&rows, rows.len()).unwrap();
            let mut logits = engine.logits(rows.len() - 1).unwrap();
            let mut tokens = vec![host_greedy(&logits)];
            for step in 0..steps {
                crate::driver::ffi::SKIP_CAPTURES
                    .with(|skip| skip.set(skip_from.is_some_and(|from| step >= from)));
                let row = StepRow {
                    slot: 0,
                    token: tokens[step],
                    position: (prompt.len() + step) as u32,
                };
                engine.step(&[row], 1).unwrap();
                logits = engine.logits(0).unwrap();
                tokens.push(host_greedy(&logits));
            }
            crate::driver::ffi::SKIP_CAPTURES.with(|skip| skip.set(false));
            (
                tokens,
                logits.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                engine.recorded_graphs(),
                engine.eager_decode_steps(),
            )
        };
        let (replayed_tokens, replayed_logits, replayed_graphs, replayed_eager) = run(None);
        // the first steps launch directly and the fifth records the graph (position 254); from the seventh step
        // (position 256) on every capture is skipped, so the retarget wanted where the row passes 256 positions is
        // not recorded
        let (plain_tokens, plain_logits, plain_graphs, plain_eager) = run(Some(6));
        eprintln!(
            "with captures: {replayed_graphs} graphs, {replayed_eager} direct steps; captures skipped from the seventh \
             step: {plain_graphs} graphs, {plain_eager} direct steps"
        );
        assert!(
            replayed_graphs > 0 && plain_graphs > 0,
            "both recorded a graph"
        );
        assert!(
            plain_eager > replayed_eager,
            "the skipped retarget launched no step directly ({plain_eager} against {replayed_eager})"
        );
        assert_eq!(replayed_tokens, plain_tokens);
        assert_eq!(
            replayed_logits, plain_logits,
            "a skipped retarget moved a bit"
        );
    }

    /// On card 3 of this machine (`CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID`): a short prompt and eight
    /// greedy tokens through `StepEngine` are the tokens and the last logits' bits of the engine's own calls, and a
    /// seat whose blocks are imported from another's export decodes the same next row.
    #[test]
    #[ignore = "a GPU process: run with CUDA_VISIBLE_DEVICES=3 CUDA_DEVICE_ORDER=PCI_BUS_ID; reads the Bielik 7B file"]
    fn the_trait_answers_the_engines_own_tokens_and_the_blocks_cross() {
        let Ok(mut file) = GgufFile::open(bielik_file()) else {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        };
        let card = Driver::load().unwrap().open(0).unwrap();
        let prompt: Vec<u32> = vec![
            1, 6_423, 12_031, 409, 22_317, 2_904, 351, 16_779, 28_725, 29_901,
        ];
        let steps = 8;
        let seats = 3;
        let max_blocks = (prompt.len() + steps + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: 32,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        // what the build takes of the card, by the audit's reading, and what the card's ledger backs before it
        let (taken_before, backed_before) = (card.audit_before(), card.ledger().backed());
        let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
        // **the engine's weights and step buffers are accounts of the card's ledger** (ADR-0069 step 2a), and its key
        // and value pools, cut whole for the seats here, are on neither: the ledger backs what the build counted (a
        // figure charged from the same count, so it shows the accounts were opened), and on a card that shares the
        // host's memory the build took the count and the pools
        let (weights_held, steps_held) = engine.held_on_card_bytes();
        let counted = weights_held + steps_held;
        let backed = card.ledger().backed() - backed_before;
        // the pools as the card takes them: a pool of 2 MiB or more at the card's allocation granule; smaller ones the
        // driver packs whole into 2 MiB chunks (measured on the GB10: ten of 196,608 B take one chunk, the eleventh a
        // second; three of 1 MiB take two)
        let granule = crate::engine::held::allocation_granule(card.info().integrated);
        let (pool_count, chunk) = (2 * engine.shape().layers as u64, 2_u64 << 20);
        let pool =
            (limits.pool_blocks as u64 * engine.pool_block_bytes()).div_ceil(granule) * granule;
        let pools = if pool < chunk {
            pool_count.div_ceil(chunk / pool) * chunk
        } else {
            pool_count * pool
        };
        eprintln!(
            "dense held weights={weights_held} steps={steps_held} counted={counted} pools={pools} \
             ledger_backed={backed}",
        );
        assert!(weights_held > 0 && steps_held > 0);
        // **the working set prices the step buffers the build counted**, on this card's target (the GB10's one-row
        // attention workspace is its own plan's, not the widest target's: `gb10-dense-vram-parts-20261126.md`)
        let target = crate::engine::target_of(&card).unwrap();
        assert_eq!(
            crate::engine::held::held_bytes(
                engine.shape().step_buffer_sizes(&limits, Some(target)),
                card.info().integrated,
            ),
            steps_held,
            "the step buffers priced on {target:?} against the build's count"
        );
        assert!(
            backed >= counted && backed - counted < 2 * crate::driver::CLASS_GRANULE,
            "the ledger backs {backed} bytes for {counted} counted"
        );
        crate::engine::held::check_count_against_the_card(&card, taken_before, counted + pools);
        let table = |slot: usize| -> Vec<u32> {
            (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect()
        };
        for slot in 0..seats {
            engine.set_table_row(slot, &table(slot)).unwrap();
        }

        // the engine's own calls on seat 0
        let rows: Vec<StepRow> = (0..prompt.len())
            .map(|p| StepRow {
                slot: 0,
                token: prompt[p],
                position: p as u32,
            })
            .collect();
        engine.step(&rows, rows.len()).unwrap();
        let mut direct = engine.greedy(1).unwrap();
        for step in 0..steps {
            let row = StepRow {
                slot: 0,
                token: direct[step],
                position: (prompt.len() + step) as u32,
            };
            engine.step(&[row], 1).unwrap();
            direct.extend(engine.greedy(1).unwrap());
        }
        let direct_logits = engine.logits(0).unwrap();

        // the same request through the trait on seat 1
        let (traited, traited_logits) = through_the_trait(&mut engine, 1, &prompt, steps);
        assert_eq!(traited, direct, "tokens through the trait");
        assert!(
            traited_logits
                .iter()
                .zip(&direct_logits)
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "last logits through the trait"
        );

        // seat 1's blocks exported into seat 2's: the next row decodes the same bits there
        let stepper: &mut dyn StepEngine = &mut engine;
        let mut image = vec![0u8; stepper.kv_image_bytes(max_blocks) as usize];
        stepper.export_blocks(&table(1), 0, &mut image).unwrap();
        // a window of the image is the same bytes as that part of the whole read, and a window past it is refused
        let mut part = vec![0u8; image.len() / 3];
        stepper
            .export_blocks(&table(1), image.len() / 5, &mut part)
            .unwrap();
        assert_eq!(
            part[..],
            image[image.len() / 5..image.len() / 5 + part.len()]
        );
        assert!(
            stepper
                .export_blocks(&table(1), image.len() - 1, &mut [0u8; 2])
                .is_err()
        );
        // written into seat 2's blocks through the card's banks, the synchronous image words' road
        let pieces = stepper.kv_pieces(&table(2)).unwrap();
        let mut banks = stepper.image_stream().expect("the card's banks");
        banks
            .begin((StreamOf::Seat, CopyDirection::In), pieces, image.len())
            .unwrap();
        banks.write(0, &image).unwrap();
        banks.finish().unwrap();
        drop(banks);
        let next = prompt.len() + steps;
        let mut decoded = Vec::new();
        for slot in [1, 2] {
            stepper
                .step(
                    &[StepRow {
                        slot,
                        token: traited[steps],
                        position: next as u32,
                    }],
                    1,
                )
                .unwrap();
            decoded.push(stepper.logits(0).unwrap());
        }
        assert!(
            decoded[0]
                .iter()
                .zip(&decoded[1])
                .all(|(a, b)| a.to_bits() == b.to_bits()),
            "a seat of imported blocks"
        );

        // the pages and the words the dense engine has no part for
        assert_eq!(stepper.snapshot_page_bytes(), 0);
        assert!(stepper.snapshot_slot(0).unwrap().is_empty());
        stepper.restore_slot(0, &[]).unwrap();
        assert!(stepper.restore_slot(0, &[0]).is_err());
        assert!(stepper.reset_slot(seats).is_err());
        assert!(
            stepper
                .export_blocks(&[limits.pool_blocks as u32], 0, &mut [])
                .is_err()
        );
        let pieces = stepper.kv_pieces(&table(2)).unwrap();
        assert!(
            stepper
                .image_stream()
                .expect("the card's banks")
                .begin((StreamOf::Seat, CopyDirection::In), pieces, image.len() - 1)
                .is_err(),
            "an image of another size"
        );
        assert!(stepper.enable_verify(1).is_ok());
        assert_eq!(stepper.dflash_block(), 0);
        println!("tokens {direct:?}");
    }

    /// A token of the fixed pseudo-random sequence `seed`, inside `vocabulary` (never 0, the unknown token).
    fn token_of(seed: u64, i: usize, vocabulary: u32) -> u32 {
        let mut x = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add((i as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
        x ^= x >> 31;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 29;
        1 + (x % u64::from(vocabulary - 1)) as u32
    }

    /// Writes `tokens` on `slot` from position zero, in prompt chunks of at most `chunk` rows.
    fn prefill(engine: &mut DenseEngine, slot: u32, tokens: &[u32], chunk: usize) {
        for (c, part) in tokens.chunks(chunk).enumerate() {
            let rows: Vec<StepRow> = part
                .iter()
                .enumerate()
                .map(|(i, &token)| StepRow {
                    slot,
                    token,
                    position: (c * chunk + i) as u32,
                })
                .collect();
            engine.step(&rows, rows.len()).unwrap();
        }
    }

    /// The logits of `tokens` stepped one row at a time on `slot` from `first`.
    fn sequential(
        engine: &mut DenseEngine,
        slot: u32,
        first: u32,
        tokens: &[u32],
    ) -> Vec<Vec<f32>> {
        tokens
            .iter()
            .enumerate()
            .map(|(i, &token)| {
                engine
                    .step(
                        &[StepRow {
                            slot,
                            token,
                            position: first + i as u32,
                        }],
                        1,
                    )
                    .unwrap();
                engine.logits(0).unwrap()
            })
            .collect()
    }

    /// The first row and element where two logit rows differ in their bits, if any.
    fn first_difference(a: &[Vec<f32>], b: &[Vec<f32>]) -> Option<(usize, usize, f32, f32)> {
        for (r, (x, y)) in a.iter().zip(b).enumerate() {
            for (e, (p, q)) in x.iter().zip(y).enumerate() {
                if p.to_bits() != q.to_bits() {
                    return Some((r, e, *p, *q));
                }
            }
        }
        None
    }

    /// On card 5 of this machine (`CUDA_VISIBLE_DEVICES=5 CUDA_DEVICE_ORDER=PCI_BUS_ID`; with graphs, and under the
    /// kernel profile, which launches every kernel directly): for seats standing at several positions (block boundaries inside and at the
    /// edge of a run), a verify pass of K = 1..=8 proposed rows of one seat answers, row for row, the bits of K
    /// sequential single-row steps; two and three seats' runs in one pass answer each seat's sequential bits.
    #[test]
    #[ignore = "a GPU process: run with CUDA_VISIBLE_DEVICES=5 CUDA_DEVICE_ORDER=PCI_BUS_ID; reads the Bielik 7B file"]
    fn a_verify_pass_answers_the_sequential_steps_bits() {
        let Ok(mut file) = GgufFile::open(bielik_file()) else {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        };
        let card = Driver::load().unwrap().open(0).unwrap();
        let seats = 3;
        let max_blocks = 16;
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * max_blocks,
            max_blocks,
            max_rows: 64,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
        let vocabulary = engine.shape().vocabulary;
        for slot in 0..seats {
            let row: Vec<u32> = (0..max_blocks)
                .map(|b| (slot * max_blocks + b) as u32)
                .collect();
            engine.set_table_row(slot, &row).unwrap();
        }
        // the seat states: prompts of these lengths (a run from 13 crosses the 16-position block edge, one from
        // 16 starts a block, one from 47 crosses the third edge)
        let lengths = [1usize, 13, 16, 47, 100];
        let mut checked = 0;
        for (s, &length) in lengths.iter().enumerate() {
            let slot = (s % seats) as u32;
            let prompt: Vec<u32> = (0..length)
                .map(|i| token_of(s as u64 + 1, i, vocabulary))
                .collect();
            prefill(&mut engine, slot, &prompt, 64);
            let first = length as u32;
            for k in 1..=8usize {
                let proposed: Vec<u32> = (0..k)
                    .map(|i| token_of(100 + s as u64 * 10 + k as u64, i, vocabulary))
                    .collect();
                let reference = sequential(&mut engine, slot, first, &proposed);
                let stepper: &mut dyn StepEngine = &mut engine;
                stepper
                    .verify_step(&[SpeculativeRun {
                        slot,
                        first,
                        tokens: proposed.clone(),
                    }])
                    .unwrap();
                let verified: Vec<Vec<f32>> = (0..k).map(|r| stepper.logits(r).unwrap()).collect();
                assert_eq!(
                    first_difference(&reference, &verified),
                    None,
                    "seat at {first}, K = {k}: (row, element, sequential, verify)"
                );
                checked += k;
            }
        }

        // several seats' runs in one pass: seat 0 at 13 with 8 rows, seat 1 at 47 with 5, seat 2 at 100 with 3
        let states = [(0u32, 13usize, 8usize), (1, 47, 5), (2, 100, 3)];
        for runs_in_pass in [2usize, 3] {
            let mut runs = Vec::new();
            let mut references = Vec::new();
            for (n, &(slot, length, k)) in states.iter().take(runs_in_pass).enumerate() {
                let prompt: Vec<u32> = (0..length)
                    .map(|i| token_of(50 + n as u64, i, vocabulary))
                    .collect();
                prefill(&mut engine, slot, &prompt, 64);
                let proposed: Vec<u32> = (0..k)
                    .map(|i| token_of(500 + n as u64, i, vocabulary))
                    .collect();
                references.extend(sequential(&mut engine, slot, length as u32, &proposed));
                runs.push(SpeculativeRun {
                    slot,
                    first: length as u32,
                    tokens: proposed,
                });
            }
            let stepper: &mut dyn StepEngine = &mut engine;
            stepper.verify_step(&runs).unwrap();
            let verified: Vec<Vec<f32>> = (0..references.len())
                .map(|r| stepper.logits(r).unwrap())
                .collect();
            assert_eq!(
                first_difference(&references, &verified),
                None,
                "{runs_in_pass} seats' runs in one pass: (row, element, sequential, verify)"
            );
            checked += references.len();
        }
        println!("{checked} verify rows equal their sequential steps bit for bit");
    }

    /// A step of the streamed dense script: a pass of rows `per_seat` a seat, or (`kept`) a verify pass whose rows are
    /// each seat's run and the tokens each run keeps.
    struct DenseScriptStep {
        rows: Vec<StepRow>,
        per_seat: usize,
        kept: Option<Vec<(u32, usize)>>,
    }

    /// The rows of `count` positions of `slot` from `first`.
    fn seat_rows(slot: u32, first: u32, count: u32) -> Vec<StepRow> {
        (first..first + count)
            .map(|position| StepRow {
                slot,
                token: 760 + position + 131 * slot,
                position,
            })
            .collect()
    }

    /// The first block id past the resident ones in [`dense_stream_tables`].
    const DENSE_RESIDENT: u32 = 190;
    /// Every block id [`dense_stream_tables`] names.
    const DENSE_TOTAL: usize = 321;

    /// **Three seats as the room road leaves them** over a pool whose first 190 blocks are resident: seat 0 holds 101 host
    /// blocks (1,616 positions) then 99 resident ones, seat 1 a resident prefix of 10 blocks, 30 host blocks and 60
    /// resident ones, seat 2 20 resident blocks and nothing below the card.
    fn dense_stream_tables() -> Vec<Vec<u32>> {
        let seat0: Vec<u32> = (190..291).chain(0..99).collect();
        let seat1: Vec<u32> = (99..109).chain(291..321).chain(109..169).collect();
        let seat2: Vec<u32> = (169..189).collect();
        [seat0, seat1, seat2]
            .into_iter()
            .map(|mut table| {
                table.resize(200, 0);
                table
            })
            .collect()
    }

    /// **The steps of the streamed dense script**: prompt chunks of 256 rows (seat 0's across its last host block into
    /// its tail, seat 1's across both of its boundaries, seat 2's resident), decode steps of the three seats together, a
    /// later prompt chunk of seat 0 inside its tail, and rounds of a verify pass of the three seats and a decode step.
    fn dense_stream_steps() -> Vec<DenseScriptStep> {
        let pass = |rows: Vec<StepRow>, per_seat: usize| DenseScriptStep {
            rows,
            per_seat,
            kept: None,
        };
        let mut steps = Vec::new();
        let mut at = [0_u32; 3];
        for (seat, chunks) in [
            (0_usize, &[256, 256, 256, 256, 256, 256, 256, 48][..]),
            (1, &[160, 256, 240][..]),
            (2, &[128][..]),
        ] {
            for &chunk in chunks {
                steps.push(pass(
                    seat_rows(seat as u32, at[seat], chunk),
                    chunk as usize,
                ));
                at[seat] += chunk;
            }
        }
        let decode = |at: &mut [u32; 3], steps: &mut Vec<DenseScriptStep>| {
            steps.push(pass(
                (0..3)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], 1))
                    .collect(),
                1,
            ));
            for position in at.iter_mut() {
                *position += 1;
            }
        };
        for _ in 0..64 {
            decode(&mut at, &mut steps);
        }
        steps.push(pass(seat_rows(0, at[0], 256), 256));
        at[0] += 256;
        for round in 0..24_usize {
            let lengths = [5_u32, 4, 3];
            let kept = [round % 5 + 1, (round + 1) % 4 + 1, round % 3 + 1];
            steps.push(DenseScriptStep {
                rows: (0..3)
                    .flat_map(|seat| seat_rows(seat as u32, at[seat], lengths[seat]))
                    .collect(),
                per_seat: 1,
                kept: Some((0..3).map(|seat| (seat as u32, kept[seat])).collect()),
            });
            for seat in 0..3 {
                at[seat] += kept[seat] as u32;
            }
            decode(&mut at, &mut steps);
        }
        steps
    }

    /// The logits a step answers, as bits: each seat's last row of a prompt pass, every row of a decode or verify pass.
    fn dense_step_logits(engine: &DenseEngine, step: &DenseScriptStep) -> Vec<Vec<u32>> {
        (0..step.rows.len() / step.per_seat)
            .map(|seat| {
                engine
                    .logits(seat * step.per_seat + step.per_seat - 1)
                    .expect("logits")
                    .iter()
                    .map(|v| v.to_bits())
                    .collect()
            })
            .collect()
    }

    /// Takes a script step on `engine`: a pass of rows, or a verify pass of each seat's run and its commit.
    fn take_dense_step(
        engine: &mut DenseEngine,
        step: &DenseScriptStep,
    ) -> Result<(), EngineError> {
        if step.kept.is_none() {
            return engine.step(&step.rows, step.per_seat);
        }
        let mut runs: Vec<SpeculativeRun> = Vec::new();
        for row in &step.rows {
            match runs.last_mut() {
                Some(run) if run.slot == row.slot => run.tokens.push(row.token),
                _ => runs.push(SpeculativeRun {
                    slot: row.slot,
                    first: row.position,
                    tokens: vec![row.token],
                }),
            }
        }
        StepEngine::verify_step(engine, &runs)
    }

    /// A Bielik 7B engine on `card` at `limits` (an E4M3 pool under `kv_e4m3`), streaming the blocks up to `stream`'s
    /// total through its ring where given, every seat's table as given.
    fn dense_card_engine(
        card: &std::sync::Arc<crate::driver::Card>,
        limits: EngineLimits,
        tables: &[Vec<u32>],
        (kv_e4m3, stream): (bool, Option<(usize, u32)>),
    ) -> DenseEngine {
        let mut file = GgufFile::open(bielik_file()).expect("the model");
        let mut engine = DenseEngine::from_gguf(card, &mut file, limits, None).expect("engine");
        if kv_e4m3 {
            engine.set_kv_e4m3().expect("the E4M3 pool");
        }
        if let Some((total, ring_slots)) = stream {
            engine
                .enable_streaming(total, ring_slots, 256, true)
                .expect("streaming");
        }
        for (slot, ids) in tables.iter().enumerate() {
            engine.set_table_row(slot, ids).expect("table row");
        }
        engine
    }

    /// **The streamed dense engine's pool device names its card blocks and its host store** (the shared room road's view
    /// of the engine): its card's pool is the resident blocks, not the total its tables name; its spills are jobs of the
    /// card's copy queue; and every store slot the script wrote resolves, through the device's resolver, to the bytes the
    /// store holds there, for every layer's keys and values.
    fn dense_pool_device_names_its_store(engine: &DenseEngine, (pool, ring_slots): (&str, u32)) {
        use crate::engine::pool_device::{Located, PoolEngine, pool_caps, resolve_of};
        let label = format!("{pool}, ring {ring_slots}");
        assert_eq!(
            PoolEngine::card_pool_blocks(engine),
            DENSE_RESIDENT as usize,
            "{label}: the card's blocks"
        );
        let caps = pool_caps(true, PoolEngine::streams_a_store(engine), false, false);
        assert_eq!(
            caps.spill_road,
            Some(tenta_pool_runtime::SpillRoad::CopyQueueJobs),
            "{label}: the spill road"
        );
        let spots = resolve_of(engine);
        assert_eq!(
            spots.resident, DENSE_RESIDENT,
            "{label}: the resolver's card"
        );
        let store = spots.store.as_ref().expect("the store's spots");
        let slots = DENSE_TOTAL - DENSE_RESIDENT as usize;
        assert!(
            store.layout.slots >= slots,
            "{label}: {} store slots",
            store.layout.slots
        );
        let block = store.layout.block_bytes;
        for layer in [0, StepEngine::cached_layers(engine) - 1] {
            let (keys, values) = engine.kv_stream().host(layer, slots).expect("the store");
            for (side, bytes) in [(0_usize, &keys), (1, &values)] {
                for slot in 0..slots {
                    let located = spots.locate(tenta_pool_runtime::Loc::Block {
                        arena: tenta_pool_runtime::ArenaId((2 * layer + side) as u32),
                        block: DENSE_RESIDENT + slot as u32,
                        offset: 0,
                    });
                    let Some(Located::Store { chunk, at }) = located else {
                        panic!("{label}: layer {layer} side {side} slot {slot} at {located:?}");
                    };
                    let chunk = PoolEngine::store_chunk(engine, chunk).expect("a registered chunk");
                    // every slot the script wrote holds a key or value byte other than zero
                    assert!(
                        bytes[slot * block..(slot + 1) * block]
                            .iter()
                            .any(|&byte| byte != 0),
                        "{label}: layer {layer} side {side} slot {slot} was written"
                    );
                    assert_eq!(
                        &chunk.as_slice()[at as usize..at as usize + block],
                        &bytes[slot * block..(slot + 1) * block],
                        "{label}: layer {layer} side {side} slot {slot}"
                    );
                }
            }
        }
    }

    /// [`a_streamed_dense_engine_answers_the_resident_engines_rows`] for one pool and one ring: the script's steps on an
    /// engine with every block resident and on one whose blocks past [`DENSE_RESIDENT`] live in the host store, staged
    /// through a ring of `ring_slots`; every step's logits equal bit for bit.
    fn streamed_dense_rows_are_resident_rows(
        card: &std::sync::Arc<crate::driver::Card>,
        ring_slots: u32,
        kv_e4m3: bool,
    ) {
        let pool = if kv_e4m3 { "E4M3" } else { "f16" };
        let limits = EngineLimits {
            seats: 3,
            pool_blocks: DENSE_TOTAL,
            max_blocks: 200,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let (tables, steps) = (dense_stream_tables(), dense_stream_steps());
        let mut resident = dense_card_engine(card, limits, &tables, (kv_e4m3, None));
        let mut expected = Vec::new();
        for step in &steps {
            take_dense_step(&mut resident, step).expect("resident step");
            expected.push(dense_step_logits(&resident, step));
            if let Some(kept) = &step.kept {
                StepEngine::commit_verified(&mut resident, kept).expect("commit");
            }
        }
        assert!(
            resident.recorded_graphs() > 0,
            "{pool}: the resident engine replays its decode graphs"
        );
        drop(resident);
        // a second streamed engine steps every prompt chunk headless (the serving trait's prompt word), its rows unread:
        // every later row equal says its keys and values reached the ring and the store as a headed chunk's do
        for headless_prompts in [false, true] {
            streamed_rows_against(
                card,
                (limits, &tables),
                (&steps, &expected),
                (ring_slots, kv_e4m3, headless_prompts),
            );
        }
    }

    /// The streamed half of [`streamed_dense_rows_are_resident_rows`]: `steps` on an engine whose blocks past
    /// [`DENSE_RESIDENT`] live in the host store, every step's logits against `expected` but those of a prompt chunk
    /// stepped headless (`headless_prompts`: every prompt chunk through `StepEngine::step_prompt(.., true)`).
    fn streamed_rows_against(
        card: &std::sync::Arc<crate::driver::Card>,
        (limits, tables): (EngineLimits, &[Vec<u32>]),
        (steps, expected): (&[DenseScriptStep], &[Vec<Vec<u32>>]),
        (ring_slots, kv_e4m3, headless_prompts): (u32, bool, bool),
    ) {
        let pool = if kv_e4m3 { "E4M3" } else { "f16" };
        let pool = if headless_prompts {
            format!("{pool} with headless prompt chunks")
        } else {
            pool.to_owned()
        };
        let mut streamed = dense_card_engine(
            card,
            EngineLimits {
                pool_blocks: DENSE_RESIDENT as usize,
                ..limits
            },
            tables,
            (kv_e4m3, Some((DENSE_TOTAL, ring_slots))),
        );
        let mut headless_steps = 0;
        for (index, step) in steps.iter().enumerate() {
            if headless_prompts && step.per_seat > 1 && step.kept.is_none() {
                StepEngine::step_prompt(&mut streamed, &step.rows, step.per_seat, true)
                    .unwrap_or_else(|error| {
                        panic!(
                            "{pool}, ring {ring_slots}: headless streamed step {index}: {error:?}"
                        )
                    });
                assert!(
                    streamed.logits(step.per_seat - 1).is_err(),
                    "{pool}, ring {ring_slots}: a headless step {index} answers logits"
                );
                headless_steps += 1;
                continue;
            }
            take_dense_step(&mut streamed, step).unwrap_or_else(|error| {
                panic!("{pool}, ring {ring_slots}: streamed step {index}: {error:?}")
            });
            assert_eq!(
                dense_step_logits(&streamed, step),
                expected[index],
                "{pool}, ring {ring_slots}: the logits of step {index} ({} rows of {} a seat from position {}{})",
                step.rows.len(),
                step.per_seat,
                step.rows[0].position,
                if step.kept.is_some() {
                    ", a verify pass"
                } else {
                    ""
                }
            );
            if let Some(kept) = &step.kept {
                StepEngine::commit_verified(&mut streamed, kept).expect("commit");
            }
        }
        let tail_rows = streamed.kv_stream().tail_rows();
        assert!(
            tail_rows > 0,
            "{pool}, ring {ring_slots}: a seat with a resident block after a host block attends a resident tail in place"
        );
        // a decode step of every seat reads 131 host blocks (seat 0's 101, seat 1's 30): a ring of 200 slots holds them in
        // one round, one of 24 cuts them into several
        let most_rounds = streamed.kv_stream().most_rounds();
        assert_eq!(
            most_rounds > 1,
            ring_slots < 131,
            "{pool}, ring {ring_slots}: the most rounds a step was cut into is {most_rounds}"
        );
        assert_eq!(
            streamed.recorded_graphs(),
            0,
            "{pool}, ring {ring_slots}: every decode step streams a row and launches its kernels directly"
        );
        dense_pool_device_names_its_store(&streamed, (&pool, ring_slots));
        // without its one-row attention a pass that reaches below the card is refused by name, before any effect
        streamed.drop_one_row_attention();
        let refused = streamed
            .step(&seat_rows(0, 0, 1), 1)
            .expect_err("a streamed pass with no one-row attention");
        assert!(
            refused
                .0
                .starts_with("a-ring-without-the-one-row-attention: "),
            "{pool}, ring {ring_slots}: {}",
            refused.0
        );
        assert_eq!(
            headless_steps > 0,
            headless_prompts,
            "{pool}, ring {ring_slots}: {headless_steps} headless steps"
        );
        eprintln!(
            "{pool}, ring {ring_slots}: {} steps ({headless_steps} headless), {DENSE_RESIDENT} of {DENSE_TOTAL} blocks \
             resident, {tail_rows} tail rows, at most {most_rounds} rounds a step: every row equal",
            steps.len()
        );
    }

    /// **A streamed dense engine answers the resident engine's rows bit for bit** (ADR-0069 A.4 (b2), the dense direct
    /// road): Bielik 7B over an f16 and an E4M3 pool, three seats whose blocks past the first 190 live in the host
    /// store (two with resident tails after their host blocks, one wholly resident), prompt chunks across every
    /// boundary, decode steps of every seat together, a prompt chunk inside a tail and verify passes of every seat, on a
    /// ring that holds every step in one round (200 slots) and one that cuts seat 0's span (101 host blocks) into parts
    /// (24). Every step's logits equal the resident engine's, which replays its decode graphs where the streamed one
    /// records none; and once the streamed engine has no one-row attention, a streamed pass is refused by name.
    ///
    /// **Mutations** (each run and caught on card 2 before landing): the ring's copy of a seat's host blocks left
    /// unstaged, a prompt tile reading the layer's own pool in place of the ring, the refusal of a ring without the
    /// one-row attention removed, and the ring's asked size ignored (every ring 200 slots: one round at 24).
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Bielik 7B file"]
    fn a_streamed_dense_engine_answers_the_resident_engines_rows() {
        if GgufFile::open(bielik_file()).is_err() {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        }
        let card = Driver::load().unwrap().open(0).unwrap();
        for kv_e4m3 in [false, true] {
            for ring_slots in [200, 24] {
                streamed_dense_rows_are_resident_rows(&card, ring_slots, kv_e4m3);
            }
        }
    }

    /// **The table regions a seat of `engine` holds**: one a lane of Gemma 4's pool (`seat * lanes + lane`), one for every
    /// other program.
    fn region_lanes(engine: &dyn StepEngine) -> usize {
        engine.kv_lanes().map_or(1, |lanes| lanes.lanes().len())
    }

    /// The seats and the blocks of each of the headless-chunk tests: region `r` (a seat's lane, [`region_lanes`]) holds
    /// blocks `r * blocks..(r + 1) * blocks` from entry 0, its origin 0.
    fn own_blocks(engine: &mut DenseEngine, seats: usize, blocks: usize) {
        for region in 0..seats * region_lanes(engine) {
            let row: Vec<u32> = (0..blocks).map(|b| (region * blocks + b) as u32).collect();
            engine.set_table_row(region, &row).unwrap();
        }
    }

    /// **A prompt whose chunks before the last step headless answers the headed run's bits** through the serving trait's
    /// prompt word (`StepEngine::step_prompt`, the plugin's road): `prompt` cut into chunks of `chunk` rows on seat 1,
    /// every chunk but the last headless (no row of it answers logits), the last deciding, then `decodes` greedy steps;
    /// against the same chunks on seat 0 each stepped headed. The last chunk's row and every decode row are the same
    /// bits, and the two seats' keys and values over every block the run filled are the same bytes. Answers the decode
    /// tokens.
    fn headless_chunks_answer_the_headed_bits(
        engine: &mut DenseEngine,
        blocks: usize,
        prompt: &[u32],
        chunk: usize,
        decodes: usize,
    ) -> Vec<u32> {
        let stepper: &mut dyn StepEngine = engine;
        let mut answered: [Vec<Vec<u32>>; 2] = [Vec::new(), Vec::new()];
        let mut tokens = Vec::new();
        for (slot, headless_before_last) in [(0_u32, false), (1, true)] {
            let chunks: Vec<&[u32]> = prompt.chunks(chunk).collect();
            for (index, part) in chunks.iter().enumerate() {
                let rows: Vec<StepRow> = part
                    .iter()
                    .enumerate()
                    .map(|(i, &token)| StepRow {
                        slot,
                        token,
                        position: (index * chunk + i) as u32,
                    })
                    .collect();
                let last = index + 1 == chunks.len();
                let headless = headless_before_last && !last;
                stepper.step_prompt(&rows, rows.len(), headless).unwrap();
                if headless {
                    assert!(
                        stepper.logits(rows.len() - 1).is_err(),
                        "a headless chunk answers logits"
                    );
                }
            }
            let mut row = stepper.logits(prompt.len() - chunks.len().saturating_sub(1) * chunk - 1);
            for step in 0..=decodes {
                let logits = row.unwrap();
                answered[slot as usize].push(logits.iter().map(|v| v.to_bits()).collect());
                if slot == 0 {
                    tokens.push(host_greedy(&logits));
                }
                if step == decodes {
                    break;
                }
                stepper
                    .step(
                        &[StepRow {
                            slot,
                            token: tokens[step],
                            position: (prompt.len() + step) as u32,
                        }],
                        1,
                    )
                    .unwrap();
                row = stepper.logits(0);
            }
        }
        for (read, (headed, headless)) in answered[0].iter().zip(&answered[1]).enumerate() {
            assert!(
                headed == headless,
                "row {read} read (0 the prompt's last, then the decodes) differs after headless chunks"
            );
        }
        // the blocks every position of which the run wrote: the prompt and every decode step but the last's token, in each
        // of the seat's lanes
        let filled = (prompt.len() + decodes) / CUDA_POOL_BLOCK_POSITIONS as usize;
        let lanes = region_lanes(stepper);
        let image = |seat: usize| {
            let table: Vec<u32> = (seat * lanes..(seat + 1) * lanes)
                .flat_map(|region| (0..filled).map(move |b| (region * blocks + b) as u32))
                .collect();
            let mut bytes = vec![0_u8; stepper.kv_image_bytes(table.len()) as usize];
            stepper.export_blocks(&table, 0, &mut bytes).unwrap();
            bytes
        };
        let (headed, headless) = (image(0), image(1));
        assert!(headed.iter().any(|&byte| byte != 0), "an empty image");
        assert!(
            headed == headless,
            "the keys and values of {filled} blocks differ after headless chunks"
        );
        println!(
            "{} prompt rows in chunks of {chunk}, {decodes} decodes: {} rows read and {filled} blocks ({} bytes) the same \
             headless and headed",
            prompt.len(),
            answered[0].len(),
            headed.len()
        );
        tokens
    }

    /// **Bielik 7B's prompt chunks before the last step headless with the headed run's bits** (the Llama-family pass that
    /// reads no row stops at the last layer's key and value append): over the f16 cache with the half-probability prompt
    /// attention off and on, and over the E4M3 cache; see [`headless_chunks_answer_the_headed_bits`].
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Bielik 7B file"]
    fn bielik_chunks_before_the_last_step_headless_with_the_headed_bits() {
        if GgufFile::open(bielik_file()).is_err() {
            skipped!("{bielik_file} is not here", bielik_file = bielik_file());
            return;
        }
        let card = Driver::load().unwrap().open(0).unwrap();
        let (seats, chunk, decodes) = (2, 64, 8);
        let prompt: Vec<u32> = (0..232).map(|i| token_of(17, i, 32_000)).collect();
        let blocks = (prompt.len() + decodes + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * blocks,
            max_blocks: blocks,
            max_rows: chunk,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        for (half, e4m3) in [(false, false), (true, false), (false, true)] {
            let mut file = GgufFile::open(bielik_file()).unwrap();
            let mut engine = DenseEngine::from_gguf(&card, &mut file, limits, None).unwrap();
            if e4m3 {
                engine.set_kv_e4m3().unwrap();
            }
            engine.set_half_prompt_attention(half).unwrap();
            own_blocks(&mut engine, seats, blocks);
            let tokens = headless_chunks_answer_the_headed_bits(
                &mut engine,
                blocks,
                &prompt,
                chunk,
                decodes,
            );
            println!("bielik half={half} e4m3={e4m3}: tokens {tokens:?}");
        }
    }

    /// **The resident metadata and the weights and constants spans of the Gemma 4 GGUF at `path`**, read as the file
    /// stores them; `None` where the file is not here.
    fn gemma4_file(
        path: &str,
    ) -> Option<(tenta_execution_artifact::ResidentMetadata, Vec<u8>, Vec<u8>)> {
        use tenta_model_formats::{
            GgufDocument, GgufLimits, GgufReadConstruction, GgufReadInput, GgufReadOutcome,
        };
        if !std::path::Path::new(path).exists() {
            return None;
        }
        let mut read = GgufReadConstruction::<std::io::Empty>::holding(
            GgufReadInput::Path {
                path: path.to_owned().into(),
            },
            GgufLimits::default(),
        );
        GgufDocument::read(&mut read, None).unwrap();
        let GgufReadOutcome::Ready(ready) = read.into_ready() else {
            panic!("the file is not read");
        };
        let schema = tenta_serving::ManifestProducer::decoder_binding_schema().unwrap();
        let binding = tenta_execution_artifact::BindingSchemaExpectation {
            id: schema.id().as_str().to_owned(),
            version: schema.version().get(),
            hash: schema.canonical_hash().clone(),
        };
        let metadata = tenta_serving::gemma4_artifact::gemma4_resident(ready.document(), &binding)
            .unwrap()
            .metadata;
        // the weights and constants spans as the file stores them
        let end = |span: u32| {
            metadata
                .sources
                .iter()
                .filter(|source| source.destination_span == span)
                .map(|source| (source.destination_offset + source.destination_length) as usize)
                .max()
                .unwrap_or(0)
        };
        let (mut weights, mut constants) = (vec![0_u8; end(0)], vec![0_u8; end(1)]);
        let mut file = std::fs::File::open(path).unwrap();
        for source in &metadata.sources {
            use std::io::{Read as _, Seek as _};
            let into = if source.destination_span == 0 {
                &mut weights
            } else {
                &mut constants
            };
            let at = source.destination_offset as usize;
            file.seek(std::io::SeekFrom::Start(source.source_byte_offset))
                .unwrap();
            file.read_exact(&mut into[at..at + source.destination_length as usize])
                .unwrap();
        }
        Some((metadata, weights, constants))
    }

    /// **A Gemma 4 engine on card 0** of the file at `path` over `seats` seats of `blocks` blocks a lane and passes of
    /// `max_rows` rows, every seat's lane its own blocks ([`own_blocks`]); `None` where the file is not here.
    fn gemma4_card_engine(
        path: &str,
        seats: usize,
        blocks: usize,
        max_rows: usize,
    ) -> Option<DenseEngine> {
        let (metadata, weights, constants) = gemma4_file(path)?;
        let card = Driver::load().unwrap().open(0).unwrap();
        let lanes = tenta_pool_runtime::KvRows::of(&metadata.shape)
            .unwrap()
            .lanes()
            .lanes()
            .len();
        let limits = EngineLimits {
            seats,
            pool_blocks: seats * lanes * blocks,
            max_blocks: blocks,
            max_rows,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = DenseEngine::from_gemma4(
            &card,
            &metadata,
            &(&weights[..], &constants[..]),
            limits,
            (false, None),
            0,
        )
        .unwrap();
        own_blocks(&mut engine, seats, blocks);
        Some(engine)
    }

    /// **Gemma 4 E2B's prompt chunks before the last step headless with the headed run's bits** (the pass that reads no
    /// row goes through no layer past the last that writes keys and values); see
    /// [`headless_chunks_answer_the_headed_bits`]. The prompt passes the sliding window of 512.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 E2B file"]
    fn gemma4_chunks_before_the_last_step_headless_with_the_headed_bits() {
        let path = tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf");
        let (seats, chunk, decodes) = (2, 128, 8);
        let prompt: Vec<u32> = std::iter::once(2)
            .chain((1..600).map(|i| 1_000 + token_of(23, i, 30_000)))
            .collect();
        let blocks = (prompt.len() + decodes + 1).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let Some(mut engine) = gemma4_card_engine(path, seats, blocks, chunk) else {
            skipped!("{path} is not here");
            return;
        };
        let tokens =
            headless_chunks_answer_the_headed_bits(&mut engine, blocks, &prompt, chunk, decodes);
        println!("gemma4 e2b: tokens {tokens:?}");
    }

    /// **Gemma 4's verify pass answers the sequential steps' bits** (the DFlash drafter's verify: up to sixteen rows of a
    /// seat): for a seat standing at several positions (block edges, and past the sliding window, where the sliding
    /// layers read only the window behind each row), a verify pass of K = 1..=16 proposed rows answers, row for row, the
    /// bits of K single-row steps; two and three seats' runs in one pass answer each seat's sequential bits. On the
    /// file at `path`, whose sliding window is `window`.
    fn gemma4_verify_answers_the_sequential_steps(path: &str, window: usize) {
        let seats = 3;
        let max_rows = 64;
        // every lane's row from entry 0 (origin 0): the sliding lanes' stride is their ring's bound, so the blocks stay
        // under it ([`super::super::dense_gemma4`]'s `lane_table_blocks`)
        let blocks = (window - 1 + max_rows).div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize);
        let Some(mut engine) = gemma4_card_engine(path, seats, blocks, max_rows) else {
            skipped!("{path} is not here");
            return;
        };
        let vocabulary = engine.shape().vocabulary.min(200_000);
        let token = |seed: u64, i: usize| 1_000 + token_of(seed, i, vocabulary - 1_000);
        let reach = blocks * CUDA_POOL_BLOCK_POSITIONS as usize;
        // a run from 13 crosses a block edge, one from 16 starts a block, one from 47 crosses the third edge, one past
        // the window
        let lengths = [1usize, 13, 16, 47, window + 9];
        let mut checked = 0;
        for (s, &length) in lengths.iter().enumerate() {
            let slot = (s % seats) as u32;
            let prompt: Vec<u32> = std::iter::once(2)
                .chain((1..length).map(|i| token(s as u64 + 1, i)))
                .collect();
            prefill(&mut engine, slot, &prompt, max_rows);
            let first = length as u32;
            for k in [1usize, 2, 3, 5, 8, 15, 16] {
                assert!(length + k <= reach, "a run past the seat's blocks");
                let proposed: Vec<u32> = (0..k)
                    .map(|i| token(100 + s as u64 * 10 + k as u64, i))
                    .collect();
                let reference = sequential(&mut engine, slot, first, &proposed);
                let stepper: &mut dyn StepEngine = &mut engine;
                stepper
                    .verify_step(&[SpeculativeRun {
                        slot,
                        first,
                        tokens: proposed.clone(),
                    }])
                    .unwrap();
                let verified: Vec<Vec<f32>> = (0..k).map(|r| stepper.logits(r).unwrap()).collect();
                assert_eq!(
                    first_difference(&reference, &verified),
                    None,
                    "seat at {first}, K = {k}: (row, element, sequential, verify)"
                );
                checked += k;
            }
        }
        // several seats' runs in one pass: seat 0 at 13 with 16 rows, seat 1 past the window with 7, seat 2 at 100 with 3
        let states = [(0u32, 13usize, 16usize), (1, window + 3, 7), (2, 100, 3)];
        for runs_in_pass in [2usize, 3] {
            let mut runs = Vec::new();
            let mut references = Vec::new();
            for (n, &(slot, length, k)) in states.iter().take(runs_in_pass).enumerate() {
                let prompt: Vec<u32> = std::iter::once(2)
                    .chain((1..length).map(|i| token(50 + n as u64, i)))
                    .collect();
                prefill(&mut engine, slot, &prompt, max_rows);
                let proposed: Vec<u32> = (0..k).map(|i| token(500 + n as u64, i)).collect();
                references.extend(sequential(&mut engine, slot, length as u32, &proposed));
                runs.push(SpeculativeRun {
                    slot,
                    first: length as u32,
                    tokens: proposed,
                });
            }
            let stepper: &mut dyn StepEngine = &mut engine;
            stepper.verify_step(&runs).unwrap();
            let verified: Vec<Vec<f32>> = (0..references.len())
                .map(|r| stepper.logits(r).unwrap())
                .collect();
            assert_eq!(
                first_difference(&references, &verified),
                None,
                "{runs_in_pass} seats' runs in one pass: (row, element, sequential, verify)"
            );
            checked += references.len();
        }
        println!("{path}: {checked} verify rows equal their sequential steps bit for bit");
    }

    /// [`gemma4_verify_answers_the_sequential_steps`] on Gemma 4 E2B (sliding window 512, shared-key layers).
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 E2B file"]
    fn gemma4_e2b_verify_answers_the_sequential_steps_bits() {
        gemma4_verify_answers_the_sequential_steps(
            tenta_test_models::path("bench/gemma-4-E2B_q4_0-it.gguf"),
            512,
        );
    }

    /// **A deferred prompt append writes the context's bits of one in line** (Gemma 4 31B's DFlash drafter, a drafter image of
    /// its geometry): a prompt of nine passes of 112 rows and a last of 80 on seat 0, every append waiting for the drafter's
    /// next use (the eight slots full past the eighth pass, so the oldest is queued before a pass), against the same prompt
    /// on seat 1 with each pass's append queued right behind it, and on seat 0 again through ordinary passes (no prompt:
    /// each append in line, its taps in slot 0, every pass past the narrow capture's 64 rows). The drafter's keys and values
    /// over every position are the same bytes on all three roads, and not all zero. (The passes stay under the target's
    /// sliding ring of 1,024 plus a pass, as `gemma4_verify_answers_the_sequential_steps`' do.)
    ///
    /// **Mutation caught:** a slot reused before its append ran, a waiting append's positions or items overwritten by a
    /// later pass's, a waiting append queued after a later one.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 31B file"]
    fn a_deferred_prompt_append_writes_the_contexts_bits_of_one_in_line() {
        let path = tenta_test_models::path("bench/gemma-4-31B_q4_0-it.gguf");
        let (seats, chunk) = (2_usize, 112_usize);
        let length = 9 * chunk + 80;
        let blocks = length.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 1;
        let Some(mut engine) = gemma4_card_engine(path, seats, blocks, chunk) else {
            skipped!("{path} is not here");
            return;
        };
        let (model_dim, vocabulary) = (engine.shape().hidden as usize, engine.shape().vocabulary);
        let (shape, image) = crate::dense::test_drafter(model_dim, vocabulary);
        engine
            .attach_layered_drafter(&shape, DFlashEncoding::Q8_0, &image)
            .unwrap();
        let prompt: Vec<u32> = std::iter::once(2)
            .chain((1..length).map(|i| 1_000 + token_of(31, i, vocabulary - 1_000)))
            .collect();
        let rows_of = |slot: u32, c: usize, part: &[u32]| -> Vec<StepRow> {
            part.iter()
                .enumerate()
                .map(|(i, &token)| StepRow {
                    slot,
                    token,
                    position: (c * chunk + i) as u32,
                })
                .collect()
        };
        let context = |engine: &mut DenseEngine, slot: u32, road: &str| -> Vec<u8> {
            for (c, part) in prompt.chunks(chunk).enumerate() {
                let rows = rows_of(slot, c, part);
                match road {
                    "waiting" => engine.step_prompt(&rows, rows.len()).unwrap(),
                    "in line" => {
                        engine.step_prompt(&rows, rows.len()).unwrap();
                        engine.layered_drafter_queue_waiting().unwrap();
                    }
                    _ => engine.step(&rows, rows.len()).unwrap(),
                }
            }
            engine.layered_drafter_queue_waiting().unwrap();
            engine.settle().unwrap();
            let drafter = engine.layered_drafter_mut().unwrap();
            assert_eq!(
                drafter.contexts().held(slot as usize),
                Some(length),
                "{road}"
            );
            drafter.context_rows(slot as usize, length).unwrap()
        };
        let waiting = context(&mut engine, 0, "waiting");
        let in_line = context(&mut engine, 1, "in line");
        assert!(waiting.iter().any(|byte| *byte != 0), "a context of zeros");
        assert!(
            waiting == in_line,
            "a deferred prompt append's context is not the one appended in line"
        );
        let ordinary = context(&mut engine, 0, "ordinary");
        assert!(
            waiting == ordinary,
            "a prompt pass's context is not an ordinary pass's"
        );
        println!(
            "gemma4 31b drafter: {} context bytes equal on the three roads",
            waiting.len()
        );
    }

    /// **A narrow pass whose seats asked no draft waits, and writes the context's bits of one in line** (Gemma 4 31B's DFlash
    /// drafter, a drafter image of its geometry): two seats each write a prompt of 80 rows, then step 31 decode passes of
    /// one row a seat with no draft asked (one short of the idle passes that let a seat's context go), every append packed
    /// in the prompt slots (28 passes of two rows a slot at the engine's 112-row passes, so two slots); two other seats run
    /// the same rows with a draft asked before each step, so
    /// each append runs right behind its pass over the narrow capture. The drafter's keys and values over every position
    /// are the same bytes on both roads, and not all zero.
    ///
    /// **Mutation caught:** a packed pass's rows read from another row of its slot, its positions or items placed past what
    /// it uploaded, a slot packed past its rows, a packed append run on the half product.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 31B file"]
    fn a_deferred_decode_append_writes_the_contexts_bits_of_one_in_line() {
        let path = tenta_test_models::path("bench/gemma-4-31B_q4_0-it.gguf");
        let steps = tenta_pool_runtime::draft_contexts::DRAFTER_IDLE_PASSES as usize - 1;
        let (seats, chunk, prompt_rows) = (4_usize, 112_usize, 80_usize);
        let length = prompt_rows + steps;
        let blocks = 2 * length.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 2;
        let Some(mut engine) = gemma4_card_engine(path, seats, blocks, chunk) else {
            skipped!("{path} is not here");
            return;
        };
        let (model_dim, vocabulary) = (engine.shape().hidden as usize, engine.shape().vocabulary);
        let (shape, image) = crate::dense::test_drafter(model_dim, vocabulary);
        engine
            .attach_layered_drafter(&shape, DFlashEncoding::Q8_0, &image)
            .unwrap();
        let token = |seed: u64, i: usize| 1_000 + token_of(seed, i, vocabulary - 1_000);
        let contexts = |engine: &mut DenseEngine, pair: [u32; 2], asks: bool| -> Vec<Vec<u8>> {
            for (n, &slot) in pair.iter().enumerate() {
                let rows: Vec<StepRow> = (0..prompt_rows)
                    .map(|i| StepRow {
                        slot,
                        token: if i == 0 { 2 } else { token(40 + n as u64, i) },
                        position: i as u32,
                    })
                    .collect();
                engine.step_prompt(&rows, rows.len()).unwrap();
            }
            for step in 0..steps {
                if asks {
                    engine
                        .layered_drafter_mut()
                        .unwrap()
                        .ask_for_test(&pair.map(|slot| slot as usize));
                }
                let rows: Vec<StepRow> = pair
                    .iter()
                    .enumerate()
                    .map(|(n, &slot)| StepRow {
                        slot,
                        token: token(80 + n as u64, step),
                        position: (prompt_rows + step) as u32,
                    })
                    .collect();
                engine.step(&rows, 1).unwrap();
            }
            engine.layered_drafter_queue_waiting().unwrap();
            engine.settle().unwrap();
            let drafter = engine.layered_drafter_mut().unwrap();
            pair.iter()
                .map(|&slot| {
                    assert_eq!(
                        drafter.contexts().held(slot as usize),
                        Some(length),
                        "seat {slot}"
                    );
                    drafter.context_rows(slot as usize, length).unwrap()
                })
                .collect()
        };
        let waiting = contexts(&mut engine, [0, 1], false);
        let in_line = contexts(&mut engine, [2, 3], true);
        assert!(
            waiting[0].iter().any(|byte| *byte != 0),
            "a context of zeros"
        );
        assert!(
            waiting == in_line,
            "a deferred decode append's context is not the one appended in line"
        );
        println!(
            "gemma4 31b drafter: {} context bytes a seat equal on both roads",
            waiting[0].len()
        );
    }

    /// **A seat cut back over a step that the host threw away drafts on** (2026-12-26): two seats step together, a step more
    /// runs with other tokens, and the seats are cut back over it. They may draft where they stand, and behind their next
    /// step the drafter's keys and values are the bytes of two seats that never took the step.
    ///
    /// **Mutation.** Leave the context as long as it was: no draft begins at the seat's position, and this fails.
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 31B file"]
    fn a_seat_cut_back_over_a_discarded_step_drafts_on() {
        let path = tenta_test_models::path("bench/gemma-4-31B_q4_0-it.gguf");
        let (seats, chunk, prompt_rows, steps) = (4_usize, 112_usize, 80_usize, 3_usize);
        let length = prompt_rows + steps;
        let blocks = 2 * length.div_ceil(CUDA_POOL_BLOCK_POSITIONS as usize) + 2;
        let Some(mut engine) = gemma4_card_engine(path, seats, blocks, chunk) else {
            skipped!("{path} is not here");
            return;
        };
        let (model_dim, vocabulary) = (engine.shape().hidden as usize, engine.shape().vocabulary);
        let (shape, image) = crate::dense::test_drafter(model_dim, vocabulary);
        engine
            .attach_layered_drafter(&shape, DFlashEncoding::Q8_0, &image)
            .unwrap();
        let token = |seed: u64, i: usize| 1_000 + token_of(seed, i, vocabulary - 1_000);
        let mut contexts = |pair: [u32; 2], discards: bool| -> Vec<Vec<u8>> {
            for (n, &slot) in pair.iter().enumerate() {
                let rows: Vec<StepRow> = (0..prompt_rows)
                    .map(|i| StepRow {
                        slot,
                        token: if i == 0 { 2 } else { token(40 + n as u64, i) },
                        position: i as u32,
                    })
                    .collect();
                engine.step_prompt(&rows, rows.len()).unwrap();
            }
            let step = |engine: &mut DenseEngine, seed: u64, position: usize| {
                let row = |(n, &slot): (usize, &u32)| StepRow {
                    slot,
                    token: token(seed + n as u64, position),
                    position: position as u32,
                };
                let rows: Vec<StepRow> = pair.iter().enumerate().map(row).collect();
                engine.step(&rows, 1).unwrap();
            };
            for position in prompt_rows..length - 1 {
                step(&mut engine, 80, position);
            }
            if discards {
                step(&mut engine, 90, length - 1);
                for slot in pair {
                    // the fault itself: a context a position longer than its seat drafts nothing
                    assert!(!engine.dflash_can_draft(slot as usize, length - 1));
                    engine.dflash_cut_to(slot as usize, length - 1);
                }
            }
            for slot in pair {
                assert!(
                    engine.dflash_can_draft(slot as usize, length - 1),
                    "seat {slot} drafts no more"
                );
            }
            step(&mut engine, 80, length - 1);
            engine.layered_drafter_queue_waiting().unwrap();
            engine.settle().unwrap();
            let drafter = engine.layered_drafter_mut().unwrap();
            pair.iter()
                .map(|&slot| {
                    let slot = slot as usize;
                    assert_eq!(drafter.contexts().held(slot), Some(length), "seat {slot}");
                    drafter.context_rows(slot, length).unwrap()
                })
                .collect()
        };
        let never = contexts([0, 1], false);
        let cut = contexts([2, 3], true);
        assert!(never[0].iter().any(|byte| *byte != 0), "a context of zeros");
        assert!(never == cut, "the context behind a discarded step moved");
    }

    /// [`gemma4_verify_answers_the_sequential_steps`] on Gemma 4 31B (sliding window 1,024, the DFlash drafter's target).
    #[test]
    #[ignore = "a GPU process: opens card 0 and reads the Gemma 4 31B file"]
    fn gemma4_31b_verify_answers_the_sequential_steps_bits() {
        gemma4_verify_answers_the_sequential_steps(
            tenta_test_models::path("bench/gemma-4-31B_q4_0-it.gguf"),
            1_024,
        );
    }
}
