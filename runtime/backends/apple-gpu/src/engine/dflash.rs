// =============================================================================
// File: dflash.rs
// Description: The DFlash block-diffusion drafter on the dense Metal engine (TF-P02-104, the Bielik drafters and Gemma 4 31B's): what the drafter asks of the dense engine (its kernels, seats, embedding gather, head and the three product shapes), the residual rows its passes capture, and the hooks that keep the drafter's context following the seats.
// Example: engine.attach_dflash_image(&device, DflashImage::Bytes(&image), &shape)?;
// =============================================================================

//! The drafter's own computation is `hybrid::dflash`, the same for every engine that hosts one
//! ([`DflashDrive`]); this file is the dense engine's side of it. A dense target's passes capture
//! the residual stream after the layers the drafter names (a copy at the end of those layers, in
//! the pass's own command buffers), the drafter's context follows each pass from those rows, and
//! a verify pass that keeps fewer rows than it ran gives the context back the same rows.
//!
//! Nothing here is exact: the target's verify decides every token, so a stale or missing context can
//! only cost speed.

use super::*;
use crate::hybrid::{DflashDrive, DflashState, DrafterHost, DrafterWidths};

/// **The most live seats a dense target keeps its DFlash drafter's context for** (TF-P02-104, B1):
/// on the M5 Max, Bielik 7B Q4_K_M with its DFlash drafter against speculation off, per client, was
/// +100 / +32 / +6 / -10 % at 3 / 5 / 6 / 8 clients (`evidence/TF-P02-104/b1-apple-bielik-dflash.md`), the
/// capture copies and the append after every pass costing more than a block of drafts gains once the
/// batch is wide. Past this count the passes capture nothing and the context stops following (a
/// seat that missed passes does not draft again); the answer is the target's whichever way.
pub(crate) const DFLASH_LIVE_SEATS_MOST: usize = 6;

/// **The scratch role of the captured rows under Gemma 4's program**: past its 22 pass roles (`19` to `21` are its
/// W8A8 roles; the Llama-family program captures into its role `20`).
pub(crate) const GEMMA4_CAPTURE_ROLE: usize = 22;

/// **The steps a seat takes between its chain's breaks, and within which a draft ask keeps it unchained**: the drafter's
/// block of sixteen (AMD's rule for Gemma 4's drafter, `evidence/TF-P02-104/gemma4-dflash-series-amd-20261207.md`).
const DRAFT_GATE_BLOCK: usize = 16;

/// **Each seat's draft asks against its chained steps** (Gemma 4's program with a drafter, as AMD's): a chained step
/// holds the seat's next step prepared, and the host's gate drafts nothing over a prepared step, so a seat that asked a
/// draft within the last block of steps takes no chained step, and a seat that chained a block of steps breaks its chain
/// once so the gate may try its drafts again.
#[derive(Default)]
pub(crate) struct DraftGate {
    /// Whether each seat asked a draft since its last step.
    asking: Vec<bool>,
    /// The steps each seat took since it last asked.
    since_ask: Vec<usize>,
    /// The chained steps each seat took since its last ordinary one.
    chained: Vec<usize>,
}

impl DraftGate {
    fn grown(&mut self, seat: usize) {
        if self.asking.len() <= seat {
            self.asking.resize(seat + 1, false);
            self.since_ask.resize(seat + 1, usize::MAX);
            self.chained.resize(seat + 1, 0);
        }
    }

    /// `seat` asked a draft.
    pub(crate) fn asked(&mut self, seat: usize) {
        self.grown(seat);
        self.asking[seat] = true;
    }

    /// `seats` took a step, chained or not.
    pub(crate) fn stepped(&mut self, seats: impl Iterator<Item = usize>, chained: bool) {
        for seat in seats {
            self.grown(seat);
            self.since_ask[seat] = if std::mem::take(&mut self.asking[seat]) {
                0
            } else {
                self.since_ask[seat].saturating_add(1)
            };
            self.chained[seat] = if chained { self.chained[seat] + 1 } else { 0 };
        }
    }

    /// `seat` starts again: no ask, no chain.
    pub(crate) fn reset(&mut self, seat: usize) {
        self.grown(seat);
        self.asking[seat] = false;
        self.since_ask[seat] = usize::MAX;
        self.chained[seat] = 0;
    }

    /// Why a seat whose drafter context could draft may not chain, or `None`.
    fn refusal(&self, seat: usize) -> Option<&'static str> {
        if self.since_ask.get(seat).copied().unwrap_or(usize::MAX) < DRAFT_GATE_BLOCK {
            return Some("a seat that drafts takes no chained step");
        }
        if self.chained.get(seat).copied().unwrap_or(0) >= DRAFT_GATE_BLOCK {
            return Some("a seat that can draft breaks its chain once a block");
        }
        None
    }
}

impl DenseEngine {
    /// **The host's gate let `seat`'s request go** (ABI 86, [`DflashDrive::dflash_let_go`]).
    pub(crate) fn let_go_drafting(&mut self, seat: usize) {
        self.dflash_let_go(seat);
    }

    /// Whether the host's gate let `seat` go and its next request has not started (ABI 86).
    pub(crate) fn drafter_let_go(&self, seat: usize) -> bool {
        self.dflash_let_go_of(seat)
    }

    /// **Where the prompt of `seat`'s next prefill call ends** (ABI 48): the drafter's follows skip the rows its ring
    /// will not hold by then ([`DflashDrive::dflash_note_prompt_end`]).
    pub(crate) fn note_prompt_end(&mut self, seat: usize, prompt_end: Option<usize>) {
        self.dflash_note_prompt_end(seat, prompt_end);
    }

    /// Whether the drafter's context follows the passes now: under the Llama-family program, live seats do not outnumber
    /// [`DFLASH_LIVE_SEATS_MOST`]; under Gemma 4's, always (its short passes plan their follows in the stash, so a wide
    /// batch keeps drafting).
    pub(super) fn dflash_follows(&self) -> bool {
        self.dflash.is_none()
            || matches!(self.program, EngineProgram::Gemma4(_))
            || (0..self.pool.seats())
                .filter(|&seat| self.pool.is_live(seat))
                .count()
                <= DFLASH_LIVE_SEATS_MOST
    }

    /// The scratch role the pass captures the drafter's rows into.
    pub(super) fn capture_role(&self) -> usize {
        match self.program {
            EngineProgram::Dense(_) => super::CAPTURE_ROLE,
            EngineProgram::Gemma4(_) => GEMMA4_CAPTURE_ROLE,
        }
    }

    /// **Why a chained round reaching `reaches` waits for the drafter**, or `None` ([`DraftGate`]): a round wider than a
    /// short pass the stash takes, or a seat whose drafter context could draft at its step that asked a draft lately or
    /// chained a block. `in_flight` rounds on the device are planned in the context already, so a seat's context stands
    /// at its position.
    pub(super) fn drafter_chain_refusal(&self, reaches: &[(usize, usize)]) -> Option<&'static str> {
        let state = self.dflash.as_ref()?;
        if !self.dflash_follows() {
            return None;
        }
        if reaches.len() > crate::hybrid::DRAFTER_STASH_PASS_ROWS {
            return Some("a chained round wider than the drafter's short pass");
        }
        // **a round that feeds the drafter plans its follows with no wait** (the hybrid's admission, the review of
        // 9869e6691, its first High): its taps go to the stash and each seat that feeds holds its ring and stands at its
        // step, so no ring is grown (no record made room for, no cache cut) while the round is on the device
        let steps: Vec<(usize, usize)> = reaches
            .iter()
            .map(|&(seat, reach)| (seat, reach.saturating_sub(1)))
            .collect();
        if self.dflash_pass_feeds(steps.iter().copied())
            && !self.dflash_chain_follows_unwaited(&steps)
        {
            return Some("a round whose drafter follows would run first takes no chained step");
        }
        reaches.iter().find_map(|&(seat, reach)| {
            // a seat the gate let go is drafted no more, so its gate holds no chained step back from its word on (ABI 86)
            if self.drafter_let_go(seat) {
                return None;
            }
            let position = reach.checked_sub(1)?;
            let held = state.held_at(seat)?;
            if held != position {
                return None;
            }
            self.draft_gate.refusal(seat)
        })
    }

    /// `seat` asked the drafter for a draft.
    pub(crate) fn note_draft_asked(&mut self, seat: usize) {
        self.draft_gate.asked(seat);
    }

    /// `seat` starts again from nothing: its gate too.
    pub(crate) fn reset_draft_gate(&mut self, seat: usize) {
        self.draft_gate.reset(seat);
    }

    /// **Notes what the target chose after each row of a pass** (its greedy pick or its draw),
    /// per seat, replacing the seat's last record, so a round of seats drafts in one pass before they
    /// ask. Only worth the scan beside other seats.
    pub(super) fn note_selected(&mut self, runs: &[(usize, usize, usize)], answers: &PassAnswers) {
        if self.pool.seats() < 2 || self.dflash.is_none() {
            return;
        }
        let mut row = 0;
        for &(seat, first, count) in runs {
            let mut record = Vec::with_capacity(count);
            for offset in 0..count {
                let Some(token) = answers.token(row + offset) else {
                    break;
                };
                record.push((first + offset, token));
            }
            if let Some(state) = self.dflash.as_mut()
                && let Some(slot) = state.selected_mut(seat)
            {
                slot.clone_from(&record);
            }
            row += count;
        }
    }

    /// **Lets the attached drafter's context follow a pass that just ran**, from the rows it
    /// captured; `runs` are `(seat, first position, rows, first row of the pass)`.
    pub(super) fn follow_drafter(
        &mut self,
        device: &MetalDevice,
        runs: &[(usize, usize, usize, usize)],
        chained: bool,
    ) {
        // each seat's feed note moves, and a seat the host's gate held plain its idle passes is let go (its ring given
        // back), so a pass of seats every one of which is let go captures nothing (`dflash_pass_feeds`)
        self.dflash_note_pass(runs);
        if chained {
            // **a chained decode round's follows take nothing** (the review of 9869e6691, its first High): planned with
            // no wait, no ring grown or taken while the round is on the device; a seat that holds no ring or does not
            // stand where its run begins is not followed, and a round that captured anywhere but the stash leaves its
            // seats' contexts unknown
            let follow: Vec<crate::hybrid::DflashRun> = runs
                .iter()
                .map(|&(seat, first, count, row)| crate::hybrid::DflashRun {
                    seat,
                    first,
                    count,
                    row,
                })
                .collect();
            match self.capture_stash.take() {
                Some(at) => self.dflash_follow_stashed_waiting(device, &follow, at, false),
                None => {
                    // (never dropped: the round on the device may still write it)
                    if let Some(buffer) = self.capture.take() {
                        self.drafter_keep_capture(buffer);
                        self.forget_drafter_context(runs.iter().map(|run| run.0));
                    }
                }
            }
            return;
        }
        if let Some(at) = self.capture_stash.take() {
            let follow: Vec<crate::hybrid::DflashRun> = runs
                .iter()
                .map(|&(seat, first, count, row)| crate::hybrid::DflashRun {
                    seat,
                    first,
                    count,
                    row,
                })
                .collect();
            self.dflash_follow_stashed(device, &follow, at);
            return;
        }
        if let Some(captured) = self.capture.take() {
            self.follow_dflash_runs(device, runs, captured);
        }
    }

    /// **`seats`' drafter contexts are unknown from here** (a pass that captured nothing for them): they draft nothing
    /// until they start again.
    pub(super) fn forget_drafter_context(&mut self, seats: impl Iterator<Item = usize>) {
        if let Some(state) = self.dflash.as_mut() {
            for seat in seats {
                state.forget(seat);
            }
        }
    }

    /// **Gives back what `seat` holds above `positions`, and its drafter's context with it**: a chained step the host
    /// discards (the seat beside it ended, or its own request did) is cut off the cache here, and a context that kept the
    /// step's position stands past the seat, where no draft begins, so the seat would draft nothing for the rest of its
    /// answer.
    pub(crate) fn truncate(
        &mut self,
        device: &MetalDevice,
        seat: usize,
        positions: usize,
    ) -> AppleResult<usize> {
        self.drop_cut_of(seat);
        let returned = self.pool.truncate(seat, positions)?;
        let held = self.pool.held(seat);
        // (the planned follows run and the one on the device settles only where the context is the longer one)
        if self
            .dflash
            .as_ref()
            .is_some_and(|state| state.held_at(seat).is_some_and(|context| context > held))
        {
            self.dflash_hold_at_most(device, seat, held);
        }
        Ok(returned)
    }

    /// Takes the drafter away.
    pub(crate) fn detach_dflash(&mut self) {
        self.dflash = None;
        self.capture = None;
        // (ABI 80) the cut pass's second capture goes with the drafter
        self.keep_cut_capture(None);
        self.release_drafter_rings();
    }
}

impl DrafterHost for DenseEngine {
    fn dflash_slot(&self) -> &Option<Box<DflashState>> {
        &self.dflash
    }

    fn dflash_slot_mut(&mut self) -> &mut Option<Box<DflashState>> {
        &mut self.dflash
    }

    fn drafter_kernels(&self) -> &KernelSet {
        &self.kernels
    }

    fn drafter_widths(&self) -> DrafterWidths {
        match &self.program {
            EngineProgram::Dense(plan) => DrafterWidths {
                hidden: plan.shape.hidden,
                vocabulary: plan.vocabulary,
            },
            EngineProgram::Gemma4(program) => DrafterWidths {
                hidden: program.figures().hidden,
                vocabulary: program.figures().vocabulary,
            },
        }
    }

    fn drafter_target_layers(&self) -> usize {
        match &self.program {
            EngineProgram::Dense(plan) => plan.layers.len(),
            EngineProgram::Gemma4(program) => program.figures().layers,
        }
    }

    fn drafter_pass_chunk(&self) -> u64 {
        self.pass_chunk
    }

    fn drafter_capture_at(&mut self, buffer: MetalBuffer) {
        self.capture_kept = buffer.byte_len() as u64;
        let role = self.capture_role();
        self.scratch.keep(role, buffer);
    }

    fn drafter_follows_behind(&self) -> bool {
        // every follow goes behind its pass (2026-12-17): a follow waited for after each pass held the host off the next
        // round, which cost Gemma 4 12B eight clients 3.6 % with its drafter attached
        true
    }

    fn drafter_stashes(&self) -> bool {
        // Gemma 4's program plans its short passes' follows in the stash (its chained rounds leave their rows there);
        // the Llama-family program follows each pass at once
        matches!(self.program, EngineProgram::Gemma4(_))
    }

    fn drafter_keep_capture(&mut self, buffer: MetalBuffer) {
        let role = self.capture_role();
        self.scratch.keep_within(role, buffer, self.capture_kept);
    }

    fn drafter_keep_cut_capture(&mut self, buffer: MetalBuffer) {
        self.keep_cut_capture(Some(buffer));
    }

    fn drafter_seats(&self) -> usize {
        self.pool.seats()
    }

    fn drafter_held(&self, seat: usize) -> usize {
        self.pool.held(seat)
    }

    fn drafter_verify_pending(&self, seat: usize) -> bool {
        self.verify_pending(seat)
    }

    fn drafter_ring_charge(&self, buffers: usize, bytes: usize) -> u64 {
        self.ring_charge(buffers, bytes)
    }

    fn drafter_room_for_rings(&mut self, device: &MetalDevice, charge: u64) -> AppleResult<()> {
        if self.seats().budget().is_none() {
            return Ok(());
        }
        self.room_for_record(device, charge)
    }

    fn drafter_hold_rings(&mut self, charge: u64) -> AppleResult<()> {
        self.hold_drafter_rings(charge)
    }

    fn drafter_pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        self.seats_mut()
    }

    fn drafter_rotary_position(&self, _seat: usize, index: usize) -> usize {
        index
    }

    fn drafter_set_rows_mode(&mut self, on: bool) {
        self.rows_mode = on;
    }

    fn drafter_blocked(&self) -> Option<&'static str> {
        // nothing blocks it: a streamed run's pass leaves the captured rows in its set as a resident one's does (the
        // layers a drafter reads may lie in different command buffers of one pass), and the drafter's own weights are
        // its image, never the target's streamed layers; Gemma 4's walk captures the taps too
        None
    }

    fn drafter_product_view<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        weights: MetalView<'s>,
        format: BlockFormat,
        (rows, columns, shift): (u32, u32, u32),
        tokens: u32,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        let kernels = &self.kernels;
        // A product that starts a group of products sharing an input drops the previous group's
        // conversion, whether or not it makes one itself.
        if convert {
            self.half_ready.set(self.half_given.take());
        }
        if kernels.nax_decode_serves(format, columns)
            && (self.rows_mode || tokens < crate::kernels::MPP_MIN_TOKENS)
        {
            let shape = GemvShape::new(format, rows, columns)?.with_group_shift(shift)?;
            let mut ordered = convert;
            if !self.half_ready.get() {
                batch.encode(move |set| {
                    let ([source], [copy]) = set.slots([input], [half])?;
                    kernels.convert_f16(tokens * columns, source, copy)
                })?;
                self.half_ready.set(true);
                ordered = true;
            }
            if ordered {
                batch.encode(move |set| {
                    let ([copy], [output]) = set.slots([half], [output])?;
                    kernels.gemv_nax_decode(shape, tokens, weights, copy, output)
                })?;
            } else {
                batch.encode_unordered(move |set| {
                    let ([copy], [output]) = set.slots([half], [output])?;
                    kernels.gemv_nax_decode(shape, tokens, weights, copy, output)
                })?;
            }
            return Ok(());
        }
        if kernels.mpp_gemm_serves(format, tokens, columns) {
            let mut ordered = convert;
            if !self.half_ready.get() {
                batch.encode(move |set| {
                    let ([source], [copy]) = set.slots([input], [half])?;
                    kernels.convert_f16(tokens * columns, source, copy)
                })?;
                self.half_ready.set(true);
                ordered = true;
            }
            let shape = GemmShape::new(format, tokens, rows, columns)?.with_group_shift(shift)?;
            if ordered {
                batch.encode(move |set| {
                    let ([copy], [output]) = set.slots([half], [output])?;
                    kernels.gemm_mpp_f16(shape, weights, copy, output)
                })?;
            } else {
                batch.encode_unordered(move |set| {
                    let ([copy], [output]) = set.slots([half], [output])?;
                    kernels.gemm_mpp_f16(shape, weights, copy, output)
                })?;
            }
            return Ok(());
        }
        Err(KernelSet::product_refusal(format, columns).into())
    }

    fn drafter_head<'s>(
        &'s self,
        batch: &mut MetalBatch<'s>,
        arena: &ArenaView<'s>,
        rows: u32,
        words: Option<(u32, u32)>,
        input: usize,
        output: usize,
        half: usize,
        convert: bool,
    ) -> AppleResult<()> {
        // Gemma 4's head is its tied embedding (the drafter's soft cap changes no greedy proposal); Muse Glimmer's drafter
        // reads its untied head's `W h` before the logit scale, as Meta's assistant was trained (the selector adds its paths'
        // scores to them: at `m · (W h)` its card test proposes 1.60 tokens of the continuation a draft where it proposes
        // 2.44)
        let head = match &self.program {
            EngineProgram::Dense(plan) => plan.head,
            EngineProgram::Gemma4(program) => program.head_plane(),
        };
        let head = match words {
            Some((first, count)) => crate::engine::plane_rows(head, first, count)?,
            None => head,
        };
        // tests: the head left out of the draft pass, its cost the pass's without it (`muse_glimmer_draft_split`)
        #[cfg(test)]
        if crate::device::ABLATED
            .with(|names| names.borrow().iter().any(|name| name == "drafter_head"))
        {
            return Ok(());
        }
        // the draft pass's set holds none of the target pass's INT8 scratch, so the head runs the exact road
        self.no_int8_scratch.set(true);
        let encoded = self.encode_product(
            batch,
            arena,
            LayerSource::Arena,
            head,
            rows,
            input,
            output,
            (half, convert),
        );
        self.no_int8_scratch.set(false);
        encoded
    }

    fn drafter_embedding<'a>(
        &self,
        arena: &ArenaView<'a>,
        rows: usize,
    ) -> AppleResult<(GatherShape, MetalView<'a>)> {
        // Gemma 4's table in its own encoding, its rows raw: the drafter's block rows take no `sqrt(hidden)` scale (the
        // publisher's `input_embedding_scale` is one)
        if let EngineProgram::Gemma4(program) = &self.program {
            let figures = program.figures();
            let embedding = program.embedding_plane();
            let gather = GatherShape::new(
                super::format_of(embedding.kind)?,
                narrow(figures.vocabulary, "vocabulary")?,
                narrow(figures.hidden, "width")?,
                narrow(rows, "rows")?,
            )?
            .with_group_shift(embedding.group_shift)?;
            let table = self.weights(arena, embedding)?;
            return Ok((gather, table));
        }
        let plan = self.dense_plan()?;
        let hidden = plan.shape.hidden;
        let format = if plan.embedding_row_bytes == hidden / 256 * BlockFormat::Q4K.block_bytes() {
            BlockFormat::Q4K
        } else if plan.embedding_row_bytes == hidden / 256 * BlockFormat::Q6K.block_bytes() {
            BlockFormat::Q6K
        } else {
            return Err(AppleRefusal::NotComputed(format!(
                "an embedding row of {} bytes is neither Q4_K nor Q6_K at width {hidden}",
                plan.embedding_row_bytes
            )));
        };
        let gather = GatherShape::new(
            format,
            narrow(plan.vocabulary, "vocabulary")?,
            narrow(hidden, "width")?,
            narrow(rows, "rows")?,
        )?;
        let offset = self.weights_base
            + usize::try_from(plan.embedding_offset).map_err(|_| AppleRefusal::OutOfRange)?;
        let table = arena.view(offset, gather.table_bytes())?;
        Ok((gather, table))
    }
}

impl DflashDrive for DenseEngine {}
