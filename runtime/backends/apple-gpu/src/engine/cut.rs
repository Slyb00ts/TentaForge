// =============================================================================
// File: engine/cut.rs
// Description: The dense engine's prompt pass cut by its layers (ABI 80): what a stopped pass keeps, the buffers it trades places with, and the layers its next segment runs, for Gemma 4's program and the Llama family's.
// Example: engine.set_prompt_cut(Some(budget)); let stopped = engine.prefill(&device, &arena, seat, &tokens, chunk, pick);
// =============================================================================

use super::{DenseEngine, EngineProgram, PassRun, PassScratch, Pick};
use crate::device::{MetalBuffer, MetalDevice};
use crate::hybrid::DflashDrive;
use crate::refusal::{AppleRefusal, AppleResult};
use tenta_schedule::layer_prices::LayerPrices;

/// **A dense prompt pass a cut left at a layer's end** (Gemma 4's program and the Llama family's; ABI 80, ADR-0013
/// amendment of 2026-12-10 on a prompt pass cut by its layers): the call it goes on with (its seat, first position, tokens and pick), the seat's table row of every
/// lane when it stopped (a word that moved a block gives the cut up), the layer it goes on from, and the rows the layers
/// before it left, each with the role it goes back into: the residual rows (role `0`) and, under Gemma 4's program, their
/// next layer's attention norm (role `2`) and the per-layer inputs (role `16`, where the model has them). The passes between its segments write over
/// the scratch's own roles, so these live in buffers of their own ([`PromptCuts::spares`] took their places).
pub(crate) struct HeldCut {
    pub(super) seat: usize,
    pub(super) first: usize,
    pub(super) tokens: Vec<u32>,
    pub(super) pick: Pick,
    pub(super) rows: Vec<Vec<u8>>,
    pub(super) next: usize,
    pub(super) kept: Vec<(usize, MetalBuffer)>,
    /// The drafter's taps its segments captured ([`PromptCuts::capture`]), where a drafter follows the pass.
    pub(super) capture: Option<MetalBuffer>,
}

/// **The dense engine's prompt pass cut by its layers** (ABI 80; Gemma 4's program and the Llama family's): the word's
/// budget, the segment the next pass runs, the cut held, the spares its kept rows trade places with, the drafter's second
/// capture and the last segment's time a layer.
#[derive(Default)]
pub(crate) struct PromptCuts {
    /// **The cut budget of the prompt word being run**: set by the plugin around a lone prompt chunk's `prefill_rows`,
    /// `None` otherwise.
    budget: Option<std::time::Duration>,
    /// **The layers the next pass runs** (set by `step_from` for the one pass of a chunk it cuts, taken by that pass
    /// whatever it answers), `None` every layer.
    segment_next: Option<crate::hybrid::cut::CutSegment>,
    /// **The prompt pass a cut left**, given up by any other pass naming its seat, by another cut's first segment and by
    /// every word that moves the seat ([`DenseEngine::drop_cut_of`]).
    held: Option<HeldCut>,
    /// **The buffers a cut's kept rows trade places with** ([`crate::placement::gemma4_cut_spare_buffers`]): held here
    /// while no cut is held (a held cut keeps the scratch's own and the scratch these), so no pass between two segments
    /// writes over the kept rows and none allocates.
    spares: Vec<MetalBuffer>,
    /// **The drafter's capture a cut pass writes its taps into** (a DFlash drafter attached, made at its attach and priced
    /// with it): the passes between its segments capture into the scratch's own capture or the drafter's stash, and the
    /// pass's last segment hands this one to the drafter's follow, the scratch's own becoming the next cut's.
    capture: Option<MetalBuffer>,
    /// **What a layer takes by the pass's rows and depth**, as the segments and the whole passes under a budget ran: how many layers the
    /// next segment runs.
    prices: LayerPrices,
    /// **The calls whose cuts were given up, and how often** (seat, first position, give-ups; one entry a seat): after
    /// two the pass runs whole, so two calls that give each other's cuts up cannot do so for ever, and neither resets the
    /// other's count.
    given_up: Vec<(usize, usize, usize)>,
    /// Tests: the layers every cut segment runs, in place of what its budget fits.
    #[cfg(test)]
    pub(crate) segment_layers: Option<usize>,
    /// Tests: the segments the cut passes ran.
    #[cfg(test)]
    pub(crate) segments_run: usize,
}

impl PromptCuts {
    /// **Gives up the cut held**: its kept rows go back among the spares, its drafter's taps to their buffer, and its call
    /// counts one give-up more.
    pub(super) fn drop_held(&mut self) {
        if let Some((seat, first)) = self.release_held() {
            match self.given_up.iter_mut().find(|(held, ..)| *held == seat) {
                Some(entry) if entry.1 == first => entry.2 += 1,
                Some(entry) => *entry = (seat, first, 1),
                None => self.given_up.push((seat, first, 1)),
            }
        }
    }

    /// **Lets the cut held go without counting it against its call**: its kept rows go back among the spares and its
    /// drafter's taps to their buffer, as [`Self::drop_held`] gives them, for a word that moves no seat (a drafter's
    /// attach or detach), so the call's next pass may cut again. Answers the call's `(seat, first position)`.
    fn release_held(&mut self) -> Option<(usize, usize)> {
        let cut = self.held.take()?;
        self.spares
            .extend(cut.kept.into_iter().map(|(_, buffer)| buffer));
        if cut.capture.is_some() {
            self.capture = cut.capture;
        }
        Some((cut.seat, cut.first))
    }

    /// Whether the cut held keeps the rows of `role`.
    pub(super) fn keeps(&self, role: usize) -> bool {
        self.held
            .as_ref()
            .is_some_and(|cut| cut.kept.iter().any(|(kept, _)| *kept == role))
    }

    /// The rows of `role` the cut held keeps, taken out of it.
    fn take_kept(&mut self, role: usize) -> Option<MetalBuffer> {
        let cut = self.held.as_mut()?;
        let at = cut.kept.iter().position(|(kept, _)| *kept == role)?;
        Some(cut.kept.swap_remove(at).1)
    }

    /// **The spare that takes a kept role's place**: the smallest at least `bytes` wide (else the widest), so the spares
    /// of unequal widths (the residual rows', the per-layer inputs') each go back into a role of their own width and no
    /// later pass re-cuts a role short of its rows.
    pub(super) fn take_spare(&mut self, bytes: usize) -> Option<MetalBuffer> {
        let fits = self
            .spares
            .iter()
            .enumerate()
            .filter(|(_, spare)| spare.byte_len() >= bytes)
            .min_by_key(|(_, spare)| spare.byte_len())
            .map(|(at, _)| at);
        let at = fits.or_else(|| {
            self.spares
                .iter()
                .enumerate()
                .max_by_key(|(_, spare)| spare.byte_len())
                .map(|(at, _)| at)
        })?;
        Some(self.spares.swap_remove(at))
    }

    /// **The segment the next pass runs**, taken whatever that pass answers; `None` for a pass no cut runs (`cuts` false).
    pub(super) fn take_segment(&mut self, cuts: bool) -> Option<crate::hybrid::cut::CutSegment> {
        self.segment_next.take().filter(|_| cuts)
    }

    /// **A pass over `seats` begins, of every layer or of `segment`**: any other pass naming a held cut's seat gives that
    /// cut up, and so does another cut pass's first segment (one set of kept rows); a pass between its segments that names
    /// another seat keeps it. Refused where it goes on from a cut no longer held.
    pub(super) fn begin(
        &mut self,
        mut seats: impl Iterator<Item = usize>,
        segment: Option<crate::hybrid::cut::CutSegment>,
    ) -> AppleResult<()> {
        let goes_on = segment.is_some_and(|segment| segment.from > 0);
        if goes_on {
            return if self.held.is_some() {
                Ok(())
            } else {
                Err(AppleRefusal::NotComputed(
                    "a prompt pass that goes on from a layer no cut left".to_owned(),
                ))
            };
        }
        if let Some(cut) = &self.held
            && (segment.is_some() || seats.any(|seat| seat == cut.seat))
        {
            self.drop_held();
        }
        Ok(())
    }

    /// **The buffer of `role` in the pass's set**: the rows the segment before kept, where the pass `goes_on` and it kept
    /// that role's, the scratch's `own` waiting among the spares; `own` for every other.
    pub(super) fn resume(&mut self, goes_on: bool, role: usize, own: MetalBuffer) -> MetalBuffer {
        match goes_on.then(|| self.take_kept(role)).flatten() {
            Some(rows) => {
                self.spares.push(own);
                rows
            }
            None => own,
        }
    }

    /// **The cut a pass goes on with has put its rows and taps in the set**: what it still holds (a row no role read) goes
    /// back among the spares, its taps to their buffer.
    pub(super) fn resumed(&mut self) {
        self.release_held();
    }

    /// **The buffer a segment writes the drafter's taps into**: the one the cut it `goes_on` with keeps, else the
    /// attach's, at least `bytes` wide. Never one allocated while serving: a cut pass that finds none as wide is refused
    /// by name ([`DenseEngine::cut_segment_of`] cuts only where one is held).
    pub(super) fn take_capture(&mut self, goes_on: bool, bytes: usize) -> AppleResult<MetalBuffer> {
        let own = goes_on
            .then(|| self.held.as_mut().and_then(|cut| cut.capture.take()))
            .flatten()
            .or_else(|| self.capture.take());
        match own {
            Some(own) if own.byte_len() >= bytes => Ok(own),
            own => {
                if own.is_some() {
                    self.capture = own;
                }
                Err(AppleRefusal::NotComputed(
                    "a cut prompt pass with no drafter's capture as wide as its taps".to_owned(),
                ))
            }
        }
    }

    /// **A segment's taps land** (`cutting`: it stopped before the last layer; `ran`: it was not refused): the taps held
    /// with the cut, and the capture the drafter's follow reads, behind the last segment. **There the two captures swap**:
    /// the cut one, holding every segment's taps, is followed and given back to the scratch under `role`; the scratch's
    /// own, untouched by the cut pass, is the next cut pass's. Nothing is allocated or dropped: the attach's two buffers
    /// stay the only two (a scratch's own not as wide is not taken, and the next cut pass then runs whole).
    pub(super) fn land_capture(
        &mut self,
        buffer: MetalBuffer,
        (cutting, ran): (bool, bool),
        scratch: &mut PassScratch,
        role: usize,
    ) -> (Option<MetalBuffer>, Option<MetalBuffer>) {
        if !ran {
            self.capture = Some(buffer);
            return (None, None);
        }
        if cutting {
            return (Some(buffer), None);
        }
        self.capture = scratch
            .role_bytes(role)
            .is_some_and(|bytes| bytes >= buffer.byte_len())
            .then(|| scratch.take_kept(role))
            .flatten();
        (None, Some(buffer))
    }

    /// **A segment stopped before the last layer**: the call goes on from the layer it reached, its time a layer (since
    /// `began`, over `rows` rows) sizing the next segment. Answers what the pass answers: the cut's refusal, or, where
    /// the spares did not take the places of all `kept_roles` roles it keeps, a refusal by name that holds no cut.
    pub(super) fn stop(
        &mut self,
        segment: crate::hybrid::cut::CutSegment,
        (began, rows): (std::time::Instant, usize),
        cut: HeldCut,
        kept_roles: usize,
    ) -> AppleRefusal {
        let whole = cut.kept.len() == kept_roles;
        let call = (rows, cut.first + cut.tokens.len());
        self.prices
            .told(call, segment.to - segment.from, began.elapsed());
        self.held = Some(cut);
        if whole {
            return AppleRefusal::PromptPassCut;
        }
        self.release_held();
        AppleRefusal::NotComputed(
            "a cut prompt pass with fewer spares than the rows it keeps".to_owned(),
        )
    }

    /// **A pass of `runs` ran all its `layers` layers in one piece** since `began`: under a budget that is a price too, or one
    /// too low would run every pass behind it whole again.
    pub(super) fn ran_whole(
        &mut self,
        runs: &[super::PassRun],
        layers: usize,
        began: std::time::Instant,
    ) {
        if self.budget.is_some() {
            let rows = runs.iter().map(|run| run.count).sum();
            let ends = runs.iter().map(|run| run.first + run.count);
            let call = (rows, ends.max().unwrap_or_default());
            self.prices.told(call, layers, began.elapsed());
        }
    }

    /// **A pass over `seats` committed**: their calls start their give-ups again.
    pub(super) fn committed(&mut self, seats: impl Iterator<Item = usize> + Clone) {
        self.given_up
            .retain(|(held, ..)| seats.clone().all(|seat| seat != *held));
    }

    /// The spares and the kept rows together: what the scratch was cut with.
    fn rows_held(&self) -> usize {
        self.spares.len() + self.held.as_ref().map_or(0, |cut| cut.kept.len())
    }
}

impl DenseEngine {
    /// **Sets the cut budget of the prompt word about to run** (ABI 80), `None` after it.
    pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        self.cuts.budget = budget;
    }

    /// **Gives up the prompt pass a cut left on `seat`** (ABI 80): a word moved the seat, so the call's next prompt pass
    /// runs from the first layer. Nothing is given back: the cut wrote only positions past what the seat holds.
    pub(crate) fn drop_cut_of(&mut self, seat: usize) {
        if self.cuts.held.as_ref().is_some_and(|cut| cut.seat == seat) {
            self.cuts.drop_held();
        }
    }

    /// **Cuts the spares a cut pass's kept rows trade places with** ([`crate::placement::gemma4_cut_spare_buffers`],
    /// [`crate::placement::dense_cut_spare_buffers`], part of the pass's kept scratch), giving up any cut held.
    pub(super) fn cut_prompt_cut_spares(
        &mut self,
        device: &MetalDevice,
        chunk: u64,
    ) -> AppleResult<()> {
        let sizes = match &self.program {
            EngineProgram::Gemma4(program) => {
                crate::placement::gemma4_cut_spare_buffers(program.block(), chunk)
            }
            EngineProgram::Dense(plan) => {
                crate::placement::dense_cut_spare_buffers(plan.shape.hidden as u64, chunk)
            }
        }
        .ok_or(AppleRefusal::OutOfRange)?;
        self.cuts.drop_held();
        self.cuts.prices = LayerPrices::of_tiles(crate::kernels::MPP_TOKENS_TILE_NARROW);
        self.cuts.given_up.clear();
        self.cuts.spares.clear();
        for bytes in sizes {
            let bytes = usize::try_from(bytes).map_err(|_| AppleRefusal::OutOfRange)?;
            self.cuts.spares.push(device.allocate(bytes.max(4))?);
        }
        Ok(())
    }

    /// **The bytes a cut pass keeps beside the scratch**: the spares and the rows a held cut keeps.
    #[cfg(test)]
    pub(super) fn prompt_cut_bytes(&self) -> usize {
        self.cuts
            .spares
            .iter()
            .chain(
                self.cuts
                    .held
                    .iter()
                    .flat_map(|cut| cut.kept.iter().map(|(_, buffer)| buffer)),
            )
            .map(MetalBuffer::allocated_bytes)
            .sum()
    }

    /// **The layers a drafter reads in this pass**: a segment that goes on captures what its first one did, whatever the
    /// drafter's rules say by now (half a pass's taps are no context); any other pass captures where the drafter follows and
    /// a seat of its feeds it.
    pub(super) fn segment_captures(
        &self,
        segment: Option<crate::hybrid::cut::CutSegment>,
        infos: &[PassRun],
    ) -> Vec<usize> {
        let captures = match &self.cuts.held {
            Some(cut) if segment.is_some_and(|segment| segment.from > 0) => cut.capture.is_some(),
            _ => {
                self.dflash_follows()
                    && self.dflash_pass_feeds(infos.iter().map(|info| (info.seat, info.first)))
            }
        };
        if captures {
            self.dflash_capture_layers()
        } else {
            Vec::new()
        }
    }

    /// **Keeps the drafter's second capture** a cut pass's segments write (made at the attach, priced with it), or lets
    /// it go (`None`, the drafter detached). Either way a cut held is let go (its taps were the drafter's before),
    /// counting no give-up against its call: the attach moved no seat.
    pub(super) fn keep_cut_capture(&mut self, buffer: Option<MetalBuffer>) {
        self.cuts.release_held();
        self.cuts.capture = buffer;
    }

    /// The seat's table row of every lane, as a cut compares them.
    pub(super) fn seat_rows(&self, seat: usize) -> Option<Vec<Vec<u8>>> {
        let lanes = match &self.program {
            EngineProgram::Gemma4(program) => program.lanes.lanes().len(),
            EngineProgram::Dense(_) => 1,
        };
        (0..lanes.max(1))
            .map(|lane| {
                self.pool
                    .lane_row(seat, lane)
                    .ok()
                    .map(|row| row.as_bytes().to_vec())
            })
            .collect()
    }

    /// **The layers a lone prompt chunk of `tokens` from `first` (answering `pick`) runs before its cut** (ABI 80): where
    /// the word carries a budget, the chunk is one pass on a pool whole on the device (no streamed weights, no stream
    /// window, no store below), no layer instrument is on, the spares are cut, a drafter that follows has its second capture
    /// (and, under Gemma 4's program, the pass is too wide for its stash), and the call was not given up twice: the layers
    /// from where a cut of the same call (the same seat, position, tokens and pick, over the same blocks) left it (else
    /// the first) that fit the budget by what a layer of this pass takes ([`LayerPrices::stop`]); a segment that would reach the prefill skip's layer runs to the end. `None`
    /// runs every layer. Read before the seat moves.
    pub(super) fn cut_segment_of(
        &self,
        seat: usize,
        first: usize,
        tokens: &[u32],
        chunk: usize,
        pick: Pick,
    ) -> Option<crate::hybrid::cut::CutSegment> {
        let budget = self.cuts.budget?;
        // the layers, the rows a cut keeps, the prefill skip's layer and the widest pass whose taps the drafter's stash
        // takes (none under the Llama family's program), by program
        let (layers, spares, skip_from, stashed) = match &self.program {
            EngineProgram::Gemma4(program) => {
                let figures = program.figures();
                let spares = 2 + usize::from(figures.per_layer > 0);
                let stashed = crate::hybrid::DRAFTER_STASH_PASS_ROWS;
                (figures.layers, spares, program.skip_from, stashed)
            }
            EngineProgram::Dense(plan) => (plan.layers.len(), 1, None, 0),
        };
        let chunk = if self.pool.laned() {
            chunk.min(self.pool.ring_word())
        } else {
            chunk
        };
        let captured = self.dflash.is_none()
            || (tokens.len() > stashed
                && self
                    .cuts
                    .capture
                    .as_ref()
                    .or_else(|| self.cuts.held.as_ref().and_then(|cut| cut.capture.as_ref()))
                    .is_some_and(|own| own.byte_len() as u64 >= self.capture_kept));
        if tokens.is_empty()
            || tokens.len() > chunk
            || self.stream.is_some()
            || self.stream_window.is_some()
            || self.pool.jobs().has_store()
            || tenta_execution_artifact::gemma4_layers::on()
            || self.cuts.rows_held() != spares
            || !captured
            || self
                .cuts
                .given_up
                .iter()
                .any(|&(at, from, given)| at == seat && from == first && given >= 2)
        {
            return None;
        }
        let from = match &self.cuts.held {
            Some(cut)
                if cut.seat == seat
                    && cut.first == first
                    && self.pool.held(seat) == first
                    && cut.tokens == tokens
                    && cut.pick == pick
                    && self.seat_rows(seat).is_some_and(|rows| rows == cut.rows) =>
            {
                cut.next
            }
            _ => 0,
        };
        let call = (tokens.len(), first + tokens.len());
        let mut to = self.cuts.prices.stop((from, layers), call, budget);
        #[cfg(test)]
        if let Some(run) = self.cuts.segment_layers {
            to = layers.min(from + run);
        }
        // the layers from the skip's on run with the last segment (their rows compacted to each run's last)
        if skip_from.is_some_and(|skip| to >= skip) {
            to = layers;
        }
        (from > 0 || to < layers).then_some(crate::hybrid::cut::CutSegment { from, to })
    }

    /// **Sets the layers the next pass runs** (ABI 80), taken by that pass.
    pub(super) fn set_cut_segment_next(&mut self, segment: Option<crate::hybrid::cut::CutSegment>) {
        self.cuts.segment_next = segment;
    }

    /// Tests: the layers every cut segment runs from now on (`None`: what its budget fits).
    #[cfg(test)]
    pub(crate) fn set_cut_segment_layers(&mut self, layers: Option<usize>) {
        self.cuts.segment_layers = layers;
    }

    /// Tests: the segments the cut passes ran so far.
    #[cfg(test)]
    pub(crate) fn cut_segments_run(&self) -> usize {
        self.cuts.segments_run
    }

    /// Tests: whether a cut is held.
    #[cfg(test)]
    pub(crate) fn holds_a_cut(&self) -> bool {
        self.cuts.held.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::{HeldCut, Pick, PromptCuts};

    fn held(seat: usize, first: usize) -> HeldCut {
        HeldCut {
            seat,
            first,
            tokens: Vec::new(),
            pick: Pick::Nothing,
            rows: Vec::new(),
            next: 0,
            kept: Vec::new(),
            capture: None,
        }
    }

    /// **A give-up counts against its call; a drafter's attach lets the cut go uncounted** (ABI 80): `drop_held` counts
    /// one give-up of the held call each time, `release_held` (the attach's and the detach's) lets the cut go and counts
    /// nothing, so an attach between two segments never pushes a call toward its whole pass.
    #[test]
    fn a_drafters_attach_lets_a_cut_go_uncounted() {
        let mut cuts = PromptCuts {
            held: Some(held(3, 512)),
            ..PromptCuts::default()
        };
        cuts.drop_held();
        assert!(cuts.held.is_none());
        assert_eq!(cuts.given_up, [(3, 512, 1)]);
        cuts.held = Some(held(3, 512));
        assert_eq!(cuts.release_held(), Some((3, 512)));
        assert!(cuts.held.is_none());
        assert_eq!(cuts.given_up, [(3, 512, 1)], "a release counts nothing");
        assert_eq!(cuts.release_held(), None);
        cuts.held = Some(held(3, 512));
        cuts.drop_held();
        assert_eq!(cuts.given_up, [(3, 512, 2)]);
    }
}
