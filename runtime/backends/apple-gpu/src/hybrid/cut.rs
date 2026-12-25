// =============================================================================
// File: hybrid/cut.rs
// Description: A prompt pass of the hybrid engine stopped at a layer's end and gone on with later (ABI 80, ABI 82): what is
//              kept between its segments, the records its segments walk, and the layers a segment runs within its budget.
// Example: let mut cut = engine.open_cut(&seats, segment, captures); ... engine.close_cut(...)
// =============================================================================

//! **A cut pass commits nothing until its last segment.** Its first segment copies the record of every run's seat (each
//! recurrent layer's state and window, the Stream program's rings and history) and every segment walks that copy, so a cut
//! given up has nothing to give back. The rows a segment leaves for the next layer, and that layer's norm of them, trade
//! places with two spare buffers, so the passes between two segments write over neither. Both programs of the engine cut
//! this way: the Qwen3.5-style pass (`HybridEngine::pass`) and the Metal Stream program's.

use super::dflash::DflashDrive;
use super::{CAPTURE, HybridEngine};
use crate::device::{MetalBatch, MetalBuffer, MetalDevice};
use crate::kernels::KernelSet;
use crate::platform::Pick;
use crate::refusal::{AppleRefusal, AppleResult};
use tenta_schedule::layer_prices::LayerPrices;

/// **One run of a prompt pass a cut left** (ABI 80; a packed pass's, ABI 82): its seat, its first position, its tokens
/// and its pick, and what the seat held when the pass stopped (its block table row: a word that moved a block gives the
/// cut up).
struct CutRun {
    seat: usize,
    first: usize,
    tokens: Vec<u32>,
    pick: Pick,
    blocks: Vec<u8>,
}

/// **A prompt pass a cut left at a layer's end** (ABI 80, ADR-0013 amendment of 2026-12-10 on a prompt pass cut by its
/// layers; a packed pass of several seats' chunks, ABI 82, the amendment of 2026-12-11): the call it goes on with (its
/// runs, in call order), the layer it goes on from, and the rows and their next norm the layers before it left (in role
/// order). The records it walks are [`PassCuts::walked`], one a run.
struct HeldCut {
    runs: Vec<CutRun>,
    next: usize,
    kept: Vec<MetalBuffer>,
    /// The drafter's taps its segments captured ([`PassCuts::capture`]), where a drafter follows the pass.
    capture: Option<MetalBuffer>,
}

/// **The layers the next pass runs** (ABI 80): set by the word for a pass it cuts, taken by the pass whatever it answers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CutSegment {
    pub(crate) from: usize,
    pub(crate) to: usize,
}

/// **What the engine holds for the prompt passes it cuts**: the word's budget, the segment the next pass runs, the cut
/// held, and the buffers a cut takes in place of the pass's own.
#[derive(Default)]
pub(crate) struct PassCuts {
    /// **The cut budget of the prompt word being run** (ABI 80): set by the plugin around it, `None` otherwise.
    budget: Option<std::time::Duration>,
    /// **The layers the next pass runs** ([`CutSegment`]), `None` every layer.
    segment_next: Option<CutSegment>,
    /// **The prompt pass a cut left** ([`HeldCut`]), given up by any other pass naming its seat, by another cut's first
    /// segment and by every word that moves the seat ([`HybridEngine::drop_cut_of`]).
    held: Option<HeldCut>,
    /// **The two buffers a cut's kept rows trade places with**, as wide as the kept roles at the widest pass, held here
    /// while no cut is held (a held cut keeps the scratch's own two and the scratch these), so no pass between two
    /// segments writes over the kept rows and none allocates.
    spares: Vec<MetalBuffer>,
    /// **The records a cut prompt pass walks** in place of its seats' own (ABI 80; one a run of a packed pass, ABI 82):
    /// each one buffer a recurrent place, as wide as a seat's. Its first segment copies each run's seat's places in, every
    /// segment reads and writes them in the run's slots, and its last copies them back over the seats' own.
    walked: Vec<Vec<MetalBuffer>>,
    /// **What a layer takes by the pass's rows and depth**, as the segments and the whole passes under a budget ran: how many layers the
    /// next segment runs.
    prices: LayerPrices,
    /// **The drafter's capture a cut prompt pass writes its taps into** (ABI 80, a DFlash drafter attached): the passes
    /// run between its segments capture into the engine's own capture or the drafter's stash and leave this one alone,
    /// and the pass's last segment lands it as the engine's capture, so the drafter follows the cut pass with the taps an
    /// uncut pass captures. Made at the drafter's attach and priced with it, held by [`HeldCut::capture`] between segments.
    capture: Option<MetalBuffer>,
    /// Tests: the segments the cut passes ran.
    #[cfg(test)]
    segments_run: usize,
    /// Tests: the layers every cut segment runs, in place of what its budget fits.
    #[cfg(test)]
    segment_layers: Option<usize>,
}

impl PassCuts {
    /// **Cuts what a cut pass takes**: the two spares, as wide as the kept roles at the widest pass, and `records` records,
    /// each at the widths of `places` (the seat's recurrent places). What the working set prices beside the pass scratch.
    pub(super) fn make(
        &mut self,
        device: &MetalDevice,
        spares: [usize; 2],
        places: &[usize],
        records: usize,
    ) -> AppleResult<()> {
        self.give_up();
        self.prices = LayerPrices::of_tiles(crate::kernels::MPP_TOKENS_TILE_NARROW);
        self.spares.clear();
        for bytes in spares {
            self.spares.push(device.allocate(bytes.max(4))?);
        }
        self.walked.clear();
        for _ in 0..records {
            let record = places
                .iter()
                .map(|bytes| device.allocate((*bytes).max(4)))
                .collect::<Result<Vec<_>, _>>()?;
            self.walked.push(record);
        }
        Ok(())
    }

    /// **Gives up the cut held**: its kept rows go back among the spares, its drafter's taps to their buffer.
    fn give_up(&mut self) {
        if let Some(cut) = self.held.take() {
            self.spares.extend(cut.kept);
            if cut.capture.is_some() {
                self.capture = cut.capture;
            }
        }
    }

    /// The drafter's capture of a cut pass, with the cut held or without one.
    fn capture_held(&self) -> Option<&MetalBuffer> {
        self.capture
            .as_ref()
            .or_else(|| self.held.as_ref().and_then(|cut| cut.capture.as_ref()))
    }

    /// Tests: the bytes of what it keeps beside the pass scratch, in whole pages as Metal allocates them.
    #[cfg(test)]
    pub(super) fn kept_bytes(&self) -> usize {
        self.spares
            .iter()
            .chain(self.walked.iter().flatten())
            .chain(self.held.iter().flat_map(|cut| &cut.kept))
            .map(MetalBuffer::allocated_bytes)
            .sum()
    }
}

/// **A pass that runs a segment, while it runs** ([`HybridEngine::open_cut`]): what it took of the engine's
/// [`PassCuts`], every part of which goes back behind the pass, whatever it answers. A pass of every layer holds nothing.
pub(super) struct CutPass {
    segment: Option<CutSegment>,
    layers: usize,
    began: std::time::Instant,
    /// The rows the segment before kept, the last role's first.
    kept: Vec<MetalBuffer>,
    walked: Vec<Vec<MetalBuffer>>,
    /// The slots of the walked places in the pass's set, run after run, and where the seats' own begin behind them.
    slots: Vec<usize>,
    own_at: usize,
    capture: Option<MetalBuffer>,
    /// The rows and the taps this segment leaves for the next.
    left: Vec<MetalBuffer>,
    taps: Option<MetalBuffer>,
}

impl CutPass {
    /// Whether the pass goes on from a layer past the first.
    pub(super) fn goes_on(&self) -> bool {
        self.segment.is_some_and(|segment| segment.from > 0)
    }

    /// Whether the pass stops before the last layer, and so answers nothing.
    pub(super) fn stops(&self) -> bool {
        self.segment.is_some_and(|segment| segment.to < self.layers)
    }

    /// The layers the pass runs.
    pub(super) fn span(&self) -> std::ops::Range<usize> {
        self.segment
            .map_or(0..self.layers, |segment| segment.from..segment.to)
    }

    /// **The next kept role's buffer in the pass** (the roles asked in order): the rows the segment before left where the
    /// pass goes on, the scratch's `own` waiting among the spares; `own` for any other pass.
    pub(super) fn resume_rows(&mut self, cuts: &mut PassCuts, own: MetalBuffer) -> MetalBuffer {
        match self.kept.pop() {
            Some(rows) => {
                cuts.spares.push(own);
                rows
            }
            None => own,
        }
    }

    /// **The capture this segment writes `bytes` of taps into**: the attach's, never one allocated while serving. One too
    /// narrow, or none, is refused by name and stays held.
    pub(super) fn take_capture(&mut self, bytes: usize) -> AppleResult<MetalBuffer> {
        if self
            .capture
            .as_ref()
            .is_some_and(|own| own.byte_len() < bytes)
        {
            return Err(super::malformed(format!(
                "a cut prompt pass's taps take {bytes} bytes, past the drafter's cut capture"
            )));
        }
        self.capture.take().ok_or_else(|| {
            super::malformed("a cut prompt pass's taps with no cut capture held".to_owned())
        })
    }

    /// **Puts the walked records in the places of the runs' seats** (`extra_at` of each run: where its places stand in the
    /// set, `None` the active seat's), the seats' own behind every other buffer of the pass, run after run.
    pub(super) fn walk(
        &mut self,
        set: &mut Vec<MetalBuffer>,
        recurrent: &[usize],
        extra_at: impl ExactSizeIterator<Item = Option<usize>>,
    ) -> AppleResult<()> {
        if self.segment.is_none() {
            return Ok(());
        }
        let runs = extra_at.len();
        if self.walked.len() < runs
            || self.walked[..runs]
                .iter()
                .any(|record| record.len() != recurrent.len())
        {
            return Err(super::malformed(
                "a cut pass with no walked record a run".to_owned(),
            ));
        }
        self.own_at = set.len();
        for (extra_at, record) in extra_at.zip(&mut self.walked) {
            for (index, (place, copy)) in recurrent.iter().zip(record.drain(..)).enumerate() {
                let at = extra_at.map_or(*place, |at| at + index);
                let own = std::mem::replace(set.get_mut(at).ok_or(AppleRefusal::OutOfRange)?, copy);
                set.push(own);
                self.slots.push(at);
            }
        }
        Ok(())
    }

    /// The first segment copies the seats' records into the ones it walks.
    pub(super) fn encode_opening<'s>(
        &self,
        batch: &mut MetalBatch<'s>,
        kernels: &'s KernelSet,
    ) -> AppleResult<()> {
        if self.goes_on() {
            return Ok(());
        }
        self.copy_records(batch, kernels, |own, walked| (own, walked))
    }

    /// The last segment copies the records it walked over the seats' own.
    pub(super) fn encode_closing<'s>(
        &self,
        batch: &mut MetalBatch<'s>,
        kernels: &'s KernelSet,
    ) -> AppleResult<()> {
        if self.stops() {
            return Ok(());
        }
        self.copy_records(batch, kernels, |own, walked| (walked, own))
    }

    fn copy_records<'s>(
        &self,
        batch: &mut MetalBatch<'s>,
        kernels: &'s KernelSet,
        way: impl Fn(usize, usize) -> (usize, usize),
    ) -> AppleResult<()> {
        for (index, walked) in self.slots.iter().enumerate() {
            let (source, target) = way(self.own_at + index, *walked);
            batch.encode(move |set| {
                let ([source], [destination]) = set.slots([source], [target])?;
                kernels.copy_f32((source.byte_len() / 4) as u32, source, destination)
            })?;
        }
        Ok(())
    }

    /// **Puts the seats' own records back in their places**, the walked ones back among the engine's: before anything else
    /// is taken out of the pass's set.
    pub(super) fn unwalk(&mut self, set: &mut Vec<MetalBuffer>, places: usize) {
        if self.slots.is_empty() {
            return;
        }
        let owns = set.split_off(self.own_at.min(set.len()));
        let mut walked = Vec::with_capacity(owns.len());
        for (own, at) in owns.into_iter().zip(self.slots.drain(..)) {
            if let Some(slot) = set.get_mut(at) {
                walked.push(std::mem::replace(slot, own));
            }
        }
        let mut walked = walked.into_iter();
        for record in self.walked.iter_mut().filter(|record| record.is_empty()) {
            record.extend(walked.by_ref().take(places));
        }
    }

    /// **The buffer that goes back to the scratch for `rows`**, a kept role's behind an `answered` pass: a segment that
    /// stops keeps them for the next and gives a spare in their place.
    pub(super) fn leave_rows(
        &mut self,
        cuts: &mut PassCuts,
        rows: MetalBuffer,
        answered: bool,
    ) -> MetalBuffer {
        if !answered || !self.stops() {
            return rows;
        }
        match cuts.spares.pop() {
            Some(spare) => {
                self.left.push(rows);
                spare
            }
            None => rows,
        }
    }
}

impl HybridEngine {
    /// **Sets the cut budget of the prompt word about to run** (ABI 80), `None` after it.
    pub(crate) fn set_prompt_cut(&mut self, budget: Option<std::time::Duration>) {
        self.cuts.budget = budget;
    }

    /// **Gives up the prompt pass a cut left on `seat`** (ABI 80; on any run's seat of a packed pass, ABI 82): a word
    /// moved the seat, so the call's next prompt pass runs from the first layer. Nothing is given back: the cut pass
    /// walked a copy of each run's seat's record.
    pub(crate) fn drop_cut_of(&mut self, seat: usize) {
        if self
            .cuts
            .held
            .as_ref()
            .is_some_and(|cut| cut.runs.iter().any(|run| run.seat == seat))
        {
            self.cuts.give_up();
        }
    }

    /// **Whether the engine cuts a prompt pass of `seat`** (ABI 80; a run of a packed pass, ABI 82): whole on the device
    /// (no streamed weights, no disk tier), no DSpine drafter or feature dump following its passes (an MTP head follows the
    /// last segment, which holds every row; a DFlash drafter's taps go to the cut's own capture, landed there), the cut's
    /// spare rows and walked records made ([`PassCuts::make`]), each recurrent place of the seat as wide as its walked
    /// buffer and a whole number of the copy's four words, and no test's layer instrument.
    fn cuts_prompt_passes(&self, seat: usize) -> bool {
        #[cfg(test)]
        if self.stops_at_a_tests_layer() {
            return false;
        }
        let cuts = &self.cuts;
        // (the seat is brought in before its pass: its places are as wide as the active set's)
        self.pool.admit(seat).is_ok()
            && self.stream.is_none()
            && self.stream_window.is_none()
            && self.dspine.is_none()
            && self.dump.is_none()
            && cuts.spares.len() + cuts.held.as_ref().map_or(0, |cut| cut.kept.len()) == 2
            && !cuts.walked.is_empty()
            && cuts.walked.iter().all(|record| {
                record.len() == self.recurrent.len()
                    && self.recurrent.iter().zip(record).all(|(place, walked)| {
                        self.seat.get(*place).is_some_and(|own| {
                            own.byte_len() == walked.byte_len() && own.byte_len().is_multiple_of(16)
                        })
                    })
            })
            // a DFlash drafter's cut capture is held, as wide as the live one (else the pass runs whole, never refused)
            && (self.dflash.is_none()
                || cuts
                    .capture_held()
                    .is_some_and(|own| own.byte_len() as u64 >= self.capture_kept))
    }

    /// **The layers a prompt pass of `runs` (`(seat, first, tokens, pick)` a run) runs before its cut** (ABI 80: a lone
    /// prompt pass of one run; ABI 82: a packed pass of several seats' chunks): where the word carries a budget and the
    /// engine cuts every run's seat's pass ([`Self::cuts_prompt_passes`]), each run one pass of at most `chunk` rows, no
    /// image rows, no more runs than the records it walks: the layers from where a cut of the same call (the same runs in
    /// the same order, over the same blocks) left it (else the first) that fit the budget by what a layer of this pass takes
    /// ([`LayerPrices::stop`]). `None` runs every layer. Read before any seat moves (its blocks are compared before any is
    /// mapped).
    pub(super) fn cut_segment_of(
        &self,
        runs: &[(usize, usize, &[u32], Pick)],
        chunk: usize,
    ) -> Option<CutSegment> {
        let budget = self.cuts.budget?;
        if runs.is_empty()
            || runs.len() > self.cuts.walked.len()
            || runs.iter().any(|&(seat, _, tokens, _)| {
                tokens.is_empty() || tokens.len() > chunk || !self.cuts_prompt_passes(seat)
            })
        {
            return None;
        }
        let layers = self.plan.layers.len();
        let rows: usize = runs.iter().map(|run| run.2.len()).sum();
        let same = |cut: &&HeldCut| {
            cut.runs.len() == runs.len()
                && cut
                    .runs
                    .iter()
                    .zip(runs)
                    .all(|(held, &(seat, first, tokens, pick))| {
                        held.seat == seat
                            && held.first == first
                            && self.pool.held(seat) == first
                            && held.tokens == tokens
                            && held.pick == pick
                            && self
                                .pool
                                .row(seat)
                                .is_ok_and(|row| row.as_bytes() == held.blocks.as_slice())
                    })
        };
        let from = self
            .cuts
            .held
            .as_ref()
            .filter(same)
            .map_or(0, |cut| cut.next);
        let ends = runs.iter().map(|run| run.1 + run.2.len());
        let call = (rows, ends.max().unwrap_or_default());
        let to = self.cuts.prices.stop((from, layers), call, budget);
        #[cfg(test)]
        let to = self
            .cuts
            .segment_layers
            .map_or(to, |run| layers.min(from + run));
        (from > 0 || to < layers).then_some(CutSegment { from, to })
    }

    /// **Sets the layers the next pass runs** (ABI 80), taken by that pass.
    pub(super) fn set_segment_next(&mut self, segment: Option<CutSegment>) {
        self.cuts.segment_next = segment;
    }

    /// **The segment this pass runs**, taken whatever it answers: `None` every layer. Refused where it goes on from a cut
    /// the engine no longer holds, or where the pass is none a cut runs (`cuts` false).
    pub(super) fn take_segment(&mut self, cuts: bool) -> AppleResult<Option<CutSegment>> {
        let segment = self.cuts.segment_next.take();
        if segment.is_some_and(|segment| segment.from > 0) && self.cuts.held.is_none() {
            return Err(super::malformed(
                "a prompt pass goes on from a cut this engine no longer holds".to_owned(),
            ));
        }
        if segment.is_some() && !cuts {
            return Err(super::malformed(
                "a cut prompt pass that is a verify, of another seat than the active one, or of several runs not packed"
                    .to_owned(),
            ));
        }
        Ok(segment)
    }

    /// **The layers a drafter reads in this pass**: a segment that goes on captures what its first one did, whatever the
    /// drafter's idle rule says by now; `fresh` answers for every other pass.
    pub(super) fn segment_captures(
        &self,
        segment: Option<CutSegment>,
        fresh: impl FnOnce(&Self) -> Vec<usize>,
    ) -> Vec<usize> {
        match &self.cuts.held {
            Some(cut) if segment.is_some_and(|segment| segment.from > 0) => {
                if cut.capture.is_some() {
                    self.dflash_capture_layers()
                } else {
                    Vec::new()
                }
            }
            _ => fresh(self),
        }
    }

    /// **A pass over `seats` begins, of every layer or of `segment`** (ABI 80), with the drafter's taps where `captures`.
    /// Any other pass naming a held cut's seat gives that cut up, and so does another cut pass's first segment (one set of
    /// kept rows); a pass between its segments that names other seats keeps it.
    pub(super) fn open_cut(
        &mut self,
        seats: impl Iterator<Item = usize>,
        segment: Option<CutSegment>,
        captures: bool,
    ) -> CutPass {
        let goes_on = segment.is_some_and(|segment| segment.from > 0);
        if segment.is_some() && !goes_on {
            self.cuts.give_up();
        } else if !goes_on {
            for seat in seats {
                self.drop_cut_of(seat);
            }
        }
        let mut resumed = if goes_on { self.cuts.held.take() } else { None };
        let mut kept = resumed
            .as_mut()
            .map(|cut| std::mem::take(&mut cut.kept))
            .unwrap_or_default();
        kept.reverse();
        // (taps no segment goes on with are the next cut pass's buffer again)
        let taps = resumed.and_then(|cut| cut.capture);
        if taps.is_some() {
            self.cuts.capture = taps;
        }
        CutPass {
            segment,
            layers: self.plan.layers.len(),
            began: std::time::Instant::now(),
            kept,
            walked: if segment.is_some() {
                std::mem::take(&mut self.cuts.walked)
            } else {
                Vec::new()
            },
            slots: Vec::new(),
            own_at: 0,
            capture: if segment.is_some() && captures {
                self.cuts.capture.take()
            } else {
                None
            },
            left: Vec::new(),
            taps: None,
        }
    }

    /// **A segment's taps behind the pass**: kept with the cut by a segment that stops, landed as the engine's capture by
    /// the last one, back in their buffer behind a pass that failed.
    ///
    /// **The two captures swap** (TF-P02-140): the cut one, holding the last segment's taps, is the live one the follow
    /// reads and the scratch keeps; the live one the scratch held is the next cut pass's. Nothing is allocated or dropped:
    /// the attach's two buffers stay the only two (a live one the scratch did not hold as wide is not taken: the next cut
    /// pass then finds no cut capture and runs whole, [`Self::cuts_prompt_passes`]).
    pub(super) fn land_cut_taps(&mut self, cut: &mut CutPass, taps: MetalBuffer, answered: bool) {
        if !answered {
            self.cuts.capture = Some(taps);
        } else if cut.stops() {
            cut.taps = Some(taps);
        } else {
            self.cuts.capture = self
                .scratch
                .role_bytes(CAPTURE)
                .is_some_and(|bytes| bytes >= taps.byte_len())
                .then(|| self.scratch.take_kept(CAPTURE))
                .flatten();
            self.capture = Some(taps);
        }
    }

    /// **The pass's teardown gives back what it took of the engine's cuts**, whatever it answered: the walked records, the
    /// rows and the capture a pass refused before it used them.
    pub(super) fn return_cut(&mut self, cut: &mut CutPass) {
        if cut.segment.is_some() {
            self.cuts.walked = std::mem::take(&mut cut.walked);
        }
        self.cuts.spares.append(&mut cut.kept);
        if cut.capture.is_some() {
            self.cuts.capture = cut.capture.take();
        }
    }

    /// **A pass that answered ends its cut or leaves one** (ABI 80): a segment that stopped before the last layer committed
    /// nothing, so the call (`runs`, `(seat, first, tokens, pick)` a run, of `rows` rows) goes on from the layer it reached,
    /// its time a layer sizing the next segment, and the seats stand where they stood.
    ///
    /// # Errors
    ///
    /// [`AppleRefusal::PromptPassCut`] behind such a segment.
    pub(super) fn close_cut<'t>(
        &mut self,
        cut: CutPass,
        runs: impl Iterator<Item = (usize, usize, &'t [u32], Pick)> + Clone,
        rows: usize,
    ) -> AppleResult<()> {
        let ends = runs
            .clone()
            .map(|(_, first, tokens, _)| first + tokens.len());
        let call = (rows, ends.max().unwrap_or_default());
        let Some(segment) = cut.segment else {
            // (a price too, or one too low would run every pass behind it whole again)
            if self.cuts.budget.is_some() {
                self.cuts.prices.told(call, cut.layers, cut.began.elapsed());
            }
            return Ok(());
        };
        #[cfg(test)]
        {
            self.cuts.segments_run += 1;
        }
        if !cut.stops() {
            return Ok(());
        }
        self.cuts
            .prices
            .told(call, segment.to - segment.from, cut.began.elapsed());
        // the call a cut goes on with: each run as it named it, over the blocks its seat holds now
        let runs = runs
            .map(|(seat, first, tokens, pick)| {
                Ok(CutRun {
                    seat,
                    first,
                    tokens: tokens.to_vec(),
                    pick,
                    blocks: self.pool.row(seat)?.as_bytes().to_vec(),
                })
            })
            .collect::<AppleResult<Vec<_>>>()?;
        self.cuts.held = Some(HeldCut {
            runs,
            next: segment.to,
            kept: cut.left,
            capture: cut.taps,
        });
        Err(AppleRefusal::PromptPassCut)
    }

    /// **Keeps the second capture a cut prompt pass's segments write** (the DFlash drafter's, cut at its attach).
    pub(super) fn keep_cut_capture(&mut self, buffer: MetalBuffer) {
        self.cuts.capture = Some(buffer);
    }

    /// **Lets the drafter's cut capture go** (the drafter detached), the one a held cut carries with it.
    pub(super) fn drop_cut_capture(&mut self) {
        self.cuts.capture = None;
        if let Some(cut) = self.cuts.held.as_mut() {
            cut.capture = None;
        }
    }
}

#[cfg(test)]
impl HybridEngine {
    /// Tests: the layers every cut segment runs from now on (`None`: what its budget fits).
    pub(crate) fn set_cut_segment_layers(&mut self, layers: Option<usize>) {
        self.cuts.segment_layers = layers;
    }

    /// Tests: the segments the cut passes ran so far.
    pub(crate) fn cut_segments_run(&self) -> usize {
        self.cuts.segments_run
    }

    /// Tests: whether a cut is held.
    pub(crate) fn holds_a_cut(&self) -> bool {
        self.cuts.held.is_some()
    }

    /// Tests: **the two capture buffers a drafter of cut passes holds**, by address: the live one the scratch keeps and the
    /// cut one (`None` where it is not where it rests between passes).
    pub(crate) fn drafter_capture_buffers(&self) -> (Option<usize>, Option<usize>) {
        let at = |buffer: &MetalBuffer| buffer.as_bytes().as_ptr() as usize;
        (
            self.scratch.kept(CAPTURE).map(at),
            self.cuts.capture.as_ref().map(at),
        )
    }
}
