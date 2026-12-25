// =============================================================================
// File: prompt_cut.rs
// Description: A prompt call stopped at a layer's end on the hybrid engine (ABI 80, ABI 82): its seats' recurrent records
//              walked in copies, its rows kept between two segments, so decode rounds run between them.
// Example: let stopped = engine.step_prompts(&runs, &deciding, Some(Duration::from_millis(60)))?;
// =============================================================================

//! **A prompt call cut by its layers**, as the Stream engine cuts a chunk (`crate::stream::cut`): the recurrent layers
//! fold in place, so the first segment copies the record of every seat of the call into a free page of the same arenas,
//! and every segment reads and writes that copy. Behind the last layer the copies become the seats' pages; a call given
//! up gives them back, and the seats stand where they stood. Between two segments the rows' residual is kept in a
//! buffer of its own, and an attached drafter's captured rows lie past those of the passes between; its context follows the
//! last segment. Positions, block tables and page ids are the host's and are written again.
//!
//! A segment runs the ordinary pass ([`Engine::step_prompt`] for chunks of one length, [`Engine::step_runs`] for others)
//! over a range of layers, so a cut moves no bit.

use std::ops::Range;
use std::time::{Duration, Instant};

use super::pages::PageTake;
use super::runs::MixedRun;
use super::{DeviceBuffer, Engine, EngineLimits, EngineShape, R, StepRow, fail};

/// **The seats of a call that may stop**: each walks a record of its own.
pub(crate) const CUT_SEATS: usize = 4;

/// The part of the layers a first segment runs where no segment was timed yet, as on every other engine: an eighth.
const FIRST_SEGMENT_SHARE: usize = 8;

/// **The pages a cut walks**, past the seats' in every arena: a page is a record of `P`, mapped as it is taken. None
/// outside the one budget, where every pass runs whole.
pub(crate) const fn cut_pages(one_budget: bool) -> usize {
    if one_budget { CUT_SEATS } else { 0 }
}

/// **The bytes of the rows kept between two segments**: a widest pass's residual, under the one budget alone.
pub(crate) const fn kept_bytes(
    shape: &EngineShape,
    limits: &EngineLimits,
    one_budget: bool,
) -> u64 {
    if one_budget {
        limits.max_rows as u64 * shape.hidden as u64 * 4
    } else {
        0
    }
}

/// What the engine holds for its cuts.
pub(super) struct PromptCut {
    /// The residual rows of the call that stopped ([`kept_bytes`]); `None` for an engine that never cuts.
    pub(super) kept: Option<DeviceBuffer>,
    call: Option<CutCall>,
    /// The segment in flight.
    pub(super) segment: Option<WalkedLayers>,
    /// The rows of the last segment and what a layer of it took.
    layer_time: Option<(usize, Duration)>,
}

impl PromptCut {
    /// The buffer of [`kept_bytes`], nothing stopped.
    pub(super) fn new(card: &std::sync::Arc<crate::driver::Card>, bytes: u64) -> R<Self> {
        let kept = (bytes > 0).then(|| super::held::step_zeros(card, bytes as usize));
        Ok(Self {
            kept: kept.transpose()?,
            call: None,
            segment: None,
            layer_time: None,
        })
    }
}

/// The layers a pass runs and the pages its seats' records are walked in.
pub(super) struct WalkedLayers {
    pub(super) layers: Range<usize>,
    walked: Vec<(usize, u32)>,
}

impl WalkedLayers {
    /// The page that `seat` is walked in.
    pub(super) fn page(&self, seat: usize) -> Option<u32> {
        let walked = self.walked.iter().find(|(walked, _)| *walked == seat);
        walked.map(|(_, page)| *page)
    }
}

/// A call that stopped at a layer's end.
struct CutCall {
    runs: Vec<(u32, u32, Vec<u32>)>,
    deciding: Vec<usize>,
    /// The seats' table rows up to the call's end, as its first segment read them.
    tables: Vec<u8>,
    walked: Vec<(usize, u32)>,
    /// The pass it stands in and the layer that comes next there.
    pass: usize,
    next: usize,
    /// The scores of the deciding chunks whose passes ended, each with its place among the call's answers.
    scores: Vec<(usize, Vec<u8>)>,
}

impl CutCall {
    fn is_of(&self, runs: &[MixedRun<'_>], deciding: &[usize]) -> bool {
        self.deciding == deciding
            && self.runs.len() == runs.len()
            && self
                .runs
                .iter()
                .zip(runs)
                .all(|((slot, first, tokens), run)| {
                    (*slot, *first) == (run.slot, run.first) && tokens == run.tokens
                })
    }
}

/// The passes of a call: the chunks of one length, in the order that a length first comes.
fn passes_of(runs: &[MixedRun<'_>]) -> Vec<Vec<usize>> {
    let mut passes: Vec<Vec<usize>> = Vec::new();
    for (at, run) in runs.iter().enumerate() {
        let of_length = |pass: &&mut Vec<usize>| runs[pass[0]].tokens.len() == run.tokens.len();
        match passes.iter_mut().find(of_length) {
            Some(pass) => pass.push(at),
            None => passes.push(vec![at]),
        }
    }
    passes
}

/// What a layer of a pass of `rows` rows takes at the most, by one that was timed: a wider pass is taken to grow with its
/// rows, a narrower one as no faster.
fn layer_time((timed, took): (usize, Duration), rows: usize) -> Duration {
    took.mul_f64((rows as f64 / timed.max(1) as f64).max(1.0))
}

/// The layers of a segment that starts at `next` of `layers` with `budget` left, at least one.
fn segment_of(
    next: usize,
    layers: usize,
    budget: Duration,
    layer: Option<Duration>,
) -> Range<usize> {
    let count = match layer.filter(|time| !time.is_zero()) {
        Some(time) => usize::try_from(budget.as_nanos() / time.as_nanos()).unwrap_or(usize::MAX),
        None => layers.div_ceil(FIRST_SEGMENT_SHARE),
    };
    next..next + count.clamp(1, layers - next)
}

impl Engine {
    /// **Whether a prompt call of this engine may stop at a layer's end**: one card under the one budget.
    pub(crate) fn cuts_prompts(&self) -> bool {
        self.cut.kept.is_some() && self.exchange.is_none()
    }

    /// How many of `seats`, the seats of one call, hold no page to be walked in yet; zero for a call that runs whole.
    pub(crate) fn cut_pages_missing(&self, seats: &[usize]) -> usize {
        if !self.cuts_prompts() || seats.len() > CUT_SEATS {
            return 0;
        }
        let pages = self.state_pages.lock();
        let pages = pages.unwrap_or_else(std::sync::PoisonError::into_inner);
        let missing = seats.iter().filter(|&&seat| pages.shadow(seat).is_none());
        missing.count()
    }

    /// Whether the pass in flight is a segment with layers behind it: the drafter follows the last one, which every row it
    /// reads was captured by.
    pub(super) fn stops_short(&self) -> bool {
        let segment = self.cut.segment.as_ref();
        segment.is_some_and(|segment| segment.layers.end < self.layers.len())
    }

    /// Names the rows of the drafter's capture that the next pass writes.
    fn capture_from(&mut self, row: usize) {
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.capture_from = row;
        }
    }

    /// Whether the call of `runs` is the one that stopped, its seats' blocks unmoved.
    pub(crate) fn resumes_prompts(&self, runs: &[MixedRun<'_>], deciding: &[usize]) -> bool {
        let held = self.cut.call.as_ref();
        held.is_some_and(|call| call.is_of(runs, deciding) && call.tables == self.tables_of(runs))
    }

    /// **The prompt chunks of one call, one a seat**, in one pass or in several, one behind another: to its end, or under a `budget` until a layer's end near it, which answers
    /// `true` with nothing committed. The same call then goes on from there; another one gives it up. At the end the scores
    /// of the `j`-th chunk of `deciding` are row `j`.
    ///
    /// # Errors
    /// As [`Self::step_prompt`] and [`Self::step_runs`]; a call that failed is given up.
    pub(crate) fn step_prompts(
        &mut self,
        runs: &[MixedRun<'_>],
        deciding: &[usize],
        budget: Option<Duration>,
    ) -> R<bool> {
        // runs of any lengths share a pass, but for a model whose prompt rows take an attention of their own, which reads
        // chunks of one length
        let passes = if self.prompt_flash.is_some() {
            passes_of(runs)
        } else {
            vec![(0..runs.len()).collect()]
        };
        if !self.resumes_prompts(runs, deciding) {
            self.drop_prompt_cut();
            if budget.is_none() || !self.begin_cut(runs, deciding)? {
                let mut scores = Vec::new();
                for pass in &passes {
                    self.pass_of(runs, pass, deciding)?;
                    self.keep_scores(pass, deciding, &mut scores)?;
                }
                self.answer_scores(&scores)?;
                return Ok(false);
            }
        }
        let stopped = self.go_on(runs, &passes, deciding, budget.unwrap_or(Duration::MAX));
        if stopped.is_err() {
            self.drop_prompt_cut();
        }
        stopped
    }

    /// The segments of the call in hand that `budget` holds, at least one: whether it stopped short of its end.
    fn go_on(
        &mut self,
        runs: &[MixedRun<'_>],
        passes: &[Vec<usize>],
        deciding: &[usize],
        budget: Duration,
    ) -> R<bool> {
        let began = Instant::now();
        let layers = self.layers.len();
        loop {
            let call = self.cut.call.as_ref().ok_or("no call that stopped")?;
            let pass = &passes[call.pass];
            let rows = pass.iter().map(|&at| runs[at].tokens.len()).sum();
            let layer = self.cut.layer_time.map(|timed| layer_time(timed, rows));
            let left = budget.saturating_sub(began.elapsed());
            // a pass behind the call's first segment starts only where the budget holds a layer of it
            if call.next == 0 && call.pass > 0 && layer.is_some_and(|layer| layer > left) {
                return Ok(true);
            }
            let segment = WalkedLayers {
                layers: segment_of(call.next, layers, left, layer),
                walked: call.walked.clone(),
            };
            let Range { start, end } = segment.layers;
            self.cut.segment = Some(segment);
            self.capture_from(super::dflash::CUT_CAPTURE_FROM);
            let started = Instant::now();
            let ran = self.pass_of(runs, pass, deciding);
            self.capture_from(0);
            self.cut.segment = None;
            ran?;
            self.cut.layer_time = Some((rows, started.elapsed() / (end - start) as u32));
            let mut call = self.cut.call.take().ok_or("no call that stopped")?;
            call.next = end;
            if end == layers {
                (call.pass, call.next) = (call.pass + 1, 0);
                let kept = self.keep_scores(pass, deciding, &mut call.scores);
                if kept.is_err() || call.pass == passes.len() {
                    let answered = kept.and_then(|()| self.answer_scores(&call.scores));
                    self.end_cut(&call.walked, answered.is_ok());
                    return answered.map(|()| false);
                }
            }
            self.cut.call = Some(call);
            if end < layers {
                return Ok(true);
            }
        }
    }

    /// Keeps the scores of the deciding chunks of a pass that ended in host memory: the passes behind it and the decode
    /// rounds between write the card's rows.
    fn keep_scores(
        &self,
        pass: &[usize],
        deciding: &[usize],
        scores: &mut Vec<(usize, Vec<u8>)>,
    ) -> R<()> {
        let bytes = self.head_rows as usize * 4;
        for (row, at) in pass.iter().enumerate() {
            if let Some(answer) = deciding.iter().position(|decides| decides == at) {
                let mut kept = vec![0u8; bytes];
                let view = self.buffers.logits.view(row * bytes, bytes);
                view.and_then(|view| view.read(&mut kept)).map_err(fail)?;
                scores.push((answer, kept));
            }
        }
        Ok(())
    }

    /// Writes the call's scores where its answers are read: those of the `j`-th deciding chunk in row `j`.
    fn answer_scores(&mut self, scores: &[(usize, Vec<u8>)]) -> R<()> {
        for (row, kept) in scores {
            let view = self.buffers.logits.view(row * kept.len(), kept.len());
            view.and_then(|view| view.write(kept)).map_err(fail)?;
        }
        self.last_per_seat = 1;
        Ok(())
    }

    /// The end of a call: the pages its seats were walked in become theirs, or go back where it failed.
    fn end_cut(&self, walked: &[(usize, u32)], ran: bool) {
        if !ran {
            return self.give_back_walked(walked);
        }
        let pages = self.state_pages.lock();
        let mut pages = pages.unwrap_or_else(std::sync::PoisonError::into_inner);
        for (seat, _) in walked {
            pages.adopt_shadow(*seat);
        }
    }

    /// **Gives up the call that stopped**, its pages back: it runs again from its first layer.
    pub(crate) fn drop_prompt_cut(&mut self) {
        if let Some(call) = self.cut.call.take() {
            self.give_back_walked(&call.walked);
        }
    }

    /// Gives up the call that stopped where it walks `seat`.
    pub(crate) fn drop_prompt_cut_of(&mut self, seat: usize) {
        let held = self.cut.call.as_ref();
        if held.is_some_and(|call| call.walked.iter().any(|(walked, _)| *walked == seat)) {
            self.drop_prompt_cut();
        }
    }

    /// **Gives up the call that stopped before a pass that would write over it**: a prompt's, or one that names a seat it
    /// walks. A segment of the call itself is none of them.
    pub(super) fn drop_cut_before(&mut self, prompt: bool, rows: &[StepRow]) {
        let Some(call) = self
            .cut
            .call
            .as_ref()
            .filter(|_| self.cut.segment.is_none())
        else {
            return;
        };
        let walks = |row: &StepRow| {
            call.walked
                .iter()
                .any(|(seat, _)| *seat == row.slot as usize)
        };
        if prompt || rows.iter().any(walks) {
            self.drop_prompt_cut();
        }
    }

    fn give_back_walked(&self, walked: &[(usize, u32)]) {
        let pages = self.state_pages.lock();
        let mut pages = pages.unwrap_or_else(std::sync::PoisonError::into_inner);
        for (seat, _) in walked {
            pages.give_back_shadow(*seat);
        }
    }

    /// The pass of the chunks `pass` of a call, over the layers of the segment in flight or over all of them: the scores of
    /// its `j`-th chunk are row `j`, where any of them decides.
    fn pass_of(&mut self, runs: &[MixedRun<'_>], pass: &[usize], deciding: &[usize]) -> R<()> {
        let length = runs[pass[0]].tokens.len();
        let headless = !pass.iter().any(|at| deciding.contains(at));
        if pass.iter().any(|&at| runs[at].tokens.len() != length) {
            let runs: Vec<MixedRun<'_>> = pass.iter().map(|&at| runs[at]).collect();
            let ends = runs.iter().scan(0, |end, run| {
                *end += run.tokens.len() as u32;
                Some(*end - 1)
            });
            let heads: Vec<u32> = ends.filter(|_| !headless).collect();
            return self.step_runs(&runs, &heads);
        }
        let rows = pass.iter().flat_map(|&at| {
            let run = &runs[at];
            run.tokens
                .iter()
                .zip(run.first..)
                .map(|(&token, position)| StepRow {
                    slot: run.slot,
                    token,
                    position,
                })
        });
        let rows: Vec<StepRow> = rows.collect();
        self.step_prompt(&rows, length, headless)
    }

    /// **The start of a call that may stop**: a page for every seat with its record copied in. `false`, with nothing taken,
    /// where the call runs whole: it has more seats than a cut walks, a page is not free, or its rows read blocks below
    /// the card.
    fn begin_cut(&mut self, runs: &[MixedRun<'_>], deciding: &[usize]) -> R<bool> {
        let tables = self.tables_of(runs);
        let below = |block: &[u8; 4]| u32::from_le_bytes(*block) as usize >= self.card_blocks();
        if !self.cuts_prompts() || runs.len() > CUT_SEATS || tables.as_chunks().0.iter().any(below)
        {
            return Ok(false);
        }
        let mut walked = Vec::with_capacity(runs.len());
        let mut taken = Ok(true);
        for run in runs {
            taken = self.walk(run.slot as usize, &mut walked);
            if !matches!(taken, Ok(true)) {
                break;
            }
        }
        if !matches!(taken, Ok(true)) {
            self.give_back_walked(&walked);
            return taken;
        }
        let kept = |run: &MixedRun<'_>| (run.slot, run.first, run.tokens.to_vec());
        self.cut.call = Some(CutCall {
            runs: runs.iter().map(kept).collect(),
            deciding: deciding.to_vec(),
            tables,
            walked,
            pass: 0,
            next: 0,
            scores: Vec::new(),
        });
        Ok(true)
    }

    /// Takes a page for `seat`, notes it in `walked` and copies the seat's record into it; `false` where none is free.
    fn walk(&self, seat: usize, walked: &mut Vec<(usize, u32)>) -> R<bool> {
        let from = self.page_for(seat)?;
        let pages = self.state_pages.lock();
        let taken = pages
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take_shadow(seat, &mut super::EnginePages(self))?;
        let PageTake::Taken(page) = taken else {
            return Ok(false);
        };
        walked.push((seat, page as u32));
        for (from, to) in self.page_views(from)?.iter().zip(&self.page_views(page)?) {
            from.copy_to_async(to, &self.stream).map_err(fail)?;
        }
        Ok(true)
    }

    /// The table rows of the seats of `runs`, each up to the block its run ends in.
    fn tables_of(&self, runs: &[MixedRun<'_>]) -> Vec<u8> {
        let row = 4 * self.limits.max_blocks;
        let rows = runs.iter().flat_map(|run| {
            let end = run.first as usize + run.tokens.len();
            let blocks = end.div_ceil(super::CUDA_POOL_BLOCK_POSITIONS as usize);
            let at = run.slot as usize * row;
            &self.tables[at..at + (4 * blocks).min(row)]
        });
        rows.copied().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::{Duration, MixedRun, layer_time, passes_of, segment_of};

    /// A segment runs what its budget holds, at least one layer and never past the last; before a layer was timed it runs an
    /// eighth of them.
    #[test]
    fn a_segment_fills_its_budget_and_ends_with_the_layers() {
        let ms = Duration::from_millis;
        assert_eq!(segment_of(0, 64, ms(60), None), 0..8);
        assert_eq!(segment_of(8, 64, ms(60), Some(ms(6))), 8..18);
        assert_eq!(segment_of(8, 64, ms(1), Some(ms(6))), 8..9);
        assert_eq!(segment_of(60, 64, ms(60), Some(ms(6))), 60..64);
        assert_eq!(segment_of(8, 64, Duration::MAX, Some(ms(6))), 8..64);
        assert_eq!(segment_of(8, 64, ms(60), Some(Duration::ZERO)), 8..16);
    }

    /// Chunks of one length share a pass, in the order they come; a wider pass than the timed one is taken for slower, a
    /// narrower one never for faster.
    #[test]
    fn a_call_is_dealt_into_passes_of_one_length() {
        let tokens = [7_u32; 40];
        let run = |slot: u32, length: usize| MixedRun {
            slot,
            first: 0,
            tokens: &tokens[..length],
            decode: false,
        };
        let runs = [run(0, 16), run(1, 40), run(2, 16), run(3, 7)];
        assert_eq!(passes_of(&runs), [vec![0, 2], vec![1], vec![3]]);
        let timed = (256, Duration::from_millis(2));
        assert_eq!(layer_time(timed, 1_024), Duration::from_millis(8));
        assert_eq!(layer_time(timed, 16), Duration::from_millis(2));
    }
}
