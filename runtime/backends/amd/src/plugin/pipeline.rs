// =============================================================================
// File: pipeline.rs
// Description: A spanned model's E2 road (multi-GPU slice E2): the peer links between its stages'
//              cards, and the words that run its stages at once, each on its own thread.
// Example: let model = model.with_peer_road(); model.step_into(seat, &request, row)?;
// =============================================================================

//! **What changes from E1, and what does not.** Every stage still runs exactly the single-card
//! kernels over its own layers and the rows that cross a seam are still every live inter-layer
//! buffer, copied bit for bit — so a spanned model still answers the unspanned one's bytes. What
//! changes is how they cross and when the stages run:
//!
//! - **Across**: the sending card writes the rows straight into the receiving card's memory
//!   (`kernels::stage::PeerLink`), and the receiving queue waits for them on the card behind a
//!   barrier-AND packet — no host copy, no host wait between the two cards.
//! - **When**: each stage runs on its own host thread (`kernels::stage::run_pipelined`), so the
//!   receiving thread builds and submits its pass while the sending card is still computing, and
//!   a word cut into several items — the chunks of a prompt, the micro-batches of a batched step or
//!   of a verify pass — keeps both cards busy: stage 0 runs item *k + 1* while stage 1 runs item
//!   *k*.
//!
//! A micro-batch is a subset of the batch's seats. Every row is computed by the same row-exact
//! programs whatever else the dispatch carries (ADR-0038 amendment of 2026-10-13), so splitting a
//! batch moves no bit of any row.
//!
//! When a card refuses the peer mapping the model keeps E1's road.

use super::error::{AmdPluginRefusal, AmdPluginResult, device_refusal, verify_refusal};
use super::resident::{LoadedModel, ResidentEngine, StepRequest, refused_before_moving};
use crate::kernels::chunk::{BatchStream, Seat};
use crate::kernels::stage::{
    Handoff, LinkLease, LinkPlan, LinkedStage, Outcome, StageWord, run_pipelined,
};
use std::io;
use std::time::{Duration, Instant};

/// **Slots of each peer link**: how many items a sending stage may run ahead of the receiving one.
/// Two keep both cards busy; the third absorbs a stage that runs a little longer than the other.
pub const LINK_SLOTS: usize = 3;

/// **A spanned model's peer links**, one between each pair of adjacent stages, and the slots each
/// word's handoff and gate read.
#[derive(Debug)]
pub(crate) struct PeerRoad {
    links: Vec<LinkLease>,
    plans: Vec<LinkPlan>,
}

impl LinkedStage for ResidentEngine {
    fn link_word(
        &mut self,
        slot: usize,
        arrived: usize,
        gate: Option<u64>,
        handoff: Option<Handoff>,
    ) {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => {}
            Self::Dense(engine) => engine.link_word(slot, arrived, gate, handoff),
            Self::Mixed(engine) => engine.link_word(slot, arrived, gate, handoff),
        }
    }

    fn handoff_open(&self) -> bool {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => false,
            Self::Dense(engine) => engine.handoff_open(),
            Self::Mixed(engine) => engine.handoff_open(),
        }
    }

    fn unlink(&mut self) {
        match self {
            Self::Whisper(_) | Self::Vision(_) | Self::PostNorm(_) | Self::Nano(_) => {}
            Self::Dense(engine) => engine.unlink(),
            Self::Mixed(engine) => engine.unlink(),
        }
    }
}

/// Cuts `count` items into `parts` contiguous groups of as near equal size as they come.
fn groups(count: usize, parts: usize) -> Vec<std::ops::Range<usize>> {
    let parts = parts.clamp(1, count.max(1));
    let mut out = Vec::with_capacity(parts);
    let mut start = 0;
    for part in 0..parts {
        let size = count / parts + usize::from(part < count % parts);
        out.push(start..start + size);
        start += size;
    }
    out
}

impl ResidentEngine {
    /// The card this engine runs on, for the seam between two stages.
    pub(super) fn card(&self) -> &crate::submit::NativeContext {
        match self {
            Self::Whisper(engine) => engine.card(),
            Self::Vision(engine) => engine.card(),
            Self::PostNorm(engine) => engine.card(),
            Self::Nano(_) => unreachable!("a Nano pair is no stage of a span"),
            Self::Dense(engine) => engine.card(),
            Self::Mixed(engine) => engine.card(),
        }
    }
}

impl LoadedModel {
    /// **Moves a spanned model onto E2's road**: a peer link between each pair of adjacent stages'
    /// cards, each stage's seam addressed through them. A card that refuses a peer mapping leaves
    /// the model on E1's road, and says so once.
    #[must_use]
    pub fn with_peer_road(mut self) -> Self {
        if !self.spanned() {
            return self;
        }
        let mut engines: Vec<&mut ResidentEngine> = Vec::with_capacity(self.stage_count());
        engines.push(&mut self.engine);
        engines.extend(self.stages.iter_mut());
        let slot_bytes = engines
            .iter_mut()
            .filter_map(|engine| engine.stage_port().map(|port| port.slot_bytes()))
            .max()
            .unwrap_or(0);
        let mut links = Vec::with_capacity(engines.len() - 1);
        for pair in engines.windows(2) {
            match LinkLease::open(pair[0].card(), pair[1].card(), slot_bytes, LINK_SLOTS) {
                Ok(link) => links.push(link),
                Err(error) => {
                    eprintln!(
                        "tenta-backend-amd span road=host cause=\"the peer link between the stages' \
                         cards: {error}\""
                    );
                    return self;
                }
            }
        }
        let plans: Vec<LinkPlan> = links.iter().map(LinkLease::plan).collect();
        let last = engines.len() - 1;
        for (index, engine) in engines.iter_mut().enumerate() {
            let out = (index < last).then(|| (links[index].seam_va(), links[index].slot_bytes()));
            let into =
                (index > 0).then(|| (links[index - 1].seam_va(), links[index - 1].slot_bytes()));
            if let Some(port) = engine.stage_port() {
                port.link(out, into);
            }
        }
        eprintln!(
            "tenta-backend-amd span road=peer links={} slots={LINK_SLOTS} slot_bytes={slot_bytes}",
            links.len()
        );
        self.road = Some(PeerRoad { links, plans });
        self
    }

    /// Whether this spanned model runs E2's road.
    #[must_use]
    pub fn piped(&self) -> bool {
        self.road.is_some()
    }

    /// **Runs `items` through every stage at once** and answers each stage's answers, in item
    /// order. A failure of stage 0's first item, refused before anything moved, is that refusal and
    /// changes nothing; any other failure fences the model, because some stage has moved.
    fn through_pipeline<T: Send>(
        &mut self,
        refusal: fn(&io::Error) -> AmdPluginRefusal,
        items: usize,
        words: Vec<StageWord<'_, ResidentEngine, T>>,
    ) -> AmdPluginResult<Vec<Vec<T>>> {
        self.admit_unfenced()?;
        let road = self
            .road
            .as_mut()
            .ok_or_else(|| AmdPluginRefusal::SpanRefused("a model on E1's road".to_owned()))?;
        let mut stages: Vec<&mut ResidentEngine> = Vec::with_capacity(1 + self.stages.len());
        stages.push(&mut self.engine);
        stages.extend(self.stages.iter_mut());
        let links: Vec<&mut LinkLease> = road.links.iter_mut().collect();
        let outcomes = run_pipelined(stages, links, &road.plans, items, words);
        let mut answers = Vec::with_capacity(outcomes.len());
        let mut failure = None;
        for (stage, outcomes) in outcomes.into_iter().enumerate() {
            let mut done = Vec::with_capacity(items);
            for (item, outcome) in outcomes.into_iter().enumerate() {
                match outcome {
                    Outcome::Done(answer) => done.push(answer),
                    Outcome::Failed(error) => {
                        if failure.is_none() {
                            failure = Some((stage, item, error));
                        }
                    }
                    Outcome::NotRun => {}
                }
            }
            answers.push(done);
        }
        if let Some((stage, item, error)) = failure {
            let nothing_moved = stage == 0
                && item == 0
                && refused_before_moving(&error)
                && answers.iter().all(Vec::is_empty);
            if nothing_moved {
                return Err(refusal(&error));
            }
            let cause = format!("stage {stage}, item {item}: {error}");
            self.fenced = Some(cause.clone());
            return Err(AmdPluginRefusal::SpannedModelFenced(cause));
        }
        Ok(answers)
    }

    /// **One step of a spanned model on E2's road**: a decode of one token through every stage,
    /// or a prompt's chunks pipelined across them — stage 0 embeds and runs chunk *k + 1* while
    /// stage 1 runs chunk *k*. The chunks are the ones E1 cuts, so every stage folds the same
    /// passes the unspanned model does.
    pub(super) fn piped_step(
        &mut self,
        seat: usize,
        request: &StepRequest,
        into: Option<&mut [f32]>,
    ) -> AmdPluginResult<Duration> {
        let first = usize::try_from(request.first_position)
            .map_err(|_| AmdPluginRefusal::MalformedStepPayload("a position past the host"))?;
        let chosen = Seat::admitted(seat);
        let count = self.stage_count();
        let started = Instant::now();
        if let Some(token) = request.decode_token() {
            let at = u32::try_from(first).map_err(|_| {
                AmdPluginRefusal::MalformedStepPayload("a position past the device")
            })?;
            let mut row = Some(super::resident::decode_row(into)?);
            let words: Vec<StageWord<'_, ResidentEngine, ()>> = (0..count)
                .map(|stage| {
                    let mut target = if stage + 1 == count { row.take() } else { None };
                    Box::new(move |engine: &mut ResidentEngine, _| {
                        let mut none: [f32; 0] = [];
                        let into = target.as_deref_mut().unwrap_or(&mut none);
                        engine.select(chosen)?;
                        match engine {
                            ResidentEngine::Whisper(_) => {
                                Err(super::resident::whisper_road("a pipeline stage"))
                            }
                            ResidentEngine::Vision(_) => {
                                Err(super::resident::vision_road("a pipeline stage"))
                            }
                            ResidentEngine::PostNorm(_) => {
                                Err(super::resident::post_norm_road("a pipeline stage"))
                            }
                            ResidentEngine::Nano(_) => {
                                Err(super::nano::nano_road("pipeline stage"))
                            }
                            ResidentEngine::Dense(engine) => {
                                engine.decode_step_logits_into(token, at, into)
                            }
                            ResidentEngine::Mixed(engine) => {
                                engine.decode_logits_into(token, first, into)
                            }
                        }
                        .map(|_| ())
                    }) as StageWord<'_, ResidentEngine, ()>
                })
                .collect();
            self.through_pipeline(device_refusal, 1, words)?;
            return Ok(started.elapsed());
        }
        let chunk = self.precision.pass;
        let tokens = request.tokens.as_slice();
        let decides = into.is_some();
        let pieces: Vec<(usize, usize, bool)> = (0..tokens.len())
            .step_by(chunk)
            .map(|offset| {
                let width = chunk.min(tokens.len() - offset);
                (offset, width, decides && offset + width == tokens.len())
            })
            .collect();
        let pieces = &pieces;
        let words: Vec<StageWord<'_, ResidentEngine, Option<Vec<f32>>>> = (0..count)
            .map(|_| {
                Box::new(move |engine: &mut ResidentEngine, item: usize| {
                    let (offset, width, decide) = pieces[item];
                    let piece = &tokens[offset..offset + width];
                    engine.select(chosen)?;
                    let (row, _) = match engine {
                        ResidentEngine::Whisper(_) => {
                            Err(super::resident::whisper_road("a pipeline stage"))
                        }
                        ResidentEngine::Vision(_) => {
                            Err(super::resident::vision_road("a pipeline stage"))
                        }
                        ResidentEngine::PostNorm(_) => {
                            Err(super::resident::post_norm_road("a pipeline stage"))
                        }
                        ResidentEngine::Nano(_) => Err(super::nano::nano_road("pipeline stage")),
                        ResidentEngine::Dense(engine) => {
                            engine.prefill_span(piece, first + offset, decide)
                        }
                        ResidentEngine::Mixed(engine) => {
                            engine.prefill_span(piece, first + offset, decide)
                        }
                    }?;
                    Ok(row)
                }) as StageWord<'_, ResidentEngine, Option<Vec<f32>>>
            })
            .collect();
        let answers = self.through_pipeline(device_refusal, pieces.len(), words)?;
        let row = answers
            .into_iter()
            .last()
            .and_then(|last| last.into_iter().flatten().last());
        super::resident::answer_row(into, row)?;
        Ok(started.elapsed())
    }

    /// **A batched decode of a spanned model on E2's road**: the batch cut into micro-batches of
    /// whole seats ([`microbatches`]), each through every stage, the last answering its rows.
    pub(super) fn piped_batch(
        &mut self,
        tokens: &[u32],
        streams: &[BatchStream],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<(usize, Duration)> {
        let count = self.stage_count();
        // one micro-batch: the whole batch through both stages in turn (E2: a micro-batch re-reads
        // every stage's weights and adds a fill and a drain, which costs more than the overlap)
        let cuts = groups(tokens.len(), 1);
        let cuts = &cuts;
        let started = Instant::now();
        let mut rows = Some(rows);
        let words: Vec<StageWord<'_, ResidentEngine, usize>> = (0..count)
            .map(|stage| {
                let mut target = if stage + 1 == count {
                    rows.take()
                } else {
                    None
                };
                Box::new(move |engine: &mut ResidentEngine, item: usize| {
                    let range = cuts[item].clone();
                    let (tokens, streams) = (&tokens[range.clone()], &streams[range.clone()]);
                    let mut none: [&mut [f32]; 0] = [];
                    let rows = match target.as_deref_mut() {
                        Some(rows) => &mut rows[range],
                        None => &mut none[..],
                    };
                    match engine {
                        ResidentEngine::Whisper(_) => {
                            Err(super::resident::whisper_road("a pipeline stage"))
                        }
                        ResidentEngine::Vision(_) => {
                            Err(super::resident::vision_road("a pipeline stage"))
                        }
                        ResidentEngine::PostNorm(_) => {
                            Err(super::resident::post_norm_road("a pipeline stage"))
                        }
                        ResidentEngine::Nano(_) => Err(super::nano::nano_road("pipeline stage")),
                        ResidentEngine::Dense(engine) => {
                            engine.decode_batch(tokens, streams)?;
                            if rows.is_empty() {
                                Ok(0)
                            } else {
                                engine.run_output_head_batch_logits_rows(rows)
                            }
                        }
                        ResidentEngine::Mixed(engine) => engine
                            .decode_batch_logits_rows(tokens, streams, rows)
                            .map(|_| tokens.len()),
                    }
                }) as StageWord<'_, ResidentEngine, usize>
            })
            .collect();
        let answers = self.through_pipeline(device_refusal, cuts.len(), words)?;
        let written = answers.last().map_or(0, |last| last.iter().sum());
        Ok((written, started.elapsed()))
    }

    /// **A verify pass of a spanned model on E2's road**: its runs cut into micro-batches of whole
    /// runs, each through every stage; the last stage answers each run's rows.
    pub(super) fn piped_verify(
        &mut self,
        runs: &[(u32, u64, Vec<u32>)],
        rows: &mut [&mut [f32]],
    ) -> AmdPluginResult<usize> {
        let count = self.stage_count();
        let cuts = groups(runs.len(), 1);
        // Where each micro-batch's rows begin among the pass's.
        let starts: Vec<usize> = cuts
            .iter()
            .map(|cut| runs[..cut.start].iter().map(|(_, _, t)| t.len()).sum())
            .collect();
        let (cuts, starts) = (&cuts, &starts);
        let mut rows = Some(rows);
        let words: Vec<StageWord<'_, ResidentEngine, usize>> = (0..count)
            .map(|stage| {
                let mut target = if stage + 1 == count {
                    rows.take()
                } else {
                    None
                };
                Box::new(move |engine: &mut ResidentEngine, item: usize| {
                    let runs = &runs[cuts[item].clone()];
                    let width: usize = runs.iter().map(|(_, _, t)| t.len()).sum();
                    let mut none: [&mut [f32]; 0] = [];
                    let rows = match target.as_deref_mut() {
                        Some(rows) => &mut rows[starts[item]..starts[item] + width],
                        None => &mut none[..],
                    };
                    match engine {
                        ResidentEngine::Whisper(_) => {
                            Err(super::resident::whisper_road("a pipeline stage"))
                        }
                        ResidentEngine::Vision(_) => {
                            Err(super::resident::vision_road("a pipeline stage"))
                        }
                        ResidentEngine::PostNorm(_) => {
                            Err(super::resident::post_norm_road("a pipeline stage"))
                        }
                        ResidentEngine::Nano(_) => Err(super::nano::nano_road("pipeline stage")),
                        ResidentEngine::Mixed(engine) => {
                            let planned: Vec<crate::kernels::schedule::VerifyRun<'_>> = runs
                                .iter()
                                .map(
                                    |(slot, first, tokens)| crate::kernels::schedule::VerifyRun {
                                        seat: Seat::admitted(*slot as usize),
                                        first: *first as usize,
                                        tokens,
                                    },
                                )
                                .collect();
                            engine.verify_rows(&planned, rows).map(|_| width)
                        }
                        ResidentEngine::Dense(engine) => {
                            let mut tokens = Vec::with_capacity(width);
                            let mut streams = Vec::with_capacity(width);
                            for (slot, first, run) in runs {
                                for (step, token) in run.iter().enumerate() {
                                    tokens.push(*token);
                                    streams.push(BatchStream {
                                        position: (*first + step as u64) as u32,
                                        region: *slot,
                                    });
                                }
                            }
                            engine.verify_rows(&tokens, &streams)?;
                            if rows.is_empty() {
                                Ok(0)
                            } else {
                                engine.run_output_head_batch_logits_rows(rows)
                            }
                        }
                    }
                }) as StageWord<'_, ResidentEngine, usize>
            })
            .collect();
        let answers = self.through_pipeline(verify_refusal, cuts.len(), words)?;
        Ok(answers.last().map_or(0, |last| last.iter().sum()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A batch is cut into contiguous groups that cover it once**, as near equal as they come.
    #[test]
    fn groups_cover_the_batch_once_in_order() {
        assert_eq!(groups(8, 2), vec![0..4, 4..8]);
        assert_eq!(groups(7, 2), vec![0..4, 4..7]);
        assert_eq!(groups(3, 4), vec![0..1, 1..2, 2..3]);
        assert_eq!(groups(5, 1), vec![0..5]);
        assert_eq!(groups(1, 0), vec![0..1]);
    }
}
