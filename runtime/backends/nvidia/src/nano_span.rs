// =============================================================================
// File: nano_span.rs
// Description: The Nano seat over the stages of a span by layers, a card each. A prompt's passes overlap across them.
// Example: span.prompt_block(&tokens, true)?; let record = span.greedy()?;
// =============================================================================

use super::super::STREAMS;
use super::NanoSession;
use super::context::split_selection;
use crate::driver::{Card, Stream, StreamKind};
use crate::engine::EngineError;
use crate::span_wave::SpanLinks;
use std::ops::Range;
use std::sync::Arc;
use tenta_device::plugin::repr::SamplingParamsRepr;

/// What a stage's pass costs beside its rows, in rows that take as long: on three 3090s a stage of thirteen layers takes
/// 134 ms for 1,024 rows of an 8K prompt and 240 ms for 2,048 (`evidence/TF-P02-142/nvidia-span-20261223.md`).
const PASS_ROWS: usize = 256;
/// The rows of a pass over several stages are a multiple of this.
const WIDTH_STEP: usize = 64;

fn invalid() -> EngineError {
    EngineError::from("invalid Nano target step")
}

/// One card of the span.
struct Stage {
    session: NanoSession,
    /// The hand-offs of the card. It takes turns with the default stream, which every operator runs on.
    link: Stream,
}

/// The seat of a target. A target that is no span is one stage.
pub struct NanoSpan {
    stages: Vec<Stage>,
    links: SpanLinks,
    /// The most rows of a prompt that run as one block on every stage.
    block_rows: usize,
}

/// Cut `rows` into the passes that `stages` stages end first. A run of `n` passes takes as long as `n + stages - 1` passes
/// of one stage. No row's bits depend on the cut.
fn wave_cuts(rows: Range<usize>, stages: usize, most: usize) -> Vec<Range<usize>> {
    let count = rows.len();
    let width = |passes: usize| {
        count
            .div_ceil(passes)
            .next_multiple_of(WIDTH_STEP)
            .min(most)
    };
    let time = |width: usize| (count.div_ceil(width) + stages - 1) * (PASS_ROWS + width);
    let fewest = count.div_ceil(most).max(1);
    let widths = (fewest..=count.div_ceil(WIDTH_STEP).max(fewest)).map(width);
    let width = widths.min_by_key(|&width| time(width)).unwrap_or(most);
    let end = rows.end;
    rows.step_by(width)
        .map(|start| start..end.min(start + width))
        .flat_map(split_selection)
        .collect()
}

impl NanoSpan {
    /// Link the sessions of a target's parts, in the order of their layers.
    pub(in crate::nano_arena) fn new(sessions: Vec<NanoSession>) -> Result<Self, EngineError> {
        let mut next = 0;
        for session in &sessions {
            let layers = session.layers();
            if layers.start != next || layers.is_empty() {
                return Err("the stages of a Nano span do not follow each other".into());
            }
            next = layers.end;
        }
        if sessions.is_empty() {
            return Err("a Nano span without a stage".into());
        }
        let bytes = |session: &NanoSession| STREAMS * session.block_rows();
        let links: Vec<_> = sessions.iter().map(|s| (s.card(), bytes(s))).collect();
        let links = SpanLinks::new(&links)?;
        let block_rows = sessions.iter().map(NanoSession::block_rows).min();
        let block_rows = block_rows.ok_or_else(invalid)?;
        let stages = sessions
            .into_iter()
            .map(|session| {
                let link = session.card().create_stream(StreamKind::blocking())?;
                Ok(Stage { session, link })
            })
            .collect::<Result<_, EngineError>>()?;
        Ok(Self {
            stages,
            links,
            block_rows,
        })
    }

    /// A span of no stage, which runs nothing: what the serving words ask before a card has work.
    #[cfg(test)]
    pub(crate) fn of_no_stage(block_rows: usize) -> Self {
        Self {
            stages: Vec::new(),
            links: SpanLinks::new(&[]).unwrap(),
            block_rows,
        }
    }

    /// The seats of the stages.
    #[cfg(test)]
    pub(super) fn sessions(&mut self) -> impl Iterator<Item = &mut NanoSession> {
        self.stages.iter_mut().map(|stage| &mut stage.session)
    }

    fn first(&self) -> &NanoSession {
        &self.stages[0].session
    }

    fn last(&self) -> &NanoSession {
        &self.stages[self.stages.len() - 1].session
    }

    /// The first position that no stage has run.
    #[must_use]
    pub fn position(&self) -> usize {
        self.first().position()
    }

    /// The most rows of a prompt that run as one block.
    #[must_use]
    pub fn block_rows(&self) -> usize {
        self.block_rows
    }

    /// The card of a stage.
    pub(crate) fn card(&self, stage: usize) -> Option<&Arc<Card>> {
        self.stages.get(stage).map(|stage| stage.session.card())
    }

    /// One stage failed, so no seat of the others can go on.
    fn fence(&mut self) {
        for stage in &mut self.stages {
            stage.session.fence();
        }
    }

    fn guarded<T>(
        &mut self,
        run: impl FnOnce(&mut Self) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        run(self).inspect_err(|_| self.fence())
    }

    pub fn reset(&mut self) -> Result<(), EngineError> {
        self.guarded(|span| {
            let mut stages = span.stages.iter_mut();
            stages.try_for_each(|stage| stage.session.reset())
        })
    }

    /// The tokens that no later pick answers.
    pub fn suppress(&mut self, tokens: &[u32]) -> Result<(), EngineError> {
        let last = self.stages.last_mut().ok_or_else(invalid)?;
        last.session.suppress(tokens)
    }

    /// Run one row, stage after stage. With `scores` it returns before the last card is done, and an answer waits for it.
    ///
    /// # Errors
    /// A token or a position that the seat does not take next, before any work. A later failure fences the seat.
    pub fn step(&mut self, token: usize, scores: bool) -> Result<(), EngineError> {
        let row = u32::try_from(token).map_err(|_| invalid())?;
        if !self.stages.iter().all(|s| s.session.accepts(&[row])) {
            return Err(invalid());
        }
        self.guarded(|span| {
            for index in 0..span.stages.len() {
                let (before, rest) = span.stages.split_at_mut(index);
                let stage = rest.first_mut().ok_or_else(invalid)?;
                if let Some(before) = before.last() {
                    let from = before.session.streams(None)?;
                    let into = stage.session.streams(None)?;
                    let links = &span.links;
                    links.pass_on(index - 1, &from, (&into, &stage.link))?;
                }
                stage.session.step(token, scores)?;
            }
            if scores { Ok(()) } else { span.settle() }
        })
    }

    /// Consume consecutive prompt tokens, their passes overlapped across the stages. Only the last leaves scores, when
    /// requested.
    ///
    /// # Errors
    /// Tokens or positions that the seat does not take next, before any work. A later failure fences the seat.
    pub fn prompt_block(&mut self, tokens: &[u32], scores: bool) -> Result<(), EngineError> {
        if let [stage] = &mut self.stages[..] {
            return stage.session.prompt_block(tokens, scores);
        }
        if !self.stages.iter().all(|s| s.session.accepts(tokens)) {
            return Err(invalid());
        }
        let start = self.position();
        let end = start + tokens.len();
        let cuts = wave_cuts(start..end, self.stages.len(), self.block_rows());
        let bytes: Vec<_> = cuts.iter().map(|cut| STREAMS * cut.len()).collect();
        self.guarded(|span| {
            let NanoSpan { stages, links, .. } = span;
            links.wave(
                stages,
                &bytes,
                |stage, seam| {
                    let cut = &cuts[seam.pass()];
                    let streams = stage.session.streams(Some(cut.len()))?;
                    seam.take(&streams, &stage.link)?;
                    let rows = &tokens[cut.start - start..cut.end - start];
                    let scores = scores && seam.last() && cut.end == end;
                    stage.session.prompt_pass(rows, scores)?;
                    seam.hand(&streams, &stage.link)
                },
                |stage| stage.link.synchronize().map_err(Into::into),
            )?;
            if scores { Ok(()) } else { span.settle() }
        })
    }

    /// Wait for the stages before the last and refuse a pass of theirs that met a value which is not finite. The last
    /// checks its own.
    fn settle(&self) -> Result<(), EngineError> {
        let before = self.stages.len() - 1;
        let mut stages = self.stages[..before].iter();
        stages.try_for_each(|stage| stage.session.settle())
    }

    /// The last stage's answer, which comes after everything that the stages before it ran.
    fn answer<T>(
        &self,
        read: impl FnOnce(&NanoSession) -> Result<T, EngineError>,
    ) -> Result<T, EngineError> {
        let answer = read(self.last())?;
        self.settle()?;
        Ok(answer)
    }

    /// The scores of the last row, the suppressed tokens at negative infinity.
    pub fn scores(&self) -> Result<Vec<f32>, EngineError> {
        self.answer(NanoSession::scores)
    }

    /// The greedy pick of the last row, as the words of `GreedyPickRepr`. The row does not cross to the host.
    pub fn greedy(&self) -> Result<[u32; 4], EngineError> {
        self.answer(NanoSession::greedy)
    }

    /// The draw from the last row, as the words of `SampledPickRepr`. The row does not cross to the host.
    pub fn sampled(&self, params: SamplingParamsRepr) -> Result<[u32; 4], EngineError> {
        self.answer(|last| last.sampled(params))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The passes cover the run in order, none is wider than a block and none crosses the start of the selection.
    #[test]
    fn the_passes_of_a_wave_cover_the_run() {
        for stages in 2..=4 {
            for most in [256, 1024, 2048] {
                for start in [0, 1, 2047, 2048, 5000] {
                    for rows in [1, 39, 64, 1000, 1024, 2049, 8192, 32_768] {
                        let cuts = wave_cuts(start..start + rows, stages, most);
                        assert!(cuts.iter().all(|c| (1..=most).contains(&c.len())));
                        assert!(cuts.iter().all(|c| c.end <= 2048 || c.start >= 2048));
                        assert!(cuts.into_iter().flatten().eq(start..start + rows));
                    }
                }
            }
        }
    }

    /// The first layers of the target on the cards of the stages that end at `ends`, each target from one reading.
    fn targets(ends: &[&[usize]], capacity: usize) -> Vec<NanoSpan> {
        use crate::nano_arena::tests::{retained_target, seat};
        use crate::nano_arena::{NanoSeatPlan, NanoTargetUpload};
        use tenta_execution_artifact as artifact;
        let original = retained_target();
        let (model, produced) = (original.model().unwrap(), original.produced().unwrap());
        let manifest = produced.manifest();
        let source = artifact::AdmittedSourceDescriptor {
            identity: model.source_artifact_hash().unwrap(),
            length: model.source_artifact_length(),
        };
        let context = artifact::ResidentMetadataContext {
            profile: artifact::resident_profiles()
                .unwrap()
                .iter()
                .find(|profile| profile.name == artifact::NEMOCHONK_PROFILE_NAME)
                .unwrap(),
            manifest: Some(manifest),
            admitted_source: &source,
            expected_model_snapshot: &manifest.model_snapshot_hash,
            expected_binding_schema: &artifact::BindingSchemaExpectation {
                id: manifest.binding_schema_id.clone(),
                version: manifest.binding_schema_version,
                hash: manifest.binding_schema_hash.clone(),
            },
        };
        let driver = crate::driver::Driver::load().unwrap();
        let most = ends.iter().map(|ends| ends.len()).max().unwrap();
        let cards: Vec<_> = (0..most).map(|n| driver.open(n as u32).unwrap()).collect();
        let mut uploads: Vec<_> = ends
            .iter()
            .map(|ends| {
                let cards = &cards[..ends.len()];
                let free: Vec<_> = cards.iter().map(|c| c.free_memory().unwrap()).collect();
                let plan = NanoSeatPlan {
                    verification: false,
                    coded_prompt: true,
                    ends: Some(ends.to_vec()),
                    ..seat(capacity)
                };
                let address = manifest.content_address().unwrap();
                let metadata = produced.metadata();
                NanoTargetUpload::open(&context, &address, metadata, cards, &free, u64::MAX, plan)
                    .unwrap()
            })
            .collect();
        produced
            .upload::<tenta_serving::ServingRefusal>(model, |chunk| {
                if chunk.component != artifact::COMPONENT_METADATA {
                    for upload in &mut uploads {
                        let (at, bytes) = (chunk.offset, chunk.bytes);
                        upload.put(chunk.component, at, bytes, &chunk.hash).unwrap();
                    }
                }
                Ok(())
            })
            .unwrap();
        uploads
            .into_iter()
            .map(|upload| upload.finish(manifest).unwrap())
            .collect()
    }

    /// Two cards that share eight layers leave the bits of one card that runs them all, whatever the passes of the prompt:
    /// one pass, a wave that takes both hand-off slots twice, and one across the start of the selection. The decode rows
    /// behind each prompt read every state and every cached row that it left, and start on the streams of the other card.
    #[test]
    #[ignore = "opens cards 0 and 1 and reads the retained Nano Q3 target"]
    fn a_span_leaves_one_cards_bits() {
        let mut targets = targets(&[&[8], &[4, 8]], 4096);
        let token = |at: usize| (at * 7919 % 100_000 + 5) as u32;
        let streams = |span: &NanoSpan| {
            for stage in &span.stages {
                stage.session.settle().unwrap();
            }
            let streams = span.last().streams(None).unwrap();
            let mut bytes = vec![0; STREAMS];
            streams.view(0, STREAMS).unwrap().read(&mut bytes).unwrap();
            bytes
        };
        for prompts in [vec![39], vec![1000], vec![1700, 900]] {
            let rows: Vec<Vec<Vec<u8>>> = targets
                .iter_mut()
                .map(|span| {
                    span.reset().unwrap();
                    for &rows in &prompts {
                        let start = span.position();
                        let tokens: Vec<_> = (start..start + rows).map(token).collect();
                        span.prompt_block(&tokens, false).unwrap();
                    }
                    (0..3)
                        .map(|_| {
                            span.step(token(span.position()) as usize, false).unwrap();
                            streams(span)
                        })
                        .collect()
                })
                .collect();
            let finite = |row: &[u8]| {
                let mut values = row
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b));
                values.all(f32::is_finite)
            };
            assert!(rows[0].iter().all(|row| finite(row)) && rows[0][0] != rows[0][1]);
            assert!(rows[0] == rows[1], "prompts of {prompts:?} rows");
        }
        assert!(wave_cuts(0..1700, 2, targets[0].block_rows()).len() > 2);
    }

    /// More rows or fewer stages make wider passes, and a short prompt stays one pass.
    #[test]
    fn a_wave_widens_with_its_run() {
        let passes = |rows, stages| wave_cuts(0..rows, stages, 2048).len();
        assert_eq!(passes(39, 4), 1);
        assert_eq!(passes(1024, 4), 4);
        assert!(passes(1024, 2) < passes(1024, 4));
        assert!(passes(32_768, 4) > passes(8192, 4));
    }
}
