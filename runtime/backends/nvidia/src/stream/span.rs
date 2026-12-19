// =============================================================================
// File: stream/span.rs
// Description: The `Stream` engine as a span by layers (group 23): one stage engine a card, each running its range of
//              the model's layers, the first embedding a pass's rows and the last holding the final mix and the head,
//              the stream's rows handed from a stage to the next. A chunk run's wide passes overlap across the stages
//              (`tenta_schedule::pipeline::wavefront`): stage `s` runs pass `p` while stage `s + 1` runs pass `p - 1`,
//              each stage its passes in prompt order, so every row is the bits of the stages run one after another.
// Example: let span = NvidiaStreamSpan::new(stages)?; span.step_wide_run(&passes)?;
// =============================================================================

use super::NvidiaStreamEngine;
use super::step::RoutedStreamPass;
use crate::driver::{DeviceBuffer, Event};
use crate::engine::{EngineError, SpeculativeRun, StepRow, fail};
use crate::plugin::StepEngine;
use crate::plugin::WidePass;
use tenta_execution_artifact::DFlashShape;

/// **The hand-off slots between two stages**: a stage writes pass `p`'s rows into the next stage's slot `p % 2` while
/// the next stage still reads pass `p - 1`'s from the other.
pub(crate) const SPAN_HANDOFF_SLOTS: usize = 2;

/// The refusal of a word a span by layers has no part for.
fn span_refuses(what: &str) -> EngineError {
    EngineError(format!("{what} is not built for a span by layers"))
}

/// **The `Stream` engine over a span of cards by layers**: its stages in layer order, each beside its inbox of hand-off
/// slots (empty on the first) and its two events a slot, `handed` recorded once its rows for the next stage left it and
/// `taken` once it copied the stage before's rows out of its inbox.
pub(crate) struct NvidiaStreamSpan {
    stages: Vec<NvidiaStreamEngine>,
    inbox: Vec<Vec<DeviceBuffer>>,
    handed: Vec<Vec<Event>>,
    taken: Vec<Vec<Event>>,
    /// The passes the last run overlapped (the card test's count).
    pub(crate) overlapped: usize,
}

/// **What the host knows of a wavefront's hand-offs**: per stage, the passes whose `handed` (its stream written into the
/// next stage's inbox) and `taken` (its inbox copied out) events it has recorded, so a stage enqueues a wait on another
/// card's event only once that event stands for the pass it waits for; `failed` ends every wait.
struct Handoffs {
    state: std::sync::Mutex<HandoffState>,
    moved: std::sync::Condvar,
}

struct HandoffState {
    handed: Vec<usize>,
    taken: Vec<usize>,
    failed: bool,
}

impl Handoffs {
    fn new(stages: usize) -> Self {
        Self {
            state: std::sync::Mutex::new(HandoffState {
                handed: vec![0; stages],
                taken: vec![0; stages],
                failed: false,
            }),
            moved: std::sync::Condvar::new(),
        }
    }

    /// Waits until `ready` holds; refused once another stage failed.
    fn wait(&self, ready: impl Fn(&HandoffState) -> bool) -> Result<(), EngineError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if state.failed {
                return Err(EngineError(
                    "another stage of the span refused its pass".into(),
                ));
            }
            if ready(&state) {
                return Ok(());
            }
            state = self
                .moved
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Records what `change` says and wakes every waiting stage.
    fn mark(&self, change: impl FnOnce(&mut HandoffState)) {
        change(
            &mut self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        self.moved.notify_all();
    }
}

/// **A wavefront stage's thread, failed unless it finished** (the review of 7ff69473f, its H1): dropped on any way out of
/// the thread that is not its stage's success (a refusal or a panic's unwinding), it marks the hand-offs failed and wakes
/// every stage waiting on them, so no stage waits for a hand-off its neighbour will never make.
struct FailsUnlessDone<'a> {
    handoffs: &'a Handoffs,
    done: bool,
}

impl Drop for FailsUnlessDone<'_> {
    fn drop(&mut self) {
        if !self.done {
            self.handoffs.mark(|state| state.failed = true);
        }
    }
}

impl NvidiaStreamSpan {
    /// Whether the stages' pools hold E4M3 codes (one plan cuts them all).
    pub(crate) fn kv_e4m3(&self) -> bool {
        self.stages.iter().all(|stage| stage.shape.kv_e4m3)
    }

    /// **The width every stage's attention accumulates in**, `None` where two stages differ (a span's stages are cut
    /// under one plan, so they never do).
    pub(crate) fn split_accumulate(
        &self,
    ) -> Option<crate::emitter::kernels::paged_flash::AttentionAccumulate> {
        let first = self.stages.first()?.split_accumulate()?;
        self.stages
            .iter()
            .all(|stage| stage.split_accumulate() == Some(first))
            .then_some(first)
    }

    /// **The span of `stages`** (in layer order, ranges that meet and cover the model): each stage's wide rows mapped for
    /// good (a span takes no pass scratch record), its inbox and its events made.
    ///
    /// # Errors
    /// Fewer than two stages, ranges that do not cover the model in order, or a driver refusal.
    pub(crate) fn new(mut stages: Vec<NvidiaStreamEngine>) -> Result<Self, EngineError> {
        if stages.len() < 2 {
            return Err(EngineError(
                "a span by layers of fewer than two stages".into(),
            ));
        }
        let mut end = 0;
        for stage in &stages {
            if stage.shape.stage_start != end {
                return Err(EngineError(format!(
                    "a stage begins at layer {} where the one before ended at {end}",
                    stage.shape.stage_start
                )));
            }
            end = stage.shape.stage_end;
        }
        if stages.last().is_none_or(|stage| !stage.shape.last_stage()) {
            return Err(EngineError(
                "a span's last stage does not end the model".into(),
            ));
        }
        // **each hand-off is one card's copy into its neighbour's memory**: peer access both ways between neighbouring
        // stages, where the cards reach each other (elsewhere the driver stages the copy through host memory, and a
        // stage's copy waits for the host's)
        for pair in stages.windows(2) {
            for (from, to) in [
                (&pair[0]._card, &pair[1]._card),
                (&pair[1]._card, &pair[0]._card),
            ] {
                if let Err(error) = from.enable_peer_access(to) {
                    eprintln!(
                        "tenta-backend-nvidia span peer_access=off cause=\"{error}\" (the hand-off is staged through host memory)"
                    );
                }
            }
        }
        let (mut inbox, mut handed, mut taken) = (Vec::new(), Vec::new(), Vec::new());
        for (index, stage) in stages.iter_mut().enumerate() {
            let wide = stage.widest_word_rows();
            if !stage.tails.map_to(wide)? {
                return Err(EngineError(format!(
                    "stage {index}'s card could not map its wide rows ({wide})"
                )));
            }
            let card = &stage._card;
            let bytes = wide * stage.shape.stream_width() as usize * 4;
            inbox.push(if index == 0 {
                Vec::new()
            } else {
                (0..SPAN_HANDOFF_SLOTS)
                    .map(|_| crate::engine::zeros(card, bytes))
                    .collect::<Result<Vec<_>, _>>()?
            });
            let events = || {
                (0..SPAN_HANDOFF_SLOTS)
                    .map(|_| card.create_event().map_err(fail))
                    .collect::<Result<Vec<_>, _>>()
            };
            handed.push(events()?);
            taken.push(events()?);
        }
        Ok(Self {
            stages,
            inbox,
            handed,
            taken,
            overlapped: 0,
        })
    }

    /// The span's stages, in layer order.
    pub(crate) fn stages(&self) -> &[NvidiaStreamEngine] {
        &self.stages
    }

    fn first(&self) -> &NvidiaStreamEngine {
        &self.stages[0]
    }

    fn last(&self) -> &NvidiaStreamEngine {
        &self.stages[self.stages.len() - 1]
    }

    /// **The model's suppressed tokens on the last stage**, the one that runs the head (ABI 85).
    pub(crate) fn set_suppressed(
        &mut self,
        ids: &[u32],
        vocabulary: u32,
    ) -> Result<(), crate::engine::EngineError> {
        self.last_mut().set_suppressed(ids, vocabulary)
    }

    fn last_mut(&mut self) -> &mut NvidiaStreamEngine {
        let last = self.stages.len() - 1;
        &mut self.stages[last]
    }

    /// **What stage `index` holds on its card past its build's count** (the stage ledger, the review of 7ff69473f): its step
    /// buffers' tails mapped for good past the floor and its inbox's hand-off slots.
    pub(crate) fn stage_beside(&self, index: usize) -> u64 {
        self.stages.get(index).map_or(0, |stage| {
            stage.tails.mapped_past_the_floor()
                + self.inbox[index]
                    .iter()
                    .map(|slot| slot.len() as u64)
                    .sum::<u64>()
        })
    }

    /// The bytes of `rows` rows of the stream.
    fn stream_bytes(&self, rows: usize) -> usize {
        rows * self.first().shape.stream_width() as usize * 4
    }

    /// **One pass through the stages one after another**: every stage admits and writes its rows first (a refusal moves
    /// no stage's state), then each runs its layers and hands its stream to the next, waited for. The head runs on the
    /// last stage where `how.head`.
    fn pass(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        pieces: Option<&[usize]>,
        how: RoutedStreamPass,
    ) -> Result<(), EngineError> {
        let last = self.stages.len() - 1;
        let bytes = self.stream_bytes(rows.len());
        let mut shapes = Vec::with_capacity(self.stages.len());
        for (index, stage) in self.stages.iter_mut().enumerate() {
            let how = RoutedStreamPass {
                prompt: how.prompt,
                head: how.head && index == last,
            };
            shapes.push((
                stage.put_pass(rows, per_seat, pieces, how, false)?,
                how.head,
            ));
        }
        for (index, (shape, head)) in shapes.iter().enumerate() {
            if index > 0 {
                let (before, after) = self.stages.split_at_mut(index);
                after[0]
                    .buffers
                    .stream
                    .copy_from(&before[index - 1].buffers.stream, bytes)
                    .map_err(fail)?;
            }
            self.stages[index].run_put(rows, shape, *head)?;
        }
        Ok(())
    }

    /// **A chunk run's wide passes overlapped across the stages** ([`tenta_schedule::pipeline::wavefront`]'s order, each
    /// stage enqueued by a thread of its own: a pass is thousands of launches, and the driver's queue holds fewer, so one
    /// host thread enqueueing every stage would wait at each stage's launches for that stage's card and run the stages one
    /// after the other). Each stage writes its pass's rows (a host write waits for its own card, so for its pass before),
    /// waits for the stage before's hand-off and copies it from its inbox, runs its layers, then waits until the next stage
    /// took the slot it writes and hands its stream over. A wait on another card's event is enqueued only once the host
    /// knows that event recorded for this pass ([`Handoffs`]). Every stage's passes run in prompt order on its own queue:
    /// the bits of [`Self::pass`] run pass after pass.
    fn wavefront(&mut self, passes: &[WidePass<'_>]) -> Result<(), EngineError> {
        let count = self.stages.len();
        let last = count - 1;
        // the shared order: each thread below walks its own stage's cells, in the order's pass order
        let cells: Vec<tenta_schedule::pipeline::WaveCell> =
            tenta_schedule::pipeline::wavefront(passes.len(), count, SPAN_HANDOFF_SLOTS)
                .map_err(|error| EngineError(error.to_string()))?;
        let bytes: Vec<usize> = passes
            .iter()
            .map(|pass| self.stream_bytes(pass.rows.len()))
            .collect();
        let handoffs = Handoffs::new(count);
        let (inbox, handed, taken) = (&self.inbox, &self.handed, &self.taken);
        let answers: Vec<Result<(), EngineError>> = std::thread::scope(|scope| {
            // a thread the system refuses to start fails the hand-offs before any other stage waits on it for good
            let threads: Vec<_> = self
                .stages
                .iter_mut()
                .enumerate()
                .map(|(index, stage)| {
                    let (handoffs, bytes, cells) = (&handoffs, &bytes, &cells);
                    let spawned = std::thread::Builder::new()
                        .name(format!("span-stage-{index}"))
                        .spawn_scoped(scope, move || {
                            let mut guard = FailsUnlessDone {
                                handoffs,
                                done: false,
                            };
                            let answer = (|| -> Result<(), EngineError> {
                                for cell in cells.iter().filter(|cell| cell.stage == index) {
                                    let (at, slot) = (cell.pass, cell.slot);
                                    let pass = &passes[at];
                                    let head = !pass.headless && index == last;
                                    let how = RoutedStreamPass { prompt: true, head };
                                    let shape = stage.put_pass(
                                        pass.rows,
                                        pass.rows.len(),
                                        Some(pass.pieces),
                                        how,
                                        false,
                                    )?;
                                    if let Some((before, _)) = cell.after {
                                        handoffs.wait(|state| state.handed[before] > at)?;
                                        stage
                                            .stream
                                            .wait_peer_event(&handed[before][slot])
                                            .map_err(fail)?;
                                        stage
                                            .buffers
                                            .stream
                                            .copy_from_async(
                                                &inbox[index][slot],
                                                bytes[at],
                                                &stage.stream,
                                            )
                                            .map_err(fail)?;
                                        taken[index][slot]
                                            .record(Some(&stage.stream))
                                            .map_err(fail)?;
                                        handoffs.mark(|state| state.taken[index] = at + 1);
                                    }
                                    stage.launches(&shape, head)?;
                                    if index < last {
                                        if let Some((next, freed)) = cell.slot_free {
                                            handoffs.wait(|state| state.taken[next] > freed)?;
                                            stage
                                                .stream
                                                .wait_peer_event(&taken[next][slot])
                                                .map_err(fail)?;
                                        }
                                        inbox[index + 1][slot]
                                            .copy_from_async(
                                                &stage.buffers.stream,
                                                bytes[at],
                                                &stage.stream,
                                            )
                                            .map_err(fail)?;
                                        handed[index][slot]
                                            .record(Some(&stage.stream))
                                            .map_err(fail)?;
                                        handoffs.mark(|state| state.handed[index] = at + 1);
                                    }
                                }
                                stage.stream.synchronize().map_err(fail)
                            })();
                            guard.done = answer.is_ok();
                            answer
                        });
                    spawned.map_err(|error| {
                        handoffs.mark(|state| state.failed = true);
                        EngineError(format!("a span stage's thread did not start: {error}"))
                    })
                })
                .collect();
            threads
                .into_iter()
                .map(|thread| {
                    thread?.join().unwrap_or_else(|_| {
                        Err(EngineError("a span stage's thread panicked".into()))
                    })
                })
                .collect()
        });
        // every stage waited for its card (or failed); the first refusal answers, a stage that only saw another fail
        // answers that one's
        for answer in answers {
            answer?;
        }
        if let Some(pass) = passes.last() {
            let head = !pass.headless;
            let last = self.last_mut();
            last.last_per_seat = if head { pass.rows.len() } else { 0 };
            last.last_seats = usize::from(head);
        }
        self.overlapped = passes.len();
        Ok(())
    }

    /// A seat's word on every stage.
    fn every(
        &self,
        word: impl Fn(&NvidiaStreamEngine) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        self.stages.iter().try_for_each(word)
    }
}

impl StepEngine for NvidiaStreamSpan {
    fn set_table_row(&mut self, slot: usize, row: &[u32]) -> Result<(), EngineError> {
        self.stages
            .iter_mut()
            .try_for_each(|stage| StepEngine::set_table_row(stage, slot, row))
    }

    fn reset_slot(&self, slot: usize) -> Result<(), EngineError> {
        self.every(|stage| StepEngine::reset_slot(stage, slot))
    }

    fn release_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        self.stages
            .iter_mut()
            .try_for_each(|stage| StepEngine::release_slot(stage, slot))
    }

    fn acquire_state(&self, slot: usize) -> Result<(), EngineError> {
        self.every(|stage| StepEngine::acquire_state(stage, slot))
    }

    /// The host's n-gram rows go to the stage that runs the n-gram layer; no other reads them.
    fn stage_side_rows(
        &mut self,
        rows: tenta_device::plugin::repr::StepSideRows,
    ) -> Result<(), EngineError> {
        let stage = self
            .stages
            .iter_mut()
            .find(|stage| stage.shape.holds_table())
            .ok_or("no stage runs the n-gram layer")?;
        StepEngine::stage_side_rows(stage, rows)
    }

    fn reads_side_rows(&self) -> bool {
        true
    }

    fn state_pages_missing(&self, seats: &[usize]) -> usize {
        self.stages
            .iter()
            .map(|stage| stage.pages_missing(seats))
            .max()
            .unwrap_or(0)
    }

    fn state_pages_free(&self) -> usize {
        self.stages
            .iter()
            .map(NvidiaStreamEngine::free_pages)
            .min()
            .unwrap_or(0)
    }

    fn state_pages_spare(&self) -> usize {
        self.stages
            .iter()
            .map(NvidiaStreamEngine::spare_pages)
            .min()
            .unwrap_or(0)
    }

    fn state_page_bytes(&self) -> u64 {
        self.snapshot_page_bytes()
    }

    /// **A block of the span's pool**: every stage's QSA layers' key and value halves and their indexer lanes, which a
    /// stage cut outside the one budget allocates a block of beside its pools
    /// ([`NvidiaStreamEngine::pool_block_bytes_with_lanes`], the group's figure too): the noted pool of Qwen4-35B-A3B
    /// on the 3090 pair was 459,120,640 bytes short of what its stages hold without them.
    fn pool_block_bytes(&self) -> Option<u64> {
        self.stages
            .iter()
            .map(NvidiaStreamEngine::pool_block_bytes_with_lanes)
            .sum::<Option<u64>>()
    }

    /// The least wide pass any stage holds (each mapped its wide rows for good).
    fn wide_pass_rows(&self) -> Option<usize> {
        self.stages
            .iter()
            .map(NvidiaStreamEngine::wide_pass_rows)
            .min()
    }

    fn runs_wide_runs(&self) -> bool {
        true
    }

    fn step_wide(
        &mut self,
        rows: &[StepRow],
        pieces: &[usize],
        headless: bool,
    ) -> Result<(), EngineError> {
        self.pass(
            rows,
            rows.len(),
            Some(pieces),
            RoutedStreamPass {
                prompt: true,
                head: !headless,
            },
        )
    }

    fn step_wide_run(&mut self, passes: &[WidePass<'_>]) -> Result<(), EngineError> {
        if passes.len() < 2 {
            for pass in passes {
                self.step_wide(pass.rows, pass.pieces, pass.headless)?;
            }
            return Ok(());
        }
        self.wavefront(passes)
    }

    fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            None,
            RoutedStreamPass {
                prompt: false,
                head: true,
            },
        )
    }

    fn step_prompt(
        &mut self,
        rows: &[StepRow],
        per_seat: usize,
        headless: bool,
    ) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            None,
            RoutedStreamPass {
                prompt: true,
                head: !headless,
            },
        )
    }

    fn step_headless(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), EngineError> {
        self.pass(
            rows,
            per_seat,
            None,
            RoutedStreamPass {
                prompt: per_seat > 1,
                head: false,
            },
        )
    }

    fn admit_group_origin(&self, firsts: &[u32]) -> Result<(), EngineError> {
        StepEngine::admit_group_origin(self.first(), firsts)
    }

    fn logits(&self, row: usize) -> Result<Vec<f32>, EngineError> {
        self.last().logits_of(row)
    }

    fn record_decode_graphs(&mut self, rows: usize) -> Result<usize, EngineError> {
        let mut recorded = usize::MAX;
        for stage in &mut self.stages {
            recorded = recorded.min(stage.record_decode_graphs(rows)?);
        }
        Ok(if recorded == usize::MAX { 0 } else { recorded })
    }

    fn greedy_picks(&mut self, rows: usize) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.last().greedy(rows).map(Some)
    }

    fn sampled_picks(
        &mut self,
        picks: &[(u32, tenta_device::plugin::repr::SamplingParamsRepr)],
    ) -> Result<Option<Vec<[u32; 4]>>, EngineError> {
        self.last_mut().sampled(picks).map(Some)
    }

    /// A seat's snapshot: every stage's page, in stage order.
    fn snapshot_page_bytes(&self) -> u64 {
        self.stages
            .iter()
            .map(NvidiaStreamEngine::snapshot_bytes)
            .sum()
    }

    fn snapshot_slot(&self, slot: usize) -> Result<Vec<u8>, EngineError> {
        let mut page = Vec::with_capacity(self.snapshot_page_bytes() as usize);
        for stage in &self.stages {
            page.extend(StepEngine::snapshot_slot(stage, slot)?);
        }
        Ok(page)
    }

    fn snapshot_slot_window(
        &self,
        slot: usize,
        offset: usize,
        window: &mut [u8],
    ) -> Result<(), EngineError> {
        let page = self.snapshot_slot(slot)?;
        let part = offset
            .checked_add(window.len())
            .and_then(|end| page.get(offset..end))
            .ok_or_else(|| EngineError("a window past the snapshot page".into()))?;
        window.copy_from_slice(part);
        Ok(())
    }

    fn restore_slot(&self, slot: usize, page: &[u8]) -> Result<(), EngineError> {
        if page.len() as u64 != self.snapshot_page_bytes() {
            return Err(EngineError(format!(
                "a snapshot page of {} bytes; the span's are {}",
                page.len(),
                self.snapshot_page_bytes()
            )));
        }
        let mut at = 0;
        for stage in &self.stages {
            let bytes = stage.snapshot_bytes() as usize;
            StepEngine::restore_slot(stage, slot, &page[at..at + bytes])?;
            at += bytes;
        }
        Ok(())
    }

    /// None: every step runs at its enqueue, as each stage's.
    fn card_steps(&self) -> Option<&crate::driver::CardSteps> {
        None
    }

    fn kv_image_bytes(&self, _blocks: usize) -> u64 {
        0
    }

    fn export_blocks(
        &self,
        _blocks: &[u32],
        _start: usize,
        _window: &mut [u8],
    ) -> Result<(), EngineError> {
        Err(span_refuses("a key/value export"))
    }

    fn spill_blocks(&mut self, _moves: &[(u32, u32)]) -> Result<(), EngineError> {
        Err(span_refuses("a spill"))
    }

    fn enable_verify(&mut self, _lanes: usize) -> Result<(), EngineError> {
        Err(span_refuses("verification"))
    }

    fn verify_step(&mut self, _runs: &[SpeculativeRun]) -> Result<(), EngineError> {
        Err(span_refuses("verification"))
    }

    fn commit_verified(&mut self, _commits: &[(u32, usize)]) -> Result<(), EngineError> {
        Err(span_refuses("verification"))
    }

    fn cancel_verify(&mut self, _slot: u32) {}

    fn attach_dflash(
        &mut self,
        _shape: &DFlashShape,
        _projections: tenta_execution_artifact::DFlashEncoding,
        _image: &[u8],
    ) -> Result<(), EngineError> {
        Err(span_refuses("a drafter"))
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
    ) -> Result<Vec<u32>, EngineError> {
        Err(span_refuses("a drafter"))
    }
}

#[cfg(test)]
mod tests {
    use super::{FailsUnlessDone, Handoffs};

    /// **A stage's thread that panics ends every wait on its hand-offs** (the review of 7ff69473f, its H1): stage 0 waits for
    /// stage 1 to take a slot; stage 1 panics before it takes it. The wait answers a refusal instead of blocking for good,
    /// and so does a wait begun after the panic.
    ///
    /// **Mutation caught:** the guard not marking the hand-offs failed on its drop (this test then hangs).
    #[test]
    fn a_panicking_stage_ends_its_neighbours_wait() {
        let handoffs = Handoffs::new(2);
        let waited = std::thread::scope(|scope| {
            let waiter = scope.spawn(|| handoffs.wait(|state| state.taken[1] > 0));
            let panicking = scope.spawn(|| {
                let _guard = FailsUnlessDone {
                    handoffs: &handoffs,
                    done: false,
                };
                std::thread::sleep(std::time::Duration::from_millis(20));
                panic!("a stage's launch panicked");
            });
            assert!(panicking.join().is_err(), "the stage panicked");
            waiter.join().expect("the waiter returns")
        });
        assert!(waited.is_err(), "the wait is refused");
        assert!(handoffs.wait(|_| false).is_err(), "a later wait too");
    }

    /// **A stage that finished fails nothing**: its guard, marked done, leaves its neighbours' waits standing.
    #[test]
    fn a_finished_stage_fails_nothing() {
        let handoffs = Handoffs::new(2);
        {
            let mut guard = FailsUnlessDone {
                handoffs: &handoffs,
                done: false,
            };
            guard.done = true;
        }
        handoffs.mark(|state| state.taken[1] = 1);
        assert!(handoffs.wait(|state| state.taken[1] > 0).is_ok());
    }
}
