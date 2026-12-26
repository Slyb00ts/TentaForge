// =============================================================================
// File: overlap.rs
// Description: Host bodies that run one at a time on threads of their own, and the plugin step
//              words that cross with none of them running (TF-P02-117, ADR-0061 P2): how the
//              replicas of one served name keep two cards computing at once.
// Example: let turns = overlap::overlapping(vec![Box::new(|| a.advance()), Box::new(|| b.advance())]);
// =============================================================================

//! **The baton.** Host state is single-threaded by design (`Rc`, `RefCell`, `Cell` throughout the
//! serving composition), and every model of one process shares one plugin session. A step word is
//! complete on return and the card computes inside it, so a host that steps two cards' models in
//! turn leaves each card idle while the other computes (TF-P02-115). [`overlapping`] runs several
//! host bodies, each on a thread of its own, **holding one process-wide baton**: only the thread
//! holding it runs host code. The baton is put down for exactly one thing, a step word's crossing
//! into the plugin ([`StepCrossing::cross`]) — the C call itself, with every host check made before
//! and every answer check after, under the baton again. So host code never runs on two threads at
//! once, and the plugin's own work of two bodies does.
//!
//! **Why that is sound.** Every access to host state happens under the baton, whose lock orders
//! them (a release on one thread happens before the next acquisition on another), so a non-atomic
//! reference count or borrow flag is never touched by two threads at once. What runs without the
//! baton touches no host object: it is the plugin's C function, given pointers to buffers the
//! crossing word's caller owns exclusively and does not touch until the word returns, and the ABI
//! forbids a plugin to call back into the core from inside a core call ([`crate::plugin`]'s
//! threading rule). The one `unsafe` this needs — moving a body that is not `Send` to the thread
//! that runs it — is [`crate::plugin::ffi::ThreadBound`], used here alone.
//!
//! **Where there is one body there is no thread.** [`overlapping`] of a single body runs it on the
//! calling thread with no baton taken, and a crossing on a thread that holds no baton puts nothing
//! down: every caller outside a replica group runs exactly as before.
//!
//! **A call that must run on the calling thread is lent to it** ([`on_the_lender`]): the thread that
//! called [`overlapping`] waits for its bodies by serving their lent calls, each under the baton,
//! while the asking body waits with its own baton put down. A model word the source parent admits
//! only on the thread that published its rows (ADR-0035) runs there, the gate unchanged.

use crate::plugin::error::{PluginRefusal, PluginResult};
use crate::plugin::ffi::{LentCall, ThreadBound, lend};
use crate::plugin::groups::GroupFunction;
use crate::plugin::repr::{
    BatchedStepRepr, ExecutableHandle, GreedyPickRepr, MutSliceRepr, PrefillChunkInput,
    PrefillChunkRepr, SampledPickRepr, SamplingParamsRepr, SeatContextRepr, SliceRepr,
    VerifyRunInput, VerifyRunRepr,
};
use crate::plugin::repr::{
    DraftProposalRepr, SpeculativePickRepr, SpeechPatchesInfoRepr, SpeechStepAnswerRepr,
    SpeechStepInput, SpeechStepRowRepr,
};
use crate::plugin::status::Status;
use std::cell::RefCell;
use std::marker::PhantomData;
use std::sync::mpsc;
use std::sync::{Mutex, MutexGuard, PoisonError};

/// The one baton of this process.
static BATON: Mutex<()> = Mutex::new(());

thread_local! {
    /// The baton, while this thread holds it.
    static HELD: RefCell<Option<MutexGuard<'static, ()>>> = const { RefCell::new(None) };
    /// The thread that called [`overlapping`], while this thread runs one of its bodies.
    static LENDER: RefCell<Option<mpsc::Sender<ToTheLender>>> = const { RefCell::new(None) };
}

/// What a body sends the thread that called [`overlapping`]: a call to run, or its own end.
enum ToTheLender {
    Call(LentCall),
    Ended,
}

/// A body's end told to the lender however the body ends, a panic included.
struct Ending(mpsc::Sender<ToTheLender>);

impl Drop for Ending {
    fn drop(&mut self) {
        LENDER.with(|lender| lender.borrow_mut().take());
        let _told = self.0.send(ToTheLender::Ended);
    }
}

/// The stack each overlapping body runs on: the serving composition's turn is deep, and a spawned
/// thread's default stack is a quarter of the main thread's.
const BODY_STACK_BYTES: usize = 32 << 20;

fn take_baton() -> MutexGuard<'static, ()> {
    let span = crate::hot_trace::Span::start();
    let guard = BATON.lock().unwrap_or_else(PoisonError::into_inner);
    span.stop(crate::hot_trace::Point::BatonWait);
    guard
}

/// **Runs each body on a thread of its own, one body's host code at a time**, and answers their
/// results in the order given.
///
/// Each body holds the baton for the whole of its run except across a step word's crossing into
/// the plugin, so the plugin's work of several bodies overlaps and nothing else does. A single
/// body (or none) runs on this thread, holding nothing, exactly as a direct call would. A body
/// that panics is resumed on this thread once every body has ended. A body may not call
/// `overlapping` itself (the baton is not reentrant): a nested call is refused by a panic rather
/// than left to deadlock.
pub fn overlapping<'scope, T>(bodies: Vec<Box<dyn FnOnce() -> T + 'scope>>) -> Vec<T> {
    if bodies.len() < 2 {
        return bodies.into_iter().map(|body| body()).collect();
    }
    if holds_baton() {
        std::panic::resume_unwind(Box::new(
            "overlapping was called from a body of overlapping, which holds the baton".to_owned(),
        ));
    }
    // **The baton is held while the bodies are handed out**, so a body whose thread cannot be
    // started is dropped holding it, and no body's host code starts before every thread is spawned.
    let handing = holding_guard();
    let (lending, lent) = mpsc::channel();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(bodies.len());
        for body in bodies {
            let body = ThreadBound::new(body);
            let lending = lending.clone();
            let spawned = std::thread::Builder::new()
                .name("tenta-overlap".to_owned())
                .stack_size(BODY_STACK_BYTES)
                .spawn_scoped(scope, move || {
                    let body = body.into_inner();
                    LENDER.with(|lender| *lender.borrow_mut() = Some(lending.clone()));
                    let _ending = Ending(lending);
                    ThreadBound::new(holding(body))
                });
            handles.push(spawned);
        }
        drop(lending);
        drop(handing);
        serve_lent_calls(
            &lent,
            handles.iter().filter(|handle| handle.is_ok()).count(),
        );
        let mut answers = Vec::with_capacity(handles.len());
        let mut panicked = None;
        let mut refused = None;
        for handle in handles {
            match handle {
                Ok(handle) => match handle.join() {
                    Ok(answer) => answers.push(answer.into_inner()),
                    Err(payload) => {
                        panicked.get_or_insert(payload);
                    }
                },
                Err(error) => {
                    refused.get_or_insert(error);
                }
            }
        }
        if let Some(payload) = panicked {
            std::panic::resume_unwind(payload);
        }
        if let Some(error) = refused {
            std::panic::resume_unwind(Box::new(format!(
                "an overlapping body's thread could not be started: {error}"
            )));
        }
        answers
    })
}

/// **The calling thread's wait for its bodies**: it runs each lent call under the baton until every
/// started body has told its end.
fn serve_lent_calls(lent: &mpsc::Receiver<ToTheLender>, mut running: usize) {
    while running > 0 {
        match lent.recv() {
            Ok(ToTheLender::Call(call)) => holding(|| call.run()),
            Ok(ToTheLender::Ended) => running -= 1,
            Err(_) => break,
        }
    }
}

/// **Runs `call` on the thread that called [`overlapping`]**, from a body of it: the call is lent to
/// that thread, which runs it holding the baton, while this body waits with its baton put down; a
/// panic in `call` is resumed here. Outside a body (a lone body, or no overlap) it is a plain call.
/// For a host call that only the calling thread may make: a model word the source parent admits only
/// on the thread that published its rows (the replicas of a speech model encoding a reference).
pub fn on_the_lender<T>(call: impl FnOnce() -> T) -> T {
    let Some(lender) = LENDER.with(|lender| lender.borrow().clone()) else {
        return call();
    };
    let answer = lend(
        call,
        |lent| {
            let _handed = lender.send(ToTheLender::Call(lent));
        },
        |finished| {
            released(|| {
                let _ran = finished.recv();
            });
        },
    );
    match answer {
        Ok(Ok(value)) => value,
        Ok(Err(payload)) => std::panic::resume_unwind(payload),
        // the lender is gone (it serves until every body ended, so never while one asks)
        Err(call) => call(),
    }
}

/// The baton taken on this thread for a moment, not recorded as held: [`overlapping`]'s hand-out.
fn holding_guard() -> MutexGuard<'static, ()> {
    take_baton()
}

/// Runs `body` holding the baton, put down again however `body` ends.
fn holding<T>(body: impl FnOnce() -> T) -> T {
    struct PutDown;
    impl Drop for PutDown {
        fn drop(&mut self) {
            HELD.with(|held| held.borrow_mut().take());
        }
    }
    let guard = take_baton();
    HELD.with(|held| *held.borrow_mut() = Some(guard));
    let _put_down = PutDown;
    body()
}

/// **Runs `body` with this thread's baton put down**, taken up again however `body` ends; on a
/// thread that holds none, simply runs it. Only a crossing calls it: `body` must touch no host
/// state.
fn released<T>(body: impl FnOnce() -> T) -> T {
    struct TakeUp(bool);
    impl Drop for TakeUp {
        fn drop(&mut self) {
            if self.0 {
                let guard = take_baton();
                HELD.with(|held| *held.borrow_mut() = Some(guard));
            }
        }
    }
    let held = HELD.with(|held| held.borrow_mut().take());
    let _take_up = TakeUp(held.is_some());
    drop(held);
    body()
}

/// Whether this thread holds the baton: a body of [`overlapping`] does, any other thread does not.
#[must_use]
pub fn holds_baton() -> bool {
    HELD.with(|held| held.borrow().is_some())
}

/// **Runs `body` with this thread's baton put down**, as a step word's crossing does, for work that
/// touches no host state: `body` and what it answers are `Send`, so whatever it reaches could as
/// well be on another thread, and the other bodies of [`overlapping`] run their host code meanwhile.
/// What a scripted executor's device time stands in for; on a thread that holds no baton it is
/// simply a call.
pub fn without_baton<T: Send>(body: impl FnOnce() -> T + Send) -> T {
    released(body)
}

// ---- the step words that cross -------------------------------------------------------------

/// **A step word, as the session hands it to its transport** (TF-P02-117): one of the words in
/// which a card computes — `step_rows`, `verify_rows`, `prefill_rows`, `draft` and, since ABI 32,
/// `step_greedy` and `prefill_greedy`, since ABI 36 the `collect_step` that waits for an
/// enqueued `step_rows` (ADR-0064), and since ABI 45 `step_sampled` and `verify_sampled` — with the caller's arguments. A transport either answers it at once ([`StepCrossing::Answered`], what every
/// transport but the in-process one does) or prepares its C call to cross with no host state
/// borrowed.
pub enum StepWord<'a, 'b> {
    StepRows {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        steps: &'a [BatchedStepRepr],
        rows: &'a mut [&'b mut [f32]],
        presence: &'a mut [u8],
    },
    VerifyRows {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        runs: &'a [VerifyRunInput<'a>],
        rows: &'a mut [&'b mut [f32]],
    },
    PrefillRows {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        chunks: &'a [PrefillChunkInput<'a>],
        rows: &'a mut [&'b mut [f32]],
        /// The call's cut budget in milliseconds (ABI 80), zero for a pass run whole.
        cut_ms: u16,
    },
    /// One seat's consecutive prompt chunks (ABI 72 group 48): `completed` is the run's out parameter, the chunks
    /// written whole, which the backend writes on every answer past admission, a refusal included.
    PrefillChunkRun {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        chunks: &'a [PrefillChunkInput<'a>],
        rows: &'a mut [&'b mut [f32]],
        completed: &'a mut u64,
        /// The run's cut budget in milliseconds (ABI 93), zero for a run written whole.
        cut_ms: u16,
    },
    Draft {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        last_token: u32,
        out: &'a mut [u32],
    },
    StepGreedy {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        steps: &'a [BatchedStepRepr],
        picks: &'a [u8],
        rows: &'a mut [&'b mut [f32]],
        answers: &'a mut [GreedyPickRepr],
        presence: &'a mut [u8],
    },
    PrefillGreedy {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        chunks: &'a [PrefillChunkInput<'a>],
        picks: &'a [u8],
        rows: &'a mut [&'b mut [f32]],
        answers: &'a mut [GreedyPickRepr],
    },
    VerifyGreedy {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        runs: &'a [VerifyRunInput<'a>],
        picks: &'a [u8],
        rows: &'a mut [&'b mut [f32]],
        answers: &'a mut [GreedyPickRepr],
    },
    StepSampled {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        steps: &'a [BatchedStepRepr],
        kinds: &'a [u8],
        params: &'a [SamplingParamsRepr],
        rows: &'a mut [&'b mut [f32]],
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
        presence: &'a mut [u8],
    },
    VerifySampled {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        runs: &'a [VerifyRunInput<'a>],
        kinds: &'a [u8],
        params: &'a [SamplingParamsRepr],
        rows: &'a mut [&'b mut [f32]],
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
    },
    /// `verify_sampled` with speculative runs (ABI 46).
    VerifySpeculative {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        runs: &'a [VerifyRunInput<'a>],
        kinds: &'a [u8],
        params: &'a [SamplingParamsRepr],
        proposals: &'a [DraftProposalRepr],
        rows: &'a mut [&'b mut [f32]],
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
        speculative: &'a mut [SpeculativePickRepr],
    },
    /// `draft` with a draw (ABI 46).
    DraftSampled {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        last_token: u32,
        params: &'a SamplingParamsRepr,
        proposals: &'a mut [DraftProposalRepr],
    },
    /// The wait for an enqueued `step_rows` (ABI 36 group 35): the card computes inside it as it
    /// does inside `step_rows`, so the baton is put down across it the same way.
    CollectStep {
        executable: ExecutableHandle,
        ticket: u64,
        rows: &'a mut [&'b mut [f32]],
        presence: &'a mut [u8],
    },
    /// `step_speech_rows` (ABI 87, group 51): a speech model's round, each row's answer written into `answers`, one a
    /// row. It crosses so the replicas of a speech model step their cards at once (ADR-0071).
    StepSpeechRows {
        executable: ExecutableHandle,
        seat: &'a SeatContextRepr,
        rows: &'a [SpeechStepInput<'a>],
        destinations: &'a mut [&'b mut [f32]],
        answers: &'a mut [SpeechStepAnswerRepr],
    },
}

impl StepWord<'_, '_> {
    /// The word's function, as the session gate and every refusal name it.
    #[must_use]
    pub fn function(&self) -> GroupFunction {
        match self {
            Self::StepRows { .. } => GroupFunction::StepRows,
            Self::VerifyRows { .. } => GroupFunction::VerifyRows,
            Self::PrefillRows { .. } => GroupFunction::PrefillRows,
            Self::PrefillChunkRun { .. } => GroupFunction::PrefillChunkRun,
            Self::Draft { .. } => GroupFunction::Draft,
            Self::StepGreedy { .. } => GroupFunction::StepGreedy,
            Self::PrefillGreedy { .. } => GroupFunction::PrefillGreedy,
            Self::VerifyGreedy { .. } => GroupFunction::VerifyGreedy,
            Self::StepSampled { .. } => GroupFunction::StepSampled,
            Self::VerifySampled { .. } => GroupFunction::VerifySampled,
            Self::VerifySpeculative { .. } => GroupFunction::VerifySpeculative,
            Self::DraftSampled { .. } => GroupFunction::DraftSampled,
            Self::CollectStep { .. } => GroupFunction::CollectStep,
            Self::StepSpeechRows { .. } => GroupFunction::StepSpeechRows,
        }
    }

    /// **Answers the word on `adapter` at once**, through its ordinary method: what a transport
    /// that does not cross does with every step word.
    pub fn answer_on<A: crate::plugin::hosting::TrustedModelTransport + ?Sized>(
        self,
        adapter: &mut A,
    ) -> PluginResult<u64> {
        match self {
            Self::StepRows {
                executable,
                seat,
                steps,
                rows,
                presence,
            } => adapter.step_rows(executable, seat, steps, rows, presence),
            Self::VerifyRows {
                executable,
                seat,
                runs,
                rows,
            } => adapter.verify_rows(executable, seat, runs, rows),
            Self::PrefillRows {
                executable,
                seat,
                chunks,
                rows,
                cut_ms: 0,
            } => adapter.prefill_rows(executable, seat, chunks, rows),
            Self::PrefillRows {
                executable,
                seat,
                chunks,
                rows,
                cut_ms,
            } => adapter.prefill_rows_cut(executable, seat, chunks, rows, cut_ms),
            Self::PrefillChunkRun {
                executable,
                seat,
                chunks,
                rows,
                completed,
                cut_ms: 0,
            } => adapter.prefill_chunk_run(executable, seat, chunks, rows, completed),
            Self::PrefillChunkRun {
                executable,
                seat,
                chunks,
                rows,
                completed,
                cut_ms,
            } => adapter.prefill_chunk_run_cut(executable, seat, chunks, rows, completed, cut_ms),
            Self::Draft {
                executable,
                seat,
                last_token,
                out,
            } => adapter.draft(executable, seat, last_token, out),
            Self::StepGreedy {
                executable,
                seat,
                steps,
                picks,
                rows,
                answers,
                presence,
            } => adapter.step_greedy(executable, seat, steps, picks, rows, answers, presence),
            Self::PrefillGreedy {
                executable,
                seat,
                chunks,
                picks,
                rows,
                answers,
            } => adapter.prefill_greedy(executable, seat, chunks, picks, rows, answers),
            Self::VerifyGreedy {
                executable,
                seat,
                runs,
                picks,
                rows,
                answers,
            } => adapter.verify_greedy(executable, seat, runs, picks, rows, answers),
            Self::StepSampled {
                executable,
                seat,
                steps,
                kinds,
                params,
                rows,
                greedy,
                sampled,
                presence,
            } => adapter.step_sampled(
                executable, seat, steps, kinds, params, rows, greedy, sampled, presence,
            ),
            Self::VerifySampled {
                executable,
                seat,
                runs,
                kinds,
                params,
                rows,
                greedy,
                sampled,
            } => {
                adapter.verify_sampled(executable, seat, runs, kinds, params, rows, greedy, sampled)
            }
            Self::VerifySpeculative {
                executable,
                seat,
                runs,
                kinds,
                params,
                proposals,
                rows,
                greedy,
                sampled,
                speculative,
            } => adapter.verify_speculative(
                executable,
                seat,
                runs,
                kinds,
                params,
                proposals,
                rows,
                greedy,
                sampled,
                speculative,
            ),
            Self::DraftSampled {
                executable,
                seat,
                last_token,
                params,
                proposals,
            } => adapter.draft_sampled(executable, seat, last_token, params, proposals),
            Self::CollectStep {
                executable,
                ticket,
                rows,
                presence,
            } => adapter.collect_step(executable, ticket, rows, presence),
            Self::StepSpeechRows {
                executable,
                seat,
                rows,
                destinations,
                answers,
            } => {
                let answered = adapter.step_speech_rows(executable, seat, rows, destinations)?;
                if answered.len() != answers.len() {
                    return Err(PluginRefusal::MalformedBuffer {
                        function: GroupFunction::StepSpeechRows,
                    });
                }
                answers.copy_from_slice(&answered);
                Ok(answers.len() as u64)
            }
        }
    }
}

/// The C function of `step_sampled` (ABI 45), as group 42's table spells it.
pub(crate) type StepSampledCall = extern "C" fn(
    ExecutableHandle,
    *const SeatContextRepr,
    SliceRepr<BatchedStepRepr>,
    SliceRepr<u8>,
    SliceRepr<SamplingParamsRepr>,
    SliceRepr<MutSliceRepr<f32>>,
    MutSliceRepr<GreedyPickRepr>,
    MutSliceRepr<SampledPickRepr>,
    MutSliceRepr<u8>,
    *mut u64,
) -> Status;

/// The C function of `verify_sampled` (ABI 45), as group 42's table spells it.
pub(crate) type VerifySampledCall = extern "C" fn(
    ExecutableHandle,
    *const SeatContextRepr,
    SliceRepr<VerifyRunRepr>,
    SliceRepr<u8>,
    SliceRepr<SamplingParamsRepr>,
    SliceRepr<MutSliceRepr<f32>>,
    MutSliceRepr<GreedyPickRepr>,
    MutSliceRepr<SampledPickRepr>,
    *mut u64,
) -> Status;

/// The C function of `verify_speculative` (ABI 46), as group 42's table spells it.
pub(crate) type VerifySpeculativeCall = extern "C" fn(
    ExecutableHandle,
    *const SeatContextRepr,
    SliceRepr<VerifyRunRepr>,
    SliceRepr<u8>,
    SliceRepr<SamplingParamsRepr>,
    SliceRepr<DraftProposalRepr>,
    SliceRepr<MutSliceRepr<f32>>,
    MutSliceRepr<GreedyPickRepr>,
    MutSliceRepr<SampledPickRepr>,
    MutSliceRepr<SpeculativePickRepr>,
    *mut u64,
) -> Status;

/// The C function of `draft_sampled` (ABI 46), as group 42's table spells it.
pub(crate) type DraftSampledCall = extern "C" fn(
    ExecutableHandle,
    *const SeatContextRepr,
    u32,
    *const SamplingParamsRepr,
    MutSliceRepr<DraftProposalRepr>,
    *mut u64,
) -> Status;

/// The C function of `step_speech_rows` (ABI 87), as group 51's table spells it: no out parameter, an answer a row.
pub(crate) type StepSpeechRowsCall = extern "C" fn(
    ExecutableHandle,
    *const SeatContextRepr,
    SliceRepr<SpeechStepRowRepr>,
    SliceRepr<MutSliceRepr<f32>>,
    MutSliceRepr<SpeechStepAnswerRepr>,
) -> Status;

/// **The record buffers a crossing word lends its C call**, each for the call alone.
#[derive(Default)]
pub(crate) struct Lent<'x> {
    presence: Option<&'x mut [u8]>,
    answers: Option<&'x mut [GreedyPickRepr]>,
    sampled: Option<&'x mut [SampledPickRepr]>,
    speculative: Option<&'x mut [SpeculativePickRepr]>,
    proposals: Option<&'x mut [DraftProposalRepr]>,
    /// A chunk run's out parameter (ABI 72), written by the backend on a refusal too.
    completed: Option<&'x mut u64>,
    /// A speech round's answers (ABI 87), one a row.
    speech: Option<&'x mut [SpeechStepAnswerRepr]>,
}

/// The C function of a word that crosses, with the argument storage it reads.
pub(crate) enum PreparedCall {
    StepRows {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<BatchedStepRepr>,
            SliceRepr<MutSliceRepr<f32>>,
            MutSliceRepr<u8>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        steps: SliceRepr<BatchedStepRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    VerifyRows {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<VerifyRunRepr>,
            SliceRepr<MutSliceRepr<f32>>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        runs: Vec<VerifyRunRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    PrefillRows {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<PrefillChunkRepr>,
            SliceRepr<MutSliceRepr<f32>>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        chunks: Vec<PrefillChunkRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    PrefillChunkRun {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<PrefillChunkRepr>,
            SliceRepr<MutSliceRepr<f32>>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        chunks: Vec<PrefillChunkRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    Draft {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            u32,
            MutSliceRepr<u32>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        last_token: u32,
        out: MutSliceRepr<u32>,
    },
    StepGreedy {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<BatchedStepRepr>,
            SliceRepr<u8>,
            SliceRepr<MutSliceRepr<f32>>,
            MutSliceRepr<GreedyPickRepr>,
            MutSliceRepr<u8>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        steps: SliceRepr<BatchedStepRepr>,
        picks: SliceRepr<u8>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    PrefillGreedy {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<PrefillChunkRepr>,
            SliceRepr<u8>,
            SliceRepr<MutSliceRepr<f32>>,
            MutSliceRepr<GreedyPickRepr>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        chunks: Vec<PrefillChunkRepr>,
        picks: SliceRepr<u8>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    VerifyGreedy {
        call: extern "C" fn(
            ExecutableHandle,
            *const SeatContextRepr,
            SliceRepr<VerifyRunRepr>,
            SliceRepr<u8>,
            SliceRepr<MutSliceRepr<f32>>,
            MutSliceRepr<GreedyPickRepr>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        runs: Vec<VerifyRunRepr>,
        picks: SliceRepr<u8>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    StepSampled {
        call: StepSampledCall,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        steps: SliceRepr<BatchedStepRepr>,
        kinds: SliceRepr<u8>,
        params: SliceRepr<SamplingParamsRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    VerifySampled {
        call: VerifySampledCall,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        runs: Vec<VerifyRunRepr>,
        kinds: SliceRepr<u8>,
        params: SliceRepr<SamplingParamsRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    VerifySpeculative {
        call: VerifySpeculativeCall,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        runs: Vec<VerifyRunRepr>,
        kinds: SliceRepr<u8>,
        params: SliceRepr<SamplingParamsRepr>,
        proposals: SliceRepr<DraftProposalRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    DraftSampled {
        call: DraftSampledCall,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        last_token: u32,
        params: *const SamplingParamsRepr,
    },
    CollectStep {
        call: extern "C" fn(
            ExecutableHandle,
            u64,
            SliceRepr<MutSliceRepr<f32>>,
            MutSliceRepr<u8>,
            *mut u64,
        ) -> Status,
        executable: ExecutableHandle,
        ticket: u64,
        destinations: Vec<MutSliceRepr<f32>>,
    },
    StepSpeechRows {
        call: StepSpeechRowsCall,
        executable: ExecutableHandle,
        seat: *const SeatContextRepr,
        rows: Vec<SpeechStepRowRepr>,
        destinations: Vec<MutSliceRepr<f32>>,
    },
}

impl PreparedCall {
    fn function(&self) -> GroupFunction {
        match self {
            Self::StepRows { .. } => GroupFunction::StepRows,
            Self::VerifyRows { .. } => GroupFunction::VerifyRows,
            Self::PrefillRows { .. } => GroupFunction::PrefillRows,
            Self::PrefillChunkRun { .. } => GroupFunction::PrefillChunkRun,
            Self::Draft { .. } => GroupFunction::Draft,
            Self::StepGreedy { .. } => GroupFunction::StepGreedy,
            Self::PrefillGreedy { .. } => GroupFunction::PrefillGreedy,
            Self::VerifyGreedy { .. } => GroupFunction::VerifyGreedy,
            Self::StepSampled { .. } => GroupFunction::StepSampled,
            Self::VerifySampled { .. } => GroupFunction::VerifySampled,
            Self::VerifySpeculative { .. } => GroupFunction::VerifySpeculative,
            Self::DraftSampled { .. } => GroupFunction::DraftSampled,
            Self::CollectStep { .. } => GroupFunction::CollectStep,
            Self::StepSpeechRows { .. } => GroupFunction::StepSpeechRows,
        }
    }

    /// Makes the C call. `presence` is `step_rows`' (and `step_greedy`'s) presence buffer,
    /// `answers` a greedy word's records and `sampled` a sampled word's records, each lent for the
    /// call alone.
    fn run(&self, lent: Lent<'_>) -> PluginResult<u64> {
        let presence = lent
            .presence
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        let answers = lent
            .answers
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        let sampled = lent
            .sampled
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        let speculative = lent
            .speculative
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        let proposals = lent
            .proposals
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        // **a chunk run writes its count into storage the check holds**, read after a refusal as after an answer: the
        // ordinary out slot below is dropped on a refusal
        let completed: Option<*mut u64> = lent.completed.map(std::ptr::from_mut);
        let speech = lent
            .speech
            .map_or_else(MutSliceRepr::empty, MutSliceRepr::of);
        crate::plugin::ffi::call_out_unwitnessed(self.function(), 0_u64, |out| match self {
            Self::StepRows {
                call,
                executable,
                seat,
                steps,
                destinations,
            } => call(
                *executable,
                *seat,
                *steps,
                SliceRepr::of(destinations),
                presence,
                out,
            ),
            Self::VerifyRows {
                call,
                executable,
                seat,
                runs,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(runs),
                SliceRepr::of(destinations),
                out,
            ),
            Self::PrefillRows {
                call,
                executable,
                seat,
                chunks,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(chunks),
                SliceRepr::of(destinations),
                out,
            ),
            Self::PrefillChunkRun {
                call,
                executable,
                seat,
                chunks,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(chunks),
                SliceRepr::of(destinations),
                completed.unwrap_or(out),
            ),
            Self::Draft {
                call,
                executable,
                seat,
                last_token,
                out: tokens,
            } => call(*executable, *seat, *last_token, *tokens, out),
            Self::StepGreedy {
                call,
                executable,
                seat,
                steps,
                picks,
                destinations,
            } => call(
                *executable,
                *seat,
                *steps,
                *picks,
                SliceRepr::of(destinations),
                answers,
                presence,
                out,
            ),
            Self::PrefillGreedy {
                call,
                executable,
                seat,
                chunks,
                picks,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(chunks),
                *picks,
                SliceRepr::of(destinations),
                answers,
                out,
            ),
            Self::VerifyGreedy {
                call,
                executable,
                seat,
                runs,
                picks,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(runs),
                *picks,
                SliceRepr::of(destinations),
                answers,
                out,
            ),
            Self::StepSampled {
                call,
                executable,
                seat,
                steps,
                kinds,
                params,
                destinations,
            } => call(
                *executable,
                *seat,
                *steps,
                *kinds,
                *params,
                SliceRepr::of(destinations),
                answers,
                sampled,
                presence,
                out,
            ),
            Self::VerifySampled {
                call,
                executable,
                seat,
                runs,
                kinds,
                params,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(runs),
                *kinds,
                *params,
                SliceRepr::of(destinations),
                answers,
                sampled,
                out,
            ),
            Self::VerifySpeculative {
                call,
                executable,
                seat,
                runs,
                kinds,
                params,
                proposals: drafted,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(runs),
                *kinds,
                *params,
                *drafted,
                SliceRepr::of(destinations),
                answers,
                sampled,
                speculative,
                out,
            ),
            Self::DraftSampled {
                call,
                executable,
                seat,
                last_token,
                params,
            } => call(*executable, *seat, *last_token, *params, proposals, out),
            Self::CollectStep {
                call,
                executable,
                ticket,
                destinations,
            } => call(
                *executable,
                *ticket,
                SliceRepr::of(destinations),
                presence,
                out,
            ),
            // the word has no out parameter: its answer is a record a row, and the count is the check's
            Self::StepSpeechRows {
                call,
                executable,
                seat,
                rows,
                destinations,
            } => call(
                *executable,
                *seat,
                SliceRepr::of(rows),
                SliceRepr::of(destinations),
                speech,
            ),
        })
    }
}

/// What a crossed word's answer is held to once the baton is held again.
pub(crate) enum AnswerCheck<'a> {
    /// One presence byte per step and that many rows (`step_rows`); the presence buffer is lent
    /// to the C call and read here once it returned.
    Batched {
        steps: usize,
        presence: &'a mut [u8],
    },
    /// Exactly this many rows (`verify_rows`, `prefill_rows`).
    Counted(usize),
    /// At most this many tokens (`draft`).
    AtMost(u64),
    /// A chunk run (ABI 72): on `OK` `completed` is every one of `chunks`; on a refusal it is at most `chunks` (the
    /// transport holds that before it reads the count). The count is lent to the C call and read here once it returned.
    ChunkRun { chunks: u64, completed: &'a mut u64 },
    /// `step_rows`' rule beside a record a flagged step (`step_greedy`), every answered record
    /// admitted against `vocabulary`; the presence buffer and the records are lent to the C call
    /// and read here once it returned.
    GreedySteps {
        steps: usize,
        picks: &'a [u8],
        answers: &'a mut [GreedyPickRepr],
        presence: &'a mut [u8],
        vocabulary: u32,
    },
    /// Exactly this many deciding chunks (`prefill_greedy`) or rows (`verify_greedy`), every record admitted against
    /// `vocabulary`; the records are lent to the C call and read here once it returned.
    GreedyCounted {
        total: usize,
        answers: &'a mut [GreedyPickRepr],
        vocabulary: u32,
    },
    /// `step_rows`' rule beside a record a step of kind `1` or `2` (`step_sampled`), every answered
    /// record admitted against `vocabulary`; the presence buffer and both record arrays are lent
    /// to the C call and read here once it returned.
    SampledSteps {
        kinds: &'a [u8],
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
        presence: &'a mut [u8],
        vocabulary: u32,
    },
    /// Exactly this many rows of every kind (`verify_sampled`), every record admitted against
    /// `vocabulary`; both record arrays are lent to the C call and read here once it returned.
    SampledCounted {
        total: usize,
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
        vocabulary: u32,
    },
    /// Exactly this many rows of every kind (`verify_speculative`), every record admitted against
    /// `vocabulary` and each speculative record against the draft token it judged; the record
    /// arrays are lent to the C call and read here once it returned.
    SpeculativeCounted {
        total: usize,
        greedy: &'a mut [GreedyPickRepr],
        sampled: &'a mut [SampledPickRepr],
        speculative: &'a mut [SpeculativePickRepr],
        drafts: Vec<Option<u32>>,
        vocabulary: u32,
    },
    /// At most the records given (`draft_sampled`), every answered one a drawn proposal under its
    /// row's parameters; the records are lent to the C call and read here once it returned.
    Drafted {
        params: SamplingParamsRepr,
        proposals: &'a mut [DraftProposalRepr],
    },
    /// Every row of a speech round answered by its rule (`step_speech_rows`, ABI 87), against its destination's length;
    /// the records are lent to the C call and read here once it returned.
    SpeechRows {
        /// The model's facts, boxed: a crossing is moved whole, and they are its largest part.
        info: Box<SpeechPatchesInfoRepr>,
        lengths: Vec<usize>,
        answers: &'a mut [SpeechStepAnswerRepr],
    },
    /// `step_rows`' rule for the collect of an enqueued step ticket (ABI 36): the ticket is
    /// retired by the settle, as the ordinary `collect_step` retires it.
    Collected {
        executable: ExecutableHandle,
        ticket: u64,
        steps: usize,
        presence: &'a mut [u8],
    },
}

/// **A step word on its way across**: answered already, or a C call prepared with every host check
/// made, borrowing the caller's buffers for `'a` and nothing of the transport.
pub struct StepCrossing<'a>(Crossing<'a>);

enum Crossing<'a> {
    Answered(PluginResult<u64>),
    Prepared {
        call: PreparedCall,
        check: AnswerCheck<'a>,
        lost: LossScope,
        buffers: PhantomData<&'a mut ()>,
    },
}

/// **What a `DEVICE_LOST` answer to a crossed word may fence** (TF-P02-121), decided by the
/// transport before the word crossed: the device the word's model runs whole on, when the host
/// proved it, or the whole transport.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum LossScope {
    /// Every word, as before: the answer's scope is not proven.
    Transport,
    /// The one device (its handle key) the word's model runs whole on.
    Device((u64, u64)),
}

/// **A step word's answer, back from across**, to be settled by the transport that prepared it.
pub struct CrossedStep<'a>(pub(crate) Crossed<'a>);

pub(crate) enum Crossed<'a> {
    Answered(PluginResult<u64>),
    Crossed {
        function: GroupFunction,
        answer: PluginResult<u64>,
        check: AnswerCheck<'a>,
        lost: LossScope,
    },
}

impl<'a> StepCrossing<'a> {
    /// A word the transport answered itself, as every word was answered before crossings.
    #[must_use]
    pub fn answered(answer: PluginResult<u64>) -> Self {
        Self(Crossing::Answered(answer))
    }

    pub(crate) fn prepared(call: PreparedCall, check: AnswerCheck<'a>, lost: LossScope) -> Self {
        Self(Crossing::Prepared {
            call,
            check,
            lost,
            buffers: PhantomData,
        })
    }

    /// **Crosses**: makes the prepared C call with this thread's baton put down
    /// ([`overlapping`]), and answers what came back. An answered word comes back as it was.
    #[must_use]
    pub fn cross(self) -> CrossedStep<'a> {
        match self.0 {
            Crossing::Answered(answer) => CrossedStep(Crossed::Answered(answer)),
            Crossing::Prepared {
                call,
                mut check,
                lost,
                ..
            } => {
                let function = call.function();
                let lent = match &mut check {
                    AnswerCheck::Batched { presence, .. }
                    | AnswerCheck::Collected { presence, .. } => Lent {
                        presence: Some(&mut **presence),
                        ..Lent::default()
                    },
                    AnswerCheck::GreedySteps {
                        presence, answers, ..
                    } => Lent {
                        presence: Some(&mut **presence),
                        answers: Some(&mut **answers),
                        ..Lent::default()
                    },
                    AnswerCheck::GreedyCounted { answers, .. } => Lent {
                        answers: Some(&mut **answers),
                        ..Lent::default()
                    },
                    AnswerCheck::SampledSteps {
                        presence,
                        greedy,
                        sampled,
                        ..
                    } => Lent {
                        presence: Some(&mut **presence),
                        answers: Some(&mut **greedy),
                        sampled: Some(&mut **sampled),
                        ..Lent::default()
                    },
                    AnswerCheck::SampledCounted {
                        greedy, sampled, ..
                    } => Lent {
                        answers: Some(&mut **greedy),
                        sampled: Some(&mut **sampled),
                        ..Lent::default()
                    },
                    AnswerCheck::SpeculativeCounted {
                        greedy,
                        sampled,
                        speculative,
                        ..
                    } => Lent {
                        answers: Some(&mut **greedy),
                        sampled: Some(&mut **sampled),
                        speculative: Some(&mut **speculative),
                        ..Lent::default()
                    },
                    AnswerCheck::Drafted { proposals, .. } => Lent {
                        proposals: Some(&mut **proposals),
                        ..Lent::default()
                    },
                    AnswerCheck::ChunkRun { completed, .. } => Lent {
                        completed: Some(&mut **completed),
                        ..Lent::default()
                    },
                    AnswerCheck::SpeechRows { answers, .. } => Lent {
                        speech: Some(&mut **answers),
                        ..Lent::default()
                    },
                    AnswerCheck::Counted(_) | AnswerCheck::AtMost(_) => Lent::default(),
                };
                let answer = released(|| call.run(lent));
                CrossedStep(Crossed::Crossed {
                    function,
                    answer,
                    check,
                    lost,
                })
            }
        }
    }
}

impl CrossedStep<'_> {
    /// The answer of a word its transport answered itself, or the crossed word, still to be
    /// settled by the transport that prepared it.
    ///
    /// # Errors
    ///
    /// The crossed word, unchanged, when it still has to be settled.
    #[allow(
        clippy::result_large_err,
        reason = "the crossed word is moved once, from its crossing to its settle, and never \
                  stored; its loss scope (TF-P02-121) is what passed the bound"
    )]
    pub fn into_answered(self) -> Result<PluginResult<u64>, Self> {
        match self.0 {
            Crossed::Answered(answer) => Ok(answer),
            crossed @ Crossed::Crossed { .. } => Err(Self(crossed)),
        }
    }

    /// The word's function.
    #[must_use]
    pub fn function(&self) -> Option<GroupFunction> {
        match &self.0 {
            Crossed::Answered(_) => None,
            Crossed::Crossed { function, .. } => Some(*function),
        }
    }
}

impl AnswerCheck<'_> {
    /// The executable and ticket a crossed `collect_step` retires, or `None` for any other word.
    pub(crate) fn collected_ticket(&self) -> Option<(ExecutableHandle, u64)> {
        match self {
            Self::Collected {
                executable, ticket, ..
            } => Some((*executable, *ticket)),
            _ => None,
        }
    }

    /// Holds a crossed answer to its word's rule; `Err` is a backend that broke it.
    pub(crate) fn admit(&self, function: GroupFunction, answer: u64) -> PluginResult<u64> {
        match self {
            Self::Batched { steps, presence }
            | Self::Collected {
                steps, presence, ..
            } => crate::plugin::hosting::admit_batched_answer(answer, *steps, presence, function)
                .map(|()| answer),
            Self::Counted(total) => {
                crate::plugin::hosting::admit_counted_answer(answer, *total, function)
                    .map(|()| answer)
            }
            // the ordinary slot answered nothing: the count is the lent one
            Self::ChunkRun { chunks, completed } => {
                crate::plugin::repr::admit_chunk_run_answer(*chunks, **completed, true)
                    .ok_or(PluginRefusal::MalformedBuffer { function })?;
                Ok(**completed)
            }
            Self::AtMost(capacity) => {
                if answer > *capacity {
                    Err(PluginRefusal::MalformedBuffer { function })
                } else {
                    Ok(answer)
                }
            }
            Self::GreedySteps {
                steps,
                picks,
                answers,
                presence,
                vocabulary,
            } => {
                debug_assert_eq!(*steps, picks.len());
                crate::plugin::hosting::admit_step_greedy_answer(
                    answer,
                    picks,
                    presence,
                    answers,
                    *vocabulary,
                    function,
                )
                .map(|()| answer)
            }
            Self::GreedyCounted {
                total,
                answers,
                vocabulary,
            } => crate::plugin::hosting::admit_verify_greedy_answer(
                answer,
                *total,
                answers,
                *vocabulary,
                function,
            )
            .map(|()| answer),
            Self::SampledSteps {
                kinds,
                greedy,
                sampled,
                presence,
                vocabulary,
            } => crate::plugin::hosting::admit_step_sampled_answer(
                answer,
                kinds,
                presence,
                greedy,
                sampled,
                *vocabulary,
                function,
            )
            .map(|()| answer),
            Self::SampledCounted {
                total,
                greedy,
                sampled,
                vocabulary,
            } => crate::plugin::hosting::admit_verify_sampled_answer(
                answer,
                *total,
                greedy,
                sampled,
                *vocabulary,
                function,
            )
            .map(|()| answer),
            Self::SpeculativeCounted {
                total,
                greedy,
                sampled,
                speculative,
                drafts,
                vocabulary,
            } => crate::plugin::hosting::admit_verify_speculative_answer(
                answer,
                *total,
                greedy,
                sampled,
                speculative,
                drafts,
                *vocabulary,
                function,
            )
            .map(|()| answer),
            Self::Drafted { params, proposals } => {
                crate::plugin::repr::admit_draft_sampled_answer(answer, params, proposals, u32::MAX)
                    .map(|()| answer)
            }
            // a row left unanswered, or answered with samples it cannot have written, has left audio the host cannot
            // trust
            Self::SpeechRows {
                info,
                lengths,
                answers,
            } => {
                if answers.len() == lengths.len()
                    && answers
                        .iter()
                        .zip(lengths)
                        .all(|(row, length)| row.admit(info, *length).is_ok())
                {
                    Ok(answers.len() as u64)
                } else {
                    Err(PluginRefusal::MalformedBuffer { function })
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    /// **Host code runs on one body at a time, the work put down between runs on all at once.**
    /// Two bodies each run three host sections and, between them, two 40 ms sections with the
    /// baton put down. A flag set inside every host section is never found set by another; the
    /// put-down sections of the two bodies overlap in time; the answers come back in order.
    ///
    /// **Mutation.** Run the put-down section holding the baton (`without_baton` as a plain call):
    /// the two bodies' sleeps no longer overlap and the wall time doubles — the overlap assertion
    /// fails. Drop the baton for the host sections too: the flag is found set.
    #[test]
    fn host_sections_never_overlap_and_crossings_do() {
        let in_host = AtomicBool::new(false);
        let clashes = AtomicUsize::new(0);
        let host = |label: usize| {
            if in_host.swap(true, Ordering::SeqCst) {
                clashes.fetch_add(1, Ordering::SeqCst);
            }
            assert!(holds_baton(), "a body's host section holds the baton");
            std::thread::sleep(Duration::from_millis(2));
            in_host.store(false, Ordering::SeqCst);
            label
        };
        let started = Instant::now();
        let crossed = |spans: &mut Vec<(Duration, Duration)>| {
            let from = started.elapsed();
            without_baton(|| std::thread::sleep(Duration::from_millis(40)));
            spans.push((from, started.elapsed()));
        };
        let mut spans_a = Vec::new();
        let mut spans_b = Vec::new();
        let answers = {
            let bodies: Vec<Box<dyn FnOnce() -> usize + '_>> = vec![
                Box::new(|| {
                    host(0);
                    crossed(&mut spans_a);
                    host(0);
                    crossed(&mut spans_a);
                    host(10)
                }),
                Box::new(|| {
                    host(1);
                    crossed(&mut spans_b);
                    host(1);
                    crossed(&mut spans_b);
                    host(11)
                }),
            ];
            overlapping(bodies)
        };
        let wall = started.elapsed();
        assert_eq!(answers, vec![10, 11]);
        assert_eq!(
            clashes.load(Ordering::SeqCst),
            0,
            "host sections overlapped"
        );
        let overlap: Duration = spans_a
            .iter()
            .flat_map(|a| spans_b.iter().map(move |b| (a, b)))
            .map(|(a, b)| a.1.min(b.1).saturating_sub(a.0.max(b.0)))
            .sum();
        assert!(
            overlap >= Duration::from_millis(40),
            "the put-down sections overlapped for {overlap:?} only: {spans_a:?} {spans_b:?}"
        );
        assert!(
            wall < Duration::from_millis(150),
            "four 40 ms crossings took {wall:?}, as if they ran one after another"
        );
        assert!(
            !holds_baton(),
            "the calling thread holds no baton afterwards"
        );
    }

    /// **One body is a plain call**: it runs on the calling thread, holding nothing, and its
    /// put-down section is a plain call too.
    #[test]
    fn one_body_runs_here_and_holds_nothing() {
        let here = std::thread::current().id();
        let answers = overlapping(vec![Box::new(|| {
            assert!(!holds_baton());
            without_baton(|| 7) + usize::from(std::thread::current().id() == here)
        }) as Box<dyn FnOnce() -> usize>]);
        assert_eq!(answers, vec![8]);
    }

    /// **A body that panics is resumed on the caller once both bodies ended**, and the baton is not
    /// left held: a later run takes it.
    #[test]
    fn a_panicking_body_is_resumed_and_the_baton_freed() {
        let ran = AtomicBool::new(false);
        let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            overlapping(vec![
                Box::new(|| -> usize { panic!("a body failed") }) as Box<dyn FnOnce() -> usize>,
                Box::new(|| {
                    ran.store(true, Ordering::SeqCst);
                    1
                }),
            ])
        }));
        assert!(outcome.is_err(), "the panic reached the caller");
        assert!(ran.load(Ordering::SeqCst), "the other body ran to its end");
        let again = overlapping(vec![
            Box::new(|| 2_usize) as Box<dyn FnOnce() -> usize>,
            Box::new(|| 3),
        ]);
        assert_eq!(again, vec![2, 3]);
    }

    /// **A body's lent call runs on the thread that called `overlapping`, holding the baton**, and
    /// every call of every body is answered there.
    ///
    /// **Mutation.** Make `on_the_lender` a plain call: the calls run on the bodies' threads and the
    /// thread assertion fails.
    #[test]
    fn a_bodys_lent_call_runs_on_the_lender() {
        let here = std::thread::current().id();
        let body = || {
            (0..25)
                .map(|turn| {
                    on_the_lender(|| {
                        assert!(holds_baton(), "a lent call runs holding the baton");
                        assert_eq!(
                            std::thread::current().id(),
                            here,
                            "a lent call runs on the lender"
                        );
                        turn
                    })
                })
                .sum::<usize>()
        };
        let answers = overlapping(vec![
            Box::new(body) as Box<dyn FnOnce() -> usize>,
            Box::new(body),
            Box::new(body),
        ]);
        assert_eq!(answers, vec![300, 300, 300]);
        assert!(!holds_baton());
    }

    /// **Outside a body a lent call is a plain call**: on a thread that started no overlap, and in a
    /// lone body (which runs on the calling thread).
    #[test]
    fn a_lent_call_outside_a_body_is_plain() {
        let here = std::thread::current().id();
        assert_eq!(on_the_lender(|| std::thread::current().id()), here);
        assert!(!holds_baton());
        let lone = overlapping(vec![Box::new(|| {
            on_the_lender(|| (std::thread::current().id(), holds_baton()))
        })
            as Box<dyn FnOnce() -> (std::thread::ThreadId, bool)>]);
        assert_eq!(lone, vec![(here, false)]);
    }

    /// **A panic in a lent call is resumed in the body that asked**, and the lender serves on: the
    /// same body's next call and the other body's calls are answered.
    #[test]
    fn a_lent_calls_panic_reaches_the_asking_body() {
        let answers = overlapping(vec![
            Box::new(|| {
                let failed = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    on_the_lender(|| -> usize { panic!("a lent call failed") })
                }));
                let message = failed.err().and_then(|payload| {
                    payload
                        .downcast_ref::<&str>()
                        .map(|text| (*text).to_owned())
                });
                assert_eq!(message.as_deref(), Some("a lent call failed"));
                assert!(holds_baton(), "the asking body holds its baton again");
                on_the_lender(|| 5_usize)
            }) as Box<dyn FnOnce() -> usize>,
            Box::new(|| on_the_lender(|| 6)),
        ]);
        assert_eq!(answers, vec![5, 6]);
    }

    /// **The lender serves a call while the other bodies keep their batons' turns**: a lent call's
    /// host section never meets another body's, and a body that waits for a lent call's effect,
    /// putting its baton down between looks, sees it (the asking body's baton is down while its call
    /// is out, so nothing deadlocks). The bodies are ordered by a barrier, never by timing: the
    /// waiting body's first look is taken before the asking body sends the call it waits for, so
    /// it always finds the effect absent first and present at last.
    ///
    /// **Mutation.** Let the asking body keep its baton while it waits: the lender never takes the
    /// baton, the call never runs and the test hangs.
    #[test]
    fn the_lender_serves_while_other_bodies_keep_their_turns() {
        let in_host = AtomicBool::new(false);
        let clashes = AtomicUsize::new(0);
        let lent_ran = AtomicBool::new(false);
        // both bodies meet here with their batons put down: the waiting body after its first look,
        // the asking body before it sends the call whose effect is looked for
        let first_look_taken = std::sync::Barrier::new(2);
        let host = || {
            if in_host.swap(true, Ordering::SeqCst) {
                clashes.fetch_add(1, Ordering::SeqCst);
            }
            std::thread::sleep(Duration::from_millis(1));
            in_host.store(false, Ordering::SeqCst);
        };
        let answers = overlapping(vec![
            Box::new(|| {
                for _ in 0..10 {
                    on_the_lender(host);
                }
                without_baton(|| first_look_taken.wait());
                on_the_lender(|| lent_ran.store(true, Ordering::SeqCst));
                1_usize
            }) as Box<dyn FnOnce() -> usize>,
            Box::new(|| {
                host();
                let absent_first = !lent_ran.load(Ordering::SeqCst);
                without_baton(|| first_look_taken.wait());
                while !lent_ran.load(Ordering::SeqCst) {
                    host();
                    without_baton(|| std::thread::sleep(Duration::from_millis(1)));
                }
                usize::from(absent_first) + 1
            }),
        ]);
        assert_eq!(answers, vec![1, 2]);
        assert_eq!(
            clashes.load(Ordering::SeqCst),
            0,
            "a lent call met another body's host section"
        );
    }
}
