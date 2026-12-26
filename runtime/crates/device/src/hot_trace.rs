// =============================================================================
// File: hot_trace.rs
// Description: A diagnostic, off-by-default instrument for the serialized decode critical path:
//              named monotonic spans, summed per point, printed once at the end of a run.
// Example: let span = hot_trace::Span::start(); … span.stop(hot_trace::Point::FrontExecute);
// =============================================================================

//! **The critical-path instrument, and why it is not a profiler.**
//!
//! `evidence/TF-P02-029/stage3-h1-2026-09-23.md` §3.4 measured that the ABI path spends
//! `+753.7 µs` of host CPU a decode step while the step itself is only `+28.5 µs` longer: a decode
//! step is ten milliseconds of wall clock against under two milliseconds of host CPU, so most host
//! work runs in slack and costs nothing. Total CPU — which is what `perf` and `wait4` measure — is
//! therefore the wrong currency, and H1 is the experiment that proved it: it removed 2.2 µs of user
//! CPU a call group and moved the step by nothing.
//!
//! What costs wall clock is host work **serialized between device operations**. This module
//! measures exactly that and nothing else: a monotonic timestamp either side of each named segment
//! of a decode step, summed into a global table, divided by its own count at the end. It answers
//! "where do the twenty-eight microseconds go", which a share-of-cycles profile cannot, because a
//! share of cycles cannot tell work that blocks the next dispatch from work that runs beside it.
//!
//! **Off unless the host's `--diagnostics hot-trace` asked for it.** The switch is one atomic bool; when it is off every
//! [`Span::start`] is a load of that bool and a `None`, and no clock is read. The evidence measures
//! the difference between a traced and an untraced run rather than asserting it is small.
//!
//! **Global, not thread-local.** An eight-client HTTP server serves from a pool of threads and the
//! batched driver may not be the thread that claims a row, so a thread-local table would report one
//! thread's share of the run. The counters are `AtomicU64` with `Relaxed` ordering: two adds a
//! span, uncontended in the single-dispatch case this measures, and they order nothing — a total
//! that is off by one span at the moment it is printed is a total of one fewer span, which is what
//! the count column says.
//!
//! **Diagnostic.** Nothing here is a gate number, nothing here is read by the runtime, and no
//! decision is taken from a value in this table. It exists to attribute a deficit to a call site.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

/// One named segment of the serialized path.
///
/// The discriminants index the two counter tables, so the order here is the order a report prints
/// in and `Point::ALL` is what holds the names against the variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[repr(usize)]
pub enum Point {
    // ---- the serving step, as the ABI path takes it ----------------------------------------
    /// The whole of `AdapterModelStepExecutor::decode`, from entry to return.
    AbiDecodeTotal,
    /// Building the step payload and admitting it.
    AbiDecodePayload,
    /// The submission identity and the preconditions.
    AbiDecodeIdentity,
    /// The two `ExecutionBufferBinding`s and the `ExecutionBuffersFront`.
    AbiDecodeBindings,
    /// Allocating and zeroing the row the step answers with.
    AbiDecodeRowAlloc,
    /// The little-endian pass over the row.
    AbiDecodeRowWords,
    /// Dropping the seat's kept figures after the step.
    AbiDecodeForget,

    // ---- the six fronts a single-seat decode step makes --------------------------------------
    /// `ExecutionFront::copy_from_host` for the step payload.
    FrontCopyFromHost,
    /// `ExecutionFront::wait_event` on the payload copy.
    FrontWaitInput,
    /// `ExecutionFront::execute`.
    FrontExecute,
    /// `ExecutionFront::wait_event` on the execution.
    FrontWaitExecute,
    /// `ExecutionFront::copy_to_host_f32` for the logits row.
    FrontCopyToHost,
    /// `ExecutionFront::wait_event` on the row copy.
    FrontWaitOutput,

    // ---- inside a front: the adapter call, and what the host does around it -------------------
    /// The `copy_from_host` closure the session hands the adapter, adapter preamble included.
    AdapterCopyFromHost,
    /// The `wait_event` closure the session hands the adapter.
    AdapterWaitEvent,
    /// The `execute` closure the session hands the adapter.
    AdapterExecute,
    /// The `copy_to_host` closure the session hands the adapter.
    AdapterCopyToHost,
    /// The `decode_batched` closure the session hands the adapter.
    AdapterDecodeBatched,
    /// The `step_rows` closure the session hands the adapter (ADR-0038).
    AdapterStepRows,

    // ---- inside the host's own layers, for the execute front and the wait ----------------------
    /// `ExecutionFront::execute` before it enters `call_validate`.
    SessionExecuteAdmit,
    /// The validation closure of `ExecutionFront::execute`.
    SessionExecuteValidate,
    /// `ExecutionFront::wait_event` outside the adapter call: the front's own retirement.
    SessionWaitRetire,
    /// `InProcessAdapter::execute` up to the deduplication.
    HostingExecutePreamble,
    /// The deduplication identity, the live-duplicate lookup and the watermark check.
    HostingExecuteDedupe,
    /// The event reservation of `InProcessAdapter::execute`.
    HostingExecuteReserve,
    /// Confirming the outputs and completing the event record.
    HostingExecuteComplete,
    /// `InProcessAdapter::wait_event_with` before the backend call.
    HostingWaitPreamble,
    /// Retiring the waited event in the registry.
    HostingWaitRetire,
    // ---- inside the backend ------------------------------------------------------------------
    /// `AmdBackend::copy_from_host`, whole.
    AmdCopyFromHost,
    /// `AmdBackend::copy_to_host`, whole — the extra copy of the logits row.
    AmdCopyToHost,
    /// The `memcpy` of `AmdBackend::copy_to_host`, without its admission.
    AmdCopyToHostBytes,
    /// `AmdBackend::wait_event`, whole.
    AmdWaitEvent,
    /// `AmdBackend::execute`, whole.
    AmdExecute,
    /// `AmdBackend::execute` up to the point the engine is called.
    AmdExecutePreamble,
    /// Reading the declared input buffers into a host vector, inside `execute`.
    AmdExecuteReadInputs,
    /// The engine call itself: one decode step into the bound output allocation.
    AmdExecuteStep,
    /// `AmdBackend::execute` after the engine returns.
    AmdExecuteEpilogue,
    /// `AmdBackend::step_rows`, whole (ADR-0038).
    AmdStepRows,
    /// The engine call of a `step_rows` word.
    AmdStepRowsStep,
    /// `AmdBackend::decode_batched`, whole.
    AmdDecodeBatched,
    /// The engine call of a batched step.
    AmdDecodeBatchedStep,

    // ---- the batched step, as serving takes it ------------------------------------------------
    /// The whole of `AdapterModelStepExecutor::decode_batched`.
    AbiBatchedTotal,
    /// Encoding the steps and resolving the seat context.
    AbiBatchedEncode,
    /// The one group-15 `decode_batched` front call.
    FrontDecodeBatched,
    /// The one group-17 `step_rows` front call (ADR-0038).
    FrontStepRows,
    /// Per row: sizing the buffer the row is handed out in.
    AbiBatchedRowBuffer,
    /// Per row: `copy_to_host_f32`.
    AbiBatchedRowCopy,
    /// Per row: the wait on that copy.
    AbiBatchedRowWait,
    /// Per row: the little-endian pass.
    AbiBatchedRowWords,

    // ---- the batched leg's share of the points a decode step and a batch both reach ------------
    /// `adapter.copy_to_host`, inside a batched leg.
    BatchedAdapterCopyToHost,
    /// `adapter.wait_event`, inside a batched leg.
    BatchedAdapterWaitEvent,
    /// `amd.copy_to_host`, inside a batched leg.
    BatchedAmdCopyToHost,
    /// `amd.copy_to_host.bytes`, inside a batched leg.
    BatchedAmdCopyToHostBytes,
    /// `amd.wait_event`, inside a batched leg.
    BatchedAmdWaitEvent,

    /// The engine's own read of one row into a vector it allocates: what the direct path pays
    /// inside its step and the ABI path pays outside it.
    EngineRowRead,
    /// The engine's own read of one row into a destination the caller owns.
    EngineRowReadInto,

    // ---- the direct path, where it is comparable ----------------------------------------------
    /// The whole of `DeviceExecutor::decode`.
    DirectDecodeTotal,
    /// The engine call of a direct single-seat decode step.
    DirectDecodeStep,
    /// The whole of `DeviceExecutor::decode_batched`.
    DirectBatchedTotal,
    /// The engine call of a direct batched step.
    DirectBatchedStep,

    // ---- speculation rounds (TF-P02-021) ---------------------------------------------------
    /// One round that began with a plain batched step: from that dispatch to the next one.
    RoundPlain,
    /// One round that began with a verify pass: from that dispatch to the next one.
    RoundVerify,
    /// The backend call of one plain batched step, from the dispatch to its return (device time plus the host work inside the call).
    BatchBackendCall,
    /// The device time of that pass as the backend reports it (the seats' occupancy times the seats): `round.plain` minus this is the host gap of a round.
    BatchDeviceTime,
    /// The whole of one `ConcurrentServing::advance` turn.
    DriverAdvance,
    /// Building the turn's candidates and granting one.
    DriverSchedule,
    /// Gathering every seat's next step and draft and offering them, dispatch included.
    DriverOffer,
    /// The gather alone: every seat's pending step and draft.
    DriverGather,
    /// The granted seat's whole flow step.
    DriverStep,
    /// Writing the granted seat's fragments to its transport.
    DriverTransport,
    /// One prefill slice a turn took between two decode rounds (TF-P02-026).
    DriverPrefill,
    /// One seat's chunk inside a prefill slice: the flow's bookkeeping and the executor's prefill.
    DriverPrefillChunk,
    /// The serving driver gathering and offering one batched prefill call (ADR-0058).
    DriverPrefillOffer,
    /// `AdapterModelStepExecutor::prefill`, whole: one chunk through `execute`, or a prepared one.
    AbiPrefill,
    /// One `prefill_rows` call of the executor (ABI 30), whole.
    AbiPrefillRows,
    /// `AmdBackend::prefill_rows`, whole (ABI 30).
    AmdPrefillRows,
    /// One group 22 `verify_rows` front call, rows read into host buffers included.
    SpecVerifyPass,
    /// One group 22 `commit_verified` front call.
    SpecCommit,
    /// One group 22 `draft` front call: a drafter pass.
    SpecDraft,
    /// The greedy walk's argmax over the verified rows of one request.
    SpecWalk,
    /// One batched plain step as serving takes it (`decode_batched`).
    SpecPlainStep,
    /// The hybrid verify pass's shadow-state copy submission.
    AmdVerifyShadow,
    /// The engine's verify pass submission, plan building included.
    AmdVerifyPass,
    /// Reading a verify pass's rows into the caller's destinations.
    AmdVerifyRead,
    /// The hybrid commit's replay submission.
    AmdCommitReplay,
    /// The drafter's pass for one draft request, batched seats included.
    AmdDraftPass,
    /// The serving loop reading the listener for new clients between turns.
    ServeAccept,
    /// The serving loop seating waiting clients.
    ServeSeat,
    /// The serving loop writing finished answers.
    ServeAnswers,
    /// Inside a seat's step: the commit (`RequestFlow::decode_once`), selection included.
    DriverStepCommit,
    /// Inside a seat's step: the emission of what the commit made durable (`stream_outbox`).
    DriverStepEmit,
    /// The scheduler's grant for one turn and the seat bookkeeping before its step (`ConcurrentServing::advance_once`).
    DriverGrant,
    /// After a seat's step: the ended test, `close_seat` for a finished seat and the turn's return.
    DriverSeatEnd,
    /// Inside the request flow's `decode_step`: the recorder entries, `prepare_step`, the journal's dispatch and opening the device work.
    FlowPrepare,
    /// Inside `decode_step`: the backend's `propose` and `verify` and the prefix rule.
    FlowBackend,
    /// Inside `decode_step`: `sample_positions`, the ordered output transform pipeline of step 19.
    FlowSample,
    /// Inside `decode_step`: the selected tokens' pieces through the detokenizer and the stop decisions.
    FlowDetok,
    /// Inside `decode_step`: the outbox and `commit_step`, the atomic step commit.
    FlowCommit,
    /// Inside `decode_step`: closing the device work and the recorder's last entries after the commit.
    FlowClose,
    /// Inside `prepare_step`: the canonical hashes, the attempt key, the precondition and the intent record.
    FlowPrepareHash,
    /// Inside `prepare_step`: the journal's `open` (the admission's consumption), the allocation records and `publish_prepared`.
    FlowPrepareJournal,
    /// Inside `prepare_step`: `record_intent` on the store and the prepared context.
    FlowPrepareStore,
    /// Inside `commit_step`: the payload, the resume descriptor, the safe point, the publication and the recovery record.
    FlowCommitBuild,
    /// Inside `commit_step`: the coordinator's `commit`, the atomic commit itself.
    FlowCommitCoordinator,
    /// Inside `commit_step`: releasing the pins on the completion evidence.
    FlowCommitRelease,
    /// Inside `commit_step`: the flow's anchor, version and counters after the commit.
    FlowCommitCounters,
    /// One mixed round's call (TF-P02-128, ADR-0062 C1): the round's prompt chunks with every
    /// decode row riding the same `prefill_rows` call, offer and the seats' claims of their chunks.
    DriverMixedRound,
    /// One prefix publication from a seat, whole (ADR-0052, ADR-0053): the backend's
    /// `publish_prefix`, a full snapshot store's victims and the redundant handles given back.
    PrefixPublish,
    /// One cached prefix's transfer image exported to the tier below the device (ADR-0054).
    PrefixDemote,
    /// One prefix handle given back on the backend.
    PrefixGiveBack,
    /// The serving loop encoding and noting an arriving prompt for a tree of snapshots
    /// (TF-P02-133).
    ServeNotePrompt,
    /// A replica's host code waiting for the process-wide baton (TF-P02-117): the time between
    /// asking for it and holding it, after a step word's crossing or at a body's start.
    BatonWait,
    /// **A thread's on-CPU time inside one `advance` turn** (the kernel's per-thread run time in
    /// `/proc/thread-self/schedstat`), against `driver.advance`'s wall: the rest is waiting.
    AdvanceOnCpu,
    /// **The time the thread sat runnable on a run queue inside one `advance` turn** (the second
    /// `schedstat` field): CPU contention among the process's threads, not work.
    AdvanceRunQueue,
    /// **Turns whose thread ended on another CPU than it began on** (count only; one nanosecond each).
    AdvanceMigrated,
    /// **The host's window over an enqueued plain round** (ADR-0064 §6, asynchronous steps): from
    /// `enqueue_step_rows` returning to the first `collect_step` of its ticket, the host time that
    /// ran beside the device step.
    DriverWindow,
    /// **Time blocked inside `collect_step`** waiting for an enqueued round (ADR-0064).
    AsyncCollectWait,
    /// **A batched step's rows read out of the card's host-visible logits and confirmed** against the
    /// selection (the read loop of `decode_batch_answers`), after the pass finished.
    EngineBatchRowsRead,
    /// **The host scan of the greedy picks of a batched step** on a model that answers rows only
    /// (`GreedyPickRepr::of_row` over each row).
    AmdPickScan,
    /// The rules at a round boundary that give another model or a waiting request room, before anything new is seated.
    DriverRules,
    /// The tier moves of a round boundary, and the swapped answers brought back.
    DriverTiers,
    /// Closing one finished seat: its answer, and its memory given back.
    DriverClose,
}

/// **Which step the thread is inside**, and the reason the inner points have one.
///
/// A prefill chunk reaches `execute`, `copy_to_host` and `wait_event` through the same fronts a
/// decode step does, and a prefill chunk of 256 tokens is five times a decode step. Summing the two
/// into one counter and dividing by the count reports a step that never ran. So the inner spans —
/// everything below the serving executor — record **only** while a leg is open, and a leg is opened
/// by the two step arms and by nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leg {
    /// Not inside a step this instrument attributes: a prefill chunk, a load, a probe.
    None,
    /// One single-seat decode step.
    Decode,
    /// One batched decode step and the rows it hands out.
    Batched,
}

thread_local! {
    static LEG: std::cell::Cell<Leg> = const { std::cell::Cell::new(Leg::None) };
}

/// The leg this thread is inside.
#[must_use]
pub fn current_leg() -> Leg {
    LEG.with(std::cell::Cell::get)
}

/// Opens a leg for as long as the guard lives, restoring whatever was open before.
#[must_use]
pub fn open(leg: Leg) -> LegGuard {
    LegGuard(LEG.with(|held| held.replace(leg)))
}

/// Closes a leg, putting back the one that was open when it was entered.
#[derive(Debug)]
pub struct LegGuard(Leg);

impl Drop for LegGuard {
    fn drop(&mut self) {
        LEG.with(|held| held.set(self.0));
    }
}

impl Point {
    /// Every point, in report order, with the name a report prints.
    pub const ALL: [(Point, &'static str); 122] = [
        (Point::AbiDecodeTotal, "abi.decode.total"),
        (Point::AbiDecodePayload, "abi.decode.payload"),
        (Point::AbiDecodeIdentity, "abi.decode.identity"),
        (Point::AbiDecodeBindings, "abi.decode.bindings"),
        (Point::AbiDecodeRowAlloc, "abi.decode.row_alloc"),
        (Point::AbiDecodeRowWords, "abi.decode.row_words"),
        (Point::AbiDecodeForget, "abi.decode.forget_slot"),
        (Point::FrontCopyFromHost, "front.copy_from_host"),
        (Point::FrontWaitInput, "front.wait_input"),
        (Point::FrontExecute, "front.execute"),
        (Point::FrontWaitExecute, "front.wait_execute"),
        (Point::FrontCopyToHost, "front.copy_to_host"),
        (Point::FrontWaitOutput, "front.wait_output"),
        (Point::AdapterCopyFromHost, "adapter.copy_from_host"),
        (Point::AdapterWaitEvent, "adapter.wait_event"),
        (Point::AdapterExecute, "adapter.execute"),
        (Point::AdapterCopyToHost, "adapter.copy_to_host"),
        (Point::AdapterDecodeBatched, "adapter.decode_batched"),
        (Point::AdapterStepRows, "adapter.step_rows"),
        (Point::SessionExecuteAdmit, "session.execute.admit"),
        (Point::SessionExecuteValidate, "session.execute.validate"),
        (Point::SessionWaitRetire, "session.wait.retire"),
        (Point::HostingExecutePreamble, "hosting.execute.preamble"),
        (Point::HostingExecuteDedupe, "hosting.execute.dedupe"),
        (Point::HostingExecuteReserve, "hosting.execute.reserve"),
        (Point::HostingExecuteComplete, "hosting.execute.complete"),
        (Point::HostingWaitPreamble, "hosting.wait.preamble"),
        (Point::HostingWaitRetire, "hosting.wait.retire"),
        (Point::AmdCopyFromHost, "amd.copy_from_host"),
        (Point::AmdCopyToHost, "amd.copy_to_host"),
        (Point::AmdCopyToHostBytes, "amd.copy_to_host.bytes"),
        (Point::AmdWaitEvent, "amd.wait_event"),
        (Point::AmdExecute, "amd.execute"),
        (Point::AmdExecutePreamble, "amd.execute.preamble"),
        (Point::AmdExecuteReadInputs, "amd.execute.read_inputs"),
        (Point::AmdExecuteStep, "amd.execute.step"),
        (Point::AmdExecuteEpilogue, "amd.execute.epilogue"),
        (Point::AmdStepRows, "amd.step_rows"),
        (Point::AmdStepRowsStep, "amd.step_rows.step"),
        (Point::AmdDecodeBatched, "amd.decode_batched"),
        (Point::AmdDecodeBatchedStep, "amd.decode_batched.step"),
        (Point::AbiBatchedTotal, "abi.batched.total"),
        (Point::AbiBatchedEncode, "abi.batched.encode"),
        (Point::FrontDecodeBatched, "front.decode_batched"),
        (Point::FrontStepRows, "front.step_rows"),
        (Point::AbiBatchedRowBuffer, "abi.batched.row_buffer"),
        (Point::AbiBatchedRowCopy, "abi.batched.row_copy"),
        (Point::AbiBatchedRowWait, "abi.batched.row_wait"),
        (Point::AbiBatchedRowWords, "abi.batched.row_words"),
        (
            Point::BatchedAdapterCopyToHost,
            "batched.adapter.copy_to_host",
        ),
        (Point::BatchedAdapterWaitEvent, "batched.adapter.wait_event"),
        (Point::BatchedAmdCopyToHost, "batched.amd.copy_to_host"),
        (
            Point::BatchedAmdCopyToHostBytes,
            "batched.amd.copy_to_host.bytes",
        ),
        (Point::BatchedAmdWaitEvent, "batched.amd.wait_event"),
        (Point::EngineRowRead, "engine.row_read"),
        (Point::EngineRowReadInto, "engine.row_read_into"),
        (Point::DirectDecodeTotal, "direct.decode.total"),
        (Point::DirectDecodeStep, "direct.decode.step"),
        (Point::DirectBatchedTotal, "direct.batched.total"),
        (Point::DirectBatchedStep, "direct.batched.step"),
        (Point::RoundPlain, "round.plain"),
        (Point::RoundVerify, "round.verify"),
        (Point::BatchBackendCall, "batch.backend_call"),
        (Point::BatchDeviceTime, "batch.device_time"),
        (Point::DriverAdvance, "driver.advance"),
        (Point::DriverSchedule, "driver.schedule"),
        (Point::DriverOffer, "driver.offer"),
        (Point::DriverGather, "driver.gather"),
        (Point::DriverStep, "driver.step"),
        (Point::DriverTransport, "driver.transport"),
        (Point::DriverPrefill, "driver.prefill"),
        (Point::DriverPrefillChunk, "driver.prefill.chunk"),
        (Point::DriverPrefillOffer, "driver.prefill.offer"),
        (Point::AbiPrefill, "abi.prefill"),
        (Point::AbiPrefillRows, "abi.prefill_rows"),
        (Point::AmdPrefillRows, "amd.prefill_rows"),
        (Point::SpecVerifyPass, "spec.verify_pass"),
        (Point::SpecCommit, "spec.commit"),
        (Point::SpecDraft, "spec.draft"),
        (Point::SpecWalk, "spec.walk"),
        (Point::SpecPlainStep, "spec.plain_step"),
        (Point::AmdVerifyShadow, "amd.verify.shadow_copy"),
        (Point::AmdVerifyPass, "amd.verify.pass"),
        (Point::AmdVerifyRead, "amd.verify.read_rows"),
        (Point::AmdCommitReplay, "amd.commit.replay"),
        (Point::AmdDraftPass, "amd.draft.pass"),
        (Point::ServeAccept, "serve.accept"),
        (Point::ServeSeat, "serve.seat"),
        (Point::ServeAnswers, "serve.answers"),
        (Point::DriverStepCommit, "driver.step.commit"),
        (Point::DriverStepEmit, "driver.step.emit"),
        (Point::DriverGrant, "driver.grant"),
        (Point::DriverSeatEnd, "driver.seat_end"),
        (Point::FlowPrepare, "flow.prepare"),
        (Point::FlowBackend, "flow.backend"),
        (Point::FlowSample, "flow.sample"),
        (Point::FlowDetok, "flow.detokenize"),
        (Point::FlowCommit, "flow.commit"),
        (Point::FlowClose, "flow.close"),
        (Point::FlowPrepareHash, "flow.prepare.hashes"),
        (Point::FlowPrepareJournal, "flow.prepare.journal"),
        (Point::FlowPrepareStore, "flow.prepare.store"),
        (Point::FlowCommitBuild, "flow.commit.build"),
        (Point::FlowCommitCoordinator, "flow.commit.coordinator"),
        (Point::FlowCommitRelease, "flow.commit.release"),
        (Point::FlowCommitCounters, "flow.commit.counters"),
        (Point::DriverMixedRound, "driver.prefill.mixed"),
        (Point::PrefixPublish, "prefix.publish"),
        (Point::PrefixDemote, "prefix.demote"),
        (Point::PrefixGiveBack, "prefix.give_back"),
        (Point::ServeNotePrompt, "serve.note_prompt"),
        (Point::BatonWait, "baton.wait"),
        (Point::AdvanceOnCpu, "advance.on_cpu"),
        (Point::AdvanceRunQueue, "advance.run_queue"),
        (Point::AdvanceMigrated, "advance.migrated"),
        (Point::DriverWindow, "driver.window"),
        (Point::AsyncCollectWait, "async.collect_wait"),
        (Point::EngineBatchRowsRead, "engine.batch.rows_read"),
        (Point::AmdPickScan, "amd.pick_scan"),
        (Point::DriverRules, "driver.rules"),
        (Point::DriverTiers, "driver.tiers"),
        (Point::DriverClose, "driver.close"),
    ];

    /// The name this point prints under.
    #[must_use]
    pub fn name(self) -> &'static str {
        // A match rather than an index into `ALL`, so a variant added without a name does not
        // compile rather than printing an empty column.
        match self {
            Point::AbiDecodeTotal => "abi.decode.total",
            Point::AbiDecodePayload => "abi.decode.payload",
            Point::AbiDecodeIdentity => "abi.decode.identity",
            Point::AbiDecodeBindings => "abi.decode.bindings",
            Point::AbiDecodeRowAlloc => "abi.decode.row_alloc",
            Point::AbiDecodeRowWords => "abi.decode.row_words",
            Point::AbiDecodeForget => "abi.decode.forget_slot",
            Point::FrontCopyFromHost => "front.copy_from_host",
            Point::FrontWaitInput => "front.wait_input",
            Point::FrontExecute => "front.execute",
            Point::FrontWaitExecute => "front.wait_execute",
            Point::FrontCopyToHost => "front.copy_to_host",
            Point::FrontWaitOutput => "front.wait_output",
            Point::AdapterCopyFromHost => "adapter.copy_from_host",
            Point::AdapterWaitEvent => "adapter.wait_event",
            Point::AdapterExecute => "adapter.execute",
            Point::AdapterCopyToHost => "adapter.copy_to_host",
            Point::AdapterDecodeBatched => "adapter.decode_batched",
            Point::AdapterStepRows => "adapter.step_rows",
            Point::SessionExecuteAdmit => "session.execute.admit",
            Point::SessionExecuteValidate => "session.execute.validate",
            Point::SessionWaitRetire => "session.wait.retire",
            Point::HostingExecutePreamble => "hosting.execute.preamble",
            Point::HostingExecuteDedupe => "hosting.execute.dedupe",
            Point::HostingExecuteReserve => "hosting.execute.reserve",
            Point::HostingExecuteComplete => "hosting.execute.complete",
            Point::HostingWaitPreamble => "hosting.wait.preamble",
            Point::HostingWaitRetire => "hosting.wait.retire",
            Point::AmdCopyFromHost => "amd.copy_from_host",
            Point::AmdCopyToHost => "amd.copy_to_host",
            Point::AmdCopyToHostBytes => "amd.copy_to_host.bytes",
            Point::AmdWaitEvent => "amd.wait_event",
            Point::AmdExecute => "amd.execute",
            Point::AmdExecutePreamble => "amd.execute.preamble",
            Point::AmdExecuteReadInputs => "amd.execute.read_inputs",
            Point::AmdExecuteStep => "amd.execute.step",
            Point::AmdExecuteEpilogue => "amd.execute.epilogue",
            Point::AmdStepRows => "amd.step_rows",
            Point::AmdStepRowsStep => "amd.step_rows.step",
            Point::AmdDecodeBatched => "amd.decode_batched",
            Point::AmdDecodeBatchedStep => "amd.decode_batched.step",
            Point::AbiBatchedTotal => "abi.batched.total",
            Point::AbiBatchedEncode => "abi.batched.encode",
            Point::FrontDecodeBatched => "front.decode_batched",
            Point::FrontStepRows => "front.step_rows",
            Point::AbiBatchedRowBuffer => "abi.batched.row_buffer",
            Point::AbiBatchedRowCopy => "abi.batched.row_copy",
            Point::AbiBatchedRowWait => "abi.batched.row_wait",
            Point::AbiBatchedRowWords => "abi.batched.row_words",
            Point::BatchedAdapterCopyToHost => "batched.adapter.copy_to_host",
            Point::BatchedAdapterWaitEvent => "batched.adapter.wait_event",
            Point::BatchedAmdCopyToHost => "batched.amd.copy_to_host",
            Point::BatchedAmdCopyToHostBytes => "batched.amd.copy_to_host.bytes",
            Point::BatchedAmdWaitEvent => "batched.amd.wait_event",
            Point::EngineRowRead => "engine.row_read",
            Point::EngineRowReadInto => "engine.row_read_into",
            Point::DirectDecodeTotal => "direct.decode.total",
            Point::DirectDecodeStep => "direct.decode.step",
            Point::DirectBatchedTotal => "direct.batched.total",
            Point::DirectBatchedStep => "direct.batched.step",
            Point::RoundPlain => "round.plain",
            Point::RoundVerify => "round.verify",
            Point::BatchBackendCall => "batch.backend_call",
            Point::BatchDeviceTime => "batch.device_time",
            Point::DriverAdvance => "driver.advance",
            Point::AdvanceOnCpu => "advance.on_cpu",
            Point::AdvanceRunQueue => "advance.run_queue",
            Point::AdvanceMigrated => "advance.migrated",
            Point::DriverSchedule => "driver.schedule",
            Point::DriverOffer => "driver.offer",
            Point::DriverGather => "driver.gather",
            Point::DriverStep => "driver.step",
            Point::DriverTransport => "driver.transport",
            Point::DriverPrefill => "driver.prefill",
            Point::DriverPrefillChunk => "driver.prefill.chunk",
            Point::DriverPrefillOffer => "driver.prefill.offer",
            Point::AbiPrefill => "abi.prefill",
            Point::AbiPrefillRows => "abi.prefill_rows",
            Point::AmdPrefillRows => "amd.prefill_rows",
            Point::SpecVerifyPass => "spec.verify_pass",
            Point::SpecCommit => "spec.commit",
            Point::SpecDraft => "spec.draft",
            Point::SpecWalk => "spec.walk",
            Point::SpecPlainStep => "spec.plain_step",
            Point::AmdVerifyShadow => "amd.verify.shadow_copy",
            Point::AmdVerifyPass => "amd.verify.pass",
            Point::AmdVerifyRead => "amd.verify.read_rows",
            Point::AmdCommitReplay => "amd.commit.replay",
            Point::AmdDraftPass => "amd.draft.pass",
            Point::ServeAccept => "serve.accept",
            Point::ServeSeat => "serve.seat",
            Point::ServeAnswers => "serve.answers",
            Point::DriverStepCommit => "driver.step.commit",
            Point::DriverStepEmit => "driver.step.emit",
            Point::DriverGrant => "driver.grant",
            Point::DriverSeatEnd => "driver.seat_end",
            Point::FlowPrepare => "flow.prepare",
            Point::FlowBackend => "flow.backend",
            Point::FlowSample => "flow.sample",
            Point::FlowDetok => "flow.detokenize",
            Point::FlowCommit => "flow.commit",
            Point::FlowClose => "flow.close",
            Point::FlowPrepareHash => "flow.prepare.hashes",
            Point::FlowPrepareJournal => "flow.prepare.journal",
            Point::FlowPrepareStore => "flow.prepare.store",
            Point::FlowCommitBuild => "flow.commit.build",
            Point::FlowCommitCoordinator => "flow.commit.coordinator",
            Point::FlowCommitRelease => "flow.commit.release",
            Point::FlowCommitCounters => "flow.commit.counters",
            Point::DriverMixedRound => "driver.prefill.mixed",
            Point::PrefixPublish => "prefix.publish",
            Point::PrefixDemote => "prefix.demote",
            Point::PrefixGiveBack => "prefix.give_back",
            Point::ServeNotePrompt => "serve.note_prompt",
            Point::BatonWait => "baton.wait",
            Point::DriverWindow => "driver.window",
            Point::AsyncCollectWait => "async.collect_wait",
            Point::EngineBatchRowsRead => "engine.batch.rows_read",
            Point::AmdPickScan => "amd.pick_scan",
            Point::DriverRules => "driver.rules",
            Point::DriverTiers => "driver.tiers",
            Point::DriverClose => "driver.close",
        }
    }
}

/// How many counters the table holds. One more than the largest discriminant.
const POINTS: usize = 122;

static NANOS: [AtomicU64; POINTS] = [const { AtomicU64::new(0) }; POINTS];
static COUNTS: [AtomicU64; POINTS] = [const { AtomicU64::new(0) }; POINTS];

/// Whether the trace was asked for ([`ask`], the host's `--diagnostics hot-trace`).
///
/// Asking starts the reporter thread. A process that serves HTTP is stopped by a signal rather than
/// by returning from `main`, so a report printed only at the end would never be printed at all; the
/// reporter prints the whole cumulative table every [`REPORT_SECONDS`] and a reader differences two
/// snapshots to get the steady state without the warm-up in it.
#[must_use]
pub fn enabled() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Seconds between two printed snapshots of the table.
const REPORT_SECONDS: u64 = 5;

/// Set by [`ask`]: the trace asked for by the host's `--diagnostics hot-trace`.
static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Turns the trace on** (`tenta --diagnostics hot-trace`), before any device opens, and starts
/// the reporter once.
pub fn ask() {
    if !ON.swap(true, Ordering::Relaxed) {
        install_reporter();
    }
}

/// **The per-round line** (diagnostic, print-only, off unless the host's `--diagnostics round-trace`
/// asked for it, [`ask_rounds`]): one line on standard error for every
/// backend call the serving loop makes, in order, so a run can be read round by round (a prefill slice, a plain decode
/// step, a verify pass) with the time since the first line, the seats and rows the call carried and its wall. It changes
/// no bit and no schedule; it reads a clock only when asked for.
#[must_use]
pub fn round_trace() -> bool {
    ROUNDS.load(Ordering::Relaxed)
}

/// Set by [`ask_rounds`].
static ROUNDS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// **Turns the per-round line on** (`tenta --diagnostics round-trace`), before any device opens.
pub fn ask_rounds() {
    ROUNDS.store(true, Ordering::Relaxed);
}

/// Prints one per-round line; call only where [`round_trace`] is true.
pub fn round_line(kind: &str, seats: usize, rows: usize, wall: std::time::Duration) {
    static ORIGIN: OnceLock<Instant> = OnceLock::new();
    let origin = *ORIGIN.get_or_init(Instant::now);
    eprintln!(
        "tenta round_trace t_ms={:.1} kind={kind} seats={seats} rows={rows} wall_ms={:.2}",
        origin.elapsed().as_secs_f64() * 1e3,
        wall.as_secs_f64() * 1e3
    );
}

/// Starts the thread that prints the table to standard error at a fixed interval.
fn install_reporter() {
    let seconds = REPORT_SECONDS;
    // A detached thread: it owns nothing and holds nothing, so a process that exits while it
    // sleeps loses at most the snapshot it had not printed yet.
    let _ = std::thread::Builder::new()
        .name("hot-trace".to_owned())
        .spawn(move || {
            let mut snapshot = 0_u64;
            loop {
                std::thread::sleep(std::time::Duration::from_secs(seconds));
                snapshot = snapshot.saturating_add(1);
                for line in report_lines() {
                    eprintln!("{line} snapshot={snapshot}");
                }
            }
        });
}

/// The nanoseconds `point` holds now.
pub(crate) fn nanos_of(point: Point) -> u64 {
    NANOS
        .get(point as usize)
        .map_or(0, |nanos| nanos.load(Ordering::Relaxed))
}

/// Adds one observation of `nanoseconds` to `point`.
pub fn add(point: Point, nanoseconds: u64) {
    let index = point as usize;
    if let (Some(nanos), Some(count)) = (NANOS.get(index), COUNTS.get(index)) {
        nanos.fetch_add(nanoseconds, Ordering::Relaxed);
        count.fetch_add(1, Ordering::Relaxed);
    }
}

/// **What the kernel counted for the calling thread** (`/proc/thread-self/schedstat`: nanoseconds on
/// a CPU, nanoseconds runnable and waiting, time slices) and the CPU it ran on last
/// (`/proc/thread-self/stat`, field 39). Read only while the trace is on; `None` where the files
/// are absent (another OS, or a kernel without scheduler statistics).
#[derive(Clone, Copy, Debug)]
pub struct ThreadSample {
    on_cpu: u64,
    run_queue: u64,
    cpu: u32,
}

impl ThreadSample {
    /// The calling thread's counters now, or `None` when the trace is off or they cannot be read.
    #[must_use]
    pub fn take() -> Option<Self> {
        if !enabled() {
            return None;
        }
        let schedstat = std::fs::read_to_string("/proc/thread-self/schedstat").ok()?;
        let mut fields = schedstat.split_whitespace().map(|f| f.parse::<u64>().ok());
        let (on_cpu, run_queue) = (fields.next()??, fields.next()??);
        let stat = std::fs::read_to_string("/proc/thread-self/stat").ok()?;
        // the command name may hold spaces: the fields count from the closing parenthesis
        let after = &stat[stat.rfind(')')? + 1..];
        // `after` begins at field 3, so field 39 is the 37th word
        let cpu = after.split_whitespace().nth(36)?.parse().ok()?;
        Some(Self {
            on_cpu,
            run_queue,
            cpu,
        })
    }

    /// Adds what the thread did since `self` to the three `advance` points.
    pub fn stop(self) {
        if let Some(now) = Self::take() {
            add(Point::AdvanceOnCpu, now.on_cpu.saturating_sub(self.on_cpu));
            add(
                Point::AdvanceRunQueue,
                now.run_queue.saturating_sub(self.run_queue),
            );
            if now.cpu != self.cpu {
                add(Point::AdvanceMigrated, 1);
            }
        }
    }
}

/// One open span. `None` inside when the trace is off, so an untraced run reads no clock.
#[derive(Debug)]
pub struct Span(Option<Instant>);

impl Span {
    /// Opens a span, or nothing when the trace is off.
    #[must_use]
    pub fn start() -> Self {
        Span(enabled().then(Instant::now))
    }

    /// Opens a span that records only while a leg is open. See [`Leg`].
    #[must_use]
    pub fn inner() -> Self {
        Span((enabled() && current_leg() != Leg::None).then(Instant::now))
    }

    /// Closes the span into whichever of the two points the open leg names.
    pub fn stop_leg(self, decode: Point, batched: Point) {
        let point = match current_leg() {
            Leg::Batched => batched,
            Leg::Decode | Leg::None => decode,
        };
        self.stop(point);
    }

    /// Closes the span into `point`.
    pub fn stop(self, point: Point) {
        if let Some(at) = self.0 {
            add(
                point,
                at.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64,
            );
        }
    }

    /// Closes the span into `point` and answers what it measured, for a caller that splits one
    /// segment into two.
    #[must_use]
    pub fn lap(&mut self, point: Point) -> u64 {
        match self.0 {
            Some(at) => {
                let now = Instant::now();
                let nanos = now
                    .saturating_duration_since(at)
                    .as_nanos()
                    .min(u128::from(u64::MAX)) as u64;
                self.0 = Some(now);
                add(point, nanos);
                nanos
            }
            None => 0,
        }
    }
}

/// Every point that was observed, as `(name, count, total nanoseconds)`, in report order.
#[must_use]
pub fn observed() -> Vec<(&'static str, u64, u64)> {
    let mut rows = Vec::new();
    for (point, name) in Point::ALL {
        let index = point as usize;
        let count = COUNTS.get(index).map_or(0, |c| c.load(Ordering::Relaxed));
        if count == 0 {
            continue;
        }
        let nanos = NANOS.get(index).map_or(0, |n| n.load(Ordering::Relaxed));
        rows.push((name, count, nanos));
    }
    rows
}

/// The lines a run prints when the trace is on: one per observed point, machine-readable.
///
/// `HOTTRACE <name> count=<n> total_us=<µs> mean_ns=<ns>` — a reducer reads the count and the
/// total, and the mean is printed so a reader does not have to divide.
#[must_use]
pub fn report_lines() -> Vec<String> {
    observed()
        .into_iter()
        .map(|(name, count, nanos)| {
            let mean = nanos / count.max(1);
            format!(
                "HOTTRACE {name} count={count} total_us={}.{:03} mean_ns={mean}",
                nanos / 1_000,
                nanos % 1_000
            )
        })
        .collect()
}

/// Forgets every observation. For a caller that measures a phase rather than a run.
pub fn reset() {
    for index in 0..POINTS {
        if let (Some(nanos), Some(count)) = (NANOS.get(index), COUNTS.get(index)) {
            nanos.store(0, Ordering::Relaxed);
            count.store(0, Ordering::Relaxed);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every variant has a name, and no two share one.** The table is indexed by discriminant, so
    /// a duplicate name or a missing row is a column that reports another point's microseconds.
    #[test]
    fn every_point_has_its_own_name_and_its_own_counter() {
        let mut seen: Vec<&'static str> = Vec::new();
        let mut indices: Vec<usize> = Vec::new();
        for (point, name) in Point::ALL {
            assert_eq!(point.name(), name, "{name} is spelled twice, differently");
            assert!(!seen.contains(&name), "{name} names two points");
            let index = point as usize;
            assert!(index < POINTS, "{name} indexes past the counter table");
            assert!(!indices.contains(&index), "{name} shares a counter");
            seen.push(name);
            indices.push(index);
        }
        assert_eq!(seen.len(), Point::ALL.len());
    }

    /// **An untraced span reads no clock and records nothing.** The instrument is on the path it
    /// measures, so "off" has to mean off and not "records into a table nobody prints".
    ///
    /// Its own point, because the counters are global and the suite is parallel: a test that read
    /// the whole table would be reading another test's additions.
    #[test]
    fn a_span_records_nothing_when_the_trace_is_off() {
        // The suite never asks for the trace, which is the condition under test.
        if enabled() {
            return;
        }
        let before = count_of("direct.batched.total");
        Span::start().stop(Point::DirectBatchedTotal);
        let _ = open(Leg::Decode);
        Span::inner().stop(Point::DirectBatchedTotal);
        assert_eq!(count_of("direct.batched.total"), before);
    }

    /// **An inner span records only inside a leg**, which is what keeps a prefill chunk out of a
    /// decode step's attribution.
    #[test]
    fn a_leg_is_what_an_inner_span_waits_for() {
        assert_eq!(current_leg(), Leg::None);
        {
            let _outer = open(Leg::Batched);
            assert_eq!(current_leg(), Leg::Batched);
            {
                let _inner = open(Leg::Decode);
                assert_eq!(current_leg(), Leg::Decode);
            }
            assert_eq!(current_leg(), Leg::Batched);
        }
        assert_eq!(current_leg(), Leg::None);
    }

    /// **`add` is what a span does, and the report divides by the count it kept.**
    #[test]
    fn an_added_observation_reports_its_own_mean() {
        add(Point::DirectBatchedStep, 3_000);
        add(Point::DirectBatchedStep, 5_000);
        let row = observed()
            .into_iter()
            .find(|(name, _, _)| *name == "direct.batched.step");
        assert_eq!(row, Some(("direct.batched.step", 2, 8_000)));
        assert!(
            report_lines().iter().any(|line| {
                line.contains("direct.batched.step count=2") && line.contains("mean_ns=4000")
            }),
            "{:?}",
            report_lines()
        );
    }

    fn count_of(name: &str) -> u64 {
        observed()
            .into_iter()
            .find(|(held, _, _)| *held == name)
            .map_or(0, |(_, count, _)| count)
    }
}
