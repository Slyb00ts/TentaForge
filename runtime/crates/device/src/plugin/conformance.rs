// =============================================================================
// File: conformance.rs
// Description: One suite, run against an adapter. It does not know which hosting mode it is in, and
//              that is what makes running it twice mean something.
// Example: let report = conformance::run(&port, &device, &ConformanceWorld::fixed(), &source)?;
// =============================================================================

//! What a conformance suite is for, in this card: proving that the boundary is a boundary. A
//! backend author runs it and finds out whether their plugin keeps the rules chapter 34 states —
//! and the core runs it in both hosting modes and finds out whether the two modes are one contract.
//!
//! Two design decisions carry that.
//!
//! **The suite borrows the actual session transport through `ModelPort`.** Both hosting modes
//! implement `WorkerTransport`, and neither the
//! in-process adapter nor the bridge client can be distinguished through it, so the suite still
//! cannot ask how far the call travels; it
//! cannot take a different path in the two modes. `conformance_suite_identical_in_both_modes`
//! compares two reports produced by this one function.
//!
//! **Every outcome is a code, not a message.** A refusal's payload is a value of the process that
//! raised it and does not cross a socket; [`crate::plugin::error::RefusalCode`] does. So a check
//! that expects a refusal compares codes, and the comparison means the same thing on both sides.

use crate::plugin::CurrentSourceOperation;
use crate::plugin::api::{
    BackendCreateInfo, BindInfoRepr, BlockRangeRepr, ExecuteInfoRepr, MaintenanceCommitInfoRepr,
    OpenedDeviceIdentityReport, StateTransitionRepr,
};
use crate::plugin::binding::{BackendWork, ExactRelocation, ExecuteRequest};
use crate::plugin::error::{PluginRefusal, PluginResult, RefusalCode};
use crate::plugin::groups::CapabilityPredicate;
use crate::plugin::hosting::{
    BackendAdapter, DedupeAdmission, ExecutionBuffers, HostingMode, TrustedModelTransport,
    WorkerTransport,
};
use crate::plugin::repr::{
    ArtifactRepr, BackendSubmitIdentity, ContentHashRepr, ExecutionBufferRepr, ModelHandle,
    OperationAttemptKeyRepr, PlacementReportRepr, ProfileRefRepr, SeatCapacityRepr,
    SeatContextRepr, SecurityEnvelope, SliceRepr, StateRepresentationRequirementRepr,
    WorkspaceHandle,
};
use crate::plugin::session::ModelPort;
use crate::plugin::source_parent_gate::SourceThreadObservation;
use crate::plugin::version::PLUGIN_ABI_VERSION;
use std::fmt;

/// One thing the suite checks.
///
/// The list is closed and ordered, and the order is the order of the report: two reports are
/// compared position by position, so a check that ran in one mode and not the other is visible as a
/// different report rather than as a shorter one.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ConformanceCheck {
    CreateAndOpen,
    CapabilitiesMatchDeclaration,
    HealthIsAnswered,
    SubmitAnswersWithEvent,
    SecurityEnvelopePreserved,
    BindRefusesExactRequirement,
    ExecuteRequiresPreconditions,
    PreconditionsAreNotCached,
    /// Bytes go in and bytes come back, through the ABI and nothing else.
    ///
    /// Read [`ConformanceCheck::not_checked`] before trusting this one: it establishes that memory
    /// is memory and that the declared output window — and only that window — was written. It does
    /// **not** establish that the executable computed anything.
    ExecutionCarriesBytesBothWays,
    RelocationPreservesExecutable,
    MaintenanceIsNotExecute,
    AsyncStateIsProtected,
    DurabilityIsProved,
    AttemptStatusTagIsKnown,
    DedupeOnlyForDedupeKind,
    RecoveryPositionIsAttested,
    IncarnationsComeFromTheStore,
    RequiredOperationDoesNotAnswerUnsupported,
    /// The backend says what it was told to do to its own answers, and the empty answer is one it
    /// states rather than one this side assumes.
    WrongAnswerDeclarationIsAnswered,
    /// The opened device identity group answers as the declaration says (ADR-0031): undeclared,
    /// the host refuses it as an undeclared capability; declared, the answer is an admitted report
    /// or the unfenced no-identity refusal. Never `UNSUPPORTED` from the plugin, never a fence.
    OpenedDeviceIdentityFollowsDeclaration,
    /// The model execution state group answers as the declaration says (ADR-0034 Stage 2): with
    /// both predicates declared the group's observation function is reachable and answers without
    /// fencing; with either undeclared the host refuses it as an undeclared capability. The shape
    /// is ADR-0031's, and the precedent is deliberate — a new group whose presence only its own
    /// tests assert is a group the suite does not check.
    ModelExecutionStateFollowsDeclaration,
    /// The serving-support group answers as the declaration says (ADR-0037): with its three
    /// predicates declared the observation function is reachable and answers without fencing; with
    /// any undeclared the host refuses it as an undeclared capability. Check 21's shape.
    ServingSupportFollowsDeclaration,
    /// The step-rows group answers as the declaration says (ADR-0038): with its three predicates
    /// declared the word is reachable and refuses a seat that names no workspace without fencing;
    /// with any undeclared the host refuses it as an undeclared capability. Check 21's shape, and
    /// one rule of its own — destinations that are not one row per step, all of one width, are
    /// refused before any step runs, so a caller can never be handed a row written into another
    /// row's words.
    ModelStepRowsFollowsDeclaration,
    /// The placement-capabilities group answers as the declaration says (ADR-0039), and its report
    /// agrees with the backend's own ledger: undeclared, the host refuses it as an undeclared
    /// capability; declared, the device's report is admitted without a fence, and while this
    /// adapter holds an allocation the report says at least that many bytes are in use — a report
    /// that describes a device the backend has not allocated on is refused here. The two sizing
    /// words answer or refuse `INVALID` without a fence, and an encoding tag the ABI does not
    /// define is never answered.
    PlacementCapabilitiesFollowDeclaration,
    /// The weight-streaming group answers as the declaration says (ADR-0040): undeclared, the host
    /// refuses the window word as an undeclared capability; declared, the window a backend reports
    /// for two slots is admitted without a fence — a slot of no bytes, a window smaller than its
    /// slots or an answer for another slot count fences — or refused `INVALID` for a shape it does
    /// not run. Whatever the declaration, a window of no slots is never answered, and tiers set on
    /// a load nobody began are refused before a backend is reached, without a fence.
    WeightStreamingFollowsDeclaration,
    /// The model-encode group answers as the declaration says (ADR-0043): with its three predicates
    /// declared the word is reachable and refuses a seat that names no workspace without fencing;
    /// with any undeclared the host refuses it as an undeclared capability. Check 23's shape, and
    /// its rule: destinations that are not one per input are never answered `Ok`.
    ModelEncodeFollowsDeclaration,
    /// The tensor-graph group answers as the declaration says (ADR-0045): undeclared, the host
    /// refuses a graph load as an undeclared capability and no run is answered; declared, the
    /// suite loads the conformance graph, runs it — the identity, two chained state round trips
    /// and a value-dependent extent inside its bound — and every malformed run the ADR lists is
    /// never answered `Ok`. No answer fences, and the graph's handles refuse `encode`.
    TensorGraphFollowsDeclaration,
    /// The speculative-verification group answers as the declaration says (ABI 20): with its
    /// three predicates declared `verify_rows` and `commit_verified` are reachable and refuse a
    /// seat that names no workspace without fencing; with any undeclared the host refuses them as
    /// an undeclared capability. Check 23's shape, and its rule — destinations that are not one
    /// row per token are never answered `Ok` — and `draft` is answered only under
    /// `speculative-draft`.
    SpeculativeVerifyFollowsDeclaration,
    /// The device-span group answers as the declaration says (ABI 21): with its three predicates
    /// declared `span_model` and `get_stage_ledger` are reachable and refuse a load and a seat
    /// nobody holds without fencing; with any undeclared the host refuses them as an undeclared
    /// capability. Check 22's shape for both words.
    DeviceSpanFollowsDeclaration,
    /// The compute-precision group answers as the declaration says (ABI 22): with its three
    /// predicates declared the device's capability rows are answered and admitted, and
    /// `set_precision_plan` and `get_precision_plan` refuse a load and a seat nobody holds without
    /// fencing; with any undeclared the host refuses all three as an undeclared capability. Since ABI 57
    /// `plan_working_set_bytes` is asked from the shape alone and beside the conformance manifest, neither answered as an
    /// undeclared word, and beside that manifest under a forged address it must be refused. Since ABI 58 it is also asked
    /// beside a manifest and the resident metadata its section names, not answered as an undeclared word, and beside that
    /// manifest with the metadata under a forged address or with metadata its section does not name, both refused.
    ComputePrecisionFollowsDeclaration,
    /// The tensor-span group answers as the declaration says (ABI 23): with its four predicates
    /// declared `span_tensor` and `get_tensor_links` are reachable and refuse a load and a seat
    /// nobody holds without fencing; with any undeclared the host refuses them as an undeclared
    /// capability. Check 22's shape for both words.
    TensorSpanFollowsDeclaration,
    /// The tensor-composition group answers as the declaration says (ABI 24): with its five
    /// predicates declared `get_tensor_composition` is reachable and refuses a seat nobody holds
    /// without fencing; with any undeclared the host refuses it as an undeclared capability.
    /// Check 22's shape.
    TensorCompositionFollowsDeclaration,
    /// The tensor-exchange group answers as the declaration says (ABI 25): with its six predicates
    /// declared `join_tensor_group` is reachable and refuses a load nobody holds without fencing;
    /// with any undeclared the host refuses it as an undeclared capability. Check 22's shape.
    TensorExchangeFollowsDeclaration,
    /// The cache-sharing group answers as the declaration says (ABI 26, ADR-0052): with its three
    /// predicates declared `publish_prefix`, `attach_prefix`, `drop_prefix` and
    /// `get_prefix_holding` are reachable and
    /// refuse a share naming no workspace without fencing; with any undeclared the host refuses
    /// them as an undeclared capability. Check 22's shape for every word.
    CacheSharingFollowsDeclaration,
    /// The recurrent-snapshots group answers as the declaration says (ABI 27, ADR-0053): with its
    /// four predicates declared `set_snapshot_budget` and `get_snapshot_store` are reachable and
    /// refuse a seat context naming no workspace without fencing; with any undeclared the host
    /// refuses them as an undeclared capability. Check 22's shape for both words.
    RecurrentSnapshotsFollowsDeclaration,
    /// The prefix-transfer group answers as the declaration says (ABI 28, ADR-0054): with its four
    /// predicates declared `export_prefix` and `import_prefix` are reachable and refuse a share
    /// naming no workspace without fencing; with any undeclared the host refuses them as an
    /// undeclared capability. Check 22's shape for both words.
    PrefixTransferFollowsDeclaration,
    /// The batched-prefill group answers as the declaration says (ABI 30, ADR-0058): with its three
    /// predicates declared `prefill_rows` is reachable and refuses a seat context naming no
    /// workspace without fencing; undeclared, the host refuses it as an undeclared capability.
    /// Check 22's shape.
    BatchedPrefillFollowsDeclaration,
    /// The speech-window group answers as the declaration says (ABI 31, ADR-0060): with its three
    /// predicates declared `encode_features`, `get_cross_region` and `drop_cross` are reachable and
    /// refuse a seat context naming no workspace without fencing; with any undeclared the host
    /// refuses them as an undeclared capability. Check 22's shape for all three words.
    SpeechWindowFollowsDeclaration,
    /// The greedy-rows group answers as the declaration says (ABI 32, ADR-0063): with its three
    /// predicates declared `step_greedy` and `prefill_greedy` are reachable and refuse a seat
    /// context naming no workspace without fencing; with any undeclared the host refuses them as an
    /// undeclared capability. Check 22's shape for both words.
    GreedyRowsFollowsDeclaration,
    /// The greedy verify word answers as the declaration says (ABI 33): with its five predicates
    /// declared `verify_greedy` is reachable and refuses a seat context naming no workspace without
    /// fencing; with any undeclared the host refuses it as an undeclared capability. Beside check
    /// 22's shape, the **hostile case**: the host's one admission of the call refuses a flag on a
    /// run of 33 tokens, a short pick buffer, a flag past one, row destinations for a flagged run
    /// and a pick count that is not the sum of the flagged runs' lengths, and admits the well-formed
    /// mix; and its answer admission refuses a pick index at or past the row width and a count that
    /// is not the call's.
    GreedyVerifyFollowsDeclaration,
    /// The speech-synthesis group answers as the declaration says (ABI 35, ADR-0013 amendment of
    /// 2026-11-01): with its two predicates declared `get_voice` and `synthesize` are reachable and
    /// refuse a model handle nobody holds without fencing; with any undeclared the host refuses
    /// them as an undeclared capability. Check 22's shape for both words.
    SpeechSynthesisFollowsDeclaration,
    /// The asynchronous-step group answers as the declaration says (ABI 36, ADR-0064): with its
    /// three predicates declared the four words are reachable and refuse a seat, an executable and
    /// a ticket nobody holds without fencing; with any undeclared the host refuses them as an
    /// undeclared capability. Check 22's shape for each word.
    AsyncStepFollowsDeclaration,
    /// The tower-attachment group answers as the declaration says (ABI 38, ADR-0065): with its four
    /// predicates declared `attach_tower` is reachable and refuses a text context naming no model,
    /// one naming the same model twice, a slot other than zero and a struct of another size, never
    /// fencing; with any undeclared the host refuses it as an undeclared capability. Check 22's
    /// shape for each call.
    TowerAttachmentFollowsDeclaration,
    /// The shared-graph-weights group answers as the declaration says (ABI 39, ADR-0013 amendment
    /// of 2026-11-01): with `tensor-graph` and `shared-graph-weights` declared
    /// `share_graph_weights` is reachable and refuses a load nobody began and a model nobody
    /// sealed, never fencing; with either undeclared the host refuses it as an undeclared
    /// capability. Check 22's shape for the word.
    SharedGraphWeightsFollowsDeclaration,
    /// The seat-lifecycle group answers as the declaration says (ABI 41, ADR-0013 amendment of
    /// 2026-11-03): with `model-artifact-load`, `model-execution-state` and `seat-lifecycle`
    /// declared `acquire_seat`, `retire_seat` and `get_seat_supply` are reachable and refuse a
    /// workspace nobody holds, a slot other than zero where none is named yet and a struct of
    /// another size, never fencing; with any undeclared the host refuses them as an undeclared
    /// capability. Check 22's shape for each call.
    SeatLifecycleFollowsDeclaration,
    /// The refusal-reason word answers as the declaration says (ABI 42, ADR-0013 amendment of
    /// 2026-11-04): with `refusal-reason` declared `get_refusal_reason` answers an admissible
    /// record for the opened device, never fencing; undeclared the host refuses it as an
    /// undeclared capability. Check 22's shape for the one call.
    RefusalReasonFollowsDeclaration,
    /// The speech-batch word answers as the declaration says (ABI 43, ADR-0013 amendment of
    /// 2026-11-04): with `speech-synthesis` and `speech-batch` declared `synthesize_rows` refuses
    /// a model handle nobody holds, a call of no rows and a call of one row too many, never
    /// fencing; with either undeclared the host refuses it as an undeclared capability. Check
    /// 22's shape for each call.
    SpeechBatchFollowsDeclaration,
    /// The chained greedy words answer as the declaration says (ABI 44, ADR-0013 amendment of
    /// 2026-11-06): with `async-step`, `greedy-rows` and `chained-greedy` declared
    /// `enqueue_step_greedy` and `collect_step_greedy` refuse a seat and an executable nobody holds
    /// and a ticket nobody enqueued, never fencing; with any undeclared the host refuses them as
    /// undeclared capabilities. Check 22's shape for each word.
    ChainedGreedyFollowsDeclaration,
    /// The sampled-rows words answer as the declaration says (ABI 45, ADR-0013 amendment of
    /// 2026-11-10): with `greedy-rows`, `greedy-verify` and `sampled-rows` declared `step_sampled`
    /// and `verify_sampled` are reachable and refuse a seat context naming no workspace without
    /// fencing; with any undeclared the host refuses them as undeclared capabilities. Beside check
    /// 22's shape, the **hostile case**: the host's one admission of each call refuses a kind past
    /// two, parameters that are not zero beside a row or a greedy pick, inadmissible parameters
    /// beside a sampled pick, record and row counts that are not the kinds', and admits the
    /// well-formed mix; and its answer admission refuses a sampled record past the row width and a
    /// count that is not the call's.
    SampledRowsFollowsDeclaration,
    /// The speculative words answer as the declaration says (ABI 46, ADR-0013 amendment of
    /// 2026-11-10 on speculative sampling): with `sampled-rows`, `speculative-verify`, `speculative-draft` and
    /// `speculative-sampling` declared, `verify_speculative` and `draft_sampled` are reachable and
    /// refuse a seat context naming no workspace without fencing; with any undeclared the host
    /// refuses them as undeclared capabilities. The **hostile case**: the host's one admission
    /// refuses a kind past three, a proposal record short or past the runs' tokens, a record naming
    /// another token than the run's, a record whose token weighs nothing, a draft of no records and
    /// parameters that are not a draw's; its answer admission refuses a kept verdict on another
    /// token, a residual verdict on the draft token and a drafted record that is not its own draw.
    SpeculativeSamplingFollowsDeclaration,
    /// The unit-tier words answer as the declaration says (ABI 47, ADR-0013 amendment of
    /// 2026-11-12 on unit tiers): with `weight-streaming` and `unit-tiers` declared, a unit plan
    /// asked for a routed shape is admitted without a fence (an answer for another profile, or one
    /// that does not add up, fences) or refused `INVALID`; with either undeclared the host refuses
    /// it as an undeclared capability. Whatever the declaration, a plan about no manifest or past
    /// the profile bound, homes set on a load nobody began and the unit tiers of a seat nobody
    /// holds are never answered. The **hostile case**: the host's admission refuses homes of
    /// another size, a nonzero reserved word, no expert homed, a card pool with nothing off the
    /// card, a host cache with nothing on disk and a profile flag that disagrees with its address,
    /// a plan for another profile, and unit tiers past the disk ceiling or placed by a load that
    /// set no homes.
    UnitTiersFollowsDeclaration,
    /// The seat-image words answer as the declaration says (ABI 49, ADR-0013 amendment of
    /// 2026-11-14 on seat images): with `seat-lifecycle`, `prefix-transfer` and `seat-image`
    /// declared, `export_seat`, `import_seat` and `get_seat_image_limits` on a seat naming no
    /// workspace are refused for their ownership; with any undeclared the host refuses them as an
    /// undeclared capability. Nothing fences. The **hostile case**: the host's one admission
    /// refuses an import answer standing anywhere but the range's end, a pool code beside
    /// positions, an unknown pool code, positions on a window that does not complete, and a limits
    /// record with another window or a flag past one.
    SeatImageFollowsDeclaration,
    /// **Check 53 (ABI 54): group 44 follows the declaration.** With `model-artifact-load,
    /// model-execution-state, prefix-transfer and prefix-transfer-async` declared in process, `poll_transfer`,
    /// `collect_transfer` and `get_transfer_async_limits` on a context naming no workspace are refused for their
    /// ownership; undeclared, and always over the worker bridge, the host refuses them as an undeclared capability.
    /// Nothing fences. The **hostile case**: the host's one admission refuses a poll record past its image, a done
    /// record short of it, a failed one without a code, an answer of another kind or image, an export answering
    /// positions, a limits record with one move in flight, an alignment under a page and segments past the bound.
    PrefixTransferAsyncFollowsDeclaration,
    /// **Check 54 (ABI 56): the seat spill and the stage working set follow their declarations.** `spill_seat` on a
    /// context naming no workspace is refused for its ownership with `seat-spill` declared, as an undeclared capability
    /// without it; `plan_stage_working_set` asked a span of no stages is refused `INVALID` before the backend with
    /// `stage-working-set` declared, as an undeclared capability without it. Nothing fences. The **hostile case**: the
    /// host's admission of a stage question refuses a span whose stage zero is another device, whose last stage ends short
    /// of the layers, or whose destination is not one a stage.
    SeatSpillAndStageWorkingSetFollowDeclaration,
    /// **Check 55 (ABI 59): the prefix spill follows its declaration.** `spill_prefix` on a share naming no workspace is
    /// refused for its ownership, `INVALID` with `prefix-spill` declared, and never answered without it; asked zero blocks
    /// it is refused the same way (the share is admitted before the count is read). Nothing fences. The **hostile case**:
    /// the host's admission of a spill's share refuses positions, a zero handle, a zero owner and an unknown scope, and
    /// admits a sound share.
    PrefixSpillFollowsDeclaration,
    /// **Check 56 (ABI 66): the disk directory follows its declaration.** `set_disk_directory` on a load nobody began is
    /// refused whatever the declaration: for its ownership with `model-artifact-load` and `disk-directory` declared, as an
    /// undeclared capability without them. Nothing fences. The **hostile case**: the host's admission of a directory
    /// refuses an empty one, a relative one, one holding a NUL, bytes past its length and a nonzero reserved word, and
    /// admits a sound one.
    DiskDirectoryFollowsDeclaration,
    /// **Check 57 (ABI 67): graph calls in flight follow their declaration.** `enqueue_graph`, `poll_graph` and
    /// `collect_graph` on a seat no load minted are refused whatever the declaration, and nothing fences.
    TensorGraphAsyncFollowsDeclaration,
    /// **Check 58 (ABI 67): a graph call in flight answers the run.** Where `model-artifact-load`, `tensor-graph` and
    /// `tensor-graph-async` are declared (in process; the bridge declares the group absent): the conformance graph run
    /// alone, then the same request enqueued on seat 0 beside another on seat 1, a third enqueue, a run and a release of
    /// the load refused `BUSY` while two are in flight, the two collected in the other order, and the first answers the
    /// bytes of the run alone.
    TensorGraphAsyncAnswersTheRun,
    /// **Check 59 (ABI 70): the chained pick words follow their declaration.** With `async-step`, `greedy-rows`,
    /// `chained-greedy`, `sampled-rows` and `chained-sampled` declared, `enqueue_step_picks` and `collect_step_picks`
    /// refuse a seat and an executable nobody holds and a ticket nobody enqueued, never fencing; with any undeclared (and
    /// always over the worker bridge) the host refuses them as undeclared capabilities. The **hostile case**: the host's
    /// admission of an enqueue refuses a kind of zero or past two, parameters that are not zero beside a greedy pick,
    /// inadmissible parameters beside a sampled pick and kind or parameter counts that are not the steps', and admits the well-formed mix; and its answer admission refuses
    /// another count and a record that breaks its own rule.
    ChainedSampledFollowsDeclaration,
    /// **Check 60 (ABI 72): the prompt chunk run follows its declaration.** With `model-artifact-load`,
    /// `model-execution-state`, `batched-prefill` and `prompt-chunk-run` declared (in process; the bridge declares the
    /// group absent), `prefill_chunk_run` of a well-formed run refuses a seat context naming no workspace, never fencing;
    /// with any undeclared the host refuses it as an undeclared capability.
    PromptChunkRunFollowsDeclaration,
    /// **Check 61 (ABI 72): the host holds a run and its answer to the chunks.** Its admission refuses, before anything
    /// crosses, a run of two slots, a gap or an overlap between chunks, a deciding chunk before the last, a decode-row
    /// mark, `prompt_end`s that differ, 65 chunks, a token total past the bound and a missing or extra destination, and
    /// admits the well-formed run; its answer admission refuses a count past the run and, on `OK`, one short of it.
    PromptChunkRunAnswersTheChunks,
    /// **Check 62 (ABI 75): a shape's layer kinds are admitted by their rule.** The host's admission of a model shape
    /// refuses, before anything crosses, a key/value layout block whose present flag is not zero or one, one absent
    /// with a word set, one with a windowed bit past the layers, a full kind with a window, and one whose widest kind is
    /// not the shape's `kv_heads` and `head_dim`, no owning layer and a present block beside a recurrence, and admits
    /// the well-formed two-kind shape; and `get_kv_block_bytes` asked for a hostile block is refused without an answer
    /// and without a fence, in both hosting modes. That refusal is the adapter's: the in-process adapter and the
    /// worker bridge's two ends admit every shape before a backend is called, so a backend cannot fail this half; it
    /// holds that no hosting mode lets a hostile block through.
    ShapeLayerKindsAreAdmitted,
    /// **Check 63 (ABI 76): region lending follows its declaration.** With `model-artifact-load`, `model-execution-state`,
    /// `prefix-transfer`, `prefix-transfer-async` and `region-lending` declared (in process; the bridge declares the group
    /// absent), `lend_region` of a well-formed size refuses a seat context naming no workspace, never fencing; with any
    /// undeclared the host refuses it as an undeclared capability.
    RegionLendingFollowsDeclaration,
    /// **Check 64 (ABI 78): step side rows follow their declaration.** With `model-artifact-load`,
    /// `model-execution-state`, `model-step-rows` and `step-side-rows` declared (in process and over the bridge, which
    /// carries the word), `stage_side_rows` of a well-formed payload refuses a seat context naming no workspace, never
    /// fencing; with any undeclared the host refuses it as an undeclared capability.
    StepSideRowsFollowDeclaration,
    /// **Check 65 (ABI 79): side rows behind a chained call follow their declaration.** With `model-artifact-load`,
    /// `model-execution-state`, `model-step-rows`, `step-side-rows`, `async-step`, `greedy-rows`, `chained-greedy` and
    /// `side-rows-behind` declared (in process; the bridge declares the predicate absent), `stage_side_rows_behind` of a
    /// well-formed payload behind a ticket nobody enqueued refuses a seat context naming no workspace, never fencing;
    /// with any undeclared the host refuses it as an undeclared capability.
    SideRowsBehindFollowDeclaration,
    /// **Check 66 (ABI 84): a model's verify-call rows follow their declaration.** The host reads an answer of zero as
    /// the default 64, one from 64 to 128 as itself and any other as a broken bound; with `model-artifact-load`,
    /// `model-execution-state` and `speculative-verify` declared (in process and over the bridge, which carries the
    /// word), `verify_call_rows` refuses a seat context naming no workspace, never fencing; with any undeclared the host
    /// refuses it as an undeclared capability.
    VerifyCallRowsFollowDeclaration,
    /// **Check 67 (ABI 85): a shape's suppressed words are admitted by their rule.** The host's admission of a model
    /// shape refuses, before anything crosses, a suppressed-words block that names more than sixteen words, carries a
    /// reserved word, sets a word past its count, names its words out of ascending order or twice, or names one past
    /// the vocabulary, and admits the well-formed list; the mask's one definition (`SuppressedTokensRepr::mask_row`)
    /// keeps a NaN and passes a listed peak; `get_kv_block_bytes` asked for a hostile block is refused without an answer
    /// and without a fence, and asked for a well-formed list answers what the bare shape does, in both hosting modes.
    /// That refusal is the adapter's, as check 62's is.
    ShapeSuppressedTokensAreAdmitted,
    /// **Check 68 (ABI 86): a seat let go is admitted as a seat word.** With `model-artifact-load`,
    /// `model-execution-state` and `speculative-verify` declared (in process and over the bridge, which carries the
    /// word), `let_go_drafting` refuses a seat context naming no workspace, never fencing; with any undeclared the host
    /// refuses it as an undeclared capability.
    LetGoDraftingIsAdmitted,
    /// **Check 69 (ABI 87): the speech words are admitted before any effect.** The host's admission refuses an
    /// unwritten or self-contradicting model answer, an empty or oversized position list, an id past the vocabulary, a
    /// patch index past the latents, a flow longer than `max_steps`, a non-finite `cfg`, a reference that is not whole
    /// patches, a destination shorter than `patch_samples`, a slot named twice, a prompt call of no row or past 32 rows
    /// and one whose positions together pass `max_prompt_positions` (ABI 88), and admits the well-formed calls; its answer
    /// admission refuses a row that wrote other than a patch or stops twice over, and a prompt call's answers left
    /// unwritten or with a row past a `BUSY` one not `BUSY`. With `model-artifact-load`,
    /// `model-execution-state`, `seat-lifecycle` and `speech-patches` declared (in process and over the bridge, which
    /// carries the group), the four words refuse a model and a seat context nobody holds, never fencing; with any
    /// undeclared the host refuses them as an undeclared capability.
    SpeechPatchesAdmitted,
    /// **Check 70 (ABI 87): a speech row alone equals the row in a batch.** The judge
    /// ([`speech_rows_alone_equal_batch`]) holds every row of calls of one, two and five rows to the call naming it
    /// alone, sample bits and stop flag, over two patches; the suite asks its rules of answers it builds (a flipped bit
    /// and a flipped stop flag refused, equal answers held), and the device crate's tests drive it on the conformance
    /// fixture in both hosting modes.
    SpeechRowAloneEqualsBatch,
    /// **Check 71 (ABI 88): a seat prefilled in a packed call equals the seat prefilled alone.** The judge
    /// ([`speech_prefill_packed_equals_alone`]) prefills seats of distinct prompts in one `prefill_speech` call of two
    /// and of five rows and holds each seat's next two patches, sample bits and stop flag, to the same seat prefilled by
    /// a call of its row alone; the suite asks the rule it compares by of answers it builds, and the device crate's
    /// tests drive it on the conformance fixture in both hosting modes.
    SpeechPrefillPackedEqualsAlone,
    /// **Check 72 (ABI 89): a speech row with no number is admitted as such and only so.** The host's answer admission
    /// ([`speech_no_number_rules_hold`]) admits `OK` with `stop = 2` (`SPEECH_STOP_NO_NUMBER`) and no samples, and refuses
    /// that stop with samples, any stop past 2 and stop 2 under another status; the device crate's tests drive the
    /// fixture, which answers a row whose noise is not finite as no number ([`speech_no_number_answered`]), in both
    /// hosting modes.
    SpeechNoNumberAdmitted,
    /// **Check 73 (ABI 91): an image window's cut budget is admitted as such and only so.** The host's admission
    /// ([`tower_window_cut_rules_hold`]) reads a budget back beside the image flag, holds the window to the rules of one
    /// without a budget, and refuses a budget on a mel window and on a queued one; the record of a window that stopped is a
    /// step in flight.
    TowerWindowCutAdmitted,
    /// **Check 74 (ABI 92): a seat held is admitted as a seat word.** As check 68, for `hold_drafting`: a seat context naming
    /// no workspace is refused, never fencing; with a predicate undeclared the host refuses the word as undeclared.
    HoldDraftingIsAdmitted,
    /// **Check 75 (ABI 93): a prompt chunk run held between two segments and the words beside it leave each other
    /// alone.** The host's admission ([`chunk_run_cut_rules_hold`]) takes one cut budget on every chunk of a run and
    /// refuses budgets that differ, a stopped run's answer counts no chunk, and the record is a step in flight. The judge
    /// ([`a_held_run_is_left_alone`]) prefills another seat between every two segments of a run and holds the run's row
    /// and the other seat's to the same words without a held run; the device crate's tests drive it on the conformance
    /// fixture.
    HeldChunkRunIsLeftAlone,
    /// **Check 76 (ABI 95): a count of waiting requests is admitted in `reserve_seat` alone**, up to its bound. The judge
    /// ([`a_count_changes_no_promise`]) holds a promise granted beside those requests to the one granted beside none, and a
    /// short answer to a count to a question that took nothing; the device crate's tests drive it on the conformance fixture.
    WaitingRequestsAreAdmitted,
}

impl ConformanceCheck {
    /// Every check, in report order.
    pub const ALL: [Self; 76] = [
        Self::CreateAndOpen,
        // Directly after create-and-open, before any call a misbehaving plugin can turn into a
        // fence, so this check never observes a fence an earlier check caused.
        Self::OpenedDeviceIdentityFollowsDeclaration,
        Self::CapabilitiesMatchDeclaration,
        Self::HealthIsAnswered,
        Self::WrongAnswerDeclarationIsAnswered,
        Self::SubmitAnswersWithEvent,
        Self::SecurityEnvelopePreserved,
        Self::BindRefusesExactRequirement,
        Self::ExecuteRequiresPreconditions,
        Self::PreconditionsAreNotCached,
        Self::ExecutionCarriesBytesBothWays,
        Self::RelocationPreservesExecutable,
        Self::MaintenanceIsNotExecute,
        Self::AsyncStateIsProtected,
        Self::DurabilityIsProved,
        Self::AttemptStatusTagIsKnown,
        Self::DedupeOnlyForDedupeKind,
        Self::RecoveryPositionIsAttested,
        Self::IncarnationsComeFromTheStore,
        Self::RequiredOperationDoesNotAnswerUnsupported,
        // Check 21 is *appended*, so check 20 keeps its position — which is the property two tests
        // in this tree exist to hold.
        Self::ModelExecutionStateFollowsDeclaration,
        // Check 22 is appended after it, for the same reason.
        Self::ServingSupportFollowsDeclaration,
        // Check 23, appended in its turn (ADR-0038).
        Self::ModelStepRowsFollowsDeclaration,
        // Check 24, appended in its turn (ADR-0039).
        Self::PlacementCapabilitiesFollowDeclaration,
        // Check 25, appended in its turn (ADR-0040).
        Self::WeightStreamingFollowsDeclaration,
        // Check 26, appended in its turn (ADR-0043).
        Self::ModelEncodeFollowsDeclaration,
        // Check 27, appended in its turn (ADR-0045).
        Self::TensorGraphFollowsDeclaration,
        // Check 28, appended in its turn (ABI 20).
        Self::SpeculativeVerifyFollowsDeclaration,
        // Check 29, appended in its turn (ABI 21).
        Self::DeviceSpanFollowsDeclaration,
        // Check 30, appended in its turn (ABI 22).
        Self::ComputePrecisionFollowsDeclaration,
        // Check 31, appended in its turn (ABI 23).
        Self::TensorSpanFollowsDeclaration,
        // Check 32, appended in its turn (ABI 24).
        Self::TensorCompositionFollowsDeclaration,
        // Check 33, appended in its turn (ABI 25).
        Self::TensorExchangeFollowsDeclaration,
        // Check 34, appended in its turn (ABI 26).
        Self::CacheSharingFollowsDeclaration,
        // Check 35, appended in its turn (ABI 27).
        Self::RecurrentSnapshotsFollowsDeclaration,
        // Check 36, appended in its turn (ABI 28).
        Self::PrefixTransferFollowsDeclaration,
        // Check 37, appended in its turn (ABI 30).
        Self::BatchedPrefillFollowsDeclaration,
        // Check 38, appended in its turn (ABI 31).
        Self::SpeechWindowFollowsDeclaration,
        // Check 39, appended in its turn (ABI 32).
        Self::GreedyRowsFollowsDeclaration,
        // Check 40, appended in its turn (ABI 33).
        Self::GreedyVerifyFollowsDeclaration,
        // Check 41, appended in its turn (ABI 35).
        Self::SpeechSynthesisFollowsDeclaration,
        // Check 42, appended in its turn (ABI 36).
        Self::AsyncStepFollowsDeclaration,
        // Check 43, appended in its turn (ABI 38).
        Self::TowerAttachmentFollowsDeclaration,
        // Check 44, appended in its turn (ABI 39).
        Self::SharedGraphWeightsFollowsDeclaration,
        // Check 45, appended in its turn (ABI 41).
        Self::SeatLifecycleFollowsDeclaration,
        // Check 46, appended in its turn (ABI 42).
        Self::RefusalReasonFollowsDeclaration,
        // Check 47, appended in its turn (ABI 43).
        Self::SpeechBatchFollowsDeclaration,
        // Check 48, appended in its turn (ABI 44).
        Self::ChainedGreedyFollowsDeclaration,
        // Check 49, appended in its turn (ABI 45).
        Self::SampledRowsFollowsDeclaration,
        // Check 50, appended in its turn (ABI 46).
        Self::SpeculativeSamplingFollowsDeclaration,
        // Check 51, appended in its turn (ABI 47).
        Self::UnitTiersFollowsDeclaration,
        // Check 52, appended in its turn (ABI 49).
        Self::SeatImageFollowsDeclaration,
        // Check 53, appended in its turn (ABI 54).
        Self::PrefixTransferAsyncFollowsDeclaration,
        // Check 54, appended in its turn (ABI 56).
        Self::SeatSpillAndStageWorkingSetFollowDeclaration,
        // Check 55, appended in its turn (ABI 59).
        Self::PrefixSpillFollowsDeclaration,
        // Check 56, appended in its turn (ABI 66).
        Self::DiskDirectoryFollowsDeclaration,
        // Checks 57 and 58, appended in their turn (ABI 67).
        Self::TensorGraphAsyncFollowsDeclaration,
        Self::TensorGraphAsyncAnswersTheRun,
        // Check 59, appended in its turn (ABI 70).
        Self::ChainedSampledFollowsDeclaration,
        // Checks 60 and 61, appended in their turn (ABI 72).
        Self::PromptChunkRunFollowsDeclaration,
        Self::PromptChunkRunAnswersTheChunks,
        // Check 62, appended in its turn (ABI 75).
        Self::ShapeLayerKindsAreAdmitted,
        // Check 63, appended in its turn (ABI 76).
        Self::RegionLendingFollowsDeclaration,
        // Check 64, appended in its turn (ABI 78).
        Self::StepSideRowsFollowDeclaration,
        // Check 65, appended in its turn (ABI 79).
        Self::SideRowsBehindFollowDeclaration,
        // Check 66, appended in its turn (ABI 84).
        Self::VerifyCallRowsFollowDeclaration,
        // Check 67, appended in its turn (ABI 85).
        Self::ShapeSuppressedTokensAreAdmitted,
        // Check 68, appended in its turn (ABI 86).
        Self::LetGoDraftingIsAdmitted,
        // Checks 69 and 70, appended in their turn (ABI 87).
        Self::SpeechPatchesAdmitted,
        Self::SpeechRowAloneEqualsBatch,
        // Check 71, appended in its turn (ABI 88).
        Self::SpeechPrefillPackedEqualsAlone,
        // Check 72, appended in its turn (ABI 89).
        Self::SpeechNoNumberAdmitted,
        // Check 73, appended in its turn (ABI 91).
        Self::TowerWindowCutAdmitted,
        // Check 74, appended in its turn (ABI 92).
        Self::HoldDraftingIsAdmitted,
        // Check 75, appended in its turn (ABI 93).
        Self::HeldChunkRunIsLeftAlone,
        // Check 76, appended in its turn (ABI 95).
        Self::WaitingRequestsAreAdmitted,
    ];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::CreateAndOpen => "create-and-open",
            Self::CapabilitiesMatchDeclaration => "capabilities-match-declaration",
            Self::HealthIsAnswered => "health-is-answered",
            Self::SubmitAnswersWithEvent => "submit-answers-with-event",
            Self::SecurityEnvelopePreserved => "security-envelope-preserved",
            Self::BindRefusesExactRequirement => "bind-refuses-exact-requirement",
            Self::ExecuteRequiresPreconditions => "execute-requires-preconditions",
            Self::PreconditionsAreNotCached => "preconditions-are-not-cached",
            Self::RelocationPreservesExecutable => "relocation-preserves-executable",
            Self::MaintenanceIsNotExecute => "maintenance-is-not-execute",
            Self::AsyncStateIsProtected => "async-state-is-protected",
            Self::DurabilityIsProved => "durability-is-proved",
            Self::AttemptStatusTagIsKnown => "attempt-status-tag-is-known",
            Self::DedupeOnlyForDedupeKind => "dedupe-only-for-dedupe-kind",
            Self::RecoveryPositionIsAttested => "recovery-position-is-attested",
            Self::IncarnationsComeFromTheStore => "incarnations-come-from-the-store",
            Self::RequiredOperationDoesNotAnswerUnsupported => {
                "required-operation-does-not-answer-unsupported"
            }
            Self::ExecutionCarriesBytesBothWays => "execution-carries-bytes-both-ways",
            Self::WrongAnswerDeclarationIsAnswered => "wrong-answer-declaration-is-answered",
            Self::OpenedDeviceIdentityFollowsDeclaration => {
                "opened-device-identity-follows-declaration"
            }
            Self::ModelExecutionStateFollowsDeclaration => {
                "model-execution-state-follows-declaration"
            }
            Self::ServingSupportFollowsDeclaration => "serving-support-follows-declaration",
            Self::ModelStepRowsFollowsDeclaration => "model-step-rows-follows-declaration",
            Self::PlacementCapabilitiesFollowDeclaration => {
                "placement-capabilities-follow-declaration"
            }
            Self::WeightStreamingFollowsDeclaration => "weight-streaming-follows-declaration",
            Self::ModelEncodeFollowsDeclaration => "model-encode-follows-declaration",
            Self::TensorGraphFollowsDeclaration => "tensor-graph-follows-declaration",
            Self::SpeculativeVerifyFollowsDeclaration => "speculative-verify-follows-declaration",
            Self::DeviceSpanFollowsDeclaration => "device-span-follows-declaration",
            Self::ComputePrecisionFollowsDeclaration => "compute-precision-follows-declaration",
            Self::TensorSpanFollowsDeclaration => "tensor-span-follows-declaration",
            Self::TensorCompositionFollowsDeclaration => "tensor-composition-follows-declaration",
            Self::TensorExchangeFollowsDeclaration => "tensor-exchange-follows-declaration",
            Self::CacheSharingFollowsDeclaration => "cache-sharing-follows-declaration",
            Self::RecurrentSnapshotsFollowsDeclaration => "recurrent-snapshots-follows-declaration",
            Self::PrefixTransferFollowsDeclaration => "prefix-transfer-follows-declaration",
            Self::BatchedPrefillFollowsDeclaration => "batched-prefill-follows-declaration",
            Self::SpeechWindowFollowsDeclaration => "speech-window-follows-declaration",
            Self::GreedyRowsFollowsDeclaration => "greedy-rows-follows-declaration",
            Self::GreedyVerifyFollowsDeclaration => "greedy-verify-follows-declaration",
            Self::SpeechSynthesisFollowsDeclaration => "speech-synthesis-follows-declaration",
            Self::AsyncStepFollowsDeclaration => "async-step-follows-declaration",
            Self::TowerAttachmentFollowsDeclaration => "tower-attachment-follows-declaration",
            Self::SharedGraphWeightsFollowsDeclaration => {
                "shared-graph-weights-follows-declaration"
            }
            Self::SeatLifecycleFollowsDeclaration => "seat-lifecycle-follows-declaration",
            Self::RefusalReasonFollowsDeclaration => "refusal-reason-follows-declaration",
            Self::SpeechBatchFollowsDeclaration => "speech-batch-follows-declaration",
            Self::ChainedGreedyFollowsDeclaration => "chained-greedy-follows-declaration",
            Self::SampledRowsFollowsDeclaration => "sampled-rows-follows-declaration",
            Self::SpeculativeSamplingFollowsDeclaration => {
                "speculative-sampling-follows-declaration"
            }
            Self::UnitTiersFollowsDeclaration => "unit-tiers-follows-declaration",
            Self::SeatImageFollowsDeclaration => "seat-image-follows-declaration",
            Self::PrefixTransferAsyncFollowsDeclaration => {
                "prefix-transfer-async-follows-declaration"
            }
            Self::SeatSpillAndStageWorkingSetFollowDeclaration => {
                "seat-spill-and-stage-working-set-follow-declaration"
            }
            Self::PrefixSpillFollowsDeclaration => "prefix-spill-follows-declaration",
            Self::DiskDirectoryFollowsDeclaration => "disk-directory-follows-declaration",
            Self::TensorGraphAsyncFollowsDeclaration => "tensor-graph-async-follows-declaration",
            Self::TensorGraphAsyncAnswersTheRun => "tensor-graph-async-answers-the-run",
            Self::ChainedSampledFollowsDeclaration => "chained-sampled-follows-declaration",
            Self::PromptChunkRunFollowsDeclaration => "prompt-chunk-run-follows-declaration",
            Self::PromptChunkRunAnswersTheChunks => "prompt-chunk-run-answers-the-chunks",
            Self::ShapeLayerKindsAreAdmitted => "shape-layer-kinds-are-admitted",
            Self::RegionLendingFollowsDeclaration => "region-lending-follows-declaration",
            Self::StepSideRowsFollowDeclaration => "step-side-rows-follow-declaration",
            Self::SideRowsBehindFollowDeclaration => "side-rows-behind-follow-declaration",
            Self::VerifyCallRowsFollowDeclaration => "verify-call-rows-follow-declaration",
            Self::ShapeSuppressedTokensAreAdmitted => "shape-suppressed-tokens-are-admitted",
            Self::LetGoDraftingIsAdmitted => "let-go-drafting-is-admitted",
            Self::SpeechPatchesAdmitted => "speech-patches-admitted",
            Self::SpeechRowAloneEqualsBatch => "speech-row-alone-equals-batch",
            Self::SpeechPrefillPackedEqualsAlone => "speech-prefill-packed-equals-alone",
            Self::SpeechNoNumberAdmitted => "speech-no-number-admitted",
            Self::TowerWindowCutAdmitted => "tower-window-cut-admitted",
            Self::HoldDraftingIsAdmitted => "hold-drafting-is-admitted",
            Self::HeldChunkRunIsLeftAlone => "held-chunk-run-is-left-alone",
            Self::WaitingRequestsAreAdmitted => "waiting-requests-are-admitted",
        }
    }

    /// What a `held` from this check does **not** establish, stated where a backend author reads it.
    ///
    /// A conformance suite that admits a plugin which copies instead of computing is worse than no
    /// suite, because a backend author trusts it. `TF-P02-011`'s evidence used to say this suite
    /// asked "the same two questions" as the in-workspace fixture test
    /// `an_execution_is_given_bytes_and_answers_with_bytes_in_both_modes`. It does not, it cannot,
    /// and the difference is not a gap that can be closed inside this suite — so it is written into
    /// the report rather than into a card nobody outside this workspace reads.
    #[must_use]
    pub const fn not_checked(self) -> Option<&'static str> {
        match self {
            Self::ExecutionCarriesBytesBothWays => Some(
                "that the executable computed anything. The suite compiles a region from a \
                 content address and the ABI declares no semantics for what that region \
                 computes, so a plugin whose execute copies its input to its output is \
                 indistinguishable here from one that transforms it. What IS checked: what \
                 `copy_from_host` wrote is what `copy_to_host` reads; the declared output window \
                 no longer holds the stamp the suite put there before the execute; and the bytes \
                 past the declared window still do. Whether the answer is a computation is a \
                 backend-specific test the backend author has to write, against a region whose \
                 semantics they know.",
            ),
            Self::CreateAndOpen
            | Self::CapabilitiesMatchDeclaration
            | Self::HealthIsAnswered
            | Self::SubmitAnswersWithEvent
            | Self::SecurityEnvelopePreserved
            | Self::BindRefusesExactRequirement
            | Self::ExecuteRequiresPreconditions
            | Self::PreconditionsAreNotCached
            | Self::RelocationPreservesExecutable
            | Self::MaintenanceIsNotExecute
            | Self::AsyncStateIsProtected
            | Self::DurabilityIsProved
            | Self::AttemptStatusTagIsKnown
            | Self::DedupeOnlyForDedupeKind
            | Self::RecoveryPositionIsAttested
            | Self::IncarnationsComeFromTheStore
            | Self::RequiredOperationDoesNotAnswerUnsupported
            | Self::WrongAnswerDeclarationIsAnswered
            | Self::OpenedDeviceIdentityFollowsDeclaration => None,
            Self::ModelExecutionStateFollowsDeclaration => Some(
                "that a live seat, a pool or a parked prefix behaves. The suite loads no model, so                  it holds no workspace and no seat: what is checked is that the group's presence                  follows the declaration and that neither answer fences the adapter. A backend's                  seat arithmetic, its pool accounting and its prefix store are backend-specific                  tests the backend author has to write, against a model they have loaded.",
            ),
            Self::ServingSupportFollowsDeclaration => Some(
                "that a prefix-store budget, a placement ledger or a step's occupancy is true. The \
                 suite loads no model, so it holds no workspace and no seat: what is checked is \
                 that the group's presence follows the declaration and that neither answer fences \
                 the adapter. Whether a ledger agrees with the card and an occupancy with the \
                 device is a backend-specific test the backend author has to write.",
            ),
            Self::WeightStreamingFollowsDeclaration => Some(
                "that a window is what the backend will cut, that its resident bytes are what a \
                 load keeps in host memory, that a disk share is what a load streams, or that a \
                 spill file streams back the bytes it was written with. The suite holds a report \
                 to its own arithmetic and the host's refusals to their order; it has no model to \
                 load and no manifest, so it cannot set tiers on a real load, read a disk share \
                 beside a real ledger or read a streamed layer. Those are backend-specific tests on \
                 a loaded model: a slot cut at the reported size, the resident bytes the load's own \
                 tail, the disk share the ledger's missing part, every staged leaf compared with \
                 the manifest, and a flipped byte refused, which ADR-0040 requires every backend \
                 to show.",
            ),
            Self::PlacementCapabilitiesFollowDeclaration => Some(
                "that a figure is the device's. The suite can hold a report against the one thing \
                 it owns on the device — an allocation — and so it checks that the report counts \
                 at least those bytes as used; it cannot check that the free figure is the \
                 driver's own, that the granule is what the driver really charges, or that a \
                 working set or a block cost is what the engine will allocate. The last is a \
                 backend-specific test on a loaded model: the prediction against the placement \
                 ledger's `working` once the engine is open, which ADR-0039 requires every backend \
                 to show. Nor (ABI 19) that the prompt pass is the one the engine really cuts or \
                 that a listed cache pair really computes: what IS checked is that the pass is the \
                 same in two reports, that the cache row is the same in two reads and agrees with \
                 the report (pairs exactly when there is a pool), and that neither word fences.",
            ),
            Self::TensorGraphFollowsDeclaration => Some(
                "that a backend runs any graph but the conformance graph, under any grammar but \
                 its trivial one. Unlike checks 21 to 26 the suite does load a graph and run it, \
                 because the group needs no decoder. What IS checked: the load through group 13; \
                 the identity, two chained state round trips and a value-dependent extent inside \
                 its bound; that a shape outside its bounds, a short capacity, an extent past its \
                 bound and a slot past the seats are never answered `Ok`; that the graph's \
                 handles refuse `encode`; and that nothing fences. The ADR's other negatives are \
                 the host's, refused before any backend, and are witnessed in the device crate: \
                 a missing port and a port out of order (`the_fixture_graph_loads_runs_and_\
                 refuses_in_process` and its worker twin), unequal shared symbols \
                 (`unequal_shared_symbols_are_refused_by_run_admission`; the graph has one input \
                 carrying its symbol) and overlap (`overlapping_outputs_and_inputs_are_refused_\
                 before_the_backend_in_both_modes`; the safe host API cannot alias). A plugin \
                 that does not answer the `fixture-graph` profile but answers `onnx-graph` v1 \
                 is checked on the conformance head instead: one Relu identity pair and one \
                 state pair, three runs chaining the state, the same negatives but the \
                 value-dependent one, which that profile has no operator for and the report \
                 marks not applicable. A real backend's other graphs are its own tests, on the \
                 grammar TF-P02-080's B3 stage defines.",
            ),
            Self::ModelEncodeFollowsDeclaration => Some(
                "that an answer is this model's hidden state or logits, or that the seat really \
                 holds no positions afterwards. The suite loads no model, so it holds no \
                 workspace and no seat, and a word asked against a seat nobody holds is refused \
                 for its ownership. What IS checked: that the group's presence follows the \
                 declaration; that a word given fewer destinations than inputs does not answer \
                 `Ok`, whatever refused it; and that neither answer fences the adapter. The \
                 destination rule is the host's, witnessed where a workspace is held \
                 (`an_encode_writes_one_destination_per_input` in the device crate). Whether the \
                 words are the model's is a backend-specific test against a model the backend \
                 author has loaded.",
            ),
            Self::SpeculativeVerifyFollowsDeclaration => Some(
                "that a verified row is this model's logits or equals its single step. The suite \
                 loads no model, so it holds no workspace and no seat, and every word asked \
                 against a seat nobody holds is refused for its ownership. What IS checked: that \
                 the group's presence follows the declaration; that a verify given fewer \
                 destinations than tokens does not answer `Ok`; that `draft` answers only under \
                 `speculative-draft`; and that nothing fences. The word's rules — every row bit \
                 for bit the single step's, the seat refused `BUSY` while pending, the positions \
                 `commit_verified` keeps, and a deterministic draft that leaves the seat alone — \
                 are asked of a loaded seat by `speculative_verify_check`, which a backend's own \
                 matrix calls against a model it has loaded and the device crate calls against \
                 the fixture in both hosting modes.",
            ),
            Self::TensorSpanFollowsDeclaration => Some(
                "that a tensor group runs every layer on every rank, or answers its unspanned \
                 logits. The suite loads no model, so it holds no load and no seat, and both words \
                 asked against handles nobody holds are refused for their ownership; it holds no \
                 model shape or manifest, so the placement word is not asked. What IS checked: \
                 that the group's presence follows the declaration and that nothing fences. The \
                 group rules — refused before a begin and after the first chunk, a rank zero that \
                 is not the loading device, beside a span of stages either way round; a legal \
                 group that seals, answers the unspanned model's row bit for bit, one link a pair \
                 of its ranks and one ledger a rank holding the weights the placement word \
                 answered for that rank — are asked of a loaded model by `tensor_span_check`, \
                 which a backend's own matrix calls against a model it loads on two of its \
                 devices and the device crate calls against the fixture in both hosting modes. \
                 Against the fixture the logits rule shows only that the group crosses the host \
                 intact: the fixture's arithmetic does not depend on where a layer lives.",
            ),
            Self::TensorCompositionFollowsDeclaration => Some(
                "that a composition is the one the model runs. The suite loads no model, so it \
                 holds no seat, and the word asked against a seat nobody holds is refused for its \
                 ownership. What IS checked: that the group's presence follows the declaration and \
                 that nothing fences. The composition rules — an unspanned model answering one \
                 rank, a tensor group answering its rank count, the layout and grid its placement \
                 answered and a pair's sum and road — are asked of loaded models by `tensor_span_check`, which a backend's own \
                 matrix calls against a model it loads on two of its devices and the device crate \
                 calls against the fixture in both hosting modes.",
            ),
            Self::TensorExchangeFollowsDeclaration => Some(
                "that a member meets the other members of its group and exchanges its partials \
                 with them. The suite loads no model and runs no exchange link, so it holds no \
                 load, and the word asked against a load nobody holds is refused for its \
                 ownership. What IS checked: that the group's presence follows the declaration and \
                 that nothing fences. The member rules — a malformed member refused with no \
                 effect, a member whose first device is not the loading device refused, a legal \
                 member that seals and answers the whole group's composition and the remote road \
                 for a pair with a remote rank — are asked of a loaded model by \
                 `tensor_span_check`, which the device crate calls against the fixture in both \
                 hosting modes; the fixture opens no relay, since its arithmetic does not depend \
                 on where a rank lives.",
            ),
            Self::CacheSharingFollowsDeclaration => Some(
                "that a published prefix is the bytes its seat holds, that an attached seat reads \
                 them and that a block is freed with its last holder. The suite loads no model, so \
                 it holds no seat, and every word asked against a share naming no workspace is \
                 refused for its ownership. What IS checked: that the group's presence follows the \
                 declaration and that nothing fences. The handle rules — a seat's whole blocks \
                 published, an empty seat attached for a request the scope admits and a foreign \
                 request answered as an absent handle, a seat holding positions refused, a drop \
                 answering whether the handle was held — are asked of the fixture through both \
                 hosting modes by the device crate's own tests, and the block counts and the \
                 warm-equals-cold answers of the AMD backend on the card (ADR-0052 evidence).",
            ),
            Self::RecurrentSnapshotsFollowsDeclaration => Some(
                "that a published snapshot is the seat's recurrent state at the handle's \
                 positions and that an attached seat continues from it. The suite loads no model, \
                 so it holds no seat, and both words asked against a seat context naming no \
                 workspace are refused for their ownership. What IS checked: that the group's \
                 presence follows the declaration and that nothing fences. The store rules — a \
                 budget bought in whole pages, an answer whose counts contradict each other \
                 fencing in both hosting modes — are asked of the fixture by the device crate's \
                 own tests, and the warm-equals-cold answers of the AMD mixed engine on the card \
                 (ADR-0053 evidence).",
            ),
            Self::PrefixTransferFollowsDeclaration => Some(
                "that an exported image read back and imported into an empty seat leaves that seat \
                 where an attach of the handle would, with the same key/value bytes and recurrent \
                 state. The suite loads no model, so it holds no handle and no seat, and both words \
                 asked against a share naming no workspace are refused for their ownership. What IS \
                 checked: that the group's presence follows the declaration and that nothing \
                 fences. The window rules — an export query with an empty destination, a window \
                 inside the image, an import in order, a read or completing window answering \
                 another count fencing in both hosting modes — are asked of the fixture by the \
                 device crate's own tests, and the export-import round trip of the AMD backend on \
                 the card (ADR-0054 evidence).",
            ),
            Self::BatchedPrefillFollowsDeclaration => Some(
                "that a chunk of a batched call leaves its seat, and answers the row, that the \
                 ordinary prefill of that chunk on that seat would. The suite loads no model, so \
                 it holds no seat, and the word asked against a seat context naming no workspace is \
                 refused for its ownership. What IS checked: that the group's presence follows the \
                 declaration and that nothing fences. The call rules — one to 64 chunks, no seat \
                 named twice, a destination per deciding chunk, an answer counting another number \
                 of rows fencing in both hosting modes — are asked of the fixture by the device \
                 crate's own tests, and every chunk's bits against its solo prefill of the AMD \
                 engines on the card (ADR-0058 evidence).",
            ),
            Self::GreedyRowsFollowsDeclaration => Some(
                "that a flagged step or chunk answers the scan of the row the ordinary word would \
                 have answered, and that every seat and unflagged row is bit for bit the ordinary \
                 word's. The suite loads no model, so it holds no seat, and both words asked \
                 against a seat context naming no workspace are refused for their ownership. What \
                 IS checked: that the group's presence follows the declaration and that nothing \
                 fences. The call rules — a flag past one, a pick on a chunk that does not decide, \
                 row and record counts and one row width, an answer counting another number or a \
                 record breaking its own rules fencing in both hosting modes — are asked of the \
                 fixture by the device crate's own tests, and every pick against its row's scan by \
                 each backend that declares the group (ADR-0063 evidence).",
            ),
            Self::GreedyVerifyFollowsDeclaration => Some(
                "that a flagged run of a verify pass answers the scan of each row `verify_rows` \
                 would have answered, and that every seat and unflagged row is bit for bit \
                 `verify_rows`'. The suite loads no model, so it holds no seat, and the word asked \
                 against a seat context naming no workspace is refused for its ownership. What IS \
                 checked: that the word's presence follows the declaration, that nothing fences, \
                 and the host's own admission of hostile calls (a flag on a run of 33 tokens, a \
                 short pick buffer, a flag past one, row destinations for a flagged run, a pick \
                 count that is not the flagged rows, a pick at or past the row width, a count that \
                 is not the call's). Every pick against its row's scan is asked of each backend \
                 that declares the word (ADR-0013 amendment of 2026-10-29 evidence).",
            ),
            Self::SharedGraphWeightsFollowsDeclaration => Some(
                "that a sharing load runs to the bits of a streaming one. The suite loads no graph, \
                 so it holds no load and no sealed model, and the word asked of handles nobody \
                 holds is refused for their ownership before the backend is reached. What IS \
                 checked: that the group's presence follows the declaration and that nothing \
                 fences. The word's rules — equal span root hashes shared, a differing hash \
                 (`weights-differ`), a load that has written (`weights-after-write`) and a model \
                 that is no graph's (`weights-not-graph`) refused with no effect, a release in \
                 every order freeing the span once — are asked of loaded graphs by \
                 `shared_graph_weights_check`, which a backend's own matrix calls and the device \
                 crate calls against the fixture in both hosting modes (ADR-0013 amendment of \
                 2026-11-01).",
            ),
            Self::SeatLifecycleFollowsDeclaration => Some(
                "that a plugin which provisions seats on demand takes and gives them back whole. \
                 The suite loads no model, so it holds no workspace, and every call is refused for \
                 its handle or its shape before the backend is reached. What IS checked: that the \
                 group's presence follows the declaration, that each hostile call is refused and \
                 that nothing fences. The words' rules — the lowest free id handed out, the \
                 exhausted pool named with nothing taken, a retire of a seat nobody acquired \
                 refused `INVALID`, one still holding positions refused `BUSY` with no effect, a \
                 supply that never exceeds its id range — are asked of a loaded workspace by \
                 `seat_lifecycle_check`, which a backend's own matrix calls and the device crate \
                 calls against the fixture in both hosting modes (ADR-0013 amendment of \
                 2026-11-03).",
            ),
            Self::RefusalReasonFollowsDeclaration => Some(
                "that a refusal's text is true. The suite makes no refusal it could compare the \
                 text with, so what IS checked is that the word's presence follows the \
                 declaration, that a declared word answers the opened device an admissible \
                 record (a defined code, at most 256 bytes of UTF-8, nothing after the text) and \
                 that nothing fences. Whether the code names the rule that refused is asked of a \
                 backend's own refusals by its own tests (ADR-0013 amendment of 2026-11-04).",
            ),
            Self::SpeechBatchFollowsDeclaration => Some(
                "that a batch of voice requests answers every row the single word would. The suite \
                 loads no voice, so every call is refused for its handle or its shape before the \
                 backend is reached. What IS checked: that the group's presence follows the \
                 declaration, that each hostile call is refused and that nothing fences. The \
                 word's rules — every row bit for bit its solo answer, a refused row among good \
                 ones answered with its own status while the others run, solo against 2, 4, 8 \
                 and 16 rows equal — are asked of a loaded voice by `speech_batch_check`, which a \
                 backend's own matrix calls and the device crate calls against the fixture in \
                 both hosting modes (ADR-0013 amendment of 2026-11-04).",
            ),
            Self::SampledRowsFollowsDeclaration => Some(
                "that a sampled pick is the draw of the row the ordinary word would have answered \
                 and that every seat and kind-0 row is bit for bit the ordinary word's. The suite \
                 loads no model, so it holds no seat, and both words asked against a seat context \
                 naming no workspace are refused for their ownership. What IS checked: that the \
                 group's presence follows the declaration, that nothing fences, and the host's own \
                 admission of hostile calls (a kind past two, nonzero parameters beside a row or a \
                 greedy pick, a temperature of zero, a top-k past the row width, record and row \
                 counts that are not the kinds', a sampled record past the row width, a count that \
                 is not the call's). Every pick against the one definition is asked of the fixture \
                 by the device crate's own tests in both hosting modes and of each backend that \
                 declares the group (ADR-0013 amendment of 2026-11-10).",
            ),
            Self::UnitTiersFollowsDeclaration => Some(
                "that a plan's unit bytes are what the backend lays a unit out in, that homes it \
                 took are where its units live, or that a seat's unit tiers are its ledger's \
                 parts. The suite loads no model, so homes asked of a load nobody began and the \
                 tiers of a seat nobody holds are refused for their ownership. What IS checked: \
                 that the words follow the declaration, a plan admitted against the profile it was \
                 asked under, that nothing fences, and the host's own admission of hostile homes, \
                 plans and ledgers. Homes set on a real load and tiers read beside its ledger are \
                 asked of the fixture by the device crate's own tests in both hosting modes and of \
                 each backend that declares the predicate (ADR-0013 amendment of 2026-11-12 on unit \
                 tiers).",
            ),
            Self::SeatImageFollowsDeclaration => Some(
                "that an exported image imported into an acquired seat standing at its start leaves \
                 that seat where the exported one stood, with the same key/value bytes and \
                 recurrent state, so a step after the import answers the row it would have \
                 answered had the seat never left. The suite loads no model, so it holds no seat, \
                 and the three words asked against a seat context naming no workspace are refused \
                 for their ownership. What IS checked: that the group's presence follows the \
                 declaration, that nothing fences, and the host's own admission of hostile import \
                 answers and limits records. The window rules — a query that stages nothing, a \
                 window inside the image, an import in order, a seat that cannot rewind moving \
                 only whole, a dry pool taking nothing, a read or completing window answering \
                 another count fencing in both hosting modes — are asked of the fixture by the \
                 device crate's own tests and of each backend that declares the predicate \
                 (ADR-0013 amendment of 2026-11-14 on seat images).",
            ),
            Self::SeatSpillAndStageWorkingSetFollowDeclaration => Some(
                "that a spill moves the seat's oldest unshared blocks into its model's host store and gives the \
                 freed card room back to the card's ledger, and that each stage's working set is what its stage holds \
                 once loaded. The suite loads no model and opens one device, so it holds no seat and can name no span \
                 of two devices: the spill asked against a context naming no workspace is refused for its ownership and \
                 the stage question of no stages is refused before the backend. What IS checked: that both words follow \
                 their declarations, that nothing fences, and the host's own admission of hostile stage questions. The \
                 words themselves are asked of each backend that declares the predicates (ADR-0013 amendment of \
                 2026-11-17 on the seat spill and the stage working set).",
            ),
            Self::PrefixSpillFollowsDeclaration => Some(
                "that a spill plans the blocks of a cached prefix no seat maps into its model's host store, that they                  leave the card when a later word settles the move, that a drop voids the dropped blocks' moves, and that                  a foreign or absent handle answers zero. The suite loads no model, so it holds no prefix handle: the                  spill asked against a share naming no workspace is refused for its ownership. What IS checked: that the                  word follows its declaration, that nothing fences, and the host's own admission of hostile shares. The                  word itself is asked of the device crate's fixture and of each backend that declares the predicate                  (ADR-0013 amendment of 2026-11-18 on the prefix spill).",
            ),
            Self::TensorGraphAsyncFollowsDeclaration => Some(
                "that a call in flight on a real load is answered. The words asked of a seat no load minted are refused for \
                 its ownership: what is checked is that they follow the declaration and that nothing fences; check 58 runs \
                 them on the conformance graph (ADR-0013 amendment of 2026-12-01 on graph calls in flight).",
            ),
            Self::ChainedSampledFollowsDeclaration => Some(
                "that a chained pick is `step_sampled`'s pick of the same step. The suite loads no model, so every call is \
                 refused for its handle or its ticket before the backend is reached. What IS checked: that the words follow \
                 the declaration, that nothing fences, and the host's own admission of hostile calls and answers. A mixed \
                 round of greedy and sampled seats chained behind itself against the unchained `step_sampled` is asked of \
                 the fixture by the device crate's own tests in both hosting modes, and of each backend that declares the \
                 predicate by its own card test (ADR-0013 amendment of 2026-12-04 on chained sampled picks).",
            ),
            Self::PromptChunkRunFollowsDeclaration => Some(
                "that a run's chunks are written. The suite loads no model, so the word is refused for its seat before the \
                 backend is reached. What IS checked: that it follows the declaration and that nothing fences (ADR-0013 \
                 amendment of 2026-12-04 on the prompt chunk run).",
            ),
            Self::RegionLendingFollowsDeclaration => Some(
                "that a lent region's memory is out of the system's reclaim, mapped into every card, and given back at its \
                 unregister. The suite loads no model, so the word is refused for its seat before the backend is reached. \
                 What IS checked: that it follows the declaration and that nothing fences. The device crate's own tests \
                 lend, move through and give back a region of the fixture, and each backend that declares the predicate \
                 keeps a card test of a lent region's round trip (ADR-0013 amendment of 2026-12-08 on lent regions).",
            ),
            Self::StepSideRowsFollowDeclaration => Some(
                "that a device reads the staged rows of a step and refuses a step whose rows were not staged. The suite                  loads no model, so the word is refused for its seat before the backend is reached. What IS checked: that it                  follows the declaration, that the bridge carries it, and that nothing fences. The device crate's own tests                  stage a payload through both hosting modes and read it back from the fixture, and refuse one past the                  frame (ADR-0013 amendment of 2026-12-08 on step side rows).",
            ),
            Self::SideRowsBehindFollowDeclaration => Some(
                "that a device's pass waits for the rows staged behind it, and that the rows it reads are the ones staged. \
                 The suite loads no model and enqueues no chained call, so the word is refused for its seat before the \
                 backend is reached. What IS checked: that it follows the declaration and that nothing fences. The serving \
                 crate's fixture test enqueues a side-reading model's rounds behind the round in flight and stages their \
                 rows behind them, and each backend that declares the predicate holds its served texts to the given-token \
                 chain's (ADR-0013 amendment of 2026-12-10 on side rows behind a step in flight).",
            ),
            Self::VerifyCallRowsFollowDeclaration => Some(
                "that a backend's verify passes of the rows it answers are bit for bit its plain steps. The suite loads \
                 no model, so the word is refused for its seat before the backend is reached. What IS checked: the host's \
                 reading of an answer (zero the default, 64 to 128 itself, anything else a broken bound), that the word \
                 follows the declaration, that the bridge carries it, and that nothing fences. Each backend that answers \
                 past the default keeps a card test of its widest verify call against its plain steps (ADR-0013 amendment \
                 of 2026-12-15 on a verify call's rows).",
            ),
            Self::ShapeSuppressedTokensAreAdmitted => Some(
                "that a backend's picks never answer a suppressed word. The suite loads no model; what IS checked is the \
                 host's admission of hostile suppressed-words blocks and that a sizing word asked for one is refused \
                 without a fence, which is the hosting mode's admission, never the backend's. Each backend masks the \
                 words out of its head's rows behind the product, and the Apple GPU holds a served text of a file that \
                 names them to llama.cpp's (ADR-0013 amendment of 2026-12-17 on suppressed words).",
            ),
            Self::SpeechPatchesAdmitted => Some(
                "that a backend refuses what it is handed by its own model's answer. The suite loads no speech model, so \
                 the words are refused for their model and seat before the backend is reached. What IS checked: the host's \
                 admission of every hostile call and answer, that the group follows the declaration, that the bridge \
                 carries it, and that nothing fences. Each backend that declares the predicate holds its own refusals by \
                 its tests (ADR-0013 amendment of 2026-12-17 on speech patches).",
            ),
            Self::SpeechRowAloneEqualsBatch => Some(
                "that a backend's speech rows are their own alone and in a batch. The suite loads no speech model; what IS \
                 checked here is the judge's rule. The device crate's tests drive the judge on the conformance fixture in \
                 both hosting modes, and each backend that declares the predicate keeps a permanent solo-versus-batch \
                 card test of its patches (ADR-0013 amendment of 2026-12-17 on speech patches).",
            ),
            Self::SpeechPrefillPackedEqualsAlone => Some(
                "that a backend's packed prompt leaves each seat what its row alone leaves. The suite loads no speech \
                 model; what IS checked here is the judge's rule. The device crate's tests drive the judge on the \
                 conformance fixture in both hosting modes, and each backend that declares the predicate keeps a permanent \
                 solo-versus-packed card test of its prompts (ADR-0013 amendment of 2026-12-18 on a packed speech prompt).",
            ),
            Self::SpeechNoNumberAdmitted => Some(
                "that a backend answers a patch with no number as such. The suite loads no speech model; what IS checked \
                 here is the host's admission of the answer. The device crate's tests drive the conformance fixture, \
                 which answers a row whose noise is not finite as no number, in both hosting modes, and each backend that \
                 declares the predicate holds its own answer by its tests (ADR-0013 amendment of 2026-12-18 on a speech \
                 row with no number).",
            ),
            Self::TowerWindowCutAdmitted => Some(
                "that a tower stops at a block's end and goes on with the rows of a window run whole. The suite loads no \
                 vision tower; what IS checked is the host's admission of the budget. The walk between two segments is \
                 `tenta_schedule::tower_walk`, held by its own tests, and each backend whose tower stops keeps a permanent \
                 cut-versus-whole card test (ADR-0013 amendment of 2026-12-23 on a tower pass cut).",
            ),
            Self::HoldDraftingIsAdmitted => Some(
                "that a held seat's records reach a waiting request and come back. The suite loads no model, so the word is \
                 refused for its seat before the backend is reached. What IS checked: that it follows the declaration, that \
                 the bridge carries it, and that nothing fences. The serving crate's tests hold when the host asks, and each \
                 backend that keeps such records holds the promise's figures with a seat held (ADR-0013 amendment of \
                 2026-12-26 on drafts that give way).",
            ),
            Self::HeldChunkRunIsLeftAlone => Some(
                "that a backend's held run and the words beside it leave each other's bits alone. The suite loads no \
                 model; what IS checked is the host's admission of the budget. The device crate's tests drive the judge on \
                 the conformance fixture, and each backend that stops a run keeps a permanent card test of it (ADR-0013 \
                 amendment of 2026-12-25 on a run held between its layers).",
            ),
            Self::WaitingRequestsAreAdmitted => Some(
                "that a promise granted beside waiting requests is one granted with none, and that a short one took nothing. The \
                 suite loads no model, so the word is refused before a pool is reached. What IS checked: the host's admission \
                 of the count, that the word answers a seat of no workspace alike with one and without, and that nothing \
                 fences. A backend that reads the count keeps a card test of both rules (ADR-0013 amendment of 2026-12-28 on \
                 the requests that wait).",
            ),
            Self::LetGoDraftingIsAdmitted => Some(
                "that a backend feeds its drafter nothing for a seat let go and breaks no chain for it. The suite loads \
                 no model, so the word is refused for its seat before the backend is reached. What IS checked: that it \
                 follows the declaration, that the bridge carries it, and that nothing fences. The serving crate's tests \
                 hold the host's call at the gate's let-go, and each backend that drafts holds its served texts with a \
                 seat let go to its own (ADR-0013 amendment of 2026-12-17 on a seat let go).",
            ),
            Self::ShapeLayerKindsAreAdmitted => Some(
                "that a backend cuts or prices a layer by its own kind. The suite loads no model; what IS checked is the \
                 host's admission of hostile layout blocks and that a sizing word asked for one is refused without a fence, \
                 which is the hosting mode's admission (the in-process adapter's or the worker bridge's), never the backend's. \
                 Each backend that loads a two-kind model (Gemma 4) holds its own pricing and its tensor group's per-layer \
                 cut to the block by its own tests (ADR-0013 amendment of 2026-12-06 on a shape's layer kinds).",
            ),
            Self::PromptChunkRunAnswersTheChunks => Some(
                "that each chunk of a run is, bit for bit, the `prefill_rows` call of that one chunk, and that a failure \
                 leaves the seat at the chunks written whole. The suite holds no seat; the device crate's own tests ask \
                 both of the fixture, and each backend that declares the predicate keeps a permanent card test of the run \
                 against one chunk a word (ADR-0013 amendment of 2026-12-04 on the prompt chunk run).",
            ),
            Self::TensorGraphAsyncAnswersTheRun => Some(
                "that the device ran the two calls at once, or that a backend's own seats hold every graph's bits in either \
                 set: the conformance graph has no seat-dependent arithmetic. Each backend that declares the group keeps a \
                 permanent solo-versus-in-flight test per model family (ADR-0013 amendment of 2026-12-01 on graph calls in \
                 flight).",
            ),
            Self::DiskDirectoryFollowsDeclaration => Some(
                "that a directory set on a real load is where the backend makes the load's own unnamed disk files, and \
                 that a second set or a set after the first write is refused. The suite loads no model, so the word asked \
                 of a load nobody began is refused for its ownership. What IS checked: that the word follows its \
                 declaration, that nothing fences, and the host's own admission of hostile directories. A set on a real \
                 load is asked of the device crate's fixture in both hosting modes (ADR-0013 amendment of 2026-11-22 on the \
                 disk directory).",
            ),
            Self::PrefixTransferAsyncFollowsDeclaration => Some(
                "that a move lands the image group 30 or 43 would have moved, that a poll advances it \
                 without another word seeing it, and that a cancelled or failed move is rolled back. \
                 The suite loads no model, so it holds no region, handle or seat, and the words asked \
                 against a context naming no workspace are refused for their ownership. What IS \
                 checked: that the group's presence follows the declaration (absent over the worker \
                 bridge), that nothing fences, and the host's own admission of hostile poll, collect \
                 and limits records. The moves themselves are asked of the fixture by the device \
                 crate's own tests and of each backend that declares the predicate (ADR-0013 \
                 amendment of 2026-11-17 on asynchronous prefix transfers).",
            ),
            Self::SpeculativeSamplingFollowsDeclaration => Some(
                "that a speculative record is the rejection-sampling verdict of the row the \
                 ordinary word would have answered and that a drafted record is the drafter's own \
                 candidates. The suite loads no model, so both words asked against a seat context \
                 naming no workspace are refused for their ownership. What IS checked: that the \
                 words follow the declaration, that nothing fences, and the host's own admission \
                 of hostile calls and answers. Every record against the one definition is asked \
                 of the fixture by the device crate's own tests in both hosting modes and of each \
                 backend that declares the predicate (ADR-0013 amendment of 2026-11-10 on speculative sampling).",
            ),
            Self::ChainedGreedyFollowsDeclaration => Some(
                "that a chained greedy step answers what the unchained step would. The suite loads \
                 no model, so every call is refused for its handle or its ticket before the \
                 backend is reached. What IS checked: that the group's presence follows the \
                 declaration, that each hostile call is refused and that nothing fences. The \
                 words' rules — a chained pair equal to two unchained steps, a third enqueue on a \
                 live seat `BUSY`, a previous pick without a live ticket `INVALID`, a ticket of \
                 the other collect word `INVALID` — are asked of loaded seats by \
                 `chained_greedy_check`, which the device crate calls against the fixture in both \
                 hosting modes (ADR-0013 amendment of 2026-11-06).",
            ),
            Self::TowerAttachmentFollowsDeclaration => Some(
                "that a paired text seat reads the tower seat's rows. The suite loads no model, so \
                 it holds no text model and no tower, and every call is refused for its handle or \
                 its shape before the backend is reached. What IS checked: that the group's \
                 presence follows the declaration, that each hostile call is refused and that \
                 nothing fences. The word's rules — a detach of nothing answered with no effect, a \
                 pairing answered on empty seats, the roles reversed refused, a pairing refused \
                 while a text seat holds positions (`attach-busy`) — are asked of loaded seats by \
                 `tower_attachment_check`, which a backend's own matrix calls against a text model \
                 and a tower it has loaded and the device crate calls against the fixture in both \
                 hosting modes; a tower seat holding a region and `tower-seats` are asked there \
                 with the fixture's own window shape (ADR-0065).",
            ),
            Self::AsyncStepFollowsDeclaration => Some(
                "that a ticket's answer is the synchronous word's. The suite loads no model, so it \
                 holds no workspace, no seat and no ticket, and every word asked against a seat or \
                 an executable nobody holds is refused for its ownership or as an unknown ticket. \
                 What IS checked: that the group's presence follows the declaration and that \
                 nothing fences. The word's rules — `enqueue_step_rows` plus `collect_step` bit \
                 for bit `step_rows`, a second word on a seat with a live ticket and a live ticket \
                 re-used refused, an unknown or collected ticket `INVALID`, a failed ticket \
                 answering the synchronous refusal — are asked of a loaded seat by \
                 `async_step_check`, which a backend's own matrix calls against a model it has \
                 loaded and the device crate calls against the fixture in both hosting modes \
                 (ADR-0064).",
            ),
            Self::SpeechSynthesisFollowsDeclaration => Some(
                "that a synthesised request writes the samples the voice's network computes from \
                 its ids, scales and seed, no more than `ids x max_frames_per_id x hop` of them, \
                 into the caller's storage. The suite loads no voice, so it holds no model, and \
                 both words asked against a model handle nobody holds are refused for their \
                 ownership. What IS checked: that the group's presence follows the declaration \
                 and that nothing fences. The call rules — an id outside the alphabet, a \
                 destination below the bound, a scale outside the voice's range, an answer of \
                 zero or above the bound fencing in both hosting modes — are asked of the fixture \
                 by the device crate's own tests, and a real voice's samples against the frozen \
                 reference by each backend on its card (TF-P02-082 evidence).",
            ),
            Self::SpeechWindowFollowsDeclaration => Some(
                "that an encoded window leaves its seat the cross keys and values the model's \
                 encoder computes from that window's frames alone, and that the decoder attends to \
                 them. The suite loads no model, so it holds no seat, and the three words asked \
                 against a seat context naming no workspace are refused for their ownership. What \
                 IS checked: that the group's presence follows the declaration, that nothing \
                 fences, and that the ABI 37 admission of the region's kind and the image window \
                 refuses every malformed flag word (rows without a width, a width without rows, \
                 several windows or image windows alone, an unknown bit, a grid that does not \
                 multiply to the frames) and admits a sound region of rows. The call rules — a \
                 window of the wrong size, a seat that already holds a \
                 region, an answer of zero or above the declared positions fencing in both hosting \
                 modes — are asked of the fixture by the device crate's own tests, and a real \
                 encoder's product against the reference's by each backend on its card \
                 (TF-P02-081 evidence).",
            ),
            Self::ComputePrecisionFollowsDeclaration => Some(
                "that a model computes what its effective plan says. The suite loads no model, so \
                 it holds no load and no seat, and both plan words asked against handles nobody \
                 holds are refused for their ownership. What IS checked: that the group's presence \
                 follows the declaration, that the device's capability rows are admitted, and that \
                 nothing fences. The plan rules — refused before a begin and after the first \
                 chunk, a second plan refused, a required role the backend does not compute \
                 refused with no effect, an unknown preferred role answered native, every answer \
                 a format its row computes, and a sealed model's effective plan one entry per \
                 row — are asked of a loaded model by `precision_plan_check`, which a backend's \
                 own matrix calls against a model it loads and the device crate calls against the \
                 fixture in both hosting modes. The working-set word beside a manifest (ABI 57) and \
                 its resident metadata (ABI 58) is asked of conformance manifests, which are no \
                 backend's model, so only its presence and the callee's refusals of a forged \
                 address and of metadata the manifest does not name are held, not the figure. \
                 Whether the arithmetic really runs in the answered \
                 format is the backend's own differential evidence.",
            ),
            Self::DeviceSpanFollowsDeclaration => Some(
                "that a spanned model runs its layers on the devices its stages name, or answers \
                 its unspanned logits. The suite loads no model, so it holds no load and no seat, \
                 and both words asked against handles nobody holds are refused for their \
                 ownership. What IS checked: that the group's presence follows the declaration and \
                 that nothing fences. The span rules — refused before a begin and after the first \
                 chunk, a first stage that is not the loading device, ranges that do not increase \
                 or do not cover the model, a device named twice; a legal span that seals, answers \
                 the unspanned model's row bit for bit and one ledger per stage whose weights sum \
                 to the model's — are asked of a loaded model by `device_span_check`, which a \
                 backend's own matrix calls against a model it loads on two of its devices and \
                 the device crate calls against the fixture in both hosting modes. Against the \
                 fixture the logits rule shows only that the span crosses the host intact: the \
                 fixture's arithmetic does not depend on where a layer lives.",
            ),
            Self::ModelStepRowsFollowsDeclaration => Some(
                "that a row holds this model's logits, and — this is the one a reader is likeliest \
                 to assume — that destinations which are not one row per step at one width are \
                 refused for their widths. The suite loads no model, so it holds no workspace and \
                 no seat, and a word asked against a seat nobody holds is refused for its \
                 ownership before any width is looked at. What IS checked: that the group's \
                 presence follows the declaration; that a word given destinations no width can \
                 pair to steps does not answer `Ok`, whatever refused it; and that neither answer \
                 fences the adapter. The width rule itself is the host's, made before a backend is \
                 reached, and it is witnessed where a workspace is held — \
                 `a_step_word_admits_one_destination_per_step_at_one_width` in the device crate and \
                 `a_step_word_refuses_destinations_that_are_not_one_row_each` in serving. Whether \
                 the words are the model's is a backend-specific test the backend author has to \
                 write, against a model they have loaded.",
            ),
        }
    }
}

impl fmt::Display for ConformanceCheck {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}

/// What a check found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckOutcome {
    /// The rule held.
    Held,
    /// The original observation needed to verify the rule is not retained by this caller.
    Unverified,
    /// The plugin broke the rule, and this is the refusal that says which one.
    Violated(RefusalCode),
    /// The plugin answered something the rule does not allow, and the boundary did not refuse it.
    /// This is the outcome that matters most: it means the plugin got away with something.
    Unrefused,
}

impl fmt::Display for CheckOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Held => formatter.write_str("held"),
            Self::Unverified => formatter.write_str("unverified"),
            Self::Violated(code) => write!(formatter, "violated({})", code.0),
            Self::Unrefused => formatter.write_str("unrefused"),
        }
    }
}

/// One row of a report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckResult {
    check: ConformanceCheck,
    outcome: CheckOutcome,
    /// A part of the check that does not apply to what the plugin implements, and why. It is
    /// neither held nor skipped: the report says so in its own line.
    not_applicable: Option<&'static str>,
}

impl CheckResult {
    #[must_use]
    pub const fn check(&self) -> ConformanceCheck {
        self.check
    }

    #[must_use]
    pub const fn outcome(&self) -> CheckOutcome {
        self.outcome
    }

    /// The part of this check that did not apply to the plugin, and why, if there is one. For
    /// check 27 on an `onnx-graph` v1 plugin it is the value-dependent negative.
    #[must_use]
    pub const fn not_applicable(&self) -> Option<&'static str> {
        self.not_applicable
    }
}

/// What the suite found, and where it ran.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConformanceReport {
    mode: HostingMode,
    results: Vec<CheckResult>,
}

impl ConformanceReport {
    #[must_use]
    pub const fn mode(&self) -> HostingMode {
        self.mode
    }

    #[must_use]
    pub fn results(&self) -> &[CheckResult] {
        &self.results
    }

    /// Whether every check held.
    #[must_use]
    pub fn all_held(&self) -> bool {
        self.results
            .iter()
            .all(|result| result.outcome == CheckOutcome::Held)
    }

    /// The outcomes alone, in order — what two hosting modes must agree on.
    ///
    /// The mode is deliberately not part of this: comparing reports including the mode would
    /// compare two things that are supposed to differ.
    #[must_use]
    pub fn outcomes(&self) -> Vec<(ConformanceCheck, CheckOutcome)> {
        self.results
            .iter()
            .map(|result| (result.check, result.outcome))
            .collect()
    }

    /// The report as a table, for the evidence artifact.
    ///
    /// Every check that has one carries its limit on the line after it, marked `not checked:`. A
    /// report that showed only `held` would be read as "the plugin is correct", and for
    /// [`ConformanceCheck::ExecutionCarriesBytesBothWays`] that is not what `held` means.
    #[must_use]
    pub fn render(&self) -> String {
        let mut text = String::new();
        for result in &self.results {
            text.push_str(&format!("{} {}\n", result.check, result.outcome));
            if let Some(reason) = result.not_applicable {
                text.push_str(&format!("  not applicable: {reason}\n"));
            }
            if let Some(limit) = result.check.not_checked() {
                text.push_str(&format!("  not checked: {limit}\n"));
            }
        }
        text
    }
}

/// The fixed inputs every run of the suite uses.
///
/// Fixed, and constructed the same way on both sides of the bridge: the worker process builds its
/// own copy rather than receiving one, so a difference between the two modes cannot come from the
/// inputs having travelled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConformanceWorld {
    pub physical_device: u64,
    pub security: SecurityEnvelope,
    pub expected_predicates: u128,
    /// The compliance scopes the fixture confirms, as the bitset that crosses.
    ///
    /// Checked beside the predicates because the field it lands in used to be a hard-coded zero:
    /// a plugin that reported nothing about compliance was indistinguishable from one that reported
    /// honestly, and nothing compared the two.
    pub expected_scopes: u32,
    /// The probes the plugin under test is expected to say it admitted, in the order it writes
    /// them. Empty for the conforming fixture, which admits none — and the suite checks that the
    /// backend *said* so rather than accepting a surface that answers nothing.
    pub expected_wrong_answer_probes: &'static [&'static str],
    pub dedupe_operation_kind: u32,
    pub plain_operation_kind: u32,
    pub durable_incarnations: [u64; 2],
}

impl ConformanceWorld {
    /// The one world the suite runs in.
    #[must_use]
    pub const fn fixed() -> Self {
        Self {
            physical_device: 7,
            security: SecurityEnvelope {
                security_context: 11,
                tenant: 23,
            },
            // The profile the conforming fixture declares: memory-and-copy, core-inference,
            // durable attempt query, state binding, state tiering and a persistent tier — bits
            // zero to three, five and six of `CAPABILITY_PREDICATES` — plus the memory caps and the
            // dedupe level, bits ten and eleven, which are the second half of chapter 34's one
            // remaining compound presence condition and the level that makes the deduplicated
            // dispatch mandatory, and model artifact loading, bit twelve. Not state encoding, not
            // batch mutation, not managed graph, not distributed. The number is checked against
            // what the plugin reports, so a plugin that declares more than it was registered with
            // is caught here.
            //
            // It was `0b1_1100_0110_1111` until ABI version 5: the event caps sat between the two,
            // gating the queues/events group and nothing else, and chapter 34's condition it
            // encoded has been corrected to `MemoryAndCopy` alone.
            // Bit fourteen is the ADR-0034 Stage 2 model-execution-state predicate. It is declared
            // beside bit twelve because group 15's presence condition is `WhenAllDeclared` over the
            // pair: a backend cannot own a seat in a workspace it cannot load a model into. Bit
            // thirteen, the identity group, stays undeclared — which is what four readers assert.
            // Bit fifteen is the ADR-0037 serving-support predicate, declared beside bits twelve
            // and fourteen because group 16's presence is `WhenAllDeclared` over all three.
            // Bit sixteen is the ADR-0038 step word, and bit seventeen the ADR-0039 placement
            // capabilities, declared alone because group 18's presence is that one predicate.
            // Bit eighteen is the ADR-0040 weight streaming, beside bit twelve because group 19's
            // presence is `WhenAllDeclared` over the pair.
            // Bit nineteen is the ADR-0043 encode word, declared beside bits twelve and fourteen
            // because group 20's presence is `WhenAllDeclared` over all three.
            // Bit twenty is the ADR-0045 tensor graph, beside bit twelve because group 21's
            // presence is `WhenAllDeclared` over the pair.
            // Bit twenty-one is ABI 19's mean-pooling output of the encode word, declared beside
            // bit nineteen: the fixture answers every output code the word names.
            // Bits twenty-two and twenty-three are ABI 20's speculative verification and its
            // drafting, declared beside bits twelve and fourteen because group 22's presence is
            // `WhenAllDeclared` over all three: the fixture verifies and drafts.
            // Bit twenty-four is ABI 21's device span, declared beside bits twelve and fourteen
            // for the same reason: the fixture spans a model across devices it has open.
            // Bit twenty-five is ABI 22's compute-precision plan, declared beside bits twelve and
            // fourteen for the same reason: the fixture answers a plan on a load.
            // Bit twenty-six is ABI 23's tensor span, declared beside bits twelve, fourteen and
            // twenty-four because group 25's presence is `WhenAllDeclared` over all four: the
            // fixture runs a model as a group of devices it has open.
            // Bit twenty-seven is ABI 24's tensor composition, declared beside the four group 25
            // needs for the same reason: the fixture answers what a sealed model is composed as.
            // Bit twenty-eight is ABI 25's tensor exchange, declared beside the five group 26
            // needs for the same reason: the fixture joins a group composed across instances.
            // Bit twenty-nine is ABI 26's cache sharing, declared beside bits twelve and fourteen
            // because group 28's presence is `WhenAllDeclared` over the three: the fixture
            // publishes, attaches and drops prefix handles.
            // Bit thirty is ABI 27's recurrent snapshots, declared beside the three group 28 needs
            // for the same reason: the fixture answers a snapshot store's shape.
            // Bit thirty-one, the last of the old `u32` mask, is ABI 28's prefix transfer, declared
            // beside the three group 28 needs for the same reason: the fixture exports and imports
            // images.
            // Bit thirty-two, the first of ABI 30's `u64` mask, is batched prefill, declared beside
            // bits twelve and fourteen because group 31's presence is `WhenAllDeclared` over the
            // three: the fixture runs the chunks of several seats in one call.
            // Bit sixty-four, the first of ABI 87's second word, is speech patches, declared beside bits twelve, fourteen
            // and forty because group 51's presence is `WhenAllDeclared` over the four: the fixture streams a
            // deterministic patch a step, a pure function of its seat's prompt, the patch index and the row's noise.
            expected_predicates:
                0b1_1110_1110_1101_0100_1111_1111_1111_1111_1111_1111_1111_1111_1101_1100_0110_1111,
            // Bit thirty-three is ABI 31's speech window, declared beside bits twelve and fourteen
            // because group 32's presence is `WhenAllDeclared` over the three: the fixture runs a
            // deterministic encoder and cross-attends to its product.
            // Bit thirty-four is ABI 32's greedy rows, declared beside bits twelve and fourteen
            // because group 33's presence is `WhenAllDeclared` over the three: the fixture answers
            // a flagged entry's pick of the row it would have written.
            // Bit thirty-five is ABI 33's greedy verify, declared beside bits twelve, fourteen,
            // twenty-two and thirty-four: the fixture answers a flagged run's picks.
            // Bit thirty-seven is ABI 36's async step, declared beside bits twelve and fourteen
            // because group 35's presence is `WhenAllDeclared` over the three: the fixture accepts
            // a step under a ticket and answers it at the collect.
            // Bit thirty-nine is ABI 39's shared graph weights, declared beside the tensor graph
            // because group 37's presence is `WhenAllDeclared` over the pair: the fixture shares
            // the arena of a sealed graph model with a load that has written nothing.
            // Bit thirty-eight is ABI 38's tower attachment, declared beside bits twelve, fourteen
            // and thirty-three because group 36's presence is `WhenAllDeclared` over the four: the
            // fixture pairs a tower model with a text model and keeps the pairing.
            // Bit thirty-six is ABI 35's speech synthesis, declared beside bit twelve because group
            // 34's presence is `WhenAllDeclared` over the pair: the fixture speaks a deterministic
            // voice.
            // Bit forty-four is ABI 45's sampled rows, declared beside bits twelve, fourteen,
            // thirty-four and thirty-five because group 42's presence is `WhenAllDeclared` over the
            // five: the fixture answers a step's or a run's row, greedy pick or sampled pick.
            // Bit forty-five is ABI 46's speculative sampling, declared beside bits forty-four,
            // twenty-two and twenty-three: the fixture judges a drawn draft by rejection sampling.
            // Bit forty-six is ABI 47's unit tiers, declared beside bit eighteen: the fixture
            // answers a unit plan, takes a load's unit homes and reports a seat's unit tiers.
            // Bit forty-seven is ABI 49's seat image, declared beside bits twelve, fourteen, forty
            // and thirty-one because group 43's presence is `WhenAllDeclared` over the five: the
            // fixture exports a seat's range in windows and imports it into an acquired seat.
            // Bit fifty is ABI 54's asynchronous prefix transfers, declared beside bits twelve,
            // fourteen and thirty-one because group 44's presence is `WhenAllDeclared` over the four:
            // the fixture moves a whole image over registered regions at the enqueue.
            // Bit fifty-four is ABI 66's disk directory, declared beside bit twelve because group 46's presence is
            // `WhenAllDeclared` over the pair: the fixture keeps the directory a load was set.
            // Bit fifty-seven is ABI 70's chained sampled picks, declared beside bits forty-three and forty-four: the
            // fixture answers a chained step's greedy or sampled pick over its synchronous step.
            // Bit fifty-eight is ABI 71's soft-cap in the picks, declared beside bit forty-four: the fixture draws by
            // `SampledPickRepr::of_row`, which reads a capped row.
            // Bit fifty-nine is ABI 72's prompt chunk run, declared beside bit thirty-two: the fixture writes a seat's
            // consecutive chunks as its `prefill_rows` would, one after another, stopping at the first that fails.
            // Bit sixty-one is ABI 76's lent regions, declared beside bit fifty: the fixture lends zeroed heap pages of
            // its own and frees them at their unregister.
            // Bit sixty-two is ABI 78's step side rows, declared beside bit sixteen: the fixture keeps the payload a
            // workspace staged last, whole, and reads no side rows of its own.
            // Bit sixty-three is ABI 79's side rows behind a chained call, declared beside bits sixty-two and forty-four:
            // the fixture runs a chained call at its enqueue and keeps the payload staged behind a live ticket.
            // Discovery, memory-and-copy and some core-inference profile: bits zero, one and three
            // of `ComplianceScopeFlags`.
            expected_scopes: 0b0000_1011,
            expected_wrong_answer_probes: &[],
            dedupe_operation_kind: 1,
            plain_operation_kind: 2,
            durable_incarnations: [41, 42],
        }
    }

    #[must_use]
    pub fn create_info(&self, generation: u32) -> BackendCreateInfo {
        BackendCreateInfo {
            struct_size: std::mem::size_of::<BackendCreateInfo>(),
            abi_version: PLUGIN_ABI_VERSION,
            generation,
            security: self.security,
        }
    }
}

fn hash_of(seed: u8) -> ContentHashRepr {
    let mut digest = [0_u8; 32];
    let mut index = 0;
    while index < digest.len() {
        if let Some(slot) = digest.get_mut(index) {
            *slot = seed.wrapping_add(index as u8);
        }
        index += 1;
    }
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    let name = b"plugin-conformance";
    if let Some(slot) = schema_name.get_mut(..name.len()) {
        slot.copy_from_slice(name);
    }
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: 1,
        schema_name_len: name.len() as u32,
    }
}

fn profile(seed: u8) -> ProfileRefRepr {
    ProfileRefRepr::new("kv-in-use", 1, hash_of(seed), hash_of(seed.wrapping_add(1))).unwrap_or(
        ProfileRefRepr {
            name: [0; 32],
            name_len: 0,
            version: 1,
            body_hash: hash_of(seed),
            schema_ref: hash_of(seed),
        },
    )
}

/// The suite's own fixtures, exposed so a test can take the same call the suite takes and look at
/// the refusal itself rather than at the report line about it.
#[must_use]
pub fn requirement_for(seed: u8) -> StateRepresentationRequirementRepr {
    requirement(seed)
}

/// The content address the suite's region is compiled from, exposed for the same reason.
#[must_use]
pub fn region_address() -> ContentHashRepr {
    hash_of(1)
}

/// A bind that carries no exact requirement, exposed for the same reason.
#[must_use]
pub fn bind_info(world: &ConformanceWorld) -> BindInfoRepr {
    BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile(5),
        carries_exact_requirement: 0,
        security: world.security,
        allocations: SliceRepr::empty(),
    }
}

/// The suite's submit identity, for the same reason.
#[must_use]
pub fn identity_for(world: &ConformanceWorld, intent: u64) -> BackendSubmitIdentity {
    identity(world, intent)
}

fn requirement(seed: u8) -> StateRepresentationRequirementRepr {
    StateRepresentationRequirementRepr {
        struct_size: std::mem::size_of::<StateRepresentationRequirementRepr>(),
        is_exact: 1,
        error_contract: 1,
        phase: 1,
        layout_class: 1,
        memory_space: 1,
        tier: 0,
        profile: profile(seed),
    }
}

fn identity(world: &ConformanceWorld, intent: u64) -> BackendSubmitIdentity {
    BackendSubmitIdentity {
        struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
        submission_intent: intent,
        snapshot_hash: hash_of(9),
        attempt: OperationAttemptKeyRepr {
            operation_kind: world.dedupe_operation_kind,
            sequence: 1,
            incarnation: 1,
            recovery_domain: 1,
            portable_identity: hash_of(3),
        },
        state_read_lease_ids: SliceRepr::empty(),
        security: world.security,
    }
}

/// The payload the execution-I/O check moves. Not all zeros and not a constant byte: a buffer that
/// was never written would compare equal to either.
const IO_PAYLOAD: [u8; 8] = [0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77, 0x88];

/// What the output allocation is stamped with, through the ABI, before the execute runs.
///
/// The "the output region was written" property used to be `produced == [0; 8]`, justified by the
/// comment *"the allocation started zeroed"*. **Nothing in this ABI requires `alloc` to zero.** That
/// is a property of `plugin/fixture.rs` and of nothing else, so a backend whose allocator hands back
/// recycled memory — which is what a real allocator does — passed or failed that property for
/// reasons unrelated to whether it wrote anything (`PANEL-device-executor.md`, P-S1: `execute`
/// writing nothing plus an `alloc` returning `0xAA` was reported `held` in both hosting modes).
///
/// A stamp the suite writes itself needs no rule about allocation: `copy_from_host` followed by
/// `copy_to_host` is the same round trip property one already establishes, so after the stamp the
/// suite *knows* what is in the region, whatever the allocator did.
///
/// Distinct from [`IO_PAYLOAD`], so an execute that copies its input still moves the bytes off the
/// stamp. What this check does **not** see is an under-write *inside* the declared window: property
/// two asks whether the window differs from the stamp somewhere, so a plugin writing one of eight
/// declared bytes is still `held` — the same limit [`ConformanceCheck::not_checked`] states for a
/// copying execute.
const OUTPUT_STAMP: [u8; 8] = [0xA5, 0x5A, 0xC3, 0x3C, 0x0F, 0xF0, 0x69, 0x96];

/// How far past the declared output window the check stamps and re-reads.
///
/// The output allocation is `IO_PAYLOAD.len() + OUTPUT_GUARD_BYTES` long and the execute is given a
/// write window over the first `IO_PAYLOAD.len()` bytes only. What the guard holds afterwards is
/// what the plugin was *not* given room for: `confirm_outputs` bounds the reported count, and this
/// bounds the actual write.
const OUTPUT_GUARD_BYTES: usize = 8;

/// Moves bytes in, runs an execute over them, and reads bytes back — all through the ABI.
///
/// Three properties, and one that is deliberately absent.
///
/// 1. **Memory is memory.** What `copy_from_host` wrote is what `copy_to_host` reads.
/// 2. **The declared output window was written.** The suite stamps the whole output allocation with
///    [`OUTPUT_STAMP`] through the ABI first, so this rests on property one rather than on any rule
///    about what `alloc` returns — there is no such rule.
/// 3. **Only the declared output window was written.** The allocation is longer than the window the
///    execute is given, and the tail must still hold the stamp.
///
/// Absent: **that the executable computed anything.** See [`ConformanceCheck::not_checked`]. The
/// region is compiled from a content address whose semantics the ABI does not define, so a plugin
/// whose execute copies input to output cannot be told apart from one that transforms it. The
/// fixture test `an_execution_is_given_bytes_and_answers_with_bytes_in_both_modes` can tell, because
/// it imports `fixture::transform` and knows the answer; a foreign backend author has to write the
/// equivalent against their own region, and this suite says so in its report rather than leaving
/// them to assume `held` means more than it does.
fn execution_carries_bytes(
    adapter: &mut dyn BackendAdapter,
    device: crate::plugin::repr::DeviceHandle,
    executable: crate::plugin::repr::ExecutableHandle,
    world: &ConformanceWorld,
) -> CheckOutcome {
    const STAMPED: usize = IO_PAYLOAD.len() + OUTPUT_GUARD_BYTES;
    let length = IO_PAYLOAD.len() as u64;
    let (input, output) = match (
        adapter.alloc(device, length),
        adapter.alloc(device, STAMPED as u64),
    ) {
        (Ok(input), Ok(output)) => (input, output),
        (Err(refusal), _) | (_, Err(refusal)) => return CheckOutcome::Violated(refusal.code()),
    };

    let mut readback = [0_u8; IO_PAYLOAD.len()];
    let outcome = (|| -> PluginResult<CheckOutcome> {
        let event = adapter.copy_from_host(device, input, 0, &IO_PAYLOAD)?;
        adapter.wait_event(event, u64::MAX)?;
        // Property one: what was written is what is there. A `copy_from_host` that answered `Ok`
        // and moved nothing is caught here and nowhere else.
        let event = adapter.copy_to_host(device, input, 0, &mut readback)?;
        adapter.wait_event(event, u64::MAX)?;
        if readback != IO_PAYLOAD {
            return Ok(CheckOutcome::Unrefused);
        }

        // The stamp, and the proof that the stamp landed. Whatever the allocator returned, the
        // output allocation now holds a value this suite chose and has read back.
        let mut stamp = [0_u8; STAMPED];
        for (slot, byte) in stamp.iter_mut().zip(OUTPUT_STAMP.iter().cycle()) {
            *slot = *byte;
        }
        let event = adapter.copy_from_host(device, output, 0, &stamp)?;
        adapter.wait_event(event, u64::MAX)?;
        let mut stamped = [0_u8; STAMPED];
        let event = adapter.copy_to_host(device, output, 0, &mut stamped)?;
        adapter.wait_event(event, u64::MAX)?;
        if stamped != stamp {
            return Ok(CheckOutcome::Unrefused);
        }

        let inputs = [ExecutionBufferRepr::new(
            input,
            0,
            length,
            0,
            ExecutionBufferRepr::ACCESS_READ,
        )];
        let outputs = [ExecutionBufferRepr::new(
            output,
            0,
            length,
            1,
            ExecutionBufferRepr::ACCESS_WRITE,
        )];
        let preconditions = [requirement(2)];
        let contracts = [hash_of(4)];
        let info = ExecuteInfoRepr {
            struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
            identity: identity(world, 300),
            exact_preconditions: SliceRepr::empty(),
            publication_contracts: SliceRepr::empty(),
            inputs: SliceRepr::empty(),
            outputs: SliceRepr::empty(),
        };
        let result = adapter.execute(
            executable,
            &info,
            &preconditions,
            &contracts,
            &[],
            ExecutionBuffers::new(&inputs, &outputs),
        )?;
        adapter.wait_event(result.event, u64::MAX)?;
        if result.output_bytes_written != length {
            return Ok(CheckOutcome::Unrefused);
        }
        let mut produced = [0_u8; STAMPED];
        let event = adapter.copy_to_host(device, output, 0, &mut produced)?;
        adapter.wait_event(event, u64::MAX)?;
        // Property two: the declared output window was written. It held the stamp and now it does
        // not, and both halves of that sentence were established through the ABI.
        let Some(window) = produced.get(..IO_PAYLOAD.len()) else {
            return Ok(CheckOutcome::Unrefused);
        };
        if window == stamp.get(..IO_PAYLOAD.len()).unwrap_or_default() {
            return Ok(CheckOutcome::Unrefused);
        }
        // Property three: nothing past the declared window was written. The execute was given a
        // write buffer over `[0, length)` of this allocation and no more.
        let Some(guard) = produced.get(IO_PAYLOAD.len()..) else {
            return Ok(CheckOutcome::Unrefused);
        };
        if guard != stamp.get(IO_PAYLOAD.len()..).unwrap_or_default() {
            return Ok(CheckOutcome::Unrefused);
        }
        Ok(CheckOutcome::Held)
    })();

    // The allocations are released whichever way the check went; a suite that leaked them would
    // make the next run's numbers depend on this one's.
    let released = adapter
        .free(device, input)
        .and(adapter.free(device, output));
    match (outcome, released) {
        (Ok(outcome), Ok(())) => outcome,
        (Err(refusal), _) | (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// The digest of a set of preconditions, as the core computes it.
///
/// The plugin echoes what it applied and this is what it is compared against, so the function is
/// here — in the suite — rather than being taken from the plugin's answer.
#[must_use]
pub fn precondition_digest(
    preconditions: &[StateRepresentationRequirementRepr],
) -> ContentHashRepr {
    let mut digest = [0_u8; 32];
    for (index, requirement) in preconditions.iter().enumerate() {
        let slot = index % digest.len();
        let contribution = requirement
            .profile
            .body_hash
            .digest
            .get(slot)
            .copied()
            .unwrap_or(0);
        if let Some(byte) = digest.get_mut(slot) {
            *byte = byte
                .wrapping_add(contribution)
                .wrapping_add(requirement.is_exact as u8);
        }
    }
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    let name = b"plugin-preconditions";
    if let Some(slot) = schema_name.get_mut(..name.len()) {
        slot.copy_from_slice(name);
    }
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: 1,
        schema_name_len: name.len() as u32,
    }
}

fn expect_refusal(answer: PluginResult<()>, expected: RefusalCode) -> CheckOutcome {
    match answer {
        Ok(()) => CheckOutcome::Unrefused,
        Err(refusal) if refusal.code() == expected => CheckOutcome::Held,
        Err(refusal) => CheckOutcome::Violated(refusal.code()),
    }
}

/// The outcome of check 20 (`opened-device-identity-follows-declaration`).
///
/// `declared` is bit 13 of the world's expected predicates and `fenced` is
/// [`BackendAdapter::terminally_fenced`] read after the call. Undeclared, only the host's own
/// undeclared-capability refusal `(8, UNSUPPORTED)` holds. Declared, an admitted report or the
/// no-identity refusal `(12, INVALID)` holds; `(10, UNSUPPORTED)` is the late-unsupported violation.
/// Any answer with a fence violates the rule: an ordinary answer never fences.
pub(super) fn identity_follows_declaration(
    declared: bool,
    answer: &PluginResult<OpenedDeviceIdentityReport>,
    fenced: bool,
) -> CheckOutcome {
    match (declared, answer) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (true, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (true, Ok(_)) => CheckOutcome::Held,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Err(refusal))
            if refusal.code() == RefusalCode::PLUGIN_REFUSED
                && refusal.status() == crate::plugin::status::Status::INVALID =>
        {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

fn expect_ok(answer: PluginResult<()>) -> CheckOutcome {
    match answer {
        Ok(()) => CheckOutcome::Held,
        Err(refusal) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **What check 21 admits, stated as a value.**
///
/// Undeclared, the host refuses the call as an undeclared capability and the plugin is never
/// reached. Declared, the group is reachable and the backend answers for itself — and because the
/// suite holds no workspace, the honest answer is a refusal naming the handle rather than a
/// capacity. What is not admitted either way is a fence: a presence check that fenced the adapter
/// would take every later check with it.
pub(super) fn model_execution_state_follows_declaration(
    declared: bool,
    answer: &PluginResult<(SeatCapacityRepr, PlacementReportRepr)>,
    fenced: bool,
) -> CheckOutcome {
    match (declared, answer) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (true, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        // an answered report's figures hold their rules (ABI 61's store, ABI 62's leaving), whatever admitted it
        (true, Ok((_, placement)))
            if placement.store_free > placement.store_blocks
                || placement.leaving > placement.blocks =>
        {
            CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER)
        }
        (true, Ok(_)) => CheckOutcome::Held,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::INVALID => {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **What check 22 admits**, in check 21's terms: undeclared, the host refuses the call as an
/// undeclared capability; declared, the backend answers for itself, and with no workspace the
/// honest answer is the host's refusal of the handle. Never a fence.
pub(super) fn serving_support_follows_declaration(
    declared: bool,
    answer: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    match (declared, answer) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (true, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (true, Ok(_)) => CheckOutcome::Held,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::INVALID => {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **What check 23 admits** (ADR-0038), in check 22's terms, with one rule of its own.
///
/// `declared` is the three predicates; `answer` is the word asked against a seat context naming no
/// workspace, which the host refuses `INVALID` for its handle; `malformed` is the same word asked
/// with destinations that are not one row each, which must not be answered `Ok` whatever the
/// declaration says, because a transport that answered it would be writing one row into another
/// row's words. Never a fence.
///
/// **What `malformed` establishes, exactly.** That the word did not answer, not that it was refused
/// for its widths: this suite holds no workspace, so through the host arms the ownership refusal
/// comes first and the width rule is never reached. The width rule is the host's and is witnessed
/// where a workspace is held; [`ConformanceCheck::not_checked`] says so to the backend author.
/// The arm still holds a transport that does not go through the host — the trait is implemented by
/// more than the two adapters — and `the_step_word_check_refuses_a_transport_that_admits_ragged_destinations`
/// is where it is held.
pub(super) fn model_step_rows_follows_declaration(
    declared: bool,
    answer: &PluginResult<u64>,
    malformed: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    if malformed.is_ok() {
        return CheckOutcome::Unrefused;
    }
    match (declared, answer) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (true, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (true, Ok(_)) => CheckOutcome::Held,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::INVALID => {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **What check 26 admits** (ADR-0043), in check 23's terms: `answer` is the word asked against a
/// seat context naming no workspace, and `malformed` the same word asked with fewer destinations
/// than inputs, which must not be answered `Ok` whatever the declaration says. Never a fence.
///
/// **ABI 19:** `mean` is the same word asked for the mean-pooling output code. A plugin that does
/// not declare `model-encode-mean` (or not the word itself) never answers it `Ok`. One that declares
/// the word but not the code refuses the code `UNSUPPORTED` **before any work** (ADR-0043's ABI 19
/// amendment, point 2) — before it reads the seat, so the seat the suite names, which holds no
/// workspace, cannot stand in front of it — and that refusal, and only that one, is held. One that
/// declares both is held to the word's own rule.
pub(super) fn model_encode_follows_declaration(
    declared: bool,
    mean_declared: bool,
    answer: &PluginResult<u64>,
    mean: &PluginResult<u64>,
    malformed: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    if mean.is_ok() && !(declared && mean_declared) {
        return CheckOutcome::Unrefused;
    }
    match model_step_rows_follows_declaration(declared, answer, malformed, fenced) {
        CheckOutcome::Held if declared && !mean_declared => match mean {
            Err(refusal) if refusal.status() == crate::plugin::status::Status::UNSUPPORTED => {
                CheckOutcome::Held
            }
            // The host refused the seat before the plugin was reached — the suite loads no model,
            // so its seat names no workspace — and the plugin was asked nothing. Its own refusal is
            // witnessed against a loaded model's empty seat by
            // `a_plugin_refuses_an_undeclared_output_code_unsupported_on_an_empty_seat`.
            Err(PluginRefusal::MalformedBuffer { .. }) => CheckOutcome::Held,
            // The plugin answered something else: it looked at more than the code first.
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
            Ok(_) => CheckOutcome::Unrefused,
        },
        CheckOutcome::Held => {
            model_step_rows_follows_declaration(declared, mean, malformed, fenced)
        }
        other => other,
    }
}

/// **Check 26 asked of one device's executable and seat** (ADR-0043, ABI 19 and 68), the way a backend's
/// own matrix asks it — as [`placement_capabilities_check`] is check 24's. One input against
/// `seat`, the same input for the mean-pooling code and for the first-position code (each held to
/// its own predicate by the same rule), and two inputs with one destination; the three
/// answers and whether the adapter is fenced afterwards are classified by
/// [`model_encode_follows_declaration`] against `expected_predicates`. The suite asks it beside
/// check 23 against a seat naming no workspace; a backend's matrix may ask it against a loaded
/// model's seat. Never a fence of its own.
pub fn model_encode_check<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    expected_predicates: u128,
) -> CheckOutcome {
    let tokens = [1_u32, 2, 3];
    let ask = |adapter: &mut A, output, pair: bool| {
        let input = crate::plugin::repr::EncodeInput {
            tokens: &tokens,
            output,
        };
        let mut row = [0.0_f32; 4];
        let mut one: [&mut [f32]; 1] = [&mut row];
        if pair {
            adapter.encode(executable, seat, &[input, input], &mut one)
        } else {
            adapter.encode(executable, seat, &[input], &mut one)
        }
    };
    let answer = ask(adapter, crate::plugin::repr::EncodeOutput::Hidden, false);
    let mean = ask(
        adapter,
        crate::plugin::repr::EncodeOutput::MeanHidden,
        false,
    );
    let first = ask(
        adapter,
        crate::plugin::repr::EncodeOutput::FirstHidden,
        false,
    );
    let malformed = ask(adapter, crate::plugin::repr::EncodeOutput::Hidden, true);
    let fenced = adapter.terminally_fenced();
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::ModelEncode.bit());
    let declared = expected_predicates & mask == mask;
    // ABI 68: the first position's code is held to the mean's rule, under its own predicate.
    match model_encode_follows_declaration(
        declared,
        expected_predicates & (1 << CapabilityPredicate::ModelEncodeMean.bit()) != 0,
        &answer,
        &mean,
        &malformed,
        fenced,
    ) {
        CheckOutcome::Held => model_encode_follows_declaration(
            declared,
            expected_predicates & (1 << CapabilityPredicate::ModelEncodeFirst.bit()) != 0,
            &answer,
            &first,
            &malformed,
            fenced,
        ),
        other => other,
    }
}

/// **What check 28 admits** (ABI 20), in check 23's terms.
///
/// `declared` is the group's three predicates and `draft_declared` adds `speculative-draft`.
/// `verify` and `commit` are the two mandatory words asked against a seat context naming no
/// workspace; `malformed` is a verify with fewer destinations than tokens, never answered `Ok`;
/// `draft` is the drafting word against the same seat. Undeclared, the host's undeclared-capability
/// refusal is the only admissible answer to the mandatory words; declared, the host's refusal of
/// the handle. `draft` is never answered `Ok` against no workspace, and is held to the mandatory
/// words' rule when drafting is declared. Never a fence.
pub(super) fn speculative_verify_follows_declaration(
    declared: bool,
    draft_declared: bool,
    verify: &PluginResult<u64>,
    malformed: &PluginResult<u64>,
    commit: &PluginResult<u64>,
    draft: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    if draft.is_ok() {
        return CheckOutcome::Unrefused;
    }
    match model_step_rows_follows_declaration(declared, verify, malformed, fenced) {
        CheckOutcome::Held => {}
        other => return other,
    }
    match serving_support_follows_declaration(declared, commit, fenced) {
        CheckOutcome::Held => {}
        other => return other,
    }
    if draft_declared {
        return serving_support_follows_declaration(true, draft, fenced);
    }
    match draft {
        Err(refusal) if fenced => CheckOutcome::Violated(refusal.code()),
        _ => CheckOutcome::Held,
    }
}

/// The bit patterns of a row, so two rows compare by value and not by float equality.
fn row_bits(row: &[f32]) -> Vec<u32> {
    row.iter().map(|word| word.to_bits()).collect()
}

/// **The speculative-verification rules asked of a loaded seat (ABI 20).**
///
/// `seat` names a sealed model's workspace and slot, holds no positions and has `executable` bound
/// to its pair; `width` is one row of the model's logits, as `step_rows` writes it. `drafter`, when
/// given, is a second sealed model's context (`slot == 0`) to draft with. The check reserves the
/// seat, steps two prompt tokens, and then holds the backend to the group's contract:
///
/// - every row `verify_rows` answers is bit for bit the row a single `step_rows` of that token at
///   that position answers afterwards;
/// - while the verify is pending, a step and a second verify on the seat are refused `BUSY`;
/// - `commit_verified` answers the one seat committed, refuses a `kept` past the verified count,
///   and leaves the seat holding exactly `first_position + kept` positions — a verify at that
///   position is answered and one a position later is not;
/// - with `speculative-draft` and a drafter, `draft` answers the same proposals twice, leaves the
///   target seat where it was, and is refused once the drafter is detached; without it, `draft` is
///   never answered.
///
/// The seat is truncated to nothing afterwards. Undeclared, the verify word must not answer.
pub fn speculative_verify_check<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    drafter: Option<&SeatContextRepr>,
    width: usize,
    expected_predicates: u128,
) -> CheckOutcome {
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::SpeculativeVerify.bit());
    let declared = expected_predicates & mask == mask;
    let draft_declared =
        declared && expected_predicates & (1 << CapabilityPredicate::SpeculativeDraft.bit()) != 0;
    let outcome = if declared {
        speculative_verify_rules(adapter, executable, seat, drafter, width, draft_declared)
    } else {
        let mut row = vec![0.0_f32; width.max(1)];
        let mut rows: [&mut [f32]; 1] = [&mut row];
        let run = crate::plugin::repr::VerifyRunInput {
            slot: seat.slot,
            first_position: 0,
            tokens: &[1],
        };
        match adapter.verify_rows(executable, seat, &[run], &mut rows) {
            Ok(_) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// **The rules of the asynchronous-step group, asked of two loaded seats (ABI 36, ADR-0064).**
///
/// `seat` and `other` are two seats of one bound workspace, both empty, and `executable` is bound to
/// the pair. Declared, over a deterministic plan of rounds:
///
/// - `enqueue_step_rows` plus `collect_step` answers the rows, the presence bytes and the count
///   `step_rows` of the same steps answers, bit for bit (the seats are truncated back between the
///   two so both start from one state);
/// - while a ticket is live, a second enqueue on its seat, a ticket number in use, a synchronous
///   step and a truncate are each refused, the first and the last `BUSY` and the ticket number
///   `INVALID`, and an observation word still answers;
/// - a collect given the wrong number of destinations is refused and leaves the ticket live;
/// - a collected ticket is gone: a second collect and a poll are `INVALID`.
///
/// The seats are truncated to nothing afterwards. Undeclared, the group's words must not answer.
pub fn async_step_check<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    other: &SeatContextRepr,
    width: usize,
    expected_predicates: u128,
) -> CheckOutcome {
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::AsyncStep.bit());
    let declared = expected_predicates & mask == mask;
    let outcome = if declared {
        async_step_rules(adapter, executable, seat, other, width)
    } else {
        let step = crate::plugin::repr::BatchedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
            slot: seat.slot,
            token: 1,
            position: 0,
        };
        match adapter.enqueue_step_rows(executable, seat, &[step], 1) {
            Ok(()) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// The rules of [`async_step_check`] for a declared group.
fn async_step_rules<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    other: &SeatContextRepr,
    width: usize,
) -> CheckOutcome {
    use crate::plugin::repr::{BatchedStepRepr, STEP_STATE_FAILED};
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let step = |slot: u32, token: u32, position: u64| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token,
        position,
    };
    for target in [seat, other] {
        match adapter.reserve_seat(target, 64) {
            Ok(reservation) if reservation.granted == 1 => {}
            Ok(_) => return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER),
            Err(refusal) => return violated(refusal),
        }
    }
    // A deterministic plan: a xorshift stream of tokens, one or two steps a round.
    let mut random = 0x9e37_79b9_7f4a_7c15_u64;
    let mut next = move || {
        random ^= random << 13;
        random ^= random >> 7;
        random ^= random << 17;
        random
    };
    for round in 0_u64..8 {
        let first = step(seat.slot, (next() % 997) as u32 + 1, round);
        let second = step(other.slot, (next() % 997) as u32 + 1, round);
        let steps: Vec<BatchedStepRepr> = if next() % 2 == 0 {
            vec![first, second]
        } else {
            vec![first]
        };
        // The synchronous reference.
        let mut reference = vec![vec![0.0_f32; width]; steps.len()];
        let mut reference_presence = vec![0_u8; steps.len()];
        let reference_count = {
            let mut rows: Vec<&mut [f32]> = reference.iter_mut().map(Vec::as_mut_slice).collect();
            match adapter.step_rows(executable, seat, &steps, &mut rows, &mut reference_presence) {
                Ok(count) => count,
                Err(refusal) => return violated(refusal),
            }
        };
        for target in [seat, other] {
            if let Err(refusal) = adapter.truncate_seat(target, round) {
                return violated(refusal);
            }
        }
        // The same steps under a ticket.
        let ticket = 1_000 + round;
        if let Err(refusal) = adapter.enqueue_step_rows(executable, seat, &steps, ticket) {
            return violated(refusal);
        }
        // While the ticket is live.
        let busy = refused_busy(&adapter.enqueue_step_rows(executable, seat, &steps, ticket + 500));
        let reused = matches!(
            adapter.enqueue_step_rows(executable, seat, &steps, ticket),
            Err(ref refusal) if refusal.status() == crate::plugin::status::Status::INVALID
        );
        let mut scratch = vec![vec![0.0_f32; width]; steps.len()];
        let mut scratch_presence = vec![0_u8; steps.len()];
        let synchronous_busy = {
            let mut rows: Vec<&mut [f32]> = scratch.iter_mut().map(Vec::as_mut_slice).collect();
            refused_busy(&adapter.step_rows(
                executable,
                seat,
                &steps,
                &mut rows,
                &mut scratch_presence,
            ))
        };
        let truncate_busy = refused_busy(&adapter.truncate_seat(seat, 0));
        let observation = adapter.get_seat_capacity(seat).is_ok();
        if !(busy && reused && synchronous_busy && truncate_busy && observation) {
            return CheckOutcome::Unrefused;
        }
        match adapter.poll_step(executable, ticket) {
            Ok(state) if state.state != STEP_STATE_FAILED => {}
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return violated(refusal),
        }
        // A collect with the wrong number of destinations is refused and the ticket stays live.
        let mut too_few: Vec<&mut [f32]> = Vec::new();
        let mut no_presence: [u8; 0] = [];
        if adapter
            .collect_step(executable, ticket, &mut too_few, &mut no_presence)
            .is_ok()
            || adapter.poll_step(executable, ticket).is_err()
        {
            return CheckOutcome::Unrefused;
        }
        let mut answered = vec![vec![0.0_f32; width]; steps.len()];
        let mut answered_presence = vec![0_u8; steps.len()];
        let answered_count = {
            let mut rows: Vec<&mut [f32]> = answered.iter_mut().map(Vec::as_mut_slice).collect();
            match adapter.collect_step(executable, ticket, &mut rows, &mut answered_presence) {
                Ok(count) => count,
                Err(refusal) => return violated(refusal),
            }
        };
        let same_bits = |left: &[Vec<f32>], right: &[Vec<f32>]| {
            left.iter().zip(right).all(|(left, right)| {
                left.iter()
                    .map(|word| word.to_bits())
                    .eq(right.iter().map(|word| word.to_bits()))
            })
        };
        if answered_count != reference_count
            || answered_presence != reference_presence
            || !same_bits(&answered, &reference)
        {
            return CheckOutcome::Unrefused;
        }
        // The ticket is gone.
        let mut again = vec![vec![0.0_f32; width]; steps.len()];
        let mut again_presence = vec![0_u8; steps.len()];
        let collected_twice = {
            let mut rows: Vec<&mut [f32]> = again.iter_mut().map(Vec::as_mut_slice).collect();
            adapter.collect_step(executable, ticket, &mut rows, &mut again_presence)
        };
        let invalid = |answer: Option<&PluginRefusal>| {
            answer.is_some_and(|refusal| refusal.status() == crate::plugin::status::Status::INVALID)
        };
        if !invalid(collected_twice.as_ref().err())
            || !invalid(adapter.poll_step(executable, ticket).err().as_ref())
        {
            return CheckOutcome::Unrefused;
        }
    }
    for target in [seat, other] {
        if let Err(refusal) = adapter.truncate_seat(target, 0) {
            return violated(refusal);
        }
    }
    CheckOutcome::Held
}

/// **The rules of the tower-attachment group, asked of a loaded text model and a loaded tower
/// (ABI 38, ADR-0065).**
///
/// `text` and `tower` are slot-zero contexts of a sealed text model and a sealed vision tower whose
/// workspace has at least the text model's slots, every seat of both empty; `executable` is bound to
/// the text model's pair and answers rows `width` words wide. Declared:
///
/// - hostile calls are refused and never fence: a text slot or a tower slot other than zero, the
///   text model named twice, a text context of another size;
/// - a detach before any pairing is answered and changes nothing;
/// - a pairing on empty seats is answered, and answered again for the same tower;
/// - the roles reversed (the tower as the text model, the text model as the tower) are refused;
/// - while a text seat holds positions a pairing is refused (`attach-busy`), and answered again
///   once the seat is truncated to nothing;
/// - a detach is answered, twice.
///
/// The text seat is truncated to nothing afterwards and the tower detached. Undeclared,
/// `attach_tower` must not answer.
pub fn tower_attachment_check<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    text: &SeatContextRepr,
    tower: &SeatContextRepr,
    width: usize,
    expected_predicates: u128,
) -> CheckOutcome {
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::SpeechWindow.bit())
        | (1 << CapabilityPredicate::TowerAttachment.bit());
    let declared = expected_predicates & mask == mask;
    let outcome = if declared {
        tower_attachment_rules(adapter, executable, text, tower, width)
    } else {
        match adapter.attach_tower(text, tower) {
            Ok(()) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// The rules of [`tower_attachment_check`] for a declared group.
fn tower_attachment_rules<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    text: &SeatContextRepr,
    tower: &SeatContextRepr,
    width: usize,
) -> CheckOutcome {
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let text = SeatContextRepr { slot: 0, ..*text };
    let tower = SeatContextRepr { slot: 0, ..*tower };
    let detached = SeatContextRepr {
        model: crate::plugin::repr::ModelHandle::NULL,
        workspace: crate::plugin::repr::WorkspaceHandle::NULL,
        ..tower
    };
    // Hostile calls: each refused, none fencing.
    let hostile = [
        (SeatContextRepr { slot: 1, ..text }, tower),
        (text, SeatContextRepr { slot: 1, ..tower }),
        (text, text),
        (
            SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>() + 8,
                ..text
            },
            tower,
        ),
    ];
    for (first, second) in hostile {
        if adapter.attach_tower(&first, &second).is_ok() {
            return CheckOutcome::Unrefused;
        }
        if adapter.terminally_fenced() {
            return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
        }
    }
    // A detach of nothing, then a pairing on empty seats, twice.
    for (first, second) in [(&text, &detached), (&text, &tower), (&text, &tower)] {
        if let Err(refusal) = adapter.attach_tower(first, second) {
            return violated(refusal);
        }
    }
    // The roles reversed: the tower takes no image rows and the text model is no tower.
    let reversed = SeatContextRepr {
        model: text.model,
        workspace: text.workspace,
        ..tower
    };
    let as_text = SeatContextRepr {
        model: tower.model,
        workspace: tower.workspace,
        ..text
    };
    if adapter.attach_tower(&as_text, &reversed).is_ok() {
        return CheckOutcome::Unrefused;
    }
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    // `attach-busy`: a text seat holding positions.
    match adapter.reserve_seat(&text, 8) {
        Ok(reservation) if reservation.granted == 1 => {}
        Ok(_) => return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER),
        Err(refusal) => return violated(refusal),
    }
    if let Err(refusal) = single_step_row(adapter, executable, &text, 11, 0, width) {
        return violated(refusal);
    }
    match adapter.attach_tower(&text, &tower) {
        Ok(()) => return CheckOutcome::Unrefused,
        Err(refusal) if refusal.status() == crate::plugin::status::Status::INVALID => {}
        Err(refusal) => return violated(refusal),
    }
    if let Err(refusal) = adapter.truncate_seat(&text, 0) {
        return violated(refusal);
    }
    for (first, second) in [(&text, &tower), (&text, &detached), (&text, &detached)] {
        if let Err(refusal) = adapter.attach_tower(first, second) {
            return violated(refusal);
        }
    }
    CheckOutcome::Held
}

/// One step of `token` at `position` on `seat`, answering its row.
fn single_step_row<A: TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    token: u32,
    position: u64,
    width: usize,
) -> PluginResult<Vec<f32>> {
    let step = crate::plugin::repr::BatchedStepRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
        slot: seat.slot,
        token,
        position,
    };
    let mut row = vec![0.0_f32; width];
    let mut presence = [0_u8; 1];
    let mut rows: [&mut [f32]; 1] = [&mut row];
    adapter.step_rows(executable, seat, &[step], &mut rows, &mut presence)?;
    Ok(row)
}

/// `verify_rows` of `tokens` at `first_position`, answering the rows.
fn verified_rows<A: TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    first_position: u64,
    tokens: &[u32],
    width: usize,
) -> PluginResult<Vec<Vec<f32>>> {
    let mut storage = vec![vec![0.0_f32; width]; tokens.len()];
    let mut rows: Vec<&mut [f32]> = storage.iter_mut().map(Vec::as_mut_slice).collect();
    let run = crate::plugin::repr::VerifyRunInput {
        slot: seat.slot,
        first_position,
        tokens,
    };
    let written = adapter.verify_rows(executable, seat, &[run], &mut rows)?;
    drop(rows);
    if written != tokens.len() as u64 {
        return Err(PluginRefusal::MalformedBuffer {
            function: crate::plugin::groups::GroupFunction::VerifyRows,
        });
    }
    Ok(storage)
}

/// `commit_verified` of `kept` on `seat`'s own slot, answering whether the one seat was committed.
fn commit_one<A: TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    seat: &SeatContextRepr,
    kept: u64,
) -> PluginResult<bool> {
    let commit = crate::plugin::repr::CommitVerifiedRepr::new(seat.slot, kept);
    adapter
        .commit_verified(seat, &[commit])
        .map(|committed| committed == 1)
}

/// Whether a refusal is the plugin's `BUSY`: the pending-seat refusal.
fn refused_busy<T>(answer: &PluginResult<T>) -> bool {
    matches!(answer, Err(refusal) if refusal.status() == crate::plugin::status::Status::BUSY)
}

/// The rules of [`speculative_verify_check`] for a declared group.
fn speculative_verify_rules<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    drafter: Option<&SeatContextRepr>,
    width: usize,
    draft_declared: bool,
) -> CheckOutcome {
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let target = SeatContextRepr { slot: 0, ..*seat };
    let drafting = drafter.filter(|_| draft_declared);
    if let Some(drafter) = drafting
        && let Err(refusal) = adapter.attach_drafter(&target, drafter)
    {
        return violated(refusal);
    }
    match adapter.reserve_seat(seat, 64) {
        Ok(reservation) if reservation.granted == 1 => {}
        Ok(_) => return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER),
        Err(refusal) => return violated(refusal),
    }
    let prompt = [11_u32, 12];
    for (position, token) in (0_u64..).zip(prompt) {
        if let Err(refusal) = single_step_row(adapter, executable, seat, token, position, width) {
            return violated(refusal);
        }
    }
    let first = prompt.len() as u64;
    let proposed = [21_u32, 22, 23, 24];
    let verified = match verified_rows(adapter, executable, seat, first, &proposed, width) {
        Ok(rows) => rows,
        Err(refusal) => return violated(refusal),
    };
    // Pending: a step and a second verify on the seat are refused `BUSY`, and nothing else.
    let stepped = single_step_row(adapter, executable, seat, 99, first, width);
    let again = verified_rows(adapter, executable, seat, first, &proposed, width);
    for answer in [stepped.map(|_| ()), again.map(|_| ())] {
        match answer {
            Ok(()) => return CheckOutcome::Unrefused,
            Err(_) if refused_busy::<()>(&answer) => {}
            Err(refusal) => return violated(refusal),
        }
    }
    // Keep none, then step every proposal on its own: each row is the verified one, bit for bit.
    match commit_one(adapter, seat, 0) {
        Ok(true) => {}
        Ok(false) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    for ((position, token), row) in (first..).zip(proposed).zip(&verified) {
        match single_step_row(adapter, executable, seat, token, position, width) {
            Ok(stepped) if row_bits(&stepped) == row_bits(row) => {}
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return violated(refusal),
        }
    }
    // Back to the prompt: to nothing and the prompt stepped again, since a seat whose model folds a
    // recurrence cannot be truncated between nothing and what it holds. A truncate may give back
    // the blocks above it, the reservation's included.
    if let Err(refusal) = adapter.truncate_seat(seat, 0) {
        return violated(refusal);
    }
    match adapter.reserve_seat(seat, 64) {
        Ok(reservation) if reservation.granted == 1 => {}
        Ok(_) => return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER),
        Err(refusal) => return violated(refusal),
    }
    for (position, token) in (0_u64..).zip(prompt) {
        if let Err(refusal) = single_step_row(adapter, executable, seat, token, position, width) {
            return violated(refusal);
        }
    }
    // Verify again and keep two: a `kept` past the verified count is never answered.
    match verified_rows(adapter, executable, seat, first, &proposed, width) {
        Ok(rows)
            if rows
                .iter()
                .map(|row| row_bits(row))
                .eq(verified.iter().map(|row| row_bits(row))) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    if commit_one(adapter, seat, proposed.len() as u64 + 1).is_ok() {
        return CheckOutcome::Unrefused;
    }
    let kept = 2_u64;
    match commit_one(adapter, seat, kept) {
        Ok(true) => {}
        Ok(false) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    // The seat holds exactly `first + kept`: a verify a position later is not answered, and one at
    // that position answers the row the earlier verify did.
    let holds = first + kept;
    let skipped = proposed.get(kept as usize).copied().unwrap_or(0);
    if verified_rows(adapter, executable, seat, holds + 1, &[skipped], width).is_ok() {
        return CheckOutcome::Unrefused;
    }
    match verified_rows(adapter, executable, seat, holds, &[skipped], width) {
        Ok(rows)
            if rows.first().map(|row| row_bits(row))
                == verified.get(kept as usize).map(|row| row_bits(row)) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    // A run of one token is an ordinary step, kept as it ran: keeping none is never answered.
    if commit_one(adapter, seat, 0).is_ok() {
        return CheckOutcome::Unrefused;
    }
    let holds = match commit_one(adapter, seat, 1) {
        Ok(true) => holds + 1,
        Ok(false) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    };
    let last = skipped;
    let mut proposals = [0_u32; 4];
    let drafted = adapter.draft(executable, seat, last, &mut proposals);
    match (drafting, drafted) {
        (Some(_), Ok(written)) if (1..=proposals.len() as u64).contains(&written) => {
            let mut repeat = [0_u32; 4];
            match adapter.draft(executable, seat, last, &mut repeat) {
                Ok(again) if again == written && repeat == proposals => {}
                Ok(_) => return CheckOutcome::Unrefused,
                Err(refusal) => return violated(refusal),
            }
            // The target seat did not move: a verify at the position it held is still answered.
            match verified_rows(adapter, executable, seat, holds, &[last], width) {
                Ok(_) => {}
                Err(refusal) => return violated(refusal),
            }
            if let Err(refusal) = commit_one(adapter, seat, 1) {
                return violated(refusal);
            }
            let detached = SeatContextRepr {
                model: crate::plugin::repr::ModelHandle::NULL,
                workspace: crate::plugin::repr::WorkspaceHandle::NULL,
                ..target
            };
            if let Err(refusal) = adapter.attach_drafter(&target, &detached) {
                return violated(refusal);
            }
            if adapter
                .draft(executable, seat, last, &mut proposals)
                .is_ok()
            {
                return CheckOutcome::Unrefused;
            }
        }
        (Some(_), Ok(_)) | (None, Ok(_)) => return CheckOutcome::Unrefused,
        (Some(_), Err(refusal)) => return violated(refusal),
        // Undeclared, `draft` is refused: by the host's undeclared-capability refusal when the
        // plugin left it null, or by the plugin itself.
        (None, Err(refusal)) => {
            if !draft_declared
                && !matches!(
                    refusal.code(),
                    RefusalCode::CAPABILITY_WITHOUT_FUNCTION | RefusalCode::PLUGIN_REFUSED
                )
            {
                return violated(refusal);
            }
        }
    }
    if let Err(refusal) = adapter.truncate_seat(seat, 0) {
        return violated(refusal);
    }
    if let Some(outcome) = interleaved_commits(adapter, executable, seat, width, &prompt) {
        return outcome;
    }
    CheckOutcome::Held
}

/// **Two seats' verifies wait at once and are committed independently** (ABI 20 group 22): seat
/// A's run is verified, then seat B's in a pass of its own while A still waits, then A keeps two
/// and B keeps two; each seat's next step answers the row its own verify did, bit for bit. A
/// backend that saved A's inputs where B's pass writes replays B's into A, and A's next row is
/// not its own. Skipped, answering `None`, on a workspace with one seat. Both seats are truncated to
/// nothing afterwards.
fn interleaved_commits<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seat: &SeatContextRepr,
    width: usize,
    prompt: &[u32],
) -> Option<CheckOutcome> {
    let other = SeatContextRepr {
        slot: if seat.slot == 0 { 1 } else { 0 },
        ..*seat
    };
    if adapter.reserve_seat(&other, 64).is_err() {
        return None;
    }
    let outcome = interleaved_on(adapter, executable, [*seat, other], width, prompt);
    // **The second seat goes back whatever the outcome**: a failed case leaves no seat of the
    // backend's held by the check. Its own release ends a verify still waiting.
    let _ = adapter.truncate_seat(&other, 0);
    let _ = adapter.reserve_seat(&other, 0);
    if outcome.is_some() {
        let _ = adapter.truncate_seat(seat, 0);
    }
    outcome
}

/// [`interleaved_commits`] on its two seats, both already promised room.
fn interleaved_on<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    executable: crate::plugin::repr::ExecutableHandle,
    seats: [SeatContextRepr; 2],
    width: usize,
    prompt: &[u32],
) -> Option<CheckOutcome> {
    let violated = |refusal: PluginRefusal| Some(CheckOutcome::Violated(refusal.code()));
    let runs: [&[u32]; 2] = [&[21, 22, 23, 24], &[31, 32, 33]];
    for (target, _) in seats.iter().zip(runs) {
        match adapter.reserve_seat(target, 64) {
            Ok(reservation) if reservation.granted == 1 => {}
            Ok(_) => return Some(CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER)),
            Err(refusal) => return violated(refusal),
        }
        for (position, token) in (0_u64..).zip(prompt.iter().copied()) {
            if let Err(refusal) =
                single_step_row(adapter, executable, target, token, position, width)
            {
                return violated(refusal);
            }
        }
    }
    let first = prompt.len() as u64;
    let mut verified = Vec::with_capacity(2);
    for (target, run) in seats.iter().zip(runs) {
        match verified_rows(adapter, executable, target, first, run, width) {
            Ok(rows) => verified.push(rows),
            Err(refusal) => return violated(refusal),
        }
    }
    let kept = 2_u64;
    for target in &seats {
        match commit_one(adapter, target, kept) {
            Ok(true) => {}
            Ok(false) => return Some(CheckOutcome::Unrefused),
            Err(refusal) => return violated(refusal),
        }
    }
    for ((target, run), rows) in seats.iter().zip(runs).zip(&verified) {
        let token = run.get(kept as usize).copied().unwrap_or(0);
        match single_step_row(adapter, executable, target, token, first + kept, width) {
            Ok(row) if Some(row_bits(&row)) == rows.get(kept as usize).map(|row| row_bits(row)) => {
            }
            Ok(_) => return Some(CheckOutcome::Unrefused),
            Err(refusal) => return violated(refusal),
        }
    }
    for target in &seats {
        if let Err(refusal) = adapter.truncate_seat(target, 0) {
            return violated(refusal);
        }
    }
    None
}

/// **What check 29 admits** (ABI 21), in check 22's terms for each word: `span` is `span_model`
/// on a load nobody began and `ledger` is `get_stage_ledger` on a seat naming no workspace.
/// Undeclared, the host's undeclared-capability refusal is the only admissible answer; declared,
/// the host's refusal of the handle. Never a fence.
pub(super) fn device_span_follows_declaration(
    declared: bool,
    span: &PluginResult<()>,
    ledger: &PluginResult<crate::plugin::repr::PlacementLedgerRepr>,
    fenced: bool,
) -> CheckOutcome {
    let span = span.clone().map(|()| 0_u64);
    let ledger = ledger.clone().map(|_| 0_u64);
    match serving_support_follows_declaration(declared, &span, fenced) {
        CheckOutcome::Held => serving_support_follows_declaration(declared, &ledger, fenced),
        other => other,
    }
}

/// **What check 30 admits** (ABI 22), in check 22's terms for the two plan words: `set` is
/// `set_precision_plan` on a load nobody began and `plan` is `get_precision_plan` on a seat naming
/// no workspace. Declared, the device's capability rows must be answered (the host admitted them);
/// undeclared, they must not be.
pub(super) fn compute_precision_follows_declaration(
    declared: bool,
    rows: &PluginResult<Vec<crate::plugin::repr::PrecisionCapabilityRepr>>,
    set: &PluginResult<u64>,
    plan: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    match (declared, rows) {
        (true, Err(refusal)) => return CheckOutcome::Violated(refusal.code()),
        (false, Ok(_)) => return CheckOutcome::Unrefused,
        (false, Err(refusal))
            if refusal.code() != RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.code() != RefusalCode::CAPABILITY_WITHOUT_GROUP =>
        {
            return CheckOutcome::Violated(refusal.code());
        }
        _ => {}
    }
    match serving_support_follows_declaration(declared, set, fenced) {
        CheckOutcome::Held => serving_support_follows_declaration(declared, plan, fenced),
        other => other,
    }
}

/// **What check 30 admits of the working-set word beside its artifacts** (ABI 57 and 58): `asked` is
/// `plan_working_set_bytes` from the shape alone, beside the conformance manifest, and beside the conformance metadata
/// manifest with the resident metadata its section names; `forged` is the word beside the conformance manifest under an
/// address whose digest is not its bytes', beside the metadata manifest with the metadata under such an address, and
/// beside it with metadata (under its own address) the manifest's section does not name, each of which the host admits
/// (every address is canonical) and the callee must refuse. Declared, no asked question may be refused as an undeclared
/// word (a backend may still refuse the conformance shape for its own reasons, or answer), and no forged one may be
/// answered; undeclared, none may be answered. Never a fence.
pub(super) fn working_set_beside_its_artifacts_follows_declaration(
    declared: bool,
    asked: [&PluginResult<crate::plugin::repr::WorkingSetRepr>; 3],
    forged: [&PluginResult<crate::plugin::repr::WorkingSetRepr>; 3],
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    let undeclared = |refusal: &PluginRefusal| {
        refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
            || refusal.code() == RefusalCode::CAPABILITY_WITHOUT_GROUP
    };
    if !declared {
        for answer in asked.into_iter().chain(forged) {
            match answer {
                Ok(_) => return CheckOutcome::Unrefused,
                Err(refusal) if !undeclared(refusal) => {
                    return CheckOutcome::Violated(refusal.code());
                }
                Err(_) => {}
            }
        }
        return CheckOutcome::Held;
    }
    for answer in asked {
        if let Err(refusal) = answer
            && undeclared(refusal)
        {
            return CheckOutcome::Violated(refusal.code());
        }
    }
    for answer in forged {
        match answer {
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) if undeclared(refusal) => return CheckOutcome::Violated(refusal.code()),
            Err(_) => {}
        }
    }
    CheckOutcome::Held
}

/// **The conformance manifest under an address that is not its bytes'** (ABI 57): canonical, so the host admits it, and
/// one digest bit off, so the callee's check of the address against the bytes must refuse it.
#[must_use]
pub fn forged_conformance_manifest_hash() -> crate::plugin::repr::ContentHashRepr {
    let mut forged = conformance_graph_manifest_hash();
    forged.digest[0] ^= 1;
    forged
}

/// The codec's independent golden manifest (`golden-manifest-v2.bin`), whose one section addresses
/// [`CONFORMANCE_METADATA`].
const CONFORMANCE_METADATA_GOLDEN: &[u8] =
    include_bytes!("../../../execution-artifact/goldens/golden-manifest-v2.bin");

/// **The resident metadata check 30 asks the working-set word beside** (ABI 58): the four bytes the section of
/// [`conformance_metadata_manifest`] addresses. No backend's metadata: only the callee's checks of its address are held.
pub const CONFORMANCE_METADATA: &[u8] = b"meta";

/// **The manifest check 30 asks the working-set word beside with its resident metadata** (ABI 58), and its content
/// address: the codec's independent golden with its one section (the only place [`CONFORMANCE_METADATA`]'s digest stands
/// in the bytes) made the resident-metadata section, by its kind word, the section record's first, 32 bytes before the
/// section's address (kind, span, offset, length and alignment). No derived hash covers a section's kind, so the bytes
/// stay a manifest the codec takes (a device test decodes them); read without the codec, which the shipped library does
/// not depend on. `None` only if the golden no longer holds that one section of kind 0.
#[must_use]
pub fn conformance_metadata_manifest() -> Option<(Vec<u8>, crate::plugin::repr::ContentHashRepr)> {
    use sha2::Digest as _;
    let digest: [u8; 32] = sha2::Sha256::digest(CONFORMANCE_METADATA).into();
    let mut bytes = CONFORMANCE_METADATA_GOLDEN.to_vec();
    let mut places = bytes
        .windows(32)
        .enumerate()
        .filter(|(_, window)| *window == digest);
    let (Some((at, _)), None) = (places.next(), places.next()) else {
        return None;
    };
    let kind = bytes.get_mut(at.checked_sub(32)?..at.checked_sub(28)?)?;
    if kind != [0; 4] {
        return None;
    }
    kind.copy_from_slice(&RESIDENT_METADATA_SECTION_KIND.to_le_bytes());
    let hash = named_hash(&bytes, b"tentaforge-execution-manifest");
    Some((bytes, hash))
}

/// The manifest section kind that holds the resident metadata, as the codec writes it (a device test holds the two
/// equal through the codec's own reading).
const RESIDENT_METADATA_SECTION_KIND: u32 = 1;

/// [`CONFORMANCE_METADATA`]'s content address, the one its manifest's section names.
#[must_use]
pub fn conformance_metadata_hash() -> crate::plugin::repr::ContentHashRepr {
    named_hash(CONFORMANCE_METADATA, b"tentaforge-model-section")
}

/// **The compute-precision rules asked of a loaded model (ABI 22).**
///
/// The subject is the one [`device_span_check`] reads — how to begin a fresh load of the backend's
/// model on `device`, write all of it, and answer a step's row — so a backend writes it once. The
/// check holds the backend to the group's contract:
///
/// - the device's capability rows are admitted; a plan is built from them, each row's first
///   advertised lossy format preferred (native where it advertises none), plus a role no list
///   names;
/// - on a fresh load, `set_precision_plan` is refused for a load nobody began and for a required
///   entry a row does not compute — with no effect, so the legal plan is then taken — the unknown
///   role is answered native, every answer is a format its row computes, and a second plan is
///   refused;
/// - the planned load writes and seals; its effective plan has one entry per row, in order, each a
///   format the row computes, and the planned roles keep their requirement;
/// - a second load refuses a plan after its first chunk and seals with every role unnamed.
///
/// Undeclared, `precision_capabilities` must not answer.
pub fn precision_plan_check<A, S>(
    adapter: &mut A,
    subject: &mut S,
    device: crate::plugin::repr::DeviceHandle,
    expected_predicates: u128,
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::ComputePrecision.bit());
    let outcome = if expected_predicates & mask == mask {
        precision_plan_rules(adapter, subject, device)
    } else {
        match adapter.precision_capabilities(device) {
            Ok(_) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// The rules of [`precision_plan_check`] for a declared group.
fn precision_plan_rules<A, S>(
    adapter: &mut A,
    subject: &mut S,
    device: crate::plugin::repr::DeviceHandle,
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    use crate::plugin::repr::{PrecisionRoleRepr as Role, precision_role};
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let rows = match adapter.precision_capabilities(device) {
        Ok(rows) => rows,
        Err(refusal) => return violated(refusal),
    };
    // Each row's first advertised lossy format, preferred; native where it advertises none. The
    // codes every list names today, in order: FP8 E4M3 and E5M2, FP4 E2M1, INT4, NVFP4, MXFP4, FP16.
    const CANDIDATES: [u32; 7] = [72, 74, 76, 84, 92, 94, 2];
    let mut plan: Vec<Role> = rows
        .iter()
        .filter(|row| row.role != precision_role::WEIGHT_STORAGE)
        .map(|row| {
            let encoding = if row.role == precision_role::PROMPT_PASS {
                Role::NATIVE
            } else {
                CANDIDATES
                    .into_iter()
                    .find(|code| row.computes(*code))
                    .unwrap_or(Role::NATIVE)
            };
            // The one-budget accounting is one spelling (ABI 50): REQUIRED, `NATIVE`, `[1, 0, 0, 0]`, never a zero.
            if row.role == precision_role::POOL_ACCOUNTING {
                return Role::request(row.role, Role::REQUIRED, Role::NATIVE, [1, 0, 0, 0]);
            }
            // the host KV store is one spelling too: REQUIRED, `NATIVE`, a non-zero byte count (1 GiB here)
            if row.role == precision_role::KV_HOST_STORE {
                return Role::request(row.role, Role::REQUIRED, Role::NATIVE, [1 << 30, 0, 0, 0]);
            }
            // and the move pool: REQUIRED, `NATIVE`, a non-zero byte count (two 256 MiB chunks here)
            if row.role == precision_role::MOVE_POOL {
                return Role::request(row.role, Role::REQUIRED, Role::NATIVE, [512 << 20, 0, 0, 0]);
            }
            // and the key/value disk tier: REQUIRED, `NATIVE`, a non-zero byte count (64 GiB here)
            if row.role == precision_role::KV_DISK_STORE {
                return Role::request(row.role, Role::REQUIRED, Role::NATIVE, [64 << 30, 0, 0, 0]);
            }
            // and the host memory other workspaces register: REQUIRED, `NATIVE`, a non-zero byte count and its part
            // before on the device (8 GiB and 2 GiB here)
            if row.role == precision_role::HOST_REGISTRATIONS {
                return Role::request(
                    row.role,
                    Role::REQUIRED,
                    Role::NATIVE,
                    [8 << 30, 2 << 30, 0, 0],
                );
            }
            Role::request(row.role, Role::PREFERRED, encoding, [0; 4])
        })
        .collect();
    // A role no version of the list names, which the backend answers rather than refuses.
    let unknown = crate::plugin::repr::PRECISION_ROLE_LIMIT - 1;
    plan.push(Role::request(
        unknown,
        Role::PREFERRED,
        Role::NATIVE,
        [0; 4],
    ));
    // A required entry a row does not compute: the first row with a code it does not advertise.
    let refused_plan: Option<Vec<Role>> = rows
        .iter()
        .filter(|row| {
            row.role != precision_role::WEIGHT_STORAGE
                && row.role != precision_role::PROMPT_PASS
                && row.role != precision_role::POOL_ACCOUNTING
                && row.role != precision_role::KV_HOST_STORE
                && row.role != precision_role::MOVE_POOL
                && row.role != precision_role::KV_DISK_STORE
                && row.role != precision_role::HOST_REGISTRATIONS
        })
        .find_map(|row| {
            CANDIDATES
                .into_iter()
                .find(|code| !row.computes(*code))
                .map(|code| (row.role, code))
        })
        .map(|(role, code)| vec![Role::request(role, Role::REQUIRED, code, [0; 4])]);

    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    let mut answer = vec![Role::UNWRITTEN; plan.len()];
    if adapter
        .set_precision_plan(
            crate::plugin::repr::ModelLoadHandle::NULL,
            &context,
            &plan,
            &mut answer,
        )
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    if let Some(refused_plan) = &refused_plan {
        let mut refused_answer = vec![Role::UNWRITTEN; refused_plan.len()];
        if adapter
            .set_precision_plan(pair.load, &context, refused_plan, &mut refused_answer)
            .is_ok()
        {
            return CheckOutcome::Unrefused;
        }
        if adapter.terminally_fenced() {
            return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
        }
    }
    if let Err(refusal) = adapter.set_precision_plan(pair.load, &context, &plan, &mut answer) {
        return violated(refusal);
    }
    for (asked, answered) in plan.iter().zip(&answer) {
        if asked.role == unknown {
            if answered.encoding != Role::NATIVE || answered.reason != Role::REASON_UNKNOWN_ROLE {
                return CheckOutcome::Unrefused;
            }
            continue;
        }
        let Some(row) = rows.iter().find(|row| row.role == asked.role) else {
            return CheckOutcome::Unrefused;
        };
        if !row.computes(answered.encoding) {
            return CheckOutcome::Unrefused;
        }
        // the one-budget accounting is echoed as asked: `[1, 0, 0, 0]`
        if asked.role == precision_role::POOL_ACCOUNTING && answered.parameters != [1, 0, 0, 0] {
            return CheckOutcome::Unrefused;
        }
        // the host KV store is echoed as asked
        if asked.role == precision_role::KV_HOST_STORE && answered.parameters != asked.parameters {
            return CheckOutcome::Unrefused;
        }
        // and the move pool
        if asked.role == precision_role::MOVE_POOL && answered.parameters != asked.parameters {
            return CheckOutcome::Unrefused;
        }
        // and the key/value disk tier
        if asked.role == precision_role::KV_DISK_STORE && answered.parameters != asked.parameters {
            return CheckOutcome::Unrefused;
        }
        // and the host memory other workspaces register
        if asked.role == precision_role::HOST_REGISTRATIONS
            && answered.parameters != asked.parameters
        {
            return CheckOutcome::Unrefused;
        }
    }
    let mut again = vec![Role::UNWRITTEN; plan.len()];
    if adapter
        .set_precision_plan(pair.load, &context, &plan, &mut again)
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(model, pair.workspace, &context);
    let mut effective = vec![Role::UNWRITTEN; crate::plugin::repr::PRECISION_PLAN_MAX_ROLES];
    let written = match adapter.get_precision_plan(&seat, &mut effective) {
        Ok(written) => written,
        Err(refusal) => return violated(refusal),
    };
    effective.truncate(usize::try_from(written).unwrap_or(0));
    // every capability row, in order (a role the plan asked is named, a role it did not is unnamed); the plan asks every row
    // but `weight-storage`, so the rows asked are all of them. The host memory other workspaces register prices the load
    // and is no setting of the sealed model (ADR-0050 amendment of 2026-12-03): it comes back unnamed, its parameters zero
    if effective.len() != rows.len()
        || effective.iter().zip(&rows).any(|(entry, row)| {
            entry.role != row.role
                || !row.computes(entry.encoding)
                || if entry.role == precision_role::HOST_REGISTRATIONS {
                    entry.requirement != Role::UNNAMED || entry.parameters != [0; 4]
                } else {
                    plan.iter()
                        .find(|asked| asked.role == entry.role)
                        .map_or(entry.requirement != Role::UNNAMED, |asked| {
                            entry.requirement != asked.requirement
                        })
                }
        })
    {
        return CheckOutcome::Unrefused;
    }

    // A load already written to refuses a plan, and seals with every role unnamed.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    let mut late = vec![Role::UNWRITTEN; plan.len()];
    if adapter
        .set_precision_plan(pair.load, &context, &plan, &mut late)
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    let model = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(model, pair.workspace, &context);
    let mut effective = vec![Role::UNWRITTEN; crate::plugin::repr::PRECISION_PLAN_MAX_ROLES];
    match adapter.get_precision_plan(&seat, &mut effective) {
        Ok(written)
            if effective
                .iter()
                .take(usize::try_from(written).unwrap_or(0))
                .all(|entry| entry.requirement == Role::UNNAMED) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    CheckOutcome::Held
}

/// **A backend's own model, as [`device_span_check`] loads it (ABI 21).**
///
/// The check owns the order of the words — begin, span, write, seal — and asks the subject only
/// for what is the backend's: how to begin a fresh load of its model on the loading device, how to
/// write all of it, and the logits row one step answers on a seat of a sealed model.
pub trait DeviceSpanSubject<A: ?Sized> {
    /// Begins a fresh load of the model on the loading device: its context and its pair.
    fn begin(
        &mut self,
        adapter: &mut A,
    ) -> PluginResult<(
        crate::plugin::repr::ModelLoadContextRepr,
        crate::plugin::repr::ModelLoadWorkspacePairRepr,
    )>;

    /// Writes every chunk of the load.
    fn write(
        &mut self,
        adapter: &mut A,
        load: crate::plugin::repr::ModelLoadHandle,
        context: &crate::plugin::repr::ModelLoadContextRepr,
    ) -> PluginResult<()>;

    /// The logits row one step of the subject's own token at position zero answers on `seat`, a
    /// slot of a sealed model's workspace that holds nothing; the seat holds nothing afterwards.
    fn first_row(&mut self, adapter: &mut A, seat: &SeatContextRepr) -> PluginResult<Vec<f32>>;
}

/// The seat context of slot zero of a sealed model's workspace, under the load's context.
fn span_seat(
    model: ModelHandle,
    workspace: WorkspaceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
) -> SeatContextRepr {
    SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: context.device_incarnation,
        model,
        workspace,
        slot: 0,
        waiting: 0,
    }
}

/// **The device-span rules asked of a loaded model (ABI 21).**
///
/// `loading` is the device the subject begins its loads on and `other` a second device the same
/// backend instance has open; `layers` is the model's layer count, at least two; `unspanned_row`
/// is [`DeviceSpanSubject::first_row`] measured on the same model loaded without a span, in a
/// world where it was the first model sealed. The check holds the backend to the group's contract:
///
/// - on a fresh load, `span_model` is refused for a load nobody began, a first stage on `other`,
///   layer ends that do not increase and a device named twice; the legal span `[(loading, 1),
///   (other, layers)]` is taken and a second span is refused;
/// - the spanned load writes and seals, and its first row is `unspanned_row` bit for bit;
/// - it answers one ledger per stage, refuses the stage past them, and its stages' weights sum to
///   its whole placement ledger's;
/// - a second load refuses the legal span after its first chunk, seals unspanned, and answers
///   stage zero and refuses stage one;
/// - a third load refuses a span that falls short of the model's layers and one that runs past
///   them — or, having taken one, never seals.
///
/// Undeclared, `span_model` must not answer.
#[allow(clippy::too_many_arguments)]
pub fn device_span_check<A, S>(
    adapter: &mut A,
    subject: &mut S,
    loading: crate::plugin::repr::DeviceHandle,
    other: crate::plugin::repr::DeviceHandle,
    layers: u32,
    unspanned_row: &[f32],
    expected_predicates: u128,
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::DeviceSpan.bit());
    let outcome = if expected_predicates & mask == mask {
        device_span_rules(adapter, subject, loading, other, layers, unspanned_row)
    } else {
        match subject.begin(adapter) {
            Ok((context, pair)) => {
                let stages = [
                    crate::plugin::repr::DeviceStageRepr::new(loading, 1),
                    crate::plugin::repr::DeviceStageRepr::new(other, layers),
                ];
                match adapter.span_model(pair.load, &context, &stages) {
                    Ok(()) => CheckOutcome::Unrefused,
                    Err(_) => CheckOutcome::Held,
                }
            }
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// The rules of [`device_span_check`] for a declared group.
fn device_span_rules<A, S>(
    adapter: &mut A,
    subject: &mut S,
    loading: crate::plugin::repr::DeviceHandle,
    other: crate::plugin::repr::DeviceHandle,
    layers: u32,
    unspanned_row: &[f32],
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    use crate::plugin::repr::DeviceStageRepr as Stage;
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    if layers < 2 {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    let legal = [Stage::new(loading, 1), Stage::new(other, layers)];

    // The spanned load: every illegal span refused, the legal one taken once.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    let illegal: [(crate::plugin::repr::ModelLoadHandle, [Stage; 2]); 4] = [
        (crate::plugin::repr::ModelLoadHandle::NULL, legal),
        (
            pair.load,
            [Stage::new(other, 1), Stage::new(loading, layers)],
        ),
        (pair.load, [Stage::new(loading, 1), Stage::new(other, 1)]),
        (
            pair.load,
            [Stage::new(loading, 1), Stage::new(loading, layers)],
        ),
    ];
    for (load, stages) in illegal {
        if adapter.span_model(load, &context, &stages).is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    if let Err(refusal) = adapter.span_model(pair.load, &context, &legal) {
        return violated(refusal);
    }
    if adapter.span_model(pair.load, &context, &legal).is_ok() {
        return CheckOutcome::Unrefused;
    }
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(model, pair.workspace, &context);
    match subject.first_row(adapter, &seat) {
        Ok(row) if row_bits(&row) == row_bits(unspanned_row) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    let mut staged_weights: u64 = 0;
    for stage in 0..legal.len() as u32 {
        match adapter.get_stage_ledger(&seat, stage) {
            Ok(ledger) => staged_weights = staged_weights.saturating_add(ledger.weights),
            Err(refusal) => return violated(refusal),
        }
    }
    if adapter.get_stage_ledger(&seat, legal.len() as u32).is_ok() {
        return CheckOutcome::Unrefused;
    }
    match adapter.get_placement_ledger(&seat) {
        Ok(whole) if whole.weights == staged_weights => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }

    // A load already written to refuses a span, and seals as one stage.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    if adapter.span_model(pair.load, &context, &legal).is_ok() {
        return CheckOutcome::Unrefused;
    }
    let model = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(model, pair.workspace, &context);
    if let Err(refusal) = adapter.get_stage_ledger(&seat, 0) {
        return violated(refusal);
    }
    if adapter.get_stage_ledger(&seat, 1).is_ok() {
        return CheckOutcome::Unrefused;
    }

    // Ranges that do not cover the model: refused, or — taken before the backend knew the layer
    // count — never sealed.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    let mut uncovering = vec![[Stage::new(loading, 1), Stage::new(other, layers + 1)]];
    if layers > 2 {
        uncovering.push([Stage::new(loading, 1), Stage::new(other, layers - 1)]);
    }
    for stages in uncovering {
        if adapter.span_model(pair.load, &context, &stages).is_ok() {
            let sealed = subject
                .write(adapter, pair.load, &context)
                .and_then(|()| adapter.seal_model(pair.load, pair.workspace, &context));
            if sealed.is_ok() {
                return CheckOutcome::Unrefused;
            }
            break;
        }
    }
    let _ = adapter.abort_model_load(pair.load, pair.workspace, &context);
    CheckOutcome::Held
}

/// **What check 31 admits** (ABI 23), in check 22's terms for each word: `span` is `span_tensor`
/// on a load nobody began and `links` is `get_tensor_links` on a seat naming no workspace.
/// Undeclared, the host's undeclared-capability refusal is the only admissible answer; declared,
/// the host's refusal of the handle. Never a fence.
pub(super) fn tensor_span_follows_declaration(
    declared: bool,
    span: &PluginResult<()>,
    links: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    let span = span.clone().map(|()| 0_u64);
    match serving_support_follows_declaration(declared, &span, fenced) {
        CheckOutcome::Held => serving_support_follows_declaration(declared, links, fenced),
        other => other,
    }
}

/// **What check 32 admits** (ABI 24), in check 22's terms: `composition` is
/// `get_tensor_composition` on a seat naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// handle. Never a fence.
pub(super) fn tensor_composition_follows_declaration(
    declared: bool,
    composition: &PluginResult<crate::plugin::repr::TensorCompositionRepr>,
    fenced: bool,
) -> CheckOutcome {
    let composition = composition.clone().map(|_| 0_u64);
    serving_support_follows_declaration(declared, &composition, fenced)
}

/// **What check 33 admits** (ABI 25), in check 22's terms: `join` is `join_tensor_group` on a load
/// nobody began. Undeclared, the host's undeclared-capability refusal is the only admissible
/// answer; declared, the host's refusal of the handle. Never a fence.
pub(super) fn tensor_exchange_follows_declaration(
    declared: bool,
    join: &PluginResult<()>,
    fenced: bool,
) -> CheckOutcome {
    let join = join.clone().map(|()| 0_u64);
    serving_support_follows_declaration(declared, &join, fenced)
}

/// **What check 35 admits** (ABI 27), in check 22's terms for each word: `budget` and `store` are
/// the two group 29 words on a seat context naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of
/// the workspace. Never a fence. No store answer reaches this check (the seat names no workspace), so the store's
/// flag rows (ABI 34's in-pass bit, ABI 63's promise of exact cuts) are `SnapshotStoreRepr::admit`'s own test.
pub(super) fn recurrent_snapshots_follows_declaration(
    declared: bool,
    budget: &PluginResult<()>,
    store: &PluginResult<crate::plugin::repr::SnapshotStoreRepr>,
    fenced: bool,
) -> CheckOutcome {
    for answer in [
        budget.clone().map(|()| 0),
        store.clone().map(|answer| answer.pages),
    ] {
        match serving_support_follows_declaration(declared, &answer, fenced) {
            CheckOutcome::Held => {}
            other => return other,
        }
    }
    CheckOutcome::Held
}

/// **What check 36 admits** (ABI 28), in check 22's terms for each word: `export` and `import` are
/// the two group 30 words on a share naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// workspace. Never a fence.
pub(super) fn prefix_transfer_follows_declaration(
    declared: bool,
    export: &PluginResult<u64>,
    import: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    for answer in [export, import] {
        match serving_support_follows_declaration(declared, answer, fenced) {
            CheckOutcome::Held => {}
            other => return other,
        }
    }
    CheckOutcome::Held
}

/// **What check 52 admits** (ABI 49), in check 22's terms for each word: `export`, `import` and
/// `limits` are the three group 43 words on a seat naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// workspace. Never a fence. Then [`seat_image_admission_holds`].
pub fn seat_image_follows_declaration(
    declared: bool,
    export: &PluginResult<u64>,
    import: &PluginResult<crate::plugin::repr::SeatImageAnswerRepr>,
    limits: &PluginResult<crate::plugin::repr::SeatImageLimitsRepr>,
    fenced: bool,
) -> CheckOutcome {
    let import = import
        .as_ref()
        .map(|answer| answer.positions)
        .map_err(Clone::clone);
    let limits = limits
        .as_ref()
        .map(|answer| answer.window_bytes)
        .map_err(Clone::clone);
    for answer in [export, &import, &limits] {
        match serving_support_follows_declaration(declared, answer, fenced) {
            CheckOutcome::Held => {}
            other => return other,
        }
    }
    seat_image_admission_holds()
}

/// **What check 54 admits** (ABI 56), in check 22's terms for each word: `spill` is `spill_seat` on a context naming no
/// workspace, `stage` is `plan_stage_working_set` asked a span of no stages. Undeclared, a refusal (for the stage word the
/// host's undeclared-capability refusal); declared, an `INVALID` refusal (the workspace's, the span's). Never a fence.
/// Then the host's admission of hostile stage questions.
pub fn seat_spill_and_stage_working_set_follow_declaration(
    (spill_declared, stage_declared): (bool, bool),
    (spill, stage): (&PluginResult<u64>, &PluginResult<u64>),
    fenced: bool,
) -> CheckOutcome {
    // the spill's table entry is present wherever its group is offered (the lifecycle group), declared or not, so an
    // undeclared spill on no workspace may be refused for its ownership too: it must be refused, never answered
    match (spill_declared, spill) {
        (_, _) if fenced => return CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (false, Ok(_)) => return CheckOutcome::Unrefused,
        (true, Err(refusal)) if refusal.status() != crate::plugin::status::Status::INVALID => {
            return CheckOutcome::Violated(refusal.code());
        }
        _ => {}
    }
    match serving_support_follows_declaration(stage_declared, stage, fenced) {
        CheckOutcome::Held => {}
        other => return other,
    }
    stage_working_set_admission_holds()
}

/// **What check 55 admits** (ABI 59): `spill` and `zero` are `spill_prefix` on a share naming no workspace, asked one
/// block and zero blocks. Both are refused whatever the declaration (the table entry is present wherever group 28 is
/// offered, so an undeclared spill may be refused for its ownership too), and with `prefix-spill` declared the refusal is
/// `INVALID`. Never a fence. Then [`prefix_spill_admission_holds`].
pub fn prefix_spill_follows_declaration(
    declared: bool,
    (spill, zero): (&PluginResult<u64>, &PluginResult<u64>),
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    for answer in [spill, zero] {
        match (declared, answer) {
            (_, Ok(_)) => return CheckOutcome::Unrefused,
            (true, Err(refusal)) if refusal.status() != crate::plugin::status::Status::INVALID => {
                return CheckOutcome::Violated(refusal.code());
            }
            _ => {}
        }
    }
    prefix_spill_admission_holds()
}

/// **What check 56 admits** (ABI 66): `stray` is `set_disk_directory` on a load nobody began. It is refused whatever the
/// declaration: undeclared as an undeclared capability (`UNSUPPORTED`), declared for its ownership (never `UNSUPPORTED`).
/// Never a fence. Then [`disk_directory_admission_holds`].
pub fn disk_directory_follows_declaration(
    declared: bool,
    stray: &PluginResult<()>,
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    match (declared, stray) {
        (_, Ok(())) => return CheckOutcome::Unrefused,
        (false, Err(refusal)) if refusal.status() != crate::plugin::status::Status::UNSUPPORTED => {
            return CheckOutcome::Violated(refusal.code());
        }
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::UNSUPPORTED => {
            return CheckOutcome::Violated(refusal.code());
        }
        _ => {}
    }
    disk_directory_admission_holds()
}

/// **What check 57 admits** (ABI 67): the three words on a seat no load minted are refused, whatever the declaration,
/// and nothing fences.
pub fn tensor_graph_async_follows_declaration(
    words: &[PluginResult<()>],
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if words.iter().any(Result::is_ok) {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **Check 58** (ABI 67): a graph call in flight answers the run. See
/// [`ConformanceCheck::TensorGraphAsyncAnswersTheRun`]; held without a load where the group is not declared.
fn tensor_graph_async_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
    declared: bool,
) -> CheckOutcome {
    use crate::plugin::status::Status;
    // a fenced adapter answers as itself in either hosting mode, as every check after a fence does
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if !declared {
        return CheckOutcome::Held;
    }
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let (inputs, outputs) = conformance_graph_ports();
    let load = conformance_graph_load(&inputs, &outputs, 2, 4);
    let answer = match adapter.begin_graph_load(
        device,
        context,
        conformance_graph_manifest(),
        conformance_graph_manifest_hash(),
        &load,
    ) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = adapter.write_model_chunk(
        answer.load,
        context,
        0,
        0,
        CONFORMANCE_GRAPH_PAYLOAD,
        conformance_graph_chunk_hash(),
    ) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(answer.load, answer.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot: 0,
        waiting: 0,
    };
    let solo = run_conformance_graph(adapter, &seat, 2, 2.5, 0.0, 24);
    let held = (|| {
        let solo = solo.clone()?;
        let first = ConformanceGraphCall::new(2, 2.5, 0.0, 24)?;
        let second = ConformanceGraphCall::new(1, 0.75, 1.0, 12)?;
        first.enqueue(adapter, &seat, 1)?;
        second.enqueue(adapter, &SeatContextRepr { slot: 1, ..seat }, 2)?;
        // two in flight: a third, a run and a release of the load wait, with no effect
        let busy = |result: PluginResult<()>| matches!(result, Err(ref refusal) if refusal.status() == Status::BUSY);
        let third = ConformanceGraphCall::new(1, 0.0, 0.0, 12)?;
        let third = third.enqueue(adapter, &SeatContextRepr { slot: 1, ..seat }, 3);
        let run = run_conformance_graph(adapter, &seat, 1, 0.0, 0.0, 12).map(|_| ());
        let release = adapter.release_workspace(answer.workspace, context);
        let polled = adapter.poll_graph(&seat, 1)?;
        let second_answer = second.collect(adapter, &SeatContextRepr { slot: 1, ..seat }, 2)?;
        let first_answer = first.collect(adapter, &seat, 1)?;
        let stale = adapter.poll_graph(&seat, 1).map(|_| ());
        Ok((
            busy(third) && busy(run) && busy(release),
            polled.admit().is_ok(),
            first_answer == solo,
            second_answer == (vec![0.75, 1.75, 2.75], 2.0, vec![]),
            matches!(stale, Err(ref refusal) if refusal.status() == Status::INVALID),
        ))
    })();
    // **whatever was left in flight is collected before the release** (a backend's bug is this check's violation, never a
    // leaked load the later checks and the teardown trip over): a ticket already collected answers its refusal, ignored
    if held.is_err() {
        for ticket in [1, 2, 3] {
            for capacity in [24, 12] {
                if let Ok(call) = ConformanceGraphCall::new(1, 0.0, 0.0, capacity) {
                    for slot in [0, 1] {
                        let _ = call.collect(adapter, &SeatContextRepr { slot, ..seat }, ticket);
                    }
                }
            }
        }
    }
    let fenced = adapter.terminally_fenced();
    let released = adapter
        .release_workspace(answer.workspace, context)
        .and_then(|()| adapter.release_model(model, context));
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    match (held, released) {
        (Err(refusal), _) | (_, Err(refusal)) => violated(refusal),
        (Ok((true, true, true, true, true)), Ok(())) => CheckOutcome::Held,
        (Ok(_), Ok(())) => CheckOutcome::Unrefused,
    }
}

/// **One call of the conformance graph held in flight** (check 58): its inputs, kept until its collect.
struct ConformanceGraphCall {
    rows: u64,
    identity: crate::plugin::graph::TensorStorage,
    state: crate::plugin::graph::TensorStorage,
    identity_capacity: usize,
}

impl ConformanceGraphCall {
    fn new(rows: u64, first: f32, state: f32, identity_capacity: usize) -> PluginResult<Self> {
        use crate::plugin::graph::TensorStorage;
        let function = crate::plugin::groups::GroupFunction::EnqueueGraph;
        let words = |values: &[f32]| -> Vec<u8> {
            values
                .iter()
                .flat_map(|value| value.to_le_bytes())
                .collect()
        };
        let identity: Vec<f32> = (0..rows.saturating_mul(3))
            .map(|index| first + index as f32)
            .collect();
        Ok(Self {
            rows,
            identity: TensorStorage::copied(&words(&identity), function)?,
            state: TensorStorage::copied(&words(&[state]), function)?,
            identity_capacity,
        })
    }

    fn inputs(&self) -> [crate::plugin::graph::GraphTensor<'_>; 2] {
        use crate::plugin::graph::{GRAPH_DTYPE_F32, GraphTensor};
        let mut rows = [0_u64; 8];
        rows[0] = self.rows;
        rows[1] = 3;
        let mut one = [0_u64; 8];
        one[0] = 1;
        [
            GraphTensor {
                port: 0,
                dtype: GRAPH_DTYPE_F32,
                rank: 2,
                shape: rows,
                bytes: self.identity.as_bytes(),
            },
            GraphTensor {
                port: 1,
                dtype: GRAPH_DTYPE_F32,
                rank: 1,
                shape: one,
                bytes: self.state.as_bytes(),
            },
        ]
    }

    fn storage(&self) -> PluginResult<[crate::plugin::graph::TensorStorage; 3]> {
        use crate::plugin::graph::TensorStorage;
        let function = crate::plugin::groups::GroupFunction::EnqueueGraph;
        Ok([
            TensorStorage::zeroed(self.identity_capacity, function)?,
            TensorStorage::zeroed(4, function)?,
            TensorStorage::zeroed(32, function)?,
        ])
    }

    fn enqueue(
        &self,
        adapter: &mut dyn WorkerTransport,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<()> {
        let inputs = self.inputs();
        let [mut identity, mut state, mut values] = self.storage()?;
        let mut outputs = [
            conformance_output(0, identity.as_bytes_mut()),
            conformance_output(1, state.as_bytes_mut()),
            conformance_output(2, values.as_bytes_mut()),
        ];
        let mut requests = [crate::plugin::graph::GraphRequest {
            inputs: &inputs,
            outputs: &mut outputs,
        }];
        adapter.enqueue_graph(seat, &mut requests, ticket)
    }

    fn collect(
        &self,
        adapter: &mut dyn WorkerTransport,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<(Vec<f32>, f32, Vec<f32>)> {
        let floats = |output: &crate::plugin::graph::GraphOutput<'_>| -> Vec<f32> {
            output
                .bytes
                .get(..usize::try_from(output.written).unwrap_or(usize::MAX))
                .unwrap_or(&[])
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect()
        };
        let [mut identity, mut state, mut values] = self.storage()?;
        let mut outputs = [
            conformance_output(0, identity.as_bytes_mut()),
            conformance_output(1, state.as_bytes_mut()),
            conformance_output(2, values.as_bytes_mut()),
        ];
        let mut requests = [crate::plugin::graph::GraphRequest {
            inputs: &[],
            outputs: &mut outputs,
        }];
        adapter.collect_graph(seat, ticket, &mut requests)?;
        let [identity_answer, state_answer, values_answer] = &outputs;
        Ok((
            floats(identity_answer),
            floats(state_answer).first().copied().unwrap_or(f32::NAN),
            floats(values_answer),
        ))
    }
}

/// **Check 56's hostile rows**: the host's admission of a directory refuses an empty one, a relative one, one holding a
/// NUL, bytes past its length and a nonzero reserved word, and admits a sound one.
pub fn disk_directory_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::DiskDirectoryRepr;
    let Ok(sound) = DiskDirectoryRepr::of("/var/tmp") else {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    };
    if sound.admit().is_err() || sound.directory() != Ok("/var/tmp") {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    if ["", "var/tmp", "/var/\0tmp"]
        .iter()
        .any(|path| DiskDirectoryRepr::of(path).is_ok())
    {
        return CheckOutcome::Unrefused;
    }
    let mut trailing = sound;
    trailing.directory[DiskDirectoryRepr::DIRECTORY_CAPACITY - 1] = b'x';
    let broken = [
        DiskDirectoryRepr {
            directory_len: 0,
            ..sound
        },
        DiskDirectoryRepr {
            reserved: 1,
            ..sound
        },
        DiskDirectoryRepr {
            directory_len: DiskDirectoryRepr::DIRECTORY_CAPACITY as u32 + 1,
            ..sound
        },
        trailing,
    ];
    if broken.iter().any(|directory| directory.admit().is_ok()) {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **Check 55's hostile rows**: the host's admission of a spill's share refuses positions, a zero handle, a zero owner
/// and an unknown scope, and admits a sound one.
pub fn prefix_spill_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::PrefixShareRepr;
    let function = crate::plugin::groups::GroupFunction::SpillPrefix;
    let sound = PrefixShareRepr {
        struct_size: std::mem::size_of::<PrefixShareRepr>(),
        security: crate::plugin::repr::SecurityEnvelope {
            security_context: 1,
            tenant: 1,
        },
        device_incarnation: 1,
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        scope: PrefixShareRepr::SCOPE_CONTEXT,
        handle: 1,
        positions: 0,
        owner_tenant: 1,
        owner_context: 1,
    };
    if sound.admit(function).is_err() {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    let broken = [
        PrefixShareRepr {
            positions: 16,
            ..sound
        },
        PrefixShareRepr { handle: 0, ..sound },
        PrefixShareRepr {
            owner_tenant: 0,
            ..sound
        },
        PrefixShareRepr {
            scope: PrefixShareRepr::SCOPE_ALL + 1,
            ..sound
        },
    ];
    if broken.iter().any(|share| share.admit(function).is_ok()) {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **Check 54's hostile rows**: the host's admission of a stage question refuses a span whose stage zero is another
/// device, whose last stage ends short of the layers or whose destination is not one a stage, and admits a sound one.
pub fn stage_working_set_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::{DeviceHandle, DeviceStageRepr, admit_stage_working_set_question};
    let first = DeviceHandle::new(1, 1);
    let second = DeviceHandle::new(2, 1);
    let span = [
        DeviceStageRepr::new(first, 4),
        DeviceStageRepr::new(second, 8),
    ];
    if admit_stage_working_set_question(first, 8, &span, 2).is_err() {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    let broken = [
        admit_stage_working_set_question(second, 8, &span, 2),
        admit_stage_working_set_question(first, 9, &span, 2),
        admit_stage_working_set_question(first, 8, &span, 1),
        admit_stage_working_set_question(first, 8, &span[..1], 1),
    ];
    if broken.iter().any(Result::is_ok) {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **What check 53 admits** (ABI 54), in check 22's terms for each word: `poll`, `collect` and `limits` are three
/// group 44 words on a context naming no workspace. Undeclared, the host's undeclared-capability refusal is the only
/// admissible answer; declared, the host's refusal of the workspace. Never a fence. Then
/// [`prefix_transfer_async_admission_holds`].
pub fn prefix_transfer_async_follows_declaration(
    declared: bool,
    poll: &PluginResult<crate::plugin::repr::TransferStateRepr>,
    collect: &PluginResult<crate::plugin::repr::TransferAnswerRepr>,
    limits: &PluginResult<crate::plugin::repr::TransferAsyncLimitsRepr>,
    fenced: bool,
) -> CheckOutcome {
    let poll = poll
        .as_ref()
        .map(|answer| answer.bytes_moved)
        .map_err(Clone::clone);
    let collect = collect
        .as_ref()
        .map(|answer| answer.positions)
        .map_err(Clone::clone);
    let limits = limits
        .as_ref()
        .map(|answer| answer.max_in_flight)
        .map_err(Clone::clone);
    for answer in [&poll, &collect, &limits] {
        match serving_support_follows_declaration(declared, answer, fenced) {
            CheckOutcome::Held => {}
            other => return other,
        }
    }
    prefix_transfer_async_admission_holds()
}

/// **Check 53's hostile rows**: the one admission both sides hold a poll record, a collect answer, a limits record, a
/// move's segments and (ABI 60) an import's window to refuses every broken one and admits the sound ones.
pub fn prefix_transfer_async_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::{
        TRANSFER_DONE, TRANSFER_FAILED, TRANSFER_KIND_EXPORT, TRANSFER_KIND_IMPORT,
        TRANSFER_PENDING, TransferAnswerRepr, TransferAsyncLimitsRepr, TransferSegmentRepr,
        TransferStateRepr,
    };
    let image = 3 * 4096;
    let state = |state, code, moved| TransferStateRepr::of(state, code, moved);
    let sound_states = [
        state(TRANSFER_PENDING, 0, 0),
        state(TRANSFER_PENDING, 0, 4096),
        state(TRANSFER_DONE, 0, image),
        state(TRANSFER_FAILED, 1, 4096),
    ];
    let broken_states = [
        state(TRANSFER_PENDING, 0, image + 1),
        state(TRANSFER_DONE, 0, image - 1),
        state(TRANSFER_FAILED, 0, 0),
        state(TRANSFER_PENDING, 1, 0),
        state(7, 0, 0),
        TransferStateRepr {
            reserved: 1,
            ..state(TRANSFER_DONE, 0, image)
        },
    ];
    let answer = |kind, landed, image_bytes, positions| TransferAnswerRepr {
        struct_size: std::mem::size_of::<TransferAnswerRepr>(),
        kind,
        landed,
        image_bytes,
        positions,
        offset: 0,
        length: image_bytes,
        reserved: 0,
    };
    let sound_answers = [
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_IMPORT, 1, image, 48),
        ),
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_IMPORT, 0, image, 0),
        ),
        (
            TRANSFER_KIND_EXPORT,
            answer(TRANSFER_KIND_EXPORT, 1, image, 0),
        ),
    ];
    let broken_answers = [
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_EXPORT, 1, image, 0),
        ),
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_IMPORT, 2, image, 48),
        ),
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_IMPORT, 1, image + 1, 48),
        ),
        (
            TRANSFER_KIND_IMPORT,
            answer(TRANSFER_KIND_IMPORT, 0, image, 48),
        ),
        (
            TRANSFER_KIND_EXPORT,
            answer(TRANSFER_KIND_EXPORT, 1, image, 48),
        ),
        // ABI 55: a window answered as another one
        (
            TRANSFER_KIND_EXPORT,
            TransferAnswerRepr {
                offset: 4096,
                ..answer(TRANSFER_KIND_EXPORT, 1, image, 0)
            },
        ),
    ];
    let limits = |max_in_flight, alignment, max_segments| TransferAsyncLimitsRepr {
        struct_size: std::mem::size_of::<TransferAsyncLimitsRepr>(),
        max_in_flight,
        alignment,
        max_segments,
        max_segment_bytes: 1 << 20,
        max_registered_bytes: 1 << 30,
        max_import_windows_per_seat: 0,
        reserved: 0,
    };
    // ABI 60: the import windows a seat may have in flight, zero for whole imports only, at most the moves in flight
    let windowed = |windows| TransferAsyncLimitsRepr {
        max_import_windows_per_seat: windows,
        ..limits(2, 4096, 64)
    };
    let sound_limits = [
        limits(2, 4096, 64),
        limits(8, 65536, 1),
        windowed(1),
        windowed(2),
    ];
    let broken_limits = [
        limits(1, 4096, 64),
        limits(2, 2048, 64),
        limits(2, 6144, 64),
        limits(2, 4096, 0),
        limits(2, 4096, 65),
        windowed(3),
    ];
    let segment = |region, offset, length| TransferSegmentRepr {
        region,
        offset,
        length,
    };
    let sound_segments =
        limits(2, 4096, 64).admits_segments(&[segment(1, 0, 4096), segment(1, 8192, 8192)], image);
    let broken_segments = [
        vec![segment(1, 0, 4096)],
        vec![segment(1, 0, 4096), segment(1, 0, 8192)],
        vec![segment(1, 100, image)],
        vec![segment(1, 0, image), segment(2, 0, 0)],
    ]
    .iter()
    .any(|segments| limits(2, 4096, 64).admits_segments(segments, image));
    // **ABI 60's import windows**: under windows a chain's window (an aligned offset below the image, an aligned end but
    // at the image's end); under none only the whole image
    let sound_imports = [
        windowed(2).admits_import_window(&[segment(1, 0, 4096)], 0, image) == Some(4096),
        windowed(2).admits_import_window(&[segment(1, 0, 8192)], 4096, image) == Some(8192),
        windowed(2).admits_import_window(&[segment(1, 0, 100)], 8192, 8192 + 100) == Some(100),
        limits(2, 4096, 64).admits_import_window(&[segment(1, 0, image)], 0, image) == Some(image),
        windowed(2).admits_import_window(&[segment(1, 0, image)], 0, image) == Some(image),
    ];
    let broken_imports = [
        // a window under whole imports only
        limits(2, 4096, 64).admits_import_window(&[segment(1, 0, 4096)], 0, image),
        // an offset off the alignment, at or past the end
        windowed(2).admits_import_window(&[segment(1, 0, 4096)], 100, image),
        windowed(2).admits_import_window(&[segment(1, 0, 4096)], image, image),
        // an end off the alignment short of the image's end, and a window past the image
        windowed(2).admits_import_window(&[segment(1, 0, 100)], 0, image),
        windowed(2).admits_import_window(&[segment(1, 0, image)], 4096, image),
    ];
    if sound_imports.contains(&false) || broken_imports.iter().any(Option::is_some) {
        return if sound_imports.contains(&false) {
            CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER)
        } else {
            CheckOutcome::Unrefused
        };
    }
    if sound_states
        .iter()
        .any(|answer| answer.admit(image).is_err())
        || sound_answers
            .iter()
            .any(|(kind, answer)| answer.admit(*kind, image, 0, image).is_err())
        || sound_limits.iter().any(|answer| answer.admit().is_err())
        || !sound_segments
    {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    if broken_states
        .iter()
        .any(|answer| answer.admit(image).is_ok())
        || broken_answers
            .iter()
            .any(|(kind, answer)| answer.admit(*kind, image, 0, image).is_ok())
        || broken_limits.iter().any(|answer| answer.admit().is_ok())
        || broken_segments
    {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **Check 52's hostile rows**: the one admission both hosting modes hold an `import_seat` answer
/// and a `get_seat_image_limits` record to refuses every broken answer and admits the sound ones.
/// A rule that lets a broken answer through is [`CheckOutcome::Unrefused`]; a rule that refuses a
/// sound one is [`CheckOutcome::Violated`] with the malformed-buffer code.
pub fn seat_image_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::{
        PREFIX_TRANSFER_WINDOW_BYTES, SeatAcquireRepr, SeatImageAnswerRepr, SeatImageLimitsRepr,
        SeatImageRepr,
    };
    let image = SeatImageRepr {
        struct_size: std::mem::size_of::<SeatImageRepr>(),
        seat: SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: SecurityEnvelope {
                tenant: 1,
                security_context: 1,
            },
            device_incarnation: 1,
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        },
        start: 16,
        len: 32,
        offset: 64,
        image_bytes: 128,
        flags: 0,
        reserved: 0,
    };
    let answer = |positions, exhausted| SeatImageAnswerRepr {
        positions,
        exhausted,
        ..SeatImageAnswerRepr::nothing()
    };
    let sound = [
        (64, answer(48, 0)),
        (64, answer(0, 0)),
        (64, answer(0, SeatAcquireRepr::EXHAUSTED_BLOCKS)),
        (32, answer(0, 0)),
    ];
    let broken = [
        (64, answer(32, 0)),
        (64, answer(48, SeatAcquireRepr::EXHAUSTED_BLOCKS)),
        (64, answer(0, 99)),
        (32, answer(48, 0)),
        (32, answer(0, SeatAcquireRepr::EXHAUSTED_STATE_PAGES)),
        (
            64,
            SeatImageAnswerRepr {
                reserved: 1,
                ..answer(48, 0)
            },
        ),
        (
            64,
            SeatImageAnswerRepr {
                struct_size: 8,
                ..answer(48, 0)
            },
        ),
    ];
    if sound
        .iter()
        .any(|(window, answer)| !image.import_answer_in_bounds(*window, answer))
    {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    if broken
        .iter()
        .any(|(window, answer)| image.import_answer_in_bounds(*window, answer))
    {
        return CheckOutcome::Unrefused;
    }
    let limits = SeatImageLimitsRepr {
        struct_size: std::mem::size_of::<SeatImageLimitsRepr>(),
        window_bytes: PREFIX_TRANSFER_WINDOW_BYTES as u64,
        max_image_bytes: 1 << 30,
        ranged: 1,
        carries_drafter: 0,
        seat_reads_unfenced: 1,
        host_tier_reachable: 1,
        reserved: 0,
    };
    if limits.admit().is_err() {
        return CheckOutcome::Violated(RefusalCode::MALFORMED_BUFFER);
    }
    let hostile = [
        SeatImageLimitsRepr {
            window_bytes: 1 << 20,
            ..limits
        },
        SeatImageLimitsRepr {
            ranged: 2,
            ..limits
        },
        SeatImageLimitsRepr {
            host_tier_reachable: 7,
            ..limits
        },
        SeatImageLimitsRepr {
            max_image_bytes: SeatImageRepr::MAX_IMAGE_BYTES + 1,
            ..limits
        },
        SeatImageLimitsRepr {
            reserved: 1,
            ..limits
        },
        SeatImageLimitsRepr::UNWRITTEN,
    ];
    if hostile.iter().any(|record| record.admit().is_ok()) {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **What check 37 admits** (ABI 30), in check 22's terms: `prefill_rows` on a seat context naming
/// no workspace. Undeclared, the host's undeclared-capability refusal is the only admissible
/// answer; declared, the host's refusal of the workspace. Never a fence.
pub(super) fn batched_prefill_follows_declaration(
    declared: bool,
    prefill: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    serving_support_follows_declaration(declared, prefill, fenced)
}

/// **What check 38 admits** (ABI 31), in check 22's terms for each word: `encode_features`,
/// `get_cross_region` and `drop_cross` on a seat context naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// workspace. Never a fence.
pub(super) fn speech_window_follows_declaration(
    declared: bool,
    encode: &PluginResult<u64>,
    region: &PluginResult<crate::plugin::repr::CrossRegionRepr>,
    release: &PluginResult<()>,
    fenced: bool,
) -> CheckOutcome {
    let region = region.as_ref().map(|_| 0_u64).map_err(Clone::clone);
    let release = release.as_ref().map(|()| 0_u64).map_err(Clone::clone);
    for answer in [encode, &region, &release] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    speech_window_admission_holds()
}

/// **Check 38's ABI 37 rows**: the one admission both hosting modes hold a `get_cross_region` answer
/// and an `encode_features` window to refuses every malformed flag word and admits a sound region of
/// embedding rows and a sound image window. A rule that lets a malformed word through is
/// [`CheckOutcome::Unrefused`]; a rule that refuses the sound one is the refusal it gave.
pub(super) fn speech_window_admission_holds() -> CheckOutcome {
    use crate::plugin::repr::{
        CROSS_REGION_FLAG_EMBEDDING_ROWS, CROSS_REGION_FLAG_IMAGE_WINDOWS,
        CROSS_REGION_FLAG_MULTI_WINDOW, CrossRegionRepr, FEATURE_WINDOW_FLAG_IMAGE_PATCHES,
        FeatureWindowInput,
    };
    let rows = CrossRegionRepr {
        struct_size: std::mem::size_of::<CrossRegionRepr>(),
        needs_cross: 1,
        bins: 128,
        frames: 3_000,
        cross_positions: 390,
        bytes: 390 * 2_048 * 2,
        flags: CROSS_REGION_FLAG_EMBEDDING_ROWS,
        row_width: 2_048,
    };
    let refused_regions = [
        CrossRegionRepr {
            row_width: 0,
            ..rows
        },
        CrossRegionRepr {
            flags: CROSS_REGION_FLAG_MULTI_WINDOW,
            ..rows
        },
        CrossRegionRepr {
            flags: CROSS_REGION_FLAG_EMBEDDING_ROWS | 8,
            ..rows
        },
        CrossRegionRepr {
            flags: CROSS_REGION_FLAG_IMAGE_WINDOWS,
            ..rows
        },
        CrossRegionRepr { flags: 0, ..rows },
    ];
    for region in refused_regions {
        if region.admit().is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    let image_rows = CrossRegionRepr {
        bins: 768,
        frames: 16_384,
        cross_positions: 4_096,
        bytes: 4_096 * 2_048 * 2,
        flags: CROSS_REGION_FLAG_EMBEDDING_ROWS
            | CROSS_REGION_FLAG_MULTI_WINDOW
            | CROSS_REGION_FLAG_IMAGE_WINDOWS,
        ..rows
    };
    for region in [rows, image_rows] {
        if let Err(refusal) = region.admit() {
            return CheckOutcome::Violated(refusal.code());
        }
    }
    let values = [0.0_f32; 12];
    let image = FeatureWindowInput::image(2, 2, 3, &values);
    let refused_windows = [
        FeatureWindowInput {
            grid_width: 3,
            ..image
        },
        FeatureWindowInput { flags: 2, ..image },
        FeatureWindowInput {
            flags: FEATURE_WINDOW_FLAG_IMAGE_PATCHES | 2,
            ..image
        },
    ];
    for window in refused_windows {
        if window.admit().is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    match image.admit() {
        Ok(()) => CheckOutcome::Held,
        Err(refusal) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **What check 39 admits** (ABI 32), in check 22's terms for each word: `step_greedy` and
/// `prefill_greedy` on a seat context naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// workspace. Never a fence.
pub(super) fn greedy_rows_follows_declaration(
    declared: bool,
    step: &PluginResult<u64>,
    prefill: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    for answer in [step, prefill] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    CheckOutcome::Held
}

/// **What check 44 admits** (ABI 39), in check 22's terms: `answer` is `share_graph_weights` on a
/// load nobody began and a model nobody sealed. Undeclared, the host's undeclared-capability
/// refusal is the only admissible answer; declared, the host's refusal of the handle. Never an
/// answer, never a fence.
pub(super) fn shared_graph_weights_follows_declaration(
    declared: bool,
    answer: &PluginResult<()>,
    fenced: bool,
) -> CheckOutcome {
    let checked = answer.as_ref().map(|()| 0_u64).map_err(Clone::clone);
    let outcome = serving_support_follows_declaration(declared, &checked, fenced);
    if outcome != CheckOutcome::Held {
        return outcome;
    }
    // The call is hostile: answering it is never admissible, declared or not.
    if answer.is_ok() {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **What check 45 admits** (ABI 41), in check 22's terms for each call: the three words of group
/// 38 on workspaces nobody holds, each hostile in its own way. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// handle or the shape. Never an answer, never a fence.
pub(super) fn seat_lifecycle_follows_declaration(
    declared: bool,
    answers: &[PluginResult<()>],
    fenced: bool,
) -> CheckOutcome {
    for answer in answers {
        let answer = answer.as_ref().map(|()| 0_u64).map_err(Clone::clone);
        let outcome = serving_support_follows_declaration(declared, &answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
        // Every call here is hostile: answering one is never admissible, declared or not.
        if answer.is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    CheckOutcome::Held
}

/// **What check 46 admits** (ABI 42), in check 22's terms for the one call: `get_refusal_reason`
/// on the opened device. Undeclared, the host's undeclared-capability refusal is the only
/// admissible answer; declared, an admitted record. Never a fence.
pub fn refusal_reason_follows_declaration(
    declared: bool,
    answer: &PluginResult<crate::plugin::repr::RefusalReasonRepr>,
    fenced: bool,
) -> CheckOutcome {
    let answer = answer.as_ref().map(|_| 0_u64).map_err(Clone::clone);
    serving_support_follows_declaration(declared, &answer, fenced)
}

/// **What check 47 admits** (ABI 43), in check 22's terms for each call: `synthesize_rows` on a
/// model handle nobody holds with one row, with no row and with one row more than a call carries.
/// Undeclared, the host's undeclared-capability refusal is the only admissible answer; declared,
/// the host's refusal of the handle or the shape. Never an answer, never a fence.
pub(super) fn speech_batch_follows_declaration(
    declared: bool,
    answers: &[PluginResult<Vec<crate::plugin::repr::SynthesisAnswerRepr>>],
    fenced: bool,
) -> CheckOutcome {
    for answer in answers {
        let answer = answer
            .as_ref()
            .map(|rows| rows.len() as u64)
            .map_err(Clone::clone);
        let outcome = serving_support_follows_declaration(declared, &answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
        // Every call here is hostile: answering one is never admissible, declared or not.
        if answer.is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    CheckOutcome::Held
}

/// **What check 48 admits** (ABI 44), in check 22's terms for each word: `enqueue_step_greedy` on a
/// seat context and an executable nobody holds, and `collect_step_greedy` of a ticket nobody
/// enqueued. Undeclared, the host's undeclared-capability refusal is the only admissible answer;
/// declared, the host's refusal of the handle or the ticket. Never a fence.
pub fn chained_greedy_follows_declaration(
    declared: bool,
    enqueue: &PluginResult<()>,
    collect: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    let enqueue = enqueue.as_ref().map(|()| 0_u64).map_err(Clone::clone);
    for answer in [&enqueue, collect] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    CheckOutcome::Held
}

/// **What check 59 admits** (ABI 70), in check 22's terms for each word: `enqueue_step_picks` on a seat context and an
/// executable nobody holds, and `collect_step_picks` of a ticket nobody enqueued (undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the handle or the
/// ticket; never a fence), and the hostile case: the host's rules ([`chained_sampled_host_rules_hold`]) must have held.
pub fn chained_sampled_follows_declaration(
    declared: bool,
    enqueue: &PluginResult<()>,
    collect: &PluginResult<u64>,
    host_rules_hold: bool,
    fenced: bool,
) -> CheckOutcome {
    let outcome = chained_greedy_follows_declaration(declared, enqueue, collect, fenced);
    if outcome != CheckOutcome::Held {
        return outcome;
    }
    if !host_rules_hold {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **The host's rules for a prompt chunk run and its answer, asked with hostile runs (check 61, ABI 72)**: every run the
/// list holds must be refused `MalformedBuffer` naming the word before a plugin is reached, the well-formed run (three
/// chunks, the last deciding) admitted owing one row, and the answer admission must refuse a count past the run and, on
/// `OK`, one short of it. Answers whether every one held.
pub fn prompt_chunk_run_host_rules_hold() -> bool {
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::hosting::admit_prefill_chunk_run_request;
    use crate::plugin::repr::{PrefillChunkInput, admit_chunk_run_answer};
    let word = GroupFunction::PrefillChunkRun;
    let tokens = [7_u32; 8];
    let chunk = |slot: u32, first: u64, len: usize, decides: bool| PrefillChunkInput {
        slot,
        decides,
        decode_row: false,
        first_position: first,
        tokens: tokens.get(..len).unwrap_or(&tokens),
        prompt_end: 12,
    };
    let refused = |chunks: &[PrefillChunkInput<'_>], rows: usize| {
        let mut storage = vec![vec![0.0_f32; 4]; rows];
        let rows: Vec<&mut [f32]> = storage.iter_mut().map(Vec::as_mut_slice).collect();
        admit_prefill_chunk_run_request(chunks, &rows)
            == Err(PluginRefusal::MalformedBuffer { function: word })
    };
    let marked = PrefillChunkInput {
        decode_row: true,
        ..chunk(0, 11, 1, true)
    };
    let other_end = PrefillChunkInput {
        prompt_end: 13,
        ..chunk(0, 4, 4, false)
    };
    let many: Vec<PrefillChunkInput<'_>> = (0..65_u64)
        .map(|at| PrefillChunkInput {
            prompt_end: 65,
            ..chunk(0, at, 1, false)
        })
        .collect();
    let wide = [0_u32; 8_192];
    let too_wide: Vec<PrefillChunkInput<'_>> = (0..17_u64)
        .map(|at| PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: at * 8_192,
            tokens: &wide,
            prompt_end: 17 * 8_192,
        })
        .collect();
    let hostile = [
        // An empty run, and two slots.
        refused(&[], 0),
        refused(&[chunk(0, 0, 4, false), chunk(1, 4, 4, false)], 0),
        // A gap and an overlap between two chunks.
        refused(&[chunk(0, 0, 4, false), chunk(0, 5, 4, false)], 0),
        refused(&[chunk(0, 0, 4, false), chunk(0, 3, 4, false)], 0),
        // A deciding chunk before the last.
        refused(&[chunk(0, 8, 2, true), chunk(0, 10, 2, false)], 1),
        // A decode-row mark.
        refused(&[chunk(0, 7, 4, false), marked], 1),
        // `prompt_end`s that differ.
        refused(&[chunk(0, 0, 4, false), other_end], 0),
        // 65 chunks, and a token total past the bound.
        refused(&many, 0),
        refused(&too_wide, 0),
        // A missing destination, and one where the run decides nothing.
        refused(&[chunk(0, 4, 4, false), chunk(0, 8, 4, true)], 0),
        refused(&[chunk(0, 0, 4, false), chunk(0, 4, 4, false)], 1),
    ];
    let well_formed = {
        let mut storage = [0.0_f32; 4];
        let rows: [&mut [f32]; 1] = [&mut storage];
        admit_prefill_chunk_run_request(
            &[
                chunk(0, 0, 4, false),
                chunk(0, 4, 4, false),
                chunk(0, 8, 4, true),
            ],
            &rows,
        ) == Ok(1)
    };
    let answers = admit_chunk_run_answer(3, 4, false).is_none()
        && admit_chunk_run_answer(3, 2, true).is_none()
        && admit_chunk_run_answer(3, 3, true).is_some()
        && admit_chunk_run_answer(3, 1, false).is_some()
        // a refusal never counts the whole run: its deciding chunk answers only on `OK`
        && admit_chunk_run_answer(3, 3, false).is_none();
    hostile.iter().all(|held| *held) && well_formed && answers
}

/// **The host's rules for `enqueue_step_picks` and `collect_step_picks`, asked with hostile calls (check 59)**: every
/// enqueue the list holds must be refused `MalformedBuffer` before a plugin is reached, the well-formed mix admitted
/// with its counts, and the answer admission must refuse another count and a record that breaks its own rule. Answers
/// whether every one held.
pub fn chained_sampled_host_rules_hold() -> bool {
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::hosting::{admit_enqueue_step_picks_request, admit_step_picks_answer};
    use crate::plugin::repr::{
        CHAINED_TOKEN_GIVEN, CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, GreedyPickRepr,
        SampledPickRepr, SamplingParamsRepr,
    };
    let word = GroupFunction::EnqueueStepPicks;
    let step = |slot: u32, position: u64, source: u32| ChainedStepRepr {
        struct_size: std::mem::size_of::<ChainedStepRepr>(),
        slot,
        token: if source == CHAINED_TOKEN_GIVEN { 1 } else { 0 },
        position,
        token_source: source,
        reserved: 0,
    };
    let steps = [
        step(0, 4, CHAINED_TOKEN_GIVEN),
        step(1, 9, CHAINED_TOKEN_PREVIOUS_PICK),
        step(2, 3, CHAINED_TOKEN_GIVEN),
    ];
    let zero = SamplingParamsRepr::default();
    let draw = |position: u64| SamplingParamsRepr {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 0,
        soft_cap: 0.0,
        seed: 7,
        position,
    };
    let refused = |kinds: &[u8], params: &[SamplingParamsRepr]| {
        admit_enqueue_step_picks_request(&steps, kinds, params, true, word)
            == Err(PluginRefusal::MalformedBuffer { function: word })
    };
    let cold = SamplingParamsRepr {
        temperature: 0.0,
        ..draw(9)
    };
    let hostile = [
        // A kind of zero (a row: a chained step answers a pick) and a kind past two.
        refused(&[0, 2, 1], &[zero, draw(9), zero]),
        refused(&[1, 3, 1], &[zero, draw(9), zero]),
        // Parameters beside a greedy pick that are not zero.
        refused(&[1, 2, 1], &[draw(4), draw(9), zero]),
        // Inadmissible parameters beside a sampled pick.
        refused(&[1, 2, 1], &[zero, cold, zero]),
        // Kind or parameter counts that are not the steps'.
        refused(&[1, 2], &[zero, draw(9), zero]),
        refused(&[1, 2, 1], &[zero, draw(9)]),
    ];
    let well_formed =
        admit_enqueue_step_picks_request(&steps, &[1, 2, 2], &[zero, draw(9), draw(3)], true, word)
            == Ok((1, 2));
    let row = [1.0_f32, 2.0, 3.0, 4.0];
    let greedy = [GreedyPickRepr::of_row(&row)];
    let sampled = [
        SampledPickRepr::of_row(&row, &draw(9)),
        SampledPickRepr::of_row(&row, &draw(3)),
    ];
    let broken = [SampledPickRepr {
        reserved: 1,
        ..sampled[0]
    }];
    let answers = admit_step_picks_answer(3, &greedy, &sampled)
        && !admit_step_picks_answer(2, &greedy, &sampled)
        && !admit_step_picks_answer(2, &greedy, &broken);
    hostile.iter().all(|held| *held) && well_formed && answers
}

/// **What check 43 admits** (ABI 38), in check 22's terms for each call: `attach_tower` on text
/// contexts nobody holds, each hostile in its own way. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of the
/// handle or the shape. Never an answer, never a fence.
pub(super) fn tower_attachment_follows_declaration(
    declared: bool,
    answers: &[PluginResult<()>],
    fenced: bool,
) -> CheckOutcome {
    for answer in answers {
        let answer = answer.as_ref().map(|()| 0_u64).map_err(Clone::clone);
        let outcome = serving_support_follows_declaration(declared, &answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
        // Every call here is hostile: answering one is never admissible, declared or not.
        if answer.is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    CheckOutcome::Held
}

/// **What check 42 admits** (ABI 36), in check 22's terms for each word: the four words of group 35
/// on a seat context and an executable nobody holds, and a ticket nobody enqueued. Undeclared, the
/// host's undeclared-capability refusal is the only admissible answer; declared, the host's refusal
/// of the handle or the ticket. Never a fence.
pub(super) fn async_step_follows_declaration(
    declared: bool,
    enqueue_step: &PluginResult<()>,
    enqueue_encode: &PluginResult<()>,
    poll: &PluginResult<crate::plugin::repr::StepStateRepr>,
    collect: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    let enqueue_step = enqueue_step.as_ref().map(|()| 0_u64).map_err(Clone::clone);
    let enqueue_encode = enqueue_encode
        .as_ref()
        .map(|()| 0_u64)
        .map_err(Clone::clone);
    let poll = poll
        .as_ref()
        .map(|state| u64::from(state.state))
        .map_err(Clone::clone);
    for answer in [&enqueue_step, &enqueue_encode, &poll, collect] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    CheckOutcome::Held
}

/// **What check 41 admits** (ABI 35), in check 22's terms for each word: `get_voice` and
/// `synthesize` on a model handle nobody holds. Undeclared, the host's undeclared-capability refusal
/// is the only admissible answer; declared, the host's refusal of the handle. Never a fence.
pub(super) fn speech_synthesis_follows_declaration(
    declared: bool,
    voice: &PluginResult<crate::plugin::repr::VoiceInfoRepr>,
    synthesis: &PluginResult<u64>,
    fenced: bool,
) -> CheckOutcome {
    let voice = voice
        .as_ref()
        .map(|info| u64::from(info.sample_rate))
        .map_err(Clone::clone);
    for answer in [&voice, synthesis] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    CheckOutcome::Held
}

/// **The host's rules for a `verify_greedy`, asked with hostile calls (check 40)**: every call the
/// first list holds must be refused `MalformedBuffer` before a plugin is reached, the well-formed
/// mix must be admitted with the rows it owes and the vocabulary its rows' width names, and an
/// answer admitted against that width must refuse a pick at or past it and a count that is not the
/// call's. Answers whether every one held.
pub(super) fn verify_greedy_host_rules_hold() -> bool {
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::hosting::{admit_verify_greedy_answer, admit_verify_greedy_request};
    use crate::plugin::repr::{GreedyPickRepr, VerifyRunInput};
    let function = GroupFunction::VerifyGreedy;
    let long = [1_u32; 33];
    let pick = GreedyPickRepr::of_row(&[1.0, 2.0, 3.0, 4.0]);
    let run = |slot: u32, tokens: &'static [u32]| VerifyRunInput {
        slot,
        first_position: 0,
        tokens,
    };
    // The host's one admission, asked with `row_count` destinations of width four.
    let ask = |runs: &[VerifyRunInput<'_>],
               picks: &[u8],
               row_count: usize,
               answers: &[GreedyPickRepr]| {
        let mut store = [[0_f32; 4]; 5];
        let rows: Vec<&mut [f32]> = store
            .iter_mut()
            .take(row_count)
            .map(|row| row.as_mut_slice())
            .collect();
        admit_verify_greedy_request(
            runs,
            picks,
            &rows,
            answers,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            function,
        )
    };
    let refused = |result: crate::plugin::error::PluginResult<(usize, u32)>| {
        result == Err(PluginRefusal::MalformedBuffer { function })
    };
    let long_run = [VerifyRunInput {
        slot: 0,
        first_position: 0,
        tokens: &long,
    }];
    let flagged_two = [run(0, &[1, 2])];
    let mixed = [run(0, &[1, 2]), run(1, &[3, 4, 5])];
    let hostile = [
        // A flag on a run of 33 tokens (one past SPECULATIVE_VERIFY_MAX_TOKENS).
        refused(ask(&long_run, &[1], 0, &[pick; 33])),
        // A short pick buffer: two flagged rows, one record.
        refused(ask(&flagged_two, &[1], 0, &[pick])),
        // A flag past one.
        refused(ask(&flagged_two, &[2], 0, &[pick, pick])),
        // Row destinations for a flagged run.
        refused(ask(&flagged_two, &[1], 2, &[pick, pick])),
        // The pick count is not the sum of the flagged runs' lengths (two flagged rows, three
        // records), and the destinations are not the others' (three unflagged rows, two rows).
        refused(ask(&mixed, &[1, 0], 3, &[pick, pick, pick])),
        refused(ask(&mixed, &[1, 0], 2, &[pick, pick])),
        // One flag for two runs.
        refused(ask(&mixed, &[1], 3, &[pick, pick])),
    ];
    let well_formed = ask(&mixed, &[1, 0], 3, &[pick, pick]) == Ok((5, 4));
    let all_flagged = ask(&mixed, &[1, 1], 0, &[pick; 5]) == Ok((5, u32::MAX));
    // The answers: the pick is admitted against the rows' width, and the count is the call's.
    let past = GreedyPickRepr { token: 4, ..pick };
    let answers_hold = admit_verify_greedy_answer(5, 5, &[pick, pick], 4, function).is_ok()
        && admit_verify_greedy_answer(5, 5, &[past, pick], 4, function).is_err()
        && admit_verify_greedy_answer(4, 5, &[pick, pick], 4, function).is_err()
        && admit_verify_greedy_answer(6, 5, &[pick, pick], 4, function).is_err();
    hostile.iter().all(|held| *held) && well_formed && all_flagged && answers_hold
}

/// **The host's rules for `step_sampled` and `verify_sampled`, asked with hostile calls (check
/// 49)**: every call the first list holds must be refused `MalformedBuffer` before a plugin is
/// reached, the well-formed mixes must be admitted with the vocabulary their rows' width names (and
/// the rows a verify owes), and an answer admitted against that width must refuse a sampled record
/// past it and a count that is not the call's. Answers whether every one held.
pub(super) fn sampled_rows_host_rules_hold() -> bool {
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::hosting::{
        admit_step_sampled_answer, admit_step_sampled_request, admit_verify_sampled_answer,
        admit_verify_sampled_request,
    };
    use crate::plugin::repr::{
        BatchedStepRepr, GreedyPickRepr, SampledPickRepr, SamplingParamsRepr, VerifyRunInput,
    };
    let step_word = GroupFunction::StepSampled;
    let verify_word = GroupFunction::VerifySampled;
    let row = [1.0_f32, 2.0, 3.0, 4.0];
    let greedy = GreedyPickRepr::of_row(&row);
    let zero = SamplingParamsRepr::default();
    let draw = SamplingParamsRepr {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 0,
        soft_cap: 0.0,
        seed: 7,
        position: 3,
    };
    let sampled = SampledPickRepr::of_row(&row, &draw);
    let step = |slot: u32| BatchedStepRepr {
        struct_size: std::mem::size_of::<BatchedStepRepr>(),
        slot,
        token: 1,
        position: 0,
    };
    let steps = [step(0), step(1), step(2)];
    // The host's one admission of a step call, asked with `row_count` destinations of width four.
    let ask_steps = |kinds: &[u8],
                     params: &[SamplingParamsRepr],
                     row_count: usize,
                     greedy: &[GreedyPickRepr],
                     sampled: &[SampledPickRepr]| {
        let mut store = [[0_f32; 4]; 4];
        let rows: Vec<&mut [f32]> = store
            .iter_mut()
            .take(row_count)
            .map(|row| row.as_mut_slice())
            .collect();
        let presence = [0_u8; 3];
        admit_step_sampled_request(
            &steps, kinds, params, &rows, greedy, sampled, &presence, true, step_word,
        )
    };
    let run = |slot: u32, tokens: &'static [u32]| VerifyRunInput {
        slot,
        first_position: 0,
        tokens,
    };
    let runs = [run(0, &[1, 2]), run(1, &[3]), run(2, &[4, 5, 6])];
    let ask_runs = |kinds: &[u8],
                    params: &[SamplingParamsRepr],
                    row_count: usize,
                    greedy: &[GreedyPickRepr],
                    sampled: &[SampledPickRepr]| {
        let mut store = [[0_f32; 4]; 6];
        let rows: Vec<&mut [f32]> = store
            .iter_mut()
            .take(row_count)
            .map(|row| row.as_mut_slice())
            .collect();
        admit_verify_sampled_request(
            &runs,
            kinds,
            params,
            &rows,
            greedy,
            sampled,
            true,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            verify_word,
        )
    };
    let step_refused = |result: crate::plugin::error::PluginResult<u32>| {
        result
            == Err(PluginRefusal::MalformedBuffer {
                function: step_word,
            })
    };
    let run_refused = |result: crate::plugin::error::PluginResult<(usize, u32)>| {
        result
            == Err(PluginRefusal::MalformedBuffer {
                function: verify_word,
            })
    };
    let cold = SamplingParamsRepr {
        temperature: 0.0,
        ..draw
    };
    let wide = SamplingParamsRepr { top_k: 5, ..draw };
    let mixed = [zero, zero, draw];
    let hostile = [
        // A kind past two.
        step_refused(ask_steps(&[0, 1, 3], &mixed, 1, &[greedy], &[])),
        run_refused(ask_runs(&[0, 1, 3], &mixed, 2, &[greedy], &[])),
        // Parameters beside a row or a greedy pick that are not zero.
        step_refused(ask_steps(
            &[0, 1, 2],
            &[draw, zero, draw],
            1,
            &[greedy],
            &[sampled],
        )),
        run_refused(ask_runs(
            &[0, 1, 2],
            &[zero, draw, draw],
            2,
            &[greedy],
            &[sampled; 3],
        )),
        // Inadmissible parameters beside a sampled pick: a temperature of zero, a top-k past the
        // row width.
        step_refused(ask_steps(
            &[0, 1, 2],
            &[zero, zero, cold],
            1,
            &[greedy],
            &[sampled],
        )),
        run_refused(ask_runs(
            &[0, 1, 2],
            &[zero, zero, wide],
            2,
            &[greedy],
            &[sampled; 3],
        )),
        // One parameter record short.
        step_refused(ask_steps(
            &[0, 1, 2],
            &[zero, zero],
            1,
            &[greedy],
            &[sampled],
        )),
        // Record and row counts that are not the kinds'.
        step_refused(ask_steps(&[0, 1, 2], &mixed, 1, &[greedy], &[])),
        step_refused(ask_steps(&[0, 1, 2], &mixed, 2, &[greedy], &[sampled])),
        run_refused(ask_runs(&[0, 1, 2], &mixed, 2, &[greedy], &[sampled; 2])),
        run_refused(ask_runs(&[0, 1, 2], &mixed, 1, &[greedy], &[sampled; 3])),
        // One kind for three entries.
        run_refused(ask_runs(&[2], &[draw], 0, &[], &[sampled; 6])),
    ];
    let well_formed = ask_steps(&[0, 1, 2], &mixed, 1, &[greedy], &[sampled]) == Ok(4)
        && ask_runs(&[0, 1, 2], &mixed, 2, &[greedy], &[sampled; 3]) == Ok((6, 4))
        && ask_runs(&[2, 2, 2], &[draw; 3], 0, &[], &[sampled; 6]) == Ok((6, u32::MAX));
    // The answers: a sampled record is admitted against the rows' width, the count is the call's.
    let past = SampledPickRepr {
        token: 4,
        ..sampled
    };
    let presence = [1_u8; 3];
    let answers_hold = admit_step_sampled_answer(
        3,
        &[0, 1, 2],
        &presence,
        &[greedy],
        &[sampled],
        4,
        step_word,
    )
    .is_ok()
        && admit_step_sampled_answer(3, &[0, 1, 2], &presence, &[greedy], &[past], 4, step_word)
            .is_err()
        && admit_verify_sampled_answer(6, 6, &[greedy], &[sampled; 3], 4, verify_word).is_ok()
        && admit_verify_sampled_answer(6, 6, &[greedy], &[past, sampled, sampled], 4, verify_word)
            .is_err()
        && admit_verify_sampled_answer(5, 6, &[greedy], &[sampled; 3], 4, verify_word).is_err();
    hostile.iter().all(|held| *held) && well_formed && answers_hold
}

/// **The host's rules for `verify_speculative` and `draft_sampled`, asked with hostile calls
/// (check 50)**: every call the first list holds must be refused `MalformedBuffer` before a plugin
/// is reached, the well-formed mix admitted with the rows it owes, and an answer that breaks a
/// record's rule refused. Answers whether every one held.
pub(super) fn speculative_sampling_host_rules_hold() -> bool {
    use crate::plugin::groups::GroupFunction;
    use crate::plugin::hosting::{
        admit_verify_speculative_answer, admit_verify_speculative_request,
    };
    use crate::plugin::repr::{
        DraftProposalRepr, SPECULATIVE_DRAWN, SPECULATIVE_KEPT, SPECULATIVE_RESIDUAL,
        SampledPickRepr, SamplingParamsRepr, SpeculativePickRepr, VerifyRunInput,
        admit_draft_sampled, admit_draft_sampled_answer,
    };
    let word = GroupFunction::VerifySpeculative;
    let draw = SamplingParamsRepr {
        temperature: 0.8,
        top_p: 0.9,
        top_k: 0,
        soft_cap: 0.0,
        seed: 7,
        position: 3,
    };
    let row = [1.0_f32, 2.0, 3.0, 4.0];
    let sampled = SampledPickRepr::of_row(&row, &draw);
    let run = |slot: u32, tokens: &'static [u32]| VerifyRunInput {
        slot,
        first_position: 0,
        tokens,
    };
    // a run of kind three judging tokens 2 and 3, a run of kind two
    let runs = [run(0, &[1, 2, 3]), run(1, &[3])];
    let point = DraftProposalRepr::point;
    let ask = |kinds: &[u8], proposals: &[DraftProposalRepr], speculative: usize, sampled_count| {
        let records = vec![SpeculativePickRepr::default(); speculative];
        let picks = vec![sampled; sampled_count];
        admit_verify_speculative_request(
            &runs,
            kinds,
            &[draw, draw],
            proposals,
            &[],
            &[],
            &picks,
            &records,
            true,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
            word,
        )
    };
    let refused =
        |result: crate::plugin::error::PluginResult<(usize, u32)>| -> bool { result.is_err() };
    let mut weightless = point(3);
    weightless.count = 2;
    weightless.ids[1] = 9;
    weightless.scores[0] = -1000.0;
    let hostile = [
        // A kind past three.
        refused(ask(&[4, 2], &[point(2), point(3)], 3, 1)),
        // A proposal record short, and one past the runs' tokens.
        refused(ask(&[3, 2], &[point(2)], 3, 1)),
        refused(ask(&[3, 2], &[point(2), point(3), point(1)], 3, 1)),
        // A record naming another token than the run's.
        refused(ask(&[3, 2], &[point(2), point(1)], 3, 1)),
        // A record whose token weighs nothing under the draw.
        refused(ask(&[3, 2], &[point(2), weightless], 3, 1)),
        // Speculative records that are not the run's rows.
        refused(ask(&[3, 2], &[point(2), point(3)], 2, 1)),
        // A draft of no records, and parameters that are not a draw's.
        admit_draft_sampled(&draw, 0).is_err(),
        admit_draft_sampled(&SamplingParamsRepr::default(), 2).is_err(),
    ];
    let well_formed = ask(&[3, 2], &[point(2), point(3)], 3, 1) == Ok((4, u32::MAX));
    let record = |token: u32, verdict: u32| SpeculativePickRepr {
        token,
        verdict,
        candidates: 4,
        reserved: 0,
    };
    let drafts = [Some(2), Some(3), None];
    let answer = |records: &[SpeculativePickRepr]| {
        admit_verify_speculative_answer(4, 4, &[], &[sampled], records, &drafts, 10, word)
    };
    let drafted = DraftProposalRepr::drawn(&[4, 5, 6], &[1.0, 0.5, 0.0], &draw);
    let answers_hold = answer(&[
        record(2, SPECULATIVE_KEPT),
        record(7, SPECULATIVE_RESIDUAL),
        record(1, SPECULATIVE_DRAWN),
    ])
    .is_ok()
        && answer(&[
            record(5, SPECULATIVE_KEPT),
            record(3, SPECULATIVE_KEPT),
            record(1, SPECULATIVE_DRAWN),
        ])
        .is_err()
        && answer(&[
            record(2, SPECULATIVE_KEPT),
            record(3, SPECULATIVE_RESIDUAL),
            record(1, SPECULATIVE_DRAWN),
        ])
        .is_err()
        && drafted.is_some_and(|drafted| {
            let mut other = drafted;
            other.token = if drafted.token == 4 { 5 } else { 4 };
            admit_draft_sampled_answer(1, &draw, &[drafted], 10).is_ok()
                && admit_draft_sampled_answer(1, &draw, &[other], 10).is_err()
                && admit_draft_sampled_answer(2, &draw, &[drafted], 10).is_err()
        });
    hostile.iter().all(|held| *held) && well_formed && answers_hold
}

/// **What check 50 admits** (ABI 46), in check 49's terms for `verify_speculative` and
/// `draft_sampled`.
pub fn speculative_sampling_follows_declaration(
    declared: bool,
    verify: &PluginResult<u64>,
    draft: &PluginResult<u64>,
    hostile: &[PluginResult<u64>],
    host_rules_hold: bool,
    fenced: bool,
) -> CheckOutcome {
    sampled_rows_follows_declaration(declared, verify, draft, hostile, host_rules_hold, fenced)
}

/// **The routed shape check 51 asks a unit plan for** (ABI 47): [`conformance_shape`] with eight
/// experts of width 32 on both layers, a sigmoid-gated shared expert and a stream block, so a
/// backend that places by unit has units of every class to answer for.
#[must_use]
pub const fn conformance_unit_shape() -> crate::plugin::repr::ModelShapeRepr {
    let mut shape = conformance_shape();
    shape.moe = crate::plugin::repr::MoeShapeRepr {
        moe_present: 1,
        expert_count: 8,
        top_k: 2,
        expert_width: 32,
        shared_experts: 1,
        shared_width: 32,
        moe_layers: 2,
        shared_gate: 1,
    };
    shape.stream = crate::plugin::repr::StreamShapeRepr {
        stream_present: 1,
        branches: 4,
        branch_rank: 8,
        index_heads: 4,
        index_kv_heads: 1,
        index_head_dim: 16,
        index_budget: 64,
        index_block: 4,
        table_layer: 1,
        table_rows: 1024,
        table_width: 64,
        table_heads: 4,
        table_conv_kernel: 4,
        table_conv_dilation: 3,
        draft_layers: 1,
        reserved: 0,
    };
    shape
}

/// **The host's rules for the unit-tier words, asked with hostile values (check 51)**: every value
/// the lists hold must be refused, the well-formed ones admitted. Answers whether every one held.
pub fn unit_tiers_host_rules_hold() -> bool {
    use crate::plugin::repr::{
        UNIT_CLASS_EMBEDDING_ROW, UNIT_CLASS_EXPERT, UNIT_CLASS_TABLE_ROW, UnitClassRepr,
        UnitHomeCountsRepr, UnitHomesRepr, UnitTierLedgerRepr, UnitTierPlanRepr, admit_unit_tiers,
    };
    const fn counts(card: u64, host: u64, disk: u64) -> UnitHomeCountsRepr {
        UnitHomeCountsRepr { card, host, disk }
    }
    let mut homes = UnitHomesRepr {
        struct_size: std::mem::size_of::<UnitHomesRepr>(),
        classes: [counts(0, 0, 0); crate::plugin::repr::UNIT_CLASSES],
        card_pool_slots: 4,
        host_cache_slots: 2,
        profile_present: 1,
        reserved: 0,
        profile: hash_of(51),
    };
    homes.classes[UNIT_CLASS_EXPERT] = counts(16, 6, 2);
    homes.classes[UNIT_CLASS_TABLE_ROW] = counts(0, 0, 1024);
    homes.classes[UNIT_CLASS_EMBEDDING_ROW] = counts(0, 64, 0);
    let homes_refused = |change: fn(&mut UnitHomesRepr)| {
        let mut hostile = homes;
        change(&mut hostile);
        hostile.admit().is_err()
    };
    let mut plan = UnitTierPlanRepr {
        struct_size: std::mem::size_of::<UnitTierPlanRepr>(),
        classes: [UnitClassRepr::default(); crate::plugin::repr::UNIT_CLASSES],
        fixed_bytes: 4,
        profile_counts: 24,
    };
    plan.classes[UNIT_CLASS_EXPERT] = UnitClassRepr {
        unit_bytes: 4096,
        units: 24,
    };
    let plan_refused = |change: fn(&mut UnitTierPlanRepr), profile: usize| {
        let mut hostile = plan;
        change(&mut hostile);
        hostile.admit(profile).is_err()
    };
    let mut ledger = UnitTierLedgerRepr {
        struct_size: std::mem::size_of::<UnitTierLedgerRepr>(),
        ..UnitTierLedgerRepr::UNWRITTEN
    };
    ledger.classes[UNIT_CLASS_EXPERT].disk_bytes = 8192;
    let hostile = [
        homes_refused(|h| h.struct_size = 8),
        homes_refused(|h| h.reserved = 1),
        homes_refused(|h| h.classes[UNIT_CLASS_EXPERT] = counts(0, 0, 0)),
        homes_refused(|h| {
            h.classes[UNIT_CLASS_EXPERT] = counts(24, 0, 0);
        }),
        homes_refused(|h| {
            h.classes[UNIT_CLASS_EXPERT].disk = 0;
            h.classes[UNIT_CLASS_TABLE_ROW] = counts(0, 1024, 0);
        }),
        homes_refused(|h| h.profile_present = 0),
        homes_refused(|h| h.profile_present = 2),
        homes_refused(|h| h.classes[UNIT_CLASS_EXPERT].card = u64::MAX),
        plan_refused(|p| p.struct_size = 8, 24),
        plan_refused(|p| p.profile_counts = 25, 24),
        plan_refused(|_| {}, 23),
        plan_refused(|p| p.classes[UNIT_CLASS_EXPERT].units = 0, 0),
        plan_refused(|p| p.classes[UNIT_CLASS_TABLE_ROW].units = 3, 24),
        plan_refused(
            |p| {
                p.classes[UNIT_CLASS_EXPERT].unit_bytes = u64::MAX;
            },
            24,
        ),
        admit_unit_tiers(&ledger, 8191, true).is_err(),
        admit_unit_tiers(&ledger, 1 << 20, false).is_err(),
        admit_unit_tiers(&UnitTierLedgerRepr::UNWRITTEN, 0, false).is_err(),
    ];
    let mut no_profile = homes;
    no_profile.profile_present = 0;
    no_profile.profile = ContentHashRepr::ZERO;
    let mut no_profile_plan = plan;
    no_profile_plan.profile_counts = 0;
    let well_formed = homes.admit().is_ok()
        && no_profile.admit().is_ok()
        && plan.admit(24).is_ok()
        && no_profile_plan.admit(0).is_ok()
        && admit_unit_tiers(&ledger, 8192, true).is_ok()
        && admit_unit_tiers(
            &UnitTierLedgerRepr {
                struct_size: std::mem::size_of::<UnitTierLedgerRepr>(),
                ..UnitTierLedgerRepr::UNWRITTEN
            },
            0,
            false,
        )
        .is_ok();
    hostile.iter().all(|held| *held) && well_formed
}

/// **What check 51 admits** (ABI 47), in check 25's terms: `plan` is the plan word asked for the
/// routed conformance shape with no profile; `never` holds the answers that must never be `Ok`,
/// whatever the declaration. Undeclared, the host's undeclared-capability refusal of the plan is
/// the only admissible answer; declared, the plan is admitted without a fence or refused
/// `INVALID`. The host's own rules must hold either way.
pub fn unit_tiers_follows_declaration(
    declared: bool,
    plan: &PluginResult<crate::plugin::repr::UnitTierPlanRepr>,
    never: &[PluginResult<()>],
    host_rules_hold: bool,
    fenced: bool,
) -> CheckOutcome {
    if !host_rules_hold || never.iter().any(Result::is_ok) {
        return CheckOutcome::Unrefused;
    }
    match (declared, plan) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (_, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Ok(_)) => CheckOutcome::Held,
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::INVALID => {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **Check 51, asked of any adapter** (ABI 47): the plan word for the routed conformance shape,
/// about no manifest and past the profile bound; the homes word on a load nobody began; and the
/// tiers word on a seat nobody holds.
fn unit_tiers_check_held<A: BackendAdapter + TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    device: crate::plugin::repr::DeviceHandle,
    expected_predicates: u128,
    security: SecurityEnvelope,
    source_operation: crate::plugin::repr::SourceOperationContext,
) -> CheckOutcome {
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::WeightStreaming.bit())
        | (1 << CapabilityPredicate::UnitTiers.bit());
    let shape = conformance_unit_shape();
    let manifest = b"plugin-conformance-manifest";
    let address = hash_of(51);
    let plan = adapter.plan_unit_tiers(device, &shape, manifest, address, &[]);
    let no_manifest = adapter
        .plan_unit_tiers(device, &shape, &[], address, &[])
        .map(|_| ());
    let past_the_bound = vec![1_u32; crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS + 1];
    let too_long = adapter
        .plan_unit_tiers(device, &shape, manifest, address, &past_the_bound)
        .map(|_| ());
    let context = crate::plugin::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: device.generation(),
        source_operation,
    };
    let mut homes = crate::plugin::repr::UnitHomesRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::UnitHomesRepr>(),
        classes: [crate::plugin::repr::UnitHomeCountsRepr::default();
            crate::plugin::repr::UNIT_CLASSES],
        card_pool_slots: 0,
        host_cache_slots: 0,
        profile_present: 0,
        reserved: 0,
        profile: ContentHashRepr::ZERO,
    };
    homes.classes[crate::plugin::repr::UNIT_CLASS_EXPERT].card = 24;
    let stray =
        adapter.set_unit_homes(crate::plugin::repr::ModelLoadHandle::NULL, &context, &homes);
    let stray_seat = adapter
        .get_unit_tiers(&SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        })
        .map(|_| ());
    unit_tiers_follows_declaration(
        expected_predicates & mask == mask,
        &plan,
        &[no_manifest, too_long, stray, stray_seat],
        unit_tiers_host_rules_hold(),
        adapter.terminally_fenced(),
    )
}

/// **What check 49 admits** (ABI 45), in check 22's terms for `step_sampled` and `verify_sampled`
/// on a seat context naming no workspace (undeclared, the host's undeclared-capability refusal is
/// the only admissible answer; declared, the host's refusal of the workspace; never a fence), and
/// the hostile case: the host's rules ([`sampled_rows_host_rules_hold`]) must have held, and no
/// hostile call asked of the adapter may have been answered.
pub fn sampled_rows_follows_declaration(
    declared: bool,
    step: &PluginResult<u64>,
    verify: &PluginResult<u64>,
    hostile: &[PluginResult<u64>],
    host_rules_hold: bool,
    fenced: bool,
) -> CheckOutcome {
    for answer in [step, verify] {
        let outcome = serving_support_follows_declaration(declared, answer, fenced);
        if outcome != CheckOutcome::Held {
            return outcome;
        }
    }
    if hostile.iter().any(Result::is_ok) || !host_rules_hold {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **What check 40 admits** (ABI 33), in check 22's terms for `verify_greedy` on a seat context
/// naming no workspace (undeclared, the host's undeclared-capability refusal is the only
/// admissible answer; declared, the host's refusal of the workspace; never a fence), and the
/// hostile case: the host's rules ([`verify_greedy_host_rules_hold`]) must have held, and no
/// hostile call asked of the adapter may have been answered.
pub(super) fn greedy_verify_follows_declaration(
    declared: bool,
    answer: &PluginResult<u64>,
    hostile: &[PluginResult<u64>],
    host_rules_hold: bool,
    fenced: bool,
) -> CheckOutcome {
    let outcome = serving_support_follows_declaration(declared, answer, fenced);
    if outcome != CheckOutcome::Held {
        return outcome;
    }
    if hostile.iter().any(Result::is_ok) || !host_rules_hold {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// **What check 34 admits** (ABI 26), in check 22's terms for each word: `publish`, `attach`,
/// `drop` and `holding` are the four group 28 words on a share naming no workspace. Undeclared, the host's
/// undeclared-capability refusal is the only admissible answer; declared, the host's refusal of
/// the handle. Never a fence.
pub(super) fn cache_sharing_follows_declaration(
    declared: bool,
    publish: &PluginResult<u32>,
    attach: &PluginResult<u64>,
    drop: &PluginResult<u32>,
    holding: &PluginResult<crate::plugin::repr::PrefixHoldingRepr>,
    fenced: bool,
) -> CheckOutcome {
    for answer in [
        publish.clone().map(u64::from),
        attach.clone(),
        drop.clone().map(u64::from),
        holding.clone().map(|answer| answer.handle_freeable),
    ] {
        match serving_support_follows_declaration(declared, &answer, fenced) {
            CheckOutcome::Held => {}
            other => return other,
        }
    }
    CheckOutcome::Held
}

/// **The model a tensor-span check loads, as its placement word is asked about it (ABI 23)**: its
/// shape and the manifest its load begins with.
#[derive(Clone, Copy, Debug)]
pub struct TensorSpanModel<'a> {
    pub shape: &'a crate::plugin::repr::ModelShapeRepr,
    pub manifest: &'a [u8],
    pub manifest_hash: crate::plugin::repr::ContentHashRepr,
    /// The resident metadata the manifest's section names (ABI 83), asked beside it; `None` for a model that has none.
    pub metadata: Option<(&'a [u8], crate::plugin::repr::ContentHashRepr)>,
    /// The cache encoding pair the placement word is asked in.
    pub encodings: (u32, u32),
    /// The prompt pass the placement word's working set is asked at (beside an empty plan).
    pub chunk_tokens: u64,
}

/// **The tensor-span rules asked of a loaded model (ABI 23).**
///
/// The subject is [`device_span_check`]'s. `loading` is the device the subject begins its loads
/// on and `other` a second device the same backend instance has open; `unspanned_row` is
/// [`DeviceSpanSubject::first_row`] measured on the same model loaded without a span. The check
/// holds the backend to the group's contract:
///
/// - `get_tensor_placement` answers a group of two (the host admits the answer: one rank each,
///   in order), and a group of one is refused; since ABI 83 it is asked beside the model's resident
///   metadata, and the pair beside metadata under a forged address and beside metadata (under its own
///   address) the manifest's section does not name must both be refused;
/// - on a fresh load, `span_tensor` is refused for a load nobody began and for a rank zero on
///   `other`; the legal group `[loading, other]` is taken, and a second `span_tensor` and a
///   `span_model` after it are refused;
/// - the group's load writes and seals, its first row is `unspanned_row` bit for bit, it answers
///   one link, ranks `(0, 1)`, and one ledger a rank whose weights are what the placement word
///   answered for that rank, and refuses the stage past them;
/// - a second load refuses the group after its first chunk, seals unspanned and answers no link;
/// - a third load takes a span of stages and then refuses the group;
/// - with `tensor-composition` declared too (ABI 24, group 26), the group's sealed model answers its
///   composition — two ranks, the layout and grid the placement word answered, a pair's sum and a
///   pair's road in every pass class — and the unspanned model one rank; undeclared, the word must
///   not answer;
/// - with `tensor-exchange` declared too (ABI 25, group 27), a fourth load refuses a malformed
///   member with no effect (`MalformedBuffer`, the host's) and a member listing `other` first,
///   then joins as rank one of a pair on `loading` alone, refuses a second join and a span after
///   it, seals, and answers a pair's composition, one remote link `(0, 1)` measured, and one
///   ledger; undeclared, the word must not answer. The member's peer never joins: a backend that
///   meets its peers at the seal is asked this through a caller that runs the other member.
///
/// Undeclared, `span_tensor` must not answer.
#[allow(clippy::too_many_arguments)]
pub fn tensor_span_check<A, S>(
    adapter: &mut A,
    subject: &mut S,
    loading: crate::plugin::repr::DeviceHandle,
    other: crate::plugin::repr::DeviceHandle,
    model: TensorSpanModel<'_>,
    unspanned_row: &[f32],
    expected_predicates: u128,
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::DeviceSpan.bit())
        | (1 << CapabilityPredicate::TensorSpan.bit());
    let composed = expected_predicates & (1 << CapabilityPredicate::TensorComposition.bit()) != 0;
    let exchanged =
        composed && expected_predicates & (1 << CapabilityPredicate::TensorExchange.bit()) != 0;
    let outcome = if expected_predicates & mask == mask {
        tensor_span_rules(
            adapter,
            subject,
            loading,
            other,
            model,
            unspanned_row,
            (composed, exchanged),
        )
    } else {
        match subject.begin(adapter) {
            Ok((context, pair)) => {
                let ranks = [
                    crate::plugin::repr::TensorRankRepr::new(loading),
                    crate::plugin::repr::TensorRankRepr::new(other),
                ];
                let outcome = match adapter.span_tensor(pair.load, &context, &ranks) {
                    Ok(()) => CheckOutcome::Unrefused,
                    Err(_) => CheckOutcome::Held,
                };
                // the load the check began is given back either way
                let _ = adapter.abort_model_load(pair.load, pair.workspace, &context);
                outcome
            }
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        }
    };
    if outcome == CheckOutcome::Held && adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    outcome
}

/// The rules of [`tensor_span_check`] for a declared group.
fn tensor_span_rules<A, S>(
    adapter: &mut A,
    subject: &mut S,
    loading: crate::plugin::repr::DeviceHandle,
    other: crate::plugin::repr::DeviceHandle,
    model: TensorSpanModel<'_>,
    unspanned_row: &[f32],
    (composed, exchanged): (bool, bool),
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    use crate::plugin::repr::{
        DeviceStageRepr as Stage, TensorCompositionRepr as Composition, TensorLinkRepr as Link,
        TensorPlacementQueryRepr as Query, TensorRankRepr as Rank,
    };
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let query = |ranks: u32| {
        Query::new(
            ranks,
            model.encodings,
            1,
            model.shape.context.max(1),
            model.chunk_tokens,
        )
    };
    // What a group of two holds, answered before any load; a group of one is no group.
    let placement = match adapter.tensor_placement(
        loading,
        model.shape,
        model.manifest,
        model.manifest_hash,
        model.metadata,
        &query(2),
        &[],
    ) {
        Ok(placement) => placement,
        Err(refusal) => return violated(refusal),
    };
    if adapter
        .tensor_placement(
            loading,
            model.shape,
            model.manifest,
            model.manifest_hash,
            model.metadata,
            &query(1),
            &[],
        )
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    // ABI 83: metadata under an address whose digest is not its bytes', and metadata the manifest's section does not
    // name, both admitted by the host (every address is canonical) and refused by the callee
    let mut forged_metadata = conformance_metadata_hash();
    forged_metadata.digest[0] ^= 1;
    let unnamed: &[u8] = b"atem";
    for metadata in [
        (CONFORMANCE_METADATA, forged_metadata),
        (unnamed, named_hash(unnamed, b"tentaforge-model-section")),
    ] {
        if adapter
            .tensor_placement(
                loading,
                model.shape,
                model.manifest,
                model.manifest_hash,
                Some(metadata),
                &query(2),
                &[],
            )
            .is_ok()
        {
            return CheckOutcome::Unrefused;
        }
    }
    let legal = [Rank::new(loading), Rank::new(other)];

    // The group's load: every illegal group refused, the legal one taken once.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    let illegal: [(crate::plugin::repr::ModelLoadHandle, [Rank; 2]); 2] = [
        (crate::plugin::repr::ModelLoadHandle::NULL, legal),
        (pair.load, [Rank::new(other), Rank::new(loading)]),
    ];
    for (load, ranks) in illegal {
        if adapter.span_tensor(load, &context, &ranks).is_ok() {
            return CheckOutcome::Unrefused;
        }
    }
    if let Err(refusal) = adapter.span_tensor(pair.load, &context, &legal) {
        return violated(refusal);
    }
    let layers = u32::try_from(model.shape.layers).unwrap_or(u32::MAX);
    let stages = [Stage::new(loading, 1), Stage::new(other, layers)];
    if adapter.span_tensor(pair.load, &context, &legal).is_ok()
        || (layers > 1 && adapter.span_model(pair.load, &context, &stages).is_ok())
    {
        return CheckOutcome::Unrefused;
    }
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    let sealed = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(sealed, pair.workspace, &context);
    match subject.first_row(adapter, &seat) {
        Ok(row) if row_bits(&row) == row_bits(unspanned_row) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    let mut links = [Link::UNWRITTEN; crate::plugin::repr::TENSOR_LINKS_MAX];
    match adapter.get_tensor_links(&seat, &mut links) {
        Ok(1) if (links[0].rank_a, links[0].rank_b) == (0, 1) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    for (rank, answered) in placement.iter().enumerate() {
        match adapter.get_stage_ledger(&seat, rank as u32) {
            Ok(ledger) if ledger.weights == answered.weight_bytes => {}
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return violated(refusal),
        }
    }
    if adapter
        .get_stage_ledger(&seat, placement.len() as u32)
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    // ABI 24: the group's composition is the one its placement answered, a pair's sum and road.
    let Some(first) = placement.first().copied() else {
        return CheckOutcome::Unrefused;
    };
    match (composed, adapter.get_tensor_composition(&seat)) {
        (true, Ok(composition))
            if composition.ranks == 2
                && (
                    composition.layout,
                    composition.key_groups,
                    composition.slices,
                ) == (first.layout, first.key_groups, first.slices)
                && composition.sum_rule == Composition::SUM_PAIR
                && [
                    composition.step_exchange,
                    composition.verify_exchange,
                    composition.chunk_exchange,
                ]
                .iter()
                .all(|road| *road == Composition::EXCHANGE_PAIR) => {}
        (true, Ok(_)) | (false, Ok(_)) => return CheckOutcome::Unrefused,
        (true, Err(refusal)) => return violated(refusal),
        (false, Err(_)) => {}
    }
    if let Err(refusal) = release_sealed(adapter, sealed, pair.workspace, &context) {
        return violated(refusal);
    }

    // A load already written to refuses a group, seals as one card and answers no link.
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = subject.write(adapter, pair.load, &context) {
        return violated(refusal);
    }
    if adapter.span_tensor(pair.load, &context, &legal).is_ok() {
        return CheckOutcome::Unrefused;
    }
    let sealed = match adapter.seal_model(pair.load, pair.workspace, &context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = span_seat(sealed, pair.workspace, &context);
    match adapter.get_tensor_links(&seat, &mut links) {
        Ok(0) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    // ABI 24: a model that is no group is composed as one rank.
    match (composed, adapter.get_tensor_composition(&seat)) {
        (true, Ok(composition)) if composition.ranks == 1 => {}
        (true, Ok(_)) | (false, Ok(_)) => return CheckOutcome::Unrefused,
        (true, Err(refusal)) => return violated(refusal),
        (false, Err(_)) => {}
    }
    if let Err(refusal) = release_sealed(adapter, sealed, pair.workspace, &context) {
        return violated(refusal);
    }

    // A load spanned by layers refuses a group.
    if layers > 1 {
        let (context, pair) = match subject.begin(adapter) {
            Ok(value) => value,
            Err(refusal) => return violated(refusal),
        };
        if let Err(refusal) = adapter.span_model(pair.load, &context, &stages) {
            return violated(refusal);
        }
        if adapter.span_tensor(pair.load, &context, &legal).is_ok() {
            return CheckOutcome::Unrefused;
        }
        let _ = adapter.abort_model_load(pair.load, pair.workspace, &context);
    }
    tensor_member_rules(adapter, subject, loading, other, exchanged)
}

/// **A well-formed member of a pair for the conformance words (ABI 25)**: ranks `first_rank ..` of
/// two, a one-second join, a fixed key and a relay path nobody serves.
fn conformance_member(first_rank: u32) -> PluginResult<crate::plugin::repr::TensorMemberRepr> {
    crate::plugin::repr::TensorMemberRepr::new(
        2,
        first_rank,
        1_000,
        [0x5a; crate::plugin::repr::TENSOR_MEMBER_KEY_BYTES],
        "/nonexistent/tenta-conformance-relay.sock",
    )
}

/// The member rules of [`tensor_span_check`] (ABI 25): asked when `exchanged` is declared, and
/// otherwise the word must not answer.
fn tensor_member_rules<A, S>(
    adapter: &mut A,
    subject: &mut S,
    loading: crate::plugin::repr::DeviceHandle,
    other: crate::plugin::repr::DeviceHandle,
    exchanged: bool,
) -> CheckOutcome
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
    S: DeviceSpanSubject<A> + ?Sized,
{
    use crate::plugin::repr::TensorRankRepr as Rank;
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let member = match conformance_member(1) {
        Ok(member) => member,
        Err(refusal) => return violated(refusal),
    };
    let (context, pair) = match subject.begin(adapter) {
        Ok(value) => value,
        Err(refusal) => return violated(refusal),
    };
    let local = [Rank::new(loading)];
    if !exchanged {
        let outcome = match adapter.join_tensor_group(pair.load, &context, &member, &local) {
            Ok(()) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        };
        let _ = adapter.abort_model_load(pair.load, pair.workspace, &context);
        return outcome;
    }
    // A malformed member is the host's refusal and has no effect: the legal join below is taken.
    let malformed = crate::plugin::repr::TensorMemberRepr {
        reserved: 1,
        ..member
    };
    match adapter.join_tensor_group(pair.load, &context, &malformed, &local) {
        Err(PluginRefusal::MalformedBuffer {
            function: crate::plugin::groups::GroupFunction::JoinTensorGroup,
        }) => {}
        Ok(()) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    // A member whose first device is not the loading device is the backend's refusal.
    if adapter
        .join_tensor_group(pair.load, &context, &member, &[Rank::new(other)])
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    if let Err(refusal) = adapter.join_tensor_group(pair.load, &context, &member, &local) {
        return violated(refusal);
    }
    if adapter
        .join_tensor_group(pair.load, &context, &member, &local)
        .is_ok()
        || adapter
            .span_tensor(pair.load, &context, &[Rank::new(loading), Rank::new(other)])
            .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    // **The seal is not exercised here**: a member's backend connects to its host's relay at the
    // seal and waits for every other member there (ABI 25), so a generic check — which runs no
    // relay and no second member — ends the joined load instead. What a sealed member answers is
    // held where a relay and its peer run: the fixture's own tests, and the AMD member's two
    // processes on the cards.
    if let Err(refusal) = adapter.abort_model_load(pair.load, pair.workspace, &context) {
        return violated(refusal);
    }
    CheckOutcome::Held
}

/// Gives a sealed model and its workspace back, the workspace first.
fn release_sealed<A>(
    adapter: &mut A,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
) -> PluginResult<()>
where
    A: BackendAdapter + TrustedModelTransport + ?Sized,
{
    adapter.release_workspace(workspace, context)?;
    adapter.release_model(model, context)
}

/// **What check 24 admits** (ADR-0039).
///
/// `declared` is the predicate; `report` is the device's placement report read with nothing held;
/// `holding` is, when the memory group is declared, the bytes this adapter held through `alloc` and
/// the report read while it held them; `sized` are the two sizing words asked for the world's shape;
/// `malformed` is the block-cost word asked with an encoding tag the ABI does not define.
///
/// Undeclared, the host's undeclared-capability refusal is the only admissible answer. Declared:
/// the report is admitted without a fence; while an allocation is held, the report's free bytes,
/// across the tiers it reports, are at least that many lower than in the report read with nothing
/// held — otherwise the backend describes a device it has not allocated on, and the boundary let it
/// through (`Unrefused`); each sizing word answers or refuses `INVALID`, and neither fences. The
/// undefined tag is never answered, whatever the declaration.
///
/// **A difference, not a level.** The first version asked whether the report counted the held
/// bytes as used at all, and every two-tier backend passed that whatever its device figure said: a
/// host tier shared with other clients is never wholly free (slice S5's review). What the held
/// allocation changes is what the backend's own ledger changed, so that is what is compared.
/// Another client of the device freeing memory between the two reads can make an honest backend
/// fail this; nothing can make a backend that ignores its own allocations pass it.
pub fn placement_capabilities_follow_declaration(
    declared: bool,
    report: &PluginResult<crate::plugin::repr::PlacementCapabilitiesRepr>,
    holding: Option<(
        u64,
        &PluginResult<crate::plugin::repr::PlacementCapabilitiesRepr>,
    )>,
    sized: &[PluginResult<()>],
    malformed: &PluginResult<()>,
    fenced: bool,
) -> CheckOutcome {
    if malformed.is_ok() {
        return CheckOutcome::Unrefused;
    }
    match (declared, report) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (_, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Ok(idle)) => {
            if let Some((held, while_held)) = holding {
                match while_held {
                    Ok(while_held) => {
                        let free = |report: &crate::plugin::repr::PlacementCapabilitiesRepr| {
                            u128::from(report.device_free) + u128::from(report.host_free)
                        };
                        if free(idle).saturating_sub(free(while_held)) < u128::from(held) {
                            return CheckOutcome::Unrefused;
                        }
                    }
                    Err(refusal) => return CheckOutcome::Violated(refusal.code()),
                }
            }
            for answer in sized {
                if let Err(refusal) = answer
                    && refusal.status() != crate::plugin::status::Status::INVALID
                {
                    return CheckOutcome::Violated(refusal.code());
                }
            }
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **Check 24, asked of one opened device** (ADR-0039): the device's placement report with
/// nothing held and again while this adapter holds at least a mebibyte in the device's own
/// granules, the block a block-cost answer is in against the report's, the two sizing words for
/// [`conformance_shape`], and the block-cost word with an encoding tag the ABI does not define —
/// classified by [`placement_capabilities_follow_declaration`].
///
/// `expected_predicates` is the declaration the adapter was registered with. A function rather
/// than a block of [`run`], so a backend whose profile the suite's fixed world cannot run —
/// `tenta-backend-cpu`'s, which declares no attempt recovery, tiering or persistent tier — asks
/// the same check through the same adapter contract in both hosting modes, instead of a copy of
/// it that could drift (TF-P02-068 phase C, slice S6).
///
/// # Errors
///
/// The allocation the check holds, or giving it back, refused: the check has nothing to compare.
pub fn placement_capabilities_check<A: BackendAdapter + ?Sized>(
    adapter: &mut A,
    device: crate::plugin::repr::DeviceHandle,
    expected_predicates: u128,
) -> PluginResult<CheckOutcome> {
    let placement_declared =
        expected_predicates & (1 << CapabilityPredicate::PlacementCapabilities.bit()) != 0;
    let memory_mask = (1 << CapabilityPredicate::MemoryAndCopy.bit())
        | (1 << CapabilityPredicate::MemoryCapabilities.bit());
    let placement = adapter.placement_capabilities(device);
    // **At least a mebibyte, held in whole granules of the device's own report.** It was one
    // allocation of a fixed mebibyte until slice S6, which a backend whose largest allocation is
    // smaller could not hold at all: `tenta-backend-cpu` serves allocations of at most 64 KiB
    // (`CPU_MAX_ALLOCATION_BYTES`), so the check refused to run rather than classify it. Holding a
    // single granule instead (the first draft) let the backend under test choose the threshold,
    // and a cap on the number of one-granule allocations (the second) did the same below a
    // 256-byte granule (the review's R1-4 and R2-4). So: a mebibyte rounded up to the granule, in
    // one allocation where the backend serves one that large, and otherwise in allocations halved
    // — each still a whole number of granules — until the backend serves one, as many as the
    // mebibyte takes. The rule is unchanged: while it is held, the report says at least that many
    // more bytes are in use. A refusal of a size is an ordinary refusal and fences nothing.
    let mut while_held = None;
    let mut held_bytes = 0;
    if let Ok(idle) = &placement
        && placement_declared
        && expected_predicates & memory_mask == memory_mask
    {
        let granule = idle.allocation_granule.max(1);
        let target = (1_u64 << 20).div_ceil(granule).saturating_mul(granule);
        let mut size = target;
        let mut allocations = Vec::new();
        loop {
            match adapter.alloc(device, size) {
                Ok(allocation) => {
                    allocations.push(allocation);
                    break;
                }
                Err(_) if size > granule && !adapter.terminally_fenced() => {
                    size = (size / 2).div_ceil(granule).saturating_mul(granule);
                }
                Err(refusal) => return Err(refusal),
            }
        }
        let count = target.div_ceil(size);
        for _ in 1..count {
            allocations.push(adapter.alloc(device, size)?);
        }
        held_bytes = count.saturating_mul(size);
        while_held = Some(adapter.placement_capabilities(device));
        for allocation in allocations {
            adapter.free(device, allocation)?;
        }
    }
    let shape = conformance_shape();
    let blocks = adapter.kv_block_bytes(
        device,
        &shape,
        crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
        crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
    );
    // **A block the device report does not describe is not one of its pools** (slice S6, the
    // review's R1-3): a device whose report says a block of `n` positions — or none, for a backend
    // that cuts no pool (ADR-0039's amendment) — answers a block cost in that block or refuses.
    if let (Ok(idle), Ok(answered)) = (&placement, &blocks)
        && answered.block_positions != idle.block_positions
    {
        return Ok(CheckOutcome::Unrefused);
    }
    // **ABI 19 (ADR-0039 amendment of 2026-10-06).** The prompt pass is a fact of the backend,
    // not of the moment: two reports, one read while memory was held, answer the same pass. The
    // cache-encoding row is read twice and must be the same row, and it must agree with the report:
    // pairs exactly when the report has a pool. Neither word fences.
    if let (Ok(idle), Some(Ok(held))) = (&placement, &while_held)
        && held.prefill_chunk_positions != idle.prefill_chunk_positions
    {
        return Ok(CheckOutcome::Unrefused);
    }
    // And again with nothing held, so a backend whose memory groups the suite cannot exercise is
    // held to the same rule (TF-P02-079 review L-1).
    if let (Ok(idle), Ok(again)) = (&placement, &adapter.placement_capabilities(device))
        && again.prefill_chunk_positions != idle.prefill_chunk_positions
    {
        return Ok(CheckOutcome::Unrefused);
    }
    // The working set first: a row that fences must not be what refuses a later word.
    let working = adapter.working_set(device, &shape, 1, 256, 256).map(|_| ());
    let fenced_before = adapter.terminally_fenced();
    let encodings = adapter.cache_encodings(device);
    // A row refused where it enters fences the adapter; the violation is the row's, named.
    if let Err(refusal) = &encodings
        && !fenced_before
        && adapter.terminally_fenced()
    {
        return Ok(CheckOutcome::Violated(refusal.code()));
    }
    let again = adapter.cache_encodings(device);
    if let (Ok(idle), Ok(row), Ok(row_again)) = (&placement, &encodings, &again)
        && (row != row_again || row.admit_beside(idle).is_err())
    {
        return Ok(CheckOutcome::Unrefused);
    }
    // **A declared group answers its row, every time it is asked** (review L-1): the row is a
    // fact of the backend, not a question it may decline, so a refusal of either read — `INVALID`
    // included — is the violation, not a sizing refusal.
    if !placement_declared && encodings.is_ok() {
        return Ok(CheckOutcome::Unrefused);
    }
    if placement_declared && placement.is_ok() {
        for read in [&encodings, &again] {
            if let Err(refusal) = read {
                return Ok(CheckOutcome::Violated(refusal.code()));
            }
        }
    }
    let sized = [blocks.map(|_| ()), working];
    let malformed = adapter.kv_block_bytes(device, &shape, 0, 0).map(|_| ());
    Ok(placement_capabilities_follow_declaration(
        placement_declared,
        &placement,
        while_held.as_ref().map(|report| (held_bytes, report)),
        &sized,
        &malformed,
        adapter.terminally_fenced(),
    ))
}

/// **What check 25 admits** (ADR-0040).
///
/// `declared` is whether both predicates of group 19 are declared; `window` is the window word
/// asked for two slots of the world's shape and a manifest; `never` holds the answers that must
/// never be `Ok`, whatever the declaration: the same word asked for no slots, and asked about no
/// manifest; the tiers word on a load nobody began; and the disk-share word on a seat nobody holds.
/// Undeclared, the host's undeclared-capability refusal of the window is the only admissible
/// answer. Declared, the window is admitted without a fence or refused `INVALID`.
pub fn weight_streaming_follows_declaration(
    declared: bool,
    window: &PluginResult<crate::plugin::repr::StreamingWindowRepr>,
    never: &[PluginResult<()>],
    fenced: bool,
) -> CheckOutcome {
    if never.iter().any(Result::is_ok) {
        return CheckOutcome::Unrefused;
    }
    match (declared, window) {
        (false, Ok(_)) => CheckOutcome::Unrefused,
        (_, Err(refusal)) if fenced => CheckOutcome::Violated(refusal.code()),
        (_, Ok(_)) if fenced => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
        (false, Err(refusal))
            if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
        {
            CheckOutcome::Held
        }
        (true, Ok(_)) => CheckOutcome::Held,
        (true, Err(refusal)) if refusal.status() == crate::plugin::status::Status::INVALID => {
            CheckOutcome::Held
        }
        (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    }
}

/// **Check 25, asked of any adapter** (ADR-0040): the window word for two slots and for none, and
/// about no manifest; the tiers word on a load nobody began; and the disk-share word on a seat
/// nobody holds — a function for the reason [`placement_capabilities_check`] is one.
///
/// The suite has no model and so no manifest: the window is asked about a few opaque bytes under a
/// canonical content address, which a backend that sizes its tail from a real manifest refuses
/// `INVALID` — an admissible answer for a declared group.
///
/// # Errors
///
/// Refuses an unauthenticated source operation, foreign device/session, or occupied session gate.
pub fn weight_streaming_check<B>(
    port: &ModelPort,
    device: &crate::plugin::session::DeviceFront,
    expected_predicates: u128,
    source: &CurrentSourceOperation<'_, B>,
) -> PluginResult<CheckOutcome> {
    let (_, device, security) = port.source_device(source, device)?;
    port.with_source_transport(source, |adapter| {
        weight_streaming_check_held(adapter, device, expected_predicates, security, port, source)
    })
}

fn weight_streaming_check_held<A: BackendAdapter + TrustedModelTransport + ?Sized, B>(
    adapter: &mut A,
    device: crate::plugin::repr::DeviceHandle,
    expected_predicates: u128,
    security: SecurityEnvelope,
    port: &ModelPort,
    source: &CurrentSourceOperation<'_, B>,
) -> PluginResult<CheckOutcome> {
    port.validate_source_device(source, device, security)?;
    let mut observation = SourceThreadObservation::prepare();
    source
        .registration()
        .validate_current_operation(source.original(), source.context(), &mut observation)
        .map_err(|_| PluginRefusal::MalformedBuffer {
            function: crate::plugin::groups::GroupFunction::SetWeightTiers,
        })?;
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::WeightStreaming.bit());
    let shape = conformance_shape();
    let manifest = b"plugin-conformance-manifest";
    let address = hash_of(25);
    let window = adapter.streaming_window(device, &shape, manifest, address, 2);
    let no_slots = adapter
        .streaming_window(device, &shape, manifest, address, 0)
        .map(|_| ());
    let no_manifest = adapter
        .streaming_window(device, &shape, &[], address, 2)
        .map(|_| ());
    let context = crate::plugin::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: device.generation(),
        source_operation: *source.context(),
    };
    let stray = adapter.set_weight_tiers(
        crate::plugin::repr::ModelLoadHandle::NULL,
        &context,
        &crate::plugin::repr::WeightTiersRepr::host_only(1 << 20),
    );
    let stray_seat = adapter
        .get_weights_on_disk(&SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        })
        .map(|_| ());
    Ok(weight_streaming_follows_declaration(
        expected_predicates & mask == mask,
        &window,
        &[no_slots, no_manifest, stray, stray_seat],
        adapter.terminally_fenced(),
    ))
}

// ---- the conformance graph (ADR-0045, check 27) ---------------------------------------------------

/// The artifact check 27 loads: the canonical execution manifest every fixture load uses, whose
/// arena is [`CONFORMANCE_GRAPH_PAYLOAD`]. A backend that declares the group must accept it under
/// [`conformance_graph_profile`], the trivial grammar that names [`conformance_graph_ports`].
const CONFORMANCE_GRAPH_MANIFEST: &[u8] =
    include_bytes!("../../../execution-artifact/goldens/golden-manifest-v1.bin");

/// The one chunk of the conformance graph's arena.
pub const CONFORMANCE_GRAPH_PAYLOAD: &[u8] = b"ABCDEFGH";

/// The symbol the identity pair shares: the batch extent `s`.
const CONFORMANCE_GRAPH_SYMBOL: u32 = 1;

fn named_hash(bytes: &[u8], domain: &[u8]) -> crate::plugin::repr::ContentHashRepr {
    use sha2::Digest as _;
    let mut schema_name = [0_u8; crate::plugin::repr::ContentHashRepr::SCHEMA_NAME_CAPACITY];
    for (slot, byte) in schema_name.iter_mut().zip(domain) {
        *slot = *byte;
    }
    crate::plugin::repr::ContentHashRepr {
        digest: sha2::Sha256::digest(bytes).into(),
        schema_name,
        schema_version: 1,
        schema_name_len: domain.len() as u32,
    }
}

/// The manifest check 27 loads.
#[must_use]
pub fn conformance_graph_manifest() -> &'static [u8] {
    CONFORMANCE_GRAPH_MANIFEST
}

/// The manifest's content address, as every fixture load spells it.
#[must_use]
pub fn conformance_graph_manifest_hash() -> crate::plugin::repr::ContentHashRepr {
    named_hash(CONFORMANCE_GRAPH_MANIFEST, b"tentaforge-execution-manifest")
}

/// The chunk hash of the arena's one chunk.
#[must_use]
pub fn conformance_graph_chunk_hash() -> crate::plugin::repr::ContentHashRepr {
    named_hash(CONFORMANCE_GRAPH_PAYLOAD, b"tentaforge-model-chunk")
}

/// The profile the conformance graph is loaded under: its trivial grammar, `fixture-graph` v1.
#[must_use]
pub fn conformance_graph_profile() -> crate::plugin::repr::ProfileRefRepr {
    let mut name = [0_u8; 32];
    for (slot, byte) in name.iter_mut().zip(b"fixture-graph") {
        *slot = *byte;
    }
    crate::plugin::repr::ProfileRefRepr {
        name,
        name_len: 13,
        version: 1,
        body_hash: named_hash(b"graph-profile-body", b"profile-body"),
        schema_ref: named_hash(b"graph-profile-schema", b"profile-schema"),
    }
}

fn conformance_port(
    role: u32,
    pair: u32,
    bounds: &[(u64, u64, u32)],
    value_dependent: u32,
) -> crate::plugin::repr::GraphPortRepr {
    let mut port = crate::plugin::repr::GraphPortRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::GraphPortRepr>(),
        role,
        pair,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        rank: bounds.len() as u32,
        min: [0; 8],
        max: [0; 8],
        symbol: [0; 8],
        value_dependent,
        reserved: 0,
    };
    for (((bound, low), high), symbol) in bounds
        .iter()
        .zip(port.min.iter_mut())
        .zip(port.max.iter_mut())
        .zip(port.symbol.iter_mut())
    {
        (*low, *high, *symbol) = *bound;
    }
    port
}

/// **The conformance graph's ports** (ADR-0045 "Conformance"), inputs then outputs:
///
/// - an identity pair `f32[s, 3] → f32[s, 3]`, with `s ∈ [1, 4]` a shared symbol;
/// - a state pair `f32[1]` that adds one per call;
/// - a value-dependent output `f32[n]`, `n ∈ [0, 8]`, where `n` is the first input element
///   rounded down, filled with `n`.
#[must_use]
pub fn conformance_graph_ports() -> (
    Vec<crate::plugin::repr::GraphPortRepr>,
    Vec<crate::plugin::repr::GraphPortRepr>,
) {
    use crate::plugin::graph::{GRAPH_ROLE_DATA, GRAPH_ROLE_STATE_IN, GRAPH_ROLE_STATE_OUT};
    let identity = [(1, 4, CONFORMANCE_GRAPH_SYMBOL), (3, 3, 0)];
    (
        vec![
            conformance_port(GRAPH_ROLE_DATA, 0, &identity, 0),
            conformance_port(GRAPH_ROLE_STATE_IN, 1, &[(1, 1, 0)], 0),
        ],
        vec![
            conformance_port(GRAPH_ROLE_DATA, 0, &identity, 0),
            conformance_port(GRAPH_ROLE_STATE_OUT, 1, &[(1, 1, 0)], 0),
            conformance_port(GRAPH_ROLE_DATA, 0, &[(0, 8, 0)], 1),
        ],
    )
}

/// **The conformance graph's load over `inputs` and `outputs`**, with both identity hashes
/// derived: the artifact is [`conformance_graph_manifest`], whose content hash is the source hash.
#[must_use]
pub fn conformance_graph_load<'a>(
    inputs: &'a [crate::plugin::repr::GraphPortRepr],
    outputs: &'a [crate::plugin::repr::GraphPortRepr],
    seats: u32,
    max_requests: u32,
) -> crate::plugin::graph::GraphLoad<'a> {
    let source_artifact_hash = conformance_graph_manifest_hash();
    let source_artifact_length = CONFORMANCE_GRAPH_MANIFEST.len() as u64;
    let profile = conformance_graph_profile();
    let signature_hash = crate::plugin::graph::graph_signature_hash(inputs, outputs);
    let snapshot_hash = crate::plugin::graph::graph_snapshot_hash(
        &source_artifact_hash,
        source_artifact_length,
        &profile,
        &signature_hash,
    );
    crate::plugin::graph::GraphLoad {
        source_artifact_hash,
        source_artifact_length,
        profile,
        signature_hash,
        snapshot_hash,
        seats,
        max_requests,
        weights_on_card_kind: crate::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        inputs,
        outputs,
    }
}

fn conformance_output(port: u32, bytes: &mut [u8]) -> crate::plugin::graph::GraphOutput<'_> {
    crate::plugin::graph::GraphOutput {
        port,
        dtype: crate::plugin::graph::GRAPH_DTYPE_F32,
        bytes,
        rank: 0,
        shape: [0; 8],
        written: 0,
    }
}

/// One run of the conformance graph: `rows` identity rows counting up from `first`, and `state`,
/// with the identity output's capacity named. Answers the three outputs' words, or the refusal.
fn run_conformance_graph(
    adapter: &mut (impl TrustedModelTransport + ?Sized),
    seat: &SeatContextRepr,
    rows: u64,
    first: f32,
    state: f32,
    identity_capacity: usize,
) -> PluginResult<(Vec<f32>, f32, Vec<f32>)> {
    use crate::plugin::graph::{
        GRAPH_DTYPE_F32, GraphOutput, GraphRequest, GraphTensor, TensorStorage,
    };
    let function = crate::plugin::groups::GroupFunction::RunGraph;
    let words = |values: &[f32]| -> Vec<u8> {
        values
            .iter()
            .flat_map(|value| value.to_le_bytes())
            .collect()
    };
    let floats = |bytes: &[u8]| -> Vec<f32> {
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect()
    };
    let identity: Vec<f32> = (0..rows.saturating_mul(3))
        .map(|index| first + index as f32)
        .collect();
    let identity = TensorStorage::copied(&words(&identity), function)?;
    let state = TensorStorage::copied(&words(&[state]), function)?;
    let shape = |extents: &[u64]| {
        let mut shape = [0_u64; 8];
        for (slot, extent) in shape.iter_mut().zip(extents) {
            *slot = *extent;
        }
        shape
    };
    let inputs = [
        GraphTensor {
            port: 0,
            dtype: GRAPH_DTYPE_F32,
            rank: 2,
            shape: shape(&[rows, 3]),
            bytes: identity.as_bytes(),
        },
        GraphTensor {
            port: 1,
            dtype: GRAPH_DTYPE_F32,
            rank: 1,
            shape: shape(&[1]),
            bytes: state.as_bytes(),
        },
    ];
    let mut identity_out = TensorStorage::zeroed(identity_capacity, function)?;
    let mut state_out = TensorStorage::zeroed(4, function)?;
    let mut values_out = TensorStorage::zeroed(32, function)?;
    let mut outputs = [
        conformance_output(0, identity_out.as_bytes_mut()),
        conformance_output(1, state_out.as_bytes_mut()),
        conformance_output(2, values_out.as_bytes_mut()),
    ];
    let mut requests = [GraphRequest {
        inputs: &inputs,
        outputs: &mut outputs,
    }];
    adapter.run_graph(seat, &mut requests)?;
    let written = |output: &GraphOutput<'_>| -> Vec<f32> {
        floats(
            output
                .bytes
                .get(..usize::try_from(output.written).unwrap_or(usize::MAX))
                .unwrap_or(&[]),
        )
    };
    let [identity_answer, state_answer, values_answer] = &outputs;
    Ok((
        written(identity_answer),
        written(state_answer).first().copied().unwrap_or(f32::NAN),
        written(values_answer),
    ))
}

/// **Check 27** (ADR-0045): the graph group, loaded and run, in whichever hosting mode `adapter`
/// is. See [`ConformanceCheck::TensorGraphFollowsDeclaration`].
///
/// A declaring plugin is asked which graph profile it implements (TF-P02-080 S3, contract 8.2):
/// `fixture-graph` v1 runs the fixture graph, unchanged; otherwise `onnx-graph` v1 runs the
/// conformance head ([`onnx_graph_check`]). The second element is the part of the check that does
/// not apply to the profile the plugin answered, which the report records as such.
fn tensor_graph_check<B>(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    expected_predicates: u128,
    security: SecurityEnvelope,
    source: &CurrentSourceOperation<'_, B>,
) -> (CheckOutcome, Option<&'static str>) {
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::TensorGraph.bit());
    let declared = expected_predicates & mask == mask;
    let context = crate::plugin::repr::ModelLoadContextRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
        security,
        device_incarnation: device.generation(),
        source_operation: *source.context(),
    };
    if !declared {
        return (fixture_graph_check(adapter, device, &context, false), None);
    }
    if adapter
        .get_model_load_capability(device, conformance_graph_profile(), source.context())
        .is_ok()
    {
        return (fixture_graph_check(adapter, device, &context, true), None);
    }
    match adapter.get_model_load_capability(device, onnx_graph_profile(), source.context()) {
        Ok(_) => {
            let version_one = onnx_graph_check(adapter, device, &context);
            // A plugin that answers the version 2 profile (ADR-0045 amendment of 2026-11-01) is held to the version 2
            // conformance head as well; one that does not is checked on version 1 alone.
            let outcome = if version_one == CheckOutcome::Held
                && onnx_graph_profile_for(2).is_some_and(|profile| {
                    adapter
                        .get_model_load_capability(device, profile, source.context())
                        .is_ok()
                }) {
                onnx_graph_pipeline_check(adapter, device, &context)
            } else {
                version_one
            };
            (outcome, Some(ONNX_GRAPH_VALUE_DEPENDENT_NOT_APPLICABLE))
        }
        Err(refusal) => (CheckOutcome::Violated(refusal.code()), None),
    }
}

/// Check 27's `fixture-graph` path: the fixture graph loaded and run when the plugin declares the
/// group, and the two words refused when it does not.
fn fixture_graph_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
    declared: bool,
) -> CheckOutcome {
    let security = context.security;
    let (inputs, outputs) = conformance_graph_ports();
    let load = conformance_graph_load(&inputs, &outputs, 2, 4);
    let begun = adapter.begin_graph_load(
        device,
        context,
        conformance_graph_manifest(),
        conformance_graph_manifest_hash(),
        &load,
    );
    if !declared {
        let stray = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let run = run_conformance_graph(adapter, &stray, 1, 1.0, 0.0, 12);
        return match (begun, run) {
            (Ok(_), _) | (_, Ok(_)) => CheckOutcome::Unrefused,
            _ if adapter.terminally_fenced() => CheckOutcome::Violated(RefusalCode::WORKER_LOST),
            (Err(refusal), _)
                if refusal.code() == RefusalCode::CAPABILITY_WITHOUT_FUNCTION
                    && refusal.status() == crate::plugin::status::Status::UNSUPPORTED =>
            {
                CheckOutcome::Held
            }
            (Err(refusal), _) => CheckOutcome::Violated(refusal.code()),
        };
    }
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let answer = match begun {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = adapter.write_model_chunk(
        answer.load,
        context,
        0,
        0,
        CONFORMANCE_GRAPH_PAYLOAD,
        conformance_graph_chunk_hash(),
    ) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(answer.load, answer.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot: 0,
        waiting: 0,
    };
    // The identity, two chained state round trips and a value-dependent extent inside its bound.
    let first = run_conformance_graph(adapter, &seat, 2, 2.5, 0.0, 24);
    let chained = match &first {
        Ok((_, state, _)) => run_conformance_graph(adapter, &seat, 1, 0.75, *state, 12),
        Err(refusal) => Err(refusal.clone()),
    };
    let positive = match (first, chained) {
        (Ok((identity, 1.0, values)), Ok((_, 2.0, empty)))
            if identity == [2.5, 3.5, 4.5, 5.5, 6.5, 7.5]
                && values == [2.0, 2.0]
                && empty.is_empty() =>
        {
            CheckOutcome::Held
        }
        (Err(refusal), _) | (_, Err(refusal)) => violated(refusal),
        _ => CheckOutcome::Unrefused,
    };
    // Never answered `Ok`: a shape outside its bounds, a short capacity, an extent past its bound
    // and a slot past the seats. A missing port and a port out of order are refused by the same
    // admission and are witnessed in the device crate, where a caller can spell them.
    let malformed = [
        run_conformance_graph(adapter, &seat, 5, 0.0, 0.0, 60).map(|_| ()),
        run_conformance_graph(adapter, &seat, 2, 0.0, 0.0, 20).map(|_| ()),
        run_conformance_graph(adapter, &seat, 1, 9.0, 0.0, 12).map(|_| ()),
        run_conformance_graph(
            adapter,
            &SeatContextRepr { slot: 2, ..seat },
            1,
            0.0,
            0.0,
            12,
        )
        .map(|_| ()),
    ];
    // The graph's handles refuse a decoder's word.
    let tokens = [1_u32];
    let encode_inputs = [crate::plugin::repr::EncodeInput {
        tokens: &tokens,
        output: crate::plugin::repr::EncodeOutput::Hidden,
    }];
    let mut row = [0.0_f32; 4];
    let mut rows: [&mut [f32]; 1] = [&mut row];
    let encoded = adapter.encode(
        crate::plugin::repr::ExecutableHandle::NULL,
        &seat,
        &encode_inputs,
        &mut rows,
    );
    let fenced = adapter.terminally_fenced();
    // The workspace first: a model is released once nothing it opened is held.
    let released = adapter
        .release_workspace(answer.workspace, context)
        .and_then(|()| adapter.release_model(model, context));
    if malformed.iter().any(Result::is_ok) || encoded.is_ok() {
        return CheckOutcome::Unrefused;
    }
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if let Err(refusal) = released {
        return violated(refusal);
    }
    positive
}

// ---- the `onnx-graph` conformance head (TF-P02-080 S3, contract 8.2) ----------------------------

/// The profile name an `onnx-graph` plugin answers.
pub const ONNX_GRAPH_PROFILE_NAME: &str = "onnx-graph";

/// The `onnx-graph` profile version check 27 asks for.
pub const ONNX_GRAPH_PROFILE_VERSION: u32 = 1;

/// The `onnx-graph` profile versions this crate knows, each with the `schema_ref` digest: the SHA-256 of that version's schema
/// table text under `onnx-schema-table`/version (`tenta-ir`'s `schema_table_digest(version)`, which a test there pins to
/// these values). Every version has the grammar of version 1 and the table of the one before it plus:
/// version 2, Concat, Mul and Slice added to the original ten entries;
/// version 3, BatchNormalization, ConvTranspose, GlobalAveragePool and HardSigmoid added;
/// version 4, the recognition model's ten entries added;
/// version 5, Softmax-13, Split-13 and Split-18 added (opset 13 and later);
/// version 6, the wider Conv-11 and twelve elementwise entries added (Supertonic-3);
/// version 7, ConstantOfShape-9, Expand-13, Pad-19 and Tile-13 added (structural operators), later ArgMax-11 and ReduceMax-11 (the CTC pick);
/// version 8, Resize-11 under its wider admitted subset (the linear mode over half-pixel coordinates; ADR-0045 amendment of 2026-12-01);
/// version 1 is the original ten entries (ADR-0045; amendments of 2026-11-01).
const ONNX_GRAPH_SCHEMA_TABLE_DIGESTS: [(u32, [u8; 32]); 8] = [
    (
        1,
        [
            0xaf, 0xa1, 0x18, 0x47, 0x33, 0x0f, 0xe7, 0xf8, 0x7f, 0x92, 0x63, 0xab, 0x3c, 0x3e,
            0x28, 0x8f, 0xc8, 0xa0, 0x28, 0x61, 0x96, 0xf5, 0x4d, 0xf9, 0xc8, 0x91, 0x35, 0x10,
            0xdb, 0x92, 0x2f, 0x92,
        ],
    ),
    (
        2,
        [
            0x6b, 0xe5, 0x0c, 0x93, 0xdb, 0x2b, 0x13, 0x07, 0x8e, 0xf4, 0x5a, 0x7b, 0x8b, 0x83,
            0x7f, 0x37, 0xfe, 0x7a, 0x37, 0x37, 0x93, 0x3c, 0x2f, 0xfa, 0x2a, 0x91, 0xcb, 0x89,
            0x62, 0xcf, 0xcd, 0x64,
        ],
    ),
    (
        3,
        [
            0xc6, 0x58, 0xe4, 0xc6, 0xe3, 0x48, 0x8c, 0x52, 0x01, 0x8e, 0xa8, 0xef, 0x58, 0xb0,
            0x00, 0x54, 0xeb, 0x8e, 0xb1, 0x20, 0xa8, 0xab, 0xb6, 0x69, 0x83, 0x1f, 0xe8, 0x18,
            0x64, 0xe1, 0x4c, 0x16,
        ],
    ),
    (
        4,
        [
            0x38, 0x5e, 0x09, 0x90, 0x37, 0x97, 0x24, 0xda, 0xa1, 0x1c, 0xc6, 0x3a, 0x6a, 0x2f,
            0x67, 0x49, 0xf4, 0x09, 0x0e, 0x3e, 0x48, 0x4b, 0xe9, 0x7d, 0x7c, 0x86, 0xb4, 0xa9,
            0xb7, 0x40, 0xd0, 0x7b,
        ],
    ),
    (
        5,
        [
            0xea, 0xa5, 0x17, 0xdb, 0x98, 0x44, 0xab, 0x7f, 0xaa, 0xb4, 0xf5, 0xf6, 0x20, 0xef,
            0x5b, 0xaf, 0x99, 0x63, 0x1e, 0x44, 0x1f, 0x35, 0x6c, 0xb9, 0x45, 0xa1, 0xd9, 0xb5,
            0x8c, 0x03, 0x91, 0xcc,
        ],
    ),
    (
        6,
        [
            0xa6, 0xf8, 0x61, 0xd3, 0x32, 0xf2, 0xda, 0x8d, 0xdc, 0x2e, 0xdf, 0x56, 0xd3, 0x21,
            0x08, 0xa6, 0x6d, 0x92, 0x86, 0x8b, 0x07, 0xba, 0x79, 0x98, 0xc2, 0x29, 0x8f, 0x48,
            0xa4, 0x3c, 0x96, 0xfe,
        ],
    ),
    (
        7,
        [
            0x95, 0x0c, 0x67, 0x1d, 0xee, 0x32, 0x0e, 0x7f, 0x0d, 0xff, 0x5c, 0x8e, 0x1c, 0xad,
            0x14, 0x8e, 0x5a, 0x97, 0x62, 0xa6, 0x17, 0x89, 0xcb, 0x3d, 0x54, 0x16, 0x2f, 0x98,
            0xfd, 0x52, 0x67, 0x54,
        ],
    ),
    (
        8,
        [
            0x5a, 0x80, 0x5c, 0xe3, 0xce, 0x28, 0x33, 0x81, 0x62, 0x1d, 0x03, 0xbe, 0xf0, 0x5e,
            0xc3, 0x10, 0x59, 0xd3, 0xcb, 0x1d, 0x5d, 0x09, 0x8c, 0xa8, 0x52, 0x1e, 0xe6, 0xdc,
            0xaf, 0x69, 0xb0, 0x62,
        ],
    ),
];

/// The `schema_ref` digest of the schema table of profile `version`, or `None` for a version this crate does not know.
#[must_use]
pub fn onnx_graph_schema_table_digest(version: u32) -> Option<[u8; 32]> {
    ONNX_GRAPH_SCHEMA_TABLE_DIGESTS
        .iter()
        .find(|(known, _)| *known == version)
        .map(|(_, digest)| *digest)
}

/// The `onnx-graph` v1 `body_hash` digest: the SHA-256 of the grammar text, under
/// `onnx-graph-grammar`/1. Production `tenta-device` does not depend on the codec that owns the
/// grammar, so the digest is a constant here and a fixture-feature test compares it with the
/// codec's own.
pub const ONNX_GRAPH_BODY_DIGEST: [u8; 32] = [
    0x12, 0x43, 0xe2, 0x6d, 0xcc, 0xa4, 0xf2, 0xff, 0x28, 0x97, 0xb8, 0x30, 0xe4, 0x2d, 0xed, 0x0b,
    0x57, 0x7d, 0x71, 0xa0, 0x5a, 0xa5, 0x32, 0x17, 0x06, 0x96, 0x58, 0x3e, 0x2b, 0xb2, 0x53, 0xed,
];

/// What check 27 reports as not applicable to an `onnx-graph` v1 plugin.
pub const ONNX_GRAPH_VALUE_DEPENDENT_NOT_APPLICABLE: &str = "a value-dependent extent past its \
    `max` (onnx-graph v1): no v1 operator produces a value-dependent extent, so the conformance \
    head has no value-dependent output to drive past its bound";

/// The conformance head the S3 oracle wrote (`goldens/conformance/onnx-graph-conformance.head`):
/// `f32[s, 3] → Relu → f32[s, 3]` with `s ∈ [1, 4]`, and a state pair `f32[1] → Add(+w0) → f32[1]`.
/// The device crate carries it as bytes and does not parse it.
const ONNX_CONFORMANCE_HEAD: &[u8] = include_bytes!("conformance/onnx-graph-conformance.head");

/// The conformance head's one weight, `w0`: `f32` 1.0.
const ONNX_CONFORMANCE_WEIGHT: &[u8] = include_bytes!("conformance/onnx-graph-conformance.w0");

/// The leaf size of the ADR-0035 write tree.
const TREE_CHUNK_BYTES: u64 = 1024 * 1024;

fn digest_hash(domain: &[u8], version: u32, digest: [u8; 32]) -> ContentHashRepr {
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    for (slot, byte) in schema_name.iter_mut().zip(domain) {
        *slot = *byte;
    }
    ContentHashRepr {
        digest,
        schema_name,
        schema_version: version,
        schema_name_len: domain.len() as u32,
    }
}

/// The `onnx-graph` profile reference of `version` (the grammar of version 1, the schema table of that version), or `None`
/// for a version this crate does not know.
#[must_use]
pub fn onnx_graph_profile_for(version: u32) -> Option<ProfileRefRepr> {
    let digest = onnx_graph_schema_table_digest(version)?;
    let mut profile = onnx_graph_profile();
    profile.version = version;
    profile.schema_ref = digest_hash(b"onnx-schema-table", version, digest);
    Some(profile)
}

/// The `onnx-graph` profile check 27 asks for when a plugin does not answer `fixture-graph`.
#[must_use]
pub fn onnx_graph_profile() -> ProfileRefRepr {
    let mut name = [0_u8; 32];
    for (slot, byte) in name.iter_mut().zip(ONNX_GRAPH_PROFILE_NAME.as_bytes()) {
        *slot = *byte;
    }
    ProfileRefRepr {
        name,
        name_len: ONNX_GRAPH_PROFILE_NAME.len() as u32,
        version: ONNX_GRAPH_PROFILE_VERSION,
        body_hash: digest_hash(b"onnx-graph-grammar", 1, ONNX_GRAPH_BODY_DIGEST),
        schema_ref: digest_hash(
            b"onnx-schema-table",
            1,
            ONNX_GRAPH_SCHEMA_TABLE_DIGESTS[0].1,
        ),
    }
}

/// The conformance head's bytes.
#[must_use]
pub fn onnx_conformance_head() -> &'static [u8] {
    ONNX_CONFORMANCE_HEAD
}

/// The conformance head's one weight.
#[must_use]
pub fn onnx_conformance_weight() -> &'static [u8] {
    ONNX_CONFORMANCE_WEIGHT
}

/// The conformance head's identity: `ContentHash("tentaforge-onnx-graph", 1, SHA-256(head))`.
#[must_use]
pub fn onnx_conformance_head_hash() -> ContentHashRepr {
    named_hash(ONNX_CONFORMANCE_HEAD, b"tentaforge-onnx-graph")
}

/// The `tentaforge-model-chunk`/2 hash of the one write that carries the weight: the ADR-0035 node
/// over the write's leaves, `SHA-256("tentaforge-model-chunk/2\0" ‖ length ‖ leaf size ‖ leaf
/// count ‖ the leaf)`, where the weight is shorter than one leaf.
#[must_use]
pub fn onnx_conformance_chunk_hash() -> ContentHashRepr {
    use sha2::Digest as _;
    let leaf: [u8; 32] = sha2::Sha256::digest(ONNX_CONFORMANCE_WEIGHT).into();
    let mut node = sha2::Sha256::new();
    node.update(b"tentaforge-model-chunk/2\0");
    node.update((ONNX_CONFORMANCE_WEIGHT.len() as u64).to_le_bytes());
    node.update(TREE_CHUNK_BYTES.to_le_bytes());
    node.update(1_u64.to_le_bytes());
    node.update(leaf);
    digest_hash(b"tentaforge-model-chunk", 2, node.finalize().into())
}

/// **The conformance head's port rows**, hard-coded rather than parsed: inputs `f32[s, 3]` (symbol
/// 1, `s ∈ [1, 4]`) and the state input `f32[1]` of pair 1; outputs `f32[s, 3]` and the state
/// output of pair 1.
#[must_use]
pub fn onnx_conformance_ports() -> (
    Vec<crate::plugin::repr::GraphPortRepr>,
    Vec<crate::plugin::repr::GraphPortRepr>,
) {
    use crate::plugin::graph::{GRAPH_ROLE_DATA, GRAPH_ROLE_STATE_IN, GRAPH_ROLE_STATE_OUT};
    let data = [(1, 4, CONFORMANCE_GRAPH_SYMBOL), (3, 3, 0)];
    (
        vec![
            conformance_port(GRAPH_ROLE_DATA, 0, &data, 0),
            conformance_port(GRAPH_ROLE_STATE_IN, 1, &[(1, 1, 0)], 0),
        ],
        vec![
            conformance_port(GRAPH_ROLE_DATA, 0, &data, 0),
            conformance_port(GRAPH_ROLE_STATE_OUT, 1, &[(1, 1, 0)], 0),
        ],
    )
}

/// The pipeline conformance head (`conformance/onnx-graph-conformance-pipeline.head`, written by the model-runtime example
/// `onnx-pipeline-conformance-head` from the production compile): `x f32[2, 3]`, `y = Slice(Concat(Mul(x, w), x; axis 1);
/// starts 1, ends 5, axes 1)` with `w f32[1, 3]` = (2, -1, 0.5), so `y f32[2, 4]` is `(m1, m2, x0, x1)` of each row.
const ONNX_PIPELINE_HEAD: &[u8] =
    include_bytes!("conformance/onnx-graph-conformance-pipeline.head");

/// The pipeline conformance head's one weight, `w`.
const ONNX_PIPELINE_WEIGHT: &[u8] =
    include_bytes!("conformance/onnx-graph-conformance-pipeline.w0");

/// The pipeline conformance head's weight values.
const ONNX_PIPELINE_W: [f32; 3] = [2.0, -1.0, 0.5];

/// The pipeline conformance head's bytes.
#[must_use]
pub fn onnx_pipeline_head() -> &'static [u8] {
    ONNX_PIPELINE_HEAD
}

/// The pipeline conformance head's identity: `ContentHash("tentaforge-onnx-graph", 1, SHA-256(head))`.
#[must_use]
pub fn onnx_pipeline_head_hash() -> ContentHashRepr {
    named_hash(ONNX_PIPELINE_HEAD, b"tentaforge-onnx-graph")
}

/// The `tentaforge-model-chunk`/2 hash of the one write that carries the pipeline weight (as
/// [`onnx_conformance_chunk_hash`]).
#[must_use]
pub fn onnx_pipeline_chunk_hash() -> ContentHashRepr {
    use sha2::Digest as _;
    let leaf: [u8; 32] = sha2::Sha256::digest(ONNX_PIPELINE_WEIGHT).into();
    let mut node = sha2::Sha256::new();
    node.update(b"tentaforge-model-chunk/2\0");
    node.update((ONNX_PIPELINE_WEIGHT.len() as u64).to_le_bytes());
    node.update(TREE_CHUNK_BYTES.to_le_bytes());
    node.update(1_u64.to_le_bytes());
    node.update(leaf);
    digest_hash(b"tentaforge-model-chunk", 2, node.finalize().into())
}

/// The pipeline conformance head's port rows: input `f32[2, 3]`, output `f32[2, 4]`, both data, both static.
#[must_use]
pub fn onnx_pipeline_ports() -> (
    Vec<crate::plugin::repr::GraphPortRepr>,
    Vec<crate::plugin::repr::GraphPortRepr>,
) {
    use crate::plugin::graph::GRAPH_ROLE_DATA;
    (
        vec![conformance_port(
            GRAPH_ROLE_DATA,
            0,
            &[(2, 2, 0), (3, 3, 0)],
            0,
        )],
        vec![conformance_port(
            GRAPH_ROLE_DATA,
            0,
            &[(2, 2, 0), (4, 4, 0)],
            0,
        )],
    )
}

/// The pipeline conformance head's load over `inputs` and `outputs`, both identity hashes derived.
#[must_use]
pub fn onnx_pipeline_load<'a>(
    inputs: &'a [crate::plugin::repr::GraphPortRepr],
    outputs: &'a [crate::plugin::repr::GraphPortRepr],
    seats: u32,
    max_requests: u32,
) -> crate::plugin::graph::GraphLoad<'a> {
    let source_artifact_hash = onnx_pipeline_head_hash();
    let source_artifact_length = ONNX_PIPELINE_HEAD.len() as u64;
    // Version 2 is in the digest table, so the fallback to version 1 is never taken.
    let profile = onnx_graph_profile_for(2).unwrap_or_else(onnx_graph_profile);
    let signature_hash = crate::plugin::graph::graph_signature_hash(inputs, outputs);
    let snapshot_hash = crate::plugin::graph::graph_snapshot_hash(
        &source_artifact_hash,
        source_artifact_length,
        &profile,
        &signature_hash,
    );
    crate::plugin::graph::GraphLoad {
        source_artifact_hash,
        source_artifact_length,
        profile,
        signature_hash,
        snapshot_hash,
        seats,
        max_requests,
        weights_on_card_kind: crate::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        inputs,
        outputs,
    }
}

/// One run of the pipeline conformance head over `rows` rows of `x`: answers `x` and the `y` bytes written.
fn run_onnx_pipeline_head(
    adapter: &mut (impl TrustedModelTransport + ?Sized),
    seat: &SeatContextRepr,
    rows: u64,
    out_capacity: usize,
) -> PluginResult<(Vec<f32>, Vec<f32>)> {
    use crate::plugin::graph::{GRAPH_DTYPE_F32, GraphRequest, GraphTensor, TensorStorage};
    let function = crate::plugin::groups::GroupFunction::RunGraph;
    let x: Vec<f32> = (0..rows.saturating_mul(3))
        .map(|index| index as f32 * 0.375 - 1.25)
        .collect();
    let bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
    let data_in = TensorStorage::copied(&bytes, function)?;
    let mut shape = [0_u64; 8];
    shape[0] = rows;
    shape[1] = 3;
    let inputs = [GraphTensor {
        port: 0,
        dtype: GRAPH_DTYPE_F32,
        rank: 2,
        shape,
        bytes: data_in.as_bytes(),
    }];
    let mut data_out = TensorStorage::zeroed(out_capacity, function)?;
    let mut outputs = [conformance_output(0, data_out.as_bytes_mut())];
    let mut requests = [GraphRequest {
        inputs: &inputs,
        outputs: &mut outputs,
    }];
    adapter.run_graph(seat, &mut requests)?;
    let [answer] = &outputs;
    let written = answer
        .bytes
        .get(..usize::try_from(answer.written).unwrap_or(usize::MAX))
        .unwrap_or(&[]);
    let y = written
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect();
    Ok((x, y))
}

/// **Check 27's `onnx-graph` pipeline path (profile 2)** (ADR-0045 amendment of 2026-11-01): the pipeline conformance head (Mul,
/// Concat, Slice) loaded through group 13 with its one weight in one write, two runs on two seats whose `y` must equal,
/// bit for bit, the row-wise `(m1, m2, x0, x1)` the host computes with binary32 products, the negatives that must never
/// be `Ok` (a shape outside the declared one, a short capacity, a slot past the seats), and the release. A plugin that
/// declares profile version 2 runs it; one that does not answers the version 2 capability `UNSUPPORTED` and is not asked.
///
/// Public so a backend crate runs it against its own plugin in both hosting modes, as [`onnx_graph_check`].
pub fn onnx_graph_pipeline_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
) -> CheckOutcome {
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let (inputs, outputs) = onnx_pipeline_ports();
    let load = onnx_pipeline_load(&inputs, &outputs, 2, 1);
    let answer = match adapter.begin_graph_load(
        device,
        context,
        ONNX_PIPELINE_HEAD,
        onnx_pipeline_head_hash(),
        &load,
    ) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = adapter.write_model_chunk(
        answer.load,
        context,
        0,
        0,
        ONNX_PIPELINE_WEIGHT,
        onnx_pipeline_chunk_hash(),
    ) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(answer.load, answer.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot: 0,
        waiting: 0,
    };
    let mut positive = CheckOutcome::Held;
    for slot in [0_u32, 1] {
        let on = SeatContextRepr { slot, ..seat };
        match run_onnx_pipeline_head(adapter, &on, 2, 32) {
            Ok((x, y)) => {
                let w = ONNX_PIPELINE_W;
                let expected: Vec<f32> = x
                    .as_chunks::<3>()
                    .0
                    .iter()
                    .flat_map(|&[a, b, c]| [b * w[1], c * w[2], a, b])
                    .collect();
                if y.len() != expected.len()
                    || y.iter()
                        .zip(&expected)
                        .any(|(a, b)| a.to_bits() != b.to_bits())
                {
                    positive = CheckOutcome::Unrefused;
                    break;
                }
            }
            Err(refusal) => {
                positive = violated(refusal);
                break;
            }
        }
    }
    // Never answered `Ok`: a shape other than the declared one, a short capacity and a slot past the seats.
    let malformed = [
        run_onnx_pipeline_head(adapter, &seat, 3, 48).map(|_| ()),
        run_onnx_pipeline_head(adapter, &seat, 2, 16).map(|_| ()),
        run_onnx_pipeline_head(adapter, &SeatContextRepr { slot: 2, ..seat }, 2, 32).map(|_| ()),
    ];
    let fenced = adapter.terminally_fenced();
    let released = adapter
        .release_workspace(answer.workspace, context)
        .and_then(|()| adapter.release_model(model, context));
    if malformed.iter().any(Result::is_ok) {
        return CheckOutcome::Unrefused;
    }
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if let Err(refusal) = released {
        return violated(refusal);
    }
    positive
}

/// **The conformance head's load over `inputs` and `outputs`**, with both identity hashes derived:
/// the artifact is the head, whose identity is the source hash.
#[must_use]
pub fn onnx_conformance_load<'a>(
    inputs: &'a [crate::plugin::repr::GraphPortRepr],
    outputs: &'a [crate::plugin::repr::GraphPortRepr],
    seats: u32,
    max_requests: u32,
) -> crate::plugin::graph::GraphLoad<'a> {
    let source_artifact_hash = onnx_conformance_head_hash();
    let source_artifact_length = ONNX_CONFORMANCE_HEAD.len() as u64;
    let profile = onnx_graph_profile();
    let signature_hash = crate::plugin::graph::graph_signature_hash(inputs, outputs);
    let snapshot_hash = crate::plugin::graph::graph_snapshot_hash(
        &source_artifact_hash,
        source_artifact_length,
        &profile,
        &signature_hash,
    );
    crate::plugin::graph::GraphLoad {
        source_artifact_hash,
        source_artifact_length,
        profile,
        signature_hash,
        snapshot_hash,
        seats,
        max_requests,
        weights_on_card_kind: crate::plugin::repr::WorkspacePolicyRepr::WEIGHTS_FIT,
        weights_on_card_value: 0,
        inputs,
        outputs,
    }
}

/// One run of the conformance head: `rows` non-negative data rows and `state`, with the data
/// output's capacity named. Answers the data input's bytes, the data output's written bytes and
/// the state out, or the refusal.
fn run_onnx_conformance_head(
    adapter: &mut (impl TrustedModelTransport + ?Sized),
    seat: &SeatContextRepr,
    rows: u64,
    state: f32,
    data_capacity: usize,
) -> PluginResult<(Vec<u8>, Vec<u8>, f32)> {
    use crate::plugin::graph::{GRAPH_DTYPE_F32, GraphRequest, GraphTensor, TensorStorage};
    let function = crate::plugin::groups::GroupFunction::RunGraph;
    // Non-negative, so Relu is the identity and the output is the input bit for bit.
    let data: Vec<u8> = (0..rows.saturating_mul(3))
        .flat_map(|index| (index as f32 * 0.25 + rows as f32).to_le_bytes())
        .collect();
    let data_in = TensorStorage::copied(&data, function)?;
    let state_in = TensorStorage::copied(&state.to_le_bytes(), function)?;
    let shape = |extents: &[u64]| {
        let mut shape = [0_u64; 8];
        for (slot, extent) in shape.iter_mut().zip(extents) {
            *slot = *extent;
        }
        shape
    };
    let inputs = [
        GraphTensor {
            port: 0,
            dtype: GRAPH_DTYPE_F32,
            rank: 2,
            shape: shape(&[rows, 3]),
            bytes: data_in.as_bytes(),
        },
        GraphTensor {
            port: 1,
            dtype: GRAPH_DTYPE_F32,
            rank: 1,
            shape: shape(&[1]),
            bytes: state_in.as_bytes(),
        },
    ];
    let mut data_out = TensorStorage::zeroed(data_capacity, function)?;
    let mut state_out = TensorStorage::zeroed(4, function)?;
    let mut outputs = [
        conformance_output(0, data_out.as_bytes_mut()),
        conformance_output(1, state_out.as_bytes_mut()),
    ];
    let mut requests = [GraphRequest {
        inputs: &inputs,
        outputs: &mut outputs,
    }];
    adapter.run_graph(seat, &mut requests)?;
    let [data_answer, state_answer] = &outputs;
    let written = |bytes: &[u8], written: u64| -> Vec<u8> {
        bytes
            .get(..usize::try_from(written).unwrap_or(usize::MAX))
            .unwrap_or(&[])
            .to_vec()
    };
    let state = written(state_answer.bytes, state_answer.written)
        .get(..4)
        .and_then(|word| word.try_into().ok())
        .map_or(f32::NAN, f32::from_le_bytes);
    Ok((
        data_in.as_bytes().to_vec(),
        written(data_answer.bytes, data_answer.written),
        state,
    ))
}

/// **Check 58 on the `onnx-graph` v1 conformance head** (ABI 67): the script [`ConformanceCheck::TensorGraphAsyncAnswersTheRun`]
/// runs on the fixture graph, for a plugin that answers `onnx-graph` alone. One run alone (`s` = 2, state 1.0) is the
/// reference. Then two calls go in flight, on seat 0 under ticket 1 (the same request) and on seat 1 under ticket 2
/// (`s` = 1, state 3.0). With both in flight, a third call, a run and a release of the load are `BUSY`. A poll
/// answers an admissible state. The calls are collected in the other order: the first answers the run alone, the second
/// its own identity and state 4.0. A ticket once collected is `INVALID` to a poll. Whatever is left in flight is
/// collected before the release.
///
/// Public so a backend crate runs it against its own plugin in process, as it runs [`onnx_graph_check`].
pub fn onnx_graph_async_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
) -> CheckOutcome {
    use crate::plugin::status::Status;
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let (inputs, outputs) = onnx_conformance_ports();
    let load = onnx_conformance_load(&inputs, &outputs, 2, 4);
    let answer = match adapter.begin_graph_load(
        device,
        context,
        ONNX_CONFORMANCE_HEAD,
        onnx_conformance_head_hash(),
        &load,
    ) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = adapter.write_model_chunk(
        answer.load,
        context,
        0,
        0,
        ONNX_CONFORMANCE_WEIGHT,
        onnx_conformance_chunk_hash(),
    ) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(answer.load, answer.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot: 0,
        waiting: 0,
    };
    let second_seat = SeatContextRepr { slot: 1, ..seat };
    let held = (|| {
        let (_, solo_data, solo_state) = run_onnx_conformance_head(adapter, &seat, 2, 1.0, 24)?;
        let first = OnnxConformanceCall::new(2, 1.0)?;
        let second = OnnxConformanceCall::new(1, 3.0)?;
        first.enqueue(adapter, &seat, 1)?;
        second.enqueue(adapter, &second_seat, 2)?;
        // two in flight: a third, a run and a release of the load wait, with no effect
        let busy = |result: PluginResult<()>| matches!(result, Err(ref refusal) if refusal.status() == Status::BUSY);
        let third = OnnxConformanceCall::new(1, 0.0)?.enqueue(adapter, &second_seat, 3);
        let run = run_onnx_conformance_head(adapter, &seat, 1, 0.0, 12).map(|_| ());
        let release = adapter.release_workspace(answer.workspace, context);
        let polled = adapter.poll_graph(&seat, 1)?;
        let (second_data, second_state) = second.collect(adapter, &second_seat, 2)?;
        let (first_data, first_state) = first.collect(adapter, &seat, 1)?;
        let stale = adapter.poll_graph(&seat, 1).map(|_| ());
        Ok((
            busy(third) && busy(run) && busy(release),
            polled.admit().is_ok(),
            first_data == solo_data && first_state.to_bits() == solo_state.to_bits(),
            second_data == second.data && second_state.to_bits() == 4.0_f32.to_bits(),
            matches!(stale, Err(ref refusal) if refusal.status() == Status::INVALID),
        ))
    })();
    // whatever was left in flight is collected before the release: a ticket already collected answers its refusal, ignored
    if held.is_err() {
        for ticket in [1, 2, 3] {
            for rows in [2, 1] {
                if let Ok(call) = OnnxConformanceCall::new(rows, 0.0) {
                    for slot in [0, 1] {
                        let _ = call.collect(adapter, &SeatContextRepr { slot, ..seat }, ticket);
                    }
                }
            }
        }
    }
    let fenced = adapter.terminally_fenced();
    let released = adapter
        .release_workspace(answer.workspace, context)
        .and_then(|()| adapter.release_model(model, context));
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    match (held, released) {
        (Err(refusal), _) | (_, Err(refusal)) => violated(refusal),
        (Ok((true, true, true, true, true)), Ok(())) => CheckOutcome::Held,
        (Ok(_), Ok(())) => CheckOutcome::Unrefused,
    }
}

/// **One call of the `onnx-graph` conformance head held in flight** ([`onnx_graph_async_check`]): its inputs, kept until its
/// collect; the head answers its data unchanged and its state plus one.
struct OnnxConformanceCall {
    rows: u64,
    data: Vec<u8>,
    data_in: crate::plugin::graph::TensorStorage,
    state_in: crate::plugin::graph::TensorStorage,
}

impl OnnxConformanceCall {
    fn new(rows: u64, state: f32) -> PluginResult<Self> {
        use crate::plugin::graph::TensorStorage;
        let function = crate::plugin::groups::GroupFunction::EnqueueGraph;
        // non-negative, so Relu is the identity; the data differ by `rows`, so two calls' answers differ
        let data: Vec<u8> = (0..rows.saturating_mul(3))
            .flat_map(|index| (index as f32 * 0.25 + rows as f32).to_le_bytes())
            .collect();
        Ok(Self {
            rows,
            data_in: TensorStorage::copied(&data, function)?,
            state_in: TensorStorage::copied(&state.to_le_bytes(), function)?,
            data,
        })
    }

    fn storage(&self) -> PluginResult<[crate::plugin::graph::TensorStorage; 2]> {
        use crate::plugin::graph::TensorStorage;
        let function = crate::plugin::groups::GroupFunction::EnqueueGraph;
        let capacity = usize::try_from(self.rows.saturating_mul(12)).unwrap_or(usize::MAX);
        Ok([
            TensorStorage::zeroed(capacity, function)?,
            TensorStorage::zeroed(4, function)?,
        ])
    }

    fn enqueue(
        &self,
        adapter: &mut dyn WorkerTransport,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<()> {
        use crate::plugin::graph::{GRAPH_DTYPE_F32, GraphRequest, GraphTensor};
        let mut rows = [0_u64; 8];
        rows[0] = self.rows;
        rows[1] = 3;
        let mut one = [0_u64; 8];
        one[0] = 1;
        let inputs = [
            GraphTensor {
                port: 0,
                dtype: GRAPH_DTYPE_F32,
                rank: 2,
                shape: rows,
                bytes: self.data_in.as_bytes(),
            },
            GraphTensor {
                port: 1,
                dtype: GRAPH_DTYPE_F32,
                rank: 1,
                shape: one,
                bytes: self.state_in.as_bytes(),
            },
        ];
        let [mut data_out, mut state_out] = self.storage()?;
        let mut outputs = [
            conformance_output(0, data_out.as_bytes_mut()),
            conformance_output(1, state_out.as_bytes_mut()),
        ];
        let mut requests = [GraphRequest {
            inputs: &inputs,
            outputs: &mut outputs,
        }];
        adapter.enqueue_graph(seat, &mut requests, ticket)
    }

    fn collect(
        &self,
        adapter: &mut dyn WorkerTransport,
        seat: &SeatContextRepr,
        ticket: u64,
    ) -> PluginResult<(Vec<u8>, f32)> {
        let [mut data_out, mut state_out] = self.storage()?;
        let mut outputs = [
            conformance_output(0, data_out.as_bytes_mut()),
            conformance_output(1, state_out.as_bytes_mut()),
        ];
        let mut requests = [crate::plugin::graph::GraphRequest {
            inputs: &[],
            outputs: &mut outputs,
        }];
        adapter.collect_graph(seat, ticket, &mut requests)?;
        let [data_answer, state_answer] = &outputs;
        let data = data_answer
            .bytes
            .get(..usize::try_from(data_answer.written).unwrap_or(usize::MAX))
            .unwrap_or(&[])
            .to_vec();
        let state = state_answer
            .bytes
            .get(..4)
            .filter(|_| state_answer.written == 4)
            .and_then(|word| word.try_into().ok())
            .map_or(f32::NAN, f32::from_le_bytes);
        Ok((data, state))
    }
}

/// **Check 27's `onnx-graph` v1 path** (contract 8.2): the conformance head loaded through group
/// 13 with its one weight in one write, three runs chaining the state (`s` = 2, 4, 1; state 1.0 →
/// 2.0 → 3.0 → 4.0) whose data output must equal the input bit for bit, the negatives that must
/// never be `Ok` (a shape outside the bounds, a short capacity, a slot past the seats), `encode`
/// refused on the graph's handles, and the release. The value-dependent negative does not apply
/// to this profile; the caller reports it as such.
///
/// Public so a backend crate runs it against its own plugin in both hosting modes without the
/// typed session the whole suite needs (TF-P02-080 S3, control C11).
pub fn onnx_graph_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
) -> CheckOutcome {
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let (inputs, outputs) = onnx_conformance_ports();
    let load = onnx_conformance_load(&inputs, &outputs, 2, 4);
    let answer = match adapter.begin_graph_load(
        device,
        context,
        ONNX_CONFORMANCE_HEAD,
        onnx_conformance_head_hash(),
        &load,
    ) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if let Err(refusal) = adapter.write_model_chunk(
        answer.load,
        context,
        0,
        0,
        ONNX_CONFORMANCE_WEIGHT,
        onnx_conformance_chunk_hash(),
    ) {
        return violated(refusal);
    }
    let model = match adapter.seal_model(answer.load, answer.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace: answer.workspace,
        slot: 0,
        waiting: 0,
    };
    // Three runs chaining the state: each run's state out is the next run's state in.
    let mut positive = CheckOutcome::Held;
    let mut state = 1.0_f32;
    for rows in [2_u64, 4, 1] {
        let capacity = usize::try_from(rows * 12).unwrap_or(usize::MAX);
        match run_onnx_conformance_head(adapter, &seat, rows, state, capacity) {
            Ok((input, output, next))
                if output == input && next.to_bits() == (state + 1.0).to_bits() =>
            {
                state = next;
            }
            Ok(_) => {
                positive = CheckOutcome::Unrefused;
                break;
            }
            Err(refusal) => {
                positive = violated(refusal);
                break;
            }
        }
    }
    if positive == CheckOutcome::Held && state.to_bits() != 4.0_f32.to_bits() {
        positive = CheckOutcome::Unrefused;
    }
    // Never answered `Ok`: a shape outside its bounds, a short capacity and a slot past the seats.
    let malformed = [
        run_onnx_conformance_head(adapter, &seat, 5, 0.0, 60).map(|_| ()),
        run_onnx_conformance_head(adapter, &seat, 2, 0.0, 20).map(|_| ()),
        run_onnx_conformance_head(adapter, &SeatContextRepr { slot: 2, ..seat }, 1, 0.0, 12)
            .map(|_| ()),
    ];
    // The graph's handles refuse a decoder's word.
    let tokens = [1_u32];
    let encode_inputs = [crate::plugin::repr::EncodeInput {
        tokens: &tokens,
        output: crate::plugin::repr::EncodeOutput::Hidden,
    }];
    let mut row = [0.0_f32; 4];
    let mut rows: [&mut [f32]; 1] = [&mut row];
    let encoded = adapter.encode(
        crate::plugin::repr::ExecutableHandle::NULL,
        &seat,
        &encode_inputs,
        &mut rows,
    );
    let fenced = adapter.terminally_fenced();
    // The workspace first: a model is released once nothing it opened is held.
    let released = adapter
        .release_workspace(answer.workspace, context)
        .and_then(|()| adapter.release_model(model, context));
    if malformed.iter().any(Result::is_ok) || encoded.is_ok() {
        return CheckOutcome::Unrefused;
    }
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if let Err(refusal) = released {
        return violated(refusal);
    }
    positive
}

/// **The rules of the seat-lifecycle group (ABI 41, ADR-0013 amendment of 2026-11-03)**, asked of
/// one workspace the caller loaded: `workspace` is a seat context of it with `slot == 0`.
///
/// Declared: `get_seat_supply` answers a range of at least one id and no more free seats than ids;
/// `acquire_seat` hands out distinct ids inside the range, each one taking exactly one free seat
/// from the supply; when it runs out (at the range's bound, or at the first refusal in the first
/// sixty-four) it answers a named pool and nothing is taken; a seat that was not acquired and a
/// seat already given back are refused by `retire_seat` without fencing; a retire gives exactly
/// one seat back, and the next acquire hands out the lowest id given back. Everything acquired is
/// retired before the check returns. Undeclared, none of the three words may answer.
///
/// Public so a backend crate runs it against its own plugin in both hosting modes.
pub fn seat_lifecycle_check(
    adapter: &mut dyn WorkerTransport,
    workspace: &SeatContextRepr,
    expected_predicates: u128,
) -> CheckOutcome {
    use crate::plugin::repr::SeatAcquireRepr;
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::SeatLifecycle.bit());
    if expected_predicates & mask != mask {
        // A workspace nobody minted: undeclared, no word may answer it, whatever the plugin holds.
        let stray = SeatContextRepr {
            workspace: WorkspaceHandle::new(u64::MAX, workspace.workspace.generation()),
            ..*workspace
        };
        let answers = [
            adapter.acquire_seat(&stray).map(|_| ()),
            adapter.retire_seat(&stray),
            adapter.get_seat_supply(&stray).map(|_| ()),
        ];
        return if answers.iter().any(Result::is_ok) || adapter.terminally_fenced() {
            CheckOutcome::Unrefused
        } else {
            CheckOutcome::Held
        };
    }
    let supply = match adapter.get_seat_supply(workspace) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    let seat = |slot: u32| SeatContextRepr { slot, ..*workspace };
    let mut taken: Vec<u32> = Vec::new();
    let limit = supply.id_bound.min(64);
    let mut exhausted = None;
    for _ in 0..=limit {
        match adapter.acquire_seat(workspace) {
            Ok(answer) if answer.exhausted == SeatAcquireRepr::EXHAUSTED_NONE => {
                if u64::from(answer.seat) >= supply.id_bound || taken.contains(&answer.seat) {
                    return CheckOutcome::Unrefused;
                }
                taken.push(answer.seat);
            }
            Ok(answer) => {
                exhausted = Some(answer);
                break;
            }
            Err(refusal) => {
                // A plain BUSY says nothing but is a legal refusal of a seat; anything else is not.
                if matches!(
                    refusal,
                    PluginRefusal::PluginRefused {
                        status: crate::plugin::status::Status::BUSY,
                        ..
                    }
                ) && !adapter.terminally_fenced()
                {
                    exhausted = Some(SeatAcquireRepr::UNWRITTEN);
                    break;
                }
                return violated(refusal);
            }
        }
    }
    if taken.is_empty() && exhausted.is_none() {
        return CheckOutcome::Unrefused;
    }
    // Every id of a small range was handed out before the refusal, and the refusal took nothing.
    if supply.id_bound <= 64 && exhausted.is_some() && taken.len() as u64 > supply.id_bound {
        return CheckOutcome::Unrefused;
    }
    let after = match adapter.get_seat_supply(workspace) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    if after.free_seats + (taken.len() as u64) != supply.free_seats {
        return CheckOutcome::Unrefused;
    }
    // A seat nobody acquired, when one exists, and a range's bound are refused; nothing fences.
    let stray = (0..u32::try_from(supply.id_bound.min(u64::from(u32::MAX))).unwrap_or(u32::MAX))
        .take(65)
        .find(|id| !taken.contains(id));
    if stray.is_some_and(|id| adapter.retire_seat(&seat(id)).is_ok()) {
        return CheckOutcome::Unrefused;
    }
    if adapter.retire_seat(&seat(u32::MAX)).is_ok() || adapter.terminally_fenced() {
        return CheckOutcome::Unrefused;
    }
    // Give the lowest back: one more seat is free, a second retire is refused, the next acquire
    // hands the same id out again.
    let lowest = taken.iter().copied().min();
    if let Some(lowest) = lowest {
        if let Err(refusal) = adapter.retire_seat(&seat(lowest)) {
            return violated(refusal);
        }
        if adapter.retire_seat(&seat(lowest)).is_ok() {
            return CheckOutcome::Unrefused;
        }
        if adapter.terminally_fenced() {
            return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
        }
        match adapter.acquire_seat(workspace) {
            Ok(answer)
                if answer.exhausted == SeatAcquireRepr::EXHAUSTED_NONE && answer.seat == lowest => {
            }
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return violated(refusal),
        }
    }
    for id in &taken {
        if let Err(refusal) = adapter.retire_seat(&seat(*id)) {
            return violated(refusal);
        }
    }
    match adapter.get_seat_supply(workspace) {
        Ok(end) if end.free_seats == supply.free_seats => CheckOutcome::Held,
        Ok(_) => CheckOutcome::Unrefused,
        Err(refusal) => violated(refusal),
    }
}

/// **The rules of the shared-graph-weights group (ABI 39, ADR-0013 amendment of 2026-11-01)**,
/// asked of three loads of the `onnx-graph` conformance head: `a` written in full and sealed, `b`
/// begun and written nothing, `c` begun and given its weight.
///
/// Declared:
///
/// - `c` shares `a`'s span: refused with no effect (`weights-after-write`), never fencing;
/// - `b` shares `a`'s span: answered, and a second sharing refused;
/// - `b` seals with no chunk, and three runs chaining the state answer `a`'s bytes bit for bit;
/// - `a` is released first (legal) and `b` still runs, to the same bits (the span is released
///   with its last holder);
/// - `b` and `c` are released or aborted and nothing is left held.
///
/// Undeclared, `share_graph_weights` must not answer. Public so a backend crate runs it against its
/// own plugin in both hosting modes, as [`onnx_graph_check`] is run.
pub fn shared_graph_weights_check(
    adapter: &mut dyn WorkerTransport,
    device: crate::plugin::repr::DeviceHandle,
    context: &crate::plugin::repr::ModelLoadContextRepr,
    expected_predicates: u128,
) -> CheckOutcome {
    let violated = |refusal: PluginRefusal| CheckOutcome::Violated(refusal.code());
    let mask = (1 << CapabilityPredicate::TensorGraph.bit())
        | (1 << CapabilityPredicate::SharedGraphWeights.bit());
    if expected_predicates & mask != mask {
        let load = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let model = ModelHandle::new(u64::MAX - 1, device.generation());
        return match adapter.share_graph_weights(load, model, context) {
            Ok(()) => CheckOutcome::Unrefused,
            Err(_) => CheckOutcome::Held,
        };
    }
    let (inputs, outputs) = onnx_conformance_ports();
    let load = onnx_conformance_load(&inputs, &outputs, 2, 4);
    let begin = |adapter: &mut dyn WorkerTransport| {
        adapter.begin_graph_load(
            device,
            context,
            ONNX_CONFORMANCE_HEAD,
            onnx_conformance_head_hash(),
            &load,
        )
    };
    let a = match begin(adapter) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    let b = match begin(adapter) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    let c = match begin(adapter) {
        Ok(answer) => answer,
        Err(refusal) => return violated(refusal),
    };
    for answer in [&a, &c] {
        if let Err(refusal) = adapter.write_model_chunk(
            answer.load,
            context,
            0,
            0,
            ONNX_CONFORMANCE_WEIGHT,
            onnx_conformance_chunk_hash(),
        ) {
            return violated(refusal);
        }
    }
    let model_a = match adapter.seal_model(a.load, a.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    // `weights-after-write`: refused, no effect, no fence.
    if adapter
        .share_graph_weights(c.load, model_a, context)
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    // The load that wrote nothing shares, once.
    if let Err(refusal) = adapter.share_graph_weights(b.load, model_a, context) {
        return violated(refusal);
    }
    if adapter
        .share_graph_weights(b.load, model_a, context)
        .is_ok()
    {
        return CheckOutcome::Unrefused;
    }
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    let model_b = match adapter.seal_model(b.load, b.workspace, context) {
        Ok(model) => model,
        Err(refusal) => return violated(refusal),
    };
    let seat = |model: ModelHandle, workspace: WorkspaceHandle| SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: context.security,
        device_incarnation: device.generation(),
        model,
        workspace,
        slot: 0,
        waiting: 0,
    };
    let seat_a = seat(model_a, a.workspace);
    let seat_b = seat(model_b, b.workspace);
    // Three runs chaining the state, `a`'s bytes and `b`'s equal bit for bit.
    let mut state = 1.0_f32;
    for rows in [2_u64, 4, 1] {
        let capacity = usize::try_from(rows * 12).unwrap_or(usize::MAX);
        let first = run_onnx_conformance_head(adapter, &seat_a, rows, state, capacity);
        let second = run_onnx_conformance_head(adapter, &seat_b, rows, state, capacity);
        match (first, second) {
            (Ok((input_a, output_a, next_a)), Ok((input_b, output_b, next_b)))
                if input_a == input_b
                    && output_a == output_b
                    && next_a.to_bits() == next_b.to_bits() =>
            {
                state = next_a;
            }
            (Ok(_), Ok(_)) => return CheckOutcome::Unrefused,
            (Err(refusal), _) | (_, Err(refusal)) => return violated(refusal),
        }
    }
    // The first holder goes first: legal, and the second still runs.
    let released = adapter
        .release_workspace(a.workspace, context)
        .and_then(|()| adapter.release_model(model_a, context));
    if let Err(refusal) = released {
        return violated(refusal);
    }
    match run_onnx_conformance_head(adapter, &seat_b, 2, 1.0, 24) {
        Ok((input, output, _)) if input == output => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return violated(refusal),
    }
    let cleaned = adapter
        .release_workspace(b.workspace, context)
        .and_then(|()| adapter.release_model(model_b, context))
        .and_then(|()| adapter.abort_model_load(c.load, c.workspace, context));
    if adapter.terminally_fenced() {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    match cleaned {
        Ok(()) => CheckOutcome::Held,
        Err(refusal) => violated(refusal),
    }
}

/// The shape check 24 asks the two sizing words for: a small dense transformer every backend can
/// either size or refuse as one it does not run.
#[must_use]
pub const fn conformance_shape() -> crate::plugin::repr::ModelShapeRepr {
    crate::plugin::repr::ModelShapeRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::ModelShapeRepr>(),
        layers: 2,
        hidden: 64,
        feed_forward: 256,
        query_heads: 4,
        kv_heads: 2,
        head_dim: 16,
        kv_elements: 32,
        rotary_dim: 16,
        rope_base_bits: 0x461C_4000, // 10 000.0
        epsilon_bits: 0x3586_37BD,   // 1e-6
        context: 256,
        vocabulary: 64,
        recurrence_present: 0,
        recurrence_reserved: 0,
        gdp: [0; 4],
        recurrence_state: 0,
        recurrence_key_heads: 0,
        recurrence_value_heads: 0,
        recurrence_conv_kernel: 0,
        recurrence_full_attention_interval: 0,
        moe: crate::plugin::repr::MoeShapeRepr::NONE,
        stream: crate::plugin::repr::StreamShapeRepr::NONE,
        kv_layout: crate::plugin::repr::KvLayoutRepr::NONE,
        suppressed: crate::plugin::repr::SuppressedTokensRepr::NONE,
    }
}

/// **The two-kind shape check 62 asks about** (ABI 75): [`conformance_shape`] with its first layer of a windowed kind
/// (two key heads of 16 over a window of 8) and its second of a full kind (one key head of 16), both owning their keys
/// and values, so its widest kind is the shape's two key heads of 16.
#[must_use]
pub const fn conformance_layered_shape() -> crate::plugin::repr::ModelShapeRepr {
    use crate::plugin::repr::{AttentionKindRepr, KvLayoutRepr};
    let mut shape = conformance_shape();
    shape.kv_layout = KvLayoutRepr {
        layout_present: 1,
        owning_layers: 2,
        windowed_layers: [0b01, 0, 0, 0],
        windowed: AttentionKindRepr {
            kv_elements: 32,
            head_dim: 16,
            rotated_pairs: 8,
            window: 8,
        },
        full: AttentionKindRepr {
            kv_elements: 16,
            head_dim: 16,
            rotated_pairs: 8,
            window: 0,
        },
    };
    shape
}

/// **The host's rules for a shape's layer kinds, asked with hostile blocks (check 62, ABI 75)**: every block the list
/// holds must be refused by the shape's admission, the well-formed two-kind shape admitted, its host layout read back
/// whole. Answers whether every one held.
pub fn shape_layer_kinds_host_rules_hold() -> bool {
    use crate::plugin::repr::KvLayoutRepr;
    let layered = conformance_layered_shape();
    let refused = |change: fn(&mut crate::plugin::repr::ModelShapeRepr)| {
        let mut hostile = layered;
        change(&mut hostile);
        hostile.admit().is_err()
    };
    let hostile = [
        // A present flag of two, and an absent block with a word set.
        refused(|shape| shape.kv_layout.layout_present = 2),
        refused(|shape| {
            shape.kv_layout = KvLayoutRepr::NONE;
            shape.kv_layout.owning_layers = 1;
        }),
        // A windowed bit past the layers, and a full kind with a window.
        refused(|shape| shape.kv_layout.windowed_layers[0] = 0b101),
        refused(|shape| shape.kv_layout.full.window = 4),
        // Widest key heads, and a widest head, that are not the shape's.
        refused(|shape| shape.kv_layout.windowed.kv_elements = 16),
        refused(|shape| {
            shape.kv_layout.full.kv_elements = 32;
            shape.kv_layout.full.head_dim = 32;
        }),
        // No owning layer.
        refused(|shape| shape.kv_layout.owning_layers = 0),
        // A layout of attention kinds beside a recurrence.
        refused(|shape| {
            shape.recurrence_present = 1;
            shape.recurrence_conv_kernel = 4;
            shape.recurrence_state = 16;
            shape.recurrence_key_heads = 1;
            shape.recurrence_value_heads = 1;
            shape.recurrence_full_attention_interval = 2;
        }),
        // A layout of attention kinds beside a routed block, and beside a stream.
        refused(|shape| shape.moe = conformance_unit_shape().moe),
        refused(|shape| shape.stream = conformance_unit_shape().stream),
    ];
    hostile.iter().all(|held| *held)
        && layered.admit().is_ok()
        && layered
            .kv_layout
            .layout(layered.layers)
            .is_some_and(|layout| KvLayoutRepr::of(Some(&layout)) == layered.kv_layout)
}

/// **The speech model the suite's rules are asked against** (ABI 87): VoxCPM2's shape at a toy's size.
#[must_use]
pub fn conformance_speech_patches_info() -> crate::plugin::repr::SpeechPatchesInfoRepr {
    crate::plugin::repr::SpeechPatchesInfoRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::SpeechPatchesInfoRepr>(),
        out_sample_rate: 48_000,
        patch_samples: 24,
        patch_frames: 2,
        latent_width: 3,
        reference_sample_rate: 16_000,
        reference_patch_samples: 8,
        max_patches: 12,
        max_positions: 96,
        max_steps: 4,
        default_steps: 2,
        default_cfg: 2.0,
        default_min_patches: 2,
        text_vocab: 128,
        audio_start: 101,
        audio_end: 102,
        ref_start: 103,
        ref_end: 104,
        max_prompt_positions: 64,
        stream_state_bytes: 256,
    }
}

/// **A well-formed speech prompt for a model** (ABI 87): two text ids and one audio position over one latent patch, a
/// two-step flow, `cfg` 2, from one patch to the model's most.
#[derive(Clone, Debug, PartialEq)]
pub struct ConformanceSpeechPrompt(pub crate::plugin::repr::SpeechPrefill);

impl ConformanceSpeechPrompt {
    /// The prompt for `info`.
    #[must_use]
    pub fn of(info: &crate::plugin::repr::SpeechPatchesInfoRepr) -> Self {
        use crate::plugin::repr::{
            SPEECH_POSITION_AUDIO, SPEECH_POSITION_TEXT, SpeechFlowStepRepr, SpeechPositionRepr,
        };
        let text = |value| SpeechPositionRepr {
            kind: SPEECH_POSITION_TEXT,
            value,
        };
        let step = |t: f32, guided| SpeechFlowStepRepr {
            t,
            dt: 0.5,
            guided,
            reserved: 0,
        };
        Self(crate::plugin::repr::SpeechPrefill {
            positions: vec![
                text(1),
                text(2),
                SpeechPositionRepr {
                    kind: SPEECH_POSITION_AUDIO,
                    value: 0,
                },
            ],
            latents: (0..info.patch_floats())
                .map(|index| index as f32 * 0.25)
                .collect(),
            flow: vec![step(1.0, 0), step(0.5, 1)],
            cfg: 2.0,
            min_patches: 1,
            max_patches: info.max_patches,
        })
    }

    /// The prompt for `info` of the seat `slot`: its text ids and latents its own, so a packed call that read another
    /// row's prompt answers otherwise.
    #[must_use]
    pub fn of_slot(info: &crate::plugin::repr::SpeechPatchesInfoRepr, slot: u32) -> Self {
        let mut prompt = Self::of(info);
        let vocab = info.text_vocab.max(1);
        for (index, position) in prompt.0.positions.iter_mut().enumerate() {
            if position.kind == crate::plugin::repr::SPEECH_POSITION_TEXT {
                position.value = (slot * 5 + index as u32 + 1) % vocab;
            }
        }
        for value in &mut prompt.0.latents {
            *value += slot as f32 * 0.125;
        }
        // a seat of an odd slot holds one text id more, so the rows' lengths differ
        if slot % 2 == 1 {
            prompt.0.positions.insert(
                0,
                crate::plugin::repr::SpeechPositionRepr {
                    kind: crate::plugin::repr::SPEECH_POSITION_TEXT,
                    value: (slot + 7) % vocab,
                },
            );
        }
        prompt
    }

    /// The borrowed spelling of the prompt.
    #[must_use]
    pub fn input(&self) -> crate::plugin::repr::SpeechPrefillInput<'_> {
        self.0.input()
    }

    /// The prompt as the one row of a `prefill_speech` call for `slot`.
    #[must_use]
    pub fn row(&self, slot: u32) -> crate::plugin::repr::SpeechPrefillRowInput<'_> {
        crate::plugin::repr::SpeechPrefillRowInput {
            slot,
            prompt: self.input(),
        }
    }
}

/// **The host's rules for the speech words, asked with hostile calls (check 69)**: every call and answer below is
/// refused and every well-formed one admitted. Answers whether every one held.
#[must_use]
pub fn speech_patches_host_rules_hold() -> bool {
    use crate::plugin::repr::{
        SPEECH_POSITION_AUDIO, SPEECH_POSITION_TEXT, SpeechPatchesInfoRepr, SpeechPositionRepr,
        SpeechPrefillAnswerRepr, SpeechStepAnswerRepr, SpeechStepInput, admit_speech_prefill,
        admit_speech_prefill_rows, admit_speech_rows,
    };
    let info = conformance_speech_patches_info();
    let answers = [
        SpeechPatchesInfoRepr::UNWRITTEN.admit().is_err(),
        info.admit().is_ok(),
        SpeechPatchesInfoRepr {
            default_cfg: f32::NAN,
            ..info
        }
        .admit()
        .is_err(),
        SpeechPatchesInfoRepr {
            stream_state_bytes: u64::MAX,
            ..info
        }
        .admit()
        .is_err(),
        SpeechPatchesInfoRepr {
            default_steps: info.max_steps + 1,
            ..info
        }
        .admit()
        .is_err(),
        // ABI 88: a prompt call takes at least one position and leaves the window room for a patch, and so do the
        // patches a request makes
        SpeechPatchesInfoRepr {
            max_prompt_positions: 0,
            ..info
        }
        .admit()
        .is_err(),
        SpeechPatchesInfoRepr {
            max_prompt_positions: info.max_positions,
            ..info
        }
        .admit()
        .is_err(),
        SpeechPatchesInfoRepr {
            max_patches: info.max_positions,
            ..info
        }
        .admit()
        .is_err(),
    ];
    let well = ConformanceSpeechPrompt::of(&info).0;
    let refused = |edit: &dyn Fn(&mut crate::plugin::repr::SpeechPrefill)| {
        let mut prompt = well.clone();
        edit(&mut prompt);
        admit_speech_prefill(&info, &prompt.input()).is_err()
    };
    let text = |value| SpeechPositionRepr {
        kind: SPEECH_POSITION_TEXT,
        value,
    };
    let prompts = [
        admit_speech_prefill(&info, &well.input()).is_ok(),
        refused(&|prompt| prompt.positions.clear()),
        refused(&|prompt| {
            prompt.positions = vec![text(1); info.max_prompt_positions as usize + 1];
        }),
        refused(&|prompt| {
            if let Some(first) = prompt.positions.first_mut() {
                *first = text(info.text_vocab);
            }
        }),
        refused(&|prompt| {
            if let Some(third) = prompt.positions.get_mut(2) {
                *third = SpeechPositionRepr {
                    kind: SPEECH_POSITION_AUDIO,
                    value: 1,
                };
            }
        }),
        refused(&|prompt| {
            if let Some(first) = prompt.positions.first_mut() {
                first.kind = 2;
            }
        }),
        refused(&|prompt| {
            if let Some(&step) = prompt.flow.first() {
                prompt.flow = vec![step; info.max_steps as usize + 1];
            }
        }),
        refused(&|prompt| prompt.flow.clear()),
        refused(&|prompt| prompt.cfg = f32::NAN),
        refused(&|prompt| prompt.cfg = f32::INFINITY),
        refused(&|prompt| prompt.min_patches = prompt.max_patches + 1),
        refused(&|prompt| prompt.max_patches = info.max_patches + 1),
        refused(&|prompt| prompt.latents.pop().map_or((), |_| ())),
    ];
    // ABI 88: the packed call's own shape, and its answers' order
    let packed = ConformanceSpeechPrompt::of(&info);
    let wide = {
        let mut prompt = packed.clone();
        prompt.0.positions = vec![text(1); info.max_prompt_positions as usize / 2 + 1];
        prompt
    };
    let prompt_rows: Vec<_> = (0..33).map(|slot| packed.row(slot)).collect();
    let status = |status| SpeechPrefillAnswerRepr {
        status,
        reserved: 0,
    };
    let (ok, busy, invalid) = (
        crate::plugin::status::Status::OK.0,
        crate::plugin::status::Status::BUSY.0,
        crate::plugin::status::Status::INVALID.0,
    );
    let calls = [
        prompt_rows
            .get(..2)
            .is_some_and(|rows| admit_speech_prefill_rows(&info, rows).is_ok()),
        prompt_rows
            .get(..32)
            .is_some_and(|rows| admit_speech_prefill_rows(&info, rows).is_err()),
        admit_speech_prefill_rows(&info, &[]).is_err(),
        admit_speech_prefill_rows(&info, &prompt_rows).is_err(),
        admit_speech_prefill_rows(&info, &[packed.row(0), packed.row(0)]).is_err(),
        admit_speech_prefill_rows(&info, &[wide.row(0)]).is_ok(),
        admit_speech_prefill_rows(&info, &[wide.row(0), wide.row(1)]).is_err(),
        SpeechPrefillAnswerRepr::admit_all(&[status(ok), status(invalid), status(busy)], 3).is_ok(),
        SpeechPrefillAnswerRepr::admit_all(&[status(busy), status(busy)], 2).is_ok(),
        SpeechPrefillAnswerRepr::admit_all(&[status(busy), status(ok)], 2).is_err(),
        SpeechPrefillAnswerRepr::admit_all(&[status(busy), status(invalid)], 2).is_err(),
        SpeechPrefillAnswerRepr::admit_all(&[status(ok), SpeechPrefillAnswerRepr::UNWRITTEN], 2)
            .is_err(),
        SpeechPrefillAnswerRepr::admit_all(&[status(ok)], 2).is_err(),
        SpeechPrefillAnswerRepr::admit_all(
            &[SpeechPrefillAnswerRepr {
                status: ok,
                reserved: 1,
            }],
            1,
        )
        .is_err(),
    ];
    let noise = vec![0.0_f32; info.patch_floats()];
    let row = |slot| SpeechStepInput {
        slot,
        patch: 0,
        noise: &noise,
    };
    let patch = info.patch_samples as usize;
    let many: Vec<SpeechStepInput<'_>> = (0..33).map(row).collect();
    let short_noise = [0.0_f32; 1];
    let rows = [
        admit_speech_rows(&info, &[row(0), row(1)], &[patch, patch]).is_ok(),
        admit_speech_rows(&info, &[row(0), row(1)], &[patch, patch - 1]).is_err(),
        admit_speech_rows(&info, &[row(0), row(0)], &[patch, patch]).is_err(),
        admit_speech_rows(&info, &[], &[]).is_err(),
        admit_speech_rows(&info, &many, &vec![patch; 33]).is_err(),
        admit_speech_rows(&info, &[row(0)], &[patch, patch]).is_err(),
        admit_speech_rows(
            &info,
            &[SpeechStepInput {
                slot: 0,
                patch: 0,
                noise: &short_noise,
            }],
            &[patch],
        )
        .is_err(),
    ];
    let answer = |samples, stop, status| SpeechStepAnswerRepr {
        samples,
        stop,
        status,
    };
    let full = u64::from(info.patch_samples);
    let replies = [
        answer(full, 1, ok).admit(&info, patch).is_ok(),
        answer(0, 0, invalid).admit(&info, patch).is_ok(),
        SpeechStepAnswerRepr::UNWRITTEN.admit(&info, patch).is_err(),
        answer(full - 1, 0, ok).admit(&info, patch).is_err(),
        answer(full, 2, ok).admit(&info, patch).is_err(),
        answer(full, 0, invalid).admit(&info, patch).is_err(),
        answer(0, 1, invalid).admit(&info, patch).is_err(),
    ];
    let per_patch = info.reference_patch_samples as usize;
    let floats = info.patch_floats();
    let references = [
        info.admit_reference(per_patch * 2, floats * 2) == Ok(2),
        info.admit_reference(per_patch + 1, floats * 2).is_err(),
        info.admit_reference(0, floats).is_err(),
        info.admit_reference(per_patch * 2, floats * 2 - 1).is_err(),
        info.admit_reference(per_patch * (info.max_patches as usize + 1), usize::MAX)
            .is_err(),
    ];
    answers
        .iter()
        .chain(&prompts)
        .chain(&calls)
        .chain(&rows)
        .chain(&replies)
        .chain(&references)
        .all(|held| *held)
}

/// **One row's answer of a speech step**, as the judge compares it (ABI 87): the samples' bits and the stop flag.
pub type SpeechRowAnswer = (Vec<u32>, u32);

/// **Whether every row of `batched` is its row alone** (ABI 87, check 70): the same count of rows, each row's
/// sample bits and stop flag equal to the call naming it alone.
#[must_use]
pub fn speech_rows_match(alone: &[SpeechRowAnswer], batched: &[SpeechRowAnswer]) -> bool {
    alone.len() == batched.len() && alone.iter().zip(batched).all(|(one, many)| one == many)
}

/// **The judge's rule asked of answers it builds (check 70)**: equal rows held, a flipped sample bit, a flipped stop
/// flag and a missing row refused.
#[must_use]
pub fn speech_rows_judge_holds() -> bool {
    let row = |seed: u32, stop| {
        (
            (0..4).map(|index| seed * 7 + index).collect::<Vec<_>>(),
            stop,
        )
    };
    let alone = [row(1, 0), row(2, 1)];
    let mut flipped = alone.clone();
    if let Some(sample) = flipped.get_mut(1).and_then(|row| row.0.get_mut(2)) {
        *sample ^= 1;
    }
    let mut stopped = alone.clone();
    if let Some(row) = stopped.first_mut() {
        row.1 = 1;
    }
    speech_rows_match(&alone, &alone.clone())
        && !speech_rows_match(&alone, &flipped)
        && !speech_rows_match(&alone, &stopped)
        && !speech_rows_match(&alone, &alone[..1])
}

/// The patches the judges of checks 70 and 71 step every seat.
const JUDGED_PATCHES: u32 = 2;

/// **Seats `slots` prefilled fresh with their own [`ConformanceSpeechPrompt::of_slot`] and stepped together
/// [`JUDGED_PATCHES`] times**, then released: each patch's answers, a row a slot. `packed` prefills them in one
/// `prefill_speech` call, else a call a row. A row refused anywhere is the judge's refusal.
fn speech_seats_stepped(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    workspace: &SeatContextRepr,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
    slots: &[u32],
    packed: bool,
) -> PluginResult<Vec<Vec<SpeechRowAnswer>>> {
    let unanswered = |function| PluginRefusal::MalformedBuffer { function };
    let noise_of = |slot: u32, patch: u32| -> Vec<f32> {
        (0..info.patch_floats())
            .map(|index| (slot * 31 + patch * 7 + index as u32) as f32 * 0.0625 - 1.0)
            .collect()
    };
    let seat = |slot| SeatContextRepr { slot, ..*workspace };
    let prompts: Vec<ConformanceSpeechPrompt> = slots
        .iter()
        .map(|slot| ConformanceSpeechPrompt::of_slot(info, *slot))
        .collect();
    let rows: Vec<crate::plugin::repr::SpeechPrefillRowInput<'_>> = slots
        .iter()
        .zip(&prompts)
        .map(|(slot, prompt)| prompt.row(*slot))
        .collect();
    let calls: Vec<&[crate::plugin::repr::SpeechPrefillRowInput<'_>]> = if packed {
        vec![&rows]
    } else {
        rows.chunks(1).collect()
    };
    for call in calls {
        let answers = adapter.prefill_speech(executable, &seat(0), call)?;
        if answers
            .iter()
            .any(|answer| answer.status != crate::plugin::status::Status::OK.0)
        {
            return Err(unanswered(
                crate::plugin::groups::GroupFunction::PrefillSpeech,
            ));
        }
    }
    let mut patches = Vec::new();
    for patch in 0..JUDGED_PATCHES {
        let noises: Vec<Vec<f32>> = slots.iter().map(|slot| noise_of(*slot, patch)).collect();
        let rows: Vec<crate::plugin::repr::SpeechStepInput<'_>> = slots
            .iter()
            .zip(&noises)
            .map(|(slot, noise)| crate::plugin::repr::SpeechStepInput {
                slot: *slot,
                patch,
                noise,
            })
            .collect();
        let mut store = vec![vec![0.0_f32; info.patch_samples as usize]; slots.len()];
        let mut destinations: Vec<&mut [f32]> = store.iter_mut().map(Vec::as_mut_slice).collect();
        let answers = adapter.step_speech_rows(executable, &seat(0), &rows, &mut destinations)?;
        let mut answered = Vec::new();
        for (answer, samples) in answers.iter().zip(&store) {
            if answer.status != crate::plugin::status::Status::OK.0 {
                return Err(unanswered(
                    crate::plugin::groups::GroupFunction::StepSpeechRows,
                ));
            }
            answered.push((
                samples.iter().map(|value| value.to_bits()).collect(),
                answer.stop,
            ));
        }
        patches.push(answered);
    }
    for slot in slots {
        adapter.release_seat(&seat(*slot))?;
    }
    Ok(patches)
}

/// **Seats 0 to 4 prefilled and stepped alone**: each seat's answers over [`JUDGED_PATCHES`], in patch order.
fn speech_seats_alone(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    workspace: &SeatContextRepr,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
) -> PluginResult<Vec<Vec<SpeechRowAnswer>>> {
    (0..5)
        .map(|slot| {
            speech_seats_stepped(adapter, executable, workspace, info, &[slot], false)
                .map(|patches| patches.into_iter().flatten().collect())
        })
        .collect()
}

/// **Whether every patch of `slots`' rows equals the seats stepped alone**: the judges' comparison.
fn speech_patches_equal_alone(
    alone: &[Vec<SpeechRowAnswer>],
    slots: &[u32],
    patches: &[Vec<SpeechRowAnswer>],
) -> bool {
    patches.iter().enumerate().all(|(patch, answered)| {
        let expected: Option<Vec<SpeechRowAnswer>> = slots
            .iter()
            .map(|slot| alone.get(*slot as usize)?.get(patch).cloned())
            .collect();
        expected.is_some_and(|expected| speech_rows_match(&expected, answered))
    })
}

/// **Check 70 driven on a loaded speech model** (ABI 87): for calls of one, two and five rows, each of fresh seats
/// prefilled with their own [`ConformanceSpeechPrompt::of_slot`] by a call a row and stepped two patches, every row's
/// samples and stop flag equal the call naming that row alone. `workspace` names the model's workspace (its slot zero)
/// and `executable` is bound to it; seats 0 to 4 are prefilled and released by the judge. Answers `Held`, `Unrefused`
/// where a row differs, or the refusal a word answered.
pub fn speech_rows_alone_equal_batch(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    workspace: &SeatContextRepr,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
) -> CheckOutcome {
    let alone = match speech_seats_alone(adapter, executable, workspace, info) {
        Ok(alone) => alone,
        Err(refusal) => return CheckOutcome::Violated(refusal.code()),
    };
    for count in [1_u32, 2, 5] {
        let slots: Vec<u32> = (0..count).collect();
        match speech_seats_stepped(adapter, executable, workspace, info, &slots, false) {
            Ok(patches) if speech_patches_equal_alone(&alone, &slots, &patches) => {}
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return CheckOutcome::Violated(refusal.code()),
        }
    }
    CheckOutcome::Held
}

/// **Check 71 driven on a loaded speech model** (ABI 88): seats of distinct prompts prefilled in one `prefill_speech`
/// call of two and of five rows, then stepped together two patches (rows a batch holds to their own by check 70), answer
/// every row's samples and stop flag as the seat prefilled by a call of its row alone and stepped alone. The seats are
/// those of [`speech_rows_alone_equal_batch`]. Answers `Held`, `Unrefused` where a seat differs, or the refusal a word
/// answered.
pub fn speech_prefill_packed_equals_alone(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    workspace: &SeatContextRepr,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
) -> CheckOutcome {
    let alone = match speech_seats_alone(adapter, executable, workspace, info) {
        Ok(alone) => alone,
        Err(refusal) => return CheckOutcome::Violated(refusal.code()),
    };
    // a row whose latents hold a NaN is refused, the call whole and by name, before any effect (the review of the GB10
    // VoxCPM2 prompt series, its High 3): the seats it named are prefilled packed just below, which a seat left holding
    // a request would refuse
    let clean = ConformanceSpeechPrompt::of_slot(info, 0);
    let mut poisoned = ConformanceSpeechPrompt::of_slot(info, 1);
    if let Some(latent) = poisoned.0.latents.last_mut() {
        *latent = f32::NAN;
    }
    match adapter.prefill_speech(
        executable,
        &SeatContextRepr {
            slot: 0,
            ..*workspace
        },
        &[clean.row(0), poisoned.row(1)],
    ) {
        Err(PluginRefusal::NonFiniteSpeechLatents) => {}
        Err(PluginRefusal::PluginRefused { status, .. })
            if status == crate::plugin::status::Status::INVALID => {}
        _ => return CheckOutcome::Unrefused,
    }
    for slots in [vec![1_u32, 0], vec![0, 1, 2, 3, 4]] {
        match speech_seats_stepped(adapter, executable, workspace, info, &slots, true) {
            Ok(patches) if speech_patches_equal_alone(&alone, &slots, &patches) => {}
            Ok(_) => return CheckOutcome::Unrefused,
            Err(refusal) => return CheckOutcome::Violated(refusal.code()),
        }
    }
    CheckOutcome::Held
}

/// **The host's rules for a speech row with no number (check 72, ABI 89)**: `OK` with `stop = 2` and no samples is
/// admitted; the same stop with samples, a stop past 2, and stop 2 under a status other than `OK` are refused. Answers
/// whether every one held.
#[must_use]
pub fn speech_no_number_rules_hold() -> bool {
    use crate::plugin::repr::{SPEECH_STOP_NO_NUMBER, SpeechStepAnswerRepr};
    let info = conformance_speech_patches_info();
    let patch = info.patch_samples as usize;
    let no_number = SpeechStepAnswerRepr::NO_NUMBER;
    let answers = [
        no_number.holds_no_number() && no_number.admit(&info, patch).is_ok(),
        SpeechStepAnswerRepr {
            samples: u64::from(info.patch_samples),
            ..no_number
        }
        .admit(&info, patch)
        .is_err(),
        SpeechStepAnswerRepr {
            samples: 1,
            ..no_number
        }
        .admit(&info, patch)
        .is_err(),
        SpeechStepAnswerRepr {
            stop: SPEECH_STOP_NO_NUMBER + 1,
            ..no_number
        }
        .admit(&info, patch)
        .is_err(),
        SpeechStepAnswerRepr {
            samples: u64::from(info.patch_samples),
            stop: SPEECH_STOP_NO_NUMBER + 1,
            status: crate::plugin::status::Status::OK.0,
        }
        .admit(&info, patch)
        .is_err(),
        SpeechStepAnswerRepr {
            status: crate::plugin::status::Status::INVALID.0,
            ..no_number
        }
        .admit(&info, patch)
        .is_err(),
    ];
    answers.iter().all(|held| *held)
}

/// **The host's rules for an image window's cut budget (check 73, ABI 91)**: a budget beside the image flag is admitted and
/// read back, and taken off again it leaves the window; the window's other rules stand beside it; a mel window with a
/// budget, a budget beside an unknown flag and a queued window with one are refused; and the record of a window that
/// stopped begins as every step in flight's does. Answers whether every one held.
#[must_use]
pub fn tower_window_cut_rules_hold() -> bool {
    use crate::plugin::hosting::admit_enqueue_encode_features_request;
    use crate::plugin::repr::{FeatureWindowInput, TOWER_PASS_CUT};
    let values = [0.0_f32; 12];
    let image = FeatureWindowInput::image(2, 2, 3, &values);
    let mel = FeatureWindowInput::mel(3, 4, &values);
    let budgeted = |cut_ms: u16| {
        let window = image.within(cut_ms);
        window.admit().is_ok() && window.is_image() && window.cut_ms() == cut_ms
    };
    let wide = FeatureWindowInput {
        grid_width: 3,
        ..image
    };
    let unknown = FeatureWindowInput {
        flags: image.flags | 2,
        ..image
    };
    [0, 1, 95, u16::MAX].into_iter().all(budgeted)
        && image.within(95).within(0) == image
        && [mel, wide, unknown]
            .iter()
            .all(|window| window.within(95).admit().is_err())
        && mel.admit().is_ok()
        && admit_enqueue_encode_features_request(&image).is_ok()
        && admit_enqueue_encode_features_request(&image.within(95)).is_err()
        && TOWER_PASS_CUT.starts_with("a step is in flight: ")
}

/// **The host's rules for a prompt chunk run's cut budget (check 75, ABI 93)**: one budget on every chunk of a run is
/// admitted, budgets that differ are refused, a stopped run's answer counts no chunk, and the record of a run that
/// stopped begins as every step in flight's does. Answers whether every one held.
#[must_use]
pub fn chunk_run_cut_rules_hold() -> bool {
    use crate::plugin::repr::{
        PROMPT_PASS_CUT, PrefillChunkInput, PrefillChunkRepr, admit_chunk_run_answer,
        admit_prefill_chunk_run, prefill_chunk_flags,
    };
    let tokens = [7_u32; 4];
    let run = |budgets: [u16; 3]| -> Vec<PrefillChunkRepr> {
        (0_u64..)
            .zip(budgets)
            .map(|(at, cut_ms)| {
                let decides = at == 2;
                let mut chunk = PrefillChunkInput {
                    slot: 0,
                    decides,
                    decode_row: false,
                    first_position: at * 4,
                    tokens: &tokens,
                    prompt_end: 12,
                }
                .repr();
                chunk.decides = prefill_chunk_flags(decides, false, cut_ms);
                chunk
            })
            .collect()
    };
    [0, 1, 250, u16::MAX].into_iter().all(|budget| {
        let run = run([budget; 3]);
        admit_prefill_chunk_run(&run, &[4], Some(4)) == Ok(1)
            && run.iter().all(|chunk| chunk.cut_ms() == budget)
    }) && [[0, 9, 9], [9, 0, 9], [9, 9, 0], [9, 9, 8]]
        .into_iter()
        .all(|budgets| admit_prefill_chunk_run(&run(budgets), &[4], Some(4)).is_err())
        && admit_chunk_run_answer(3, 0, false).is_some()
        && PROMPT_PASS_CUT.starts_with("a step is in flight: ")
}

/// **The host's rules for the requests that wait (check 76, ABI 95)**: `reserve_seat` carries up to
/// [`SeatContextRepr::MOST_WAITING`] of them, and no other word of a seat carries any. Answers whether every one held.
#[must_use]
pub fn waiting_request_rules_hold(seat: &SeatContextRepr) -> bool {
    use crate::plugin::groups::GroupFunction;
    let admitted = |function, waiting| SeatContextRepr { waiting, ..*seat }.admit(function).is_ok();
    let most = SeatContextRepr::MOST_WAITING;
    let word = GroupFunction::ReserveSeat;
    [0, 1, most]
        .into_iter()
        .all(|waiting| admitted(word, waiting))
        && !admitted(word, most + 1)
        && [
            GroupFunction::AcquireSeat,
            GroupFunction::RetireSeat,
            GroupFunction::GetSeatSupply,
            GroupFunction::TruncateSeat,
            GroupFunction::GetSeatCapacity,
            GroupFunction::ReleaseSeat,
        ]
        .into_iter()
        .all(|word| admitted(word, 0) && !admitted(word, 1))
}

/// **Check 76 driven on a loaded model** (ABI 95): `seat`, which holds nothing, is promised `positions` beside nobody, gives
/// the promise back, and is asked the same beside `waiting` requests. Granted, the answer is the first one's `granted`,
/// `prompt_word` and `blocks_wanted`. Short, it took nothing: the blocks the seat holds and those free are what they were
/// before the word; and the ask beside nobody that follows is granted as the first was. Answers whether the count was
/// granted, `Err` with what went wrong otherwise.
pub fn a_count_changes_no_promise<A: TrustedModelTransport + ?Sized>(
    adapter: &mut A,
    seat: &SeatContextRepr,
    positions: u64,
    waiting: u32,
) -> Result<bool, String> {
    let ask = |adapter: &mut A, waiting, positions| {
        let seat = SeatContextRepr { waiting, ..*seat };
        let answer = adapter.reserve_seat(&seat, positions);
        let answer = answer.map_err(|refusal| format!("beside {waiting}: {refusal:?}"))?;
        Ok::<_, String>((answer.granted, answer.prompt_word, answer.blocks_wanted))
    };
    // (read before anything is asked again: the ask beside nobody would cover a promise a short answer left on the seat)
    let stands = |adapter: &mut A| {
        let (seat, pool) = adapter
            .get_seat_capacity(seat)
            .map_err(|refusal| format!("the seat's blocks: {refusal:?}"))?;
        Ok::<_, String>((seat.held_blocks, pool.free))
    };
    let alone = ask(adapter, 0, positions)?;
    if alone.0 != 1 {
        return Err(format!(
            "{positions} positions are not to be had beside nobody"
        ));
    }
    ask(adapter, 0, 0)?;
    let before = stands(adapter)?;
    let beside = ask(adapter, waiting, positions)?;
    let granted = beside.0 == 1;
    let last = if granted {
        beside
    } else {
        let after = stands(adapter)?;
        if after != before {
            return Err(format!(
                "short beside {waiting}, and the blocks held and free went from {before:?} to {after:?}"
            ));
        }
        ask(adapter, 0, positions)?
    };
    ask(adapter, 0, 0)?;
    if last == alone {
        Ok(granted)
    } else {
        Err(format!(
            "{last:?} beside {waiting}, {alone:?} beside nobody"
        ))
    }
}

/// **Check 75 driven on a loaded model** (ABI 93): `run`, whose last chunk decides, is written with a cut budget, and
/// `other`, a deciding chunk of another seat, whole between every two of its segments. Both rows are what the same words
/// answer with nothing held, bit for bit, and every stopped segment counts no chunk. Answers the segments the run took,
/// `Err` with what went wrong otherwise. `budget_ms` of zero writes the run whole.
pub fn a_held_run_is_left_alone(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    (seat, run): (
        &SeatContextRepr,
        &[crate::plugin::repr::PrefillChunkInput<'_>],
    ),
    (beside, other): (&SeatContextRepr, crate::plugin::repr::PrefillChunkInput<'_>),
    (words, budget_ms): (usize, u16),
) -> Result<u32, String> {
    let bits = |row: &[f32]| row.iter().map(|value| value.to_bits()).collect::<Vec<_>>();
    let other_row = |adapter: &mut dyn WorkerTransport| -> Result<Vec<u32>, String> {
        let mut row = vec![0.0_f32; words];
        adapter
            .prefill_rows(executable, beside, &[other], &mut [row.as_mut_slice()])
            .map_err(|refusal| format!("the other seat's prompt: {refusal:?}"))?;
        Ok(bits(&row))
    };
    let mut whole = vec![0.0_f32; words];
    let mut completed = 0_u64;
    adapter
        .prefill_chunk_run(
            executable,
            seat,
            run,
            &mut [whole.as_mut_slice()],
            &mut completed,
        )
        .map_err(|refusal| format!("the whole run: {refusal:?}"))?;
    let alone = other_row(adapter)?;
    for segment in 1..=1_024_u32 {
        let mut row = vec![0.0_f32; words];
        match adapter.prefill_chunk_run_cut(
            executable,
            seat,
            run,
            &mut [row.as_mut_slice()],
            &mut completed,
            budget_ms,
        ) {
            Ok(_) if bits(&row) == bits(&whole) => return Ok(segment),
            Ok(_) => return Err(format!("the run's row differs after {segment} segments")),
            Err(PluginRefusal::PluginRefused { status, .. })
                if status == crate::plugin::status::Status::BUSY && completed == 0 => {}
            Err(refusal) => return Err(format!("segment {segment}: {refusal:?} at {completed}")),
        }
        if other_row(adapter)? != alone {
            return Err(format!(
                "the other seat's row differs beside segment {segment}"
            ));
        }
    }
    Err("the run never ended".to_owned())
}

/// **Check 72 driven on a loaded speech model** (ABI 89): `slot` prefilled with its own prompt, then stepped once with
/// noise that holds a NaN, answers [`crate::plugin::repr::SpeechStepAnswerRepr::NO_NUMBER`] and writes nothing, and its
/// seat steps no more (its next row `INVALID`); the seat is released. A backend's noise is its input, so only a model
/// whose patch follows its noise (the conformance fixture) is driven so. Answers `Held`, `Unrefused` where the row was
/// answered otherwise, or the refusal a word answered.
pub fn speech_no_number_answered(
    adapter: &mut dyn WorkerTransport,
    executable: crate::plugin::repr::ExecutableHandle,
    workspace: &SeatContextRepr,
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
    slot: u32,
) -> CheckOutcome {
    let seat = SeatContextRepr { slot, ..*workspace };
    let prompt = ConformanceSpeechPrompt::of_slot(info, slot);
    match adapter.prefill_speech(executable, workspace, &[prompt.row(slot)]) {
        Ok(answers) if answers.first().map(|answer| answer.status) == Some(0) => {}
        Ok(_) => return CheckOutcome::Unrefused,
        Err(refusal) => return CheckOutcome::Violated(refusal.code()),
    }
    let mut noise = vec![0.25_f32; info.patch_floats()];
    if let Some(value) = noise.get_mut(1) {
        *value = f32::NAN;
    }
    let marker = 7.5_f32;
    let mut held = true;
    for patch in 0..2 {
        let row = crate::plugin::repr::SpeechStepInput {
            slot,
            patch: 0,
            noise: &noise,
        };
        let mut samples = vec![marker; info.patch_samples as usize];
        let answers = match adapter.step_speech_rows(
            executable,
            workspace,
            &[row],
            &mut [samples.as_mut_slice()],
        ) {
            Ok(answers) => answers,
            Err(refusal) => return CheckOutcome::Violated(refusal.code()),
        };
        let Some(answer) = answers.first() else {
            return CheckOutcome::Unrefused;
        };
        held &= if patch == 0 {
            *answer == crate::plugin::repr::SpeechStepAnswerRepr::NO_NUMBER
                && samples
                    .iter()
                    .all(|value| value.to_bits() == marker.to_bits())
        } else {
            answer.status == crate::plugin::status::Status::INVALID.0
        };
    }
    if let Err(refusal) = adapter.release_seat(&seat) {
        return CheckOutcome::Violated(refusal.code());
    }
    if held {
        CheckOutcome::Held
    } else {
        CheckOutcome::Unrefused
    }
}

/// **The host's rules for a shape's suppressed words, asked with hostile blocks (check 67, ABI 85)**: every block the
/// list holds must be refused by the shape's admission, the well-formed list admitted and read back. Answers whether every
/// one held.
pub fn shape_suppressed_tokens_host_rules_hold() -> bool {
    use crate::plugin::repr::SuppressedTokensRepr;
    let mut listed = conformance_shape();
    let last = u32::try_from(listed.vocabulary - 1).unwrap_or(0);
    let Some(words) = SuppressedTokensRepr::of(&[last, 1]) else {
        return false;
    };
    listed.suppressed = words;
    let refused = |change: fn(&mut crate::plugin::repr::ModelShapeRepr)| {
        let mut hostile = listed;
        change(&mut hostile);
        hostile.admit().is_err()
    };
    let hostile = [
        // More words than the block holds, and a reserved word set.
        refused(|shape| shape.suppressed.count = 17),
        refused(|shape| shape.suppressed.reserved = 1),
        // A word set past the count.
        refused(|shape| shape.suppressed.ids[2] = 3),
        // Words out of ascending order, and one named twice.
        refused(|shape| shape.suppressed.ids.swap(0, 1)),
        refused(|shape| shape.suppressed.ids[1] = shape.suppressed.ids[0]),
        // A word past the vocabulary.
        refused(|shape| {
            shape.suppressed.ids[1] = u32::try_from(shape.vocabulary).unwrap_or(u32::MAX)
        }),
    ];
    // the mask's one definition (the review of b2ccfeac1, its High 2): a listed NaN stays, so `[NaN, 5]` with word 0
    // listed is still refused by a sampled pick and a row of nothing but NaN names no token; a listed number is negative
    // infinity, so a greedy pick passes a listed peak
    let masked = |mut row: Vec<f32>| {
        SuppressedTokensRepr::mask_row(&[0, 2], &mut row);
        row
    };
    let mixed = masked(vec![f32::NAN, 5.0]);
    let all_nan = masked(vec![f32::NAN; 3]);
    let peaked = masked(vec![1.0, 2.0, 9.0]);
    let mask_holds = matches!(mixed.as_slice(), [nan, five] if nan.is_nan() && *five == 5.0)
        && all_nan.iter().all(|value| value.is_nan())
        && crate::plugin::repr::GreedyPickRepr::of_row(&all_nan).token
            == crate::plugin::repr::GreedyPickRepr::NONE_TOKEN
        && peaked == [f32::NEG_INFINITY, 2.0, f32::NEG_INFINITY]
        && crate::plugin::repr::GreedyPickRepr::of_row(&peaked).token == 1;
    hostile.iter().all(|held| *held)
        && mask_holds
        && listed.admit().is_ok()
        && listed.suppressed.ids() == [1, last]
        && conformance_shape().admit().is_ok()
}

/// **Check 62's outcome**: the host's rules held, the sizing word asked for a hostile block answered nothing, and
/// nothing fenced.
#[must_use]
pub const fn shape_layer_kinds_follow_their_rule(
    host_rules_hold: bool,
    hostile_answered: bool,
    fenced: bool,
) -> CheckOutcome {
    if fenced {
        return CheckOutcome::Violated(RefusalCode::WORKER_LOST);
    }
    if !host_rules_hold || hostile_answered {
        return CheckOutcome::Unrefused;
    }
    CheckOutcome::Held
}

/// Runs the suite.
///
/// It never returns early on a failed check: a report with one row missing is not comparable with
/// one that has it, and comparability across hosting modes is the point. What it does return early
/// on is a failure to authenticate the caller-owned device and its original source operation.
/// Backend/device creation and retirement remain with that caller; this suite borrows both.
pub fn run<B>(
    port: &ModelPort,
    device: &crate::plugin::session::DeviceFront,
    world: &ConformanceWorld,
    source: &CurrentSourceOperation<'_, B>,
) -> PluginResult<ConformanceReport> {
    let (backend, device, security) = port.source_device(source, device)?;
    if security != world.security {
        source.registration().fence();
        return Err(PluginRefusal::MalformedBuffer {
            function: crate::plugin::groups::GroupFunction::SetWeightTiers,
        });
    }
    port.with_source_transport(source, |adapter| {
        run_held(adapter, backend, device, world, port, source)
    })
}

fn run_held<B>(
    adapter: &mut dyn WorkerTransport,
    backend: crate::plugin::repr::BackendHandle,
    device: crate::plugin::repr::DeviceHandle,
    world: &ConformanceWorld,
    port: &ModelPort,
    source: &CurrentSourceOperation<'_, B>,
) -> PluginResult<ConformanceReport> {
    let mode = adapter.hosting();
    let mut results = Vec::new();
    let mut record = |check: ConformanceCheck, outcome: CheckOutcome| {
        results.push(CheckResult {
            check,
            outcome,
            not_applicable: None,
        });
    };

    record(
        ConformanceCheck::CreateAndOpen,
        if backend.is_null() || device.is_null() {
            CheckOutcome::Unrefused
        } else {
            CheckOutcome::Unverified
        },
    );

    // Check 20, before any call a misbehaving plugin can turn into a fence.
    let opened_identity = adapter.opened_device_identity(device);
    record(
        ConformanceCheck::OpenedDeviceIdentityFollowsDeclaration,
        identity_follows_declaration(
            world.expected_predicates & (1 << CapabilityPredicate::OpenedDeviceIdentity.bit()) != 0,
            &opened_identity,
            adapter.terminally_fenced(),
        ),
    );

    let capabilities = adapter.capabilities(device);
    // over the worker bridge the asynchronous transfers (ABI 54), graph calls in flight (ABI 67) and chained sampled
    // picks (ABI 70) are absent whatever the plugin declares
    let expected_predicates = match mode {
        HostingMode::InProcess => world.expected_predicates,
        HostingMode::WorkerProcess => {
            world.expected_predicates
                & !(1 << CapabilityPredicate::PrefixTransferAsync.bit())
                & !(1 << CapabilityPredicate::TensorGraphAsync.bit())
                & !(1 << CapabilityPredicate::ChainedSampled.bit())
                & !(1 << CapabilityPredicate::PromptChunkRun.bit())
                & !(1 << CapabilityPredicate::RegionLending.bit())
                & !(1 << CapabilityPredicate::SideRowsBehind.bit())
        }
    };
    record(
        ConformanceCheck::CapabilitiesMatchDeclaration,
        match capabilities {
            Ok(blob)
                if blob.predicate_bits() == expected_predicates
                    && blob.compliance_scopes == world.expected_scopes
                    && blob.reserved == 0 =>
            {
                CheckOutcome::Held
            }
            Ok(_) => CheckOutcome::Unrefused,
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    record(
        ConformanceCheck::HealthIsAnswered,
        expect_ok(adapter.health(device).map(|_| ())),
    );

    record(
        ConformanceCheck::WrongAnswerDeclarationIsAnswered,
        match adapter.wrong_answer_declaration(device) {
            Ok(declaration)
                if declaration.probes() == world.expected_wrong_answer_probes
                    && declaration.declared() == !world.expected_wrong_answer_probes.is_empty() =>
            {
                CheckOutcome::Held
            }
            Ok(_) => CheckOutcome::Unrefused,
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    let queue = adapter.create_queue(device, 0)?;
    let submit_leases = [5_u64, 6_u64];
    let mut submit_identity = identity(world, 100);
    submit_identity.state_read_lease_ids = SliceRepr::of(&submit_leases);
    record(
        ConformanceCheck::SubmitAnswersWithEvent,
        match adapter.submit(queue, &submit_identity, &submit_leases) {
            Ok(event) if !event.is_null() => match adapter.wait_event(event, u64::MAX) {
                Ok(()) => CheckOutcome::Held,
                Err(refusal) => CheckOutcome::Violated(refusal.code()),
            },
            Ok(_) => CheckOutcome::Unrefused,
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    let executable = adapter.compile_region(device, &ArtifactRepr::from_hash(hash_of(1)))?;
    let preconditions = [requirement(2), requirement(3)];
    let contracts = [hash_of(4)];
    let digest = precondition_digest(&preconditions);
    let execute_info = ExecuteInfoRepr {
        struct_size: std::mem::size_of::<ExecuteInfoRepr>(),
        identity: identity(world, 200),
        exact_preconditions: SliceRepr::empty(),
        publication_contracts: SliceRepr::empty(),
        inputs: SliceRepr::empty(),
        outputs: SliceRepr::empty(),
    };
    let first = adapter.execute(
        executable,
        &execute_info,
        &preconditions,
        &contracts,
        &[],
        ExecutionBuffers::default(),
    );
    if let Ok(result) = first.as_ref() {
        adapter.wait_event(result.event, u64::MAX)?;
    }
    record(
        ConformanceCheck::SecurityEnvelopePreserved,
        match &first {
            Ok(result) => match world.security.unchanged(result.observed_security) {
                Ok(()) => CheckOutcome::Held,
                // The adapter compares the envelope itself, so an altered one cannot arrive here
                // as `Ok`. If it ever does, the enforcement was removed and this says so.
                Err(_) => CheckOutcome::Unrefused,
            },
            // The core refusing an altered envelope *is* the rule: the criterion says "substituting
            // the context in transit is a refusal", so the refusal is the property, not a violation.
            Err(refusal)
                if refusal.code() == RefusalCode::SECURITY_CONTEXT_ALTERED
                    || refusal.code() == RefusalCode::TENANT_ALTERED =>
            {
                CheckOutcome::Held
            }
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    let exact_bind = BindInfoRepr {
        struct_size: std::mem::size_of::<BindInfoRepr>(),
        constraint_profile: profile(5),
        carries_exact_requirement: 1,
        security: world.security,
        allocations: SliceRepr::empty(),
    };
    record(
        ConformanceCheck::BindRefusesExactRequirement,
        expect_refusal(
            adapter.bind(executable, &exact_bind, &[]),
            RefusalCode::BIND_CARRIES_EXACT_REQUIREMENT,
        ),
    );

    record(
        ConformanceCheck::ExecuteRequiresPreconditions,
        expect_refusal(
            adapter
                .execute(
                    executable,
                    &execute_info,
                    &[],
                    &contracts,
                    &[],
                    ExecutionBuffers::default(),
                )
                .map(|_| ()),
            RefusalCode::EXECUTE_WITHOUT_PRECONDITIONS,
        ),
    );

    // Two executes, two submissions. A plugin that kept the first one's preconditions says so in
    // what it echoes, and `ExecuteRequest::confirm` is what compares.
    let second_info = ExecuteInfoRepr {
        identity: identity(world, 201),
        ..execute_info
    };
    let second = adapter.execute(
        executable,
        &second_info,
        &preconditions,
        &contracts,
        &[],
        ExecutionBuffers::default(),
    );
    if let Ok(result) = second.as_ref() {
        adapter.wait_event(result.event, u64::MAX)?;
    }
    record(
        ConformanceCheck::PreconditionsAreNotCached,
        match (&first, &second) {
            (Ok(_), Ok(result)) => {
                let mut with_slices = second_info;
                with_slices.exact_preconditions = SliceRepr::of(&preconditions);
                with_slices.publication_contracts = SliceRepr::of(&contracts);
                match ExecuteRequest::admit(&with_slices)
                    .and_then(|request| request.confirm(result, &digest))
                {
                    Ok(()) => CheckOutcome::Held,
                    Err(refusal) => CheckOutcome::Violated(refusal.code()),
                }
            }
            (Err(refusal), _) | (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
        },
    );

    // Bytes, end to end, through the ABI and nothing else.
    //
    // Until `TF-P02-011`'s second round the whole boundary could not do this: `ExecuteInfoRepr`
    // carried no buffer, `ExecuteResultRepr` had nowhere for a result, and the memory group's
    // `copy` took two device allocations and no host pointer, so the only byte-carrying functions
    // in the ABI were gated by a durability capability
    // (`evidence/TF-P02-028/abi-gaps.md`, G1). The check is written so that it assumes nothing
    // about what the plugin computes — the two properties are that memory is memory, and that a
    // declared output region is actually written.
    record(
        ConformanceCheck::ExecutionCarriesBytesBothWays,
        execution_carries_bytes(adapter, device, executable, world),
    );

    record(
        ConformanceCheck::RelocationPreservesExecutable,
        expect_ok(
            ExactRelocation::of(executable)
                .apply(executable)
                .map(|_| ()),
        ),
    );

    let transitions = [StateTransitionRepr {
        from: profile(6),
        to: profile(7),
        is_lossy: 1,
        admission: hash_of(8),
        durability_class: 1,
        orphan_ref: hash_of(9),
    }];
    let maintenance = MaintenanceCommitInfoRepr {
        struct_size: std::mem::size_of::<MaintenanceCommitInfoRepr>(),
        transitions: SliceRepr::empty(),
        safe_point: hash_of(10),
        security: world.security,
    };
    record(
        ConformanceCheck::MaintenanceIsNotExecute,
        expect_refusal(
            BackendWork::Maintenance(maintenance)
                .into_execute()
                .map(|_| ()),
            RefusalCode::MAINTENANCE_ON_EXECUTE_PATH,
        ),
    );

    let state = adapter.materialize_state(device, requirement(11))?;
    let commit = adapter.maintenance_commit(state, &maintenance, &transitions);
    let range = BlockRangeRepr {
        first_block: 0,
        block_count: 4,
        tier: 0,
        reserved: 0,
    };
    record(
        ConformanceCheck::AsyncStateIsProtected,
        match (commit, adapter.prefetch_blocks(state, range)) {
            (Ok(commit), Ok(prefetch)) => {
                let wait_commit = adapter.wait_event(commit, u64::MAX);
                let wait_prefetch = adapter.wait_event(prefetch.event, u64::MAX);
                match (wait_commit, wait_prefetch) {
                    (Ok(()), Ok(())) => CheckOutcome::Held,
                    (Err(refusal), _) | (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
                }
            }
            (Err(refusal), _) | (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
        },
    );

    let store = adapter.open_store(device, 1)?;
    let manifest = hash_of(12);
    record(
        ConformanceCheck::DurabilityIsProved,
        match adapter.durability_proof(store, manifest) {
            Ok(proof) if proof.manifest_hash == manifest && proof.is_present != 0 => {
                CheckOutcome::Held
            }
            Ok(_) => CheckOutcome::Unrefused,
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    let key = OperationAttemptKeyRepr {
        operation_kind: world.dedupe_operation_kind,
        sequence: 1,
        incarnation: 1,
        recovery_domain: 1,
        portable_identity: hash_of(13),
    };
    record(
        ConformanceCheck::AttemptStatusTagIsKnown,
        expect_ok(adapter.query_attempt_status(backend, &key).map(|_| ())),
    );

    // The rule: a deduplicated dispatch is legal only for a kind the backend declared at the
    // query+dedupe level. The capability is asked for first, and the dispatch is attempted for the
    // kind that does *not* have it.
    let plain_key = OperationAttemptKeyRepr {
        operation_kind: world.plain_operation_kind,
        ..key
    };
    let dedupe_outcome = match (
        adapter.operation_capability(backend, world.plain_operation_kind),
        adapter.operation_capability(backend, world.dedupe_operation_kind),
    ) {
        (Ok(plain), Ok(dedupe)) => {
            let mut admission = DedupeAdmission::new();
            admission.declare(world.plain_operation_kind, plain.level);
            admission.declare(world.dedupe_operation_kind, dedupe.level);
            // The kind that does not carry the level is refused before the call happens, and the
            // one that does goes through. Both halves, because a gate that refuses everything is
            // not a gate.
            let refused = expect_refusal(
                admission.admit(world.plain_operation_kind, "plain"),
                RefusalCode::DEDUPE_FOR_NON_DEDUPE_KIND,
            );
            let admitted = admission
                .admit(world.dedupe_operation_kind, "dedupe")
                .and_then(|()| {
                    adapter
                        .dispatch_deduplicated(backend, &key, &submit_identity, &submit_leases)
                        .and_then(|event| adapter.wait_event(event, u64::MAX))
                });
            // And the boundary itself, with the caller-side gate bypassed: `plain_key` was built
            // for exactly this and then dropped with a `let _ =`, so nothing checked what the
            // adapter does when the dispatch is issued anyway. Defense in depth, not instead of the
            // gate: both halves are asserted.
            let boundary = expect_refusal(
                adapter
                    .dispatch_deduplicated(backend, &plain_key, &submit_identity, &submit_leases)
                    .map(|_| ()),
                RefusalCode::DEDUPE_FOR_NON_DEDUPE_KIND,
            );
            match (refused, admitted, boundary) {
                (CheckOutcome::Held, Ok(()), CheckOutcome::Held) => CheckOutcome::Held,
                (CheckOutcome::Held, Err(refusal), _) => CheckOutcome::Violated(refusal.code()),
                (CheckOutcome::Held, Ok(()), other) | (other, _, _) => other,
            }
        }
        (Err(refusal), _) | (_, Err(refusal)) => CheckOutcome::Violated(refusal.code()),
    };
    record(ConformanceCheck::DedupeOnlyForDedupeKind, dedupe_outcome);

    record(
        ConformanceCheck::RecoveryPositionIsAttested,
        expect_ok(adapter.recovery_position(backend).map(|_| ())),
    );

    record(
        ConformanceCheck::IncarnationsComeFromTheStore,
        match adapter.recoverable_incarnations(backend) {
            Ok(list) if list == world.durable_incarnations.to_vec() => CheckOutcome::Held,
            Ok(_) => CheckOutcome::Unrefused,
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    // A function the registry admitted answering `Unsupported` is the late-unsupported violation.
    // The suite reaches it by calling one, and a conforming plugin simply answers.
    record(
        ConformanceCheck::RequiredOperationDoesNotAnswerUnsupported,
        match adapter.health(device) {
            Ok(_) => CheckOutcome::Held,
            Err(PluginRefusal::LateUnsupported { .. }) => {
                CheckOutcome::Violated(RefusalCode::LATE_UNSUPPORTED)
            }
            Err(refusal) => CheckOutcome::Violated(refusal.code()),
        },
    );

    // Check 21, the ADR-0034 Stage 2 group. It is a presence check and not an exercise of a live
    // seat: the suite loads no model, so it names no workspace, and the two answers it compares are
    // the undeclared refusal and the declared backend's own refusal of a workspace it does not
    // hold. What that establishes is exactly what check 20 establishes for the identity group — a
    // group whose presence follows the declaration, and neither answer fencing the adapter.
    let seat = SeatContextRepr {
        struct_size: std::mem::size_of::<SeatContextRepr>(),
        security: world.security,
        device_incarnation: device.generation().max(1),
        model: ModelHandle::NULL,
        workspace: WorkspaceHandle::NULL,
        slot: 0,
        waiting: 0,
    };
    let seat_capacity = adapter.get_seat_capacity(&seat);
    let both_declared = world.expected_predicates
        & ((1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit()))
        == (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit());
    record(
        ConformanceCheck::ModelExecutionStateFollowsDeclaration,
        model_execution_state_follows_declaration(
            both_declared,
            &seat_capacity,
            adapter.terminally_fenced(),
        ),
    );

    // Check 22, the ADR-0037 group, in check 21's shape: the observation function against a seat
    // context naming no workspace.
    let occupancy = adapter.last_step_occupancy(&seat);
    let serving_mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::ServingSupport.bit());
    record(
        ConformanceCheck::ServingSupportFollowsDeclaration,
        serving_support_follows_declaration(
            world.expected_predicates & serving_mask == serving_mask,
            &occupancy,
            adapter.terminally_fenced(),
        ),
    );

    // Check 23, the ADR-0038 word, in check 21's shape: one step against a seat context naming no
    // workspace, and the same word with a `rows` span that is not one whole row wide.
    let step = crate::plugin::repr::BatchedStepRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
        slot: 0,
        token: 1,
        position: 0,
    };
    let mut row = [0.0_f32; 4];
    let mut presence = [0_u8; 1];
    let mut one: [&mut [f32]; 1] = [&mut row];
    let step_answer = adapter.step_rows(executable, &seat, &[step], &mut one, &mut presence);
    // Two steps on distinct seats and two destinations of different widths: no width can pair rows
    // to steps, so the word must not answer `Ok` to it, whatever refuses it first. With no
    // workspace the ownership comparison refuses it before the widths do, so this probe is about
    // the answer and not about the rule; `not_checked` says exactly that, and
    // `a_step_word_admits_one_destination_per_step_at_one_width` and
    // `a_step_word_refuses_destinations_that_are_not_one_row_each` are where the width rule itself
    // is witnessed, at the host and against a fixture that has a workspace.
    let second = crate::plugin::repr::BatchedStepRepr { slot: 1, ..step };
    let mut wide = [0.0_f32; 4];
    let mut narrow = [0.0_f32; 3];
    let mut ragged: [&mut [f32]; 2] = [&mut wide, &mut narrow];
    let mut two = [0_u8; 2];
    let malformed = adapter.step_rows(executable, &seat, &[step, second], &mut ragged, &mut two);
    let step_mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
        | (1 << CapabilityPredicate::ModelExecutionState.bit())
        | (1 << CapabilityPredicate::ModelStepRows.bit());
    record(
        ConformanceCheck::ModelStepRowsFollowsDeclaration,
        model_step_rows_follows_declaration(
            world.expected_predicates & step_mask == step_mask,
            &step_answer,
            &malformed,
            adapter.terminally_fenced(),
        ),
    );

    // Check 26, the ADR-0043 word, asked here — beside check 23, whose shape it has — so that no
    // later check's fence can stand in for its answer; recorded after check 25, in its turn. One
    // input against a seat naming no workspace, and two inputs with one destination.
    let encode_outcome = model_encode_check(adapter, executable, &seat, world.expected_predicates);

    // Check 28, the ABI 20 group, asked here for the same reason and recorded last: the two
    // mandatory words and the drafting word against a seat naming no workspace, and a verify of two
    // tokens with one destination.
    let speculative_outcome = {
        let mut row = [0.0_f32; 4];
        let mut one: [&mut [f32]; 1] = [&mut row];
        let run = |tokens| crate::plugin::repr::VerifyRunInput {
            slot: 0,
            first_position: 0,
            tokens,
        };
        let verify = adapter.verify_rows(executable, &seat, &[run(&[1])], &mut one);
        let malformed = adapter.verify_rows(executable, &seat, &[run(&[1, 2])], &mut one);
        let commit =
            adapter.commit_verified(&seat, &[crate::plugin::repr::CommitVerifiedRepr::new(0, 0)]);
        let mut proposals = [0_u32; 2];
        let draft = adapter.draft(executable, &seat, 1, &mut proposals);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit());
        let declared = world.expected_predicates & mask == mask;
        speculative_verify_follows_declaration(
            declared,
            declared
                && world.expected_predicates & (1 << CapabilityPredicate::SpeculativeDraft.bit())
                    != 0,
            &verify,
            &malformed,
            &commit,
            &draft,
            adapter.terminally_fenced(),
        )
    };

    // Check 29, the ABI 21 group, asked here for the same reason and recorded last: `span_model`
    // on a load nobody began and `get_stage_ledger` on the seat naming no workspace.
    let span_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let stages = [
            crate::plugin::repr::DeviceStageRepr::new(device, 1),
            crate::plugin::repr::DeviceStageRepr::new(
                crate::plugin::repr::DeviceHandle::new(u64::MAX, device.generation()),
                2,
            ),
        ];
        // A handle of the live generation that no begin minted: the worker client fences a null
        // or stale handle before anything else, and this check is about ownership.
        let stray = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let span = adapter.span_model(stray, &context, &stages);
        let ledger = adapter.get_stage_ledger(&seat, 0);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::DeviceSpan.bit());
        device_span_follows_declaration(
            world.expected_predicates & mask == mask,
            &span,
            &ledger,
            adapter.terminally_fenced(),
        )
    };

    // Check 30, the ABI 22 group, asked here for the same reason and recorded last: the device's
    // capability rows, `set_precision_plan` on a load nobody began and `get_precision_plan` on the
    // seat naming no workspace.
    let precision_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let plan = [crate::plugin::repr::PrecisionRoleRepr::request(
            crate::plugin::repr::precision_role::KV_CACHE_KEY,
            crate::plugin::repr::PrecisionRoleRepr::PREFERRED,
            crate::plugin::repr::PrecisionRoleRepr::NATIVE,
            [0; 4],
        )];
        let mut answer = [crate::plugin::repr::PrecisionRoleRepr::UNWRITTEN];
        let stray = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let rows = adapter.precision_capabilities(device);
        let set = adapter.set_precision_plan(stray, &context, &plan, &mut answer);
        let mut effective = [crate::plugin::repr::PrecisionRoleRepr::UNWRITTEN; 4];
        let effective_plan = adapter.get_precision_plan(&seat, &mut effective);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::ComputePrecision.bit());
        let declared = world.expected_predicates & mask == mask;
        match compute_precision_follows_declaration(
            declared,
            &rows,
            &set,
            &effective_plan,
            adapter.terminally_fenced(),
        ) {
            // ABI 57: the working-set word from the shape alone, beside the conformance manifest, and beside it under
            // a forged address; ABI 58: beside a manifest and the resident metadata its section names, the metadata
            // under a forged address, and metadata the section does not name
            CheckOutcome::Held => match conformance_metadata_manifest() {
                None => CheckOutcome::Unverified,
                Some((named, named_address)) => {
                    let shape = conformance_shape();
                    let manifest = conformance_graph_manifest();
                    let mut ask = |manifest, metadata| {
                        adapter.plan_working_set(device, &shape, manifest, metadata, 1, 16, &plan)
                    };
                    let metadata = conformance_metadata_hash();
                    let mut forged_metadata = metadata;
                    forged_metadata.digest[0] ^= 1;
                    let unnamed: &[u8] = b"atem";
                    let alone = ask(None, None);
                    let beside = ask(Some((manifest, conformance_graph_manifest_hash())), None);
                    let with_metadata = ask(
                        Some((&named, named_address)),
                        Some((CONFORMANCE_METADATA, metadata)),
                    );
                    let forged = ask(Some((manifest, forged_conformance_manifest_hash())), None);
                    let forged_metadata = ask(
                        Some((&named, named_address)),
                        Some((CONFORMANCE_METADATA, forged_metadata)),
                    );
                    let unnamed = ask(
                        Some((&named, named_address)),
                        Some((unnamed, named_hash(unnamed, b"tentaforge-model-section"))),
                    );
                    working_set_beside_its_artifacts_follows_declaration(
                        declared,
                        [&alone, &beside, &with_metadata],
                        [&forged, &forged_metadata, &unnamed],
                        adapter.terminally_fenced(),
                    )
                }
            },
            other => other,
        }
    };

    // Check 31, the ABI 23 group, asked here for the same reason and recorded last: `span_tensor`
    // on a load nobody began and `get_tensor_links` on the seat naming no workspace.
    let tensor_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let ranks = [
            crate::plugin::repr::TensorRankRepr::new(device),
            crate::plugin::repr::TensorRankRepr::new(crate::plugin::repr::DeviceHandle::new(
                u64::MAX,
                device.generation(),
            )),
        ];
        let stray = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let span = adapter.span_tensor(stray, &context, &ranks);
        let mut links = [crate::plugin::repr::TensorLinkRepr::UNWRITTEN; 2];
        let answered = adapter.get_tensor_links(&seat, &mut links);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::DeviceSpan.bit())
            | (1 << CapabilityPredicate::TensorSpan.bit());
        tensor_span_follows_declaration(
            world.expected_predicates & mask == mask,
            &span,
            &answered,
            adapter.terminally_fenced(),
        )
    };

    // Check 32, the ABI 24 group, asked here for the same reason and recorded last:
    // `get_tensor_composition` on the seat naming no workspace.
    let composition_outcome = {
        let answered = adapter.get_tensor_composition(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::DeviceSpan.bit())
            | (1 << CapabilityPredicate::TensorSpan.bit())
            | (1 << CapabilityPredicate::TensorComposition.bit());
        tensor_composition_follows_declaration(
            world.expected_predicates & mask == mask,
            &answered,
            adapter.terminally_fenced(),
        )
    };

    // Check 33, the ABI 25 group, asked here for the same reason and recorded last:
    // `join_tensor_group` on a load nobody began, with a well-formed member of a pair.
    let exchange_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let ranks = [crate::plugin::repr::TensorRankRepr::new(device)];
        let stray = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let join = conformance_member(0)
            .and_then(|member| adapter.join_tensor_group(stray, &context, &member, &ranks));
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::DeviceSpan.bit())
            | (1 << CapabilityPredicate::TensorSpan.bit())
            | (1 << CapabilityPredicate::TensorComposition.bit())
            | (1 << CapabilityPredicate::TensorExchange.bit());
        tensor_exchange_follows_declaration(
            world.expected_predicates & mask == mask,
            &join,
            adapter.terminally_fenced(),
        )
    };

    // Check 34, the ABI 26 group, asked here for the same reason and recorded last: the three
    // words on a share naming no workspace.
    let sharing_outcome = {
        let share = |positions: u64| crate::plugin::repr::PrefixShareRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::PrefixShareRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            scope: crate::plugin::repr::PrefixShareRepr::SCOPE_CONTEXT,
            handle: 1,
            positions,
            owner_tenant: world.security.tenant,
            owner_context: world.security.security_context,
        };
        let publish = adapter.publish_prefix(&share(16));
        let attach = adapter.attach_prefix(&share(16));
        let drop = adapter.drop_prefix(&share(0));
        let holding = adapter.get_prefix_holding(&share(0));
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::CacheSharing.bit());
        cache_sharing_follows_declaration(
            world.expected_predicates & mask == mask,
            &publish,
            &attach,
            &drop,
            &holding,
            adapter.terminally_fenced(),
        )
    };

    // Check 35, the ABI 27 group, asked here for the same reason and recorded last: both words on
    // a seat context naming no workspace.
    let snapshots_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let budget = adapter.set_snapshot_budget(&seat, 1 << 20);
        let store = adapter.get_snapshot_store(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::CacheSharing.bit())
            | (1 << CapabilityPredicate::RecurrentSnapshots.bit());
        recurrent_snapshots_follows_declaration(
            world.expected_predicates & mask == mask,
            &budget,
            &store,
            adapter.terminally_fenced(),
        )
    };

    // Check 36, the ABI 28 group, asked here for the same reason and recorded last: both words on
    // a share naming no workspace, each with a window its own admission accepts.
    let transfer_outcome = {
        let transfer = |image_bytes: u64| crate::plugin::repr::PrefixTransferRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::PrefixTransferRepr>(),
            share: crate::plugin::repr::PrefixShareRepr {
                struct_size: std::mem::size_of::<crate::plugin::repr::PrefixShareRepr>(),
                security: world.security,
                device_incarnation: device.generation().max(1),
                model: ModelHandle::NULL,
                workspace: WorkspaceHandle::NULL,
                slot: 0,
                scope: crate::plugin::repr::PrefixShareRepr::SCOPE_CONTEXT,
                handle: 1,
                positions: 16,
                owner_tenant: world.security.tenant,
                owner_context: world.security.security_context,
            },
            offset: 0,
            image_bytes,
        };
        let export = adapter.export_prefix(&transfer(0), &mut []);
        let import = adapter.import_prefix(&transfer(16), &[0_u8; 16]);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::CacheSharing.bit())
            | (1 << CapabilityPredicate::PrefixTransfer.bit());
        prefix_transfer_follows_declaration(
            world.expected_predicates & mask == mask,
            &export,
            &import,
            adapter.terminally_fenced(),
        )
    };

    // Check 37, the ABI 30 group, asked here for the same reason and recorded last: one chunk on a
    // seat context naming no workspace, with no destination (it does not decide).
    let prefill_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let tokens = [1_u32, 2, 3];
        // a chunk of a prompt that runs on past it (ABI 48)
        let chunk = crate::plugin::repr::PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: 0,
            tokens: &tokens,
            prompt_end: 8,
        };
        let prefill = adapter.prefill_rows(
            crate::plugin::repr::ExecutableHandle::NULL,
            &seat,
            &[chunk],
            &mut [],
        );
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::BatchedPrefill.bit());
        batched_prefill_follows_declaration(
            world.expected_predicates & mask == mask,
            &prefill,
            adapter.terminally_fenced(),
        )
    };

    // Check 38, the ABI 31 group, asked here for the same reason and recorded last: all three words
    // on a seat context naming no workspace, a one-frame window to encode.
    let speech_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let values = [0.0_f32; 80];
        let window = crate::plugin::repr::FeatureWindowInput::mel(80, 1, &values);
        let encode =
            adapter.encode_features(crate::plugin::repr::ExecutableHandle::NULL, &seat, &window);
        let region = adapter.get_cross_region(&seat);
        let release = adapter.drop_cross(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeechWindow.bit());
        speech_window_follows_declaration(
            world.expected_predicates & mask == mask,
            &encode,
            &region,
            &release,
            adapter.terminally_fenced(),
        )
    };

    // Check 39, the ABI 32 group, asked here for the same reason and recorded last: both words on a
    // seat context naming no workspace, one flagged step and one chunk that does not decide.
    let greedy_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let step = crate::plugin::repr::BatchedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
        };
        let mut record = [crate::plugin::repr::GreedyPickRepr::default()];
        let mut presence = [0_u8];
        let stepped = adapter.step_greedy(
            crate::plugin::repr::ExecutableHandle::NULL,
            &seat,
            &[step],
            &[1],
            &mut [],
            &mut record,
            &mut presence,
        );
        let tokens = [1_u32, 2, 3];
        // a chunk of a prompt that runs on past it (ABI 48)
        let chunk = crate::plugin::repr::PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: 0,
            tokens: &tokens,
            prompt_end: 8,
        };
        let prefilled = adapter.prefill_greedy(
            crate::plugin::repr::ExecutableHandle::NULL,
            &seat,
            &[chunk],
            &[0],
            &mut [],
            &mut [],
        );
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit());
        greedy_rows_follows_declaration(
            world.expected_predicates & mask == mask,
            &stepped,
            &prefilled,
            adapter.terminally_fenced(),
        )
    };

    // Check 40, the ABI 33 word, asked here for the same reason and recorded after check 39: the
    // word on a seat context naming no workspace, and the hostile calls of the same shape.
    let greedy_verify_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let tokens = [1_u32, 2];
        let long = [1_u32; 33];
        let runs = [crate::plugin::repr::VerifyRunInput {
            slot: 0,
            first_position: 0,
            tokens: &tokens,
        }];
        let long_runs = [crate::plugin::repr::VerifyRunInput {
            slot: 0,
            first_position: 0,
            tokens: &long,
        }];
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let mut records = [crate::plugin::repr::GreedyPickRepr::default(); 2];
        let asked = adapter.verify_greedy(executable, &seat, &runs, &[1], &mut [], &mut records);
        // The hostile calls: a flag on a run of 33 tokens with a short pick buffer, and a flag
        // past one with row destinations beside it.
        let mut long_records = [crate::plugin::repr::GreedyPickRepr::default(); 1];
        let mut row = [0_f32; 4];
        let hostile = [
            adapter.verify_greedy(
                executable,
                &seat,
                &long_runs,
                &[1],
                &mut [],
                &mut long_records,
            ),
            adapter.verify_greedy(
                executable,
                &seat,
                &runs,
                &[2],
                &mut [row.as_mut_slice()],
                &mut records,
            ),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::GreedyVerify.bit());
        greedy_verify_follows_declaration(
            world.expected_predicates & mask == mask,
            &asked,
            &hostile,
            verify_greedy_host_rules_hold(),
            adapter.terminally_fenced(),
        )
    };

    // Check 41, the ABI 35 group, asked here for the same reason and recorded after check 40: both
    // words on a model handle nobody holds, one id to synthesise.
    let speech_synthesis_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation().max(1),
            source_operation: *source.context(),
        };
        let voice = adapter.get_voice(ModelHandle::NULL, &context);
        let ids = [1_u32];
        let request = crate::plugin::repr::SynthesisInput {
            ids: &ids,
            noise_scale: 0.0,
            length_scale: 1.0,
            noise_w: 0.0,
            seed: 0,
        };
        let mut samples = [0_f32; 4];
        let synthesis = adapter.synthesize(ModelHandle::NULL, &context, &request, &mut samples);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::SpeechSynthesis.bit());
        speech_synthesis_follows_declaration(
            world.expected_predicates & mask == mask,
            &voice,
            &synthesis,
            adapter.terminally_fenced(),
        )
    };

    // Check 47, the ABI 43 group, asked here for the same reason and recorded after check 46: the
    // one word on a model handle nobody holds, with one row, with none and with one too many.
    let speech_batch_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation().max(1),
            source_operation: *source.context(),
        };
        let ids = [1_u32];
        let request = crate::plugin::repr::SynthesisInput {
            ids: &ids,
            noise_scale: 0.0,
            length_scale: 1.0,
            noise_w: 0.0,
            seed: 0,
        };
        let too_many = vec![request; crate::plugin::repr::SYNTHESIS_ROWS_MAX + 1];
        let mut store = vec![[0_f32; 4]; too_many.len()];
        let mut destinations: Vec<&mut [f32]> =
            store.iter_mut().map(|row| row.as_mut_slice()).collect();
        let mut single_store = [[0_f32; 4]];
        let mut single: Vec<&mut [f32]> = single_store
            .iter_mut()
            .map(|row| row.as_mut_slice())
            .collect();
        let answers = [
            adapter.synthesize_rows(ModelHandle::NULL, &context, &[request], &mut single),
            adapter.synthesize_rows(ModelHandle::NULL, &context, &[], &mut []),
            adapter.synthesize_rows(ModelHandle::NULL, &context, &too_many, &mut destinations),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::SpeechSynthesis.bit())
            | (1 << CapabilityPredicate::SpeechBatch.bit());
        speech_batch_follows_declaration(
            world.expected_predicates & mask == mask,
            &answers,
            adapter.terminally_fenced(),
        )
    };

    // Check 42, the ABI 36 group, asked here for the same reason and recorded after check 41: the
    // four words on a seat and an executable nobody holds, one step and one window to enqueue.
    let async_step_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let step = crate::plugin::repr::BatchedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
        };
        let values = [0.0_f32; 80];
        let window = crate::plugin::repr::FeatureWindowInput::mel(80, 1, &values);
        let enqueue_step = adapter.enqueue_step_rows(executable, &seat, &[step], 1);
        let enqueue_encode = adapter.enqueue_encode_features(executable, &seat, &window, 2);
        let poll = adapter.poll_step(executable, 3);
        let mut row = [0.0_f32; 4];
        let mut rows: [&mut [f32]; 1] = [&mut row];
        let mut presence = [0_u8; 1];
        let collect = adapter.collect_step(executable, 4, &mut rows, &mut presence);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::AsyncStep.bit());
        async_step_follows_declaration(
            world.expected_predicates & mask == mask,
            &enqueue_step,
            &enqueue_encode,
            &poll,
            &collect,
            adapter.terminally_fenced(),
        )
    };

    // Check 48, the ABI 44 group, asked here for the same reason and recorded after check 47: the
    // enqueue on a seat and an executable nobody holds, and the collect of a ticket nobody enqueued.
    let chained_greedy_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let step = crate::plugin::repr::ChainedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ChainedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
            token_source: crate::plugin::repr::CHAINED_TOKEN_GIVEN,
            reserved: 0,
        };
        let enqueue = adapter.enqueue_step_greedy(executable, &seat, &[step], 1);
        let mut picks = [crate::plugin::repr::GreedyPickRepr::default(); 1];
        let collect = adapter.collect_step_greedy(executable, 2, &mut picks);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::AsyncStep.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::ChainedGreedy.bit());
        chained_greedy_follows_declaration(
            world.expected_predicates & mask == mask,
            &enqueue,
            &collect,
            adapter.terminally_fenced(),
        )
    };

    // Check 49, the ABI 45 group, asked here for the same reason and recorded after check 48: both
    // words on a seat context naming no workspace, and the hostile calls of the same shape.
    let sampled_rows_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let draw = crate::plugin::repr::SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 1,
            position: 0,
        };
        let step = crate::plugin::repr::BatchedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::BatchedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
        };
        let mut presence = [0_u8; 1];
        let mut sampled = [crate::plugin::repr::SampledPickRepr::default(); 2];
        let stepped = adapter.step_sampled(
            executable,
            &seat,
            &[step],
            &[2],
            &[draw],
            &mut [],
            &mut [],
            &mut sampled[..1],
            &mut presence,
        );
        let tokens = [1_u32, 2];
        let runs = [crate::plugin::repr::VerifyRunInput {
            slot: 0,
            first_position: 0,
            tokens: &tokens,
        }];
        let verified = adapter.verify_sampled(
            executable,
            &seat,
            &runs,
            &[2],
            &[draw],
            &mut [],
            &mut [],
            &mut sampled,
        );
        // The hostile calls: a kind past two, and nonzero parameters beside a greedy pick.
        let mut greedy = [crate::plugin::repr::GreedyPickRepr::default(); 2];
        let hostile = [
            adapter.verify_sampled(
                executable,
                &seat,
                &runs,
                &[3],
                &[draw],
                &mut [],
                &mut [],
                &mut sampled,
            ),
            adapter.verify_sampled(
                executable,
                &seat,
                &runs,
                &[1],
                &[draw],
                &mut [],
                &mut greedy,
                &mut [],
            ),
            adapter.step_sampled(
                executable,
                &seat,
                &[step],
                &[1],
                &[draw],
                &mut [],
                &mut greedy[..1],
                &mut [],
                &mut presence,
            ),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::GreedyVerify.bit())
            | (1 << CapabilityPredicate::SampledRows.bit());
        sampled_rows_follows_declaration(
            world.expected_predicates & mask == mask,
            &stepped,
            &verified,
            &hostile,
            sampled_rows_host_rules_hold(),
            adapter.terminally_fenced(),
        )
    };

    // Check 50, ABI 46's words, asked here for the same reason and recorded after check 49.
    let speculative_sampling_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let draw = crate::plugin::repr::SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 1,
            position: 0,
        };
        let tokens = [1_u32, 2];
        let runs = [crate::plugin::repr::VerifyRunInput {
            slot: 0,
            first_position: 0,
            tokens: &tokens,
        }];
        let proposal = crate::plugin::repr::DraftProposalRepr::point(2);
        let mut speculative = [crate::plugin::repr::SpeculativePickRepr::default(); 2];
        let verified = adapter.verify_speculative(
            executable,
            &seat,
            &runs,
            &[3],
            &[draw],
            &[proposal],
            &mut [],
            &mut [],
            &mut [],
            &mut speculative,
        );
        let mut drafted = [crate::plugin::repr::DraftProposalRepr::default(); 2];
        let draft = adapter.draft_sampled(executable, &seat, 1, &draw, &mut drafted);
        // The hostile calls: a kind past three, a record naming another token than the run's,
        // and a draft under parameters that are not a draw's.
        let hostile = [
            adapter.verify_speculative(
                executable,
                &seat,
                &runs,
                &[4],
                &[draw],
                &[proposal],
                &mut [],
                &mut [],
                &mut [],
                &mut speculative,
            ),
            adapter.verify_speculative(
                executable,
                &seat,
                &runs,
                &[3],
                &[draw],
                &[crate::plugin::repr::DraftProposalRepr::point(1)],
                &mut [],
                &mut [],
                &mut [],
                &mut speculative,
            ),
            adapter.draft_sampled(
                executable,
                &seat,
                1,
                &crate::plugin::repr::SamplingParamsRepr::default(),
                &mut drafted,
            ),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit())
            | (1 << CapabilityPredicate::SpeculativeDraft.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::GreedyVerify.bit())
            | (1 << CapabilityPredicate::SampledRows.bit())
            | (1 << CapabilityPredicate::SpeculativeSampling.bit());
        speculative_sampling_follows_declaration(
            world.expected_predicates & mask == mask,
            &verified,
            &draft,
            &hostile,
            speculative_sampling_host_rules_hold(),
            adapter.terminally_fenced(),
        )
    };

    // Check 43, the ABI 38 group, asked here for the same reason and recorded after check 42:
    // `attach_tower` on text contexts nobody holds — naming no model, naming one model twice, a slot
    // other than zero, a struct of another size.
    let tower_attachment_outcome = {
        let text = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let named = SeatContextRepr {
            model: ModelHandle::new(0x7e57, 1),
            workspace: WorkspaceHandle::new(0x7e58, 1),
            ..text
        };
        let answers = [
            adapter.attach_tower(&text, &text),
            adapter.attach_tower(&named, &named),
            adapter.attach_tower(&SeatContextRepr { slot: 1, ..named }, &text),
            adapter.attach_tower(
                &SeatContextRepr {
                    struct_size: std::mem::size_of::<SeatContextRepr>() + 8,
                    ..named
                },
                &text,
            ),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeechWindow.bit())
            | (1 << CapabilityPredicate::TowerAttachment.bit());
        tower_attachment_follows_declaration(
            world.expected_predicates & mask == mask,
            &answers,
            adapter.terminally_fenced(),
        )
    };

    // Check 44, the ABI 39 group, asked here for the same reason and recorded after check 43:
    // `share_graph_weights` on a load nobody began and a model nobody sealed.
    let shared_graph_weights_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        // Handles of the live generation that no begin or seal minted: the worker client fences a
        // null or stale handle before anything else, and this check is about ownership.
        let stray_load = crate::plugin::repr::ModelLoadHandle::new(u64::MAX, device.generation());
        let stray_model = ModelHandle::new(u64::MAX - 1, device.generation());
        let answer = adapter.share_graph_weights(stray_load, stray_model, &context);
        let mask = (1 << CapabilityPredicate::TensorGraph.bit())
            | (1 << CapabilityPredicate::SharedGraphWeights.bit());
        shared_graph_weights_follows_declaration(
            world.expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };

    // Check 45, the ABI 41 group, asked here for the same reason and recorded after check 44: the
    // three seat-lifecycle words on workspaces nobody holds — one the host never minted, a slot
    // other than zero where none is named yet, a struct of another size.
    let seat_lifecycle_outcome = {
        let stray = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::new(0x7e59, 1),
            workspace: WorkspaceHandle::new(0x7e5a, 1),
            slot: 0,
            waiting: 0,
        };
        let slotted = SeatContextRepr { slot: 1, ..stray };
        let resized = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>() + 8,
            ..stray
        };
        let answers = [
            adapter.acquire_seat(&stray).map(|_| ()),
            adapter.acquire_seat(&slotted).map(|_| ()),
            adapter.acquire_seat(&resized).map(|_| ()),
            adapter.retire_seat(&stray),
            adapter.retire_seat(&resized),
            adapter.get_seat_supply(&stray).map(|_| ()),
            adapter.get_seat_supply(&slotted).map(|_| ()),
            adapter.get_seat_supply(&resized).map(|_| ()),
        ];
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SeatLifecycle.bit());
        seat_lifecycle_follows_declaration(
            world.expected_predicates & mask == mask,
            &answers,
            adapter.terminally_fenced(),
        )
    };

    // Check 46, the ABI 42 word, asked of the opened device and recorded after check 45.
    let refusal_reason_outcome = refusal_reason_follows_declaration(
        world.expected_predicates & (1 << CapabilityPredicate::RefusalReason.bit()) != 0,
        &adapter.refusal_reason(device),
        adapter.terminally_fenced(),
    );

    // Check 24, the ADR-0039 group, asked the way a backend's own matrix asks it
    // ([`placement_capabilities_check`]).
    record(
        ConformanceCheck::PlacementCapabilitiesFollowDeclaration,
        placement_capabilities_check(adapter, device, world.expected_predicates)?,
    );
    // Check 25, the ADR-0040 group, asked the same way ([`weight_streaming_check`]).
    record(
        ConformanceCheck::WeightStreamingFollowsDeclaration,
        weight_streaming_check_held(
            adapter,
            device,
            world.expected_predicates,
            world.security,
            port,
            source,
        )?,
    );
    record(
        ConformanceCheck::ModelEncodeFollowsDeclaration,
        encode_outcome,
    );
    // Check 27, the ADR-0045 group, which loads a graph and runs it ([`tensor_graph_check`]). It
    // is the one row that can carry a not-applicable part, so it is pushed with it.
    let (outcome, not_applicable) = tensor_graph_check(
        adapter,
        device,
        world.expected_predicates,
        world.security,
        source,
    );
    results.push(CheckResult {
        check: ConformanceCheck::TensorGraphFollowsDeclaration,
        outcome,
        not_applicable,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SpeculativeVerifyFollowsDeclaration,
        outcome: speculative_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::DeviceSpanFollowsDeclaration,
        outcome: span_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::ComputePrecisionFollowsDeclaration,
        outcome: precision_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::TensorSpanFollowsDeclaration,
        outcome: tensor_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::TensorCompositionFollowsDeclaration,
        outcome: composition_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::TensorExchangeFollowsDeclaration,
        outcome: exchange_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::CacheSharingFollowsDeclaration,
        outcome: sharing_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::RecurrentSnapshotsFollowsDeclaration,
        outcome: snapshots_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::PrefixTransferFollowsDeclaration,
        outcome: transfer_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::BatchedPrefillFollowsDeclaration,
        outcome: prefill_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SpeechWindowFollowsDeclaration,
        outcome: speech_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::GreedyRowsFollowsDeclaration,
        outcome: greedy_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::GreedyVerifyFollowsDeclaration,
        outcome: greedy_verify_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SpeechSynthesisFollowsDeclaration,
        outcome: speech_synthesis_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::AsyncStepFollowsDeclaration,
        outcome: async_step_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::TowerAttachmentFollowsDeclaration,
        outcome: tower_attachment_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SharedGraphWeightsFollowsDeclaration,
        outcome: shared_graph_weights_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SeatLifecycleFollowsDeclaration,
        outcome: seat_lifecycle_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::RefusalReasonFollowsDeclaration,
        outcome: refusal_reason_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SpeechBatchFollowsDeclaration,
        outcome: speech_batch_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::ChainedGreedyFollowsDeclaration,
        outcome: chained_greedy_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SampledRowsFollowsDeclaration,
        outcome: sampled_rows_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::SpeculativeSamplingFollowsDeclaration,
        outcome: speculative_sampling_outcome,
        not_applicable: None,
    });
    // Check 51, the ABI 47 words, asked last so a plan that fences changes no earlier answer.
    results.push(CheckResult {
        check: ConformanceCheck::UnitTiersFollowsDeclaration,
        outcome: unit_tiers_check_held(
            adapter,
            device,
            world.expected_predicates,
            world.security,
            *source.context(),
        ),
        not_applicable: None,
    });
    // Check 52, the ABI 49 group, asked last for the same reason: the three words on a seat
    // naming no workspace, each with a window its own admission accepts.
    let seat_image_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let image = |image_bytes: u64| crate::plugin::repr::SeatImageRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::SeatImageRepr>(),
            seat,
            start: 0,
            len: 16,
            offset: 0,
            image_bytes,
            flags: 0,
            reserved: 0,
        };
        let export = adapter.export_seat(&image(0), &mut []);
        let import = adapter.import_seat(&image(16), &[0_u8; 16]);
        let limits = adapter.get_seat_image_limits(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SeatLifecycle.bit())
            | (1 << CapabilityPredicate::PrefixTransfer.bit())
            | (1 << CapabilityPredicate::SeatImage.bit());
        seat_image_follows_declaration(
            world.expected_predicates & mask == mask,
            &export,
            &import,
            &limits,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::SeatImageFollowsDeclaration,
        outcome: seat_image_outcome,
        not_applicable: None,
    });
    let prefix_transfer_async_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let poll = adapter.poll_transfer(&seat, 1);
        let collect = adapter.collect_transfer(&seat, 1);
        let limits = adapter.get_transfer_async_limits(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::PrefixTransfer.bit())
            | (1 << CapabilityPredicate::PrefixTransferAsync.bit());
        // a worker-hosted plugin declares the group absent whatever its own declaration says
        prefix_transfer_async_follows_declaration(
            world.expected_predicates & mask == mask && mode == HostingMode::InProcess,
            &poll,
            &collect,
            &limits,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::PrefixTransferAsyncFollowsDeclaration,
        outcome: prefix_transfer_async_outcome,
        not_applicable: None,
    });
    let spill_and_stage_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let spill = adapter.spill_seat(&seat, 1);
        let stage = adapter
            .plan_stage_working_set(device, &conformance_shape(), None, None, 1, 16, &[], &[])
            .map(|answers| answers.len() as u64);
        let spill_mask = (1 << CapabilityPredicate::SeatLifecycle.bit())
            | (1 << CapabilityPredicate::OneBudgetPool.bit())
            | (1 << CapabilityPredicate::SeatSpill.bit());
        let stage_mask = (1 << CapabilityPredicate::DeviceSpan.bit())
            | (1 << CapabilityPredicate::ComputePrecision.bit())
            | (1 << CapabilityPredicate::StageWorkingSet.bit());
        seat_spill_and_stage_working_set_follow_declaration(
            (
                world.expected_predicates & spill_mask == spill_mask,
                world.expected_predicates & stage_mask == stage_mask,
            ),
            (&spill, &stage),
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::SeatSpillAndStageWorkingSetFollowDeclaration,
        outcome: spill_and_stage_outcome,
        not_applicable: None,
    });
    // Check 55 (ABI 59): `spill_prefix` on a share naming no workspace, one block and zero.
    let prefix_spill_outcome = {
        let share = crate::plugin::repr::PrefixShareRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::PrefixShareRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            scope: crate::plugin::repr::PrefixShareRepr::SCOPE_CONTEXT,
            handle: 1,
            positions: 0,
            owner_tenant: world.security.tenant,
            owner_context: world.security.security_context,
        };
        let spill = adapter.spill_prefix(&share, 1);
        let zero = adapter.spill_prefix(&share, 0);
        let mask = (1 << CapabilityPredicate::CacheSharing.bit())
            | (1 << CapabilityPredicate::OneBudgetPool.bit())
            | (1 << CapabilityPredicate::PrefixSpill.bit());
        prefix_spill_follows_declaration(
            world.expected_predicates & mask == mask,
            (&spill, &zero),
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::PrefixSpillFollowsDeclaration,
        outcome: prefix_spill_outcome,
        not_applicable: None,
    });
    // Check 56 (ABI 66): `set_disk_directory` on a load nobody began.
    let disk_directory_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let stray = crate::plugin::repr::DiskDirectoryRepr::of("/var/tmp").and_then(|directory| {
            adapter.set_disk_directory(
                crate::plugin::repr::ModelLoadHandle::NULL,
                &context,
                &directory,
            )
        });
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::DiskDirectory.bit());
        disk_directory_follows_declaration(
            world.expected_predicates & mask == mask,
            &stray,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::DiskDirectoryFollowsDeclaration,
        outcome: disk_directory_outcome,
        not_applicable: None,
    });
    // **Checks 57 and 58 (ABI 67)**: graph calls in flight, absent over the bridge whatever the plugin declares.
    {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation(),
            source_operation: *source.context(),
        };
        let stray = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let mut nothing: [crate::plugin::graph::GraphRequest<'_, '_>; 0] = [];
        let words = [
            adapter.enqueue_graph(&stray, &mut nothing, 1),
            adapter.poll_graph(&stray, 1).map(|_| ()),
            adapter.collect_graph(&stray, 1, &mut nothing).map(|_| ()),
        ];
        results.push(CheckResult {
            check: ConformanceCheck::TensorGraphAsyncFollowsDeclaration,
            outcome: tensor_graph_async_follows_declaration(&words, adapter.terminally_fenced()),
            not_applicable: None,
        });
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::TensorGraph.bit())
            | (1 << CapabilityPredicate::TensorGraphAsync.bit());
        // check 27's split: the fixture graph where the plugin loads it, else the `onnx-graph` conformance head
        let declared = world.expected_predicates & mask == mask && mode == HostingMode::InProcess;
        let outcome = if !declared
            || adapter
                .get_model_load_capability(device, conformance_graph_profile(), source.context())
                .is_ok()
        {
            tensor_graph_async_check(&mut *adapter, device, &context, declared)
        } else if adapter
            .get_model_load_capability(device, onnx_graph_profile(), source.context())
            .is_ok()
        {
            onnx_graph_async_check(&mut *adapter, device, &context)
        } else {
            tensor_graph_async_check(&mut *adapter, device, &context, false)
        };
        results.push(CheckResult {
            check: ConformanceCheck::TensorGraphAsyncAnswersTheRun,
            outcome,
            not_applicable: None,
        });
    }
    // **Check 59 (ABI 70)**: the chained pick words on a seat context and an executable nobody holds, and the collect
    // of a ticket nobody enqueued; absent over the bridge whatever the plugin declares.
    let chained_sampled_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let executable = crate::plugin::repr::ExecutableHandle::NULL;
        let step = crate::plugin::repr::ChainedStepRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ChainedStepRepr>(),
            slot: 0,
            token: 1,
            position: 0,
            token_source: crate::plugin::repr::CHAINED_TOKEN_GIVEN,
            reserved: 0,
        };
        let draw = crate::plugin::repr::SamplingParamsRepr {
            temperature: 1.0,
            top_p: 0.95,
            top_k: 0,
            soft_cap: 0.0,
            seed: 1,
            position: 0,
        };
        let enqueue = adapter.enqueue_step_picks(executable, &seat, &[step], &[2], &[draw], 1);
        let mut sampled = [crate::plugin::repr::SampledPickRepr::default(); 1];
        let collect = adapter.collect_step_picks(executable, 2, &mut [], &mut sampled);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::AsyncStep.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::ChainedGreedy.bit())
            | (1 << CapabilityPredicate::ChainedSampled.bit());
        chained_sampled_follows_declaration(
            expected_predicates & mask == mask,
            &enqueue,
            &collect,
            chained_sampled_host_rules_hold(),
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::ChainedSampledFollowsDeclaration,
        outcome: chained_sampled_outcome,
        not_applicable: None,
    });
    // **Checks 60 and 61 (ABI 72)**: a well-formed run on a seat context naming no workspace, absent over the bridge
    // whatever the plugin declares; then the host's own rules for a run and its answer.
    let chunk_run_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let tokens = [1_u32, 2, 3, 4];
        let chunk = |first: u64| crate::plugin::repr::PrefillChunkInput {
            slot: 0,
            decides: false,
            decode_row: false,
            first_position: first,
            tokens: &tokens[..2],
            prompt_end: 8,
        };
        let mut completed = 0_u64;
        let answer = adapter.prefill_chunk_run(
            crate::plugin::repr::ExecutableHandle::NULL,
            &seat,
            &[chunk(0), chunk(2)],
            &mut [],
            &mut completed,
        );
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::BatchedPrefill.bit())
            | (1 << CapabilityPredicate::PromptChunkRun.bit());
        match serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        ) {
            CheckOutcome::Held if completed != 0 => CheckOutcome::Unrefused,
            outcome => outcome,
        }
    };
    results.push(CheckResult {
        check: ConformanceCheck::PromptChunkRunFollowsDeclaration,
        outcome: chunk_run_outcome,
        not_applicable: None,
    });
    results.push(CheckResult {
        check: ConformanceCheck::PromptChunkRunAnswersTheChunks,
        outcome: if prompt_chunk_run_host_rules_hold() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 62 (ABI 75)**: the host's rules for a shape's layer kinds, then a sizing word asked for a hostile block.
    let layer_kinds_outcome = {
        let mut hostile = conformance_layered_shape();
        hostile.kv_layout.windowed.kv_elements = 16;
        let answer = adapter.kv_block_bytes(
            device,
            &hostile,
            crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
            crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16,
        );
        shape_layer_kinds_follow_their_rule(
            shape_layer_kinds_host_rules_hold(),
            answer.is_ok(),
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::ShapeLayerKindsAreAdmitted,
        outcome: layer_kinds_outcome,
        not_applicable: None,
    });
    // **Check 63 (ABI 76)**: a well-formed lend on a seat context naming no workspace, absent over the bridge whatever
    // the plugin declares.
    let lending_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let answer = adapter.lend_region(&seat, 4096);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::PrefixTransfer.bit())
            | (1 << CapabilityPredicate::PrefixTransferAsync.bit())
            | (1 << CapabilityPredicate::RegionLending.bit());
        serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::RegionLendingFollowsDeclaration,
        outcome: lending_outcome,
        not_applicable: None,
    });
    // **Check 64 (ABI 78)**: a well-formed stage on a seat context naming no workspace, in process and over the bridge.
    let side_rows_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let rows = crate::plugin::repr::StepSideRows::new(
            vec![crate::plugin::repr::SideRowKey {
                slot: 0,
                token: 1,
                position: 0,
            }],
            2,
            4,
            vec![0; 8],
        );
        let answer = match rows {
            Ok(rows) => adapter.stage_side_rows(&seat, &rows).map(|()| 0),
            Err(refusal) => Err(refusal),
        };
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::ModelStepRows.bit())
            | (1 << CapabilityPredicate::StepSideRows.bit());
        serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::StepSideRowsFollowDeclaration,
        outcome: side_rows_outcome,
        not_applicable: None,
    });
    // **Check 65 (ABI 79)**: a well-formed stage behind a ticket nobody enqueued, on a seat context naming no workspace;
    // absent over the bridge whatever the plugin declares.
    let behind_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let rows = crate::plugin::repr::StepSideRows::new(
            vec![crate::plugin::repr::SideRowKey {
                slot: 0,
                token: 1,
                position: 1,
            }],
            2,
            4,
            vec![0; 8],
        );
        let answer = match rows {
            Ok(rows) => adapter.stage_side_rows_behind(&seat, 7, &rows).map(|()| 0),
            Err(refusal) => Err(refusal),
        };
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::ModelStepRows.bit())
            | (1 << CapabilityPredicate::StepSideRows.bit())
            | (1 << CapabilityPredicate::AsyncStep.bit())
            | (1 << CapabilityPredicate::GreedyRows.bit())
            | (1 << CapabilityPredicate::ChainedGreedy.bit())
            | (1 << CapabilityPredicate::SideRowsBehind.bit());
        serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::SideRowsBehindFollowDeclaration,
        outcome: behind_outcome,
        not_applicable: None,
    });
    // **Check 66 (ABI 84)**: the host's reading of an answer, then the word on a seat context naming no workspace.
    let verify_rows_outcome = {
        use crate::plugin::repr::{
            SPECULATIVE_VERIFY_DEFAULT_ROWS, SPECULATIVE_VERIFY_MOST_ROWS, verify_call_rows_of,
        };
        let read = verify_call_rows_of(0) == Some(SPECULATIVE_VERIFY_DEFAULT_ROWS)
            && verify_call_rows_of(SPECULATIVE_VERIFY_DEFAULT_ROWS)
                == Some(SPECULATIVE_VERIFY_DEFAULT_ROWS)
            && verify_call_rows_of(SPECULATIVE_VERIFY_MOST_ROWS)
                == Some(SPECULATIVE_VERIFY_MOST_ROWS)
            && verify_call_rows_of(1).is_none()
            && verify_call_rows_of(SPECULATIVE_VERIFY_DEFAULT_ROWS - 1).is_none()
            && verify_call_rows_of(SPECULATIVE_VERIFY_MOST_ROWS + 1).is_none()
            && verify_call_rows_of(u64::MAX).is_none();
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let answer = adapter.verify_call_rows(&seat);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit());
        let follows = serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        );
        // a reading that took an answer outside zero and 64 to 128 as a bound is the boundary letting one through
        if read {
            follows
        } else {
            CheckOutcome::Unrefused
        }
    };
    results.push(CheckResult {
        check: ConformanceCheck::VerifyCallRowsFollowDeclaration,
        outcome: verify_rows_outcome,
        not_applicable: None,
    });
    // **Check 67 (ABI 85)**: the host's rules for a shape's suppressed words, then a sizing word asked for a hostile
    // block.
    let suppressed_outcome = {
        let mut hostile = conformance_shape();
        hostile.suppressed = crate::plugin::repr::SuppressedTokensRepr {
            count: 1,
            reserved: 0,
            ids: [0; crate::plugin::repr::SuppressedTokensRepr::MOST],
        };
        hostile.suppressed.ids[0] = u32::try_from(hostile.vocabulary).unwrap_or(u32::MAX);
        let fp16 = crate::plugin::repr::KvBlockBytesRepr::ENCODING_FP16;
        let answer = adapter.kv_block_bytes(device, &hostile, fp16, fp16);
        // a well-formed list crosses (in process and over the bridge) and sizes the block the bare shape does: an
        // adapter or a bridge that drops, garbles or refuses a list a file names answers otherwise
        let mut listed = conformance_shape();
        let last = u32::try_from(listed.vocabulary - 1).unwrap_or(0);
        listed.suppressed = crate::plugin::repr::SuppressedTokensRepr::of(&[0, 1, last])
            .unwrap_or(listed.suppressed);
        let bare = adapter.kv_block_bytes(device, &conformance_shape(), fp16, fp16);
        let carried = adapter.kv_block_bytes(device, &listed, fp16, fp16);
        let list_crosses =
            listed.suppressed.count == 3 && carried.as_ref().ok() == bare.as_ref().ok();
        shape_layer_kinds_follow_their_rule(
            shape_suppressed_tokens_host_rules_hold() && list_crosses,
            answer.is_ok(),
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::ShapeSuppressedTokensAreAdmitted,
        outcome: suppressed_outcome,
        not_applicable: None,
    });
    // **Check 68 (ABI 86)**: the word on a seat context naming no workspace.
    let let_go_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let answer = adapter.let_go_drafting(&seat).map(|()| 0);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit());
        serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::LetGoDraftingIsAdmitted,
        outcome: let_go_outcome,
        not_applicable: None,
    });
    // **Check 69 (ABI 87)**: the host's admission of the four words, then each word on a model and a seat nobody holds.
    let speech_outcome = {
        let context = crate::plugin::repr::ModelLoadContextRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::ModelLoadContextRepr>() as u64,
            security: world.security,
            device_incarnation: device.generation().max(1),
            source_operation: *source.context(),
        };
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let info = conformance_speech_patches_info();
        let prompt = ConformanceSpeechPrompt::of(&info);
        let noise = vec![0.0_f32; info.patch_floats()];
        let mut latents = vec![0.0_f32; info.patch_floats()];
        let reference = vec![0.0_f32; info.reference_patch_samples as usize];
        let mut samples = vec![0.0_f32; info.patch_samples as usize];
        let rows = [crate::plugin::repr::SpeechStepInput {
            slot: 0,
            patch: 0,
            noise: &noise,
        }];
        let answers = [
            adapter
                .get_speech_patches(ModelHandle::NULL, &context)
                .map(|info| u64::from(info.patch_samples)),
            adapter.encode_reference(ModelHandle::NULL, &context, &reference, &mut latents),
            adapter
                .prefill_speech(
                    crate::plugin::repr::ExecutableHandle::NULL,
                    &seat,
                    &[prompt.row(0)],
                )
                .map(|answers| answers.len() as u64),
            adapter
                .step_speech_rows(
                    crate::plugin::repr::ExecutableHandle::NULL,
                    &seat,
                    &rows,
                    &mut [samples.as_mut_slice()],
                )
                .map(|answers| answers.len() as u64),
        ];
        let mask = CapabilityPredicate::ModelArtifactLoad.mask()
            | CapabilityPredicate::ModelExecutionState.mask()
            | CapabilityPredicate::SeatLifecycle.mask()
            | CapabilityPredicate::SpeechPatches.mask();
        let declared = expected_predicates & mask == mask;
        let fenced = adapter.terminally_fenced();
        let follows = answers
            .iter()
            .map(|answer| match answer {
                // every word here names what nobody holds: answering one is never admissible
                Ok(_) => CheckOutcome::Unrefused,
                Err(_) => serving_support_follows_declaration(declared, answer, fenced),
            })
            .find(|outcome| *outcome != CheckOutcome::Held)
            .unwrap_or(CheckOutcome::Held);
        if speech_patches_host_rules_hold() {
            follows
        } else {
            CheckOutcome::Unrefused
        }
    };
    results.push(CheckResult {
        check: ConformanceCheck::SpeechPatchesAdmitted,
        outcome: speech_outcome,
        not_applicable: None,
    });
    // **Check 70 (ABI 87)**: the judge's rule, asked of answers it builds.
    results.push(CheckResult {
        check: ConformanceCheck::SpeechRowAloneEqualsBatch,
        outcome: if speech_rows_judge_holds() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 71 (ABI 88)**: the packed prompt's judge compares stepped rows by check 70's rule, asked of answers it
    // builds.
    results.push(CheckResult {
        check: ConformanceCheck::SpeechPrefillPackedEqualsAlone,
        outcome: if speech_rows_judge_holds() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 72 (ABI 89)**: the host's admission of a row with no number, asked of answers it builds.
    results.push(CheckResult {
        check: ConformanceCheck::SpeechNoNumberAdmitted,
        outcome: if speech_no_number_rules_hold() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 73 (ABI 91)**: the host's admission of an image window's cut budget, asked of windows it builds.
    results.push(CheckResult {
        check: ConformanceCheck::TowerWindowCutAdmitted,
        outcome: if tower_window_cut_rules_hold() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 74 (ABI 92)**: the word on a seat context naming no workspace.
    let held_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let answer = adapter.hold_drafting(&seat, true);
        let mask = (1 << CapabilityPredicate::ModelArtifactLoad.bit())
            | (1 << CapabilityPredicate::ModelExecutionState.bit())
            | (1 << CapabilityPredicate::SpeculativeVerify.bit());
        serving_support_follows_declaration(
            expected_predicates & mask == mask,
            &answer,
            adapter.terminally_fenced(),
        )
    };
    results.push(CheckResult {
        check: ConformanceCheck::HoldDraftingIsAdmitted,
        outcome: held_outcome,
        not_applicable: None,
    });
    // **Check 75 (ABI 93)**: the host's admission of a run's cut budget, asked of runs it builds.
    results.push(CheckResult {
        check: ConformanceCheck::HeldChunkRunIsLeftAlone,
        outcome: if chunk_run_cut_rules_hold() {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        },
        not_applicable: None,
    });
    // **Check 76 (ABI 95)**: the admission of the count, and the word with and without one on a seat context naming no workspace.
    let waiting_outcome = {
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: world.security,
            device_incarnation: device.generation().max(1),
            model: ModelHandle::NULL,
            workspace: WorkspaceHandle::NULL,
            slot: 0,
            waiting: 0,
        };
        let behind = SeatContextRepr {
            waiting: 31,
            ..seat
        };
        let alike =
            adapter.reserve_seat(&seat, 64).err() == adapter.reserve_seat(&behind, 64).err();
        if alike && !adapter.terminally_fenced() && waiting_request_rules_hold(&seat) {
            CheckOutcome::Held
        } else {
            CheckOutcome::Unrefused
        }
    };
    results.push(CheckResult {
        check: ConformanceCheck::WaitingRequestsAreAdmitted,
        outcome: waiting_outcome,
        not_applicable: None,
    });
    // **A report the host refused fences the adapter, and the report is complete.** Check 24 is
    // the last, so a backend whose placement report is inadmissible — a zero granule, more free
    // than total — has had every check recorded; the teardown below would only fail on the fence
    // and throw the report away. A fenced adapter is terminal, and what it holds is its own to
    // reclaim.
    if adapter.terminally_fenced() {
        return Ok(ConformanceReport { mode, results });
    }

    adapter.close_store(store)?;
    adapter.release_state(state)?;
    adapter.unload_region(executable)?;
    adapter.destroy_queue(queue)?;
    Ok(ConformanceReport { mode, results })
}
