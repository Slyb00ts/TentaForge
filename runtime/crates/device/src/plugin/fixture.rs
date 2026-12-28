// =============================================================================
// File: fixture.rs
// Description: Real `#[repr(C)]` plugins — one that keeps the rules and one that can be told to
//              break any of them. Behind the `fixture` feature; the shipped library has none of it.
// Example: let tables = fixture::conforming_tables();
// =============================================================================

//! A conformance suite is only worth what the plugins it runs against are worth. These are real:
//! `extern "C"` functions, called through pointers, writing through out-parameters, with their
//! state in a process-global the way a C library's would be.
//!
//! [`Behaviour`] is what makes the refusal tests mean something. Each flag is one rule of chapter
//! 34 broken on purpose, and the test for that rule asserts the boundary catches it. A test suite
//! whose only plugin is a well-behaved one proves that nothing refuses a plugin that never
//! misbehaves.
//!
//! The panicking behaviours are what they sound like, so this module opts out of the crate's ban on
//! `panic!`. It is the one place in the tree where a panic is the *subject* rather than a defect:
//! `panic_does_not_cross_ffi` needs something to panic.
//!
//! The state is global because the ABI is a C ABI: an `extern "C" fn` captures nothing, and a
//! plugin's context lives behind its own handles. Tests that change [`Behaviour`] therefore take
//! [`behaviour_lock`] first, which is what keeps two of them from configuring one global at once.

#![allow(clippy::panic)]

use sha2::Digest;

#[cfg(test)]
#[path = "model_fixture_conformance.rs"]
mod model_fixture_conformance;

use crate::plugin::api::{
    AsyncStateResultRepr, BackendApi, BackendAttemptRecoveryApi, BackendCreateInfo, BindInfoRepr,
    BlockRangeRepr, CapabilityBlobRepr, DeviceEntryRepr, DeviceListRepr, ExecutableApi,
    ExecuteInfoRepr, ExecuteResultRepr, HealthRepr, MaintenanceCommitInfoRepr, MemoryApi,
    OptionalApiTable, PersistentStateApi, PluginTables, QueuesEventsApi, StateApi, StateTieringApi,
    TelemetryHealthApi, WrongAnswerDeclarationRepr,
};
use crate::plugin::conformance::{ConformanceWorld, precondition_digest};
use crate::plugin::ffi;
use crate::plugin::groups::GroupFunction;
use crate::plugin::repr::{
    ArtifactRepr, AttemptRecoveryOperationCapabilityRepr, BackendAttemptStatusRepr, BackendHandle,
    BackendSubmitIdentity, BatchedStepRepr, ContentHashRepr, DeviceHandle, DurabilityProofRepr,
    EncodeInputRepr, EventHandle, ExecutableHandle, ModelArtifactLoadCapabilityRepr, ModelHandle,
    ModelLoadContextRepr, ModelLoadHandle, ModelLoadWorkspacePairRepr, ModelShapeRepr,
    ModelSnapshotRepr, MutSliceRepr, OperationAttemptKeyRepr, PlacementLedgerRepr,
    PlacementReportRepr, PrefixContextRepr, ProfileRefRepr, QueueHandle,
    RecoveryDomainPositionRepr, SeatCapacityRepr, SeatContextRepr, SeatReservationRepr,
    SecurityEnvelope, SliceRepr, StateHandle, StateRepresentationRequirementRepr, StoreHandle,
    WorkspaceCapacityRepr, WorkspaceHandle, WorkspacePolicyRepr,
};
use crate::plugin::repr::{
    GraphLoadAnswerRepr, GraphLoadRepr, GraphOutputRepr, GraphPortRepr, GraphRequestRepr,
    GraphTensorRepr,
};
use crate::plugin::status::Status;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard, OnceLock};

/// **Which post-run rule a misbehaving `run_graph` breaks** (ADR-0045 "The host trusts only its
/// own copies"). Each breaks exactly one rule, so each witness kills the deletion of exactly that
/// check: everything else in the answer stays admissible.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum GraphMisanswer {
    /// Every rule kept.
    #[default]
    None,
    /// The identity output's `written` four bytes past its shape's product.
    OverReports,
    /// The identity output's rank answered as 3, its shape unchanged.
    WrongRank,
    /// The identity output's third dimension, past its rank of 2, answered as 1.
    TrailingDimension,
    /// The identity output's shared symbol `s` answered one row off what the inputs set, inside
    /// its bound, with `written` its own shape's product: only the symbol rule refuses it.
    WrongSymbol,
    /// The count of requests answered one short.
    ShortCount,
}

/// One rule, broken on purpose.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Behaviour {
    /// **A prompt chunk run stops at this chunk with this status** (ABI 72, group 48), the chunks before it written whole
    /// and their seat standing at their end: the host's partial-failure tests read it.
    pub chunk_run_fault: Option<(u64, Status)>,
    /// **A hostile run's answer** (ABI 72): the run is written as asked, then this count is written out and this status
    /// answered, whatever was written; what the host's count bounds are held against.
    pub chunk_run_lie: Option<(u64, Status)>,
    /// **The segments a prompt chunk run carrying a cut budget takes** (ABI 93): every segment but the last answers the
    /// ordinary `BUSY` recorded [`crate::plugin::repr::PROMPT_PASS_CUT`] with nothing written. Zero or one writes it whole.
    pub chunk_run_segments: u32,
    /// The blocks a promise leaves each request it is told waits (`SeatContextRepr::waiting`); zero for a device that keeps none.
    pub blocks_for_each_waiting: u64,
    /// Whether a promise granted beside a request that waits answers another prompt word: the fault check 76 is for.
    pub narrows_beside_waiting: bool,
    /// Whether a promise answered short beside a request that waits is recorded on its seat all the same.
    pub keeps_a_short_promise: bool,
    /// The sentence a short promise records, as a device whose ring does not fit names it.
    pub short_promise_record: Option<&'static str>,
    /// `create` unwinds.
    pub panic_on_create: bool,
    /// `submit` unwinds.
    pub panic_on_submit: bool,
    /// The registered callback unwinds.
    pub panic_in_callback: bool,
    /// `create` answers `Ok` and writes nothing.
    pub answer_without_writing: bool,
    /// `health` answers `Unsupported` although the group is always present.
    pub late_unsupported: bool,
    /// `execute` echoes the first submission it ever saw.
    pub cache_preconditions: bool,
    /// `execute` echoes a security envelope that is not the one it was given.
    pub alter_security: bool,
    /// `prefetch_blocks` answers with an event and no leases.
    pub unprotected_async_state: bool,
    /// `durability_proof` answers with a successful call and no proof.
    pub write_without_proof: bool,
    /// `get_recovery_position` answers with a time nothing attests.
    pub unattested_position: bool,
    /// `get_recoverable_incarnations` answers with the host's configuration.
    pub incarnations_from_config: bool,
    /// `get_operation_capability` claims the dedupe level for every kind.
    pub dedupe_for_every_kind: bool,
    /// `alloc` hands back recycled-looking memory instead of zeros, and `execute` reports the full
    /// declared output length without writing a byte of it.
    ///
    /// The two together are one attack, and it is the attack `PANEL-device-executor.md` P-S1 ran:
    /// the suite's "the output region was written" property used to be `produced == [0; 8]`,
    /// justified by a zero-on-alloc rule the ABI does not have, so this plugin was reported `held`
    /// in both hosting modes while computing and writing nothing.
    pub execute_writes_nothing: bool,
    /// `execute` writes its declared output window and then scribbles over the rest of the
    /// allocation, which is memory it was never given a buffer for.
    pub execute_writes_past_the_window: bool,
    /// `wrong_answer_probes` answers with a declaration and two admitted probe names.
    ///
    /// Not a misbehaviour: it is the *populated* declaration, and without a plugin that has one the
    /// only thing either hosting mode would ever carry is the empty answer — which is precisely the
    /// answer a broken implementation also produces.
    pub admit_wrong_answer_probes: bool,
    /// `wrong_answer_probes` states three admitted probes and names two.
    pub miscount_wrong_answer_probes: bool,
    /// `wrong_answer_probes` needs more name bytes than this ABI version lends.
    pub wrong_answer_names_too_long: bool,
    /// `get_placement_ledger` answers a ledger whose cache is one byte larger than the pool the
    /// same workspace's `get_seat_capacity` reports (ADR-0037). The ledger admits on its own; only
    /// a caller that holds the two figures against each other can see it.
    pub ledger_disagrees_with_pool: bool,
    /// `get_placement_ledger` answers a ledger with a nonzero reserved word, which
    /// `PlacementLedgerRepr::admit` refuses on its own — no second figure to compare it
    /// against. This is what exercises the `answer.admit()` check each hosting seam runs before
    /// handing the ledger to a caller.
    pub ledger_fails_self_admission: bool,
    /// `step_rows` writes one word fewer than the row it declares, leaving the last word of every
    /// row as the caller left it (ADR-0038). Nothing in the call refuses it: only a caller that
    /// knows what the row should hold can see it.
    pub step_rows_writes_a_short_row: bool,
    /// Every ticket the asynchronous-step group accepts fails with this status instead of
    /// answering (ABI 36): `poll_step` says `FAILED(code)` and `collect_step` answers the code,
    /// retiring the ticket with the seat as it stood.
    pub async_tickets_fail_with: Option<Status>,
    /// Every chained greedy step answers a pick that is not a token (a row of nothing but `NaN`,
    /// ABI 44): the refusal is at the second ticket's collect, never at its enqueue.
    pub chained_picks_are_not_tokens: bool,
    /// `enqueue_step_picks` with a sampled step is refused `BUSY` with the record of a model that draws no chained
    /// sampled pick (ABI 70, [`crate::plugin::repr::CHAINED_PICKS_ABSENT`]); each such answer is counted.
    pub chained_picks_absent: bool,
    /// How many rounds [`Self::chained_picks_absent`] refused.
    pub chained_picks_absent_answers: u32,
    /// `enqueue_step_greedy` is refused `BUSY` with no effect (a dry pool, the window, a drain a
    /// backend would need, ABI 44): the host runs the round unchained.
    pub chained_enqueue_is_busy: bool,
    /// **Every row the fixture steps for `(slot, from)` and later positions of that slot is nothing
    /// but `NaN`** (`None`: no such seat), through `step_rows`, `step_greedy` and the chained step
    /// alike, so a host test can put one seat's row out of number on the unchained and the chained
    /// road at the same step.
    pub nan_rows_of_seat: Option<(u32, u64)>,
    /// **The rows [`Self::nan_rows_of_seat`] writes keep word zero at negative infinity**: a suppressed word masked in
    /// a row of `NaN` (ABI 85), whose pick names word zero beside no candidate.
    pub nan_rows_keep_a_masked_word: bool,
    /// **The seats cannot rewind**, as a recurrent model's (ABI 44 host tests): a seat that has
    /// stepped takes its next step only exactly where it stands (a step at another position is
    /// refused `INVALID`, a state folding a position twice or skipping one), `truncate_seat` to a
    /// count between zero and the seat's positions is refused `INVALID`, and a park of any count
    /// but the seat's own is a miss.
    pub seats_never_rewind: bool,
    /// `encode` answers, then leaves the seat it was lent holding one block, as a backend that kept
    /// the forward pass's keys and values would (ADR-0043). Nothing in the answer shows it; the
    /// host's read of the seat afterwards does.
    pub encode_leaves_positions: bool,
    /// `verify_rows` answers row `i` for position `first_position + i + 1` rather than
    /// `first_position + i` (ABI 20): every row admits on its own, and only a caller that holds
    /// the rows against single steps sees it. Conformance's verify check does.
    pub verify_rows_shifts_a_row: bool,
    /// `commit_verified` reports the positions it was asked to keep but leaves the seat holding
    /// every verified position (ABI 20). Only a caller that steps the seat afterwards sees it.
    pub commit_keeps_every_position: bool,
    /// `span_model` takes a span after the load's first write (ABI 21): the backend's own half of
    /// the ordering rule is missing. Only a caller that spans a written load sees it; conformance's
    /// span check does.
    pub span_after_first_write: bool,
    /// `span_model` takes a span whose first stage is not the loading device (ABI 21). Every stage
    /// admits on its own; only the backend knows which device the load was begun on.
    pub span_ignores_loading_device: bool,
    /// `span_tensor` takes a group whose rank zero is not the loading device (ABI 23). Every rank
    /// admits on its own; only the backend knows which device the load was begun on.
    pub tensor_span_ignores_loading_device: bool,
    /// `get_tensor_placement` answers `OK` with one rank fewer than the group it was asked for
    /// (ABI 23): the host refuses the answer and fences.
    pub tensor_placement_drops_a_rank: bool,
    /// A sealed tensor group's rank ledgers hold one byte more weight than the placement answered
    /// for its rank (ABI 23). Every ledger admits on its own; only a caller that holds the two
    /// together — conformance's tensor-span check, the host's span — sees it.
    pub tensor_ledger_differs_from_placement: bool,
    /// A sealed tensor group answers `get_tensor_composition` as one rank (ABI 24): every
    /// composition admits on its own; only a caller that holds the answer to the group it declared
    /// — conformance's tensor-span check, the host's span — sees it.
    pub tensor_composition_answers_one_rank: bool,
    /// `get_tensor_composition` answers `OK` with a composition no admission accepts (a reserved
    /// word set, ABI 24): the host fences in process, and the worker client retires the worker.
    pub tensor_composition_malformed: bool,
    /// `spill_prefix` answers one block more than it was asked for a handle it holds (ABI 59): the host fences.
    pub prefix_spill_answers_past: bool,
    /// `set_precision_plan` takes a plan after the load's first write (ABI 22): the backend's own
    /// half of the ordering rule is missing. Only a caller that plans a written load sees it.
    pub precision_after_first_write: bool,
    /// `set_precision_plan` answers `OK` with a required entry it does not compute answered native
    /// (ABI 22): a backend quietly computing less than a required plan. The host refuses the
    /// answer and fences.
    pub precision_answers_required_native: bool,
    /// `set_precision_plan` answers a preferred entry honoured in another encoding than the one it
    /// was asked (ABI 22): an answer that claims what it does not compute. The host fences.
    pub precision_honours_another_encoding: bool,
    /// `get_precision_plan` names `host-registrations` (role 22) as the plan asked it, a price kept as a setting of the
    /// sealed model (ADR-0050 amendment of 2026-12-03): the plan check does not hold it.
    pub precision_names_host_registrations: bool,
    /// A graph load computes `FP16` activation roles and their storage word (ADR-0050 amendment of 2026-12-02): storage `1`
    /// is answered honoured and the arena the plan's answer carries (ABI 69) is half the begin's. A backend that re-plans
    /// its arena at the plan; off in the conforming fixture, which computes `f32` graphs only.
    pub graph_stores_half: bool,
    /// `set_precision_plan` answers a graph load's arena as zero (ABI 69): an answer that names no arena. The host fences.
    pub graph_plan_arena_unanswered: bool,
    /// `plan_working_set_bytes` (and every stage of `plan_stage_working_set`) answers these bytes as the device's
    /// weights (ABI 57) instead of zero, the manifest's arena: past the fixture device's memory the host fences.
    pub working_set_device_weight_bytes: u64,
    /// `run_graph` answers `OK` with one of the host's post-run rules broken (ADR-0045): an answer
    /// that breaks a bound it was given. The host refuses it and fences.
    pub graph_misanswer: GraphMisanswer,
    /// The fixture implements only the `onnx-graph` v1 graph profile (TF-P02-080 S3): it refuses
    /// the `fixture-graph` profile in `get_model_load_capability` and `begin_graph_load`, so check
    /// 27 takes its conformance-head path. Not a misbehaviour: the other graph profile, kept.
    pub graph_onnx_only: bool,
    /// `get_placement_capabilities` reports the device as wholly free whatever this plugin has
    /// allocated on it (ADR-0039): a report that contradicts the plugin's own ledger of its
    /// allocations. It admits on its own — every figure is in range — so only a caller that holds
    /// an allocation and reads the report beside it can see it; conformance check 24 does.
    pub placement_ignores_own_allocations: bool,
    /// `get_placement_capabilities` reports more of the device free than the device has, which
    /// `PlacementCapabilitiesRepr::admit` refuses on its own (ADR-0039).
    pub placement_free_exceeds_total: bool,
    /// `get_placement_capabilities` reports an allocation granule of zero: a backend that does not
    /// know what its own driver charges, refused rather than defaulted (the disposition's point 3).
    pub placement_zero_granule: bool,
    /// `get_kv_block_bytes` answers a block of twice the positions its device report says a block
    /// holds (TF-P02-068 slice S6): each report admits on its own, and only a caller that reads
    /// both sees that the block cost is not for one of this device's pools; conformance check 24
    /// does.
    pub placement_block_mismatch: bool,
    /// `get_placement_capabilities` counts at most one granule of what this plugin has allocated
    /// (TF-P02-068 slice S6): a report that sees an allocation but not its size. Only a caller that
    /// holds more than a granule sees it; conformance check 24 holds a mebibyte.
    pub placement_undercounts: bool,
    /// `get_placement_capabilities` reports a prompt pass that is not a whole number of its blocks
    /// (ABI 19): `PlacementCapabilitiesRepr::admit` refuses it where the report enters.
    pub placement_chunk_not_whole_blocks: bool,
    /// `get_cache_encodings` answers no pair while the device report says it cuts a pool (ABI 19):
    /// each answer admits on its own; conformance check 24, holding the two together, sees it.
    pub cache_row_without_pairs: bool,
    /// `get_cache_encodings` sets a bit past the nine pairs (ABI 19), which
    /// `CacheEncodingRowRepr::admit` refuses where the row enters.
    pub cache_row_high_bit: bool,
    /// The fixture declares the encode word but not `model-encode-mean` (ABI 19), and refuses the
    /// mean-pooling code `UNSUPPORTED` before any work, as ADR-0043's amendment requires; a suite
    /// run against it uses a world that expects the same declaration.
    pub encode_without_mean: bool,
    /// The fixture declares `sampled-soft-cap` absent (ABI 71) and refuses a sampled word whose records carry a
    /// soft-cap `INVALID` before any effect, as a backend whose picks do not apply the cap does.
    pub soft_cap_absent: bool,
    /// `streaming_window_bytes` reports a window of one slot's bytes whatever it was asked for
    /// (ADR-0040): a window smaller than its slots, which `StreamingWindowRepr::admit` refuses
    /// where the report enters, fencing; conformance check 25 sees the violation.
    pub window_smaller_than_slots: bool,
    /// `get_placement_ledger`, for a model whose load was given a disk tier, counts the bytes the
    /// disk streams as host memory while `get_weights_on_disk` reports them streamed (ADR-0040
    /// §4): a host part over-reported by exactly the disk share. Each report admits on its own;
    /// only a host that holds the two together sees it.
    pub ledger_hides_disk_in_host: bool,
    /// `get_weights_on_disk` reports one byte fewer than the fixture streams, while the ledger
    /// leaves out all of it (ADR-0040 §4): a disk share under-reported.
    pub disk_share_under_reported: bool,
    /// Both reports move half the fixture's arena out of host memory and onto a disk **for a model
    /// whose load was given no disk tier** (ADR-0040 §4): a ledger that balances with its disk
    /// share, and a disk share no tier allowed. Only a host that remembers the tiers it set sees it.
    pub disk_share_without_a_tier: bool,
    /// `plan_unit_tiers` answers one profile count more than it was given (ABI 47): a plan for
    /// another profile, which `UnitTierPlanRepr::admit` refuses where the report enters, fencing.
    pub unit_plan_for_another_profile: bool,
    /// `get_unit_tiers` reports a model's expert units on its card even when its load set no homes
    /// (ABI 47): bytes placed by unit nothing asked for, which `admit_unit_tiers` refuses, fencing.
    pub unit_tiers_without_homes: bool,
    /// **The one function this plugin refuses**, before it does anything.
    ///
    /// Not a rule broken: a backend that cannot do the thing now, which is the commonest refusal a
    /// real one makes and the only one a caller can drive on purpose. The default status is `BUSY`
    /// rather than `PANIC` or `DEVICE_LOST` because those two are the uncertain outcomes the
    /// hosting adapter fences on, and a fenced adapter can answer nothing afterwards — which is
    /// what kept the refusal paths of `execute`, `decode_batched`, `compile_region`, `bind`,
    /// `bind_model` and `set_prefix_store_budget` from having a witness at their own call sites.
    pub refuse_function: Option<GroupFunction>,
    /// The status [`Self::refuse_function`] is answered with; `None` is [`Status::BUSY`].
    pub refuse_status: Option<Status>,
    /// How many calls of [`Self::refuse_function`] are still answered normally before the refusal
    /// starts; zero refuses from the first call.
    pub refuse_after: usize,
    /// **The device is lost with the refusal** (the 3090's F4 check, 2026-11-16: a tensor group fenced inside a prefill
    /// answers `PARTIAL`): once [`Self::refuse_function`] is refused, `get_seat_capacity` answers `DEVICE_LOST`.
    pub lost_with_the_refusal: bool,
    /// [`Self::refuse_function`]'s refusal writes no record (ABI 42): the device's record stays whatever an earlier word
    /// left, as a backend that refuses a word bare.
    pub refuse_without_record: bool,
    /// Set by a refusal under [`Self::lost_with_the_refusal`].
    pub lost: bool,
    /// **Only the model sealed this ordinal-th is refused** (TF-P02-121): with this set,
    /// [`Self::refuse_function`] is `step_rows` and is refused only for a seat of that model (a
    /// card lost under one replica); every other model's words are answered as ever.
    pub refuse_only_ordinal: Option<u32>,
    /// `attach_prefix` (ABI 26) answers one block fewer than it was asked to attach: a seat
    /// standing somewhere the host cannot describe.
    pub attach_answers_short: bool,
    /// `get_snapshot_store` (ABI 27) answers one page more held than the budget holds: a store
    /// whose counts contradict each other.
    pub snapshot_store_overheld: bool,
    /// `acquire_seat` (ABI 41) answers this pool's code with nothing taken, whatever the workspace
    /// holds (a [`crate::plugin::repr::SeatAcquireRepr`] `EXHAUSTED_*` code); zero is the real
    /// answer.
    pub seat_pool_exhausted: u32,
    /// `acquire_seat` (ABI 41) answers a taken id beside a pool code: an answer the host must fence.
    pub seat_acquire_contradicts: bool,
    /// `get_seat_supply` (ABI 41) answers one more free seat than the id range holds.
    pub seat_supply_overstated: bool,
    /// `get_seat_capacity`'s placement report (ABI 61) answers a host key/value store of these blocks, `(store_blocks,
    /// store_free)`; `(0, 0)` is no store, and a free count past the blocks an answer the host must fence.
    pub placement_store: (u64, u64),
    /// `get_seat_capacity`'s placement report (ABI 62) answers these card blocks as leaving in spill jobs not yet
    /// committed; zero is none, and a count past the card's blocks an answer the host must fence.
    pub placement_leaving: u64,
    /// `get_refusal_reason` (ABI 42) answers a record the host must fence: 1 a code nobody defined,
    /// 2 a length past the buffer, 3 text that is not UTF-8, 4 a byte after the text; zero is the
    /// real answer.
    pub refusal_record_malformed: u32,
    /// `get_snapshot_store` (ABI 34) sets the in-pass snapshot flag: a seat may be snapshotted at
    /// every grid multiple inside its last prompt pass.
    pub snapshot_in_pass: bool,
    /// `get_snapshot_store` answers the promise of exact cuts on its grid (ABI 63's `FLAG_STANDING_CUT_EXACT`).
    pub snapshot_cut_exact: bool,
    /// `poll_transfer` and `collect_transfer` answer `INVALID` for every ticket, as a backend that dropped a live
    /// move (its collect failed after it retired the move, or a release raced it). Set after the enqueue, so the
    /// enqueue itself is admitted; the live move stays in the fixture's table.
    pub transfer_ticket_forgotten: bool,
    /// `collect_transfer` answers `INVALID` for every ticket with the record of a window collected out of order
    /// (ABI 54's contract: the ticket is LIVE), and `poll_transfer` answers as it would: a host must keep the move.
    pub transfer_collect_out_of_order: bool,
    /// `export_prefix` (ABI 28) answers one byte fewer than the image on a read: a window the host
    /// cannot say it holds.
    pub export_answers_short: bool,
    /// `import_prefix` (ABI 28) answers one block fewer than the image's positions on the
    /// completing window: a seat standing somewhere the host cannot describe.
    pub import_answers_short: bool,
    /// `export_seat` (ABI 49) answers one byte fewer than the image on a read: a window the host
    /// cannot say it holds.
    pub seat_export_answers_short: bool,
    /// `import_seat` (ABI 49) answers the seat standing at the range's end beside a pool code on the
    /// completing window: an answer the host must fence.
    pub seat_import_contradicts: bool,
    /// `import_seat` (ABI 49) answers this pool's code with nothing taken on the completing window
    /// (a [`crate::plugin::repr::SeatAcquireRepr`] `EXHAUSTED_*` code); zero is the real answer.
    pub seat_image_pool_dry: u32,
    /// `get_transfer_async_limits` (ABI 60) answers no import windows: this model's asynchronous imports are whole only,
    /// as a backend whose windowed imports have not landed answers.
    pub transfer_imports_whole: bool,
    /// The alignment `get_transfer_async_limits` answers and `register_region` holds a region to (a backend whose
    /// system has larger pages: the Apple GPU's 16 KiB); zero is the fixture's 4 KiB.
    pub transfer_alignment: u64,
    /// `get_seat_image_limits` (ABI 49) answers a window that is not group 30's: a record the host
    /// must fence.
    pub seat_image_limits_malformed: bool,
    /// `step_greedy`, `prefill_greedy`, (ABI 33) `verify_greedy` and (ABI 45) `step_sampled` and
    /// `verify_sampled` answer every record with a nonzero reserved word: a record the host must
    /// refuse.
    pub greedy_answers_a_broken_record: bool,
    /// Every word that answers greedy records (`step_greedy`, `prefill_greedy`, `verify_greedy` and the sampled words'
    /// greedy entries) answers each token that is one far past any vocabulary a test serves (`2^20`), the record
    /// otherwise whole: a pick only the host's own vocabulary bound refuses where the call carries no row.
    pub greedy_answers_past_the_vocabulary: bool,
    /// `step_greedy`, `prefill_greedy`, (ABI 33) `verify_greedy` and (ABI 45) `step_sampled` and
    /// `verify_sampled` answer one entry fewer than they answered: a count the host cannot pair
    /// with the entries.
    pub greedy_answers_one_short: bool,
    /// `synthesize` answers a count one past the bound the voice declares: audio the host must not
    /// read.
    pub voice_answers_past_the_bound: bool,
    /// `get_voice` answers a voice that contradicts itself (a zero hop).
    pub voice_answers_a_broken_description: bool,
}

impl Behaviour {
    /// The plugin that keeps every rule.
    #[must_use]
    pub const fn conforming() -> Self {
        Self {
            chunk_run_fault: None,
            chunk_run_lie: None,
            chunk_run_segments: 0,
            blocks_for_each_waiting: 0,
            narrows_beside_waiting: false,
            keeps_a_short_promise: false,
            short_promise_record: None,
            panic_on_create: false,
            panic_on_submit: false,
            panic_in_callback: false,
            answer_without_writing: false,
            late_unsupported: false,
            cache_preconditions: false,
            alter_security: false,
            unprotected_async_state: false,
            write_without_proof: false,
            unattested_position: false,
            incarnations_from_config: false,
            dedupe_for_every_kind: false,
            execute_writes_nothing: false,
            execute_writes_past_the_window: false,
            admit_wrong_answer_probes: false,
            miscount_wrong_answer_probes: false,
            wrong_answer_names_too_long: false,
            ledger_disagrees_with_pool: false,
            ledger_fails_self_admission: false,
            step_rows_writes_a_short_row: false,
            async_tickets_fail_with: None,
            chained_picks_are_not_tokens: false,
            chained_picks_absent: false,
            chained_picks_absent_answers: 0,
            chained_enqueue_is_busy: false,
            seats_never_rewind: false,
            nan_rows_of_seat: None,
            nan_rows_keep_a_masked_word: false,
            encode_leaves_positions: false,
            verify_rows_shifts_a_row: false,
            commit_keeps_every_position: false,
            span_after_first_write: false,
            span_ignores_loading_device: false,
            tensor_span_ignores_loading_device: false,
            tensor_placement_drops_a_rank: false,
            tensor_ledger_differs_from_placement: false,
            tensor_composition_answers_one_rank: false,
            tensor_composition_malformed: false,
            prefix_spill_answers_past: false,
            precision_after_first_write: false,
            precision_answers_required_native: false,
            precision_honours_another_encoding: false,
            precision_names_host_registrations: false,
            graph_stores_half: false,
            graph_plan_arena_unanswered: false,
            working_set_device_weight_bytes: 0,
            graph_misanswer: GraphMisanswer::None,
            graph_onnx_only: false,
            placement_ignores_own_allocations: false,
            placement_free_exceeds_total: false,
            placement_zero_granule: false,
            placement_block_mismatch: false,
            placement_undercounts: false,
            placement_chunk_not_whole_blocks: false,
            cache_row_without_pairs: false,
            cache_row_high_bit: false,
            encode_without_mean: false,
            soft_cap_absent: false,
            window_smaller_than_slots: false,
            ledger_hides_disk_in_host: false,
            disk_share_under_reported: false,
            disk_share_without_a_tier: false,
            unit_plan_for_another_profile: false,
            unit_tiers_without_homes: false,
            refuse_function: None,
            refuse_status: None,
            refuse_after: 0,
            lost_with_the_refusal: false,
            refuse_without_record: false,
            lost: false,
            refuse_only_ordinal: None,
            attach_answers_short: false,
            snapshot_store_overheld: false,
            seat_pool_exhausted: 0,
            seat_acquire_contradicts: false,
            seat_supply_overstated: false,
            placement_store: (0, 0),
            placement_leaving: 0,
            refusal_record_malformed: 0,
            snapshot_in_pass: false,
            snapshot_cut_exact: false,
            transfer_ticket_forgotten: false,
            transfer_collect_out_of_order: false,
            export_answers_short: false,
            import_answers_short: false,
            seat_export_answers_short: false,
            seat_import_contradicts: false,
            seat_image_pool_dry: 0,
            transfer_imports_whole: false,
            transfer_alignment: 0,
            seat_image_limits_malformed: false,
            greedy_answers_a_broken_record: false,
            greedy_answers_past_the_vocabulary: false,
            greedy_answers_one_short: false,
            voice_answers_past_the_bound: false,
            voice_answers_a_broken_description: false,
        }
    }

    /// The plugin that keeps every rule but answers `BUSY` to `function`.
    #[must_use]
    pub fn refusing(function: GroupFunction) -> Self {
        Self {
            refuse_function: Some(function),
            ..Self::conforming()
        }
    }
}

/// The status the plugin was told to answer `function` with, if it was told to refuse it.
///
/// The guard is taken and released inside this call, so every site checks it before it holds one
/// of its own.
fn refuses(function: GroupFunction) -> Option<Status> {
    let mut state = state();
    if state.behaviour.refuse_function != Some(function)
        || state.behaviour.refuse_only_ordinal.is_some()
    {
        return None;
    }
    if state.behaviour.refuse_after > 0 {
        state.behaviour.refuse_after -= 1;
        return None;
    }
    if state.behaviour.lost_with_the_refusal {
        state.behaviour.lost = true;
    }
    if state.behaviour.refuse_without_record {
        return Some(state.behaviour.refuse_status.unwrap_or(Status::BUSY));
    }
    // A refusal the fixture makes is a refusal it can explain (ABI 42).
    state.last_refusal = Some((
        crate::plugin::repr::RefusalReasonRepr::OTHER,
        format!("the fixture refused {}", function.name()),
    ));
    Some(state.behaviour.refuse_status.unwrap_or(Status::BUSY))
}

/// [`refuses`] for one model's seat, under [`Behaviour::refuse_only_ordinal`] (TF-P02-121).
fn refuses_model(
    state: &mut FixtureState,
    function: GroupFunction,
    model: ModelHandle,
) -> Option<Status> {
    let only = state.behaviour.refuse_only_ordinal?;
    if state.behaviour.refuse_function != Some(function)
        || state
            .models
            .get(&(model.0.raw, model.0.generation))
            .map(|record| record.ordinal)
            != Some(only)
    {
        return None;
    }
    if state.behaviour.refuse_after > 0 {
        state.behaviour.refuse_after -= 1;
        return None;
    }
    Some(state.behaviour.refuse_status.unwrap_or(Status::BUSY))
}

/// The misbehaving fixtures, by name.
///
/// A name rather than a struct because the worker process is told which plugin to be through its
/// environment, and invariant 52 — "the two hosting modes are semantically identical" — is only
/// established for the plugins both modes actually run. Before this list existed, both modes ran
/// the *conforming* fixture and nothing else, so every refusal the bridge is supposed to raise was
/// untested and the second copy of each rule could have been wrong or missing.
pub const MISBEHAVIOUR_NAMES: [&str; 29] = [
    "conforming",
    "alter-security",
    "unprotected-async-state",
    "write-without-proof",
    "unattested-position",
    "answer-without-writing",
    "cache-preconditions",
    "dedupe-for-every-kind",
    "execute-writes-nothing",
    "execute-writes-past-the-window",
    "admit-wrong-answer-probes",
    "miscount-wrong-answer-probes",
    "wrong-answer-names-too-long",
    "placement-ignores-own-allocations",
    "placement-free-exceeds-total",
    "placement-zero-granule",
    "placement-block-mismatch",
    "placement-undercounts",
    "placement-chunk-not-whole-blocks",
    "cache-row-without-pairs",
    "cache-row-high-bit",
    "encode-without-mean",
    "window-smaller-than-slots",
    "ledger-hides-disk-in-host",
    "disk-share-under-reported",
    "disk-share-without-a-tier",
    "unit-plan-for-another-profile",
    "unit-tiers-without-homes",
    "graph-onnx-only",
];

/// The behaviour one of [`MISBEHAVIOUR_NAMES`] names, or nothing.
#[must_use]
pub fn behaviour_named(name: &str) -> Option<Behaviour> {
    let conforming = Behaviour::conforming();
    Some(match name {
        "conforming" => conforming,
        "graph-over-reports" => Behaviour {
            graph_misanswer: GraphMisanswer::OverReports,
            ..conforming
        },
        "graph-wrong-rank" => Behaviour {
            graph_misanswer: GraphMisanswer::WrongRank,
            ..conforming
        },
        "graph-trailing-dimension" => Behaviour {
            graph_misanswer: GraphMisanswer::TrailingDimension,
            ..conforming
        },
        "graph-wrong-symbol" => Behaviour {
            graph_misanswer: GraphMisanswer::WrongSymbol,
            ..conforming
        },
        "graph-short-count" => Behaviour {
            graph_misanswer: GraphMisanswer::ShortCount,
            ..conforming
        },
        "graph-onnx-only" => Behaviour {
            graph_onnx_only: true,
            ..conforming
        },
        "alter-security" => Behaviour {
            alter_security: true,
            ..conforming
        },
        "unprotected-async-state" => Behaviour {
            unprotected_async_state: true,
            ..conforming
        },
        "write-without-proof" => Behaviour {
            write_without_proof: true,
            ..conforming
        },
        "unattested-position" => Behaviour {
            unattested_position: true,
            ..conforming
        },
        "answer-without-writing" => Behaviour {
            answer_without_writing: true,
            ..conforming
        },
        "cache-preconditions" => Behaviour {
            cache_preconditions: true,
            ..conforming
        },
        "dedupe-for-every-kind" => Behaviour {
            dedupe_for_every_kind: true,
            ..conforming
        },
        "execute-writes-nothing" => Behaviour {
            execute_writes_nothing: true,
            ..conforming
        },
        "execute-writes-past-the-window" => Behaviour {
            execute_writes_past_the_window: true,
            ..conforming
        },
        "admit-wrong-answer-probes" => Behaviour {
            admit_wrong_answer_probes: true,
            ..conforming
        },
        "miscount-wrong-answer-probes" => Behaviour {
            miscount_wrong_answer_probes: true,
            ..conforming
        },
        "wrong-answer-names-too-long" => Behaviour {
            wrong_answer_names_too_long: true,
            ..conforming
        },
        "placement-ignores-own-allocations" => Behaviour {
            placement_ignores_own_allocations: true,
            ..conforming
        },
        "placement-free-exceeds-total" => Behaviour {
            placement_free_exceeds_total: true,
            ..conforming
        },
        "placement-block-mismatch" => Behaviour {
            placement_block_mismatch: true,
            ..conforming
        },
        "placement-undercounts" => Behaviour {
            placement_undercounts: true,
            ..conforming
        },
        "placement-chunk-not-whole-blocks" => Behaviour {
            placement_chunk_not_whole_blocks: true,
            ..conforming
        },
        "cache-row-without-pairs" => Behaviour {
            cache_row_without_pairs: true,
            ..conforming
        },
        "cache-row-high-bit" => Behaviour {
            cache_row_high_bit: true,
            ..conforming
        },
        "encode-without-mean" => Behaviour {
            encode_without_mean: true,
            ..conforming
        },
        "placement-zero-granule" => Behaviour {
            placement_zero_granule: true,
            ..conforming
        },
        "window-smaller-than-slots" => Behaviour {
            window_smaller_than_slots: true,
            ..conforming
        },
        "ledger-hides-disk-in-host" => Behaviour {
            ledger_hides_disk_in_host: true,
            ..conforming
        },
        "disk-share-under-reported" => Behaviour {
            disk_share_under_reported: true,
            ..conforming
        },
        "disk-share-without-a-tier" => Behaviour {
            disk_share_without_a_tier: true,
            ..conforming
        },
        "unit-plan-for-another-profile" => Behaviour {
            unit_plan_for_another_profile: true,
            ..conforming
        },
        "unit-tiers-without-homes" => Behaviour {
            unit_tiers_without_homes: true,
            ..conforming
        },
        _ => return None,
    })
}

#[derive(Debug)]
struct FixtureState {
    behaviour: Behaviour,
    generation: u64,
    next_raw: u64,
    /// **Graph calls in flight** (ABI 67), by `(workspace raw, generation, ticket)`: the call run at its enqueue into the
    /// fixture's own storage, its status, answered count and every output's rank, shape and bytes, given to the collect.
    graph_tickets: BTreeMap<(u64, u64, u64), FixtureGraphTicket>,
    /// Every live backend of this incarnation. Several may be live at once, each owning the devices
    /// it opened, so one process can hold one execution resource bundle per resident model; they
    /// share the incarnation's generation, which a later create never re-stamps.
    backends: BTreeSet<(u64, u64)>,
    devices: BTreeMap<(u64, u64), FixtureDevice>,
    /// Every device a backend has ever opened, kept until that backend is destroyed rather than
    /// until the device is closed.
    ///
    /// `destroy` needs it to attribute a lingering registered callback to the backend that opened
    /// the device it was registered on — but `close_device` always runs before `destroy` (the
    /// hosting adapter refuses `destroy` with an open device), and `close_device` removes the
    /// device from [`Self::devices`]. Reading `devices` at `destroy` time would find none of this
    /// backend's own devices, however many it opened, and a callback registered before the device
    /// closed would no longer hold anything up.
    device_backend: BTreeMap<(u64, u64), BackendHandle>,
    first_intent: Option<u64>,
    first_digest: ContentHashRepr,
    leases: Vec<u64>,
    store_incarnations: Vec<u64>,
    config_incarnations: Vec<u64>,
    /// Every executable region `compile_region` handed out and `unload_region` has not taken back.
    ///
    /// A counter rather than a behaviour: a caller that compiles a region and fails afterwards has
    /// to give it back, and nothing outside the plugin could see whether it did.
    executables: BTreeSet<(u64, u64)>,
    /// Real memory behind the allocation identifiers `alloc` hands out.
    ///
    /// A plugin whose `alloc` minted a number and allocated nothing could not be told an input or
    /// asked for an output, which is exactly the hole `evidence/TF-P02-028/abi-gaps.md` G1 records
    /// on the ABI itself. The fixture has to be able to move a byte before a test of the ABI moving
    /// a byte means anything.
    arena: BTreeMap<u64, Vec<u8>>,
    /// The callback the core registered per device, and the context it registered with.
    ///
    /// Per device, and not one global slot: several backends may be live at once (see
    /// [`FixtureState::backends`]), and a single shared slot let backend A's `destroy` be refused
    /// `BUSY` by a callback backend B held — the failure
    /// `destroy_is_not_held_by_another_backends_callback` guards.
    callbacks: BTreeMap<DeviceHandle, u64>,
    model_loads: BTreeMap<(u64, u64), ModelLoadSession>,
    models: BTreeMap<(u64, u64), ModelRecord>,
    workspaces: BTreeMap<(u64, u64), WorkspaceRecord>,
    /// One live seat, by its workspace and slot (ADR-0034 Stage 2, group 15).
    seats: BTreeMap<(u64, u64, u32), SeatRecord>,
    /// Parked prefix bytes, by workspace and the handle the serving core owns.
    parked: BTreeMap<(u64, u64, u64), ParkedPrefix>,
    /// Which `(model, workspace)` pair each executable was bound to by `bind_model`.
    model_bindings: BTreeMap<(u64, u64), (ModelHandle, WorkspaceHandle)>,
    /// The output allocation and its extent, as the last `bind` declared them for an executable.
    bound_outputs: BTreeMap<(u64, u64), (u64, usize)>,
    /// Every batched decode that landed rows, as the `(slot, token, position)` of each step, so a
    /// test can count dispatches rather than offers and see which steps reached the backend.
    batched_log: Vec<Vec<(u32, u32, u64)>>,
    /// Every accepted `commit_verified` call, as the `(slot, kept)` of each of its commits.
    commit_log: Vec<Vec<(u32, u64)>>,
    /// Every `prefill_rows` call accepted, as `(slot, first_position, tokens, decides)` a chunk.
    prefill_log: Vec<Vec<(u32, u64, usize, bool)>>,
    /// Every `prefill_chunk_run` call that wrote a chunk (ABI 72), as `(slot, first_position, tokens, decides)` a chunk
    /// it wrote whole.
    chunk_run_log: Vec<Vec<(u32, u64, usize, bool)>>,
    /// The run a cut budget stopped (ABI 93): its workspace, its chunks as the log names them, and the segments run.
    held_chunk_run: Option<HeldChunkRun>,
    /// Every `step_greedy` and `prefill_greedy` call accepted (ABI 32), as its word and its flags.
    greedy_log: Vec<(GroupFunction, Vec<u8>)>,
    /// The cross region each seat holds (ABI 31): the digest of the window `encode_features` read.
    cross: BTreeMap<(u64, u64, u32), u64>,
    /// Every `encode_features` call accepted, as `(slot, bins, frames)`.
    encode_log: Vec<(u32, u32, u32)>,
    /// The tickets the asynchronous-step group holds (ABI 36), by executable and ticket.
    async_tickets: BTreeMap<(u64, u64, u64), FixtureTicket>,
    /// The pick each seat's latest chained greedy step answered, by workspace and slot: what a
    /// `PREVIOUS_PICK` step reads (ABI 44), so the source is the seat's, never the call's row order.
    chained_picks: BTreeMap<((u64, u64), u32), u32>,
    /// How many step tickets of more than one step this configuration accepted (ABI 36).
    batched_tickets: usize,
    /// The status every step ticket of more than one step fails with from now on, or none: a failed
    /// batched round beside single-step tickets that still run.
    batched_tickets_fail_with: Option<Status>,
    /// How many models this configuration has sealed: the next sealed model's ordinal.
    sealed_models: u32,
    /// The prefix-store byte budget `set_prefix_store_budget` set, by workspace (ADR-0037). A
    /// workspace with no entry keeps [`FIXTURE_PARKED_STORE_BYTES`], which is what every group-15
    /// witness written before the group existed was written against.
    prefix_budgets: BTreeMap<(u64, u64), u64>,
    /// The device time of each seat's last step, in nanoseconds, by workspace and slot. A seat
    /// with no entry has run no step since it was last released, and answers `u64::MAX`.
    occupancy: BTreeMap<(u64, u64, u32), u64>,
    /// The drafter each target workspace drafts with (ABI 20, `attach_drafter`): its model and
    /// workspace. Slot `s` of the target drafts in slot `s` of the drafter's workspace.
    drafters: BTreeMap<(u64, u64), (ModelHandle, WorkspaceHandle)>,
    /// The vision tower each text workspace reads image rows from (ABI 38, `attach_tower`): its
    /// model and workspace. Slot `s` of the text model reads the region of slot `s` of the tower's
    /// workspace; the fixture's decoder words ignore the rows, as they ignore a cross region.
    towers: BTreeMap<(u64, u64), (ModelHandle, WorkspaceHandle)>,
    /// Published prefix handles (ABI 26 group 28), by workspace and the host's handle.
    shares: BTreeMap<(u64, u64, u64), SharedPrefix>,
    /// The recurrent snapshot store's byte budget `set_snapshot_budget` set, by workspace (ABI 27
    /// group 29). A workspace with no entry holds none: zero, the store off.
    snapshot_budgets: BTreeMap<(u64, u64), u64>,
    /// The seats `acquire_seat` took and `retire_seat` has not given back, by workspace and id
    /// (ABI 41 group 38). Every other seat word keeps the fixed model: any id below the policy's
    /// `seats` answers whether or not it was acquired.
    acquired_seats: BTreeSet<(u64, u64, u32)>,
    /// The last refusal the fixture made, as `get_refusal_reason` (ABI 42) answers it: a code and
    /// its detail. `None` is a device that has refused nothing.
    last_refusal: Option<(u32, String)>,
    /// The one transfer image `export_prefix` staged per workspace (ABI 28 group 30): the handle it
    /// is of and its bytes.
    staged_exports: BTreeMap<(u64, u64), (u64, Vec<u8>)>,
    /// The image `import_prefix` is receiving per seat (ABI 28 group 30).
    pending_imports: BTreeMap<(u64, u64, u32), PendingImport>,
    /// The seat image `import_seat` is receiving per seat (ABI 49 group 43): what it is of and how
    /// far it has come, never its bytes.
    pending_seat_imports: BTreeMap<(u64, u64, u32), PendingSeatImport>,
    /// The host memory registered for asynchronous moves (ABI 54 group 44), by (model raw, generation, id): its address
    /// and length.
    transfer_regions: BTreeMap<(u64, u64, u64), (usize, u64)>,
    /// The regions of `transfer_regions` the fixture lent (ABI 76), with the layout their pages were allocated with.
    lent_regions: BTreeMap<(u64, u64, u64), std::alloc::Layout>,
    /// The side rows each model's workspace staged last (ABI 78), by (model raw, generation).
    staged_side_rows: BTreeMap<(u64, u64), crate::plugin::repr::StepSideRows>,
    /// The speech seats a `prefill_speech` left (ABI 87), by (workspace raw, generation, slot).
    speech_seats: BTreeMap<(u64, u64, u32), FixtureSpeechSeat>,
    /// The chained tickets a model's side rows were staged behind (ABI 79), in order, so a test reads which call each
    /// payload landed behind.
    staged_behind: BTreeMap<(u64, u64), Vec<u64>>,
    /// The last region id handed out.
    next_transfer_region: u64,
    /// The moves not yet collected, by (model raw, generation, ticket).
    transfers: BTreeMap<(u64, u64, u64), FixtureTransfer>,
    /// **The windowed imports open** (ABI 60), by seat (workspace raw, generation, slot): every window's bytes buffered
    /// until the last, which the fixture's own group 30 or 43 words then write into the seat.
    import_chains: BTreeMap<(u64, u64, u32), FixtureImportChain>,
}

/// **One windowed asynchronous import the fixture is receiving** (ABI 60): what every window of it names (its word's
/// representation with the offset zeroed), the bytes received in order (the next window starts at their end) and the
/// tickets of its windows still in flight.
#[derive(Clone, Debug)]
struct FixtureImportChain {
    prefix: Option<crate::plugin::repr::PrefixTransferRepr>,
    seat: Option<crate::plugin::repr::SeatImageRepr>,
    received: Vec<u8>,
    in_flight: Vec<u64>,
}

/// One seat image the fixture is receiving, window by window (ABI 49): each window is compared
/// with the bytes the image of this range must hold as it lands, so nothing is kept but a cursor.
#[derive(Clone, Copy, Debug)]
struct PendingSeatImport {
    image_bytes: u64,
    start: u64,
    len: u64,
    received: u64,
    /// Every byte received so far is the byte this model's image of the range holds there.
    matches: bool,
}

/// One transfer image the fixture is receiving into a seat, window by window (ABI 28, ADR-0054).
#[derive(Clone, Debug)]
struct PendingImport {
    image_bytes: u64,
    positions: u64,
    received: Vec<u8>,
}

/// One published prefix handle the fixture holds (ABI 26, ADR-0052).
#[derive(Clone, Copy, Debug)]
struct SharedPrefix {
    positions: u64,
    scope: u32,
    /// The publishing request's tenant and context.
    owner: (u64, u64),
}

/// One seat the fixture holds in a workspace.
#[derive(Clone, Copy, Debug, Default)]
struct SeatRecord {
    positions: u64,
    blocks: u64,
    /// The blocks the seat's last granted `reserve_seat` promised: a truncation gives back what the
    /// seat holds above its cut and keeps the promise, as a backend's block table does, and only a
    /// reserve (zero is the host's release) moves it. A prompt chunk is admitted within it.
    promised: u64,
    /// A pending verify (ABI 20): its first position and how many tokens it verified. While it is
    /// here, every word naming the seat but `commit_verified` and `release_seat` answers `BUSY`.
    verify: Option<(u64, u64)>,
}

/// One parked prefix the fixture holds.
#[derive(Clone, Debug)]
struct ParkedPrefix {
    positions: u64,
    bytes: Vec<u8>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelLoadState {
    Loading,
    Poisoned,
    Sealed,
    Aborted,
}

#[derive(Debug)]
struct ModelLoadSession {
    device: DeviceHandle,
    context: SecurityEnvelope,
    artifact_hash: ContentHashRepr,
    manifest: Option<Vec<u8>>,
    arena: Option<Vec<u8>>,
    written: BTreeMap<u64, (u64, ContentHashRepr)>,
    /// The weight tiers a host set before the first write (ADR-0040), if any.
    tiers: Option<crate::plugin::repr::WeightTiersRepr>,
    /// The disk directory a host set before the first write (ABI 66, group 46), if any.
    directory: Option<crate::plugin::repr::DiskDirectoryRepr>,
    /// The unit homes a host set before the first write (ABI 47), if any.
    homes: Option<crate::plugin::repr::UnitHomesRepr>,
    /// The span a host declared before the first write (ABI 21): every stage's device and the
    /// layer that ends it. `None` is one stage on the loading device.
    stages: Option<Vec<(DeviceHandle, u32)>>,
    /// Whether `stages` are the ranks of a tensor group a host declared with `span_tensor` (ABI
    /// 23): each then holds every layer, and its ledger is its rank's.
    tensor: bool,
    /// The group a host declared this load a member of with `join_tensor_group` (ABI 25): the
    /// whole group's rank count and this member's first rank. `stages` are then the member's
    /// listed devices, ranks `first_rank ..`, and `tensor` is set.
    member: Option<(usize, usize)>,
    /// The answer to the compute-precision plan a host requested before the first write (ABI 22),
    /// one entry per request. `None` is the native path for every role.
    precision: Option<Vec<crate::plugin::repr::PrecisionRoleRepr>>,
    state: ModelLoadState,
    model: Option<ModelHandle>,
    snapshot: ModelSnapshotRepr,
    policy: WorkspacePolicyRepr,
    workspace: WorkspaceHandle,
    /// What an `onnx-graph` v1 load's head committed to (TF-P02-080 S3); `None` for every other
    /// load.
    onnx: Option<OnnxGraphLoad>,
    /// The sealed graph model whose weights span this load took a reference on with
    /// `share_graph_weights` (ABI 39): its arena and writes are the source's, so no chunk is needed
    /// and a chunk written anyway is verified against what stands there and changes nothing.
    shared_from: Option<ModelHandle>,
}

/// **An `onnx-graph` v1 load, as the fixture keeps it**: every weight's place in the arena and its
/// ADR-0035 tensor node, read from the head's embedded manifest, and whether the head is the
/// conformance head — the one `onnx-graph` head this fixture runs.
#[derive(Debug)]
struct OnnxGraphLoad {
    tensors: Vec<(u64, u64, ContentHashRepr)>,
    conformance: bool,
    /// The manifest's span root hash: what `share_graph_weights` compares (ABI 39).
    span_root: Option<ContentHashRepr>,
}

#[derive(Debug)]
struct FixtureDevice {
    handle: DeviceHandle,
    /// The backend that opened it, which is the one whose `destroy` takes it away.
    backend: BackendHandle,
    security: SecurityEnvelope,
    closing: bool,
    source_parent: Option<FixtureSourceParent>,
}

struct FixtureSourceParent {
    context: std::sync::atomic::AtomicPtr<core::ffi::c_void>,
    callback: extern "C" fn(
        *mut core::ffi::c_void,
        *const crate::plugin::repr::SourceParentRequest,
        *mut crate::plugin::repr::SourceParentReply,
    ) -> Status,
    installation: crate::plugin::repr::SourceOperationContext,
}

impl std::fmt::Debug for FixtureSourceParent {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FixtureSourceParent")
            .field("installation", &self.installation)
            .finish_non_exhaustive()
    }
}

const CANONICAL_MANIFEST: &[u8] =
    include_bytes!("../../../execution-artifact/goldens/golden-manifest-v1.bin");
const FIXTURE_ARENA_BYTES: usize = 8;

impl ModelLoadSession {
    /// **The ranks of the tensor group this load runs in**: a member's whole group, a span's
    /// ranks, or one card for a load that is no group.
    fn group_ranks(&self) -> usize {
        match (self.tensor, self.member) {
            (_, Some((ranks, _))) => ranks,
            (true, None) => self.stages.as_ref().map_or(1, Vec::len),
            (false, None) => 1,
        }
    }

    /// **The group ranks this load runs itself**, in order: a member's `first_rank ..`, every
    /// rank of a span, none for a load that is no group.
    fn local_ranks(&self) -> std::ops::Range<usize> {
        let local = if self.tensor {
            self.stages.as_ref().map_or(0, Vec::len)
        } else {
            0
        };
        let first = self.member.map_or(0, |(_, first)| first);
        first..first + local
    }
}
const MAX_MODEL_SESSIONS: usize = 64;
const MAX_MODELS: usize = 64;
// These fixed values model the fixture's bounded capacity and are not allocator measurements.
const SYNTHETIC_CAPACITY_ADMISSION_PADDING: u64 = 8;
const SYNTHETIC_CAPACITY_POOL_BLOCKS: u64 = 2;

/// The canonical opaque manifest used by the fixture conformance backend.
#[must_use]
pub fn canonical_fixture_manifest() -> Vec<u8> {
    CANONICAL_MANIFEST.to_vec()
}

/// The canonical opaque payload for the fixture manifest.
#[must_use]
pub fn canonical_fixture_payload() -> Vec<u8> {
    b"ABCDEFGH".to_vec()
}

#[must_use]
pub fn canonical_fixture_hash(bytes: &[u8]) -> ContentHashRepr {
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    let name = b"tentaforge-execution-manifest";
    for (slot, byte) in schema_name.iter_mut().zip(name) {
        *slot = *byte;
    }
    ContentHashRepr {
        digest: sha2::Sha256::digest(bytes).into(),
        schema_name,
        schema_version: 1,
        schema_name_len: name.len() as u32,
    }
}

/// The chunk hash the fixture's `write_model_chunk` admits for these bytes.
///
/// A published helper because the schema domain is the fixture's and a caller that spelled it out
/// for itself would be the second place it lives.
#[must_use]
pub fn canonical_fixture_chunk_hash(bytes: &[u8]) -> ContentHashRepr {
    fixture_hash(bytes, b"tentaforge-model-chunk")
}

/// The single profile represented by the canonical opaque manifest.
#[must_use]
pub fn canonical_fixture_profile() -> ProfileRefRepr {
    ProfileRefRepr {
        name: {
            let mut name = [0_u8; 32];
            name[..8].copy_from_slice(b"dense-v1");
            name
        },
        name_len: 8,
        version: 1,
        body_hash: fixture_hash(b"profile-body", b"profile-body"),
        schema_ref: fixture_hash(b"profile-schema", b"profile-schema"),
    }
}

/// The admitted snapshot paired with the canonical fixture manifest.
#[must_use]
pub fn canonical_fixture_snapshot() -> ModelSnapshotRepr {
    ModelSnapshotRepr {
        struct_size: std::mem::size_of::<ModelSnapshotRepr>(),
        source_artifact_hash: fixture_hash(b"source", b"source-hash"),
        source_artifact_length: CANONICAL_MANIFEST.len() as u64,
        profile: canonical_fixture_profile(),
        shape_hash: fixture_hash(b"shape", b"shape-hash"),
        shape: ModelShapeRepr {
            struct_size: std::mem::size_of::<ModelShapeRepr>(),
            layers: 3,
            hidden: 64,
            feed_forward: 128,
            query_heads: 8,
            kv_heads: 4,
            head_dim: 8,
            kv_elements: 32,
            rotary_dim: 8,
            rope_base_bits: 0x42c8_0000,
            epsilon_bits: 0x3586_37bd,
            context: 256,
            vocabulary: 4096,
            recurrence_present: 1,
            recurrence_reserved: 0,
            gdp: [0; 4],
            recurrence_state: 16,
            recurrence_key_heads: 2,
            recurrence_value_heads: 2,
            recurrence_conv_kernel: 3,
            recurrence_full_attention_interval: 2,
            moe: crate::plugin::repr::MoeShapeRepr::NONE,
            stream: crate::plugin::repr::StreamShapeRepr::NONE,
            kv_layout: crate::plugin::repr::KvLayoutRepr::NONE,
            suppressed: crate::plugin::repr::SuppressedTokensRepr::NONE,
        },
        pinned_model_hash: fixture_hash(b"model", b"model-hash"),
        pinned_processors_hash: fixture_hash(b"processors", b"processors-hash"),
        pinned_configuration_hash: fixture_hash(b"configuration", b"configuration-hash"),
        snapshot_hash: fixture_hash(b"snapshot", b"snapshot-hash"),
    }
}

/// **The profile name a fixture load is a vision tower by** (ABI 38): a load whose snapshot names
/// it seals a tower model, whose seats take image windows' rows; every other load seals a text
/// model, which takes image rows. The manifest, arena and shape are the canonical ones.
pub const FIXTURE_TOWER_PROFILE: &str = "vision-tower-v1";

/// [`canonical_fixture_snapshot`] under [`FIXTURE_TOWER_PROFILE`]: what a host loads to seal a
/// fixture vision tower (ABI 38).
#[must_use]
pub fn fixture_tower_snapshot() -> ModelSnapshotRepr {
    let mut snapshot = canonical_fixture_snapshot();
    let mut name = [0_u8; 32];
    for (slot, byte) in name.iter_mut().zip(FIXTURE_TOWER_PROFILE.bytes()) {
        *slot = byte;
    }
    snapshot.profile.name = name;
    snapshot.profile.name_len = FIXTURE_TOWER_PROFILE.len() as u32;
    snapshot
}

/// The admitted workspace policy used by the canonical fixture.
#[must_use]
pub fn canonical_fixture_policy() -> WorkspacePolicyRepr {
    WorkspacePolicyRepr {
        struct_size: std::mem::size_of::<WorkspacePolicyRepr>(),
        pool_kind: WorkspacePolicyRepr::POOL_POSITIONS,
        pool_reserved: 0,
        pool_value: 7,
        weights_on_card_kind: WorkspacePolicyRepr::WEIGHTS_AT_MOST,
        weights_on_card_value: 5,
        kv_in_host: 1,
        seats: 2,
        seats_reserved: 0,
        selected_context: 256,
        prefill_chunk_tokens: 32,
    }
}

fn fixture_hash(bytes: &[u8], domain: &[u8]) -> ContentHashRepr {
    let mut schema_name = [0_u8; ContentHashRepr::SCHEMA_NAME_CAPACITY];
    for (slot, byte) in schema_name.iter_mut().zip(domain) {
        *slot = *byte;
    }
    ContentHashRepr {
        digest: sha2::Sha256::digest(bytes).into(),
        schema_name,
        schema_version: 1,
        schema_name_len: domain.len() as u32,
    }
}

fn parse_fixture_manifest(bytes: &[u8]) -> Option<(u64, u64, ContentHashRepr)> {
    if bytes != CANONICAL_MANIFEST {
        return None;
    }
    Some((
        0,
        FIXTURE_ARENA_BYTES as u64,
        fixture_hash(b"ABCDEFGH", b"tentaforge-model-span"),
    ))
}

#[derive(Debug)]
struct ModelRecord {
    device: DeviceHandle,
    context: SecurityEnvelope,
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    released: bool,
    /// Its place in sealing order, which is what [`resident_model_salt`] mixes into its rows.
    ordinal: u32,
}

#[derive(Debug, Clone, Copy)]
struct WorkspaceRecord {
    device: DeviceHandle,
    context: SecurityEnvelope,
    model: Option<ModelHandle>,
    policy: WorkspacePolicyRepr,
    attached: bool,
    released: bool,
    /// Opened by `begin_graph_load` (ADR-0045): no decoder word answers on it.
    graph: bool,
}

/// Resource counters exposed by the fixture for conformance tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ModelResourceSnapshot {
    pub devices: usize,
    pub sessions: usize,
    pub loading_sessions: usize,
    pub poisoned_sessions: usize,
    pub sealed_sessions: usize,
    pub aborted_sessions: usize,
    pub models: usize,
    pub released_models: usize,
    pub manifest_capacity: usize,
    pub arena_capacity: usize,
    pub range_records: usize,
    /// Live workspace records, of every backend.
    pub workspaces: usize,
    /// Live seat records, of every workspace.
    pub seats: usize,
    /// Live `(model, workspace)` associations `bind_model` recorded, of every executable.
    pub model_bindings: usize,
    /// Live backends, of every incarnation: what `create` opened and `destroy` has not taken away.
    pub backends: usize,
    /// Live device allocations: what `alloc` handed out and `free` has not taken back.
    pub allocations: usize,
    /// Live executable regions: what `compile_region` handed out and `unload_region` has not taken
    /// back.
    pub executables: usize,
}

impl FixtureState {
    fn new() -> Self {
        let world = ConformanceWorld::fixed();
        Self {
            behaviour: Behaviour::conforming(),
            generation: 0,
            next_raw: 1,
            graph_tickets: BTreeMap::new(),
            backends: BTreeSet::new(),
            devices: BTreeMap::new(),
            device_backend: BTreeMap::new(),
            executables: BTreeSet::new(),
            first_intent: None,
            first_digest: ContentHashRepr::ZERO,
            leases: vec![77, 78],
            arena: BTreeMap::new(),
            callbacks: BTreeMap::new(),
            model_loads: BTreeMap::new(),
            models: BTreeMap::new(),
            workspaces: BTreeMap::new(),
            seats: BTreeMap::new(),
            parked: BTreeMap::new(),
            model_bindings: BTreeMap::new(),
            prefix_budgets: BTreeMap::new(),
            occupancy: BTreeMap::new(),
            drafters: BTreeMap::new(),
            towers: BTreeMap::new(),
            shares: BTreeMap::new(),
            snapshot_budgets: BTreeMap::new(),
            acquired_seats: BTreeSet::new(),
            last_refusal: None,
            staged_exports: BTreeMap::new(),
            pending_imports: BTreeMap::new(),
            pending_seat_imports: BTreeMap::new(),
            transfer_regions: BTreeMap::new(),
            lent_regions: BTreeMap::new(),
            staged_side_rows: BTreeMap::new(),
            speech_seats: BTreeMap::new(),
            staged_behind: BTreeMap::new(),
            next_transfer_region: 0,
            transfers: BTreeMap::new(),
            import_chains: BTreeMap::new(),
            bound_outputs: BTreeMap::new(),
            batched_log: Vec::new(),
            commit_log: Vec::new(),
            prefill_log: Vec::new(),
            chunk_run_log: Vec::new(),
            held_chunk_run: None,
            greedy_log: Vec::new(),
            cross: BTreeMap::new(),
            encode_log: Vec::new(),
            async_tickets: BTreeMap::new(),
            chained_picks: BTreeMap::new(),
            batched_tickets: 0,
            batched_tickets_fail_with: None,
            sealed_models: 0,
            store_incarnations: world.durable_incarnations.to_vec(),
            // Deliberately different from the store's: the check is that the answer follows the
            // store and not this.
            config_incarnations: vec![1, 2, 3],
        }
    }

    fn handle(&mut self) -> (u64, u64) {
        let raw = self.next_raw;
        self.next_raw = self.next_raw.saturating_add(1);
        (raw, self.generation)
    }
}

fn state() -> MutexGuard<'static, FixtureState> {
    static STATE: OnceLock<Mutex<FixtureState>> = OnceLock::new();
    let cell = STATE.get_or_init(|| Mutex::new(FixtureState::new()));
    match cell.lock() {
        Ok(guard) => guard,
        // A poisoned fixture is a test that panicked on purpose while holding the lock. The state
        // is still readable and the next test resets it, so recovering is right here and would not
        // be right in a library.
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// The lock a test takes before configuring the global plugin.
///
/// Two tests configuring one global at once would each see the other's plugin. This is the same
/// serialisation a C library's tests need, for the same reason.
pub fn behaviour_lock() -> MutexGuard<'static, ()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    let cell = LOCK.get_or_init(|| Mutex::new(()));
    match cell.lock() {
        Ok(guard) => guard,
        Err(poisoned) => poisoned.into_inner(),
    }
}

/// Configures the plugin and clears everything it remembers.
pub fn configure(behaviour: Behaviour) {
    let mut state = state();
    *state = FixtureState::new();
    state.behaviour = behaviour;
}

/// What the plugin is doing now.
#[must_use]
pub fn behaviour() -> Behaviour {
    state().behaviour
}

/// Tells the plugin to refuse `function` from now on, and changes nothing else.
///
/// [`configure`] clears everything the fixture holds, which a caller that has already loaded a
/// model into it cannot do: a witness for a refusal *after* a successful load needs the one flag
/// moved and the models, workspaces and allocations left standing.
pub fn refuse_only(function: Option<GroupFunction>) {
    let mut state = state();
    state.behaviour.refuse_function = function;
    state.behaviour.refuse_status = None;
    state.behaviour.refuse_after = 0;
    state.behaviour.lost_with_the_refusal = false;
    state.behaviour.lost = false;
}

/// Makes `get_refusal_reason` (ABI 42) answer a record the host must fence (see
/// [`Behaviour::refusal_record_malformed`]), changing nothing else; zero restores the real answer.
pub fn force_refusal_record_malformed(kind: u32) {
    state().behaviour.refusal_record_malformed = kind;
}

/// Records `code` and `detail` as the last refusal the fixture made (ABI 42), as a refused word
/// would have; `None` clears it.
pub fn set_last_refusal(refusal: Option<(u32, &str)>) {
    state().last_refusal = refusal.map(|(code, detail)| (code, detail.to_owned()));
}

/// Makes `acquire_seat` (ABI 41) answer the pool `code` with nothing taken from now on (zero: the
/// real answer), changing nothing else, so a workspace already loaded stays standing.
pub fn force_seat_pool_exhausted(code: u32) {
    state().behaviour.seat_pool_exhausted = code;
}

/// Makes the completing window of every `import_seat` (ABI 49) answer `code` with nothing taken,
/// or, with zero, take the pools again; the rest of what the fixture holds is kept.
pub fn force_seat_image_pool_dry(code: u32) {
    state().behaviour.seat_image_pool_dry = code;
}

/// Makes `get_transfer_async_limits` (ABI 60) answer no import windows from now on (`true`: whole imports only), or the
/// fixture's two again; the rest of what the fixture holds is kept.
pub fn force_transfer_imports_whole(whole: bool) {
    state().behaviour.transfer_imports_whole = whole;
}

/// Makes `get_transfer_async_limits` answer `bytes` as its alignment from now on and `register_region` hold a region's
/// address and length to it (zero: the fixture's 4 KiB again); the rest of what the fixture holds is kept.
pub fn force_transfer_alignment(bytes: u64) {
    state().behaviour.transfer_alignment = bytes;
}

/// The alignment the fixture's transfers state now.
fn fixture_transfer_alignment() -> u64 {
    match state().behaviour.transfer_alignment {
        0 => 4096,
        bytes => bytes,
    }
}

/// Makes `collect_transfer` (ABI 54) answer `INVALID` with the out-of-order record for every ticket from now on
/// ([`Behaviour::transfer_collect_out_of_order`]); the moves the fixture holds are kept, as a backend's are.
pub fn force_transfer_collect_out_of_order(out_of_order: bool) {
    state().behaviour.transfer_collect_out_of_order = out_of_order;
}

/// The record of a ticket the fixture holds no move under (group 44's contract).
fn name_unknown_ticket(state: &mut FixtureState, ticket: u64) {
    state.last_refusal = Some((
        crate::plugin::repr::RefusalReasonRepr::OTHER,
        format!("transfer-unknown-ticket: ticket={ticket}"),
    ));
}

/// Makes `poll_transfer` and `collect_transfer` (ABI 54) answer `INVALID` for every ticket from now on
/// ([`Behaviour::transfer_ticket_forgotten`]) and drop every move and import chain the fixture holds, as a backend that
/// lost them; `false` lets later moves be known again. The rest of what the fixture holds is kept.
pub fn force_transfer_ticket_forgotten(forgotten: bool) {
    let mut state = state();
    state.behaviour.transfer_ticket_forgotten = forgotten;
    if forgotten {
        // a backend that lost its moves holds nothing of them
        state.transfers.clear();
        state.import_chains.clear();
    }
}

/// Makes the refusal of [`Behaviour::refuse_function`] write no record from now on (`true`: a bare refusal), changing
/// nothing else.
pub fn force_refusal_without_record(bare: bool) {
    state().behaviour.refuse_without_record = bare;
}

/// [`refuse_only`] with `status`, for the model sealed `ordinal`-th alone where one is named
/// ([`Behaviour::refuse_only_ordinal`], TF-P02-121), changing nothing else.
pub fn refuse_model_with(function: GroupFunction, status: Status, ordinal: Option<u32>) {
    let mut state = state();
    state.behaviour.refuse_function = Some(function);
    state.behaviour.refuse_status = Some(status);
    state.behaviour.refuse_after = 0;
    state.behaviour.refuse_only_ordinal = ordinal;
}

/// [`refuse_only`], answering the first `answered` calls of `function` normally.
pub fn refuse_after(function: GroupFunction, answered: usize) {
    let mut state = state();
    state.behaviour.refuse_function = Some(function);
    state.behaviour.refuse_status = None;
    state.behaviour.refuse_after = answered;
}

/// Tells the plugin to write one word fewer than each row declares, and changes nothing else.
///
/// [`configure`] clears everything the fixture holds, which a witness for the row-recycling path
/// cannot do: showing that a short row exposes no word of the row *before* it needs that earlier
/// row to have been answered, handed back and still sitting in the caller's pool — all of which
/// happen on a model this fixture has already loaded.
pub fn write_short_rows_only(short: bool) {
    let mut state = state();
    state.behaviour.step_rows_writes_a_short_row = short;
}

/// [`refuse_only`], with the status the refusal answers rather than [`Status::BUSY`].
pub fn refuse_only_with(function: GroupFunction, status: Status) {
    let mut state = state();
    state.behaviour.refuse_function = Some(function);
    state.behaviour.refuse_status = Some(status);
    state.behaviour.refuse_after = 0;
}

/// [`refuse_only_with`], and the device lost with the refusal: from it on `get_seat_capacity` answers `DEVICE_LOST`
/// (a tensor group fenced inside a call that answered `PARTIAL`). [`refuse_only`] restores the device.
pub fn refuse_and_lose_with(function: GroupFunction, status: Status) {
    refuse_only_with(function, status);
    state().behaviour.lost_with_the_refusal = true;
}

/// Returns lifecycle and backing-storage counters without exposing fixture internals.
#[must_use]
pub fn model_resource_snapshot() -> ModelResourceSnapshot {
    let state = state();
    let mut snapshot = ModelResourceSnapshot {
        devices: state.devices.len(),
        sessions: state.model_loads.len(),
        models: state.models.len(),
        workspaces: state.workspaces.len(),
        seats: state.seats.len(),
        model_bindings: state.model_bindings.len(),
        backends: state.backends.len(),
        allocations: state.arena.len(),
        executables: state.executables.len(),
        ..ModelResourceSnapshot::default()
    };
    for session in state.model_loads.values() {
        match session.state {
            ModelLoadState::Loading => snapshot.loading_sessions += 1,
            ModelLoadState::Poisoned => snapshot.poisoned_sessions += 1,
            ModelLoadState::Sealed => snapshot.sealed_sessions += 1,
            ModelLoadState::Aborted => snapshot.aborted_sessions += 1,
        }
        snapshot.manifest_capacity += session.manifest.as_ref().map_or(0, Vec::capacity);
        snapshot.arena_capacity += session.arena.as_ref().map_or(0, Vec::capacity);
        snapshot.range_records += session.written.len();
    }
    snapshot.released_models = state.models.values().filter(|model| model.released).count();
    snapshot
}

#[cfg(test)]
pub fn model_load_inputs(
    load: ModelLoadHandle,
) -> Option<(ModelSnapshotRepr, WorkspacePolicyRepr)> {
    let state = state();
    state
        .model_loads
        .get(&(load.0.raw, load.0.generation))
        .map(|session| (session.snapshot, session.policy))
}

// ---- core -------------------------------------------------------------------------------------

extern "C" fn create(info: *const BackendCreateInfo, out: *mut BackendHandle) -> Status {
    ffi::guard(|| {
        if !valid_output(out) {
            return Status::INVALID;
        }
        let info = match ffi::read_in_within_call(GroupFunction::Create, info) {
            Ok(info) => info,
            Err(_) => return Status::INVALID,
        };
        let mut state = state();
        // **A second backend joins the live incarnation; it never re-stamps it.** A create naming
        // another generation while a backend is live would fence every handle the first one issued,
        // so it is refused exactly as a second create was before several could be live.
        if !state.backends.is_empty() && u64::from(info.generation) != state.generation {
            return Status::BUSY;
        }
        if state.behaviour.panic_on_create {
            panic!("the fixture was told to panic in create");
        }
        if state.behaviour.answer_without_writing {
            return Status::OK;
        }
        if state.backends.is_empty() {
            state.generation = u64::from(info.generation);
        }
        let (raw, generation) = state.handle();
        let backend = BackendHandle::new(raw, generation);
        state.backends.insert((raw, generation));
        drop(state);
        match ffi::write_out_within_call(GroupFunction::Create, out, backend) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn destroy(backend: BackendHandle) -> Status {
    ffi::guard(|| {
        let mut state = state();
        if backend.is_null() {
            return Status::INVALID;
        }
        if !state
            .backends
            .contains(&(backend.0.raw, backend.0.generation))
        {
            return if backend.generation() != state.generation {
                Status::STALE_GENERATION
            } else {
                Status::INVALID
            };
        }
        // Only what this backend opened is its own: another live backend's devices, loads and
        // models neither hold this one up nor go with it.
        let owned: BTreeSet<DeviceHandle> = state
            .devices
            .values()
            .filter(|record| record.backend == backend)
            .map(|record| record.handle)
            .collect();
        let has_live_load = state.model_loads.values().any(|session| {
            owned.contains(&session.device)
                && matches!(
                    session.state,
                    ModelLoadState::Loading | ModelLoadState::Sealed
                )
        });
        let has_live_model = state
            .models
            .values()
            .any(|model| owned.contains(&model.device) && !model.released);
        // **Every device this backend has ever opened, not only the ones still open.** A callback
        // is registered and retired independently of `close_device` — unlike a workspace, which
        // `close_device` already clears when its device closes (see `close_device`'s own cleanup)
        // — so a callback registered before the device closed still has to hold this destroy up
        // after it. `owned` above would already be empty by then, since the hosting adapter
        // refuses `destroy` with an open device and `close_device` removes it from `devices`.
        let ever_owned: BTreeSet<DeviceHandle> = state
            .device_backend
            .iter()
            .filter(|(_, opened_by)| **opened_by == backend)
            .map(|(&(raw, generation), _)| DeviceHandle::new(raw, generation))
            .collect();
        let has_live_callback = state
            .callbacks
            .keys()
            .any(|device| ever_owned.contains(device));
        if has_live_load || has_live_model || has_live_callback {
            return Status::BUSY;
        }
        state.devices.retain(|_, record| record.backend != backend);
        state
            .model_loads
            .retain(|_, session| !owned.contains(&session.device));
        state
            .models
            .retain(|_, model| !owned.contains(&model.device));
        state
            .device_backend
            .retain(|_, opened_by| *opened_by != backend);
        state
            .backends
            .remove(&(backend.0.raw, backend.0.generation));
        Status::OK
    })
}

extern "C" fn probe(_backend: BackendHandle, out: *mut DeviceListRepr) -> Status {
    ffi::guard(|| {
        let list = DeviceListRepr {
            devices: SliceRepr::empty(),
        };
        match ffi::write_out_within_call(GroupFunction::Probe, out, list) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn free_device_list(_backend: BackendHandle, _list: DeviceListRepr) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn get_descriptor(_device: DeviceHandle, out: *mut DeviceEntryRepr) -> Status {
    ffi::guard(|| {
        let mut kind = [0_u8; 32];
        let name = b"fixture-plugin";
        if let Some(slot) = kind.get_mut(..name.len()) {
            slot.copy_from_slice(name);
        }
        let entry = DeviceEntryRepr {
            physical_device: ConformanceWorld::fixed().physical_device,
            adapter_instance: 1,
            adapter_path_kind: kind,
            adapter_path_kind_len: name.len() as u32,
            adapter_path_version: 1,
        };
        match ffi::write_out_within_call(GroupFunction::GetDescriptor, out, entry) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_capabilities(_device: DeviceHandle, out: *mut CapabilityBlobRepr) -> Status {
    ffi::guard(|| {
        let predicates = {
            let behaviour = &state().behaviour;
            let mut predicates = ConformanceWorld::fixed().expected_predicates;
            if behaviour.encode_without_mean {
                predicates &= !crate::plugin::groups::CapabilityPredicate::ModelEncodeMean.mask();
            }
            if behaviour.soft_cap_absent {
                predicates &= !crate::plugin::groups::CapabilityPredicate::SampledSoftCap.mask();
            }
            predicates
        };
        let mut blob = CapabilityBlobRepr {
            struct_size: std::mem::size_of::<CapabilityBlobRepr>(),
            predicates: 0,
            predicates_high: 0,
            compliance_scopes: ConformanceWorld::fixed().expected_scopes,
            reserved: 0,
        };
        blob.set_predicate_bits(predicates);
        match ffi::write_out_within_call(GroupFunction::GetCapabilities, out, blob) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn open_device(
    backend: BackendHandle,
    _physical: u64,
    security: *const SecurityEnvelope,
    out: *mut DeviceHandle,
) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::OpenDevice) {
            return status;
        }
        let envelope = match ffi::read_in_within_call(GroupFunction::OpenDevice, security) {
            Ok(envelope) => envelope,
            Err(_) => return Status::INVALID,
        };
        if !valid_output(out) {
            return Status::INVALID;
        }
        let mut state = state();
        if backend.is_null() {
            return Status::INVALID;
        }
        if !state
            .backends
            .contains(&(backend.0.raw, backend.0.generation))
        {
            return if backend.generation() != state.generation {
                Status::STALE_GENERATION
            } else {
                Status::INVALID
            };
        }
        let (raw, generation) = state.handle();
        let device = DeviceHandle::new(raw, generation);
        state.devices.insert(
            (raw, generation),
            FixtureDevice {
                handle: device,
                backend,
                security: envelope,
                closing: false,
                source_parent: None,
            },
        );
        state.device_backend.insert((raw, generation), backend);
        drop(state);
        match ffi::write_out_within_call(GroupFunction::OpenDevice, out, device) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn close_device(device: DeviceHandle) -> Status {
    ffi::guard(|| {
        let mut state = state();
        let key = (device.0.raw, device.0.generation);
        let Some(record) = state.devices.get(&key) else {
            return Status::INVALID;
        };
        if record.handle != device {
            return Status::STALE_GENERATION;
        }
        let protected = state.model_loads.values().any(|session| {
            (session.device == device
                || session
                    .stages
                    .as_ref()
                    .is_some_and(|stages| stages.iter().any(|(held, _)| *held == device)))
                && (session.state == ModelLoadState::Loading
                    || (session.state == ModelLoadState::Sealed
                        && session.model.is_some_and(|model| {
                            state
                                .models
                                .get(&(model.0.raw, model.0.generation))
                                .is_none_or(|record| !record.released)
                        })))
        }) || state
            .models
            .values()
            .any(|model| model.device == device && !model.released);
        if protected {
            if let Some(record) = state.devices.get_mut(&key) {
                record.closing = true;
            }
            return Status::DENIED;
        }
        state.devices.remove(&key);
        state
            .model_loads
            .retain(|_, session| session.device != device);
        state.models.retain(|_, model| model.device != device);
        // **Every workspace this device held, and everything keyed off one of them.** A seat, a
        // parked prefix, and the `(model, workspace)` pair a `bind_model` recorded all outlive the
        // workspace record itself unless they are cleared here too: left behind, they answered a
        // later workspace that reused the same raw numbers — `FixtureState::handle` counts every
        // kind of record from one incarnation-wide `next_raw` — as if this device's own requests,
        // seats and bindings were still theirs.
        let closing_workspaces: BTreeSet<(u64, u64)> = state
            .workspaces
            .iter()
            .filter(|(_, workspace)| workspace.device == device)
            .map(|(key, _)| *key)
            .collect();
        state
            .workspaces
            .retain(|key, _| !closing_workspaces.contains(key));
        state
            .seats
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        state
            .parked
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        state.model_bindings.retain(|_, (_, workspace)| {
            !closing_workspaces.contains(&(workspace.0.raw, workspace.0.generation))
        });
        state
            .prefix_budgets
            .retain(|key, _| !closing_workspaces.contains(key));
        state
            .snapshot_budgets
            .retain(|key, _| !closing_workspaces.contains(key));
        state
            .acquired_seats
            .retain(|(raw, generation, _)| !closing_workspaces.contains(&(*raw, *generation)));
        state
            .staged_exports
            .retain(|key, _| !closing_workspaces.contains(key));
        state
            .pending_imports
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        state
            .pending_seat_imports
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        state
            .import_chains
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        state
            .occupancy
            .retain(|(raw, generation, _), _| !closing_workspaces.contains(&(*raw, *generation)));
        Status::OK
    })
}

fn model_context(
    context: *const ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<ModelLoadContextRepr, Status> {
    let value = ffi::read_in_within_call(function, context).map_err(|_| Status::INVALID)?;
    value.admit(function).map_err(|_| Status::INVALID)?;
    Ok(value)
}

fn valid_output<T>(pointer: *mut T) -> bool {
    !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
}

fn model_owned(state: &FixtureState, device: DeviceHandle, context: &ModelLoadContextRepr) -> bool {
    state
        .devices
        .get(&(device.0.raw, device.0.generation))
        .is_some_and(|record| {
            record.handle == device
                && !record.closing
                && context.device_incarnation == device.generation()
                && context.security == record.security
                && device.generation() == state.generation
        })
}

/// The endpoint this fixture device retains from its source-parent installation, if any.
pub fn installed_source_parent(
    device: DeviceHandle,
) -> Option<(
    crate::plugin::repr::SourceOperationContext,
    crate::plugin::repr::SourceParentEndpoint,
)> {
    let state = state();
    let original = state
        .devices
        .get(&(device.0.raw, device.0.generation))?
        .source_parent
        .as_ref()?;
    Some((
        original.installation,
        crate::plugin::repr::SourceParentEndpoint {
            struct_size: std::mem::size_of::<crate::plugin::repr::SourceParentEndpoint>(),
            revision: 1,
            reserved: 0,
            context: original.context.load(std::sync::atomic::Ordering::Acquire),
            callback: Some(original.callback),
        },
    ))
}

extern "C" fn install_source_parent(
    device: DeviceHandle,
    endpoint: *const crate::plugin::repr::SourceParentEndpoint,
    context: *const crate::plugin::repr::SourceOperationContext,
) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::InstallSourceParent) {
            return status;
        }
        let function = GroupFunction::InstallSourceParent;
        let endpoint = match ffi::read_in_within_call(function, endpoint) {
            Ok(endpoint) => endpoint,
            Err(_) => return Status::INVALID,
        };
        let context = match ffi::read_in_within_call(function, context) {
            Ok(context) => context,
            Err(_) => return Status::INVALID,
        };
        if endpoint.admit_for_installation(&context, function).is_err() {
            return Status::INVALID;
        }
        let Some(callback) = endpoint.callback else {
            return Status::INVALID;
        };
        let mut state = state();
        let Some(original) = state.devices.get_mut(&(device.0.raw, device.0.generation)) else {
            return Status::STALE_GENERATION;
        };
        if original.handle != device || original.closing {
            return Status::STALE_GENERATION;
        }
        if original.source_parent.is_some() {
            return Status::BUSY;
        }
        original.source_parent = Some(FixtureSourceParent {
            context: std::sync::atomic::AtomicPtr::new(endpoint.context),
            callback,
            installation: context,
        });
        Status::OK
    })
}

extern "C" fn get_model_load_capability(
    device: DeviceHandle,
    profile: *const ProfileRefRepr,
    source: *const crate::plugin::repr::SourceOperationContext,
    out: *mut ModelArtifactLoadCapabilityRepr,
) -> Status {
    ffi::guard(|| {
        let source = match ffi::read_in_within_call(GroupFunction::GetModelLoadCapability, source) {
            Ok(source) => source,
            Err(_) => return Status::INVALID,
        };
        if source
            .admit_operation(GroupFunction::GetModelLoadCapability)
            .is_err()
        {
            return Status::INVALID;
        }
        let profile = match ffi::read_in_within_call(GroupFunction::GetModelLoadCapability, profile)
        {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        let state = state();
        // The graph profiles this fixture implements: its own `fixture-graph` v1, unless it is
        // configured to implement only `onnx-graph` v1, and `onnx-graph` v1 (TF-P02-080 S3).
        let graph = (profile == canonical_fixture_graph_profile()
            && !state.behaviour.graph_onnx_only)
            || profile == crate::plugin::conformance::onnx_graph_profile();
        if profile.admit().is_err() || (profile != canonical_fixture_profile() && !graph) {
            return Status::INVALID;
        }
        if state
            .devices
            .get(&(device.0.raw, device.0.generation))
            .is_none_or(|record| record.handle != device)
        {
            return Status::STALE_GENERATION;
        }
        let capability = ModelArtifactLoadCapabilityRepr {
            struct_size: std::mem::size_of::<ModelArtifactLoadCapabilityRepr>(),
            profile,
            manifest_version: ModelArtifactLoadCapabilityRepr::MANIFEST_VERSION,
            // A graph's weights are plain `f32` initializers, and a weight encoding of `f32` is
            // fixed code 0 for a graph as for a decoder: tensor dtypes and weight encodings are
            // separate namespaces (ADR-0045 and the ADR-0012 amendment).
            supported_encodings: 1,
            supported_schedule_classes: 1,
            max_chunk_bytes: ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES,
            supported_registry_encodings: [0; 8],

            max_in_flight: FIXTURE_MAX_IN_FLIGHT,
            // The fixture chains greedy steps (ABI 44): two live tickets of that word a seat.
            max_in_flight_per_seat: 2,
        };
        match ffi::write_out_within_call(GroupFunction::GetModelLoadCapability, out, capability) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn begin_model_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    snapshot: *const ModelSnapshotRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut ModelLoadWorkspacePairRepr,
) -> Status {
    ffi::guard(|| {
        let context = match model_context(context, GroupFunction::BeginModelLoad) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let artifact = match ffi::read_in_within_call(GroupFunction::BeginModelLoad, artifact) {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        let snapshot = match ffi::read_in_within_call(GroupFunction::BeginModelLoad, snapshot) {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        let policy = match ffi::read_in_within_call(GroupFunction::BeginModelLoad, policy) {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        if snapshot.admit().is_err() || snapshot.shape.admit().is_err() || policy.admit().is_err() {
            return Status::INVALID;
        }
        let bytes = match ffi::read_artifact_bytes(GroupFunction::BeginModelLoad, &artifact) {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        let Some((_, arena_len, _)) = parse_fixture_manifest(bytes) else {
            return Status::INVALID;
        };
        if bytes.len() > 64 * 1024 * 1024 || artifact.hash != canonical_fixture_hash(bytes) {
            return Status::INVALID;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        let mut state = state();
        if !model_owned(&state, device, &context) || state.model_loads.len() >= MAX_MODEL_SESSIONS {
            return Status::DENIED;
        }
        if state.workspaces.len() >= MAX_MODEL_SESSIONS {
            return Status::DENIED;
        }
        let (raw, generation) = state.handle();
        let handle = ModelLoadHandle::new(raw, generation);
        let workspace_raw = raw;
        let workspace_generation = generation;
        let workspace = WorkspaceHandle::new(workspace_raw, workspace_generation);
        state.model_loads.insert(
            (raw, generation),
            ModelLoadSession {
                device,
                context: context.security,
                artifact_hash: artifact.hash,
                manifest: Some(bytes.to_vec()),
                arena: Some(vec![0; usize::try_from(arena_len).unwrap_or(0)]),
                written: BTreeMap::new(),
                tiers: None,
                directory: None,
                homes: None,
                stages: None,
                tensor: false,
                member: None,
                precision: None,
                state: ModelLoadState::Loading,
                model: None,
                snapshot,
                policy,
                workspace,
                onnx: None,
                shared_from: None,
            },
        );
        state.workspaces.insert(
            (workspace_raw, workspace_generation),
            WorkspaceRecord {
                device,
                context: context.security,
                model: None,
                policy,
                attached: false,
                released: false,
                graph: false,
            },
        );
        drop(state);
        let pair = ModelLoadWorkspacePairRepr {
            struct_size: std::mem::size_of::<ModelLoadWorkspacePairRepr>(),
            load: handle,
            workspace,
        };
        match ffi::write_out_within_call(GroupFunction::BeginModelLoad, out, pair) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn write_model_chunk(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    component: u32,
    offset: u64,
    source: SliceRepr<u8>,
    chunk_hash: ContentHashRepr,
) -> Status {
    ffi::guard(|| {
        let context = match model_context(context, GroupFunction::WriteModelChunk) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let live_generation = state.generation;
        let load_key = (load.0.raw, load.0.generation);
        let session_device = state
            .model_loads
            .get(&load_key)
            .map(|session| session.device);
        let device_valid = session_device.is_some_and(|device| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| record.handle == device)
        });
        let Some(session) = state.model_loads.get_mut(&load_key) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || !device_valid
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading {
            return Status::INVALID;
        }
        if source.len == 0 {
            poison_session(session);
            return Status::INVALID;
        }
        if source.len > ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize {
            poison_session(session);
            return Status::INVALID;
        }
        let Ok(start) = usize::try_from(offset) else {
            poison_session(session);
            return Status::INVALID;
        };
        let Some(end) = start.checked_add(source.len) else {
            poison_session(session);
            return Status::INVALID;
        };
        let Some(arena) = session.arena.as_ref() else {
            return Status::INVALID;
        };
        if end > arena.len() {
            poison_session(session);
            return Status::INVALID;
        }
        let result = ffi::with_slice_bounded(
            GroupFunction::WriteModelChunk,
            source,
            ModelArtifactLoadCapabilityRepr::MAX_MODEL_CHUNK_BYTES as usize,
            |bytes| {
                let Some(session) = state.model_loads.get_mut(&load_key) else {
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                };
                // An `onnx-graph` load's writes carry the ADR-0035 node over their own leaves; the
                // fixture's other loads carry its flat chunk hash.
                let expected = if session.onnx.is_some() {
                    onnx_write_hash(bytes)
                } else {
                    Some(fixture_hash(bytes, b"tentaforge-model-chunk"))
                };
                if component != 0 || expected != Some(chunk_hash) {
                    poison_session(session);
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                }
                if let Some((len, hash)) = session.written.get(&offset).copied() {
                    let Some(arena) = session.arena.as_ref() else {
                        return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                            function: GroupFunction::WriteModelChunk,
                        });
                    };
                    if len == bytes.len() as u64
                        && hash == chunk_hash
                        && arena.get(start..end) == Some(bytes)
                    {
                        return Ok(());
                    }
                    poison_session(session);
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                }
                let Some(incoming_end) = offset.checked_add(bytes.len() as u64) else {
                    poison_session(session);
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                };
                if session.written.iter().any(|(at, (len, _))| {
                    at.checked_add(*len)
                        .is_some_and(|end| offset < end && *at < incoming_end)
                }) {
                    poison_session(session);
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                }
                let Some(arena) = session.arena.as_mut() else {
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                };
                let Some(destination) = arena.get_mut(start..end) else {
                    poison_session(session);
                    return Err(crate::plugin::error::PluginRefusal::MalformedBuffer {
                        function: GroupFunction::WriteModelChunk,
                    });
                };
                destination.copy_from_slice(bytes);
                session
                    .written
                    .insert(offset, (bytes.len() as u64, chunk_hash));
                Ok(())
            },
        );
        if result.is_err() {
            if let Some(session) = state.model_loads.get_mut(&load_key)
                && session.state == ModelLoadState::Loading
            {
                poison_session(session);
            }
            Status::INVALID
        } else {
            Status::OK
        }
    })
}

extern "C" fn seal_model(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut ModelHandle,
) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::SealModel) {
            return status;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        let context = match model_context(context, GroupFunction::SealModel) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let generation = state.generation;
        let load_key = (load.0.raw, load.0.generation);
        let session_device = state
            .model_loads
            .get(&load_key)
            .map(|session| session.device);
        let Some((workspace_device, workspace_context, workspace_released, _workspace_model)) =
            state
                .workspaces
                .get(&(workspace.0.raw, workspace.0.generation))
                .map(|record| (record.device, record.context, record.released, record.model))
        else {
            return Status::INVALID;
        };
        if workspace.generation() != generation
            || workspace_device != session_device.unwrap_or(DeviceHandle::NULL)
            || workspace_context != context.security
            || workspace_released
        {
            return Status::DENIED;
        }
        let device_valid = session_device.is_some_and(|device| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| record.handle == device)
        });
        let released_model = state
            .model_loads
            .get(&load_key)
            .and_then(|session| session.model)
            .is_some_and(|model| {
                state
                    .models
                    .get(&(model.0.raw, model.0.generation))
                    .is_some_and(|record| record.released)
            });
        let Some(session) = state.model_loads.get(&load_key) else {
            return Status::INVALID;
        };
        if load.generation() != generation
            || !device_valid
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state == ModelLoadState::Sealed {
            if released_model {
                return Status::ALREADY_RELEASED;
            }
            let Some(model) = session.model else {
                return Status::INVALID;
            };
            return ffi::write_out_within_call(GroupFunction::SealModel, out, model)
                .map_or(Status::INVALID, |_| Status::OK);
        }
        if session.state != ModelLoadState::Loading {
            return Status::INVALID;
        }
        if session.workspace != workspace {
            return Status::INVALID;
        }
        if session.snapshot.admit().is_err()
            || session.snapshot.shape.admit().is_err()
            || session.policy.admit().is_err()
        {
            return Status::INVALID;
        }
        if state.models.len() >= MAX_MODELS {
            return Status::DENIED;
        }
        let (device, session_context) = {
            let Some(session) = state.model_loads.get_mut(&load_key) else {
                return Status::INVALID;
            };
            if let Some(onnx) = session.onnx.as_ref() {
                let holds = session.arena.as_ref().is_some_and(|arena| {
                    onnx_arena_holds_its_weights(onnx, &session.written, arena)
                });
                if !holds {
                    poison_session(session);
                    return Status::INVALID;
                }
            } else {
                let Some(manifest) = session.manifest.as_ref() else {
                    return Status::INVALID;
                };
                if session.artifact_hash != canonical_fixture_hash(manifest) {
                    poison_session(session);
                    return Status::INVALID;
                }
                let Some((_, expected_len, expected_hash)) = parse_fixture_manifest(manifest)
                else {
                    poison_session(session);
                    return Status::INVALID;
                };
                let mut cursor = 0_u64;
                for (offset, (len, _)) in &session.written {
                    if *offset != cursor {
                        poison_session(session);
                        return Status::INVALID;
                    }
                    let Some(next_cursor) = cursor.checked_add(*len) else {
                        poison_session(session);
                        return Status::INVALID;
                    };
                    cursor = next_cursor;
                }
                let Some(arena) = session.arena.as_ref() else {
                    return Status::INVALID;
                };
                if cursor != expected_len
                    || fixture_hash(arena, b"tentaforge-model-span") != expected_hash
                {
                    poison_session(session);
                    return Status::INVALID;
                }
            }
            let device = session.device;
            let session_context = session.context;
            session.state = ModelLoadState::Sealed;
            (device, session_context)
        };
        let (raw, generation) = state.handle();
        let model = ModelHandle::new(raw, generation);
        if let Some(session) = state.model_loads.get_mut(&load_key) {
            session.model = Some(model);
        } else {
            return Status::DENIED;
        }
        let ordinal = state.sealed_models;
        state.sealed_models = state.sealed_models.saturating_add(1);
        state.models.insert(
            (raw, generation),
            ModelRecord {
                device,
                context: session_context,
                load,
                workspace,
                released: false,
                ordinal,
            },
        );
        if let Some(record) = state
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            record.model = Some(model);
        }
        match ffi::write_out_within_call(GroupFunction::SealModel, out, model) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn abort_model_load(
    load: ModelLoadHandle,
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    ffi::guard(|| {
        let context = match model_context(context, GroupFunction::AbortModelLoad) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let generation = state.generation;
        let load_key = (load.0.raw, load.0.generation);
        let session_device = state
            .model_loads
            .get(&load_key)
            .map(|session| session.device);
        let Some(graph) = state
            .model_loads
            .get(&load_key)
            .and_then(|session| {
                state
                    .workspaces
                    .get(&(session.workspace.0.raw, session.workspace.0.generation))
            })
            .map(|record| record.graph)
        else {
            return Status::INVALID;
        };
        let device_valid = session_device.is_some_and(|device| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| record.handle == device)
        });
        let Some((workspace_device, workspace_context, workspace_released, workspace_model)) =
            state
                .workspaces
                .get(&(workspace.0.raw, workspace.0.generation))
                .map(|record| (record.device, record.context, record.released, record.model))
        else {
            return Status::INVALID;
        };
        let Some(session) = state.model_loads.get_mut(&load_key) else {
            return Status::INVALID;
        };
        if load.generation() != generation
            || !device_valid
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
            || workspace_device != session.device
            || workspace_context != context.security
            || (graph && session.workspace != workspace)
            || workspace_model.is_some()
        {
            return Status::DENIED;
        }
        if session.state == ModelLoadState::Aborted && (graph || !workspace_released) {
            return Status::OK;
        }
        if workspace_released {
            return Status::DENIED;
        }
        if session.state == ModelLoadState::Poisoned {
            session.state = ModelLoadState::Aborted;
            if graph
                && let Some(record) = state
                    .workspaces
                    .get_mut(&(workspace.0.raw, workspace.0.generation))
            {
                record.released = true;
            }
            return Status::OK;
        }
        if session.state == ModelLoadState::Sealed {
            return Status::INVALID;
        }
        session.manifest = None;
        session.arena = None;
        session.written.clear();
        session.state = ModelLoadState::Aborted;
        if graph
            && let Some(record) = state
                .workspaces
                .get_mut(&(workspace.0.raw, workspace.0.generation))
        {
            record.released = true;
        }
        Status::OK
    })
}

fn poison_session(session: &mut ModelLoadSession) {
    session.manifest = None;
    session.arena = None;
    session.written.clear();
    session.state = ModelLoadState::Poisoned;
}

extern "C" fn release_model(model: ModelHandle, context: *const ModelLoadContextRepr) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::ReleaseModel) {
            return status;
        }
        let context = match model_context(context, GroupFunction::ReleaseModel) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let generation = state.generation;
        let model_key = (model.0.raw, model.0.generation);
        let initial_workspace = state.models.get(&model_key).map(|record| record.workspace);
        if initial_workspace.is_some_and(|workspace| {
            !state
                .workspaces
                .contains_key(&(workspace.0.raw, workspace.0.generation))
        }) {
            return Status::DENIED;
        }
        if state.workspaces.values().any(|workspace| {
            workspace.attached && workspace.model == Some(model) && !workspace.released
        }) {
            return Status::BUSY;
        }
        // **A drafter lent to a target is not released under it** (as NVIDIA's `release_model` answers `DrafterLent`):
        // the host detaches it first, or releases the target first. A target whose workspace is gone or released lends
        // nothing (the fixture's state outlives a host, and a handle is issued again)
        // (answered after the handle's own checks below, so a wrong context is still `DENIED`)
        let lent = state.drafters.iter().any(|(target, (lent, _))| {
            *lent == model
                && state
                    .workspaces
                    .get(target)
                    .is_some_and(|workspace| !workspace.released)
        });
        let model_device = state.models.get(&model_key).map(|record| record.device);
        let device_valid = model_device.is_some_and(|device| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| record.handle == device)
        });
        let load_key = {
            let Some(record) = state.models.get_mut(&model_key) else {
                return Status::INVALID;
            };
            if model.generation() != generation
                || !device_valid
                || record.context != context.security
                || record.device.generation() != context.device_incarnation
            {
                return Status::DENIED;
            }
            if record.device.generation() != context.device_incarnation {
                return Status::DENIED;
            }
            if record.released {
                return Status::ALREADY_RELEASED;
            }
            if lent {
                return Status::BUSY;
            }
            record.released = true;
            (
                (record.load.0.raw, record.load.0.generation),
                (record.workspace.0.raw, record.workspace.0.generation),
            )
        };
        let (load_key, workspace_key) = load_key;
        if let Some(session) = state.model_loads.get_mut(&load_key) {
            session.manifest = None;
            session.arena = None;
            session.written.clear();
        }
        // A released model is paired with nothing any more, as text or as tower (ABI 38).
        state
            .towers
            .retain(|text, (tower_model, _)| *text != workspace_key && *tower_model != model);
        // and a released target lends no drafter any more (ABI 20)
        state.drafters.remove(&workspace_key);
        Status::OK
    })
}

extern "C" fn attach_workspace(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    policy: *const WorkspacePolicyRepr,
    out: *mut WorkspaceHandle,
) -> Status {
    ffi::guard(|| {
        let context = match model_context(context, GroupFunction::AttachWorkspace) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let policy = match ffi::read_in_within_call(GroupFunction::AttachWorkspace, policy) {
            Ok(v) => v,
            Err(_) => return Status::INVALID,
        };
        if policy.admit_for(GroupFunction::AttachWorkspace).is_err() || !valid_output(out) {
            return Status::INVALID;
        }
        let mut state = state();
        let model_key = (model.0.raw, model.0.generation);
        let Some((record_device, record_context, record_released, record_workspace)) =
            state.models.get(&model_key).map(|record| {
                (
                    record.device,
                    record.context,
                    record.released,
                    record.workspace,
                )
            })
        else {
            return Status::INVALID;
        };
        // A graph has exactly the one workspace its load opened (ADR-0045): the second line
        // behind the host's own refusal.
        if state
            .workspaces
            .get(&(record_workspace.0.raw, record_workspace.0.generation))
            .is_some_and(|record| record.graph)
        {
            return Status::UNSUPPORTED;
        }
        if model.generation() != state.generation
            || record_context != context.security
            || record_device.generation() != context.device_incarnation
            || record_released
            || state.workspaces.len() >= MAX_MODEL_SESSIONS
        {
            return Status::DENIED;
        }
        let (raw, generation) = state.handle();
        let workspace = WorkspaceHandle::new(raw, generation);
        state.workspaces.insert(
            (raw, generation),
            WorkspaceRecord {
                device: record_device,
                context: context.security,
                model: Some(model),
                policy,
                attached: true,
                released: false,
                graph: false,
            },
        );
        match ffi::write_out_within_call(GroupFunction::AttachWorkspace, out, workspace) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_workspace_capacity(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
    out: *mut WorkspaceCapacityRepr,
) -> Status {
    ffi::guard(|| {
        if !valid_output(out) {
            return Status::INVALID;
        }
        let context = match model_context(context, GroupFunction::GetWorkspaceCapacity) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let state = state();
        let Some(record) = state
            .workspaces
            .get(&(workspace.0.raw, workspace.0.generation))
        else {
            return Status::INVALID;
        };
        if record.graph {
            return Status::UNSUPPORTED;
        }
        if workspace.generation() != state.generation
            || record.context != context.security
            || record.device.generation() != context.device_incarnation
            || record.model.is_none()
            || record.released
        {
            return Status::DENIED;
        }
        let capacity = WorkspaceCapacityRepr {
            struct_size: std::mem::size_of::<WorkspaceCapacityRepr>(),
            served_window: record.policy.selected_context,
            seats: record.policy.seats,
            seats_reserved: 0,
            admission_padding: SYNTHETIC_CAPACITY_ADMISSION_PADDING,
            pool_blocks: SYNTHETIC_CAPACITY_POOL_BLOCKS,
        };
        match ffi::write_out_within_call(GroupFunction::GetWorkspaceCapacity, out, capacity) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn release_workspace(
    workspace: WorkspaceHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    ffi::guard(|| {
        let context = match model_context(context, GroupFunction::ReleaseWorkspace) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let generation = state.generation;
        let Some(record) = state
            .workspaces
            .get_mut(&(workspace.0.raw, workspace.0.generation))
        else {
            return Status::INVALID;
        };
        if workspace.generation() != generation
            || record.context != context.security
            || record.device.generation() != context.device_incarnation
        {
            return Status::DENIED;
        }
        if record.released {
            return Status::ALREADY_RELEASED;
        }
        record.released = true;
        Status::OK
    })
}

/// The fixture takes every phase and refuses one it does not recognise.
///
/// It keeps no lifecycle of its own — the conforming fixture is a table of answers, not a state
/// machine — so what is checked here is the one thing that crosses: a phase this build does not
/// define is a refusal rather than a silently ignored number.
extern "C" fn set_lifecycle_phase(_backend: BackendHandle, phase: u32) -> Status {
    ffi::guard(
        || match crate::plugin::lifecycle::LifecyclePhase::from_repr(phase) {
            Some(_) => Status::OK,
            None => Status::INVALID,
        },
    )
}

// ---- telemetry and health ---------------------------------------------------------------------

extern "C" fn device_metrics(_device: DeviceHandle, out: *mut SliceRepr<u64>) -> Status {
    ffi::guard(|| {
        match ffi::write_out_within_call(GroupFunction::DeviceMetrics, out, SliceRepr::empty()) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn utilization(_device: DeviceHandle, out: *mut u32) -> Status {
    ffi::guard(
        || match ffi::write_out_within_call(GroupFunction::Utilization, out, 50) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        },
    )
}

extern "C" fn health(_device: DeviceHandle, out: *mut HealthRepr) -> Status {
    ffi::guard(|| {
        let state = state();
        if state.behaviour.late_unsupported {
            // The group is always present and the registry admitted this function. Answering
            // `Unsupported` here is the violation the card names.
            return Status::UNSUPPORTED;
        }
        let report = HealthRepr {
            struct_size: std::mem::size_of::<HealthRepr>(),
            healthy: 1,
            incarnation: state.generation,
            reset_count: 0,
        };
        drop(state);
        match ffi::write_out_within_call(GroupFunction::Health, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The two probes the `admit-wrong-answer-probes` plugin says it admitted.
pub const FIXTURE_ADMITTED_PROBES: [&str; 2] = ["TF_FIXTURE_PROBE_ONE", "TF_FIXTURE_PROBE_TWO"];

extern "C" fn wrong_answer_probes(
    _device: DeviceHandle,
    names: MutSliceRepr<u8>,
    out: *mut WrongAnswerDeclarationRepr,
) -> Status {
    ffi::guard(|| {
        let behaviour = state().behaviour;
        if behaviour.wrong_answer_names_too_long {
            let report = WrongAnswerDeclarationRepr {
                struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
                declared: 1,
                probe_count: 1,
                name_bytes: 0,
                required_name_bytes: WrongAnswerDeclarationRepr::MAX_NAME_BYTES + 1,
            };
            return match ffi::write_out_within_call(GroupFunction::WrongAnswerProbes, out, report) {
                Ok(()) => Status::OK,
                Err(_) => Status::INVALID,
            };
        }
        let admitted: &[&str] =
            if behaviour.admit_wrong_answer_probes || behaviour.miscount_wrong_answer_probes {
                &FIXTURE_ADMITTED_PROBES
            } else {
                &[]
            };
        let text = admitted.join(",");
        let bytes = text.as_bytes();
        if ffi::write_slice_within_call(GroupFunction::WrongAnswerProbes, names, bytes).is_err() {
            return Status::INVALID;
        }
        let stated = if behaviour.miscount_wrong_answer_probes {
            admitted.len() as u32 + 1
        } else {
            admitted.len() as u32
        };
        let report = WrongAnswerDeclarationRepr {
            struct_size: std::mem::size_of::<WrongAnswerDeclarationRepr>(),
            declared: u32::from(!admitted.is_empty()),
            probe_count: stated,
            name_bytes: bytes.len(),
            required_name_bytes: bytes.len(),
        };
        match ffi::write_out_within_call(GroupFunction::WrongAnswerProbes, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn subscribe_events(
    _device: DeviceHandle,
    _callback: extern "C" fn(u32, u64) -> Status,
    _context: u64,
) -> Status {
    ffi::guard(|| Status::OK)
}

// ---- memory -----------------------------------------------------------------------------------

/// What the fixture's execute does to the bytes it is given.
///
/// A deliberate, checkable transformation rather than a copy: a test that asserted the output
/// equalled the input would pass against an execute that never ran and left the output buffer
/// holding what `copy_from_host` put there.
#[must_use]
pub const fn transform(byte: u8) -> u8 {
    byte.wrapping_mul(3).wrapping_add(7)
}

/// The byte the fixture writes past the end of what its inputs produced.
///
/// **Not `transform(0)`.** A step whose input binding is narrower than its output row leaves zeros
/// in the rest of the input allocation, and `transform(0)` is `7`, so a caller that bound the whole
/// allocation rather than the declared window would produce exactly the bytes an expectation built
/// from `transform(0)` predicts — and an over-wide input window is precisely the defect this rule
/// exists to catch. The seed is mixed with the index so a caller that bound a *constant* tail
/// cannot match it either: the value at output-relative index `i` is `EXECUTE_TAIL_SEED ^ i`.
///
/// `0xA5` and not another constant for three checkable reasons: it is not `transform(0) = 7`; it is
/// not the `0x77` that `execute_writes_past_the_window` writes, so the two misbehaviours stay
/// distinguishable in a hex dump; and because `transform` is a bijection on `u8` — multiplication
/// by three is invertible modulo 256 — no single constant is unreachable by it, which is why the
/// fill is position-dependent rather than constant.
pub const EXECUTE_TAIL_SEED: u8 = 0xA5;

/// The poison byte at output-relative index `index`. See [`EXECUTE_TAIL_SEED`].
#[must_use]
pub const fn execute_tail(index: usize) -> u8 {
    EXECUTE_TAIL_SEED ^ (index as u8)
}

extern "C" fn alloc(_device: DeviceHandle, bytes: u64, out: *mut u64) -> Status {
    ffi::guard(|| {
        let Ok(size) = usize::try_from(bytes) else {
            return Status::INVALID;
        };
        if size == 0 {
            return Status::INVALID;
        }
        let mut state = state();
        let raw = state.handle().0;
        // Nothing in this ABI requires an allocation to start zeroed, and a real allocator recycles
        // pages. `execute_writes_nothing` is what a plugin whose allocator does that looks like.
        let fill = if state.behaviour.execute_writes_nothing {
            0xAA_u8
        } else {
            0x00_u8
        };
        state.arena.insert(raw, vec![fill; size]);
        match ffi::write_out_within_call(GroupFunction::Alloc, out, raw) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn free(_device: DeviceHandle, allocation: u64) -> Status {
    ffi::guard(|| {
        if state().arena.remove(&allocation).is_some() {
            Status::OK
        } else {
            Status::INVALID
        }
    })
}

extern "C" fn copy(
    _device: DeviceHandle,
    from: u64,
    to: u64,
    bytes: u64,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let Ok(length) = usize::try_from(bytes) else {
            return Status::INVALID;
        };
        let mut state = state();
        let Some(source) = state.arena.get(&from).and_then(|b| b.get(..length)) else {
            return Status::INVALID;
        };
        let source = source.to_vec();
        let Some(destination) = state.arena.get_mut(&to).and_then(|b| b.get_mut(..length)) else {
            return Status::INVALID;
        };
        destination.copy_from_slice(&source);
        let (raw, generation) = state.handle();
        drop(state);
        match ffi::write_out_within_call(
            GroupFunction::Copy,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn copy_from_host(
    _device: DeviceHandle,
    allocation: u64,
    offset: u64,
    source: SliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let Ok(bytes) = ffi::read_slice(GroupFunction::CopyFromHost, source) else {
            return Status::INVALID;
        };
        let Ok(at) = usize::try_from(offset) else {
            return Status::INVALID;
        };
        let Some(end) = at.checked_add(bytes.len()) else {
            return Status::INVALID;
        };
        let mut state = state();
        let Some(destination) = state
            .arena
            .get_mut(&allocation)
            .and_then(|b| b.get_mut(at..end))
        else {
            return Status::INVALID;
        };
        destination.copy_from_slice(&bytes);
        let (raw, generation) = state.handle();
        drop(state);
        match ffi::write_out_within_call(
            GroupFunction::CopyFromHost,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn copy_to_host(
    _device: DeviceHandle,
    allocation: u64,
    offset: u64,
    destination: MutSliceRepr<u8>,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let Ok(at) = usize::try_from(offset) else {
            return Status::INVALID;
        };
        let Some(end) = at.checked_add(destination.len) else {
            return Status::INVALID;
        };
        let mut state = state();
        let Some(bytes) = state.arena.get(&allocation).and_then(|b| b.get(at..end)) else {
            return Status::INVALID;
        };
        let bytes = bytes.to_vec();
        if ffi::write_slice_within_call(GroupFunction::CopyToHost, destination, &bytes).is_err() {
            return Status::INVALID;
        }
        let (raw, generation) = state.handle();
        drop(state);
        match ffi::write_out_within_call(
            GroupFunction::CopyToHost,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn residency(
    _device: DeviceHandle,
    _allocation: u64,
    _mode: u32,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::Residency,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn import_external_memory(
    _device: DeviceHandle,
    _external: u64,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let raw = state().handle().0;
        match ffi::write_out_within_call(GroupFunction::ImportExternalMemory, out, raw) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- queues and events ------------------------------------------------------------------------

extern "C" fn create_queue(_device: DeviceHandle, _kind: u32, out: *mut QueueHandle) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::CreateQueue,
            out,
            QueueHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn destroy_queue(_queue: QueueHandle) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn submit(
    _queue: QueueHandle,
    identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let identity = match ffi::read_in_within_call(GroupFunction::Submit, identity) {
            Ok(identity) => identity,
            Err(_) => return Status::INVALID,
        };
        let mut state = state();
        if state.behaviour.panic_on_submit {
            panic!("the fixture was told to panic in submit");
        }
        // The leases the core passed are read here, which is what makes the slice descriptor part
        // of the contract rather than decoration.
        if ffi::read_slice(GroupFunction::Submit, identity.state_read_lease_ids).is_err() {
            return Status::INVALID;
        }
        let (raw, generation) = state.handle();
        drop(state);
        match ffi::write_out_within_call(
            GroupFunction::Submit,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn query_event(_event: EventHandle, out: *mut u32) -> Status {
    ffi::guard(
        || match ffi::write_out_within_call(GroupFunction::QueryEvent, out, 1) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        },
    )
}

extern "C" fn wait_event(_event: EventHandle, _timeout: u64) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn cancel_event(_event: EventHandle) -> Status {
    ffi::guard(|| Status::CANCELLED)
}

extern "C" fn register_callback(
    device: DeviceHandle,
    callback: extern "C" fn(*const BackendSubmitIdentity, u32) -> Status,
    context: u64,
) -> Status {
    ffi::guard(|| {
        let mut guard = state();
        guard.callbacks.insert(device, context);
        let panic_in_callback = guard.behaviour.panic_in_callback;
        // **This device's own security, not a backend-wide one.** Several backends may be live at
        // once, each with its own envelope; the identity a fabricated callback carries has to be
        // the one the device that registered it was actually opened under.
        let security = guard
            .devices
            .get(&(device.0.raw, device.0.generation))
            .map(|record| record.security)
            .unwrap_or(SecurityEnvelope {
                security_context: 0,
                tenant: 0,
            });
        drop(guard);
        if panic_in_callback {
            // The plugin calls the core's callback, and the core's callback is what panics. The
            // guard on the core's side is what keeps that from unwinding through these frames.
            let identity = BackendSubmitIdentity {
                struct_size: std::mem::size_of::<BackendSubmitIdentity>(),
                submission_intent: 1,
                snapshot_hash: ContentHashRepr::ZERO,
                attempt: OperationAttemptKeyRepr {
                    operation_kind: 0,
                    sequence: 0,
                    incarnation: 0,
                    recovery_domain: 0,
                    portable_identity: ContentHashRepr::ZERO,
                },
                state_read_lease_ids: SliceRepr::empty(),
                security,
            };
            return callback(&identity, 0);
        }
        Status::OK
    })
}

extern "C" fn unregister_callback(device: DeviceHandle, context: u64) -> Status {
    ffi::guard(|| {
        let mut state = state();
        let registered = state.callbacks.get(&device).copied();
        match registered {
            // Retiring a callback nobody registered, or one registered with another context, is a
            // refusal. The unload rule counts registered callbacks, so an unregister that answered
            // `OK` for a context it never held would let the count go negative in spirit.
            Some(registered) if registered == context => {
                state.callbacks.remove(&device);
                Status::OK
            }
            _ => Status::INVALID,
        }
    })
}

// ---- executable -------------------------------------------------------------------------------

extern "C" fn compile_region(
    _device: DeviceHandle,
    _source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::CompileRegion) {
            return status;
        }
        let mut state = state();
        let (raw, generation) = state.handle();
        state.executables.insert((raw, generation));
        drop(state);
        match ffi::write_out_within_call(
            GroupFunction::CompileRegion,
            out,
            ExecutableHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn load_region(
    device: DeviceHandle,
    source: *const ArtifactRepr,
    out: *mut ExecutableHandle,
) -> Status {
    compile_region(device, source, out)
}

extern "C" fn unload_region(executable: ExecutableHandle) -> Status {
    ffi::guard(|| {
        // Removed rather than counted down: a region unloaded twice is still no region, and the
        // counter exists so a caller can see that what it compiled was given back.
        state()
            .executables
            .remove(&(executable.0.raw, executable.0.generation));
        Status::OK
    })
}

extern "C" fn get_binding_schema(
    _executable: ExecutableHandle,
    out: *mut ContentHashRepr,
) -> Status {
    ffi::guard(|| {
        match ffi::write_out_within_call(
            GroupFunction::GetBindingSchema,
            out,
            ContentHashRepr::ZERO,
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn bind(executable: ExecutableHandle, info: *const BindInfoRepr) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::Bind) {
            return status;
        }
        let Ok(info) = ffi::read_in_within_call(GroupFunction::Bind, info) else {
            return Status::INVALID;
        };
        // **The bound output allocation is remembered here because `decode_batched` has nowhere
        // else to learn it.** Group 15 carries no buffer: the rows land in the allocation the
        // executable was bound over and the host reads them back with an ordinary `copy_to_host`.
        let Ok(allocations) = ffi::read_slice(GroupFunction::Bind, info.allocations) else {
            return Status::INVALID;
        };
        let output = allocations
            .iter()
            .find(|buffer| buffer.is_writable())
            .and_then(|buffer| {
                usize::try_from(buffer.length)
                    .ok()
                    .map(|length| (buffer.allocation, length))
            });
        let mut state = state();
        let key = (executable.0.raw, executable.0.generation);
        match output {
            Some(bound) => {
                state.bound_outputs.insert(key, bound);
            }
            None => {
                state.bound_outputs.remove(&key);
            }
        }
        Status::OK
    })
}

extern "C" fn prepare_rebind(
    _executable: ExecutableHandle,
    _info: *const BindInfoRepr,
    out: *mut ExecutableHandle,
) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::PrepareRebind,
            out,
            ExecutableHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn publish_rebind(
    _executable: ExecutableHandle,
    _candidate: ExecutableHandle,
) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn abort_rebind(_executable: ExecutableHandle) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn execute(
    executable: ExecutableHandle,
    info: *const ExecuteInfoRepr,
    out: *mut ExecuteResultRepr,
) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::Execute) {
            return status;
        }
        let info = match ffi::read_in_within_call(GroupFunction::Execute, info) {
            Ok(info) => info,
            Err(_) => return Status::INVALID,
        };
        let preconditions = match ffi::read_slice(GroupFunction::Execute, info.exact_preconditions)
        {
            Ok(values) => values,
            Err(_) => return Status::INVALID,
        };
        let digest = precondition_digest(&preconditions);
        let mut guard = state();
        if guard.first_intent.is_none() {
            guard.first_intent = Some(info.identity.submission_intent);
            guard.first_digest = digest;
        }
        let (intent, applied) = if guard.behaviour.cache_preconditions {
            (
                guard
                    .first_intent
                    .unwrap_or(info.identity.submission_intent),
                guard.first_digest,
            )
        } else {
            (info.identity.submission_intent, digest)
        };
        let security = if guard.behaviour.alter_security {
            SecurityEnvelope {
                security_context: info.identity.security.security_context.wrapping_add(1),
                tenant: info.identity.security.tenant,
            }
        } else {
            info.identity.security
        };
        drop(guard);

        // The execution itself: read every declared input out of the arena, transform it, and write
        // the result into the declared outputs. This is what makes the end-to-end test a test —
        // before the ABI carried buffers, `execute` had nothing to read and nowhere to write, so a
        // conforming plugin was one that answered with an event and touched no memory at all.
        let Ok(inputs) = ffi::read_slice(GroupFunction::Execute, info.inputs) else {
            return Status::INVALID;
        };
        let Ok(outputs) = ffi::read_slice(GroupFunction::Execute, info.outputs) else {
            return Status::INVALID;
        };
        let mut produced: Vec<u8> = Vec::new();
        // The seat header of the first input, raw, when it carries one: a bound executable's step
        // records its seat's occupancy from it (ADR-0037).
        let mut seat_header: Option<(u32, u32)> = None;
        {
            let state = state();
            for buffer in &inputs {
                let Ok(at) = usize::try_from(buffer.offset) else {
                    return Status::INVALID;
                };
                let Ok(length) = usize::try_from(buffer.length) else {
                    return Status::INVALID;
                };
                let Some(end) = at.checked_add(length) else {
                    return Status::INVALID;
                };
                let Some(bytes) = state
                    .arena
                    .get(&buffer.allocation)
                    .and_then(|b| b.get(at..end))
                else {
                    return Status::INVALID;
                };
                if seat_header.is_none() {
                    seat_header = seat_step_header(bytes);
                }
                produced.extend(bytes.iter().copied().map(transform));
            }
        }
        let mut written = 0_u64;
        {
            let mut state = state();
            // A bound executable answers its own model's rows; an unbound one mixes in nothing.
            let ordinal =
                bound_ordinal(&state, (executable.0.raw, executable.0.generation)).unwrap_or(0);
            let mut cursor = 0_usize;
            for buffer in &outputs {
                let Ok(at) = usize::try_from(buffer.offset) else {
                    return Status::INVALID;
                };
                let Ok(length) = usize::try_from(buffer.length) else {
                    return Status::INVALID;
                };
                let Some(end) = at.checked_add(length) else {
                    return Status::INVALID;
                };
                // **An input narrower than the row it answers is the contract, not a defect.** The
                // step payload is a header and its tokens; the row is the whole vocabulary. What
                // the inputs produced fills the front of the row and the poison fills the rest, so
                // the answer stays fully deterministic and an over-wide input binding is caught by
                // value at the first index that differs.
                let available = produced.len().saturating_sub(cursor).min(length);
                let Some(head) = produced.get(cursor..cursor.saturating_add(available)) else {
                    return Status::INVALID;
                };
                let mut source = Vec::with_capacity(length);
                source.extend_from_slice(head);
                for index in available..length {
                    source.push(execute_tail(index));
                }
                for (index, byte) in source.iter_mut().enumerate() {
                    *byte ^= resident_model_salt(ordinal, index);
                }
                let behaviour = state.behaviour;
                let Some(destination) = state
                    .arena
                    .get_mut(&buffer.allocation)
                    .and_then(|b| b.get_mut(at..end))
                else {
                    return Status::INVALID;
                };
                if !behaviour.execute_writes_nothing {
                    destination.copy_from_slice(&source);
                }
                if behaviour.execute_writes_past_the_window
                    && let Some(tail) = state
                        .arena
                        .get_mut(&buffer.allocation)
                        .and_then(|whole| whole.get_mut(end..))
                {
                    tail.fill(0x77);
                }
                let Some(next_cursor) = cursor.checked_add(length) else {
                    return Status::INVALID;
                };
                cursor = next_cursor;
                let Some(next_written) = written.checked_add(buffer.length) else {
                    return Status::INVALID;
                };
                written = next_written;
            }
        }

        if let Some((seat, tokens)) = seat_header {
            let mut state = state();
            if let Some((_, workspace)) = state
                .model_bindings
                .get(&(executable.0.raw, executable.0.generation))
                .copied()
            {
                state.occupancy.insert(
                    (workspace.0.raw, workspace.0.generation, seat),
                    fixture_step_occupancy(u64::from(tokens)),
                );
            }
        }
        let (raw, generation) = state().handle();
        let result = ExecuteResultRepr {
            struct_size: std::mem::size_of::<ExecuteResultRepr>(),
            event: EventHandle::new(raw, generation),
            observed_submission_intent: intent,
            observed_precondition_digest: applied,
            observed_security: security,
            output_bytes_written: written,
        };
        match ffi::write_out_within_call(GroupFunction::Execute, out, result) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn invalidate_executable(_executable: ExecutableHandle) -> Status {
    ffi::guard(|| Status::OK)
}

// ---- state ------------------------------------------------------------------------------------

extern "C" fn materialize_state(
    _device: DeviceHandle,
    _requirement: *const StateRepresentationRequirementRepr,
    out: *mut StateHandle,
) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::MaterializeState,
            out,
            StateHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn bind_state(_state: StateHandle, _executable: ExecutableHandle) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn fork_state(_state: StateHandle, out: *mut StateHandle) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::ForkState,
            out,
            StateHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

fn async_result(function: GroupFunction, out: *mut AsyncStateResultRepr) -> Status {
    let mut state = state();
    let unprotected = state.behaviour.unprotected_async_state;
    let (raw, generation) = state.handle();
    // The leases live in the plugin's own state, which is what the ownership rule describes: the
    // core copies them out before anything frees them.
    let leases = SliceRepr::of(&state.leases);
    let result = AsyncStateResultRepr {
        struct_size: std::mem::size_of::<AsyncStateResultRepr>(),
        event: EventHandle::new(raw, generation),
        block_replica_leases: if unprotected {
            SliceRepr::empty()
        } else {
            leases
        },
        representation_generation_lease: if unprotected { 0 } else { generation.max(1) },
    };
    let status = match ffi::write_out_within_call(function, out, result) {
        Ok(()) => Status::OK,
        Err(_) => Status::INVALID,
    };
    drop(state);
    status
}

extern "C" fn append_state(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::AppendState, out))
}

extern "C" fn checkpoint_state(_state: StateHandle, out: *mut ContentHashRepr) -> Status {
    ffi::guard(|| {
        match ffi::write_out_within_call(GroupFunction::CheckpointState, out, ContentHashRepr::ZERO)
        {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn export_state(_state: StateHandle, out: *mut AsyncStateResultRepr) -> Status {
    ffi::guard(|| async_result(GroupFunction::ExportState, out))
}

extern "C" fn import_state(
    _device: DeviceHandle,
    _source: *const ContentHashRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::ImportState, out))
}

extern "C" fn release_state(_state: StateHandle) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn maintenance_commit(
    _state: StateHandle,
    info: *const MaintenanceCommitInfoRepr,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let info = match ffi::read_in_within_call(GroupFunction::MaintenanceCommit, info) {
            Ok(info) => info,
            Err(_) => return Status::INVALID,
        };
        // The transitions are read, in the canonical order they arrived in. A commit that ignored
        // them would be a commit of nothing.
        if ffi::read_slice(GroupFunction::MaintenanceCommit, info.transitions).is_err() {
            return Status::INVALID;
        }
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::MaintenanceCommit,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- state tiering ----------------------------------------------------------------------------

extern "C" fn enumerate_tiers(_device: DeviceHandle, out: *mut SliceRepr<u32>) -> Status {
    ffi::guard(|| {
        match ffi::write_out_within_call(GroupFunction::EnumerateTiers, out, SliceRepr::empty()) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn reserve_blocks(
    _device: DeviceHandle,
    _range: *const BlockRangeRepr,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let raw = state().handle().0;
        match ffi::write_out_within_call(GroupFunction::ReserveBlocks, out, raw) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn prefetch_blocks(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::PrefetchBlocks, out))
}

extern "C" fn writeback_blocks(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::WritebackBlocks, out))
}

extern "C" fn evict_blocks(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::EvictBlocks, out))
}

extern "C" fn query_residency(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut u32,
) -> Status {
    ffi::guard(
        || match ffi::write_out_within_call(GroupFunction::QueryResidency, out, 1) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        },
    )
}

extern "C" fn repair_replica(
    _state: StateHandle,
    _range: *const BlockRangeRepr,
    out: *mut AsyncStateResultRepr,
) -> Status {
    ffi::guard(|| async_result(GroupFunction::RepairReplica, out))
}

// ---- persistent state -------------------------------------------------------------------------

extern "C" fn open_store(_device: DeviceHandle, _store: u64, out: *mut StoreHandle) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::OpenStore,
            out,
            StoreHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn close_store(_store: StoreHandle) -> Status {
    ffi::guard(|| Status::OK)
}

fn proof_for(manifest: ContentHashRepr) -> DurabilityProofRepr {
    let mut proof = manifest;
    proof.digest[0] = proof.digest[0].wrapping_add(1);
    DurabilityProofRepr {
        manifest_hash: manifest,
        proof,
        durability_class: 2,
        is_present: 1,
    }
}

extern "C" fn commit_manifest(
    _store: StoreHandle,
    manifest: *const ContentHashRepr,
    out: *mut DurabilityProofRepr,
) -> Status {
    durability_proof(_store, manifest, out)
}

extern "C" fn read_block(
    _store: StoreHandle,
    _range: *const BlockRangeRepr,
    out: *mut SliceRepr<u8>,
) -> Status {
    ffi::guard(|| {
        match ffi::write_out_within_call(GroupFunction::ReadBlock, out, SliceRepr::empty()) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn write_block(
    store: StoreHandle,
    _range: *const BlockRangeRepr,
    _bytes: *const SliceRepr<u8>,
    out: *mut DurabilityProofRepr,
) -> Status {
    let manifest = ContentHashRepr::ZERO;
    let pointer: *const ContentHashRepr = &manifest;
    durability_proof(store, pointer, out)
}

extern "C" fn durability_proof(
    _store: StoreHandle,
    manifest: *const ContentHashRepr,
    out: *mut DurabilityProofRepr,
) -> Status {
    ffi::guard(|| {
        let manifest = match ffi::read_in_within_call(GroupFunction::DurabilityProof, manifest) {
            Ok(manifest) => manifest,
            Err(_) => return Status::INVALID,
        };
        let answer = if state().behaviour.write_without_proof {
            // The call succeeds and proves nothing. This is the shape chapter 34 rules out, so the
            // fixture can produce it and the boundary can refuse it.
            DurabilityProofRepr {
                manifest_hash: manifest,
                proof: ContentHashRepr::ZERO,
                durability_class: 0,
                is_present: 0,
            }
        } else {
            proof_for(manifest)
        };
        match ffi::write_out_within_call(GroupFunction::DurabilityProof, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn crypto_erase(_store: StoreHandle, _manifest: *const ContentHashRepr) -> Status {
    ffi::guard(|| Status::OK)
}

// ---- attempt recovery -------------------------------------------------------------------------

extern "C" fn get_backend_incarnation(_backend: BackendHandle, out: *mut u64) -> Status {
    ffi::guard(|| {
        let generation = state().generation.max(1);
        match ffi::write_out_within_call(GroupFunction::GetBackendIncarnation, out, generation) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_recovery_domain(_backend: BackendHandle, out: *mut u64) -> Status {
    ffi::guard(
        || match ffi::write_out_within_call(GroupFunction::GetRecoveryDomain, out, 1) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        },
    )
}

extern "C" fn get_recoverable_incarnations(
    _backend: BackendHandle,
    out: *mut SliceRepr<u64>,
) -> Status {
    ffi::guard(|| {
        let state = state();
        let slice = if state.behaviour.incarnations_from_config {
            SliceRepr::of(&state.config_incarnations)
        } else {
            SliceRepr::of(&state.store_incarnations)
        };
        let status =
            match ffi::write_out_within_call(GroupFunction::GetRecoverableIncarnations, out, slice)
            {
                Ok(()) => Status::OK,
                Err(_) => Status::INVALID,
            };
        drop(state);
        status
    })
}

extern "C" fn free_recoverable_incarnations(
    _backend: BackendHandle,
    _list: SliceRepr<u64>,
) -> Status {
    ffi::guard(|| Status::OK)
}

extern "C" fn get_recovery_position(
    _backend: BackendHandle,
    out: *mut RecoveryDomainPositionRepr,
) -> Status {
    ffi::guard(|| {
        let attested = !state().behaviour.unattested_position;
        let position = RecoveryDomainPositionRepr {
            domain: 1,
            sequence: 4,
            micros_since_domain_epoch: 4_000,
            attestation: ContentHashRepr::ZERO,
            is_attested: u32::from(attested),
            takeover_semantics:
                RecoveryDomainPositionRepr::TAKEOVER_PORTABLE_WITHIN_RECOVERY_DOMAIN,
        };
        match ffi::write_out_within_call(GroupFunction::GetRecoveryPosition, out, position) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_operation_capability(
    _backend: BackendHandle,
    operation_kind: u32,
    out: *mut AttemptRecoveryOperationCapabilityRepr,
) -> Status {
    ffi::guard(|| {
        let world = ConformanceWorld::fixed();
        let dedupe_everything = state().behaviour.dedupe_for_every_kind;
        let level = if dedupe_everything || operation_kind == world.dedupe_operation_kind {
            2
        } else {
            1
        };
        let capability = AttemptRecoveryOperationCapabilityRepr {
            operation_kind,
            level,
            in_flight_lease_millis: 1_000,
            max_resolution_millis: 5_000,
            has_in_flight_lease: 1,
            has_max_resolution: 1,
        };
        match ffi::write_out_within_call(GroupFunction::GetOperationCapability, out, capability) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn query_attempt_status(
    _backend: BackendHandle,
    key: *const OperationAttemptKeyRepr,
    out: *mut BackendAttemptStatusRepr,
) -> Status {
    ffi::guard(|| {
        let key = match ffi::read_in_within_call(GroupFunction::QueryAttemptStatus, key) {
            Ok(key) => key,
            Err(_) => return Status::INVALID,
        };
        let answer = BackendAttemptStatusRepr {
            tag: BackendAttemptStatusRepr::IN_FLIGHT,
            result_hash: ContentHashRepr::ZERO,
            start_record: key.portable_identity,
            resolution_deadline_micros: 5_000,
        };
        match ffi::write_out_within_call(GroupFunction::QueryAttemptStatus, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn dispatch_deduplicated(
    _backend: BackendHandle,
    _key: *const OperationAttemptKeyRepr,
    _identity: *const BackendSubmitIdentity,
    out: *mut EventHandle,
) -> Status {
    ffi::guard(|| {
        let (raw, generation) = state().handle();
        match ffi::write_out_within_call(
            GroupFunction::DispatchDeduplicated,
            out,
            EventHandle::new(raw, generation),
        ) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn free_attempt_result(_backend: BackendHandle, _result: u64) -> Status {
    ffi::guard(|| Status::OK)
}

// ---- the tables -------------------------------------------------------------------------------

// ---- the fixture graph (ADR-0045, group 21) -----------------------------------------------------

/// One seat's arena, as this fixture reports it.
const FIXTURE_GRAPH_ARENA_BYTES: u64 = 4096;

/// The `f32` arena a graph load answers under [`Behaviour::graph_stores_half`]: four host granules, so the half arena its plan
/// answers (ABI 69) is two whole granules and a host that rounds a seat to its granule still charges less for it.
pub const FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES: u64 = 4 * FIXTURE_ALLOCATION_GRANULE;

/// The arena a graph load's begin answers under `behaviour`: [`FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES`] where it stores half
/// under a plan, [`FIXTURE_GRAPH_ARENA_BYTES`] otherwise.
const fn fixture_graph_arena(behaviour: &Behaviour) -> u64 {
    if behaviour.graph_stores_half {
        FIXTURE_HALF_STORING_GRAPH_ARENA_BYTES
    } else {
        FIXTURE_GRAPH_ARENA_BYTES
    }
}

/// The profile the fixture graph is loaded under: its trivial grammar. The conformance suite's
/// own definition, so check 27 and this plugin name one graph.
#[must_use]
pub fn canonical_fixture_graph_profile() -> ProfileRefRepr {
    crate::plugin::conformance::conformance_graph_profile()
}

/// The fixture graph's ports: [`crate::plugin::conformance::conformance_graph_ports`].
#[must_use]
pub fn canonical_fixture_graph_ports() -> (Vec<GraphPortRepr>, Vec<GraphPortRepr>) {
    crate::plugin::conformance::conformance_graph_ports()
}

/// The fixture graph's load over `inputs` and `outputs`:
/// [`crate::plugin::conformance::conformance_graph_load`].
#[must_use]
pub fn canonical_fixture_graph_load<'a>(
    inputs: &'a [GraphPortRepr],
    outputs: &'a [GraphPortRepr],
    seats: u32,
    max_requests: u32,
) -> crate::plugin::graph::GraphLoad<'a> {
    crate::plugin::conformance::conformance_graph_load(inputs, outputs, seats, max_requests)
}

extern "C" fn begin_graph_load(
    device: DeviceHandle,
    context: *const ModelLoadContextRepr,
    artifact: *const ArtifactRepr,
    load: *const GraphLoadRepr,
    out: *mut GraphLoadAnswerRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::BeginGraphLoad;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(artifact) = ffi::read_in_within_call(function, artifact) else {
            return Status::INVALID;
        };
        let Ok(load) = ffi::read_in_within_call(function, load) else {
            return Status::INVALID;
        };
        let Ok(bytes) = ffi::read_artifact_bytes(function, &artifact) else {
            return Status::INVALID;
        };
        let (Ok(inputs), Ok(outputs)) = (
            ffi::with_slice_bounded(
                function,
                load.inputs,
                crate::plugin::graph::GRAPH_MAX_PORTS,
                |ports| Ok(ports.to_vec()),
            ),
            ffi::with_slice_bounded(
                function,
                load.outputs,
                crate::plugin::graph::GRAPH_MAX_PORTS,
                |ports| Ok(ports.to_vec()),
            ),
        ) else {
            return Status::INVALID;
        };
        if load.struct_size != std::mem::size_of::<GraphLoadRepr>()
            || load.reserved != 0
            || !(1..=crate::plugin::graph::GRAPH_MAX_SEATS).contains(&load.seats)
            || !valid_output(out)
        {
            return Status::INVALID;
        }
        let behaviour = state().behaviour;
        let onnx_only = behaviour.graph_onnx_only;
        let (arena_len, onnx) = if load.profile == canonical_fixture_graph_profile() && !onnx_only {
            // **The fixture graph's grammar is the fixture's own**: the canonical manifest under
            // the fixture graph's profile declares the fixture graph's ports, and nothing else.
            // The signature is recomputed from the ports received and compared with that one.
            let (own_inputs, own_outputs) = canonical_fixture_graph_ports();
            let signature = crate::plugin::graph::graph_signature_hash(&inputs, &outputs);
            if parse_fixture_manifest(bytes).is_none()
                || artifact.hash != canonical_fixture_hash(bytes)
                || load.source_artifact_hash != artifact.hash
                || load.source_artifact_length != bytes.len() as u64
                || signature != load.signature_hash
                || signature
                    != crate::plugin::graph::graph_signature_hash(&own_inputs, &own_outputs)
            {
                return Status::INVALID;
            }
            let Some((_, arena_len, _)) = parse_fixture_manifest(bytes) else {
                return Status::INVALID;
            };
            (arena_len, None)
        } else if load.profile == crate::plugin::conformance::onnx_graph_profile() {
            // **An `onnx-graph` v1 head** (TF-P02-080 S3, decision S3-7): parsed with the leaf
            // codec under the v1 limits, its identity and ports checked against the load.
            match admit_onnx_graph_head(bytes, &artifact, &load, &inputs, &outputs) {
                Ok((arena_len, onnx)) => (arena_len, Some(onnx)),
                Err(status) => return status,
            }
        } else {
            return Status::INVALID;
        };
        let mut state = state();
        if !model_owned(&state, device, &context)
            || state.model_loads.len() >= MAX_MODEL_SESSIONS
            || state.workspaces.len() >= MAX_MODEL_SESSIONS
        {
            return Status::DENIED;
        }
        let (raw, generation) = state.handle();
        let handle = ModelLoadHandle::new(raw, generation);
        let workspace = WorkspaceHandle::new(raw, generation);
        let policy = WorkspacePolicyRepr {
            seats: load.seats,
            ..canonical_fixture_policy()
        };
        state.model_loads.insert(
            (raw, generation),
            ModelLoadSession {
                device,
                context: context.security,
                artifact_hash: artifact.hash,
                // An `onnx-graph` head is checked once, here; the fixture keeps what it committed
                // to rather than up to 64 MiB of its bytes.
                manifest: onnx.is_none().then(|| bytes.to_vec()),
                arena: Some(vec![0; usize::try_from(arena_len).unwrap_or(0)]),
                written: BTreeMap::new(),
                tiers: None,
                directory: None,
                homes: None,
                stages: None,
                tensor: false,
                member: None,
                precision: None,
                state: ModelLoadState::Loading,
                model: None,
                snapshot: canonical_fixture_snapshot(),
                policy,
                workspace,
                onnx,
                shared_from: None,
            },
        );
        state.workspaces.insert(
            (raw, generation),
            WorkspaceRecord {
                device,
                context: context.security,
                model: None,
                policy,
                attached: false,
                released: false,
                graph: true,
            },
        );
        drop(state);
        let answer = GraphLoadAnswerRepr {
            struct_size: std::mem::size_of::<GraphLoadAnswerRepr>(),
            load: handle,
            workspace,
            arena_bytes_per_seat: fixture_graph_arena(&behaviour),
            reserved: 0,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- `onnx-graph` v1 heads (TF-P02-080 S3, decision S3-7) --------------------------------------

/// The largest weights arena this fixture keeps for an `onnx-graph` load; a head that commits to a
/// larger one is answered `UNSUPPORTED`, as a backend without the memory would.
const ONNX_FIXTURE_ARENA_LIMIT: u64 = 16 * 1024 * 1024;

/// **Admits an `onnx-graph` v1 head**: decoded by the leaf codec under `OnnxGraphParseLimits::FIXED`;
/// the artifact hash, the load's source hash and length are the head's identity and length; the
/// signature recomputed from the ports received is the load's and the head's. Answers the arena's
/// length and what the head committed to. Any parse failure is `INVALID`.
#[cfg(feature = "fixture")]
fn admit_onnx_graph_head(
    bytes: &[u8],
    artifact: &ArtifactRepr,
    load: &GraphLoadRepr,
    inputs: &[GraphPortRepr],
    outputs: &[GraphPortRepr],
) -> Result<(u64, OnnxGraphLoad), Status> {
    use tenta_execution_artifact::{
        ExecutionManifest, OnnxGraphParseLimits, ProfileDescriptor, decode_onnx_graph_head,
        onnx_graph_identity,
    };
    let invalid = |_| Status::INVALID;
    let profile = ProfileDescriptor {
        name: load.profile.name().map_err(invalid)?.to_owned(),
        version: load.profile.version,
        body_hash: load.profile.body_hash.to_hash().map_err(invalid)?,
        schema_ref: load.profile.schema_ref.to_hash().map_err(invalid)?,
    };
    let (head, _) = decode_onnx_graph_head(bytes, &profile, &OnnxGraphParseLimits::FIXED)
        .map_err(|_| Status::INVALID)?;
    let identity = onnx_graph_identity(bytes).map_err(|_| Status::INVALID)?;
    let identity = ContentHashRepr::of(&identity).map_err(invalid)?;
    let signature = crate::plugin::graph::graph_signature_hash(inputs, outputs);
    if artifact.hash != identity
        || load.source_artifact_hash != identity
        || load.source_artifact_length != bytes.len() as u64
        || signature != load.signature_hash
        || ContentHashRepr::of(&head.signature).map_err(invalid)? != signature
    {
        return Err(Status::INVALID);
    }
    let manifest = ExecutionManifest::decode(&head.manifest).map_err(|_| Status::INVALID)?;
    let arena = manifest.spans.first().map_or(0, |span| span.length);
    if arena > ONNX_FIXTURE_ARENA_LIMIT {
        return Err(Status::UNSUPPORTED);
    }
    let mut tensors = Vec::with_capacity(manifest.tensors.len());
    for tensor in &manifest.tensors {
        tensors.push((
            tensor.offset,
            tensor.length,
            ContentHashRepr::of(&tensor.hash).map_err(invalid)?,
        ));
    }
    Ok((
        arena,
        OnnxGraphLoad {
            tensors,
            conformance: identity == crate::plugin::conformance::onnx_conformance_head_hash(),
            span_root: match manifest.spans.first() {
                Some(span) => Some(ContentHashRepr::of(&span.hash).map_err(invalid)?),
                None => None,
            },
        },
    ))
}

/// Without the leaf codec there is no `onnx-graph` grammar to admit a head under.
#[cfg(not(feature = "fixture"))]
fn admit_onnx_graph_head(
    _bytes: &[u8],
    _artifact: &ArtifactRepr,
    _load: &GraphLoadRepr,
    _inputs: &[GraphPortRepr],
    _outputs: &[GraphPortRepr],
) -> Result<(u64, OnnxGraphLoad), Status> {
    Err(Status::UNSUPPORTED)
}

/// The `tentaforge-model-chunk`/2 hash a weights write of these bytes carries (ADR-0035).
#[cfg(feature = "fixture")]
fn onnx_write_hash(bytes: &[u8]) -> Option<ContentHashRepr> {
    let leaves = tenta_execution_artifact::chunk_leaves(bytes);
    let hash = tenta_execution_artifact::write_tree_hash(bytes.len() as u64, &leaves).ok()?;
    ContentHashRepr::of(&hash).ok()
}

#[cfg(not(feature = "fixture"))]
fn onnx_write_hash(_bytes: &[u8]) -> Option<ContentHashRepr> {
    None
}

/// The `tentaforge-model-tensor`/2 node over a tensor's bytes (ADR-0035).
#[cfg(feature = "fixture")]
fn onnx_tensor_hash(bytes: &[u8]) -> Option<ContentHashRepr> {
    let leaves = tenta_execution_artifact::chunk_leaves(bytes);
    let hash = tenta_execution_artifact::tensor_tree_hash(bytes.len() as u64, &leaves).ok()?;
    ContentHashRepr::of(&hash).ok()
}

#[cfg(not(feature = "fixture"))]
fn onnx_tensor_hash(_bytes: &[u8]) -> Option<ContentHashRepr> {
    None
}

/// Whether the writes cover `[start, end)`. Writes never overlap (`write_model_chunk` refuses
/// that), so one walk in offset order is enough.
fn writes_cover(written: &BTreeMap<u64, (u64, ContentHashRepr)>, start: u64, end: u64) -> bool {
    let mut cursor = start;
    for (at, (length, _)) in written {
        if *at <= cursor
            && let Some(stop) = at.checked_add(*length)
        {
            cursor = cursor.max(stop);
        }
    }
    cursor >= end
}

/// **The seal of an `onnx-graph` load**: every weight the head names is written in full, and its
/// bytes in the arena are the ADR-0035 node the head committed to. A head with no weights seals at
/// once.
fn onnx_arena_holds_its_weights(
    onnx: &OnnxGraphLoad,
    written: &BTreeMap<u64, (u64, ContentHashRepr)>,
    arena: &[u8],
) -> bool {
    onnx.tensors.iter().all(|(offset, length, hash)| {
        let Some(end) = offset.checked_add(*length) else {
            return false;
        };
        let (Ok(start), Ok(stop)) = (usize::try_from(*offset), usize::try_from(end)) else {
            return false;
        };
        writes_cover(written, *offset, end)
            && arena.get(start..stop).and_then(onnx_tensor_hash) == Some(*hash)
    })
}

/// One request's two answers on the **conformance head**, computed before anything is written:
/// `Relu` over the data input, and the state plus the head's one weight.
fn onnx_conformance_answers(
    tensors: &[GraphTensorRepr],
    outputs: &[GraphOutputRepr],
    weight: f32,
    function: GroupFunction,
) -> Option<Vec<([u64; 8], Vec<u8>)>> {
    let [data, state_in] = tensors else {
        return None;
    };
    let [data_out, state_out] = outputs else {
        return None;
    };
    let width = 4_u64;
    let rows = data.shape[0];
    if data.port != 0
        || state_in.port != 1
        || data.rank != 2
        || state_in.rank != 1
        || !(1..=4).contains(&rows)
        || data.shape[1] != 3
        || data.shape[2..].iter().any(|extent| *extent != 0)
        || state_in.shape != [1, 0, 0, 0, 0, 0, 0, 0]
        || data_out.port != 0
        || state_out.port != 1
    {
        return None;
    }
    let data_bytes = ffi::read_slice(function, data.bytes).ok()?;
    let state_bytes = ffi::read_slice(function, state_in.bytes).ok()?;
    if data_bytes.len() as u64 != rows * 3 * width
        || state_bytes.len() != 4
        || (data_out.bytes.len as u64) < rows * 3 * width
        || (state_out.bytes.len as u64) < width
    {
        return None;
    }
    let relu: Vec<f32> = f32_words(&data_bytes)
        .into_iter()
        .map(|word| if word < 0.0 { 0.0 } else { word })
        .collect();
    let state = f32_words(&state_bytes).first()? + weight;
    Some(vec![
        ([rows, 3, 0, 0, 0, 0, 0, 0], f32_bytes(&relu)),
        ([1, 0, 0, 0, 0, 0, 0, 0], f32_bytes(&[state])),
    ])
}

fn f32_words(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

fn f32_bytes(words: &[f32]) -> Vec<u8> {
    words.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// One request's three answers, computed before anything is written: `(shape, bytes)` per output.
fn fixture_graph_answers(
    tensors: &[GraphTensorRepr],
    outputs: &[GraphOutputRepr],
    function: GroupFunction,
) -> Option<Vec<([u64; 8], Vec<u8>)>> {
    let [identity, state_in] = tensors else {
        return None;
    };
    let [identity_out, state_out, values_out] = outputs else {
        return None;
    };
    let width = 4_u64;
    let rows = identity.shape[0];
    if identity.port != 0
        || state_in.port != 1
        || identity.rank != 2
        || state_in.rank != 1
        || !(1..=4).contains(&rows)
        || identity.shape[1] != 3
        || identity.shape[2..].iter().any(|extent| *extent != 0)
        || state_in.shape != [1, 0, 0, 0, 0, 0, 0, 0]
        || identity_out.port != 0
        || state_out.port != 1
        || values_out.port != 2
    {
        return None;
    }
    let identity_bytes = ffi::read_slice(function, identity.bytes).ok()?;
    let state_bytes = ffi::read_slice(function, state_in.bytes).ok()?;
    if identity_bytes.len() as u64 != rows * 3 * width || state_bytes.len() != 4 {
        return None;
    }
    let first = *f32_words(&identity_bytes).first()?;
    // The value-dependent extent: the first element rounded down, which must lie in `[0, 8]`.
    if !first.is_finite() || first < 0.0 || first.floor() > 8.0 {
        return None;
    }
    let count = first.floor() as u64;
    // **Capacity at `max`** for the value-dependent output, and at the shape-derived extent for
    // the other two, before any work.
    if (identity_out.bytes.len as u64) < rows * 3 * width
        || (state_out.bytes.len as u64) < width
        || (values_out.bytes.len as u64) < 8 * width
    {
        return None;
    }
    let state = f32_words(&state_bytes).first()? + 1.0;
    let values = vec![count as f32; usize::try_from(count).ok()?];
    Some(vec![
        ([rows, 3, 0, 0, 0, 0, 0, 0], identity_bytes),
        ([1, 0, 0, 0, 0, 0, 0, 0], f32_bytes(&[state])),
        ([count, 0, 0, 0, 0, 0, 0, 0], f32_bytes(&values)),
    ])
}

extern "C" fn run_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::RunGraph;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        let Some(record) = state
            .workspaces
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
        else {
            return Status::INVALID;
        };
        if !record.graph {
            return Status::UNSUPPORTED;
        }
        if seat.workspace.generation() != state.generation
            || record.context != seat.security
            || record.device.generation() != seat.device_incarnation
            || record.released
            || record.model != Some(seat.model)
            || seat.slot >= record.policy.seats
        {
            return Status::DENIED;
        }
        let misanswer = state.behaviour.graph_misanswer;
        // An `onnx-graph` load runs only if it is the conformance head, with the weight its seal
        // verified; the fixture executes no other head.
        let onnx_weight = match state
            .models
            .get(&(seat.model.0.raw, seat.model.0.generation))
            .and_then(|model| {
                state
                    .model_loads
                    .get(&(model.load.0.raw, model.load.0.generation))
            }) {
            Some(session) => match &session.onnx {
                None => None,
                Some(onnx) if onnx.conformance => {
                    let Some(weight) = session
                        .arena
                        .as_ref()
                        .and_then(|arena| arena.get(..4))
                        .and_then(|word| word.try_into().ok())
                        .map(f32::from_le_bytes)
                    else {
                        return Status::INVALID;
                    };
                    Some(weight)
                }
                Some(_) => return Status::UNSUPPORTED,
            },
            None => return Status::INVALID,
        };
        drop(state);
        let Ok(requests) = ffi::with_slice_bounded(
            function,
            requests,
            crate::plugin::graph::GRAPH_MAX_REQUESTS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if requests.is_empty() {
            return Status::INVALID;
        }
        // **All or nothing**: every request's answers are computed before any output is written.
        let mut plans = Vec::with_capacity(requests.len());
        for request in &requests {
            if request.struct_size != std::mem::size_of::<GraphRequestRepr>() {
                return Status::INVALID;
            }
            let Ok(tensors) = ffi::read_slice(function, request.inputs) else {
                return Status::INVALID;
            };
            let lent = SliceRepr {
                ptr: request.outputs.ptr.cast_const(),
                len: request.outputs.len,
            };
            let Ok(outputs) = ffi::read_slice(function, lent) else {
                return Status::INVALID;
            };
            let answers = match onnx_weight {
                Some(weight) => onnx_conformance_answers(&tensors, &outputs, weight, function),
                None => fixture_graph_answers(&tensors, &outputs, function),
            };
            let Some(answers) = answers else {
                return Status::INVALID;
            };
            plans.push((outputs, answers));
        }
        for (request, (mut outputs, answers)) in requests.iter().zip(plans) {
            for (output, (shape, bytes)) in outputs.iter_mut().zip(answers) {
                if ffi::write_slice_within_call(function, output.bytes, &bytes).is_err() {
                    return Status::INVALID;
                }
                output.rank = if output.port == 0 { 2 } else { 1 };
                output.shape = shape;
                output.written = bytes.len() as u64;
                if output.port == 0 {
                    match misanswer {
                        GraphMisanswer::None | GraphMisanswer::ShortCount => {}
                        GraphMisanswer::OverReports => output.written += 4,
                        GraphMisanswer::WrongRank => output.rank = 3,
                        GraphMisanswer::TrailingDimension => output.shape[2] = 1,
                        GraphMisanswer::WrongSymbol => {
                            let rows = output.shape[0];
                            output.shape[0] = if rows < 4 { rows + 1 } else { rows - 1 };
                            output.written = output.shape[0] * 3 * 4;
                        }
                    }
                }
            }
            if ffi::write_slice_within_call(function, request.outputs, &outputs).is_err() {
                return Status::INVALID;
            }
        }
        let answered = requests.len() as u64 - u64::from(misanswer == GraphMisanswer::ShortCount);
        match ffi::write_out_within_call(function, out, answered) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// One output a graph call answered: its rank, shape and bytes.
type FixtureGraphOutput = (u32, [u64; 8], Vec<u8>);

/// **A graph call the fixture ran at its enqueue** (ABI 67): what `run_graph` answered, and each output's rank, shape and
/// bytes, which the collect writes into the destinations it is given.
#[derive(Debug)]
struct FixtureGraphTicket {
    status: Status,
    answered: u64,
    outputs: Vec<Vec<FixtureGraphOutput>>,
}

/// **Group 47's enqueue** (ABI 67): the call is run at once by `run_graph` into the fixture's own storage of the
/// capacities named, and kept under the ticket; at most two in flight (the ordinary `BUSY` past them).
extern "C" fn enqueue_graph(
    seat: *const SeatContextRepr,
    requests: SliceRepr<GraphRequestRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EnqueueGraph;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(context) = seat_context(seat, function) else {
            return Status::INVALID;
        };
        let key = (
            context.workspace.0.raw,
            context.workspace.0.generation,
            ticket,
        );
        {
            let state = state();
            if state.graph_tickets.contains_key(&key) {
                return Status::INVALID;
            }
            if state.graph_tickets.len() >= crate::plugin::graph::GRAPH_MAX_IN_FLIGHT {
                return Status::BUSY;
            }
        }
        let Ok(requests) = ffi::with_slice_bounded(
            function,
            requests,
            crate::plugin::graph::GRAPH_MAX_REQUESTS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        // the fixture's own storage: one buffer per output, of the capacity the caller named
        let mut storage: Vec<Vec<Vec<u8>>> = Vec::with_capacity(requests.len());
        let mut lent: Vec<Vec<GraphOutputRepr>> = Vec::with_capacity(requests.len());
        for request in &requests {
            let named = SliceRepr {
                ptr: request.outputs.ptr.cast_const(),
                len: request.outputs.len,
            };
            let Ok(outputs) = ffi::read_slice(function, named) else {
                return Status::INVALID;
            };
            storage.push(
                outputs
                    .iter()
                    .map(|output| vec![0_u8; output.bytes.len])
                    .collect(),
            );
            lent.push(outputs);
        }
        for (outputs, buffers) in lent.iter_mut().zip(storage.iter_mut()) {
            for (output, buffer) in outputs.iter_mut().zip(buffers.iter_mut()) {
                output.bytes = MutSliceRepr::of(buffer);
            }
        }
        let representations: Vec<GraphRequestRepr> = requests
            .iter()
            .zip(lent.iter_mut())
            .map(|(request, outputs)| GraphRequestRepr {
                struct_size: request.struct_size,
                inputs: request.inputs,
                outputs: MutSliceRepr::of(outputs),
            })
            .collect();
        let mut answered = 0_u64;
        let status = run_graph(seat, SliceRepr::of(&representations), &raw mut answered);
        let outputs = lent
            .iter()
            .zip(storage)
            .map(|(outputs, buffers)| {
                outputs
                    .iter()
                    .zip(buffers)
                    .map(|(output, mut bytes)| {
                        bytes.truncate(usize::try_from(output.written).unwrap_or(0));
                        (output.rank, output.shape, bytes)
                    })
                    .collect()
            })
            .collect();
        state().graph_tickets.insert(
            key,
            FixtureGraphTicket {
                status,
                answered,
                outputs,
            },
        );
        Status::OK
    })
}

/// **Group 47's poll** (ABI 67): a call the fixture holds was run at its enqueue, so it is done, or failed with its code.
extern "C" fn poll_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    out: *mut crate::plugin::repr::StepStateRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PollGraph;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(context) = seat_context(seat, function) else {
            return Status::INVALID;
        };
        let state = state();
        let Some(live) = state.graph_tickets.get(&(
            context.workspace.0.raw,
            context.workspace.0.generation,
            ticket,
        )) else {
            return Status::INVALID;
        };
        let answer = if live.status == Status::OK {
            crate::plugin::repr::StepStateRepr::done()
        } else {
            crate::plugin::repr::StepStateRepr::failed(live.status.0)
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **Group 47's collect** (ABI 67): the outputs the enqueue computed, written into the destinations given, and the ticket
/// retired; a call that failed answers its refusal.
extern "C" fn collect_graph(
    seat: *const SeatContextRepr,
    ticket: u64,
    requests: SliceRepr<GraphRequestRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CollectGraph;
        let Ok(context) = seat_context(seat, function) else {
            return Status::INVALID;
        };
        let Some(live) = state().graph_tickets.remove(&(
            context.workspace.0.raw,
            context.workspace.0.generation,
            ticket,
        )) else {
            return Status::INVALID;
        };
        if live.status != Status::OK {
            return live.status;
        }
        let Ok(requests) = ffi::with_slice_bounded(
            function,
            requests,
            crate::plugin::graph::GRAPH_MAX_REQUESTS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if requests.len() != live.outputs.len() {
            return Status::INVALID;
        }
        for (request, answers) in requests.iter().zip(&live.outputs) {
            let named = SliceRepr {
                ptr: request.outputs.ptr.cast_const(),
                len: request.outputs.len,
            };
            let Ok(mut outputs) = ffi::read_slice(function, named) else {
                return Status::INVALID;
            };
            if outputs.len() != answers.len() {
                return Status::INVALID;
            }
            for (output, (rank, shape, bytes)) in outputs.iter_mut().zip(answers) {
                if ffi::write_slice_within_call(function, output.bytes, bytes).is_err() {
                    return Status::INVALID;
                }
                output.rank = *rank;
                output.shape = *shape;
                output.written = bytes.len() as u64;
            }
            if ffi::write_slice_within_call(function, request.outputs, &outputs).is_err() {
                return Status::INVALID;
            }
        }
        match ffi::write_out_within_call(function, out, live.answered) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 67 graph-in-flight group (group 47), complete.
#[must_use]
pub fn tensor_graph_async_table() -> crate::plugin::api::TensorGraphAsyncApi {
    crate::plugin::api::TensorGraphAsyncApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TensorGraphAsyncApi>(),
        enqueue_graph: Some(enqueue_graph),
        poll_graph: Some(poll_graph),
        collect_graph: Some(collect_graph),
    }
}

/// The core group, complete.
#[must_use]
pub fn core_table() -> BackendApi {
    BackendApi {
        struct_size: std::mem::size_of::<BackendApi>(),
        create: Some(create),
        destroy: Some(destroy),
        probe: Some(probe),
        free_device_list: Some(free_device_list),
        get_descriptor: Some(get_descriptor),
        get_capabilities: Some(get_capabilities),
        open_device: Some(open_device),
        close_device: Some(close_device),
        set_lifecycle_phase: Some(set_lifecycle_phase),
    }
}

/// The telemetry group, complete.
#[must_use]
pub fn telemetry_table() -> TelemetryHealthApi {
    TelemetryHealthApi {
        struct_size: std::mem::size_of::<TelemetryHealthApi>(),
        device_metrics: Some(device_metrics),
        utilization: Some(utilization),
        health: Some(health),
        subscribe_events: Some(subscribe_events),
        wrong_answer_probes: Some(wrong_answer_probes),
    }
}

fn memory_table() -> MemoryApi {
    MemoryApi {
        struct_size: std::mem::size_of::<MemoryApi>(),
        alloc: Some(alloc),
        free: Some(free),
        copy: Some(copy),
        residency: Some(residency),
        import_external_memory: Some(import_external_memory),
        copy_from_host: Some(copy_from_host),
        copy_to_host: Some(copy_to_host),
    }
}

fn queues_table() -> QueuesEventsApi {
    QueuesEventsApi {
        struct_size: std::mem::size_of::<QueuesEventsApi>(),
        create_queue: Some(create_queue),
        destroy_queue: Some(destroy_queue),
        submit: Some(submit),
        query_event: Some(query_event),
        wait_event: Some(wait_event),
        cancel_event: Some(cancel_event),
        register_callback: Some(register_callback),
        unregister_callback: Some(unregister_callback),
    }
}

fn executable_table() -> ExecutableApi {
    ExecutableApi {
        struct_size: std::mem::size_of::<ExecutableApi>(),
        compile_region: Some(compile_region),
        load_region: Some(load_region),
        unload_region: Some(unload_region),
        get_binding_schema: Some(get_binding_schema),
        bind: Some(bind),
        prepare_rebind: Some(prepare_rebind),
        publish_rebind: Some(publish_rebind),
        abort_rebind: Some(abort_rebind),
        execute: Some(execute),
        invalidate_executable: Some(invalidate_executable),
    }
}

fn state_table() -> StateApi {
    StateApi {
        struct_size: std::mem::size_of::<StateApi>(),
        materialize_state: Some(materialize_state),
        bind_state: Some(bind_state),
        fork_state: Some(fork_state),
        append_state: Some(append_state),
        checkpoint_state: Some(checkpoint_state),
        export_state: Some(export_state),
        import_state: Some(import_state),
        release_state: Some(release_state),
        maintenance_commit: Some(maintenance_commit),
    }
}

fn tiering_table() -> StateTieringApi {
    StateTieringApi {
        struct_size: std::mem::size_of::<StateTieringApi>(),
        enumerate_tiers: Some(enumerate_tiers),
        reserve_blocks: Some(reserve_blocks),
        prefetch_blocks: Some(prefetch_blocks),
        writeback_blocks: Some(writeback_blocks),
        evict_blocks: Some(evict_blocks),
        query_residency: Some(query_residency),
        repair_replica: Some(repair_replica),
    }
}

fn persistent_table() -> PersistentStateApi {
    PersistentStateApi {
        struct_size: std::mem::size_of::<PersistentStateApi>(),
        open_store: Some(open_store),
        close_store: Some(close_store),
        commit_manifest: Some(commit_manifest),
        read_block: Some(read_block),
        write_block: Some(write_block),
        durability_proof: Some(durability_proof),
        crypto_erase: Some(crypto_erase),
    }
}

fn recovery_table() -> BackendAttemptRecoveryApi {
    BackendAttemptRecoveryApi {
        struct_size: std::mem::size_of::<BackendAttemptRecoveryApi>(),
        get_backend_incarnation: Some(get_backend_incarnation),
        get_recovery_domain: Some(get_recovery_domain),
        get_recoverable_incarnations: Some(get_recoverable_incarnations),
        free_recoverable_incarnations: Some(free_recoverable_incarnations),
        get_recovery_position: Some(get_recovery_position),
        get_operation_capability: Some(get_operation_capability),
        query_attempt_status: Some(query_attempt_status),
        dispatch_deduplicated: Some(dispatch_deduplicated),
        free_attempt_result: Some(free_attempt_result),
    }
}

// ---- model execution state (ADR-0034 Stage 2, group 15) ---------------------------------------

/// How many positions one block of the fixture's pool holds.
pub const FIXTURE_BLOCK_POSITIONS: u64 = 16;
/// How many blocks the fixture's pool holds in all.
pub const FIXTURE_POOL_BLOCKS: u64 = 64;
/// The narrowest prefill chunk the fixture's grid can start.
pub const FIXTURE_MINIMUM_PREFILL_CHUNK: u64 = 128;
/// What one block of a prefix costs in the fixture's host store.
pub const FIXTURE_PREFIX_BYTES_PER_BLOCK: u64 = 32 * FIXTURE_BLOCK_POSITIONS;
/// How many of the widest prefixes the fixture's store holds when it is empty.
pub const FIXTURE_PARKED_PREFIX_CAPACITY: u64 = 4;
/// The widest parked prefix the fixture's store can hold.
pub const FIXTURE_WIDEST_PARKED_PREFIX_BYTES: u64 = FIXTURE_PREFIX_BYTES_PER_BLOCK * 8;
/// The fixture store's byte budget: room for [`FIXTURE_PARKED_PREFIX_CAPACITY`] of the widest
/// prefixes. A budget in bytes, as the AMD store's is, so parking a prefix moves the capacity a
/// seat reports by the room it took.
const FIXTURE_PARKED_STORE_BYTES: u64 =
    FIXTURE_PARKED_PREFIX_CAPACITY * FIXTURE_WIDEST_PARKED_PREFIX_BYTES;

/// The device time the fixture reports for a step of `tokens` tokens, in nanoseconds (ADR-0037).
///
/// A value no host clock would produce — a millisecond and a microsecond a token, exactly — so a
/// caller that reports its own wall time instead of the backend's word differs from it by value.
#[must_use]
pub const fn fixture_step_occupancy(tokens: u64) -> u64 {
    1_000_000_u64.saturating_add(tokens.saturating_mul(1_000))
}

/// The seat and token count of a `TFS2` step header, or `None` for any other bytes.
fn seat_step_header(bytes: &[u8]) -> Option<(u32, u32)> {
    let word = |at: usize| {
        bytes
            .get(at..at.checked_add(4)?)
            .and_then(|word| <[u8; 4]>::try_from(word).ok())
            .map(u32::from_le_bytes)
    };
    if word(0)? != crate::plugin::repr::STEP_PAYLOAD_SEAT_MAGIC {
        return None;
    }
    Some((
        word(crate::plugin::repr::STEP_PAYLOAD_SEAT_OFFSET)?,
        word(4)?,
    ))
}

/// Every batched decode that landed rows since the fixture was last configured, in order, as the
/// `(slot, token, position)` of each of its steps.
///
/// What a test reads to prove a batch is dispatched once and claimed over several turns: a step
/// that reaches the backend in two dispatches is a seat that folded the same token twice.
#[must_use]
pub fn batched_steps() -> Vec<Vec<(u32, u32, u64)>> {
    state().batched_log.clone()
}

/// Every `commit_verified` call the fixture accepted since it was last configured, in order, as
/// the `(slot, kept)` of each of its commits: what a test reads to prove a round's commits reach
/// the backend together.
#[must_use]
pub fn committed_batches() -> Vec<Vec<(u32, u64)>> {
    state().commit_log.clone()
}

/// Whether an out-parameter can be written, checked before a call changes anything: a call
/// whose answer cannot be delivered is refused whole, as `INVALID`, with no effect. The same
/// both-or-neither rule `tenta-backend-amd`'s tables apply.
fn can_write<T>(pointer: *mut T) -> bool {
    !pointer.is_null() && (pointer as usize).is_multiple_of(std::mem::align_of::<T>())
}

/// The prefix-store byte budget of one workspace: what `set_prefix_store_budget` set, or the
/// store the fixture has always held.
fn prefix_budget_of(state: &FixtureState, workspace: WorkspaceHandle) -> u64 {
    state
        .prefix_budgets
        .get(&(workspace.0.raw, workspace.0.generation))
        .copied()
        .unwrap_or(FIXTURE_PARKED_STORE_BYTES)
}

/// The bytes the store already holds for one workspace.
fn parked_bytes_in(state: &FixtureState, workspace: WorkspaceHandle) -> u64 {
    state
        .parked
        .iter()
        .filter(|((raw, generation, _), _)| {
            *raw == workspace.0.raw && *generation == workspace.0.generation
        })
        .map(|(_, record)| record.bytes.len() as u64)
        .sum()
}

/// Whether a prefix of `bytes` fits the store beside what it holds: not empty, not wider than the
/// widest prefix, and inside the byte budget.
fn parked_fits(held: u64, bytes: u64, budget: u64) -> bool {
    bytes != 0
        && bytes <= FIXTURE_WIDEST_PARKED_PREFIX_BYTES
        && held.saturating_add(bytes) <= budget
}

/// The token a batched step carries when the fixture is to prepare **no** row for it.
///
/// A caller-controlled absence rather than a behaviour flag, so one call can ask for a genuine
/// subset and the presence bytes it answers with can be compared against what was asked.
pub const FIXTURE_ABSENT_STEP_TOKEN: u32 = u32::MAX;

/// The byte a prepared row holds at `index`, for the step this row was computed for.
///
/// Position-dependent and keyed on the whole triple, which is what makes the pairing checkable by
/// value: a row handed to the wrong step differs at the first index.
#[must_use]
pub fn batched_row_byte(slot: u32, token: u32, position: u64, index: usize) -> u8 {
    let mixed = u64::from(slot)
        .wrapping_mul(0x9E37_79B9)
        .wrapping_add(u64::from(token).wrapping_mul(0x85EB_CA6B))
        .wrapping_add(position.wrapping_mul(0xC2B2_AE35))
        .wrapping_add(index as u64);
    (mixed ^ (mixed >> 17)) as u8
}

/// **What makes one resident model's rows its own**: the byte mixed into every row a bound
/// executable answers, at row-relative `index`, for the model sealed `ordinal`-th in this
/// configuration.
///
/// The fixture admits one canonical artifact, so two resident models hold the same bytes and only
/// their identity tells them apart. The first model sealed mixes in nothing, so every witness
/// written against one resident model reads exactly the rows it always read; every later one
/// changes every byte (the salt is never zero), so a step answered by another model's executable,
/// workspace or binding differs at index zero.
#[must_use]
pub fn resident_model_salt(ordinal: u32, index: usize) -> u8 {
    if ordinal == 0 {
        return 0;
    }
    let mixed = u64::from(ordinal)
        .wrapping_mul(0xD6E8_FEB8_6659_FD93)
        .wrapping_add(index as u64);
    ((mixed ^ (mixed >> 29)) as u8) | 1
}

/// The sealing ordinal of a model this configuration holds, released or not, or `None`.
#[must_use]
pub fn resident_model_ordinal(model: ModelHandle) -> Option<u32> {
    state()
        .models
        .get(&(model.0.raw, model.0.generation))
        .map(|record| record.ordinal)
}

/// The ordinal of the model an executable was bound to, if it was bound to one this configuration
/// still holds.
fn bound_ordinal(state: &FixtureState, executable: (u64, u64)) -> Option<u32> {
    let (model, _) = state.model_bindings.get(&executable)?;
    state
        .models
        .get(&(model.0.raw, model.0.generation))
        .map(|record| record.ordinal)
}

/// What a prefix of `positions` positions costs in the fixture's store: a whole number of blocks,
/// or zero for a count that is not one — the same rule `SeatCapacityRepr::prefix_bytes` states.
#[must_use]
pub fn fixture_prefix_bytes(positions: u64) -> u64 {
    if positions == 0 || !positions.is_multiple_of(FIXTURE_BLOCK_POSITIONS) {
        return 0;
    }
    (positions / FIXTURE_BLOCK_POSITIONS).saturating_mul(FIXTURE_PREFIX_BYTES_PER_BLOCK)
}

/// The bytes the fixture parks for a prefix of `positions` positions on `slot`.
///
/// Keyed on the slot, so a park that captured the wrong seat reads back as different bytes.
#[must_use]
pub fn parked_prefix_bytes(slot: u32, positions: u64) -> Vec<u8> {
    let length = usize::try_from(fixture_prefix_bytes(positions)).unwrap_or(0);
    (0..length)
        .map(|index| batched_row_byte(slot, 0, positions, index))
        .collect()
}

/// The blocks a span of `positions` positions occupies in the fixture's pool.
fn blocks_for(positions: u64) -> u64 {
    positions.div_ceil(FIXTURE_BLOCK_POSITIONS)
}

/// Reads and admits one seat context, or the status that says why it could not be read.
fn seat_context(
    pointer: *const SeatContextRepr,
    function: GroupFunction,
) -> Result<SeatContextRepr, Status> {
    let seat = ffi::read_in_within_call(function, pointer).map_err(|_| Status::INVALID)?;
    seat.admit(function).map_err(|_| Status::INVALID)?;
    Ok(seat)
}

/// Reads and admits one prefix context.
fn prefix_context(
    pointer: *const PrefixContextRepr,
    function: GroupFunction,
) -> Result<PrefixContextRepr, Status> {
    let prefix = ffi::read_in_within_call(function, pointer).map_err(|_| Status::INVALID)?;
    prefix.admit(function).map_err(|_| Status::INVALID)?;
    Ok(prefix)
}

/// Refuses a workspace this fixture does not hold under this envelope, and answers its seat count.
fn admitted_workspace(
    state: &FixtureState,
    model: ModelHandle,
    workspace: WorkspaceHandle,
    security: SecurityEnvelope,
    device_incarnation: u64,
) -> Result<u32, Status> {
    let record = state
        .workspaces
        .get(&(workspace.0.raw, workspace.0.generation))
        .ok_or(Status::INVALID)?;
    if workspace.generation() != state.generation
        || record.context != security
        || record.device.generation() != device_incarnation
        || record.released
        || record.model != Some(model)
    {
        return Err(Status::DENIED);
    }
    // No decoder word answers on a graph's workspace (ADR-0045).
    if record.graph {
        return Err(Status::UNSUPPORTED);
    }
    Ok(record.policy.seats)
}

/// Refuses a slot outside the workspace's declared seats.
fn admitted_slot(seats: u32, slot: u32) -> Result<(), Status> {
    if slot >= seats {
        return Err(Status::INVALID);
    }
    Ok(())
}

/// **Refuses a word naming a verify-pending seat** (ABI 20): `BUSY`, the status for a seat
/// something live still holds. Only `commit_verified` and `release_seat` end a pending verify, and
/// neither asks this.
fn refuse_pending(
    state: &FixtureState,
    workspace: WorkspaceHandle,
    slot: u32,
) -> Result<(), Status> {
    let key = (workspace.0.raw, workspace.0.generation, slot);
    // verify-pending, or import-pending between the windows of a chain (ABI 60)
    if state
        .seats
        .get(&key)
        .is_some_and(|record| record.verify.is_some())
        || state.import_chains.contains_key(&key)
    {
        return Err(Status::BUSY);
    }
    Ok(())
}

extern "C" fn bind_model(executable: ExecutableHandle, seat: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::BindModel;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        if let Err(status) = refuse_pending(&state, seat.workspace, seat.slot) {
            return status;
        }
        if executable.is_null() || executable.generation() != state.generation {
            return Status::INVALID;
        }
        state.model_bindings.insert(
            (executable.0.raw, executable.0.generation),
            (seat.model, seat.workspace),
        );
        Status::OK
    })
}

extern "C" fn reserve_seat(
    seat: *const SeatContextRepr,
    positions: u64,
    out: *mut SeatReservationRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ReserveSeat;
        if !can_write(out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        if let Err(status) = refuse_pending(&state, seat.workspace, seat.slot) {
            return status;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        let wanted = blocks_for(positions);
        let held_elsewhere: u64 = state
            .seats
            .iter()
            .filter(|((raw, generation, slot), _)| {
                *raw == seat.workspace.0.raw
                    && *generation == seat.workspace.0.generation
                    && *slot != seat.slot
            })
            .map(|(_, record)| record.blocks)
            .sum();
        let available = FIXTURE_POOL_BLOCKS.saturating_sub(held_elsewhere);
        let kept = state.behaviour.blocks_for_each_waiting * u64::from(seat.waiting);
        let narrowed = state.behaviour.narrows_beside_waiting && seat.waiting > 0;
        let available = available.saturating_sub(kept);
        let granted = wanted <= available;
        if granted || (state.behaviour.keeps_a_short_promise && seat.waiting > 0) {
            let record = state.seats.entry(key).or_default();
            record.blocks = wanted;
            record.promised = wanted;
        } else if let Some(sentence) = state.behaviour.short_promise_record {
            let memory = crate::plugin::repr::RefusalReasonRepr::MEMORY;
            state.last_refusal = Some((memory, sentence.to_owned()));
        }
        let answer = SeatReservationRepr {
            struct_size: std::mem::size_of::<SeatReservationRepr>(),
            granted: u32::from(granted),
            prompt_word: u32::from(granted && narrowed),
            blocks_wanted: wanted,
            blocks_available: available,
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn truncate_seat(seat: *const SeatContextRepr, positions: u64, out: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::TruncateSeat;
        if !can_write(out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        // a truncate between the windows of an import chain ends it, the seat holding nothing (ABI 60)
        if state.import_chains.remove(&key).is_some() {
            state.seats.remove(&key);
        }
        if let Err(status) = refuse_pending(&state, seat.workspace, seat.slot) {
            return status;
        }
        let never_rewind = state.behaviour.seats_never_rewind;
        let record = state.seats.entry(key).or_default();
        if never_rewind && positions != 0 && positions < record.positions {
            return Status::INVALID;
        }
        let kept = blocks_for(positions);
        let recovered = record.blocks.saturating_sub(kept);
        record.blocks = record.blocks.min(kept);
        record.positions = record.positions.min(positions);
        drop(state);
        match ffi::write_out_within_call(function, out, recovered) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_seat_capacity(
    seat: *const SeatContextRepr,
    capacity_out: *mut SeatCapacityRepr,
    placement_out: *mut PlacementReportRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetSeatCapacity;
        // Both out-parameters are checked before anything is read: the pair is written whole or
        // not at all.
        if !can_write(capacity_out) || !can_write(placement_out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        if state.behaviour.lost {
            return Status::DEVICE_LOST;
        }
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        if let Err(status) = refuse_pending(&state, seat.workspace, seat.slot) {
            return status;
        }
        let Some(policy) = state
            .workspaces
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .map(|record| record.policy)
        else {
            return Status::INVALID;
        };
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        let held = state.seats.get(&key).map_or(0, |record| record.blocks);
        // **How many more of the widest prefixes the store has room for**, as AMD answers it: the
        // byte budget left over by what is parked, divided by the widest prefix. A park moves it.
        let parked_room = prefix_budget_of(&state, seat.workspace)
            .saturating_sub(parked_bytes_in(&state, seat.workspace))
            / FIXTURE_WIDEST_PARKED_PREFIX_BYTES;
        let capacity = SeatCapacityRepr {
            struct_size: std::mem::size_of::<SeatCapacityRepr>(),
            held_blocks: held,
            pool_blocks: FIXTURE_POOL_BLOCKS,
            minimum_prefill_chunk: FIXTURE_MINIMUM_PREFILL_CHUNK,
            prefix_bytes_per_block: FIXTURE_PREFIX_BYTES_PER_BLOCK,
            prefix_block_positions: FIXTURE_BLOCK_POSITIONS,
            parked_prefix_capacity: parked_room,
            widest_parked_prefix_bytes: FIXTURE_WIDEST_PARKED_PREFIX_BYTES,
        };
        let used: u64 = state
            .seats
            .iter()
            .filter(|((raw, generation, _), _)| {
                *raw == seat.workspace.0.raw && *generation == seat.workspace.0.generation
            })
            .map(|(_, record)| record.blocks)
            .sum();
        // Both halves are read here, under one lock, off the same pool: that is why the two
        // structures are answered by one function and not by two.
        let (store_blocks, store_free) = state.behaviour.placement_store;
        let leaving = state.behaviour.placement_leaving;
        let placement = PlacementReportRepr {
            struct_size: std::mem::size_of::<PlacementReportRepr>(),
            blocks: FIXTURE_POOL_BLOCKS,
            free: FIXTURE_POOL_BLOCKS.saturating_sub(used),
            cache_bytes: FIXTURE_POOL_BLOCKS * FIXTURE_PREFIX_BYTES_PER_BLOCK,
            asked_kind: policy.pool_kind,
            asked_reserved: 0,
            asked_value: match policy.pool_kind {
                WorkspacePolicyRepr::POOL_POSITIONS | WorkspacePolicyRepr::POOL_FIT_BUDGET => {
                    policy.pool_value
                }
                _ => 0,
            },
            fitted_present: 1,
            card_free_present: 1,
            kfd_available: FIXTURE_ARENA_BYTES as u64,
            card_free: FIXTURE_ARENA_BYTES as u64,
            fitted_to_present: 1,
            reserved: 0,
            fitted_to: FIXTURE_ARENA_BYTES as u64,
            store_blocks,
            store_free,
            leaving,
        };
        drop(state);
        if ffi::write_out_within_call(function, placement_out, placement).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, capacity_out, capacity) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The preamble every prefix operation makes: read, admit, and check the workspace.
fn prefix_preamble(
    prefix: *const PrefixContextRepr,
    function: GroupFunction,
) -> Result<PrefixContextRepr, Status> {
    let prefix = prefix_context(prefix, function)?;
    let state = state();
    let seats = admitted_workspace(
        &state,
        prefix.model,
        prefix.workspace,
        prefix.security,
        prefix.device_incarnation,
    )?;
    // Every prefix operation names a seat the workspace holds, including the three that act on the
    // store alone: a slot outside the workspace is a caller defect, whichever call carries it.
    admitted_slot(seats, prefix.slot)?;
    refuse_pending(&state, prefix.workspace, prefix.slot)?;
    Ok(prefix)
}

extern "C" fn park_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ParkPrefix;
        if !can_write(out) {
            return Status::INVALID;
        }
        let prefix = match prefix_preamble(prefix, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let held = parked_bytes_in(&state, prefix.workspace);
        // The bytes are the named seat's, so a park that captured another seat reads back wrong.
        // A seat that cannot rewind is parked whole, exactly where it stands, or not at all: its
        // blocks cover its positions whatever the count.
        let covered = if state.behaviour.seats_never_rewind {
            blocks_for(prefix.positions).saturating_mul(FIXTURE_BLOCK_POSITIONS)
        } else {
            prefix.positions
        };
        let bytes = parked_prefix_bytes(prefix.slot, covered);
        let stands = state
            .seats
            .get(&(
                prefix.workspace.0.raw,
                prefix.workspace.0.generation,
                prefix.slot,
            ))
            .map_or(0, |record| record.positions);
        let whole = !state.behaviour.seats_never_rewind || stands == prefix.positions;
        // No room is an answer the caller acts on, not a refusal: a store that refused here would
        // make the caller take an error where it should prefill. A count that is not a whole
        // number of blocks cannot be parked and is a miss for the same reason.
        let landed = whole
            && parked_fits(
                held,
                bytes.len() as u64,
                prefix_budget_of(&state, prefix.workspace),
            );
        if landed {
            state.parked.insert(
                (
                    prefix.workspace.0.raw,
                    prefix.workspace.0.generation,
                    prefix.handle,
                ),
                ParkedPrefix {
                    positions: prefix.positions,
                    bytes,
                },
            );
        }
        drop(state);
        match ffi::write_out_within_call(function, out, u32::from(landed)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn unpark_prefix(prefix: *const PrefixContextRepr, out: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::UnparkPrefix;
        if !can_write(out) {
            return Status::INVALID;
        }
        let prefix = match prefix_preamble(prefix, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let key = (
            prefix.workspace.0.raw,
            prefix.workspace.0.generation,
            prefix.handle,
        );
        let positions = state.parked.get(&key).map_or(0, |record| record.positions);
        if positions > 0 {
            let seat = state
                .seats
                .entry((
                    prefix.workspace.0.raw,
                    prefix.workspace.0.generation,
                    prefix.slot,
                ))
                .or_default();
            seat.positions = positions;
            seat.blocks = seat.blocks.max(blocks_for(positions));
        }
        drop(state);
        match ffi::write_out_within_call(function, out, positions) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn drop_parked_prefix(prefix: *const PrefixContextRepr, out: *mut u32) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::DropParkedPrefix;
        if !can_write(out) {
            return Status::INVALID;
        }
        let prefix = match prefix_preamble(prefix, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let held = state
            .parked
            .remove(&(
                prefix.workspace.0.raw,
                prefix.workspace.0.generation,
                prefix.handle,
            ))
            .is_some();
        drop(state);
        match ffi::write_out_within_call(function, out, u32::from(held)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn read_parked_prefix(
    prefix: *const PrefixContextRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ReadParkedPrefix;
        if !can_write(out) {
            return Status::INVALID;
        }
        let prefix = match prefix_preamble(prefix, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        let record = state
            .parked
            .get(&(
                prefix.workspace.0.raw,
                prefix.workspace.0.generation,
                prefix.handle,
            ))
            .cloned();
        drop(state);
        let Some(record) = record else {
            // A handle this store does not hold is a miss and not a refusal.
            return match ffi::write_out_within_call(function, out, 0_u64) {
                Ok(()) => Status::OK,
                Err(_) => Status::INVALID,
            };
        };
        // A buffer shorter than the prefix is refused by name; it is never a truncated read.
        if destination.len < record.bytes.len() {
            return Status::INVALID;
        }
        if ffi::write_slice_within_call(function, destination, &record.bytes).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, out, record.positions) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn admit_parked_prefix(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::AdmitParkedPrefix;
        if !can_write(out) {
            return Status::INVALID;
        }
        let prefix = match prefix_preamble(prefix, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(bytes) = ffi::read_slice(function, bytes) else {
            return Status::INVALID;
        };
        let mut state = state();
        let held = parked_bytes_in(&state, prefix.workspace);
        let expected = fixture_prefix_bytes(prefix.positions);
        if expected == 0 || bytes.len() as u64 != expected {
            return Status::INVALID;
        }
        let fitted = parked_fits(
            held,
            bytes.len() as u64,
            prefix_budget_of(&state, prefix.workspace),
        );
        if fitted {
            state.parked.insert(
                (
                    prefix.workspace.0.raw,
                    prefix.workspace.0.generation,
                    prefix.handle,
                ),
                ParkedPrefix {
                    positions: prefix.positions,
                    bytes,
                },
            );
        }
        drop(state);
        match ffi::write_out_within_call(function, out, u32::from(fitted)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The body `restore_prefix_bytes` and `graft_prefix_bytes` share.
///
/// One body because the fixture's cache is the same cache in both cases; what differs is the
/// contract the caller states, and the caller's `was_at`/`at` are carried into the seat record so a
/// graft that came from another position is distinguishable from a plain restore.
fn write_prefix_into_seat(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
    function: GroupFunction,
) -> Status {
    if !can_write(out) {
        return Status::INVALID;
    }
    let prefix = match prefix_preamble(prefix, function) {
        Ok(value) => value,
        Err(status) => return status,
    };
    let Ok(bytes) = ffi::read_slice(function, bytes) else {
        return Status::INVALID;
    };
    let expected = fixture_prefix_bytes(prefix.positions);
    let written = expected != 0 && bytes.len() as u64 == expected;
    if written {
        let mut state = state();
        let seat = state
            .seats
            .entry((
                prefix.workspace.0.raw,
                prefix.workspace.0.generation,
                prefix.slot,
            ))
            .or_default();
        seat.positions = prefix.at.saturating_add(prefix.positions);
        seat.blocks = seat.blocks.max(blocks_for(seat.positions));
    }
    match ffi::write_out_within_call(function, out, u32::from(written)) {
        Ok(()) => Status::OK,
        Err(_) => Status::INVALID,
    }
}

extern "C" fn restore_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    ffi::guard(|| write_prefix_into_seat(prefix, bytes, out, GroupFunction::RestorePrefixBytes))
}

extern "C" fn graft_prefix_bytes(
    prefix: *const PrefixContextRepr,
    bytes: SliceRepr<u8>,
    out: *mut u32,
) -> Status {
    ffi::guard(|| write_prefix_into_seat(prefix, bytes, out, GroupFunction::GraftPrefixBytes))
}

extern "C" fn decode_batched(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::DecodeBatched;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || presence.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        if steps.is_empty() || presence.len != steps.len() {
            return Status::INVALID;
        }
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if steps.len() > seats as usize {
            return Status::INVALID;
        }
        let executable_key = (executable.0.raw, executable.0.generation);
        // An executable that has not been bound to this pair cannot name which model's rows these
        // are, which is exactly the ambiguity `bind_model` exists to remove.
        if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
            return Status::INVALID;
        }
        let Some((allocation, extent)) = state.bound_outputs.get(&executable_key).copied() else {
            return Status::INVALID;
        };
        let row_bytes = extent / (seats as usize).max(1);
        if row_bytes == 0 {
            return Status::INVALID;
        }
        // **The whole batch is admitted before the first seat moves.** A step outside the seats,
        // a malformed one or a slot named twice refuses the batch with nothing written, so a
        // refusal never leaves some seats advanced and others not.
        for (index, step) in steps.iter().enumerate() {
            if step.admit().is_err()
                || step.slot >= seats
                || steps
                    .get(..index)
                    .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
            {
                return Status::INVALID;
            }
        }
        if let Some(status) = steps
            .iter()
            .find_map(|step| refuse_pending(&state, seat.workspace, step.slot).err())
        {
            return status;
        }
        let ordinal = bound_ordinal(&state, executable_key).unwrap_or(0);
        let mut marks = Vec::with_capacity(steps.len());
        let mut rows: Vec<u8> = Vec::new();
        for step in &steps {
            // The absent token is how a caller asks for a genuine subset. Every other step gets a
            // row, packed in submitted order among the present ones.
            if step.token == FIXTURE_ABSENT_STEP_TOKEN {
                marks.push(0_u8);
                continue;
            }
            marks.push(1_u8);
            for index in 0..row_bytes {
                rows.push(
                    batched_row_byte(step.slot, step.token, step.position, index)
                        ^ resident_model_salt(ordinal, index),
                );
            }
        }
        let Some(destination) = state
            .arena
            .get_mut(&allocation)
            .and_then(|whole| whole.get_mut(..rows.len()))
        else {
            return Status::INVALID;
        };
        destination.copy_from_slice(&rows);
        // The seats move only once every row has landed. One dispatch, so every seat it moved
        // reports the whole batch's device time as its last step's.
        let batch_occupancy =
            fixture_step_occupancy(marks.iter().filter(|mark| **mark == 1).count() as u64);
        for (step, mark) in steps.iter().zip(&marks) {
            if *mark != 1 {
                continue;
            }
            state.occupancy.insert(
                (seat.workspace.0.raw, seat.workspace.0.generation, step.slot),
                batch_occupancy,
            );
            let record = state
                .seats
                .entry((seat.workspace.0.raw, seat.workspace.0.generation, step.slot))
                .or_default();
            record.positions = step.position.saturating_add(1);
            record.blocks = record.blocks.max(blocks_for(record.positions));
        }
        state.batched_log.push(
            steps
                .iter()
                .map(|step| (step.slot, step.token, step.position))
                .collect(),
        );
        drop(state);
        let written = marks.iter().filter(|mark| **mark == 1).count() as u64;
        if ffi::write_slice_within_call(function, presence, &marks).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The row one step of `(slot, token, position)` answers**, as the words `step_rows` writes:
/// `decode_batched`'s bytes for the triple, mixed with the bound model's salt. One function for
/// both step words and `verify_rows`, so a verified row is a stepped row by construction of the
/// arithmetic — and only the positions a caller names can make the two differ.
fn fixture_step_row(
    slot: u32,
    token: u32,
    position: u64,
    ordinal: u32,
    row_words: usize,
) -> Vec<f32> {
    let mut words = Vec::with_capacity(row_words);
    for word in 0..row_words {
        let mut bytes = [0_u8; 4];
        for (lane, byte) in bytes.iter_mut().enumerate() {
            let index = word * 4 + lane;
            *byte = batched_row_byte(slot, token, position, index)
                ^ resident_model_salt(ordinal, index);
        }
        words.push(f32::from_bits(u32::from_le_bytes(bytes)));
    }
    words
}

/// **The ADR-0038 step word**: the rows `decode_batched` would have written, as the words they are,
/// into storage the caller owns.
///
/// The bytes are the same bytes, word for word: a caller that ran `decode_batched` and copied the
/// output allocation back gets a row whose bit patterns equal this one's, which is what makes the
/// new road a road to the same answer and not a second answer. The row's width is taken from the
/// executable's bound output window, exactly as `decode_batched` takes it, and destinations that
/// are not one row per step at that width are refused before any seat moves.
extern "C" fn step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::StepRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || presence.ptr.is_null() || rows.ptr.is_null() {
            return Status::INVALID;
        }
        let Ok(destinations) = ffi::read_slice(function, rows) else {
            return Status::INVALID;
        };
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let (marks, answers) =
            match fixture_step_rows(&seat, executable, &steps, presence.len, |row_words| {
                destinations.len() == steps.len()
                    && destinations.iter().all(|row| row.len == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let written = marks.iter().filter(|mark| **mark == 1).count() as u64;
        for (destination, words) in destinations.iter().zip(&answers) {
            if words.is_empty() {
                continue;
            }
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        if ffi::write_slice_within_call(function, presence, &marks).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The body `step_rows` and `step_greedy` share**: every check of the steps against the bound
/// seats, the presence mark and row of each step (an absent step's row empty) and the seats moved.
/// `admit_rows` is asked, with the row width, whether the caller's destinations fit, before any
/// seat moves. Every row is built before any of them is written: a refusal half way through would
/// leave some destinations written and the caller told nothing.
fn fixture_step_rows(
    seat: &SeatContextRepr,
    executable: ExecutableHandle,
    steps: &[BatchedStepRepr],
    presence_len: usize,
    admit_rows: impl Fn(usize) -> bool,
) -> Result<(Vec<u8>, Vec<Vec<f32>>), Status> {
    let function = GroupFunction::StepRows;
    if steps.is_empty() || presence_len != steps.len() {
        return Err(Status::INVALID);
    }
    let mut state = state();
    if let Some(status) = refuses_model(&mut state, function, seat.model) {
        return Err(status);
    }
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    if steps.len() > seats as usize {
        return Err(Status::INVALID);
    }
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    let Some((_, extent)) = state.bound_outputs.get(&executable_key).copied() else {
        return Err(Status::INVALID);
    };
    // a row is the bound window's share a seat, or the whole window where the host cut it to one row (a backend whose
    // row words read no window: every backend since 2026-11-16), whichever the caller's destinations are
    let share = extent / (seats as usize).max(1) / 4;
    let Some(row_words) = [share, extent / 4]
        .into_iter()
        .find(|words| *words != 0 && admit_rows(*words))
    else {
        return Err(Status::INVALID);
    };
    for (index, step) in steps.iter().enumerate() {
        if step.admit().is_err()
            || step.slot >= seats
            || steps
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
        {
            return Err(Status::INVALID);
        }
    }
    if let Some(status) = steps
        .iter()
        .find_map(|step| refuse_pending(&state, seat.workspace, step.slot).err())
    {
        return Err(status);
    }
    // A seat that cannot rewind steps exactly where it stands once it has stepped.
    if state.behaviour.seats_never_rewind
        && steps.iter().any(|step| {
            step.token != FIXTURE_ABSENT_STEP_TOKEN
                && state
                    .seats
                    .get(&(seat.workspace.0.raw, seat.workspace.0.generation, step.slot))
                    .is_some_and(|record| {
                        record.positions != 0 && record.positions != step.position
                    })
        })
    {
        return Err(Status::INVALID);
    }
    let ordinal = bound_ordinal(&state, executable_key).unwrap_or(0);
    let short = state.behaviour.step_rows_writes_a_short_row;
    let nan_from = state.behaviour.nan_rows_of_seat;
    let mut marks = Vec::with_capacity(steps.len());
    let mut answers: Vec<Vec<f32>> = Vec::with_capacity(steps.len());
    for step in steps {
        // The absent token is how a caller asks for a genuine subset. A row nobody asked for is
        // not a row this fixture writes, and the presence byte is what says so.
        if step.token == FIXTURE_ABSENT_STEP_TOKEN {
            marks.push(0_u8);
            answers.push(Vec::new());
            continue;
        }
        marks.push(1_u8);
        let mut words = fixture_step_row(step.slot, step.token, step.position, ordinal, row_words);
        if nan_from.is_some_and(|(slot, from)| slot == step.slot && step.position >= from) {
            words.fill(f32::NAN);
            if state.behaviour.nan_rows_keep_a_masked_word
                && let Some(word) = words.first_mut()
            {
                *word = f32::NEG_INFINITY;
            }
        }
        if short {
            words.pop();
        }
        answers.push(words);
    }
    let batch_occupancy =
        fixture_step_occupancy(marks.iter().filter(|mark| **mark == 1).count() as u64);
    for (step, mark) in steps.iter().zip(&marks) {
        if *mark != 1 {
            continue;
        }
        state.occupancy.insert(
            (seat.workspace.0.raw, seat.workspace.0.generation, step.slot),
            batch_occupancy,
        );
        let record = state
            .seats
            .entry((seat.workspace.0.raw, seat.workspace.0.generation, step.slot))
            .or_default();
        record.positions = step.position.saturating_add(1);
        record.blocks = record.blocks.max(blocks_for(record.positions));
    }
    state.batched_log.push(
        steps
            .iter()
            .map(|step| (step.slot, step.token, step.position))
            .collect(),
    );
    Ok((marks, answers))
}

/// **One word of the fixture's encode answer** (ADR-0043): a deterministic function of the model's
/// sealing order, the whole input and the word's index, and nothing else — no seat, no position, no
/// earlier call. So a caller can compute what the fixture must answer, and two calls with the same
/// input answer the same words, which is what a forward pass that publishes nothing has to do.
///
/// `index` is the word of the hidden state for an
/// [`crate::plugin::repr::ENCODE_OUTPUT_HIDDEN`] input, the selected token id offset past every
/// hidden index for a selected-logits one, and the word offset past every selected id for a
/// mean-pooling one (ABI 19, [`FIXTURE_MEAN_INDEX_BASE`]), so the outputs of one input never
/// coincide by construction.
#[must_use]
pub fn fixture_encode_word(ordinal: u32, tokens: &[u32], index: u64) -> f32 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64 ^ u64::from(ordinal);
    for token in tokens {
        hash = (hash ^ u64::from(*token)).wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash = (hash ^ index).wrapping_mul(0x0000_0100_0000_01b3);
    hash ^= hash >> 29;
    // A finite word in [-1, 1], on a grid of a thousandth: never a NaN, never an infinity.
    ((hash % 2001) as f32 - 1000.0) / 1000.0
}

/// Where a selected-logits answer's indices begin in [`fixture_encode_word`]'s index space.
pub const FIXTURE_SELECTED_INDEX_BASE: u64 = 1 << 32;

/// Where a mean-pooling answer's indices begin (ABI 19): past every selected id, so the three
/// outputs of one input never coincide by construction.
pub const FIXTURE_MEAN_INDEX_BASE: u64 = 1 << 33;

/// **The ADR-0043 encode word**: one answer per input, written into storage the caller owns, on a
/// seat that holds no positions before or after.
///
/// The widths are the bound model's own — its hidden width for a hidden-state input — and every
/// token and selected id must fall inside its vocabulary and every input inside its context; a
/// seat holding any position is refused, because the word's contract is that the seat is scratch.
/// Every answer is computed before any is written, so a refusal half way leaves every destination
/// as the caller left it.
extern "C" fn encode(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    inputs: SliceRepr<EncodeInputRepr>,
    outputs: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::Encode;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || inputs.ptr.is_null() || outputs.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(inputs) = ffi::with_slice_bounded(
            function,
            inputs,
            crate::plugin::repr::ENCODE_MAX_INPUTS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        // A fixture that does not declare mean pooling refuses its code before any work, the seat
        // included (ADR-0043's ABI 19 amendment).
        if state().behaviour.encode_without_mean
            && inputs
                .iter()
                .any(|input| input.output == crate::plugin::repr::ENCODE_OUTPUT_MEAN_HIDDEN)
        {
            return Status::UNSUPPORTED;
        }
        // the fixture lays out no first position (ABI 68): it declares no `model-encode-first` and refuses the code first
        if inputs
            .iter()
            .any(|input| input.output == crate::plugin::repr::ENCODE_OUTPUT_FIRST_HIDDEN)
        {
            return Status::UNSUPPORTED;
        }
        let Ok(destinations) = ffi::read_slice(function, outputs) else {
            return Status::INVALID;
        };
        if inputs.is_empty() || destinations.len() != inputs.len() {
            return Status::INVALID;
        }
        let state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if admitted_slot(seats, seat.slot).is_err() {
            return Status::INVALID;
        }
        let executable_key = (executable.0.raw, executable.0.generation);
        if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
            return Status::INVALID;
        }
        // **The seat is scratch** (ADR-0043): a seat holding a position is a seat some request owns.
        // `BUSY`, the retryable class (TF-P02-079 review M2): another empty seat serves the word,
        // and nothing ran.
        if state
            .seats
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot))
            .is_some_and(|record| record.positions != 0)
        {
            return Status::BUSY;
        }
        let Some(model) = state
            .models
            .get(&(seat.model.0.raw, seat.model.0.generation))
        else {
            return Status::INVALID;
        };
        let ordinal = model.ordinal;
        let Some(shape) = state
            .model_loads
            .get(&(model.load.0.raw, model.load.0.generation))
            .map(|load| load.snapshot.shape)
        else {
            return Status::INVALID;
        };
        drop(state);
        let mut answers: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
        for (input, destination) in inputs.iter().zip(&destinations) {
            if input.admit().is_err() || input.tokens.len as u64 > shape.context {
                return Status::INVALID;
            }
            let Ok(tokens) = ffi::read_slice(function, input.tokens) else {
                return Status::INVALID;
            };
            if tokens
                .iter()
                .any(|token| u64::from(*token) >= shape.vocabulary)
            {
                return Status::INVALID;
            }
            let words: Vec<f32> = if input.output == crate::plugin::repr::ENCODE_OUTPUT_HIDDEN {
                if destination.len as u64 != shape.hidden {
                    return Status::INVALID;
                }
                (0..shape.hidden)
                    .map(|index| fixture_encode_word(ordinal, &tokens, index))
                    .collect()
            } else if input.output == crate::plugin::repr::ENCODE_OUTPUT_MEAN_HIDDEN {
                if destination.len as u64 != shape.hidden {
                    return Status::INVALID;
                }
                (0..shape.hidden)
                    .map(|index| {
                        fixture_encode_word(ordinal, &tokens, FIXTURE_MEAN_INDEX_BASE + index)
                    })
                    .collect()
            } else {
                let Ok(select) = ffi::read_slice(function, input.select) else {
                    return Status::INVALID;
                };
                if destination.len != select.len()
                    || select.iter().any(|id| u64::from(*id) >= shape.vocabulary)
                {
                    return Status::INVALID;
                }
                select
                    .iter()
                    .map(|id| {
                        fixture_encode_word(
                            ordinal,
                            &tokens,
                            FIXTURE_SELECTED_INDEX_BASE + u64::from(*id),
                        )
                    })
                    .collect()
            };
            answers.push(words);
        }
        for (destination, words) in destinations.iter().zip(&answers) {
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        let mut held = self::state();
        if held.behaviour.encode_leaves_positions {
            let record = held
                .seats
                .entry((seat.workspace.0.raw, seat.workspace.0.generation, seat.slot))
                .or_default();
            record.positions = 1;
            record.blocks = 1;
        }
        drop(held);
        match ffi::write_out_within_call(function, out, answers.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- speculative verification (ABI 20, group 22) -------------------------------------------

/// The token the fixture's drafter proposes `index` places after `last_token`, which sits at
/// `position`: a deterministic function of the two and nothing else, inside `vocabulary`.
#[must_use]
pub fn fixture_draft_token(last_token: u32, position: u64, index: u64, vocabulary: u64) -> u32 {
    let mixed = u64::from(last_token)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(position.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
        .wrapping_add(index.wrapping_mul(0x1656_67B1_9E37_79F9));
    let folded = mixed ^ (mixed >> 31);
    u32::try_from(folded % vocabulary.max(1)).unwrap_or(0)
}

/// The vocabulary of the model a seat names, from its load's snapshot.
fn model_vocabulary(state: &FixtureState, model: ModelHandle) -> Option<u64> {
    let record = state.models.get(&(model.0.raw, model.0.generation))?;
    state
        .model_loads
        .get(&(record.load.0.raw, record.load.0.generation))
        .map(|load| load.snapshot.shape.vocabulary)
}

/// The rows of a verify (one per token) and the tokens of each run.
type VerifiedRows = (Vec<Vec<f32>>, Vec<Vec<u32>>);

/// **The body `verify_rows` and `verify_greedy` share**: every check of the runs against the bound
/// seats and the row of each token, built before any is written. `admit_rows` is asked with the
/// rows the call owes and the row width whether the caller's destinations fit. The seats move only
/// in [`fixture_verify_commit`], after every row landed.
fn fixture_verify_rows(
    seat: &SeatContextRepr,
    executable: ExecutableHandle,
    runs: &[crate::plugin::repr::VerifyRunRepr],
    admit_rows: impl FnOnce(usize, usize) -> bool,
) -> Result<VerifiedRows, Status> {
    let function = GroupFunction::VerifyRows;
    let mut tokens_of: Vec<Vec<u32>> = Vec::with_capacity(runs.len());
    for (index, run) in runs.iter().enumerate() {
        if run.admit().is_err()
            || runs
                .get(..index)
                .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == run.slot))
        {
            return Err(Status::INVALID);
        }
        let Ok(tokens) = ffi::read_slice(function, run.tokens) else {
            return Err(Status::INVALID);
        };
        if tokens.contains(&FIXTURE_ABSENT_STEP_TOKEN) {
            return Err(Status::INVALID);
        }
        tokens_of.push(tokens);
    }
    let total: usize = tokens_of.iter().map(Vec::len).sum();
    if total == 0 || total as u64 > crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS {
        return Err(Status::INVALID);
    }
    let state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    let Some((_, extent)) = state.bound_outputs.get(&executable_key).copied() else {
        return Err(Status::INVALID);
    };
    let row_words = extent / (seats as usize).max(1) / 4;
    if row_words == 0 || !admit_rows(total, row_words) {
        return Err(Status::INVALID);
    }
    for (run, tokens) in runs.iter().zip(&tokens_of) {
        admitted_slot(seats, run.slot)?;
        refuse_pending(&state, seat.workspace, run.slot)?;
        let record = state
            .seats
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation, run.slot))
            .copied()
            .unwrap_or_default();
        let end = run.first_position.saturating_add(tokens.len() as u64);
        if record.positions != run.first_position || blocks_for(end) > record.blocks {
            return Err(Status::INVALID);
        }
    }
    let ordinal = bound_ordinal(&state, executable_key).unwrap_or(0);
    let shift = u64::from(state.behaviour.verify_rows_shifts_a_row);
    // Every row is built before any is written, and the seats move only after every row lands.
    let mut answers: Vec<Vec<f32>> = Vec::with_capacity(total);
    for (run, tokens) in runs.iter().zip(&tokens_of) {
        for (token, position) in tokens.iter().zip(run.first_position..) {
            answers.push(fixture_step_row(
                run.slot,
                *token,
                position + shift,
                ordinal,
                row_words,
            ));
        }
    }
    Ok((answers, tokens_of))
}

/// Leaves every run's seat holding its verified positions, verify-pending ([`fixture_verify_rows`]).
fn fixture_verify_commit(
    seat: &SeatContextRepr,
    runs: &[crate::plugin::repr::VerifyRunRepr],
    tokens_of: &[Vec<u32>],
) {
    let total: usize = tokens_of.iter().map(Vec::len).sum();
    let mut state = self::state();
    let occupancy = fixture_step_occupancy(total as u64);
    for (run, tokens) in runs.iter().zip(tokens_of) {
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, run.slot);
        let count = tokens.len() as u64;
        let record = state.seats.entry(key).or_default();
        record.positions = run.first_position + count;
        record.verify = Some((run.first_position, count));
        state.occupancy.insert(key, occupancy);
    }
}

/// **ABI 20 `verify_rows`**, batched: every run's tokens' rows, each exactly the row `step_rows`
/// answers for that token at that position on that run's seat — [`fixture_step_row`] for both, so
/// no other run can change a row — and every named seat left holding its verified positions,
/// verify-pending. The fixture's rows depend on no earlier token, so the position rule is the
/// whole of "after the earlier tokens were stepped one at a time": each seat must hold exactly its
/// run's `first_position` positions and its reservation must cover the last token. The whole call
/// is admitted before any row is written or any seat moves.
extern "C" fn verify_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<crate::plugin::repr::VerifyRunRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::VerifyRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || rows.ptr.is_null() || runs.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(runs) = ffi::with_slice_bounded(
            function,
            runs,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let Ok(destinations) = ffi::read_slice(function, rows) else {
            return Status::INVALID;
        };
        let (answers, tokens_of) =
            match fixture_verify_rows(&seat, executable, &runs, |total, row_words| {
                destinations.len() == total && destinations.iter().all(|row| row.len == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let total = answers.len();
        for (destination, words) in destinations.iter().zip(&answers) {
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        fixture_verify_commit(&seat, &runs, &tokens_of);
        match ffi::write_out_within_call(function, out, total as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 20 `commit_verified`**, batched: every named seat keeps `first_position + kept`
/// positions and its reservation, its verify ends, and an attached drafter's seat in the same slot
/// is cut to the same positions. Every commit is admitted before any seat moves.
extern "C" fn commit_verified(
    seat: *const SeatContextRepr,
    commits: SliceRepr<crate::plugin::repr::CommitVerifiedRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CommitVerified;
        if !can_write(out) || commits.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(commits) = ffi::with_slice_bounded(
            function,
            commits,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if commits.is_empty() {
            return Status::INVALID;
        }
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut ends = Vec::with_capacity(commits.len());
        for (index, commit) in commits.iter().enumerate() {
            if commit.admit().is_err()
                || admitted_slot(seats, commit.slot).is_err()
                || commits
                    .get(..index)
                    .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == commit.slot))
            {
                return Status::INVALID;
            }
            let key = (
                seat.workspace.0.raw,
                seat.workspace.0.generation,
                commit.slot,
            );
            let Some((first, verified)) = state.seats.get(&key).and_then(|record| record.verify)
            else {
                return Status::INVALID;
            };
            // A run of one token is an ordinary step, kept as it ran.
            if commit.kept > verified || (verified == 1 && commit.kept != 1) {
                return Status::INVALID;
            }
            ends.push((key, first + commit.kept));
        }
        state.commit_log.push(
            commits
                .iter()
                .map(|commit| (commit.slot, commit.kept))
                .collect(),
        );
        let keeps_every_position = state.behaviour.commit_keeps_every_position;
        let drafter = state
            .drafters
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .copied();
        for (key, holds) in ends {
            if let Some(record) = state.seats.get_mut(&key) {
                if !keeps_every_position {
                    record.positions = holds;
                }
                record.verify = None;
            }
            if let Some((_, workspace)) = drafter
                && let Some(drafted) =
                    state
                        .seats
                        .get_mut(&(workspace.0.raw, workspace.0.generation, key.2))
            {
                drafted.positions = drafted.positions.min(holds);
            }
        }
        drop(state);
        match ffi::write_out_within_call(function, out, commits.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 20 `attach_drafter`**: the drafter model drafts for every seat of the target's workspace,
/// slot for slot. Refused `BUSY` unless every target seat holds no positions; a null drafter model
/// detaches, whatever the seats hold, so a host can always take a drafter away.
extern "C" fn attach_drafter(
    target: *const SeatContextRepr,
    drafter: *const SeatContextRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::AttachDrafter;
        if let Some(status) = refuses(function) {
            return status;
        }
        let target = match seat_context(target, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let drafter = match seat_context(drafter, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if target.slot != 0 || drafter.slot != 0 {
            return Status::INVALID;
        }
        let mut state = state();
        if let Err(status) = admitted_workspace(
            &state,
            target.model,
            target.workspace,
            target.security,
            target.device_incarnation,
        ) {
            return status;
        }
        let target_key = (target.workspace.0.raw, target.workspace.0.generation);
        if drafter.model.is_null() {
            state.drafters.remove(&target_key);
            return Status::OK;
        }
        if let Err(status) = admitted_workspace(
            &state,
            drafter.model,
            drafter.workspace,
            drafter.security,
            drafter.device_incarnation,
        ) {
            return status;
        }
        if drafter.workspace == target.workspace {
            return Status::INVALID;
        }
        if state.seats.iter().any(|((raw, generation, _), record)| {
            (*raw, *generation) == target_key && record.positions != 0
        }) {
            return Status::BUSY;
        }
        state
            .drafters
            .insert(target_key, (drafter.model, drafter.workspace));
        Status::OK
    })
}

/// **ABI 20 `draft`**: `out.len` tokens following `last_token` at the seat's position, each
/// [`fixture_draft_token`]; the target seat does not move, and the drafter's seat in the same slot
/// is left holding the positions it has now drafted through.
/// **What both drafting words admit before they draft**: the seat's workspace, slot and binding,
/// the attached drafter's workspace and `last_token` below the vocabulary. Answers the seat's
/// position, the vocabulary and the drafter's workspace.
fn fixture_draft_admit(
    function: GroupFunction,
    executable: ExecutableHandle,
    seat: &SeatContextRepr,
    last_token: u32,
) -> Result<(u64, u64, WorkspaceHandle), Status> {
    let state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    admitted_slot(seats, seat.slot)?;
    refuse_pending(&state, seat.workspace, seat.slot)?;
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    let Some((drafter_model, drafter_workspace)) = state
        .drafters
        .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
        .copied()
    else {
        return Err(Status::INVALID);
    };
    admitted_workspace(
        &state,
        drafter_model,
        drafter_workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    let Some(vocabulary) = model_vocabulary(&state, seat.model) else {
        return Err(Status::INVALID);
    };
    if u64::from(last_token) >= vocabulary {
        return Err(Status::INVALID);
    }
    let position = state
        .seats
        .get(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot))
        .map_or(0, |record| record.positions);
    debug_assert!(matches!(
        function,
        GroupFunction::Draft | GroupFunction::DraftSampled
    ));
    Ok((position, vocabulary, drafter_workspace))
}

/// Moves the drafter's seat to the positions a draft of `count` proposals left it at.
fn fixture_draft_moves(drafter: WorkspaceHandle, slot: u32, position: u64, count: usize) {
    let mut state = state();
    let drafted = state
        .seats
        .entry((drafter.0.raw, drafter.0.generation, slot))
        .or_default();
    drafted.positions = position.saturating_add(count as u64);
}

extern "C" fn draft(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    out: MutSliceRepr<u32>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::Draft;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(written) || out.ptr.is_null() || out.len == 0 {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let (position, vocabulary, drafter) =
            match fixture_draft_admit(function, executable, &seat, last_token) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let proposals: Vec<u32> = (0..out.len as u64)
            .map(|index| fixture_draft_token(last_token, position, index, vocabulary))
            .collect();
        fixture_draft_moves(drafter, seat.slot, position, proposals.len());
        if ffi::write_slice_within_call(function, out, &proposals).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, proposals.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The fixture drafter's candidates after `previous` at proposal `index`** (ABI 46): sixteen
/// consecutive ids (fewer in a smaller vocabulary) from the token `draft` would propose there, each
/// scored half a unit below the one before, so its draw prefers the plain draft's token.
fn fixture_draft_candidates(
    previous: u32,
    position: u64,
    index: u64,
    vocabulary: u64,
) -> (Vec<u32>, Vec<f32>) {
    let base = u64::from(fixture_draft_token(previous, position, index, vocabulary));
    let lanes = vocabulary.min(crate::plugin::repr::DRAFT_PROPOSAL_LANES as u64);
    let ids = (0..lanes)
        .map(|lane| ((base + lane) % vocabulary) as u32)
        .collect();
    let scores = (0..lanes).map(|lane| -0.5 * lane as f32).collect();
    (ids, scores)
}

/// **ABI 46 `draft_sampled`**: `draft` with a draw. Proposal `i`'s candidates are
/// [`fixture_draft_candidates`] after the previous proposal's token (`last_token` for the first),
/// and its token [`crate::plugin::repr::DraftProposalRepr::drawn`] under `params` moved to row `i`.
extern "C" fn draft_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    last_token: u32,
    params: *const crate::plugin::repr::SamplingParamsRepr,
    out: MutSliceRepr<crate::plugin::repr::DraftProposalRepr>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::DraftSampled;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(written) || out.ptr.is_null() || out.len == 0 || params.is_null() {
            return Status::INVALID;
        }
        let Ok(params) = ffi::read_in_within_call(function, params) else {
            return Status::INVALID;
        };
        if crate::plugin::repr::admit_draft_sampled(&params, out.len).is_err() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let (position, vocabulary, drafter) =
            match fixture_draft_admit(function, executable, &seat, last_token) {
                Ok(value) => value,
                Err(status) => return status,
            };
        if params
            .admit(u32::try_from(vocabulary).unwrap_or(u32::MAX))
            .is_err()
        {
            return Status::INVALID;
        }
        let mut proposals = Vec::with_capacity(out.len);
        let mut previous = last_token;
        for index in 0..out.len as u64 {
            let (ids, scores) = fixture_draft_candidates(previous, position, index, vocabulary);
            let Some(record) =
                crate::plugin::repr::DraftProposalRepr::drawn(&ids, &scores, &params.at_row(index))
            else {
                return Status::INVALID;
            };
            previous = record.token;
            proposals.push(record);
        }
        fixture_draft_moves(drafter, seat.slot, position, proposals.len());
        if ffi::write_slice_within_call(function, out, &proposals).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, proposals.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn release_seat(seat: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ReleaseSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        // a release between the windows of an import chain ends it (ABI 60)
        state
            .import_chains
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        state
            .seats
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        state
            .occupancy
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        state
            .cross
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        // a release drops both caches and the stream state (ABI 87)
        state
            .speech_seats
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        Status::OK
    })
}

// ---- serving support (ADR-0037, group 16) ---------------------------------------------------------

/// The placement ledger the fixture answers for a workspace: the pool `get_seat_capacity` reports
/// as its cache, the arena as its weights, and a retention owner that holds exactly what is live.
///
/// Every derived figure is derived here as the AMD backend derives it, so the ledger admits.
#[must_use]
pub fn fixture_placement_ledger() -> PlacementLedgerRepr {
    fixture_placement_ledger_streaming(0)
}

/// **The fixture's ledger for a model whose disk tier streams `on_disk` bytes** (ADR-0040 §4): the
/// rest of the arena in host memory and none of it on the card, every derived figure derived as
/// [`fixture_placement_ledger`]'s. Zero is that ledger.
#[must_use]
pub fn fixture_placement_ledger_streaming(on_disk: u64) -> PlacementLedgerRepr {
    let weights = FIXTURE_ARENA_BYTES as u64;
    let (weights_on_card, weights_in_host) = if on_disk == 0 {
        (weights, 0)
    } else {
        (0, weights - on_disk)
    };
    fixture_ledger(
        weights,
        weights_on_card,
        weights_in_host,
        FIXTURE_POOL_BLOCKS * FIXTURE_PREFIX_BYTES_PER_BLOCK,
    )
}

/// **One stage's ledger of a spanned fixture model** (ABI 21): the stage's share of the arena and
/// of the pool, by the layers it holds out of `layers` — the last stage taking what the division
/// leaves — all of it on the stage's card, beside the whole working set. Every derived figure is
/// derived as [`fixture_placement_ledger`]'s.
#[must_use]
pub fn fixture_stage_ledger(first_layer: u32, layer_end: u32, layers: u64) -> PlacementLedgerRepr {
    let share = |whole: u64| {
        let below = |layer: u32| whole * u64::from(layer) / layers.max(1);
        let end = if u64::from(layer_end) >= layers {
            whole
        } else {
            below(layer_end)
        };
        end - below(first_layer)
    };
    let weights = share(FIXTURE_ARENA_BYTES as u64);
    fixture_ledger(
        weights,
        weights,
        0,
        share(FIXTURE_POOL_BLOCKS * FIXTURE_PREFIX_BYTES_PER_BLOCK),
    )
}

/// The fixture's ledger for these weights and this cache, every derived figure derived from them.
fn fixture_ledger(
    weights: u64,
    weights_on_card: u64,
    weights_in_host: u64,
    cache: u64,
) -> PlacementLedgerRepr {
    let working = FIXTURE_WORKING_SET_BYTES;
    let on_card_total = weights_on_card + cache + working;
    let card_before = FIXTURE_DEVICE_BYTES;
    let card_now = card_before - on_card_total - 8192;
    let card_says = (card_before - card_now) as i64;
    let host = 512 + weights_in_host;
    PlacementLedgerRepr {
        struct_size: std::mem::size_of::<PlacementLedgerRepr>(),
        card_before,
        card_now,
        weights,
        weights_on_card,
        weights_in_host,
        cache,
        cache_on_card: cache,
        cache_in_host: 0,
        working,
        host,
        on_card_total,
        card_says,
        unaccounted: card_says - on_card_total as i64,
        consistent: 1,
        reserved: 0,
        live_card: on_card_total,
        live_host: host,
        parked_card: 0,
        parked_host: 0,
        parked_units: 0,
        quarantined_card: 0,
        quarantined_host: 0,
        quarantined_units: 0,
        kernel_owned_card: 0,
        kernel_owned_host: 0,
        retired_units: 3,
        blocking_queues: 0,
        queue_create_failures: 0,
        unrung_destroy_failures: 0,
        frozen_queues: 0,
        queue_quarantine_kind: PlacementLedgerRepr::QUARANTINE_NONE,
        queue_quarantine_errno: 0,
        freeze_kind: PlacementLedgerRepr::FREEZE_NONE,
        freeze_errno: 0,
        freeze_phase: 0,
        freeze_reserved: 0,
    }
}

/// The seat context's workspace and slot, admitted, or the status that refuses it.
fn serving_support_seat(
    pointer: *const SeatContextRepr,
    function: GroupFunction,
) -> Result<(SeatContextRepr, MutexGuard<'static, FixtureState>), Status> {
    let seat = seat_context(pointer, function)?;
    let state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    admitted_slot(seats, seat.slot)?;
    refuse_pending(&state, seat.workspace, seat.slot)?;
    Ok((seat, state))
}

extern "C" fn set_prefix_store_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    ffi::guard(|| {
        if let Some(status) = refuses(GroupFunction::SetPrefixStoreBudget) {
            return status;
        }
        let (seat, mut state) =
            match serving_support_seat(seat, GroupFunction::SetPrefixStoreBudget) {
                Ok(value) => value,
                Err(status) => return status,
            };
        // The serving core owns the records of the parked handles: a budget moved under them would
        // leave a record whose bytes the store no longer holds, so a store with anything parked
        // refuses and changes nothing.
        if parked_bytes_in(&state, seat.workspace) != 0 {
            return Status::BUSY;
        }
        state
            .prefix_budgets
            .insert((seat.workspace.0.raw, seat.workspace.0.generation), bytes);
        Status::OK
    })
}

extern "C" fn get_placement_ledger(
    seat: *const SeatContextRepr,
    out: *mut PlacementLedgerRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetPlacementLedger;
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let streamed = fixture_disk_share(&state, seat.model);
        let mut ledger = fixture_placement_ledger_streaming(streamed);
        if state.behaviour.ledger_hides_disk_in_host && streamed != 0 {
            ledger.weights_in_host += streamed;
            ledger.host += streamed;
            ledger.live_host += streamed;
        }
        if state.behaviour.ledger_disagrees_with_pool {
            ledger.cache += 1;
            ledger.cache_on_card += 1;
            ledger.working -= 1;
        }
        if state.behaviour.ledger_fails_self_admission {
            ledger.reserved = 1;
        }
        drop(state);
        match ffi::write_out_within_call(function, out, ledger) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- one model across several devices (ABI 21, group 23) -----------------------------------

/// **ABI 21 `span_model`**: records the stages of a load still loading, before its first write,
/// once. Stage zero is the loading device, every device is one this fixture has open — not
/// closing — under the load's envelope and on the loading device's backend, and the last layer end
/// is the snapshot's layer count, which this fixture knows from the begin, so it refuses a
/// non-covering span here rather than at plan time. A refused span changes nothing. The fixture's
/// arithmetic does not depend on the span: a spanned model's rows are the unspanned model's, and
/// only its stage ledgers tell the two apart.
extern "C" fn span_model(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    stages: SliceRepr<crate::plugin::repr::DeviceStageRepr>,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SpanModel;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(stages) = ffi::with_slice_bounded(
            function,
            stages,
            crate::plugin::repr::DEVICE_SPAN_MAX_STAGES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if crate::plugin::repr::admit_device_span(&stages).is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let behaviour = state.behaviour;
        let Some(session) = state.model_loads.get(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading
            || (!session.written.is_empty() && !behaviour.span_after_first_write)
            || session.stages.is_some()
        {
            return Status::INVALID;
        }
        let loading = session.device;
        let security = session.context;
        let layers = session.snapshot.shape.layers;
        let first_is_loading = stages.first().is_some_and(|stage| stage.device == loading);
        if !first_is_loading && !behaviour.span_ignores_loading_device {
            return Status::INVALID;
        }
        let Some(backend) = state
            .devices
            .get(&(loading.0.raw, loading.0.generation))
            .map(|record| record.backend)
        else {
            return Status::INVALID;
        };
        let open_here = |device: DeviceHandle| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| {
                    record.handle == device
                        && !record.closing
                        && record.backend == backend
                        && record.security == security
                })
        };
        if !stages.iter().all(|stage| open_here(stage.device))
            || stages
                .last()
                .is_none_or(|stage| u64::from(stage.layer_end) != layers)
        {
            return Status::INVALID;
        }
        let recorded = stages
            .iter()
            .map(|stage| (stage.device, stage.layer_end))
            .collect();
        if let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) {
            session.stages = Some(recorded);
        }
        Status::OK
    })
}

/// **ABI 21 `get_stage_ledger`**: stage `stage` of the seat's model. A spanned model answers
/// [`fixture_stage_ledger`] for each of its stages; an unspanned one answers stage zero only, the
/// ledger `get_placement_ledger` answers. A stage at or past the count is `INVALID`.
extern "C" fn get_stage_ledger(
    seat: *const SeatContextRepr,
    stage: u32,
    out: *mut PlacementLedgerRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetStageLedger;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(session) = state
            .model_loads
            .values()
            .find(|session| session.model == Some(seat.model))
        else {
            return Status::INVALID;
        };
        let ranks = session.stages.as_ref().map_or(0, Vec::len);
        let differs = state.behaviour.tensor_ledger_differs_from_placement;
        let ledger = match &session.stages {
            // A member's stages are its local ranks, `0 .. n`, each its group rank's ledger.
            Some(_) if session.tensor => {
                let Some(rank) = usize::try_from(stage).ok().filter(|rank| *rank < ranks) else {
                    return Status::INVALID;
                };
                fixture_tensor_rank_ledger(
                    session.local_ranks().start + rank,
                    session.group_ranks(),
                    differs,
                )
            }
            None if stage == 0 => {
                fixture_placement_ledger_streaming(fixture_disk_share(&state, seat.model))
            }
            None => return Status::INVALID,
            Some(stages) => {
                let index = stage as usize;
                let Some((_, layer_end)) = stages.get(index).copied() else {
                    return Status::INVALID;
                };
                let first_layer = index
                    .checked_sub(1)
                    .and_then(|previous| stages.get(previous))
                    .map_or(0, |(_, end)| *end);
                fixture_stage_ledger(first_layer, layer_end, session.snapshot.shape.layers)
            }
        };
        drop(state);
        match ffi::write_out_within_call(function, out, ledger) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- one model as a tensor-parallel group (ABI 23, group 25) ------------------------------------

/// The bytes the fixture holds on each rank for a group's exchange.
pub const FIXTURE_EXCHANGE_BYTES: u64 = 1 << 20;
/// The fixture's measured link between every pair of a group's ranks: one signalled hop and the
/// rate one way — the figures of the one real pair this machine has (ADR-0049's context), so a
/// line that prints them reads like one.
pub const FIXTURE_LINK_LATENCY_NS: u64 = 13_600;
pub const FIXTURE_LINK_BYTES_PER_SECOND: u64 = 27_000_000_000;
/// The fixture's measured remote link between a rank it runs and a rank of another member (ABI
/// 25): small fixed figures, a relay round trip and a local socket's rate. The fixture opens no
/// relay, so they are figures and not a measurement.
pub const FIXTURE_REMOTE_LINK_LATENCY_NS: u64 = 50_000;
pub const FIXTURE_REMOTE_LINK_BYTES_PER_SECOND: u64 = 1_000_000_000;

/// **The floor share `[floor(r·U/N), floor((r+1)·U/N))` of `units`** for rank `rank` of `ranks`,
/// ADR-0049's one partition rule, as its length.
fn fixture_floor_share(units: u64, rank: usize, ranks: usize) -> u64 {
    let ranks = ranks.max(1) as u64;
    let rank = rank as u64;
    units * (rank + 1) / ranks - units * rank / ranks
}

/// **What rank `rank` of a fixture tensor group of `ranks` holds**: the floor share of the arena's
/// bytes, the floor share of the fixture's four key heads up to four ranks (every key head past
/// them, the attention whole), the pool block at the key heads it caches, the fixture's exchange and
/// its working set. A shape is not consulted past its key heads; the fixture's arithmetic does not
/// depend on where its weights live.
#[must_use]
pub fn fixture_tensor_placement(
    rank: usize,
    ranks: usize,
    kv_heads: u64,
    working: crate::plugin::repr::WorkingSetRepr,
) -> crate::plugin::repr::TensorPlacementRepr {
    use crate::plugin::repr::TensorPlacementRepr as Rank;
    let split = ranks as u64 <= kv_heads;
    let cached = if split {
        fixture_floor_share(kv_heads, rank, ranks)
    } else {
        kv_heads
    };
    Rank {
        struct_size: std::mem::size_of::<Rank>(),
        rank: rank as u32,
        layout: if split {
            Rank::LAYOUT_KEY_HEADS
        } else {
            Rank::LAYOUT_WHOLE
        },
        whole_reason: if split { 0 } else { Rank::WHOLE_GRID_ENGINE },
        cached_key_heads: cached as u32,
        key_groups: 1,
        slices: 1,
        cache_bytes_per_block: (FIXTURE_PREFIX_BYTES_PER_BLOCK * cached).div_ceil(kv_heads.max(1)),
        weight_bytes: fixture_floor_share(FIXTURE_ARENA_BYTES as u64, rank, ranks),
        exchange_bytes: FIXTURE_EXCHANGE_BYTES,
        working_allocations: working.allocations,
        working_bytes: working.bytes,
        working_budgeted: working.budgeted,
    }
}

/// **Rank `rank`'s ledger of a sealed fixture tensor group of `ranks`**: its placement's weights
/// (one byte more under the `tensor_ledger_differs_from_placement` witness), all of them on its
/// card, the floor share of the pool, beside the whole working set.
#[must_use]
pub fn fixture_tensor_rank_ledger(rank: usize, ranks: usize, differs: bool) -> PlacementLedgerRepr {
    let weights = fixture_floor_share(FIXTURE_ARENA_BYTES as u64, rank, ranks) + u64::from(differs);
    fixture_ledger(
        weights,
        weights,
        0,
        fixture_floor_share(
            FIXTURE_POOL_BLOCKS * FIXTURE_PREFIX_BYTES_PER_BLOCK,
            rank,
            ranks,
        ),
    )
}

/// **ABI 23 `span_tensor`**: records the ranks of a load still loading, before its first write,
/// once, and never beside a span of stages. Rank zero is the loading device and every rank is a
/// device this fixture has open — not closing — under the load's envelope and on the loading
/// device's backend. A refused group changes nothing. Every rank holds every layer.
extern "C" fn span_tensor(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    ranks: SliceRepr<crate::plugin::repr::TensorRankRepr>,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SpanTensor;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(ranks) = ffi::with_slice_bounded(
            function,
            ranks,
            crate::plugin::repr::TENSOR_SPAN_MAX_RANKS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if crate::plugin::repr::admit_tensor_span(&ranks).is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let behaviour = state.behaviour;
        let Some(session) = state.model_loads.get(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading
            || !session.written.is_empty()
            || session.stages.is_some()
        {
            return Status::INVALID;
        }
        if crate::plugin::repr::admit_rank_pools(&ranks, &session.policy).is_err() {
            return Status::INVALID;
        }
        let loading = session.device;
        let security = session.context;
        let layers = session.snapshot.shape.layers;
        let first_is_loading = ranks.first().is_some_and(|rank| rank.device == loading);
        if !first_is_loading && !behaviour.tensor_span_ignores_loading_device {
            return Status::INVALID;
        }
        let Some(backend) = state
            .devices
            .get(&(loading.0.raw, loading.0.generation))
            .map(|record| record.backend)
        else {
            return Status::INVALID;
        };
        let open_here = |device: DeviceHandle| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| {
                    record.handle == device
                        && !record.closing
                        && record.backend == backend
                        && record.security == security
                })
        };
        if !ranks.iter().all(|rank| open_here(rank.device)) {
            return Status::INVALID;
        }
        let Ok(every_layer) = u32::try_from(layers) else {
            return Status::INVALID;
        };
        let recorded = ranks
            .iter()
            .map(|rank| (rank.device, every_layer))
            .collect();
        if let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) {
            session.stages = Some(recorded);
            session.tensor = true;
        }
        Status::OK
    })
}

/// **ABI 25 `join_tensor_group`**: records a load still loading as one member of a tensor group
/// composed across plugin instances, before its first write, once, and never beside a span of
/// either kind. The member and its list are admitted; the first listed device is the loading
/// device and every listed device is one this fixture has open — not closing — under the load's
/// envelope and on the loading device's backend; a group wider than the fixture's eight units is
/// refused by name, `UNSUPPORTED`, as its placement word refuses it. A refused join changes
/// nothing. **The fixture never opens the relay socket**: it has no exchange to run, since its
/// arithmetic does not depend on where a rank lives, so the member's link, key and timeout are
/// admitted and not used; the sealed member answers the whole group's composition, its local ranks'
/// ledgers and every pair's link.
extern "C" fn join_tensor_group(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    member: *const crate::plugin::repr::TensorMemberRepr,
    ranks: SliceRepr<crate::plugin::repr::TensorRankRepr>,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::JoinTensorGroup;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(member) = ffi::read_in_within_call(function, member) else {
            return Status::INVALID;
        };
        let Ok(ranks) = ffi::with_slice_bounded(
            function,
            ranks,
            crate::plugin::repr::TENSOR_SPAN_MAX_RANKS,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if crate::plugin::repr::admit_tensor_member(&member, &ranks).is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let Some(session) = state.model_loads.get(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading
            || !session.written.is_empty()
            || session.stages.is_some()
        {
            return Status::INVALID;
        }
        let loading = session.device;
        let security = session.context;
        let layers = session.snapshot.shape.layers;
        if ranks.first().is_none_or(|rank| rank.device != loading) {
            return Status::INVALID;
        }
        let Some(backend) = state
            .devices
            .get(&(loading.0.raw, loading.0.generation))
            .map(|record| record.backend)
        else {
            return Status::INVALID;
        };
        let open_here = |device: DeviceHandle| {
            state
                .devices
                .get(&(device.0.raw, device.0.generation))
                .is_some_and(|record| {
                    record.handle == device
                        && !record.closing
                        && record.backend == backend
                        && record.security == security
                })
        };
        if !ranks.iter().all(|rank| open_here(rank.device)) {
            return Status::INVALID;
        }
        let group = member.ranks as usize;
        if group > FIXTURE_ARENA_BYTES {
            return Status::UNSUPPORTED;
        }
        let Ok(every_layer) = u32::try_from(layers) else {
            return Status::INVALID;
        };
        let recorded = ranks
            .iter()
            .map(|rank| (rank.device, every_layer))
            .collect();
        if let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) {
            session.stages = Some(recorded);
            session.tensor = true;
            session.member = Some((group, member.first_rank as usize));
        }
        Status::OK
    })
}

/// **ABI 23 `get_tensor_placement`**: [`fixture_tensor_placement`] for every rank of the asked
/// group, its working set the fixture's own working-set word's answer (group 18's beside an empty
/// plan, group 24's under a nonempty one). The resident metadata beside the manifest (ABI 83) is held to its address and
/// the manifest's section as the working-set words hold it, and passed to the working-set word it asks.
#[allow(clippy::too_many_arguments)]
extern "C" fn get_tensor_placement(
    device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    query: *const crate::plugin::repr::TensorPlacementQueryRepr,
    plan: SliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    out: MutSliceRepr<crate::plugin::repr::TensorPlacementRepr>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetTensorPlacement;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(written) || out.ptr.is_null() {
            return Status::INVALID;
        }
        let Ok(admitted) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        let Ok(asked) = ffi::read_in_within_call(function, query) else {
            return Status::INVALID;
        };
        let Ok(artifact) = ffi::read_in_within_call(function, manifest) else {
            return Status::INVALID;
        };
        let Ok(resident) = ffi::read_in_within_call(function, metadata) else {
            return Status::INVALID;
        };
        match ffi::read_working_set_artifacts(function, &artifact, &resident) {
            Ok(Some((manifest, named))) => {
                if manifest.is_empty()
                    || named.is_some_and(|(metadata, address)| {
                        tenta_execution_artifact::metadata_named_by(manifest, (metadata, &address))
                            .is_err()
                    })
                {
                    return Status::INVALID;
                }
            }
            _ => return Status::INVALID,
        }
        if admitted.admit_for(function).is_err() || asked.admit(plan.len != 0).is_err() {
            return Status::INVALID;
        }
        let mut working = crate::plugin::repr::WorkingSetRepr::UNWRITTEN;
        let status = if plan.len == 0 {
            working_set_bytes(
                device,
                shape,
                asked.seats,
                asked.positions,
                asked.chunk_tokens,
                &raw mut working,
            )
        } else {
            plan_working_set_bytes(
                device,
                shape,
                manifest,
                metadata,
                asked.seats,
                asked.positions,
                plan,
                &raw mut working,
            )
        };
        if status != Status::OK {
            return status;
        }
        let ranks = asked.ranks as usize;
        // **A group wider than the model's units** (ABI 24 admits thirty-two ranks; the fixture's
        // arena is eight bytes, its units): no rank may hold nothing, so the backend refuses the
        // group by name, as an engine refuses a group its model cannot give every rank a share of.
        if ranks > FIXTURE_ARENA_BYTES {
            return Status::UNSUPPORTED;
        }
        let answered = if state().behaviour.tensor_placement_drops_a_rank {
            ranks - 1
        } else {
            ranks
        };
        let answer: Vec<_> = (0..answered)
            .map(|rank| fixture_tensor_placement(rank, ranks, admitted.kv_heads, working))
            .collect();
        if out.len < answer.len() || ffi::write_slice_within_call(function, out, &answer).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, answer.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 23 `get_tensor_links`**: one peer link a pair of the seat's model's ranks, each at the
/// fixture's measured figures, or none for a model that is not a tensor group.
extern "C" fn get_tensor_links(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<crate::plugin::repr::TensorLinkRepr>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::TensorLinkRepr as Link;
        let function = GroupFunction::GetTensorLinks;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(written) || out.ptr.is_null() {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(session) = state
            .model_loads
            .values()
            .find(|session| session.model == Some(seat.model))
        else {
            return Status::INVALID;
        };
        let ranks = if session.tensor {
            session.group_ranks()
        } else {
            0
        };
        let local = session.local_ranks();
        drop(state);
        // Two local ranks are the fixture's peer pair; a pair with one remote rank is the remote
        // road, measured at the fixture's remote figures; a pair of two remote ranks is another
        // member's, unmeasured here (ABI 25).
        let links: Vec<Link> = (0..ranks)
            .flat_map(|a| (a + 1..ranks).map(move |b| (a, b)))
            .map(|(a, b)| {
                let (road, measured, latency_ns, bytes_per_second) =
                    match (local.contains(&a), local.contains(&b)) {
                        (true, true) => (
                            Link::ROAD_PEER,
                            1,
                            FIXTURE_LINK_LATENCY_NS,
                            FIXTURE_LINK_BYTES_PER_SECOND,
                        ),
                        (true, false) | (false, true) => (
                            Link::ROAD_REMOTE,
                            1,
                            FIXTURE_REMOTE_LINK_LATENCY_NS,
                            FIXTURE_REMOTE_LINK_BYTES_PER_SECOND,
                        ),
                        (false, false) => (Link::ROAD_REMOTE, 0, 0, 0),
                    };
                Link {
                    struct_size: std::mem::size_of::<Link>(),
                    rank_a: a as u32,
                    rank_b: b as u32,
                    road,
                    measured,
                    latency_ns,
                    bytes_per_second,
                }
            })
            .collect();
        if out.len < links.len() || ffi::write_slice_within_call(function, out, &links).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, links.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The canonical depth the fixture answers in every composition: the AMD MXFP4 products' (ADR-0049
/// slice S24-3).
pub const FIXTURE_CANONICAL_DEPTH: u32 = 3;

/// **The composition of a fixture tensor group of `ranks` over `kv_heads` key heads (ABI 24)**: the
/// layout and grid its placement answers, a pair's sum and road, or the rank tree and one-shot past
/// it; an `f32` exchange; the fixture's canonical depth.
#[must_use]
pub fn fixture_tensor_composition(
    ranks: usize,
    kv_heads: u64,
) -> crate::plugin::repr::TensorCompositionRepr {
    use crate::plugin::repr::TensorCompositionRepr as Composition;
    if ranks < 2 {
        return Composition::single(FIXTURE_CANONICAL_DEPTH);
    }
    let placement = fixture_tensor_placement(
        0,
        ranks,
        kv_heads,
        crate::plugin::repr::WorkingSetRepr::UNWRITTEN,
    );
    let pair = ranks == 2;
    let road = if pair {
        Composition::EXCHANGE_PAIR
    } else {
        Composition::EXCHANGE_ONE_SHOT
    };
    Composition {
        struct_size: std::mem::size_of::<Composition>(),
        ranks: ranks as u32,
        layout: placement.layout,
        key_groups: placement.key_groups,
        slices: placement.slices,
        sum_rule: if pair {
            Composition::SUM_PAIR
        } else {
            Composition::SUM_RANK_TREE
        },
        canonical_depth: FIXTURE_CANONICAL_DEPTH,
        step_exchange: road,
        verify_exchange: road,
        chunk_exchange: road,
        exchange_encoding: Composition::ENCODING_F32,
        exchange_block: 0,
        reserved: 0,
    }
}

/// **ABI 24 `get_tensor_composition`**: [`fixture_tensor_composition`] of the seat's model — its
/// group's ranks, or one rank for a model that is no group (one card or a span of stages).
extern "C" fn get_tensor_composition(
    seat: *const SeatContextRepr,
    out: *mut crate::plugin::repr::TensorCompositionRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetTensorComposition;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(session) = state
            .model_loads
            .values()
            .find(|session| session.model == Some(seat.model))
        else {
            return Status::INVALID;
        };
        let ranks = if session.tensor && !state.behaviour.tensor_composition_answers_one_rank {
            session.group_ranks()
        } else {
            1
        };
        let kv_heads = session.snapshot.shape.kv_heads;
        let malformed = state.behaviour.tensor_composition_malformed;
        drop(state);
        let mut composition = fixture_tensor_composition(ranks, kv_heads);
        if malformed {
            composition.reserved = 1;
        }
        match ffi::write_out_within_call(function, out, composition) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn last_step_occupancy(seat: *const SeatContextRepr, out: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::LastStepOccupancy;
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let nanoseconds = state
            .occupancy
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot))
            .copied()
            .unwrap_or(u64::MAX);
        drop(state);
        match ffi::write_out_within_call(function, out, nanoseconds) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- prefix blocks shared between seats (ABI 26 group 28, ADR-0052) ------------------------------

/// The preamble of a group 28 word: read, admit, check the workspace and the seat.
fn share_preamble(
    share: *const crate::plugin::repr::PrefixShareRepr,
    function: GroupFunction,
) -> Result<crate::plugin::repr::PrefixShareRepr, Status> {
    let share = ffi::read_in_within_call(function, share).map_err(|_| Status::INVALID)?;
    share.admit(function).map_err(|_| Status::INVALID)?;
    let state = state();
    let seats = admitted_workspace(
        &state,
        share.model,
        share.workspace,
        share.security,
        share.device_incarnation,
    )?;
    admitted_slot(seats, share.slot)?;
    refuse_pending(&state, share.workspace, share.slot)?;
    Ok(share)
}

/// **ABI 26 `publish_prefix`**: the seat's first whole blocks become the host's handle. A seat
/// holding fewer positions, or a count that is not whole blocks, is a miss; a handle already live
/// is `INVALID`.
extern "C" fn publish_prefix(
    share: *const crate::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PublishPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let share = match share_preamble(share, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let key = (
            share.workspace.0.raw,
            share.workspace.0.generation,
            share.handle,
        );
        if state.shares.contains_key(&key) {
            return Status::INVALID;
        }
        let held = state
            .seats
            .get(&(
                share.workspace.0.raw,
                share.workspace.0.generation,
                share.slot,
            ))
            .map_or(0, |record| record.positions);
        let published =
            share.positions.is_multiple_of(FIXTURE_BLOCK_POSITIONS) && share.positions <= held;
        if published {
            state.shares.insert(
                key,
                SharedPrefix {
                    positions: share.positions,
                    scope: share.scope,
                    owner: (share.owner_tenant, share.owner_context),
                },
            );
        }
        drop(state);
        match ffi::write_out_within_call(function, out, u32::from(published)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 26 `attach_prefix`**: a handle's first positions into an empty seat, for a request its
/// scope admits. An absent handle and a foreign one answer zero alike.
extern "C" fn attach_prefix(
    share: *const crate::plugin::repr::PrefixShareRepr,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::AttachPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let share = match share_preamble(share, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seat_key = (
            share.workspace.0.raw,
            share.workspace.0.generation,
            share.slot,
        );
        if state
            .seats
            .get(&seat_key)
            .is_some_and(|record| record.positions != 0)
        {
            return Status::INVALID;
        }
        let attached = state
            .shares
            .get(&(
                share.workspace.0.raw,
                share.workspace.0.generation,
                share.handle,
            ))
            .filter(|held| {
                crate::plugin::repr::PrefixShareRepr::scope_admits(
                    held.scope,
                    held.owner,
                    (share.owner_tenant, share.owner_context),
                ) && share.positions <= held.positions
                    && share.positions.is_multiple_of(FIXTURE_BLOCK_POSITIONS)
            })
            .map_or(0, |_| share.positions);
        if attached > 0 {
            let seat = state.seats.entry(seat_key).or_default();
            seat.positions = attached;
            seat.blocks = seat.blocks.max(blocks_for(attached));
        }
        let attached = if attached > 0 && state.behaviour.attach_answers_short {
            attached - FIXTURE_BLOCK_POSITIONS
        } else {
            attached
        };
        drop(state);
        match ffi::write_out_within_call(function, out, attached) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 26 `drop_prefix`**: the handle's reference given back; 1 when it was held.
extern "C" fn drop_prefix(
    share: *const crate::plugin::repr::PrefixShareRepr,
    out: *mut u32,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::DropPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let share = match share_preamble(share, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let held = state
            .shares
            .remove(&(
                share.workspace.0.raw,
                share.workspace.0.generation,
                share.handle,
            ))
            .is_some();
        // A dropped handle's staged image goes with it (ABI 28): a later read of it is a miss.
        let workspace = (share.workspace.0.raw, share.workspace.0.generation);
        if state
            .staged_exports
            .get(&workspace)
            .is_some_and(|(handle, _)| *handle == share.handle)
        {
            state.staged_exports.remove(&workspace);
        }
        drop(state);
        match ffi::write_out_within_call(function, out, u32::from(held)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 26 `get_prefix_holding`**: the fixture's model of last holders — a handle is the last
/// holder of all of its blocks unless a seat attached it, and a seat of every block it holds past
/// what it attached.
extern "C" fn get_prefix_holding(
    share: *const crate::plugin::repr::PrefixShareRepr,
    out: *mut crate::plugin::repr::PrefixHoldingRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetPrefixHolding;
        if !can_write(out) {
            return Status::INVALID;
        }
        let share = match share_preamble(share, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        let handle_freeable = state
            .shares
            .get(&(
                share.workspace.0.raw,
                share.workspace.0.generation,
                share.handle,
            ))
            .map_or(0, |held| blocks_for(held.positions));
        let seat_freeable = state
            .seats
            .get(&(
                share.workspace.0.raw,
                share.workspace.0.generation,
                share.slot,
            ))
            .map_or(0, |record| record.blocks);
        drop(state);
        let answer = crate::plugin::repr::PrefixHoldingRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::PrefixHoldingRepr>(),
            handle_freeable,
            seat_freeable,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 59 `spill_prefix`**: the fixture's model holds no host store (it declares no one budget, so not
/// `prefix-spill` either), so an admitted share answers zero blocks planned, a handle it holds and a foreign or absent
/// one alike; zero blocks (which the host answers itself) and a null destination are `INVALID`.
extern "C" fn spill_prefix(
    share: *const crate::plugin::repr::PrefixShareRepr,
    blocks: u64,
    moved: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SpillPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(moved) || blocks == 0 {
            return Status::INVALID;
        }
        let share = match share_preamble(share, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        let held = state.shares.contains_key(&(
            share.workspace.0.raw,
            share.workspace.0.generation,
            share.handle,
        ));
        let planned = if held && state.behaviour.prefix_spill_answers_past {
            blocks.saturating_add(1)
        } else {
            0
        };
        drop(state);
        match ffi::write_out_within_call(function, moved, planned) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 26 cache-sharing words (group 28), and ABI 59's `spill_prefix`.
#[must_use]
pub fn cache_sharing_table() -> crate::plugin::api::CacheSharingApi {
    crate::plugin::api::CacheSharingApi {
        struct_size: std::mem::size_of::<crate::plugin::api::CacheSharingApi>(),
        publish_prefix: Some(publish_prefix),
        attach_prefix: Some(attach_prefix),
        drop_prefix: Some(drop_prefix),
        get_prefix_holding: Some(get_prefix_holding),
        spill_prefix: Some(spill_prefix),
    }
}

// ---- prefix transfer images (ABI 28 group 30, ADR-0054) -----------------------------------------

/// **The fixture's transfer image of a prefix**: the model it is of, its positions, then the bytes
/// a parked prefix of those positions holds. Keyed on the model, so an image imported into another
/// model's seat is a miss.
fn fixture_transfer_image(model: ModelHandle, positions: u64) -> Vec<u8> {
    let mut image = Vec::new();
    image.extend_from_slice(&model.0.raw.to_le_bytes());
    image.extend_from_slice(&positions.to_le_bytes());
    image.extend_from_slice(&parked_prefix_bytes(0, positions));
    image
}

/// The preamble of a group 30 word: read, admit, check the workspace and the seat.
fn transfer_preamble(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    function: GroupFunction,
) -> Result<crate::plugin::repr::PrefixTransferRepr, Status> {
    let transfer = ffi::read_in_within_call(function, transfer).map_err(|_| Status::INVALID)?;
    transfer.admit(function).map_err(|_| Status::INVALID)?;
    let share = transfer.share;
    let state = state();
    let seats = admitted_workspace(
        &state,
        share.model,
        share.workspace,
        share.security,
        share.device_incarnation,
    )?;
    admitted_slot(seats, share.slot)?;
    refuse_pending(&state, share.workspace, share.slot)?;
    Ok(transfer)
}

/// **ABI 28 `export_prefix`**: a query stages a held handle's image, its scope admitting the
/// asking request and its positions the ones named, and answers its length; a read copies a window
/// of that staging and answers the image's length, releasing it after the last window.
extern "C" fn export_prefix(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ExportPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let transfer = match transfer_preamble(transfer, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let share = transfer.share;
        let workspace = (share.workspace.0.raw, share.workspace.0.generation);
        let mut state = state();
        let answer = if transfer.image_bytes == 0 {
            if destination.len != 0 {
                return Status::INVALID;
            }
            let held = state
                .shares
                .get(&(workspace.0, workspace.1, share.handle))
                .is_some_and(|held| {
                    crate::plugin::repr::PrefixShareRepr::scope_admits(
                        held.scope,
                        held.owner,
                        (share.owner_tenant, share.owner_context),
                    ) && held.positions == share.positions
                });
            if held {
                let image = fixture_transfer_image(share.model, share.positions);
                let length = image.len() as u64;
                state
                    .staged_exports
                    .insert(workspace, (share.handle, image));
                length
            } else {
                0
            }
        } else {
            let staged = state
                .staged_exports
                .get(&workspace)
                .filter(|(handle, image)| {
                    *handle == share.handle && image.len() as u64 == transfer.image_bytes
                })
                .map(|(_, image)| image.clone());
            match staged {
                None => 0,
                Some(image) => {
                    let start = usize::try_from(transfer.offset).unwrap_or(usize::MAX);
                    let Some(window) = start
                        .checked_add(destination.len)
                        .and_then(|end| image.get(start..end))
                    else {
                        return Status::INVALID;
                    };
                    if ffi::write_slice_within_call(function, destination, window).is_err() {
                        return Status::INVALID;
                    }
                    if start + destination.len == image.len() {
                        state.staged_exports.remove(&workspace);
                    }
                    if state.behaviour.export_answers_short {
                        transfer.image_bytes - 1
                    } else {
                        transfer.image_bytes
                    }
                }
            }
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 28 `import_prefix`**: windows in order into a seat's pending image; the completing window
/// writes an empty seat to the image's positions when the image is this model's, a miss otherwise.
extern "C" fn import_prefix(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    source: SliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ImportPrefix;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let transfer = match transfer_preamble(transfer, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(bytes) = ffi::read_slice(function, source) else {
            return Status::INVALID;
        };
        let share = transfer.share;
        let seat_key = (
            share.workspace.0.raw,
            share.workspace.0.generation,
            share.slot,
        );
        let end = transfer.offset.checked_add(bytes.len() as u64);
        if bytes.is_empty() || end.is_none_or(|end| end > transfer.image_bytes) {
            return Status::INVALID;
        }
        let mut state = state();
        if transfer.offset == 0 {
            state.pending_imports.insert(
                seat_key,
                PendingImport {
                    image_bytes: transfer.image_bytes,
                    positions: share.positions,
                    received: bytes,
                },
            );
        } else {
            let Some(pending) = state.pending_imports.get_mut(&seat_key).filter(|pending| {
                pending.image_bytes == transfer.image_bytes
                    && pending.positions == share.positions
                    && pending.received.len() as u64 == transfer.offset
            }) else {
                return Status::INVALID;
            };
            pending.received.extend_from_slice(&bytes);
        }
        let complete = state
            .pending_imports
            .get(&seat_key)
            .is_some_and(|pending| pending.received.len() as u64 == pending.image_bytes);
        let answer = if complete {
            let Some(pending) = state.pending_imports.remove(&seat_key) else {
                return Status::INVALID;
            };
            if state
                .seats
                .get(&seat_key)
                .is_some_and(|record| record.positions != 0)
            {
                return Status::INVALID;
            }
            if pending.received == fixture_transfer_image(share.model, share.positions) {
                let seat = state.seats.entry(seat_key).or_default();
                seat.positions = share.positions;
                seat.blocks = seat.blocks.max(blocks_for(share.positions));
                if state.behaviour.import_answers_short {
                    share.positions - FIXTURE_BLOCK_POSITIONS
                } else {
                    share.positions
                }
            } else {
                0
            }
        } else {
            0
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 28 prefix-transfer words (group 30).
#[must_use]
pub fn prefix_transfer_table() -> crate::plugin::api::PrefixTransferApi {
    crate::plugin::api::PrefixTransferApi {
        struct_size: std::mem::size_of::<crate::plugin::api::PrefixTransferApi>(),
        export_prefix: Some(export_prefix),
        import_prefix: Some(import_prefix),
    }
}

// ---- seat images (ABI 49 group 43) ---------------------------------------------------------------

/// The fixture's seat image header: a magic word, the model, the range's start and length, the
/// state page's bytes and the drafter section's bytes, eight bytes each.
pub const FIXTURE_SEAT_IMAGE_HEADER_BYTES: u64 = 48;
/// What one position of a seat's range holds in the fixture's image.
pub const FIXTURE_SEAT_IMAGE_POSITION_BYTES: u64 = 8;
/// The recurrent state page a seat that cannot rewind carries at the range's end.
pub const FIXTURE_SEAT_IMAGE_STATE_BYTES: u64 = 64;
const FIXTURE_SEAT_IMAGE_MAGIC: u64 = u64::from_le_bytes(*b"TFSEATIM");

/// **The length of the fixture's image of `len` positions**: the header, the positions and, for a
/// seat that cannot rewind (`state`), the state page; the drafter section is empty. Known without
/// reading a byte of the seat.
#[must_use]
pub const fn fixture_seat_image_bytes(len: u64, state: bool) -> u64 {
    let state_bytes = if state {
        FIXTURE_SEAT_IMAGE_STATE_BYTES
    } else {
        0
    };
    FIXTURE_SEAT_IMAGE_HEADER_BYTES
        .saturating_add(len.saturating_mul(FIXTURE_SEAT_IMAGE_POSITION_BYTES))
        .saturating_add(state_bytes)
}

/// One byte of what the fixture's seat holds for `position`, or of its state page at `position`.
fn seat_image_mix(model: u64, position: u64, index: u64) -> u8 {
    let word = model.wrapping_mul(0x9e37_79b9_7f4a_7c15)
        ^ position.wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
        ^ index.wrapping_mul(0x1656_67b1_9e37_79f9);
    (word.rotate_left(29) >> 56) as u8
}

/// **Byte `offset` of the fixture's image of `model`'s positions `[start, start + len)`**,
/// addressed by offset and computed from the seat's state: nothing is staged, so a window is read
/// straight from the seat.
#[must_use]
pub fn fixture_seat_image_byte(
    model: ModelHandle,
    (start, len): (u64, u64),
    state: bool,
    offset: u64,
) -> u8 {
    let state_bytes = if state {
        FIXTURE_SEAT_IMAGE_STATE_BYTES
    } else {
        0
    };
    if offset < FIXTURE_SEAT_IMAGE_HEADER_BYTES {
        let words = [
            FIXTURE_SEAT_IMAGE_MAGIC,
            model.0.raw,
            start,
            len,
            state_bytes,
            0,
        ];
        return words
            .get((offset / 8) as usize)
            .and_then(|word| word.to_le_bytes().get((offset % 8) as usize).copied())
            .unwrap_or(0);
    }
    let body = offset - FIXTURE_SEAT_IMAGE_HEADER_BYTES;
    let positions = len.saturating_mul(FIXTURE_SEAT_IMAGE_POSITION_BYTES);
    if body < positions {
        let position = start.saturating_add(body / FIXTURE_SEAT_IMAGE_POSITION_BYTES);
        return seat_image_mix(
            model.0.raw,
            position,
            body % FIXTURE_SEAT_IMAGE_POSITION_BYTES,
        );
    }
    // The state page: the seat's state at the range's end, which is where a seat that cannot
    // rewind stands.
    seat_image_mix(
        !model.0.raw,
        start.saturating_add(len),
        body.saturating_sub(positions),
    )
}

/// The preamble of a group 43 transfer word: read and admit the word, check the workspace and the
/// slot, and refuse a seat a pending verify or a live ticket holds (`BUSY`).
fn seat_image_preamble(
    image: *const crate::plugin::repr::SeatImageRepr,
    function: GroupFunction,
) -> Result<crate::plugin::repr::SeatImageRepr, Status> {
    let image = ffi::read_in_within_call(function, image).map_err(|_| Status::INVALID)?;
    image.admit(function).map_err(|_| Status::INVALID)?;
    let seat = image.seat;
    let state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    admitted_slot(seats, seat.slot)?;
    refuse_pending(&state, seat.workspace, seat.slot)?;
    let workspace = (seat.workspace.0.raw, seat.workspace.0.generation);
    let stepping = state
        .async_tickets
        .values()
        .any(|live| live.workspace == workspace && live.slots.contains(&seat.slot));
    if stepping {
        return Err(Status::BUSY);
    }
    Ok(image)
}

/// **Whether the fixture's seat standing at `positions` can give the range**: a seat that cannot
/// rewind gives only itself whole (`start == 0`, `start + len` its positions); any other gives a
/// range it holds whose start is a block boundary and whose end is one or its own end. Anything
/// else is the miss named `seat-image-range`.
fn seat_image_range_readable(never_rewind: bool, positions: u64, start: u64, end: u64) -> bool {
    if never_rewind {
        return start == 0 && end == positions;
    }
    end <= positions
        && start.is_multiple_of(FIXTURE_BLOCK_POSITIONS)
        && (end.is_multiple_of(FIXTURE_BLOCK_POSITIONS) || end == positions)
}

/// Records the named miss of a range the seat cannot move (ABI 49), as `get_refusal_reason`
/// answers it.
fn name_seat_image_range_miss(state: &mut FixtureState, detail: String) {
    state.last_refusal = Some((
        crate::plugin::repr::RefusalReasonRepr::OTHER,
        format!("seat-image-range: {detail}"),
    ));
}

/// **ABI 49 `export_seat`**: a query answers the image's length when the acquired seat holds the
/// range (0 otherwise, a range the seat cannot move named), staging nothing; a read writes the
/// window computed from the seat as it stands and answers `image_bytes`, or 0 when the seat no
/// longer holds that range at that length. The seat is never changed.
extern "C" fn export_seat(
    image: *const crate::plugin::repr::SeatImageRepr,
    destination: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ExportSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let image = match seat_image_preamble(image, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let seat = image.seat;
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        let Some(end) = image.end() else {
            return Status::INVALID;
        };
        let mut state = state();
        if !state.acquired_seats.contains(&key) {
            return Status::INVALID;
        }
        let never_rewind = state.behaviour.seats_never_rewind;
        let positions = state.seats.get(&key).map_or(0, |record| record.positions);
        let readable = seat_image_range_readable(never_rewind, positions, image.start, end);
        let length = fixture_seat_image_bytes(image.len, never_rewind);
        let answer = if image.image_bytes == 0 {
            if destination.len != 0 {
                return Status::INVALID;
            }
            if readable {
                length
            } else {
                name_seat_image_range_miss(
                    &mut state,
                    format!(
                        "the seat stands at {positions} and cannot give [{}, {end})",
                        image.start
                    ),
                );
                0
            }
        } else if !readable || image.image_bytes != length {
            0
        } else {
            let window = (0..destination.len as u64)
                .map(|index| {
                    fixture_seat_image_byte(
                        seat.model,
                        (image.start, image.len),
                        never_rewind,
                        image.offset + index,
                    )
                })
                .collect::<Vec<u8>>();
            if ffi::write_slice_within_call(function, destination, &window).is_err() {
                return Status::INVALID;
            }
            if state.behaviour.seat_export_answers_short {
                image.image_bytes - 1
            } else {
                image.image_bytes
            }
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 49 `import_seat`**: windows in order into a seat, each compared with this model's image
/// of the range as it lands. The completing window needs the seat acquired (`INVALID`), a seat that
/// cannot rewind only at `start == 0` (the named miss), the seat standing at exactly `start`
/// (`INVALID`); a foreign or broken image is a miss; a dry pool answers its code with nothing
/// taken; otherwise the seat stands at `start + len`.
extern "C" fn import_seat(
    image: *const crate::plugin::repr::SeatImageRepr,
    source: SliceRepr<u8>,
    out: *mut crate::plugin::repr::SeatImageAnswerRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::{SeatAcquireRepr, SeatImageAnswerRepr};
        let function = GroupFunction::ImportSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let image = match seat_image_preamble(image, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(bytes) = ffi::read_slice(function, source) else {
            return Status::INVALID;
        };
        let seat = image.seat;
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        let Some(end) = image.end() else {
            return Status::INVALID;
        };
        let window_end = image.offset.checked_add(bytes.len() as u64);
        if bytes.is_empty() || window_end.is_none_or(|window_end| window_end > image.image_bytes) {
            return Status::INVALID;
        }
        let mut state = state();
        let never_rewind = state.behaviour.seats_never_rewind;
        let mut pending = if image.offset == 0 {
            PendingSeatImport {
                image_bytes: image.image_bytes,
                start: image.start,
                len: image.len,
                received: 0,
                matches: true,
            }
        } else {
            match state.pending_seat_imports.get(&key) {
                Some(pending)
                    if pending.image_bytes == image.image_bytes
                        && pending.start == image.start
                        && pending.len == image.len
                        && pending.received == image.offset =>
                {
                    *pending
                }
                _ => return Status::INVALID,
            }
        };
        let landed = bytes.iter().enumerate().all(|(index, byte)| {
            *byte
                == fixture_seat_image_byte(
                    seat.model,
                    (image.start, image.len),
                    never_rewind,
                    image.offset + index as u64,
                )
        });
        pending.matches &= landed;
        pending.received += bytes.len() as u64;
        if pending.received < pending.image_bytes {
            state.pending_seat_imports.insert(key, pending);
            drop(state);
            return match ffi::write_out_within_call(function, out, SeatImageAnswerRepr::nothing()) {
                Ok(()) => Status::OK,
                Err(_) => Status::INVALID,
            };
        }
        state.pending_seat_imports.remove(&key);
        if !state.acquired_seats.contains(&key) {
            return Status::INVALID;
        }
        let stands = state.seats.get(&key).map_or(0, |record| record.positions);
        let answer = if never_rewind && image.start != 0 {
            name_seat_image_range_miss(
                &mut state,
                format!(
                    "a seat that cannot rewind is imported only whole, not from {}",
                    image.start
                ),
            );
            SeatImageAnswerRepr::nothing()
        } else if stands != image.start {
            return Status::INVALID;
        } else if !pending.matches
            || pending.image_bytes != fixture_seat_image_bytes(image.len, never_rewind)
        {
            SeatImageAnswerRepr::nothing()
        } else if state.behaviour.seat_image_pool_dry != SeatAcquireRepr::EXHAUSTED_NONE {
            // The pool is asked before a byte is written; it cannot give, so nothing is taken.
            SeatImageAnswerRepr {
                exhausted: state.behaviour.seat_image_pool_dry,
                ..SeatImageAnswerRepr::nothing()
            }
        } else {
            let record = state.seats.entry(key).or_default();
            record.positions = end;
            record.blocks = record.blocks.max(blocks_for(end));
            SeatImageAnswerRepr {
                positions: end,
                exhausted: if state.behaviour.seat_import_contradicts {
                    SeatAcquireRepr::EXHAUSTED_BLOCKS
                } else {
                    SeatAcquireRepr::EXHAUSTED_NONE
                },
                ..SeatImageAnswerRepr::nothing()
            }
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 49 `get_seat_image_limits`**: group 30's window, ranged unless the seats cannot rewind,
/// no drafter section, reads ordered behind the seat's last writer, a host tier that frees device
/// memory, and the image of the workspace's whole selected context as the largest.
extern "C" fn get_seat_image_limits(
    workspace: *const SeatContextRepr,
    out: *mut crate::plugin::repr::SeatImageLimitsRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::{PREFIX_TRANSFER_WINDOW_BYTES, SeatImageLimitsRepr};
        let function = GroupFunction::GetSeatImageLimits;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let context = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if context.slot != 0 {
            return Status::INVALID;
        }
        let state = state();
        if let Err(status) = admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            return status;
        }
        let never_rewind = state.behaviour.seats_never_rewind;
        let selected = state
            .workspaces
            .get(&(context.workspace.0.raw, context.workspace.0.generation))
            .map_or(0, |record| record.policy.selected_context);
        let answer = SeatImageLimitsRepr {
            struct_size: std::mem::size_of::<SeatImageLimitsRepr>(),
            window_bytes: if state.behaviour.seat_image_limits_malformed {
                (PREFIX_TRANSFER_WINDOW_BYTES as u64) / 2
            } else {
                PREFIX_TRANSFER_WINDOW_BYTES as u64
            },
            max_image_bytes: fixture_seat_image_bytes(selected, never_rewind)
                .min(crate::plugin::repr::SeatImageRepr::MAX_IMAGE_BYTES),
            ranged: u32::from(!never_rewind),
            carries_drafter: 0,
            seat_reads_unfenced: 1,
            host_tier_reachable: 1,
            reserved: 0,
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 49 seat-image words (group 43).
#[must_use]
pub fn seat_image_table() -> crate::plugin::api::SeatImageApi {
    crate::plugin::api::SeatImageApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SeatImageApi>(),
        export_seat: Some(export_seat),
        import_seat: Some(import_seat),
        get_seat_image_limits: Some(get_seat_image_limits),
    }
}

// ---- asynchronous prefix transfers (ABI 54 group 44) --------------------------------------------

/// **A move on the fixture** (ABI 54): made whole at its enqueue through the fixture's own group 30 and 43 words, window
/// by window over the registered memory, so every poll answers it finished.
#[derive(Clone, Debug)]
pub(crate) struct FixtureTransfer {
    kind: u32,
    image_bytes: u64,
    /// The window it moved (ABI 55): where it starts and its bytes.
    offset: u64,
    length: u64,
    /// The seat an import wrote (to empty it again if the move is cancelled), as its context.
    seat: Option<SeatContextRepr>,
    /// What the move did: an import's positions (0 a miss), an export's whole image (`Some(true)`) or a miss.
    positions: u64,
    landed: bool,
    cancelled: bool,
    /// A window of a windowed import (ABI 60): a cancel of any window of the chain cancels every window of it.
    chain: bool,
}

/// The most bytes the fixture lets one segment be (ABI 54).
pub const FIXTURE_TRANSFER_SEGMENT_BYTES: u64 = 1 << 30;

/// The import windows a seat may have in flight on the fixture (ABI 60): AMD's two.
pub const FIXTURE_IMPORT_WINDOWS: u64 = 2;

fn fixture_transfer_limits(
    whole_imports: bool,
    alignment: u64,
) -> crate::plugin::repr::TransferAsyncLimitsRepr {
    crate::plugin::repr::TransferAsyncLimitsRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::TransferAsyncLimitsRepr>(),
        max_in_flight: 4,
        alignment,
        max_segments: crate::plugin::repr::TRANSFER_MAX_SEGMENTS,
        max_segment_bytes: FIXTURE_TRANSFER_SEGMENT_BYTES,
        max_registered_bytes: 1 << 34,
        max_import_windows_per_seat: if whole_imports {
            0
        } else {
            FIXTURE_IMPORT_WINDOWS
        },
        reserved: 0,
    }
}

/// The admitted workspace context of a group 44 word that names the model by its workspace, or `INVALID`.
fn transfer_workspace_preamble(
    context: *const SeatContextRepr,
    function: GroupFunction,
) -> Result<SeatContextRepr, Status> {
    let context = ffi::read_in_within_call(function, context).map_err(|_| Status::INVALID)?;
    context.admit(function).map_err(|_| Status::INVALID)?;
    let state = state();
    admitted_workspace(
        &state,
        context.model,
        context.workspace,
        context.security,
        context.device_incarnation,
    )?;
    Ok(context)
}

/// **The pieces of a move**: each segment's registered memory cut into windows of at most group 30's window, in order,
/// as (address, length), or `None` when a segment names memory the model never registered.
fn transfer_pieces(
    model: ModelHandle,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    function: GroupFunction,
) -> Option<Vec<(usize, usize)>> {
    let segments = ffi::read_slice(function, segments).ok()?;
    let state = state();
    let window = crate::plugin::repr::PREFIX_TRANSFER_WINDOW_BYTES;
    let mut pieces = Vec::new();
    for segment in segments {
        let (address, length) =
            *state
                .transfer_regions
                .get(&(model.0.raw, model.0.generation, segment.region))?;
        let end = segment.offset.checked_add(segment.length)?;
        if end > length {
            return None;
        }
        let mut at = usize::try_from(segment.offset).ok()?;
        let mut left = usize::try_from(segment.length).ok()?;
        while left > 0 {
            let piece = left.min(window);
            pieces.push((address.checked_add(at)?, piece));
            at += piece;
            left -= piece;
        }
    }
    Some(pieces)
}

fn note_fixture_transfer(model: ModelHandle, ticket: u64, transfer: FixtureTransfer) -> Status {
    let mut state = state();
    let key = (model.0.raw, model.0.generation, ticket);
    if state.transfers.contains_key(&key) {
        return Status::INVALID;
    }
    state.transfers.insert(key, transfer);
    Status::OK
}

extern "C" fn register_region(
    workspace: *const SeatContextRepr,
    region: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::RegisterRegion;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let address = region.ptr as usize;
        let page = usize::try_from(fixture_transfer_alignment()).unwrap_or(4096);
        if !can_write(out)
            || region.ptr.is_null()
            || !address.is_multiple_of(page)
            || !region.len.is_multiple_of(page)
        {
            return Status::INVALID;
        }
        let mut state = state();
        state.next_transfer_region += 1;
        let id = state.next_transfer_region;
        state.transfer_regions.insert(
            (workspace.model.0.raw, workspace.model.0.generation, id),
            (address, region.len as u64),
        );
        drop(state);
        match ffi::write_out_within_call(function, out, id) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn unregister_region(workspace: *const SeatContextRepr, region: u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::UnregisterRegion;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (workspace.model.0.raw, workspace.model.0.generation, region);
        let mut state = state();
        let Some((address, _)) = state.transfer_regions.remove(&key) else {
            return Status::INVALID;
        };
        if let Some(layout) = state.lent_regions.remove(&key) {
            ffi::fixture_free_lent_pages(address, layout);
        }
        Status::OK
    })
}

/// **ABI 76 `lend_region`**: zeroed heap pages the fixture allocates at its transfer alignment and keeps as a group 44
/// region of the model until its unregister frees them.
extern "C" fn lend_region(
    workspace: *const SeatContextRepr,
    bytes: u64,
    out: *mut crate::plugin::repr::LentRegionRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::LendRegion;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let alignment = fixture_transfer_alignment();
        let (Ok(length), Ok(align)) = (usize::try_from(bytes), usize::try_from(alignment)) else {
            return Status::INVALID;
        };
        if !can_write(out) || bytes == 0 || !bytes.is_multiple_of(alignment) {
            return Status::INVALID;
        }
        let Ok(layout) = std::alloc::Layout::from_size_align(length, align) else {
            return Status::INVALID;
        };
        let address = ffi::fixture_lent_pages(layout);
        if address == 0 {
            return Status::BUSY;
        }
        let mut state = state();
        state.next_transfer_region += 1;
        let id = state.next_transfer_region;
        let key = (workspace.model.0.raw, workspace.model.0.generation, id);
        state.transfer_regions.insert(key, (address, bytes));
        state.lent_regions.insert(key, layout);
        drop(state);
        let answer = crate::plugin::repr::LentRegionRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::LentRegionRepr>(),
            region: id,
            address: address as u64,
            bytes,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The regions the fixture has lent model `model` and not had given back** (ABI 76).
#[must_use]
pub fn lent_regions_of(model: (u64, u64)) -> usize {
    state()
        .lent_regions
        .keys()
        .filter(|key| (key.0, key.1) == model)
        .count()
}

/// **ABI 78 `stage_side_rows`**: the fixture's models read no side rows of their own; it keeps the last payload a
/// workspace staged, whole, so a test reads what crossed ([`staged_side_rows`]).
extern "C" fn stage_side_rows(
    workspace: *const SeatContextRepr,
    rows: *const crate::plugin::repr::StepSideRowsRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::StageSideRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if workspace.slot != 0 {
            return Status::INVALID;
        }
        let Ok(rows) = ffi::read_step_side_rows_within_call(rows) else {
            return Status::INVALID;
        };
        state()
            .staged_side_rows
            .insert((workspace.model.0.raw, workspace.model.0.generation), rows);
        Status::OK
    })
}

/// **ABI 79 `stage_side_rows_behind`**: the fixture runs a chained call at its enqueue, so nothing waits; it refuses a
/// ticket that is no live chained call of the workspace, or a row of a slot that call does not step, and keeps the
/// payload as `stage_side_rows` keeps it ([`staged_side_rows`]) with the ticket it landed behind ([`staged_behind`]).
extern "C" fn stage_side_rows_behind(
    workspace: *const SeatContextRepr,
    ticket: u64,
    rows: *const crate::plugin::repr::StepSideRowsRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::StageSideRowsBehind;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if workspace.slot != 0 {
            return Status::INVALID;
        }
        let Ok(rows) = ffi::read_step_side_rows_within_call(rows) else {
            return Status::INVALID;
        };
        let mut state = state();
        let live = (workspace.workspace.0.raw, workspace.workspace.0.generation);
        let call = state
            .async_tickets
            .iter()
            .find(|(key, held)| key.2 == ticket && held.chained && held.workspace == live)
            .map(|(_, held)| held.slots.clone());
        let Some(slots) = call else {
            return Status::INVALID;
        };
        if rows.keys().iter().any(|key| !slots.contains(&key.slot)) {
            return Status::INVALID;
        }
        let model = (workspace.model.0.raw, workspace.model.0.generation);
        state.staged_side_rows.insert(model, rows);
        state.staged_behind.entry(model).or_default().push(ticket);
        Status::OK
    })
}

/// **The tickets model `model`'s side rows were staged behind on the fixture** (ABI 79), in order.
#[must_use]
pub fn staged_behind(model: ModelHandle) -> Vec<u64> {
    state()
        .staged_behind
        .get(&(model.0.raw, model.0.generation))
        .cloned()
        .unwrap_or_default()
}

/// **The side rows model `model` staged last on the fixture** (ABI 78), `None` before any.
#[must_use]
pub fn staged_side_rows(model: ModelHandle) -> Option<crate::plugin::repr::StepSideRows> {
    state()
        .staged_side_rows
        .get(&(model.0.raw, model.0.generation))
        .cloned()
}

// ---- a seated speech model streamed a patch at a time (ABI 87, group 51) ----------------------------

/// **A seat the fixture's `prefill_speech` left** (ABI 87, a row's since ABI 88): the prompt's digest, the next patch, the request's
/// constants and whether it answered its stop.
#[derive(Clone, Copy, Debug)]
struct FixtureSpeechSeat {
    seed: u64,
    next_patch: u32,
    min_patches: u32,
    max_patches: u32,
    stopped: bool,
}

/// **What the fixture's speech model is** (ABI 87): a tiny model whose every answer is a pure function of its inputs.
#[must_use]
pub fn fixture_speech_patches_info() -> crate::plugin::repr::SpeechPatchesInfoRepr {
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

/// One step of the fixture's mixing function: a 64-bit avalanche of `state` and `word`.
fn speech_mix(state: u64, word: u64) -> u64 {
    let mut value = state ^ word.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    value ^= value >> 30;
    value = value.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value ^= value >> 27;
    value = value.wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

/// **The digest of a prompt** (ABI 87): every position, latent, flow step and constant the seat was prefilled with.
fn speech_prompt_seed(prefill: &crate::plugin::repr::SpeechPrefill) -> u64 {
    let mut seed = 0x5eed_u64;
    for position in &prefill.positions {
        seed = speech_mix(
            seed,
            (u64::from(position.kind) << 32) | u64::from(position.value),
        );
    }
    for latent in &prefill.latents {
        seed = speech_mix(seed, u64::from(latent.to_bits()));
    }
    for step in &prefill.flow {
        seed = speech_mix(
            seed,
            (u64::from(step.t.to_bits()) << 32) | u64::from(step.dt.to_bits()),
        );
        seed = speech_mix(seed, u64::from(step.guided));
    }
    speech_mix(seed, u64::from(prefill.cfg.to_bits()))
}

/// **A patch of the fixture's speech** (ABI 87): `patch_samples` samples and the stop head's argmax, a pure function of
/// the seat's prompt, the patch index and the row's noise, so a row's answer is the same alone and in any batch.
fn fixture_speech_patch(seed: u64, patch: u32, noise: &[f32], samples: usize) -> (Vec<f32>, bool) {
    let base = speech_mix(seed, u64::from(patch));
    let energy: f32 = noise.iter().copied().sum();
    let audio = (0..samples)
        .map(|index| {
            let word = speech_mix(base, index as u64);
            let tone = ((word >> 40) as f32) / 16_777_216.0 - 0.5;
            let lean = noise
                .get(index % noise.len().max(1))
                .copied()
                .unwrap_or(0.0);
            0.5 * tone + 0.25 * lean + 0.01 * energy
        })
        .collect();
    (audio, base & 3 == 0)
}

/// **The fixture's latents of a reference** (ABI 87): a patch's are a function of its own samples alone.
fn fixture_reference_latents(
    info: &crate::plugin::repr::SpeechPatchesInfoRepr,
    samples: &[f32],
) -> Vec<f32> {
    let per_patch = info.reference_patch_samples as usize;
    let mut latents = Vec::with_capacity(samples.len() / per_patch.max(1) * info.patch_floats());
    for patch in samples.chunks(per_patch.max(1)) {
        let sum: f32 = patch.iter().copied().sum();
        let mean = sum / patch.len().max(1) as f32;
        for frame in 0..info.patch_frames {
            for channel in 0..info.latent_width {
                latents.push(mean * (frame + 1) as f32 + channel as f32 * 0.125);
            }
        }
    }
    latents
}

/// The fixture's speech model behind a sealed, unreleased model of this fixture under the caller's envelope.
fn speech_model(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<crate::plugin::repr::SpeechPatchesInfoRepr, Status> {
    voice_model(model, context, function)?;
    Ok(fixture_speech_patches_info())
}

/// **ABI 87 `get_speech_patches`**: what the fixture's speech model is.
extern "C" fn get_speech_patches(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut crate::plugin::repr::SpeechPatchesInfoRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetSpeechPatches;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        let answer = match speech_model(model, context, function) {
            Ok(info) => info,
            Err(status) => return status,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 87 `encode_reference`**: a reference's latents, a patch's a function of its own samples.
extern "C" fn encode_reference(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    samples: SliceRepr<f32>,
    latents: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EncodeReference;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        let info = match speech_model(model, context, function) {
            Ok(info) => info,
            Err(status) => return status,
        };
        let Ok(patches) = info.admit_reference(samples.len, latents.len) else {
            return Status::INVALID;
        };
        let Ok(samples) = ffi::read_slice(function, samples) else {
            return Status::INVALID;
        };
        let written = fixture_reference_latents(&info, &samples);
        if ffi::write_slice_within_call(function, latents, &written).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, out, patches) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The seats a speech word may name** (ABI 87): the workspace under the caller's envelope, the executable bound to the
/// pair, and its seat count.
fn speech_workspace(
    state: &mut FixtureState,
    seat: &SeatContextRepr,
    executable: ExecutableHandle,
    function: GroupFunction,
) -> Result<u32, Status> {
    if let Some(status) = refuses_model(state, function, seat.model) {
        return Err(status);
    }
    let seats = admitted_workspace(
        state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    Ok(seats)
}

/// **ABI 88 `prefill_speech`**: keeps each row's prompt digest and constants in its seat, at patch 0. The call is
/// refused whole only for its shape; a row whose seat is past the workspace or already holds a position is that row's
/// `INVALID` (the fixture has no pool, so no row waits on it).
extern "C" fn prefill_speech(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<crate::plugin::repr::SpeechPrefillRowRepr>,
    answers: MutSliceRepr<crate::plugin::repr::SpeechPrefillAnswerRepr>,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::SpeechPrefillAnswerRepr;
        let function = GroupFunction::PrefillSpeech;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let info = fixture_speech_patches_info();
        let Ok(rows) = ffi::read_speech_prefill_rows(rows, &info) else {
            return Status::INVALID;
        };
        if !ffi::can_write_slice(answers, rows.len()) {
            return Status::INVALID;
        }
        let mut state = state();
        let seats = match speech_workspace(&mut state, &workspace, executable, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut written = Vec::with_capacity(rows.len());
        for row in &rows {
            let key = (
                workspace.workspace.0.raw,
                workspace.workspace.0.generation,
                row.slot,
            );
            let holds = state.speech_seats.contains_key(&key)
                || state
                    .seats
                    .get(&key)
                    .is_some_and(|record| record.positions != 0);
            let status = if admitted_slot(seats, row.slot).is_err() || holds {
                Status::INVALID
            } else {
                state.speech_seats.insert(
                    key,
                    FixtureSpeechSeat {
                        seed: speech_prompt_seed(&row.prompt),
                        next_patch: 0,
                        min_patches: row.prompt.min_patches,
                        max_patches: row.prompt.max_patches,
                        stopped: false,
                    },
                );
                Status::OK
            };
            written.push(SpeechPrefillAnswerRepr {
                status: status.0,
                reserved: 0,
            });
        }
        match ffi::write_slice_within_call(function, answers, &written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 87 `step_speech_rows`**: each row's seat's next patch, every row's answer its own. The call is refused whole
/// only for its shape; a row naming a seat with no prompt, one that stopped or a patch that is not the seat's next is
/// that row's `INVALID`.
extern "C" fn step_speech_rows(
    executable: ExecutableHandle,
    workspace: *const SeatContextRepr,
    rows: SliceRepr<crate::plugin::repr::SpeechStepRowRepr>,
    destinations: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<crate::plugin::repr::SpeechStepAnswerRepr>,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::SpeechStepAnswerRepr;
        let function = GroupFunction::StepSpeechRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let info = fixture_speech_patches_info();
        let Ok(rows) = ffi::read_speech_rows(rows, &info) else {
            return Status::INVALID;
        };
        let Ok(destinations) = ffi::read_slice(function, destinations) else {
            return Status::INVALID;
        };
        let inputs: Vec<_> = rows
            .iter()
            .map(crate::plugin::repr::SpeechStepRow::input)
            .collect();
        let lengths: Vec<usize> = destinations.iter().map(|d| d.len).collect();
        if !ffi::can_write_slice(answers, rows.len())
            || crate::plugin::repr::admit_speech_rows(&info, &inputs, &lengths).is_err()
        {
            return Status::INVALID;
        }
        let mut state = state();
        let seats = match speech_workspace(&mut state, &workspace, executable, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let refused = SpeechStepAnswerRepr {
            samples: 0,
            stop: 0,
            status: Status::INVALID.0,
        };
        let mut written = Vec::with_capacity(rows.len());
        for (row, destination) in rows.iter().zip(&destinations) {
            let key = (
                workspace.workspace.0.raw,
                workspace.workspace.0.generation,
                row.slot,
            );
            let seat = state.speech_seats.get_mut(&key);
            let Some(seat) = seat
                .filter(|seat| row.slot < seats && !seat.stopped && seat.next_patch == row.patch)
            else {
                written.push(refused);
                continue;
            };
            // a row whose noise holds no number makes a patch with none (ABI 89): answered so, nothing written
            if !row.noise.iter().all(|value| value.is_finite()) {
                seat.next_patch = row.patch + 1;
                seat.stopped = true;
                written.push(SpeechStepAnswerRepr::NO_NUMBER);
                continue;
            }
            let (audio, head) = fixture_speech_patch(
                seat.seed,
                row.patch,
                &row.noise,
                info.patch_samples as usize,
            );
            let stop = (head && row.patch > seat.min_patches) || row.patch + 1 == seat.max_patches;
            if ffi::write_slice_within_call(function, *destination, &audio).is_err() {
                return Status::INVALID;
            }
            seat.next_patch = row.patch + 1;
            seat.stopped = stop;
            written.push(SpeechStepAnswerRepr {
                samples: audio.len() as u64,
                stop: u32::from(stop),
                status: Status::OK.0,
            });
        }
        match ffi::write_slice_within_call(function, answers, &written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The fixture's speech patches group (ABI 87 group 51).
#[must_use]
pub fn speech_patches_table() -> crate::plugin::api::SpeechPatchesApi {
    crate::plugin::api::SpeechPatchesApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SpeechPatchesApi>(),
        get_speech_patches: Some(get_speech_patches),
        encode_reference: Some(encode_reference),
        prefill_speech: Some(prefill_speech),
        step_speech_rows: Some(step_speech_rows),
    }
}

/// The fixture's step side rows group (ABI 78 group 50).
#[must_use]
pub fn step_side_rows_table() -> crate::plugin::api::StepSideRowsApi {
    crate::plugin::api::StepSideRowsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::StepSideRowsApi>(),
        stage_side_rows: Some(stage_side_rows),
        stage_side_rows_behind: Some(stage_side_rows_behind),
    }
}

/// The fixture's region lending group (ABI 76 group 49).
#[must_use]
pub fn region_lending_table() -> crate::plugin::api::RegionLendingApi {
    crate::plugin::api::RegionLendingApi {
        struct_size: std::mem::size_of::<crate::plugin::api::RegionLendingApi>(),
        lend_region: Some(lend_region),
    }
}

/// **A window of a windowed import on the fixture** (ABI 60), or `None` for a whole import with no chain open on the seat
/// (the caller moves it as under ABI 54). The window at offset zero opens the chain (a seat image's pool asked there: one
/// that cannot give answers `BUSY` with nothing taken); each later window must name the same image and start where the
/// chain's bytes end, and a seat holds at most [`FIXTURE_IMPORT_WINDOWS`] in flight, anything else refused with no effect
/// and the chain standing. Every window's bytes are buffered; the last one's enqueue writes the whole image into the seat
/// through the fixture's own group 30 or 43 words (its effect seen by no word before the last window's collect: every
/// word naming the seat is `BUSY` meanwhile), and a cancel or a release, retire or truncate gives the seat back empty.
fn fixture_import_window(
    ticket: u64,
    seat: SeatContextRepr,
    (prefix, image): (
        Option<crate::plugin::repr::PrefixTransferRepr>,
        Option<crate::plugin::repr::SeatImageRepr>,
    ),
    (offset, image_bytes): (u64, u64),
    pieces: &[(usize, usize)],
) -> Option<Status> {
    use crate::plugin::repr::{
        PREFIX_TRANSFER_WINDOW_BYTES, SeatAcquireRepr, TRANSFER_KIND_IMPORT,
    };
    let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
    let window: u64 = pieces.iter().map(|(_, length)| *length as u64).sum();
    let state = state();
    let open = state.import_chains.get(&key).cloned();
    if open.is_none() && offset == 0 && window == image_bytes {
        return None;
    }
    let function = if image.is_some() {
        GroupFunction::EnqueueImportSeat
    } else {
        GroupFunction::EnqueueImportPrefix
    };
    if state.behaviour.transfer_imports_whole {
        return Some(Status::INVALID);
    }
    match &open {
        // only a window at offset zero opens a chain, and a seat image's pool is asked there
        None if offset != 0 => return Some(Status::INVALID),
        None if image.is_some()
            && state.behaviour.seat_image_pool_dry != SeatAcquireRepr::EXHAUSTED_NONE =>
        {
            return Some(Status::BUSY);
        }
        None => {}
        // another image, another range or a gap: refused with no effect, the chain standing
        Some(chain)
            if chain.prefix != prefix
                || chain.seat != image
                || chain.received.len() as u64 != offset =>
        {
            return Some(Status::INVALID);
        }
        Some(chain) if chain.in_flight.len() as u64 >= FIXTURE_IMPORT_WINDOWS => {
            return Some(Status::BUSY);
        }
        Some(_) => {}
    }
    drop(state);
    let mut bytes = Vec::with_capacity(usize::try_from(window).unwrap_or(0));
    for (address, length) in pieces {
        let piece = SliceRepr {
            ptr: *address as *const u8,
            len: *length,
        };
        let Ok(read) = ffi::read_slice(function, piece) else {
            return Some(Status::INVALID);
        };
        bytes.extend_from_slice(&read);
    }
    let mut state = self::state();
    let chain = state
        .import_chains
        .entry(key)
        .or_insert_with(|| FixtureImportChain {
            prefix,
            seat: image,
            received: Vec::new(),
            in_flight: Vec::new(),
        });
    chain.received.extend_from_slice(&bytes);
    chain.in_flight.push(ticket);
    let last = chain.received.len() as u64 == image_bytes;
    let (mut positions, mut landed) = (0_u64, true);
    if last {
        // the whole image, written into the seat through the fixture's own words
        let Some(chain) = state.import_chains.remove(&key) else {
            return Some(Status::INVALID);
        };
        drop(state);
        let mut at = 0_u64;
        for part in chain.received.chunks(PREFIX_TRANSFER_WINDOW_BYTES) {
            let source = SliceRepr {
                ptr: part.as_ptr(),
                len: part.len(),
            };
            let status = if let Some(named) = chain.prefix {
                let window = crate::plugin::repr::PrefixTransferRepr {
                    offset: at,
                    ..named
                };
                import_prefix(&window, source, &mut positions)
            } else if let Some(named) = chain.seat {
                let window = crate::plugin::repr::SeatImageRepr {
                    offset: at,
                    ..named
                };
                let mut answer = crate::plugin::repr::SeatImageAnswerRepr::nothing();
                let status = import_seat(&window, source, &mut answer);
                positions = if answer.exhausted == SeatAcquireRepr::EXHAUSTED_NONE {
                    answer.positions
                } else {
                    0
                };
                status
            } else {
                Status::INVALID
            };
            if status != Status::OK {
                return Some(status);
            }
            at += part.len() as u64;
        }
        landed = positions != 0;
        state = self::state();
    }
    let model = seat.model;
    drop(state);
    Some(note_fixture_transfer(
        model,
        ticket,
        FixtureTransfer {
            kind: TRANSFER_KIND_IMPORT,
            image_bytes,
            offset,
            length: window,
            seat: Some(seat),
            positions,
            landed,
            cancelled: false,
            chain: true,
        },
    ))
}

/// **The fixture's prefix move**: group 30's words over the pieces, the export staged by its query first, the import's
/// last window answering where the seat stands.
fn fixture_prefix_move(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
    function: GroupFunction,
) -> Status {
    if let Some(status) = refuses(function) {
        return status;
    }
    let Ok(whole) = ffi::read_in_within_call(function, transfer) else {
        return Status::INVALID;
    };
    if whole.admit(function).is_err() {
        return Status::INVALID;
    }
    let Some(pieces) = transfer_pieces(whole.share.model, segments, function) else {
        return Status::INVALID;
    };
    let export = function == GroupFunction::EnqueueExportPrefix;
    if !export {
        let share = whole.share;
        let seat = SeatContextRepr {
            struct_size: std::mem::size_of::<SeatContextRepr>(),
            security: share.security,
            device_incarnation: share.device_incarnation,
            model: share.model,
            workspace: share.workspace,
            slot: share.slot,
            waiting: 0,
        };
        let named = crate::plugin::repr::PrefixTransferRepr { offset: 0, ..whole };
        if let Some(status) = fixture_import_window(
            ticket,
            seat,
            (Some(named), None),
            (whole.offset, whole.image_bytes),
            &pieces,
        ) {
            return status;
        }
    }
    let mut offset = whole.offset;
    let mut answer = 0_u64;
    if export {
        let query = crate::plugin::repr::PrefixTransferRepr {
            offset: 0,
            image_bytes: 0,
            ..whole
        };
        let mut length = 0_u64;
        let status = export_prefix(&query, MutSliceRepr::empty(), &mut length);
        if status != Status::OK {
            return status;
        }
        if length != whole.image_bytes {
            return Status::INVALID;
        }
    }
    for (address, length) in pieces {
        let window = crate::plugin::repr::PrefixTransferRepr { offset, ..whole };
        let status = if export {
            let destination = MutSliceRepr {
                ptr: address as *mut u8,
                len: length,
            };
            export_prefix(&window, destination, &mut answer)
        } else {
            let source = SliceRepr {
                ptr: address as *const u8,
                len: length,
            };
            import_prefix(&window, source, &mut answer)
        };
        if status != Status::OK {
            return status;
        }
        offset += length as u64;
    }
    let share = whole.share;
    note_fixture_transfer(
        share.model,
        ticket,
        FixtureTransfer {
            kind: if export {
                crate::plugin::repr::TRANSFER_KIND_EXPORT
            } else {
                crate::plugin::repr::TRANSFER_KIND_IMPORT
            },
            image_bytes: whole.image_bytes,
            offset: whole.offset,
            length: offset - whole.offset,
            seat: (!export).then_some(SeatContextRepr {
                struct_size: std::mem::size_of::<SeatContextRepr>(),
                security: share.security,
                device_incarnation: share.device_incarnation,
                model: share.model,
                workspace: share.workspace,
                slot: share.slot,
                waiting: 0,
            }),
            positions: if export { 0 } else { answer },
            landed: answer != 0,
            cancelled: false,
            chain: false,
        },
    )
}

extern "C" fn enqueue_export_prefix(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        fixture_prefix_move(
            transfer,
            segments,
            ticket,
            GroupFunction::EnqueueExportPrefix,
        )
    })
}

extern "C" fn enqueue_import_prefix(
    transfer: *const crate::plugin::repr::PrefixTransferRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        fixture_prefix_move(
            transfer,
            segments,
            ticket,
            GroupFunction::EnqueueImportPrefix,
        )
    })
}

/// **The fixture's seat move**: group 43's words over the pieces, the import's last window answering where the seat
/// stands (a pool that cannot give refuses the enqueue `BUSY`, nothing taken).
fn fixture_seat_move(
    image: *const crate::plugin::repr::SeatImageRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
    function: GroupFunction,
) -> Status {
    if let Some(status) = refuses(function) {
        return status;
    }
    let Ok(whole) = ffi::read_in_within_call(function, image) else {
        return Status::INVALID;
    };
    if whole.admit(function).is_err() {
        return Status::INVALID;
    }
    let Some(pieces) = transfer_pieces(whole.seat.model, segments, function) else {
        return Status::INVALID;
    };
    let export = function == GroupFunction::EnqueueExportSeat;
    if !export {
        let named = crate::plugin::repr::SeatImageRepr { offset: 0, ..whole };
        if let Some(status) = fixture_import_window(
            ticket,
            whole.seat,
            (None, Some(named)),
            (whole.offset, whole.image_bytes),
            &pieces,
        ) {
            return status;
        }
    }
    let mut offset = whole.offset;
    let mut positions = 0_u64;
    let mut exported = 0_u64;
    for (address, length) in pieces {
        let window = crate::plugin::repr::SeatImageRepr { offset, ..whole };
        let status = if export {
            let destination = MutSliceRepr {
                ptr: address as *mut u8,
                len: length,
            };
            export_seat(&window, destination, &mut exported)
        } else {
            let source = SliceRepr {
                ptr: address as *const u8,
                len: length,
            };
            let mut answer = crate::plugin::repr::SeatImageAnswerRepr::nothing();
            let status = import_seat(&window, source, &mut answer);
            if answer.exhausted != crate::plugin::repr::SeatAcquireRepr::EXHAUSTED_NONE {
                return Status::BUSY;
            }
            positions = answer.positions;
            status
        };
        if status != Status::OK {
            return status;
        }
        offset += length as u64;
    }
    note_fixture_transfer(
        whole.seat.model,
        ticket,
        FixtureTransfer {
            kind: if export {
                crate::plugin::repr::TRANSFER_KIND_EXPORT
            } else {
                crate::plugin::repr::TRANSFER_KIND_IMPORT
            },
            image_bytes: whole.image_bytes,
            offset: whole.offset,
            length: offset - whole.offset,
            seat: (!export).then_some(whole.seat),
            positions,
            landed: if export {
                exported != 0
            } else {
                positions != 0
            },
            cancelled: false,
            chain: false,
        },
    )
}

extern "C" fn enqueue_export_seat(
    image: *const crate::plugin::repr::SeatImageRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| fixture_seat_move(image, segments, ticket, GroupFunction::EnqueueExportSeat))
}

extern "C" fn enqueue_import_seat(
    image: *const crate::plugin::repr::SeatImageRepr,
    segments: SliceRepr<crate::plugin::repr::TransferSegmentRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| fixture_seat_move(image, segments, ticket, GroupFunction::EnqueueImportSeat))
}

extern "C" fn poll_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut crate::plugin::repr::TransferStateRepr,
) -> Status {
    use crate::plugin::repr::{TRANSFER_DONE, TRANSFER_FAILED, TransferStateRepr};
    ffi::guard(|| {
        let function = GroupFunction::PollTransfer;
        if let Some(status) = refuses(function) {
            return status;
        }
        if state().behaviour.transfer_ticket_forgotten {
            name_unknown_ticket(&mut state(), ticket);
            return Status::INVALID;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (workspace.model.0.raw, workspace.model.0.generation, ticket);
        let Some(live) = state().transfers.get(&key).cloned() else {
            name_unknown_ticket(&mut state(), ticket);
            return Status::INVALID;
        };
        let answer = if live.cancelled || !live.landed {
            TransferStateRepr::of(TRANSFER_FAILED, Status::INVALID.0, 0)
        } else {
            TransferStateRepr::of(TRANSFER_DONE, 0, live.length)
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn cancel_transfer(workspace: *const SeatContextRepr, ticket: u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CancelTransfer;
        if let Some(status) = refuses(function) {
            return status;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (workspace.model.0.raw, workspace.model.0.generation, ticket);
        let mut state = state();
        let Some(live) = state.transfers.get_mut(&key) else {
            return Status::INVALID;
        };
        live.cancelled = true;
        // **a cancel of any window of an import chain ends the chain** (ABI 60): every window of it in flight answers
        // FAILED and the seat is given back empty
        if live.chain
            && let Some(seat) = live.seat
        {
            let seat_key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
            state.import_chains.remove(&seat_key);
            for (other, transfer) in &mut state.transfers {
                if (other.0, other.1) == (key.0, key.1)
                    && transfer.chain
                    && transfer.seat.is_some_and(|held| {
                        (held.workspace, held.slot) == (seat.workspace, seat.slot)
                    })
                {
                    transfer.cancelled = true;
                }
            }
        }
        Status::OK
    })
}

extern "C" fn collect_transfer(
    workspace: *const SeatContextRepr,
    ticket: u64,
    out: *mut crate::plugin::repr::TransferAnswerRepr,
) -> Status {
    use crate::plugin::repr::{TRANSFER_KIND_IMPORT, TransferAnswerRepr};
    ffi::guard(|| {
        let function = GroupFunction::CollectTransfer;
        if let Some(status) = refuses(function) {
            return status;
        }
        if state().behaviour.transfer_ticket_forgotten {
            name_unknown_ticket(&mut state(), ticket);
            return Status::INVALID;
        }
        if state().behaviour.transfer_collect_out_of_order {
            state().last_refusal = Some((
                crate::plugin::repr::RefusalReasonRepr::OTHER,
                format!(
                    "transfer-window-out-of-order: ticket={ticket} seat=0 offset=0 expected_ticket=none \
                     expected_offset=unknown"
                ),
            ));
            return Status::INVALID;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let workspace = match transfer_workspace_preamble(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (workspace.model.0.raw, workspace.model.0.generation, ticket);
        let Some(live) = state().transfers.remove(&key) else {
            name_unknown_ticket(&mut state(), ticket);
            return Status::INVALID;
        };
        if live.chain
            && let Some(seat) = live.seat
        {
            let seat_key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
            if let Some(chain) = state().import_chains.get_mut(&seat_key) {
                chain.in_flight.retain(|other| *other != ticket);
            }
        }
        let landed = live.landed && !live.cancelled;
        // a cancelled import that had written its seat leaves it holding nothing
        if live.kind == TRANSFER_KIND_IMPORT
            && live.landed
            && live.cancelled
            && let Some(seat) = live.seat
        {
            {
                let status = release_seat(&seat);
                if status != Status::OK {
                    return status;
                }
            }
        }
        let answer = TransferAnswerRepr {
            struct_size: std::mem::size_of::<TransferAnswerRepr>(),
            kind: live.kind,
            landed: u32::from(landed),
            image_bytes: live.image_bytes,
            positions: if landed { live.positions } else { 0 },
            offset: live.offset,
            length: live.length,
            reserved: 0,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_transfer_async_limits(
    workspace: *const SeatContextRepr,
    out: *mut crate::plugin::repr::TransferAsyncLimitsRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetTransferAsyncLimits;
        if let Some(status) = refuses(function) {
            return status;
        }
        if let Err(status) = transfer_workspace_preamble(workspace, function) {
            return status;
        }
        let whole = state().behaviour.transfer_imports_whole;
        let alignment = fixture_transfer_alignment();
        match ffi::write_out_within_call(function, out, fixture_transfer_limits(whole, alignment)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 54 asynchronous prefix-transfer words (group 44).
#[must_use]
pub fn prefix_transfer_async_table() -> crate::plugin::api::PrefixTransferAsyncApi {
    crate::plugin::api::PrefixTransferAsyncApi {
        struct_size: std::mem::size_of::<crate::plugin::api::PrefixTransferAsyncApi>(),
        register_region: Some(register_region),
        unregister_region: Some(unregister_region),
        enqueue_export_prefix: Some(enqueue_export_prefix),
        enqueue_import_prefix: Some(enqueue_import_prefix),
        enqueue_export_seat: Some(enqueue_export_seat),
        enqueue_import_seat: Some(enqueue_import_seat),
        poll_transfer: Some(poll_transfer),
        cancel_transfer: Some(cancel_transfer),
        collect_transfer: Some(collect_transfer),
        get_transfer_async_limits: Some(get_transfer_async_limits),
    }
}

// ---- prompt chunks of several seats in one call (ABI 30 group 31, ADR-0058) -------------------

/// **The row the ordinary prefill of one chunk answers on the fixture**: the bytes `execute`
/// writes into a bound output for the seat step payload of `tokens` at `first_position` on `slot`
/// — the transformed payload, then the execute tail, each byte mixed with the bound model's salt.
/// One function for the row `prefill_rows` writes, so a batched chunk answers the ordinary
/// prefill's row by construction, whatever the call's other chunks are.
#[must_use]
pub fn fixture_prefill_row(
    slot: u32,
    first_position: u64,
    tokens: &[u32],
    ordinal: u32,
    row_words: usize,
) -> Vec<f32> {
    let mut payload = Vec::with_capacity(
        crate::plugin::repr::STEP_PAYLOAD_SEAT_HEADER_BYTES.saturating_add(tokens.len() * 4),
    );
    payload.extend_from_slice(&crate::plugin::repr::STEP_PAYLOAD_SEAT_MAGIC.to_le_bytes());
    payload.extend_from_slice(&(tokens.len() as u32).to_le_bytes());
    payload.extend_from_slice(&first_position.to_le_bytes());
    payload.resize(crate::plugin::repr::STEP_PAYLOAD_SEAT_HEADER_BYTES, 0);
    if let Some(word) = payload.get_mut(
        crate::plugin::repr::STEP_PAYLOAD_SEAT_OFFSET
            ..crate::plugin::repr::STEP_PAYLOAD_SEAT_RESERVED_OFFSET,
    ) {
        word.copy_from_slice(&slot.to_le_bytes());
    }
    for token in tokens {
        payload.extend_from_slice(&token.to_le_bytes());
    }
    let mut words = Vec::with_capacity(row_words);
    for word in 0..row_words {
        let mut bytes = [0_u8; 4];
        for (lane, byte) in bytes.iter_mut().enumerate() {
            let index = word * 4 + lane;
            let produced = payload
                .get(index)
                .map_or_else(|| execute_tail(index), |value| transform(*value));
            *byte = produced ^ resident_model_salt(ordinal, index);
        }
        words.push(f32::from_bits(u32::from_le_bytes(bytes)));
    }
    words
}

/// Every `prefill_rows` call the fixture accepted since it was last configured, in order, as the
/// `(slot, first_position, tokens, decides)` of each of its chunks: what a test reads to prove the
/// chunks of several seats reached the backend in one call.
#[must_use]
pub fn prefill_batches() -> Vec<Vec<(u32, u64, usize, bool)>> {
    state().prefill_log.clone()
}

/// **ABI 30 `prefill_rows`**, batched: every chunk's row, when it decides, is exactly the row the
/// ordinary prefill of that chunk answers ([`fixture_prefill_row`]), and every named seat is left
/// holding `first_position + len` positions. The fixture's `execute` keeps no seat's positions,
/// so the position a chunk starts at is not compared with the seat's; its reservation (what the
/// seat holds, or its promise, which a truncation keeps) must cover the chunk's last token, so a
/// host that sends a chunk past its seat's promise is refused. The whole call is admitted before
/// any row is written or any seat moves.
extern "C" fn prefill_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<crate::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PrefillRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || chunks.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(chunks) = ffi::with_slice_bounded(
            function,
            chunks,
            crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_prefill_rows(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        let (answers, tokens_of) =
            match fixture_prefill_rows(&seat, executable, &chunks, |row_words| {
                destinations.iter().all(|row| row.len == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        for (destination, words) in destinations.iter().zip(&answers) {
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        fixture_prefill_commit(&seat, &chunks, &tokens_of);
        match ffi::write_out_within_call(function, out, answers.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The rows of the deciding chunks and the tokens of every chunk, as [`fixture_prefill_rows`] reads them.
type PrefillRowsOutcome = (Vec<Vec<f32>>, Vec<Vec<u32>>);

/// **The body `prefill_rows` and `prefill_greedy` share before anything is written**: every
/// chunk's tokens read, every chunk checked against the bound seats and their reservations, and the
/// row of every deciding chunk, in chunk order, exactly the row the ordinary prefill of that chunk
/// answers ([`fixture_prefill_row`]). `admit_rows` is asked, with the row width, whether the
/// caller's destinations fit. No seat moves here: [`fixture_prefill_commit`] moves them once every
/// answer landed.
fn fixture_prefill_rows(
    seat: &SeatContextRepr,
    executable: ExecutableHandle,
    chunks: &[crate::plugin::repr::PrefillChunkRepr],
    admit_rows: impl Fn(usize) -> bool,
) -> Result<PrefillRowsOutcome, Status> {
    let function = GroupFunction::PrefillRows;
    let mut tokens_of: Vec<Vec<u32>> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        let Ok(tokens) = ffi::read_slice(function, chunk.tokens) else {
            return Err(Status::INVALID);
        };
        tokens_of.push(tokens);
    }
    let state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    let Some((_, extent)) = state.bound_outputs.get(&executable_key).copied() else {
        return Err(Status::INVALID);
    };
    // a row is the bound window's share a seat, or the whole window where the host cut it to one row, as the step word
    // reads it: a lone prompt chunk crosses this word where it crossed the step word before
    let share = extent / (seats as usize).max(1) / 4;
    let Some(row_words) = [share, extent / 4]
        .into_iter()
        .find(|words| *words != 0 && admit_rows(*words))
    else {
        return Err(Status::INVALID);
    };
    for (chunk, tokens) in chunks.iter().zip(&tokens_of) {
        admitted_slot(seats, chunk.slot)?;
        refuse_pending(&state, seat.workspace, chunk.slot)?;
        let record = state
            .seats
            .get(&(
                seat.workspace.0.raw,
                seat.workspace.0.generation,
                chunk.slot,
            ))
            .copied()
            .unwrap_or_default();
        let end = chunk.first_position.saturating_add(tokens.len() as u64);
        if blocks_for(end) > record.blocks.max(record.promised) {
            return Err(Status::INVALID);
        }
    }
    let ordinal = bound_ordinal(&state, executable_key).unwrap_or(0);
    let mut answers: Vec<Vec<f32>> = Vec::new();
    for (chunk, tokens) in chunks.iter().zip(&tokens_of) {
        if chunk.deciding() {
            answers.push(fixture_prefill_row(
                chunk.slot,
                chunk.first_position,
                tokens,
                ordinal,
                row_words,
            ));
        }
    }
    Ok((answers, tokens_of))
}

/// Moves every chunk's seat to `first_position + len` and logs the call ([`prefill_batches`]).
fn fixture_prefill_commit(
    seat: &SeatContextRepr,
    chunks: &[crate::plugin::repr::PrefillChunkRepr],
    tokens_of: &[Vec<u32>],
) {
    let logged = fixture_prefill_moves(seat, chunks, tokens_of);
    state().prefill_log.push(logged);
}

/// Moves every chunk's seat to `first_position + len`, answering the log entry of the chunks moved.
fn fixture_prefill_moves(
    seat: &SeatContextRepr,
    chunks: &[crate::plugin::repr::PrefillChunkRepr],
    tokens_of: &[Vec<u32>],
) -> Vec<(u32, u64, usize, bool)> {
    let mut state = self::state();
    let mut logged = Vec::with_capacity(chunks.len());
    for (chunk, tokens) in chunks.iter().zip(tokens_of) {
        give_a_held_run_up(&mut state, seat, chunk.slot);
        let key = (
            seat.workspace.0.raw,
            seat.workspace.0.generation,
            chunk.slot,
        );
        let record = state.seats.entry(key).or_default();
        record.positions = chunk.first_position + tokens.len() as u64;
        state
            .occupancy
            .insert(key, fixture_step_occupancy(tokens.len() as u64));
        logged.push((
            chunk.slot,
            chunk.first_position,
            tokens.len(),
            chunk.deciding(),
        ));
    }
    logged
}

/// Every `prefill_chunk_run` call that wrote a chunk since the fixture was last configured (ABI 72), as the chunks it
/// wrote whole: what a test reads to prove a run reached the backend as one word.
#[must_use]
pub fn chunk_runs() -> Vec<Vec<(u32, u64, usize, bool)>> {
    state().chunk_run_log.clone()
}

/// A run the fixture holds between two segments (ABI 93).
#[derive(Debug)]
struct HeldChunkRun {
    workspace: (u64, u64),
    chunks: Vec<(u32, u64, usize, bool)>,
    segments: u32,
}

/// **Whether a run carrying a cut budget stops here** (ABI 93, [`Behaviour::chunk_run_segments`]): its next segment
/// counted, the run held until its last. A run of other chunks, a run without a budget and a word naming the held seat
/// ([`give_a_held_run_up`]) end what was held.
fn a_run_stops(seat: &SeatContextRepr, chunks: &[crate::plugin::repr::PrefillChunkRepr]) -> bool {
    let mut state = state();
    let segments = state.behaviour.chunk_run_segments;
    let named: Vec<(u32, u64, usize, bool)> = chunks
        .iter()
        .map(|chunk| {
            (
                chunk.slot,
                chunk.first_position,
                chunk.tokens.len,
                chunk.deciding(),
            )
        })
        .collect();
    let workspace = (seat.workspace.0.raw, seat.workspace.0.generation);
    let run = match state.held_chunk_run.take() {
        Some(held) if held.workspace == workspace && held.chunks == named => held.segments + 1,
        _ => 1,
    };
    if chunks.iter().all(|chunk| chunk.cut_ms() == 0) || run >= segments {
        return false;
    }
    state.held_chunk_run = Some(HeldChunkRun {
        workspace,
        chunks: named,
        segments: run,
    });
    state.last_refusal = Some((
        crate::plugin::repr::RefusalReasonRepr::OTHER,
        crate::plugin::repr::PROMPT_PASS_CUT.to_owned(),
    ));
    true
}

/// A word that names the seat of a held run gives the run up: its next segment is its first (ABI 93).
fn give_a_held_run_up(state: &mut FixtureState, seat: &SeatContextRepr, slot: u32) {
    let workspace = (seat.workspace.0.raw, seat.workspace.0.generation);
    if state.held_chunk_run.as_ref().is_some_and(|held| {
        held.workspace == workspace && held.chunks.iter().any(|chunk| chunk.0 == slot)
    }) {
        state.held_chunk_run = None;
    }
}

/// The segments of the run the fixture holds (ABI 93), none where it holds none.
#[must_use]
pub fn held_chunk_run_segments() -> Option<u32> {
    state().held_chunk_run.as_ref().map(|held| held.segments)
}

/// **ABI 72 `prefill_chunk_run`** (group 48): the run admitted whole ([`crate::plugin::repr::admit_prefill_chunk_run`]),
/// then each chunk written exactly as a `prefill_rows` call of that one chunk writes it ([`fixture_prefill_rows`], the
/// same row and the same seat), one after another; the first chunk that fails stops the run with its own status, the
/// chunks before it written whole and the seat at their end. The count of chunks written is the out parameter on every
/// answer past admission. [`Behaviour::chunk_run_fault`] stops it on purpose.
extern "C" fn prefill_chunk_run(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<crate::plugin::repr::PrefillChunkRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PrefillChunkRun;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || chunks.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(chunks) = ffi::with_slice_bounded(
            function,
            chunks,
            crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let destinations = if rows.len == 0 {
            Vec::new()
        } else {
            let Ok(destinations) = ffi::read_slice(function, rows) else {
                return Status::INVALID;
            };
            destinations
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_prefill_chunk_run(&chunks, &widths, None).is_err() {
            return Status::INVALID;
        }
        if a_run_stops(&seat, &chunks) {
            return match ffi::write_out_within_call(function, out, 0) {
                Ok(()) => Status::BUSY,
                Err(_) => Status::INVALID,
            };
        }
        let fault = state().behaviour.chunk_run_fault;
        let mut written: Vec<(u32, u64, usize, bool)> = Vec::new();
        let mut stopped = Status::OK;
        for (index, chunk) in chunks.iter().enumerate() {
            if let Some((at, status)) = fault
                && at == index as u64
            {
                stopped = status;
                break;
            }
            let one = std::slice::from_ref(chunk);
            let (answers, tokens_of) =
                match fixture_prefill_rows(&seat, executable, one, |row_words| {
                    destinations.iter().all(|row| row.len == row_words)
                }) {
                    Ok(value) => value,
                    Err(status) => {
                        stopped = status;
                        break;
                    }
                };
            for (destination, words) in destinations.iter().zip(&answers) {
                if ffi::write_slice_within_call(function, *destination, words).is_err() {
                    stopped = Status::INVALID;
                    break;
                }
            }
            if stopped != Status::OK {
                break;
            }
            written.extend(fixture_prefill_moves(&seat, one, &tokens_of));
        }
        let mut completed = written.len() as u64;
        if !written.is_empty() {
            state().chunk_run_log.push(written);
        }
        if let Some((count, status)) = state().behaviour.chunk_run_lie {
            completed = count;
            stopped = status;
        }
        match ffi::write_out_within_call(function, out, completed) {
            Ok(()) => stopped,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- greedy picks in place of logits rows (ABI 32 group 33, ADR-0063) --------------------------

/// Every `step_greedy` and `prefill_greedy` call the fixture accepted since it was last configured,
/// in order, as its word and its flags: what a test reads to prove a mixed batch reached the backend
/// in one call.
#[must_use]
pub fn greedy_calls() -> Vec<(GroupFunction, Vec<u8>)> {
    state().greedy_log.clone()
}

/// The flags of a greedy call, read whole (one a step or chunk, at most the word's bound).
fn greedy_flags(
    function: GroupFunction,
    picks: SliceRepr<u8>,
    bound: usize,
) -> Result<Vec<u8>, Status> {
    if picks.len == 0 {
        return Ok(Vec::new());
    }
    ffi::with_slice_bounded(function, picks, bound, |borrowed| Ok(borrowed.to_vec()))
        .map_err(|_| Status::INVALID)
}

/// The caller's row destinations, none when the call carries none.
fn greedy_destinations(
    function: GroupFunction,
    rows: SliceRepr<MutSliceRepr<f32>>,
) -> Result<Vec<MutSliceRepr<f32>>, Status> {
    if rows.len == 0 {
        return Ok(Vec::new());
    }
    ffi::read_slice(function, rows).map_err(|_| Status::INVALID)
}

/// Writes every answered record into the caller's records, leaving the others as the caller left
/// them: the records are read first and written back whole.
fn write_greedy_records(
    function: GroupFunction,
    answers: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    records: &[Option<crate::plugin::repr::GreedyPickRepr>],
) -> Result<(), Status> {
    if answers.len == 0 {
        return if records.is_empty() {
            Ok(())
        } else {
            Err(Status::INVALID)
        };
    }
    let mut current = ffi::read_slice(
        function,
        SliceRepr {
            ptr: answers.ptr.cast_const(),
            len: answers.len,
        },
    )
    .map_err(|_| Status::INVALID)?;
    if current.len() != records.len() {
        return Err(Status::INVALID);
    }
    let broken = state().behaviour.greedy_answers_a_broken_record;
    let past = state().behaviour.greedy_answers_past_the_vocabulary;
    for (slot, record) in current.iter_mut().zip(records) {
        if let Some(record) = record {
            *slot = *record;
            if broken {
                slot.reserved = 1;
            }
            if past && slot.token != crate::plugin::repr::GreedyPickRepr::NONE_TOKEN {
                slot.token = 1 << 20;
            }
        }
    }
    ffi::write_slice_within_call(function, answers, &current).map_err(|_| Status::INVALID)
}

/// The count a greedy word answers: `answered`, or one fewer under
/// [`Behaviour::greedy_answers_one_short`].
fn greedy_count(answered: u64) -> u64 {
    if state().behaviour.greedy_answers_one_short {
        answered.saturating_sub(1)
    } else {
        answered
    }
}

/// **ABI 32 `step_greedy`**: `step_rows` with a flag a step. Every row is exactly the row
/// `step_rows` writes for that step (the same body, [`fixture_step_rows`]), and every flagged step's
/// record is [`crate::plugin::repr::GreedyPickRepr::of_row`] of that row. An absent step
/// ([`FIXTURE_ABSENT_STEP_TOKEN`]) writes neither its row nor its record.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
extern "C" fn step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::StepGreedy;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || presence.ptr.is_null() || steps.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let flags = match greedy_flags(function, picks, steps.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_step_greedy(steps.len(), &flags, &widths, answers.len, None)
            .is_err()
        {
            return Status::INVALID;
        }
        let (marks, rows_of) =
            match fixture_step_rows(&seat, executable, &steps, presence.len, |row_words| {
                widths.iter().all(|width| *width == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let mut destinations = destinations.iter();
        let mut records = Vec::with_capacity(answers.len);
        for ((flag, mark), words) in flags.iter().zip(&marks).zip(&rows_of) {
            if *flag == 1 {
                records
                    .push((*mark == 1).then(|| crate::plugin::repr::GreedyPickRepr::of_row(words)));
                continue;
            }
            let Some(destination) = destinations.next() else {
                return Status::INVALID;
            };
            if *mark == 1 && ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        if let Err(status) = write_greedy_records(function, answers, &records) {
            return status;
        }
        if ffi::write_slice_within_call(function, presence, &marks).is_err() {
            return Status::INVALID;
        }
        state().greedy_log.push((function, flags));
        let written = marks.iter().filter(|mark| **mark == 1).count() as u64;
        match ffi::write_out_within_call(function, out, greedy_count(written)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 32 `prefill_greedy`**: `prefill_rows` with a flag a chunk. Every deciding chunk's row is
/// exactly the row `prefill_rows` writes ([`fixture_prefill_rows`]), every flagged chunk's record
/// [`crate::plugin::repr::GreedyPickRepr::of_row`] of that row, and every seat moves as
/// `prefill_rows` moves it.
extern "C" fn prefill_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    chunks: SliceRepr<crate::plugin::repr::PrefillChunkRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PrefillGreedy;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || chunks.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(chunks) = ffi::with_slice_bounded(
            function,
            chunks,
            crate::plugin::repr::BATCHED_PREFILL_MAX_CHUNKS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let flags = match greedy_flags(function, picks, chunks.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        let Ok(deciding) =
            crate::plugin::repr::admit_prefill_greedy(&chunks, &flags, &widths, answers.len, None)
        else {
            return Status::INVALID;
        };
        let (rows_of, tokens_of) =
            match fixture_prefill_rows(&seat, executable, &chunks, |row_words| {
                widths.iter().all(|width| *width == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let mut destinations = destinations.iter();
        let mut records = Vec::with_capacity(answers.len);
        let deciding_flags = chunks
            .iter()
            .zip(&flags)
            .filter(|(chunk, _)| chunk.deciding())
            .map(|(_, flag)| *flag);
        for (flag, words) in deciding_flags.zip(&rows_of) {
            if flag == 1 {
                records.push(Some(crate::plugin::repr::GreedyPickRepr::of_row(words)));
                continue;
            }
            let Some(destination) = destinations.next() else {
                return Status::INVALID;
            };
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        if let Err(status) = write_greedy_records(function, answers, &records) {
            return status;
        }
        fixture_prefill_commit(&seat, &chunks, &tokens_of);
        state().greedy_log.push((function, flags));
        match ffi::write_out_within_call(function, out, greedy_count(deciding)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 33 `verify_greedy`**: `verify_rows` with a flag a run. Every row of an unflagged run is
/// exactly the row `verify_rows` writes ([`fixture_verify_rows`]), every token of a flagged run
/// answers [`crate::plugin::repr::GreedyPickRepr::of_row`] of that row, and every seat moves as
/// `verify_rows` moves it (verify-pending).
extern "C" fn verify_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<crate::plugin::repr::VerifyRunRepr>,
    picks: SliceRepr<u8>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::VerifyGreedy;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || runs.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(runs) = ffi::with_slice_bounded(
            function,
            runs,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let flags = match greedy_flags(function, picks, runs.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_verify_greedy(
            &runs,
            &flags,
            &widths,
            answers.len,
            None,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let (rows_of, tokens_of) =
            match fixture_verify_rows(&seat, executable, &runs, |_, row_words| {
                widths.iter().all(|width| *width == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let total = rows_of.len();
        let mut destinations = destinations.iter();
        let mut records = Vec::with_capacity(answers.len);
        let row_flags = runs
            .iter()
            .zip(&flags)
            .flat_map(|(run, flag)| std::iter::repeat_n(*flag, run.tokens.len));
        for (flag, words) in row_flags.zip(&rows_of) {
            if flag == 1 {
                records.push(Some(crate::plugin::repr::GreedyPickRepr::of_row(words)));
                continue;
            }
            let Some(destination) = destinations.next() else {
                return Status::INVALID;
            };
            if ffi::write_slice_within_call(function, *destination, words).is_err() {
                return Status::INVALID;
            }
        }
        if let Err(status) = write_greedy_records(function, answers, &records) {
            return status;
        }
        fixture_verify_commit(&seat, &runs, &tokens_of);
        state().greedy_log.push((function, flags));
        match ffi::write_out_within_call(function, out, greedy_count(total as u64)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- sampled picks in place of logits rows (ABI 45 group 42) ------------------------------------

/// The kinds of a sampled call, read whole (one a step or run, at most the word's bound).
fn sampled_kinds(
    function: GroupFunction,
    kinds: SliceRepr<u8>,
    bound: usize,
) -> Result<Vec<u8>, Status> {
    greedy_flags(function, kinds, bound)
}

/// The parameters of a sampled call, read whole (one a step or run, at most the word's bound).
fn sampled_params(
    function: GroupFunction,
    params: SliceRepr<crate::plugin::repr::SamplingParamsRepr>,
    bound: usize,
) -> Result<Vec<crate::plugin::repr::SamplingParamsRepr>, Status> {
    if params.len == 0 {
        return Ok(Vec::new());
    }
    let read = ffi::with_slice_bounded(function, params, bound, |borrowed| Ok(borrowed.to_vec()))
        .map_err(|_| Status::INVALID)?;
    // a fixture whose picks declare no soft-cap refuses a capped record before any effect (ABI 71)
    if state().behaviour.soft_cap_absent && crate::plugin::repr::any_soft_cap(&read) {
        return Err(Status::INVALID);
    }
    Ok(read)
}

/// Writes every answered sampled record into the caller's records, leaving the others as the
/// caller left them, as [`write_greedy_records`] writes the greedy ones.
fn write_sampled_records(
    function: GroupFunction,
    answers: MutSliceRepr<crate::plugin::repr::SampledPickRepr>,
    records: &[Option<crate::plugin::repr::SampledPickRepr>],
) -> Result<(), Status> {
    if answers.len == 0 {
        return if records.is_empty() {
            Ok(())
        } else {
            Err(Status::INVALID)
        };
    }
    let mut current = ffi::read_slice(
        function,
        SliceRepr {
            ptr: answers.ptr.cast_const(),
            len: answers.len,
        },
    )
    .map_err(|_| Status::INVALID)?;
    if current.len() != records.len() {
        return Err(Status::INVALID);
    }
    let broken = state().behaviour.greedy_answers_a_broken_record;
    for (slot, record) in current.iter_mut().zip(records) {
        if let Some(record) = record {
            *slot = *record;
            if broken {
                slot.reserved = 1;
            }
        }
    }
    ffi::write_slice_within_call(function, answers, &current).map_err(|_| Status::INVALID)
}

/// Whether every kind `2` entry's parameters hold against the fixture's own vocabulary, `width`:
/// a top-k bound past it is refused even when the call carries no row the host could bound it by.
fn sampled_params_hold(
    kinds: &[u8],
    params: &[crate::plugin::repr::SamplingParamsRepr],
    width: usize,
) -> bool {
    let vocabulary = u32::try_from(width).unwrap_or(u32::MAX);
    kinds.iter().zip(params).all(|(kind, entry)| {
        *kind != crate::plugin::repr::SAMPLED_KIND_SAMPLED || entry.admit(vocabulary).is_ok()
    })
}

/// **ABI 45 `step_sampled`**: `step_rows` with a kind a step. Every row is exactly the row
/// `step_rows` writes for that step (the same body, [`fixture_step_rows`]); a step of kind `1`
/// answers [`crate::plugin::repr::GreedyPickRepr::of_row`] of that row and one of kind `2`
/// [`crate::plugin::repr::SampledPickRepr::of_row`] of it under the step's parameters. An absent
/// step ([`FIXTURE_ABSENT_STEP_TOKEN`]) writes neither its row nor its record.
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
extern "C" fn step_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<crate::plugin::repr::SamplingParamsRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    sampled: MutSliceRepr<crate::plugin::repr::SampledPickRepr>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED};
    ffi::guard(|| {
        let function = GroupFunction::StepSampled;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || presence.ptr.is_null() || steps.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let kinds = match sampled_kinds(function, kinds, steps.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let params = match sampled_params(function, params, steps.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_step_sampled(
            steps.len(),
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let (marks, rows_of) =
            match fixture_step_rows(&seat, executable, &steps, presence.len, |row_words| {
                widths.iter().all(|width| *width == row_words)
                    && sampled_params_hold(&kinds, &params, row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let mut destinations = destinations.iter();
        let mut greedy_records = Vec::with_capacity(greedy.len);
        let mut sampled_records = Vec::with_capacity(sampled.len);
        for (((kind, entry), mark), words) in kinds.iter().zip(&params).zip(&marks).zip(&rows_of) {
            match *kind {
                SAMPLED_KIND_GREEDY => greedy_records
                    .push((*mark == 1).then(|| crate::plugin::repr::GreedyPickRepr::of_row(words))),
                SAMPLED_KIND_SAMPLED => sampled_records.push(
                    (*mark == 1)
                        .then(|| crate::plugin::repr::SampledPickRepr::of_row(words, entry)),
                ),
                _ => {
                    let Some(destination) = destinations.next() else {
                        return Status::INVALID;
                    };
                    if *mark == 1
                        && ffi::write_slice_within_call(function, *destination, words).is_err()
                    {
                        return Status::INVALID;
                    }
                }
            }
        }
        if let Err(status) = write_greedy_records(function, greedy, &greedy_records) {
            return status;
        }
        if let Err(status) = write_sampled_records(function, sampled, &sampled_records) {
            return status;
        }
        if ffi::write_slice_within_call(function, presence, &marks).is_err() {
            return Status::INVALID;
        }
        state().greedy_log.push((function, kinds));
        let written = marks.iter().filter(|mark| **mark == 1).count() as u64;
        match ffi::write_out_within_call(function, out, greedy_count(written)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 45 `verify_sampled`**: `verify_rows` with a kind a run. Every row of a run of kind `0` is
/// exactly the row `verify_rows` writes ([`fixture_verify_rows`]), every token of a run of kind
/// `1` answers [`crate::plugin::repr::GreedyPickRepr::of_row`] of that row and every token `r` of
/// a run of kind `2` [`crate::plugin::repr::SampledPickRepr::of_row`] of it under the run's
/// parameters moved to row `r`, and every seat moves as `verify_rows` moves it (verify-pending).
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
extern "C" fn verify_sampled(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<crate::plugin::repr::VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<crate::plugin::repr::SamplingParamsRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    sampled: MutSliceRepr<crate::plugin::repr::SampledPickRepr>,
    out: *mut u64,
) -> Status {
    use crate::plugin::repr::{SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED};
    ffi::guard(|| {
        let function = GroupFunction::VerifySampled;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || runs.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(runs) = ffi::with_slice_bounded(
            function,
            runs,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        let kinds = match sampled_kinds(function, kinds, runs.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let params = match sampled_params(function, params, runs.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        if crate::plugin::repr::admit_verify_sampled(
            &runs,
            &kinds,
            &params,
            &widths,
            greedy.len,
            sampled.len,
            None,
            crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let (rows_of, tokens_of) =
            match fixture_verify_rows(&seat, executable, &runs, |_, row_words| {
                widths.iter().all(|width| *width == row_words)
                    && sampled_params_hold(&kinds, &params, row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let total = rows_of.len();
        let mut destinations = destinations.iter();
        let mut greedy_records = Vec::with_capacity(greedy.len);
        let mut sampled_records = Vec::with_capacity(sampled.len);
        let row_entries =
            runs.iter()
                .zip(kinds.iter().zip(&params))
                .flat_map(|(run, (kind, entry))| {
                    (0..run.tokens.len as u64).map(move |row| (*kind, entry.at_row(row)))
                });
        for ((kind, entry), words) in row_entries.zip(&rows_of) {
            match kind {
                SAMPLED_KIND_GREEDY => {
                    greedy_records.push(Some(crate::plugin::repr::GreedyPickRepr::of_row(words)));
                }
                SAMPLED_KIND_SAMPLED => sampled_records.push(Some(
                    crate::plugin::repr::SampledPickRepr::of_row(words, &entry),
                )),
                _ => {
                    let Some(destination) = destinations.next() else {
                        return Status::INVALID;
                    };
                    if ffi::write_slice_within_call(function, *destination, words).is_err() {
                        return Status::INVALID;
                    }
                }
            }
        }
        if let Err(status) = write_greedy_records(function, greedy, &greedy_records) {
            return status;
        }
        if let Err(status) = write_sampled_records(function, sampled, &sampled_records) {
            return status;
        }
        fixture_verify_commit(&seat, &runs, &tokens_of);
        state().greedy_log.push((function, kinds));
        match ffi::write_out_within_call(function, out, greedy_count(total as u64)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// Writes every speculative record into the caller's records, as [`write_sampled_records`] does.
fn write_speculative_records(
    function: GroupFunction,
    answers: MutSliceRepr<crate::plugin::repr::SpeculativePickRepr>,
    records: &[crate::plugin::repr::SpeculativePickRepr],
) -> Result<(), Status> {
    if answers.len != records.len() {
        return Err(Status::INVALID);
    }
    if records.is_empty() {
        return Ok(());
    }
    let broken = state().behaviour.greedy_answers_a_broken_record;
    let written: Vec<crate::plugin::repr::SpeculativePickRepr> = records
        .iter()
        .map(|record| crate::plugin::repr::SpeculativePickRepr {
            reserved: u32::from(broken),
            ..*record
        })
        .collect();
    ffi::write_slice_within_call(function, answers, &written).map_err(|_| Status::INVALID)
}

/// **ABI 46 `verify_speculative`**: `verify_sampled` with speculative runs. Kinds `0` to `2`
/// answer as `verify_sampled` answers them; every row `r` of a run of kind `3` answers
/// [`crate::plugin::repr::SpeculativePickRepr::of_row`] of its row under the run's parameters moved
/// to row `r`, judging the run's next proposal record (none for the run's last row). Every seat
/// moves as `verify_rows` moves it (verify-pending).
#[allow(
    clippy::too_many_arguments,
    reason = "the word's own arguments, as the C table spells them"
)]
extern "C" fn verify_speculative(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    runs: SliceRepr<crate::plugin::repr::VerifyRunRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<crate::plugin::repr::SamplingParamsRepr>,
    proposals: SliceRepr<crate::plugin::repr::DraftProposalRepr>,
    rows: SliceRepr<MutSliceRepr<f32>>,
    greedy: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    sampled: MutSliceRepr<crate::plugin::repr::SampledPickRepr>,
    speculative: MutSliceRepr<crate::plugin::repr::SpeculativePickRepr>,
    out: *mut u64,
) -> Status {
    use crate::plugin::repr::{
        SAMPLED_KIND_GREEDY, SAMPLED_KIND_SAMPLED, SAMPLED_KIND_SPECULATIVE,
    };
    ffi::guard(|| {
        let function = GroupFunction::VerifySpeculative;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) || runs.ptr.is_null() {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let bound = crate::plugin::repr::SPECULATIVE_VERIFY_DEFAULT_ROWS as usize;
        let Ok(runs) =
            ffi::with_slice_bounded(function, runs, bound, |borrowed| Ok(borrowed.to_vec()))
        else {
            return Status::INVALID;
        };
        let kinds = match sampled_kinds(function, kinds, runs.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let params = match sampled_params(function, params, runs.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let proposals = if proposals.len == 0 {
            Vec::new()
        } else {
            match ffi::with_slice_bounded(function, proposals, bound, |borrowed| {
                Ok(borrowed.to_vec())
            }) {
                Ok(value) => value,
                Err(_) => return Status::INVALID,
            }
        };
        let destinations = match greedy_destinations(function, rows) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let widths: Vec<usize> = destinations.iter().map(|row| row.len).collect();
        // the runs' tokens, read whole for the proposal records' admission
        let mut run_tokens: Vec<Vec<u32>> = Vec::with_capacity(runs.len());
        for run in &runs {
            if run.admit().is_err() {
                return Status::INVALID;
            }
            match ffi::read_slice(function, run.tokens) {
                Ok(tokens) => run_tokens.push(tokens),
                Err(_) => return Status::INVALID,
            }
        }
        let borrowed: Vec<&[u32]> = run_tokens.iter().map(Vec::as_slice).collect();
        if crate::plugin::repr::admit_speculative_kinds(
            &kinds,
            &params,
            &borrowed,
            &proposals,
            &widths,
            greedy.len,
            sampled.len,
            speculative.len,
            None,
            function,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        let (rows_of, tokens_of) =
            match fixture_verify_rows(&seat, executable, &runs, |_, row_words| {
                widths.iter().all(|width| *width == row_words)
            }) {
                Ok(value) => value,
                Err(status) => return status,
            };
        let total = rows_of.len();
        let mut destinations = destinations.iter();
        let mut greedy_records = Vec::with_capacity(greedy.len);
        let mut sampled_records = Vec::with_capacity(sampled.len);
        let mut speculative_records = Vec::with_capacity(speculative.len);
        let mut next_proposal = proposals.iter();
        let row_entries =
            runs.iter()
                .zip(kinds.iter().zip(&params))
                .flat_map(|(run, (kind, entry))| {
                    let last = run.tokens.len as u64 - 1;
                    (0..=last).map(move |row| (*kind, entry.at_row(row), row == last))
                });
        for ((kind, entry, last), words) in row_entries.zip(&rows_of) {
            match kind {
                SAMPLED_KIND_GREEDY => {
                    greedy_records.push(Some(crate::plugin::repr::GreedyPickRepr::of_row(words)));
                }
                SAMPLED_KIND_SAMPLED => sampled_records.push(Some(
                    crate::plugin::repr::SampledPickRepr::of_row(words, &entry),
                )),
                SAMPLED_KIND_SPECULATIVE => {
                    let proposal = if last { None } else { next_proposal.next() };
                    speculative_records.push(crate::plugin::repr::SpeculativePickRepr::of_row(
                        words, &entry, proposal,
                    ));
                }
                _ => {
                    let Some(destination) = destinations.next() else {
                        return Status::INVALID;
                    };
                    if ffi::write_slice_within_call(function, *destination, words).is_err() {
                        return Status::INVALID;
                    }
                }
            }
        }
        if let Err(status) = write_greedy_records(function, greedy, &greedy_records) {
            return status;
        }
        if let Err(status) = write_sampled_records(function, sampled, &sampled_records) {
            return status;
        }
        if let Err(status) = write_speculative_records(function, speculative, &speculative_records)
        {
            return status;
        }
        fixture_verify_commit(&seat, &runs, &tokens_of);
        state().greedy_log.push((function, kinds));
        match ffi::write_out_within_call(function, out, greedy_count(total as u64)) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 45 sampled-rows words (group 42) and, since ABI 46, its speculative words.
#[must_use]
pub fn sampled_rows_table() -> crate::plugin::api::SampledRowsApi {
    crate::plugin::api::SampledRowsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SampledRowsApi>(),
        step_sampled: Some(step_sampled),
        verify_sampled: Some(verify_sampled),
        verify_speculative: Some(verify_speculative),
        draft_sampled: Some(draft_sampled),
    }
}

/// The ABI 32 greedy-rows words (group 33) and, since ABI 33, `verify_greedy`.
#[must_use]
pub fn greedy_rows_table() -> crate::plugin::api::GreedyRowsApi {
    crate::plugin::api::GreedyRowsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::GreedyRowsApi>(),
        step_greedy: Some(step_greedy),
        prefill_greedy: Some(prefill_greedy),
        verify_greedy: Some(verify_greedy),
    }
}

/// The ABI 30 batched-prefill word (group 31).
#[must_use]
pub fn prompt_chunk_run_table() -> crate::plugin::api::PromptChunkRunApi {
    crate::plugin::api::PromptChunkRunApi {
        struct_size: std::mem::size_of::<crate::plugin::api::PromptChunkRunApi>(),
        prefill_chunk_run: Some(prefill_chunk_run),
    }
}

pub fn batched_prefill_table() -> crate::plugin::api::BatchedPrefillApi {
    crate::plugin::api::BatchedPrefillApi {
        struct_size: std::mem::size_of::<crate::plugin::api::BatchedPrefillApi>(),
        prefill_rows: Some(prefill_rows),
    }
}

// ---- a voice: ids in, samples out (ABI 35 group 34, ADR-0013 amendment of 2026-11-01) ---------

/// The fixture voice's sample rate.
pub const FIXTURE_VOICE_SAMPLE_RATE: u32 = 16_000;
/// The ids the fixture voice's alphabet holds.
pub const FIXTURE_VOICE_ID_COUNT: u32 = 64;
/// The longest request the fixture voice takes.
pub const FIXTURE_VOICE_MAX_IDS: u32 = 256;
/// The fixture voice's duration clamp, in frames.
pub const FIXTURE_VOICE_MAX_FRAMES_PER_ID: u32 = 8;
/// The fixture voice's samples per frame.
pub const FIXTURE_VOICE_HOP: u32 = 4;

/// What the fixture voice is.
#[must_use]
pub fn fixture_voice_info() -> crate::plugin::repr::VoiceInfoRepr {
    crate::plugin::repr::VoiceInfoRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::VoiceInfoRepr>(),
        sample_rate: FIXTURE_VOICE_SAMPLE_RATE,
        id_count: FIXTURE_VOICE_ID_COUNT,
        max_ids: FIXTURE_VOICE_MAX_IDS,
        max_frames_per_id: FIXTURE_VOICE_MAX_FRAMES_PER_ID,
        hop: FIXTURE_VOICE_HOP,
        max_in_flight: 1,
        working_set_bytes: 1 << 20,
        noise_scale_default: 0.667,
        length_scale_default: 1.0,
        noise_w_default: 0.8,
        length_scale_min: 0.25,
        length_scale_max: 4.0,
        reserved: 0,
    }
}

/// **The fixture voice's samples, as a pure function of the request** (the oracle the host loop and
/// the bridge are tested against): id `i` lasts `min(ceil((i % 3 + 1) x length_scale), clamp)` frames
/// of `hop` samples; sample `k` of the stream is `((id x 31 + k) % 17) / 17 - 0.5` plus
/// `noise_scale x (hash(seed, k) - 0.5)`.
#[must_use]
pub fn fixture_voice_samples(
    ids: &[u32],
    noise_scale: f32,
    length_scale: f32,
    seed: u64,
) -> Vec<f32> {
    let mut out = Vec::new();
    for id in ids {
        let frames = (((id % 3 + 1) as f32 * length_scale).ceil() as u32)
            .min(FIXTURE_VOICE_MAX_FRAMES_PER_ID);
        for k in 0..frames * FIXTURE_VOICE_HOP {
            let base = ((id * 31 + k) % 17) as f32 / 17.0 - 0.5;
            let index = out.len() as u64;
            let mixed = (seed ^ index.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let noise = ((mixed >> 40) as f32) / 16_777_216.0 - 0.5;
            out.push(base + noise_scale * noise);
        }
    }
    out
}

/// A sealed, unreleased model of this fixture under the caller's envelope: the voice.
fn voice_model(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    function: GroupFunction,
) -> Result<(), Status> {
    let context = model_context(context, function)?;
    let state = state();
    let record = state
        .models
        .get(&(model.0.raw, model.0.generation))
        .ok_or(Status::INVALID)?;
    if model.generation() != state.generation
        || record.context != context.security
        || record.device.generation() != context.device_incarnation
    {
        return Err(Status::DENIED);
    }
    if record.released {
        return Err(Status::ALREADY_RELEASED);
    }
    Ok(())
}

/// **ABI 35 `get_voice`**: what the fixture voice is.
extern "C" fn get_voice(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    out: *mut crate::plugin::repr::VoiceInfoRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetVoice;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        if let Err(status) = voice_model(model, context, function) {
            return status;
        }
        let mut answer = fixture_voice_info();
        if state().behaviour.voice_answers_a_broken_description {
            answer.hop = 0;
        }
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 35 `synthesize`**: one request into the caller's storage, bounded by the voice's clamp.
extern "C" fn synthesize(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    request: *const crate::plugin::repr::SynthesisRequestRepr,
    samples: MutSliceRepr<f32>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::Synthesize;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !valid_output(out) {
            return Status::INVALID;
        }
        if let Err(status) = voice_model(model, context, function) {
            return status;
        }
        let Ok(request) = ffi::read_in_within_call(function, request) else {
            return Status::INVALID;
        };
        let info = fixture_voice_info();
        if request.admit(&info).is_err() {
            return Status::INVALID;
        }
        let Ok(ids) = ffi::read_slice(function, request.ids) else {
            return Status::INVALID;
        };
        let Some(bound) = info.samples_bound(ids.len()) else {
            return Status::INVALID;
        };
        if ids.iter().any(|id| *id >= info.id_count) || (samples.len as u64) < bound {
            return Status::INVALID;
        }
        let audio = fixture_voice_samples(
            &ids,
            request.noise_scale,
            request.length_scale,
            request.seed,
        );
        if audio.len() as u64 > bound {
            return Status::INVALID;
        }
        if ffi::write_slice_within_call(function, samples, &audio).is_err() {
            return Status::INVALID;
        }
        let mut written = audio.len() as u64;
        if state().behaviour.voice_answers_past_the_bound {
            written = bound + 1;
        }
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 43 `synthesize_rows`**: several requests of the fixture voice, each into its own storage with its own answer. The call is refused whole for its own shape (handle, context,
/// the row count, the three arrays, destinations that overlap); a row the single word would refuse is answered `INVALID` and the others run. Every row is `synthesize`'s answer by construction.
extern "C" fn synthesize_rows(
    model: ModelHandle,
    context: *const ModelLoadContextRepr,
    requests: SliceRepr<crate::plugin::repr::SynthesisRequestRepr>,
    destinations: SliceRepr<MutSliceRepr<f32>>,
    answers: MutSliceRepr<crate::plugin::repr::SynthesisAnswerRepr>,
) -> Status {
    use crate::plugin::repr::{SYNTHESIS_ROWS_MAX, SynthesisAnswerRepr};
    ffi::guard(|| {
        let function = GroupFunction::SynthesizeRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        if let Err(status) = voice_model(model, context, function) {
            return status;
        }
        let (Ok(requests), Ok(destinations)) = (
            ffi::read_slice(function, requests),
            ffi::read_slice(function, destinations),
        ) else {
            return Status::INVALID;
        };
        let count = requests.len();
        if count == 0
            || count > SYNTHESIS_ROWS_MAX
            || destinations.len() != count
            || answers.len != count
        {
            return Status::INVALID;
        }
        // the destinations are the rows' own storage: none may overlap another
        let mut ranges: Vec<(usize, usize)> = destinations
            .iter()
            .map(|d| {
                let start = d.ptr as usize;
                (
                    start,
                    start.saturating_add(d.len * std::mem::size_of::<f32>()),
                )
            })
            .collect();
        ranges.sort_unstable();
        if ranges
            .windows(2)
            .any(|pair| matches!(pair, [first, second] if first.1 > second.0))
        {
            return Status::INVALID;
        }
        let info = fixture_voice_info();
        let mut results = Vec::with_capacity(count);
        for (request, destination) in requests.iter().zip(&destinations) {
            let row = (|| -> Result<u64, Status> {
                if request.admit(&info).is_err() {
                    return Err(Status::INVALID);
                }
                let ids = ffi::read_slice(function, request.ids).map_err(|_| Status::INVALID)?;
                let bound = info.samples_bound(ids.len()).ok_or(Status::INVALID)?;
                if ids.iter().any(|id| *id >= info.id_count) || (destination.len as u64) < bound {
                    return Err(Status::INVALID);
                }
                let audio = fixture_voice_samples(
                    &ids,
                    request.noise_scale,
                    request.length_scale,
                    request.seed,
                );
                if audio.len() as u64 > bound {
                    return Err(Status::INVALID);
                }
                ffi::write_slice_within_call(function, *destination, &audio)
                    .map_err(|_| Status::INVALID)?;
                Ok(audio.len() as u64)
            })();
            results.push(match row {
                Ok(written) => SynthesisAnswerRepr {
                    written,
                    status: Status::OK.0,
                    reserved: 0,
                },
                Err(status) => SynthesisAnswerRepr {
                    written: 0,
                    status: status.0,
                    reserved: 0,
                },
            });
        }
        match ffi::write_slice_within_call(function, answers, &results) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 43 speech-batch table (group 40).
#[must_use]
pub fn speech_batch_table() -> crate::plugin::api::SpeechBatchApi {
    crate::plugin::api::SpeechBatchApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SpeechBatchApi>(),
        synthesize_rows: Some(synthesize_rows),
    }
}

/// The ABI 35 speech-synthesis table (group 34).
#[must_use]
pub fn speech_synthesis_table() -> crate::plugin::api::SpeechSynthesisApi {
    crate::plugin::api::SpeechSynthesisApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SpeechSynthesisApi>(),
        get_voice: Some(get_voice),
        synthesize: Some(synthesize),
    }
}

// ---- a speech encoder window and its cross region (ABI 31 group 32, ADR-0060) -----------------

/// The mel bins the fixture's encoder takes.
pub const FIXTURE_FEATURE_BINS: u32 = 80;
/// The frames the fixture's encoder takes.
pub const FIXTURE_FEATURE_FRAMES: u32 = 3_000;
/// The cross positions a fixture window leaves in its seat: Whisper's, half the frames.
pub const FIXTURE_CROSS_POSITIONS: u32 = 1_500;
/// The bytes a fixture seat holds for the region: one layer of width 64, keys and values, half
/// precision.
pub const FIXTURE_CROSS_BYTES: u64 = FIXTURE_CROSS_POSITIONS as u64 * 64 * 2 * 2;

/// **The product of a fixture window**: a digest of its shape and every value's bits, so the region
/// a seat holds is a function of the window alone and two different windows leave different regions.
#[must_use]
pub fn fixture_cross_digest(bins: u32, frames: u32, values: &[f32]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |word: u64| {
        for byte in word.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3);
        }
    };
    mix(u64::from(bins));
    mix(u64::from(frames));
    for value in values {
        mix(u64::from(value.to_bits()));
    }
    hash
}

/// The digest of the cross region the seat holds, if it holds one: what a test reads to prove that
/// a window reached the backend and left its product, and that a drop released it.
#[must_use]
pub fn held_cross_digest(workspace: WorkspaceHandle, slot: u32) -> Option<u64> {
    state()
        .cross
        .get(&(workspace.0.raw, workspace.0.generation, slot))
        .copied()
}

/// Every `encode_features` call the fixture accepted since it was last configured, as the `(slot,
/// bins, frames)` of each.
#[must_use]
pub fn encoded_windows() -> Vec<(u32, u32, u32)> {
    state().encode_log.clone()
}

/// **ABI 31 `encode_features`**: the fixture's one-layer encoder keeps the digest of the window it
/// read as the seat's cross region and answers [`FIXTURE_CROSS_POSITIONS`]. A seat holding a region
/// or positions is `BUSY`; a window that is not the fixture's shape is `INVALID`. The fixture's
/// decoder words are byte transforms with no layers, so they do not read the region: attending to it
/// is proved on each backend's own decoder against the reference, not here.
extern "C" fn encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const crate::plugin::repr::FeatureWindowRepr,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EncodeFeatures;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(repr) = ffi::read_in_within_call(function, window) else {
            return Status::INVALID;
        };
        // The fixture's encoder takes mel windows only: its region answers `flags = 0` (ABI 37).
        if repr.admit().is_err() || repr.flags != 0 {
            return Status::INVALID;
        }
        let Ok(values) = ffi::read_slice(function, repr.frames_data) else {
            return Status::INVALID;
        };
        let positions =
            match fixture_encode_features(&seat, executable, repr.bins, repr.frames, &values) {
                Ok(value) => value,
                Err(status) => return status,
            };
        match ffi::write_out_within_call(function, out, positions) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The body `encode_features` and `enqueue_encode_features` share**: every check of the window
/// against the bound seat, the seat's new cross region and the cross positions it answers.
fn fixture_encode_features(
    seat: &SeatContextRepr,
    executable: ExecutableHandle,
    bins: u32,
    frames: u32,
    values: &[f32],
) -> Result<u64, Status> {
    if bins != FIXTURE_FEATURE_BINS || frames != FIXTURE_FEATURE_FRAMES {
        return Err(Status::INVALID);
    }
    let mut state = state();
    let seats = admitted_workspace(
        &state,
        seat.model,
        seat.workspace,
        seat.security,
        seat.device_incarnation,
    )?;
    let executable_key = (executable.0.raw, executable.0.generation);
    if state.model_bindings.get(&executable_key) != Some(&(seat.model, seat.workspace)) {
        return Err(Status::INVALID);
    }
    admitted_slot(seats, seat.slot)?;
    refuse_pending(&state, seat.workspace, seat.slot)?;
    let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
    let positions = state.seats.get(&key).map_or(0, |record| record.positions);
    if state.cross.contains_key(&key) || positions != 0 {
        return Err(Status::BUSY);
    }
    state
        .cross
        .insert(key, fixture_cross_digest(bins, frames, values));
    state.encode_log.push((seat.slot, bins, frames));
    Ok(u64::from(FIXTURE_CROSS_POSITIONS))
}

/// **ABI 31 `get_cross_region`**: every fixture model needs one region of [`FIXTURE_CROSS_BYTES`].
extern "C" fn get_cross_region(
    seat: *const SeatContextRepr,
    out: *mut crate::plugin::repr::CrossRegionRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::CrossRegionRepr;
        let function = GroupFunction::GetCrossRegion;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        let answer = CrossRegionRepr {
            struct_size: std::mem::size_of::<CrossRegionRepr>(),
            needs_cross: 1,
            bins: FIXTURE_FEATURE_BINS,
            frames: FIXTURE_FEATURE_FRAMES,
            cross_positions: FIXTURE_CROSS_POSITIONS,
            bytes: FIXTURE_CROSS_BYTES,
            flags: 0,
            row_width: 0,
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 31 `drop_cross`**: releases the seat's region; a seat holding none is untouched.
extern "C" fn drop_cross(seat: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::DropCross;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        state
            .cross
            .remove(&(seat.workspace.0.raw, seat.workspace.0.generation, seat.slot));
        Status::OK
    })
}

// ---- one weights span for several loads of a graph file (ABI 39 group 37) ----------------------

/// The sealed graph model whose weights span a load took a reference on (ABI 39,
/// `share_graph_weights`): what a test reads to prove that the word reached the backend.
#[must_use]
pub fn shared_weights_source(load: ModelLoadHandle) -> Option<ModelHandle> {
    state()
        .model_loads
        .get(&(load.0.raw, load.0.generation))
        .and_then(|session| session.shared_from)
}

/// **ABI 39 `share_graph_weights`**: the load takes the arena and the writes of a sealed graph
/// model. Refused `INVALID`, with no effect and the load still fillable by chunks, in this order: a
/// load that is not a graph's or already shares, a load that has written (`weights-after-write`), a
/// model that is unknown, released or not a sealed graph's (`weights-not-graph`), one on another
/// device or envelope (`weights-other-device`), an empty span (`weights-empty`) and a span root
/// hash that is not the load's own (`weights-differ`). A foreign context or handle is `DENIED`.
extern "C" fn share_graph_weights(
    load: ModelLoadHandle,
    from: ModelHandle,
    context: *const ModelLoadContextRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::ShareGraphWeights;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let mut state = state();
        let live_generation = state.generation;
        let load_key = (load.0.raw, load.0.generation);
        let Some(session) = state.model_loads.get(&load_key) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading
            || session.onnx.is_none()
            || session.shared_from.is_some()
            || !session.written.is_empty()
        {
            return Status::INVALID;
        }
        let device = session.device;
        let own_root = session.onnx.as_ref().and_then(|onnx| onnx.span_root);
        let Some(record) = state.models.get(&(from.0.raw, from.0.generation)) else {
            return Status::INVALID;
        };
        if record.released {
            return Status::INVALID;
        }
        let Some(source) = state
            .model_loads
            .get(&(record.load.0.raw, record.load.0.generation))
        else {
            return Status::INVALID;
        };
        if source.state != ModelLoadState::Sealed || source.onnx.is_none() {
            return Status::INVALID;
        }
        if source.device != device || source.context != context.security {
            return Status::INVALID;
        }
        let Some(arena) = source.arena.as_ref().filter(|arena| !arena.is_empty()) else {
            return Status::INVALID;
        };
        let source_root = source.onnx.as_ref().and_then(|onnx| onnx.span_root);
        if own_root.is_none() || own_root != source_root {
            return Status::INVALID;
        }
        let (arena, written) = (arena.clone(), source.written.clone());
        let Some(session) = state.model_loads.get_mut(&load_key) else {
            return Status::INVALID;
        };
        session.arena = Some(arena);
        session.written = written;
        session.shared_from = Some(from);
        Status::OK
    })
}

/// The ABI 39 shared-graph-weights table (group 37).
#[must_use]
pub fn shared_graph_weights_table() -> crate::plugin::api::SharedGraphWeightsApi {
    crate::plugin::api::SharedGraphWeightsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SharedGraphWeightsApi>(),
        share_graph_weights: Some(share_graph_weights),
    }
}

// ---- a vision tower lent to a text model (ABI 38 group 36, ADR-0065) ---------------------------

/// Whether the sealed model was loaded under [`FIXTURE_TOWER_PROFILE`].
fn fixture_model_is_a_tower(state: &FixtureState, model: ModelHandle) -> bool {
    state
        .models
        .get(&(model.0.raw, model.0.generation))
        .and_then(|record| {
            state
                .model_loads
                .get(&(record.load.0.raw, record.load.0.generation))
        })
        .is_some_and(|load| load.snapshot.profile.name() == Ok(FIXTURE_TOWER_PROFILE))
}

/// The tower the text workspace reads image rows from, if one is attached (ABI 38): what a test
/// reads to prove that an `attach_tower` reached the backend and that a detach took it away.
#[must_use]
pub fn attached_tower(text_workspace: WorkspaceHandle) -> Option<(ModelHandle, WorkspaceHandle)> {
    state()
        .towers
        .get(&(text_workspace.0.raw, text_workspace.0.generation))
        .copied()
}

/// **ABI 38 `attach_tower`**: text seat `s` reads the region tower seat `s` holds. Refused
/// `INVALID`, with no effect, in this order: a context that is not the fixture's or names a slot
/// other than zero, the same model or workspace twice, a second model that is not a tower
/// (`tower-not-a-tower`), a first that is one (`text-without-images`: a tower has no image token),
/// a tower with fewer seats than the text model (`tower-seats`), and any text seat holding positions
/// or tower seat holding a region (`attach-busy`). A null tower model detaches; the fixture's
/// decoder consumes no rows, so no text seat ever holds positions that consumed rows and a detach is
/// always answered.
///
/// What the fixture does not model: `tower-mismatch` (its tower's region is a digest, not rows of a
/// width and a type, so it never mismatches) and `tower-other-backend` (every handle it answers is
/// its own; a foreign handle is refused as unknown, before any of the rules above).
extern "C" fn attach_tower(text: *const SeatContextRepr, tower: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::AttachTower;
        if let Some(status) = refuses(function) {
            return status;
        }
        let text = match seat_context(text, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let tower = match seat_context(tower, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if text.slot != 0 || tower.slot != 0 {
            return Status::INVALID;
        }
        let mut state = state();
        let text_seats = match admitted_workspace(
            &state,
            text.model,
            text.workspace,
            text.security,
            text.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let text_key = (text.workspace.0.raw, text.workspace.0.generation);
        if tower.model.is_null() {
            state.towers.remove(&text_key);
            return Status::OK;
        }
        let tower_seats = match admitted_workspace(
            &state,
            tower.model,
            tower.workspace,
            tower.security,
            tower.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if tower.workspace == text.workspace || tower.model == text.model {
            return Status::INVALID;
        }
        // `tower-not-a-tower`, then `text-without-images`.
        if !fixture_model_is_a_tower(&state, tower.model)
            || fixture_model_is_a_tower(&state, text.model)
        {
            return Status::INVALID;
        }
        // `tower-seats`.
        if tower_seats < text_seats {
            return Status::INVALID;
        }
        // `attach-busy`: only on empty seats, as a drafter is attached.
        let tower_key = (tower.workspace.0.raw, tower.workspace.0.generation);
        let text_busy = state.seats.iter().any(|((raw, generation, _), record)| {
            (*raw, *generation) == text_key && record.positions != 0
        });
        let tower_busy = state
            .cross
            .keys()
            .any(|(raw, generation, _)| (*raw, *generation) == tower_key);
        if text_busy || tower_busy {
            return Status::INVALID;
        }
        state
            .towers
            .insert(text_key, (tower.model, tower.workspace));
        Status::OK
    })
}

/// The ABI 38 tower-attachment table (group 36).
#[must_use]
pub fn tower_attachment_table() -> crate::plugin::api::TowerAttachmentApi {
    crate::plugin::api::TowerAttachmentApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TowerAttachmentApi>(),
        attach_tower: Some(attach_tower),
    }
}

// ---- asynchronous steps (ABI 36 group 35, ADR-0064) --------------------------------------------

/// The most tickets the fixture keeps live on one executable: what its capability row declares.
pub const FIXTURE_MAX_IN_FLIGHT: u32 = 4;

/// What an accepted fixture ticket holds until it is collected.
#[derive(Clone, Debug)]
enum FixtureTicketAnswer {
    /// A `step_rows`: one presence mark per step and the row of each present step, built when the
    /// ticket was accepted. `row_words` is the width the destinations must have.
    Steps {
        marks: Vec<u8>,
        answers: Vec<Vec<f32>>,
        row_words: usize,
    },
    /// An `encode_features`: the cross positions it left.
    Encode { positions: u64 },
    /// An `enqueue_step_greedy`: one pick a step (ABI 44).
    Picks(Vec<crate::plugin::repr::GreedyPickRepr>),
    /// An `enqueue_step_picks`: one greedy record a step of kind `1` and one sampled record a step of kind `2`, each in
    /// step order (ABI 70).
    MixedPicks(
        Vec<crate::plugin::repr::GreedyPickRepr>,
        Vec<crate::plugin::repr::SampledPickRepr>,
    ),
    /// A word the device failed after accepting it.
    Failed(Status),
}

/// One live fixture ticket: the slots it holds and its answer.
#[derive(Clone, Debug)]
struct FixtureTicket {
    workspace: (u64, u64),
    slots: Vec<u32>,
    answer: FixtureTicketAnswer,
    /// Whether the ticket is a chained greedy one (ABI 44): the only kind a seat may hold two of.
    chained: bool,
    /// Whether the chained ticket is `enqueue_step_picks`'s (ABI 70), collected by its own word.
    picks: bool,
}

/// **What the fixture refuses before it runs a word for a ticket** (ADR-0064): a ticket that is
/// live (`INVALID`), more live tickets on the executable than [`FIXTURE_MAX_IN_FLIGHT`] (`BUSY`),
/// and a slot another live ticket holds (`BUSY`).
fn fixture_admit_ticket(
    executable: ExecutableHandle,
    workspace: WorkspaceHandle,
    slots: &[u32],
    ticket: u64,
) -> Result<(), Status> {
    let state = state();
    let key = (executable.0.raw, executable.0.generation, ticket);
    if state.async_tickets.contains_key(&key) {
        return Err(Status::INVALID);
    }
    let live_here = state
        .async_tickets
        .range((key.0, key.1, 0)..=(key.0, key.1, u64::MAX))
        .count();
    if live_here >= FIXTURE_MAX_IN_FLIGHT as usize {
        return Err(Status::BUSY);
    }
    let workspace = (workspace.0.raw, workspace.0.generation);
    let held = state.async_tickets.values().any(|live| {
        live.workspace == workspace && slots.iter().any(|slot| live.slots.contains(slot))
    });
    if held {
        return Err(Status::BUSY);
    }
    Ok(())
}

/// **ABI 36 `enqueue_step_rows`**: the fixture implements the group over its synchronous words — the
/// enqueue runs the word and keeps its answer, and `collect_step` hands that answer back.
extern "C" fn enqueue_step_rows(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<BatchedStepRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EnqueueStepRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let slots: Vec<u32> = steps.iter().map(|step| step.slot).collect();
        if let Err(status) = fixture_admit_ticket(executable, seat.workspace, &slots, ticket) {
            return status;
        }
        let failing = {
            let mut state = state();
            if steps.len() > 1 {
                state.batched_tickets += 1;
            }
            state
                .behaviour
                .async_tickets_fail_with
                .or(if steps.len() > 1 {
                    state.batched_tickets_fail_with
                } else {
                    None
                })
        };
        let answer = match failing {
            Some(status) => FixtureTicketAnswer::Failed(status),
            None => match fixture_step_rows(&seat, executable, &steps, steps.len(), |_| true) {
                Ok((marks, answers)) => {
                    let row_words = answers
                        .iter()
                        .find(|words| !words.is_empty())
                        .map_or(0, Vec::len);
                    FixtureTicketAnswer::Steps {
                        marks,
                        answers,
                        row_words,
                    }
                }
                Err(status) => return status,
            },
        };
        state().async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            FixtureTicket {
                workspace: (seat.workspace.0.raw, seat.workspace.0.generation),
                slots,
                answer,
                chained: false,
                picks: false,
            },
        );
        Status::OK
    })
}

/// **ABI 36 `enqueue_encode_features`**: runs `encode_features` and keeps the positions it answered.
extern "C" fn enqueue_encode_features(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    window: *const crate::plugin::repr::FeatureWindowRepr,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EnqueueEncodeFeatures;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Ok(repr) = ffi::read_in_within_call(function, window) else {
            return Status::INVALID;
        };
        // The fixture's encoder takes mel windows only: its region answers `flags = 0` (ABI 37).
        if repr.admit().is_err() || repr.flags != 0 {
            return Status::INVALID;
        }
        let Ok(values) = ffi::read_slice(function, repr.frames_data) else {
            return Status::INVALID;
        };
        if let Err(status) = fixture_admit_ticket(executable, seat.workspace, &[seat.slot], ticket)
        {
            return status;
        }
        let failing = state().behaviour.async_tickets_fail_with;
        let answer = match failing {
            Some(status) => FixtureTicketAnswer::Failed(status),
            None => {
                match fixture_encode_features(&seat, executable, repr.bins, repr.frames, &values) {
                    Ok(positions) => FixtureTicketAnswer::Encode { positions },
                    Err(status) => return status,
                }
            }
        };
        state().async_tickets.insert(
            (executable.0.raw, executable.0.generation, ticket),
            FixtureTicket {
                workspace: (seat.workspace.0.raw, seat.workspace.0.generation),
                slots: vec![seat.slot],
                answer,
                chained: false,
                picks: false,
            },
        );
        Status::OK
    })
}

/// **ABI 36 `poll_step`**: the fixture's words finish inside their enqueue, so a live ticket is
/// `DONE`, or `FAILED` with the status it was failed with. An unknown ticket is `INVALID`.
extern "C" fn poll_step(
    executable: ExecutableHandle,
    ticket: u64,
    out: *mut crate::plugin::repr::StepStateRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::StepStateRepr;
        let function = GroupFunction::PollStep;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let answer = {
            let state = state();
            let Some(live) =
                state
                    .async_tickets
                    .get(&(executable.0.raw, executable.0.generation, ticket))
            else {
                return Status::INVALID;
            };
            match &live.answer {
                FixtureTicketAnswer::Failed(status) => StepStateRepr::failed(status.0),
                _ => StepStateRepr::done(),
            }
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 36 `collect_step`**: writes the stored answer exactly as `step_rows` writes it (or answers
/// the cross positions of an encode) and retires the ticket. Destinations that are not the
/// ticket's are `INVALID` and leave it live; a failed ticket answers its status and is retired.
extern "C" fn collect_step(
    executable: ExecutableHandle,
    ticket: u64,
    rows: SliceRepr<MutSliceRepr<f32>>,
    presence: MutSliceRepr<u8>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CollectStep;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let Ok(destinations) = ffi::read_slice(function, rows) else {
            return Status::INVALID;
        };
        let key = (executable.0.raw, executable.0.generation, ticket);
        let Some(live) = state().async_tickets.get(&key).cloned() else {
            return Status::INVALID;
        };
        let written = match &live.answer {
            FixtureTicketAnswer::Failed(status) => {
                state().async_tickets.remove(&key);
                return *status;
            }
            // A chained ticket is collected by its own word (ABI 44, ABI 70).
            FixtureTicketAnswer::Picks(_) | FixtureTicketAnswer::MixedPicks(..) => {
                return Status::INVALID;
            }
            FixtureTicketAnswer::Encode { positions } => {
                if !destinations.is_empty() || presence.len != 0 {
                    return Status::INVALID;
                }
                *positions
            }
            FixtureTicketAnswer::Steps {
                marks,
                answers,
                row_words,
            } => {
                if destinations.len() != marks.len()
                    || presence.len != marks.len()
                    || presence.ptr.is_null()
                    || destinations.iter().any(|row| row.len != *row_words)
                {
                    return Status::INVALID;
                }
                for (destination, words) in destinations.iter().zip(answers) {
                    if words.is_empty() {
                        continue;
                    }
                    if ffi::write_slice_within_call(function, *destination, words).is_err() {
                        return Status::INVALID;
                    }
                }
                if ffi::write_slice_within_call(function, presence, marks).is_err() {
                    return Status::INVALID;
                }
                marks.iter().filter(|mark| **mark == 1).count() as u64
            }
        };
        state().async_tickets.remove(&key);
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 44 `enqueue_step_greedy`**: the fixture implements the group over its synchronous step: every
/// step runs at enqueue (a chained step's effects are at enqueue, in queue order) and its pick is kept
/// for the collect. A `PREVIOUS_PICK` step reads the pick the **seat's** previous step answered, by
/// workspace and slot, never by the step's place in the call, so rows may drop out and the order may
/// change between calls.
extern "C" fn enqueue_step_greedy(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<crate::plugin::repr::ChainedStepRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EnqueueStepGreedy;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        fixture_enqueue_chained(executable, seat, &steps, None, ticket, function)
    })
}

/// **ABI 70 `enqueue_step_picks`**: `enqueue_step_greedy` with a kind and a parameter record a step, over the same body:
/// a step of kind `1` answers [`crate::plugin::repr::GreedyPickRepr::of_row`] of its row and one of kind `2`
/// [`crate::plugin::repr::SampledPickRepr::of_row`] of it under its parameters, `step_sampled`'s two definitions; a
/// `PREVIOUS_PICK` step reads its seat's previous pick of either kind.
extern "C" fn enqueue_step_picks(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: SliceRepr<crate::plugin::repr::ChainedStepRepr>,
    kinds: SliceRepr<u8>,
    params: SliceRepr<crate::plugin::repr::SamplingParamsRepr>,
    ticket: u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::EnqueueStepPicks;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(steps) = ffi::read_slice(function, steps) else {
            return Status::INVALID;
        };
        let kinds = match sampled_kinds(function, kinds, steps.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let params = match sampled_params(function, params, steps.len()) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let declared = !state().behaviour.soft_cap_absent;
        if crate::plugin::hosting::admit_enqueue_step_picks_request(
            &steps, &kinds, &params, declared, function,
        )
        .is_err()
        {
            return Status::INVALID;
        }
        if kinds.contains(&crate::plugin::repr::SAMPLED_KIND_SAMPLED) {
            let mut state = state();
            if state.behaviour.chained_picks_absent {
                state.behaviour.chained_picks_absent_answers += 1;
                state.last_refusal = Some((
                    crate::plugin::repr::RefusalReasonRepr::OTHER,
                    crate::plugin::repr::CHAINED_PICKS_ABSENT.to_owned(),
                ));
                return Status::BUSY;
            }
        }
        fixture_enqueue_chained(
            executable,
            seat,
            &steps,
            Some((&kinds, &params)),
            ticket,
            function,
        )
    })
}

/// **The body both chained enqueues share** (ABI 44, ABI 70): `draws` names each step's kind and parameters for
/// `enqueue_step_picks`, `None` every step greedy for `enqueue_step_greedy`.
#[allow(clippy::too_many_lines)]
fn fixture_enqueue_chained(
    executable: ExecutableHandle,
    seat: *const SeatContextRepr,
    steps: &[crate::plugin::repr::ChainedStepRepr],
    draws: Option<(&[u8], &[crate::plugin::repr::SamplingParamsRepr])>,
    ticket: u64,
    function: GroupFunction,
) -> Status {
    use crate::plugin::repr::{
        CHAINED_TOKEN_PREVIOUS_PICK, ChainedStepRepr, GreedyPickRepr, SAMPLED_KIND_SAMPLED,
        SampledPickRepr,
    };
    let seat = match seat_context(seat, function) {
        Ok(value) => value,
        Err(status) => return status,
    };
    if steps.is_empty()
        || steps.iter().enumerate().any(|(index, step)| {
            step.admit(function).is_err()
                || steps
                    .get(..index)
                    .is_some_and(|earlier| earlier.iter().any(|seen| seen.slot == step.slot))
        })
    {
        return Status::INVALID;
    }
    let workspace = (seat.workspace.0.raw, seat.workspace.0.generation);
    let slots: Vec<u32> = steps.iter().map(|step| step.slot).collect();
    let failing = {
        let state = state();
        if state.behaviour.chained_enqueue_is_busy {
            return Status::BUSY;
        }
        let key = (executable.0.raw, executable.0.generation, ticket);
        if state.async_tickets.contains_key(&key) {
            return Status::INVALID;
        }
        let live_here = state
            .async_tickets
            .range((key.0, key.1, 0)..=(key.0, key.1, u64::MAX))
            .count();
        if live_here >= FIXTURE_MAX_IN_FLIGHT as usize {
            return Status::BUSY;
        }
        // The amended per-seat rule: two live tickets, both chained (of either word), the second a previous pick.
        for step in steps {
            let (mut chained, mut other) = (0_usize, 0_usize);
            for live in state.async_tickets.values() {
                if live.workspace == workspace && live.slots.contains(&step.slot) {
                    if live.chained {
                        chained += 1;
                    } else {
                        other += 1;
                    }
                }
            }
            if other != 0 || chained >= 2 {
                return Status::BUSY;
            }
            if step.token_source == CHAINED_TOKEN_PREVIOUS_PICK {
                if chained == 0 || !state.chained_picks.contains_key(&(workspace, step.slot)) {
                    return Status::INVALID;
                }
            } else if chained != 0 {
                return Status::BUSY;
            }
        }
        state.behaviour.async_tickets_fail_with
    };
    let answer = match failing {
        Some(status) => FixtureTicketAnswer::Failed(status),
        None => {
            let mut greedy: Vec<GreedyPickRepr> = Vec::with_capacity(steps.len());
            let mut sampled: Vec<SampledPickRepr> = Vec::new();
            // The call is one batch in the log, as a `step_rows` call of these steps is.
            let logged = state().batched_log.len();
            for (index, step) in steps.iter().enumerate() {
                let ChainedStepRepr {
                    slot,
                    token,
                    position,
                    token_source,
                    ..
                } = *step;
                // the step's draw: `None` its greedy pick, `Some` its sampled pick under these parameters
                let draw = draws.and_then(|(kinds, params)| {
                    (kinds.get(index) == Some(&SAMPLED_KIND_SAMPLED))
                        .then(|| params.get(index).copied())
                        .flatten()
                });
                let token = if token_source == CHAINED_TOKEN_PREVIOUS_PICK {
                    let previous = state().chained_picks.get(&(workspace, slot)).copied();
                    previous.unwrap_or(GreedyPickRepr::NONE_TOKEN)
                } else {
                    token
                };
                // the record of a row of nothing but `NaN`, of the step's kind
                let no_token = |draw: Option<crate::plugin::repr::SamplingParamsRepr>| match draw {
                    Some(entry) => (None, Some(SampledPickRepr::of_row(&[f32::NAN], &entry))),
                    None => (Some(GreedyPickRepr::of_row(&[f32::NAN])), None),
                };
                let (greedy_pick, sampled_pick) = if token == GreedyPickRepr::NONE_TOKEN {
                    // A step whose source pick is no token answers no token and nothing else
                    // (the no-token rows amendment of 2026-11-06): its seat's state is
                    // undefined, the host ends the request and releases the seat. The fixture
                    // runs nothing for it; the other rows of the call answer their own picks.
                    no_token(draw)
                } else {
                    let one = BatchedStepRepr {
                        struct_size: std::mem::size_of::<BatchedStepRepr>(),
                        slot,
                        token,
                        position,
                    };
                    // a sampled step's parameters are admitted against the vocabulary, as `step_sampled` admits them
                    let fits = |row_words: usize| {
                        draw.is_none_or(|entry| {
                            sampled_params_hold(&[SAMPLED_KIND_SAMPLED], &[entry], row_words)
                        })
                    };
                    match fixture_step_rows(&seat, executable, &[one], 1, fits) {
                        Ok((marks, rows)) if marks == [1] => match rows.first() {
                            Some(_) if state().behaviour.chained_picks_are_not_tokens => {
                                no_token(draw)
                            }
                            Some(row) => match draw {
                                Some(entry) => (None, Some(SampledPickRepr::of_row(row, &entry))),
                                None => (Some(GreedyPickRepr::of_row(row)), None),
                            },
                            None => return Status::INVALID,
                        },
                        Ok(_) => return Status::INVALID,
                        Err(status) => return status,
                    }
                };
                let picked = greedy_pick
                    .map(|pick| pick.token)
                    .or(sampled_pick.map(|pick| pick.token))
                    .unwrap_or(GreedyPickRepr::NONE_TOKEN);
                state().chained_picks.insert((workspace, slot), picked);
                greedy.extend(greedy_pick);
                sampled.extend(sampled_pick);
            }
            {
                let mut state = state();
                let from = logged.min(state.batched_log.len());
                let call: Vec<(u32, u32, u64)> =
                    state.batched_log.drain(from..).flatten().collect();
                if !call.is_empty() {
                    state.batched_log.push(call);
                }
            }
            if draws.is_some() {
                FixtureTicketAnswer::MixedPicks(greedy, sampled)
            } else {
                FixtureTicketAnswer::Picks(greedy)
            }
        }
    };
    state().async_tickets.insert(
        (executable.0.raw, executable.0.generation, ticket),
        FixtureTicket {
            workspace,
            slots,
            answer,
            chained: true,
            picks: draws.is_some(),
        },
    );
    Status::OK
}

/// **ABI 44 `collect_step_greedy`**: writes one pick a step and retires the ticket; a ticket of another
/// word, or a destination that is not one record a step, is `INVALID` and leaves the ticket live; a
/// failed ticket answers its status and is retired.
extern "C" fn collect_step_greedy(
    executable: ExecutableHandle,
    ticket: u64,
    answers: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CollectStepGreedy;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let key = (executable.0.raw, executable.0.generation, ticket);
        let Some(live) = state().async_tickets.get(&key).cloned() else {
            return Status::INVALID;
        };
        if !live.chained || live.picks {
            return Status::INVALID;
        }
        let written = match &live.answer {
            FixtureTicketAnswer::Failed(status) => {
                state().async_tickets.remove(&key);
                return *status;
            }
            FixtureTicketAnswer::Picks(picks) => {
                if answers.len != picks.len() || answers.ptr.is_null() {
                    return Status::INVALID;
                }
                if ffi::write_slice_within_call(function, answers, picks).is_err() {
                    return Status::INVALID;
                }
                picks.len() as u64
            }
            _ => return Status::INVALID,
        };
        state().async_tickets.remove(&key);
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 70 `collect_step_picks`**: writes a ticket of `enqueue_step_picks` into the greedy and the sampled records,
/// each in step order, and retires it; a ticket of another word, or destinations that are not its counts, is `INVALID`
/// and leaves the ticket live; a failed ticket answers its status and is retired.
extern "C" fn collect_step_picks(
    executable: ExecutableHandle,
    ticket: u64,
    greedy: MutSliceRepr<crate::plugin::repr::GreedyPickRepr>,
    sampled: MutSliceRepr<crate::plugin::repr::SampledPickRepr>,
    out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::CollectStepPicks;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let key = (executable.0.raw, executable.0.generation, ticket);
        let Some(live) = state().async_tickets.get(&key).cloned() else {
            return Status::INVALID;
        };
        if !live.picks {
            return Status::INVALID;
        }
        let written = match &live.answer {
            FixtureTicketAnswer::Failed(status) => {
                state().async_tickets.remove(&key);
                return *status;
            }
            FixtureTicketAnswer::MixedPicks(greedy_picks, sampled_picks) => {
                if greedy.len != greedy_picks.len() || sampled.len != sampled_picks.len() {
                    return Status::INVALID;
                }
                if (!greedy_picks.is_empty()
                    && ffi::write_slice_within_call(function, greedy, greedy_picks).is_err())
                    || (!sampled_picks.is_empty()
                        && ffi::write_slice_within_call(function, sampled, sampled_picks).is_err())
                {
                    return Status::INVALID;
                }
                (greedy_picks.len() + sampled_picks.len()) as u64
            }
            _ => return Status::INVALID,
        };
        state().async_tickets.remove(&key);
        match ffi::write_out_within_call(function, out, written) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 44 chained greedy table (group 41), with ABI 70's chained picks.
#[must_use]
pub fn chained_greedy_table() -> crate::plugin::api::ChainedGreedyApi {
    crate::plugin::api::ChainedGreedyApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ChainedGreedyApi>(),
        enqueue_step_greedy: Some(enqueue_step_greedy),
        collect_step_greedy: Some(collect_step_greedy),
        enqueue_step_picks: Some(enqueue_step_picks),
        collect_step_picks: Some(collect_step_picks),
    }
}

/// Makes the fixture's model one that draws no chained sampled pick (ABI 70): `enqueue_step_picks` with a sampled step
/// answers `BUSY` with [`crate::plugin::repr::CHAINED_PICKS_ABSENT`]; the count of such answers starts at zero.
pub fn chained_picks_absent(on: bool) {
    let mut state = state();
    state.behaviour.chained_picks_absent = on;
    state.behaviour.chained_picks_absent_answers = 0;
}

/// Makes the fixture one whose picks apply no soft-cap (ABI 71): `sampled-soft-cap` is declared absent and a sampled
/// word whose records carry a cap is refused `INVALID` before any effect.
pub fn soft_cap_absent(on: bool) {
    state().behaviour.soft_cap_absent = on;
}

/// How many sampled rounds [`chained_picks_absent`] refused since it was set.
#[must_use]
pub fn chained_picks_absent_answers() -> u32 {
    state().behaviour.chained_picks_absent_answers
}

/// Makes every chained greedy step the fixture runs from now on answer a pick that is not a token.
pub fn chained_picks_are_not_tokens(on: bool) {
    state().behaviour.chained_picks_are_not_tokens = on;
}

/// Makes every row of `seat` from `position` on be nothing but `NaN`, or none again (`None`): with
/// the chained rule, one row of a call answers no token while the call's other rows answer their own.
pub fn nan_rows_of_seat(rows: Option<(u32, u64)>) {
    state().behaviour.nan_rows_of_seat = rows;
}

/// Makes every `enqueue_step_greedy` the fixture receives from now on refuse `BUSY` with no effect.
pub fn chained_enqueue_is_busy(on: bool) {
    state().behaviour.chained_enqueue_is_busy = on;
}

/// Makes every `spill_prefix` of a handle the fixture holds answer one block more than it was asked (see
/// [`Behaviour::prefix_spill_answers_past`]), changing nothing else.
pub fn prefix_spill_answers_past(on: bool) {
    state().behaviour.prefix_spill_answers_past = on;
}

/// The ABI 36 asynchronous-step table (group 35).
#[must_use]
pub fn async_step_table() -> crate::plugin::api::AsyncStepApi {
    crate::plugin::api::AsyncStepApi {
        struct_size: std::mem::size_of::<crate::plugin::api::AsyncStepApi>(),
        enqueue_step_rows: Some(enqueue_step_rows),
        enqueue_encode_features: Some(enqueue_encode_features),
        poll_step: Some(poll_step),
        collect_step: Some(collect_step),
    }
}

/// Makes every ticket the fixture accepts from now on fail with `status` (or none, with `None`),
/// changing nothing else: the word is not run, so no seat moves.
pub fn fail_async_tickets_with(status: Option<Status>) {
    state().behaviour.async_tickets_fail_with = status;
}

/// Makes every step ticket of more than one step the fixture accepts from now on fail with `status`
/// (or none), single-step tickets running as before: a failed batched round. Reset by
/// [`configure`].
pub fn fail_batched_async_tickets_with(status: Option<Status>) {
    state().batched_tickets_fail_with = status;
}

/// How many step tickets of more than one step this configuration accepted: what a test reads to
/// prove a batched round went through a ticket.
#[must_use]
pub fn batched_async_tickets() -> usize {
    state().batched_tickets
}

/// How many tickets the fixture holds live: what a test reads to prove a collect retired one.
#[must_use]
pub fn live_async_tickets() -> usize {
    state().async_tickets.len()
}

/// The ABI 31 speech-window table (group 32).
#[must_use]
pub fn speech_window_table() -> crate::plugin::api::SpeechWindowApi {
    crate::plugin::api::SpeechWindowApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SpeechWindowApi>(),
        encode_features: Some(encode_features),
        get_cross_region: Some(get_cross_region),
        drop_cross: Some(drop_cross),
    }
}

// ---- recurrent-state snapshots (ABI 27 group 29, ADR-0053) --------------------------------------

/// The bytes one fixture snapshot page holds: a round figure, so a budget's page count is exact.
pub const FIXTURE_SNAPSHOT_PAGE_BYTES: u64 = 1 << 20;

/// The fixture's snapshot grid: a seat is snapshotted only at a multiple of its prompt pass.
pub const FIXTURE_SNAPSHOT_GRID_POSITIONS: u64 = 256;

/// **ABI 27 `set_snapshot_budget`**: the workspace's snapshot store budget. The fixture's seats
/// fold no recurrence, so it never holds a snapshot and never refuses `BUSY` for one.
extern "C" fn set_snapshot_budget(seat: *const SeatContextRepr, bytes: u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SetSnapshotBudget;
        if let Some(status) = refuses(function) {
            return status;
        }
        let (seat, mut state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        state
            .snapshot_budgets
            .insert((seat.workspace.0.raw, seat.workspace.0.generation), bytes);
        Status::OK
    })
}

/// **ABI 27 `get_snapshot_store`**: the store a workspace's budget buys, in whole fixture pages,
/// none of them held.
extern "C" fn get_snapshot_store(
    seat: *const SeatContextRepr,
    out: *mut crate::plugin::repr::SnapshotStoreRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::SnapshotStoreRepr;
        let function = GroupFunction::GetSnapshotStore;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let budget = state
            .snapshot_budgets
            .get(&(seat.workspace.0.raw, seat.workspace.0.generation))
            .copied()
            .unwrap_or(0);
        let pages = budget / FIXTURE_SNAPSHOT_PAGE_BYTES;
        let held = if state.behaviour.snapshot_store_overheld {
            pages + 1
        } else {
            0
        };
        let in_pass = state.behaviour.snapshot_in_pass;
        let cut_exact = state.behaviour.snapshot_cut_exact;
        drop(state);
        let answer = SnapshotStoreRepr {
            struct_size: std::mem::size_of::<SnapshotStoreRepr>(),
            page_bytes: FIXTURE_SNAPSHOT_PAGE_BYTES,
            pages,
            held,
            grid_positions: FIXTURE_SNAPSHOT_GRID_POSITIONS,
            residence: SnapshotStoreRepr::RESIDENCE_HOST,
            flags: if in_pass {
                SnapshotStoreRepr::FLAG_IN_PASS_SNAPSHOTS
            } else {
                0
            } | if cut_exact {
                SnapshotStoreRepr::FLAG_STANDING_CUT_EXACT
            } else {
                0
            },
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// How many seats `acquire_seat` has taken and `retire_seat` has not given back, over every
/// workspace the fixture holds (a witness for tests that run one workspace at a time).
#[must_use]
pub fn acquired_seat_count() -> usize {
    state().acquired_seats.len()
}

/// The bytes one fixture seat is said to cost at acquire (ABI 41): the fixture's block-table row.
pub const FIXTURE_SEAT_ACQUIRE_BYTES: u64 = 4096;

/// **ABI 41 `acquire_seat`**: the lowest id of the workspace's range nobody holds, or `OK` with the
/// code of the pool that is exhausted and nothing taken.
extern "C" fn acquire_seat(
    workspace: *const SeatContextRepr,
    out: *mut crate::plugin::repr::SeatAcquireRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::SeatAcquireRepr;
        let function = GroupFunction::AcquireSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let context = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if context.slot != 0 {
            return Status::INVALID;
        }
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (context.workspace.0.raw, context.workspace.0.generation);
        let free = (0..seats).find(|id| !state.acquired_seats.contains(&(key.0, key.1, *id)));
        let forced = state.behaviour.seat_pool_exhausted;
        let answer = match (forced, free) {
            (0, Some(id)) => {
                state.acquired_seats.insert((key.0, key.1, id));
                SeatAcquireRepr {
                    struct_size: std::mem::size_of::<SeatAcquireRepr>(),
                    seat: id,
                    exhausted: if state.behaviour.seat_acquire_contradicts {
                        SeatAcquireRepr::EXHAUSTED_BLOCKS
                    } else {
                        SeatAcquireRepr::EXHAUSTED_NONE
                    },
                }
            }
            (0, None) => SeatAcquireRepr {
                struct_size: std::mem::size_of::<SeatAcquireRepr>(),
                seat: SeatAcquireRepr::NO_SEAT,
                exhausted: SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            },
            (code, _) => SeatAcquireRepr {
                struct_size: std::mem::size_of::<SeatAcquireRepr>(),
                seat: SeatAcquireRepr::NO_SEAT,
                exhausted: code,
            },
        };
        drop(state);
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 41 `retire_seat`**: gives an acquired seat back. A seat nobody acquired, or already
/// given back, is `INVALID`; one still standing at positions, holding a cross region or an
/// unfinished import, or verify-pending, is `BUSY` and keeps everything.
/// **The ABI 53 seat pin**: the fixture moves no seat's blocks, so a pin of an admitted seat is accepted and changes
/// nothing; any word but 0 or 1 is refused `INVALID`.
/// **ABI 56 `spill_seat`**: the fixture's seats hold no host store, so an admitted seat answers zero blocks moved.
extern "C" fn spill_seat(seat: *const SeatContextRepr, blocks: u64, moved: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SpillSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if blocks == 0 {
            return Status::INVALID;
        }
        let state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        match ffi::write_out_within_call(function, moved, 0_u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn pin_seat(seat: *const SeatContextRepr, pinned: u32) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PinSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if pinned > 1 {
            return Status::INVALID;
        }
        let state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        match admitted_slot(seats, seat.slot) {
            Ok(_) => Status::OK,
            Err(status) => status,
        }
    })
}

extern "C" fn retire_seat(seat: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::RetireSeat;
        if let Some(status) = refuses(function) {
            return status;
        }
        let seat = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut state = state();
        let seats = match admitted_workspace(
            &state,
            seat.model,
            seat.workspace,
            seat.security,
            seat.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if let Err(status) = admitted_slot(seats, seat.slot) {
            return status;
        }
        let key = (seat.workspace.0.raw, seat.workspace.0.generation, seat.slot);
        if !state.acquired_seats.contains(&key) {
            return Status::INVALID;
        }
        // a retire between the windows of an import chain ends it (ABI 60)
        state.import_chains.remove(&key);
        let holds = state
            .seats
            .get(&key)
            .is_some_and(|record| record.positions > 0 || record.verify.is_some())
            || state.cross.contains_key(&key)
            || state.pending_imports.contains_key(&key)
            || state.pending_seat_imports.contains_key(&key);
        if holds {
            return Status::BUSY;
        }
        state.acquired_seats.remove(&key);
        state.seats.remove(&key);
        state.occupancy.remove(&key);
        Status::OK
    })
}

/// **ABI 41 `get_seat_supply`**: the ids of the workspace's range nobody holds, the range's bound
/// (the policy's `seats`) and what a seat costs.
extern "C" fn get_seat_supply(
    workspace: *const SeatContextRepr,
    out: *mut crate::plugin::repr::SeatSupplyRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::SeatSupplyRepr;
        let function = GroupFunction::GetSeatSupply;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let context = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if context.slot != 0 {
            return Status::INVALID;
        }
        let state = state();
        let seats = match admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let key = (context.workspace.0.raw, context.workspace.0.generation);
        let taken = state
            .acquired_seats
            .range((key.0, key.1, 0)..=(key.0, key.1, u32::MAX))
            .count() as u64;
        let bound = u64::from(seats);
        let free = bound.saturating_sub(taken) + u64::from(state.behaviour.seat_supply_overstated);
        drop(state);
        let answer = SeatSupplyRepr {
            struct_size: std::mem::size_of::<SeatSupplyRepr>(),
            free_seats: free,
            id_bound: bound,
            seat_acquire_bytes: FIXTURE_SEAT_ACQUIRE_BYTES,
            reserved: 0,
        };
        match ffi::write_out_within_call(function, out, answer) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 42 `get_refusal_reason`**: the last refusal the fixture made on any device, or the record
/// of a device that refused nothing.
extern "C" fn get_refusal_reason(
    _device: DeviceHandle,
    out: *mut crate::plugin::repr::RefusalReasonRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::RefusalReasonRepr;
        let function = GroupFunction::GetRefusalReason;
        if !can_write(out) {
            return Status::INVALID;
        }
        let state = state();
        let mut record = match &state.last_refusal {
            Some((code, detail)) => RefusalReasonRepr::new(*code, detail),
            None => RefusalReasonRepr::none(),
        };
        match state.behaviour.refusal_record_malformed {
            1 => record.code = 99,
            2 => record.detail_len = RefusalReasonRepr::DETAIL_BYTES as u32 + 1,
            3 => {
                record.code = RefusalReasonRepr::OTHER;
                record.detail[0] = 0xff;
                record.detail_len = 1;
            }
            4 => {
                record.code = RefusalReasonRepr::OTHER;
                record.detail_len = 0;
                record.detail[7] = b'x';
            }
            _ => {}
        }
        drop(state);
        match ffi::write_out_within_call(function, out, record) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 42 refusal-reason word (group 39).
#[must_use]
pub fn refusal_reason_table() -> crate::plugin::api::RefusalReasonApi {
    crate::plugin::api::RefusalReasonApi {
        struct_size: std::mem::size_of::<crate::plugin::api::RefusalReasonApi>(),
        get_refusal_reason: Some(get_refusal_reason),
    }
}

/// The ABI 41 seat-lifecycle words (group 38).
#[must_use]
pub fn seat_lifecycle_table() -> crate::plugin::api::SeatLifecycleApi {
    crate::plugin::api::SeatLifecycleApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SeatLifecycleApi>(),
        acquire_seat: Some(acquire_seat),
        retire_seat: Some(retire_seat),
        get_seat_supply: Some(get_seat_supply),
        pin_seat: Some(pin_seat),
        spill_seat: Some(spill_seat),
    }
}

/// The ABI 27 recurrent-snapshots words (group 29).
#[must_use]
pub fn recurrent_snapshots_table() -> crate::plugin::api::RecurrentSnapshotsApi {
    crate::plugin::api::RecurrentSnapshotsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::RecurrentSnapshotsApi>(),
        set_snapshot_budget: Some(set_snapshot_budget),
        get_snapshot_store: Some(get_snapshot_store),
    }
}

/// The serving-support group, complete (ADR-0037).
#[must_use]
pub fn serving_support_table() -> crate::plugin::api::ServingSupportApi {
    crate::plugin::api::ServingSupportApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ServingSupportApi>(),
        set_prefix_store_budget: Some(set_prefix_store_budget),
        get_placement_ledger: Some(get_placement_ledger),
        last_step_occupancy: Some(last_step_occupancy),
    }
}

/// The model execution state group, complete (ADR-0034 Stage 2).
#[must_use]
pub fn model_execution_state_table() -> crate::plugin::api::ModelExecutionStateApi {
    crate::plugin::api::ModelExecutionStateApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ModelExecutionStateApi>(),
        bind_model: Some(bind_model),
        reserve_seat: Some(reserve_seat),
        truncate_seat: Some(truncate_seat),
        get_seat_capacity: Some(get_seat_capacity),
        park_prefix: Some(park_prefix),
        unpark_prefix: Some(unpark_prefix),
        drop_parked_prefix: Some(drop_parked_prefix),
        read_parked_prefix: Some(read_parked_prefix),
        admit_parked_prefix: Some(admit_parked_prefix),
        restore_prefix_bytes: Some(restore_prefix_bytes),
        graft_prefix_bytes: Some(graft_prefix_bytes),
        decode_batched: Some(decode_batched),
        release_seat: Some(release_seat),
    }
}

// ---- placement capabilities (ADR-0039, group 18) ---------------------------------------------

/// The fixture device's own memory, the figure its placement ledger opens with.
pub const FIXTURE_DEVICE_BYTES: u64 = 1 << 30;
/// The host memory the fixture device can be given.
pub const FIXTURE_HOST_BYTES: u64 = 1 << 31;
/// Host memory other clients of the fixture device hold, whatever this plugin does.
pub const FIXTURE_HOST_IN_USE: u64 = 1 << 24;
/// What the fixture charges an allocation in and aligns it on: one page each.
pub const FIXTURE_ALLOCATION_GRANULE: u64 = 4096;
/// The headroom the fixture's driver keeps.
pub const FIXTURE_DRIVER_HEADROOM: u64 = 1 << 20;
/// **The working set the fixture's engine opens**, whatever the shape: one page — the `working`
/// figure [`fixture_placement_ledger`] reports once a model is sealed, so a prediction and the
/// ledger it predicts are the same number on this plugin, as ADR-0039 requires of every backend.
pub const FIXTURE_WORKING_SET_BYTES: u64 = 4096;

/// What the fixture's allocations are charged, by its own ledger: every live allocation, each
/// rounded up to the granule.
fn fixture_device_used(state: &FixtureState) -> u64 {
    state.arena.values().fold(0_u64, |used, bytes| {
        used.saturating_add(
            (bytes.len() as u64).div_ceil(FIXTURE_ALLOCATION_GRANULE) * FIXTURE_ALLOCATION_GRANULE,
        )
    })
}

/// The prompt pass the fixture's placement report answers (ABI 19): sixteen of its blocks.
pub const FIXTURE_PREFILL_CHUNK_POSITIONS: u64 = 256;

/// The key and value cache pairs the fixture answers it computes (ABI 19): half precision both
/// halves, bit 0.
pub const FIXTURE_CACHE_PAIRS: u64 = 1;

/// **ABI 19's cache-encoding row**: fp16/fp16, the one pair the fixture's pool is cut in.
extern "C" fn get_cache_encodings(
    _device: DeviceHandle,
    out: *mut crate::plugin::repr::CacheEncodingRowRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetCacheEncodings;
        if let Some(status) = refuses(function) {
            return status;
        }
        let behaviour = state().behaviour;
        let row = crate::plugin::repr::CacheEncodingRowRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::CacheEncodingRowRepr>(),
            pairs: if behaviour.cache_row_without_pairs {
                0
            } else if behaviour.cache_row_high_bit {
                FIXTURE_CACHE_PAIRS | (1 << 9)
            } else {
                FIXTURE_CACHE_PAIRS
            },
            reserved: 0,
        };
        match ffi::write_out_within_call(function, out, row) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn get_placement_capabilities(
    _device: DeviceHandle,
    out: *mut crate::plugin::repr::PlacementCapabilitiesRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetPlacementCapabilities;
        if let Some(status) = refuses(function) {
            return status;
        }
        let state = state();
        let behaviour = state.behaviour;
        let used = if behaviour.placement_ignores_own_allocations {
            0
        } else if behaviour.placement_undercounts {
            fixture_device_used(&state).min(FIXTURE_ALLOCATION_GRANULE)
        } else {
            fixture_device_used(&state).min(FIXTURE_DEVICE_BYTES)
        };
        let device_free = if behaviour.placement_free_exceeds_total {
            FIXTURE_DEVICE_BYTES + 1
        } else {
            FIXTURE_DEVICE_BYTES - used
        };
        let report = crate::plugin::repr::PlacementCapabilitiesRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::PlacementCapabilitiesRepr>(),
            tier_count: crate::plugin::repr::PlacementCapabilitiesRepr::TWO_TIERS,
            reserved: 0,
            device_free,
            device_total: FIXTURE_DEVICE_BYTES,
            // A host tier other clients share is never wholly free: a report that ignores its own
            // allocations must still be caught when the host figure says something is in use.
            host_free: FIXTURE_HOST_BYTES - FIXTURE_HOST_IN_USE,
            host_total: FIXTURE_HOST_BYTES,
            allocation_granule: if behaviour.placement_zero_granule {
                0
            } else {
                FIXTURE_ALLOCATION_GRANULE
            },
            alignment: FIXTURE_ALLOCATION_GRANULE,
            driver_headroom: FIXTURE_DRIVER_HEADROOM,
            block_positions: FIXTURE_BLOCK_POSITIONS,
            prefill_chunk_positions: if behaviour.placement_chunk_not_whole_blocks {
                FIXTURE_PREFILL_CHUNK_POSITIONS + 1
            } else {
                FIXTURE_PREFILL_CHUNK_POSITIONS
            },
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// Bytes one position of one half costs in an encoding, for a row of `elements`, or nothing for a
/// tag the fixture cannot cut in that half.
const fn fixture_row_bytes(encoding: u32, elements: u64, keys: bool) -> Option<u64> {
    use crate::plugin::repr::KvBlockBytesRepr as Kv;
    match (encoding, keys) {
        (Kv::ENCODING_FP16, _) => Some(elements * 2),
        // Half a byte an element and a two-byte scale a block of thirty-two.
        (Kv::ENCODING_INT4, true) => Some(elements / 2 + elements.div_ceil(32) * 2),
        (Kv::ENCODING_FP8_E4M3, false) => Some(elements),
        _ => None,
    }
}

#[test]
fn periodic_fixture_refuses_gdp_before_sizing_the_cache() {
    let _lock = behaviour_lock();
    let mut shape = crate::plugin::repr::ModelShapeRepr::nemochonk_nano();
    let mut output = std::mem::MaybeUninit::uninit();
    for interval in [0, 4] {
        shape.recurrence_full_attention_interval = interval;
        assert_eq!(
            get_kv_block_bytes(DeviceHandle::NULL, &shape, 1, 1, output.as_mut_ptr()),
            Status::INVALID
        );
    }
}

extern "C" fn get_kv_block_bytes(
    _device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    key_encoding: u32,
    value_encoding: u32,
    out: *mut crate::plugin::repr::KvBlockBytesRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetKvBlockBytes;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(shape) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        if shape.admit_for(function).is_err() {
            return Status::INVALID;
        }
        let (Some(key_row), Some(value_row)) = (
            fixture_row_bytes(key_encoding, shape.kv_elements, true),
            fixture_row_bytes(value_encoding, shape.kv_elements, false),
        ) else {
            return Status::INVALID;
        };
        let cache_layers = if shape.recurrence_present == 1 {
            shape.layers / shape.recurrence_full_attention_interval
        } else {
            shape.layers
        };
        let block_positions = if state().behaviour.placement_block_mismatch {
            2 * FIXTURE_BLOCK_POSITIONS
        } else {
            FIXTURE_BLOCK_POSITIONS
        };
        let report = crate::plugin::repr::KvBlockBytesRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::KvBlockBytesRepr>(),
            key_encoding,
            value_encoding,
            block_positions,
            cache_layers,
            key_bytes_per_block: key_row * block_positions,
            value_bytes_per_block: value_row * block_positions,
            // One position of slack a half, which the fixture's reader reads into.
            key_slack_bytes: key_row,
            value_slack_bytes: value_row,
            most_pool_bytes: 0,
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn working_set_bytes(
    _device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    seats: u64,
    positions: u64,
    chunk_tokens: u64,
    out: *mut crate::plugin::repr::WorkingSetRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::WorkingSetBytes;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(shape) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        if shape.admit_for(function).is_err() || seats == 0 || positions == 0 || chunk_tokens == 0 {
            return Status::INVALID;
        }
        let report = crate::plugin::repr::WorkingSetRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::WorkingSetRepr>(),
            allocations: 1,
            bytes: FIXTURE_WORKING_SET_BYTES,
            budgeted: FIXTURE_WORKING_SET_BYTES,
            host_resident_weight_bytes: 0,
            host_held_bytes: 0,
            ..crate::plugin::repr::WorkingSetRepr::UNWRITTEN
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- the compute-precision plan (ABI 22, group 24) ----------------------------------------------

/// The prompt pass the fixture cuts for a plan that names none, and the widest it cuts.
pub const FIXTURE_PROMPT_PASS: u64 = 64;
/// The widest prompt pass the fixture's `prompt-pass` row admits.
pub const FIXTURE_PROMPT_PASS_MAX: u64 = 4_096;
/// The bytes an FP8 E4M3 key and value cache adds to the fixture's working set: its partials.
pub const FIXTURE_FP8_CACHE_PARTIAL_BYTES: u64 = 4_096;

/// **The fixture's capability rows** (ABI 22): FP8 E4M3 prompt products, an MXFP4 vocabulary head,
/// FP16 or FP8 E4M3 keys and values, and a prompt pass of one to 4096 rows. Every other role is
/// not computed, so a plan naming it is answered native.
#[must_use]
pub fn fixture_precision_rows() -> Vec<crate::plugin::repr::PrecisionCapabilityRepr> {
    use crate::plugin::repr::{PrecisionCapabilityRepr as Row, precision_role as role};
    vec![
        Row::native(role::PROMPT_ACTIVATION).with(72),
        Row::native(role::VOCABULARY_HEAD).with(94),
        Row::native(role::KV_CACHE_KEY).with(2).with(72),
        Row::native(role::KV_CACHE_VALUE).with(2).with(72),
        // the E4M3 exchange of a tensor group (ADR-0049's `e4m3-block16`), so a plan's exchange
        // row and its parameters cross both hosting modes as any role does (ABI 23 slice S24-12a)
        Row::native(role::TENSOR_PARALLEL_EXCHANGE).with(72),
        Row::native(role::PROMPT_PASS).with_parameter(1, FIXTURE_PROMPT_PASS_MAX),
        // the one-budget accounting (ABI 50): the fixture lists the role so the conformance sweep runs its own rows on it,
        // and echoes `[1, 0, 0, 0]` as it echoes any parameters; it prices no pool, so it declares no predicate
        Row::native(role::POOL_ACCOUNTING),
        // the host KV store (ABI 50): listed so the sweep asks it a non-zero byte count and holds the echo
        Row::native(role::KV_HOST_STORE),
        // the move pool (ADR-0050 amendment of 2026-11-18): listed for the same reason, so the sweep and the host's tests
        // exercise a backend that lists it
        Row::native(role::MOVE_POOL),
        // the key/value disk tier (ADR-0050 amendment of 2026-11-22): listed for the same reason
        Row::native(role::KV_DISK_STORE),
        // the host memory other workspaces register (ADR-0050 amendment of 2026-12-03): listed so the sweep asks it and
        // holds the sealed model's effective plan to naming it unnamed
        Row::native(role::HOST_REGISTRATIONS),
    ]
}

/// **The fixture's answer to one requested role**: computed as asked where its row computes it,
/// native otherwise — `None` for a required entry it cannot compute, which refuses the plan.
fn fixture_precision_answer(
    asked: &crate::plugin::repr::PrecisionRoleRepr,
    rows: &[crate::plugin::repr::PrecisionCapabilityRepr],
) -> Option<crate::plugin::repr::PrecisionRoleRepr> {
    use crate::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let required = asked.requirement == Role::REQUIRED;
    let Some(row) = rows.iter().find(|row| row.role == asked.role) else {
        return (!required)
            .then(|| Role::answer(asked, Role::NATIVE, [0; 4], Role::REASON_UNKNOWN_ROLE));
    };
    if asked.role == role::PROMPT_PASS {
        let rows_asked = asked.parameters[0];
        if rows_asked == 0 {
            return Some(Role::answer(
                asked,
                Role::NATIVE,
                [FIXTURE_PROMPT_PASS, 0, 0, 0],
                Role::REASON_HONOURED,
            ));
        }
        if (row.parameter_min..=row.parameter_max).contains(&rows_asked) {
            return Some(Role::answer(
                asked,
                Role::NATIVE,
                asked.parameters,
                Role::REASON_HONOURED,
            ));
        }
        return (!required).then(|| {
            Role::answer(
                asked,
                Role::NATIVE,
                [FIXTURE_PROMPT_PASS, 0, 0, 0],
                Role::REASON_NOT_COMPUTED,
            )
        });
    }
    if row.computes(asked.encoding) {
        return Some(Role::answer(
            asked,
            asked.encoding,
            asked.parameters,
            Role::REASON_HONOURED,
        ));
    }
    (!required).then(|| Role::answer(asked, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED))
}

/// The fixture's answers to `plan`, or `None` when a required entry is not computed. The
/// behaviour that answers a required entry native is the conformance witness the host fences.
fn fixture_precision_answers(
    plan: &[crate::plugin::repr::PrecisionRoleRepr],
    behaviour: &Behaviour,
) -> Option<Vec<crate::plugin::repr::PrecisionRoleRepr>> {
    fixture_precision_answers_of(plan, behaviour, false)
}

/// [`fixture_precision_answers`] for a load that is a graph's (`graph`): under [`Behaviour::graph_stores_half`] its
/// `FP16` activation roles are computed as asked, the storage word with them.
fn fixture_precision_answers_of(
    plan: &[crate::plugin::repr::PrecisionRoleRepr],
    behaviour: &Behaviour,
    graph: bool,
) -> Option<Vec<crate::plugin::repr::PrecisionRoleRepr>> {
    use crate::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
    let rows = fixture_precision_rows();
    plan.iter()
        .map(|asked| {
            if graph
                && behaviour.graph_stores_half
                && matches!(
                    asked.role,
                    role::PROMPT_ACTIVATION | role::DECODE_ACTIVATION
                )
                && asked.encoding == tenta_core_types::encoding_code::PLAN_FP16
            {
                return Some(Role::answer(
                    asked,
                    asked.encoding,
                    asked.parameters,
                    Role::REASON_HONOURED,
                ));
            }
            fixture_precision_answer(asked, &rows).or_else(|| {
                behaviour
                    .precision_answers_required_native
                    .then(|| Role::answer(asked, Role::NATIVE, [0; 4], Role::REASON_NOT_COMPUTED))
            })
        })
        .collect()
}

extern "C" fn get_precision_capabilities(
    _device: DeviceHandle,
    out: MutSliceRepr<crate::plugin::repr::PrecisionCapabilityRepr>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetPrecisionCapabilities;
        if let Some(status) = refuses(function) {
            return status;
        }
        let rows = fixture_precision_rows();
        if !can_write(written) || out.ptr.is_null() || out.len < rows.len() {
            return Status::INVALID;
        }
        if ffi::write_slice_within_call(function, out, &rows).is_err() {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, rows.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 22 `plan_working_set_bytes`**: ABI 14's working set, plus the FP8 cache's partials when
/// the plan asks FP8 keys and values the fixture computes. The manifest and the resident metadata it is asked beside
/// (ABI 57 and 58) are verified against their addresses, the metadata against the manifest's section too, and otherwise
/// unread: the fixture's weights are its arena, so `device_weight_bytes` is zero.
extern "C" fn plan_working_set_bytes(
    _device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    out: *mut crate::plugin::repr::WorkingSetRepr,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::precision_role as role;
        let function = GroupFunction::PlanWorkingSetBytes;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(shape) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        let Ok(artifact) = ffi::read_in_within_call(function, manifest) else {
            return Status::INVALID;
        };
        let Ok(resident) = ffi::read_in_within_call(function, metadata) else {
            return Status::INVALID;
        };
        let Ok(asked) = ffi::read_working_set_artifacts(function, &artifact, &resident) else {
            return Status::INVALID;
        };
        if let Some((manifest, Some((metadata, address)))) = asked
            && tenta_execution_artifact::metadata_named_by(manifest, (metadata, &address)).is_err()
        {
            return Status::INVALID;
        }
        let Ok(plan) = ffi::with_slice_bounded(
            function,
            plan,
            crate::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if shape.admit_for(function).is_err()
            || seats == 0
            || positions == 0
            || crate::plugin::repr::admit_precision_plan(&plan, function).is_err()
        {
            return Status::INVALID;
        }
        let behaviour = state().behaviour;
        let Some(answers) = fixture_precision_answers(&plan, &behaviour) else {
            return Status::UNSUPPORTED;
        };
        let fp8_cache = answers
            .iter()
            .any(|answer| answer.role == role::KV_CACHE_KEY && answer.encoding == 72);
        let extra = if fp8_cache {
            FIXTURE_FP8_CACHE_PARTIAL_BYTES
        } else {
            0
        };
        let report = crate::plugin::repr::WorkingSetRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::WorkingSetRepr>(),
            allocations: 1 + u64::from(fp8_cache),
            bytes: FIXTURE_WORKING_SET_BYTES + extra,
            budgeted: FIXTURE_WORKING_SET_BYTES + extra,
            host_resident_weight_bytes: 0,
            host_held_bytes: 0,
            device_weight_bytes: behaviour.working_set_device_weight_bytes,
            ..crate::plugin::repr::WorkingSetRepr::UNWRITTEN
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 56 `plan_stage_working_set`**: every stage of an admitted span answers the fixture's working set, as
/// `plan_working_set_bytes` answers the whole model's, beside the same manifest and resident metadata (ABI 57 and 58).
extern "C" fn plan_stage_working_set(
    device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    metadata: *const ArtifactRepr,
    seats: u64,
    positions: u64,
    plan: SliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    stages: SliceRepr<crate::plugin::repr::DeviceStageRepr>,
    out: MutSliceRepr<crate::plugin::repr::WorkingSetRepr>,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PlanStageWorkingSet;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(read) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        let Ok(stages) = ffi::with_slice_bounded(
            function,
            stages,
            crate::plugin::repr::DEVICE_SPAN_MAX_STAGES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if read.admit_for(function).is_err()
            || crate::plugin::repr::admit_stage_working_set_question(
                device,
                read.layers,
                &stages,
                out.len,
            )
            .is_err()
        {
            return Status::INVALID;
        }
        let mut whole = crate::plugin::repr::WorkingSetRepr::UNWRITTEN;
        let status = plan_working_set_bytes(
            device,
            shape,
            manifest,
            metadata,
            seats,
            positions,
            plan,
            &raw mut whole,
        );
        if status != Status::OK {
            return status;
        }
        let answers = vec![whole; stages.len()];
        match ffi::write_slice_within_call(function, out, &answers) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 22 `set_precision_plan`**: records the answer to the plan of a load still loading,
/// before its first write, once. A required entry the fixture does not compute refuses the plan
/// `UNSUPPORTED` with no effect. The fixture's arithmetic does not depend on the plan: a planned
/// model's rows are the native model's, and only its effective plan tells the two apart.
extern "C" fn set_precision_plan(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    plan: SliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    answer: MutSliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    arena_out: *mut u64,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SetPrecisionPlan;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(arena_out) {
            return Status::INVALID;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(plan) = ffi::with_slice_bounded(
            function,
            plan,
            crate::plugin::repr::PRECISION_PLAN_MAX_ROLES,
            |borrowed| Ok(borrowed.to_vec()),
        ) else {
            return Status::INVALID;
        };
        if crate::plugin::repr::admit_precision_plan(&plan, function).is_err()
            || answer.ptr.is_null()
            || answer.len != plan.len()
        {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let behaviour = state.behaviour;
        let Some(session) = state.model_loads.get(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        if session.state != ModelLoadState::Loading
            || (!session.written.is_empty() && !behaviour.precision_after_first_write)
            || session.precision.is_some()
        {
            return Status::INVALID;
        }
        // **A required exchange row is held to the load's group** (ABI 23, as the AMD backend holds
        // it): a row naming participants other than the ranks `span_tensor` declared — one card
        // for a load run as no group — could only run as another group's exchange
        let ranks = session.group_ranks() as u64;
        if plan.iter().any(|entry| {
            entry.role == crate::plugin::repr::precision_role::TENSOR_PARALLEL_EXCHANGE
                && entry.requirement == crate::plugin::repr::PrecisionRoleRepr::REQUIRED
                && entry.parameters[1] != 0
                && entry.parameters[1] != ranks
        }) {
            return Status::UNSUPPORTED;
        }
        // **A graph load's arena under the plan** (ABI 69): the begin's, or half of it where a storage word of `1` was
        // honoured; any other load answers zero
        let graph = state
            .workspaces
            .get(&(session.workspace.0.raw, session.workspace.0.generation))
            .is_some_and(|workspace| workspace.graph);
        let Some(mut answers) = fixture_precision_answers_of(&plan, &behaviour, graph) else {
            return Status::UNSUPPORTED;
        };
        let half = answers.iter().any(|answered| {
            answered.honoured()
                && answered.encoding == tenta_core_types::encoding_code::PLAN_FP16
                && answered.parameters[1] == 1
        });
        let arena = match (graph, half) {
            (false, _) => 0,
            _ if behaviour.graph_plan_arena_unanswered => 0,
            (true, false) => fixture_graph_arena(&behaviour),
            (true, true) => fixture_graph_arena(&behaviour) / 2,
        };
        if behaviour.precision_honours_another_encoding
            && let Some(first) = answers.first_mut()
        {
            first.encoding = if first.encoding == 2 { 72 } else { 2 };
            first.reason = crate::plugin::repr::PrecisionRoleRepr::REASON_HONOURED;
        }
        if let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) {
            session.precision = Some(answers.clone());
        }
        drop(state);
        match ffi::write_slice_within_call(function, answer, &answers)
            .and_then(|()| ffi::write_out_within_call(function, arena_out, arena))
        {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **ABI 22 `get_precision_plan`**: one entry per capability row of the seat's model — the answer
/// the plan was given where it named the role, native and unnamed otherwise, and `host-registrations` (role 22) always
/// unnamed: it priced the load and is no setting of the model.
extern "C" fn get_precision_plan(
    seat: *const SeatContextRepr,
    out: MutSliceRepr<crate::plugin::repr::PrecisionRoleRepr>,
    written: *mut u64,
) -> Status {
    ffi::guard(|| {
        use crate::plugin::repr::{PrecisionRoleRepr as Role, precision_role as role};
        let function = GroupFunction::GetPrecisionPlan;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(written) || out.ptr.is_null() {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let Some(session) = state
            .model_loads
            .values()
            .find(|session| session.model == Some(seat.model))
        else {
            return Status::INVALID;
        };
        let planned = session.precision.clone().unwrap_or_default();
        let names_registrations = state.behaviour.precision_names_host_registrations;
        drop(state);
        let effective: Vec<Role> = fixture_precision_rows()
            .iter()
            .map(|row| {
                planned
                    .iter()
                    .find(|answer| {
                        answer.role == row.role
                            && (answer.role != role::HOST_REGISTRATIONS || names_registrations)
                    })
                    .copied()
                    .unwrap_or_else(|| {
                        let parameters = if row.role == role::PROMPT_PASS {
                            [FIXTURE_PROMPT_PASS, 0, 0, 0]
                        } else {
                            [0; 4]
                        };
                        Role {
                            struct_size: std::mem::size_of::<Role>(),
                            role: row.role,
                            requirement: Role::UNNAMED,
                            encoding: Role::NATIVE,
                            reason: Role::REASON_HONOURED,
                            parameters,
                        }
                    })
            })
            .collect();
        if out.len < effective.len()
            || ffi::write_slice_within_call(function, out, &effective).is_err()
        {
            return Status::INVALID;
        }
        match ffi::write_out_within_call(function, written, effective.len() as u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

// ---- weight streaming (ADR-0040, group 19) ------------------------------------------------------

/// **What one of the fixture's streaming slots holds**: a layer of the fixture's engine at its
/// widest, whatever the shape — four bytes an element over the four square projections and the
/// three feed-forward ones. A bound over every model the fixture could be handed, as ADR-0040 asks
/// of every backend, and the size its slots would be cut at.
pub fn fixture_streaming_unit_bytes(shape: &crate::plugin::repr::ModelShapeRepr) -> Option<u64> {
    let square = shape.hidden.checked_mul(shape.hidden)?.checked_mul(4)?;
    let feed = shape
        .hidden
        .checked_mul(shape.feed_forward)?
        .checked_mul(3)?;
    square.checked_add(feed)?.checked_mul(4)
}

extern "C" fn streaming_window_bytes(
    _device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    slots: u64,
    out: *mut crate::plugin::repr::StreamingWindowRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::StreamingWindowBytes;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(shape) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        // The manifest is read, as a backend that sizes its tail from it must; the fixture's tail
        // is half its arena whatever it describes.
        let Ok(manifest) = ffi::read_in_within_call(function, manifest) else {
            return Status::INVALID;
        };
        if ffi::read_artifact_bytes(function, &manifest).map_or(true, <[u8]>::is_empty) {
            return Status::INVALID;
        }
        if shape.admit_for(function).is_err() || slots == 0 {
            return Status::INVALID;
        }
        let Some(unit_bytes) = fixture_streaming_unit_bytes(&shape) else {
            return Status::INVALID;
        };
        let charged = unit_bytes.div_ceil(FIXTURE_ALLOCATION_GRANULE) * FIXTURE_ALLOCATION_GRANULE;
        let Some(window_bytes) = charged.checked_mul(slots) else {
            return Status::INVALID;
        };
        let window_bytes = if state().behaviour.window_smaller_than_slots {
            unit_bytes
        } else {
            window_bytes
        };
        let report = crate::plugin::repr::StreamingWindowRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::StreamingWindowRepr>(),
            slots,
            unit_bytes,
            window_bytes,
            units: shape.layers,
            resident_bytes: FIXTURE_ARENA_BYTES as u64 / 2,
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn set_weight_tiers(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    tiers: *const crate::plugin::repr::WeightTiersRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SetWeightTiers;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(tiers) = ffi::read_in_within_call(function, tiers) else {
            return Status::INVALID;
        };
        if tiers.admit().is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        // The backend's own half of the rule the host holds first: tiers go on a load still
        // loading, before its first write, once.
        if session.state != ModelLoadState::Loading
            || !session.written.is_empty()
            || session.tiers.is_some()
        {
            return Status::INVALID;
        }
        session.tiers = Some(tiers);
        Status::OK
    })
}

extern "C" fn set_disk_directory(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    directory: *const crate::plugin::repr::DiskDirectoryRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SetDiskDirectory;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(directory) = ffi::read_in_within_call(function, directory) else {
            return Status::INVALID;
        };
        if directory.admit().is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        // The backend's own half of the rule the host holds first: a directory goes on a load still loading, before its
        // first write, once.
        if session.state != ModelLoadState::Loading
            || !session.written.is_empty()
            || session.directory.is_some()
        {
            return Status::INVALID;
        }
        session.directory = Some(directory);
        Status::OK
    })
}

/// **What the fixture streams of a model** (ADR-0040): half its arena, at most the disk ceiling,
/// for a model whose load was given a disk tier; nothing otherwise — unless it is the
/// [`Behaviour::disk_share_without_a_tier`] fixture, which streams half of every model's arena.
fn fixture_disk_share(state: &FixtureState, model: ModelHandle) -> u64 {
    let half = FIXTURE_ARENA_BYTES as u64 / 2;
    if state.behaviour.disk_share_without_a_tier {
        return half;
    }
    state
        .model_loads
        .values()
        .find(|session| session.model == Some(model))
        .and_then(|session| session.tiers)
        .map_or(0, |tiers| tiers.disk_bytes.min(half))
}

extern "C" fn get_weights_on_disk(
    seat: *const SeatContextRepr,
    out: *mut crate::plugin::repr::WeightsOnDiskRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetWeightsOnDisk;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let mut streamed = fixture_disk_share(&state, seat.model);
        if state.behaviour.disk_share_under_reported {
            streamed = streamed.saturating_sub(1);
        }
        drop(state);
        let report = crate::plugin::repr::WeightsOnDiskRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::WeightsOnDiskRepr>(),
            weights_on_disk: streamed,
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **What the fixture places by unit of a model of `shape`** (ABI 47, ADR-0068 section 4.1), the
/// one rule its three unit words read: an expert unit is the gate, up and down planes of one expert
/// at MXFP4 (17 bytes a block of 32 elements) padded to whole 4 KiB pages, one per expert of every
/// routed layer and of the drafter's layers; a table row is `Q4_0` (18 bytes a block of 32); an
/// embedding row is BF16. A shape with no routed block, or a table row that is not whole blocks,
/// places nothing by unit and is `None`.
pub fn fixture_unit_classes(
    shape: &crate::plugin::repr::ModelShapeRepr,
) -> Option<[crate::plugin::repr::UnitClassRepr; crate::plugin::repr::UNIT_CLASSES]> {
    use crate::plugin::repr::UnitClassRepr;
    if shape.moe.moe_present != 1 {
        return None;
    }
    let elements = shape
        .moe
        .expert_width
        .checked_mul(shape.hidden)?
        .checked_mul(3)?;
    if !elements.is_multiple_of(32) {
        return None;
    }
    let expert_bytes = (elements / 32).checked_mul(17)?.div_ceil(4096) * 4096;
    let expert_layers = shape
        .moe
        .moe_layers
        .checked_add(shape.stream.draft_layers)?;
    let experts = shape.moe.expert_count.checked_mul(expert_layers)?;
    let table = if shape.stream.stream_present == 1 {
        if !shape.stream.table_width.is_multiple_of(32) {
            return None;
        }
        UnitClassRepr {
            unit_bytes: (shape.stream.table_width / 32).checked_mul(18)?,
            units: shape.stream.table_rows,
        }
    } else {
        UnitClassRepr::default()
    };
    Some([
        UnitClassRepr {
            unit_bytes: expert_bytes,
            units: experts,
        },
        table,
        UnitClassRepr {
            unit_bytes: shape.hidden.checked_mul(2)?,
            units: shape.vocabulary,
        },
    ])
}

extern "C" fn plan_unit_tiers(
    _device: DeviceHandle,
    shape: *const crate::plugin::repr::ModelShapeRepr,
    manifest: *const ArtifactRepr,
    profile: SliceRepr<u32>,
    out: *mut crate::plugin::repr::UnitTierPlanRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::PlanUnitTiers;
        if let Some(status) = refuses(function) {
            return status;
        }
        let Ok(shape) = ffi::read_in_within_call(function, shape) else {
            return Status::INVALID;
        };
        let Ok(manifest) = ffi::read_in_within_call(function, manifest) else {
            return Status::INVALID;
        };
        if ffi::read_artifact_bytes(function, &manifest).map_or(true, <[u8]>::is_empty) {
            return Status::INVALID;
        }
        if shape.admit_for(function).is_err() {
            return Status::INVALID;
        }
        let Ok(profile) = ffi::with_slice_bounded(
            function,
            profile,
            crate::plugin::repr::UNIT_PROFILE_MAX_COUNTS,
            |counts| Ok(counts.len() as u64),
        ) else {
            return Status::INVALID;
        };
        let Some(classes) = fixture_unit_classes(&shape) else {
            return Status::INVALID;
        };
        // A profile counts every expert unit or is absent; the counts themselves decide homes
        // only, so the fixture reads no more of them than their number.
        let experts = classes[crate::plugin::repr::UNIT_CLASS_EXPERT].units;
        if profile != 0 && profile != experts {
            return Status::INVALID;
        }
        let mut profile_counts = profile;
        if state().behaviour.unit_plan_for_another_profile {
            profile_counts += 1;
        }
        let report = crate::plugin::repr::UnitTierPlanRepr {
            struct_size: std::mem::size_of::<crate::plugin::repr::UnitTierPlanRepr>(),
            classes,
            fixed_bytes: FIXTURE_ARENA_BYTES as u64 / 2,
            profile_counts,
        };
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

extern "C" fn set_unit_homes(
    load: ModelLoadHandle,
    context: *const ModelLoadContextRepr,
    homes: *const crate::plugin::repr::UnitHomesRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::SetUnitHomes;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match model_context(context, function) {
            Ok(v) => v,
            Err(v) => return v,
        };
        let Ok(homes) = ffi::read_in_within_call(function, homes) else {
            return Status::INVALID;
        };
        if homes.admit().is_err() {
            return Status::INVALID;
        }
        let mut state = state();
        let live_generation = state.generation;
        let Some(session) = state.model_loads.get_mut(&(load.0.raw, load.0.generation)) else {
            return Status::INVALID;
        };
        if load.generation() != live_generation
            || session.context != context.security
            || context.device_incarnation != session.device.generation()
        {
            return Status::DENIED;
        }
        // The backend's own half of the rule the host holds first: homes go on a load still
        // loading, before its first write, once.
        if session.state != ModelLoadState::Loading
            || !session.written.is_empty()
            || session.homes.is_some()
        {
            return Status::INVALID;
        }
        // **The homes add up to the model's units, and what they put on disk fits the disk tier
        // the load was given** (none: nothing on disk), refused with no effect otherwise.
        let Some(classes) = fixture_unit_classes(&session.snapshot.shape) else {
            return Status::INVALID;
        };
        let disk_ceiling = session.tiers.map_or(0, |tiers| tiers.disk_bytes);
        let mut disk = 0_u64;
        for (class, counts) in classes.iter().zip(homes.classes.iter()) {
            if counts.total() != Some(class.units) {
                return Status::INVALID;
            }
            let Some(bytes) = counts
                .disk
                .checked_mul(class.unit_bytes)
                .and_then(|bytes| bytes.checked_add(disk))
            else {
                return Status::INVALID;
            };
            disk = bytes;
        }
        if disk > disk_ceiling {
            return Status::INVALID;
        }
        session.homes = Some(homes);
        Status::OK
    })
}

/// **The fixture's unit tiers of a model** (ABI 47): each class's homes at its unit bytes, the card
/// pool's slots at an expert unit's bytes and the host cache's at a table row's (an expert unit's
/// for a model with no table); all zero for a model whose load set no homes, unless it is the
/// [`Behaviour::unit_tiers_without_homes`] fixture.
fn fixture_unit_tiers(
    state: &FixtureState,
    model: ModelHandle,
) -> crate::plugin::repr::UnitTierLedgerRepr {
    use crate::plugin::repr::{UNIT_CLASS_EXPERT, UNIT_CLASS_TABLE_ROW, UnitTierBytesRepr};
    let mut ledger = crate::plugin::repr::UnitTierLedgerRepr {
        struct_size: std::mem::size_of::<crate::plugin::repr::UnitTierLedgerRepr>(),
        ..crate::plugin::repr::UnitTierLedgerRepr::UNWRITTEN
    };
    let Some(session) = state
        .model_loads
        .values()
        .find(|session| session.model == Some(model))
    else {
        return ledger;
    };
    let Some(classes) = fixture_unit_classes(&session.snapshot.shape) else {
        return ledger;
    };
    let homes = match (session.homes, state.behaviour.unit_tiers_without_homes) {
        (Some(homes), _) => homes,
        (None, true) => {
            ledger.classes[UNIT_CLASS_EXPERT].card_bytes = classes[UNIT_CLASS_EXPERT].unit_bytes;
            return ledger;
        }
        (None, false) => return ledger,
    };
    for ((bytes, class), counts) in ledger
        .classes
        .iter_mut()
        .zip(classes.iter())
        .zip(homes.classes.iter())
    {
        *bytes = UnitTierBytesRepr {
            card_bytes: counts.card.saturating_mul(class.unit_bytes),
            host_bytes: counts.host.saturating_mul(class.unit_bytes),
            disk_bytes: counts.disk.saturating_mul(class.unit_bytes),
        };
    }
    let cached = if classes[UNIT_CLASS_TABLE_ROW].units == 0 {
        classes[UNIT_CLASS_EXPERT].unit_bytes
    } else {
        classes[UNIT_CLASS_TABLE_ROW].unit_bytes
    };
    ledger.card_pool_bytes = homes
        .card_pool_slots
        .saturating_mul(classes[UNIT_CLASS_EXPERT].unit_bytes);
    ledger.host_cache_bytes = homes.host_cache_slots.saturating_mul(cached);
    ledger
}

extern "C" fn get_unit_tiers(
    seat: *const SeatContextRepr,
    out: *mut crate::plugin::repr::UnitTierLedgerRepr,
) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::GetUnitTiers;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let (seat, state) = match serving_support_seat(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let report = fixture_unit_tiers(&state, seat.model);
        drop(state);
        match ffi::write_out_within_call(function, out, report) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ADR-0040 weight-streaming group (group 19), complete, with ABI 47's unit words.
#[must_use]
pub fn weight_streaming_table() -> crate::plugin::api::WeightStreamingApi {
    crate::plugin::api::WeightStreamingApi {
        struct_size: std::mem::size_of::<crate::plugin::api::WeightStreamingApi>(),
        streaming_window_bytes: Some(streaming_window_bytes),
        set_weight_tiers: Some(set_weight_tiers),
        get_weights_on_disk: Some(get_weights_on_disk),
        plan_unit_tiers: Some(plan_unit_tiers),
        set_unit_homes: Some(set_unit_homes),
        get_unit_tiers: Some(get_unit_tiers),
    }
}

/// The ABI 66 disk-directory group (group 46), complete.
#[must_use]
pub fn disk_directory_table() -> crate::plugin::api::DiskDirectoryApi {
    crate::plugin::api::DiskDirectoryApi {
        struct_size: std::mem::size_of::<crate::plugin::api::DiskDirectoryApi>(),
        set_disk_directory: Some(set_disk_directory),
    }
}

/// The ADR-0039 placement-capabilities group (group 18), complete.
#[must_use]
pub fn placement_capabilities_table() -> crate::plugin::api::PlacementCapabilitiesApi {
    crate::plugin::api::PlacementCapabilitiesApi {
        struct_size: std::mem::size_of::<crate::plugin::api::PlacementCapabilitiesApi>(),
        get_placement_capabilities: Some(get_placement_capabilities),
        get_kv_block_bytes: Some(get_kv_block_bytes),
        working_set_bytes: Some(working_set_bytes),
        get_cache_encodings: Some(get_cache_encodings),
    }
}

/// The ADR-0038 step word (group 17).
#[must_use]
pub fn model_step_rows_table() -> crate::plugin::api::ModelStepRowsApi {
    crate::plugin::api::ModelStepRowsApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ModelStepRowsApi>(),
        step_rows: Some(step_rows),
    }
}

/// The ADR-0043 encode word (group 20).
#[must_use]
pub fn model_encode_table() -> crate::plugin::api::ModelEncodeApi {
    crate::plugin::api::ModelEncodeApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ModelEncodeApi>(),
        encode: Some(encode),
    }
}

/// The ABI 20 speculative-verification words (group 22), drafting included.
#[must_use]
pub fn speculative_verify_table() -> crate::plugin::api::SpeculativeVerifyApi {
    crate::plugin::api::SpeculativeVerifyApi {
        struct_size: std::mem::size_of::<crate::plugin::api::SpeculativeVerifyApi>(),
        verify_rows: Some(verify_rows),
        commit_verified: Some(commit_verified),
        attach_drafter: Some(attach_drafter),
        draft: Some(draft),
        verify_call_rows: Some(verify_call_rows),
        let_go_drafting: Some(let_go_drafting),
        hold_drafting: Some(hold_drafting),
    }
}

/// **The fixture's seat held** (ABI 92): it moves one row of records either way, as a device with room for them does.
extern "C" fn hold_drafting(seat: *const SeatContextRepr, held: u32, out: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::HoldDrafting;
        if let Some(status) = refuses(function) {
            return status;
        }
        if held > 1 || !can_write(out) {
            return Status::INVALID;
        }
        let context = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        if let Err(status) = admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            return status;
        }
        drop(state);
        match ffi::write_out_within_call(function, out, 4096) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// **The fixture's seat let go** (ABI 86): it feeds no drafter, so a seat it holds is let go with no effect.
extern "C" fn let_go_drafting(seat: *const SeatContextRepr) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::LetGoDrafting;
        if let Some(status) = refuses(function) {
            return status;
        }
        let context = match seat_context(seat, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        let state = state();
        if let Err(status) = admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            return status;
        }
        Status::OK
    })
}

/// **The fixture's verify-call rows** (ABI 84): zero, the default, for a workspace it holds.
extern "C" fn verify_call_rows(workspace: *const SeatContextRepr, out: *mut u64) -> Status {
    ffi::guard(|| {
        let function = GroupFunction::VerifyCallRows;
        if let Some(status) = refuses(function) {
            return status;
        }
        if !can_write(out) {
            return Status::INVALID;
        }
        let context = match seat_context(workspace, function) {
            Ok(value) => value,
            Err(status) => return status,
        };
        if context.slot != 0 {
            return Status::INVALID;
        }
        let state = state();
        if let Err(status) = admitted_workspace(
            &state,
            context.model,
            context.workspace,
            context.security,
            context.device_incarnation,
        ) {
            return status;
        }
        drop(state);
        match ffi::write_out_within_call(function, out, 0_u64) {
            Ok(()) => Status::OK,
            Err(_) => Status::INVALID,
        }
    })
}

/// The ABI 21 device-span words (group 23).
#[must_use]
pub fn device_span_table() -> crate::plugin::api::DeviceSpanApi {
    crate::plugin::api::DeviceSpanApi {
        struct_size: std::mem::size_of::<crate::plugin::api::DeviceSpanApi>(),
        span_model: Some(span_model),
        get_stage_ledger: Some(get_stage_ledger),
        plan_stage_working_set: Some(plan_stage_working_set),
    }
}

/// The ABI 23 tensor-span words (group 25).
#[must_use]
pub fn tensor_span_table() -> crate::plugin::api::TensorSpanApi {
    crate::plugin::api::TensorSpanApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TensorSpanApi>(),
        span_tensor: Some(span_tensor),
        get_tensor_placement: Some(get_tensor_placement),
        get_tensor_links: Some(get_tensor_links),
    }
}

/// The ABI 24 tensor-composition word (group 26).
#[must_use]
pub fn tensor_composition_table() -> crate::plugin::api::TensorCompositionApi {
    crate::plugin::api::TensorCompositionApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TensorCompositionApi>(),
        get_tensor_composition: Some(get_tensor_composition),
    }
}

/// The ABI 25 tensor-exchange word (group 27).
#[must_use]
pub fn tensor_exchange_table() -> crate::plugin::api::TensorExchangeApi {
    crate::plugin::api::TensorExchangeApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TensorExchangeApi>(),
        join_tensor_group: Some(join_tensor_group),
    }
}

/// The ABI 22 compute-precision words (group 24).
#[must_use]
pub fn compute_precision_table() -> crate::plugin::api::ComputePrecisionApi {
    crate::plugin::api::ComputePrecisionApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ComputePrecisionApi>(),
        get_precision_capabilities: Some(get_precision_capabilities),
        plan_working_set_bytes: Some(plan_working_set_bytes),
        set_precision_plan: Some(set_precision_plan),
        get_precision_plan: Some(get_precision_plan),
    }
}

/// The ADR-0045 graph words (group 21).
#[must_use]
pub fn tensor_graph_table() -> crate::plugin::api::TensorGraphApi {
    crate::plugin::api::TensorGraphApi {
        struct_size: std::mem::size_of::<crate::plugin::api::TensorGraphApi>(),
        begin_graph_load: Some(begin_graph_load),
        run_graph: Some(run_graph),
    }
}

/// Model loading callbacks used by transport and lifecycle conformance tests.
#[must_use]
pub fn model_artifact_load_table() -> crate::plugin::api::ModelArtifactLoadApi {
    crate::plugin::api::ModelArtifactLoadApi {
        struct_size: std::mem::size_of::<crate::plugin::api::ModelArtifactLoadApi>(),
        get_model_load_capability: Some(get_model_load_capability),
        begin_model_load: Some(begin_model_load),
        write_model_chunk: Some(write_model_chunk),
        seal_model: Some(seal_model),
        abort_model_load: Some(abort_model_load),
        release_model: Some(release_model),
        attach_workspace: Some(attach_workspace),
        get_workspace_capacity: Some(get_workspace_capacity),
        release_workspace: Some(release_workspace),
        install_source_parent: Some(install_source_parent),
    }
}

/// The full profile: every group the conformance world's capability set admits.
#[must_use]
pub fn conforming_tables() -> PluginTables {
    PluginTables {
        memory: OptionalApiTable::present(memory_table()),
        queues_events: OptionalApiTable::present(queues_table()),
        attempt_recovery: OptionalApiTable::present(recovery_table()),
        executable: OptionalApiTable::present(executable_table()),
        state: OptionalApiTable::present(state_table()),
        state_tiering: OptionalApiTable::present(tiering_table()),
        persistent_state: OptionalApiTable::present(persistent_table()),
        model_artifact_load: OptionalApiTable::present(model_artifact_load_table()),
        model_execution_state: OptionalApiTable::present(model_execution_state_table()),
        serving_support: OptionalApiTable::present(serving_support_table()),
        model_step_rows: OptionalApiTable::present(model_step_rows_table()),
        placement_capabilities: OptionalApiTable::present(placement_capabilities_table()),
        weight_streaming: OptionalApiTable::present(weight_streaming_table()),
        model_encode: OptionalApiTable::present(model_encode_table()),
        tensor_graph: OptionalApiTable::present(tensor_graph_table()),
        speculative_verify: OptionalApiTable::present(speculative_verify_table()),
        device_span: OptionalApiTable::present(device_span_table()),
        compute_precision: OptionalApiTable::present(compute_precision_table()),
        tensor_span: OptionalApiTable::present(tensor_span_table()),
        tensor_composition: OptionalApiTable::present(tensor_composition_table()),
        tensor_exchange: OptionalApiTable::present(tensor_exchange_table()),
        cache_sharing: OptionalApiTable::present(cache_sharing_table()),
        recurrent_snapshots: OptionalApiTable::present(recurrent_snapshots_table()),
        prefix_transfer: OptionalApiTable::present(prefix_transfer_table()),
        batched_prefill: OptionalApiTable::present(batched_prefill_table()),
        prompt_chunk_run: OptionalApiTable::present(prompt_chunk_run_table()),
        region_lending: OptionalApiTable::present(region_lending_table()),
        step_side_rows: OptionalApiTable::present(step_side_rows_table()),
        speech_patches: OptionalApiTable::present(speech_patches_table()),
        speech_window: OptionalApiTable::present(speech_window_table()),
        greedy_rows: OptionalApiTable::present(greedy_rows_table()),
        speech_synthesis: OptionalApiTable::present(speech_synthesis_table()),
        speech_batch: OptionalApiTable::present(speech_batch_table()),
        chained_greedy: OptionalApiTable::present(chained_greedy_table()),
        sampled_rows: OptionalApiTable::present(sampled_rows_table()),
        seat_image: OptionalApiTable::present(seat_image_table()),
        prefix_transfer_async: OptionalApiTable::present(prefix_transfer_async_table()),
        disk_directory: OptionalApiTable::present(disk_directory_table()),
        tensor_graph_async: OptionalApiTable::present(tensor_graph_async_table()),
        async_step: OptionalApiTable::present(async_step_table()),
        tower_attachment: OptionalApiTable::present(tower_attachment_table()),
        shared_graph_weights: OptionalApiTable::present(shared_graph_weights_table()),
        seat_lifecycle: OptionalApiTable::present(seat_lifecycle_table()),
        refusal_reason: OptionalApiTable::present(refusal_reason_table()),
        ..PluginTables::minimal(core_table(), telemetry_table())
    }
}

/// The second profile: a discovery-only plugin that declares nothing but the two mandatory groups.
///
/// The card asks for at least two capability profiles for a reason — an ABI validated against one
/// profile is an ABI shaped like that profile.
#[must_use]
pub fn minimal_tables() -> PluginTables {
    PluginTables::minimal(core_table(), telemetry_table())
}

// ---- process worker fixtures -------------------------------------------------------------------

/// The bound on connecting to and reaping a worker process in the process worker fixtures.
///
/// One definition for the three fixtures that launch a worker process: this crate's
/// `tests/abi_conformance.rs` and `examples/abi-contract.rs`, and `tenta-backend-cpu`'s
/// `tests/cpu_conformance.rs`. It is generous because a heavily loaded host can delay a child's
/// start or exit for seconds; a child that ends early is still observed at the next poll, and a
/// child that misses the deadline is killed and reaped, never trusted. A parent closes its own
/// endpoint before waiting, so a child that does not end on that close is the only one that waits
/// this long.
pub const WORKER_PROCESS_DEADLINE: std::time::Duration = std::time::Duration::from_secs(60);

/// The process-worker status table of ADR-0029 (design r3, CDR-005):
///
/// ```text
/// 0  CLEAN_SHUTDOWN
/// 20 PEER_CLOSED
/// 21 REFUSED
/// 22 QUARANTINED
/// 23 CONSTRUCTION_FAILED
/// 24 UNKNOWN_PROCESS_OUTCOME
/// ```
///
/// The child emits only the first five; every failure before the adapter exists is
/// `ConstructionFailed`. `UnknownProcessOutcome` is derived by the parent for a signal, a missing
/// status or any unrecognised code (a child that emits 24 itself included) and is quarantined; it is
/// never read as a clean peer close.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerProcessStatus {
    CleanShutdown,
    PeerClosed,
    Refused,
    Quarantined,
    ConstructionFailed,
    UnknownProcessOutcome,
}

impl WorkerProcessStatus {
    /// The process exit code of this status.
    #[must_use]
    pub const fn code(self) -> i32 {
        match self {
            Self::CleanShutdown => 0,
            Self::PeerClosed => 20,
            Self::Refused => 21,
            Self::Quarantined => 22,
            Self::ConstructionFailed => 23,
            Self::UnknownProcessOutcome => 24,
        }
    }

    /// The parent's classification of a finished child.
    #[must_use]
    pub fn of(status: std::process::ExitStatus) -> Self {
        match status.code() {
            Some(0) => Self::CleanShutdown,
            Some(20) => Self::PeerClosed,
            Some(21) => Self::Refused,
            Some(22) => Self::Quarantined,
            Some(23) => Self::ConstructionFailed,
            _ => Self::UnknownProcessOutcome,
        }
    }

    /// Classifies the borrowed original child body without disposing its stream or adapter.
    #[must_use]
    pub fn of_exit<A, S>(result: &crate::plugin::bridge::WorkerExit<'_, A, S>) -> Self {
        use crate::plugin::bridge::WorkerExit;
        if result.original().adapter().is_none() {
            return Self::ConstructionFailed;
        }
        match result {
            WorkerExit::CleanShutdown { .. } => Self::CleanShutdown,
            WorkerExit::PeerClosed { .. } => Self::PeerClosed,
            WorkerExit::Refused { .. } => Self::Refused,
            WorkerExit::Quarantined { .. } => Self::Quarantined,
        }
    }
}

#[cfg(all(target_os = "linux", target_arch = "x86_64"))]
#[path = "fixture/bootstrap_transport.rs"]
pub mod bootstrap_transport;

#[cfg(feature = "fixture")]
pub mod executable_loads {
    use std::cell::RefCell;
    use std::sync::mpsc::{Receiver, Sender};
    use std::time::Duration;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Stage {
        AfterTablePreflight,
        BeforeProgramHeader(usize),
    }

    /// The concrete payload a coordinated stage panics with: a test keeps its address.
    #[derive(Debug)]
    pub struct InjectedPanic(pub u64);

    #[derive(Debug)]
    pub enum Continue {
        Read,
        Panic(Box<InjectedPanic>),
    }

    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub struct Coordination {
        stage: Stage,
        reached: Sender<Stage>,
        resume: Receiver<Continue>,
    }

    impl Coordination {
        pub fn holding(stage: Stage, reached: Sender<Stage>, resume: Receiver<Continue>) -> Self {
            Self {
                stage,
                reached,
                resume,
            }
        }
    }

    thread_local! {
        static ORIGINAL_COORDINATION: RefCell<Option<Coordination>> = const { RefCell::new(None) };
    }

    pub fn with_coordination<T>(original: Coordination, run: impl FnOnce() -> T) -> T {
        ORIGINAL_COORDINATION.with(|slot| {
            let mut slot = slot.borrow_mut();
            assert!(slot.is_none());
            *slot = Some(original);
        });
        struct Closing;
        impl Drop for Closing {
            fn drop(&mut self) {
                ORIGINAL_COORDINATION.with(|slot| {
                    slot.borrow_mut().take();
                });
            }
        }
        let _closing = Closing;
        run()
    }

    #[cfg_attr(
        not(all(target_os = "linux", target_arch = "x86_64")),
        allow(dead_code)
    )]
    pub(crate) fn coordinate(stage: Stage) {
        let original = ORIGINAL_COORDINATION.with(|slot| {
            let mut slot = slot.borrow_mut();
            if slot
                .as_ref()
                .is_some_and(|original| original.stage == stage)
            {
                slot.take()
            } else {
                None
            }
        });
        let Some(original) = original else {
            return;
        };
        if original.reached.send(stage).is_err() {
            panic!("the original scheduling receiver is gone");
        }
        match original.resume.recv_timeout(Duration::from_secs(10)) {
            Ok(Continue::Read) => {}
            Ok(Continue::Panic(original)) => std::panic::resume_unwind(original),
            Err(cause) => panic!("no original scheduling acknowledgement: {cause}"),
        }
    }
}

/// **A published unenforced source parent over `port`'s session for tests**, one row per device
/// (ADR-0035 source parent; proposed 2026-10-03 unenforced local profile).
///
/// The same public order every caller follows: the finite rows and the session association
/// first, then the endpoint installed on each device when `install` is set, publication LAST, and
/// each row admitted on its device. A worker-hosted session passes `install = false`: the worker
/// side of the installation is not built. Panics name the refused step: this is a fixture.
pub fn published_source_parent(
    port: &crate::plugin::session::ModelPort,
    devices: &[&crate::plugin::session::DeviceFront],
    install: bool,
) -> crate::plugin::OriginalSourceParent<()> {
    let mut startup = crate::plugin::StartupConstruction::holding();
    startup.acquire_process_entry_channel();
    assert!(
        startup.launch_profile_absent(),
        "the fixture image carries no launch profile"
    );
    let construction =
        crate::plugin::OriginalSourceParentConstruction::holding(startup, vec![(); devices.len()]);
    let parent = match construction.complete_unenforced(port) {
        Ok(parent) => parent,
        Err(refused) => panic!(
            "the fixture source parent was refused: {:?} {:?} {:?}",
            refused.cause(),
            refused.gate_cause(),
            refused.row_cause()
        ),
    };
    if install {
        for (index, device) in devices.iter().enumerate() {
            // One installation per distinct device: several rows may share one.
            if devices
                .iter()
                .take(index)
                .any(|earlier| std::ptr::eq(*earlier, *device))
            {
                continue;
            }
            if let Err(refusal) = parent.install_device(port, device) {
                panic!("the fixture endpoint did not install on the device: {refusal}");
            }
        }
    }
    if let Err(refusal) = parent.publish(port, devices) {
        panic!("the fixture source parent did not publish: {refusal}");
    }
    for (row, device) in devices.iter().enumerate() {
        if let Err(refusal) = parent.admit_row(row, port, device, device.security()) {
            panic!("the fixture source row {row} was not admitted: {refusal}");
        }
    }
    parent
}
