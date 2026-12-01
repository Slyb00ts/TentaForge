// =============================================================================
// File: capability.rs
// Description: What this backend truthfully is, stated once as a capability declaration, and the
//              presence predicates the ABI's own rule reads off it.
// Example: capability::declared_predicates()
// =============================================================================

//! The first row of chapter 36's conformance table is "no false support", and there are two ways to
//! get it wrong. The obvious one is declaring a capability nothing implements. The one this module
//! was rewritten for is subtler: deriving the declaration from the *function tables* rather than
//! from what the device can do. A declaration read off the tables agrees with the tables by
//! construction, so the registry's check — "is every offered group admitted by the declaration?" —
//! can never fail, and a table offered without a capability behind it registers cleanly.
//!
//! So the source here is [`cpu_capabilities`]: what this backend can actually do, in the vocabulary
//! chapter 11 uses, with every field that is set pointing at the code that makes it true. The
//! presence predicates come from [`tenta_device::plugin::registry::predicates_of`] — the ABI's own
//! rule, called rather than copied — and `plugin::tables()` then has to be exactly the groups those
//! predicates admit. The registry checks that from the other side and refuses on a mismatch, which
//! is now a check that can fail.

use crate::executor::CPU_MAX_ALLOCATION_BYTES;
use tenta_device::compliance::{ComplianceScope, ConfirmedScopes, OperatorProfileRef};
use tenta_device::descriptor::AdapterClass;
use tenta_device::interop::InteropCapability;
use tenta_device::plugin::registry::{PredicateSet, predicates_of};
use tenta_device::{DeviceCapabilities, DeviceLimits};

/// The least memory a machine the operating system did not measure is declared with: one byte, so the memory group
/// stays declared, as NVIDIA's opened-card floor; not a size anything is allocated against (the placement report of such
/// a machine is refused by name, and every model's begin with it).
const UNMEASURED_MACHINE_FLOOR: u64 = 1;

/// **The machine's memory, `MemTotal`** (ADR-0016 amendment of 2026-11-17): the CPU device is the machine, so its total
/// is the machine's, as the GB10's integrated card answers its total and the Apple GPU its working-set size; read once
/// for the process, [`UNMEASURED_MACHINE_FLOOR`] where the operating system does not say.
#[must_use]
pub fn machine_memory_bytes() -> u64 {
    static TOTAL: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *TOTAL.get_or_init(|| {
        crate::placement::PlacementFigures::read()
            .total
            .filter(|&total| total > 0)
            .unwrap_or(UNMEASURED_MACHINE_FLOOR)
    })
}

/// The versioned operator profile this backend confirms `CoreInference` for.
pub const CPU_OPERATOR_PROFILE: &str = "cpu-reference-ops";

/// The version of [`CPU_OPERATOR_PROFILE`] this backend confirms.
pub const CPU_OPERATOR_PROFILE_VERSION: u32 = 1;

/// **The most positions a text encoder's window is cut to**: a served window past it is sized at it (the host's
/// `backend::CPU_ENCODER_WINDOW` row is held to it by a test).
pub const ENCODER_WINDOW: u64 = 8192;

/// **The requests a text encoder runs at once** (ADR-0016 amendment of 2026-11-05): its pool runs one at a time, and a
/// second may begin while the first's output is read; under one budget each holds its own scratch and cache in `P` (the
/// host's `backend::CPU_ENCODER_REQUESTS_AT_ONCE` row is held to it by a test).
pub const ENCODER_REQUESTS_AT_ONCE: u32 = 2;

/// The compliance scope this backend claims, in words, for the evidence artifact.
///
/// `CoreInference` and nothing above it. The open question the card records is answered here and
/// answered narrowly: a level above it would have to be confirmed by a suite that exists, and the
/// suites for the levels above it do not.
pub const CPU_COMPLIANCE_SCOPE: &str = "CoreInference";

/// Everything one adapter declares, filled in for this backend.
///
/// Built from [`DeviceCapabilities::minimal`], which states every field at its refusing value, and
/// then narrowed *upwards* by the things this backend actually does. Each assignment below is a
/// claim, and each carries the code that makes the claim true.
///
/// What is deliberately **not** set is the larger half:
///
/// - `async_copy` stays `false`. [`crate::executor::CpuBackend::copy`] copies the bytes inside the
///   call and answers with an event that is already complete and already retired, and
///   [`crate::executor::CpuBackend::cancel_event`] refuses for exactly that reason: there is never
///   a window in which work of this backend is in flight. Until ABI version 5 this field also
///   decided whether the queues/events group could be offered at all; it no longer does, and
///   [`crate::plugin::queues_table`] says why. What it still means is exactly what it says: no work
///   of this backend is ever in flight.
/// - `attempt_recovery` stays at `None` for both query and dedupe: there is no durable store, so a
///   question about an attempt of an incarnation that is gone has no answer.
/// - `state_encoding`, `state_tiering`, `batch_mutation` and `peer_access`/`rdma` stay empty: one
///   representation, one memory space, no safe points, no peer.
#[must_use]
pub fn cpu_capabilities() -> DeviceCapabilities {
    let mut capabilities = DeviceCapabilities::minimal();
    // Chapter 34's "corresponding memory caps". The total is the machine's (nothing is ever held past
    // `MemAvailable`, which is less), the largest allocation the ordinary API's, enforced by
    // `CpuBackend::alloc`: `allocation_beyond_the_declared_limits_is_refused` reads both back.
    capabilities.limits = DeviceLimits {
        total_memory_bytes: machine_memory_bytes(),
        max_allocation_bytes: CPU_MAX_ALLOCATION_BYTES,
        // No workgroups, and a queue depth of zero: synchronous kernels may use scoped CPU workers,
        // and a submission is answered before `submit` returns. The queues/events group is offered — a
        // queue is a lifetime and an identity here, not a backlog — so a depth above zero would be
        // a number nothing schedules against.
        max_workgroup_size: 0,
        max_queue_depth: 0,
    };
    // The state group: `materialize_state` builds a representation that is not part of any
    // executable, `bind_state` attaches one to an executable, and `host::state_block` reads one
    // block of one representation — so the state is both external and block addressable.
    capabilities.state_binding.external_state = true;
    capabilities.state_binding.block_addressable_state = true;
    // Placement describes one OS-backed policy tier, actual FP16 cache and supported encoder scratch.
    capabilities.placement_capabilities = true;
    // ONNX graph programs and verified resident encoders retain separate admission and execution kinds.
    capabilities.model_artifact_load = true;
    capabilities.tensor_graph = true;
    // ABI 39 group 37: several loads of one graph file hold one weights span (ADR-0013 amendment of 2026-11-01).
    capabilities.shared_graph_weights = true;
    // ABI 67 group 47: a graph call is run at its enqueue and its outputs kept until the collect, so the host's road of
    // calls in flight runs here as on a GPU (ADR-0013 amendment of 2026-12-01 on graph calls in flight). The CPU loads one
    // seat, so its server keeps no call in flight; it buys nothing here.
    capabilities.tensor_graph_async = true;
    // Native resident encoders implement vacant-seat hidden/mean and model-authorized selected-head outputs.
    capabilities.model_execution_state = true;
    capabilities.serving_support = true;
    // ABI 13 group 17 and ABI 30 group 31 (TF-P02-104 slice 3): the qwen35-hybrid's decode steps
    // and prompt chunks of several seats in one call, each row the bits of its seat stepped alone
    // (`hybrid_words`), and the Whisper decoder's steps one after another (`whisper_resident`).
    capabilities.model_step_rows = true;
    capabilities.batched_prefill = true;
    capabilities.model_encode = true;
    capabilities.model_encode_mean = true;
    // ABI 68 (ADR-0013 amendment of 2026-12-01 on the first position): the post-norm cross-encoder (profile kind 15)
    // answers the first position's hidden row; the declaration is the device's, so a text encoder still refuses the code
    // `UNSUPPORTED` before any work (`plugin::encode_rows`).
    capabilities.model_encode_first = true;
    // ABI 20 group 22 speculative verification is declared absent (TF-P02-104 slice 3): the only
    // CPU decoders are the Whisper decoder and the qwen35-hybrid, and a hybrid seat folds every
    // verified token into a recurrent state no truncation gives back, so a verify would need a
    // state snapshot per verified row; no CPU drafter exists to make that worth its copies.
    capabilities.speculative_verify = false;
    capabilities.speculative_draft = false;
    // ABI 21 group 23 device span is declared absent: this backend has one device and runs no
    // decoder layers to split across several.
    capabilities.device_span = false;
    // ABI 22 group 24 compute-precision plan (ADR-0050): the dense encoders activation format
    // (exact `f32` or `Q8` blocks, ADR-0050 amendment of 2026-11-03) is a real choice
    // (`crate::precision`); every other role computes the model's own arithmetic, so a host that
    // requires a lossy one is refused before the load.
    capabilities.compute_precision = true;
    // ABI 23 group 25: this backend runs no tensor-parallel group, so it offers no tensor span.
    capabilities.tensor_span = false;
    // ABI 24 group 26: with no group, every model is one device's; no composition word.
    capabilities.tensor_composition = false;
    // ABI 25 group 27: with no group of its own, this backend joins none across instances.
    capabilities.tensor_exchange = false;
    // ABI 26 group 28 (ADR-0052) on the `qwen35-hybrid`: a seat's prefix is published as a host copy of its caches and recurrent
    // state at exactly the handle's positions and attached by writing the copy into an empty seat; every other family answers a miss.
    capabilities.cache_sharing = true;
    // ABI 27 group 29 (ADR-0053): the copies are the snapshot pages, held in host memory under the budget the host sets.
    capabilities.recurrent_snapshots = true;
    // ABI 28 group 30: with no prefix sharing, this backend has no prefix image to move (ADR-0054).
    capabilities.prefix_transfer = false;
    // ABI 31 group 32 (TF-P02-118): the Whisper engine's three words and its decoder's
    // cross-attention in the step word, over profile kind 8; and since ABI 37 (ADR-0065) the vision
    // tower's image windows over profile kind 10, its rows kept per seat (several windows appended).
    capabilities.speech_window = true;
    // ABI 32 group 33 (ADR-0063): `step_greedy` and `prefill_greedy` compute the ordinary word's
    // row into a scratch row for a flagged entry and answer `GreedyPickRepr::of_row` of it, so the
    // serving driver's one device-pick road is the CPU's too. `verify_greedy` is absent (no
    // speculative verify on this backend).
    capabilities.greedy_rows = true;
    // ABI 35 group 34 (ADR-0013 amendment of 2026-11-01): the Piper voice (profile kind 9, schedule class 3) speaks through
    // `get_voice` and `synthesize` (`piper_words`).
    capabilities.speech_synthesis = true;
    // ABI 43 group 40 (ADR-0013 amendment of 2026-11-04): several voice requests in one call, run side by side on the pool.
    capabilities.speech_batch = true;
    // ABI 36 group 35 (ADR-0064), completed inside the enqueue (`crate::async_step`): the step runs on the calling thread before
    // the enqueue returns and its rows wait in the ticket (`max_in_flight` 1). The CPU's step uses the very threads a host would
    // overlap its own work with, so a split between accepting and answering overlaps nothing; the group is declared so that every
    // backend answers the host's one driver, not for a speed-up.
    capabilities.async_step = true;
    // ABI 38 group 36 (TF-P02-104 slice 4, ADR-0065): `attach_tower` pairs the vision tower
    // (profile kind 10) with a `qwen35-hybrid`, whose prompt passes take the tower seat's rows in
    // place of the image pads and turn every row through the IMROPE rotary; any other text model
    // is refused by name (`text-without-images`).
    capabilities.tower_attachment = true;
    // ABI 41 group 38 (ADR-0067 step 3): a `qwen35-hybrid` seat is allocated at `acquire_seat` and freed at
    // `retire_seat`, the ledger charged with it; every other family keeps only the ids.
    capabilities.seat_lifecycle = true;
    // ABI 50: the one-budget pool (`WorkspacePolicyRepr::POOL_ONE_BUDGET`, `placement::pool_mode`) beside the two groups it
    // needs: the ids cost only their tables, the begin reserves no seat, and every seat (a decoder's and a Whisper seat, the
    // first included: the memory contract's C2.2) is a record of `P`, still charged to the load's ledger (`seat_lifecycle`);
    // a published hybrid snapshot page is a host copy under the host's snapshot budget, not a record of `P`;
    // `plan_working_set_bytes` under `pool-accounting` prices no seat, only the id-bound tables.
    capabilities.one_budget_pool = true;
    // ABI 42 group 39: the reason of the last refusal of the device, recorded where a resident word refuses (code and the reason text as detail).
    capabilities.refusal_reason = true;
    // ABI 66 group 46 (ADR-0013 amendment of 2026-11-22): the load's own disk directory, where the key/value disk tier of
    // plan role 21 makes its unnamed file (`kv_tier`, ADR-0069 B3 step 2); a directory that takes none is refused by name.
    capabilities.disk_directory = true;
    capabilities
}

/// The scopes this backend has confirmed.
///
/// `MemoryAndCopy` is confirmed for allocation, release and copies. Chapter 11.1 lists "queues and
/// events" under the same scope, and this backend implements them — but chapter 34 gates the
/// queues/events *group* on `MemoryAndCopy` **and** event capabilities, which
/// [`predicates_of`] reads as `async_copy || interop`. A synchronous backend satisfies the first
/// half of that scope and not the second half of that group. The disagreement between the two is
/// recorded in `evidence/TF-P02-028/abi-gaps.md` as an input to `TF-P02-011`; it is not resolved
/// here by declaring something this backend does not do.
#[must_use]
pub fn cpu_scopes() -> ConfirmedScopes {
    let mut scopes = ConfirmedScopes::new();
    scopes.confirm(ComplianceScope::MemoryAndCopy);
    // A profile reference this crate writes as a literal and that the canonical-name rule rejects
    // is a defect in this file, not a runtime condition. Leaving `CoreInference` unconfirmed makes
    // the executable group unadmitted, so registration refuses the backend rather than admitting
    // one whose declaration silently lost a scope.
    if let Ok(profile) = OperatorProfileRef::new(CPU_OPERATOR_PROFILE, CPU_OPERATOR_PROFILE_VERSION)
    {
        scopes.confirm(ComplianceScope::CoreInference(profile));
    }
    scopes
}

/// The access class this backend talks to its device through.
///
/// `Programmable`: the queues, events, memory and executable regions are the runtime's, not a
/// vendor graph compiler's. That is what keeps `ManagedGraphAdapter` false.
#[must_use]
pub const fn cpu_adapter_class() -> AdapterClass {
    AdapterClass::Programmable
}

/// What this backend can do with another path's memory and fences: nothing.
///
/// [`crate::executor::CpuBackend::import_external_memory`] refuses, no fence is imported, and no
/// peer is named. An entry here would be a peer relationship nobody negotiated — and it would also
/// flip `EventCapabilities` and `DistributedOrInterop` on, which is precisely why the list is a
/// declaration rather than an omission.
pub const CPU_INTEROP: &[InteropCapability] = &[];

/// The presence predicates this backend's declaration satisfies.
///
/// One call into the ABI's own rule. There is no second implementation of chapter 34's presence
/// column in this crate: an earlier one walked the group table looking for
/// `GroupPresence::WhenDeclared`, which silently skipped both compound rows and dropped
/// `MemoryAndCopy` out of the declaration the moment the memory row became a compound one.
#[must_use]
pub fn declared_predicates() -> PredicateSet {
    predicates_of(
        &cpu_capabilities(),
        &cpu_scopes(),
        &cpu_adapter_class(),
        CPU_INTEROP,
    )
}
