// =============================================================================
// File: capability.rs
// Description: What the NVIDIA plugin truthfully is, stated once as a capability declaration, and
//              the presence predicates the ABI's own rule reads off it.
// Example: capability::declared_predicates()
// =============================================================================

//! The source of the declaration is [`nvidia_capabilities`] — what this backend does — and never
//! the function tables: a declaration read off the tables would agree with them by construction
//! and leave the registry's check nothing to catch. The predicates come from
//! [`tenta_device::plugin::registry::predicates_of`], the ABI's own rule, called rather than copied.
//!
//! What this backend is today: memory and copy on one CUDA card per device entry, queues and
//! events over work that completes inside its own call, and the PCI address of the opened card.
//! No `CoreInference`: nothing here compiles or runs a region.
//!
//! **Limits.** The real limits are the card's ([`card_limits`]), and `alloc` enforces them. The
//! registration is made before any card is open, so the declaration is computed over
//! [`OPENED_CARD_FLOOR`] — the least any card this backend opens has, because `open_device`
//! refuses a card that reports no memory. `predicates_of` reads only whether the limits are
//! nonzero, so every card this backend serves declares the same predicates as the registration;
//! `every_card_with_memory_declares_the_registered_predicates` is the test that says so.

use crate::plugin::card::CardFacts;
use tenta_device::compliance::{ComplianceScope, ConfirmedScopes, OperatorProfileRef};
use tenta_device::descriptor::AdapterClass;
use tenta_device::interop::InteropCapability;
use tenta_device::plugin::registry::{PredicateSet, predicates_of};
use tenta_device::{DeviceCapabilities, DeviceLimits};

/// The least memory any card this backend opens has: one byte, because `open_device` refuses a
/// card that reports none. Not a size anything is allocated against.
pub(crate) const OPENED_CARD_FLOOR: DeviceLimits = DeviceLimits {
    total_memory_bytes: 1,
    max_allocation_bytes: 1,
    max_workgroup_size: 0,
    max_queue_depth: 0,
};

/// One card's limits: its total memory, which is also the largest single allocation this backend
/// asks the driver for (CUDA reports no smaller per-allocation bound).
///
/// No workgroup size and a queue depth of zero: no kernel crosses this boundary yet, and every
/// submission is answered before `submit` returns.
pub(crate) const fn card_limits(facts: &CardFacts) -> DeviceLimits {
    DeviceLimits {
        total_memory_bytes: facts.total_memory,
        max_allocation_bytes: facts.total_memory,
        max_workgroup_size: 0,
        max_queue_depth: 0,
    }
}

/// Everything this backend declares, under `limits`.
///
/// Built from [`DeviceCapabilities::minimal`], which states every field at its refusing value, and
/// moved upwards only where this crate does the thing:
///
/// - `opened_device_identity`: `NvidiaBackend::opened_device_identity` answers the PCI address the
///   driver reported for the opened card.
///
/// Deliberately **not** set: `async_copy` (every copy is synchronized before it answers, see
/// `plugin::card`), `peer_access` (the copy word pairs allocations of one device only), attempt
/// recovery, state binding, encoding, tiering, batch mutation, placement and every model group.
pub(crate) fn nvidia_capabilities(limits: DeviceLimits) -> DeviceCapabilities {
    let mut capabilities = DeviceCapabilities::minimal();
    capabilities.limits = limits;
    capabilities.opened_device_identity = true;
    capabilities.placement_capabilities = true;
    // The model groups (TF-P02-105): a sealed model's resident arena read into the engine, the seats of a workspace
    // over one shared paged pool, the batched decode and the serving-support words.
    capabilities.model_artifact_load = true;
    capabilities.model_execution_state = true;
    capabilities.serving_support = true;
    capabilities.model_step_rows = true;
    // ABI 78 group 50: the host's side rows of a step (the n-gram table's rows of a qwen4-exp model, schedule class 5);
    // every other model's engine refuses them, and the host stages them only for a model that reads them.
    capabilities.step_side_rows = true;
    // ABI 79: a side-reading model's chained round enqueued before its tokens are known, its side rows staged behind it
    // (the Stream engine, on a card whose stream waits on a host word; elsewhere a round is given its tokens).
    capabilities.side_rows_behind = true;
    // Prefix handles over the shared pool and the recurrent snapshots that make them a hit for a hybrid seat.
    capabilities.speculative_verify = true;
    capabilities.speculative_draft = true;
    capabilities.cache_sharing = true;
    // ABI 73 (ADR-0013 amendment of 2026-12-05 on handles at their own end): a Gemma 4 seat of ring lanes shares each
    // lane from its head, so its handle attaches only at its end, as AMD's. It means something only beside
    // `cache_sharing`, and the host takes the end rule only for a model whose layers name a window: on this backend
    // Gemma 4 alone (one card, never a tensor group), so every other model keeps its tree of blocks.
    capabilities.prefix_at_own_end = true;
    capabilities.recurrent_snapshots = true;
    capabilities.seat_lifecycle = true;
    // ABI 50: the pool kind `POOL_ONE_BUDGET` and the plan role `pool-accounting` (the engine's one-budget mode on a card)
    capabilities.one_budget_pool = true;
    // ABI 42 group 39 (ADR-0013 amendment of 2026-11-04): `get_refusal_reason` answers the closed code and the
    // sentence of the last refusal on the device (`plugin::reason`). Offered with `refusal_reason_table`.
    capabilities.refusal_reason = true;
    // A model run as a tensor group of 2 or 4 cards of this process (`plugin::span`, `plugin::composition`): the
    // span word, each rank's placement and ledger, the measured links and the composition. Group 23's layer span
    // answers the qwen4-exp stream alone; group 27 (members across processes) stays absent.
    capabilities.device_span = true;
    // ABI 56: a span's working set priced stage by stage (`plan_stage_working_set`, the qwen4-exp stream)
    capabilities.stage_working_set = true;
    capabilities.tensor_span = true;
    capabilities.tensor_composition = true;
    capabilities.prefix_transfer = true;
    capabilities.batched_prefill = true;
    // ABI 72 group 48 (the ADR-0013 amendments of 2026-12-04 and 2026-12-08): one seat's consecutive prompt chunks in one
    // word. The Stream engine (schedule class 5) joins them into wide passes of up to 2,048 rows on the pass scratch record
    // of `P`, every chunk's rows the bits of its own passes; every other engine runs them as its chunks' own
    // `prefill_rows` calls, the same answers.
    capabilities.prompt_chunk_run = true;
    // ADR-0043: the ABI 17 encode group (the Qwen3 encoder: output 1, the last hidden state, and output 2, the logits at
    // named ids; the mean pooling of ABI 19 is not declared).
    capabilities.model_encode = true;
    // ABI 19: the mean over every position of the normalised hidden states (Nemotron, EmbeddingGemma).
    capabilities.model_encode_mean = true;
    // ABI 68: the first position's hidden row, laid out by the post-norm encoder alone (`crate::post_norm`); every other
    // model answers the code UNSUPPORTED before any work.
    capabilities.model_encode_first = true;
    capabilities.compute_precision = true;
    // ABI 31 group 32 (ADR-0060): the speech encoder's product kept in the seat (`crate::whisper`, `plugin::speech`); a model
    // with no cross-attention answers the region as none.
    capabilities.speech_window = true;
    // ABI 32 group 33 (ADR-0063): a decode step or a deciding prompt chunk answers the greedy pick of its row, made on
    // the card for a card and for the ranks of a tensor group, and no row.
    capabilities.greedy_rows = true;
    capabilities.greedy_verify = true;
    // ABI 45 group 42 (ADR-0013 amendment of 2026-11-10): a step or a verify run answers its sampled pick
    // (`SampledPickRepr::of_row`), drawn on the card by `sampled_pick_f32` for the engine of one card.
    capabilities.sampled_rows = true;
    // ABI 46: a verify run judges its drafted tokens by rejection sampling (`SpeculativePickRepr::of_row`), on the card by
    // `speculative_pick_f32` for Muse Glimmer and over the rows read elsewhere, and Muse Glimmer's drafter answers drawn drafts.
    capabilities.speculative_sampling = true;
    // ABI 71: a record's soft-cap (Gemma 4's 30) is applied to its row before the pick, on the card by
    // `sampled_soft_cap_f32` ahead of `sampled_pick_f32` (`tenta-soft-cap` v2, bit for bit) and on the host by `SampledPickRepr::of_row` where an engine draws none there.
    capabilities.sampled_soft_cap = true;
    // ABI 18 group 21 (ADR-0045, TF-P02-080 NV-2): an `onnx-graph` v1 load run on the card by the graph kernels.
    capabilities.tensor_graph = true;
    // ABI 67 group 47: a graph call is queued on its seats' streams and collected later.
    capabilities.tensor_graph_async = true;
    // ABI 39 group 37: several loads of one graph file hold one weights span (ADR-0013 amendment of 2026-11-01).
    capabilities.shared_graph_weights = true;
    // ABI 35 group 34 (ADR-0013 amendment of 2026-11-01, TF-P02-082): a sealed `piper-vits` voice speaks phoneme ids
    // (`crate::piper`, `plugin::voice`), held to the independent CPU voice on the card.
    capabilities.speech_synthesis = true;
    // ABI 87 group 51 (ADR-0013 amendment of 2026-12-17, ADR-0071): a sealed VoxCPM2 speaks a patch a row through
    // `get_speech_patches`, `encode_reference`, `prefill_speech` and `step_speech_rows`, its seats' keys and values blocks
    // of the pool and its stream state a record of `P` (`crate::voxcpm2`, `plugin::speech_patches`).
    capabilities.speech_patches = true;
    // ABI 36 group 35 (ADR-0064): `enqueue_step_rows` leaves a decode round of the dense and the mixed engine of one card
    // on its stream (one ticket on the executable; group 41 below allows two); every other engine runs the word inside the enqueue.
    capabilities.async_step = true;
    // ABI 44 group 41: `enqueue_step_greedy` queues a greedy decode round of the dense and the mixed engine of one card behind
    // the previous one, the second reading its tokens from the first's picks on the card (`max_in_flight` 2, per seat 2); a
    // model whose engine cannot leave a step on the card answers every enqueue `BUSY`.
    capabilities.chained_greedy = true;
    // ABI 70: `enqueue_step_picks` draws a chained round's sampled picks on the card (`sampled_pick_f32` behind the round's
    // head) on every engine of one card and over NemoChonk Nano's stages; any other span and a group answer the record that
    // latches a model's drawn rounds off.
    capabilities.chained_sampled = true;
    // ABI 38 group 36 (ADR-0065, ADR-0013 amendment of 2026-11-01 on tower attachment): `attach_tower` pairs a vision tower
    // (profile kind 10) with a Qwen 3.5-family text model on one card or a tensor group, seat for seat.
    capabilities.tower_attachment = true;
    // ABI 49 group 43 (ADR-0013 amendment of 2026-11-14 on seat images): a seat's context (its blocks, the recurrent state
    // at its end) read out in windows straight from the card and written back into a seat standing at the range's start,
    // for the dense, the hybrid and the stream engine of one card; every other engine answers a miss.
    capabilities.seat_image = true;
    // ABI 53 group 38 `pin_seat`: a pinned seat's blocks spill into the host store only when no unpinned seat's can
    capabilities.seat_pin = true;
    // ABI 56 group 38 `spill_seat`: a seat's oldest blocks spilled into the host store on the host's word, through the
    // shared room road (`SeatPool::spill_seat_on_word`)
    capabilities.seat_spill = true;
    // ABI 59 group 28 `spill_prefix`: a cached prefix's card blocks spilled into the host store on the host's word, as a
    // job on the card's copy queue (`SeatPool::start_prefix_spill`)
    capabilities.prefix_spill = true;
    // ABI 54 group 44 (ADR-0069 step 3): prefix and seat images moved between the card and registered host regions by
    // the card's transfer stream, over the shared book (`tenta_pool_runtime::transfer`); one card a model, dense,
    // hybrid and stream engines (a tensor group, a tower, an encoder or a speech model answers by name)
    capabilities.prefix_transfer_async = true;
    // ABI 66 group 46: a load's own disk directory, set before its first write (`Models::set_disk_directory`); the
    // key/value disk tier below a host store makes its unnamed file there (plan role 21, ADR-0069's amendment of
    // 2026-11-23). It grants nothing: no file is made until a load's plan names the role, which is not listed yet.
    capabilities.disk_directory = true;
    capabilities
}

/// Whether this backend declares the ABI 18 tensor graph group (ADR-0045), read off its declaration without opening a
/// card: the host refuses a graph model by name on a backend that does not.
#[must_use]
pub fn serves_tensor_graphs() -> bool {
    nvidia_capabilities(OPENED_CARD_FLOOR).tensor_graph
}

/// The scopes this backend confirms: `MemoryAndCopy`, and nothing above it.
pub(crate) fn nvidia_scopes() -> ConfirmedScopes {
    let mut scopes = ConfirmedScopes::new();
    scopes.confirm(ComplianceScope::MemoryAndCopy);
    // The executable group as the AMD and Apple backends implement it: the region is the resident model's step,
    // compiled from no artifact, under the `llm-decoder` operator profile.
    if let Ok(profile) =
        OperatorProfileRef::new(NVIDIA_OPERATOR_PROFILE, NVIDIA_OPERATOR_PROFILE_VERSION)
    {
        scopes.confirm(ComplianceScope::CoreInference(profile));
    }
    scopes
}

/// The operator profile the executable group is confirmed under.
pub(crate) const NVIDIA_OPERATOR_PROFILE: &str = "llm-decoder";
/// Its version.
pub(crate) const NVIDIA_OPERATOR_PROFILE_VERSION: u32 = 1;

/// The access class: the runtime's own queues, events and memory, not a vendor graph compiler.
const fn nvidia_adapter_class() -> AdapterClass {
    AdapterClass::Programmable
}

/// Another path's memory and fences: none. `import_external_memory` refuses.
const NVIDIA_INTEROP: &[InteropCapability] = &[];

/// The presence predicates a declaration under `limits` satisfies.
pub(crate) fn predicates_for(limits: DeviceLimits) -> PredicateSet {
    predicates_of(
        &nvidia_capabilities(limits),
        &nvidia_scopes(),
        &nvidia_adapter_class(),
        NVIDIA_INTEROP,
    )
}

/// The presence predicates this backend registers with.
#[must_use]
pub fn declared_predicates() -> PredicateSet {
    predicates_for(OPENED_CARD_FLOOR)
}
