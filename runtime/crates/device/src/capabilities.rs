// =============================================================================
// File: capabilities.rs
// Description: What one adapter declares it can do, as disjoint groups, plus the queries that
//              answer "no" to anything nobody declared.
// Example: capabilities.require_data_type(&fp8)?
// =============================================================================

use crate::concurrency::{BatchMutationCapabilities, ExecutionConcurrencyCapabilities};
use crate::error::DeviceResult;
use crate::isolation::ExecutionIsolationCapabilities;
use crate::memory::SharedMemoryCapabilities;
use crate::naming::canonical_ref;
use crate::state::{
    AttemptRecoveryCapabilities, StateBindingCapabilities, StateEncodingCapabilities,
    StateTierCapabilities,
};
use tenta_core_types::{CapabilityId, CapabilitySet, PhysicalDeviceId, Supported};

canonical_ref!(
    MatrixIsa,
    "A matrix instruction set an adapter implements, such as `wmma` at a given generation."
);
canonical_ref!(VectorIsa, "A vector instruction set an adapter implements.");

/// The shapes an adapter can execute without compiling every case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShapeCapabilities {
    pub dynamic_shapes: bool,
    pub ragged_sequences: bool,
    pub max_rank: u32,
}

impl ShapeCapabilities {
    #[must_use]
    pub const fn static_only(max_rank: u32) -> Self {
        Self {
            dynamic_shapes: false,
            ragged_sequences: false,
            max_rank,
        }
    }
}

/// Direct access between two pieces of hardware.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PeerAccessCapabilities {
    pub peer_access: bool,
    /// The hardware this device can reach directly. Empty means none, which is what an undeclared
    /// peer capability means; nothing here is inferred from being on the same bus.
    pub peers: Vec<PhysicalDeviceId>,
    pub peer_atomics: bool,
}

impl PeerAccessCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            peer_access: false,
            peers: Vec::new(),
            peer_atomics: false,
        }
    }
}

/// Remote direct memory access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RdmaCapabilities {
    pub memory_registration: bool,
    pub device_direct: bool,
    pub max_registered_bytes: u64,
}

impl RdmaCapabilities {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            memory_registration: false,
            device_direct: false,
            max_registered_bytes: 0,
        }
    }
}

/// The hard numbers a planner budgets against.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceLimits {
    pub total_memory_bytes: u64,
    pub max_allocation_bytes: u64,
    pub max_workgroup_size: u32,
    pub max_queue_depth: u32,
}

impl DeviceLimits {
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            total_memory_bytes: 0,
            max_allocation_bytes: 0,
            max_workgroup_size: 0,
            max_queue_depth: 0,
        }
    }
}

/// Everything one adapter declares, in groups that do not overlap.
///
/// The groups are disjoint on purpose. Concurrency lives in exactly one of them — there is no
/// second flag here and no separate `continuous_batching`, which is derived by
/// [`DeviceCapabilities::claims_continuous_batching`] — isolation is a separate security contract
/// rather than a concurrency detail, and the memory properties that get collapsed into "unified
/// memory" are one group, stated once for every device including NPU paths.
///
/// Nothing here is an execution path. A declaration is what the verifier checks and what the
/// planner may then ask about; it is not permission to run, and a capability nobody declared reads
/// as "no" through [`DeviceCapabilities::require_data_type`] and
/// [`DeviceCapabilities::require_extension`] rather than as an absence somebody might interpret.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceCapabilities {
    pub data_types: CapabilitySet,
    pub matrix_isa: Vec<MatrixIsa>,
    pub vector_isa: Vec<VectorIsa>,
    pub subgroup_sizes: Vec<u32>,
    pub async_copy: bool,
    pub graph_execution: bool,
    pub peer_access: PeerAccessCapabilities,
    pub rdma: RdmaCapabilities,
    pub shape_support: ShapeCapabilities,
    pub shared_memory: SharedMemoryCapabilities,
    pub state_binding: StateBindingCapabilities,
    pub state_encoding: StateEncodingCapabilities,
    pub state_tiering: StateTierCapabilities,
    pub execution_isolation: ExecutionIsolationCapabilities,
    pub execution_concurrency: ExecutionConcurrencyCapabilities,
    pub batch_mutation: BatchMutationCapabilities,
    pub attempt_recovery: AttemptRecoveryCapabilities,
    /// Whether this adapter exposes the optional model-artifact loading group.
    pub model_artifact_load: bool,
    /// Whether this adapter exposes the optional opened-device identity group.
    pub opened_device_identity: bool,
    /// Whether this adapter owns live seat, pool and prefix state for a model it has loaded, and
    /// therefore exposes the optional model-execution-state group (ADR-0034 Stage 2).
    pub model_execution_state: bool,
    /// Whether this adapter answers the serving-support words (the prefix-store budget, the
    /// placement ledger and a seat's last step occupancy) for the models it holds (ADR-0037).
    pub serving_support: bool,
    /// **ADR-0038: the adapter answers a decode step into rows the caller owns.**
    ///
    /// Group 17. Declared beside `model_artifact_load` and `model_execution_state`, never alone:
    /// the word names a seat context those two groups mint, and it runs the step group 15 runs.
    pub model_step_rows: bool,
    /// **ADR-0039: the adapter answers the placement figures of a device it has opened.**
    ///
    /// Group 18: the free and total bytes of each memory tier, the allocation granule, the
    /// alignment, the driver's headroom, what a block of a key and value pool costs, and the
    /// working set an engine opens for a model shape — all answerable before any load. Descriptive;
    /// it grants and reserves nothing.
    pub placement_capabilities: bool,
    /// **ADR-0040: the adapter streams weights its card and host tiers cannot hold from a spill
    /// file on a disk the host names.**
    ///
    /// Group 19, declared beside `model_artifact_load`: what a streaming window costs in host
    /// memory for a model shape and what of a manifest's arena never streams, the ceilings and the
    /// directory a host sets on a load before its first write, and the bytes a loaded model streams.
    /// The host keeps the policy; the backend reports its own cost.
    pub weight_streaming: bool,
    /// **ADR-0043: the adapter answers a non-generating forward pass into rows the caller owns.**
    ///
    /// Group 20, declared beside `model_artifact_load` and `model_execution_state`, never alone:
    /// the word names a seat context those two groups mint. A backend that cannot encode yet
    /// declares it false and offers no function, rather than answering something it did not
    /// compute.
    pub model_encode: bool,
    /// **ABI 19: the encode word answers mean pooling** (`ENCODE_OUTPUT_MEAN_HIDDEN`, the ADR-0043
    /// amendment of 2026-10-06): the average over every position of the final hidden state. Meaningful
    /// only beside `model_encode`; a backend that has no such reduction declares it false and refuses
    /// the code, rather than answering the last position's state in its place.
    pub model_encode_mean: bool,
    /// **ABI 68: the encode word answers the first position** (`ENCODE_OUTPUT_FIRST_HIDDEN`, the ADR-0013 amendment
    /// of 2026-12-01): a sequence classifier's input. Meaningful only beside `model_encode`; a backend that has not
    /// laid it out declares it false and refuses the code.
    pub model_encode_first: bool,
    /// **ADR-0045: the adapter loads tensor graphs and runs them on caller-owned tensors.**
    ///
    /// Group 21, declared beside `model_artifact_load`: a graph is loaded through group 13 and
    /// run on a slot of its own workspace. A backend with no graph executor declares it false and
    /// offers no function.
    pub tensor_graph: bool,
    /// **ABI 20: the adapter verifies several proposed tokens on a live seat in one call** and
    /// commits a prefix of them (group 22, the ADR-0038 amendment of 2026-10-13). Declared beside
    /// `model_artifact_load` and `model_execution_state`, never alone. A backend whose rows would
    /// not equal its single steps' bit for bit declares it false and offers no function.
    pub speculative_verify: bool,
    /// **ABI 20: the adapter also drafts the proposals from a drafter model it holds.** Meaningful
    /// only beside `speculative_verify`; it makes `attach_drafter` and `draft` mandatory.
    pub speculative_draft: bool,
    /// **ABI 21: the adapter splits one model by layer range across several devices it has open**
    /// (group 23, the ADR-0013 amendment of 2026-10-14). Declared beside `model_artifact_load` and
    /// `model_execution_state`, never alone. A backend that cannot run one model's layers on
    /// several of its devices declares it false and offers no function.
    pub device_span: bool,
    /// **ABI 22: the adapter computes a model under a compute-precision plan the host requests**
    /// (group 24, ADR-0050). Declared beside `model_artifact_load` and `model_execution_state`. A
    /// backend that computes only the model's own arithmetic declares it false and offers no
    /// function; a host then refuses a required lossy role before the load.
    pub compute_precision: bool,
    /// **ABI 23: the adapter runs one model as a tensor-parallel group of several devices it has
    /// open** (group 25, the ADR-0013 amendment of 2026-10-22). Declared beside
    /// `model_artifact_load`, `model_execution_state` and `device_span`, never alone. A backend whose
    /// engines run no tensor group declares it false and offers no function.
    pub tensor_span: bool,
    /// **ABI 24: the adapter answers what a sealed model is composed as** (group 26, the ADR-0013
    /// amendment of 2026-10-22 on the tensor composition). Declared beside `tensor_span` and the
    /// predicates it needs, never alone.
    pub tensor_composition: bool,
    /// **ABI 25: the adapter runs some ranks of a tensor group composed across plugin instances**
    /// (group 27, ADR-0049 slice S24-13). Declared beside `tensor_composition` and the predicates
    /// it needs, never alone.
    pub tensor_exchange: bool,
    /// **ABI 26: the adapter shares prompt-written prefix blocks between seats** (group 28,
    /// ADR-0052): reference-counted prefix handles published from one seat and attached to another.
    /// Declared beside `model_artifact_load` and `model_execution_state`, never alone.
    pub cache_sharing: bool,
    /// **ABI 27: the adapter snapshots a seat's recurrent state with a prefix handle** (group 29,
    /// ADR-0053): a seat that folds a recurrence publishes its state and window at the handle's
    /// positions into a host page, and an attached seat stands there with them. Declared beside
    /// `cache_sharing` and the predicates it needs, never alone.
    pub recurrent_snapshots: bool,
    /// **ABI 28: the adapter moves a prefix handle's transfer image out and in** (group 30,
    /// ADR-0054): a published handle's key/value bytes and recurrent snapshot read out in windows,
    /// and an image written into an empty seat. Declared beside `cache_sharing` and the predicates
    /// it needs, never alone.
    pub prefix_transfer: bool,
    /// **ABI 30: the adapter runs prompt chunks of several seats in one call** (group 31,
    /// ADR-0058): each chunk bit for bit what the ordinary prefill of that chunk on that seat
    /// computes, whatever else the call carries. Declared beside the model execution state
    /// predicates, never alone.
    pub batched_prefill: bool,
    /// **ABI 31: the adapter encodes speech feature windows and decodes against the product**
    /// (group 32, ADR-0060): `encode_features` keeps a window's cross keys and values in the seat,
    /// and the seat's decode and prompt words attend to them. Declared beside the model execution
    /// state predicates, never alone.
    pub speech_window: bool,
    /// **ABI 32: the adapter answers a flagged entry's greedy pick in place of its logits row**
    /// (group 33, ADR-0063): `step_greedy` and `prefill_greedy` are `step_rows` and `prefill_rows`
    /// with a flag an entry, every row and pick bit for bit the ordinary word's and that row's
    /// scan. Declared beside the model execution state predicates, never alone.
    pub greedy_rows: bool,
    /// **ABI 35: the adapter synthesises speech from phoneme ids with a loaded voice** (group 34):
    /// `get_voice` and `synthesize`. Declared beside `model-artifact-load`; a voice owns no seat.
    pub speech_synthesis: bool,
    /// **ABI 36: the adapter accepts a batched step or a speech window under a ticket and answers
    /// it later** (group 35, ADR-0064): `enqueue_step_rows`, `enqueue_encode_features`,
    /// `poll_step` and `collect_step`. Declared beside the model execution state.
    pub async_step: bool,
    /// **ABI 38: the adapter pairs a vision tower model with a text model, slot for slot** (group
    /// 36, ADR-0065): `attach_tower`. Declared beside the model execution state and
    /// `speech_window`.
    pub tower_attachment: bool,
    /// **ABI 39: several loads of one graph file hold one weights span** (group 37, ADR-0013
    /// amendment of 2026-11-01): `share_graph_weights`. Declared beside `tensor_graph`.
    pub shared_graph_weights: bool,
    /// **ABI 41: seats are taken from the workspace's pools on demand** (group 38, ADR-0013
    /// amendment of 2026-11-03, ADR-0067): `acquire_seat`, `retire_seat`, `get_seat_capacity`.
    /// Declared beside the model execution state; absent means every seat is provisioned at load.
    pub seat_lifecycle: bool,
    /// **ABI 42: the backend says why it refused** (group 39, ADR-0013 amendment of 2026-11-04):
    /// `get_refusal_reason`, a closed code and a bounded detail text for the last refusal on a device.
    pub refusal_reason: bool,
    /// **ABI 43: several voice requests in one call** (group 40, ADR-0013 amendment of 2026-11-04 on the speech batch): `synthesize_rows`, every row bit for bit the
    /// single `synthesize`'s answer. Declared only beside `speech_synthesis`.
    pub speech_batch: bool,
    /// **ABI 44: chained greedy steps** (group 41, ADR-0013 amendment of 2026-11-06): `enqueue_step_greedy` and
    /// `collect_step_greedy`. Declared only beside `async_step` and `greedy_rows`.
    pub chained_greedy: bool,
    /// **ABI 70: chained sampled picks** (group 41's `enqueue_step_picks` and `collect_step_picks`, ADR-0013 amendment
    /// of 2026-12-04): a chained step answering its greedy or its sampled pick. Declared only beside `chained_greedy`
    /// and `sampled_rows`; a worker-hosted plugin declares it absent.
    pub chained_sampled: bool,
    /// **ABI 71: the soft-cap in the device's picks** (ADR-0013 amendment of 2026-12-04 on the sampled soft-cap): a
    /// sampled or speculative pick under a soft-cap above zero reads its row through `tenta_numerics::tenta_soft_cap`.
    /// Declared only beside `sampled_rows`.
    pub sampled_soft_cap: bool,
    /// **ABI 72: one seat's consecutive prompt chunks in one word** (`prefill_chunk_run`, group 48, ADR-0013 amendment of
    /// 2026-12-04 on the prompt chunk run). Declared only beside `batched_prefill`; a worker-hosted plugin declares it
    /// absent.
    pub prompt_chunk_run: bool,
    /// **ABI 76: regions the backend lends the host** (`lend_region`, group 49, ADR-0013 amendment of 2026-12-08 on lent
    /// regions). Declared only beside `prefix_transfer_async`; a worker-hosted plugin declares it absent.
    pub region_lending: bool,
    /// **ABI 78: the host's side rows of a step** (`stage_side_rows`, group 50, ADR-0013 amendment of 2026-12-08 on step
    /// side rows). Declared only beside `model_step_rows`, by a backend that serves schedule class 5.
    pub step_side_rows: bool,
    /// **ABI 79: a side-reading model's chained step enqueued before its token is known** (`stage_side_rows_behind`,
    /// group 50, ADR-0013 amendment of 2026-12-10 on side rows behind a step in flight). Declared only beside
    /// `step_side_rows` and `chained_greedy`; a worker-hosted plugin declares it absent.
    pub side_rows_behind: bool,
    /// **ABI 87: a seated speech model streamed a patch at a time** (group 51 `SpeechPatches`, ADR-0013 amendment of
    /// 2026-12-17 on speech patches). Declared only beside `model_artifact_load`, `model_execution_state` and
    /// `seat_lifecycle`, where the backend computes every word for the loaded model.
    pub speech_patches: bool,
    /// **ABI 73: a prefix handle attaches only at its own end** (ADR-0013 amendment of 2026-12-05 on handles at their
    /// own end): the device holds a windowed lane as a ring, and a handle keeps of it the blocks its end reads. Declared
    /// only beside `cache_sharing`.
    pub prefix_at_own_end: bool,
    /// **ABI 45: sampled picks in place of logits rows** (group 42, ADR-0013 amendment of
    /// 2026-11-10): `step_sampled` and `verify_sampled`, a step or a verify run answering its row,
    /// its greedy pick or its sampled pick. Declared only beside `greedy_rows` and `greedy_verify`.
    pub sampled_rows: bool,
    /// **ABI 46: speculative rejection sampling** (group 42's `verify_speculative` and
    /// `draft_sampled`, ADR-0013 amendment of 2026-11-10 on speculative sampling). Declared only beside `sampled_rows`,
    /// `speculative_verify` and `speculative_draft`.
    pub speculative_sampling: bool,
    /// **ABI 47: weights placed by unit** (group 19's `plan_unit_tiers`, `set_unit_homes` and
    /// `get_unit_tiers`, ADR-0068). Declared only beside `weight_streaming`.
    pub unit_tiers: bool,
    /// **ABI 49: seat images** (group 43, ADR-0013 amendment of 2026-11-14 on seat images):
    /// `export_seat`, `import_seat` and `get_seat_image_limits`, a seat's context for a range of
    /// its positions moved out of the device and back in windows. Declared only beside
    /// `seat_lifecycle` and `prefix_transfer`.
    pub seat_image: bool,
    /// **ABI 50: the one-budget pool** (`WorkspacePolicyRepr::POOL_ONE_BUDGET`, ADR-0013 amendment of 2026-11-14 on the
    /// one-budget pool): the plugin takes one byte budget for everything a sequence holds and answers its working set
    /// without a slope in the seats. No new word. Declared only beside `seat_lifecycle`.
    pub one_budget_pool: bool,
    /// **ABI 53: a seat's pin** (`pin_seat`, ADR-0013 amendment of 2026-11-16 on the seat pin): a pinned seat's blocks move
    /// only when nothing unpinned can. Declared only beside `seat_lifecycle`.
    pub seat_pin: bool,
    /// **ABI 54: asynchronous prefix transfers** (group 44, ADR-0013 amendment of 2026-11-17): a tier move enqueued, polled and
    /// collected. Declared only beside `prefix_transfer`; a worker-hosted plugin declares it absent.
    pub prefix_transfer_async: bool,
    /// **ABI 56: a seat's blocks spilled on the host's word** (`spill_seat`, ADR-0013 amendment of 2026-11-17 on the seat
    /// spill and the stage working set): for another account's shortfall on the card's one budget. Declared only beside
    /// `seat_lifecycle` and `one_budget_pool`.
    pub seat_spill: bool,
    /// **ABI 56: a span's working set priced stage by stage** (`plan_stage_working_set`). Declared only beside
    /// `device_span` and `compute_precision`.
    pub stage_working_set: bool,
    /// **ABI 59: a cached prefix's blocks spilled on the host's word** (`spill_prefix`, ADR-0013 amendment of 2026-11-18
    /// on the prefix spill): the blocks no seat maps moved into the model's host store, asynchronously. Declared only
    /// beside `cache_sharing` and `one_budget_pool`.
    pub prefix_spill: bool,
    /// **ABI 66: the load's own disk directory** (`set_disk_directory`, group 46, ADR-0013 amendment of 2026-11-22 on the
    /// disk directory): where the backend makes a load's own unnamed disk files (the key/value disk tier's, plan role
    /// `kv-disk-store`). Declared only beside `model_artifact_load`.
    pub disk_directory: bool,
    /// **ABI 67: two graph calls in flight** (`enqueue_graph`, `poll_graph`, `collect_graph`, group 47, ADR-0013 amendment
    /// of 2026-12-01 on graph calls in flight). Declared only beside `tensor_graph` and `model_artifact_load`.
    pub tensor_graph_async: bool,
    /// **ABI 33: `verify_greedy` also answers a verify pass's flagged runs as greedy picks** in
    /// place of their rows (group 33's third word): `verify_rows` with a flag a run, every pick the
    /// scan of the row `verify_rows` would answer. Declared only beside `greedy_rows` and
    /// `speculative_verify`.
    pub greedy_verify: bool,
    /// Vendor extensions, named generatively so the core never grows an enum arm per backend.
    pub extensions: CapabilitySet,
    pub limits: DeviceLimits,
}

impl DeviceCapabilities {
    /// The declaration of an adapter that has confirmed nothing beyond existing.
    ///
    /// Every field is stated at its refusing value. This is the base a discovery pass narrows
    /// *upwards* from by confirming things, never the base something falls back to.
    #[must_use]
    pub fn minimal() -> Self {
        Self {
            data_types: CapabilitySet::new(),
            matrix_isa: Vec::new(),
            vector_isa: Vec::new(),
            subgroup_sizes: Vec::new(),
            async_copy: false,
            graph_execution: false,
            peer_access: PeerAccessCapabilities::none(),
            rdma: RdmaCapabilities::none(),
            shape_support: ShapeCapabilities::static_only(0),
            shared_memory: SharedMemoryCapabilities::none(),
            state_binding: StateBindingCapabilities::none(),
            state_encoding: StateEncodingCapabilities::none(),
            state_tiering: StateTierCapabilities::none(),
            execution_isolation: ExecutionIsolationCapabilities::single_context(),
            execution_concurrency: ExecutionConcurrencyCapabilities::serial(),
            batch_mutation: BatchMutationCapabilities::none(),
            attempt_recovery: AttemptRecoveryCapabilities::none(),
            model_artifact_load: false,
            opened_device_identity: false,
            model_execution_state: false,
            serving_support: false,
            model_step_rows: false,
            placement_capabilities: false,
            weight_streaming: false,
            model_encode: false,
            model_encode_mean: false,
            model_encode_first: false,
            tensor_graph: false,
            speculative_verify: false,
            speculative_draft: false,
            device_span: false,
            compute_precision: false,
            tensor_span: false,
            tensor_composition: false,
            tensor_exchange: false,
            cache_sharing: false,
            recurrent_snapshots: false,
            prefix_transfer: false,
            batched_prefill: false,
            speech_window: false,
            greedy_rows: false,
            speech_synthesis: false,
            async_step: false,
            tower_attachment: false,
            shared_graph_weights: false,
            seat_lifecycle: false,
            refusal_reason: false,
            speech_batch: false,
            chained_greedy: false,
            chained_sampled: false,
            sampled_soft_cap: false,
            prompt_chunk_run: false,
            region_lending: false,
            step_side_rows: false,
            side_rows_behind: false,
            speech_patches: false,
            prefix_at_own_end: false,
            sampled_rows: false,
            speculative_sampling: false,
            unit_tiers: false,
            seat_image: false,
            one_budget_pool: false,
            seat_pin: false,
            prefix_transfer_async: false,
            seat_spill: false,
            stage_working_set: false,
            prefix_spill: false,
            disk_directory: false,
            tensor_graph_async: false,
            greedy_verify: false,
            extensions: CapabilitySet::new(),
            limits: DeviceLimits::zero(),
        }
    }

    /// Whether this declaration amounts to continuous batching.
    ///
    /// **Derived, never declared.** An earlier draft carried a `continuous_batching` flag beside
    /// `execution_concurrency`, which made it the second source of truth about concurrency that
    /// this crate reserves a whole profile namespace against — and a serial device with one request
    /// slot could claim it and verify clean. Requests joining and leaving a batch that is already
    /// running *is* dynamic batching with room for more than one slot; there is nothing left for a
    /// flag to say.
    #[must_use]
    pub fn claims_continuous_batching(&self) -> bool {
        self.execution_concurrency.dynamic_batching
            && *self.execution_concurrency.request_slots.end() > 1
    }

    /// Whether this exact data type, at this exact version, was declared.
    pub fn require_data_type(&self, data_type: &CapabilityId) -> Supported<()> {
        self.data_types.require(data_type)
    }

    /// Whether this vendor extension was declared. Undeclared is "no", with a reason attached.
    pub fn require_extension(&self, extension: &CapabilityId) -> Supported<()> {
        self.extensions.require(extension)
    }

    /// Whether the adapter declared this matrix ISA.
    #[must_use]
    pub fn has_matrix_isa(&self, isa: &MatrixIsa) -> bool {
        self.matrix_isa.contains(isa)
    }

    /// Whether the adapter declared this vector ISA. Undeclared is "no".
    #[must_use]
    pub fn has_vector_isa(&self, isa: &VectorIsa) -> bool {
        self.vector_isa.contains(isa)
    }

    /// Whether a kernel may be built for this subgroup width.
    ///
    /// An adapter that declared no widths answers "no" to every one of them rather than "any": a
    /// planner reading an empty list as "unconstrained" would emit a wave64 kernel for hardware
    /// that never said it had one.
    #[must_use]
    pub fn supports_subgroup_size(&self, size: u32) -> bool {
        self.subgroup_sizes.contains(&size)
    }

    /// Whether a tensor of this rank is within what the adapter declared.
    ///
    /// Rank zero is not a rank, and a declaration whose `max_rank` is zero supports nothing —
    /// which is what `minimal()` states.
    #[must_use]
    pub const fn supports_rank(&self, rank: u32) -> bool {
        rank > 0 && rank <= self.shape_support.max_rank
    }

    /// A convenience for building a data-type capability identity in the right namespace.
    pub fn data_type_capability(name: &str, version: u32) -> DeviceResult<CapabilityId> {
        Ok(CapabilityId::new("data-type", name, version)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_core_types::UnsupportedReason;

    #[test]
    fn an_undeclared_capability_answers_no() {
        let mut capabilities = DeviceCapabilities::minimal();
        let fp8 = DeviceCapabilities::data_type_capability("fp8-e4m3", 1).expect("canonical");
        let fp4 = DeviceCapabilities::data_type_capability("nvfp4", 1).expect("canonical");
        capabilities.data_types.declare(fp8.clone());

        assert_eq!(capabilities.require_data_type(&fp8), Ok(()));
        assert_eq!(
            capabilities
                .require_data_type(&fp4)
                .expect_err("nobody declared nvfp4")
                .reason(),
            &UnsupportedReason::NotDeclared
        );

        // The minimal declaration is the refusing one, not an empty one that means "unknown".
        let nothing = DeviceCapabilities::minimal();
        assert_eq!(
            nothing
                .require_data_type(&fp8)
                .expect_err("declared nothing")
                .reason(),
            &UnsupportedReason::NotDeclared
        );
        assert!(!nothing.async_copy);
        assert!(!nothing.graph_execution);
        assert!(nothing.execution_concurrency.is_serial());
        assert!(!nothing.claims_continuous_batching());
    }

    #[test]
    fn continuous_batching_is_read_off_the_one_concurrency_group() {
        use crate::concurrency::ExecutionConcurrencyCapabilities;

        // A serial device cannot claim it, because there is no field left to claim it with.
        let serial = DeviceCapabilities::minimal();
        assert!(!serial.claims_continuous_batching());

        // Dynamic batching with room for one slot is not continuous batching either — and the
        // verifier refuses that declaration outright as self-contradictory.
        let cramped = DeviceCapabilities {
            execution_concurrency: ExecutionConcurrencyCapabilities {
                dynamic_batching: true,
                ..ExecutionConcurrencyCapabilities::serial()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(!cramped.claims_continuous_batching());

        let batched = DeviceCapabilities {
            execution_concurrency: ExecutionConcurrencyCapabilities {
                request_slots: 1..=64,
                dynamic_batching: true,
                ..ExecutionConcurrencyCapabilities::serial()
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(batched.claims_continuous_batching());
    }

    #[test]
    fn a_matrix_isa_of_another_version_is_another_isa() {
        let mut capabilities = DeviceCapabilities::minimal();
        capabilities
            .matrix_isa
            .push(MatrixIsa::new("wmma", 1).expect("canonical"));
        assert!(capabilities.has_matrix_isa(&MatrixIsa::new("wmma", 1).expect("canonical")));
        assert!(!capabilities.has_matrix_isa(&MatrixIsa::new("wmma", 2).expect("canonical")));
    }

    #[test]
    fn a_shape_isa_or_subgroup_nobody_declared_answers_no() {
        // These three fields were written by constructors and read by nothing anywhere in the
        // workspace, which is the "declarative structure nobody verifies" this card names as its
        // top risk. They are readable now, and an empty declaration answers "no" rather than
        // "unconstrained".
        let nothing = DeviceCapabilities::minimal();
        assert!(!nothing.supports_subgroup_size(32));
        assert!(!nothing.supports_subgroup_size(64));
        assert!(!nothing.has_vector_isa(&VectorIsa::new("rdna4", 1).expect("canonical")));
        assert!(!nothing.supports_rank(1));

        let declared = DeviceCapabilities {
            subgroup_sizes: vec![32],
            vector_isa: vec![VectorIsa::new("rdna4", 1).expect("canonical")],
            shape_support: ShapeCapabilities {
                dynamic_shapes: true,
                ragged_sequences: false,
                max_rank: 4,
            },
            ..DeviceCapabilities::minimal()
        };
        assert!(declared.supports_subgroup_size(32));
        assert!(!declared.supports_subgroup_size(64));
        assert!(declared.has_vector_isa(&VectorIsa::new("rdna4", 1).expect("canonical")));
        assert!(!declared.has_vector_isa(&VectorIsa::new("rdna4", 2).expect("canonical")));
        assert!(declared.supports_rank(4));
        assert!(!declared.supports_rank(5));
        // Rank zero is not a rank.
        assert!(!declared.supports_rank(0));
    }
}
