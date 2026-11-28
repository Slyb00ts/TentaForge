// =============================================================================
// File: tests.rs
// Description: One test per rule of the card, each written to fail when the rule is broken. The
//              race tests declare their repetition count in the source and assert a final state.
// Example: cargo test -p tenta-executor
// =============================================================================

use super::*;
use crate::runtime::ExecutionEffect;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Barrier, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tenta_core_types::{
    ContentHash, DeviceId, MemorySpaceId, PlanEpoch, RequestId, SchemaId, StateVersion,
    StepCommitAnchor,
};
use tenta_device::state::{
    AlignmentRequirement, StateAccessOperation, StateEncodingPhase, StateEncodingProfilePattern,
    StateKernelAccessProfile, StateLayoutClass,
};
use tenta_device::{ExecutionConcurrencyCapabilities, QueueKind};
use tenta_ir::{
    ErrorContractRef, FusionBoundary, Materialization, ModelOutputTransformPipeline,
    NumericalLineageRoot, OpId, RegionId, StateKind, StateSlot, TargetDialect,
};
use tenta_memory::{BufferId, EventId, RepresentationGeneration, RepresentationId};
use tenta_plan::constraint::{StateEncodingProfileRef, StateRepresentationConstraint};
use tenta_plan::fingerprint::{
    ModelBundleId, OwnedByLineage, StateTranscodeGraphVersion, StatefulVariantFingerprint,
    StatefulVariantFingerprintDraft,
};
use tenta_plan::variant::{
    PartitioningPlan, PlacementPlan, PlanRegion, PlanVariantDraft, TransferTopology,
};
use tenta_plan::{
    CostUnits, ExecutionPlan, NumericalLineage, PlanBuilder, RegionCost, ShapeClassSpecialization,
};
use tenta_quant::{
    ElementType, ErrorTolerance, ExecutionMode, FloatType, RegisteredSemanticId, SemanticName,
    SemanticNamespace, SemanticVersion, ShapeClassId,
};
use tenta_telemetry::TraceStage;
use tenta_tensor::shape_class::DimClass;
use tenta_tensor::{AccessMode, PaddingPolicy, Shape, ShapeClass, ShapeClassSpecVersion};

// ---- fixture ------------------------------------------------------------------------------------

fn hash(tag: &str) -> ContentHash {
    let domain = SchemaId::new("tf-p02-009-fixture", 1).expect("canonical schema name");
    let mut hasher = Sha256::new();
    hasher.update(tag.as_bytes());
    ContentHash::new(domain, hasher.finalize().into())
}

fn semantic(name: &str) -> RegisteredSemanticId {
    RegisteredSemanticId::new(
        SemanticNamespace::new("fixture").expect("canonical namespace"),
        SemanticName::new(name).expect("canonical name"),
        SemanticVersion::new(1),
        hash("semantic-schema"),
    )
}

fn profile_ref(name: &str) -> StateEncodingProfileRef {
    StateEncodingProfileRef::new(
        StateEncodingProfilePattern::new(name, 1).expect("canonical pattern"),
        hash(&format!("{name}/body")),
        StateEncodingProfilePattern::new("kv-schema", 1).expect("canonical pattern"),
        hash("kv-schema/body"),
    )
}

fn access_profile() -> StateKernelAccessProfile {
    StateKernelAccessProfile {
        operation: StateAccessOperation::Append,
        encoding: StateEncodingProfilePattern::new("kv-in-use", 1).expect("canonical pattern"),
        phase: StateEncodingPhase::InUse,
        layout: StateLayoutClass::Paged,
        alignment: AlignmentRequirement(256),
        mutable_access: true,
    }
}

fn lineage() -> NumericalLineage {
    NumericalLineage::exact(
        NumericalLineageRoot::new(hash("lineage-root")),
        ErrorContractRef::new(hash("error-contract")),
    )
}

fn fingerprint() -> StatefulVariantFingerprint {
    StatefulVariantFingerprint::new(
        StatefulVariantFingerprintDraft {
            model_bundle_id: ModelBundleId::new("fixture-model").expect("canonical bundle id"),
            model_bundle_version: 1,
            model_bundle_hash: hash("bundle"),
            state_schema: hash("state-schema"),
            encoding_policy: hash("encoding-policy"),
            encoding_profile_refs: BTreeSet::from([profile_ref("kv-at-rest")]),
            resolved_encoding_map_root: hash("encoding-map-root"),
            numerical_lineage_root: OwnedByLineage,
            error_contract: OwnedByLineage,
            state_transcode_graph_version: StateTranscodeGraphVersion::new(1),
            kernel_access_profiles: vec![access_profile()],
            position_spec: Vec::new(),
            attention_spec: Vec::new(),
            routing_spec: None,
            sequence_spec: None,
            output_spec: ModelOutputTransformPipeline {
                stages: Vec::new(),
                ordering_version: None,
            },
        },
        &lineage(),
    )
}

fn shape_class() -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new("decode").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![DimClass::Exact(1), DimClass::Exact(1)],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn batch_shape_class() -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new("batch").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![DimClass::Exact(1)],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn constraint() -> StateRepresentationConstraint {
    StateRepresentationConstraint::new(
        StateSlot::new(1),
        StateKind::KvCache,
        AccessMode::ReadWrite,
        BTreeSet::from([profile_ref("kv-at-rest")]),
        BTreeSet::from([StateLayoutClass::Paged]),
        BTreeSet::from([StateEncodingPhase::InUse]),
        ErrorTolerance::Exact,
    )
    .expect("a well-formed constraint")
}

/// A plan at a chosen epoch. Nothing about it matters here except the epoch it will be checked
/// against; this crate's business with a plan is invariant 26 and nothing else.
fn plan_at(epoch: PlanEpoch) -> ExecutionPlan {
    let draft = PlanVariantDraft {
        fingerprint: fingerprint(),
        source_graph_hash: hash("graph"),
        lowered_graph_hash: hash("lowered"),
        target: TargetDialect::CpuVector,
        execution_mode: ExecutionMode::Deterministic,
        element_type: ElementType::Float(FloatType::new(semantic("fp32"))),
        shape_class: ShapeClassSpecialization::new(&shape_class(), &Shape::new(vec![1, 1]))
            .expect("within the class"),
        batch_class: ShapeClassSpecialization::new(&batch_shape_class(), &Shape::new(vec![1]))
            .expect("within the class"),
        regions: vec![
            PlanRegion::new(
                RegionId::new(0),
                BTreeSet::from([OpId::new(0)]),
                FusionBoundary::Fusable,
                Materialization::Cache,
            )
            .expect("a well-formed region"),
        ],
        region_costs: vec![RegionCost::of_compute(CostUnits::new(1))],
        selected_kernels: BTreeMap::from([(RegionId::new(0), semantic("kernel"))]),
        placement: PlacementPlan::new(BTreeMap::from([(RegionId::new(0), device(1))]))
            .expect("a well-formed placement"),
        partitioning: PartitioningPlan::unsharded(),
        transfers: TransferTopology::none(),
    };
    let variant = PlanBuilder::new()
        .with_state_constraint(constraint())
        .expect("one constraint per slot")
        .build(draft, &lineage())
        .expect("a well-formed variant");
    ExecutionPlan::model_scoped(variant, epoch)
}

// ---- test backends ------------------------------------------------------------------------------

#[derive(Debug, Default)]
struct BackendLog {
    dispatches: Vec<SubmissionIntentId>,
    fences: Vec<(EdgeClass, FenceSide, FenceKind)>,
    syncs: u32,
}

/// A backend that records what it was asked to do and holds the signal until a test completes it.
///
/// It stands in for the vendor path this crate must never depend on. Two of them with different
/// visibility models are what makes the fence rule falsifiable.
struct TestBackend {
    device: DeviceId,
    contract_version: u32,
    concurrency: ExecutionConcurrencyCapabilities,
    visibility: MemoryVisibilityModel,
    recovery: Option<AttemptRecoveryCapabilities>,
    log: Arc<Mutex<BackendLog>>,
    signals: Arc<Mutex<Vec<CompletionSignal>>>,
    auto_complete: bool,
    /// How many of the next dispatch calls refuse. A test-side stand-in for a backend that
    /// returns Err from its own hot path.
    fail_dispatches: Arc<Mutex<usize>>,
}

fn roomy_concurrency() -> ExecutionConcurrencyCapabilities {
    ExecutionConcurrencyCapabilities {
        request_slots: 1..=1,
        ragged_batching: false,
        dynamic_batching: false,
        max_contexts: 1,
        max_queues: 4,
        max_in_flight: 8,
        concurrent_graphs: false,
        preemption: tenta_device::PreemptionCapabilities::none(),
    }
}

fn coherent_model() -> MemoryVisibilityModel {
    MemoryVisibilityModel::coherent()
}

fn model_with(edge: EdgeClass, requirement: FenceRequirement) -> MemoryVisibilityModel {
    let mut requirements = BTreeMap::new();
    for class in EdgeClass::ALL {
        requirements.insert(class, FenceRequirement::none());
    }
    requirements.insert(edge, requirement);
    MemoryVisibilityModel::declare(requirements).expect("every class is stated")
}

impl TestBackend {
    fn new(device: u64) -> Self {
        Self {
            device: DeviceId::new(device).expect("nonzero device"),
            contract_version: EXECUTION_CONTRACT_VERSION,
            concurrency: roomy_concurrency(),
            visibility: coherent_model(),
            recovery: None,
            log: Arc::new(Mutex::new(BackendLog::default())),
            signals: Arc::new(Mutex::new(Vec::new())),
            auto_complete: false,
            fail_dispatches: Arc::new(Mutex::new(0)),
        }
    }

    /// Makes the next `count` dispatch calls return Err instead of taking the work.
    fn failing_dispatches(self, count: usize) -> Self {
        *self
            .fail_dispatches
            .lock()
            .expect("the dispatch-failure counter is not poisoned") = count;
        self
    }

    fn with_visibility(mut self, visibility: MemoryVisibilityModel) -> Self {
        self.visibility = visibility;
        self
    }

    fn with_concurrency(mut self, concurrency: ExecutionConcurrencyCapabilities) -> Self {
        self.concurrency = concurrency;
        self
    }

    fn with_contract_version(mut self, version: u32) -> Self {
        self.contract_version = version;
        self
    }

    fn with_recovery(mut self, recovery: AttemptRecoveryCapabilities) -> Self {
        self.recovery = Some(recovery);
        self
    }

    fn completing(mut self) -> Self {
        self.auto_complete = true;
        self
    }

    fn log(&self) -> Arc<Mutex<BackendLog>> {
        Arc::clone(&self.log)
    }

    fn signals(&self) -> Arc<Mutex<Vec<CompletionSignal>>> {
        Arc::clone(&self.signals)
    }
}

impl ExecutionBackend for TestBackend {
    fn device(&self) -> DeviceId {
        self.device
    }

    fn contract_version(&self) -> u32 {
        self.contract_version
    }

    fn concurrency(&self) -> &ExecutionConcurrencyCapabilities {
        &self.concurrency
    }

    fn visibility(&self) -> &MemoryVisibilityModel {
        &self.visibility
    }

    fn attempt_recovery(&self) -> Option<AttemptRecoveryCapabilities> {
        self.recovery.clone()
    }

    fn recovery_provider(&self) -> Option<&dyn BackendAttemptRecovery> {
        None
    }

    fn emit_fence(&self, edge: &MaterializedEdge, side: FenceSide) -> ExecutorResult<()> {
        let mut log = self.log.lock().expect("the log is not poisoned");
        for fence in edge.fences(side) {
            log.fences.push((edge.class(), side, *fence));
        }
        Ok(())
    }

    fn dispatch(&self, work: DispatchRequest, signal: CompletionSignal) -> ExecutorResult<()> {
        let outstanding = Arc::clone(&self.fail_dispatches);
        let mut outstanding = outstanding.lock().expect("not poisoned");
        if *outstanding > 0 {
            // The variant is a stand-in: what matters to the executor is that dispatch returned
            // Err after admission, and every Err from this channel must be treated alike.
            *outstanding -= 1;
            drop(outstanding);
            return Err(ExecutorRefusal::StatePoisoned);
        }
        drop(outstanding);
        self.log
            .lock()
            .expect("the log is not poisoned")
            .dispatches
            .push(work.intent());
        if self.auto_complete {
            signal.complete(BackendOutcome::Succeeded)?;
        } else {
            self.signals
                .lock()
                .expect("the signal list is not poisoned")
                .push(signal);
        }
        Ok(())
    }

    fn synchronize(&self) -> ExecutorResult<()> {
        self.log.lock().expect("the log is not poisoned").syncs += 1;
        Ok(())
    }
}

fn take_signal(signals: &Arc<Mutex<Vec<CompletionSignal>>>) -> CompletionSignal {
    signals
        .lock()
        .expect("the signal list is not poisoned")
        .pop()
        .expect("the backend was dispatched exactly one operation")
}

fn device(raw: u64) -> DeviceId {
    DeviceId::new(raw).expect("nonzero device")
}

fn queue(id: u64, ordinal: u32) -> ExecutionSite {
    ExecutionSite::Queue(QueueId::new(device(id), QueueKind::Compute, ordinal))
}

fn request(raw: u64) -> RequestId {
    RequestId::new(raw).expect("nonzero request")
}

fn operation(site: ExecutionSite) -> BackendOperation {
    BackendOperation::new(
        BackendOperationKind::ExecuteRegion,
        site,
        request(1),
        TraceStage::Decode,
    )
}

/// What a test holds on to when it drives one backend.
struct Harness {
    port: SubmissionPort,
    admin: Administration,
    plan: ExecutionPlan,
    log: Arc<Mutex<BackendLog>>,
    signals: Arc<Mutex<Vec<CompletionSignal>>>,
}

/// What a test holds on to for one of several backends.
struct Handles {
    log: Arc<Mutex<BackendLog>>,
    signals: Arc<Mutex<Vec<CompletionSignal>>>,
}

/// One runtime with one non-completing backend on device one and its queue registered.
fn one_backend() -> Harness {
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let backend = TestBackend::new(1);
    let log = backend.log();
    let signals = backend.signals();
    admin
        .register_backend(Arc::new(backend))
        .expect("a fresh device");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("a fresh queue");
    Harness {
        port,
        admin,
        plan: plan_at(epoch),
        log,
        signals,
    }
}

// ---- structure ----------------------------------------------------------------------------------

fn manifest() -> String {
    std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the crate can read its own manifest")
}

fn dependency_table(manifest: &str, table: &str) -> Vec<String> {
    let mut section = String::new();
    let mut found = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line.to_owned();
            continue;
        }
        if section == table
            && !line.is_empty()
            && !line.starts_with('#')
            && let Some((name, _)) = line.split_once('=')
        {
            // `sha2.workspace = true` names the dependency before the dot.
            let name = name.trim().split('.').next().unwrap_or_default();
            found.push(name.to_owned());
        }
    }
    found.sort();
    found
}

fn source_files() -> Vec<(String, String)> {
    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/src");
    let mut files = Vec::new();
    for entry in std::fs::read_dir(directory).expect("the source directory is readable") {
        let path = entry.expect("a readable entry").path();
        let name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or_default()
            .to_owned();
        if !name.ends_with(".rs") {
            continue;
        }
        let text = std::fs::read_to_string(&path).expect("a readable source file");
        files.push((name, text));
    }
    files.sort();
    files
}

/// The source with every comment line removed, which is what "the public surface" means here.
fn code_only(text: &str) -> String {
    text.lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

#[test]
fn executor_dependencies_match_whitelist() {
    // The whole set is compared, not a forbidden list, so a dependency nobody thought of fails too.
    //
    // `tenta-ir` moved from the dev list to this one in `TF-P02-017`: a `LogicalStateBinding` names
    // the `StateSlot` the graph declared, and a second identity for the same slot would be a second
    // thing to keep in step. `tenta-state` owns the association holder retained by each executable.
    let manifest = manifest();
    assert_eq!(
        dependency_table(&manifest, "[dependencies]"),
        vec![
            "sha2".to_owned(),
            "tenta-core-types".to_owned(),
            "tenta-device".to_owned(),
            "tenta-ir".to_owned(),
            "tenta-memory".to_owned(),
            "tenta-plan".to_owned(),
            "tenta-state".to_owned(),
            "tenta-telemetry".to_owned(),
            "tenta-tensor".to_owned(),
        ],
        "the dependency set of this crate is fixed; adding one is a decision, not a detail"
    );
    // The fixture needs the plan's own vocabulary to build one plan. Those two are test-only and
    // are still checked, because a backend reached through a dev-dependency is reached all the same.
    assert_eq!(
        dependency_table(&manifest, "[dev-dependencies]"),
        vec!["tenta-quant".to_owned()]
    );
    for table in [
        "[dependencies]",
        "[dev-dependencies]",
        "[build-dependencies]",
    ] {
        for name in dependency_table(&manifest, table) {
            assert!(
                !name.contains("backend") && name != "tenta-serving",
                "{name} is not admissible in {table}"
            );
        }
    }
    assert!(
        !manifest.contains("backends/"),
        "no path in this manifest may lead into a backend"
    );
}

#[test]
fn executor_has_no_vendor_types() {
    // Comments are stripped first: this checks the code, and the prose is allowed to say what the
    // code must not contain. `tests.rs` is excluded because it is where the list itself is written.
    const VENDOR: [&str; 12] = [
        "aql", "kfd", "doorbell", "gfx1201", "ioctl", "hsa", "amdgpu", "rocm", "cuda", "metal",
        "vulkan", "xdna",
    ];
    for (name, text) in source_files() {
        if name == "tests.rs" {
            continue;
        }
        let code = code_only(&text).to_lowercase();
        for token in VENDOR {
            assert!(
                !code.contains(token),
                "{name} contains the vendor token {token}"
            );
        }
    }
}

#[test]
fn device_sync_is_not_on_hot_path() {
    let files = source_files();
    let runtime = files
        .iter()
        .find(|(name, _)| name == "runtime.rs")
        .map(|(_, text)| code_only(text))
        .expect("runtime.rs exists");

    let port = block_of(&runtime, "impl SubmissionPort {");
    for forbidden in [
        "synchronize",
        "wait_idle",
        "device_idle",
        "administration",
        "publish_epoch",
        "invalidate_representation",
    ] {
        assert!(
            !port.contains(forbidden),
            "the submission port must not expose {forbidden}"
        );
    }
    let administration = block_of(&runtime, "impl Administration {");
    assert!(administration.contains("pub fn synchronize_device"));
    assert!(administration.contains("pub fn publish_epoch"));
}

/// The text of one brace-balanced block starting at `header`.
fn block_of(text: &str, header: &str) -> String {
    let start = text.find(header).expect("the block exists");
    let mut depth = 0i32;
    let mut end = start;
    for (offset, character) in text[start..].char_indices() {
        match character {
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    end = start + offset + 1;
                    break;
                }
            }
            _ => {}
        }
    }
    text[start..end].to_owned()
}

#[test]
fn operation_kind_list_matches_abi_constant() {
    // One list. The enum, the ABI table and the trait are compared against each other, so a variant
    // added to any one of them without the others fails here rather than at the plugin boundary.
    let files = source_files();
    let recovery = files
        .iter()
        .find(|(name, _)| name == "recovery.rs")
        .map(|(_, text)| code_only(text))
        .expect("recovery.rs exists");

    let kinds = variants_of(&recovery, "pub enum BackendOperationKind {");
    let table: Vec<String> = BACKEND_OPERATION_KINDS
        .iter()
        .map(|entry| entry.name().to_owned())
        .collect();
    assert_eq!(kinds, table, "the enum and the one table are one list");

    let levels = variants_of(&recovery, "pub enum AttemptRecoveryLevel {");
    let level_table: Vec<String> = RECOVERY_FUNCTIONS
        .iter()
        .map(|entry| entry.name().to_owned())
        .collect();
    assert_eq!(levels, level_table);

    // Every function any level requires exists on the trait, and the trait has no other.
    let trait_block = block_of(&recovery, "pub trait BackendAttemptRecovery: Send + Sync {");
    let mut declared: Vec<String> = trait_block
        .lines()
        .filter_map(|line| line.trim().strip_prefix("fn "))
        .filter_map(|line| line.split(['(', '<']).next())
        .map(str::to_owned)
        .collect();
    declared.sort();
    let mut required: Vec<String> = RECOVERY_FUNCTIONS
        .iter()
        .flat_map(|entry| {
            entry
                .required()
                .iter()
                .map(|function| function.name().to_owned())
        })
        .collect();
    required.sort();
    required.dedup();
    assert_eq!(declared, required);

    // And the strongest level requires the dedupe function while the weaker durable one does not.
    assert!(
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe
            .required_functions()
            .expect("a known level")
            .contains(&RecoveryFunction::DispatchDeduplicated)
    );
    assert!(
        !AttemptRecoveryLevel::DurableAttemptQuery
            .required_functions()
            .expect("a known level")
            .contains(&RecoveryFunction::DispatchDeduplicated)
    );
    assert!(
        AttemptRecoveryLevel::None
            .required_functions()
            .expect("a known level")
            .is_empty()
    );
}

fn variants_of(text: &str, header: &str) -> Vec<String> {
    block_of(text, header)
        .lines()
        .skip(1)
        .filter_map(|line| {
            let line = line.trim();
            if line.is_empty() || line == "}" || line.starts_with('#') {
                return None;
            }
            line.split(['(', ',', ' ', '{']).next().map(str::to_owned)
        })
        .filter(|name| !name.is_empty() && name != "}")
        .collect()
}

// ---- events and tickets -------------------------------------------------------------------------

#[test]
fn every_operation_returns_event() {
    // The value half: every operation kind, plus the release, yields a ticket naming an event the
    // executor knows. `Custom` is included, because a registered custom kind is an operation.
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let backend = TestBackend::new(1).completing();
    admin
        .register_backend(Arc::new(backend))
        .expect("a fresh device");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("a fresh queue");
    let plan = plan_at(epoch);

    let kinds = [
        BackendOperationKind::Submit,
        BackendOperationKind::Copy,
        BackendOperationKind::StateAppend,
        BackendOperationKind::StateImport,
        BackendOperationKind::ExecuteRegion,
        BackendOperationKind::Collective,
        BackendOperationKind::Custom(BackendOperationKindId::new(9).expect("nonzero")),
    ];
    assert_eq!(kinds.len(), BACKEND_OPERATION_KINDS.len());
    for kind in kinds {
        let ticket = port
            .submit(
                &plan,
                BackendOperation::new(kind, queue(1, 0), request(1), TraceStage::Decode),
            )
            .expect("the plan is at the published epoch");
        let event = port.event(ticket.completion()).expect("a known event");
        assert_eq!(event.id(), ticket.completion());
        assert!(event.status().expect("a readable status").is_settled());
    }

    let buffer = BufferId::new(1).expect("nonzero buffer");
    admin
        .register_buffer(buffer, MemorySpaceId::new(1).expect("nonzero space"), 4_096)
        .expect("a fresh buffer");
    let release = port
        .release_resource(buffer, request(1))
        .expect("an unleased buffer");
    assert!(
        port.event(release.completion())
            .expect("a known event")
            .status()
            .expect("a readable status")
            .is_settled(),
        "release is an operation and so it has an event"
    );

    // The structural half: nothing on the submission port creates work without handing back a
    // ticket. The two readers are named, so a third method has to be classified deliberately.
    let files = source_files();
    let runtime = files
        .iter()
        .find(|(name, _)| name == "runtime.rs")
        .map(|(_, text)| code_only(text))
        .expect("runtime.rs exists");
    let port_block = block_of(&runtime, "impl SubmissionPort {");
    let mut signatures: Vec<String> = Vec::new();
    let mut current = String::new();
    for line in port_block.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("pub fn ") {
            current = trimmed.to_owned();
        } else if !current.is_empty() {
            current.push(' ');
            current.push_str(trimmed);
        }
        if !current.is_empty() && current.contains('{') {
            signatures.push(current.clone());
            current.clear();
        }
    }
    assert_eq!(signatures.len(), 4, "four methods, and each is classified");
    for signature in &signatures {
        let creates_work =
            !signature.contains("pub fn event") && !signature.contains("pub fn request_failures");
        if creates_work {
            assert!(
                signature.contains("ExecutorResult<ExecutionTicket>"),
                "{signature} creates work and must return a ticket"
            );
        }
    }
}

#[test]
fn executor_runs_only_published_epoch() {
    let Harness {
        port,
        admin,
        plan: _plan,
        log,
        signals: _signals,
    } = one_backend();
    let published = admin.published_epoch().expect("a readable epoch");

    let stale = plan_at(PlanEpoch::from_raw(published.get() - 1));
    assert!(port.submit(&stale, operation(queue(1, 0))).is_err());
    let future = plan_at(PlanEpoch::from_raw(published.get() + 1));
    assert!(port.submit(&future, operation(queue(1, 0))).is_err());
    assert!(
        log.lock()
            .expect("the log is not poisoned")
            .dispatches
            .is_empty(),
        "neither reached a backend"
    );

    let current = plan_at(published);
    assert!(port.submit(&current, operation(queue(1, 0))).is_ok());
}

/// An authority that stands on exactly one commit.
///
/// The whole of what `tenta-request-runtime`'s real one does, reduced to the rule this crate can
/// state on its own: the head is one commit, and every other hash — including one that names a
/// commit that genuinely happened — is not the safe point being stood on.
#[derive(Debug)]
struct StandingOn(ContentHash);

impl CommittedSafePointAuthority for StandingOn {
    fn attest_committed_safe_point(&self, commit: &ContentHash) -> ExecutorResult<()> {
        if commit == &self.0 {
            return Ok(());
        }
        Err(ExecutorRefusal::SafePointNotCommitted {
            authority: self.description(),
            reason: "that is not the commit this head stands on".to_owned(),
        })
    }

    fn description(&self) -> String {
        "a test authority standing on one commit".to_owned()
    }
}

#[test]
fn epoch_publication_is_a_compare_and_set() {
    let Harness {
        port,
        admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let published = admin.published_epoch().expect("a readable epoch");
    let authority = StandingOn(hash("a committed safe point"));
    let safe_point = CommittedSafePointRef::attested_by(&authority, hash("a committed safe point"))
        .expect("the authority stands on it");

    // A change while work is held back is refused: held-back work is not a safe point.
    let first = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    let held = port
        .submit(&plan, operation(queue(1, 0)).after(first.completion()))
        .expect("admitted");
    let next = published.successor().expect("room in the counter");
    assert!(matches!(
        admin.publish_epoch(&safe_point, published, next),
        Err(ExecutorRefusal::PlanEpochChangeWithPendingWork { pending: 1 })
    ));
    take_signal(&signals)
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    let _ = held;

    // Two publishers advancing from one observation: the second is refused, not applied.
    admin
        .publish_epoch(&safe_point, published, next)
        .expect("the first wins");
    assert!(matches!(
        admin.publish_epoch(&safe_point, published, next),
        Err(ExecutorRefusal::EpochNotPublished { .. })
    ));

    // And the epoch does not go backwards. A binding invalidated by a plan change would otherwise
    // become valid again when the counter was set back to where it was.
    assert_eq!(
        admin.publish_epoch(&safe_point, next, published),
        Err(ExecutorRefusal::EpochNotPublished {
            published: next,
            submitted: published,
        })
    );
}

/// The second door to the plan epoch takes the same evidence as the first.
///
/// `BatchMutationProtocol::publish_epoch` returns a value and mutates nothing;
/// `Administration::publish_epoch` is the one that moves the epoch every submit is checked against,
/// and it took no safe point at all. The criterion about safe points was a criterion about the
/// other function.
#[test]
fn administration_publish_epoch_requires_an_attested_safe_point() {
    let Harness {
        port: _port,
        admin,
        plan: _plan,
        log: _log,
        signals: _signals,
    } = one_backend();
    let published = admin.published_epoch().expect("a readable epoch");
    let next = published.successor().expect("room in the counter");
    let authority = StandingOn(hash("a committed safe point"));

    // A reference a caller made with no commit to stand on: an all-zero digest. It is refused
    // before the authority is asked, because it is not a question about any store.
    assert_eq!(
        CommittedSafePointRef::attested_by(
            &authority,
            ContentHash::new(
                SchemaId::new("committed-safe-point", 1).expect("a schema"),
                [0_u8; 32],
            ),
        ),
        Err(ExecutorRefusal::SafePointNotAttested)
    );
    // And a hash the authority does not stand on. This is the one that used to pass: it is a
    // perfectly good digest, and before `TF-P02-045` both doors asked only whether it was non-zero.
    assert!(matches!(
        CommittedSafePointRef::attested_by(&authority, hash("some other commit")),
        Err(ExecutorRefusal::SafePointNotCommitted { .. })
    ));
    assert_eq!(
        admin.published_epoch().expect("a readable epoch"),
        published,
        "a refused attestation moved the epoch"
    );

    admin
        .publish_epoch(
            &CommittedSafePointRef::attested_by(&authority, hash("a committed safe point"))
                .expect("the authority stands on it"),
            published,
            next,
        )
        .expect("an attested safe point publishes");
}

#[test]
fn contract_version_mismatch_is_refused() {
    let (_port, admin) = ExecutionRuntime::open(PlanEpoch::initial());
    let backend = TestBackend::new(1).with_contract_version(EXECUTION_CONTRACT_VERSION + 1);
    assert_eq!(
        admin.register_backend(Arc::new(backend)),
        Err(ExecutorRefusal::ContractVersionMismatch {
            expected: EXECUTION_CONTRACT_VERSION,
            declared: EXECUTION_CONTRACT_VERSION + 1,
        })
    );
}

#[test]
fn declared_concurrency_is_enforced() {
    // `ExecutionConcurrencyCapabilities` is the only source of truth, and the executor reads the
    // limits off it. A declaration nothing enforces is a comment.
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let concurrency = ExecutionConcurrencyCapabilities {
        max_queues: 1,
        max_in_flight: 2,
        ..roomy_concurrency()
    };
    admin
        .register_backend(Arc::new(TestBackend::new(1).with_concurrency(concurrency)))
        .expect("a consistent declaration");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("the first queue");
    assert_eq!(
        admin.register_site(queue(1, 1), device(1)),
        Err(ExecutorRefusal::QueueLimitExceeded {
            device: device(1),
            declared: 1,
        })
    );

    let plan = plan_at(epoch);
    port.submit(&plan, operation(queue(1, 0))).expect("first");
    port.submit(&plan, operation(queue(1, 0))).expect("second");
    assert_eq!(
        port.submit(&plan, operation(queue(1, 0))).err(),
        Some(ExecutorRefusal::InFlightLimitExceeded {
            device: device(1),
            declared: 2,
            in_flight: 2,
        })
    );
    assert_eq!(admin.in_flight(device(1)), Ok(2));

    // A declaration that contradicts itself is refused rather than believed.
    let contradictory = ExecutionConcurrencyCapabilities {
        max_queues: 0,
        ..roomy_concurrency()
    };
    assert!(matches!(
        admin.register_backend(Arc::new(
            TestBackend::new(2).with_concurrency(contradictory)
        )),
        Err(ExecutorRefusal::ConcurrencyDeclarationInconsistent { .. })
    ));
}

#[test]
fn async_error_is_attributed_to_event() {
    let Harness {
        port,
        admin: _admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let ticket = port
        .submit(
            &plan,
            BackendOperation::new(
                BackendOperationKind::ExecuteRegion,
                queue(1, 0),
                request(7),
                TraceStage::Decode,
            ),
        )
        .expect("admitted");
    let error = BackendError::new(BackendErrorKind::Fault, 0x2b);
    take_signal(&signals)
        .complete(BackendOutcome::Failed(error))
        .expect("one completion");

    // On the event.
    let status = port
        .event(ticket.completion())
        .expect("a known event")
        .status()
        .expect("a readable status");
    let EventStatus::Settled(EventOutcome::Failed(failure)) = status else {
        panic!("the event carries the failure, not a log line: {status}");
    };
    assert_eq!(failure.event(), ticket.completion());
    assert_eq!(failure.error(), error);

    // And at the request.
    let failures = port.request_failures(request(7)).expect("a readable list");
    assert_eq!(failures.len(), 1);
    assert_eq!(failures.first().map(ExecutionFailure::error), Some(error));
    assert_eq!(
        failures.first().map(ExecutionFailure::stage),
        Some(TraceStage::Decode)
    );
    assert!(
        port.request_failures(request(8))
            .expect("a readable list")
            .is_empty(),
        "the failure belongs to one request"
    );
}

#[test]
fn cancellation_stops_new_work_only() {
    let Harness {
        port,
        admin,
        plan,
        log,
        signals,
    } = one_backend();

    // Cancelled before dispatch: the backend never sees it.
    let first = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    let held = port
        .submit(&plan, operation(queue(1, 0)).after(first.completion()))
        .expect("admitted");
    assert_eq!(
        held.cancellation().cancel(),
        Ok(CancellationEffect::PreventedDispatch)
    );
    take_signal(&signals)
        .complete(BackendOutcome::Succeeded)
        .expect("the first completes");
    assert_eq!(
        port.event(held.completion())
            .expect("a known event")
            .status(),
        Ok(EventStatus::Settled(EventOutcome::CancelledBeforeDispatch))
    );
    assert_eq!(
        log.lock()
            .expect("the log is not poisoned")
            .dispatches
            .len(),
        1,
        "the cancelled operation was never released to a backend"
    );

    // Cancelled after dispatch: nothing is interrupted and the outcome says so.
    let dispatched = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    assert_eq!(
        dispatched.cancellation().cancel(),
        Ok(CancellationEffect::WorkAlreadyDispatched)
    );
    take_signal(&signals)
        .complete(BackendOutcome::Succeeded)
        .expect("the work still finishes");
    let status = port
        .event(dispatched.completion())
        .expect("a known event")
        .status()
        .expect("a readable status");
    assert_eq!(
        status,
        EventStatus::Settled(EventOutcome::CompletedAfterCancellationRequest),
        "the ticket reaches completion and the outcome is not plain `Completed`"
    );
    let EventStatus::Settled(outcome) = status else {
        panic!("settled");
    };
    assert!(outcome.followed_cancellation());
    assert!(outcome.reached_backend());
    assert_eq!(
        log.lock()
            .expect("the log is not poisoned")
            .dispatches
            .len(),
        2
    );
    let _ = admin;
}

#[test]
fn dependency_cycle_is_refused() {
    let Harness {
        port,
        admin: _admin,
        plan,
        log: _log,
        signals: _signals,
    } = one_backend();
    let first = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    let second = port
        .submit(&plan, operation(queue(1, 0)).after(first.completion()))
        .expect("admitted");
    assert!(
        port.submit(
            &plan,
            operation(queue(1, 0))
                .after(second.completion())
                .after(first.completion())
        )
        .is_ok(),
        "two dependencies that do not close a cycle are an ordering, not a refusal"
    );

    // Depending on an event nobody opened is a refusal, not an ordering against nothing.
    assert!(matches!(
        port.submit(
            &plan,
            operation(queue(1, 0)).after(EventId::new(9_999).expect("nonzero"))
        ),
        Err(ExecutorRefusal::DependencyOnUnknownEvent { .. })
    ));
}

#[test]
fn a_refused_admission_closes_its_event_instead_of_stranding_it() {
    // The refusal fires after the admission's completion event already exists: the dependency
    // names an event nobody opened, so `materialize` refuses with the leases of this submission
    // already staged. Before the unwind existed, that call left the event open forever — a
    // completion nobody could ever settle — together with everything staging had taken.
    let Harness {
        port,
        admin: _admin,
        plan,
        log: _log,
        signals: _signals,
    } = one_backend();
    assert!(matches!(
        port.submit(
            &plan,
            operation(queue(1, 0)).after(EventId::new(9_999).expect("nonzero"))
        ),
        Err(ExecutorRefusal::DependencyOnUnknownEvent { .. })
    ));
    // The abandoned admission was the first event this runtime ever opened. It is terminal now,
    // and its outcome tells the truth: nothing about this work ever reached a backend.
    let abandoned = port
        .event(EventId::new(1).expect("nonzero"))
        .expect("the failed admission's event still answers for itself");
    let outcome = abandoned
        .wait(Some(Instant::now() + Duration::from_secs(5)))
        .expect("the abandoned event settles instead of blocking forever");
    assert!(
        matches!(outcome, EventOutcome::RefusedBeforeDispatch),
        "the abandoned event ended as {outcome:?}, not as a refusal before dispatch"
    );
    assert!(
        !outcome.reached_backend(),
        "work that was never dispatched must not claim to have reached the backend"
    );
    // The executor itself is unharmed: the next admission goes through and its event opens.
    port.submit(&plan, operation(queue(1, 0)))
        .expect("a refusal must not poison the next admission");
}

#[test]
fn a_failed_dispatch_settles_its_event_and_releases_the_device() {
    // One slot of in-flight work, and a backend whose first dispatch refuses. The refusal lands
    // after admission, after release, after the in-flight count went up — in `finish`, outside
    // the lock. Before the batch absorbed it, that Err dropped the completion signal unconsumed:
    // the event never settled, the device slot never came back, and every later submission to
    // this device was refused forever.
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let tight = ExecutionConcurrencyCapabilities {
        max_in_flight: 1,
        ..roomy_concurrency()
    };
    let backend = TestBackend::new(1)
        .with_concurrency(tight)
        .failing_dispatches(1);
    let log = backend.log();
    let signals = backend.signals();
    admin
        .register_backend(Arc::new(backend))
        .expect("a fresh device");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("a fresh queue");

    let ticket = port
        .submit(&plan_at(epoch), operation(queue(1, 0)))
        .expect("admission succeeds even though dispatch is about to refuse");
    let event = port
        .event(ticket.completion())
        .expect("the ticket names a real event");
    let outcome = event
        .wait(Some(Instant::now() + Duration::from_secs(5)))
        .expect("a refused dispatch settles its event instead of stranding it");
    assert!(
        matches!(outcome, EventOutcome::Failed(_)),
        "the dispatch failure reached the event as {outcome:?}"
    );
    assert_eq!(
        port.request_failures(request(1))
            .expect("failures are attributed")
            .len(),
        1,
        "the asynchronous failure is on the request's record"
    );
    // The device slot came back: the second submission is admitted and actually dispatched,
    // rather than refused by a counter the dead work never gave back.
    port.submit(&plan_at(epoch), operation(queue(1, 0)))
        .expect("the failed dispatch released the device");
    // A refused dispatch never took the work, so it never logged an intent; the second
    // submission's intent is the one dispatch on record, and its signal is parked with the
    // backend — proof the work itself arrived.
    assert_eq!(
        log.lock().expect("the log is not poisoned").dispatches,
        vec![crate::identity::SubmissionIntentId::new(2).expect("nonzero")]
    );
    assert_eq!(
        signals
            .lock()
            .expect("the signal list is not poisoned")
            .len(),
        1,
        "the retried submission is parked with the backend, waiting to complete"
    );
    let _ = admin;
    let _ = admin;
}

// ---- happens-before and fences ------------------------------------------------------------------

/// Two devices, each with its own declared visibility model and one queue.
fn two_backends(
    first: MemoryVisibilityModel,
    second: MemoryVisibilityModel,
) -> (
    SubmissionPort,
    Administration,
    ExecutionPlan,
    Handles,
    Handles,
) {
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let one = TestBackend::new(1).with_visibility(first);
    let two = TestBackend::new(2).with_visibility(second);
    let handles = (
        Handles {
            log: one.log(),
            signals: one.signals(),
        },
        Handles {
            log: two.log(),
            signals: two.signals(),
        },
    );
    admin.register_backend(Arc::new(one)).expect("device one");
    admin.register_backend(Arc::new(two)).expect("device two");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("queue on one");
    admin
        .register_site(queue(2, 0), device(2))
        .expect("queue on two");
    (port, admin, plan_at(epoch), handles.0, handles.1)
}

#[test]
fn fences_follow_declared_visibility_model() {
    let weak = model_with(
        EdgeClass::CrossDevice,
        FenceRequirement::new(vec![FenceKind::Release], vec![FenceKind::Acquire])
            .expect("no repeats"),
    );
    let strong = model_with(
        EdgeClass::CrossDevice,
        FenceRequirement::new(
            vec![FenceKind::SystemScopeRelease, FenceKind::CacheWriteback],
            vec![FenceKind::SystemScopeAcquire, FenceKind::CacheInvalidate],
        )
        .expect("no repeats"),
    );
    let (port, _admin, plan, weak_side, strong_side) = two_backends(weak.clone(), strong.clone());
    let (weak_log, weak_signals) = (weak_side.log, weak_side.signals);
    let strong_log = strong_side.log;

    let producer = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    take_signal(&weak_signals)
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    port.submit(&plan, operation(queue(2, 0)).after(producer.completion()))
        .expect("admitted");

    // The producing side emits what *its* model declares, and the consuming side what its own does.
    assert_eq!(
        weak_log.lock().expect("readable").fences,
        vec![(
            EdgeClass::CrossDevice,
            FenceSide::Produce,
            FenceKind::Release
        )]
    );
    assert_eq!(
        strong_log.lock().expect("readable").fences,
        vec![
            (
                EdgeClass::CrossDevice,
                FenceSide::Consume,
                FenceKind::SystemScopeAcquire
            ),
            (
                EdgeClass::CrossDevice,
                FenceSide::Consume,
                FenceKind::CacheInvalidate
            ),
        ]
    );

    // The same topology with the models the other way round gives the other sequences, so the
    // fences follow the declaration rather than the topology.
    let (port, _admin, plan, a_side, b_side) = two_backends(strong, weak);
    let (a_log, a_signals) = (a_side.log, a_side.signals);
    let b_log = b_side.log;
    let producer = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    take_signal(&a_signals)
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    port.submit(&plan, operation(queue(2, 0)).after(producer.completion()))
        .expect("admitted");
    assert_eq!(
        a_log.lock().expect("readable").fences,
        vec![
            (
                EdgeClass::CrossDevice,
                FenceSide::Produce,
                FenceKind::SystemScopeRelease
            ),
            (
                EdgeClass::CrossDevice,
                FenceSide::Produce,
                FenceKind::CacheWriteback
            ),
        ]
    );
    assert_eq!(
        b_log.lock().expect("readable").fences,
        vec![(
            EdgeClass::CrossDevice,
            FenceSide::Consume,
            FenceKind::Acquire
        )]
    );

    // And a backend that declares nothing gets nothing: the executor does not invent a fence for
    // an edge whose requirement is empty, and a same-queue edge here is exactly that.
    let (port, _admin, plan, side, _) = two_backends(coherent_model(), coherent_model());
    let (log, signals) = (side.log, side.signals);
    let first = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    take_signal(&signals)
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    port.submit(&plan, operation(queue(1, 0)).after(first.completion()))
        .expect("admitted");
    assert!(log.lock().expect("readable").fences.is_empty());
}

#[test]
fn visibility_model_must_cover_every_edge_class() {
    let mut requirements = BTreeMap::new();
    for class in EdgeClass::ALL {
        if class == EdgeClass::Transport {
            continue;
        }
        requirements.insert(class, FenceRequirement::none());
    }
    assert_eq!(
        MemoryVisibilityModel::declare(requirements),
        Err(ExecutorRefusal::VisibilityModelIncomplete {
            edge: EdgeClass::Transport
        })
    );
    // Every pair of sites classifies, and the classification has no wildcard arm.
    let transport = ExecutionSite::Transport(TransportLinkId::new(1).expect("nonzero"));
    assert_eq!(
        EdgeClass::classify(queue(1, 0), queue(1, 0)),
        EdgeClass::SameQueue
    );
    assert_eq!(
        EdgeClass::classify(queue(1, 0), queue(1, 1)),
        EdgeClass::CrossQueueSameDevice
    );
    assert_eq!(
        EdgeClass::classify(queue(1, 0), queue(2, 0)),
        EdgeClass::CrossDevice
    );
    assert_eq!(
        EdgeClass::classify(ExecutionSite::Host, queue(1, 0)),
        EdgeClass::HostToDevice
    );
    assert_eq!(
        EdgeClass::classify(queue(1, 0), ExecutionSite::Host),
        EdgeClass::DeviceToHost
    );
    assert_eq!(
        EdgeClass::classify(ExecutionSite::Host, ExecutionSite::Host),
        EdgeClass::HostLocal
    );
    assert_eq!(
        EdgeClass::classify(transport, queue(1, 0)),
        EdgeClass::Transport
    );
    assert_eq!(
        EdgeClass::classify(queue(1, 0), transport),
        EdgeClass::Transport
    );
}

// ---- race tests ---------------------------------------------------------------------------------
//
// Every one of them declares its repetition count here, starts its threads on a barrier and
// asserts a final state rather than the absence of a panic. The count is in the source because
// evidence without one is not evidence.

const RACE_ITERATIONS: usize = 1_000;

fn settled_index(effects: &[ExecutionEffect], event: EventId) -> Option<usize> {
    effects.iter().position(|effect| {
        matches!(effect, ExecutionEffect::EventSettled { event: settled, .. } if *settled == event)
    })
}

fn released_indices(effects: &[ExecutionEffect], buffer: BufferId) -> Vec<usize> {
    effects
        .iter()
        .enumerate()
        .filter(|(_, effect)| {
            matches!(effect, ExecutionEffect::BufferReleased { buffer: freed } if *freed == buffer)
        })
        .map(|(index, _)| index)
        .collect()
}

#[test]
fn buffer_outlives_last_use_event() {
    // One thread asks for the buffer to go away while another completes the event that protects
    // it. Whichever order the two land in, the buffer is freed exactly once and never before the
    // completion. One thousand runs.
    //
    // The ordering assertion here holds in both orders, so on its own it would also hold if the
    // race never happened. What proves the deferred path exists is
    // `release_under_a_live_lease_is_deferred` below, which takes it without a race; this test is
    // about what happens when the two land together.
    for _ in 0..RACE_ITERATIONS {
        let Harness {
            port,
            admin,
            plan,
            log: _log,
            signals,
        } = one_backend();
        let buffer = BufferId::new(1).expect("nonzero buffer");
        admin
            .register_buffer(buffer, MemorySpaceId::new(1).expect("nonzero space"), 4_096)
            .expect("a fresh buffer");
        let ticket = port
            .submit(
                &plan,
                operation(queue(1, 0)).using(buffer, AccessMode::ReadWrite),
            )
            .expect("admitted");
        let signal = take_signal(&signals);

        let barrier = Arc::new(Barrier::new(2));
        let releaser = {
            let port = port.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                port.release_resource(buffer, request(1))
            })
        };
        let completer = {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                signal.complete(BackendOutcome::Succeeded)
            })
        };
        releaser
            .join()
            .expect("no panic")
            .expect("a release ticket");
        completer.join().expect("no panic").expect("one completion");

        let effects = admin.effects().expect("readable");
        let released = released_indices(&effects, buffer);
        assert_eq!(released.len(), 1, "freed exactly once");
        let settled = settled_index(&effects, ticket.completion()).expect("the event settled");
        assert!(
            released.first().copied().unwrap_or_default() > settled,
            "the buffer was freed after the last event that protected it"
        );
    }
}

/// The deferred path, taken without a race.
///
/// The race tests above assert an *order*, and an order assertion holds whether or not the race
/// happened — so one of them cannot also be the proof that the lease held anything back. This test
/// is that proof: no threads, no scheduler, one lease, and a release that is answered with a ticket
/// whose event has not settled.
#[test]
fn release_under_a_live_lease_is_deferred() {
    let Harness {
        port,
        admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let buffer = BufferId::new(1).expect("nonzero buffer");
    admin
        .register_buffer(buffer, MemorySpaceId::new(1).expect("nonzero space"), 4_096)
        .expect("a fresh buffer");
    let ticket = port
        .submit(
            &plan,
            operation(queue(1, 0)).using(buffer, AccessMode::ReadWrite),
        )
        .expect("admitted");
    let signal = take_signal(&signals);

    // Asked for while the lease is live: the answer is a ticket, and the ticket is open.
    let release = port
        .release_resource(buffer, request(1))
        .expect("a release ticket");
    assert!(
        !port
            .event(release.completion())
            .expect("a known event")
            .status()
            .expect("readable")
            .is_settled(),
        "a release under a live lease settled immediately: nothing was deferred"
    );
    let effects = admin.effects().expect("readable");
    assert!(
        released_indices(&effects, buffer).is_empty(),
        "the buffer was freed while an event still protected it"
    );

    // The completion is what releases it, and it happens exactly once.
    signal
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    assert!(
        port.event(release.completion())
            .expect("a known event")
            .status()
            .expect("readable")
            .is_settled(),
        "the deferred release never settled"
    );
    let effects = admin.effects().expect("readable");
    let released = released_indices(&effects, buffer);
    assert_eq!(released.len(), 1, "freed exactly once");
    let settled = settled_index(&effects, ticket.completion()).expect("the event settled");
    assert!(released.first().copied().unwrap_or_default() > settled);
}

/// Cancelling a release that has already happened does not turn it into a prevention.
#[test]
fn a_deferred_release_that_came_due_is_not_reported_as_prevented() {
    let Harness {
        port,
        admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let buffer = BufferId::new(1).expect("nonzero buffer");
    admin
        .register_buffer(buffer, MemorySpaceId::new(1).expect("nonzero space"), 4_096)
        .expect("a fresh buffer");
    port.submit(
        &plan,
        operation(queue(1, 0)).using(buffer, AccessMode::ReadWrite),
    )
    .expect("admitted");
    let signal = take_signal(&signals);

    // The release is deferred behind the live lease, and then the request asks to cancel it.
    let release = port
        .release_resource(buffer, request(1))
        .expect("a release ticket");
    assert_eq!(
        release.cancellation().cancel().expect("readable"),
        CancellationEffect::WorkNotCancellable,
        "a release is not work that can be prevented; saying `PreventedDispatch` here would be a \
         promise the executor cannot keep"
    );

    // The lease goes, so the release happens.
    signal
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");

    let effects = admin.effects().expect("readable");
    assert_eq!(
        released_indices(&effects, buffer).len(),
        1,
        "the buffer was freed: the release happened"
    );
    let outcome = effects
        .iter()
        .find_map(|effect| match effect {
            ExecutionEffect::EventSettled { event, outcome } if *event == release.completion() => {
                Some(*outcome)
            }
            _ => None,
        })
        .expect("the release event settled");
    assert_ne!(
        outcome,
        EventOutcome::CancelledBeforeDispatch,
        "the release irrevocably happened and must not be reported as prevented"
    );
    assert_eq!(outcome, EventOutcome::CompletedAfterCancellationRequest);
    assert!(outcome.followed_cancellation());
}

/// The pin refusing, without a race, for the same reason as above.
#[test]
fn invalidation_under_a_live_pin_is_refused() {
    let representation = RepresentationId::new(1).expect("nonzero representation");
    let Harness {
        port,
        admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let ticket = port
        .submit(
            &plan,
            operation(queue(1, 0)).resolving(ResolvedRepresentation::new(
                representation,
                RepresentationGeneration::initial(),
                StateVersion::initial(),
            )),
        )
        .expect("admitted");
    let signal = take_signal(&signals);

    match admin.invalidate_representation(representation) {
        Err(ExecutorRefusal::RepresentationPinned { .. }) => {}
        other => panic!("a pinned representation was invalidated: {other:?}"),
    }

    signal
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    admin
        .invalidate_representation(representation)
        .expect("the pin is gone with the completion");

    let effects = admin.effects().expect("readable");
    let settled = settled_index(&effects, ticket.completion()).expect("the event settled");
    let invalidated = effects
        .iter()
        .position(|effect| {
            matches!(
                effect,
                ExecutionEffect::RepresentationInvalidated { representation: id }
                    if *id == representation
            )
        })
        .expect("the invalidation landed");
    assert!(invalidated > settled);
}

#[test]
fn release_deferred_under_active_lease() {
    // Two threads ask for the same buffer while a third completes the only event protecting it.
    // The release is deferred and then happens exactly once, and both release tickets settle.
    for _ in 0..RACE_ITERATIONS {
        let Harness {
            port,
            admin,
            plan,
            log: _log,
            signals,
        } = one_backend();
        let buffer = BufferId::new(1).expect("nonzero buffer");
        admin
            .register_buffer(buffer, MemorySpaceId::new(1).expect("nonzero space"), 4_096)
            .expect("a fresh buffer");
        let ticket = port
            .submit(
                &plan,
                operation(queue(1, 0)).using(buffer, AccessMode::ReadWrite),
            )
            .expect("admitted");
        let signal = take_signal(&signals);

        let barrier = Arc::new(Barrier::new(3));
        let mut releasers = Vec::new();
        for _ in 0..2 {
            let port = port.clone();
            let barrier = Arc::clone(&barrier);
            releasers.push(thread::spawn(move || {
                barrier.wait();
                port.release_resource(buffer, request(1))
            }));
        }
        let completer = {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                signal.complete(BackendOutcome::Succeeded)
            })
        };
        let answers: Vec<_> = releasers
            .into_iter()
            .map(|handle| handle.join().expect("no panic"))
            .collect();
        completer.join().expect("no panic").expect("one completion");

        let effects = admin.effects().expect("readable");
        assert_eq!(
            released_indices(&effects, buffer).len(),
            1,
            "the deferred release happened exactly once"
        );
        assert!(settled_index(&effects, ticket.completion()).is_some());
        let mut issued = 0usize;
        for answer in answers {
            match answer {
                Ok(release) => {
                    issued += 1;
                    assert!(
                        port.event(release.completion())
                            .expect("a known event")
                            .status()
                            .expect("readable")
                            .is_settled(),
                        "every release ticket that was issued reaches completion"
                    );
                }
                // The other thread got there first and the buffer is already gone. A second
                // release is refused rather than answered `Ok`, because an `Ok` that meant
                // "already freed" is indistinguishable from one that meant "freed by you".
                Err(refusal) => assert_eq!(
                    refusal,
                    ExecutorRefusal::Memory(tenta_memory::MemoryRefusal::Unknown {
                        subject: tenta_memory::Subject::Buffer(buffer)
                    })
                ),
            }
        }
        assert!(issued >= 1, "at least one release was issued");
    }
}

#[test]
fn state_read_lease_pinned_until_completion() {
    // One thread tries to invalidate the representation while another completes the ticket that
    // resolved it. Every attempt before completion is refused, and the invalidation that lands is
    // after the completion in the effect log.
    let representation = RepresentationId::new(1).expect("nonzero representation");
    // A run in which the completion wins the race outright never sees a refusal, so this test
    // cannot be the one that proves the pin refuses anything — that is
    // `invalidation_under_a_live_pin_is_refused`, which takes the case without a race. Here the
    // question is the order the two land in.
    for _ in 0..RACE_ITERATIONS {
        let Harness {
            port,
            admin,
            plan,
            log: _log,
            signals,
        } = one_backend();
        let ticket = port
            .submit(
                &plan,
                operation(queue(1, 0)).resolving(ResolvedRepresentation::new(
                    representation,
                    RepresentationGeneration::initial(),
                    StateVersion::initial(),
                )),
            )
            .expect("admitted");
        assert_eq!(ticket.state_read_leases().len(), 1);
        let signal = take_signal(&signals);

        let barrier = Arc::new(Barrier::new(2));
        let invalidator = {
            let admin = admin.clone();
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                let mut refusals = 0usize;
                loop {
                    match admin.invalidate_representation(representation) {
                        Ok(()) => return refusals,
                        Err(ExecutorRefusal::RepresentationPinned { .. }) => {
                            refusals += 1;
                            std::hint::spin_loop();
                        }
                        Err(other) => panic!("unexpected refusal: {other}"),
                    }
                }
            })
        };
        let completer = {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                signal.complete(BackendOutcome::Succeeded)
            })
        };
        invalidator.join().expect("no panic");
        completer.join().expect("no panic").expect("one completion");

        let effects = admin.effects().expect("readable");
        let settled = settled_index(&effects, ticket.completion()).expect("the event settled");
        let invalidated = effects
            .iter()
            .position(|effect| {
                matches!(
                    effect,
                    ExecutionEffect::RepresentationInvalidated { representation: id }
                        if *id == representation
                )
            })
            .expect("the invalidation eventually landed");
        assert!(
            invalidated > settled,
            "the pin outlived nothing: invalidation must follow completion"
        );
    }
}

#[test]
fn happens_before_is_materialized_across_queues() {
    // One thread completes the producer on device one while another submits the consumer on
    // device two. In every run the executor releases the consumer only after the producer settled.
    for _ in 0..RACE_ITERATIONS {
        let (port, admin, plan, one_side, two_side) =
            two_backends(coherent_model(), coherent_model());
        let (one_log, one_signals) = (one_side.log, one_side.signals);
        let two_log = two_side.log;
        let producer = port
            .submit(&plan, operation(queue(1, 0)))
            .expect("admitted");
        let signal = take_signal(&one_signals);

        let barrier = Arc::new(Barrier::new(2));
        let completer = {
            let barrier = Arc::clone(&barrier);
            thread::spawn(move || {
                barrier.wait();
                signal.complete(BackendOutcome::Succeeded)
            })
        };
        let producer_completion = producer.completion();
        let submitter = {
            let port = port.clone();
            let barrier = Arc::clone(&barrier);
            let plan = plan_at(PlanEpoch::from_raw(4));
            thread::spawn(move || {
                barrier.wait();
                port.submit(&plan, operation(queue(2, 0)).after(producer_completion))
            })
        };
        completer.join().expect("no panic").expect("one completion");
        let consumer = submitter.join().expect("no panic").expect("admitted");

        let effects = admin.effects().expect("readable");
        let settled = settled_index(&effects, producer_completion).expect("the producer settled");
        let released = effects
            .iter()
            .position(|effect| {
                matches!(
                    effect,
                    ExecutionEffect::ReleasedForDispatch { event, .. }
                        if *event == consumer.completion()
                )
            })
            .expect("the consumer was released");
        assert!(
            released > settled,
            "the consumer was released only after the producer settled"
        );
        // The edge the executor materialized names both ends and the class it crossed.
        let edges = admin.edges().expect("readable");
        let edge = edges.first().expect("one edge was materialized");
        assert_eq!(edge.producer_event(), producer_completion);
        assert_eq!(edge.consumer_event(), consumer.completion());
        assert_eq!(edge.class(), EdgeClass::CrossDevice);
        assert_eq!(
            one_log.lock().expect("readable").dispatches.len(),
            1,
            "the producer ran once"
        );
        assert_eq!(
            two_log.lock().expect("readable").dispatches,
            vec![consumer.submission_intent()],
            "the consumer reached its backend exactly once, after the producer"
        );
        let _ = plan;
    }
}

// ---- the recovery-domain store ------------------------------------------------------------------

/// A store with a clock nothing but the test moves.
///
/// It is the shape TF-P02-027 has to fill in durably. Its two knobs are the ones the rules of
/// chapter 15 are about: where the domain's own time is, and whether a write is actually kept.
#[derive(Debug)]
struct ControlledStore {
    domain: AttemptRecoveryDomainId,
    inner: Mutex<StoreState>,
}

#[derive(Debug)]
struct StoreState {
    micros: u64,
    sequence: RecoveryDomainSequence,
    records: BTreeMap<ContentHash, (ContentAddress<AttemptStartRecord>, AttemptStartRecord)>,
    outcomes: BTreeMap<ContentHash, AttemptResolution>,
    incarnations: Vec<BackendIncarnationId>,
    persist: bool,
}

impl ControlledStore {
    fn new(domain: u64) -> Arc<Self> {
        Arc::new(Self {
            domain: AttemptRecoveryDomainId::new(domain).expect("nonzero domain"),
            inner: Mutex::new(StoreState {
                micros: 0,
                sequence: RecoveryDomainSequence::initial(),
                records: BTreeMap::new(),
                outcomes: BTreeMap::new(),
                incarnations: Vec::new(),
                persist: true,
            }),
        })
    }

    /// A store that answers a write and keeps nothing, standing in for the durability a caller
    /// cannot verify by looking at the return value.
    fn forgetful(domain: u64) -> Arc<Self> {
        let store = Self::new(domain);
        store.inner.lock().expect("readable").persist = false;
        store
    }

    /// Moves the domain's own clock. Nothing else can move it, and the process clock cannot.
    fn advance(&self, micros: u64) {
        let mut state = self.inner.lock().expect("readable");
        state.micros += micros;
        state.sequence = state.sequence.successor().expect("room in the sequence");
    }

    fn recover(&self, incarnation: BackendIncarnationId) {
        self.inner
            .lock()
            .expect("readable")
            .incarnations
            .push(incarnation);
    }
}

impl RecoveryDomainStore for Arc<ControlledStore> {
    fn domain(&self) -> AttemptRecoveryDomainId {
        self.domain
    }

    fn position(&self) -> ExecutorResult<RecoveryDomainPosition> {
        let (sequence, micros) = {
            let state = self
                .inner
                .lock()
                .map_err(|_| ExecutorRefusal::StatePoisoned)?;
            (state.sequence, state.micros)
        };
        let certificate = RecoveryDomainCertificate::issue(self, sequence, hash("domain-quorum"));
        let observed = SecureTimestamp::attested(&certificate, micros);
        RecoveryDomainPosition::observed(sequence, observed, certificate)
    }

    fn recoverable_incarnations(&self) -> ExecutorResult<Vec<BackendIncarnationId>> {
        Ok(self
            .inner
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?
            .incarnations
            .clone())
    }

    fn put_start_record(
        &self,
        record: &AttemptStartRecord,
    ) -> ExecutorResult<ContentAddress<AttemptStartRecord>> {
        let address = record.content_address()?;
        let key = record.attempt().portable_identity()?;
        let mut state = self
            .inner
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if !state.persist {
            return Ok(address);
        }
        // First writer wins. A replaceable start record would let a restart extend a budget.
        let entry = state
            .records
            .entry(key)
            .or_insert_with(|| (address.clone(), record.clone()));
        Ok(entry.0.clone())
    }

    fn start_record(
        &self,
        key: &OperationAttemptKey,
    ) -> ExecutorResult<Option<(ContentAddress<AttemptStartRecord>, AttemptStartRecord)>> {
        let identity = key.portable_identity()?;
        Ok(self
            .inner
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?
            .records
            .get(&identity)
            .cloned())
    }

    fn publish_outcome(
        &self,
        key: &OperationAttemptKey,
        resolution: AttemptResolution,
    ) -> ExecutorResult<()> {
        let identity = key.portable_identity()?;
        let mut state = self
            .inner
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?;
        if state.outcomes.contains_key(&identity) {
            return Err(ExecutorRefusal::AttemptAlreadyResolved);
        }
        state.outcomes.insert(identity, resolution);
        Ok(())
    }

    fn outcome(&self, key: &OperationAttemptKey) -> ExecutorResult<Option<AttemptResolution>> {
        let identity = key.portable_identity()?;
        Ok(self
            .inner
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)?
            .outcomes
            .get(&identity)
            .cloned())
    }
}

/// A sink that counts the backend effects it creates.
struct CountingSink {
    port: SubmissionPort,
    plan: ExecutionPlan,
    count: Arc<Mutex<usize>>,
}

impl DeduplicatedDispatch for CountingSink {
    fn dispatch_once(&self, operation: BackendOperation) -> ExecutorResult<ExecutionTicket> {
        *self
            .count
            .lock()
            .map_err(|_| ExecutorRefusal::StatePoisoned)? += 1;
        self.port.submit(&self.plan, operation)
    }
}

const RETENTION: Duration = Duration::from_micros(1_000_000);
const BUDGET: Duration = Duration::from_micros(100_000);
const LEASE: Duration = Duration::from_micros(50_000);

fn incarnation(raw: u64) -> BackendIncarnationId {
    BackendIncarnationId::new(raw).expect("nonzero incarnation")
}

fn domain(raw: u64) -> AttemptRecoveryDomainId {
    AttemptRecoveryDomainId::new(raw).expect("nonzero domain")
}

fn capabilities_at(
    level: AttemptRecoveryLevel,
    kind: BackendOperationKind,
    incarnation_id: BackendIncarnationId,
    domain_id: AttemptRecoveryDomainId,
) -> AttemptRecoveryCapabilities {
    let (lease, budget) = if level.is_durable() {
        (Some(LEASE), Some(BUDGET))
    } else {
        (None, None)
    };
    AttemptRecoveryCapabilities::declare(
        vec![AttemptRecoveryOperationCapability::new(
            kind, level, lease, budget,
        )],
        incarnation_id,
        domain_id,
        Vec::new(),
        RETENTION,
    )
    .expect("a consistent declaration")
}

fn attempt_key(
    kind: BackendOperationKind,
    attempt: u64,
    incarnation_id: BackendIncarnationId,
    domain_id: AttemptRecoveryDomainId,
) -> OperationAttemptKey {
    OperationAttemptKey::new(
        kind,
        OperationAttemptId::new(attempt).expect("nonzero attempt"),
        OperationIdempotencyKey::new(hash("idempotency")),
        incarnation_id,
        domain_id,
    )
}

fn write_start_record(
    store: &Arc<ControlledStore>,
    key: &OperationAttemptKey,
) -> AttemptStartRecord {
    let position = store.position().expect("a readable position");
    let record = AttemptStartRecord::open(
        key.clone(),
        position.sequence(),
        position.observed_at(),
        BUDGET,
        hash("operation-body"),
    )
    .expect("a well-formed start record");
    store.put_start_record(&record).expect("the store keeps it");
    record
}

fn sink_for(count: Arc<Mutex<usize>>) -> (Arc<CountingSink>, Administration) {
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    admin
        .register_backend(Arc::new(TestBackend::new(1).completing()))
        .expect("a fresh device");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("a fresh queue");
    (
        Arc::new(CountingSink {
            port,
            plan: plan_at(epoch),
            count,
        }),
        admin,
    )
}

// ---- the recovery contract ----------------------------------------------------------------------

#[test]
fn durable_level_requires_positive_lease() {
    let declare = |lease: Option<Duration>, budget: Option<Duration>, retention: Duration| {
        AttemptRecoveryCapabilities::declare(
            vec![AttemptRecoveryOperationCapability::new(
                BackendOperationKind::Copy,
                AttemptRecoveryLevel::DurableAttemptQuery,
                lease,
                budget,
            )],
            incarnation(1),
            domain(1),
            Vec::new(),
            retention,
        )
    };

    // One: a lease of zero.
    assert_eq!(
        declare(Some(Duration::ZERO), Some(BUDGET), RETENTION),
        Err(ExecutorRefusal::RecoveryDurationNotPositive {
            field: DurationField::InFlightLease
        })
    );
    // Two: a resolution time of zero.
    assert_eq!(
        declare(Some(LEASE), Some(Duration::ZERO), RETENTION),
        Err(ExecutorRefusal::RecoveryDurationNotPositive {
            field: DurationField::MaxResolutionTime
        })
    );
    // Three: a value longer than the retention that is supposed to guarantee the status.
    assert_eq!(
        declare(Some(LEASE), Some(RETENTION + LEASE), RETENTION),
        Err(ExecutorRefusal::RecoveryDurationExceedsRetention {
            field: DurationField::MaxResolutionTime,
            value: RETENTION + LEASE,
            retention: RETENTION,
        })
    );
    // And a durable level that states no duration at all is missing one, not defaulting to any.
    assert_eq!(
        declare(None, Some(BUDGET), RETENTION),
        Err(ExecutorRefusal::RecoveryDurationMissing {
            field: DurationField::InFlightLease,
            level: "DurableAttemptQuery",
        })
    );
    assert!(declare(Some(LEASE), Some(BUDGET), RETENTION).is_ok());
    // A `None` level needs none of them, which is why the check is per level and not per field.
    assert!(
        AttemptRecoveryCapabilities::declare(
            vec![AttemptRecoveryOperationCapability::new(
                BackendOperationKind::Copy,
                AttemptRecoveryLevel::None,
                None,
                None,
            )],
            incarnation(1),
            domain(1),
            Vec::new(),
            RETENTION,
        )
        .is_ok()
    );
}

#[test]
fn start_record_written_before_dispatch() {
    let count = Arc::new(Mutex::new(0usize));
    let (sink, _admin) = sink_for(Arc::clone(&count));
    let store = ControlledStore::forgetful(1);
    let provider = DurableAttemptRecovery::attach(
        Arc::clone(&store),
        capabilities_at(
            AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
            BackendOperationKind::Copy,
            incarnation(1),
            domain(1),
        ),
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        sink,
    )
    .expect("the store is of the declared domain");

    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    assert_eq!(
        provider
            .dispatch_deduplicated(key, operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::StartRecordMissing),
        "a store that answers the write and keeps nothing does not get a dispatch"
    );
    assert_eq!(
        *count.lock().expect("readable"),
        0,
        "no backend effect was created"
    );
}

/// A provider on a durable store, with a chosen level and takeover semantics.
fn provider_for(
    store: &Arc<ControlledStore>,
    level: AttemptRecoveryLevel,
    incarnation_id: BackendIncarnationId,
    takeover: AttemptTakeoverSemantics,
    count: Arc<Mutex<usize>>,
) -> (DurableAttemptRecovery<Arc<ControlledStore>>, Administration) {
    let (sink, admin) = sink_for(count);
    let provider = DurableAttemptRecovery::attach(
        Arc::clone(store),
        capabilities_at(level, BackendOperationKind::Copy, incarnation_id, domain(1)),
        incarnation_id,
        takeover,
        sink,
    )
    .expect("the store is of the declared domain");
    (provider, admin)
}

#[test]
fn deadline_comes_from_recovery_domain_not_process_clock() {
    let store = ControlledStore::new(1);
    let (provider, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    let record = write_start_record(&store, &key);
    let expected = record.resolution_deadline().expect("derivable");

    let BackendAttemptStatus::InFlight(first) =
        provider.query_attempt(&key).expect("a readable status")
    else {
        panic!("the attempt is in flight");
    };
    assert_eq!(first.resolution_deadline(), expected);

    // The process clock moves — really moves, this sleep is observed — and the deadline does not.
    let before = std::time::Instant::now();
    thread::sleep(Duration::from_millis(20));
    assert!(
        before.elapsed() >= Duration::from_millis(20),
        "the process clock advanced"
    );
    let BackendAttemptStatus::InFlight(second) =
        provider.query_attempt(&key).expect("a readable status")
    else {
        panic!("still in flight: no process time has any standing here");
    };
    assert_eq!(second.resolution_deadline(), expected);
    assert_eq!(second.start_record(), first.start_record());

    // The domain's clock moves and the answer changes.
    store.advance(BUDGET.as_micros() as u64);
    assert_eq!(
        provider.query_attempt(&key).expect("a readable status"),
        BackendAttemptStatus::Ambiguous
    );

    // And structurally: no module of the recovery contract names a process clock at all.
    for (name, text) in source_files() {
        if !matches!(
            name.as_str(),
            "time.rs" | "recovery.rs" | "provider.rs" | "store.rs"
        ) {
            continue;
        }
        let code = code_only(&text);
        for token in ["Instant", "SystemTime", "elapsed()", "monotonic"] {
            assert!(
                !code.contains(token),
                "{name} must not reach for {token}: durable time is not process time"
            );
        }
    }
}

#[test]
fn in_flight_expires_to_terminal_or_ambiguous() {
    let store = ControlledStore::new(1);
    let (provider, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );

    // One attempt nobody resolves: past the deadline it is `Ambiguous`, never still `InFlight`.
    let open = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    write_start_record(&store, &open);
    let BackendAttemptStatus::InFlight(lease) = provider.query_attempt(&open).expect("readable")
    else {
        panic!("a fresh attempt is in flight");
    };
    assert!(
        lease
            .valid_until()
            .has_passed(lease.resolution_deadline().timestamp())
            .expect("one domain"),
        "the fixture's lease runs out before its resolution budget, which is the case this test \
         is about"
    );

    // One microsecond before the lease runs out it is still in flight.
    store.advance(LEASE.as_micros() as u64 - 1);
    assert!(matches!(
        provider.query_attempt(&open).expect("readable"),
        BackendAttemptStatus::InFlight(_)
    ));

    // And past the lease it is not, even though half the resolution budget is left. `InFlight` may
    // only be returned with a *valid* lease; before this check the provider handed back a lease
    // that had expired 50 ms earlier and the test certified it.
    store.advance(1);
    assert_eq!(
        provider.query_attempt(&open).expect("readable"),
        BackendAttemptStatus::Ambiguous,
        "an expired lease is not a lease"
    );
    store.advance(BUDGET.as_micros() as u64 - LEASE.as_micros() as u64 - 1);
    let expired = provider.query_attempt(&open).expect("readable");
    assert_eq!(expired, BackendAttemptStatus::Ambiguous);
    assert!(!expired.is_terminal());
    assert_eq!(
        expired.resolution().err(),
        Some(ExecutorRefusal::AttemptNotTerminal {
            status: "ambiguous"
        })
    );

    // And one the domain did resolve: past the deadline it is terminal, and it stays that way.
    let resolved = attempt_key(BackendOperationKind::Copy, 2, incarnation(1), domain(1));
    write_start_record(&store, &resolved);
    store
        .publish_outcome(&resolved, AttemptResolution::Succeeded(hash("effect")))
        .expect("nothing published it before");
    store.advance(BUDGET.as_micros() as u64 * 4);
    assert_eq!(
        provider.query_attempt(&resolved).expect("readable"),
        BackendAttemptStatus::Succeeded(hash("effect"))
    );
    assert_eq!(
        provider
            .query_attempt(&resolved)
            .expect("readable")
            .resolution()
            .expect("terminal"),
        AttemptResolution::Succeeded(hash("effect"))
    );
    // An `InFlight` status cannot be spelled without its lease, in text or in this crate's types.
    assert_eq!(
        BackendAttemptStatus::parse("in-flight").err(),
        Some(ExecutorRefusal::InFlightWithoutLease)
    );
}

#[test]
fn restart_does_not_reset_deadline_budget() {
    let store = ControlledStore::new(1);
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    let record = write_start_record(&store, &key);
    let deadline = record.resolution_deadline().expect("derivable");

    // Time passes in the domain — less than the in-flight lease, so the attempt is still one the
    // provider may answer `InFlight` for — then the provider is replaced by a new incarnation.
    store.advance(LEASE.as_micros() as u64 / 2);
    store.recover(incarnation(1));
    let (restarted, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(2),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );

    let BackendAttemptStatus::InFlight(lease) = restarted.query_attempt(&key).expect("readable")
    else {
        panic!("half the budget is left");
    };
    assert_eq!(
        lease.resolution_deadline(),
        deadline,
        "the new incarnation inherited the deadline; it did not start a new budget"
    );

    // The remaining budget runs out on the original schedule, not on a fresh one.
    store.advance(BUDGET.as_micros() as u64 - LEASE.as_micros() as u64 / 2);
    assert_eq!(
        restarted.query_attempt(&key).expect("readable"),
        BackendAttemptStatus::Ambiguous
    );
}

#[test]
fn portable_takeover_preserves_start_record() {
    let store = ControlledStore::new(1);
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    let record = write_start_record(&store, &key);
    let address = record.content_address().expect("addressable");
    store.recover(incarnation(1));

    let (successor, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(2),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );
    let BackendAttemptStatus::InFlight(lease) = successor.query_attempt(&key).expect("readable")
    else {
        panic!("a portable takeover keeps the attempt in flight");
    };
    assert_eq!(
        lease.start_record(),
        &address,
        "the start record is the old one"
    );
    assert_eq!(
        lease.lease_sequence(),
        record.started_sequence(),
        "the sequence is the old one"
    );
    assert_eq!(
        lease.resolution_deadline(),
        record.resolution_deadline().expect("derivable"),
        "the remaining deadline is the old one"
    );
    assert_eq!(lease.recovery_domain(), domain(1));
    assert_eq!(
        lease.takeover(),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain
    );
    // The store still holds exactly the record the first incarnation wrote.
    let (stored_address, stored) = store
        .start_record(&key)
        .expect("readable")
        .expect("the record is there");
    assert_eq!(stored_address, address);
    assert_eq!(stored, record);
}

#[test]
fn ambiguous_takeover_publishes_ambiguous() {
    let store = ControlledStore::new(1);
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    write_start_record(&store, &key);
    store.recover(incarnation(1));

    let (successor, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(2),
        AttemptTakeoverSemantics::AmbiguousOnProviderTakeover,
        Arc::new(Mutex::new(0)),
    );
    // At once, with the whole budget still in front of it and no `InFlight` phase at all.
    assert_eq!(
        successor.query_attempt(&key).expect("readable"),
        BackendAttemptStatus::Ambiguous
    );

    // Its own attempts are still in flight, so the semantics are about the takeover and not about
    // the provider having given up on everything.
    let own = attempt_key(BackendOperationKind::Copy, 2, incarnation(2), domain(1));
    write_start_record(&store, &own);
    assert!(matches!(
        successor.query_attempt(&own).expect("readable"),
        BackendAttemptStatus::InFlight(_)
    ));
}

#[test]
fn unknown_is_never_synthesized() {
    let store = ControlledStore::new(1);
    let (provider, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(2),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );

    // An attempt of another incarnation this store cannot answer for: no takeover proof.
    let foreign = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    write_start_record(&store, &foreign);
    let status = provider.query_attempt(&foreign).expect("readable");
    assert_eq!(status, BackendAttemptStatus::Unknown);
    assert_eq!(
        status.resolution().err(),
        Some(ExecutorRefusal::UnknownStatusNotResolvable)
    );

    // An attempt of another durable domain entirely.
    let elsewhere = attempt_key(BackendOperationKind::Copy, 2, incarnation(2), domain(9));
    assert_eq!(
        provider.query_attempt(&elsewhere).expect("readable"),
        BackendAttemptStatus::Unknown
    );

    // And after the whole retention window has passed, it is still `Unknown` and still resolves to
    // nothing: elapsed time is not evidence about an effect.
    store.advance(RETENTION.as_micros() as u64 * 10);
    let late = provider.query_attempt(&foreign).expect("readable");
    assert_eq!(late, BackendAttemptStatus::Unknown);
    assert_eq!(
        late.resolution().err(),
        Some(ExecutorRefusal::UnknownStatusNotResolvable)
    );
    assert!(!late.is_terminal());
}

#[test]
fn dedupe_required_only_for_dedupe_level() {
    let count = Arc::new(Mutex::new(0usize));
    let store = ControlledStore::new(1);
    let (provider, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::clone(&count),
    );
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));

    // Query is available at this level, and required by it.
    assert!(provider.query_attempt(&key).is_ok());
    assert!(
        AttemptRecoveryLevel::DurableAttemptQuery
            .required_functions()
            .expect("a known level")
            .contains(&RecoveryFunction::QueryAttempt)
    );

    // Deduplicated dispatch is not, and asking for it is a refusal naming the declared level.
    assert_eq!(
        provider
            .dispatch_deduplicated(key, operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::DedupeWithoutDedupeLevel {
            declared: "DurableAttemptQuery"
        })
    );
    assert_eq!(*count.lock().expect("readable"), 0);

    // A backend declaring a durable level without offering the group is refused at registration.
    let (_port, admin) = ExecutionRuntime::open(PlanEpoch::initial());
    let backend = TestBackend::new(1).with_recovery(capabilities_at(
        AttemptRecoveryLevel::DurableAttemptQuery,
        BackendOperationKind::Copy,
        incarnation(1),
        domain(1),
    ));
    assert_eq!(
        admin.register_backend(Arc::new(backend)),
        Err(ExecutorRefusal::RecoveryFunctionMissing {
            function: "recovery_position"
        })
    );
}

#[test]
fn the_execution_contract_crosses_the_abi_without_losing_identity() {
    use crate::plugin_export::{attempt_key_repr, position_repr, takeover_semantics_wire};
    use tenta_device::plugin::repr::RecoveryDomainPositionRepr;

    // An attempt key crosses exactly or not at all. The sequence used to be clamped to `u32::MAX`
    // on overflow, so two attempts past that bound crossed as one wire value — and that value is
    // what a dedupe and a recovery lookup identify an attempt by.
    let key = attempt_key(BackendOperationKind::Copy, 7, incarnation(1), domain(1));
    let repr = attempt_key_repr(&key).expect("a representable key");
    assert_eq!(repr.sequence, 7);
    assert_eq!(repr.incarnation, 1);
    assert_eq!(repr.recovery_domain, 1);

    let huge = attempt_key(
        BackendOperationKind::Copy,
        u64::from(u32::MAX) + 1,
        incarnation(1),
        domain(1),
    );
    assert_eq!(
        attempt_key_repr(&huge).err(),
        Some(ExecutorRefusal::AttemptSequenceNotRepresentable {
            attempt: u64::from(u32::MAX) + 1
        })
    );

    // The takeover semantics crosses as the value the provider declared. It used to cross as a
    // hardcoded zero, which is the far side's *unset* code, so a declared property arrived as no
    // property at all.
    let store = ControlledStore::new(1);
    let position = store.position().expect("a readable position");
    for semantics in [
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        AttemptTakeoverSemantics::AmbiguousOnProviderTakeover,
    ] {
        let crossed = position_repr(&position, semantics).expect("a representable position");
        assert_eq!(
            crossed.takeover_semantics,
            takeover_semantics_wire(semantics)
        );
        assert_eq!(crossed.is_attested, 1);
        assert!(
            RecoveryDomainPositionRepr::admit_takeover_semantics(crossed.takeover_semantics)
                .is_ok(),
            "the code this side writes is a code the far side admits"
        );
    }
    assert_ne!(
        takeover_semantics_wire(AttemptTakeoverSemantics::PortableWithinRecoveryDomain),
        takeover_semantics_wire(AttemptTakeoverSemantics::AmbiguousOnProviderTakeover)
    );
    assert!(
        RecoveryDomainPositionRepr::admit_takeover_semantics(
            RecoveryDomainPositionRepr::TAKEOVER_UNSET
        )
        .is_err(),
        "the unset field is not a value"
    );
}

#[test]
fn a_declared_recoverable_incarnation_the_store_does_not_know_is_refused() {
    // The declaration and the store are the two places that have to agree about what survived, and
    // the store is the one that knows. Before this check the declared list was stored and never
    // read: a backend could claim it answers for an incarnation the domain never recorded.
    let store = ControlledStore::new(1);
    let (sink, _admin) = sink_for(Arc::new(Mutex::new(0)));
    let claimed = AttemptRecoveryCapabilities::declare(
        vec![AttemptRecoveryOperationCapability::new(
            BackendOperationKind::Copy,
            AttemptRecoveryLevel::DurableAttemptQuery,
            Some(LEASE),
            Some(BUDGET),
        )],
        incarnation(2),
        domain(1),
        vec![incarnation(1)],
        RETENTION,
    )
    .expect("a consistent declaration");
    assert_eq!(
        DurableAttemptRecovery::attach(
            Arc::clone(&store),
            claimed.clone(),
            incarnation(2),
            AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
            Arc::clone(&sink) as Arc<dyn DeduplicatedDispatch>,
        )
        .err(),
        Some(ExecutorRefusal::RecoverableIncarnationUnbacked {
            incarnation: incarnation(1)
        })
    );

    // Once the domain has actually recorded the incarnation, the same declaration attaches.
    store.recover(incarnation(1));
    assert!(
        DurableAttemptRecovery::attach(
            Arc::clone(&store),
            claimed,
            incarnation(2),
            AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
            sink as Arc<dyn DeduplicatedDispatch>,
        )
        .is_ok()
    );
}

#[test]
fn durable_query_dispatch_records_the_attempt_before_the_effect() {
    // The level's whole promise is that after a crash the attempt can be asked about. That needs a
    // dispatch path that writes the start record first, and until this existed the only path that
    // wrote one refused every operation below the dedupe level: a `DurableAttemptQuery` backend had
    // its declaration validated and no way to satisfy it, so `query_attempt` answered `Unknown` for
    // everything it ran.
    let count = Arc::new(Mutex::new(0usize));
    let store = ControlledStore::new(1);
    let (provider, _admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQuery,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::clone(&count),
    );
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));

    // Nothing has run, so the domain knows nothing about the key.
    assert_eq!(
        provider.query_attempt(&key).expect("readable"),
        BackendAttemptStatus::Unknown
    );

    provider
        .dispatch_recorded(key.clone(), operation(queue(1, 0)))
        .expect("a declared durable-query operation dispatches");
    assert_eq!(*count.lock().expect("readable"), 1);

    // And now it does, through the contract rather than through a test writing into the store.
    assert!(matches!(
        provider.query_attempt(&key).expect("readable"),
        BackendAttemptStatus::InFlight(_)
    ));

    // A second dispatch under the same key is refused: this level deduplicates nothing, so two
    // effects behind one queryable record would be a lie about what the domain can answer.
    assert_eq!(
        provider
            .dispatch_recorded(key.clone(), operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::AttemptAlreadyStarted)
    );
    assert_eq!(*count.lock().expect("readable"), 1);

    // The dedupe level has its own entry point, and a level with no durability has no record to
    // write: both are refused by name rather than silently taking this path.
    let (dedupe_provider, _dedupe_admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );
    let fresh = attempt_key(BackendOperationKind::Copy, 2, incarnation(1), domain(1));
    assert_eq!(
        dedupe_provider
            .dispatch_recorded(fresh.clone(), operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::RecordedDispatchWithoutQueryLevel {
            declared: "DurableAttemptQueryAndDedupe"
        })
    );
    let (none_provider, _none_admin) = provider_for(
        &store,
        AttemptRecoveryLevel::None,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::new(Mutex::new(0)),
    );
    assert_eq!(
        none_provider
            .dispatch_recorded(fresh, operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::RecordedDispatchWithoutQueryLevel { declared: "None" })
    );
}

#[test]
fn dedupe_prevents_second_backend_effect() {
    // Two threads deduplicate the same key at the same moment; exactly one backend effect exists
    // afterwards and both callers hold the same ticket. One thousand runs.
    for _ in 0..RACE_ITERATIONS {
        let count = Arc::new(Mutex::new(0usize));
        let store = ControlledStore::new(1);
        let (provider, _admin) = provider_for(
            &store,
            AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
            incarnation(1),
            AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
            Arc::clone(&count),
        );
        let provider = Arc::new(provider);
        let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));

        let barrier = Arc::new(Barrier::new(2));
        let mut handles = Vec::new();
        for _ in 0..2 {
            let provider = Arc::clone(&provider);
            let barrier = Arc::clone(&barrier);
            let key = key.clone();
            handles.push(thread::spawn(move || {
                barrier.wait();
                provider.dispatch_deduplicated(key, operation(queue(1, 0)))
            }));
        }
        let intents: Vec<_> = handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .expect("no panic")
                    .expect("a ticket")
                    .submission_intent()
            })
            .collect();

        assert_eq!(
            *count.lock().expect("readable"),
            1,
            "exactly one backend effect"
        );
        assert_eq!(
            intents.first(),
            intents.last(),
            "both callers hold the same ticket"
        );
    }

    // And across a restart, where the in-process memory of the dispatch is gone. The domain still
    // holds the first incarnation's start record, so the second incarnation finds a record that is
    // not the one it just built and refuses rather than creating the effect a second time.
    let count = Arc::new(Mutex::new(0usize));
    let store = ControlledStore::new(1);
    let key = attempt_key(BackendOperationKind::Copy, 1, incarnation(1), domain(1));
    let (first, _first_admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::clone(&count),
    );
    first
        .dispatch_deduplicated(key.clone(), operation(queue(1, 0)))
        .expect("the first dispatch");
    assert_eq!(*count.lock().expect("readable"), 1);

    store.advance(1);
    let (restarted, _second_admin) = provider_for(
        &store,
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
        incarnation(1),
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        Arc::clone(&count),
    );
    assert_eq!(
        restarted
            .dispatch_deduplicated(key, operation(queue(1, 0)))
            .err(),
        Some(ExecutorRefusal::StartRecordMismatch)
    );
    assert_eq!(
        *count.lock().expect("readable"),
        1,
        "the restart created no second backend effect"
    );
}

#[test]
fn missing_operation_kind_defaults_to_none_not_disqualification() {
    // A backend that says something about one kind and nothing about the others is a legal
    // backend, and the absence is answered in one place rather than by each caller.
    let capabilities = capabilities_at(
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe,
        BackendOperationKind::Copy,
        incarnation(1),
        domain(1),
    );
    assert_eq!(
        capabilities.level_for(BackendOperationKind::Copy),
        AttemptRecoveryLevel::DurableAttemptQueryAndDedupe
    );
    assert_eq!(
        capabilities.level_for(BackendOperationKind::StateAppend),
        AttemptRecoveryLevel::None
    );

    // At a dedupe level the executor uses dedupe; with no entry it falls back to the replay safety
    // of the operation itself, and the cautious answer is a refusal rather than a silent retry.
    assert_eq!(
        capabilities.decide_retry(BackendOperationKind::Copy),
        Ok(RecoveryDecision::RequiresDeduplicatedDispatch)
    );
    assert_eq!(
        capabilities.decide_retry(BackendOperationKind::StateAppend),
        Err(ExecutorRefusal::RetryWithoutDedupe {
            operation: "StateAppend"
        })
    );
    // A copy is replay-safe, so with no entry at all it may simply be run again.
    let nothing = AttemptRecoveryCapabilities::declare(
        Vec::new(),
        incarnation(1),
        domain(1),
        Vec::new(),
        RETENTION,
    )
    .expect("declaring nothing is a declaration");
    assert_eq!(
        nothing.decide_retry(BackendOperationKind::Copy),
        Ok(RecoveryDecision::ReplayPermitted)
    );
    assert_eq!(
        nothing.decide_retry(BackendOperationKind::Submit),
        Err(ExecutorRefusal::RetryWithoutDedupe {
            operation: "Submit"
        })
    );
    assert_eq!(
        nothing.decide_retry(BackendOperationKind::Custom(
            BackendOperationKindId::new(3).expect("nonzero")
        )),
        Err(ExecutorRefusal::RetryWithoutDedupe {
            operation: "Custom"
        }),
        "an unregistered custom kind gets the cautious rule, not the permissive one"
    );

    // And a backend declaring only `None` levels registers with no recovery provider at all.
    let (_port, admin) = ExecutionRuntime::open(PlanEpoch::initial());
    assert!(
        admin
            .register_backend(Arc::new(TestBackend::new(1).with_recovery(
                capabilities_at(
                    AttemptRecoveryLevel::None,
                    BackendOperationKind::Copy,
                    incarnation(1),
                    domain(1)
                )
            )))
            .is_ok()
    );
}

#[test]
fn unknown_variants_fail_closed() {
    assert_eq!(
        BackendOperationKind::parse("Teleport").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::BackendOperationKind
        })
    );
    assert_eq!(
        BackendOperationKind::parse("Custom").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::BackendOperationKind
        }),
        "a custom kind without its registered identity is not a kind"
    );
    assert!(BackendOperationKind::parse("Custom:4").is_ok());
    assert_eq!(
        AttemptRecoveryLevel::parse("Durable").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::AttemptRecoveryLevel
        })
    );
    assert_eq!(
        BackendAttemptStatus::parse("succeeded").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::BackendAttemptStatus
        }),
        "a terminal status without its result is not a status"
    );
    assert_eq!(
        EventStatus::parse("settled").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::EventStatus
        })
    );
    assert_eq!(
        EdgeClass::parse("cross-rack").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::EdgeClass
        })
    );
    assert_eq!(
        FenceKind::parse("barrier").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::FenceKind
        })
    );
    assert_eq!(
        FenceSide::parse("both").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::FenceSide
        })
    );
    assert_eq!(
        AttemptTakeoverSemantics::parse("best-effort").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::AttemptTakeoverSemantics
        })
    );
    assert_eq!(
        ReplaySafety::parse("probably").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::ReplaySafety
        })
    );
    // Every one of them round-trips the values it does know, so the refusal is about the unknown
    // rather than about the function never answering.
    for kind in [
        BackendOperationKind::Submit,
        BackendOperationKind::Copy,
        BackendOperationKind::StateAppend,
        BackendOperationKind::StateImport,
        BackendOperationKind::ExecuteRegion,
        BackendOperationKind::Collective,
    ] {
        assert_eq!(
            BackendOperationKind::parse(kind.name().expect("a known kind")),
            Ok(kind)
        );
    }
    for level in AttemptRecoveryLevel::ALL {
        assert_eq!(
            AttemptRecoveryLevel::parse(level.name().expect("a known level")),
            Ok(level)
        );
    }
    for class in EdgeClass::ALL {
        assert_eq!(EdgeClass::parse(class.as_str()), Ok(class));
    }
    for fence in FenceKind::ALL {
        assert_eq!(FenceKind::parse(fence.as_str()), Ok(fence));
    }
    // The five sets below were only ever exercised with an *unknown* value, so their accept arms
    // were never executed: a swapped pair of strings in any of them would have compiled, passed the
    // suite, and silently decoded one value as the other.
    for side in FenceSide::ALL {
        assert_eq!(FenceSide::parse(side.as_str()), Ok(side));
    }
    for status in [EventStatus::NotDispatched, EventStatus::InFlight] {
        assert_eq!(EventStatus::parse(status.as_str()), Ok(status));
    }
    for status in [
        BackendAttemptStatus::Unknown,
        BackendAttemptStatus::Ambiguous,
    ] {
        assert_eq!(BackendAttemptStatus::parse(status.as_str()), Ok(status));
    }
    for semantics in [
        AttemptTakeoverSemantics::PortableWithinRecoveryDomain,
        AttemptTakeoverSemantics::AmbiguousOnProviderTakeover,
    ] {
        assert_eq!(
            AttemptTakeoverSemantics::parse(semantics.as_str()),
            Ok(semantics)
        );
    }
    for safety in [ReplaySafety::ReplaySafe, ReplaySafety::NotReplaySafe] {
        assert_eq!(ReplaySafety::parse(safety.as_str()), Ok(safety));
    }
    // And the three values that deliberately have no accept arm keep their own refusals: a status
    // that cannot stand without what it carries must not become parseable by being listed above.
    assert_eq!(
        EventStatus::parse("settled").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::EventStatus
        })
    );
    assert_eq!(
        BackendAttemptStatus::parse("in-flight").err(),
        Some(ExecutorRefusal::InFlightWithoutLease)
    );
    assert_eq!(
        BackendAttemptStatus::parse("failed").err(),
        Some(ExecutorRefusal::UnknownVariant {
            subject: VariantSubject::BackendAttemptStatus
        })
    );
}

#[test]
fn a_transport_is_a_site_like_any_other() {
    // Chapter 15 says dependencies are materialized between queues, devices *and transports*. A
    // transport is therefore a registered site with a backend behind it, and an edge crossing one
    // is classified and fenced like any other. A site nothing serves is refused rather than
    // admitted and then stranded with a completion nobody can signal.
    let epoch = PlanEpoch::from_raw(4);
    let (port, admin) = ExecutionRuntime::open(epoch);
    let transport_model = model_with(
        EdgeClass::Transport,
        FenceRequirement::new(vec![FenceKind::CacheWriteback], vec![FenceKind::Acquire])
            .expect("no repeats"),
    );
    let compute = TestBackend::new(1).with_visibility(transport_model.clone());
    let mover = TestBackend::new(2).with_visibility(transport_model);
    let (compute_log, compute_signals) = (compute.log(), compute.signals());
    let mover_log = mover.log();
    admin
        .register_backend(Arc::new(compute))
        .expect("device one");
    admin.register_backend(Arc::new(mover)).expect("device two");
    admin
        .register_site(queue(1, 0), device(1))
        .expect("a fresh queue");
    let link = ExecutionSite::Transport(TransportLinkId::new(1).expect("nonzero"));
    admin.register_site(link, device(2)).expect("a fresh link");
    let plan = plan_at(epoch);

    // Work at a site nobody registered is refused before anything is opened.
    let stranded = ExecutionSite::Transport(TransportLinkId::new(2).expect("nonzero"));
    assert_eq!(
        port.submit(&plan, operation(stranded)).err(),
        Some(ExecutorRefusal::SiteNotRegistered { site: stranded })
    );

    // A queue registered against another device is refused: the identity and the registration
    // cannot disagree about which backend serves it.
    assert_eq!(
        admin.register_site(queue(1, 1), device(2)),
        Err(ExecutorRefusal::SiteDeviceMismatch {
            site: queue(1, 1),
            device: device(2),
        })
    );

    let producer = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    take_signal(&compute_signals)
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    port.submit(&plan, operation(link).after(producer.completion()))
        .expect("admitted");

    let edges = admin.edges().expect("readable");
    assert_eq!(
        edges.first().map(MaterializedEdge::class),
        Some(EdgeClass::Transport)
    );
    assert_eq!(
        compute_log.lock().expect("readable").fences,
        vec![(
            EdgeClass::Transport,
            FenceSide::Produce,
            FenceKind::CacheWriteback
        )]
    );
    assert_eq!(
        mover_log.lock().expect("readable").fences,
        vec![(EdgeClass::Transport, FenceSide::Consume, FenceKind::Acquire)]
    );
}

#[test]
fn an_event_can_be_waited_on_and_carries_callbacks() {
    // The three methods of `ExecutionEvent` besides `id`. Without this the trait's own signature
    // would be the only thing standing behind them.
    let Harness {
        port,
        admin: _admin,
        plan,
        log: _log,
        signals,
    } = one_backend();
    let ticket = port
        .submit(&plan, operation(queue(1, 0)))
        .expect("admitted");
    let event = port.event(ticket.completion()).expect("a known event");
    assert_eq!(event.status(), Ok(EventStatus::InFlight));

    // A deadline that has passed is a refusal naming the event, not a silent `Completed`.
    assert_eq!(
        event.wait(Some(std::time::Instant::now())),
        Err(ExecutorRefusal::WaitDeadlineExceeded {
            event: ticket.completion()
        })
    );

    // A callback registered before the settle runs once, with the identity and the outcome.
    let seen = Arc::new(Mutex::new(Vec::new()));
    let recorder = Arc::clone(&seen);
    event
        .add_callback(Box::new(move |id, outcome| {
            recorder
                .lock()
                .expect("readable")
                .push((id, outcome.as_str()));
        }))
        .expect("the event has not settled");

    let signal = take_signal(&signals);
    let waiter = {
        let port = port.clone();
        let completion = ticket.completion();
        thread::spawn(move || {
            port.event(completion)
                .expect("a known event")
                .wait(Some(std::time::Instant::now() + Duration::from_secs(10)))
        })
    };
    signal
        .complete(BackendOutcome::Succeeded)
        .expect("one completion");
    assert_eq!(
        waiter.join().expect("no panic"),
        Ok(EventOutcome::Completed),
        "the waiter was woken by the completion, not by its deadline"
    );
    assert_eq!(
        *seen.lock().expect("readable"),
        vec![(ticket.completion(), "completed")]
    );

    // A callback registered after the settle runs immediately rather than being dropped.
    let late = Arc::new(Mutex::new(0usize));
    let counter = Arc::clone(&late);
    event
        .add_callback(Box::new(move |_id, _outcome| {
            *counter.lock().expect("readable") += 1;
        }))
        .expect("a settled event still accepts a callback");
    assert_eq!(*late.lock().expect("readable"), 1);
}

// ---- TF-P02-017: request slots ------------------------------------------------------------------

use crate::batch::{
    BatchIndex, BatchIndexBinding, BatchIndexEntry, OccupiedBatchIndexEntry, RequestSlotIndex,
    VacantBatchIndexEntry, ZeroedSlotBinding,
};
use crate::bindings::{
    BoundField, ExecutionBindings, ExecutionBindingsDraft, ExecutionPhase, LogicalStateBinding,
    LogicalStateRef, ModelSnapshotBinding, RequestSlotBinding, ResourceRegion,
    SecurityContextClaims, SecurityScopeRef, SlotAdmission,
};
use crate::mutation::{
    BatchDelta, BatchMutation, BatchMutationKind, BatchMutationProtocol, CommittedSafePointRef,
};
use crate::rebind::{BoundExecutable, BoundExecutableSlot, PreparationDeadline, PreparationState};
use crate::slot::{
    RequestSlotId, RequestSlotLease, SlotGeneration, SlotLeaseState, SlotRegistry, SlotWorkKind,
};
use tenta_core_types::{BindingGeneration, SecurityContextId, TenantId};
use tenta_core_types::{RevocationEpoch, SecureTimestamp as CoreSecureTimestamp};
use tenta_device::BatchMutationCapabilities;
use tenta_device::concurrency::{
    BatchMutationSafePoint as DeviceSafePoint, CompactionMode, StateMoveSemantics,
};
use tenta_plan::binding::{
    BindingFieldKind, BindingFieldSpec, BindingSchema, BindingSchemaId, BindingSchemaVersion,
};

fn tenant() -> TenantId {
    TenantId::new(7).expect("a tenant")
}

fn context() -> SecurityContextId {
    SecurityContextId::new(3).expect("a context")
}

fn claims_for(lease: &RequestSlotLease) -> SecurityContextClaims {
    SecurityContextClaims::new(
        lease.context(),
        lease.tenant(),
        "slot-subject".to_owned(),
        vec!["inference".to_owned()],
        7,
        RevocationEpoch::new(4),
        CoreSecureTimestamp::from_seconds(4_000),
    )
}

#[test]
fn slot_binding_equality_includes_every_security_claim() {
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);
    let baseline = RequestSlotBinding::of(RequestSlotIndex::new(0), &lease, claims_for(&lease))
        .expect("claims match lease");
    let changed = vec![
        SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "another-subject".to_owned(),
            vec!["inference".to_owned()],
            7,
            RevocationEpoch::new(4),
            CoreSecureTimestamp::from_seconds(4_000),
        ),
        SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "slot-subject".to_owned(),
            vec!["cache:read".to_owned()],
            7,
            RevocationEpoch::new(4),
            CoreSecureTimestamp::from_seconds(4_000),
        ),
        SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "slot-subject".to_owned(),
            vec!["inference".to_owned()],
            8,
            RevocationEpoch::new(4),
            CoreSecureTimestamp::from_seconds(4_000),
        ),
        SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "slot-subject".to_owned(),
            vec!["inference".to_owned()],
            7,
            RevocationEpoch::new(5),
            CoreSecureTimestamp::from_seconds(4_000),
        ),
        SecurityContextClaims::new(
            lease.context(),
            lease.tenant(),
            "slot-subject".to_owned(),
            vec!["inference".to_owned()],
            7,
            RevocationEpoch::new(4),
            CoreSecureTimestamp::from_seconds(4_001),
        ),
    ];

    for claims in changed {
        let candidate = RequestSlotBinding::of(RequestSlotIndex::new(0), &lease, claims)
            .expect("claims retain the lease tenant and context");
        assert_ne!(candidate, baseline);
    }
    assert!(
        RequestSlotBinding::of(
            RequestSlotIndex::new(0),
            &lease,
            SecurityContextClaims::new(
                SecurityContextId::new(4).expect("another context"),
                lease.tenant(),
                "slot-subject".to_owned(),
                vec!["inference".to_owned()],
                7,
                RevocationEpoch::new(4),
                CoreSecureTimestamp::from_seconds(4_000),
            ),
        )
        .is_err()
    );
    assert!(
        RequestSlotBinding::of(
            RequestSlotIndex::new(0),
            &lease,
            SecurityContextClaims::new(
                lease.context(),
                TenantId::new(8).expect("another tenant"),
                "slot-subject".to_owned(),
                vec!["inference".to_owned()],
                7,
                RevocationEpoch::new(4),
                CoreSecureTimestamp::from_seconds(4_000),
            ),
        )
        .is_err()
    );
}

/// A backend that declares the whole mutation protocol, with a budget of `budget` per step.
fn mutation_capabilities(budget: u32) -> BatchMutationCapabilities {
    BatchMutationCapabilities {
        safe_points: vec![
            DeviceSafePoint::StepBoundary,
            DeviceSafePoint::CommittedSafePoint,
        ],
        active_mask: true,
        slot_remap: true,
        slot_permutation: true,
        compaction: CompactionMode::Deterministic,
        max_changes_per_step: budget,
        state_move: StateMoveSemantics::RemapOnly,
        deterministic_mutation: true,
    }
}

/// A backend with no mutation protocol worth the name: no active mask, no remap, no compaction.
///
/// A join and a leave both change which positions are active, so a device without an active mask
/// admits neither — the two are not separable, and pretending they were would be this crate
/// inventing a capability the device never declared.
fn restricted_capabilities() -> BatchMutationCapabilities {
    BatchMutationCapabilities {
        active_mask: false,
        slot_remap: false,
        compaction: CompactionMode::None,
        ..mutation_capabilities(2)
    }
}

fn slot_request(raw: u64) -> RequestId {
    RequestId::new(raw).expect("a request")
}

/// A registry of four slots, each holding sixteen bytes.
fn slot_registry() -> SlotRegistry {
    SlotRegistry::new(4, 16).expect("a registry")
}

/// Takes a slot for a request, from a registry where it has never been occupied.
fn occupy(registry: &mut SlotRegistry, slot: u32, id: u64) -> RequestSlotLease {
    registry
        .acquire(
            RequestSlotId::new(slot),
            PlanEpoch::from_raw(1),
            slot_request(id),
            tenant(),
            context(),
        )
        .expect("the slot is free")
}

/// The whole hand-over, in the order the state machine requires.
fn hand_over(registry: &mut SlotRegistry, lease: &RequestSlotLease) -> SlotGeneration {
    registry.revoke(lease).expect("revocation begins");
    registry
        .begin_drain(lease.slot())
        .expect("the drain begins");
    registry
        .observe_fence(lease.slot())
        .expect("the fence is observed");
    registry
        .begin_zeroization(lease.slot())
        .expect("zeroization begins");
    registry.zeroize(lease.slot()).expect("the bytes go");
    registry.release(lease.slot()).expect("the slot is free")
}

#[test]
fn slot_lease_lifecycle_rejects_illegal_transitions() {
    // Every ordered pair of states is checked against the one table, and the table is exactly the
    // five-step path the card names.
    let mut legal = Vec::new();
    for from in SlotLeaseState::ALL {
        for to in SlotLeaseState::ALL {
            if from.may_move_to(*to) {
                legal.push((from.as_str(), to.as_str()));
            }
        }
    }
    assert_eq!(
        legal,
        vec![
            ("active", "revoking"),
            ("revoking", "draining"),
            ("draining", "zeroizing"),
            ("zeroizing", "released"),
        ]
    );
    // No self-transition and no way back.
    for state in SlotLeaseState::ALL {
        assert!(!state.may_move_to(*state));
    }
    assert!(!SlotLeaseState::Revoking.may_move_to(SlotLeaseState::Active));

    // And the whole path, walked.
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);
    assert_eq!(
        registry.state_of(lease.slot()).expect("a state"),
        SlotLeaseState::Active
    );
    // Skipping a step is refused by the machine rather than by a convention.
    assert!(matches!(
        registry.begin_zeroization(lease.slot()),
        Err(ExecutorRefusal::IllegalSlotTransition { .. })
    ));
    let next = hand_over(&mut registry, &lease);
    assert_eq!(next.get(), lease.generation().get() + 1);
    assert_eq!(
        registry.state_of(lease.slot()).expect("a state"),
        SlotLeaseState::Released
    );
}

#[test]
fn revoking_slot_rejects_new_submits_and_callbacks() {
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);
    for kind in SlotWorkKind::ALL {
        registry
            .admit_work(&lease, *kind)
            .expect("active admits work");
    }
    registry.revoke(&lease).expect("revocation begins");
    // Immediately: not after the drain, not after the fence.
    for kind in SlotWorkKind::ALL {
        assert_eq!(
            registry.admit_work(&lease, *kind),
            Err(ExecutorRefusal::SlotIsRevoking {
                slot: 0,
                state: SlotLeaseState::Revoking,
                kind: *kind,
            })
        );
    }
    // Work that was already in flight still completes, or the drain never ends.
    registry.close_work(lease.slot()).expect("a completion");
}

#[test]
fn stale_generation_cannot_publish_write_output_or_callback() {
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);
    registry
        .write(&lease, 0, &[0xab; 8])
        .expect("the owner writes");
    assert_eq!(registry.buffer(lease.slot()).expect("a buffer")[0], 0xab);

    hand_over(&mut registry, &lease);
    let next = occupy(&mut registry, 0, 2);
    assert_ne!(next.generation(), lease.generation());

    // The old occupant tries all three. Each is refused, and the slot is untouched.
    let before = registry.buffer(lease.slot()).expect("a buffer").to_vec();
    for kind in [
        SlotWorkKind::Write,
        SlotWorkKind::Output,
        SlotWorkKind::Callback,
    ] {
        assert_eq!(
            registry.admit_work(&lease, kind),
            Err(ExecutorRefusal::StaleSlotGeneration {
                slot: 0,
                current: next.generation().get(),
                presented: lease.generation().get(),
                kind,
            })
        );
    }
    assert!(matches!(
        registry.write(&lease, 0, &[0xff; 8]),
        Err(ExecutorRefusal::StaleSlotGeneration { .. })
    ));
    assert_eq!(registry.buffer(lease.slot()).expect("a buffer"), before);
    assert_eq!(
        registry.state_of(lease.slot()).expect("a state"),
        SlotLeaseState::Active
    );
    assert_eq!(
        registry.lease_of(lease.slot()).expect("a lease"),
        Some(next)
    );
}

#[test]
fn slot_reuse_requires_drain_fence_and_zeroization() {
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);
    registry
        .write(&lease, 0, &[0xcd; 16])
        .expect("the owner writes");
    registry.open_work(&lease).expect("a ticket");

    registry.revoke(&lease).expect("revocation begins");
    registry
        .begin_drain(lease.slot())
        .expect("the drain begins");

    // Before the drain: the fence cannot be observed and zeroization cannot begin.
    assert!(matches!(
        registry.observe_fence(lease.slot()),
        Err(ExecutorRefusal::SlotStillDraining { in_flight: 1, .. })
    ));
    assert!(matches!(
        registry.begin_zeroization(lease.slot()),
        Err(ExecutorRefusal::SlotStillDraining { .. })
    ));
    registry.close_work(lease.slot()).expect("the ticket lands");

    // Before the fence: zeroization still cannot begin.
    assert_eq!(
        registry.begin_zeroization(lease.slot()),
        Err(ExecutorRefusal::SlotNotFenced { slot: 0 })
    );
    registry.observe_fence(lease.slot()).expect("the fence");
    registry
        .begin_zeroization(lease.slot())
        .expect("zeroization begins");

    // Before the bytes are overwritten: release is refused, so the generation cannot move.
    assert_eq!(
        registry.release(lease.slot()).map(|_| ()),
        Err(ExecutorRefusal::SlotNotZeroized { slot: 0 })
    );
    // The previous occupant's pattern is still there, which is what makes the order matter.
    assert!(
        registry
            .buffer(lease.slot())
            .expect("a buffer")
            .contains(&0xcd)
    );

    let proof = registry.zeroize(lease.slot()).expect("the bytes go");
    assert_eq!(proof.generation(), lease.generation());
    // And now the buffer holds nothing of the previous request. The test looks rather than trusting
    // a flag.
    assert!(
        registry
            .buffer(lease.slot())
            .expect("a buffer")
            .iter()
            .all(|byte| *byte == 0)
    );

    let next = registry.release(lease.slot()).expect("the slot is free");
    assert_eq!(next.get(), lease.generation().get() + 1);
    occupy(&mut registry, 0, 2);
}

// ---- the batch index ----------------------------------------------------------------------------

/// Two occupied positions and two vacant ones, over a registry of four slots.
fn batch_of_two(
    registry: &mut SlotRegistry,
) -> (Vec<BatchIndexEntry>, RequestSlotLease, RequestSlotLease) {
    // Two slots are handed over once so they have a proof on file and can be vacant.
    for slot in [2_u32, 3] {
        let lease = occupy(registry, slot, 90 + u64::from(slot));
        hand_over(registry, &lease);
    }
    let first = occupy(registry, 0, 1);
    let second = occupy(registry, 1, 2);
    let protocol = BatchMutationProtocol::new(mutation_capabilities(4));
    let mut entries = vec![
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(0),
            BatchIndex::new(0),
            RequestSlotIndex::new(0),
            &first,
        )),
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(1),
            BatchIndex::new(1),
            RequestSlotIndex::new(1),
            &second,
        )),
    ];
    for (position, slot) in [(2_u32, 2_u32), (3, 3)] {
        entries.push(BatchIndexEntry::Vacant(
            protocol
                .vacant_entry(
                    registry,
                    RequestSlotId::new(slot),
                    BatchIndex::new(position),
                    BatchIndex::new(position),
                )
                .expect("a vacant entry"),
        ));
    }
    (entries, first, second)
}

#[test]
fn batch_index_is_the_only_active_mask() {
    let mut registry = slot_registry();
    let (entries, _, _) = batch_of_two(&mut registry);
    let binding = BatchIndexBinding::build(entries.clone(), &registry).expect("a batch index");

    // The mask and the permutation are computed from the entries. There is no field holding either
    // and no constructor taking one.
    assert_eq!(binding.active_mask(), vec![true, true, false, false]);
    assert_eq!(binding.permutation(), vec![0, 1, 2, 3]);
    assert_eq!(binding.occupied(), 2);
    let source: String = include_str!("batch.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!source.contains("active_mask:"), "the mask is a field");
    assert!(
        !source.contains("permutation:"),
        "the permutation is a field"
    );

    // A duplicated logical index.
    let mut duplicated = entries.clone();
    if let Some(BatchIndexEntry::Vacant(entry)) = duplicated.get(3) {
        duplicated[3] = BatchIndexEntry::Vacant(VacantBatchIndexEntry::new(
            BatchIndex::new(2),
            entry.physical_index(),
            entry.zeroed_slot().clone(),
        ));
    }
    assert_eq!(
        BatchIndexBinding::build(duplicated, &registry).map(|_| ()),
        Err(ExecutorRefusal::DuplicateBatchIndex {
            index: 2,
            physical: false,
        })
    );

    // A broken physical bijection: two positions naming one backend slot leaves one addressed by
    // nothing.
    let mut collided = entries;
    if let Some(BatchIndexEntry::Vacant(entry)) = collided.get(3) {
        collided[3] = BatchIndexEntry::Vacant(VacantBatchIndexEntry::new(
            entry.logical_index(),
            BatchIndex::new(2),
            entry.zeroed_slot().clone(),
        ));
    }
    assert_eq!(
        BatchIndexBinding::build(collided, &registry).map(|_| ()),
        Err(ExecutorRefusal::DuplicateBatchIndex {
            index: 2,
            physical: true,
        })
    );
}

#[test]
fn vacant_entry_carries_no_request_data() {
    // A test over the type. `VacantBatchIndexEntry` has three fields and none of them is a
    // request's, so there is nothing to read — not a rule, an absence.
    let source: String = include_str!("batch.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let start = source
        .find("pub struct VacantBatchIndexEntry {")
        .expect("the vacant entry");
    let end = source[start..].find('}').expect("its end") + start;
    let fields = &source[start..end];
    for forbidden in [
        "request",
        "tenant",
        "context",
        "lease_id",
        "ragged",
        "block_table",
    ] {
        assert!(
            !fields.contains(forbidden),
            "a vacant entry has a {forbidden} field"
        );
    }

    // And at run time, the only door into a request's data answers `None`.
    let mut registry = slot_registry();
    let (entries, _, _) = batch_of_two(&mut registry);
    let binding = BatchIndexBinding::build(entries, &registry).expect("a batch index");
    let vacant = binding.at(BatchIndex::new(2)).expect("an entry");
    assert!(vacant.occupied().is_none());
    assert!(!vacant.is_occupied());
}

#[test]
fn vacant_entry_requires_valid_zeroization_proof() {
    let mut registry = slot_registry();
    let (entries, _, _) = batch_of_two(&mut registry);
    let good = entries.clone();
    BatchIndexBinding::build(good, &registry).expect("a batch index");

    // A proof for another generation.
    let mut wrong_generation = entries.clone();
    if let Some(BatchIndexEntry::Vacant(entry)) = wrong_generation.get(2) {
        let proof = entry.zeroed_slot().zeroization_proof().clone();
        let forged = crate::slot::ZeroizationProof::new(
            proof.slot(),
            SlotGeneration::initial().successor().expect("a generation"),
            proof.witness().clone(),
        );
        wrong_generation[2] = BatchIndexEntry::Vacant(VacantBatchIndexEntry::new(
            entry.logical_index(),
            entry.physical_index(),
            ZeroedSlotBinding::new(proof.slot(), entry.zeroed_slot().generation(), forged),
        ));
    }
    assert!(matches!(
        BatchIndexBinding::build(wrong_generation, &registry),
        Err(ExecutorRefusal::ZeroizationProofForAnotherOccupancy { .. })
    ));

    // A slot that is not released: the protocol will not even build the entry.
    let protocol = BatchMutationProtocol::new(mutation_capabilities(4));
    assert!(matches!(
        protocol.vacant_entry(
            &registry,
            RequestSlotId::new(0),
            BatchIndex::new(0),
            BatchIndex::new(0)
        ),
        Err(ExecutorRefusal::VacantSlotNotReleased { slot: 0, .. })
    ));

    // A slot that was never occupied has no proof, so it cannot be presented as zeroized.
    let fresh = SlotRegistry::new(2, 16).expect("a registry");
    assert!(matches!(
        protocol.vacant_entry(
            &fresh,
            RequestSlotId::new(0),
            BatchIndex::new(0),
            BatchIndex::new(0)
        ),
        Err(ExecutorRefusal::SlotNotZeroized { slot: 0 })
    ));
}

#[test]
fn occupied_entry_claims_must_equal_lease() {
    let mut registry = slot_registry();
    let (entries, first, _) = batch_of_two(&mut registry);

    // The claims are copied from the lease at construction, so an entry that disagrees with its
    // lease cannot be built through `of`. What a caller can still do is present an entry built from
    // one lease against a registry where another lease holds the slot.
    let mut moved = slot_registry();
    let other = moved
        .acquire(
            first.slot(),
            PlanEpoch::from_raw(1),
            slot_request(99),
            tenant(),
            context(),
        )
        .expect("another request takes the slot");
    assert_ne!(other.request(), first.request());
    assert!(matches!(
        BatchIndexBinding::build(entries, &moved),
        Err(ExecutorRefusal::SlotLeaseNotActive { .. })
            | Err(ExecutorRefusal::SlotClaimsDoNotMatchLease { .. })
            | Err(ExecutorRefusal::VacantSlotNotReleased { .. })
    ));

    // And the comparison itself, on all three claims.
    assert_eq!(
        first.claims_match(slot_request(42), tenant(), context()),
        Err(ExecutorRefusal::SlotClaimsDoNotMatchLease { slot: 0 })
    );
    assert_eq!(
        first.claims_match(
            first.request(),
            TenantId::new(8).expect("another tenant"),
            context()
        ),
        Err(ExecutorRefusal::SlotClaimsDoNotMatchLease { slot: 0 })
    );
    assert_eq!(
        first.claims_match(
            first.request(),
            tenant(),
            SecurityContextId::new(4).expect("another context")
        ),
        Err(ExecutorRefusal::SlotClaimsDoNotMatchLease { slot: 0 })
    );
    first
        .claims_match(first.request(), tenant(), context())
        .expect("its own claims");
}

// ---- ownership ----------------------------------------------------------------------------------

fn bindings_schema() -> BindingSchema {
    BindingSchema::seal(
        BindingSchemaId::new("decode-v1").expect("a schema id"),
        BindingSchemaVersion::new(1),
        vec![
            BindingFieldSpec::new("token-ids", BindingFieldKind::PerSlot, AccessMode::ReadOnly)
                .expect("a field"),
            BindingFieldSpec::new("logits", BindingFieldKind::PerSlot, AccessMode::WriteOnly)
                .expect("a field"),
            BindingFieldSpec::new("weights", BindingFieldKind::Shared, AccessMode::ReadOnly)
                .expect("a field"),
        ],
        Vec::new(),
    )
    .expect("a schema")
}

fn scope(raw: u64) -> SecurityScopeRef {
    SecurityScopeRef::new(raw).expect("a scope")
}

/// One slot's bindings, with the logical state's owner spelled out.
///
/// The owner is a parameter rather than a copy of the lease's, because a value copied from the
/// lease always agrees with it and the refusal would be unreachable.
fn slot_binding_owning(
    index: u32,
    lease: &RequestSlotLease,
    buffer: u64,
    state: u64,
    tenant: TenantId,
    security_scope: SecurityScopeRef,
) -> RequestSlotBinding {
    RequestSlotBinding::of(RequestSlotIndex::new(index), lease, claims_for(lease))
        .expect("claims match lease")
        .with_field(BoundField::new(
            "token-ids",
            ResourceRegion::new(buffer, 0, 64),
            AccessMode::ReadOnly,
        ))
        .with_field(BoundField::new(
            "logits",
            ResourceRegion::new(buffer, 64, 64),
            AccessMode::WriteOnly,
        ))
        .with_state(LogicalStateBinding::new(
            StateSlot::new(1),
            LogicalStateRef::new(state).expect("a state"),
            tenant,
            security_scope,
            AccessMode::ReadWrite,
            constraint(),
        ))
}

fn slot_binding(index: u32, lease: &RequestSlotLease, buffer: u64) -> RequestSlotBinding {
    slot_binding_owning(
        index,
        lease,
        buffer,
        u64::from(index) + 1,
        lease.tenant(),
        scope(11),
    )
}

fn stateless_slot_binding(index: u32, lease: &RequestSlotLease, buffer: u64) -> RequestSlotBinding {
    RequestSlotBinding::of(RequestSlotIndex::new(index), lease, claims_for(lease))
        .expect("claims match lease")
        .with_field(BoundField::new(
            "token-ids",
            ResourceRegion::new(buffer, 0, 64),
            AccessMode::ReadOnly,
        ))
        .with_field(BoundField::new(
            "logits",
            ResourceRegion::new(buffer, 64, 64),
            AccessMode::WriteOnly,
        ))
}

/// A whole draft over the four-slot registry, with two requests bound.
fn bindings_draft(
    registry: &mut SlotRegistry,
) -> (ExecutionBindingsDraft, RequestSlotLease, RequestSlotLease) {
    let (entries, first, second) = batch_of_two(registry);
    let batch_index = BatchIndexBinding::build(entries, registry).expect("a batch index");
    let schema = bindings_schema();
    let executable = hash("executable");
    let artifact = hash("artifact");
    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable,
        artifact,
        model_snapshot: ModelSnapshotBinding::new(hash("weights"), hash("snapshot")),
        phase: ExecutionPhase::Decode,
        batch_index,
        request_slots: vec![slot_binding(0, &first, 100), slot_binding(1, &second, 200)],
        shared_fields: vec![BoundField::new(
            "weights",
            ResourceRegion::new(1, 0, 4096),
            AccessMode::ReadOnly,
        )],
    };
    (draft, first, second)
}

fn stateless_bindings_draft(
    registry: &mut SlotRegistry,
) -> (ExecutionBindingsDraft, RequestSlotLease, RequestSlotLease) {
    let (entries, first, second) = batch_of_two(registry);
    let batch_index = BatchIndexBinding::build(entries, registry).expect("a batch index");
    let schema = bindings_schema();
    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: hash("executable"),
        artifact: hash("artifact"),
        model_snapshot: ModelSnapshotBinding::new(hash("weights"), hash("snapshot")),
        phase: ExecutionPhase::Decode,
        batch_index,
        request_slots: vec![
            stateless_slot_binding(0, &first, 100),
            stateless_slot_binding(1, &second, 200),
        ],
        shared_fields: vec![BoundField::new(
            "weights",
            ResourceRegion::new(1, 0, 4096),
            AccessMode::ReadOnly,
        )],
    };
    (draft, first, second)
}

fn admissions_of(slots: &[RequestSlotBinding], kind: SlotOperationKind) -> Vec<SlotAdmission> {
    slots
        .iter()
        .enumerate()
        .map(|(index, slot)| {
            SlotAdmission::issue(
                kind,
                slot.slot(),
                slot.generation(),
                slot.request(),
                slot.tenant(),
                slot.context(),
                index as u64 + 1,
            )
        })
        .collect()
}

fn admissions_for(draft: &ExecutionBindingsDraft) -> Vec<SlotAdmission> {
    admissions_of(&draft.request_slots, SlotOperationKind::Bind)
}

#[test]
fn bind_rejects_cross_slot_writable_aliasing() {
    let mut registry = slot_registry();
    let (draft, _, _) = bindings_draft(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let admissions = admissions_for(&draft);
    ExecutionBindings::bind(&schema, &declared, draft.clone(), &registry, admissions)
        .expect("two slots on two buffers");

    // The second slot's read overlaps the first slot's write.
    let mut aliased = draft;
    let aliased_lease = registry
        .lease_of(aliased.request_slots[1].slot())
        .expect("a lease")
        .expect("a live lease");
    aliased.request_slots[1] = RequestSlotBinding::of(
        aliased.request_slots[1].index(),
        &aliased_lease,
        claims_for(&aliased_lease),
    )
    .expect("claims match lease")
    .with_field(BoundField::new(
        "token-ids",
        ResourceRegion::new(100, 64, 32),
        AccessMode::ReadOnly,
    ))
    .with_field(BoundField::new(
        "logits",
        ResourceRegion::new(200, 64, 64),
        AccessMode::WriteOnly,
    ));
    let admissions = admissions_for(&aliased);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, aliased, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::CrossSlotAliasing {
            first: "logits".to_owned(),
            second: "token-ids".to_owned(),
        })
    );
}

#[test]
fn bind_rejects_resource_without_owner() {
    let mut registry = slot_registry();
    let (draft, _, _) = bindings_draft(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");

    // A per-slot field offered among the shared ones belongs to a request and has no slot.
    let mut orphaned = draft.clone();
    orphaned.shared_fields.push(BoundField::new(
        "token-ids",
        ResourceRegion::new(2, 0, 64),
        AccessMode::ReadOnly,
    ));
    let admissions = admissions_for(&orphaned);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, orphaned, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::ResourceWithoutOwner {
            field: "token-ids".to_owned(),
        })
    );

    // A writable shared field is a field two requests write.
    let mut writable = draft.clone();
    writable.shared_fields = vec![BoundField::new(
        "weights",
        ResourceRegion::new(1, 0, 4096),
        AccessMode::ReadWrite,
    )];
    let admissions = admissions_for(&writable);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, writable, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::WritableSharedField {
            field: "weights".to_owned(),
        })
    );

    // And the schema check happens before any of it.
    let admissions = admissions_for(&draft);
    assert_eq!(
        ExecutionBindings::bind(
            &schema,
            &hash("another executable"),
            draft,
            &registry,
            admissions
        )
        .map(|_| ()),
        Err(ExecutorRefusal::Plan(
            tenta_plan::PlanRefusal::BindingSchemaMismatch
        ))
    );
}

/// The four-slot draft again, with the second request held by another tenant in another security
/// context. Cross-context batching is exactly the case the ownership boundary exists for, so the
/// state tests are written over it rather than over one tenant twice.
fn bindings_draft_two_tenants(
    registry: &mut SlotRegistry,
) -> (ExecutionBindingsDraft, RequestSlotLease, RequestSlotLease) {
    for slot in [2_u32, 3] {
        let lease = occupy(registry, slot, 90 + u64::from(slot));
        hand_over(registry, &lease);
    }
    let first = occupy(registry, 0, 1);
    let second = registry
        .acquire(
            RequestSlotId::new(1),
            PlanEpoch::from_raw(1),
            slot_request(2),
            TenantId::new(9).expect("another tenant"),
            SecurityContextId::new(4).expect("another context"),
        )
        .expect("the slot is free");
    let protocol = BatchMutationProtocol::new(mutation_capabilities(4));
    let mut entries = vec![
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(0),
            BatchIndex::new(0),
            RequestSlotIndex::new(0),
            &first,
        )),
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(1),
            BatchIndex::new(1),
            RequestSlotIndex::new(1),
            &second,
        )),
    ];
    for position in [2_u32, 3] {
        entries.push(BatchIndexEntry::Vacant(
            protocol
                .vacant_entry(
                    registry,
                    RequestSlotId::new(position),
                    BatchIndex::new(position),
                    BatchIndex::new(position),
                )
                .expect("a vacant entry"),
        ));
    }
    let batch_index = BatchIndexBinding::build(entries, registry).expect("a batch index");
    let schema = bindings_schema();
    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: hash("executable"),
        artifact: hash("artifact"),
        model_snapshot: ModelSnapshotBinding::new(hash("weights"), hash("snapshot")),
        phase: ExecutionPhase::Decode,
        batch_index,
        request_slots: vec![slot_binding(0, &first, 100), slot_binding(1, &second, 200)],
        shared_fields: vec![BoundField::new(
            "weights",
            ResourceRegion::new(1, 0, 4096),
            AccessMode::ReadOnly,
        )],
    };
    (draft, first, second)
}

#[test]
fn bind_rejects_logical_state_owned_by_two_slots() {
    // `ARCHITECTURE.md:2767`: every input, output, field, adapter and logical state belongs to
    // exactly one slot and to that slot's `SecurityContext`. The failure this closes: request 1
    // (tenant 7, context 3) and request 2 (tenant 9, context 4) both bind logical state 5
    // read-write, and one KV state is live inside two security contexts.
    let mut registry = slot_registry();
    let (draft, first, second) = bindings_draft_two_tenants(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    assert_ne!(first.tenant(), second.tenant());
    assert_ne!(first.context(), second.context());

    // Two distinct states over two tenants is the batch this draft describes, and it binds.
    ExecutionBindings::bind(
        &schema,
        &declared,
        draft.clone(),
        &registry,
        admissions_for(&draft),
    )
    .expect("two slots naming two states");

    // The same state named by both slots, each declaring its own slot's tenant.
    let mut shared = draft;
    shared.request_slots = vec![
        slot_binding_owning(0, &first, 100, 5, first.tenant(), scope(11)),
        slot_binding_owning(1, &second, 200, 5, second.tenant(), scope(12)),
    ];
    let admissions = admissions_for(&shared);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, shared, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::LogicalStateOwnedByTwoSlots {
            state: 5,
            first: 0,
            second: 1,
        })
    );
}

#[test]
fn bind_rejects_logical_state_whose_owner_is_not_the_slots() {
    // `ARCHITECTURE.md:2761` puts "the tenant and scope of every resource" inside `bind()`'s own checklist,
    // and `:2767` says `bind()` refuses every `TenantId` mismatch. A slot held by tenant 7 that
    // names a state belonging to tenant 9 is that mismatch.
    let mut registry = slot_registry();
    let (draft, first, second) = bindings_draft_two_tenants(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");

    let mut stolen = draft;
    stolen.request_slots = vec![
        slot_binding_owning(0, &first, 100, 1, second.tenant(), scope(11)),
        slot_binding_owning(1, &second, 200, 2, second.tenant(), scope(12)),
    ];
    let admissions = admissions_for(&stolen);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, stolen, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::StateOwnerIsNotTheSlotOwner {
            slot: 0,
            state: 1,
            expected: first.tenant().get(),
            declared: second.tenant().get(),
        })
    );
}

#[test]
fn bind_rejects_slot_whose_states_span_two_scopes() {
    // A request slot is one request and one `SecurityContext` (`ARCHITECTURE.md:2767`), and the
    // envelope a state is resolvable in is the pair `(tenant, scope)` — `tenta_state`'s
    // `BoundState::resolvable_by` refuses outside it and never widens it. A slot reaching into two
    // scopes is a slot resolving under two envelopes.
    let mut registry = slot_registry();
    let (draft, first, second) = bindings_draft_two_tenants(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");

    let mut spanning = draft;
    spanning.request_slots = vec![
        slot_binding_owning(0, &first, 100, 1, first.tenant(), scope(11)).with_state(
            LogicalStateBinding::new(
                StateSlot::new(2),
                LogicalStateRef::new(3).expect("a state"),
                first.tenant(),
                scope(13),
                AccessMode::ReadOnly,
                constraint(),
            ),
        ),
        slot_binding_owning(1, &second, 200, 2, second.tenant(), scope(12)),
    ];
    let admissions = admissions_for(&spanning);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, spanning, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::SlotStatesSpanTwoScopes {
            slot: 0,
            first: 11,
            second: 13,
        })
    );
}

#[test]
fn bind_rejects_field_access_the_schema_did_not_declare() {
    // `ARCHITECTURE.md:2761`: `bind()` validates access modes. The schema seals each field's mode
    // into its canonical hash, so a field bound in another mode is a field the sealed contract does
    // not describe — read-only weights bound read-write, a read-only input bound writable.
    let mut registry = slot_registry();
    let (draft, first, second) = bindings_draft(&mut registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");

    // Per-slot: the schema declares `token-ids` read-only.
    let mut widened = draft.clone();
    widened.request_slots = vec![
        RequestSlotBinding::of(RequestSlotIndex::new(0), &first, claims_for(&first))
            .expect("claims match lease")
            .with_field(BoundField::new(
                "token-ids",
                ResourceRegion::new(100, 0, 64),
                AccessMode::ReadWrite,
            ))
            .with_field(BoundField::new(
                "logits",
                ResourceRegion::new(100, 64, 64),
                AccessMode::WriteOnly,
            )),
        slot_binding(1, &second, 200),
    ];
    let admissions = admissions_for(&widened);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, widened, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::FieldAccessDoesNotMatchSchema {
            field: "token-ids".to_owned(),
            declared: AccessMode::ReadOnly,
            bound: AccessMode::ReadWrite,
        })
    );

    // Shared: `weights` is read-only too, and a mode the schema did not declare is refused by the
    // same rule rather than only when it happens to be writable.
    let mut narrowed = draft;
    narrowed.request_slots[0] =
        RequestSlotBinding::of(RequestSlotIndex::new(0), &first, claims_for(&first))
            .expect("claims match lease")
            .with_field(BoundField::new(
                "token-ids",
                ResourceRegion::new(100, 0, 64),
                AccessMode::ReadOnly,
            ))
            .with_field(BoundField::new(
                "logits",
                ResourceRegion::new(100, 64, 64),
                AccessMode::ReadWrite,
            ));
    let admissions = admissions_for(&narrowed);
    assert_eq!(
        ExecutionBindings::bind(&schema, &declared, narrowed, &registry, admissions).map(|_| ()),
        Err(ExecutorRefusal::FieldAccessDoesNotMatchSchema {
            field: "logits".to_owned(),
            declared: AccessMode::WriteOnly,
            bound: AccessMode::ReadWrite,
        })
    );
}

#[test]
fn occupied_entries_may_not_name_one_slot_twice() {
    // `ARCHITECTURE.md:2763`: an occupied entry is active and names exactly one element of
    // `request_slots`. The three index bijections do not say it: two entries can hold distinct
    // logical, physical and request-slot indices and still name the same `RequestSlotId`, and then
    // one slot runs at two batch positions under one admission token.
    let mut registry = slot_registry();
    let (entries, first, second) = batch_of_two(&mut registry);
    BatchIndexBinding::build(entries, &registry).expect("two slots at two positions");

    // Position 1 is rebuilt from the *first* slot's lease: every index stays a bijection.
    let protocol = BatchMutationProtocol::new(mutation_capabilities(4));
    let mut doubled = vec![
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(0),
            BatchIndex::new(0),
            RequestSlotIndex::new(0),
            &first,
        )),
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(1),
            BatchIndex::new(1),
            RequestSlotIndex::new(1),
            &first,
        )),
    ];
    for position in [2_u32, 3] {
        doubled.push(BatchIndexEntry::Vacant(
            protocol
                .vacant_entry(
                    &registry,
                    RequestSlotId::new(position),
                    BatchIndex::new(position),
                    BatchIndex::new(position),
                )
                .expect("a vacant entry"),
        ));
    }
    assert_eq!(second.slot().get(), 1);
    assert_eq!(
        BatchIndexBinding::build(doubled, &registry).map(|_| ()),
        Err(ExecutorRefusal::SlotOccupiesTwoBatchPositions { slot: 0 })
    );
}

/// The bind-time half of the counting rule.
///
/// Renamed on 2026-08-26. It was called `submit_admissions_cover_exactly_occupied_entries` and it
/// exercised `ExecutionBindings::admit_admissions`, which is the vector `bind()` consumes — so the
/// word *submit* in the name had no code behind it. The submit-time half is the test below.
#[test]
fn bind_admissions_cover_exactly_occupied_entries() {
    let mut registry = slot_registry();
    let (draft, _, _) = bindings_draft(&mut registry);

    // One per occupied entry.
    ExecutionBindings::admit_admissions(&draft, &admissions_for(&draft)).expect("one each");

    // A token for a vacant position is a token for nobody.
    let mut extra = admissions_for(&draft);
    extra.push(SlotAdmission::issue(
        SlotOperationKind::Bind,
        RequestSlotId::new(2),
        SlotGeneration::initial(),
        slot_request(1),
        tenant(),
        context(),
        9,
    ));
    assert_eq!(
        ExecutionBindings::admit_admissions(&draft, &extra),
        Err(ExecutorRefusal::AdmissionForVacantSlot { slot: 2 })
    );

    // A missing one.
    let mut short = admissions_for(&draft);
    short.pop();
    assert_eq!(
        ExecutionBindings::admit_admissions(&draft, &short),
        Err(ExecutorRefusal::AdmissionMissingForSlot { slot: 1 })
    );

    // One whose claims are another slot's.
    let wrong = vec![
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(0),
            draft.request_slots[0].generation(),
            slot_request(42),
            tenant(),
            context(),
            1,
        ),
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(1),
            draft.request_slots[1].generation(),
            draft.request_slots[1].request(),
            tenant(),
            context(),
            2,
        ),
    ];
    assert_eq!(
        ExecutionBindings::admit_admissions(&draft, &wrong),
        Err(ExecutorRefusal::AdmissionClaimsDoNotMatchSlot { slot: 0 })
    );

    // One whose slot generation is another occupancy's. The slot number is the same, which is
    // exactly the problem: chapter 22 lists `generation` among the claims a bind token carries, and
    // without it a token minted for the request that had this slot before covers the one that has
    // it now.
    let other_occupancy = draft.request_slots[0]
        .generation()
        .successor()
        .expect("room in the counter");
    let stale = vec![
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(0),
            other_occupancy,
            draft.request_slots[0].request(),
            tenant(),
            context(),
            1,
        ),
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(1),
            draft.request_slots[1].generation(),
            draft.request_slots[1].request(),
            tenant(),
            context(),
            2,
        ),
    ];
    assert_eq!(
        ExecutionBindings::admit_admissions(&draft, &stale),
        Err(ExecutorRefusal::AdmissionClaimsDoNotMatchSlot { slot: 0 })
    );

    // Two for one slot.
    let doubled = vec![
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(0),
            draft.request_slots[0].generation(),
            draft.request_slots[0].request(),
            tenant(),
            context(),
            1,
        ),
        SlotAdmission::issue(
            SlotOperationKind::Bind,
            RequestSlotId::new(0),
            draft.request_slots[0].generation(),
            draft.request_slots[0].request(),
            tenant(),
            context(),
            2,
        ),
    ];
    assert_eq!(
        ExecutionBindings::admit_admissions(&draft, &doubled),
        Err(ExecutorRefusal::DuplicateAdmissionForSlot { slot: 0 })
    );

    // An admission is moved, never copied: it has no `Clone`, so the same authorisation cannot
    // cover two slots.
    let source: String = include_str!("authorization.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let start = source
        .find("pub struct SlotAdmission {")
        .expect("the admission");
    let derive = source[..start].rfind("#[derive(").expect("its derive");
    let end = source[derive..].find(']').expect("the derive ends") + derive;
    assert!(
        !source[derive..end].contains("Clone"),
        "an admission can be copied"
    );
}

// ---- rebind -------------------------------------------------------------------------------------

fn bound_executable(
    registry: &mut SlotRegistry,
    generation: BindingGeneration,
) -> (BoundExecutable, BindingSchema, ContentHash) {
    let (draft, _, _) = stateless_bindings_draft(registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let admissions = admissions_for(&draft);
    let bindings = ExecutionBindings::bind(&schema, &declared, draft, registry, admissions)
        .expect("valid bindings");
    (
        BoundExecutable::try_new(
            bindings,
            PlanEpoch::from_raw(1),
            generation,
            hash("adapter-snapshot"),
            tenta_state::BindingAssociationHolder::empty(),
        )
        .expect("a stateless binding"),
        schema,
        declared,
    )
}

fn stateful_bound_executable(
    registry: &mut SlotRegistry,
    generation: BindingGeneration,
) -> (BoundExecutable, BindingSchema, ContentHash) {
    let (draft, _, _) = bindings_draft(registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let bindings = ExecutionBindings::bind(
        &schema,
        &declared,
        draft.clone(),
        registry,
        admissions_for(&draft),
    )
    .expect("valid bindings");
    let associations = stateful_association_holder(&bindings, generation);
    (
        BoundExecutable::try_new(
            bindings,
            PlanEpoch::from_raw(1),
            generation,
            hash("adapter-snapshot"),
            associations,
        )
        .expect("a stateful binding"),
        schema,
        declared,
    )
}

fn stateful_association_holder(
    bindings: &ExecutionBindings,
    generation: BindingGeneration,
) -> Arc<tenta_state::BindingAssociationHolder> {
    let state_runtime = Arc::new(tenta_state::StateRuntime::new(Arc::new(
        tenta_state::InMemoryVersionStore::new(),
    )));
    let mut receipts = Vec::new();
    for slot in bindings.request_slots() {
        let handle = state_runtime
            .create(tenta_state::StateCreation {
                tenant: slot.tenant(),
                security_scope: tenta_state::SecurityScopeId::new(11).expect("a scope"),
                model: tenta_state::ModelVersionId::new(1).expect("a model"),
                request: slot.request(),
                kind: tenta_state::StateKind::KvCache,
                window: tenta_state::window::LayerWindowPolicies::uniform(
                    tenta_state::window::ContextWindowPolicy::Full,
                    1,
                )
                .expect("a window"),
            })
            .expect("a logical state");
        let state = slot.states().first().expect("a state binding");
        receipts.push(
            state_runtime
                .prepare_binding_association(&handle, state.constraint())
                .expect("a state association"),
        );
    }
    let projections = bindings
        .state_association_projections()
        .expect("state projections");
    let prepared = state_runtime
        .confirm_binding_associations(receipts, &projections, generation)
        .expect("state associations");
    state_runtime
        .association_holder(prepared)
        .expect("association holder")
}

#[test]
fn prepare_rebind_does_not_mutate_active_generation() {
    let mut registry = slot_registry();
    let (active, _, _) = stateful_bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let active_holder = active.association_weak_for_test();
    let candidate = {
        let bindings = active.bindings().clone();
        let associations = stateful_association_holder(&bindings, BindingGeneration::from_raw(2));
        BoundExecutable::try_new(
            bindings,
            active.epoch(),
            BindingGeneration::from_raw(2),
            active.adapter_snapshot().clone(),
            associations,
        )
        .expect("a stateful candidate")
    };
    let slot = BoundExecutableSlot::new(active);

    let prepared = slot
        .prepare(candidate, Vec::new(), PreparationDeadline::at(10))
        .expect("a preparation");
    assert_eq!(prepared.base_generation(), BindingGeneration::from_raw(1));
    assert_eq!(prepared.next_generation(), BindingGeneration::from_raw(2));
    // Nothing active moved: an execution that started before the preparation sees what it saw.
    assert_eq!(
        slot.generation().expect("a generation"),
        BindingGeneration::from_raw(1)
    );
    assert_eq!(
        slot.preparation_state(prepared.id()).expect("a state"),
        PreparationState::Preparing
    );

    let publication = slot.publish(prepared).expect("the swap");
    assert_eq!(publication.generation(), BindingGeneration::from_raw(2));
    let outgoing = publication.retire();
    assert!(active_holder.upgrade().is_some());
    assert_eq!(
        slot.generation().expect("a generation"),
        BindingGeneration::from_raw(2)
    );
    drop(outgoing);
    assert!(active_holder.upgrade().is_none());

    // A candidate two generations ahead was prepared against something that is not there.
    let current = slot.active().expect("active");
    let far_bindings = current.bindings().clone();
    let far = BoundExecutable::try_new(
        far_bindings.clone(),
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(9),
        hash("adapter-snapshot"),
        stateful_association_holder(&far_bindings, BindingGeneration::from_raw(9)),
    )
    .expect("a stateful binding");
    assert_eq!(
        slot.prepare(far, Vec::new(), PreparationDeadline::at(10))
            .map(|_| ()),
        Err(ExecutorRefusal::RebindGenerationNotSuccessor {
            base: 2,
            candidate: 9,
        })
    );
}

#[test]
fn concurrent_rebind_cas_publishes_exactly_one() {
    /// How many rounds the race runs. Declared here so the count is in the source rather than in a
    /// memory of how long it was left running.
    const ROUNDS: usize = 200;

    for _ in 0..ROUNDS {
        let mut registry = slot_registry();
        let (active, _, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
        let bindings = active.bindings().clone();
        let slot = Arc::new(BoundExecutableSlot::new(active));
        let barrier = Arc::new(Barrier::new(2));

        let mut threads = Vec::new();
        for index in 0..2_u64 {
            let slot = Arc::clone(&slot);
            let barrier = Arc::clone(&barrier);
            let bindings = bindings.clone();
            threads.push(thread::spawn(move || {
                let candidate = BoundExecutable::try_new(
                    bindings,
                    PlanEpoch::from_raw(1),
                    BindingGeneration::from_raw(2),
                    hash("adapter-snapshot"),
                    tenta_state::BindingAssociationHolder::empty(),
                )
                .expect("a stateless binding");
                let lease =
                    crate::identity::RequestSlotLeaseId::new(index + 1).expect("a lease identity");
                let prepared = slot
                    .prepare(candidate, vec![lease], PreparationDeadline::at(10))
                    .expect("a preparation");
                barrier.wait();
                (prepared.id(), slot.publish(prepared))
            }));
        }
        let mut published = 0;
        let mut lost = 0;
        let mut ids = Vec::new();
        for thread in threads {
            let (id, outcome) = thread.join().expect("a thread");
            ids.push(id);
            match outcome {
                Ok(generation) => {
                    assert_eq!(generation.generation(), BindingGeneration::from_raw(2));
                    published += 1;
                }
                Err(ExecutorRefusal::LostRebindRace { expected, .. }) => {
                    assert_eq!(expected, 1);
                    lost += 1;
                }
                Err(other) => panic!("neither published nor lost: {other}"),
            }
        }
        assert_eq!((published, lost), (1, 1));
        // Exactly one preparation is published and one is aborted, and the loser's temporary lease
        // was released inside the operation that refused it.
        let states: Vec<PreparationState> = ids
            .iter()
            .map(|id| slot.preparation_state(*id).expect("a state"))
            .collect();
        assert_eq!(
            states
                .iter()
                .filter(|state| **state == PreparationState::Published)
                .count(),
            1
        );
        assert_eq!(
            states
                .iter()
                .filter(|state| **state == PreparationState::Aborted)
                .count(),
            1
        );
        assert_eq!(slot.released_leases().expect("released").len(), 1);
        // And the published generation is one whole binding, not a mixture.
        assert_eq!(
            slot.active().expect("active").generation(),
            BindingGeneration::from_raw(2)
        );
    }
}

#[test]
fn failed_publish_cleans_up_without_destructor() {
    let mut registry = slot_registry();
    let (active, _, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let bindings = active.bindings().clone();
    let slot = BoundExecutableSlot::new(active);
    let lease = crate::identity::RequestSlotLeaseId::new(41).expect("a lease identity");

    let candidate = BoundExecutable::try_new(
        bindings,
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(2),
        hash("adapter-snapshot"),
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");
    let prepared = slot
        .prepare(candidate, vec![lease], PreparationDeadline::at(10))
        .expect("a preparation");
    let id = prepared.id();

    // The candidate's destructor never runs. Cleanup has to be reachable from the identifier alone.
    std::mem::forget(prepared);
    assert!(slot.released_leases().expect("released").is_empty());
    assert!(slot.abort(id).expect("the abort"));
    assert_eq!(slot.released_leases().expect("released"), vec![lease]);
    assert_eq!(
        slot.preparation_state(id).expect("a state"),
        PreparationState::Aborted
    );
    // Twice frees nothing twice.
    assert!(!slot.abort(id).expect("the second abort"));
    assert_eq!(slot.released_leases().expect("released").len(), 1);

    // Structurally: correctness does not live in `Drop`.
    let source: String = include_str!("rebind.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(!source.contains("impl Drop"), "rebind.rs implements Drop");
}

#[test]
fn orphaned_preparation_is_aborted_and_published_is_never_collected() {
    let mut registry = slot_registry();
    let (active, _, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let bindings = active.bindings().clone();
    let slot = BoundExecutableSlot::new(active);

    // One preparation is published.
    let published = slot
        .prepare(
            BoundExecutable::try_new(
                bindings.clone(),
                PlanEpoch::from_raw(1),
                BindingGeneration::from_raw(2),
                hash("adapter-snapshot"),
                tenta_state::BindingAssociationHolder::empty(),
            )
            .expect("a stateless binding"),
            vec![crate::identity::RequestSlotLeaseId::new(1).expect("a lease")],
            PreparationDeadline::at(1),
        )
        .expect("a preparation");
    let published_id = published.id();
    slot.publish(published).expect("the swap");

    // Another is left behind, past its deadline.
    let orphan = slot
        .prepare(
            BoundExecutable::try_new(
                bindings,
                PlanEpoch::from_raw(1),
                BindingGeneration::from_raw(3),
                hash("adapter-snapshot"),
                tenta_state::BindingAssociationHolder::empty(),
            )
            .expect("a stateless binding"),
            vec![crate::identity::RequestSlotLeaseId::new(2).expect("a lease")],
            PreparationDeadline::at(1),
        )
        .expect("a preparation");
    let orphan_id = orphan.id();
    std::mem::forget(orphan);

    assert_eq!(
        slot.collect_orphans(PreparationDeadline::at(5))
            .expect("a sweep"),
        1
    );
    assert_eq!(
        slot.preparation_state(orphan_id).expect("a state"),
        PreparationState::Aborted
    );
    // The published one is never collected, whatever its deadline said.
    assert_eq!(
        slot.preparation_state(published_id).expect("a state"),
        PreparationState::Published
    );
    // Running the sweep again collects nothing.
    assert_eq!(
        slot.collect_orphans(PreparationDeadline::at(9))
            .expect("a sweep"),
        0
    );
    assert_eq!(
        slot.released_leases().expect("released"),
        vec![crate::identity::RequestSlotLeaseId::new(2).expect("a lease")]
    );
}

// ---- the counters and the mutation protocol -----------------------------------------------------

#[test]
fn batch_composition_change_bumps_only_binding_generation() {
    // The table lives in `tenta-plan::change` and is enumerated by that crate's own test. What is
    // checked here is that this crate's rebind moves the generation and nothing else.
    let mut registry = slot_registry();
    let (active, _, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let epoch = active.epoch();
    let bindings = active.bindings().clone();
    let slot = BoundExecutableSlot::new(active);
    let candidate = BoundExecutable::try_new(
        bindings,
        epoch,
        BindingGeneration::from_raw(2),
        hash("adapter-snapshot"),
        tenta_state::BindingAssociationHolder::empty(),
    )
    .expect("a stateless binding");
    let prepared = slot
        .prepare(candidate, Vec::new(), PreparationDeadline::at(10))
        .expect("a preparation");
    slot.publish(prepared).expect("the swap");
    assert_eq!(
        slot.generation().expect("a generation"),
        BindingGeneration::from_raw(2)
    );
    assert_eq!(slot.active().expect("active").epoch(), epoch);
}

#[test]
fn plan_epoch_change_requires_full_rebind_at_safe_point() {
    let protocol = BatchMutationProtocol::new(mutation_capabilities(2));
    // There is no entry point that changes an epoch without a safe point: the parameter is not
    // optional, so "only at a committed safe point" is a fact about the signature.
    let source: String = include_str!("mutation.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let start = source
        .find("pub fn publish_epoch(")
        .expect("the entry point");
    let end = source[start..].find(')').expect("its arguments") + start;
    assert!(
        source[start..end].contains("safe_point: &CommittedSafePointRef"),
        "an epoch can be published without a safe point"
    );
    assert_eq!(
        source.matches("pub fn publish_epoch(").count(),
        1,
        "there is a second way to publish an epoch"
    );

    let authority = StandingOn(hash("committed-safe-point"));
    let safe_point = CommittedSafePointRef::attested_by(&authority, hash("committed-safe-point"))
        .expect("the authority stands on it");
    assert_eq!(
        protocol
            .publish_epoch(&safe_point, PlanEpoch::from_raw(1), PlanEpoch::from_raw(2))
            .expect("a new epoch"),
        PlanEpoch::from_raw(2)
    );
    // And an epoch that does not move forward is not a new epoch.
    assert!(matches!(
        protocol.publish_epoch(&safe_point, PlanEpoch::from_raw(2), PlanEpoch::from_raw(2)),
        Err(ExecutorRefusal::EpochNotPublished { .. })
    ));

    // The reference is unforgeable rather than merely read. Round 2 of this test asserted that the
    // body no longer discarded the parameter, because reading it was all this crate could do while
    // `CommittedSafePointRef::of` was public and took any hash. It is not public any more: the only
    // constructor asks a `CommittedSafePointAuthority`, so a value that failed the check does not
    // exist to be passed to either door, and the body has nothing left to read.
    let source: String = include_str!("mutation.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !source.contains("pub const fn of("),
        "a committed safe point can still be named without an authority"
    );
    assert_eq!(
        source.matches("impl CommittedSafePointRef {").count(),
        1,
        "there is a second inherent impl block that could add a constructor"
    );
    assert_eq!(
        source.matches("    ) -> ExecutorResult<Self> {").count(),
        1,
        "there is a second way to build a committed safe point reference"
    );
    // And the check the surviving constructor makes on its own, before any store is asked.
    assert_eq!(
        CommittedSafePointRef::attested_by(
            &authority,
            ContentHash::new(
                tenta_core_types::SchemaId::new("committed-safe-point", 1).expect("a schema"),
                [0_u8; 32],
            ),
        ),
        Err(ExecutorRefusal::SafePointNotAttested)
    );
}

#[test]
fn a_stale_lease_cannot_revoke_the_slot_it_used_to_hold() {
    // `revoke` took a `&RequestSlotLease`, used `.slot()` and checked nothing else. So a holder of
    // a lease for a slot that had already been released, zeroized and re-acquired by a different
    // request could reach `BatchMutationProtocol::leave` and drive the *new* occupant's active slot
    // into `Revoking` — the exact ABA the lease type exists to prevent, and the one its sibling
    // `admit_work` already refused.
    let protocol = BatchMutationProtocol::new(mutation_capabilities(2));
    let mut registry = slot_registry();
    let slot = RequestSlotId::new(0);

    let first = protocol
        .join(
            &mut registry,
            slot,
            PlanEpoch::from_raw(1),
            slot_request(1),
            tenant(),
            context(),
            false,
        )
        .expect("the first occupancy");

    // The whole hand-over, step by step, exactly as the state machine requires it.
    protocol.leave(&mut registry, &first).expect("revocation");
    registry.begin_drain(slot).expect("the drain");
    registry.observe_fence(slot).expect("the fence");
    registry.begin_zeroization(slot).expect("zeroization began");
    registry.zeroize(slot).expect("the buffer was zeroized");
    registry.release(slot).expect("the slot was released");

    let second = protocol
        .join(
            &mut registry,
            slot,
            PlanEpoch::from_raw(2),
            slot_request(2),
            tenant(),
            context(),
            true,
        )
        .expect("the second occupancy");
    assert_ne!(first.generation(), second.generation());

    // The old holder tries to give up a slot that is no longer its own.
    assert!(
        matches!(
            protocol.leave(&mut registry, &first),
            Err(ExecutorRefusal::StaleSlotGeneration { .. })
        ),
        "a stale lease revoked somebody else's slot"
    );
    assert_eq!(
        registry.state_of(slot).expect("a state"),
        SlotLeaseState::Active,
        "the new occupant's slot was moved by the previous one's lease"
    );

    // And the live holder still can, so the check is not simply refusing everything.
    protocol
        .leave(&mut registry, &second)
        .expect("the live lease revokes");
}

#[test]
fn join_requires_released_slot_and_proof() {
    let protocol = BatchMutationProtocol::new(mutation_capabilities(2));
    let mut registry = slot_registry();

    // A slot that was never occupied has nothing to prove.
    let lease = protocol
        .join(
            &mut registry,
            RequestSlotId::new(0),
            PlanEpoch::from_raw(1),
            slot_request(1),
            tenant(),
            context(),
            false,
        )
        .expect("a fresh slot");

    // While it is occupied, nobody else may take it.
    assert!(matches!(
        protocol.join(
            &mut registry,
            RequestSlotId::new(0),
            PlanEpoch::from_raw(1),
            slot_request(2),
            tenant(),
            context(),
            true
        ),
        Err(ExecutorRefusal::SlotNotReleased { .. })
    ));

    // Part-way through the hand-over it is still not free.
    protocol.leave(&mut registry, &lease).expect("revocation");
    registry.begin_drain(lease.slot()).expect("the drain");
    assert!(matches!(
        protocol.join(
            &mut registry,
            RequestSlotId::new(0),
            PlanEpoch::from_raw(1),
            slot_request(2),
            tenant(),
            context(),
            true
        ),
        Err(ExecutorRefusal::SlotNotReleased { .. })
    ));

    registry.observe_fence(lease.slot()).expect("the fence");
    registry
        .begin_zeroization(lease.slot())
        .expect("zeroization");
    registry.zeroize(lease.slot()).expect("the bytes");
    registry.release(lease.slot()).expect("the slot is free");
    protocol
        .join(
            &mut registry,
            RequestSlotId::new(0),
            PlanEpoch::from_raw(1),
            slot_request(2),
            tenant(),
            context(),
            true,
        )
        .expect("a released slot with a proof on file");

    // A backend without an active mask does not get a join.
    let closed = BatchMutationProtocol::new(restricted_capabilities());
    let mut fresh = slot_registry();
    assert_eq!(
        closed
            .join(
                &mut fresh,
                RequestSlotId::new(0),
                PlanEpoch::from_raw(1),
                slot_request(1),
                tenant(),
                context(),
                false
            )
            .map(|_| ()),
        Err(ExecutorRefusal::MutationNotAdmitted {
            kind: BatchMutationKind::Join,
        })
    );
}

#[test]
fn leave_does_not_publish_vacant_before_released() {
    let protocol = BatchMutationProtocol::new(mutation_capabilities(2));
    let mut registry = slot_registry();
    let lease = occupy(&mut registry, 0, 1);

    // Every state short of released refuses to produce a vacant entry, so the intermediate states
    // have no representation in a batch index at all.
    for step in 0..4 {
        assert!(
            matches!(
                protocol.vacant_entry(
                    &registry,
                    lease.slot(),
                    BatchIndex::new(0),
                    BatchIndex::new(0)
                ),
                Err(ExecutorRefusal::VacantSlotNotReleased { .. })
            ),
            "a vacant entry was built at step {step}"
        );
        match step {
            0 => protocol.leave(&mut registry, &lease).expect("revocation"),
            1 => registry.begin_drain(lease.slot()).expect("the drain"),
            2 => registry.observe_fence(lease.slot()).expect("the fence"),
            _ => registry
                .begin_zeroization(lease.slot())
                .expect("zeroization"),
        }
    }
    registry.zeroize(lease.slot()).expect("the bytes");
    registry.release(lease.slot()).expect("the slot is free");
    let entry = protocol
        .vacant_entry(
            &registry,
            lease.slot(),
            BatchIndex::new(0),
            BatchIndex::new(0),
        )
        .expect("a released slot");
    assert_eq!(entry.zeroed_slot().slot(), lease.slot());
}

#[test]
fn delta_exceeding_limit_is_split() {
    let protocol = BatchMutationProtocol::new(mutation_capabilities(2));
    let delta = BatchDelta::new(
        (0..5_u32)
            .map(|slot| BatchMutation::Leave {
                slot: RequestSlotId::new(slot),
            })
            .collect(),
    );
    let split = protocol.split(delta).expect("a split");
    // Split, not truncated: every change the scheduler asked for is still there.
    assert_eq!(split.len(), 3);
    assert_eq!(
        split.iter().map(BatchDelta::len).collect::<Vec<_>>(),
        vec![2, 2, 1]
    );
    assert_eq!(split.iter().map(BatchDelta::len).sum::<usize>(), 5);

    // A kind the backend did not declare is refused rather than split.
    let closed = BatchMutationProtocol::new(restricted_capabilities());
    assert_eq!(
        closed
            .split(BatchDelta::new(vec![BatchMutation::Compact {
                slot: RequestSlotId::new(0),
                to: BatchIndex::new(1),
            }]))
            .map(|_| ()),
        Err(ExecutorRefusal::MutationNotAdmitted {
            kind: BatchMutationKind::Compact,
        })
    );
    // A backend that admits no change per step admits no batching, and the protocol says so rather
    // than dividing by it. The declaration is `tenta-device`'s, which also knows this: its own
    // `missing_for_continuous_batching` names the same gap.
    let starved = BatchMutationProtocol::new(BatchMutationCapabilities {
        max_changes_per_step: 0,
        ..mutation_capabilities(2)
    });
    assert_eq!(
        starved.split(BatchDelta::new(vec![BatchMutation::Leave {
            slot: RequestSlotId::new(0),
        }])),
        Err(ExecutorRefusal::MutationLimitIsZero)
    );
    assert!(
        BatchMutationCapabilities {
            max_changes_per_step: 0,
            ..mutation_capabilities(2)
        }
        .missing_for_continuous_batching()
        .contains(&tenta_device::concurrency::BatchMutationRequirement::ChangeBudget)
    );
}

#[test]
fn shape_variant_placement_partitioning_or_transfer_change_publishes_new_plan_epoch() {
    // The classification table is `tenta-plan`'s and is enumerated there by
    // `plan_change_classification_is_total`. What is checked here is the executor's half: a binding
    // planned under one epoch is not the binding to execute under the next one, so an epoch change
    // forces a full rebind rather than a generation bump.
    let mut registry = slot_registry();
    let (active, schema, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let schema_hash = schema.canonical_hash().clone();
    let snapshot = active.adapter_snapshot().clone();

    active
        .still_valid(&registry, PlanEpoch::from_raw(1), &schema_hash, &snapshot)
        .expect("its own epoch");
    assert_eq!(
        active.still_valid(&registry, PlanEpoch::from_raw(2), &schema_hash, &snapshot),
        Err(ExecutorRefusal::EpochNotPublished {
            published: PlanEpoch::from_raw(2),
            submitted: PlanEpoch::from_raw(1),
        })
    );
    // A schema change and an adapter snapshot change invalidate it too; a slot generation that
    // moved is the fourth. Those four and nothing else.
    assert!(matches!(
        active.still_valid(
            &registry,
            PlanEpoch::from_raw(1),
            &hash("other schema"),
            &snapshot
        ),
        Err(ExecutorRefusal::Plan(
            tenta_plan::PlanRefusal::BindingSchemaMismatch
        ))
    ));
    assert_eq!(
        active.still_valid(
            &registry,
            PlanEpoch::from_raw(1),
            &schema_hash,
            &hash("other adapters")
        ),
        Err(ExecutorRefusal::AdapterSnapshotMoved)
    );
}

#[test]
fn exact_relocation_changes_neither_counter() {
    // An exact relocation moves a representation generation, and a binding never named one — so it
    // survives, and neither the plan epoch nor the binding generation moves. `tenta-plan`'s
    // `exact_relocation_advances_neither_counter` is the classification half of the same rule.
    let mut registry = slot_registry();
    let (active, schema, _) = bound_executable(&mut registry, BindingGeneration::from_raw(1));
    let schema_hash = schema.canonical_hash().clone();
    let snapshot = active.adapter_snapshot().clone();
    let epoch = active.epoch();
    let generation = active.generation();

    let slot = BoundExecutableSlot::new(active);
    // The relocation happens underneath; nothing about it is a field of the binding.
    slot.active()
        .expect("active")
        .still_valid(&registry, epoch, &schema_hash, &snapshot)
        .expect("a relocation the binding never named");
    assert_eq!(slot.generation().expect("a generation"), generation);
    assert_eq!(slot.active().expect("active").epoch(), epoch);

    // Structurally: a durable binding carries no version, fingerprint, lineage root, encoding-map
    // root or representation generation. Chapter 22 forbids all five, and the struct has none.
    let source: String = include_str!("bindings.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let start = source
        .find("pub struct LogicalStateBinding {")
        .expect("the binding");
    let end = source[start..].find('}').expect("its end") + start;
    let fields = &source[start..end];
    for forbidden in [
        "version",
        "fingerprint",
        "lineage",
        "encoding_map",
        "representation_generation",
    ] {
        assert!(
            !fields.contains(forbidden),
            "a durable state binding carries a {forbidden}"
        );
    }
}

// ---- the submit boundary: region, bind, authorized execution --------------------------------------
//
// `ARCHITECTURE.md:2708`-`:2745` describes three steps and the tree had none of them. What follows
// tests each step's own refusals, and the mutation that each test catches is recorded in
// `evidence/TF-P02-017/round-5-submit-boundary.md`.

/// A region that attaches to whatever it is given and reports the snapshot it was told to report.
///
/// The stub declares its capabilities rather than pretending to compile anything, which is what the
/// card's `Out of scope` asks for: "the tests use a backend stub that declares capabilities".
struct TestRegion {
    descriptor: ExecutableDescriptor,
    path: tenta_device::AdapterPathId,
    attaches_to: ContentHash,
}

impl BackendExecutableRegion for TestRegion {
    fn descriptor(&self) -> &ExecutableDescriptor {
        &self.descriptor
    }

    fn adapter_path(&self) -> tenta_device::AdapterPathId {
        self.path.clone()
    }

    fn attach(&self, _bindings: &ExecutionBindings) -> ExecutorResult<ContentHash> {
        Ok(self.attaches_to.clone())
    }
}

fn adapter_path() -> tenta_device::AdapterPathId {
    use tenta_device::{AdapterInstanceId, AdapterPathId, AdapterPathKind};
    AdapterPathId::new(
        tenta_core_types::PhysicalDeviceId::new(1).expect("a physical device"),
        AdapterPathKind::new("fixture", 1).expect("a canonical path kind"),
        AdapterInstanceId::new(1).expect("an instance"),
    )
}

fn region_for(schema: &BindingSchema, cardinality: u32, phase: ExecutionPhase) -> TestRegion {
    TestRegion {
        descriptor: ExecutableDescriptor::new(
            BindingSchemaId::new("decode-v1").expect("a schema id"),
            schema.canonical_hash().clone(),
            phase,
            cardinality,
            PlanEpoch::from_raw(1),
            hash("adapter-snapshot"),
        ),
        path: adapter_path(),
        attaches_to: hash("adapter-snapshot"),
    }
}

/// A valid set of bindings over the four-slot fixture, checked.
fn checked_bindings(registry: &mut SlotRegistry) -> (ExecutionBindings, BindingSchema) {
    let (draft, _, _) = bindings_draft(registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let admissions = admissions_for(&draft);
    let bindings = ExecutionBindings::bind(&schema, &declared, draft, registry, admissions)
        .expect("valid bindings");
    (bindings, schema)
}

fn checked_stateless_bindings(registry: &mut SlotRegistry) -> (ExecutionBindings, BindingSchema) {
    let (draft, _, _) = stateless_bindings_draft(registry);
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let bindings = ExecutionBindings::bind(
        &schema,
        &declared,
        draft.clone(),
        registry,
        admissions_for(&draft),
    )
    .expect("valid stateless bindings");
    (bindings, schema)
}

#[test]
fn a_region_refuses_bindings_that_are_not_its_own() {
    let mut registry = slot_registry();
    let (bindings, schema) = checked_stateless_bindings(&mut registry);

    // The region it was compiled for takes them.
    let region = region_for(&schema, 4, ExecutionPhase::Decode);
    let bound = region.bind(bindings.clone()).expect("its own bindings");
    assert_eq!(bound.generation(), BindingGeneration::initial());
    assert_eq!(bound.epoch(), PlanEpoch::from_raw(1));

    // A region for the other phase does not. Prefill and decode are separate executable graphs
    // with separate kernels and separate shape classes; the fields have the same names in both.
    let other_phase = region_for(&schema, 4, ExecutionPhase::Prefill);
    assert_eq!(
        other_phase.bind(bindings.clone()).map(|_| ()),
        Err(ExecutorRefusal::RegionPhaseMismatch {
            declared: ExecutionPhase::Prefill,
            bound: ExecutionPhase::Decode,
        })
    );

    // Nor a region with a different number of batch slots.
    let other_size = region_for(&schema, 8, ExecutionPhase::Decode);
    assert_eq!(
        other_size.bind(bindings.clone()).map(|_| ()),
        Err(ExecutorRefusal::RegionCardinalityMismatch {
            declared: 8,
            bound: 4,
        })
    );

    // Nor a region compiled against another schema, and this one is refused first: a field name
    // means nothing until the schema is the right one.
    let mut other_schema = region_for(&schema, 8, ExecutionPhase::Prefill);
    other_schema.descriptor = ExecutableDescriptor::new(
        BindingSchemaId::new("decode-v1").expect("a schema id"),
        hash("another schema"),
        ExecutionPhase::Prefill,
        8,
        PlanEpoch::from_raw(1),
        hash("adapter-snapshot"),
    );
    assert_eq!(
        other_schema.bind(bindings.clone()).map(|_| ()),
        Err(ExecutorRefusal::Plan(
            tenta_plan::PlanRefusal::BindingSchemaMismatch
        )),
        "the schema hash is compared before the phase and the cardinality"
    );

    // And a backend that attaches to a different adapter snapshot than it declared says so and is
    // refused, rather than handing back a binding whose `still_valid` would fail later.
    let mut moved = region_for(&schema, 4, ExecutionPhase::Decode);
    moved.attaches_to = hash("another adapter snapshot");
    assert_eq!(
        moved.bind(bindings).map(|_| ()),
        Err(ExecutorRefusal::AdapterSnapshotMoved)
    );
}

/// The state resolver, as a stub that answers with whatever it was told to answer.
type ResolverAnswer = dyn Fn(SubmissionIntentId, &[SubmitPrecondition]) -> ExecutorResult<StateResolution>
    + Send
    + Sync;

struct TestResolver {
    answer: Box<ResolverAnswer>,
}

impl StateSubmitResolver for TestResolver {
    fn compare_and_resolve(
        &self,
        intent: SubmissionIntentId,
        preconditions: &[SubmitPrecondition],
    ) -> ExecutorResult<StateResolution> {
        (self.answer)(intent, preconditions)
    }
}

fn submit_intent() -> SubmissionIntentId {
    SubmissionIntentId::new(41).expect("an intent")
}

fn submit_attempt() -> OperationAttemptKey {
    attempt_key(
        BackendOperationKind::ExecuteRegion,
        1,
        BackendIncarnationId::new(1).expect("an incarnation"),
        AttemptRecoveryDomainId::new(1).expect("a domain"),
    )
}

/// One precondition per logical state the bindings own, in the fixture's order.
fn preconditions_for(bindings: &ExecutionBindings) -> Vec<SubmitPrecondition> {
    bindings
        .request_slots()
        .iter()
        .flat_map(|slot| slot.states())
        .map(|state| {
            SubmitPrecondition::new(
                state.state(),
                hash(&format!("requirement-{}", state.state().get())),
                StateVersion::from_raw(9),
                tenta_core_types::WriterEpoch::from_raw(4),
                StepCommitAnchor::Previous {
                    commit: tenta_core_types::StepCommitId::new(5).expect("a commit"),
                    commit_hash: hash("anchor"),
                },
            )
        })
        .collect()
}

fn pin_for(precondition: &SubmitPrecondition, lease: u64) -> ResolvedStatePin {
    ResolvedStatePin::new(
        precondition.state(),
        precondition.requirement().clone(),
        precondition.expected_version(),
        precondition.expected_writer_epoch(),
        precondition.expected_commit().clone(),
        RepresentationId::new(lease).expect("a representation"),
        RepresentationGeneration::from_raw(1),
        hash("block-replica-set"),
        StateReadLeaseId::new(lease).expect("a lease"),
    )
}

fn resolution_for(preconditions: &[SubmitPrecondition]) -> StateResolution {
    let pins = preconditions
        .iter()
        .enumerate()
        .map(|(index, precondition)| pin_for(precondition, index as u64 + 1))
        .collect();
    StateResolution::seal(submit_intent(), preconditions, pins).expect("a whole resolution")
}

#[test]
fn a_resolution_answers_every_precondition_with_the_requirement_it_asked_for() {
    let mut registry = slot_registry();
    let (bindings, _) = checked_bindings(&mut registry);
    let preconditions = preconditions_for(&bindings);
    assert_eq!(preconditions.len(), 2, "one state per occupied slot");

    // The whole answer seals, and its snapshot is the hash of its own contents rather than a label.
    let whole = resolution_for(&preconditions);
    assert_eq!(whole.pins().len(), 2);

    // A precondition left unanswered.
    let short = vec![pin_for(&preconditions[0], 1)];
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, short).map(|_| ()),
        Err(ExecutorRefusal::PreconditionNotResolved {
            state: preconditions[1].state().get()
        })
    );

    // A pin for a state nothing asked about.
    let unasked = SubmitPrecondition::new(
        LogicalStateRef::new(99).expect("a state"),
        hash("requirement-99"),
        StateVersion::from_raw(9),
        tenta_core_types::WriterEpoch::from_raw(4),
        preconditions[0].expected_commit().clone(),
    );
    let mut extra: Vec<ResolvedStatePin> = preconditions
        .iter()
        .enumerate()
        .map(|(index, precondition)| pin_for(precondition, index as u64 + 1))
        .collect();
    extra.push(pin_for(&unasked, 3));
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, extra).map(|_| ()),
        Err(ExecutorRefusal::ResolutionAnsweredAnUnaskedState { state: 99 })
    );

    // A pin resolved against another representation requirement. The arity is right, every field
    // looks like a field, and the execution would read a representation nobody required.
    let wrong_requirement = vec![
        ResolvedStatePin::new(
            preconditions[0].state(),
            hash("some other requirement"),
            preconditions[0].expected_version(),
            preconditions[0].expected_writer_epoch(),
            preconditions[0].expected_commit().clone(),
            RepresentationId::new(1).expect("a representation"),
            RepresentationGeneration::from_raw(1),
            hash("block-replica-set"),
            StateReadLeaseId::new(1).expect("a lease"),
        ),
        pin_for(&preconditions[1], 2),
    ];
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, wrong_requirement).map(|_| ()),
        Err(ExecutorRefusal::ResolutionDoesNotMatchRequirement {
            state: preconditions[0].state().get()
        })
    );

    // A pin at the next version. This is the exact case chapter 22 says is resolved per submit:
    // `N → N+1` does not invalidate the binding, and it does not satisfy a precondition on `N`.
    let moved_version = vec![
        ResolvedStatePin::new(
            preconditions[0].state(),
            preconditions[0].requirement().clone(),
            StateVersion::from_raw(10),
            preconditions[0].expected_writer_epoch(),
            preconditions[0].expected_commit().clone(),
            RepresentationId::new(1).expect("a representation"),
            RepresentationGeneration::from_raw(1),
            hash("block-replica-set"),
            StateReadLeaseId::new(1).expect("a lease"),
        ),
        pin_for(&preconditions[1], 2),
    ];
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, moved_version).map(|_| ()),
        Err(ExecutorRefusal::ResolutionVersionMoved {
            state: preconditions[0].state().get(),
            expected: 9,
            resolved: 10,
        })
    );

    // A pin under another writer.
    let moved_writer = vec![
        ResolvedStatePin::new(
            preconditions[0].state(),
            preconditions[0].requirement().clone(),
            preconditions[0].expected_version(),
            tenta_core_types::WriterEpoch::from_raw(5),
            preconditions[0].expected_commit().clone(),
            RepresentationId::new(1).expect("a representation"),
            RepresentationGeneration::from_raw(1),
            hash("block-replica-set"),
            StateReadLeaseId::new(1).expect("a lease"),
        ),
        pin_for(&preconditions[1], 2),
    ];
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, moved_writer).map(|_| ()),
        Err(ExecutorRefusal::ResolutionWriterEpochMoved {
            state: preconditions[0].state().get(),
            expected: 4,
            resolved: 5,
        })
    );

    // A pin behind another commit.
    let moved_anchor = vec![
        ResolvedStatePin::new(
            preconditions[0].state(),
            preconditions[0].requirement().clone(),
            preconditions[0].expected_version(),
            preconditions[0].expected_writer_epoch(),
            StepCommitAnchor::Previous {
                commit: tenta_core_types::StepCommitId::new(6).expect("a commit"),
                commit_hash: hash("another anchor"),
            },
            RepresentationId::new(1).expect("a representation"),
            RepresentationGeneration::from_raw(1),
            hash("block-replica-set"),
            StateReadLeaseId::new(1).expect("a lease"),
        ),
        pin_for(&preconditions[1], 2),
    ];
    assert_eq!(
        StateResolution::seal(submit_intent(), &preconditions, moved_anchor).map(|_| ()),
        Err(ExecutorRefusal::ResolutionAnchorMoved {
            state: preconditions[0].state().get()
        })
    );
}

#[test]
fn a_resolvers_answer_is_checked_before_it_is_used() {
    let mut registry = slot_registry();
    let (bindings, _) = checked_bindings(&mut registry);
    let preconditions = preconditions_for(&bindings);

    // An honest resolver.
    let honest = TestResolver {
        answer: Box::new(|intent, preconditions| {
            let pins = preconditions
                .iter()
                .enumerate()
                .map(|(index, precondition)| pin_for(precondition, index as u64 + 1))
                .collect();
            StateResolution::seal(intent, preconditions, pins)
        }),
    };
    let resolved =
        resolve_for_submit(&honest, submit_intent(), &preconditions).expect("a checked resolution");
    assert_eq!(resolved.intent(), submit_intent());

    // A resolver answering with somebody else's resolution. The pins are whole and the snapshot is
    // its own contents' hash; what is wrong is that it is not this attempt's.
    let elsewhere = TestResolver {
        answer: Box::new(|_intent, preconditions| {
            let other = SubmissionIntentId::new(42).expect("another intent");
            let pins = preconditions
                .iter()
                .enumerate()
                .map(|(index, precondition)| pin_for(precondition, index as u64 + 1))
                .collect();
            StateResolution::seal(other, preconditions, pins)
        }),
    };
    assert_eq!(
        resolve_for_submit(&elsewhere, submit_intent(), &preconditions).map(|_| ()),
        Err(ExecutorRefusal::ResolutionForAnotherIntent {
            expected: submit_intent(),
            resolved: SubmissionIntentId::new(42).expect("another intent"),
        })
    );

    // A resolver whose answer is for a narrower question than the one it was asked. It seals
    // legitimately against the one precondition it kept, so the value is well-formed; recomputing
    // the snapshot against the preconditions actually asked is what catches it.
    let narrowed = TestResolver {
        answer: Box::new(|intent, preconditions| {
            let first = &preconditions[..1];
            let pins = vec![pin_for(&first[0], 1)];
            StateResolution::seal(intent, first, pins)
        }),
    };
    assert_eq!(
        resolve_for_submit(&narrowed, submit_intent(), &preconditions).map(|_| ()),
        Err(ExecutorRefusal::PreconditionNotResolved {
            state: preconditions[1].state().get()
        })
    );
}

#[test]
fn submit_admissions_must_carry_the_submit_operation_kind() {
    let mut registry = slot_registry();
    let (bindings, _) = checked_bindings(&mut registry);
    let preconditions = preconditions_for(&bindings);
    let publications = hash("publication contracts");

    // The tokens `bind()` consumed are `Bind` tokens. Offering them again at submit time is
    // offering an authorisation for an operation that already happened — and before the token
    // carried a kind, they were the same value and this was indistinguishable from the right one.
    let rebound = admissions_of(bindings.request_slots(), SlotOperationKind::Bind);
    assert_eq!(
        AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            rebound,
            resolution_for(&preconditions),
            publications.clone(),
        )
        .map(|_| ()),
        Err(ExecutorRefusal::AdmissionForAnotherOperation {
            slot: 0,
            expected: SlotOperationKind::Submit,
            found: SlotOperationKind::Bind,
        })
    );

    // The same vector minted for `Submit` is admitted.
    AuthorizedExecutionContext::authorize(
        &bindings,
        submit_intent(),
        submit_attempt(),
        admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
        resolution_for(&preconditions),
        publications,
    )
    .expect("submit tokens authorise a submit");
}

#[test]
fn submit_admissions_cover_exactly_occupied_entries_at_submit_time() {
    let mut registry = slot_registry();
    let (bindings, _) = checked_bindings(&mut registry);
    let preconditions = preconditions_for(&bindings);
    let publications = hash("publication contracts");

    let authorize = |admissions: Vec<SlotAdmission>| {
        AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            admissions,
            resolution_for(&preconditions),
            publications.clone(),
        )
        .map(|_| ())
    };

    // A token for a vacant position.
    let mut extra = admissions_of(bindings.request_slots(), SlotOperationKind::Submit);
    extra.push(SlotAdmission::issue(
        SlotOperationKind::Submit,
        RequestSlotId::new(2),
        SlotGeneration::initial(),
        slot_request(1),
        tenant(),
        context(),
        9,
    ));
    assert_eq!(
        authorize(extra),
        Err(ExecutorRefusal::AdmissionForVacantSlot { slot: 2 })
    );

    // An occupied entry with no token.
    let mut short = admissions_of(bindings.request_slots(), SlotOperationKind::Submit);
    short.pop();
    assert_eq!(
        authorize(short),
        Err(ExecutorRefusal::AdmissionMissingForSlot { slot: 1 })
    );

    // A token whose claims are another request's.
    let wrong = vec![
        SlotAdmission::issue(
            SlotOperationKind::Submit,
            bindings.request_slots()[0].slot(),
            bindings.request_slots()[0].generation(),
            slot_request(4242),
            tenant(),
            context(),
            1,
        ),
        SlotAdmission::issue(
            SlotOperationKind::Submit,
            bindings.request_slots()[1].slot(),
            bindings.request_slots()[1].generation(),
            bindings.request_slots()[1].request(),
            tenant(),
            context(),
            2,
        ),
    ];
    assert_eq!(
        authorize(wrong),
        Err(ExecutorRefusal::AdmissionClaimsDoNotMatchSlot { slot: 0 })
    );
}

#[test]
fn an_authorized_submit_resolves_exactly_the_states_its_slots_own() {
    let mut registry = slot_registry();
    let (bindings, _) = checked_bindings(&mut registry);
    let preconditions = preconditions_for(&bindings);
    let publications = hash("publication contracts");

    // A pin for a state no occupied slot owns. This is what "nothing can be resolved from a
    // `Vacant`" is as a check: a vacant position owns nothing, so a pin whose state no request
    // slot names has no owner in this batch at all.
    let orphan = SubmitPrecondition::new(
        LogicalStateRef::new(77).expect("a state"),
        hash("requirement-77"),
        StateVersion::from_raw(9),
        tenta_core_types::WriterEpoch::from_raw(4),
        preconditions[0].expected_commit().clone(),
    );
    let mut widened = preconditions.clone();
    widened.push(orphan);
    assert_eq!(
        AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
            resolution_for(&widened),
            publications.clone(),
        )
        .map(|_| ()),
        Err(ExecutorRefusal::ResolvedStateHasNoOwner { state: 77 })
    );

    // And a bound state the submit resolved nothing for. The execution would read it at whatever
    // version it happened to find, which is the indirection working and nobody checking it.
    let narrowed = &preconditions[..1];
    assert_eq!(
        AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
            resolution_for(narrowed),
            publications.clone(),
        )
        .map(|_| ()),
        Err(ExecutorRefusal::BoundStateNotResolved {
            state: preconditions[1].state().get()
        })
    );

    // And a submit that declares no publication contracts at all.
    assert_eq!(
        AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
            resolution_for(&preconditions),
            ContentHash::new(
                SchemaId::new("publication-contract-set", 1).expect("a schema"),
                [0_u8; 32],
            ),
        )
        .map(|_| ()),
        Err(ExecutorRefusal::PublicationContractsNotDeclared)
    );

    // The whole thing, authorized.
    let context = AuthorizedExecutionContext::authorize(
        &bindings,
        submit_intent(),
        submit_attempt(),
        admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
        resolution_for(&preconditions),
        publications,
    )
    .expect("a whole submit");
    assert_eq!(context.admissions().len(), 2);
    assert_eq!(context.resolution().pins().len(), 2);
}

#[test]
fn an_executable_refuses_a_context_authorized_against_other_bindings() {
    let mut registry = slot_registry();
    let (bound, _, _) = stateful_bound_executable(&mut registry, BindingGeneration::initial());
    let bindings = bound.bindings().clone();
    let preconditions = preconditions_for(&bindings);
    let publications = hash("publication contracts");
    // Its own context executes, and the submission carries the three things chapter 22 names.
    let context = AuthorizedExecutionContext::authorize(
        &bindings,
        submit_intent(),
        submit_attempt(),
        admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
        resolution_for(&preconditions),
        publications.clone(),
    )
    .expect("a whole submit");
    let snapshot = context.resolution().snapshot().clone();
    let submission = bound.execute(context).expect("an authorized execution");
    assert_eq!(submission.intent(), submit_intent());
    assert_eq!(submission.attempt(), &submit_attempt());
    assert_eq!(submission.snapshot(), &snapshot);
    assert_eq!(submission.generation(), BindingGeneration::initial());
    assert_eq!(submission.active_mask(), &[true, true, false, false]);
    assert_eq!(submission.leases().len(), 2);

    // The callback returns them unchanged, or it is refused.
    submission
        .accept_callback(submit_intent(), &submit_attempt(), &snapshot)
        .expect("the three values it was given");
    assert_eq!(
        submission.accept_callback(
            submit_intent(),
            &submit_attempt(),
            &hash("another snapshot")
        ),
        Err(ExecutorRefusal::CallbackDoesNotMatchSubmission {
            intent: submit_intent()
        })
    );
    assert_eq!(
        submission.accept_callback(
            SubmissionIntentId::new(42).expect("another intent"),
            &submit_attempt(),
            &snapshot
        ),
        Err(ExecutorRefusal::CallbackDoesNotMatchSubmission {
            intent: submit_intent()
        })
    );

    // A context with the same schema and batch composition but swapped logical states is also
    // refused before a submission is built. The holder compares every state projection, not only
    // the schema and batch hashes.
    let lease0 = registry
        .lease_of(RequestSlotId::new(0))
        .expect("slot 0")
        .expect("lease 0");
    let lease1 = registry
        .lease_of(RequestSlotId::new(1))
        .expect("slot 1")
        .expect("lease 1");
    let swapped_draft = ExecutionBindingsDraft {
        schema_hash: bindings.schema_hash().clone(),
        executable: hash("executable"),
        artifact: hash("artifact"),
        model_snapshot: bindings.model_snapshot().clone(),
        phase: bindings.phase(),
        batch_index: bindings.batch_index().clone(),
        request_slots: vec![
            slot_binding_owning(0, &lease0, 100, 2, lease0.tenant(), scope(11)),
            slot_binding_owning(1, &lease1, 200, 1, lease1.tenant(), scope(11)),
        ],
        shared_fields: vec![BoundField::new(
            "weights",
            ResourceRegion::new(1, 0, 4096),
            AccessMode::ReadOnly,
        )],
    };
    let swapped_schema = bindings_schema();
    let swapped_declared = swapped_schema
        .binding_hash(&hash("executable"), &hash("artifact"))
        .expect("the swapped binding hash");
    let swapped = ExecutionBindings::bind(
        &swapped_schema,
        &swapped_declared,
        swapped_draft.clone(),
        &registry,
        admissions_for(&swapped_draft),
    )
    .expect("the swapped state projections have the same batch shape");
    assert_eq!(
        swapped.batch_index().canonical_hash(),
        bindings.batch_index().canonical_hash()
    );
    let swapped_preconditions = preconditions_for(&swapped);
    let swapped_context = AuthorizedExecutionContext::authorize(
        &swapped,
        submit_intent(),
        submit_attempt(),
        admissions_of(swapped.request_slots(), SlotOperationKind::Submit),
        resolution_for(&swapped_preconditions),
        publications.clone(),
    )
    .expect("a whole swapped context");
    assert_eq!(
        bound.execute(swapped_context).map(|_| ()),
        Err(ExecutorRefusal::State(
            tenta_state::StateRefusal::AssociationClaimMismatch
        ))
    );

    // A context authorized against another batch's bindings does not execute here. The schema is
    // the same schema and the fields have the same names; what differs is the composition — the
    // second batch's slots have been through a hand-over, so the leases and the slot generations
    // in its batch index are not the ones this executable was bound to.
    let mut other_registry = slot_registry();
    for slot in [0_u32, 1] {
        let lease = occupy(&mut other_registry, slot, 500 + u64::from(slot));
        hand_over(&mut other_registry, &lease);
    }
    let (other_bindings, _) = checked_bindings(&mut other_registry);
    assert_ne!(
        other_bindings.batch_index().canonical_hash(),
        bindings.batch_index().canonical_hash(),
        "the fixture produced two batches with the same composition"
    );
    let other_preconditions = preconditions_for(&other_bindings);
    let other_context = AuthorizedExecutionContext::authorize(
        &other_bindings,
        submit_intent(),
        submit_attempt(),
        admissions_of(other_bindings.request_slots(), SlotOperationKind::Submit),
        resolution_for(&other_preconditions),
        publications,
    )
    .expect("a whole submit against the other batch");
    assert_eq!(
        bound.execute(other_context).map(|_| ()),
        Err(ExecutorRefusal::ContextBindsAnotherExecutable)
    );
}

#[test]
fn authorized_submission_retains_association_after_bound_drop() {
    let mut registry = slot_registry();
    let submission = {
        let (bound, _, _) = stateful_bound_executable(&mut registry, BindingGeneration::initial());
        let bindings = bound.bindings().clone();
        let preconditions = preconditions_for(&bindings);
        let context = AuthorizedExecutionContext::authorize(
            &bindings,
            submit_intent(),
            submit_attempt(),
            admissions_of(bindings.request_slots(), SlotOperationKind::Submit),
            resolution_for(&preconditions),
            hash("publication contracts"),
        )
        .expect("a whole submit");
        bound.execute(context).expect("an authorized execution")
    };
    let holder = submission.association_weak_for_test();
    assert!(
        holder.upgrade().is_some(),
        "the submission retains its holder"
    );
    submission
        .accept_callback(submit_intent(), &submit_attempt(), submission.snapshot())
        .expect("the retained association owner");
    drop(submission);
    assert!(
        holder.upgrade().is_none(),
        "the submission released its holder"
    );
}

#[test]
fn state_association_projections_refuse_over_limit_before_collection_growth() {
    let mut registry = slot_registry();
    let (mut draft, first, second) = stateless_bindings_draft(&mut registry);
    let mut heavy = stateless_slot_binding(0, &first, 100);
    for state in 1..=tenta_state::MAX_BINDING_ASSOCIATIONS + 1 {
        heavy = heavy.with_state(LogicalStateBinding::new(
            StateSlot::new(1),
            LogicalStateRef::new(state as u64).expect("a state"),
            first.tenant(),
            scope(11),
            AccessMode::ReadWrite,
            constraint(),
        ));
    }
    draft.request_slots = vec![heavy, stateless_slot_binding(1, &second, 200)];
    let schema = bindings_schema();
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let bindings = ExecutionBindings::bind(
        &schema,
        &declared,
        draft.clone(),
        &registry,
        admissions_for(&draft),
    )
    .expect("the binding itself has no association-cap responsibility");
    assert_eq!(
        bindings.state_association_projections(),
        Err(ExecutorRefusal::State(
            tenta_state::StateRefusal::AssociationLimitExceeded {
                limit: tenta_state::MAX_BINDING_ASSOCIATIONS,
            }
        ))
    );
}

#[test]
fn state_association_projections_match_independent_expected_claims() {
    let mut registry = slot_registry();
    for slot in [1_u32, 3] {
        let lease = occupy(&mut registry, slot, 90 + u64::from(slot));
        hand_over(&mut registry, &lease);
    }
    let first = occupy(&mut registry, 0, 1);
    let second = registry
        .acquire(
            RequestSlotId::new(2),
            PlanEpoch::from_raw(1),
            slot_request(2),
            TenantId::new(9).expect("the second tenant"),
            SecurityContextId::new(4).expect("the second context"),
        )
        .expect("the slot is free");
    let protocol = BatchMutationProtocol::new(mutation_capabilities(4));
    let entries = vec![
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(0),
            BatchIndex::new(0),
            RequestSlotIndex::new(0),
            &first,
        )),
        BatchIndexEntry::Occupied(OccupiedBatchIndexEntry::of(
            BatchIndex::new(1),
            BatchIndex::new(2),
            RequestSlotIndex::new(1),
            &second,
        )),
        BatchIndexEntry::Vacant(
            protocol
                .vacant_entry(
                    &registry,
                    RequestSlotId::new(1),
                    BatchIndex::new(2),
                    BatchIndex::new(1),
                )
                .expect("the first vacant entry"),
        ),
        BatchIndexEntry::Vacant(
            protocol
                .vacant_entry(
                    &registry,
                    RequestSlotId::new(3),
                    BatchIndex::new(3),
                    BatchIndex::new(3),
                )
                .expect("the second vacant entry"),
        ),
    ];
    let batch_index = BatchIndexBinding::build(entries, &registry).expect("a batch index");
    let schema = bindings_schema();
    let second_constraint = StateRepresentationConstraint::new(
        StateSlot::new(2),
        StateKind::KvCache,
        AccessMode::ReadOnly,
        BTreeSet::from([profile_ref("kv-at-rest")]),
        BTreeSet::from([StateLayoutClass::Paged]),
        BTreeSet::from([StateEncodingPhase::InUse]),
        ErrorTolerance::Exact,
    )
    .expect("a distinct constraint");
    let draft = ExecutionBindingsDraft {
        schema_hash: schema.canonical_hash().clone(),
        executable: hash("executable"),
        artifact: hash("artifact"),
        model_snapshot: ModelSnapshotBinding::new(hash("weights"), hash("snapshot")),
        phase: ExecutionPhase::Decode,
        batch_index,
        request_slots: vec![
            slot_binding_owning(0, &first, 100, 101, first.tenant(), scope(11)),
            RequestSlotBinding::of(RequestSlotIndex::new(1), &second, claims_for(&second))
                .expect("claims match lease")
                .with_field(BoundField::new(
                    "token-ids",
                    ResourceRegion::new(200, 0, 64),
                    AccessMode::ReadOnly,
                ))
                .with_field(BoundField::new(
                    "logits",
                    ResourceRegion::new(200, 64, 64),
                    AccessMode::WriteOnly,
                ))
                .with_state(LogicalStateBinding::new(
                    StateSlot::new(2),
                    LogicalStateRef::new(202).expect("a state"),
                    second.tenant(),
                    scope(12),
                    AccessMode::ReadOnly,
                    second_constraint.clone(),
                )),
        ],
        shared_fields: vec![BoundField::new(
            "weights",
            ResourceRegion::new(1, 0, 4096),
            AccessMode::ReadOnly,
        )],
    };
    let declared = schema
        .binding_hash(&draft.executable, &draft.artifact)
        .expect("a binding hash");
    let admissions = admissions_for(&draft);
    let bindings = ExecutionBindings::bind(&schema, &declared, draft, &registry, admissions)
        .expect("the independently specified bindings are valid");

    let expected = vec![
        tenta_state::StateAssociationClaim::new(
            tenta_state::RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            tenta_state::StateId::new(101).expect("a state id"),
            slot_request(1),
            TenantId::new(7).expect("the first tenant"),
            tenta_state::SecurityScopeId::new(11).expect("the first scope"),
            AccessMode::ReadWrite,
            constraint()
                .canonical_identity()
                .expect("the first identity"),
        ),
        tenta_state::StateAssociationClaim::new(
            tenta_state::RequestSlotProjection::new(1, 2),
            StateSlot::new(2),
            tenta_state::StateId::new(202).expect("a state id"),
            slot_request(2),
            TenantId::new(9).expect("the second tenant"),
            tenta_state::SecurityScopeId::new(12).expect("the second scope"),
            AccessMode::ReadOnly,
            second_constraint
                .canonical_identity()
                .expect("the second identity"),
        ),
    ];
    let actual = bindings
        .state_association_projections()
        .expect("state projections");
    assert_eq!(actual, expected);

    let mut wrong_outer_index = expected.clone();
    wrong_outer_index[1] = tenta_state::StateAssociationClaim::new(
        tenta_state::RequestSlotProjection::new(0, 2),
        StateSlot::new(2),
        tenta_state::StateId::new(202).expect("a state id"),
        slot_request(2),
        TenantId::new(9).expect("the second tenant"),
        tenta_state::SecurityScopeId::new(12).expect("the second scope"),
        AccessMode::ReadOnly,
        second_constraint
            .canonical_identity()
            .expect("the second identity"),
    );
    assert_ne!(actual, wrong_outer_index);

    let mut wrong_outer_id = expected.clone();
    wrong_outer_id[1] = tenta_state::StateAssociationClaim::new(
        tenta_state::RequestSlotProjection::new(1, 0),
        StateSlot::new(2),
        tenta_state::StateId::new(202).expect("a state id"),
        slot_request(2),
        TenantId::new(9).expect("the second tenant"),
        tenta_state::SecurityScopeId::new(12).expect("the second scope"),
        AccessMode::ReadOnly,
        second_constraint
            .canonical_identity()
            .expect("the second identity"),
    );
    assert_ne!(actual, wrong_outer_id);

    let mut wrong_scope = expected.clone();
    wrong_scope[1] = tenta_state::StateAssociationClaim::new(
        tenta_state::RequestSlotProjection::new(1, 2),
        StateSlot::new(2),
        tenta_state::StateId::new(202).expect("a state id"),
        slot_request(2),
        TenantId::new(9).expect("the second tenant"),
        tenta_state::SecurityScopeId::new(13).expect("a different scope"),
        AccessMode::ReadOnly,
        second_constraint
            .canonical_identity()
            .expect("the second identity"),
    );
    assert_ne!(actual, wrong_scope);

    let mut wrong_access = expected.clone();
    wrong_access[1] = tenta_state::StateAssociationClaim::new(
        tenta_state::RequestSlotProjection::new(1, 2),
        StateSlot::new(2),
        tenta_state::StateId::new(202).expect("a state id"),
        slot_request(2),
        TenantId::new(9).expect("the second tenant"),
        tenta_state::SecurityScopeId::new(12).expect("the second scope"),
        AccessMode::ReadWrite,
        second_constraint
            .canonical_identity()
            .expect("the second identity"),
    );
    assert_ne!(actual, wrong_access);
}

#[test]
fn stateful_executable_refuses_the_stateless_empty_association_holder() {
    let mut registry = slot_registry();
    let (bound, _, _) = stateful_bound_executable(&mut registry, BindingGeneration::initial());
    assert!(matches!(
        BoundExecutable::try_new(
            bound.bindings().clone(),
            bound.epoch(),
            bound.generation(),
            bound.adapter_snapshot().clone(),
            tenta_state::BindingAssociationHolder::empty(),
        ),
        Err(ExecutorRefusal::State(
            tenta_state::StateRefusal::AssociationClaimMismatch
        ))
    ));
}

/// `ARCHITECTURE.md:2765`'s last clause, which had no code and no test.
///
/// `admit_occupied` never read `ragged_metadata()` or `block_table()`, and `with_ragged` and
/// `with_block_table` had not one call anywhere in the repository — tests included. So four of the
/// five sentences of that line were implemented and the fifth, "offsets, sequence ranges and
/// block references are validated only within the resources of the entry's owner", was prose.
#[test]
fn ragged_and_block_extents_are_validated_inside_the_owners_resources() {
    let build = |first: OccupiedBatchIndexEntry, second: OccupiedBatchIndexEntry| {
        let mut registry = slot_registry();
        let (mut entries, _, _) = batch_of_two(&mut registry);
        // The fixture's two occupied entries, replaced with the ones under test. The vacant tail
        // is untouched: a vacant entry has no ragged metadata and no block table to validate,
        // because the type has no field for either.
        entries[0] = BatchIndexEntry::Occupied(first);
        entries[1] = BatchIndexEntry::Occupied(second);
        BatchIndexBinding::build(entries, &registry).map(|_| ())
    };
    let entry = |slot: u32| {
        let mut registry = slot_registry();
        let (entries, _, _) = batch_of_two(&mut registry);
        match entries
            .get(slot as usize)
            .expect("the fixture has two occupied entries")
        {
            BatchIndexEntry::Occupied(occupied) => occupied.clone(),
            BatchIndexEntry::Vacant(_) => unreachable!("the fixture's first two are occupied"),
        }
    };

    // Two owners, two disjoint runs of the packed batch, two disjoint sets of cache blocks.
    assert_eq!(
        build(
            entry(0)
                .with_ragged(RaggedSlotBinding::new(0, 12))
                .with_block_table(BlockTableSlotBinding::new(vec![4, 5, 6])),
            entry(1)
                .with_ragged(RaggedSlotBinding::new(12, 8))
                .with_block_table(BlockTableSlotBinding::new(vec![7, 8])),
        ),
        Ok(())
    );

    // A range covering no tokens. An occupied entry holds a request, and a request has tokens.
    assert_eq!(
        build(
            entry(0).with_ragged(RaggedSlotBinding::new(0, 0)),
            entry(1).with_ragged(RaggedSlotBinding::new(12, 8)),
        ),
        Err(ExecutorRefusal::RaggedRangeIsEmpty { slot: 0 })
    );

    // A range whose end does not fit in the index it is written in.
    assert_eq!(
        build(
            entry(0).with_ragged(RaggedSlotBinding::new(u32::MAX - 1, 4)),
            entry(1).with_ragged(RaggedSlotBinding::new(12, 8)),
        ),
        Err(ExecutorRefusal::RaggedRangeOverflows { slot: 0 })
    );

    // Two owners naming the same packed positions. One request's tokens are the other's, and both
    // ranges are individually well-formed.
    assert_eq!(
        build(
            entry(0).with_ragged(RaggedSlotBinding::new(0, 16)),
            entry(1).with_ragged(RaggedSlotBinding::new(12, 8)),
        ),
        Err(ExecutorRefusal::RaggedRangesOverlap {
            first: 0,
            second: 1
        })
    );

    // One owner naming a block twice.
    assert_eq!(
        build(
            entry(0).with_block_table(BlockTableSlotBinding::new(vec![4, 5, 4])),
            entry(1).with_block_table(BlockTableSlotBinding::new(vec![7])),
        ),
        Err(ExecutorRefusal::BlockNamedTwiceBySlot { slot: 0, block: 4 })
    );

    // And the sharp one: a cache block in two owners' tables. A paged KV cache's block table is
    // exactly the mapping from a sequence to the physical blocks it owns, so a block in two tables
    // is one request's attention reading another tenant's keys — with every offset in range and
    // every table well-formed on its own.
    assert_eq!(
        build(
            entry(0).with_block_table(BlockTableSlotBinding::new(vec![4, 5])),
            entry(1).with_block_table(BlockTableSlotBinding::new(vec![5, 6])),
        ),
        Err(ExecutorRefusal::BlockNamedByTwoSlots {
            block: 5,
            first: 0,
            second: 1,
        })
    );
}

/// The two builders that had no caller anywhere are called from production code now.
///
/// A source-reading test, because the failure it catches is exactly the one the previous round
/// recorded: a field with a builder, an accessor and no reader is a field nothing validates, and
/// nothing about the type says so.
#[test]
fn the_ragged_metadata_and_block_table_are_read_by_the_code_that_validates_them() {
    let source: String = include_str!("batch.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    // Scoped to the two function bodies that must reach them, not to the file: a reader that
    // exists somewhere in the module and is called from nowhere is the state this closes.
    let per_entry = block_of(&source, "fn admit_owned_extents(");
    for reader in ["ragged_metadata()", "block_table()"] {
        assert!(
            per_entry.contains(reader),
            "the per-entry validator does not read {reader}"
        );
    }
    let cross_entry = block_of(&source, "fn admit_disjoint_extents(");
    for reader in ["ragged_metadata()", "block_table()"] {
        assert!(
            cross_entry.contains(reader),
            "the cross-entry validator does not read {reader}"
        );
    }
    // And both are reached from the two entry points, rather than sitting beside them.
    assert!(
        block_of(&source, "fn admit_occupied(").contains("Self::admit_owned_extents(entry)"),
        "an occupied entry is admitted without its own extents being validated"
    );
    assert!(
        block_of(&source, "pub fn build(").contains("Self::admit_disjoint_extents(&entries)"),
        "a batch index is built without checking that owners' extents are disjoint"
    );
}
