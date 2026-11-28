// =============================================================================
// File: tests.rs
// Description: TF-P02-020's acceptance criteria, one test each, plus the structural checks that
//              keep two definitions from drifting apart.
// Example: cargo test -p tenta-scheduler
// =============================================================================

//! Every named criterion of the card is a test here, and each is written to fail when its rule is
//! broken rather than to assert that a call returned `Ok`.
//!
//! Two habits from the rest of the tree are kept. **A refusal is compared as a value**, not with
//! `is_err()`: a test that accepts any error passes when the code refuses for the wrong reason.
//! **A mechanism is shown to be load-bearing**: `fairness_no_starvation` has a companion that
//! removes the fairness weight and shows the weaker tenant starving, because a fairness test that
//! would pass with the mechanism deleted proves nothing.

use crate::admission::{
    AdmissionProposal, DegradationTrigger, HotTierForecast, RequestAdmission, ResidencyOutcome,
    ResidencyRequirement, ServiceClassReduction, ServiceDegradationPolicy,
};
use crate::batch::{BatchMember, ContinuousBatch, WorkPhase};
use crate::calibration::{
    CalibrationPolicy, CostModel, CostModelSchema, CostObservation, WeightedCost,
};
use crate::cost::{
    AxisShape, AxisValue, Confidence, CostAxis, CostEstimate, CostEstimateDraft, CostPoint,
    Distribution, LoadShare, PredictedBandwidthLoad, PredictedContentionLoad, ResourceCost,
    ResourceUnit,
};
use crate::epoch::{EpochPhase, EpochProtocol, PlanRoute, route, route_consequence};
use crate::error::{SchedulerRefusal, VariantSubject};
use crate::fairness::{FairnessLedger, FairnessPolicy};
use crate::grouping::{GroupingDimension, GroupingKey, GroupingKeyDraft, StateSemanticsKey};
use crate::hysteresis::{EpochHysteresis, HysteresisVerdict, Tick};
use crate::level::{DecisionLevel, SchedulingDecision};
use crate::locality::CacheLocality;
use crate::objective::{
    CandidateMerits, HardConstraint, HardConstraintKind, ObjectiveCandidate, ObjectiveDimension,
    ObjectiveFunction, ObjectiveSense, ObjectiveWeights, ObjectiveWeightsVersion, PartialMerits,
    Verdict,
};
use crate::preemption::{
    PreemptionMachine, PreemptionOutcome, PreemptionState, ResumePoint, WorkloadKind,
};
use crate::reservation::{BudgetLedger, BudgetRequest, ResourceReservation};
use crate::scheduler::{DeviceInstance, OnlineScheduler, SchedulingCandidate, SchedulingContext};
use crate::work::{LatencyClass, PlacementConstraints, Priority, WorkId, WorkItem};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Barrier;
use tenta_cache::CacheGeometry;
use tenta_core_types::{
    ContentHash, DeviceId, PlanEpoch, RequestId, SchemaId, SecurityContextId, StateVersion,
    StepDurabilityClass, StepId, TenantId,
};
use tenta_device::concurrency::{
    BatchMutationCapabilities, BatchMutationSafePoint, CompactionMode, StateMoveSemantics,
};
use tenta_device::isolation::ExecutionIsolationCapabilities;
use tenta_device::state::{
    KernelCapabilityId, QualityConformanceProfileId, StateEncodingPhase,
    StateEncodingProfilePattern, StateLayoutClass,
};
use tenta_device::topology::{BandwidthDomainId, ContentionDomainId};
use tenta_executor::identity::{OperationAttemptId, StateReadLeaseId};
use tenta_executor::recovery::OperationIdempotencyKey;
use tenta_executor::{BatchMutationKind, BatchMutationProtocol, ExecutorRefusal};
use tenta_ir::RegionId;
use tenta_memory::EventId;
use tenta_plan::{
    BatchComposition, CostUnits, PartitioningPlan, PlacementPlan, PlanChange,
    PlanChangeConsequence, PlanChangeKind, PlanCounterLedger, TransferEdge, TransferTopology,
};
use tenta_quant::{
    ElementType, FloatType, RegisteredSemanticId, SemanticName, SemanticNamespace, SemanticVersion,
};
use tenta_request_runtime::commit::{CommittedSafePoint, StepCommit, StepCommitDraft};
use tenta_request_runtime::consumption::ConsumedAdmission;
use tenta_request_runtime::identity::{
    StatefulWorkloadKind, StepCommitAnchor, StepCommitId, TokenId,
};
use tenta_request_runtime::payload::{DecodeStepPayload, StepCommitPayload, StepPositionAdvance};
use tenta_request_runtime::resume::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload,
};
use tenta_request_runtime::verify::expected_fingerprint;
use tenta_request_runtime::{ReservationKind, address_of};
use tenta_security::{
    AdmissionBinding, AdmissionRequest, AdmissionSubject, AuthorizationStateMachine,
    AuthorizedOperationKind, CrossTenantBatching, PolicyVersion, ProvisionedClock, RevocationEpoch,
    ScopeSet, SecureTimestamp, SecurityContext, SecurityRefusal, SubjectId,
};
use tenta_state::encoding::{
    ErrorBudget, ErrorUnit, NumericalLineage, StateErrorContract, StateErrorContractId,
};
use tenta_state::identity::StateId;
use tenta_state::transcode::{
    ResolvedTranscodeExactness, StateEncodingNode, StateTranscodeEdge, StateTranscodeGraph,
    TranscodeEdgeKind,
};
use tenta_state::{StateKind, StateLayout};

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------

const REQUEST: u64 = 7;
const TENANT_A: u64 = 3;
const TENANT_B: u64 = 4;
const TENANT_C: u64 = 5;
const CONTEXT_A: u64 = 11;
const CONTEXT_B: u64 = 12;

fn schema(name: &str) -> SchemaId {
    SchemaId::new(name, 1).expect("a canonical schema name")
}

/// A hash in the scheduler test's own domain.
fn hash(label: &str) -> ContentHash {
    hash_in("scheduler-test", label)
}

/// A hash in a named domain, for the tests that are about domains.
fn hash_in(domain: &str, label: &str) -> ContentHash {
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    ContentHash::new(schema(domain), digest)
}

fn request_id() -> RequestId {
    RequestId::new(REQUEST).expect("a request")
}

fn tenant(raw: u64) -> TenantId {
    TenantId::new(raw).expect("a tenant")
}

fn context_id(raw: u64) -> SecurityContextId {
    SecurityContextId::new(raw).expect("a context")
}

fn device(raw: u64) -> DeviceId {
    DeviceId::new(raw).expect("a device")
}

fn security_context(id: u64, owner: u64) -> SecurityContext {
    SecurityContext::issued(
        context_id(id),
        tenant(owner),
        SubjectId::new("scheduler").expect("a subject"),
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        SecureTimestamp::from_seconds(u64::MAX),
    )
}

/// The authorization machine with both test contexts open.
///
/// A token cannot be assembled: `TF-P02-018` made `AdmissionBinding` constructible only inside the
/// machine, so a test gets one the same way production does.
fn authority() -> AuthorizationStateMachine {
    let machine = AuthorizationStateMachine::new().expect("secure installation entropy");
    machine
        .open(security_context(CONTEXT_A, TENANT_A))
        .expect("context a");
    machine
        .open(security_context(CONTEXT_B, TENANT_B))
        .expect("context b");
    machine
}

fn admission(
    machine: &AuthorizationStateMachine,
    context: u64,
    owner: u64,
    attempt: u64,
) -> AdmissionBinding {
    machine
        .admit(
            &ProvisionedClock::at(SecureTimestamp::from_seconds(1)),
            AdmissionRequest {
                context: context_id(context),
                operation: AuthorizedOperationKind::StepCommit,
                subject: AdmissionSubject::Request {
                    request: request_id(),
                    tenant: tenant(owner),
                    security_context: context_id(context),
                },
                attempt: OperationAttemptId::new(attempt).expect("an attempt"),
                idempotency_key: OperationIdempotencyKey::new(hash(&format!("attempt-{attempt}"))),
                payload_hash: hash(&format!("payload-{attempt}")),
                expires_at: SecureTimestamp::from_seconds(u64::MAX),
            },
        )
        .expect("an admission")
}

fn placement() -> PlacementConstraints {
    PlacementConstraints::on(BTreeSet::from([device(1), device(2)])).expect("a placement")
}

fn budget_request(amount: u64) -> BudgetRequest {
    let entries: Vec<(ReservationKind, u64)> = ReservationKind::ALL
        .iter()
        .map(|kind| (*kind, amount))
        .collect();
    BudgetRequest::of(&entries).expect("a budget request")
}

fn budget_ledger(capacity: u64) -> BudgetLedger {
    let entries: Vec<(ReservationKind, u64)> = ReservationKind::ALL
        .iter()
        .map(|kind| (*kind, capacity))
        .collect();
    BudgetLedger::declared(&entries).expect("a ledger")
}

fn reservation(amount: u64) -> ResourceReservation {
    let mut ledger = budget_ledger(amount);
    ledger.reserve(&budget_request(amount)).expect("a grant")
}

// ---- state residency ------------------------------------------------------

fn profile(name: &str) -> StateEncodingProfilePattern {
    StateEncodingProfilePattern::new(name, 1).expect("a canonical pattern")
}

fn layout() -> StateLayout {
    StateLayout::new(StateLayoutClass::Paged, 16).expect("a layout")
}

fn at_rest() -> StateEncodingNode {
    StateEncodingNode::new(profile("kv-at-rest"), StateEncodingPhase::AtRest, layout())
}

fn in_use() -> StateEncodingNode {
    StateEncodingNode::new(profile("kv-in-use"), StateEncodingPhase::InUse, layout())
}

fn contract_id() -> StateErrorContractId {
    StateErrorContractId::new(1).expect("a contract identity")
}

fn lossy_contracts() -> BTreeMap<StateErrorContractId, StateErrorContract> {
    let budget = ErrorBudget::new(ErrorUnit::RelativeError, 10);
    let contract = StateErrorContract::new(
        contract_id(),
        budget,
        ErrorBudget::new(ErrorUnit::RelativeError, 0),
        ErrorBudget::new(ErrorUnit::RelativeError, 1_000),
        Some(QualityConformanceProfileId::new("kv-quality", 1).expect("a quality profile")),
    )
    .expect("an error contract");
    BTreeMap::from([(contract_id(), contract)])
}

fn kernel() -> KernelCapabilityId {
    KernelCapabilityId::new("transcode", 1).expect("a kernel capability")
}

/// A graph with no edge at all: nothing reaches the in-use node.
fn empty_graph() -> StateTranscodeGraph {
    StateTranscodeGraph::versioned(1)
}

/// A graph whose only path to the in-use node loses nothing.
fn exact_graph() -> StateTranscodeGraph {
    let mut graph = StateTranscodeGraph::versioned(1);
    graph
        .declare(StateTranscodeEdge::new(
            at_rest(),
            in_use(),
            TranscodeEdgeKind::Repack,
            ResolvedTranscodeExactness::Exact,
            kernel(),
            4_096,
            10,
            true,
        ))
        .expect("an exact edge");
    graph
}

/// A graph whose only path to the in-use node passes through a lossy edge.
fn lossy_graph() -> StateTranscodeGraph {
    let mut graph = StateTranscodeGraph::versioned(1);
    graph
        .declare(StateTranscodeEdge::new(
            at_rest(),
            in_use(),
            TranscodeEdgeKind::Quantize,
            ResolvedTranscodeExactness::Lossy(contract_id()),
            kernel(),
            4_096,
            10,
            true,
        ))
        .expect("a lossy edge");
    graph
}

fn residency() -> ResidencyRequirement {
    ResidencyRequirement::to_in_use(at_rest(), in_use()).expect("a residency requirement")
}

// ---- device declarations --------------------------------------------------

/// A backend that admits every mutation and can mutate at a committed safe point.
fn full_mutation_capabilities() -> BatchMutationCapabilities {
    BatchMutationCapabilities {
        safe_points: vec![
            BatchMutationSafePoint::StepBoundary,
            BatchMutationSafePoint::ChunkBoundary,
            BatchMutationSafePoint::CommittedSafePoint,
        ],
        active_mask: true,
        slot_remap: true,
        slot_permutation: true,
        compaction: CompactionMode::Deterministic,
        max_changes_per_step: 8,
        state_move: StateMoveSemantics::RemapOnly,
        deterministic_mutation: true,
    }
}

/// A backend that can only mutate at a step boundary.
fn step_boundary_only() -> BatchMutationCapabilities {
    BatchMutationCapabilities {
        safe_points: vec![BatchMutationSafePoint::StepBoundary],
        ..full_mutation_capabilities()
    }
}

fn protocol() -> BatchMutationProtocol {
    BatchMutationProtocol::new(full_mutation_capabilities())
}

fn per_slot_isolation(cross_tenant: bool) -> ExecutionIsolationCapabilities {
    let mut capabilities = ExecutionIsolationCapabilities::per_slot();
    capabilities.cross_tenant_batching = cross_tenant;
    capabilities
}

// ---- grouping -------------------------------------------------------------

/// A registry-named element type. The set of formats is a registry, not an enum, so a test names
/// one the same way a plan does.
fn element_type(name: &str) -> ElementType {
    ElementType::Float(FloatType::new(RegisteredSemanticId::new(
        SemanticNamespace::new("fixture").expect("a canonical namespace"),
        SemanticName::new(name).expect("a canonical name"),
        SemanticVersion::new(1),
        hash("element-schema"),
    )))
}

fn state_semantics() -> StateSemanticsKey {
    StateSemanticsKey::of(StateKind::KvCache, StateEncodingPhase::InUse, layout())
}

fn grouping_draft() -> GroupingKeyDraft {
    GroupingKeyDraft {
        model_version: hash_in("model-version", "bielik-11b"),
        element_type: element_type("bf16"),
        adapter_set: hash_in("adapter-set", "none"),
        state_semantics: state_semantics(),
        numerical_plan: hash_in("numerical-plan", "exact"),
    }
}

fn grouping_key() -> GroupingKey {
    GroupingKey::assembled(grouping_draft())
}

// ---- committed step commits ------------------------------------------------

fn state_id() -> StateId {
    StateId::new(11).expect("a state")
}

fn checkpoint(kind: CheckpointKind, label: &str) -> Checkpoint {
    Checkpoint::new(kind, hash(label))
}

/// A real sealed decode commit, with a safe point that publishes one state version.
///
/// It is a whole `StepCommit` rather than a hand-made safe point because that is what the scheduler
/// takes: the commit carries both the point and its own checksum, so nothing pairs the two by hand.
/// The commit store's answer, in the shape these tests can produce one.
///
/// The real authority is `tenta_request_runtime::safe_point::HeadSafePoint` over a
/// `StepCommitStore`, which compares against the request's head record. These tests build a
/// `StepCommit` by hand and hold no store, so this stands on exactly one checksum — which is the
/// whole of the rule that matters here: the head is one commit, and a hash that names any other
/// commit, including one that genuinely happened, is not the safe point being stood on.
#[derive(Debug)]
struct StandingOn(Option<ContentHash>);

impl StandingOn {
    /// Standing on the commit a change is being decided at.
    fn at(commit: &StepCommit) -> Self {
        Self(Some(commit.checksum().clone()))
    }

    /// A store whose head has moved past everything offered.
    const fn nothing() -> Self {
        Self(None)
    }
}

impl tenta_executor::CommittedSafePointAuthority for StandingOn {
    fn attest_committed_safe_point(
        &self,
        commit: &ContentHash,
    ) -> Result<(), tenta_executor::error::ExecutorRefusal> {
        if self.0.as_ref() == Some(commit) {
            return Ok(());
        }
        Err(
            tenta_executor::error::ExecutorRefusal::SafePointNotCommitted {
                authority: <Self as tenta_executor::CommittedSafePointAuthority>::description(self),
                reason: "the head does not stand on that commit".to_owned(),
            },
        )
    }

    fn description(&self) -> String {
        "a test authority standing on one commit".to_owned()
    }
}

fn decode_commit(machine: &AuthorizationStateMachine, step: u64, attempt: u64) -> StepCommit {
    let step_id = StepId::new(step).expect("a step");
    let rng = checkpoint(CheckpointKind::Rng, "rng");
    let sampler = checkpoint(CheckpointKind::Sampler, "sampler");
    let constraints = checkpoint(CheckpointKind::Constraint, "constraints");
    let speculation = checkpoint(CheckpointKind::Speculation, "speculation");
    let detokenizer = checkpoint(CheckpointKind::Detokenizer, "detokenizer");
    let payload = StepCommitPayload::Decode(
        DecodeStepPayload::new(
            vec![TokenId::new(283)],
            rng.clone(),
            sampler.clone(),
            constraints.clone(),
            speculation.clone(),
            detokenizer.clone(),
        )
        .expect("a decode payload"),
    );
    let descriptor = CanonicalResumeDescriptor::seal(
        request_id(),
        step_id,
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng,
            sampler,
            constraints,
            speculation,
            detokenizer,
        },
    )
    .expect("a resume descriptor");
    let lineages = vec![(
        state_id(),
        NumericalLineage::exact().root().expect("a lineage root"),
    )];
    let safe_point = CommittedSafePoint::new(
        request_id(),
        step_id,
        StatefulWorkloadKind::Decode,
        vec![(state_id(), StateVersion::from_raw(step + 1))],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    StepCommit::seal(StepCommitDraft {
        request: request_id(),
        step: step_id,
        idempotency_key: StepCommitId::new(step).expect("a commit identity"),
        expected_previous_commit: StepCommitAnchor::Genesis {
            request: request_id(),
            genesis_hash: hash("genesis"),
        },
        plan_epoch: PlanEpoch::from_raw(1),
        durability: StepDurabilityClass::Ephemeral,
        // A commit records the identity of the authorisation it was made under, not the token:
        // since 2026-08-25 the token is consumed in `tenta_security::OperationStore` and does not
        // survive that transaction. The fixture still mints a real one — `ConsumedAdmission::of`
        // needs an `AdmissionBinding`, which only the authorization machine can produce.
        authorization: ConsumedAdmission::of(&admission(machine, CONTEXT_A, TENANT_A, attempt)),
        safe_point,
        payload,
        expected_state_publications: Vec::new(),
        state_publications: Vec::new(),
        state_recovery: Vec::new(),
        output: None,
    })
    .expect("a sealed commit")
}

// ---- objective ------------------------------------------------------------

fn weights_version() -> ObjectiveWeightsVersion {
    ObjectiveWeightsVersion::new(1)
}

fn uniform_weights(weight: u32) -> ObjectiveWeights {
    let entries: Vec<(ObjectiveDimension, u32)> = ObjectiveDimension::ALL
        .iter()
        .map(|dimension| (*dimension, weight))
        .collect();
    ObjectiveWeights::declared(weights_version(), &entries).expect("weights")
}

fn weights_with(overrides: &[(ObjectiveDimension, u32)]) -> ObjectiveWeights {
    let mut entries: Vec<(ObjectiveDimension, u32)> = ObjectiveDimension::ALL
        .iter()
        .map(|dimension| (*dimension, 0_u32))
        .collect();
    for (dimension, weight) in overrides {
        for entry in &mut entries {
            if entry.0 == *dimension {
                entry.1 = *weight;
            }
        }
    }
    ObjectiveWeights::declared(weights_version(), &entries).expect("weights")
}

// ---- cost -----------------------------------------------------------------

fn flat_estimate(units: u64) -> CostEstimateDraft {
    let flat = Distribution::flat(CostUnits::new(units));
    CostEstimateDraft {
        compute: flat,
        memory: flat,
        transfer: flat,
        synchronization: flat,
        network: flat,
        queue: flat,
        compile_amortized: flat,
        state_transcode: flat,
        tier_prefetch: flat,
        tier_writeback: flat,
        persistent_io: flat,
        storage_endurance: ResourceCost::of(7, ResourceUnit::MediumWriteUnits),
        staging_memory: ResourceCost::of(4_096, ResourceUnit::Bytes),
        bandwidth_domains: vec![PredictedBandwidthLoad::of(
            BandwidthDomainId::new(1).expect("a domain"),
            LoadShare::per_mille(250).expect("a share"),
        )],
        contention_domains: vec![PredictedContentionLoad::of(
            ContentionDomainId::new(1).expect("a domain"),
            LoadShare::per_mille(125).expect("a share"),
        )],
        confidence: Confidence::new(0.5).expect("a confidence"),
    }
}

fn cost_model() -> CostModel {
    let entries: Vec<(CostAxis, CostUnits)> = CostAxis::ALL
        .iter()
        .map(|axis| (*axis, CostUnits::new(100)))
        .collect();
    CostModel::declared(CostModelSchema::new(1), &entries).expect("a cost model")
}

// ---------------------------------------------------------------------------
// The boundary of this crate, as a partition rather than a paragraph
// ---------------------------------------------------------------------------

#[test]
fn decision_levels_partition_every_decision() {
    let mut seen = Vec::new();
    for level in DecisionLevel::ALL {
        for decision in level.decisions() {
            assert_eq!(
                decision.level(),
                *level,
                "{decision} was listed under {level} and belongs to {}",
                decision.level()
            );
            seen.push(decision);
        }
    }
    seen.sort_unstable();
    let mut all: Vec<SchedulingDecision> = SchedulingDecision::ALL.to_vec();
    all.sort_unstable();
    assert_eq!(seen, all, "the four levels do not partition the decisions");

    let mine: Vec<SchedulingDecision> = DecisionLevel::OnlineScheduler.decisions();
    assert_eq!(
        mine,
        vec![
            SchedulingDecision::Admission,
            SchedulingDecision::Priorities,
            SchedulingDecision::Batching,
            SchedulingDecision::VariantSelection,
            SchedulingDecision::DeviceInstanceBinding,
            SchedulingDecision::Preemption,
        ],
        "chapter 23's row for the online scheduler has six entries"
    );
    for decision in [
        SchedulingDecision::Streams,
        SchedulingDecision::CommandBuffers,
        SchedulingDecision::PersistentQueues,
        SchedulingDecision::TileScheduling,
        SchedulingDecision::DagExecution,
        SchedulingDecision::Events,
        SchedulingDecision::Queues,
        SchedulingDecision::Leases,
        SchedulingDecision::ErrorPropagation,
    ] {
        assert!(
            !decision.is_this_crates(),
            "{decision} is below the online scheduler and must not be one of its decisions"
        );
    }
}

#[test]
fn unknown_values_of_a_closed_set_are_refusals() {
    assert_eq!(
        LatencyClass::parse("realtime"),
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::LatencyClass
        })
    );
    assert_eq!(
        ObjectiveDimension::parse("vibes"),
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::ObjectiveDimension
        })
    );
    assert_eq!(
        CostAxis::parse("guesswork"),
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::CostAxis
        })
    );
    assert_eq!(
        DecisionLevel::parse("middle-management"),
        Err(SchedulerRefusal::UnknownVariant {
            subject: VariantSubject::DecisionLevel
        })
    );
    // And every name a closed set does know round-trips, so the refusal above is about the value
    // rather than about a parser that refuses everything.
    for class in LatencyClass::ALL {
        assert_eq!(LatencyClass::parse(class.as_str()), Ok(*class));
    }
    for dimension in ObjectiveDimension::ALL {
        assert_eq!(
            ObjectiveDimension::parse(dimension.as_str()),
            Ok(*dimension)
        );
    }
    for axis in CostAxis::ALL {
        assert_eq!(CostAxis::parse(axis.as_str()), Ok(*axis));
    }
    for level in DecisionLevel::ALL {
        assert_eq!(DecisionLevel::parse(level.as_str()), Ok(*level));
    }
}

#[test]
fn work_and_placement_refuse_what_cannot_run() {
    assert_eq!(WorkId::new(0), Err(SchedulerRefusal::ZeroWorkId));
    assert_eq!(
        PlacementConstraints::on(BTreeSet::new()),
        Err(SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(HardConstraint::NoAdmissibleDevice)
        })
    );
    assert_eq!(
        placement().pinned_to(device(9)),
        Err(SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(HardConstraint::DeviceNotAdmissible { device: device(9) })
        })
    );
    let pinned = placement().pinned_to(device(2)).expect("a pin");
    assert!(pinned.admits(device(2)));
    assert!(
        !pinned.admits(device(1)),
        "a pin narrows the admissible set rather than widening it"
    );
}

// ---------------------------------------------------------------------------
// Grouping
// ---------------------------------------------------------------------------

#[test]
fn grouping_rejects_each_incompatibility() {
    let base = grouping_key();
    let cases: Vec<(GroupingDimension, GroupingKey)> = vec![
        (GroupingDimension::ModelVersion, {
            let mut draft = grouping_draft();
            draft.model_version = hash_in("model-version", "bielik-7b");
            GroupingKey::assembled(draft)
        }),
        (GroupingDimension::Types, {
            let mut draft = grouping_draft();
            draft.element_type = element_type("fp8");
            GroupingKey::assembled(draft)
        }),
        (GroupingDimension::Adapters, {
            let mut draft = grouping_draft();
            draft.adapter_set = hash_in("adapter-set", "lora-a");
            GroupingKey::assembled(draft)
        }),
        (GroupingDimension::StateSemantics, {
            let mut draft = grouping_draft();
            draft.state_semantics =
                StateSemanticsKey::of(StateKind::SsmState, StateEncodingPhase::InUse, layout());
            GroupingKey::assembled(draft)
        }),
        (GroupingDimension::NumericalPlan, {
            let mut draft = grouping_draft();
            draft.numerical_plan = hash_in("numerical-plan", "lossy");
            GroupingKey::assembled(draft)
        }),
    ];
    assert_eq!(
        cases.len(),
        GroupingDimension::ALL.len(),
        "chapter 23 names five dimensions and the table must cover all of them"
    );

    // The base key is compatible with itself, so a refusal below is about the one field that moved.
    assert_eq!(base.compatible_with(&grouping_key()), Ok(()));

    for (dimension, other) in cases {
        let refusal = base
            .compatible_with(&other)
            .expect_err("a differing dimension must refuse");
        let SchedulerRefusal::GroupingIncompatible { incompatibility } = refusal else {
            panic!("{dimension} refused with something other than an incompatibility");
        };
        assert_eq!(
            incompatibility.dimension(),
            dimension,
            "the refusal named the wrong dimension"
        );
    }
}

#[test]
fn grouping_refuses_a_hash_from_another_domain() {
    let mut draft = grouping_draft();
    // The adapter-set digest, in the model-version field. The digests are unequal either way, so a
    // comparison that answered `false` would read as "a different model" rather than as the call
    // site mistake it is.
    draft.model_version = hash_in("adapter-set", "none");
    let other = GroupingKey::assembled(draft);
    assert_eq!(
        grouping_key().compatible_with(&other),
        Err(SchedulerRefusal::GroupingKeyDomainMismatch {
            field: "model_version"
        })
    );
}

// ---------------------------------------------------------------------------
// The objective
// ---------------------------------------------------------------------------

#[test]
fn hard_constraint_beats_any_weight() {
    // Every weight at its maximum, and the violating candidate at the maximum merit of the single
    // dimension that would otherwise dominate. There is no assignment of weights that changes the
    // answer, because no weight is consulted for an eliminated candidate.
    let objective = ObjectiveFunction::new(uniform_weights(u32::MAX));
    let enormous = ObjectiveCandidate::of(CandidateMerits::zeroed().with(
        ObjectiveDimension::Throughput,
        CostUnits::new(u64::from(u32::MAX)),
    ))
    .violating(HardConstraint::DeadlineAlreadyMissed);
    let modest = ObjectiveCandidate::of(
        CandidateMerits::zeroed().with(ObjectiveDimension::Throughput, CostUnits::new(1)),
    );

    assert_eq!(
        objective.evaluate(&enormous),
        Ok(Verdict::Eliminated(HardConstraint::DeadlineAlreadyMissed))
    );
    let (index, score) = objective
        .select(&[enormous, modest])
        .expect("the clean candidate survives");
    assert_eq!(index, 1, "the eliminated candidate was selected");
    assert_eq!(score.total(), CostUnits::new(u64::from(u32::MAX)));

    // And with the violation removed, the same candidate wins — so the elimination is what decided
    // it, not the merits.
    let objective = ObjectiveFunction::new(uniform_weights(u32::MAX));
    let clean = ObjectiveCandidate::of(CandidateMerits::zeroed().with(
        ObjectiveDimension::Throughput,
        CostUnits::new(u64::from(u32::MAX)),
    ));
    let modest = ObjectiveCandidate::of(
        CandidateMerits::zeroed().with(ObjectiveDimension::Throughput, CostUnits::new(1)),
    );
    let (index, _) = objective.select(&[clean, modest]).expect("a selection");
    assert_eq!(index, 0);
}

#[test]
fn every_hard_constraint_kind_has_a_producer() {
    // Ten of the eleven constraints are obtained from the API that would actually have refused the
    // candidate, rather than written out as a literal: a vocabulary nobody produces is a vocabulary
    // a caller can point at the wrong thing. The eleventh, the fairness floor, is assembled inside
    // `OnlineScheduler::grant` from the ledger and cannot be produced from outside it; it is written
    // out here only so the kind coverage is complete, and
    // `the_fairness_floor_eliminates_the_tenant_that_is_ahead` drives it end to end.
    let machine = authority();
    let now = std::time::Instant::now();
    let expired = WorkItem::admitted(
        WorkId::new(1).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 1),
        region(1),
        Vec::new(),
        LatencyClass::Interactive,
        Some(now - std::time::Duration::from_secs(1)),
        Priority::HIGHEST,
        placement(),
        reservation(8),
    );
    let mut batch = ContinuousBatch::open(
        ExecutionIsolationCapabilities::single_context(),
        protocol(),
        CrossTenantBatching::Absent,
        4,
    )
    .expect("an open batch");
    batch
        .join(member(
            1,
            1,
            WorkPhase::Decode,
            &security_context(CONTEXT_A, TENANT_A),
        ))
        .expect("a join");
    let mut other_model = grouping_draft();
    other_model.model_version = hash_in("model-version", "bielik-7b");
    let ledger = budget_ledger(4);
    let waiting_on_an_event = WorkItem::admitted(
        WorkId::new(2).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 2),
        region(1),
        vec![event(1)],
        LatencyClass::Batch,
        None,
        Priority::LOWEST,
        placement(),
        reservation(8),
    );
    let outside_the_epoch = WorkItem::admitted(
        WorkId::new(3).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 3),
        region(9),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::LOWEST,
        placement(),
        reservation(8),
    );

    let produced = [
        PlacementConstraints::on(BTreeSet::new())
            .expect_err("an empty placement")
            .clone(),
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                placement()
                    .constraint_for(device(9))
                    .expect("a device outside the admissible set"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                expired
                    .deadline_constraint_at(now)
                    .expect("a deadline in the past"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                ledger
                    .memory_constraint(&budget_request(8))
                    .expect("a budget answer")
                    .expect("a request larger than the budget"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                batch
                    .admission_constraint(&grouping_key(), &security_context(CONTEXT_B, TENANT_B))
                    .expect("an isolation answer")
                    .expect("a second security context"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                ResidencyOutcome::Unreachable
                    .constraint()
                    .expect("an unreachable in-use profile"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                HotTierForecast::of(8, 4_096)
                    .constraint()
                    .expect("a draining hot tier"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(HardConstraint::FairnessFloorBreached {
                tenant: tenant(TENANT_B),
                floor_per_mille: 400,
                share_per_mille: 0,
            }),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                batch
                    .admission_constraint(
                        &GroupingKey::assembled(other_model),
                        &security_context(CONTEXT_A, TENANT_A),
                    )
                    .expect("a grouping answer")
                    .expect("another model version"),
            ),
        },
        // The two the candidate derivation produces, obtained the same way: from the derivation
        // that would actually have refused the work item, not written out.
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                first_violation_of(
                    &waiting_on_an_event,
                    &published_regions(),
                    &offered_instances(),
                )
                .expect("an unsettled dependency"),
            ),
        },
        SchedulerRefusal::CandidateEliminated {
            constraint: Box::new(
                first_violation_of(
                    &outside_the_epoch,
                    &published_regions(),
                    &offered_instances(),
                )
                .expect("a region the epoch does not cover"),
            ),
        },
    ];
    let mut kinds: Vec<HardConstraintKind> = produced
        .iter()
        .map(|refusal| {
            let SchedulerRefusal::CandidateEliminated { constraint } = refusal else {
                panic!("every entry is an elimination");
            };
            constraint.kind()
        })
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    let mut all = HardConstraintKind::ALL.to_vec();
    all.sort_unstable();
    assert_eq!(
        kinds, all,
        "every hard constraint must be obtainable from the API that refuses"
    );
}

#[test]
fn objective_weights_are_complete_and_versioned() {
    let short: Vec<(ObjectiveDimension, u32)> = ObjectiveDimension::ALL
        .iter()
        .filter(|dimension| **dimension != ObjectiveDimension::Energy)
        .map(|dimension| (*dimension, 1))
        .collect();
    assert_eq!(
        ObjectiveWeights::declared(weights_version(), &short),
        Err(SchedulerRefusal::ObjectiveDimensionMissing {
            dimension: ObjectiveDimension::Energy
        })
    );

    let weights = uniform_weights(1);
    assert_eq!(weights.require_version(weights_version()), Ok(()));
    assert_eq!(
        weights.require_version(ObjectiveWeightsVersion::new(2)),
        Err(SchedulerRefusal::ObjectiveWeightsVersionMismatch {
            expected: 2,
            found: 1
        })
    );
}

#[test]
fn a_score_is_reported_per_dimension() {
    let objective = ObjectiveFunction::new(weights_with(&[
        (ObjectiveDimension::Throughput, 3),
        (ObjectiveDimension::Memory, 2),
    ]));
    let candidate = ObjectiveCandidate::of(
        CandidateMerits::zeroed()
            .with(ObjectiveDimension::Throughput, CostUnits::new(10))
            .with(ObjectiveDimension::Memory, CostUnits::new(4)),
    );
    let Ok(Verdict::Admissible(score)) = objective.evaluate(&candidate) else {
        panic!("a candidate with no violation is admissible");
    };
    assert_eq!(score.benefit(), CostUnits::new(30));
    assert_eq!(score.penalty(), CostUnits::new(8));
    assert_eq!(score.total(), CostUnits::new(22));
    assert_eq!(score.version(), weights_version());
    assert_eq!(score.contributions().len(), ObjectiveDimension::ALL.len());
    for contribution in score.contributions() {
        assert_eq!(contribution.sense(), contribution.dimension().sense());
    }
    // The senses are a partition of the ten dimensions, and the benefits are the three the chapter
    // wants more of.
    let benefits: Vec<ObjectiveDimension> = ObjectiveDimension::ALL
        .iter()
        .copied()
        .filter(|dimension| dimension.sense() == ObjectiveSense::Benefit)
        .collect();
    assert_eq!(
        benefits,
        vec![
            ObjectiveDimension::Throughput,
            ObjectiveDimension::Fairness,
            ObjectiveDimension::CacheLocality,
        ]
    );
}

#[test]
fn a_caller_cannot_declare_its_own_fairness_merit() {
    assert_eq!(
        PartialMerits::zeroed().with(ObjectiveDimension::Fairness, CostUnits::new(1_000)),
        Err(SchedulerRefusal::MeritRepeated {
            dimension: ObjectiveDimension::Fairness
        })
    );
    let entries: Vec<(ObjectiveDimension, CostUnits)> = ObjectiveDimension::ALL
        .iter()
        .map(|dimension| (*dimension, CostUnits::ZERO))
        .collect();
    assert_eq!(
        PartialMerits::measured(&entries),
        Err(SchedulerRefusal::MeritRepeated {
            dimension: ObjectiveDimension::Fairness
        })
    );
}

// ---------------------------------------------------------------------------
// Continuous batching and isolation
// ---------------------------------------------------------------------------

fn member(work: u64, request: u64, phase: WorkPhase, context: &SecurityContext) -> BatchMember {
    BatchMember::new(
        WorkId::new(work).expect("a work identity"),
        RequestId::new(request).expect("a request"),
        phase,
        context.clone(),
        grouping_key(),
    )
}

#[test]
fn batch_refuses_two_security_contexts() {
    let mut batch = ContinuousBatch::open(
        ExecutionIsolationCapabilities::single_context(),
        protocol(),
        CrossTenantBatching::Absent,
        4,
    )
    .expect("an open batch");
    let first = security_context(CONTEXT_A, TENANT_A);
    let second = security_context(CONTEXT_B, TENANT_B);

    let composition = batch
        .join(member(1, 1, WorkPhase::Decode, &first))
        .expect("the first context joins");
    assert_eq!(composition.occupied(), &BTreeSet::from([0]));

    // A second context of the same identity is the same context and is admitted.
    assert!(
        batch
            .join(member(
                2,
                2,
                WorkPhase::Decode,
                &security_context(CONTEXT_A, TENANT_A)
            ))
            .is_ok(),
        "one security context may fill the whole batch"
    );

    let refusal = batch
        .join(member(3, 3, WorkPhase::Decode, &second))
        .expect_err("a second security context must be split off");
    assert_eq!(
        refusal,
        SchedulerRefusal::Isolation(Box::new(SecurityRefusal::IsolationWouldMixContexts {
            mode: tenta_device::isolation::ExecutionIsolationMode::SingleSecurityContext,
            first: context_id(CONTEXT_A),
            second: context_id(CONTEXT_B),
        }))
    );
    assert_eq!(batch.len(), 2, "the refused join left the batch alone");
}

#[test]
fn batch_cross_tenant_requires_capability() {
    let first = security_context(CONTEXT_A, TENANT_A);
    let second = security_context(CONTEXT_B, TENANT_B);

    // Neither the capability nor the policy.
    for (capability, policy) in [
        (false, CrossTenantBatching::Absent),
        (true, CrossTenantBatching::Absent),
        (false, CrossTenantBatching::Declared),
    ] {
        let mut batch =
            ContinuousBatch::open(per_slot_isolation(capability), protocol(), policy, 4)
                .expect("an open batch");
        batch
            .join(member(1, 1, WorkPhase::Decode, &first))
            .expect("the first tenant joins");
        assert_eq!(
            batch.join(member(2, 2, WorkPhase::Decode, &second)),
            Err(SchedulerRefusal::Isolation(Box::new(
                SecurityRefusal::CrossTenantBatchingNotDeclared
            ))),
            "capability {capability} with policy {policy:?} must refuse"
        );
    }

    // Both, and only then.
    let mut batch = ContinuousBatch::open(
        per_slot_isolation(true),
        protocol(),
        CrossTenantBatching::Declared,
        4,
    )
    .expect("an open batch");
    batch
        .join(member(1, 1, WorkPhase::Decode, &first))
        .expect("the first tenant joins");
    let composition = batch
        .join(member(2, 2, WorkPhase::Decode, &second))
        .expect("cross-tenant batching is declared");
    assert_eq!(composition.occupied(), &BTreeSet::from([0, 1]));
}

#[test]
fn continuous_batching_joins_leaves_and_resizes_in_flight() {
    let context = security_context(CONTEXT_A, TENANT_A);
    let mut batch = ContinuousBatch::open(
        ExecutionIsolationCapabilities::single_context(),
        protocol(),
        CrossTenantBatching::Absent,
        4,
    )
    .expect("an open batch");
    for index in 1..=3_u64 {
        batch
            .join(member(index, index, WorkPhase::Decode, &context))
            .expect("a join");
    }
    batch
        .join(member(4, 4, WorkPhase::Prefill, &context))
        .expect("a prefill chunk joins the same batch");
    assert_eq!(batch.len(), 4);

    // Prefill and decode are interleaved in one step, prefill first, slot order inside a phase.
    assert_eq!(
        batch.interleaved(),
        vec![
            WorkId::new(4).expect("a work"),
            WorkId::new(1).expect("a work"),
            WorkId::new(2).expect("a work"),
            WorkId::new(3).expect("a work"),
        ]
    );

    assert_eq!(
        batch.join(member(5, 5, WorkPhase::Decode, &context)),
        Err(SchedulerRefusal::BatchIsFull { cardinality: 4 })
    );

    // A request leaves mid-flight and its slot becomes vacant, without moving anybody else.
    let composition = batch
        .leave(WorkId::new(2).expect("a work"))
        .expect("a leave");
    assert_eq!(composition.occupied(), &BTreeSet::from([0, 2, 3]));
    assert_eq!(
        batch.leave(WorkId::new(2).expect("a work")),
        Err(SchedulerRefusal::NotInBatch { work: 2 })
    );

    // Growing needs nothing; the members do not move.
    let grown = batch.resize(8).expect("a grow");
    assert_eq!(grown.cardinality(), 8);
    assert_eq!(grown.occupied(), &BTreeSet::from([0, 2, 3]));

    // Shrinking to three has to compact, because a member sits at slot three.
    let shrunk = batch.resize(3).expect("a shrink");
    assert_eq!(shrunk.cardinality(), 3);
    assert_eq!(shrunk.occupied(), &BTreeSet::from([0, 1, 2]));
    assert_eq!(batch.len(), 3, "no request was evicted by the resize");

    // And a shrink that would not hold the members is refused rather than evicting one.
    assert_eq!(
        batch.resize(2),
        Err(SchedulerRefusal::BatchIsFull { cardinality: 2 })
    );
}

#[test]
fn a_backend_that_admits_no_join_is_refused() {
    let context = security_context(CONTEXT_A, TENANT_A);
    let mut capabilities = full_mutation_capabilities();
    capabilities.active_mask = false;
    let mut batch = ContinuousBatch::open(
        ExecutionIsolationCapabilities::single_context(),
        BatchMutationProtocol::new(capabilities),
        CrossTenantBatching::Absent,
        4,
    )
    .expect("an open batch");
    assert_eq!(
        batch.join(member(1, 1, WorkPhase::Decode, &context)),
        Err(SchedulerRefusal::BatchMutationNotAdmitted {
            kind: BatchMutationKind::Join
        })
    );
}

#[test]
fn cross_request_operation_batching_groups_only_compatible_work() {
    let context = security_context(CONTEXT_A, TENANT_A);
    let mut batch = ContinuousBatch::open(
        ExecutionIsolationCapabilities::single_context(),
        protocol(),
        CrossTenantBatching::Absent,
        4,
    )
    .expect("an open batch");
    batch
        .join(member(1, 1, WorkPhase::Decode, &context))
        .expect("a decode joins");
    batch
        .join(member(2, 2, WorkPhase::Decode, &context))
        .expect("a second decode joins");
    batch
        .join(member(3, 3, WorkPhase::Prefill, &context))
        .expect("a prefill joins");
    let groups = batch.co_batchable().expect("groups");
    assert_eq!(
        groups,
        vec![
            vec![
                WorkId::new(1).expect("a work"),
                WorkId::new(2).expect("a work")
            ],
            vec![WorkId::new(3).expect("a work")],
        ],
        "one group per phase, in the slot order of each group's first member"
    );

    // A member of the same phase whose model version differs opens its own group rather than
    // widening the decode one: `co_batchable` uses the join's predicate, so a group can never be
    // wider than what a join admitted.
    let mut draft = grouping_draft();
    draft.model_version = hash_in("model-version", "bielik-7b");
    let stranger = BatchMember::new(
        WorkId::new(4).expect("a work identity"),
        RequestId::new(4).expect("a request"),
        WorkPhase::Decode,
        context.clone(),
        GroupingKey::assembled(draft),
    );
    assert!(
        batch.join(stranger.clone()).is_err(),
        "an incompatible member cannot join in the first place"
    );
}

// ---------------------------------------------------------------------------
// The plan-change partition and the epoch protocol
// ---------------------------------------------------------------------------

fn region(raw: u32) -> RegionId {
    RegionId::new(raw)
}

fn shape_class_change() -> PlanChange {
    use tenta_tensor::shape_class::DimClass;
    use tenta_tensor::{PaddingPolicy, Shape, ShapeClass, ShapeClassId, ShapeClassSpecVersion};
    let class = ShapeClass::new(
        ShapeClassId::new("decode").expect("a canonical class"),
        ShapeClassSpecVersion::new(1),
        vec![DimClass::Bucketed {
            boundaries: vec![128, 512, 2_048],
        }],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class");
    let key = |extent: u64| {
        tenta_plan::ShapeClassSpecialization::new(&class, &Shape::new(vec![extent]))
            .expect("within the class")
            .cache_key()
    };
    PlanChange::shape_class(key(100), key(1_000)).expect("a shape-class change")
}

fn placement_change() -> PlanChange {
    let from = PlacementPlan::new(BTreeMap::from([(region(1), device(1))])).expect("a placement");
    let to = PlacementPlan::new(BTreeMap::from([(region(1), device(2))])).expect("a placement");
    PlanChange::placement(from, to).expect("a placement change")
}

fn partitioning_change() -> PlanChange {
    let sharded = PartitioningPlan::new(BTreeMap::from([(
        region(1),
        tenta_ir::ShardingSpec::new(0, 2).expect("a sharding"),
    )]));
    PlanChange::partitioning(PartitioningPlan::unsharded(), sharded).expect("a partitioning change")
}

fn transfer_change() -> PlanChange {
    let to = TransferTopology::new(BTreeSet::from([TransferEdge {
        region: region(1),
        from: device(1),
        to: device(2),
    }]))
    .expect("a topology");
    PlanChange::transfer_topology(TransferTopology::none(), to).expect("a topology change")
}

fn variant_change() -> PlanChange {
    PlanChange::variant(hash_in("plan-variant", "a"), hash_in("plan-variant", "b"))
        .expect("a variant change")
}

fn batch_composition_change() -> PlanChange {
    let from = BatchComposition::new(4, BTreeSet::from([0])).expect("a composition");
    let to = BatchComposition::new(4, BTreeSet::from([0, 1])).expect("a composition");
    PlanChange::batch_composition(from, to).expect("a composition change")
}

#[test]
fn plan_change_cannot_masquerade_as_generation_bump() {
    // The table. It is checked against `PlanChangeKind::ALL`, so a kind added to `tenta-plan` and
    // not listed here fails this test rather than quietly taking whichever route it lands on.
    let expected: &[(PlanChangeKind, PlanRoute)] = &[
        (PlanChangeKind::ShapeClass, PlanRoute::PublishNewEpoch),
        (PlanChangeKind::Variant, PlanRoute::PublishNewEpoch),
        (PlanChangeKind::Placement, PlanRoute::PublishNewEpoch),
        (PlanChangeKind::Partitioning, PlanRoute::PublishNewEpoch),
        (PlanChangeKind::TransferTopology, PlanRoute::PublishNewEpoch),
        (
            PlanChangeKind::BatchComposition,
            PlanRoute::AdvanceGenerationOnly,
        ),
        (
            PlanChangeKind::ExactStateRelocation,
            PlanRoute::ResolvePerSubmit,
        ),
    ];
    assert_eq!(expected.len(), PlanChangeKind::ALL.len());
    for kind in PlanChangeKind::ALL {
        assert!(
            expected.iter().any(|(listed, _)| listed == kind),
            "{kind} is not in the routing table"
        );
    }

    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let built: Vec<PlanChange> = vec![
        shape_class_change(),
        variant_change(),
        placement_change(),
        partitioning_change(),
        transfer_change(),
        batch_composition_change(),
    ];

    for change in &built {
        let kind = change.kind();
        let (_, want) = expected
            .iter()
            .find(|(listed, _)| *listed == kind)
            .expect("every built change is in the table");
        assert_eq!(route(change), *want, "{kind} took the wrong route");

        // Both directions. A change that publishes an epoch cannot be a generation bump, and a
        // change of batch composition cannot open an epoch.
        let mut protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
        match want {
            PlanRoute::PublishNewEpoch => {
                assert_eq!(
                    protocol_state.advance_binding_generation(change),
                    Err(SchedulerRefusal::ChangeRequiresNewEpoch { kind })
                );
                assert_eq!(
                    protocol_state.begin_change(&commit, &StandingOn::at(&commit), change),
                    Ok(())
                );
                assert_eq!(protocol_state.phase(), EpochPhase::Draining);
            }
            PlanRoute::AdvanceGenerationOnly => {
                assert_eq!(
                    protocol_state.begin_change(&commit, &StandingOn::at(&commit), change),
                    Err(SchedulerRefusal::ChangeDoesNotRequireNewEpoch { kind })
                );
                let before = protocol_state.observe();
                let after = protocol_state
                    .advance_binding_generation(change)
                    .expect("a generation bump");
                assert_eq!(after.epoch(), before.epoch(), "the epoch must not move");
                assert_eq!(
                    after.generation().get(),
                    before.generation().get() + 1,
                    "the generation must move by one"
                );
            }
            PlanRoute::ResolvePerSubmit => {
                panic!("no built change routes per submit");
            }
        }
    }

    // The seventh kind, `ExactStateRelocation`, is not built here: `tenta_plan` only constructs one
    // from a whole `ExecutionPlan`, whose fixture that crate owns and does not export. What is
    // asserted instead is the routing of the consequence the classifier gives it, which is the only
    // thing this crate decides about it.
    assert_eq!(
        route_consequence(PlanChangeConsequence::AdvanceNeitherCounter),
        PlanRoute::ResolvePerSubmit
    );
    assert_eq!(
        route_consequence(PlanChangeConsequence::PublishNewPlanEpoch),
        PlanRoute::PublishNewEpoch
    );
    assert_eq!(
        route_consequence(PlanChangeConsequence::AdvanceBindingGenerationOnly),
        PlanRoute::AdvanceGenerationOnly
    );

    // And the per-submit path refuses both of the others, so it cannot become a way of skipping a
    // rebind.
    let protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
    assert_eq!(
        protocol_state.note_exact_relocation(&placement_change()),
        Err(SchedulerRefusal::ChangeRequiresNewEpoch {
            kind: PlanChangeKind::Placement
        })
    );
    assert_eq!(
        protocol_state.note_exact_relocation(&batch_composition_change()),
        Err(SchedulerRefusal::ChangeDoesNotRequireNewEpoch {
            kind: PlanChangeKind::BatchComposition
        })
    );
}

#[test]
fn an_epoch_change_stands_on_the_commit_the_store_stands_on() {
    let machine = authority();
    let first = decode_commit(&machine, 1, 1);
    let second = decode_commit(&machine, 2, 2);
    assert_ne!(
        first.checksum(),
        second.checksum(),
        "the two commits are the same commit"
    );

    // The store's head has moved to the second commit. The first is a commit that genuinely
    // happened, and replaying its checksum is exactly the value that used to open an epoch change:
    // before `TF-P02-045` the reference was built by a public constructor that took any hash and
    // the doors asked only whether the digest was non-zero.
    let mut protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
    assert!(matches!(
        protocol_state.begin_change(&first, &StandingOn::at(&second), &placement_change()),
        Err(SchedulerRefusal::Executor(_))
    ));
    assert_eq!(
        protocol_state.phase(),
        EpochPhase::Running,
        "a refused attestation left the protocol draining"
    );

    // A store with no head at all attests nothing: there is no safe point before the first commit.
    assert!(matches!(
        protocol_state.begin_change(&first, &StandingOn::nothing(), &placement_change()),
        Err(SchedulerRefusal::Executor(_))
    ));
    assert_eq!(protocol_state.phase(), EpochPhase::Running);

    // And the commit the head does stand on opens the change.
    protocol_state
        .begin_change(&second, &StandingOn::at(&second), &placement_change())
        .expect("the head's own commit opens the change");
    assert_eq!(protocol_state.phase(), EpochPhase::Draining);
}

#[test]
fn epoch_publish_requires_drain() {
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let catalogue = vec![hash_in("plan-variant", "b"), hash_in("plan-variant", "c")];
    let chosen = hash_in("plan-variant", "b");
    let event = EventId::new(5).expect("an event");
    let lease = StateReadLeaseId::new(9).expect("a lease");

    let mut protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
    protocol_state.enter_event(event);
    protocol_state.hold_lease(lease);
    protocol_state
        .begin_change(&commit, &StandingOn::at(&commit), &placement_change())
        .expect("the safe point opens the change");
    assert_eq!(protocol_state.phase(), EpochPhase::Draining);
    assert_eq!(protocol_state.outstanding(), (1, 1));

    // Choosing a variant before the drain is refused, and the refusal counts both kinds of work.
    assert_eq!(
        protocol_state.select_variant(&chosen, &catalogue),
        Err(SchedulerRefusal::EpochNotDrained {
            events: 1,
            leases: 1
        })
    );
    protocol_state
        .settle_event(event)
        .expect("the event settles");
    assert_eq!(
        protocol_state.select_variant(&chosen, &catalogue),
        Err(SchedulerRefusal::EpochNotDrained {
            events: 0,
            leases: 1
        })
    );
    assert_eq!(
        protocol_state.settle_event(event),
        Err(SchedulerRefusal::UnknownEpochWork),
        "an event this epoch never held cannot finish a drain"
    );
    protocol_state
        .settle_lease(lease)
        .expect("the lease settles");

    // A variant nobody prepared is refused: the scheduler picks among variants, it does not invent
    // one.
    assert_eq!(
        protocol_state.select_variant(&hash_in("plan-variant", "z"), &catalogue),
        Err(SchedulerRefusal::VariantNotPrepared)
    );
    protocol_state
        .select_variant(&chosen, &catalogue)
        .expect("a prepared variant");
    assert_eq!(protocol_state.phase(), EpochPhase::Rebinding);

    let composition = BatchComposition::new(4, BTreeSet::from([0, 1])).expect("a composition");
    let rebind = protocol_state
        .rebind(composition.clone())
        .expect("a rebind descriptor");
    assert_eq!(rebind.from().get(), 0, "the initial epoch is zero");
    assert_eq!(rebind.to().get(), 1);
    assert_eq!(rebind.variant(), &chosen);
    assert_eq!(rebind.composition(), &composition);
    assert_eq!(
        rebind.generation(),
        tenta_core_types::BindingGeneration::INITIAL,
        "a new epoch is a full rebind, so the generation restarts"
    );

    // Work that arrives after the drain and before the publication is still work of the old epoch.
    let straggler = EventId::new(6).expect("an event");
    protocol_state.enter_event(straggler);
    assert_eq!(
        protocol_state.rebind(composition),
        Err(SchedulerRefusal::EpochPhaseMismatch {
            expected: EpochPhase::Rebinding,
            found: EpochPhase::ReadyToPublish
        }),
        "the rebind step does not run twice"
    );
    assert_eq!(
        protocol_state.publish(rebind, &protocol()),
        Err(SchedulerRefusal::EpochNotDrained {
            events: 1,
            leases: 0
        }),
        "publishing before the old epoch is settled must be refused"
    );
    assert_eq!(
        protocol_state.observe().epoch().get(),
        0,
        "the refused publication did not move the epoch"
    );
    assert_eq!(
        protocol_state.phase(),
        EpochPhase::ReadyToPublish,
        "a drain refusal leaves the protocol where it was"
    );
}

#[test]
fn a_backend_without_a_committed_safe_point_cannot_take_a_new_epoch() {
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let catalogue = vec![hash_in("plan-variant", "b")];
    let mut protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
    protocol_state
        .begin_change(&commit, &StandingOn::at(&commit), &placement_change())
        .expect("a change opens");
    protocol_state
        .select_variant(&catalogue[0], &catalogue)
        .expect("a prepared variant");
    let composition = BatchComposition::new(2, BTreeSet::from([0])).expect("a composition");
    let rebind = protocol_state.rebind(composition).expect("a rebind");
    assert_eq!(
        protocol_state.publish(rebind, &BatchMutationProtocol::new(step_boundary_only())),
        Err(SchedulerRefusal::Executor(Box::new(
            ExecutorRefusal::MutationNotAdmitted {
                kind: BatchMutationKind::Remap
            }
        )))
    );
    assert_eq!(
        protocol_state.phase(),
        EpochPhase::Rebinding,
        "a refused publication leaves the protocol able to prepare another descriptor"
    );
}

#[test]
fn an_epoch_change_publishes_and_resumes() {
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let catalogue = vec![hash_in("plan-variant", "b")];
    let mut protocol_state = EpochProtocol::running(PlanCounterLedger::initial());
    let before = protocol_state.observe();
    protocol_state
        .begin_change(&commit, &StandingOn::at(&commit), &variant_change())
        .expect("a change opens");
    protocol_state
        .select_variant(&catalogue[0], &catalogue)
        .expect("a prepared variant");
    let composition = BatchComposition::new(2, BTreeSet::from([0])).expect("a composition");
    let rebind = protocol_state.rebind(composition).expect("a rebind");
    let after = protocol_state
        .publish(rebind, &protocol())
        .expect("the epoch is published");
    assert_eq!(after.epoch().get(), before.epoch().get() + 1);
    assert_eq!(
        after.generation(),
        tenta_core_types::BindingGeneration::INITIAL
    );
    assert_eq!(
        protocol_state.phase(),
        EpochPhase::Running,
        "publication resumes execution"
    );

    // And a step of the protocol taken out of order is refused rather than silently reordered.
    assert_eq!(
        protocol_state.select_variant(&catalogue[0], &catalogue),
        Err(SchedulerRefusal::EpochPhaseMismatch {
            expected: EpochPhase::Draining,
            found: EpochPhase::Running
        })
    );
}

#[test]
fn a_rebind_prepared_against_another_plan_is_refused() {
    // Two plans, each with its own protocol and its own counter ledger. The second has already
    // published once, so its running epoch is not the one the first prepared a descriptor for.
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let catalogue = vec![hash_in("plan-variant", "b")];
    let composition = BatchComposition::new(2, BTreeSet::from([0])).expect("a composition");

    let mut first = EpochProtocol::running(PlanCounterLedger::initial());
    first
        .begin_change(&commit, &StandingOn::at(&commit), &variant_change())
        .expect("a change opens");
    first
        .select_variant(&catalogue[0], &catalogue)
        .expect("a prepared variant");
    let stranger = first
        .rebind(composition.clone())
        .expect("a rebind descriptor");
    assert_eq!(stranger.from().get(), 0);

    let mut second = EpochProtocol::running(PlanCounterLedger::initial());
    second
        .begin_change(&commit, &StandingOn::at(&commit), &variant_change())
        .expect("a change opens");
    second
        .select_variant(&catalogue[0], &catalogue)
        .expect("a prepared variant");
    let own = second.rebind(composition.clone()).expect("a rebind");
    second.publish(own, &protocol()).expect("the first epoch");
    assert_eq!(second.observe().epoch().get(), 1);

    second
        .begin_change(&commit, &StandingOn::at(&commit), &variant_change())
        .expect("a second change opens");
    second
        .select_variant(&catalogue[0], &catalogue)
        .expect("a prepared variant");
    let _own = second.rebind(composition).expect("a rebind");

    assert_eq!(
        second.publish(stranger, &protocol()),
        Err(SchedulerRefusal::RebindIsForAnotherEpoch {
            prepared_for: 0,
            running: 1
        })
    );
    assert_eq!(
        second.observe().epoch().get(),
        1,
        "the refused publication moved nothing"
    );
    assert_eq!(second.phase(), EpochPhase::ReadyToPublish);
}

// ---------------------------------------------------------------------------
// Hysteresis
// ---------------------------------------------------------------------------

#[test]
fn hysteresis_suppresses_oscillation() {
    let enter = LoadShare::per_mille(700).expect("a share");
    let exit = LoadShare::per_mille(300).expect("a share");
    let window = 100;
    let mut hysteresis = EpochHysteresis::band(enter, exit, window).expect("a band");

    // Telemetry sitting on the entry threshold and crossing it twenty times inside the window.
    let mut changes = 0;
    for step in 0..20_u64 {
        let above = LoadShare::per_mille(701).expect("a share");
        let below = LoadShare::per_mille(699).expect("a share");
        for (offset, reading) in [(0, above), (1, below)] {
            let tick = Tick::new(step * 2 + offset);
            if hysteresis.observe(tick, reading).expect("a verdict")
                == HysteresisVerdict::ChangeEpoch
            {
                changes += 1;
            }
        }
    }
    assert_eq!(
        changes, 1,
        "forty readings across the threshold produced {changes} epoch changes"
    );
    assert_eq!(hysteresis.changes(), 1);
    assert!(hysteresis.engaged());

    // A reading that does leave the band, but inside the window, is still held — and the report
    // says by how much.
    let tick = Tick::new(50);
    assert_eq!(
        hysteresis
            .observe(tick, LoadShare::NONE)
            .expect("a verdict"),
        HysteresisVerdict::Hold
    );
    assert_eq!(
        hysteresis.suppression_at(tick),
        Err(SchedulerRefusal::EpochChangeSuppressed {
            since_ticks: 50,
            window_ticks: window
        })
    );

    // Once the window has passed, the same reading is admitted — so the suppression was the
    // interval and not a machine that had stopped answering.
    assert_eq!(
        hysteresis
            .observe(Tick::new(100), LoadShare::NONE)
            .expect("a verdict"),
        HysteresisVerdict::ChangeEpoch
    );
    assert_eq!(hysteresis.changes(), 2);
    assert!(!hysteresis.engaged());
}

#[test]
fn a_hysteresis_band_is_checked_and_its_ticks_are_monotonic() {
    let seven_hundred = LoadShare::per_mille(700).expect("a share");
    assert_eq!(
        EpochHysteresis::band(seven_hundred, seven_hundred, 10),
        Err(SchedulerRefusal::HysteresisBandIsNotABand {
            enter: 700,
            exit: 700
        })
    );
    let mut hysteresis = EpochHysteresis::band(
        seven_hundred,
        LoadShare::per_mille(300).expect("a share"),
        10,
    )
    .expect("a band");
    hysteresis
        .observe(Tick::new(5), LoadShare::NONE)
        .expect("a verdict");
    assert_eq!(
        hysteresis.observe(Tick::new(4), LoadShare::NONE),
        Err(SchedulerRefusal::TickWentBackwards {
            observed: 4,
            current: 5
        })
    );
}

// ---------------------------------------------------------------------------
// Preemption
// ---------------------------------------------------------------------------

#[test]
fn preemption_only_at_safe_point() {
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let mut preemption = PreemptionMachine::running(
        request_id(),
        WorkloadKind::Stateful(StatefulWorkloadKind::Decode),
    );

    // A commit observed with nothing requested does not stop the work.
    assert_eq!(
        preemption.observe_commit(&commit),
        Ok(PreemptionOutcome::StepContinues)
    );

    assert_eq!(
        preemption.request_preemption(),
        PreemptionState::Requested,
        "asking is a signal"
    );
    assert!(
        preemption.step_may_continue(),
        "the step that is running must finish"
    );
    assert_eq!(
        preemption.resume_point(),
        Err(SchedulerRefusal::NotPreempted),
        "nothing has been preempted, so there is nothing to resume from"
    );

    let outcome = preemption
        .observe_commit(&commit)
        .expect("the commit is this request's");
    let PreemptionOutcome::Preempted(resume) = outcome else {
        panic!("a requested preemption lands on the first committed safe point");
    };
    assert!(!preemption.step_may_continue());
    assert_eq!(preemption.state(), PreemptionState::Preempted);
    let ResumePoint::CommittedSafePoint {
        request,
        step,
        workload,
        versions,
    } = &resume
    else {
        panic!("a stateful workload resumes from a committed safe point");
    };
    assert_eq!(*request, request_id());
    assert_eq!(*step, commit.safe_point().step());
    assert_eq!(*workload, StatefulWorkloadKind::Decode);
    assert_eq!(
        versions.as_slice(),
        commit.safe_point().logical_state_versions(),
        "the resume point restates the commit rather than recording state of its own"
    );
    assert_eq!(
        resume.published_state_versions(),
        &[(state_id(), StateVersion::from_raw(2))]
    );

    // A commit of another request is not this work's safe point.
    let mut other = PreemptionMachine::running(
        RequestId::new(REQUEST + 1).expect("another request"),
        WorkloadKind::Stateful(StatefulWorkloadKind::Decode),
    );
    other.request_preemption();
    assert_eq!(
        other.observe_commit(&commit),
        Err(SchedulerRefusal::SafePointForAnotherRequest)
    );

    // And there is no backend safe point at which a stateful workload may be preempted.
    let mut stateful = PreemptionMachine::running(
        request_id(),
        WorkloadKind::Stateful(StatefulWorkloadKind::PrefillChunk),
    );
    stateful.request_preemption();
    assert_eq!(
        stateful.interrupt_stateless(
            BatchMutationSafePoint::StepBoundary,
            &full_mutation_capabilities(),
            region(1)
        ),
        Err(SchedulerRefusal::StatefulPreemptionNeedsCommittedSafePoint)
    );
}

#[test]
fn stateless_forward_retries_from_region_entry() {
    let machine = authority();
    let commit = decode_commit(&machine, 1, 1);
    let entry = region(4);
    let mut forward = PreemptionMachine::running(request_id(), WorkloadKind::Stateless);

    // A stateless forward has no committed safe point at all.
    assert_eq!(
        forward.observe_commit(&commit),
        Err(SchedulerRefusal::StatelessWorkloadHasNoCommittedSafePoint)
    );

    forward.request_preemption();
    assert_eq!(
        forward.interrupt_stateless(
            BatchMutationSafePoint::CommittedSafePoint,
            &full_mutation_capabilities(),
            entry
        ),
        Err(SchedulerRefusal::StatelessWorkloadHasNoCommittedSafePoint)
    );
    assert_eq!(
        forward.interrupt_stateless(
            BatchMutationSafePoint::ChunkBoundary,
            &step_boundary_only(),
            entry
        ),
        Err(SchedulerRefusal::BackendSafePointNotDeclared),
        "only a point the backend declared may interrupt a forward"
    );

    let outcome = forward
        .interrupt_stateless(
            BatchMutationSafePoint::StepBoundary,
            &full_mutation_capabilities(),
            entry,
        )
        .expect("a declared safe point");
    let PreemptionOutcome::Preempted(resume) = outcome else {
        panic!("a requested interruption at a declared point preempts");
    };
    assert_eq!(resume, ResumePoint::RegionEntry(entry));
    assert!(
        resume.published_state_versions().is_empty(),
        "a stateless forward publishes no logical state"
    );

    assert_eq!(forward.attempts(), 1);
    let resumed = forward.retry_stateless().expect("a retry");
    assert_eq!(resumed, entry, "the retry starts at the region entry");
    assert_eq!(forward.attempts(), 2);
    assert_eq!(forward.state(), PreemptionState::Running);
    assert_eq!(
        forward.resume_point(),
        Err(SchedulerRefusal::NotPreempted),
        "a retried forward has nothing outstanding"
    );
}

// ---------------------------------------------------------------------------
// Admission
// ---------------------------------------------------------------------------

fn proposal(
    work: u64,
    amount: u64,
    class: LatencyClass,
    hot_tier: HotTierForecast,
    policy: ServiceDegradationPolicy,
) -> AdmissionProposal {
    AdmissionProposal::new(
        WorkId::new(work).expect("a work identity"),
        budget_request(amount),
        class,
        residency(),
        hot_tier,
        policy,
    )
}

fn healthy_tier() -> HotTierForecast {
    HotTierForecast::of(1_024, 16)
}

#[test]
fn admission_rejects_without_path_to_in_use() {
    let control = RequestAdmission::over(budget_ledger(16));
    let contracts = lossy_contracts();
    let request = proposal(
        1,
        1,
        LatencyClass::Interactive,
        healthy_tier(),
        ServiceDegradationPolicy::Refuse,
    );

    // No declared edge reaches the in-use node at all.
    assert_eq!(
        control.admit(&request, &empty_graph(), &contracts),
        Err(SchedulerRefusal::NoGuaranteedPathToInUse)
    );
    assert_eq!(
        control.accepted().expect("the accepted list"),
        Vec::new(),
        "a refused request left nothing on the accepted list"
    );
    assert_eq!(
        control
            .available(ReservationKind::Memory)
            .expect("the budget"),
        16,
        "a refused request reserved nothing"
    );

    // A path that exists only through a lossy edge is not a *guaranteed* path to the same state,
    // and under a refusing policy it is a rejection too.
    assert_eq!(
        control.admit(&request, &lossy_graph(), &contracts),
        Err(SchedulerRefusal::NoGuaranteedPathToInUse)
    );

    // An exact path is admitted, at the class that was asked for.
    let admitted = control
        .admit(&request, &exact_graph(), &contracts)
        .expect("an exact path is a guaranteed path");
    assert_eq!(admitted.service_class(), LatencyClass::Interactive);
    assert!(
        admitted.reductions().is_empty(),
        "a request admitted at the class it asked for records no reduction"
    );
    assert!(matches!(admitted.residency(), ResidencyOutcome::Exact(_)));
    assert_eq!(control.accepted().expect("the list").len(), 1);
}

#[test]
fn admission_declares_a_weaker_service_class_instead_of_accepting_silently() {
    let contracts = lossy_contracts();

    // A lossy-only path, admitted at a weaker class.
    let control = RequestAdmission::over(budget_ledger(16));
    let admitted = control
        .admit(
            &proposal(
                1,
                1,
                LatencyClass::Interactive,
                healthy_tier(),
                ServiceDegradationPolicy::ReduceTo(LatencyClass::Batch),
            ),
            &lossy_graph(),
            &contracts,
        )
        .expect("a declared degradation");
    assert_eq!(admitted.service_class(), LatencyClass::Batch);
    assert_eq!(admitted.reductions().len(), 1, "one trigger, one reduction");
    let reduction = admitted.reductions()[0];
    assert_eq!(reduction.from(), LatencyClass::Interactive);
    assert_eq!(reduction.to(), LatencyClass::Batch);
    assert_eq!(
        reduction.trigger(),
        DegradationTrigger::LossyResidencyPathOnly
    );
    assert_eq!(
        control.accepted().expect("the list")[0].service_class(),
        LatencyClass::Batch,
        "the accepted list records the class the request was actually admitted at"
    );

    // A hot tier that would be emptied before the deadline: the same two answers and no third.
    let draining = HotTierForecast::of(8, 4_096);
    assert!(draining.would_drain());
    let control = RequestAdmission::over(budget_ledger(16));
    assert_eq!(
        control.admit(
            &proposal(
                2,
                1,
                LatencyClass::Interactive,
                draining,
                ServiceDegradationPolicy::Refuse,
            ),
            &exact_graph(),
            &contracts,
        ),
        Err(SchedulerRefusal::HotTierWouldDrain {
            free_blocks: 8,
            projected_blocks: 4_096
        })
    );
    let admitted = control
        .admit(
            &proposal(
                3,
                1,
                LatencyClass::Streaming,
                draining,
                ServiceDegradationPolicy::ReduceTo(LatencyClass::Batch),
            ),
            &exact_graph(),
            &contracts,
        )
        .expect("a declared degradation");
    assert_eq!(
        admitted
            .reductions()
            .iter()
            .map(|reduction| reduction.trigger())
            .collect::<Vec<_>>(),
        vec![DegradationTrigger::HotTierWouldDrain]
    );

    // A "reduction" that does not reduce is refused, so a degradation cannot be recorded for a
    // promise that was never lowered.
    assert_eq!(
        ServiceClassReduction::declared(
            LatencyClass::Batch,
            LatencyClass::Interactive,
            DegradationTrigger::HotTierWouldDrain
        ),
        Err(SchedulerRefusal::ServiceClassNotReduced {
            from: LatencyClass::Batch,
            to: LatencyClass::Interactive
        })
    );
    assert_eq!(
        control.admit(
            &proposal(
                4,
                1,
                LatencyClass::Batch,
                draining,
                ServiceDegradationPolicy::ReduceTo(LatencyClass::Batch),
            ),
            &exact_graph(),
            &contracts,
        ),
        Err(SchedulerRefusal::ServiceClassNotReduced {
            from: LatencyClass::Batch,
            to: LatencyClass::Batch
        })
    );
}

#[test]
fn admission_records_every_trigger_that_reduced_the_service_class() {
    // Both triggers fire on one proposal: the only path to the in-use profile is lossy, and the hot
    // tier would be emptied before the deadline. The policy names one weaker class, so both
    // triggers reduce the class the request asked for to that same class — and both are recorded,
    // because a request admitted at a weaker class for two reasons was not admitted for one.
    let contracts = lossy_contracts();
    let draining = HotTierForecast::of(8, 4_096);
    assert!(draining.would_drain());
    let control = RequestAdmission::over(budget_ledger(16));
    let admitted = control
        .admit(
            &proposal(
                1,
                1,
                LatencyClass::Interactive,
                draining,
                ServiceDegradationPolicy::ReduceTo(LatencyClass::Batch),
            ),
            &lossy_graph(),
            &contracts,
        )
        .expect("two triggers reduce to the declared class, they do not refuse the request");
    assert_eq!(admitted.service_class(), LatencyClass::Batch);
    assert_eq!(
        admitted
            .reductions()
            .iter()
            .map(|reduction| (reduction.from(), reduction.to(), reduction.trigger()))
            .collect::<Vec<_>>(),
        vec![
            (
                LatencyClass::Interactive,
                LatencyClass::Batch,
                DegradationTrigger::LossyResidencyPathOnly
            ),
            (
                LatencyClass::Interactive,
                LatencyClass::Batch,
                DegradationTrigger::HotTierWouldDrain
            ),
        ],
        "every reduction is measured against the class the request asked for, so the second \
         trigger is not a reduction from a class to itself"
    );
    assert_eq!(
        control.accepted().expect("the list")[0].service_class(),
        LatencyClass::Batch
    );

    // The invariant the chain rests on is untouched: a policy that cannot reduce the class the
    // request asked for is still a refusal, for the first trigger as much as for the second.
    let control = RequestAdmission::over(budget_ledger(16));
    assert_eq!(
        control.admit(
            &proposal(
                2,
                1,
                LatencyClass::Batch,
                draining,
                ServiceDegradationPolicy::ReduceTo(LatencyClass::Batch),
            ),
            &lossy_graph(),
            &contracts,
        ),
        Err(SchedulerRefusal::ServiceClassNotReduced {
            from: LatencyClass::Batch,
            to: LatencyClass::Batch
        })
    );
    assert_eq!(
        control.accepted().expect("the accepted list"),
        Vec::new(),
        "a refused request left nothing on the accepted list"
    );
}

#[test]
fn a_residency_requirement_must_target_the_in_use_phase() {
    assert_eq!(
        ResidencyRequirement::to_in_use(in_use(), at_rest()),
        Err(SchedulerRefusal::ResidencyTargetIsNotInUse)
    );
}

#[test]
fn admission_reservation_race() {
    // One unit of every budget, and two threads that want it at the same instant.
    let control = RequestAdmission::over(budget_ledger(1));
    let graph = exact_graph();
    let contracts = lossy_contracts();
    let barrier = Barrier::new(2);

    let (first, second) = std::thread::scope(|scope| {
        let control = &control;
        let graph = &graph;
        let contracts = &contracts;
        let barrier = &barrier;
        let left = scope.spawn(move || {
            let request = proposal(
                1,
                1,
                LatencyClass::Interactive,
                healthy_tier(),
                ServiceDegradationPolicy::Refuse,
            );
            barrier.wait();
            control.admit(&request, graph, contracts)
        });
        let right = scope.spawn(move || {
            let request = proposal(
                2,
                1,
                LatencyClass::Interactive,
                healthy_tier(),
                ServiceDegradationPolicy::Refuse,
            );
            barrier.wait();
            control.admit(&request, graph, contracts)
        });
        (
            left.join().expect("the first thread finished"),
            right.join().expect("the second thread finished"),
        )
    });

    let winners = usize::from(first.is_ok()) + usize::from(second.is_ok());
    assert_eq!(winners, 1, "exactly one admission may take the last unit");
    let loser = match (first, second) {
        (Ok(_), Err(refusal)) | (Err(refusal), Ok(_)) => refusal,
        (Ok(_), Ok(_)) => panic!("both admissions took the same last unit"),
        (Err(left), Err(right)) => panic!("neither admission succeeded: {left} / {right}"),
    };
    assert_eq!(
        loser,
        SchedulerRefusal::BudgetExhausted {
            kind: ReservationKind::Memory,
            requested: 1,
            available: 0
        },
        "the loser is refused, not silently downgraded"
    );

    println!(
        "admission race: 2 threads, every budget at capacity 1, winners={winners}, \
         loser refused with `{loser}`"
    );

    // The accepted list and the ledger are written under one lock, so they cannot disagree.
    assert_eq!(control.accepted().expect("the list").len(), 1);
    assert_eq!(control.outstanding().expect("the ledger"), 1);
    for kind in ReservationKind::ALL {
        assert_eq!(
            control.available(*kind).expect("a budget"),
            0,
            "{kind} should be fully reserved"
        );
    }
}

#[test]
fn a_reservation_is_complete_or_it_does_not_exist() {
    let short: Vec<(ReservationKind, u64)> = ReservationKind::ALL
        .iter()
        .filter(|kind| **kind != ReservationKind::NetworkBudget)
        .map(|kind| (*kind, 8))
        .collect();
    assert_eq!(
        BudgetRequest::of(&short),
        Err(SchedulerRefusal::ReservationIncomplete {
            kind: ReservationKind::NetworkBudget
        })
    );
    assert_eq!(
        BudgetRequest::of(&[(ReservationKind::Memory, 0)]),
        Err(SchedulerRefusal::ReservationIncomplete {
            kind: ReservationKind::Memory
        })
    );

    // A request that cannot be served leaves every budget exactly as it found it, rather than
    // holding the four it could take while the fifth is refused.
    let mut ledger = BudgetLedger::declared(&[
        (ReservationKind::Memory, 16),
        (ReservationKind::State, 16),
        (ReservationKind::RequestSlot, 16),
        (ReservationKind::DeviceBudget, 16),
        (ReservationKind::NetworkBudget, 1),
    ])
    .expect("a ledger");
    assert_eq!(
        ledger.reserve(&budget_request(8)),
        Err(SchedulerRefusal::BudgetExhausted {
            kind: ReservationKind::NetworkBudget,
            requested: 8,
            available: 1
        })
    );
    for kind in ReservationKind::ALL {
        let expected = if *kind == ReservationKind::NetworkBudget {
            1
        } else {
            16
        };
        assert_eq!(ledger.available(*kind).expect("a budget"), expected);
    }

    // And a release gives back exactly what the ledger recorded, so the grants a caller returns
    // cannot inflate a budget.
    let held = reservation(8);
    assert_eq!(held.amount_of(ReservationKind::Memory), Ok(8));
    assert_eq!(held.grants().len(), ReservationKind::ALL.len());
    let mut ledger = budget_ledger(16);
    let taken = ledger.reserve(&budget_request(8)).expect("a grant");
    assert_eq!(ledger.available(ReservationKind::Memory), Ok(8));
    ledger.release(taken).expect("a release");
    assert_eq!(ledger.available(ReservationKind::Memory), Ok(16));
    assert_eq!(ledger.outstanding(), 0);
}

// ---------------------------------------------------------------------------
// The linear admission token
// ---------------------------------------------------------------------------

#[test]
fn admission_binding_is_single_use() {
    let machine = authority();
    let token = admission(&machine, CONTEXT_A, TENANT_A, 1);
    let identity = token.id();
    let item = WorkItem::admitted(
        WorkId::new(1).expect("a work identity"),
        token,
        region(1),
        vec![
            EventId::new(2).expect("an event"),
            EventId::new(2).expect("an event"),
        ],
        LatencyClass::Interactive,
        None,
        Priority::new(7),
        placement(),
        reservation(8),
    );
    assert_eq!(item.admission().id(), identity);
    assert_eq!(item.tenant(), tenant(TENANT_A));
    assert_eq!(item.security_context(), context_id(CONTEXT_A));
    assert_eq!(
        item.dependencies().len(),
        1,
        "an event named twice is one dependency"
    );

    // Dispatching consumes the item with the token, so there is no second dispatch to authorise.
    let taken = item.into_admission();
    assert_eq!(taken.id(), identity);

    // The compile-time half is in the crate documentation: the same token cannot be given to two
    // work items, and the doctest that must fail to compile is checked to still be there.
    let source = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/lib.rs"))
        .expect("the crate root is readable");
    assert!(
        source.contains("//! ```compile_fail"),
        "the compilation that must fail was removed from the crate documentation"
    );
    assert!(
        source.matches("//! ```compile_fail").count() >= 2,
        "both compile-fail proofs must be present"
    );

    // And a second work item needs a second token, which is a second admission through the machine.
    let second = admission(&machine, CONTEXT_A, TENANT_A, 2);
    assert_ne!(
        second.id(),
        identity,
        "every admission is its own single-use token"
    );
}

#[test]
fn a_deadline_is_compared_against_a_time_the_caller_names() {
    let machine = authority();
    let now = std::time::Instant::now();
    let deadline = now + std::time::Duration::from_secs(60);
    let item = WorkItem::admitted(
        WorkId::new(1).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 1),
        region(1),
        Vec::new(),
        LatencyClass::Interactive,
        Some(deadline),
        Priority::HIGHEST,
        placement(),
        reservation(8),
    );
    assert!(!item.deadline_missed_at(now));
    assert!(item.deadline_missed_at(deadline + std::time::Duration::from_secs(1)));

    let no_deadline = WorkItem::admitted(
        WorkId::new(2).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 2),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::LOWEST,
        placement(),
        reservation(8),
    );
    assert!(!no_deadline.deadline_missed_at(deadline + std::time::Duration::from_secs(3_600)));
}

// ---------------------------------------------------------------------------
// Fairness
// ---------------------------------------------------------------------------

/// A candidate for the fairness runs, which measure the distribution of two hundred grants and not
/// what is in any one of them.
///
/// Every candidate here is at the same priority and on the same instance on purpose: a fairness run
/// in which the priorities differed would be measuring the band and calling it fairness.
fn tenant_candidate(work: u64, owner: u64, throughput: u64) -> SchedulingCandidate {
    SchedulingCandidate::new(
        WorkId::new(work).expect("a work identity"),
        tenant(owner),
        context_id(if owner == TENANT_A {
            CONTEXT_A
        } else {
            CONTEXT_B
        }),
        LatencyClass::Batch,
        Priority::LOWEST,
        device(1),
        PartialMerits::zeroed()
            .with(ObjectiveDimension::Throughput, CostUnits::new(throughput))
            .expect("a merit"),
    )
}

/// Two tenants of equal weight and very unequal intensity, over a measured window.
///
/// The loud tenant offers ten candidates every round and the quiet one offers a single candidate,
/// and the loud tenant's throughput merit is a hundred times larger — so a scheduler that ordered
/// candidates by merit alone would grant every round to the loud one.
fn starvation_run(fairness_weight: u32, floor_per_mille: u32) -> (LoadShare, LoadShare, u64) {
    const ROUNDS: u64 = 200;
    let policy = FairnessPolicy::declared(
        &[(tenant(TENANT_A), 1), (tenant(TENANT_B), 1)],
        LoadShare::per_mille(floor_per_mille).expect("a floor"),
    )
    .expect("a fairness policy");
    let objective = ObjectiveFunction::new(weights_with(&[
        (ObjectiveDimension::Throughput, 1),
        (ObjectiveDimension::Fairness, fairness_weight),
    ]));
    let mut scheduler = OnlineScheduler::new(objective, FairnessLedger::under(policy));
    for round in 0..ROUNDS {
        let mut candidates: Vec<SchedulingCandidate> = (0..10)
            .map(|slot| tenant_candidate(round * 100 + slot + 1, TENANT_A, 100))
            .collect();
        candidates.push(tenant_candidate(round * 100 + 90, TENANT_B, 1));
        scheduler.grant(&candidates).expect("a grant");
    }
    let ledger = scheduler.fairness();
    (
        ledger.share_of(tenant(TENANT_A)).expect("a share"),
        ledger.share_of(tenant(TENANT_B)).expect("a share"),
        ROUNDS,
    )
}

#[test]
fn fairness_no_starvation() {
    // The declared threshold. It is a number, written before the run.
    const FLOOR_PER_MILLE: u16 = 400;
    let (loud, quiet, rounds) = starvation_run(1_000, u32::from(FLOOR_PER_MILLE));
    assert_eq!(rounds, 200, "the measuring window");
    assert!(
        quiet.get() >= FLOOR_PER_MILLE,
        "the quieter tenant held {quiet} over {rounds} grants, below the declared floor of \
         {FLOOR_PER_MILLE} per mille"
    );
    assert_eq!(
        (loud.get(), quiet.get()),
        (500, 500),
        "two tenants of equal weight, both backlogged, split the window exactly"
    );
    println!(
        "fairness: window={rounds} grants, weights 1:1, floor={FLOOR_PER_MILLE} per mille, \
         loud tenant offers 10 candidates per round at throughput merit 100, quiet tenant offers 1 \
         at merit 1 -> loud={loud} quiet={quiet}"
    );
}

#[test]
fn fairness_without_its_weight_starves_the_quieter_tenant() {
    // The same workload with the fairness weight and the floor removed. If this passed, the test
    // above would prove nothing about the mechanism.
    let (loud, quiet, rounds) = starvation_run(0, 0);
    assert_eq!(
        (loud.get(), quiet.get()),
        (1_000, 0),
        "with no fairness weight and no floor the loud tenant takes all {rounds} grants"
    );
    println!(
        "fairness control: window={rounds} grants, fairness weight 0, floor 0 -> \
         loud={loud} quiet={quiet}"
    );
}

#[test]
fn the_fairness_floor_eliminates_the_tenant_that_is_ahead() {
    let policy = FairnessPolicy::declared(
        &[(tenant(TENANT_A), 1), (tenant(TENANT_B), 1)],
        LoadShare::per_mille(400).expect("a floor"),
    )
    .expect("a fairness policy");
    let mut ledger = FairnessLedger::under(policy);
    for _ in 0..9 {
        ledger
            .record_grant(tenant(TENANT_A), LatencyClass::Batch)
            .expect("a grant");
    }
    ledger
        .record_grant(tenant(TENANT_B), LatencyClass::Interactive)
        .expect("a grant");

    assert_eq!(
        ledger.share_of(tenant(TENANT_A)).expect("a share").get(),
        900
    );
    assert_eq!(
        ledger.share_of(tenant(TENANT_B)).expect("a share").get(),
        100
    );
    assert_eq!(
        ledger
            .share_of_class(tenant(TENANT_B), LatencyClass::Interactive)
            .expect("a share")
            .get(),
        100,
        "the metric is per tenant and per service class"
    );
    assert_eq!(
        ledger
            .share_of_class(tenant(TENANT_B), LatencyClass::Batch)
            .expect("a share")
            .get(),
        0
    );
    assert_eq!(
        ledger
            .entitlement_of(tenant(TENANT_B))
            .expect("an entitlement")
            .get(),
        500
    );
    assert_eq!(
        ledger
            .starved(&[tenant(TENANT_A), tenant(TENANT_B)])
            .expect("the starved set"),
        vec![tenant(TENANT_B)]
    );
    assert_eq!(
        ledger
            .starved(&[tenant(TENANT_A)])
            .expect("the starved set"),
        Vec::new(),
        "a tenant with nothing to run cannot be starved by a grant to somebody else"
    );

    // With the fairness weight at zero, only the floor is left — and it still moves the grant.
    let objective =
        ObjectiveFunction::new(weights_with(&[(ObjectiveDimension::Throughput, 1_000)]));
    let mut scheduler = OnlineScheduler::new(objective, ledger);
    let granted = scheduler
        .grant(&[
            tenant_candidate(1, TENANT_A, 1_000_000),
            tenant_candidate(2, TENANT_B, 1),
        ])
        .expect("a grant");
    assert_eq!(
        granted.tenant(),
        tenant(TENANT_B),
        "a hard floor cannot be outweighed by a throughput merit"
    );
}

#[test]
fn fairness_floor_selects_among_starved_tenants() {
    // Three tenants of equal weight and a floor of 300 per mille. `TENANT_C` took every grant so
    // far, so `TENANT_A` and `TENANT_B` are *both* under the floor at the same time — which two
    // tenants alone cannot be, because their shares add up to the whole window.
    let policy = FairnessPolicy::declared(
        &[
            (tenant(TENANT_A), 1),
            (tenant(TENANT_B), 1),
            (tenant(TENANT_C), 1),
        ],
        LoadShare::per_mille(300).expect("a floor"),
    )
    .expect("a fairness policy");
    let mut ledger = FairnessLedger::under(policy);
    for _ in 0..10 {
        ledger
            .record_grant(tenant(TENANT_C), LatencyClass::Batch)
            .expect("a grant");
    }
    let all = [tenant(TENANT_A), tenant(TENANT_B), tenant(TENANT_C)];
    assert_eq!(
        ledger.starved(&all).expect("the starved set"),
        vec![tenant(TENANT_A), tenant(TENANT_B)],
        "two tenants are below the floor at once"
    );

    let objective =
        ObjectiveFunction::new(weights_with(&[(ObjectiveDimension::Throughput, 1_000)]));
    let mut scheduler = OnlineScheduler::new(objective, ledger);

    // Work is queued for all three. The floor has to pick one of the two starved tenants, not
    // refuse every candidate because each of them belongs to a tenant that is not the other starved
    // one. `TENANT_C` offers a throughput merit a million times larger and must still lose, because
    // the floor is a hard constraint and no weight outweighs one.
    let granted = scheduler
        .grant(&[
            tenant_candidate(1, TENANT_A, 1),
            tenant_candidate(2, TENANT_B, 1),
            tenant_candidate(3, TENANT_C, 1_000_000),
        ])
        .expect("a scheduler with queued work below the floor still schedules");
    assert_eq!(
        granted.tenant(),
        tenant(TENANT_A),
        "the grant went to a tenant that is not one of the two below the floor"
    );

    // Sixty more rounds with all three backlogged. The contract the floor states is checked on
    // every single round: while anybody with work is below the floor, the grant goes to somebody
    // who is below the floor — never to the tenant that is ahead.
    for round in 0..60_u64 {
        let starved = scheduler
            .fairness()
            .starved(&all)
            .expect("the starved set")
            .clone();
        let granted = scheduler
            .grant(&[
                tenant_candidate(round * 10 + 11, TENANT_A, 1),
                tenant_candidate(round * 10 + 12, TENANT_B, 1),
                tenant_candidate(round * 10 + 13, TENANT_C, 1_000_000),
            ])
            .expect("a grant");
        if !starved.is_empty() {
            assert!(
                starved.contains(&granted.tenant()),
                "round {round}: the grant went to a tenant outside the starved set {starved:?}"
            );
        }
    }

    // The measured outcome, in numbers. Two tenants that held nothing at all now hold within one
    // grant of the declared floor each — `share_of` divides down, so a cumulative counter
    // approaches the floor from below rather than sitting exactly on it — and the tenant that held
    // the whole window is down to a little over a third of it.
    let ledger = scheduler.fairness();
    assert_eq!(ledger.grants(), 71, "ten primed grants and sixty-one more");
    assert_eq!(
        (
            ledger.grants_of(tenant(TENANT_A)).expect("a count"),
            ledger.grants_of(tenant(TENANT_B)).expect("a count"),
            ledger.grants_of(tenant(TENANT_C)).expect("a count"),
        ),
        (21, 21, 29)
    );
    let shares = (
        ledger.share_of(tenant(TENANT_A)).expect("a share"),
        ledger.share_of(tenant(TENANT_B)).expect("a share"),
        ledger.share_of(tenant(TENANT_C)).expect("a share"),
    );
    assert_eq!(
        (shares.0.get(), shares.1.get(), shares.2.get()),
        (295, 295, 408)
    );
    println!(
        "fairness floor: 3 tenants, weights 1:1:1, floor=300 per mille, 10 grants primed to \
         TENANT_C, 61 rounds with all three backlogged -> A={} B={} C={}",
        shares.0, shares.1, shares.2
    );
}

#[test]
fn a_fairness_policy_refuses_a_weight_of_zero() {
    assert_eq!(
        FairnessPolicy::declared(&[(tenant(TENANT_A), 0)], LoadShare::NONE),
        Err(SchedulerRefusal::FairnessWeightIsZero {
            tenant: tenant(TENANT_A)
        })
    );
    let policy =
        FairnessPolicy::declared(&[(tenant(TENANT_A), 1)], LoadShare::NONE).expect("a policy");
    let ledger = FairnessLedger::under(policy);
    assert_eq!(
        ledger.share_of(tenant(TENANT_B)),
        Err(SchedulerRefusal::UnknownTenant {
            tenant: tenant(TENANT_B)
        })
    );
    assert_eq!(
        ledger.share_of(tenant(TENANT_A)),
        Err(SchedulerRefusal::FairnessWindowIsEmpty),
        "no grant has been recorded, so no share is defined"
    );
}

// ---------------------------------------------------------------------------
// The cost estimate and its calibration
// ---------------------------------------------------------------------------

#[test]
fn axis_shapes_match_the_fields() {
    let estimate = CostEstimate::new(flat_estimate(10)).expect("an estimate");
    let mut distributions = 0;
    let mut resources = 0;
    for axis in CostAxis::ALL {
        let value = estimate.axis(*axis);
        assert_eq!(
            value.shape(),
            axis.shape(),
            "{axis} declares {:?} and holds {:?}",
            axis.shape(),
            value.shape()
        );
        match value.shape() {
            AxisShape::Distribution => distributions += 1,
            AxisShape::Resource => resources += 1,
        }
    }
    assert_eq!(
        (distributions, resources),
        (11, 2),
        "chapter 24 has eleven distributions and two resource charges"
    );
    assert_eq!(estimate.expected(), Ok(CostUnits::new(110)));
    assert_eq!(estimate.tail(), Ok(CostUnits::new(110)));
    assert_eq!(estimate.worst_case(), Ok(CostUnits::new(110)));
    assert_eq!(
        estimate.axis(CostAxis::StorageEndurance),
        AxisValue::Resource(ResourceCost::of(7, ResourceUnit::MediumWriteUnits))
    );
}

#[test]
fn a_cost_is_a_distribution_with_a_tail() {
    let ordered = Distribution::of(CostUnits::new(10), CostUnits::new(40), CostUnits::new(100))
        .expect("an ordered distribution");
    assert_eq!(ordered.median(), CostUnits::new(10));
    assert_eq!(ordered.tail(), CostUnits::new(40));
    assert_eq!(ordered.worst_case(), CostUnits::new(100));
    assert_eq!(
        Distribution::of(CostUnits::new(40), CostUnits::new(10), CostUnits::new(100)),
        Err(SchedulerRefusal::DistributionNotOrdered)
    );

    // A candidate whose median is smaller and whose tail is larger is a different candidate, which
    // is the whole reason the estimate is not one number.
    let mut draft = flat_estimate(10);
    draft.compute = ordered;
    let estimate = CostEstimate::new(draft).expect("an estimate");
    assert_eq!(estimate.expected(), Ok(CostUnits::new(110)));
    assert_eq!(estimate.tail(), Ok(CostUnits::new(140)));
    assert_eq!(estimate.worst_case(), Ok(CostUnits::new(200)));
}

#[test]
fn an_estimate_refuses_a_swapped_unit_a_repeated_domain_and_an_impossible_confidence() {
    let mut draft = flat_estimate(10);
    draft.storage_endurance = ResourceCost::of(7, ResourceUnit::Bytes);
    assert_eq!(
        CostEstimate::new(draft),
        Err(SchedulerRefusal::ResourceCostInWrongUnit {
            axis: CostAxis::StorageEndurance,
            expected: ResourceUnit::MediumWriteUnits,
            found: ResourceUnit::Bytes
        })
    );

    let domain = BandwidthDomainId::new(1).expect("a domain");
    let mut draft = flat_estimate(10);
    draft.bandwidth_domains = vec![
        PredictedBandwidthLoad::of(domain, LoadShare::per_mille(250).expect("a share")),
        PredictedBandwidthLoad::of(domain, LoadShare::per_mille(250).expect("a share")),
    ];
    assert_eq!(
        CostEstimate::new(draft),
        Err(SchedulerRefusal::BandwidthDomainNamedTwice { domain })
    );

    let contention = ContentionDomainId::new(2).expect("a domain");
    let mut draft = flat_estimate(10);
    draft.contention_domains = vec![
        PredictedContentionLoad::of(contention, LoadShare::NONE),
        PredictedContentionLoad::of(contention, LoadShare::WHOLE),
    ];
    assert_eq!(
        CostEstimate::new(draft),
        Err(SchedulerRefusal::ContentionDomainNamedTwice { domain: contention })
    );

    assert_eq!(
        Confidence::new(f32::NAN),
        Err(SchedulerRefusal::ConfidenceOutOfRange)
    );
    assert_eq!(
        Confidence::new(1.5),
        Err(SchedulerRefusal::ConfidenceOutOfRange)
    );
    assert_eq!(
        LoadShare::per_mille(1_001),
        Err(SchedulerRefusal::ShareOutOfRange { per_mille: 1_001 })
    );

    // The domain loads are readable per domain, so a shared resource is charged rather than summed.
    let estimate = CostEstimate::new(flat_estimate(10)).expect("an estimate");
    assert_eq!(
        estimate.bandwidth_load_on(BandwidthDomainId::new(1).expect("a domain")),
        Some(LoadShare::per_mille(250).expect("a share"))
    );
    assert_eq!(
        estimate.bandwidth_load_on(BandwidthDomainId::new(9).expect("a domain")),
        None
    );
    assert_eq!(
        estimate.contention_load_on(ContentionDomainId::new(1).expect("a domain")),
        Some(LoadShare::per_mille(125).expect("a share"))
    );
    assert_eq!(estimate.confidence().get(), 0.5);
}

#[test]
fn cost_model_update_rejects_wrong_version() {
    let mut model = cost_model();
    let policy = CalibrationPolicy::declared(5, 500).expect("a policy");
    let wrong: Vec<CostObservation> = (0..5)
        .map(|index| {
            CostObservation::recorded(
                CostModelSchema::new(2),
                CostAxis::Compute,
                CostUnits::new(100 + index),
            )
        })
        .collect();
    assert_eq!(
        model.update(CostAxis::Compute, &wrong, &policy),
        Err(SchedulerRefusal::CostModelSchemaMismatch {
            expected: 1,
            found: 2
        })
    );
    assert_eq!(
        model.revision(),
        1,
        "a refused update did not move the model"
    );
    assert_eq!(
        model.coefficient_of(CostAxis::Compute),
        Ok(CostUnits::new(100))
    );

    // An observation of another axis is refused too, and the whole batch with it.
    let mixed = vec![
        CostObservation::recorded(
            CostModelSchema::new(1),
            CostAxis::Compute,
            CostUnits::new(1),
        ),
        CostObservation::recorded(
            CostModelSchema::new(1),
            CostAxis::Network,
            CostUnits::new(1),
        ),
        CostObservation::recorded(
            CostModelSchema::new(1),
            CostAxis::Compute,
            CostUnits::new(1),
        ),
    ];
    assert_eq!(
        model.update(CostAxis::Compute, &mixed, &policy),
        Err(SchedulerRefusal::CalibrationAxisMismatch {
            expected: CostAxis::Compute,
            found: CostAxis::Network
        })
    );

    // And a batch too small for a median to be robust over.
    let short = vec![CostObservation::recorded(
        CostModelSchema::new(1),
        CostAxis::Compute,
        CostUnits::new(120),
    )];
    assert_eq!(
        model.update(CostAxis::Compute, &short, &policy),
        Err(SchedulerRefusal::CalibrationSampleTooSmall {
            observed: 1,
            required: 5
        })
    );
    assert_eq!(
        CalibrationPolicy::declared(2, 500),
        Err(SchedulerRefusal::CalibrationSampleTooSmall {
            observed: 2,
            required: CalibrationPolicy::MINIMUM_ROBUST_SAMPLES
        })
    );
}

#[test]
fn a_single_anomaly_does_not_move_the_cost_model() {
    let policy = CalibrationPolicy::declared(5, 500).expect("a policy");
    let observe = |values: &[u64]| -> Vec<CostObservation> {
        values
            .iter()
            .map(|value| {
                CostObservation::recorded(
                    CostModelSchema::new(1),
                    CostAxis::Compute,
                    CostUnits::new(*value),
                )
            })
            .collect()
    };

    let mut clean = cost_model();
    let clean_next = clean
        .update(
            CostAxis::Compute,
            &observe(&[110, 111, 112, 113, 114]),
            &policy,
        )
        .expect("a calibration");
    let mut spiked = cost_model();
    let spiked_next = spiked
        .update(
            CostAxis::Compute,
            &observe(&[110, 111, 112, 113, 11_400]),
            &policy,
        )
        .expect("a calibration");
    assert_eq!(
        clean_next, spiked_next,
        "one reading a hundred times too large moved the model"
    );
    assert_eq!(clean_next, CostUnits::new(112));
    assert_eq!(clean.revision(), 2, "an accepted update moves the revision");

    // And the step is bounded: a batch that is all anomaly walks rather than jumps.
    let mut model = cost_model();
    let next = model
        .update(
            CostAxis::Compute,
            &observe(&[10_000, 10_000, 10_000, 10_000, 10_000]),
            &policy,
        )
        .expect("a calibration");
    assert_eq!(
        next,
        CostUnits::new(150),
        "a coefficient of 100 with a 500 per mille step cannot exceed 150"
    );
    let next = model
        .update(CostAxis::Compute, &observe(&[0, 0, 0, 0, 0]), &policy)
        .expect("a calibration");
    assert_eq!(
        next,
        CostUnits::new(75),
        "and it walks back by the same bound"
    );
}

#[test]
fn a_weighted_cost_carries_the_point_and_the_confidence_it_stands_on() {
    // One axis with a spread, everything else flat. The median and the tail of the same estimate
    // are therefore two different numbers under the same model.
    let mut draft = flat_estimate(10);
    draft.compute = Distribution::of(CostUnits::new(10), CostUnits::new(40), CostUnits::new(100))
        .expect("an ordered distribution");
    let estimate = CostEstimate::new(draft).expect("an estimate");
    let model = cost_model();

    // Eleven distribution axes at 10 apart from compute, plus the two resource charges, all times
    // the coefficient of 100.
    let median = model
        .evaluate(&estimate, CostPoint::Median)
        .expect("a weighted cost");
    let tail = model
        .evaluate(&estimate, CostPoint::Tail)
        .expect("a weighted cost");
    let flat_axes = 10 * 10 + 7 + 4_096;
    assert_eq!(median.value(), CostUnits::new((flat_axes + 10) * 100));
    assert_eq!(tail.value(), CostUnits::new((flat_axes + 40) * 100));
    assert_eq!(median.point(), CostPoint::Median);
    assert_eq!(tail.point(), CostPoint::Tail);
    assert_eq!(median.confidence(), estimate.confidence());
    assert_eq!(median.revision(), model.revision());

    // A median and a tail are not two values of one quantity.
    assert_eq!(
        median.comparable_with(tail),
        Err(SchedulerRefusal::CostPointsDiffer {
            expected: CostPoint::Median,
            found: CostPoint::Tail
        })
    );
    assert_eq!(median.comparable_with(median), Ok(()));

    // And neither are two numbers from two revisions of the model.
    let mut recalibrated = cost_model();
    recalibrated
        .update(
            CostAxis::Compute,
            &[
                CostObservation::recorded(
                    CostModelSchema::new(1),
                    CostAxis::Compute,
                    CostUnits::new(120),
                ),
                CostObservation::recorded(
                    CostModelSchema::new(1),
                    CostAxis::Compute,
                    CostUnits::new(120),
                ),
                CostObservation::recorded(
                    CostModelSchema::new(1),
                    CostAxis::Compute,
                    CostUnits::new(120),
                ),
            ],
            &CalibrationPolicy::declared(3, 500).expect("a policy"),
        )
        .expect("a calibration");
    let after: WeightedCost = recalibrated
        .evaluate(&estimate, CostPoint::Median)
        .expect("a weighted cost");
    assert_eq!(
        median.comparable_with(after),
        Err(SchedulerRefusal::CostModelRevisionsDiffer {
            expected: 1,
            found: 2
        }),
        "two revisions of one model order candidates on two different scales"
    );

    // Every axis contributes at the point asked for, and a resource charge has the same value at
    // all three because it has no spread.
    for point in CostPoint::ALL {
        assert_eq!(
            estimate.axis(CostAxis::StagingMemory).at(*point),
            CostUnits::new(4_096)
        );
    }
    assert_eq!(
        estimate.axis(CostAxis::Compute),
        AxisValue::Distribution(
            Distribution::of(CostUnits::new(10), CostUnits::new(40), CostUnits::new(100))
                .expect("an ordered distribution")
        )
    );
}

#[test]
fn a_cost_model_declares_every_axis() {
    let short: Vec<(CostAxis, CostUnits)> = CostAxis::ALL
        .iter()
        .filter(|axis| **axis != CostAxis::Queue)
        .map(|axis| (*axis, CostUnits::new(1)))
        .collect();
    assert_eq!(
        CostModel::declared(CostModelSchema::new(1), &short),
        Err(SchedulerRefusal::CalibrationAxisAbsent {
            axis: CostAxis::Queue
        })
    );
}

// ---------------------------------------------------------------------------
// Cache locality
// ---------------------------------------------------------------------------

#[test]
fn cache_locality_is_counted_in_the_geometry_s_blocks() {
    let geometry = CacheGeometry::new(4_096, 32, 128, 16).expect("a geometry");
    assert_eq!(CacheLocality::of(geometry, 0), Ok(CacheLocality::NONE));
    assert_eq!(
        CacheLocality::of(geometry, 1).expect("a locality").blocks(),
        1,
        "a partial block is one block of reuse"
    );
    let full = CacheLocality::of(geometry, 512).expect("a locality");
    assert_eq!(full.positions(), 512);
    assert_eq!(full.blocks(), 32, "512 positions of 16 are 32 blocks");
    assert_eq!(full.merit(), CostUnits::new(32));

    // A prefix the cache cannot hold is the geometry's refusal, not a clamped number that would
    // score as the most local candidate there is.
    let refusal = CacheLocality::of(geometry, 4_097).expect_err("outside the cache");
    assert!(
        matches!(refusal, SchedulerRefusal::Capacity(_)),
        "{refusal} should be the capacity descriptor's own refusal"
    );
}

// ---------------------------------------------------------------------------
// The path from a work item to a grant
//
// Chapter 23 gives the online scheduler a `WorkItem` of nine fields. These tests exist because for
// one release of this crate none of them reached a decision: the only way to build a candidate was
// over a `WorkId`, so seven of the nine were carried by a type nothing read, and the linearity of
// the admission token was a true property of a struct no decision consulted. Each test below
// changes one field and shows the decision change with it.
// ---------------------------------------------------------------------------

/// The regions the published plan epoch covers. The default tick covers exactly the one the
/// admissible fixture names, so a test that moves the region is changing the only thing that could
/// have decided differently.
fn published_regions() -> BTreeSet<RegionId> {
    BTreeSet::from([region(1)])
}

fn event(raw: u64) -> EventId {
    EventId::new(raw).expect("an event")
}

/// Two instances, both admissible under `placement()`, both with room for `reservation(8)`.
fn offered_instances() -> Vec<DeviceInstance> {
    vec![
        DeviceInstance::with_free_memory(device(1), 1_024),
        DeviceInstance::with_free_memory(device(2), 1_024),
    ]
}

/// A work item that the default tick admits, at a priority halfway up the range so a test can move
/// it in either direction.
fn admissible_work(
    machine: &AuthorizationStateMachine,
    id: u64,
    attempt: u64,
    priority: Priority,
) -> WorkItem {
    WorkItem::admitted(
        WorkId::new(id).expect("a work identity"),
        admission(machine, CONTEXT_A, TENANT_A, attempt),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        None,
        priority,
        placement(),
        reservation(8),
    )
}

/// A scheduler over one tenant, weighting throughput and nothing else.
///
/// One tenant on purpose: these tests are about the work item, and a fairness deficit moving
/// between tenants would be a second thing deciding the outcome.
fn single_tenant_scheduler() -> OnlineScheduler {
    let policy = FairnessPolicy::declared(
        &[(tenant(TENANT_A), 1)],
        LoadShare::per_mille(0).expect("a floor"),
    )
    .expect("a fairness policy");
    OnlineScheduler::new(
        ObjectiveFunction::new(weights_with(&[(ObjectiveDimension::Throughput, 1)])),
        FairnessLedger::under(policy),
    )
}

fn throughput(units: u64) -> PartialMerits {
    PartialMerits::zeroed()
        .with(ObjectiveDimension::Throughput, CostUnits::new(units))
        .expect("a merit")
}

/// The path exists at all: a work item goes in and a decision comes out, and six of its nine fields
/// are readable off the decision.
///
/// Recorded mutation: replace `priority: item.priority()` in `SchedulingCandidate::for_work` with
/// `Priority::LOWEST`. This test fails with left `Priority(0)`, right `Priority(100)`, and
/// `one_field_of_the_work_item_decides_the_grant` and
/// `a_lower_priority_is_a_later_turn_and_not_a_refusal` fail with it.
#[test]
fn a_work_item_reaches_the_grant() {
    let machine = authority();
    let item = admissible_work(&machine, 1, 1, Priority::new(100));
    let regions = published_regions();
    let settled = BTreeSet::new();
    let instances = offered_instances();
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

    let candidate =
        SchedulingCandidate::for_work(&item, context, throughput(5)).expect("a candidate");
    assert!(
        candidate.violations().is_empty(),
        "the fixture is admissible, so nothing should have eliminated it: {:?}",
        candidate.violations()
    );

    let granted = single_tenant_scheduler()
        .grant(&[candidate])
        .expect("a grant");

    // Six of the nine fields are readable off the decision, and each came from the item rather than
    // from a caller standing beside it.
    assert_eq!(granted.work(), item.id());
    assert_eq!(granted.tenant(), item.tenant(), "the tenant is the token's");
    assert_eq!(
        granted.security_context(),
        item.security_context(),
        "the security context is the token's"
    );
    assert_eq!(granted.service_class(), item.latency_class());
    assert_eq!(granted.priority(), item.priority());
    assert_eq!(
        granted.device(),
        device(1),
        "the binding takes the first offered instance the placement admits"
    );
}

/// **The one-field proof.** Two work items differing in exactly one field — `priority` — and the
/// grant follows it, against a throughput merit a thousand times larger on the other side.
///
/// The merits are inverted on purpose. A test in which the higher priority also had the higher
/// merit would pass with the priority band deleted, and would prove that the objective works rather
/// than that the priority does.
///
/// Recorded mutation: delete the `band` filter in `OnlineScheduler::grant` — that is, evaluate
/// every candidate the objective sees, so `contenders` becomes `evaluated`. The grant then goes to
/// `WorkId(2)`, the item with priority 1 and throughput merit 1000, and both halves of this test
/// fail with `the grant followed the throughput merit, not the priority`.
#[test]
fn one_field_of_the_work_item_decides_the_grant() {
    for (high, low, winner) in [(1_u64, 2_u64, 1_u64), (2, 1, 2)] {
        let machine = authority();
        // Identical in eight fields — same tenant, same token shape, same region, no dependencies,
        // same class, no deadline, same placement, same reservation. Only the priority differs.
        let urgent = admissible_work(&machine, high, high, Priority::new(9));
        let ordinary = admissible_work(&machine, low, low, Priority::new(1));
        assert_eq!(
            urgent.region(),
            ordinary.region(),
            "the two items must differ in one field only"
        );
        assert_eq!(urgent.latency_class(), ordinary.latency_class());
        assert_eq!(urgent.tenant(), ordinary.tenant());
        assert_ne!(urgent.priority(), ordinary.priority());

        let regions = published_regions();
        let settled = BTreeSet::new();
        let instances = offered_instances();
        let context =
            SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

        // The lower priority carries the merit that would win on the objective alone.
        let candidates = vec![
            SchedulingCandidate::for_work(&urgent, context, throughput(1)).expect("a candidate"),
            SchedulingCandidate::for_work(&ordinary, context, throughput(1_000))
                .expect("a candidate"),
        ];

        let granted = single_tenant_scheduler()
            .grant(&candidates)
            .expect("a grant");
        assert_eq!(
            granted.work().get(),
            winner,
            "the grant followed the throughput merit, not the priority"
        );
        assert_eq!(granted.priority(), Priority::new(9));
    }
}

/// The band narrows, it does not eliminate: with the urgent item gone the ordinary one is granted,
/// so a low priority is a later turn rather than a refusal.
///
/// Recorded mutation: change the band comparison in `OnlineScheduler::grant` from
/// `candidate.priority() < band` to `<=`, so the band excludes its own top. Every grant then has
/// nothing left to select from and this test fails with `a grant: NoAdmissibleCandidate` — as do
/// nine others, including all four fairness runs, which is what a scheduler that grants nothing
/// looks like.
#[test]
fn a_lower_priority_is_a_later_turn_and_not_a_refusal() {
    let machine = authority();
    let ordinary = admissible_work(&machine, 2, 2, Priority::new(1));
    let regions = published_regions();
    let settled = BTreeSet::new();
    let instances = offered_instances();
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);
    let candidate =
        SchedulingCandidate::for_work(&ordinary, context, throughput(1)).expect("a candidate");
    let granted = single_tenant_scheduler()
        .grant(&[candidate])
        .expect("a grant");
    assert_eq!(granted.work(), ordinary.id());
    assert_eq!(granted.priority(), Priority::new(1));
}

/// The priority band runs *after* the fairness floor, so a priority cannot take a slot the floor
/// reserved. The tenant that is ahead offers the highest priority there is and still loses.
///
/// Recorded mutation: compute the band from `candidates` alone rather than from the candidates the
/// floor left standing — `candidates.iter().map(SchedulingCandidate::priority).max()`. The band is
/// then set by a candidate the floor has already eliminated, every candidate that survived the
/// floor is below it, and the tick grants nothing: this test fails with
/// `a grant: NoAdmissibleCandidate`. That is the same livelock class as this card's earlier
/// BLOCKER — a rule meant to protect a tenant refusing everybody instead — which is why the order
/// of the two steps is a test and not a comment.
#[test]
fn priority_cannot_outrank_the_fairness_floor() {
    let machine = authority();
    let policy = FairnessPolicy::declared(
        &[(tenant(TENANT_A), 1), (tenant(TENANT_B), 1)],
        LoadShare::per_mille(400).expect("a floor"),
    )
    .expect("a fairness policy");
    let mut scheduler = OnlineScheduler::new(
        ObjectiveFunction::new(weights_with(&[(ObjectiveDimension::Throughput, 1)])),
        FairnessLedger::under(policy),
    );

    let regions = published_regions();
    let settled = BTreeSet::new();
    let instances = offered_instances();
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

    // One grant to tenant A, which puts B at nought per mille and below the floor.
    let seed = admissible_work(&machine, 1, 1, Priority::HIGHEST);
    scheduler
        .grant(
            &[SchedulingCandidate::for_work(&seed, context, throughput(1)).expect("a candidate")],
        )
        .expect("a grant");
    assert_eq!(
        scheduler
            .fairness()
            .share_of(tenant(TENANT_B))
            .expect("a share")
            .get(),
        0
    );

    let ahead = admissible_work(&machine, 2, 2, Priority::HIGHEST);
    let starved = WorkItem::admitted(
        WorkId::new(3).expect("a work identity"),
        admission(&machine, CONTEXT_B, TENANT_B, 3),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::LOWEST,
        placement(),
        reservation(8),
    );
    let granted = scheduler
        .grant(&[
            SchedulingCandidate::for_work(&ahead, context, throughput(1_000)).expect("a candidate"),
            SchedulingCandidate::for_work(&starved, context, throughput(1)).expect("a candidate"),
        ])
        .expect("a grant");
    assert_eq!(
        granted.tenant(),
        tenant(TENANT_B),
        "a priority took a slot the fairness floor had reserved"
    );
    assert_eq!(granted.priority(), Priority::LOWEST);
}

/// Each of the four fields that can refuse, refusing on its own, with the field it names.
///
/// The fixture is admissible in every row but one, so the row's constraint is the only thing that
/// could have produced it.
///
/// Recorded mutation: delete the `published_regions.contains(..)` check in
/// `SchedulingCandidate::for_work`. The region row then produces no violation at all and this test
/// fails with `changing the region field should produce exactly ^region9 is not covered by the
/// published plan epoch`, left `[]`. The dependency, placement and reservation rows have their own
/// mutations recorded on the tests that own those decisions.
#[test]
fn each_work_item_field_refuses_on_its_own() {
    let machine = authority();
    let now = std::time::Instant::now();
    let regions = published_regions();
    let nothing_settled = BTreeSet::new();
    let one_settled = BTreeSet::from([event(1)]);
    let instances = offered_instances();
    let tiny = [DeviceInstance::with_free_memory(device(1), 4)];
    let elsewhere = [DeviceInstance::with_free_memory(device(7), 1_024)];

    // region: a region the published epoch does not cover.
    let wrong_region = WorkItem::admitted(
        WorkId::new(1).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 1),
        region(9),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::new(1),
        placement(),
        reservation(8),
    );
    // deadline: an instant already in the past.
    let expired = WorkItem::admitted(
        WorkId::new(2).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 2),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        Some(now - std::time::Duration::from_secs(1)),
        Priority::new(1),
        placement(),
        reservation(8),
    );
    // dependencies: an event nobody has signalled.
    let waiting = WorkItem::admitted(
        WorkId::new(3).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 3),
        region(1),
        vec![event(1), event(2)],
        LatencyClass::Batch,
        None,
        Priority::new(1),
        placement(),
        reservation(8),
    );
    // placement and reservation: the same item against two different tick pictures.
    let ordinary = admissible_work(&machine, 4, 4, Priority::new(1));

    /// One row: the field being moved, the item that moves it, the tick's settled events and
    /// offered instances, and the one constraint the derivation must produce.
    type RefusalCase<'a> = (
        &'a str,
        &'a WorkItem,
        &'a BTreeSet<EventId>,
        &'a [DeviceInstance],
        HardConstraint,
    );

    let cases: [RefusalCase<'_>; 5] = [
        (
            "region",
            &wrong_region,
            &nothing_settled,
            &instances,
            HardConstraint::RegionOutsidePublishedPlan { region: region(9) },
        ),
        (
            "deadline",
            &expired,
            &nothing_settled,
            &instances,
            HardConstraint::DeadlineAlreadyMissed,
        ),
        (
            "dependencies",
            &waiting,
            &one_settled,
            &instances,
            // Event 1 is settled and event 2 is not, so the refusal names the second — the first
            // unsettled dependency, not the first dependency.
            HardConstraint::DependencyNotSettled { event: event(2) },
        ),
        (
            "placement",
            &ordinary,
            &nothing_settled,
            &elsewhere,
            HardConstraint::NoAdmissibleDevice,
        ),
        (
            "reservation",
            &ordinary,
            &nothing_settled,
            &tiny,
            HardConstraint::MemoryBudgetExceeded {
                requested: 8,
                available: 4,
            },
        ),
    ];

    for (field, item, settled, offered, expected) in cases {
        let context = SchedulingContext::at(now, &regions, settled, offered);
        let candidate =
            SchedulingCandidate::for_work(item, context, throughput(1)).expect("a candidate");
        assert_eq!(
            candidate.violations(),
            std::slice::from_ref(&expected),
            "changing the {field} field should produce exactly {expected}"
        );

        // And the refusal is the decision: the objective never sees it.
        assert_eq!(
            single_tenant_scheduler().grant(&[candidate]),
            Err(SchedulerRefusal::NoAdmissibleCandidate),
            "the {field} refusal must eliminate rather than lower a score"
        );
    }

    // The same item under a tick that admits it is granted, so it is the tick's fact and the
    // field's value together that decided, not the fixture being unrunnable.
    let context = SchedulingContext::at(now, &regions, &nothing_settled, &instances);
    let candidate =
        SchedulingCandidate::for_work(&ordinary, context, throughput(1)).expect("a candidate");
    assert!(candidate.violations().is_empty());
    assert_eq!(
        single_tenant_scheduler()
            .grant(&[candidate])
            .expect("a grant")
            .work(),
        ordinary.id()
    );
}

/// The placement chooses the instance, and a pin is honoured over the offer order.
///
/// Recorded mutation: drop the `placement.admits(..)` guard in `SchedulingContext::bind`, so the
/// binding takes the first instance with room. The grant then names `device:1`, which the pinned
/// work item never admitted, and this test fails with `the binding ignored the placement`.
#[test]
fn the_binding_reads_the_placement_of_the_work_item() {
    let machine = authority();
    let regions = published_regions();
    let settled = BTreeSet::new();
    let instances = offered_instances();
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

    let pinned = WorkItem::admitted(
        WorkId::new(1).expect("a work identity"),
        admission(&machine, CONTEXT_A, TENANT_A, 1),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::new(1),
        placement().pinned_to(device(2)).expect("a pin"),
        reservation(8),
    );
    let candidate =
        SchedulingCandidate::for_work(&pinned, context, throughput(1)).expect("a candidate");
    assert_eq!(candidate.device(), Some(device(2)));
    assert_eq!(
        single_tenant_scheduler()
            .grant(&[candidate])
            .expect("a grant")
            .device(),
        device(2),
        "the binding ignored the placement"
    );

    // The unpinned item, offered the same two instances in the same order, takes the first.
    let free = admissible_work(&machine, 2, 2, Priority::new(1));
    assert_eq!(
        SchedulingCandidate::for_work(&free, context, throughput(1))
            .expect("a candidate")
            .device(),
        Some(device(1)),
        "the two items differ only in the pin, so only the pin can have moved the binding"
    );
}

/// The reservation decides which instance can take the work, not just whether any can.
///
/// Recorded mutation: change the `instance.free_memory() >= memory_needed` comparison in
/// `SchedulingContext::bind` to an unconditional `true`. The binding then names `device:1`, which
/// has four bytes free against a reservation of eight, and this test fails with `the binding
/// ignored the reservation`.
#[test]
fn the_binding_reads_the_reservation_of_the_work_item() {
    let machine = authority();
    let regions = published_regions();
    let settled = BTreeSet::new();
    // Device 1 comes first and cannot hold the reservation; device 2 can.
    let instances = [
        DeviceInstance::with_free_memory(device(1), 4),
        DeviceInstance::with_free_memory(device(2), 1_024),
    ];
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

    let item = admissible_work(&machine, 1, 1, Priority::new(1));
    let candidate =
        SchedulingCandidate::for_work(&item, context, throughput(1)).expect("a candidate");
    assert_eq!(
        candidate.device(),
        Some(device(2)),
        "the binding ignored the reservation"
    );
    assert!(candidate.violations().is_empty());
}

/// The tenant and the security context are the token's, and there is no way to say otherwise.
///
/// `SchedulingCandidate::for_work` takes three arguments and none of them is a tenant, so a request
/// cannot be accounted to a tenant its authorisation was not issued for.
///
/// Recorded mutation: replace `tenant: item.tenant()` in `SchedulingCandidate::for_work` with a
/// literal `TenantId::new(3)`. The second row then reports tenant 3 for a token issued to tenant 4
/// and this test fails with left `TenantId(3)`, right `TenantId(4)`.
#[test]
fn the_tenant_of_a_candidate_is_the_admission_tokens() {
    let machine = authority();
    let regions = published_regions();
    let settled = BTreeSet::new();
    let instances = offered_instances();
    let context = SchedulingContext::at(std::time::Instant::now(), &regions, &settled, &instances);

    let a = admissible_work(&machine, 1, 1, Priority::new(1));
    let b = WorkItem::admitted(
        WorkId::new(2).expect("a work identity"),
        admission(&machine, CONTEXT_B, TENANT_B, 2),
        region(1),
        Vec::new(),
        LatencyClass::Batch,
        None,
        Priority::new(1),
        placement(),
        reservation(8),
    );

    for (item, owner, ctx) in [(&a, TENANT_A, CONTEXT_A), (&b, TENANT_B, CONTEXT_B)] {
        let candidate =
            SchedulingCandidate::for_work(item, context, throughput(1)).expect("a candidate");
        assert_eq!(candidate.tenant(), tenant(owner));
        assert_eq!(candidate.security_context(), context_id(ctx));
    }
}

/// The first constraint the candidate derivation attached to one work item, for the coverage test
/// that insists every hard constraint is obtainable from the API that refuses.
fn first_violation_of(
    item: &WorkItem,
    regions: &BTreeSet<RegionId>,
    instances: &[DeviceInstance],
) -> Option<HardConstraint> {
    let settled = BTreeSet::new();
    let context = SchedulingContext::at(std::time::Instant::now(), regions, &settled, instances);
    SchedulingCandidate::for_work(item, context, throughput(1))
        .expect("a candidate")
        .violations()
        .first()
        .cloned()
}
