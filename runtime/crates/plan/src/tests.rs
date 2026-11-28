// =============================================================================
// File: tests.rs
// Description: One test per rule of the card, each written to fail when the rule is broken.
// Example: cargo test -p tenta-plan
// =============================================================================

use super::*;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use tenta_core_types::{
    BindingGeneration, ContentHash, DeviceId, MemorySpaceId, PlanEpoch, SchemaId, StateVersion,
};
use tenta_device::state::{
    AlignmentRequirement, StateAccessOperation, StateEncodingPhase, StateEncodingProfilePattern,
    StateKernelAccessProfile, StateLayoutClass, StateTierKind,
};
use tenta_ir::{
    AttentionMemorySpec, AttentionWindow, DenseKvSpec, ErrorContractRef, ExpertCapacityPolicy,
    ExpertOverflowPolicy, ExpertSelectionSpec, FusionBoundary, LayerAssignment,
    LayeredPositionEncoding, Materialization, MoERoutingSpec, ModalityInputContract,
    ModelOutputTransformPipeline, MultimodalSequenceAssemblySpec, NumericalLineageRoot, OpId,
    OutputTransformOrderingVersion, OutputTransformStage, OutputTransformStageKind,
    PatchLayoutSpec, PlaceholderContract, PositionAxisMapping, PositionEncodingSpec,
    PositionScaling, RegionId, RotaryInterleave, RotaryPositionSpec, RouterNormalization,
    RouterScoreFunction, ShardingSpec, SpatialMergeSpec, StateKind, StateSlot, TargetDialect,
};
use tenta_memory::{PhysicalLayout, ReplicaSetGeneration, RepresentationGeneration};
use tenta_quant::{
    ElementType, ErrorTolerance, ExecutionMode, FloatType, IntegerType, RegisteredSemanticId,
    SemanticName, SemanticNamespace, SemanticVersion, ShapeClassId,
};
use tenta_tensor::shape_class::DimClass;
use tenta_tensor::{
    AccessMode, AxisName, PaddingPolicy, Shape, ShapeClass, ShapeClassCacheKey,
    ShapeClassSpecVersion,
};

// ---- fixture ------------------------------------------------------------------------------------

fn hash(tag: &str) -> ContentHash {
    let domain = SchemaId::new("tf-p02-008-fixture", 1).expect("canonical schema name");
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

fn rotary(base: f64) -> RotaryPositionSpec {
    RotaryPositionSpec::new(
        128,
        base,
        RotaryInterleave::Halved,
        4_096,
        PositionScaling::None,
    )
    .expect("a well-formed rotary")
}

fn position_specs(base: f64) -> Vec<LayeredPositionEncoding> {
    vec![LayeredPositionEncoding {
        encoding: PositionEncodingSpec::Rotary(rotary(base)),
        layers: LayerAssignment::AllLayers,
    }]
}

fn attention_specs(kv_heads: u32) -> Vec<AttentionMemorySpec> {
    vec![AttentionMemorySpec::DenseKv(DenseKvSpec {
        query_heads: 32,
        kv_heads,
        head_dim: 128,
        window: AttentionWindow::Full,
    })]
}

fn routing_spec(top_k: u32) -> Option<MoERoutingSpec> {
    Some(MoERoutingSpec {
        score: RouterScoreFunction {
            score: semantic("router-score"),
        },
        selection: ExpertSelectionSpec::new(top_k, None).expect("a well-formed selection"),
        normalization: RouterNormalization {
            normalization: semantic("router-normalization"),
        },
        shared_experts: BTreeSet::new(),
        capacity: ExpertCapacityPolicy::Unbounded,
        overflow: Some(ExpertOverflowPolicy::Fail),
        tie_break: Some(tenta_ir::DeterministicTieBreak::LowestIndex),
    })
}

fn sequence_spec(merge: u32) -> Option<MultimodalSequenceAssemblySpec> {
    Some(MultimodalSequenceAssemblySpec {
        modalities: vec![ModalityInputContract {
            modality: SemanticName::new("vision").expect("canonical name"),
            encoder: semantic("image-encoder"),
        }],
        placeholders: vec![PlaceholderContract {
            modality: SemanticName::new("vision").expect("canonical name"),
            token: 151_655,
        }],
        patch_layout: PatchLayoutSpec::new(vec![14, 14]).expect("a well-formed patch layout"),
        spatial_merge: Some(SpatialMergeSpec { factor: merge }),
        temporal_mapping: None,
        position_mapping: PositionAxisMapping::new(BTreeMap::from([(
            AxisName::new("time").expect("canonical axis"),
            SemanticName::new("t").expect("canonical name"),
        )]))
        .expect("a non-empty mapping"),
    })
}

fn output_spec(version: u32) -> ModelOutputTransformPipeline {
    ModelOutputTransformPipeline {
        stages: vec![OutputTransformStage {
            kind: OutputTransformStageKind::LogitScale,
            transform: semantic("logit-scale"),
        }],
        ordering_version: Some(OutputTransformOrderingVersion::new(version)),
    }
}

fn lineage() -> NumericalLineage {
    NumericalLineage::exact(
        NumericalLineageRoot::new(hash("lineage-root")),
        ErrorContractRef::new(hash("error-contract")),
    )
}

fn fingerprint_draft() -> StatefulVariantFingerprintDraft {
    StatefulVariantFingerprintDraft {
        model_bundle_id: ModelBundleId::new("bielik-11b").expect("canonical bundle id"),
        model_bundle_version: 3,
        model_bundle_hash: hash("bundle"),
        state_schema: hash("state-schema"),
        encoding_policy: hash("encoding-policy"),
        encoding_profile_refs: BTreeSet::from([profile_ref("kv-at-rest")]),
        resolved_encoding_map_root: hash("encoding-map-root"),
        numerical_lineage_root: OwnedByLineage,
        error_contract: OwnedByLineage,
        state_transcode_graph_version: StateTranscodeGraphVersion::new(7),
        kernel_access_profiles: vec![access_profile()],
        position_spec: position_specs(10_000.0),
        attention_spec: attention_specs(8),
        routing_spec: routing_spec(2),
        sequence_spec: sequence_spec(2),
        output_spec: output_spec(1),
    }
}

fn fingerprint() -> StatefulVariantFingerprint {
    StatefulVariantFingerprint::new(fingerprint_draft(), &lineage())
}

fn decode_class() -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new("decode").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![
            DimClass::Exact(1),
            DimClass::Bucketed {
                boundaries: vec![512, 4_096, 16_384],
            },
        ],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn prefill_class() -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new("prefill").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![
            DimClass::Exact(1),
            DimClass::Bucketed {
                boundaries: vec![1_024, 8_192],
            },
        ],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn specialization(class: &ShapeClass, sequence: u64) -> ShapeClassSpecialization {
    ShapeClassSpecialization::new(class, &Shape::new(vec![1, sequence])).expect("within the class")
}

fn class_key(class: &ShapeClass, sequence: u64) -> ShapeClassCacheKey {
    specialization(class, sequence).cache_key()
}

fn batch_shape_class() -> ShapeClass {
    ShapeClass::new(
        ShapeClassId::new("batch").expect("canonical id"),
        ShapeClassSpecVersion::new(1),
        vec![DimClass::Bucketed {
            boundaries: vec![1, 8, 64],
        }],
        PaddingPolicy::PadToBucketBoundary,
    )
    .expect("a well-formed class")
}

fn batch_class(cardinality: u64) -> ShapeClassSpecialization {
    ShapeClassSpecialization::new(&batch_shape_class(), &Shape::new(vec![cardinality]))
        .expect("within the class")
}

fn slot() -> StateSlot {
    StateSlot::new(1)
}

fn constraint() -> StateRepresentationConstraint {
    StateRepresentationConstraint::new(
        slot(),
        StateKind::KvCache,
        AccessMode::ReadWrite,
        BTreeSet::from([profile_ref("kv-at-rest"), profile_ref("kv-in-use")]),
        BTreeSet::from([StateLayoutClass::Paged, StateLayoutClass::Blocked]),
        BTreeSet::from([StateEncodingPhase::AtRest, StateEncodingPhase::InUse]),
        ErrorTolerance::Exact,
    )
    .expect("a well-formed constraint")
}

#[test]
fn constraint_identity_commits_every_constraint_field() {
    let baseline = constraint();
    let identity = baseline.canonical_identity().expect("constraint identity");
    assert_eq!(
        identity.to_string(),
        "plan-state-representation-constraint/v1:7c86ce6617f5975c15f0a89a84bf0f7bf928147fca5234667d8045c505b3dd8f"
    );
    let variants = [
        StateRepresentationConstraint::new(
            StateSlot::new(2),
            baseline.state_kind(),
            baseline.access(),
            baseline.allowed_profiles().clone(),
            baseline.allowed_layouts().clone(),
            baseline.allowed_phases().clone(),
            *baseline.maximum_error(),
        )
        .expect("slot variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            StateKind::Convolution,
            baseline.access(),
            baseline.allowed_profiles().clone(),
            baseline.allowed_layouts().clone(),
            baseline.allowed_phases().clone(),
            *baseline.maximum_error(),
        )
        .expect("kind variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            baseline.state_kind(),
            AccessMode::ReadOnly,
            baseline.allowed_profiles().clone(),
            baseline.allowed_layouts().clone(),
            baseline.allowed_phases().clone(),
            *baseline.maximum_error(),
        )
        .expect("access variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            baseline.state_kind(),
            baseline.access(),
            BTreeSet::from([profile_ref("kv-at-rest"), profile_ref("profile-mutated")]),
            baseline.allowed_layouts().clone(),
            baseline.allowed_phases().clone(),
            *baseline.maximum_error(),
        )
        .expect("profile variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            baseline.state_kind(),
            baseline.access(),
            baseline.allowed_profiles().clone(),
            BTreeSet::from([StateLayoutClass::Paged, StateLayoutClass::Contiguous]),
            baseline.allowed_phases().clone(),
            *baseline.maximum_error(),
        )
        .expect("layout variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            baseline.state_kind(),
            baseline.access(),
            baseline.allowed_profiles().clone(),
            baseline.allowed_layouts().clone(),
            BTreeSet::from([StateEncodingPhase::AtRest]),
            *baseline.maximum_error(),
        )
        .expect("phase variant"),
        StateRepresentationConstraint::new(
            baseline.slot(),
            baseline.state_kind(),
            baseline.access(),
            baseline.allowed_profiles().clone(),
            baseline.allowed_layouts().clone(),
            baseline.allowed_phases().clone(),
            ErrorTolerance::Bounded {
                absolute: Some(1.0),
                relative: None,
                ulp: None,
            },
        )
        .expect("error variant"),
    ];
    for variant in variants {
        assert_ne!(
            identity,
            variant.canonical_identity().expect("variant identity")
        );
    }
}

fn layout(class: StateLayoutClass, byte_length: u64) -> PhysicalLayout {
    PhysicalLayout {
        class,
        alignment: AlignmentRequirement(256),
        byte_length,
    }
}

fn residency() -> StateResidency {
    StateResidency::new(
        slot(),
        MemorySpaceId::new(1).expect("nonzero space"),
        StateTierKind::DeviceLocal,
        DeviceAddress::new(0x1000),
        layout(StateLayoutClass::Paged, 4_096),
        StateEncodingPhase::InUse,
        profile_ref("kv-in-use"),
        RepresentationGeneration::initial(),
        BTreeMap::from([(
            tenta_memory::LogicalStateBlockId::new(1).expect("nonzero block"),
            ReplicaSetGeneration::initial(),
        )]),
    )
}

fn requirement() -> ExactStateRequirement {
    ExactStateRequirement::new(
        slot(),
        StateVersion::initial(),
        hash("numerical-fingerprint"),
        NumericalLineageRoot::new(hash("lineage-root")),
        ErrorContractRef::new(hash("error-contract")),
        hash("encoding-map-root"),
        RepresentationGeneration::initial(),
        hash("replica-set-root"),
    )
}

fn snapshot() -> ExecutionSnapshot {
    ExecutionSnapshot::new(
        BTreeMap::from([(slot(), residency())]),
        BTreeMap::from([(slot(), requirement())]),
    )
}

fn regions() -> Vec<PlanRegion> {
    vec![
        PlanRegion::new(
            RegionId::new(0),
            BTreeSet::from([OpId::new(0), OpId::new(1)]),
            FusionBoundary::Fusable,
            Materialization::Cache,
        )
        .expect("a well-formed region"),
        PlanRegion::new(
            RegionId::new(1),
            BTreeSet::from([OpId::new(2)]),
            FusionBoundary::Barrier,
            Materialization::Recompute,
        )
        .expect("a well-formed region"),
    ]
}

fn placement(device: u64) -> PlacementPlan {
    PlacementPlan::new(BTreeMap::from([
        (
            RegionId::new(0),
            DeviceId::new(device).expect("nonzero device"),
        ),
        (
            RegionId::new(1),
            DeviceId::new(device).expect("nonzero device"),
        ),
    ]))
    .expect("a well-formed placement")
}

fn kernel(name: &str) -> RegisteredSemanticId {
    semantic(name)
}

fn selected_kernels() -> BTreeMap<RegionId, RegisteredSemanticId> {
    BTreeMap::from([
        (RegionId::new(0), kernel("kernel-a")),
        (RegionId::new(1), kernel("kernel-b")),
    ])
}

fn base_draft() -> PlanVariantDraft {
    PlanVariantDraft {
        fingerprint: fingerprint(),
        source_graph_hash: hash("graph"),
        lowered_graph_hash: hash("lowered"),
        target: TargetDialect::CpuVector,
        execution_mode: ExecutionMode::Deterministic,
        element_type: ElementType::Float(FloatType::new(semantic("fp32"))),
        shape_class: specialization(&decode_class(), 100),
        batch_class: batch_class(1),
        regions: regions(),
        region_costs: vec![
            RegionCost::of_compute(CostUnits::new(100)),
            RegionCost::of_compute(CostUnits::new(50)),
        ],
        selected_kernels: selected_kernels(),
        placement: placement(1),
        partitioning: PartitioningPlan::unsharded(),
        transfers: TransferTopology::none(),
    }
}

/// A draft whose fingerprint is built from the given lineage, so the two agree by construction.
fn base_draft_for(lineage: &NumericalLineage) -> PlanVariantDraft {
    PlanVariantDraft {
        fingerprint: StatefulVariantFingerprint::new(fingerprint_draft(), lineage),
        ..base_draft()
    }
}

fn build(draft: PlanVariantDraft) -> PlanVariant {
    build_with(draft, &lineage())
}

fn build_with(draft: PlanVariantDraft, lineage: &NumericalLineage) -> PlanVariant {
    PlanBuilder::new()
        .with_state_constraint(constraint())
        .expect("one constraint per slot")
        .build(draft, lineage)
        .expect("a well-formed variant")
}

fn variant() -> PlanVariant {
    build(base_draft())
}

fn model_plan() -> ExecutionPlan {
    ExecutionPlan::model_scoped(variant(), PlanEpoch::INITIAL)
}

// ---- the epoch ----------------------------------------------------------------------------------

#[test]
fn plan_requires_published_epoch() {
    // Half of this criterion is a compilation that must fail; see the `compile_fail` doctests on
    // `crate::an_execution_plan_cannot_exist_without_an_epoch`. The half a test can carry is the
    // comparison: the only accessor for the variant takes the published epoch.
    let published = PlanEpoch::from_raw(4);
    let plan = ExecutionPlan::model_scoped(variant(), published);
    assert!(plan.executable(published).is_ok());

    let stale = PlanEpoch::from_raw(3);
    assert_eq!(
        plan.executable(stale),
        Err(PlanRefusal::PlanEpochNotPublished {
            published: 3,
            plan: 4,
        })
    );
    // And a plan from the future does not run either: the rule is equality with what is published,
    // not "at least as new as".
    assert!(matches!(
        plan.executable(PlanEpoch::from_raw(5)),
        Err(PlanRefusal::PlanEpochNotPublished { .. })
    ));
}

#[test]
fn a_stale_observation_cannot_advance_the_counters() {
    let mut ledger = PlanCounterLedger::initial();
    let observed = ledger.observe();

    // One writer advances.
    let first = ledger
        .advance(observed, &change_of_kind(PlanChangeKind::Placement))
        .expect("the observation was current");
    assert_eq!(first.epoch(), PlanEpoch::from_raw(1));

    // A second writer holding the observation from before that advance is refused, rather than
    // publishing an epoch behind the one that replaced it.
    assert_eq!(
        ledger.advance(observed, &change_of_kind(PlanChangeKind::Placement)),
        Err(PlanRefusal::StaleObservation {
            subject: CounterSubject::PlanEpoch,
            observed: 0,
            current: 1,
        })
    );
    assert_eq!(ledger.observe(), first);

    // The same holds for the binding generation on its own.
    let mut ledger = PlanCounterLedger::new(PlanCounters::new(
        PlanEpoch::INITIAL,
        BindingGeneration::from_raw(2),
    ));
    assert_eq!(
        ledger.advance(
            PlanCounters::new(PlanEpoch::INITIAL, BindingGeneration::from_raw(1)),
            &change_of_kind(PlanChangeKind::BatchComposition)
        ),
        Err(PlanRefusal::StaleObservation {
            subject: CounterSubject::BindingGeneration,
            observed: 1,
            current: 2,
        })
    );
}

// ---- classification ------------------------------------------------------------------------------

/// One representative change of each kind, so the totality test can walk the kinds.
fn change_of_kind(kind: PlanChangeKind) -> PlanChange {
    match kind {
        PlanChangeKind::ShapeClass => PlanChange::shape_class(
            class_key(&decode_class(), 100),
            class_key(&prefill_class(), 100),
        )
        .expect("two different classes"),
        PlanChangeKind::Variant => {
            PlanChange::variant(hash("variant-a"), hash("variant-b")).expect("two identities")
        }
        PlanChangeKind::Placement => {
            PlanChange::placement(placement(1), placement(2)).expect("two placements")
        }
        PlanChangeKind::Partitioning => PlanChange::partitioning(
            PartitioningPlan::unsharded(),
            PartitioningPlan::new(BTreeMap::from([(
                RegionId::new(0),
                ShardingSpec::new(0, 2).expect("a well-formed sharding"),
            )])),
        )
        .expect("two partitionings"),
        PlanChangeKind::TransferTopology => PlanChange::transfer_topology(
            TransferTopology::none(),
            TransferTopology::new(BTreeSet::from([TransferEdge {
                region: RegionId::new(0),
                from: DeviceId::new(1).expect("nonzero device"),
                to: DeviceId::new(2).expect("nonzero device"),
            }]))
            .expect("a well-formed topology"),
        )
        .expect("two topologies"),
        PlanChangeKind::BatchComposition => PlanChange::batch_composition(
            BatchComposition::new(8, BTreeSet::from([0, 1])).expect("within the batch"),
            BatchComposition::new(8, BTreeSet::from([0, 1, 2])).expect("within the batch"),
        )
        .expect("two compositions"),
        PlanChangeKind::ExactStateRelocation => PlanChange::exact_state_relocation(
            ExactStateRelocation::new(
                &model_plan(),
                PlanEpoch::INITIAL,
                residency(),
                residency().relocated_to_tier(StateTierKind::HostPinned),
            )
            .expect("inside the constraint and exact"),
        ),
    }
}

#[test]
fn plan_change_classification_is_total() {
    // Every kind has exactly one consequence, and the walk is over `ALL` rather than over a list
    // written here — so a kind added without a case in `change_of_kind` panics rather than being
    // skipped.
    let mut seen = BTreeMap::new();
    for kind in PlanChangeKind::ALL {
        let change = change_of_kind(*kind);
        assert_eq!(change.kind(), *kind, "the constructor built another kind");
        let consequence = classify(&change);
        assert!(
            seen.insert(*kind, consequence).is_none(),
            "{kind} was classified twice"
        );
    }
    assert_eq!(seen.len(), PlanChangeKind::ALL.len());

    // The variants of `PlanChange` and the members of `PlanChangeKind::ALL` are the same list.
    // Adding a variant without a kind fails here; adding a kind without a variant fails at
    // `change_of_kind`, which does not compile with a missing arm.
    let source = include_str!("change.rs");
    let variants = enum_variants(source, "pub enum PlanChange {");
    let kinds: Vec<String> = PlanChangeKind::ALL
        .iter()
        .map(|kind| format!("{kind:?}"))
        .collect();
    assert_eq!(
        variants, kinds,
        "the change variants and the change kinds are not the same list"
    );

    // And `classify` has no wildcard arm: a new variant must be classified explicitly.
    let classify_body = source
        .split_once("pub const fn classify(")
        .map(|(_, rest)| rest)
        .expect("classify is in this file");
    let classify_body = classify_body
        .split_once("\n}\n")
        .map(|(body, _)| body)
        .expect("classify has a body");
    assert!(
        !classify_body.contains("_ =>"),
        "classify has a wildcard arm, so a new change would default to somebody's `_` branch"
    );
}

/// The identifiers of an enum's variants, read out of the source.
fn enum_variants(source: &str, header: &str) -> Vec<String> {
    let body = source
        .split_once(header)
        .map(|(_, rest)| rest)
        .unwrap_or_default();
    let body = body.split_once("\n}\n").map(|(body, _)| body).unwrap_or("");
    let mut variants = Vec::new();
    let mut depth = 0_i32;
    for line in body.lines() {
        let trimmed = line.trim();
        if depth == 0
            && !trimmed.is_empty()
            && !trimmed.starts_with("//")
            && !trimmed.starts_with('#')
        {
            let name: String = trimmed
                .chars()
                .take_while(|character| character.is_alphanumeric() || *character == '_')
                .collect();
            if !name.is_empty() && name.starts_with(char::is_uppercase) {
                variants.push(name);
            }
        }
        depth += i32::try_from(trimmed.matches('{').count()).unwrap_or(0);
        depth -= i32::try_from(trimmed.matches('}').count()).unwrap_or(0);
    }
    variants
}

fn assert_publishes_epoch(kind: PlanChangeKind) {
    let change = change_of_kind(kind);
    assert_eq!(
        classify(&change),
        PlanChangeConsequence::PublishNewPlanEpoch
    );
    let mut ledger = PlanCounterLedger::new(PlanCounters::new(
        PlanEpoch::from_raw(4),
        BindingGeneration::from_raw(9),
    ));
    let before = ledger.observe();
    let after = ledger
        .advance(before, &change)
        .expect("current observation");
    assert_eq!(after.epoch(), PlanEpoch::from_raw(5));
    // Chapter 22: a new epoch implies a full rebind with a *new initial* binding generation.
    assert_eq!(after.generation(), BindingGeneration::INITIAL);
}

#[test]
fn shape_class_change_publishes_new_epoch() {
    assert_publishes_epoch(PlanChangeKind::ShapeClass);
}

#[test]
fn variant_change_publishes_new_epoch() {
    assert_publishes_epoch(PlanChangeKind::Variant);
}

#[test]
fn placement_change_publishes_new_epoch() {
    assert_publishes_epoch(PlanChangeKind::Placement);
}

#[test]
fn partitioning_change_publishes_new_epoch() {
    assert_publishes_epoch(PlanChangeKind::Partitioning);
}

#[test]
fn transfer_topology_change_publishes_new_epoch() {
    assert_publishes_epoch(PlanChangeKind::TransferTopology);
}

#[test]
fn batch_composition_change_bumps_binding_generation_only() {
    let change = change_of_kind(PlanChangeKind::BatchComposition);
    assert_eq!(
        classify(&change),
        PlanChangeConsequence::AdvanceBindingGenerationOnly
    );
    let mut ledger = PlanCounterLedger::new(PlanCounters::new(
        PlanEpoch::from_raw(4),
        BindingGeneration::from_raw(9),
    ));
    let before = ledger.observe();
    let after = ledger
        .advance(before, &change)
        .expect("current observation");
    assert_eq!(after.epoch(), PlanEpoch::from_raw(4), "the epoch moved");
    assert_eq!(after.generation(), BindingGeneration::from_raw(10));
}

#[test]
fn exact_relocation_advances_neither_counter() {
    // Chapter 22 and invariant 77: an exact relocation inside an unchanged constraint is resolved
    // per submit and is not a change of the plan or of the binding. Classifying it as a binding
    // change would force a rebind on every writeback.
    let change = change_of_kind(PlanChangeKind::ExactStateRelocation);
    assert_eq!(
        classify(&change),
        PlanChangeConsequence::AdvanceNeitherCounter
    );
    let mut ledger = PlanCounterLedger::new(PlanCounters::new(
        PlanEpoch::from_raw(4),
        BindingGeneration::from_raw(9),
    ));
    let before = ledger.observe();
    assert_eq!(
        ledger
            .advance(before, &change)
            .expect("current observation"),
        before
    );

    // A relocation that leaves the constraint is not one of these at all.
    let outside = residency().relaid_out(layout(StateLayoutClass::Contiguous, 4_096));
    assert_eq!(
        ExactStateRelocation::new(&model_plan(), PlanEpoch::INITIAL, residency(), outside),
        Err(PlanRefusal::ConstraintViolated {
            slot: slot(),
            defect: ConstraintDefect::LayoutNotAdmitted,
        })
    );
}

#[test]
fn a_relocation_that_is_not_exact_is_not_a_relocation() {
    // The reviewer's finding, as a test. The plan's constraint admits both `kv-at-rest` and
    // `kv-in-use`, both `Paged` and `Blocked`, and both `AtRest` and `InUse` — so a move that
    // changed the encoding profile, the phase and the layout class all at once passed three set
    // memberships and was classified as touching no counter. That is a transcode with nothing
    // counted, no maintenance commit and no fingerprint change: chapter 42's forbidden pattern and
    // invariant 69's.
    let plan = model_plan();
    let base = residency();

    let transcoded = StateResidency::new(
        slot(),
        MemorySpaceId::new(1).expect("nonzero space"),
        StateTierKind::DeviceLocal,
        DeviceAddress::new(0x1000),
        layout(StateLayoutClass::Paged, 4_096),
        StateEncodingPhase::InUse,
        // Admitted by the constraint, and not the profile the state is in.
        profile_ref("kv-at-rest"),
        RepresentationGeneration::initial(),
        BTreeMap::from([(
            tenta_memory::LogicalStateBlockId::new(1).expect("nonzero block"),
            ReplicaSetGeneration::initial(),
        )]),
    );
    assert_eq!(
        ExactStateRelocation::new(&plan, PlanEpoch::INITIAL, base.clone(), transcoded),
        Err(PlanRefusal::ConstraintViolated {
            slot: slot(),
            defect: ConstraintDefect::EncodingProfileChanged,
        })
    );

    // Same for the phase and the layout class, each admitted by the constraint and each a change of
    // what the bytes mean rather than of where they are.
    let rephased = StateResidency::new(
        slot(),
        MemorySpaceId::new(1).expect("nonzero space"),
        StateTierKind::DeviceLocal,
        DeviceAddress::new(0x1000),
        layout(StateLayoutClass::Paged, 4_096),
        StateEncodingPhase::AtRest,
        profile_ref("kv-in-use"),
        RepresentationGeneration::initial(),
        BTreeMap::new(),
    );
    assert_eq!(
        ExactStateRelocation::new(&plan, PlanEpoch::INITIAL, base.clone(), rephased),
        Err(PlanRefusal::ConstraintViolated {
            slot: slot(),
            defect: ConstraintDefect::PhaseChanged,
        })
    );
    let relaid = base.relaid_out(layout(StateLayoutClass::Blocked, 4_096));
    assert_eq!(
        ExactStateRelocation::new(&plan, PlanEpoch::INITIAL, base.clone(), relaid),
        Err(PlanRefusal::ConstraintViolated {
            slot: slot(),
            defect: ConstraintDefect::LayoutClassChanged,
        })
    );

    // And the constraint is no longer an argument. It comes from the plan the relocation is a
    // relocation *of*, so an invented permissive constraint has nowhere to be passed: the four
    // parameters are the plan, the published epoch and the two residencies.
    let unrelated = ExecutionPlan::model_scoped(
        build(PlanVariantDraft {
            source_graph_hash: hash("other-graph"),
            ..base_draft()
        }),
        PlanEpoch::from_raw(7),
    );
    assert!(matches!(
        ExactStateRelocation::new(
            &unrelated,
            PlanEpoch::INITIAL,
            base.clone(),
            base.relocated_to_tier(StateTierKind::HostPinned)
        ),
        Err(PlanRefusal::PlanEpochNotPublished { .. })
    ));
}

#[test]
fn a_change_that_changes_nothing_is_refused() {
    assert_eq!(
        PlanChange::placement(placement(1), placement(1)),
        Err(PlanRefusal::ChangeIsNotAChange {
            kind: PlanChangeKind::Placement
        })
    );
    assert_eq!(
        PlanChange::variant(hash("same"), hash("same")),
        Err(PlanRefusal::ChangeIsNotAChange {
            kind: PlanChangeKind::Variant
        })
    );
    // Two identities from different hash domains are a defect in the comparison, not "different".
    let other_domain = ContentHash::new(
        SchemaId::new("other-domain", 1).expect("canonical schema name"),
        [7_u8; 32],
    );
    assert!(matches!(
        PlanChange::variant(hash("same"), other_domain),
        Err(PlanRefusal::Core(
            tenta_core_types::CoreError::HashDomainMismatch { .. }
        ))
    ));
}

// ---- the fingerprint -----------------------------------------------------------------------------

/// The same fingerprint with one field changed, for every field there is.
fn vary(field: &str) -> Option<StatefulVariantFingerprint> {
    let mut varied = fingerprint_draft();
    let mut lineage = lineage();
    match field {
        "model_bundle_id" => {
            varied.model_bundle_id = ModelBundleId::new("qwen3-8b").expect("canonical bundle id");
        }
        "model_bundle_version" => varied.model_bundle_version = 4,
        "model_bundle_hash" => varied.model_bundle_hash = hash("other-bundle"),
        "state_schema" => varied.state_schema = hash("other-state-schema"),
        "encoding_policy" => varied.encoding_policy = hash("other-encoding-policy"),
        "encoding_profile_refs" => {
            varied.encoding_profile_refs = BTreeSet::from([profile_ref("kv-in-use")]);
        }
        "resolved_encoding_map_root" => varied.resolved_encoding_map_root = hash("other-map-root"),
        // The two the lineage owns are varied by varying the lineage, which is the only way they
        // move — that is the point of `OwnedByLineage`.
        "numerical_lineage_root" => {
            lineage = NumericalLineage::exact(
                NumericalLineageRoot::new(hash("other-lineage")),
                ErrorContractRef::new(hash("error-contract")),
            );
        }
        "error_contract" => {
            lineage = NumericalLineage::exact(
                NumericalLineageRoot::new(hash("lineage-root")),
                ErrorContractRef::new(hash("other-error-contract")),
            );
        }
        "state_transcode_graph_version" => {
            varied.state_transcode_graph_version = StateTranscodeGraphVersion::new(8);
        }
        "kernel_access_profiles" => {
            let mut profile = access_profile();
            profile.mutable_access = false;
            varied.kernel_access_profiles = vec![profile];
        }
        "position_spec" => varied.position_spec = position_specs(500_000.0),
        "attention_spec" => varied.attention_spec = attention_specs(4),
        "routing_spec" => varied.routing_spec = routing_spec(4),
        "sequence_spec" => varied.sequence_spec = sequence_spec(4),
        "output_spec" => varied.output_spec = output_spec(2),
        _ => return None,
    }
    Some(StatefulVariantFingerprint::new(varied, &lineage))
}

#[test]
fn fingerprint_fields_match_hash_fields() {
    // The field list chapter 10 writes, transcribed from the chapter rather than from the struct.
    let from_the_chapter = [
        "model_bundle_id",
        "model_bundle_version",
        "model_bundle_hash",
        "state_schema",
        "encoding_policy",
        "encoding_profile_refs",
        "resolved_encoding_map_root",
        "numerical_lineage_root",
        "error_contract",
        "state_transcode_graph_version",
        "kernel_access_profiles",
        "position_spec",
        "attention_spec",
        "routing_spec",
        "sequence_spec",
        "output_spec",
    ];
    assert_eq!(
        StatefulVariantFingerprint::FIELD_NAMES,
        from_the_chapter,
        "a field chapter 10 names is missing from the fingerprint, or one it does not name is in it"
    );

    // Every declared field changes the hash. This is what makes "the fields and the hashed fields
    // are one list" observable rather than merely true by construction: a field the encoder
    // ignored would leave the digest untouched here.
    let base = fingerprint().identity().expect("a hashable fingerprint");
    for field in StatefulVariantFingerprint::FIELD_NAMES {
        let varied = vary(field).unwrap_or_else(|| {
            panic!("{field} has no variation case, so nothing checks that it is hashed")
        });
        assert_ne!(
            varied.identity().expect("a hashable fingerprint"),
            base,
            "changing {field} did not change the fingerprint"
        );
    }

    // The list exists once. There is exactly one `struct StatefulVariantFingerprint` in the crate,
    // and it is the one the macro generates.
    let source = include_str!("fingerprint.rs");
    assert_eq!(
        source
            .matches("pub struct StatefulVariantFingerprint {")
            .count(),
        1
    );
    assert_eq!(
        source
            .matches("pub struct StatefulVariantFingerprintDraft {")
            .count(),
        1
    );
    assert_eq!(source.matches("fingerprint_fields! {").count(), 1);
    // Both structs, both field lists and the name index come out of that one invocation, so the
    // draft is not a second list of fields either.
    assert!(source.contains("$($(#[$meta])* $field: $ty,)+"));
    assert!(source.contains("pub $field: fingerprint_fields!(@draft_ty $source $ty),"));

    // Two variations do not collide with each other either.
    let mut digests = BTreeSet::new();
    for field in StatefulVariantFingerprint::FIELD_NAMES {
        let varied = vary(field).expect("every field has a variation");
        assert!(
            digests.insert(varied.identity().expect("a hashable fingerprint")),
            "two field variations produced one digest"
        );
    }
}

#[test]
fn placement_details_excluded_from_semantic_fingerprint() {
    // Four separate cases, as the card asks: memory space, tier, address, exact relocatable layout.
    // In each, the semantic fingerprint is identical and the execution snapshot is not.
    let base_fingerprint = fingerprint().identity().expect("a hashable fingerprint");
    let base_snapshot = snapshot().identity().expect("a hashable snapshot");

    let moved = [
        (
            "memory space",
            residency().relocated_to_space(MemorySpaceId::new(2).expect("nonzero space")),
        ),
        (
            "tier",
            residency().relocated_to_tier(StateTierKind::HostPinned),
        ),
        (
            "address",
            residency().relocated_to_address(DeviceAddress::new(0x2000)),
        ),
        (
            "exact relocatable layout",
            residency().relaid_out(layout(StateLayoutClass::Blocked, 8_192)),
        ),
    ];
    for (what, residency) in moved {
        let plan = ExecutionPlan::request_scoped(
            variant(),
            PlanEpoch::INITIAL,
            snapshot().with_residency(residency),
        );
        assert_eq!(
            plan.fingerprint()
                .identity()
                .expect("a hashable fingerprint"),
            base_fingerprint,
            "{what} changed the semantic fingerprint"
        );
        assert_ne!(
            plan.snapshot()
                .expect("a request-scoped plan has a snapshot")
                .identity()
                .expect("a hashable snapshot"),
            base_snapshot,
            "{what} did not change the execution snapshot"
        );
    }
}

#[test]
fn a_moved_residency_loses_the_atomic_precondition() {
    // Chapter 10's clause has two halves: the placement details go into the request execution
    // snapshot *and* into an atomic precondition. This is the second half. The precondition is taken
    // when the submit is prepared; each of the four residency moves that the test above shows leave
    // the semantic fingerprint alone is then shown to lose the precondition, so a submit prepared
    // before the move cannot be admitted after it.
    let prepared = snapshot();
    let precondition = ExecutionPrecondition::of(&prepared).expect("a hashable snapshot");
    precondition
        .check(&prepared)
        .expect("the snapshot it was taken from passes");

    let moved = [
        (
            "memory space",
            residency().relocated_to_space(MemorySpaceId::new(2).expect("nonzero space")),
        ),
        (
            "tier",
            residency().relocated_to_tier(StateTierKind::HostPinned),
        ),
        (
            "address",
            residency().relocated_to_address(DeviceAddress::new(0x2000)),
        ),
        (
            "exact relocatable layout",
            residency().relaid_out(layout(StateLayoutClass::Blocked, 8_192)),
        ),
    ];
    for (what, residency) in moved {
        let admitted = prepared.with_residency(residency);
        let refusal = precondition
            .check(&admitted)
            .expect_err("a moved residency must lose the precondition");
        match refusal {
            PlanRefusal::SnapshotPreconditionFailed { expected, observed } => {
                assert_eq!(
                    expected.as_ref(),
                    precondition.expected(),
                    "{what}: the refusal did not report what was expected"
                );
                assert_eq!(
                    observed.as_ref(),
                    &admitted.identity().expect("a hashable snapshot"),
                    "{what}: the refusal did not report what was observed"
                );
            }
            other => panic!("{what}: {other}"),
        }
        // And the plan the submit runs is unchanged: the precondition, not the fingerprint, is what
        // notices the move.
        assert_eq!(
            ExecutionPlan::request_scoped(variant(), PlanEpoch::INITIAL, admitted)
                .fingerprint()
                .identity()
                .expect("a hashable fingerprint"),
            fingerprint().identity().expect("a hashable fingerprint"),
            "{what} changed the semantic fingerprint"
        );
    }
}

#[test]
fn a_precondition_cannot_be_built_from_a_digest() {
    // There is no constructor taking a hash, so a precondition is always the identity of a snapshot
    // somebody actually held. The structural check: the only public associated function that
    // produces one takes an `&ExecutionSnapshot`.
    let source = include_str!("snapshot.rs");
    let block = source
        .split_once("impl ExecutionPrecondition {")
        .map(|(_, rest)| rest)
        .expect("the impl block");
    let constructors: Vec<&str> = block
        .lines()
        .take_while(|line| !line.starts_with('}'))
        .filter(|line| {
            line.trim_start().starts_with("pub fn ")
                || line.trim_start().starts_with("pub const fn ")
        })
        .collect();
    assert_eq!(
        constructors.len(),
        3,
        "the precondition's public surface changed: {constructors:?}"
    );
    assert!(
        constructors
            .iter()
            .any(|line| line.contains("fn of(snapshot: &ExecutionSnapshot)")),
        "the only producer must take a snapshot: {constructors:?}"
    );
    assert!(
        !block.contains("fn from_hash") && !block.contains("fn new(expected"),
        "a precondition must not be constructible from a digest"
    );
}

#[test]
fn placement_types_do_not_appear_in_the_fingerprint_module() {
    // The structural half of the rule above. Four exclusion cases prove that *these* four values
    // do not reach the fingerprint; this proves that no value of those kinds can, because the
    // module does not name their types at all.
    let source = include_str!("fingerprint.rs");
    for forbidden in [
        "MemorySpaceId",
        "StateTierKind",
        "DeviceAddress",
        "PhysicalLayout",
        "RepresentationGeneration",
        "ReplicaSetGeneration",
        "LogicalStateBlockId",
        "StateResidency",
        "ExecutionSnapshot",
    ] {
        assert!(
            !source.contains(forbidden),
            "{forbidden} appears in the fingerprint module"
        );
    }
}

#[test]
fn lossy_transform_creates_new_numerical_fingerprint() {
    let lineage = NumericalLineage::exact(
        NumericalLineageRoot::new(hash("lineage-root")),
        ErrorContractRef::new(hash("error-contract")),
    );

    // An exact transform is the same lineage: it computes the same value.
    let exact = lineage
        .apply(&AdmittedTransform::Exact)
        .expect("an exact transform");
    assert_eq!(
        exact.fingerprint().expect("hashable"),
        lineage.fingerprint().expect("hashable")
    );

    // A lossy one is a new lineage with a new fingerprint.
    let lossy = lineage
        .apply(&AdmittedTransform::Lossy(tenta_ir::LossyEdge {
            error_contract: Some(ErrorContractRef::new(hash("lossy-error-contract"))),
            lineage: Some(NumericalLineageRoot::new(hash("lossy-lineage"))),
        }))
        .expect("an admitted lossy transform");
    assert_ne!(
        lossy.fingerprint().expect("hashable"),
        lineage.fingerprint().expect("hashable")
    );
    assert_eq!(lossy.lossy_edges(), 1);

    // A lossy edge with nothing pinned to it is refused rather than admitted with an unchanged
    // fingerprint (invariants 6 and 58).
    assert_eq!(
        lineage.apply(&AdmittedTransform::Lossy(tenta_ir::LossyEdge {
            error_contract: None,
            lineage: Some(NumericalLineageRoot::new(hash("lossy-lineage"))),
        })),
        Err(PlanRefusal::LossyTransformWithoutErrorContract)
    );
    assert_eq!(
        lineage.apply(&AdmittedTransform::Lossy(tenta_ir::LossyEdge {
            error_contract: Some(ErrorContractRef::new(hash("lossy-error-contract"))),
            lineage: None,
        })),
        Err(PlanRefusal::LossyTransformWithoutLineage)
    );

    // And the two paths do not land in one cache entry. Everything else about them is equal: the
    // same manifest, the same graph, the same shape class, the same placement.
    let exact_plan = ExecutionPlan::model_scoped(
        build_with(base_draft_for(&exact), &exact),
        PlanEpoch::INITIAL,
    );
    let lossy_plan = ExecutionPlan::model_scoped(
        build_with(base_draft_for(&lossy), &lossy),
        PlanEpoch::INITIAL,
    );
    let key = ModelScopeKey::of(&exact_plan);
    assert_eq!(key, ModelScopeKey::of(&lossy_plan), "the scope keys differ");

    let exact_entry = VariantKey::of(&exact_plan).expect("hashable");
    let lossy_entry = VariantKey::of(&lossy_plan).expect("hashable");
    assert_ne!(exact_entry, lossy_entry);

    let mut cache = PlanCache::new();
    cache.store_model(&key, exact_plan).expect("model scope");
    cache.store_model(&key, lossy_plan).expect("model scope");
    assert_eq!(cache.model_entries(&key), 2, "the two paths collided");
    assert_eq!(
        cache
            .lookup_model(&key, &exact_entry)
            .expect("the exact plan is there")
            .numerical_fingerprint(),
        &exact.fingerprint().expect("hashable")
    );
}

// ---- the caches ---------------------------------------------------------------------------------

#[test]
fn request_scope_is_never_persisted() {
    let plan = ExecutionPlan::request_scoped(variant(), PlanEpoch::INITIAL, snapshot());
    assert_eq!(plan.scope(), PlanScope::Request);
    assert!(!PlanScope::Request.is_persistable());

    let mut cache = PlanCache::new();
    assert_eq!(
        cache.store_model(&ModelScopeKey::of(&plan), plan.clone()),
        Err(PlanRefusal::RequestScopeNotPersistable {
            destination: PersistentScope::Model
        })
    );
    let shape_key = ShapeClassScopeKey::of(&plan).expect("hashable");
    assert_eq!(
        cache.store_shape_class(&shape_key, plan),
        Err(PlanRefusal::RequestScopeNotPersistable {
            destination: PersistentScope::ShapeClass
        })
    );
    assert_eq!(
        cache.model_entries(&ModelScopeKey::new(hash("a"), hash("b"))),
        0
    );
}

#[test]
fn model_scope_cache_key_is_manifest_and_graph_hash() {
    let mut cache = PlanCache::new();
    let plan = model_plan();
    let key = ModelScopeKey::of(&plan);
    assert_eq!(key.manifest(), &hash("bundle"));
    assert_eq!(key.graph(), &hash("graph"));

    let entry = VariantKey::of(&plan).expect("hashable");
    cache.store_model(&key, plan).expect("model scope");
    assert!(cache.lookup_model(&key, &entry).is_some());

    // The same manifest and a different graph is a different key, and therefore a miss.
    let other_graph = ExecutionPlan::model_scoped(
        build(PlanVariantDraft {
            source_graph_hash: hash("other-graph"),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    let other_key = ModelScopeKey::of(&other_graph);
    assert_ne!(key, other_key);
    assert!(cache.lookup_model(&other_key, &entry).is_none());

    // A key that does not describe the plan offered with it is a refusal, not a mis-filing.
    assert_eq!(
        cache.store_model(&other_key, model_plan()),
        Err(PlanRefusal::CacheKeyDoesNotDescribePlan)
    );
}

#[test]
fn two_shape_classes_are_two_variant_identities() {
    // Found by generating the `plan_variants` evidence: the first version of `PlanVariant::identity`
    // folded in the fingerprint, the graph, the regions, the placement, the partitioning and the
    // transfers — and not the shape class. Two plans of one model compiled for `decode` and for
    // `prefill` therefore had one identity, and a model-scope cache keyed by it alone would have
    // conflated them.
    let decode = ExecutionPlan::shape_class_scoped(variant(), PlanEpoch::INITIAL);
    let prefill = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            shape_class: specialization(&prefill_class(), 100),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    assert_ne!(
        decode.variant_identity().expect("hashable"),
        prefill.variant_identity().expect("hashable"),
        "two shape classes produced one variant identity"
    );

    // And the batch class too: a variant compiled for a batch of one is not the variant compiled
    // for a batch of thirty-two.
    let wider = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            batch_class: batch_class(32),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    assert_ne!(
        decode.variant_identity().expect("hashable"),
        wider.variant_identity().expect("hashable")
    );

    // Same class, same shape, same everything: one identity. The test above is about a difference,
    // not about a hash that never repeats.
    let again = ExecutionPlan::shape_class_scoped(variant(), PlanEpoch::INITIAL);
    assert_eq!(
        decode.variant_identity().expect("hashable"),
        again.variant_identity().expect("hashable")
    );

    // A shape inside the same bucket is the same specialization; one outside it is not.
    let same_bucket = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            shape_class: specialization(&decode_class(), 101),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    assert_ne!(
        decode.variant_identity().expect("hashable"),
        same_bucket.variant_identity().expect("hashable"),
        "the exact shape is part of the specialization"
    );
    assert_eq!(
        decode.shape_class_key(),
        same_bucket.shape_class_key(),
        "two shapes in one bucket are one cache key"
    );
}

#[test]
fn shape_class_cache_key_covers_batch_and_dtype() {
    let integer = ElementType::Integer(IntegerType::new(semantic("int8")));

    let plan = ExecutionPlan::shape_class_scoped(variant(), PlanEpoch::INITIAL);
    let base = ShapeClassScopeKey::of(&plan).expect("hashable");

    // Case one: the batch class changes.
    let other_batch = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            batch_class: batch_class(32),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    let batch_key = ShapeClassScopeKey::of(&other_batch).expect("hashable");
    assert_ne!(base, batch_key, "the batch class did not reach the key");

    // Case two: the dtype changes. It comes off the *plan*, not from a parameter, so a plan cannot
    // be filed under a dtype it was not compiled for.
    let other_dtype = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            element_type: integer,
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    let dtype_key = ShapeClassScopeKey::of(&other_dtype).expect("hashable");
    assert_ne!(base, dtype_key, "the dtype did not reach the key");
    assert_ne!(base.dtype(), dtype_key.dtype());

    // And the shape class itself, which is the first half of the row.
    let other_shape = ExecutionPlan::shape_class_scoped(
        build(PlanVariantDraft {
            shape_class: specialization(&prefill_class(), 100),
            ..base_draft()
        }),
        PlanEpoch::INITIAL,
    );
    assert_ne!(
        base,
        ShapeClassScopeKey::of(&other_shape).expect("hashable")
    );

    let mut cache = PlanCache::new();
    let entry = VariantKey::of(&plan).expect("hashable");
    cache
        .store_shape_class(&base, plan)
        .expect("shape class scope");
    assert!(cache.lookup_shape_class(&base, &entry).is_some());
    assert!(cache.lookup_shape_class(&dtype_key, &entry).is_none());
}

// ---- fail closed ----------------------------------------------------------------------------------

#[test]
fn unknown_variants_fail_closed() {
    let mut catalog = VariantCatalog::new();
    catalog
        .declare_shape_class(decode_class())
        .expect("one class per identity");
    catalog.declare_target(TargetDialect::GpuSimt);
    catalog.declare_layout(StateLayoutClass::Paged);
    catalog.declare_execution_mode(ExecutionMode::Deterministic);

    // Four cases, one per closed vocabulary. A spelling this build does not know is a refusal.
    assert_eq!(
        catalog
            .resolve_shape_class(&ShapeClassId::new("chunked-prefill").expect("canonical id"))
            .err(),
        Some(PlanRefusal::UnknownVariant {
            subject: VariantSubject::ShapeClass
        })
    );
    assert_eq!(
        catalog.resolve_target("quantum-mesh").err(),
        Some(PlanRefusal::UnknownVariant {
            subject: VariantSubject::Target
        })
    );
    assert_eq!(
        catalog.resolve_layout("interleaved").err(),
        Some(PlanRefusal::UnknownVariant {
            subject: VariantSubject::Layout
        })
    );
    assert_eq!(
        catalog.resolve_execution_mode("approximate").err(),
        Some(PlanRefusal::UnknownVariant {
            subject: VariantSubject::ExecutionMode
        })
    );

    // A spelling this build knows and nobody declared is also a refusal, and a different one: an
    // unconfigured planner and a typo need different fixes.
    assert_eq!(
        catalog.resolve_target("npu-graph").err(),
        Some(PlanRefusal::VariantNotDeclared {
            subject: VariantSubject::Target
        })
    );
    assert_eq!(
        catalog.resolve_layout("contiguous").err(),
        Some(PlanRefusal::VariantNotDeclared {
            subject: VariantSubject::Layout
        })
    );
    assert_eq!(
        catalog.resolve_execution_mode("fast").err(),
        Some(PlanRefusal::VariantNotDeclared {
            subject: VariantSubject::ExecutionMode
        })
    );

    // The layout vocabulary does not only arrive as text. A plan's constraint carries the classes it
    // admits as values, and that door answers with the same rule: a class nobody declared is
    // refused, a declared one resolves.
    assert_eq!(
        catalog
            .resolve_layout_class(StateLayoutClass::Contiguous)
            .err(),
        Some(PlanRefusal::VariantNotDeclared {
            subject: VariantSubject::Layout
        })
    );
    assert_eq!(
        catalog.resolve_layout_class(StateLayoutClass::Paged),
        Ok(StateLayoutClass::Paged)
    );
    assert_eq!(
        catalog.resolve_layout("paged"),
        catalog.resolve_layout_class(StateLayoutClass::Paged),
        "the text door and the value door must answer with one rule"
    );

    // What was declared resolves.
    assert!(
        catalog
            .resolve_shape_class(&ShapeClassId::new("decode").expect("canonical id"))
            .is_ok()
    );
    assert_eq!(
        catalog.resolve_target("gpu-simt"),
        Ok(TargetDialect::GpuSimt)
    );

    // And the plan's own admitted classes are what the pipeline resolves: the union the variant
    // exposes is exactly the set its constraint carries.
    let plan = model_plan();
    assert_eq!(
        plan.executable(PlanEpoch::INITIAL)
            .expect("the published epoch")
            .admitted_layout_classes(),
        BTreeSet::from([StateLayoutClass::Blocked, StateLayoutClass::Paged])
    );
}

#[test]
fn plan_carries_stable_constraint_only() {
    // The plan holds the constraint.
    let plan = model_plan();
    let variant = plan
        .executable(PlanEpoch::INITIAL)
        .expect("the published epoch");
    let carried = variant.state_constraint(slot()).expect("a declared slot");
    assert_eq!(carried.state_kind(), StateKind::KvCache);
    assert!(
        carried
            .allowed_phases()
            .contains(&StateEncodingPhase::InUse)
    );

    // The exact requirement is in the snapshot, not the plan.
    let request = ExecutionPlan::request_scoped(self::variant(), PlanEpoch::INITIAL, snapshot());
    assert!(
        request
            .snapshot()
            .expect("a request-scoped plan has one")
            .requirements()
            .contains_key(&slot())
    );

    // And the attempt to put one into the plan is refused. The compilation that must fail is on
    // `crate::a_plan_carries_only_a_stable_constraint`; this is the value-level half.
    assert_eq!(
        requirement().into_plan_constraint().err(),
        Some(PlanRefusal::ExactRequirementInPlan { slot: slot() })
    );

    // A slot the plan never declared has no constraint, rather than a permissive one.
    assert_eq!(
        variant.state_constraint(StateSlot::new(9)).err(),
        Some(PlanRefusal::UndeclaredStateSlot {
            slot: StateSlot::new(9)
        })
    );
}

#[test]
fn region_cost_includes_movement_and_transforms() {
    // Two plans with identical compute and different movement are ordered differently by the
    // model. A per-operator choice sees only the first column.
    let model = RegionCostModel::uniform();
    let cheap = [
        RegionCost::of_compute(CostUnits::new(100)),
        RegionCost::of_compute(CostUnits::new(50)),
    ];
    let expensive = [
        RegionCost {
            layout_transform: CostUnits::new(40),
            ..RegionCost::of_compute(CostUnits::new(100))
        },
        RegionCost {
            device_transfer: CostUnits::new(25),
            memory_movement: CostUnits::new(5),
            ..RegionCost::of_compute(CostUnits::new(50))
        },
    ];
    let cheap_total = model.evaluate_all(cheap.iter()).expect("a finite cost");
    let expensive_total = model.evaluate_all(expensive.iter()).expect("a finite cost");
    assert_eq!(cheap_total, CostUnits::new(150));
    assert_eq!(expensive_total, CostUnits::new(220));
    assert!(cheap_total < expensive_total);

    // The compute halves are equal, so the difference is entirely movement and transforms.
    let compute: u64 = expensive.iter().map(|cost| cost.compute.get()).sum();
    assert_eq!(compute, cheap.iter().map(|cost| cost.compute.get()).sum());

    // And a fusion that makes the region cheaper is visible too.
    let fused = RegionCost {
        fusion_saving: CostUnits::new(30),
        ..RegionCost::of_compute(CostUnits::new(100))
    };
    assert_eq!(model.evaluate(&fused), Ok(CostUnits::new(70)));
}

// ---- structure ------------------------------------------------------------------------------------

#[test]
fn the_plan_crate_depends_on_exactly_these_crates() {
    // Grepping for the names one does not want passes for every name nobody thought of. This reads
    // the `[dependencies]` table and compares the whole set, so a dependency on a backend, on
    // `serving`, or on a crate that does not exist yet all fail the same way.
    let manifest = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
    )
    .expect("the crate reads its own manifest");
    let mut declared: Vec<String> = Vec::new();
    let mut inside = false;
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            inside = line == "[dependencies]";
            continue;
        }
        if !inside || line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some((name, _)) = line.split_once('=') {
            declared.push(
                name.trim()
                    .split('.')
                    .next()
                    .unwrap_or(name)
                    .trim()
                    .to_owned(),
            );
        }
    }
    declared.sort_unstable();
    assert_eq!(
        declared,
        vec![
            "sha2",
            "tenta-core-types",
            "tenta-device",
            "tenta-ir",
            "tenta-memory",
            "tenta-quant",
            "tenta-tensor",
        ]
    );
}

#[test]
fn a_variant_that_names_a_region_it_does_not_have_is_refused() {
    // The pair nothing else would compare: a placement and a region list that disagree.
    let stray = PlacementPlan::new(BTreeMap::from([(
        RegionId::new(7),
        DeviceId::new(1).expect("nonzero device"),
    )]))
    .expect("a well-formed placement");
    assert_eq!(
        PlanBuilder::new()
            .with_state_constraint(constraint())
            .expect("one constraint per slot")
            .build(
                PlanVariantDraft {
                    placement: stray,
                    ..base_draft()
                },
                &lineage(),
            ),
        Err(PlanRefusal::MalformedVariant {
            defect: VariantDefect::PlacementNamesUnknownRegion
        })
    );

    // And one constraint per slot.
    assert_eq!(
        PlanBuilder::new()
            .with_state_constraint(constraint())
            .expect("one constraint per slot")
            .with_state_constraint(constraint())
            .err(),
        Some(PlanRefusal::DuplicateStateSlot { slot: slot() })
    );
}

#[test]
fn variant_identity_covers_the_target_the_mode_the_lowering_and_the_kernels() {
    // Found by an external probe against the built rlib: the first version of `identity` saw the
    // fingerprint, the graph, the shape classes, the regions, the placement, the partitioning and
    // the transfers — and none of chapter 10's box 8 and box 10 outputs. Two runs of the pipeline
    // choosing different target lowering candidates produced two provably different target modules,
    // one identity, and one cache entry in which the second silently replaced the first.
    let base = ExecutionPlan::shape_class_scoped(variant(), PlanEpoch::INITIAL);
    let baseline = base.variant_identity().expect("hashable");

    let varied: [(&str, PlanVariantDraft); 5] = [
        (
            "target dialect",
            PlanVariantDraft {
                target: TargetDialect::GpuSimt,
                ..base_draft()
            },
        ),
        (
            "execution mode",
            PlanVariantDraft {
                execution_mode: ExecutionMode::Fast,
                ..base_draft()
            },
        ),
        (
            "lowered graph",
            PlanVariantDraft {
                lowered_graph_hash: hash("other-lowered"),
                ..base_draft()
            },
        ),
        (
            "selected kernels",
            PlanVariantDraft {
                selected_kernels: BTreeMap::from([
                    (RegionId::new(0), kernel("kernel-a")),
                    (RegionId::new(1), kernel("kernel-c")),
                ]),
                ..base_draft()
            },
        ),
        (
            "element type",
            PlanVariantDraft {
                element_type: ElementType::Integer(IntegerType::new(semantic("int8"))),
                ..base_draft()
            },
        ),
    ];

    let mut seen = BTreeSet::new();
    seen.insert(baseline.clone());
    for (what, draft) in varied {
        let plan = ExecutionPlan::shape_class_scoped(build(draft), PlanEpoch::INITIAL);
        let identity = plan.variant_identity().expect("hashable");
        assert_ne!(
            identity, baseline,
            "{what} did not reach the variant identity"
        );
        assert!(
            seen.insert(identity),
            "{what} collided with another variation"
        );

        // And the two land in two cache entries rather than one overwriting the other.
        let mut cache = PlanCache::new();
        let key = ShapeClassScopeKey::of(&base).expect("hashable");
        cache
            .store_shape_class(&key, base.clone())
            .expect("shape class scope");
        if ShapeClassScopeKey::of(&plan).expect("hashable") == key {
            cache
                .store_shape_class(&key, plan)
                .expect("shape class scope");
            assert_eq!(
                cache.shape_class_entries(&key),
                2,
                "{what} produced one cache entry for two plans"
            );
        }
    }
}

#[test]
fn a_variant_whose_kernels_do_not_cover_its_regions_is_refused() {
    // Two values nothing else would compare: what the selection stage answered and which regions
    // the plan has.
    assert_eq!(
        PlanBuilder::new()
            .with_state_constraint(constraint())
            .expect("one constraint per slot")
            .build(
                PlanVariantDraft {
                    selected_kernels: BTreeMap::from([(RegionId::new(0), kernel("kernel-a"))]),
                    ..base_draft()
                },
                &lineage(),
            ),
        Err(PlanRefusal::SelectedKernelsDoNotCoverRegions)
    );
    assert_eq!(
        PlanBuilder::new()
            .with_state_constraint(constraint())
            .expect("one constraint per slot")
            .build(
                PlanVariantDraft {
                    selected_kernels: BTreeMap::from([
                        (RegionId::new(0), kernel("kernel-a")),
                        (RegionId::new(1), kernel("kernel-b")),
                        (RegionId::new(9), kernel("kernel-z")),
                    ]),
                    ..base_draft()
                },
                &lineage(),
            ),
        Err(PlanRefusal::SelectedKernelsDoNotCoverRegions)
    );
}

#[test]
fn a_fingerprint_from_another_lineage_is_refused() {
    // The fingerprint's two numerical fields are filled from a lineage, and the variant's numerical
    // fingerprint is derived from a lineage. This is the comparison that stops those from being two
    // lineages: a plan carrying a root from before a lossy transform and a fingerprint from after it
    // is what chapter 42 calls keeping the old fingerprint after a loss.
    let after_loss = lineage()
        .apply(&AdmittedTransform::Lossy(tenta_ir::LossyEdge {
            error_contract: Some(ErrorContractRef::new(hash("lossy-contract"))),
            lineage: Some(NumericalLineageRoot::new(hash("lossy-lineage"))),
        }))
        .expect("an admitted lossy transform");
    assert_eq!(
        PlanBuilder::new()
            .with_state_constraint(constraint())
            .expect("one constraint per slot")
            .build(base_draft(), &after_loss),
        Err(PlanRefusal::NumericalLineageMismatch)
    );
    // Built from the same lineage, it goes through — and its numerical fingerprint is the lossy
    // one, not the exact one.
    let plan = build_with(base_draft_for(&after_loss), &after_loss);
    assert_eq!(
        plan.numerical_fingerprint(),
        &after_loss.fingerprint().expect("hashable")
    );
    assert_ne!(
        plan.numerical_fingerprint(),
        &lineage().fingerprint().expect("hashable")
    );
}

#[test]
fn every_canonical_encoder_refuses_an_unknown_variant() {
    // Twelve of the enums these encoders walk are `#[non_exhaustive]` upstream, so a variant added
    // there compiles here and lands in whatever the wildcard arm does. The first version wrote
    // `tag(255)` with no discriminating payload, which would have given two semantically different
    // models one fingerprint and one cache entry — with no compilation error and no failing test.
    //
    // The unknown variant cannot be constructed from here, so this is structural: every wildcard
    // arm in every encoder must refuse.
    for (name, source) in [
        ("fingerprint.rs", include_str!("fingerprint.rs")),
        ("constraint.rs", include_str!("constraint.rs")),
        ("snapshot.rs", include_str!("snapshot.rs")),
        ("variant.rs", include_str!("variant.rs")),
    ] {
        assert!(
            !source.contains("tag(255)"),
            "{name} still writes a shared tag for an unknown variant"
        );
        for (offset, _) in source.match_indices("_ => ") {
            let tail = source.get(offset..).unwrap_or_default();
            let window = tail.get(..120.min(tail.len())).unwrap_or_default();
            assert!(
                window.contains("unencodable") || window.contains("UnencodableVariant"),
                "{name} has a wildcard arm that does not refuse: {window}"
            );
        }
    }
}

#[test]
fn cost_weights_change_which_plan_wins() {
    // `CostWeights` is the calibration entry point TF-P02-010 uses under `ADR-0003`. Nothing in this
    // card calibrates anything, but a weight set that changed no answer would be a knob wired to
    // nothing.
    let transfer_heavy = RegionCostModel::new(CostWeights {
        compute: 1,
        memory_movement: 1,
        layout_transform: 1,
        device_transfer: 10,
        synchronization: 1,
        fusion_saving: 1,
    });
    let compute_heavy = RegionCostModel::new(CostWeights {
        compute: 10,
        memory_movement: 1,
        layout_transform: 1,
        device_transfer: 1,
        synchronization: 1,
        fusion_saving: 1,
    });
    let moves = RegionCost {
        device_transfer: CostUnits::new(20),
        ..RegionCost::of_compute(CostUnits::new(10))
    };
    let computes = RegionCost::of_compute(CostUnits::new(25));

    // Under a transfer-heavy model the moving plan loses; under a compute-heavy one it wins.
    assert!(
        transfer_heavy.evaluate(&moves).expect("finite")
            > transfer_heavy.evaluate(&computes).expect("finite")
    );
    assert!(
        compute_heavy.evaluate(&moves).expect("finite")
            < compute_heavy.evaluate(&computes).expect("finite")
    );
}

#[test]
fn every_declared_target_resolves_by_its_own_spelling() {
    // `catalog.rs` writes the list of target families out by hand — `TargetDialect` has no iterator
    // — but compares each candidate through its own `as_str`, so this file cannot spell a family
    // differently from the enum. This walks every family the catalog knows and pins that.
    let families = [
        TargetDialect::CpuVector,
        TargetDialect::GpuSimt,
        TargetDialect::NpuGraph,
        TargetDialect::Transport,
        TargetDialect::Collective,
    ];
    let mut catalog = VariantCatalog::new();
    for family in families {
        catalog.declare_target(family);
    }
    for family in families {
        assert_eq!(catalog.resolve_target(family.as_str()), Ok(family));
    }
    // A duplicate declaration is a duplicate, not an unknown.
    let mut catalog = VariantCatalog::new();
    catalog
        .declare_shape_class(decode_class())
        .expect("first declaration");
    assert_eq!(
        catalog.declare_shape_class(decode_class()),
        Err(PlanRefusal::DuplicateDeclaration {
            subject: VariantSubject::ShapeClass
        })
    );
}

// ---- TF-P02-017: the bindings schema ------------------------------------------------------------

fn binding_schema() -> BindingSchema {
    BindingSchema::seal(
        BindingSchemaId::new("decode-v1").expect("a schema id"),
        BindingSchemaVersion::new(1),
        vec![
            BindingFieldSpec::new(
                "token-ids",
                BindingFieldKind::PerSlot,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "logits",
                BindingFieldKind::PerSlot,
                tenta_tensor::AccessMode::WriteOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "weights",
                BindingFieldKind::Shared,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "active-mask",
                BindingFieldKind::BatchIndex,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
        ],
        Vec::new(),
    )
    .expect("a schema")
}

#[test]
fn bind_rejects_schema_hash_mismatch() {
    let schema = binding_schema();
    let executable = hash("executable");
    let artifact = hash("artifact");
    let declared = schema
        .binding_hash(&executable, &artifact)
        .expect("a binding hash");

    // The schema the executable was built against.
    schema
        .bound_to(&executable, &artifact, &declared)
        .expect("the declared hash is this schema's");

    // A schema with one field renamed is a different schema, whatever it calls itself.
    let other = BindingSchema::seal(
        BindingSchemaId::new("decode-v1").expect("a schema id"),
        BindingSchemaVersion::new(1),
        vec![
            BindingFieldSpec::new(
                "token-identifiers",
                BindingFieldKind::PerSlot,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "logits",
                BindingFieldKind::PerSlot,
                tenta_tensor::AccessMode::WriteOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "weights",
                BindingFieldKind::Shared,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
            BindingFieldSpec::new(
                "active-mask",
                BindingFieldKind::BatchIndex,
                tenta_tensor::AccessMode::ReadOnly,
            )
            .expect("a field"),
        ],
        Vec::new(),
    )
    .expect("a schema");
    assert_ne!(other.canonical_hash(), schema.canonical_hash());
    assert_eq!(
        other.bound_to(&executable, &artifact, &declared),
        Err(PlanRefusal::BindingSchemaMismatch)
    );

    // And the same schema against another executable.
    assert_eq!(
        schema.bound_to(&hash("another executable"), &artifact, &declared),
        Err(PlanRefusal::BindingSchemaMismatch)
    );
}

#[test]
fn bind_rejects_missing_and_extra_fields() {
    let schema = binding_schema();
    let complete = ["token-ids", "logits", "weights", "active-mask"];
    schema
        .admit(complete.iter().copied())
        .expect("a complete set");

    // Missing.
    assert_eq!(
        schema.admit(["token-ids", "weights", "active-mask"].iter().copied()),
        Err(PlanRefusal::BindingFieldMissing {
            field: "logits".to_owned(),
        })
    );

    // Extra. A different refusal, because a caller that forgot a field and a caller that invented
    // one need different fixes.
    let mut extra = complete.to_vec();
    extra.push("timestep");
    assert_eq!(
        schema.admit(extra.iter().copied()),
        Err(PlanRefusal::BindingFieldNotInSchema {
            field: "timestep".to_owned(),
        })
    );
}

#[test]
fn a_binding_schema_is_sealed_and_modality_neutral() {
    let schema = binding_schema();
    // Sorting is imposed, so two assembly orders are one schema and one hash.
    let reversed = BindingSchema::seal(
        schema.id().clone(),
        schema.version(),
        schema.fields().iter().rev().cloned().collect(),
        Vec::new(),
    )
    .expect("a schema");
    assert_eq!(reversed.canonical_hash(), schema.canonical_hash());

    // A duplicate field name is refused.
    let mut doubled = schema.fields().to_vec();
    doubled.push(
        BindingFieldSpec::new(
            "logits",
            BindingFieldKind::PerSlot,
            tenta_tensor::AccessMode::ReadOnly,
        )
        .expect("a field"),
    );
    assert!(matches!(
        BindingSchema::seal(schema.id().clone(), schema.version(), doubled, Vec::new()),
        Err(PlanRefusal::DuplicateDeclaration { .. })
    ));

    // An aliasing rule naming a field the schema does not have is refused.
    assert!(matches!(
        BindingSchema::seal(
            schema.id().clone(),
            schema.version(),
            schema.fields().to_vec(),
            vec![AliasingRule::permitted("logits", "nowhere").expect("a rule")],
        ),
        Err(PlanRefusal::VariantNotDeclared { .. })
    ));

    // Modality neutrality, structurally: the field kind says how long a field lives and who owns
    // it, never what it means. A `TokenIds` variant here would be the point at which adding a
    // modality means editing the plan crate.
    let source: String = include_str!("binding.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    for forbidden in ["TokenIds", "Timestep", "ImagePatch", "SequenceLength"] {
        assert!(
            !source.contains(forbidden),
            "the schema names the modality-specific {forbidden}"
        );
    }
    assert_eq!(BindingFieldKind::ALL.len(), 3);
}
