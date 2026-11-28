// =============================================================================
// File: plan-variants.rs
// Description: Generates the plan-variant matrix: two shape classes by two placements, with each
//              stage's candidates, the chosen variant, both fingerprints, the snapshot, the cache
//              key and the classification of every pair.
// Example: cargo run -p tenta-compiler --example plan-variants
// =============================================================================

//! Everything printed here is computed. The costs are structural units and are labelled as such;
//! nothing in this output is a measurement, and no number here was written down by hand.

use std::collections::{BTreeMap, BTreeSet};
use tenta_compiler::CompilerResult;
use tenta_compiler::fixture::{
    CompileRequest, Compiled, Fixture, PlacementPolicy, compile, decode_class, fixture_hash,
    operation_id, plan_constraint, prefill_class, profile_ref,
};
use tenta_compiler::selection::{KernelSelectionSink, RegionSelectionRequest, SelectedRegion};
use tenta_core_types::{DeviceId, PlanEpoch, StateVersion};
use tenta_device::state::{
    AlignmentRequirement, StateEncodingPhase, StateLayoutClass, StateTierKind,
};
use tenta_ir::{DialectLevel, ErrorContractRef, NumericalLineageRoot, StateSlot};
use tenta_memory::{
    LogicalStateBlockId, PhysicalLayout, ReplicaSetGeneration, RepresentationGeneration,
};
use tenta_plan::{
    DeviceAddress, ExactStateRelocation, ExactStateRequirement, ExecutionPlan, ExecutionSnapshot,
    ModelScopeKey, PlanCache, PlanChange, PlanScope, ShapeClassScopeKey, ShapeClassSpecialization,
    StateResidency, VariantKey, classify,
};

struct Sink;

impl KernelSelectionSink for Sink {
    fn offer_region(
        &mut self,
        request: &RegionSelectionRequest<'_>,
    ) -> CompilerResult<SelectedRegion> {
        // A stub selection, but not a constant one: each region gets the kernel for the operation
        // it contains, so the artefact's kernel column shows something a real registry would vary.
        let operation = tenta_compiler::fixture::OPERATIONS
            .get(request.region().id().get() as usize)
            .copied()
            .unwrap_or("embed");
        Ok(SelectedRegion::new(
            request.region().id(),
            operation_id(DialectLevel::Target, operation)?,
            *request.cost(),
        ))
    }
}

fn batch_key(cardinality: u64) -> ShapeClassSpecialization {
    tenta_compiler::fixture::batch_specialization(cardinality).expect("within the class")
}

fn snapshot_with_profile(
    tier: StateTierKind,
    space: u64,
    address: u64,
    profile: &str,
) -> ExecutionSnapshot {
    let mut base = snapshot(tier, space, address);
    let old = base
        .residencies()
        .get(&StateSlot::new(1))
        .expect("one slot")
        .clone();
    let moved = StateResidency::new(
        old.slot(),
        old.memory_space(),
        old.tier(),
        old.address(),
        *old.layout(),
        old.phase(),
        profile_ref(profile).expect("a profile ref"),
        old.representation_generation(),
        old.block_replica_generations().clone(),
    );
    base = base.with_residency(moved);
    base
}

fn snapshot(tier: StateTierKind, space: u64, address: u64) -> ExecutionSnapshot {
    let residency = StateResidency::new(
        StateSlot::new(1),
        tenta_core_types::MemorySpaceId::new(space).expect("nonzero space"),
        tier,
        DeviceAddress::new(address),
        PhysicalLayout {
            class: StateLayoutClass::Paged,
            alignment: AlignmentRequirement(256),
            byte_length: 4_096,
        },
        StateEncodingPhase::InUse,
        profile_ref("kv-in-use").expect("a profile ref"),
        RepresentationGeneration::initial(),
        BTreeMap::from([(
            LogicalStateBlockId::new(1).expect("nonzero block"),
            ReplicaSetGeneration::initial(),
        )]),
    );
    let requirement = ExactStateRequirement::new(
        StateSlot::new(1),
        StateVersion::initial(),
        fixture_hash("numerical-exact").expect("a hash"),
        NumericalLineageRoot::new(fixture_hash("lineage-root").expect("a hash")),
        ErrorContractRef::new(fixture_hash("error-contract").expect("a hash")),
        fixture_hash("encoding-map-root").expect("a hash"),
        RepresentationGeneration::initial(),
        fixture_hash("replica-set-root").expect("a hash"),
    );
    ExecutionSnapshot::new(
        BTreeMap::from([(StateSlot::new(1), residency)]),
        BTreeMap::from([(StateSlot::new(1), requirement)]),
    )
}

fn short(hash: &tenta_core_types::ContentHash) -> String {
    hash.digest()
        .iter()
        .take(6)
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

fn main() {
    let fixture = Fixture::new().expect("a well-formed fixture");
    let decode = decode_class().expect("a well-formed class");
    let prefill = prefill_class().expect("a well-formed class");
    let both = vec![
        DeviceId::new(1).expect("nonzero device"),
        DeviceId::new(2).expect("nonzero device"),
    ];
    let single = vec![DeviceId::new(2).expect("nonzero device")];

    let mut rows: Vec<(String, Compiled)> = Vec::new();
    for (class_name, shape) in [("decode", &decode), ("prefill", &prefill)] {
        for (placement_name, devices, policy) in [
            ("split", &both, PlacementPolicy::MostDevices),
            ("single-device", &single, PlacementPolicy::Cheapest),
            // The partitioning half of chapter 10's ninth box. Same placement as `split`, same
            // transfers; only the partitioning differs, which is what makes a pair of rows below
            // classify as `Partitioning` rather than as `Placement`.
            ("sharded", &both, PlacementPolicy::MostShards),
        ] {
            for (lowering_name, prefer_fused) in [("plain", false), ("fused", true)] {
                let request = CompileRequest {
                    bundle: "bielik-11b",
                    shape_class: shape,
                    sequence: 100,
                    batch_class: batch_key(1),
                    devices: devices.clone(),
                    sampler: tenta_ir::Materialization::Cache,
                    prefer_fused,
                    // The `sharded` rows take the sharding optimization candidate as well, so the
                    // row is sharded end to end: the decision reaches the Mid graph the verifier
                    // re-verifies, not only the plan's partitioning. Still through a selector.
                    prefer_optimization: (placement_name == "sharded").then_some(3),
                    placement_policy: policy,
                    execution_mode: "deterministic",
                    epoch: PlanEpoch::INITIAL,
                    scope: PlanScope::ShapeClass,
                };
                let compiled = compile(&fixture, &request, &mut Sink).expect("compiles");
                rows.push((
                    format!("{class_name}/{placement_name}/{lowering_name}"),
                    compiled,
                ));
            }
        }
    }

    println!("# TF-P02-008 plan variant matrix");
    println!();
    println!("Generated by `cargo run -p tenta-compiler --example plan-variants`.");
    println!("Every cost is in structural units. Nothing here is a measurement.");
    println!();

    println!("## Pipeline stages, per variant");
    println!();
    println!("| variant | stage | candidates | chosen | dialect after |");
    println!("|---|---|---|---|---|");
    for (name, compiled) in &rows {
        for record in &compiled.trace {
            // Off the pipeline's own trace, not off the fixture. The `chosen` column used to be
            // filled from `Compiled::chosen_*`, which is what the fixture asked for; this is what
            // the pipeline recorded the selector answering.
            let chosen = record
                .chosen
                .map_or_else(|| "-".to_owned(), |index| index.to_string());
            println!(
                "| {name} | {} | {} | {chosen} | {} |",
                record.stage,
                record.candidates,
                record
                    .dialect
                    .map_or_else(|| "-".to_owned(), |dialect| dialect.to_string())
            );
        }
    }
    println!();

    println!("## What the chosen optimization candidate put into the graph and the plan");
    println!();
    println!(
        "Read off the verified Mid module and off the plan, not off the candidate that asked for it."
    );
    println!();
    println!(
        "| variant | quantization in the Mid graph | sharding in the Mid graph | partitioning in the plan |"
    );
    println!("|---|---|---|---|");
    for (name, compiled) in &rows {
        let variant = compiled
            .plan
            .executable(PlanEpoch::INITIAL)
            .expect("the published epoch");
        let shards: Vec<String> = variant
            .partitioning()
            .shards()
            .iter()
            .map(|(region, spec)| {
                format!(
                    "r{}: axis {} x {}",
                    region.get(),
                    spec.axis(),
                    spec.shards()
                )
            })
            .collect();
        println!(
            "| {name} | {} | {} | {} |",
            compiled
                .mid_quantization
                .as_ref()
                .map_or_else(|| "-".to_owned(), |id| id.name().as_str().to_owned()),
            if compiled.mid_is_sharded { "yes" } else { "-" },
            if shards.is_empty() {
                "unsharded".to_owned()
            } else {
                shards.join("; ")
            }
        );
    }
    println!();

    println!("## Chosen variant, fingerprints and cache key");
    println!();
    println!(
        "| variant | target | mode | transfers | lowered graph | semantic fp | numerical fp | variant identity | model-scope key (manifest/graph) |"
    );
    println!("|---|---|---|---|---|---|---|---|---|");
    for (name, compiled) in &rows {
        let plan = &compiled.plan;
        let variant = plan
            .executable(PlanEpoch::INITIAL)
            .expect("the published epoch");
        let model_key = ModelScopeKey::of(plan);
        println!(
            "| {name} | {} | {:?} | {} | `{}` | `{}` | `{}` | `{}` | `{}` / `{}` |",
            variant.target().as_str(),
            variant.execution_mode(),
            variant.transfers().edges().len(),
            short(variant.lowered_graph_hash()),
            short(
                &plan
                    .fingerprint()
                    .identity()
                    .expect("a hashable fingerprint")
            ),
            short(plan.numerical_fingerprint()),
            short(&plan.variant_identity().expect("a hashable variant")),
            short(model_key.manifest()),
            short(model_key.graph()),
        );
    }
    println!();

    println!("## Selected kernels and region costs");
    println!();
    println!("| variant | region | kernel | compute / layout / transfer (structural units) |");
    println!("|---|---|---|---|");
    for (name, compiled) in &rows {
        let variant = compiled
            .plan
            .executable(PlanEpoch::INITIAL)
            .expect("the published epoch");
        for (region, cost) in variant.regions().iter().zip(variant.region_costs()) {
            let kernel = variant.selected_kernels().get(&region.id()).map_or_else(
                || "-".to_owned(),
                |kernel| kernel.name().as_str().to_owned(),
            );
            println!(
                "| {name} | {} | {kernel} | {} / {} / {} |",
                region.id(),
                cost.compute.get(),
                cost.layout_transform.get(),
                cost.device_transfer.get(),
            );
        }
    }
    println!();

    println!("## Execution snapshot: the same variant, four residencies");
    println!();
    println!("| residency | semantic fingerprint | execution snapshot |");
    println!("|---|---|---|");
    let base_plan = rows
        .first()
        .map(|(_, compiled)| &compiled.plan)
        .expect("at least one variant");
    let base_variant = base_plan
        .executable(PlanEpoch::INITIAL)
        .expect("the published epoch")
        .clone();
    for (label, tier, space, address) in [
        (
            "device-local / space 1 / 0x1000",
            StateTierKind::DeviceLocal,
            1,
            0x1000,
        ),
        (
            "device-local / space 2 / 0x1000",
            StateTierKind::DeviceLocal,
            2,
            0x1000,
        ),
        (
            "host-pinned / space 1 / 0x1000",
            StateTierKind::HostPinned,
            1,
            0x1000,
        ),
        (
            "device-local / space 1 / 0x2000",
            StateTierKind::DeviceLocal,
            1,
            0x2000,
        ),
    ] {
        let request_plan = ExecutionPlan::request_scoped(
            base_variant.clone(),
            PlanEpoch::INITIAL,
            snapshot(tier, space, address),
        );
        println!(
            "| {label} | `{}` | `{}` |",
            short(
                &request_plan
                    .fingerprint()
                    .identity()
                    .expect("a hashable fingerprint")
            ),
            short(
                &request_plan
                    .snapshot()
                    .expect("a request-scoped plan")
                    .identity()
                    .expect("a hashable snapshot")
            ),
        );
    }
    println!();

    println!("## Change classification, for every pair of variants");
    println!();
    println!("| from | to | differing dimensions | consequence of each |");
    println!("|---|---|---|---|");
    for (left_name, left) in &rows {
        for (right_name, right) in &rows {
            if left_name >= right_name {
                continue;
            }
            let left_variant = left
                .plan
                .executable(PlanEpoch::INITIAL)
                .expect("the published epoch");
            let right_variant = right
                .plan
                .executable(PlanEpoch::INITIAL)
                .expect("the published epoch");
            // A pair can differ in more than one dimension, and reporting only the first says less
            // than the classification knows. Every dimension that differs is listed; a dimension
            // that does not differ produces a refusal from the constructor and is skipped.
            let mut changes = Vec::new();
            if let Ok(change) =
                PlanChange::shape_class(left.plan.shape_class_key(), right.plan.shape_class_key())
            {
                changes.push(change);
            }
            if let Ok(change) = PlanChange::placement(
                left_variant.placement().clone(),
                right_variant.placement().clone(),
            ) {
                changes.push(change);
            }
            if let Ok(change) = PlanChange::partitioning(
                left_variant.partitioning().clone(),
                right_variant.partitioning().clone(),
            ) {
                changes.push(change);
            }
            if let Ok(change) = PlanChange::transfer_topology(
                left_variant.transfers().clone(),
                right_variant.transfers().clone(),
            ) {
                changes.push(change);
            }
            if let Ok(change) = PlanChange::variant(
                left.plan.variant_identity().expect("hashable"),
                right.plan.variant_identity().expect("hashable"),
            ) {
                changes.push(change);
            }
            let dimensions: Vec<String> = changes
                .iter()
                .map(|change| change.kind().to_string())
                .collect();
            let consequences: Vec<String> = changes
                .iter()
                .map(|change| format!("{:?}", classify(change)))
                .collect();
            println!(
                "| {left_name} | {right_name} | {} | {} |",
                dimensions.join(", "),
                consequences.join(", ")
            );
        }
    }
    println!();

    println!("## Batch composition and exact relocation, for contrast");
    println!();
    println!("| change | consequence |");
    println!("|---|---|");
    let batch = PlanChange::batch_composition(
        tenta_plan::BatchComposition::new(8, BTreeSet::from([0, 1])).expect("within the batch"),
        tenta_plan::BatchComposition::new(8, BTreeSet::from([0, 1, 2])).expect("within the batch"),
    )
    .expect("two compositions");
    println!("| batch-composition | {:?} |", classify(&batch));
    let _ = plan_constraint().expect("a constraint");
    let from = snapshot(StateTierKind::DeviceLocal, 1, 0x1000);
    let to = snapshot(StateTierKind::HostPinned, 1, 0x1000);
    let relocation = ExactStateRelocation::new(
        base_plan,
        PlanEpoch::INITIAL,
        from.residencies()
            .get(&StateSlot::new(1))
            .expect("one slot")
            .clone(),
        to.residencies()
            .get(&StateSlot::new(1))
            .expect("one slot")
            .clone(),
    )
    .expect("inside the constraint and exact");
    println!(
        "| exact-state-relocation (tier only) | {:?} |",
        classify(&PlanChange::exact_state_relocation(relocation))
    );
    // A move that changes what the bytes mean is not one of these at all.
    let transcoded = snapshot_with_profile(StateTierKind::DeviceLocal, 1, 0x1000, "kv-at-rest");
    let refused = ExactStateRelocation::new(
        base_plan,
        PlanEpoch::INITIAL,
        from.residencies()
            .get(&StateSlot::new(1))
            .expect("one slot")
            .clone(),
        transcoded
            .residencies()
            .get(&StateSlot::new(1))
            .expect("one slot")
            .clone(),
    )
    .expect_err("a profile change is a transcode");
    println!("| encoding-profile change disguised as a relocation | refused: {refused} |");
    println!();

    println!("## Cache");
    println!();
    let mut cache = PlanCache::new();
    let mut keys = BTreeSet::new();
    for (name, compiled) in &rows {
        let key = ShapeClassScopeKey::of(&compiled.plan).expect("a key");
        let entry = VariantKey::of(&compiled.plan).expect("a key");
        keys.insert((key.clone(), entry.clone()));
        cache
            .store_shape_class(&key, compiled.plan.clone())
            .expect("shape class scope");
        println!(
            "- `{name}` -> shape-class entries under its key: {}",
            cache.shape_class_entries(&key)
        );
    }
    println!();
    println!(
        "Distinct (scope key, variant key) pairs for {} variants: {}.",
        rows.len(),
        keys.len()
    );

    let request_plan = ExecutionPlan::request_scoped(
        base_variant,
        PlanEpoch::INITIAL,
        snapshot(StateTierKind::DeviceLocal, 1, 0x1000),
    );
    let refusal = cache
        .store_model(&ModelScopeKey::of(&request_plan), request_plan)
        .expect_err("a request-scoped plan is not persistable");
    println!();
    println!("Storing the request-scoped plan in the model cache: refused with `{refusal}`.");
}
