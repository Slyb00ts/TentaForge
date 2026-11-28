// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria as tests, plus the structural checks that read this
//              crate's own source.
// Example: cargo test -p tenta-state
// =============================================================================

use super::backend::{
    CheckpointPoint, StateAbiVersion, StateAppend, StateBackendCapabilities, StateBindingRequest,
    StateImport, StateRepresentationBackend, StateRepresentationHandle, StateRepresentationSpec,
};
use super::binding::{
    BindingAssociationHolder, BoundState, MAX_BINDING_ASSOCIATIONS, RequestSlotProjection,
    StateAssociationClaim, map_plan_state_kind,
};
use super::encoding::lineage::NumericalLineage;
use super::error::{BackendOperation, MigrationPhase, StateRefusal, VerificationSubject};
use super::fixture::InMemoryStateBackend;
use super::handle::LogicalStateHandle;
use super::harness::{PUBLICATION_RACE_ITERATIONS, PUBLICATION_RACE_THREADS, publication_race};
use super::identity::{ModelVersionId, SecurityScopeId, StateId, StateRange, StateTypeId};
use super::kind::{RegisteredSemantic, StateKind};
use super::migration::{Migration, MigrationOutcome, MigrationVerification, SourceReleasePolicy};
use super::publisher::{InMemoryVersionStore, PublicationRecord};
use super::representation::{RepresentationDescription, RepresentationRegistry, StateLayout};
use super::runtime::{StateCreation, StateRuntime};
use super::transcode::{
    ResolvedTranscodeExactness, StateEncodingNode, StateTranscodeEdge, StateTranscodeGraph,
    TranscodeEdgeKind,
};
use super::window::{CompressionSpec, ContextWindowPolicy, LayerWindowPolicies, WindowShift};
use std::collections::BTreeSet;
use std::sync::Arc;
use tenta_core_types::{ContentHash, RequestId, SchemaId, StateVersion, TenantId};
use tenta_device::state::StateEncodingProfilePattern;
use tenta_device::state::{StateEncodingPhase, StateLayoutClass};
use tenta_ir::{StateKind as PlanStateKind, StateSlot};
use tenta_memory::{EventId, RepresentationGeneration, RepresentationId};
use tenta_plan::constraint::{StateEncodingProfileRef, StateRepresentationConstraint};
use tenta_quant::ErrorTolerance;
use tenta_tensor::AccessMode;

// ---- helpers ------------------------------------------------------------------------------------

fn tenant() -> TenantId {
    TenantId::new(7).expect("nonzero tenant")
}

fn scope() -> SecurityScopeId {
    SecurityScopeId::new(11).expect("nonzero scope")
}

fn request() -> RequestId {
    RequestId::new(3).expect("nonzero request")
}

fn model() -> ModelVersionId {
    ModelVersionId::new(5).expect("nonzero model")
}

fn window() -> LayerWindowPolicies {
    LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 4).expect("a window")
}

fn creation(kind: StateKind) -> StateCreation {
    StateCreation {
        tenant: tenant(),
        security_scope: scope(),
        model: model(),
        request: request(),
        kind,
        window: window(),
    }
}

fn runtime() -> (Arc<StateRuntime>, Arc<InMemoryVersionStore>) {
    let publisher = Arc::new(InMemoryVersionStore::new());
    (Arc::new(StateRuntime::new(publisher.clone())), publisher)
}

fn layout() -> StateLayout {
    StateLayout::new(StateLayoutClass::Paged, 16).expect("a layout")
}

fn spec() -> StateRepresentationSpec {
    StateRepresentationSpec::new(
        layout(),
        exact_root(),
        StateEncodingPhase::InUse,
        exact_lineage_root(),
    )
}

/// The Merkle root of an empty encoding map, which is what an exact representation carries.
fn exact_root() -> ContentHash {
    NumericalLineage::exact()
        .root()
        .expect("a root")
        .hash()
        .clone()
}

fn exact_lineage_root() -> super::encoding::lineage::NumericalLineageRoot {
    NumericalLineage::exact().root().expect("a root")
}

fn hash(label: &str) -> ContentHash {
    let domain = SchemaId::new("state-test", 1).expect("a schema");
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    ContentHash::new(domain, digest)
}

fn association_constraint_for(kind: PlanStateKind) -> StateRepresentationConstraint {
    StateRepresentationConstraint::new(
        StateSlot::new(1),
        kind,
        AccessMode::ReadWrite,
        BTreeSet::from([StateEncodingProfileRef::new(
            StateEncodingProfilePattern::new("kv", 1).expect("canonical profile"),
            hash("profile-body"),
            StateEncodingProfilePattern::new("schema", 1).expect("canonical schema"),
            hash("schema-body"),
        )]),
        BTreeSet::from([StateLayoutClass::Paged]),
        BTreeSet::from([StateEncodingPhase::InUse]),
        ErrorTolerance::Exact,
    )
    .expect("a valid association constraint")
}

fn association_constraint() -> StateRepresentationConstraint {
    association_constraint_for(PlanStateKind::KvCache)
}

fn confirmed_association() -> (Arc<BindingAssociationHolder>, StateAssociationClaim) {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let receipt = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("reservation");
    let claim = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    let prepared = runtime
        .confirm_binding_associations(
            vec![receipt],
            std::slice::from_ref(&claim),
            tenta_core_types::BindingGeneration::initial(),
        )
        .expect("confirmation");
    (runtime.association_holder(prepared).expect("holder"), claim)
}

#[test]
fn association_maps_every_plan_state_kind_and_refuses_an_unmapped_state() {
    for (plan_kind, state_kind) in [
        (PlanStateKind::KvCache, StateKind::KvCache),
        (PlanStateKind::Convolution, StateKind::ConvolutionState),
        (PlanStateKind::Recurrent, StateKind::RecurrentState),
    ] {
        assert_eq!(map_plan_state_kind(plan_kind), Ok(state_kind));
        let (runtime, _) = runtime();
        let handle = runtime.create(creation(state_kind)).expect("state");
        runtime
            .prepare_binding_association(&handle, &association_constraint_for(plan_kind))
            .expect("the explicit state-kind mapping");
    }

    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::SsmState))
        .expect("an actual state kind without a plan mapping");
    assert!(matches!(
        runtime.prepare_binding_association(
            &handle,
            &association_constraint_for(PlanStateKind::KvCache)
        ),
        Err(StateRefusal::AssociationClaimMismatch)
    ));
}

#[test]
fn exact_coverage_refuses_each_mutated_identity_field() {
    let (holder, baseline) = confirmed_association();
    let identity = association_constraint()
        .canonical_identity()
        .expect("constraint identity");
    let generation = tenta_core_types::BindingGeneration::initial();
    let variants = [
        StateAssociationClaim::new(
            RequestSlotProjection::new(1, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 1),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(2),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(2).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            RequestId::new(4).expect("request"),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            TenantId::new(8).expect("tenant"),
            scope(),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            SecurityScopeId::new(12).expect("scope"),
            AccessMode::ReadWrite,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadOnly,
            identity.clone(),
        ),
        StateAssociationClaim::new(
            RequestSlotProjection::new(0, 0),
            StateSlot::new(1),
            StateId::new(1).expect("state"),
            request(),
            tenant(),
            scope(),
            AccessMode::ReadWrite,
            hash("different-constraint"),
        ),
    ];
    for variant in variants {
        assert!(matches!(
            holder.verify_exact_coverage(generation, std::slice::from_ref(&variant)),
            Err(StateRefusal::AssociationClaimMismatch)
        ));
    }
    assert!(matches!(
        holder.verify_exact_coverage(
            tenta_core_types::BindingGeneration::from_raw(2),
            std::slice::from_ref(&baseline)
        ),
        Err(StateRefusal::AssociationGenerationMismatch { .. })
    ));
    assert!(matches!(
        holder.verify_exact_coverage(generation, &[]),
        Err(StateRefusal::AssociationClaimMismatch)
    ));
    assert!(matches!(
        holder.verify_exact_coverage(generation, &[baseline.clone(), baseline]),
        Err(StateRefusal::AssociationClaimMismatch)
    ));
}

#[test]
fn owner_backed_empty_association_set_checks_generation() {
    let (runtime, _) = runtime();
    let prepared = runtime
        .confirm_binding_associations(
            Vec::new(),
            &[],
            tenta_core_types::BindingGeneration::initial(),
        )
        .expect("an empty owner-backed set");
    let holder = runtime.association_holder(prepared).expect("holder");
    holder
        .verify_exact_coverage(tenta_core_types::BindingGeneration::initial(), &[])
        .expect("the stored generation");
    assert!(matches!(
        holder.verify_exact_coverage(tenta_core_types::BindingGeneration::from_raw(2), &[]),
        Err(StateRefusal::AssociationGenerationMismatch { .. })
    ));
    BindingAssociationHolder::empty()
        .verify_exact_coverage(tenta_core_types::BindingGeneration::from_raw(2), &[])
        .expect("stateless empty holder");
}

#[test]
fn association_receipt_drop_reclaims_reserved_capacity() {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let constraint = association_constraint();

    let mut held = Vec::new();
    for _ in 0..MAX_BINDING_ASSOCIATIONS {
        held.push(
            runtime
                .prepare_binding_association(&handle, &constraint)
                .expect("a reservation"),
        );
    }
    assert!(matches!(
        runtime.prepare_binding_association(&handle, &constraint),
        Err(StateRefusal::AssociationLimitExceeded { .. })
    ));
    drop(held);
    runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("the capacity was reclaimed");
}

#[test]
fn failed_association_confirmation_reclaims_every_receipt() {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let first = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("first reservation");
    let second = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("second reservation");
    let valid = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity.clone(),
    );
    let invalid = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        RequestId::new(4).expect("request"),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    assert!(
        runtime
            .confirm_binding_associations(
                vec![first, second],
                &[valid, invalid],
                tenta_core_types::BindingGeneration::initial(),
            )
            .is_err()
    );

    let mut held = Vec::new();
    for _ in 0..MAX_BINDING_ASSOCIATIONS {
        held.push(
            runtime
                .prepare_binding_association(&handle, &constraint)
                .expect("a reclaimed reservation"),
        );
    }
    assert!(matches!(
        runtime.prepare_binding_association(&handle, &constraint),
        Err(StateRefusal::AssociationLimitExceeded { .. })
    ));
    drop(held);
    runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("the failed batch did not retain reservations");
}

#[test]
fn confirmation_rechecks_the_live_state_after_preparation() {
    let (runtime, backend, handle, representation) = prepared();
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let receipt = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("reservation");
    let writer = runtime.open_writer(handle.id()).expect("writer");
    runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1, 2, 3]).expect("append"),
        )
        .expect("the live state changed");
    let claim = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    assert_eq!(
        runtime
            .confirm_binding_associations(
                vec![receipt],
                std::slice::from_ref(&claim),
                tenta_core_types::BindingGeneration::initial(),
            )
            .map(|_| ()),
        Err(StateRefusal::AssociationClaimMismatch)
    );
}

#[test]
fn dead_weak_owner_rejects_handle_provenance() {
    let (dead_runtime, _) = runtime();
    let handle = dead_runtime
        .create(creation(StateKind::KvCache))
        .expect("state");
    let owner = handle.owner.clone();
    let (other_runtime, _) = runtime();
    drop(dead_runtime);
    assert!(owner.upgrade().is_none());
    assert!(handle.owner.upgrade().is_none());
    assert!(matches!(
        other_runtime.prepare_binding_association(&handle, &association_constraint()),
        Err(StateRefusal::AssociationOwnerGone)
    ));
}

#[test]
fn association_holder_abandon_requires_unique_arc_and_releases_records() {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let receipt = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("reservation");
    let claim = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    let prepared = runtime
        .confirm_binding_associations(
            vec![receipt],
            std::slice::from_ref(&claim),
            tenta_core_types::BindingGeneration::initial(),
        )
        .expect("confirmation");
    let holder = runtime.association_holder(prepared).expect("holder");
    assert_eq!(
        BindingAssociationHolder::abandon(Arc::clone(&holder)),
        Err(StateRefusal::AssociationOwnerShared)
    );
    holder
        .verify_exact_coverage(
            tenta_core_types::BindingGeneration::initial(),
            std::slice::from_ref(&claim),
        )
        .expect("shared abandon keeps the record live");
    BindingAssociationHolder::abandon(holder).expect("unique abandon");
    runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("unique abandon released the record");
}

#[test]
fn association_rejects_equal_fields_from_another_runtime() {
    let (runtime_a, _) = runtime();
    let (runtime_b, _) = runtime();
    let handle = runtime_b
        .create(creation(StateKind::KvCache))
        .expect("state");
    let refusal = runtime_a
        .prepare_binding_association(&handle, &association_constraint())
        .expect_err("a foreign owner");
    assert_eq!(refusal, StateRefusal::AssociationOwnerMismatch);
}

#[test]
fn confirmed_association_retains_owner_until_holder_drop() {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let receipt = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("reservation");
    let claim = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    let prepared = runtime
        .confirm_binding_associations(
            vec![receipt],
            std::slice::from_ref(&claim),
            tenta_core_types::BindingGeneration::initial(),
        )
        .expect("confirmation");
    let holder = runtime.association_holder(prepared).expect("holder");
    drop(runtime);
    holder
        .verify_exact_coverage(
            tenta_core_types::BindingGeneration::initial(),
            std::slice::from_ref(&claim),
        )
        .expect("the holder retains the state owner");
    assert!(
        holder
            .verify_exact_coverage(
                tenta_core_types::BindingGeneration::from_raw(2),
                std::slice::from_ref(&claim),
            )
            .is_err()
    );
}

#[test]
fn last_association_holder_release_drops_the_runtime_owner() {
    let (runtime, _) = runtime();
    let handle = runtime.create(creation(StateKind::KvCache)).expect("state");
    let owner = handle.owner.clone();
    let constraint = association_constraint();
    let identity = constraint
        .canonical_identity()
        .expect("constraint identity");
    let receipt = runtime
        .prepare_binding_association(&handle, &constraint)
        .expect("reservation");
    let claim = StateAssociationClaim::new(
        RequestSlotProjection::new(0, 0),
        constraint.slot(),
        handle.id(),
        handle.request(),
        handle.tenant(),
        handle.security_scope(),
        AccessMode::ReadWrite,
        identity,
    );
    let prepared = runtime
        .confirm_binding_associations(
            vec![receipt],
            std::slice::from_ref(&claim),
            tenta_core_types::BindingGeneration::initial(),
        )
        .expect("confirmation");
    let holder = runtime.association_holder(prepared).expect("holder");
    drop(runtime);
    assert!(owner.upgrade().is_some(), "the holder retains its owner");
    drop(holder);
    assert!(
        owner.upgrade().is_none(),
        "the last holder released its owner"
    );
}

fn backend() -> InMemoryStateBackend {
    InMemoryStateBackend::complete().expect("a complete backend")
}

/// A state with a representation, ready to be appended to.
fn prepared() -> (
    Arc<StateRuntime>,
    InMemoryStateBackend,
    LogicalStateHandle,
    StateRepresentationHandle,
) {
    let (runtime, _) = runtime();
    let backend = backend();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    (runtime, backend, handle, representation)
}

// ---- ownership ----------------------------------------------------------------------------------

#[test]
fn backend_cannot_publish_version() {
    // Structural, and deliberately about the *signatures*: the property is "no path through this
    // trait produces a published version or a logical handle", and a value test can only show that
    // the paths which exist did not. A method added to the trait passes this test only if its
    // return type still does not name either.
    let source = include_str!("backend.rs");
    let trait_body = source
        .split_once("pub trait StateRepresentationBackend: Send + Sync {")
        .expect("the trait is here")
        .1
        .split_once("\n}")
        .expect("the trait ends")
        .0;

    // Return types only: `expected_version` is an *argument* of `append`, which is the whole point
    // — a backend is told the version and never chooses one.
    for signature in trait_body.split("fn ").skip(1) {
        let returns = signature
            .split_once("->")
            .map(|(_, tail)| tail.split(';').next().unwrap_or(""))
            .unwrap_or("");
        assert!(
            !returns.contains("StateVersion"),
            "a backend method returns a version: {returns}"
        );
        assert!(
            !returns.contains("LogicalStateHandle"),
            "a backend method returns a logical handle: {returns}"
        );
        assert!(
            !returns.contains("PublicationRecord"),
            "a backend method returns a publication record: {returns}"
        );
    }

    // And the module cannot publish even if it wanted to: nothing in it names the publisher.
    assert!(!source.contains("VersionPublisher"));
    assert!(!source.contains("compare_and_publish"));

    // The other half of the rule: exactly one function in this crate publishes, and it is the
    // runtime's. The sweep walks the crate's source directory rather than a list of file names,
    // because a list is a second place that has to agree with the tree and this crate has grown two
    // whole module trees since the list was written. A publication added to `encoding/` or
    // `tiering/` has to fail this.
    //
    // Both record-writing methods of the publisher are covered. `compare_and_maintain` is the
    // second one: it writes a `PublicationRecord` into the store exactly as `compare_and_publish`
    // does, and a rule that only names the first is a rule with a door beside it.
    // The call, not the mention: a doc link is not a publication, so the sweep looks for the call
    // form. `publisher.rs` is where the two methods are declared and implemented — it is the store
    // being asked, not a caller — so it is the one file the rule is not about.
    for (name, text) in library_sources() {
        if name == "runtime.rs" || name == "publisher.rs" {
            continue;
        }
        for method in [".compare_and_publish(", ".compare_and_maintain("] {
            assert!(
                !text.contains(method),
                "{name} calls the publisher's {method} directly"
            );
        }
    }
    let runtime_source = include_str!("runtime.rs");
    assert_eq!(
        runtime_source.matches(".compare_and_publish(").count(),
        1,
        "the runtime publishes in more than one place"
    );
    // `compare_and_maintain` writes a record too, so it is under the same rule. It has two callers
    // and both are named: `publish_exact_transcode` republishes an exact re-encoding under the same
    // version, and `activate_transition` makes a prepared lossy transition visible. Neither moves
    // the logical version; both are still publications and both are here.
    assert_eq!(
        runtime_source.matches(".compare_and_maintain(").count(),
        2,
        "the runtime maintains a numerical generation somewhere new"
    );
}

/// Every library source file of this crate, as `(file name, contents)`, read from the directory.
///
/// A test that has to know which files exist is a test that stops covering the crate the day a file
/// is added. This walks `src/` instead, and the only things it leaves out are the three test
/// modules and `lib.rs`, whose doc examples are prose rather than library code.
/// One source file with its comments removed.
///
/// The sweeps below search for *code*, and a module that documents a rule says the name of the
/// thing the rule forbids. `lib.rs` used to be skipped by name for exactly that reason — a
/// `todo!()` inside a `compile_fail` doc example — which left the whole file outside both sweeps.
/// A skip list is the same defect `library_sources` was written to remove, one file smaller.
pub(crate) fn code_only(source: &str) -> String {
    let mut code = String::with_capacity(source.len());
    for line in source.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("//") {
            continue;
        }
        let without_trailing = line.split("//").next().unwrap_or("");
        code.push_str(without_trailing);
        code.push('\n');
    }
    code
}

pub(crate) fn library_sources() -> Vec<(String, String)> {
    fn walk(directory: &std::path::Path, into: &mut Vec<(String, String)>) {
        let entries = std::fs::read_dir(directory).expect("the crate's source directory");
        for entry in entries {
            let path = entry.expect("a directory entry").path();
            if path.is_dir() {
                walk(&path, into);
                continue;
            }
            if path.extension().and_then(|value| value.to_str()) != Some("rs") {
                continue;
            }
            let name = path
                .file_name()
                .and_then(|value| value.to_str())
                .unwrap_or_default()
                .to_owned();
            if matches!(
                name.as_str(),
                "tests.rs" | "encoding_tests.rs" | "tiering_tests.rs"
            ) {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("a source file");
            into.push((name, text));
        }
    }

    let mut sources = Vec::new();
    walk(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .as_path(),
        &mut sources,
    );
    assert!(
        sources.len() >= 20,
        "the source walk found {} files, which is fewer than this crate has",
        sources.len()
    );
    sources
}

#[test]
fn unknown_state_kind_is_error() {
    let (runtime, publisher) = runtime();
    let unregistered = StateTypeId::new(42).expect("a type id");

    // Refused, and refused before anything exists: the publisher has no record afterwards.
    assert_eq!(
        runtime
            .create(creation(StateKind::Custom(unregistered)))
            .map(|_| ()),
        Err(StateRefusal::UnregisteredSemantic { id: unregistered })
    );
    assert_eq!(publisher.len(), Ok(0), "a refused state was still created");

    // Registered, and then it exists.
    runtime
        .register_semantic(
            RegisteredSemantic::new(unregistered, "vendor-window-state", 1).expect("a semantic"),
        )
        .expect("registered");
    let handle = runtime
        .create(creation(StateKind::Custom(unregistered)))
        .expect("created");
    assert_eq!(handle.kind(), StateKind::Custom(unregistered));
    assert_eq!(publisher.len(), Ok(1));

    // A name outside the charset is not a name.
    assert_eq!(
        RegisteredSemantic::new(unregistered, "two words", 1).map(|_| ()),
        Err(StateRefusal::MalformedSemanticName)
    );
    // And a second registration of one identity is refused rather than replacing the first.
    assert!(matches!(
        runtime.register_semantic(
            RegisteredSemantic::new(unregistered, "another-meaning", 2).expect("a semantic")
        ),
        Err(StateRefusal::DuplicateSemantic { .. })
    ));
}

#[test]
fn cross_scope_resolution_is_rejected() {
    let (runtime, _) = runtime();
    let backend = backend();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let event = EventId::new(1).expect("an event");

    // Another tenant.
    let other_tenant = TenantId::new(8).expect("nonzero tenant");
    assert!(matches!(
        runtime.resolve(&handle, other_tenant, scope(), representation.id(), event),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));

    // Same tenant, another scope — the case a tenant check alone would let through.
    let other_scope = SecurityScopeId::new(12).expect("nonzero scope");
    assert!(matches!(
        runtime.resolve(&handle, tenant(), other_scope, representation.id(), event),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));

    // Its own scope resolves.
    assert!(
        runtime
            .resolve(&handle, tenant(), scope(), representation.id(), event)
            .is_ok()
    );

    // And a binding cannot be made across the scope either, so the check is not only at resolution.
    assert!(matches!(
        BoundState::bind(handle.clone(), other_tenant, scope(), representation.id()),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
}

#[test]
fn a_foreign_tenant_cannot_fence_or_release() {
    // Resolution and binding are not the only doors. Every control operation that used to take a
    // bare `StateId` was reachable by anyone who could construct one from a `u64`, and fencing
    // another tenant's writer locks that tenant out of its own state without touching its data.
    let (runtime, backend, handle, representation) = prepared();
    let other_tenant = TenantId::new(8).expect("nonzero tenant");
    let other_scope = SecurityScopeId::new(12).expect("nonzero scope");
    let writer = runtime.open_writer(handle.id()).expect("a writer");

    assert!(matches!(
        runtime.fence_writer(&handle, other_tenant, scope()),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
    assert!(matches!(
        runtime.fence_writer(&handle, tenant(), other_scope),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
    assert!(matches!(
        runtime.relocate(
            &handle,
            other_tenant,
            scope(),
            representation.id(),
            Vec::new()
        ),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
    assert!(matches!(
        runtime.release_representation(
            &backend,
            &handle,
            other_tenant,
            scope(),
            representation.clone()
        ),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
    assert!(matches!(
        runtime.release_writer(&handle, other_tenant, scope(), &writer),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));

    // The owner's writer is untouched by any of it: its epoch is still the live one.
    runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1, 2, 3, 4]).expect("an append"),
        )
        .expect("the owner still writes");
}

#[test]
fn single_writer_is_one_writer() {
    // Chapter 17.2 step four names three conditions on a write and the middle one — an *active
    // single-writer lease* — is the one with no witness until here. Both halves of it are refused
    // by name: a second lease on the same state, and a lease taken for a different state.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");

    match runtime.open_writer(handle.id()) {
        Err(StateRefusal::WriterAlreadyLeased { holder }) => {
            assert_eq!(holder, writer.epoch(), "the refusal names the live holder");
        }
        other => panic!("a second writer answered {other:?}"),
    }

    // A writer lease of another state does not write this one, even though it is live for its own.
    let other = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let foreign = runtime.open_writer(other.id()).expect("a writer");
    assert_eq!(
        runtime.append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &foreign,
            StateAppend::new(4, vec![1, 2, 3, 4]).expect("an append"),
        ),
        Err(StateRefusal::WriterLeaseNotActive)
    );

    // The writer can hand the lease back, and then the state has a writer to take again.
    runtime
        .release_writer(&handle, tenant(), scope(), &writer)
        .expect("released");
    assert_eq!(
        runtime.writer_epoch(handle.id()).expect("asked"),
        None,
        "a released writer lease is not a live one"
    );
    let again = runtime.open_writer(handle.id()).expect("a writer");
    assert_ne!(again.epoch(), writer.epoch(), "the epoch moves on");
    // And the released lease no longer passes the check `append` makes.
    assert!(matches!(
        runtime.append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1, 2, 3, 4]).expect("an append"),
        ),
        Err(StateRefusal::FencedWriter { .. })
    ));
}

// ---- versions -----------------------------------------------------------------------------------

#[test]
fn append_rejects_stale_version() {
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");

    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1, 2, 3]).expect("an append"),
        )
        .expect("appended");
    assert_eq!(handle.version(), StateVersion::from_raw(1));

    // One version behind, which is the case that matters: it is what a caller that missed exactly
    // one publication holds.
    match runtime.append(
        &backend,
        &handle,
        &representation,
        StateVersion::initial(),
        &writer,
        StateAppend::new(4, vec![4]).expect("an append"),
    ) {
        Err(StateRefusal::StaleVersion {
            expected,
            published,
        }) => {
            assert_eq!(expected, StateVersion::initial());
            assert_eq!(published, StateVersion::from_raw(1));
        }
        other => panic!("a stale append was accepted: {other:?}"),
    }

    // Nothing moved: the refusal is not a write that reconciles itself.
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        StateVersion::from_raw(1)
    );
}

#[test]
fn the_backend_is_told_the_version_and_the_epoch_it_writes_against() {
    // The other side of `backend_cannot_publish_version`. That test proves no backend method
    // *returns* a version; this one proves the two arguments that carry one *arrive*. They were
    // being discarded in the reference backend with `let _ = (expected_version, writer_lease);`,
    // so nothing in the tree distinguished a runtime that resolved the right version and epoch
    // from one that passed anything at all.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    assert_eq!(
        backend
            .append_witness(representation.id())
            .expect("a witness"),
        None,
        "a representation nobody has appended to has no witness"
    );

    let published = runtime.published(handle.id()).expect("published");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            published,
            &writer,
            StateAppend::new(4, vec![1, 2, 3]).expect("an append"),
        )
        .expect("appended");

    let witness = backend
        .append_witness(representation.id())
        .expect("a witness")
        .expect("the backend was appended to");
    assert_eq!(
        witness.expected_version, published,
        "the backend was handed a version other than the one the runtime resolved"
    );
    assert_eq!(
        witness.writer_epoch,
        writer.epoch(),
        "the backend was handed an epoch other than the writer lease's"
    );
    // And the version the backend was told is the one *before* the publication, not the one after:
    // a backend told the successor would be a backend choosing.
    assert_ne!(witness.expected_version, handle.version());
}

#[test]
fn append_rejects_fenced_writer_epoch() {
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let published = runtime.published(handle.id()).expect("published");

    // The writer is fenced. Its `expected_version` is still exactly right — that is the point.
    let next_epoch = runtime
        .fence_writer(&handle, tenant(), scope())
        .expect("fenced");
    assert_ne!(next_epoch, writer.epoch());

    match runtime.append(
        &backend,
        &handle,
        &representation,
        published,
        &writer,
        StateAppend::new(4, vec![9]).expect("an append"),
    ) {
        Err(StateRefusal::FencedWriter { held, current }) => {
            assert_eq!(held, writer.epoch());
            assert_eq!(current, next_epoch);
        }
        other => panic!("a fenced writer wrote: {other:?}"),
    }
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        published,
        "a fenced writer moved the version"
    );
}

/// A backend that fences the state's writer from inside the staging phase of an append.
///
/// This is the seam the race needs, and it is deterministic because it *is* the control flow:
/// `StateRuntime::append` checks the writer epoch under the runtime lock, drops the lock, calls
/// this method, and only then publishes. Fencing here puts the ownership change exactly in the
/// window between the check and the publication, on one thread, with no sleeping and no retry loop.
/// A two-thread version of this test would be the same interleaving reached by luck.
///
/// It fences **once**. The second append a test makes through this backend is the one the new
/// owner makes, and a seam that fenced again would fence the owner it just handed the state to.
struct FencesTheWriterDuringAppend {
    inner: InMemoryStateBackend,
    runtime: Arc<StateRuntime>,
    handle: LogicalStateHandle,
    installed: std::sync::Mutex<Option<tenta_core_types::WriterEpoch>>,
}

impl FencesTheWriterDuringAppend {
    fn new(runtime: Arc<StateRuntime>, handle: LogicalStateHandle) -> Self {
        Self {
            inner: backend(),
            runtime,
            handle,
            installed: std::sync::Mutex::new(None),
        }
    }

    /// The epoch the fence installed, once `append` has been through here.
    fn installed_epoch(&self) -> Option<tenta_core_types::WriterEpoch> {
        *self.installed.lock().expect("the fixture lock")
    }
}

impl StateRepresentationBackend for FencesTheWriterDuringAppend {
    fn capabilities(&self) -> &StateBackendCapabilities {
        self.inner.capabilities()
    }

    fn materialize(
        &self,
        logical: &LogicalStateHandle,
        spec: &StateRepresentationSpec,
    ) -> super::error::StateResult<StateRepresentationHandle> {
        self.inner.materialize(logical, spec)
    }

    fn bind(
        &self,
        representation: &StateRepresentationHandle,
        request: &StateBindingRequest,
    ) -> super::error::StateResult<super::backend::StateBinding> {
        self.inner.bind(representation, request)
    }

    /// Delegated like every other capability of this fixture: it fences the writer during `append`
    /// and has no opinion about a representation the runtime refused to adopt.
    fn discard_representation(&self, representation: StateRepresentationHandle) {
        self.inner.discard_representation(representation);
    }

    fn fork_representation(
        &self,
        source: &StateRepresentationHandle,
        child: &LogicalStateHandle,
    ) -> super::error::StateResult<StateRepresentationHandle> {
        self.inner.fork_representation(source, child)
    }

    fn stage_append(
        &self,
        representation: &StateRepresentationHandle,
        expected_version: StateVersion,
        writer_lease: &super::lease::StateWriterLease,
        append: StateAppend,
    ) -> super::error::StateResult<super::backend::RepresentationUpdateTicket> {
        // The physical write happens outside every lock, and this is where the ownership change
        // lands. The caller's `expected_version` is untouched by it — a fence publishes nothing —
        // so the version compare that follows will still say yes.
        {
            let mut installed = self.installed.lock().expect("the fixture lock");
            if installed.is_none() {
                *installed = Some(self.runtime.fence_writer(&self.handle, tenant(), scope())?);
            }
        }
        self.inner
            .stage_append(representation, expected_version, writer_lease, append)
    }

    fn commit_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &super::backend::RepresentationUpdateTicket,
    ) -> super::error::StateResult<()> {
        self.inner.commit_append(representation, ticket)
    }

    fn discard_append(
        &self,
        representation: &StateRepresentationHandle,
        ticket: &super::backend::RepresentationUpdateTicket,
    ) {
        self.inner.discard_append(representation, ticket);
    }

    fn checkpoint_representation(
        &self,
        representation: &StateRepresentationHandle,
        point: CheckpointPoint,
    ) -> super::error::StateResult<super::backend::RepresentationCheckpoint> {
        self.inner.checkpoint_representation(representation, point)
    }

    fn export_representation(
        &self,
        representation: &StateRepresentationHandle,
        target: StateAbiVersion,
    ) -> super::error::StateResult<super::backend::StateExportTicket> {
        self.inner.export_representation(representation, target)
    }

    fn import_into(
        &self,
        logical: &LogicalStateHandle,
        source: StateImport,
    ) -> super::error::StateResult<StateRepresentationHandle> {
        self.inner.import_into(logical, source)
    }

    fn release_representation(
        &self,
        representation: StateRepresentationHandle,
    ) -> super::error::StateResult<super::backend::ReleaseTicket> {
        self.inner.release_representation(representation)
    }
}

#[test]
fn a_writer_fenced_after_its_check_cannot_publish() {
    // The regression the critic panel confirmed. `append` used to check the writer epoch inside one
    // lock scope, release the lock, run the physical write, and then publish through a
    // compare-and-swap that compared **versions only**. A fence landing in that window installed a
    // new epoch without publishing anything, so the fenced writer's `expected_version` was still
    // current and its publication won.
    //
    // The backend below performs the fence in exactly that window, so the interleaving is reached
    // by construction rather than by racing threads.
    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let backend = FencesTheWriterDuringAppend::new(Arc::clone(&runtime), handle.clone());
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let published = runtime.published(handle.id()).expect("published");

    let answer = runtime.append(
        &backend,
        &handle,
        &representation,
        published,
        &writer,
        StateAppend::new(4, vec![7]).expect("an append"),
    );

    let installed = backend
        .installed_epoch()
        .expect("the seam fenced the writer");
    assert_ne!(
        installed,
        writer.epoch(),
        "the fence did not install a new epoch, so the window was never opened"
    );
    match answer {
        Err(StateRefusal::FencedWriter { held, current }) => {
            assert_eq!(held, writer.epoch());
            assert_eq!(current, installed);
        }
        other => panic!("a writer fenced mid-append published: {other:?}"),
    }
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        published,
        "a writer fenced mid-append moved the version"
    );
    assert_eq!(
        runtime
            .published_record(handle.id())
            .expect("record")
            .writer(),
        tenta_core_types::WriterEpoch::initial(),
        "the published record carries a writer epoch the fenced append installed"
    );
}

#[test]
fn a_writer_fenced_after_its_check_leaves_the_state_writable_by_its_next_owner() {
    // The half of the rule a refusal cannot show on its own, and the reason the criterion above is
    // not the whole criterion. Until round 5 the backend really appended before the second epoch
    // comparison ran; the comparison refused, the `?` carried the refusal out, and nothing put the
    // representation back. It ended one append past the version the runtime held — so the next
    // append, the legal one by the owner the fence had just installed, started at a position the
    // runtime did not expect and was refused with `OutsideRange`, as was every append after it.
    // A fence, whose entire purpose is to hand the state to somebody else, left a state nobody
    // could ever write to.
    //
    // The witness therefore cannot stop at the refusal: it has to be the *next* append, and it has
    // to succeed.
    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let backend = FencesTheWriterDuringAppend::new(Arc::clone(&runtime), handle.clone());
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let published = runtime.published(handle.id()).expect("published");

    match runtime.append(
        &backend,
        &handle,
        &representation,
        published,
        &writer,
        StateAppend::new(4, vec![7]).expect("an append"),
    ) {
        Err(StateRefusal::FencedWriter { held, current }) => {
            assert_eq!(held, writer.epoch());
            assert_ne!(current, writer.epoch());
        }
        other => panic!("a writer fenced mid-append published: {other:?}"),
    }
    let installed = backend
        .installed_epoch()
        .expect("the seam fenced the writer");

    // Nothing of the refused append survives. Not in the bytes — this is the card's `## Scope`
    // sentence about the source, and it holds because the write was staged rather than made ...
    assert!(
        backend
            .inner
            .content_of(representation.id())
            .expect("the representation's bytes")
            .is_empty(),
        "a fenced writer's bytes are part of the representation"
    );
    // ... and not as a reservation nobody will ever collect.
    assert_eq!(
        backend
            .inner
            .staged_append(representation.id())
            .expect("the staging"),
        None,
        "the staging of a refused append was left behind"
    );

    // The owner the fence installed takes the write side. Before `claim_writer` there was no way
    // to: the slot held the new epoch, so `open_writer` refused it as already leased, and the only
    // lease values in existence carried the epoch the fence had retired.
    let next_owner = runtime
        .claim_writer(&handle, tenant(), scope(), installed)
        .expect("the owner the fence installed takes the write side");

    // And it appends. This is the assertion the wedge fails: with a backend that had already moved
    // its end to 4 while the runtime's stayed at 0, this call answered
    // `OutsideRange { position: 4 }`.
    let (moved, ticket) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            published,
            &next_owner,
            StateAppend::new(4, vec![9]).expect("an append"),
        )
        .expect("the new owner cannot append: the fenced writer left the state wedged");

    let next_version = published.successor().expect("a successor");
    assert_eq!(moved.version(), next_version);
    assert_eq!(
        moved.logical_range(),
        StateRange::of(0, 4).expect("a range"),
        "the state gained the new owner's four positions and no others"
    );
    assert_eq!(
        ticket.appended(),
        StateRange::of(0, 4).expect("a range"),
        "the new owner's append started where the runtime expected it"
    );
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        next_version
    );
    // The bytes are the new owner's alone. A rollback that compensated instead of never writing
    // would leave the fenced writer's byte underneath this one.
    assert_eq!(
        backend
            .inner
            .content_of(representation.id())
            .expect("the representation's bytes"),
        vec![9],
        "the fenced writer's bytes are underneath the new owner's"
    );
}

/// A spec that differs from [`spec`] in exactly one field, so it is a different description.
///
/// The phase is the field, because it is the one the registry's key covers and nothing else in the
/// crate treats as interchangeable: two representations of one state at one version differing only
/// in phase are two representations, which is what makes this a *legal* second registration rather
/// than a retry of the refused one.
fn at_rest_spec() -> StateRepresentationSpec {
    StateRepresentationSpec::new(
        layout(),
        exact_root(),
        StateEncodingPhase::AtRest,
        exact_lineage_root(),
    )
}

#[test]
fn a_refused_release_leaves_the_representation_nameable_and_releasable() {
    // Round 5 named this one and left it with an owner. It is the mirror image of the single-phase
    // append: `release_representation` removed the entry from the runtime's own registry **under
    // the lock** and called the backend afterwards, so a backend refusal left a representation that
    // physically existed and that this runtime could no longer name. `relocate` and
    // `release_representation` answered `UnknownRepresentation` about it from then on. A leak costs
    // memory; a leak nothing can address is a wedge.
    //
    // The order is now the opposite of the append's: the registry mutates **after** the backend has
    // confirmed, and what stands in the meantime is a claim that hides the description without
    // removing it.
    let (runtime, _) = runtime();
    let backend = backend().refusing_releases(1);
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    assert_eq!(
        backend.live_representations(),
        Ok(1),
        "the backend holds the representation it materialised"
    );

    let refused = runtime.release_representation(
        &backend,
        &handle,
        tenant(),
        scope(),
        representation.clone(),
    );
    assert_eq!(
        refused.err(),
        Some(StateRefusal::StoreInterrupted { after: 0 }),
        "the backend's own refusal is what comes out of a refused release"
    );
    // The backend did not free it, which is the situation the runtime has to survive rather than
    // the one it may assume away.
    assert_eq!(
        backend.live_representations(),
        Ok(1),
        "the refused release left the representation where it was"
    );

    // The witness, and the assertion the wedge fails: the runtime can still *name* it. A relocate
    // is a registry lookup by representation id, so it answers `UnknownRepresentation` for a
    // description the runtime has forgotten.
    let generation = runtime
        .relocate(&handle, tenant(), scope(), representation.id(), Vec::new())
        .expect("the refused release left a representation nothing can name");
    assert_eq!(
        generation,
        RepresentationGeneration::initial()
            .successor()
            .expect("a successor"),
        "the representation is not just nameable, it is still operable"
    );

    // And the release its owner retries succeeds and frees it. Under the old order this second call
    // answered `UnknownRepresentation` for ever.
    let ticket = runtime
        .release_representation(
            &backend,
            &handle,
            tenant(),
            scope(),
            StateRepresentationHandle::new(
                representation.id(),
                representation.description().clone(),
                generation,
                Vec::new(),
            ),
        )
        .expect("the retried release");
    assert_eq!(ticket.representation(), representation.id());
    assert_eq!(
        backend.live_representations(),
        Ok(0),
        "the retried release freed the representation"
    );

    // Only now is it gone from the registry: the entry is removed after the backend confirmed, not
    // before it was asked.
    assert!(matches!(
        runtime.relocate(&handle, tenant(), scope(), representation.id(), Vec::new()),
        Err(StateRefusal::UnknownRepresentation { .. })
    ));
}

#[test]
fn a_refused_registration_strands_no_representation() {
    // Round 5's second finding. `materialize` called the backend first and registered the answer
    // afterwards, so `DuplicateRepresentation` and `RepresentationDigestCollision` propagated out
    // with nothing freeing the blocks the backend had just allocated for the answer nobody kept.
    //
    // How the leak is measured, without guessing: `live_representations` counts the representations
    // the backend physically holds — one entry per materialisation or import it has not freed. It is
    // a count of what exists, not of what was ever handed out, which is why the fixture's monotonic
    // `next_representation` counter could not have served: it climbs whether an allocation was
    // released or stranded.
    let (runtime, _) = runtime();
    let backend = backend();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let first = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    assert_eq!(backend.live_representations(), Ok(1));

    // The same spec into the same state at the same version is the same canonical description, and
    // a second registration under one description is what the registry refuses.
    let refused = runtime.materialize(&backend, &handle, &spec());
    assert_eq!(
        refused.map(|answer| answer.id()).err(),
        Some(StateRefusal::DuplicateRepresentation { id: handle.id() })
    );
    assert_eq!(
        backend.live_representations(),
        Ok(1),
        "a refused registration allocated a representation and stranded it"
    );

    // The witness: the resource is still there to be allocated. A legal materialisation — another
    // description, so another representation — succeeds, and takes the count to exactly two. Three
    // would mean the refused one is still held.
    let at_rest = runtime
        .materialize(&backend, &handle, &at_rest_spec())
        .expect("a legal materialisation after a refused one");
    assert_ne!(at_rest.id(), first.id());
    assert_eq!(
        backend.live_representations(),
        Ok(2),
        "the refusal is still holding a representation"
    );
    // And the claim the refusal did not take is not holding the description either: the same
    // description is releasable and re-registrable, which a leaked claim would refuse by name.
    runtime
        .release_representation(&backend, &handle, tenant(), scope(), first.clone())
        .expect("released");
    runtime
        .materialize(&backend, &handle, &spec())
        .expect("the description a refused registration touched is registrable again");
}

#[test]
fn a_refused_import_registration_strands_no_representation() {
    // The same shape as `materialize`, the same consequence, and the same measurement: an import
    // allocated through the backend and registered afterwards, so the registration's refusal
    // stranded what the import had built.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1, 2, 3, 4]).expect("an append"),
        )
        .expect("appended");
    let abi = StateAbiVersion(1);
    let ticket = runtime
        .export_representation(&backend, &handle, tenant(), scope(), &representation, abi)
        .expect("exported");

    let target = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    runtime
        .materialize(&backend, &target, &spec())
        .expect("materialized");
    assert_eq!(backend.live_representations(), Ok(2));

    // The import's description is the source spec against the target handle, so importing under a
    // spec the target already holds is the same duplicate the registry refuses for a materialise.
    let refused = runtime.import_into(
        &backend,
        &target,
        tenant(),
        scope(),
        StateImport::new(abi, ticket.content().clone(), spec()),
    );
    assert_eq!(
        refused.map(|answer| answer.id()).err(),
        Some(StateRefusal::DuplicateRepresentation { id: target.id() })
    );
    assert_eq!(
        backend.live_representations(),
        Ok(2),
        "a refused import registration allocated a representation and stranded it"
    );

    // The witness: a legal import into the same state under another description still succeeds, and
    // it is registered — a relocate is the lookup that proves the runtime knows it.
    let imported = runtime
        .import_into(
            &backend,
            &target,
            tenant(),
            scope(),
            StateImport::new(abi, ticket.content().clone(), at_rest_spec()),
        )
        .expect("a legal import after a refused one");
    assert_eq!(
        backend.live_representations(),
        Ok(3),
        "the refusal is still holding a representation"
    );
    assert!(
        runtime
            .relocate(&target, tenant(), scope(), imported.id(), Vec::new())
            .is_ok()
    );
}

#[test]
fn a_claim_hides_a_description_and_gives_it_back_whole() {
    // The registry protocol on its own, without a backend: this is what makes the two orderings
    // above expressible. A claim is the decision — taken before the physical half runs — and while
    // it stands the description is not registrable, not resolvable and not releasable, which is
    // exactly the state the old code put it in by removing the entry. The difference is the ending:
    // `abandon` gives it back whole and cannot fail, because it is a key removed from a map this
    // process owns.
    let mut registry = RepresentationRegistry::new();
    let state = StateId::new(4).expect("a state");
    let description = RepresentationDescription::new(
        state,
        StateVersion::initial(),
        layout(),
        exact_root(),
        StateEncodingPhase::InUse,
        exact_lineage_root(),
    );
    let id = RepresentationId::new(1).expect("an id");
    let entry = || {
        super::representation::StateRepresentation::new(
            id,
            description.clone(),
            RepresentationGeneration::initial(),
            Vec::new(),
        )
    };

    // A registration decided and then abandoned leaves nothing behind, and no claim either.
    let claim = registry
        .claim_registration(&description)
        .expect("a registration is decidable before anything is materialised");
    assert_eq!(registry.claims_in_flight(), 1);
    assert_eq!(
        registry.claim_registration(&description).err(),
        Some(StateRefusal::RepresentationClaimInFlight { id: state }),
        "a second operation on a claimed description is refused, not raced"
    );
    assert!(registry.representations_of(state).is_empty());
    registry.abandon(claim);
    assert_eq!(registry.claims_in_flight(), 0);

    // Decided again and fulfilled, it is a registration like any other.
    let claim = registry
        .claim_registration(&description)
        .expect("the abandoned description is claimable again");
    registry.fulfil_registration(claim, entry());
    assert_eq!(registry.representations_of(state).len(), 1);
    assert_eq!(
        registry.claim_registration(&description).err(),
        Some(StateRefusal::DuplicateRepresentation { id: state }),
        "the registration is now a duplicate, which is the refusal it was always going to be"
    );

    // A release decided hides it — the entry stays, and every path that could hand it out stops
    // seeing it — and an abandoned release gives it back unchanged, blocks and all.
    let claim = registry.claim_release(&description).expect("a release");
    assert!(
        registry.representations_of(state).is_empty(),
        "a claimed release is invisible while the backend is freeing it"
    );
    assert_eq!(
        registry.lookup(&description),
        Err(StateRefusal::RepresentationClaimInFlight { id: state })
    );
    registry.abandon(claim);
    assert_eq!(
        registry.representations_of(state).len(),
        1,
        "an abandoned release gives the description back whole"
    );
    assert_eq!(
        registry.lookup(&description).map(|found| found.id()),
        Ok(id)
    );

    // And a fulfilled one forgets it.
    let claim = registry.claim_release(&description).expect("a release");
    registry.fulfil_release(claim);
    assert_eq!(registry.claims_in_flight(), 0);
    assert!(registry.representations_of(state).is_empty());
    assert_eq!(
        registry.lookup(&description),
        Err(StateRefusal::UnknownRepresentation { id: state })
    );
}

#[test]
fn concurrent_publish_single_winner() {
    // Eight threads, one thousand iterations, all publishing from the same expected version.
    // Exactly one wins each round; the other seven get the named CAS refusal; and after every round
    // the published record is a complete one — the version, the range, the content and the window
    // that belong together.
    //
    // The harness is `crate::harness::publication_race`, which is also what the evidence generator
    // runs. The thread and iteration counts are its constants, so the numbers this test asserts and
    // the numbers `evidence/TF-P02-012/race-tests.md` prints cannot drift apart.
    let report = publication_race().expect("the race ran");

    assert_eq!(report.threads(), PUBLICATION_RACE_THREADS);
    assert_eq!(report.iterations(), PUBLICATION_RACE_ITERATIONS);
    assert_eq!(
        report.attempts(),
        PUBLICATION_RACE_THREADS * PUBLICATION_RACE_ITERATIONS
    );
    assert_eq!(report.winners(), PUBLICATION_RACE_ITERATIONS);
    assert_eq!(
        report.rounds_with_exactly_one_winner(),
        PUBLICATION_RACE_ITERATIONS,
        "a round published more than once or not at all"
    );
    assert_eq!(
        report.losers(),
        PUBLICATION_RACE_ITERATIONS * (PUBLICATION_RACE_THREADS - 1)
    );
    // Every loser is told what is published now, which is what makes a retry possible without a
    // second read.
    assert_eq!(report.losers_told_the_published_version(), report.losers());
    assert_eq!(report.other_refusals(), 0, "a refusal of another kind");
    assert_eq!(
        report.partial_observations(),
        0,
        "a reader saw a record that was not whole"
    );
    assert_eq!(
        report.final_version(),
        StateVersion::from_raw(PUBLICATION_RACE_ITERATIONS as u64)
    );
}

#[test]
fn publish_does_not_require_rebind() {
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let bound =
        BoundState::bind(handle.clone(), tenant(), scope(), representation.id()).expect("bound");

    let mut current = handle;
    let mut seen = Vec::new();
    for step in 0..3_u64 {
        // A submit before the publication resolves the version that is published now.
        let event = EventId::new(step + 1).expect("an event");
        let resolved = bound.resolve(&runtime, event).expect("resolved");
        seen.push(resolved.version());
        runtime.complete_read(&resolved.lease()).expect("completed");

        let published = runtime.published(current.id()).expect("published");
        let (next, _) = runtime
            .append(
                &backend,
                &current,
                &representation,
                published,
                &writer,
                StateAppend::new(2, vec![step as u8]).expect("an append"),
            )
            .expect("appended");
        current = next;
    }

    // Three publications, and the binding was never rebound.
    assert_eq!(
        runtime.published(current.id()).expect("published"),
        StateVersion::from_raw(3)
    );
    let event = EventId::new(9).expect("an event");
    let resolved = bound.resolve(&runtime, event).expect("still resolvable");
    assert_eq!(resolved.version(), StateVersion::from_raw(3));
    seen.push(resolved.version());

    // Every submit saw the version that was published when it ran, through its own lease.
    assert_eq!(
        seen,
        vec![
            StateVersion::initial(),
            StateVersion::from_raw(1),
            StateVersion::from_raw(2),
            StateVersion::from_raw(3),
        ]
    );
    assert_ne!(
        resolved.lease().id().get(),
        0,
        "a resolution produced no lease"
    );
}

// ---- leases -------------------------------------------------------------------------------------

#[test]
fn lease_blocks_release_of_used_generation() {
    let (runtime, backend, handle, representation) = prepared();
    let event = EventId::new(1).expect("an event");
    let (_, lease) = runtime
        .resolve(&handle, tenant(), scope(), representation.id(), event)
        .expect("resolved");
    assert_eq!(
        runtime
            .leases_protecting(representation.id(), representation.generation())
            .expect("counted"),
        1
    );

    // Neither the release nor the relocation may go through while the lease is live.
    assert!(matches!(
        runtime.release_representation(
            &backend,
            &handle,
            tenant(),
            scope(),
            representation.clone()
        ),
        Err(StateRefusal::GenerationProtectedByLease { active: 1 })
    ));
    assert!(matches!(
        runtime.relocate(&handle, tenant(), scope(), representation.id(), Vec::new()),
        Err(StateRefusal::GenerationProtectedByLease { active: 1 })
    ));

    // The event completes, and then both do.
    runtime.complete_read(&lease).expect("completed");
    assert_eq!(
        runtime
            .leases_protecting(representation.id(), representation.generation())
            .expect("counted"),
        0
    );
    let generation = runtime
        .relocate(&handle, tenant(), scope(), representation.id(), Vec::new())
        .expect("relocated");
    assert_eq!(
        generation,
        representation
            .generation()
            .successor()
            .expect("a successor"),
        "an exact relocation advances the generation"
    );

    // And the version did not move with the blocks: location is not meaning.
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        StateVersion::initial()
    );
}

// ---- fork ---------------------------------------------------------------------------------------

#[test]
fn fork_requires_committed_version_at_safe_point() {
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(8, vec![1, 2]).expect("an append"),
        )
        .expect("appended");
    let committed = runtime.published(handle.id()).expect("published");

    // A version nobody published.
    let future = committed.successor().expect("a successor");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    assert_eq!(
        runtime.fork(&handle, safe_point, future).map(|_| ()),
        Err(StateRefusal::ForkOfUncommittedVersion { requested: future })
    );

    // A safe point nobody committed.
    let invented = super::identity::SafePointId::new(999).expect("an id");
    assert_eq!(
        runtime.fork(&handle, invented, committed).map(|_| ()),
        Err(StateRefusal::ForkOutsideSafePoint)
    );

    // The committed version at its safe point: a child that names exactly that version.
    let child = runtime
        .fork(&handle, safe_point, committed)
        .expect("forked");
    assert_eq!(child.version(), committed);
    assert_eq!(child.logical_range(), handle.logical_range());
    assert_ne!(child.id(), handle.id());
    assert_eq!(child.tenant(), handle.tenant());

    // The parent keeps writing *forward* — that is what copy-on-write is for — and the child's view
    // of the prefix does not move with it.
    let (parent_after, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            committed,
            &writer,
            StateAppend::new(1, vec![3]).expect("an append"),
        )
        .expect("the parent writes forward");
    assert_eq!(
        parent_after.version(),
        committed.successor().expect("a successor")
    );
    assert_eq!(child.version(), committed, "the child's version moved");
    assert_eq!(
        runtime.published(child.id()).expect("published"),
        committed,
        "the child's published version moved with the parent's"
    );

    // And the backend forks the physical side for a child that already exists.
    let forked = backend
        .fork_representation(&representation, &child)
        .expect("forked representation");
    assert_eq!(forked.description().logical(), child.id());
    assert_eq!(forked.description().version(), committed);
}

#[test]
fn a_write_into_a_frozen_prefix_is_refused() {
    // The rule the fork sets up: the backend never modifies the frozen prefix in place. A
    // well-behaved backend appends at the end and never touches it, so the witness has to be a
    // backend that does — one whose append claims a range starting at the beginning of the state.
    let (runtime, _) = runtime();
    // The same backend throughout: its first append is at the end of an empty state, so it is
    // indistinguishable from an honest one until there is a prefix to rewrite.
    let rewriting = backend().rewriting_history();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&rewriting, &handle, &spec())
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &rewriting,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(8, vec![1]).expect("an append"),
        )
        .expect("appended");
    let committed = runtime.published(handle.id()).expect("published");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    runtime
        .fork(&handle, safe_point, committed)
        .expect("forked");

    match runtime.append(
        &rewriting,
        &handle,
        &representation,
        committed,
        &writer,
        StateAppend::new(1, vec![9]).expect("an append"),
    ) {
        Err(StateRefusal::FrozenPrefix { at }) => assert_eq!(at, 0),
        other => panic!("a write into a frozen prefix was published: {other:?}"),
    }
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        committed,
        "a refused write moved the version"
    );
}

#[test]
fn a_zero_identity_names_the_identity_it_refused() {
    // Five identities and five refusals, each naming itself. They all used to report a zero
    // *tensor* identity, which is a type none of them is.
    assert_eq!(
        StateId::new(0),
        Err(StateRefusal::ZeroIdentity { subject: "StateId" })
    );
    assert_eq!(
        StateTypeId::new(0),
        Err(StateRefusal::ZeroIdentity {
            subject: "StateTypeId"
        })
    );
    assert_eq!(
        SecurityScopeId::new(0),
        Err(StateRefusal::ZeroIdentity {
            subject: "SecurityScopeId"
        })
    );
    assert_eq!(
        ModelVersionId::new(0),
        Err(StateRefusal::ZeroIdentity {
            subject: "ModelVersionId"
        })
    );
    assert_eq!(
        super::identity::SafePointId::new(0),
        Err(StateRefusal::ZeroIdentity {
            subject: "SafePointId"
        })
    );
    assert_eq!(
        StateId::new(0).unwrap_err().to_string(),
        "a StateId of zero is a vacant slot, not an identity"
    );

    // The range's two refusals have no test either, and they are the ones an off-by-one produces.
    assert_eq!(
        StateRange::of(8, 4),
        Err(StateRefusal::InvertedRange { start: 8, end: 4 })
    );
    let full = StateRange::of(0, u64::MAX).expect("a range");
    assert!(matches!(
        full.extended_by(2),
        Err(StateRefusal::RangeOverflow { .. })
    ));
}

// ---- migration ----------------------------------------------------------------------------------

#[test]
fn concurrent_migration_single_publication() {
    // The concurrent half of `migration_lost_cas_invalidates_target`. It used to exist only inside
    // `examples/state-report.rs`, with its own two constants and no test asserting any of its
    // counters, so the card's acceptance criterion cited four threads, five hundred rounds and
    // three totals that nothing in the tree checked. The race now lives in `tenta_state::harness`
    // beside the publication race, for the same reason: the test and the artifact count one run.
    let report = crate::harness::migration_race().expect("the migration race ran");

    assert_eq!(report.threads(), crate::harness::MIGRATION_RACE_THREADS);
    assert_eq!(report.rounds(), crate::harness::MIGRATION_RACE_ROUNDS);
    assert_eq!(
        report.published(),
        report.rounds(),
        "a round published something other than one target"
    );
    // The totals alone do not say "one per round": five hundred publications over five hundred
    // rounds is also what two double rounds and two empty ones would produce.
    assert_eq!(
        report.rounds_with_exactly_one_publication(),
        report.rounds(),
        "some round did not publish exactly one target"
    );
    assert_eq!(
        report.lost(),
        report.attempts() - report.rounds(),
        "the losers do not account for the rest of the attempts"
    );
    assert_eq!(
        report.left_outside_the_safe_point(),
        0,
        "a lost migration was left somewhere other than its safe point"
    );
    assert_eq!(
        report.unexpected_outcomes(),
        0,
        "a migration ended in something that is neither a publication nor a loss"
    );
    assert_eq!(
        report.final_version(),
        StateVersion::from_raw(1 + report.rounds() as u64),
        "the published version does not account for one publication per round"
    );
}

#[test]
fn migration_lost_cas_invalidates_target() {
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1]).expect("an append"),
        )
        .expect("appended");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    let snapshot = runtime.published(handle.id()).expect("published");
    let before = runtime.published_record(handle.id()).expect("record");

    // A migration up to the point of publication.
    let content = hash("migrated");
    let fenced = runtime
        .fence_writer(&handle, tenant(), scope())
        .expect("fenced");
    let migration = Migration::begin(handle.id(), safe_point)
        .fence(fenced)
        .expect("fenced")
        .snapshot(snapshot)
        .expect("snapshotted")
        .reserve_target(exact_path())
        .expect("reserved")
        .transfer(content.clone())
        .expect("transferred")
        .verify(&MigrationVerification::new(
            true,
            Some(content.clone()),
            true,
            true,
            true,
        ))
        .expect("verified");
    assert_eq!(migration.phase(), MigrationPhase::Verified);

    // Somebody else publishes first.
    // The interloper publishes under the epoch the fence installed, which is the live one. It has
    // to: publication compares the epoch against the ledger, so a publication under the fenced-out
    // writer would be refused before the version compare and this test would never reach the CAS it
    // is about.
    let interloper = PublicationRecord::exact(
        snapshot.successor().expect("a successor"),
        before.range(),
        hash("interloper"),
        WindowShift::none(),
        fenced,
    )
    .expect("a record");
    runtime
        .publish(handle.id(), snapshot, fenced, interloper)
        .expect("the other publication won");

    // The migration's CAS loses. It is not a success, the target is invalidated, and the migration
    // is back at its safe point — the only place chapter 17 lets it retry from.
    let record = PublicationRecord::exact(
        snapshot.successor().expect("a successor"),
        before.range(),
        content,
        WindowShift::none(),
        fenced,
    )
    .expect("a record");
    let outcome = migration.publish(&runtime, record).expect("an outcome");
    match outcome {
        MigrationOutcome::Lost {
            migration,
            expected,
            published,
        } => {
            assert_eq!(expected, snapshot);
            assert_eq!(published, snapshot.successor().expect("a successor"));
            assert_eq!(migration.phase(), MigrationPhase::SafePoint);
            assert_eq!(migration.expected_version(), None, "the target is gone");
        }
        MigrationOutcome::Published { .. } => panic!("a lost CAS published"),
    }

    // The reader never saw a partial state: the published record is the interloper's, whole.
    let after = runtime.published_record(handle.id()).expect("record");
    assert_eq!(after.version(), snapshot.successor().expect("a successor"));
    assert_eq!(after.content(), &hash("interloper"));
}

#[test]
fn migration_releases_the_source_by_policy() {
    // The eighth step of the eight. It is the one that used to advance a phase and do nothing:
    // no policy, no source, no call. Both policies are exercised, and the release goes through
    // `StateRuntime::release_representation` so the lease rule applies to it like any other.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1]).expect("an append"),
        )
        .expect("appended");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    let snapshot = runtime.published(handle.id()).expect("published");
    let before = runtime.published_record(handle.id()).expect("record");
    let content = hash("migrated");
    let fenced = runtime
        .fence_writer(&handle, tenant(), scope())
        .expect("fenced");

    let migration = Migration::begin(handle.id(), safe_point)
        .fence(fenced)
        .expect("fenced")
        .snapshot(snapshot)
        .expect("snapshotted")
        .reserve_target(exact_path())
        .expect("reserved")
        .transfer(content.clone())
        .expect("transferred")
        .verify(&MigrationVerification::new(
            true,
            Some(content.clone()),
            true,
            true,
            true,
        ))
        .expect("verified");
    let record = PublicationRecord::exact(
        snapshot.successor().expect("a successor"),
        before.range(),
        content,
        WindowShift::none(),
        fenced,
    )
    .expect("a record");
    let (migration, version) = migration
        .publish(&runtime, record)
        .expect("an outcome")
        .published()
        .expect("published");
    assert_eq!(version, snapshot.successor().expect("a successor"));

    // A read lease on the source blocks step eight: nothing a lease protects is released before
    // the protected event completes, and that is true of the migration's own release too.
    let event = EventId::new(9).expect("an event");
    let (_, lease) = runtime
        .resolve(&handle, tenant(), scope(), representation.id(), event)
        .expect("resolved");
    assert!(matches!(
        migration.clone().release_source(
            &runtime,
            &backend,
            &handle,
            tenant(),
            scope(),
            representation.clone(),
            SourceReleasePolicy::Release,
        ),
        Err(StateRefusal::GenerationProtectedByLease { active: 1 })
    ));
    runtime.complete_read(&lease).expect("completed");

    // `Retain` takes the step and leaves the source registered, which is what a rollback window is.
    let retained = migration
        .clone()
        .release_source(
            &runtime,
            &backend,
            &handle,
            tenant(),
            scope(),
            representation.clone(),
            SourceReleasePolicy::Retain,
        )
        .expect("retained");
    assert_eq!(retained.phase(), MigrationPhase::SourceReleased);
    assert!(
        runtime
            .relocate(&handle, tenant(), scope(), representation.id(), Vec::new())
            .is_ok(),
        "a retained source is still registered"
    );

    // `Release` takes it out, and the runtime no longer knows the representation.
    let released = migration
        .release_source(
            &runtime,
            &backend,
            &handle,
            tenant(),
            scope(),
            representation.clone(),
            SourceReleasePolicy::Release,
        )
        .expect("released");
    assert_eq!(released.phase(), MigrationPhase::SourceReleased);
    assert!(matches!(
        runtime.relocate(&handle, tenant(), scope(), representation.id(), Vec::new()),
        Err(StateRefusal::UnknownRepresentation { .. })
    ));
}

#[test]
fn migration_publish_refuses_an_epoch_a_later_fence_replaced() {
    // Step two collects an epoch and step seven is published under it. A second fence between them
    // means this migration is no longer the owner, and publishing would be publishing under an
    // ownership it lost — which is the epoch violation chapter 17 names, not a lost CAS.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![1]).expect("an append"),
        )
        .expect("appended");
    let safe_point = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    let snapshot = runtime.published(handle.id()).expect("published");
    let before = runtime.published_record(handle.id()).expect("record");
    let content = hash("migrated");
    let fenced = runtime
        .fence_writer(&handle, tenant(), scope())
        .expect("fenced");
    let migration = Migration::begin(handle.id(), safe_point)
        .fence(fenced)
        .expect("fenced")
        .snapshot(snapshot)
        .expect("snapshotted")
        .reserve_target(exact_path())
        .expect("reserved")
        .transfer(content.clone())
        .expect("transferred")
        .verify(&MigrationVerification::new(
            true,
            Some(content.clone()),
            true,
            true,
            true,
        ))
        .expect("verified");

    // Somebody fences again.
    let later = runtime
        .fence_writer(&handle, tenant(), scope())
        .expect("fenced again");
    assert_ne!(later, fenced);

    let record = PublicationRecord::exact(
        snapshot.successor().expect("a successor"),
        before.range(),
        content,
        WindowShift::none(),
        fenced,
    )
    .expect("a record");
    assert_eq!(
        migration.publish(&runtime, record),
        Err(StateRefusal::FencedWriter {
            held: fenced,
            current: later
        })
    );
    // And nothing was published.
    assert_eq!(runtime.published(handle.id()).expect("published"), snapshot);
}

#[test]
fn migration_steps_cannot_be_taken_out_of_order() {
    let state = StateId::new(1).expect("a state");
    let safe_point = super::identity::SafePointId::new(1).expect("a safe point");

    // Transferring before fencing is refused: fencing precedes the copy, which is what makes the
    // published target not stale.
    let migration = Migration::begin(state, safe_point);
    assert!(matches!(
        migration.clone().transfer(hash("early")),
        Err(StateRefusal::MigrationOutOfOrder {
            from: MigrationPhase::SafePoint,
            to: MigrationPhase::Transferred
        })
    ));

    // And verifying what was never transferred is refused rather than passing vacuously.
    let fenced = migration
        .fence(tenta_core_types::WriterEpoch::from_raw(2))
        .expect("fenced")
        .snapshot(StateVersion::initial())
        .expect("snapshotted")
        .reserve_target(exact_path())
        .expect("reserved");
    assert!(matches!(
        fenced.verify(&MigrationVerification::new(true, None, true, true, true)),
        Err(StateRefusal::MigrationOutOfOrder { .. })
    ));

    // Every one of the five verification subjects is named separately.
    let content = hash("content");
    let transferred = Migration::begin(state, safe_point)
        .fence(tenta_core_types::WriterEpoch::from_raw(2))
        .expect("fenced")
        .snapshot(StateVersion::initial())
        .expect("snapshotted")
        .reserve_target(exact_path())
        .expect("reserved")
        .transfer(content.clone())
        .expect("transferred");
    for (verification, subject) in [
        (
            MigrationVerification::new(false, Some(content.clone()), true, true, true),
            VerificationSubject::Completeness,
        ),
        (
            MigrationVerification::new(true, None, true, true, true),
            VerificationSubject::Checksum,
        ),
        (
            MigrationVerification::new(true, Some(hash("other")), true, true, true),
            VerificationSubject::Checksum,
        ),
        (
            MigrationVerification::new(true, Some(content.clone()), false, true, true),
            VerificationSubject::Encoding,
        ),
        (
            MigrationVerification::new(true, Some(content.clone()), true, false, true),
            VerificationSubject::Lineage,
        ),
        (
            MigrationVerification::new(true, Some(content.clone()), true, true, false),
            VerificationSubject::ErrorContract,
        ),
    ] {
        match transferred.clone().verify(&verification) {
            Err(StateRefusal::MigrationVerificationFailed { subject: named }) => {
                assert_eq!(named, subject);
            }
            other => panic!("{subject:?} was not caught: {other:?}"),
        }
    }
}

fn exact_path() -> super::transcode::TranscodePlan {
    let mut graph = StateTranscodeGraph::versioned(1);
    let from = StateEncodingNode::new(
        tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1).expect("a pattern"),
        StateEncodingPhase::InUse,
        layout(),
    );
    let to = StateEncodingNode::new(
        tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1).expect("a pattern"),
        StateEncodingPhase::AtRest,
        layout(),
    );
    graph
        .declare(StateTranscodeEdge::new(
            from.clone(),
            to.clone(),
            TranscodeEdgeKind::Copy,
            ResolvedTranscodeExactness::Exact,
            tenta_device::state::KernelCapabilityId::new("state-transcode", 1)
                .expect("a kernel capability"),
            0,
            1,
            true,
        ))
        .expect("declared");
    graph.exact_plan(&from, &to).expect("a plan")
}

// ---- the window ---------------------------------------------------------------------------------

#[test]
fn window_policy_changes_fingerprint() {
    let (runtime, _) = runtime();
    let backend = backend();

    // Three states holding the same tokens, under three window policies.
    let full = LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 2).expect("a window");
    let sliding =
        LayerWindowPolicies::uniform(ContextWindowPolicy::SlidingWindow { window: 128 }, 2)
            .expect("a window");
    let sinks = LayerWindowPolicies::uniform(
        ContextWindowPolicy::SinkPlusWindow {
            sinks: 4,
            window: 128,
        },
        2,
    )
    .expect("a window");

    let mut fingerprints = Vec::new();
    for policy in [full.clone(), sliding, sinks] {
        let handle = runtime
            .create(StateCreation {
                window: policy,
                ..creation(StateKind::KvCache)
            })
            .expect("created");
        let representation = runtime
            .materialize(&backend, &handle, &spec())
            .expect("materialized");
        let writer = runtime.open_writer(handle.id()).expect("a writer");
        let (handle, _) = runtime
            .append(
                &backend,
                &handle,
                &representation,
                StateVersion::initial(),
                &writer,
                StateAppend::new(16, vec![7; 16]).expect("an append"),
            )
            .expect("appended");
        fingerprints.push(runtime.fingerprint(handle.id()).expect("a fingerprint"));
    }
    let unique: BTreeSet<_> = fingerprints
        .iter()
        .map(|hash| hash.digest().to_vec())
        .collect();
    assert_eq!(
        unique.len(),
        3,
        "two window policies produced one fingerprint"
    );

    // And a shifted window is not the same as an unshifted one holding the same tokens. The state
    // that shifts has to be one with a window to shift: `Full` has no boundary, so the runtime
    // refuses both moving it and evicting anything from it — see
    // `a_full_window_refuses_both_window_operations`.
    let moving = LayerWindowPolicies::uniform(ContextWindowPolicy::SlidingWindow { window: 8 }, 2)
        .expect("a window");
    let handle = runtime
        .create(StateCreation {
            window: moving,
            ..creation(StateKind::KvCache)
        })
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(16, vec![7; 16]).expect("an append"),
        )
        .expect("appended");
    let before = runtime.fingerprint(handle.id()).expect("a fingerprint");

    let handle = runtime
        .shift_window(&handle, 4, &writer)
        .expect("the window moved");
    let after = runtime.fingerprint(handle.id()).expect("a fingerprint");
    assert_ne!(
        before.digest(),
        after.digest(),
        "a shifted window kept its fingerprint"
    );

    // Shifting is a versioned operation, not a side effect.
    assert_eq!(handle.version(), StateVersion::from_raw(2));
    let record = runtime.published_record(handle.id()).expect("record");
    assert_eq!(record.window().shifted_by(), 4);
    assert_eq!(record.window().generation(), 1);

    // Evicting is one too, and it goes exactly to the window edge and no further. The state holds
    // [0, 16) under a window of eight, so eight is the first position the layers still read.
    assert!(matches!(
        runtime.evict_before(&handle, 9, &writer),
        Err(StateRefusal::EvictionInsideWindow {
            position: 9,
            attended_from: 8
        })
    ));
    let handle = runtime.evict_before(&handle, 8, &writer).expect("evicted");
    assert_eq!(handle.version(), StateVersion::from_raw(3));
    // And it cannot move backwards.
    assert!(matches!(
        runtime.evict_before(&handle, 4, &writer),
        Err(StateRefusal::WindowPolicyViolated { .. })
    ));

    // A window that keeps nothing is not a window.
    assert!(matches!(
        ContextWindowPolicy::SlidingWindow { window: 0 }.admit(),
        Err(StateRefusal::WindowPolicyViolated { .. })
    ));
    assert!(matches!(
        ContextWindowPolicy::SinkPlusWindow {
            sinks: 0,
            window: 8
        }
        .admit(),
        Err(StateRefusal::WindowPolicyViolated { .. })
    ));
}

#[test]
fn a_full_window_refuses_both_window_operations() {
    // Chapter 17.1 makes eviction an eviction *of blocks outside the window*. Every layer of this
    // state is `Full`, so nothing is outside it and there is no boundary to slide either. Both
    // operations are refused rather than published as a counter nothing constrains.
    let (runtime, _) = runtime();
    let backend = backend();
    let full = LayerWindowPolicies::uniform(ContextWindowPolicy::Full, 2).expect("a window");
    let handle = runtime
        .create(StateCreation {
            window: full,
            ..creation(StateKind::KvCache)
        })
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(16, vec![7; 16]).expect("an append"),
        )
        .expect("appended");

    assert_eq!(
        runtime.evict_before(&handle, 1, &writer),
        Err(StateRefusal::EvictionInsideWindow {
            position: 1,
            attended_from: 0
        })
    );
    assert_eq!(
        runtime.shift_window(&handle, 4, &writer),
        Err(StateRefusal::NoWindowToShift)
    );
    // Nothing was published by either refusal.
    assert_eq!(
        runtime.published(handle.id()).expect("published"),
        StateVersion::from_raw(1)
    );
}

#[test]
fn every_position_below_the_first_attended_one_is_unattended() {
    // `first_attended` and `attends` are the same rule read from two directions, and
    // `evict_before` trusts the first one. This walks a range with both and fails if they disagree.
    // Three ranges, so the boundary arithmetic is exercised rather than assumed: one starting at
    // zero, one starting above it, and one whose window is wider than the range itself.
    let mut positions_below_a_boundary = 0_usize;
    for range in [
        StateRange::of(0, 64).expect("a range"),
        StateRange::of(10, 20).expect("a range"),
        StateRange::of(0, 4).expect("a range"),
    ] {
        for policy in [
            ContextWindowPolicy::Full,
            ContextWindowPolicy::SlidingWindow { window: 8 },
            ContextWindowPolicy::SinkPlusWindow {
                sinks: 4,
                window: 8,
            },
            ContextWindowPolicy::Compressive {
                spec: CompressionSpec::new(1, 2),
            },
        ] {
            let boundary = policy.first_attended(range);
            for position in range.start()..range.end() {
                let attended = policy.attends(position, range).expect("an answer");
                if position < boundary {
                    positions_below_a_boundary += 1;
                    assert!(!attended, "{policy:?} attends {position} below {boundary}");
                }
            }
            // The escape hatch that used to stand here — `|| matches!(policy, SlidingWindow { .. })`
            // — excused the one policy whose boundary is not trivially `range.start()`, which is
            // the only policy for which this assertion has content. It is gone: every policy has
            // to attend its own first attended position.
            assert!(
                boundary == range.end() || policy.attends(boundary, range).expect("an answer"),
                "{policy:?} does not attend its own first attended position {boundary} in {range:?}"
            );
        }
    }
    // And the inner assertion was reached: without this, a `first_attended` that always answered
    // `range.start()` would satisfy the loop above by never entering its body.
    assert!(
        positions_below_a_boundary > 0,
        "no policy put any position below its boundary, so the refusal was never checked"
    );
    let range = StateRange::of(0, 64).expect("a range");

    // And the state-wide boundary is the minimum over the layers: one layer that still reads a
    // position keeps it for the whole state.
    let mixed = LayerWindowPolicies::new(vec![
        ContextWindowPolicy::SlidingWindow { window: 8 },
        ContextWindowPolicy::Full,
    ])
    .expect("a window");
    assert_eq!(mixed.evictable_before(range), Ok(0));
    let sliding = LayerWindowPolicies::uniform(ContextWindowPolicy::SlidingWindow { window: 8 }, 2)
        .expect("a window");
    assert_eq!(sliding.evictable_before(range), Ok(56));
}

#[test]
fn an_unknown_window_policy_is_a_refusal() {
    // The card's "an unknown variant is an error, never a default" covers three things and the
    // window policy is the third. `parse_shape` is the only place a policy name arrives as text,
    // so it is the only place the clause can be realised — and it round-trips every name `as_str`
    // produces, which is what stops the two tables from drifting apart.
    for policy in [
        ContextWindowPolicy::Full,
        ContextWindowPolicy::SlidingWindow { window: 8 },
        ContextWindowPolicy::SinkPlusWindow {
            sinks: 4,
            window: 8,
        },
        ContextWindowPolicy::Compressive {
            spec: CompressionSpec::new(1, 2),
        },
    ] {
        assert_eq!(
            ContextWindowPolicy::parse_shape(policy.as_str()),
            Ok(policy.as_str()),
            "a name `as_str` produces is not one `parse_shape` reads"
        );
    }
    assert_eq!(
        ContextWindowPolicy::parse_shape("sliding"),
        Err(StateRefusal::UnknownVariant {
            subject: super::error::VariantSubject::ContextWindowPolicy
        })
    );
    assert_eq!(
        ContextWindowPolicy::parse_shape(""),
        Err(StateRefusal::UnknownVariant {
            subject: super::error::VariantSubject::ContextWindowPolicy
        })
    );
}

#[test]
fn a_window_says_what_it_attends_to() {
    let range = StateRange::of(0, 100).expect("a range");
    let sliding = ContextWindowPolicy::SlidingWindow { window: 10 };
    assert_eq!(sliding.attends(95, range), Ok(true));
    assert_eq!(sliding.attends(5, range), Ok(false));

    let sinks = ContextWindowPolicy::SinkPlusWindow {
        sinks: 4,
        window: 10,
    };
    assert_eq!(sinks.attends(2, range), Ok(true), "a sink is attended to");
    assert_eq!(sinks.attends(50, range), Ok(false), "the gap is not");
    assert_eq!(sinks.attends(95, range), Ok(true));

    // A compressed position is still attended to, through its compressed form. Answering `false`
    // would make eviction look legal for something the layer still reads.
    let compressive = ContextWindowPolicy::Compressive {
        spec: super::window::CompressionSpec::new(1, 1),
    };
    assert_eq!(compressive.attends(5, range), Ok(true));

    // And a position outside the range is a refusal rather than a `false`: this layer does not
    // decide truncation.
    assert!(matches!(
        sliding.attends(200, range),
        Err(StateRefusal::OutsideRange { position: 200 })
    ));
}

// ---- the registry and the graph -------------------------------------------------------------------

#[test]
fn the_registry_compares_the_whole_description() {
    let mut registry = RepresentationRegistry::new();
    let state = StateId::new(1).expect("a state");
    let description = RepresentationDescription::new(
        state,
        StateVersion::initial(),
        layout(),
        exact_root(),
        StateEncodingPhase::InUse,
        exact_lineage_root(),
    );
    let representation = super::representation::StateRepresentation::new(
        RepresentationId::new(1).expect("an id"),
        description.clone(),
        RepresentationGeneration::initial(),
        Vec::new(),
    );
    registry.register(representation).expect("registered");
    assert!(registry.lookup(&description).is_ok());

    // One field different is a different representation, and the lookup does not find it.
    for other in [
        RepresentationDescription::new(
            state,
            StateVersion::from_raw(1),
            layout(),
            exact_root(),
            StateEncodingPhase::InUse,
            exact_lineage_root(),
        ),
        RepresentationDescription::new(
            state,
            StateVersion::initial(),
            StateLayout::new(StateLayoutClass::Blocked, 16).expect("a layout"),
            exact_root(),
            StateEncodingPhase::InUse,
            exact_lineage_root(),
        ),
        RepresentationDescription::new(
            state,
            StateVersion::initial(),
            layout(),
            hash("another-map"),
            StateEncodingPhase::InUse,
            exact_lineage_root(),
        ),
        RepresentationDescription::new(
            state,
            StateVersion::initial(),
            layout(),
            exact_root(),
            StateEncodingPhase::AtRest,
            exact_lineage_root(),
        ),
        RepresentationDescription::new(
            state,
            StateVersion::initial(),
            layout(),
            exact_root(),
            StateEncodingPhase::InUse,
            NumericalLineage::exact()
                .with_lossy_step(
                    StateRange::of(0, 4).expect("a range"),
                    &super::encoding::StateErrorContract::opening(
                        super::encoding::StateErrorContractId::new(1).expect("an id"),
                        super::encoding::ErrorBudget::new(
                            super::encoding::ErrorUnit::RelativeError,
                            1,
                        ),
                        super::encoding::ErrorBudget::new(
                            super::encoding::ErrorUnit::RelativeError,
                            10,
                        ),
                        Some(
                            tenta_device::state::QualityConformanceProfileId::new(
                                "tentaforge-correctness",
                                1,
                            )
                            .expect("a profile"),
                        ),
                    )
                    .expect("a contract"),
                )
                .expect("a lossy step")
                .root()
                .expect("a root"),
        ),
    ] {
        assert!(
            matches!(
                registry.lookup(&other),
                Err(StateRefusal::UnknownRepresentation { .. })
            ),
            "a differing description was found"
        );
    }

    // A second registration of the same description is refused rather than replacing it.
    let duplicate = super::representation::StateRepresentation::new(
        RepresentationId::new(2).expect("an id"),
        description.clone(),
        RepresentationGeneration::initial(),
        Vec::new(),
    );
    assert!(matches!(
        registry.register(duplicate),
        Err(StateRefusal::DuplicateRepresentation { .. })
    ));
}

#[test]
fn a_conversion_is_a_path_and_a_missing_one_is_a_refusal() {
    let mut graph = StateTranscodeGraph::versioned(1);
    let pattern = |name: &str| {
        tenta_device::state::StateEncodingProfilePattern::new(name, 1).expect("a pattern")
    };
    let kernel =
        tenta_device::state::KernelCapabilityId::new("state-transcode", 1).expect("a capability");
    let a = StateEncodingNode::new(pattern("kv-fp16"), StateEncodingPhase::InUse, layout());
    let b = StateEncodingNode::new(pattern("kv-int8"), StateEncodingPhase::InFlight, layout());
    let c = StateEncodingNode::new(pattern("kv-int4"), StateEncodingPhase::AtRest, layout());

    // Composition is the reason this is a graph: there is no a → c edge, and there is a path.
    let contract_id = super::encoding::StateErrorContractId::new(1).expect("an id");
    graph
        .declare(StateTranscodeEdge::new(
            a.clone(),
            b.clone(),
            TranscodeEdgeKind::Quantize,
            ResolvedTranscodeExactness::Lossy(contract_id),
            kernel.clone(),
            1_024,
            2,
            true,
        ))
        .expect("declared");
    graph
        .declare(StateTranscodeEdge::new(
            b.clone(),
            c.clone(),
            TranscodeEdgeKind::Repack,
            ResolvedTranscodeExactness::Exact,
            kernel.clone(),
            0,
            3,
            true,
        ))
        .expect("declared");

    let mut contracts = std::collections::BTreeMap::new();
    contracts.insert(
        contract_id,
        super::encoding::StateErrorContract::opening(
            contract_id,
            super::encoding::ErrorBudget::new(super::encoding::ErrorUnit::RelativeError, 10),
            super::encoding::ErrorBudget::new(super::encoding::ErrorUnit::RelativeError, 1_000),
            Some(
                tenta_device::state::QualityConformanceProfileId::new("tentaforge-correctness", 1)
                    .expect("a profile"),
            ),
        )
        .expect("a contract"),
    );
    let plan = graph.plan(&a, &c, &contracts).expect("a plan");
    assert_eq!(plan.len(), 2);
    assert_eq!(plan.cost(), Ok(5));
    assert!(!plan.is_exact(), "a plan with a lossy step is not exact");
    assert!(plan.is_deterministic());

    // The cheapest path and the cheapest *exact* path are different questions.
    assert!(matches!(
        graph.exact_plan(&a, &c),
        Err(StateRefusal::NoTranscodePath)
    ));
    graph
        .declare(StateTranscodeEdge::new(
            a.clone(),
            c.clone(),
            TranscodeEdgeKind::Cast,
            ResolvedTranscodeExactness::Exact,
            kernel,
            0,
            9,
            true,
        ))
        .expect("declared");
    let exact = graph.exact_plan(&a, &c).expect("an exact plan");
    assert_eq!(exact.cost(), Ok(9));
    assert!(exact.is_exact());
    // And the cheapest plan is still the lossy one, which is why the two searches are separate.
    assert_eq!(
        graph.plan(&a, &c, &contracts).expect("a plan").cost(),
        Ok(5)
    );

    // A node with no route out has no path, and that is a refusal rather than an empty plan.
    let orphan = StateEncodingNode::new(pattern("kv-nf4"), StateEncodingPhase::AtRest, layout());
    assert!(matches!(
        graph.plan(&a, &orphan, &contracts),
        Err(StateRefusal::NoTranscodePath)
    ));
    // A node to itself is an empty plan, not a refusal: converting something to what it already is
    // costs nothing and does nothing.
    assert!(graph.plan(&a, &a, &contracts).expect("a plan").is_empty());
}

#[test]
fn the_cheapest_path_survives_a_late_relaxation() {
    // The counterexample a first-arrival search cannot see. Four nodes, and the expensive direct
    // edge is declared first so it is the one dequeued first: `a->c` costs 100, `a->b` and `b->c`
    // cost 1 each, and `c->d` costs 1. A search that enqueues each node once expands `c` at 100,
    // prices `d` at 101, and never re-propagates the later improvement of `c` to 2. The answer has
    // to be 3.
    let mut graph = StateTranscodeGraph::versioned(1);
    let pattern = |name: &str| {
        tenta_device::state::StateEncodingProfilePattern::new(name, 1).expect("a pattern")
    };
    let kernel =
        tenta_device::state::KernelCapabilityId::new("state-transcode", 1).expect("a capability");
    let a = StateEncodingNode::new(pattern("kv-a"), StateEncodingPhase::InUse, layout());
    let b = StateEncodingNode::new(pattern("kv-b"), StateEncodingPhase::InUse, layout());
    let c = StateEncodingNode::new(pattern("kv-c"), StateEncodingPhase::InUse, layout());
    let d = StateEncodingNode::new(pattern("kv-d"), StateEncodingPhase::InUse, layout());

    let mut declare = |from: &StateEncodingNode, to: &StateEncodingNode, cost: u64| {
        graph
            .declare(StateTranscodeEdge::new(
                from.clone(),
                to.clone(),
                TranscodeEdgeKind::Repack,
                ResolvedTranscodeExactness::Exact,
                kernel.clone(),
                0,
                cost,
                true,
            ))
            .expect("declared");
    };
    declare(&a, &c, 100);
    declare(&a, &b, 1);
    declare(&b, &c, 1);
    declare(&c, &d, 1);

    let plan = graph.exact_plan(&a, &d).expect("a plan");
    assert_eq!(plan.cost(), Ok(3), "the search returned a non-minimal path");
    assert_eq!(plan.len(), 3);
    // And the same holds for the lossy search, which shares the router.
    let contracts = std::collections::BTreeMap::new();
    assert_eq!(
        graph.plan(&a, &d, &contracts).expect("a plan").cost(),
        Ok(3)
    );
}

// ---- backend capabilities ---------------------------------------------------------------------------

#[test]
fn an_undeclared_operation_is_a_refusal_not_an_emulation() {
    // A backend that declares everything but the fork.
    let mut operations: BTreeSet<_> = BackendOperation::ALL.into_iter().collect();
    operations.remove(&BackendOperation::ForkRepresentation);
    let capabilities =
        StateBackendCapabilities::declare(operations, 16, true, (1..=8).collect(), 4, 256, true)
            .expect("declared");
    let backend = InMemoryStateBackend::declaring(capabilities);
    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");

    assert_eq!(
        backend
            .fork_representation(&representation, &handle)
            .map(|_| ()),
        Err(StateRefusal::OperationNotDeclared {
            operation: BackendOperation::ForkRepresentation
        }),
        "an undeclared operation was emulated"
    );
    assert!(
        !backend
            .capabilities()
            .declares(BackendOperation::ForkRepresentation)
    );
    assert!(backend.capabilities().declares(BackendOperation::Append));
}

#[test]
fn an_opaque_checkpoint_is_not_block_addressable_state() {
    // A backend that keeps one opaque blob may not declare a block granularity, and one that
    // declares block addressing must have one. Both directions are refused at declaration.
    let operations: BTreeSet<_> = BackendOperation::ALL.into_iter().collect();
    assert!(matches!(
        StateBackendCapabilities::declare(
            operations.clone(),
            16,
            false,
            BTreeSet::new(),
            1,
            256,
            true
        ),
        Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable)
    ));
    assert!(matches!(
        StateBackendCapabilities::declare(
            operations.clone(),
            0,
            true,
            BTreeSet::new(),
            1,
            256,
            true
        ),
        Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable)
    ));

    // An opaque backend is legal — it just cannot claim block addressing, and its checkpoints say
    // so.
    let opaque =
        StateBackendCapabilities::declare(operations, 0, false, (1..=4).collect(), 1, 256, true)
            .expect("declared");
    let backend = InMemoryStateBackend::declaring(opaque);
    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");
    let point = CheckpointPoint::new(
        super::identity::SafePointId::new(1).expect("a safe point"),
        StateVersion::initial(),
    );
    let checkpoint = backend
        .checkpoint_representation(&representation, point)
        .expect("a checkpoint");
    assert!(!checkpoint.block_addressable());

    // And a checkpoint that claimed to be block-addressable would be refused against the
    // declaration.
    let lying = super::backend::RepresentationCheckpoint::new(
        representation.id(),
        StateVersion::initial(),
        hash("lying"),
        true,
    );
    assert!(matches!(
        backend.capabilities().admit_checkpoint(&lying),
        Err(StateRefusal::OpaqueCheckpointIsNotBlockAddressable)
    ));
}

#[test]
fn a_checkpoint_is_refused_at_a_safe_point_the_backend_does_not_allow() {
    // `allowed_safe_points` is one of the five capabilities chapter 17.2 names, and a capability
    // nothing compares against is a promise rather than a capability. The backend below declares
    // safe points one and two; the state commits three of them, and the third is refused.
    let operations: BTreeSet<_> = BackendOperation::ALL.into_iter().collect();
    let capabilities =
        StateBackendCapabilities::declare(operations, 16, true, (1..=2).collect(), 4, 256, true)
            .expect("declared");
    let backend = InMemoryStateBackend::declaring(capabilities);
    let (runtime, _) = runtime();
    let handle = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let representation = runtime
        .materialize(&backend, &handle, &spec())
        .expect("materialized");

    let first = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    let checkpoint = runtime
        .checkpoint(&backend, &handle, tenant(), scope(), &representation, first)
        .expect("a checkpoint");
    assert_eq!(checkpoint.representation(), representation.id());
    assert_eq!(checkpoint.version(), StateVersion::initial());

    // A safe point the backend allows but this state never committed is refused too: a capability
    // is not a substitute for the state having been there.
    let allowed_but_uncommitted = super::identity::SafePointId::new(2).expect("a safe point");
    assert_eq!(
        runtime
            .checkpoint(
                &backend,
                &handle,
                tenant(),
                scope(),
                &representation,
                allowed_but_uncommitted
            )
            .map(|value| value.version()),
        Err(StateRefusal::ForkOutsideSafePoint)
    );

    // And a safe point the state committed but the backend does not allow is the other refusal.
    let _second = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    let third = runtime
        .commit_safe_point(handle.id())
        .expect("a safe point");
    assert_eq!(
        runtime
            .checkpoint(&backend, &handle, tenant(), scope(), &representation, third)
            .map(|value| value.version()),
        Err(StateRefusal::SafePointNotAllowedByBackend { safe_point: third })
    );
}

#[test]
fn an_export_and_an_import_make_a_round_trip() {
    // The card admits an operation only with an acceptance test or a named consumer, and export and
    // import had neither. This is the test: the reference backend exports a representation to a
    // state ABI version and imports the result back into a second logical state, and the runtime
    // registers what comes out — an import fills a logical handle that already exists, it does not
    // create one.
    let (runtime, backend, handle, representation) = prepared();
    let writer = runtime.open_writer(handle.id()).expect("a writer");
    let (handle, _) = runtime
        .append(
            &backend,
            &handle,
            &representation,
            StateVersion::initial(),
            &writer,
            StateAppend::new(4, vec![9, 9, 9, 9]).expect("an append"),
        )
        .expect("appended");

    let abi = StateAbiVersion(1);
    let ticket = runtime
        .export_representation(&backend, &handle, tenant(), scope(), &representation, abi)
        .expect("exported");
    assert_eq!(ticket.representation(), representation.id());
    assert_eq!(ticket.target(), abi);

    let target = runtime
        .create(creation(StateKind::KvCache))
        .expect("created");
    let imported = runtime
        .import_into(
            &backend,
            &target,
            tenant(),
            scope(),
            StateImport::new(abi, ticket.content().clone(), spec()),
        )
        .expect("imported");
    assert_eq!(
        imported.description().logical(),
        target.id(),
        "an import fills the logical state it was given"
    );
    // Registered, so the runtime knows it: relocating it is a lookup that has to succeed.
    assert!(
        runtime
            .relocate(&target, tenant(), scope(), imported.id(), Vec::new())
            .is_ok()
    );

    // A backend that does not declare the transfer is refused rather than asked.
    let mut without: BTreeSet<_> = BackendOperation::ALL.into_iter().collect();
    without.remove(&BackendOperation::ExportRepresentation);
    without.remove(&BackendOperation::ImportInto);
    let limited = InMemoryStateBackend::declaring(
        StateBackendCapabilities::declare(without, 16, true, (1..=8).collect(), 4, 256, false)
            .expect("declared"),
    );
    assert_eq!(
        runtime.export_representation(&limited, &handle, tenant(), scope(), &representation, abi),
        Err(StateRefusal::OperationNotDeclared {
            operation: BackendOperation::ExportRepresentation
        })
    );
    assert_eq!(
        runtime
            .import_into(
                &limited,
                &target,
                tenant(),
                scope(),
                StateImport::new(abi, ticket.content().clone(), spec()),
            )
            .map(|value| value.id()),
        Err(StateRefusal::OperationNotDeclared {
            operation: BackendOperation::ImportInto
        })
    );
}

#[test]
fn an_at_rest_representation_does_not_bind_for_kernel_access() {
    // Chapter 8's access rule, which is the half of 17.3 that makes the phase field mean anything:
    // `InUse` has to match the kernel's direct access profile or be explicitly transcoded before
    // the bind. An `AtRest` representation used to bind exactly as an `InUse` one did.
    let (runtime, backend, handle, _) = prepared();
    let at_rest = runtime
        .materialize(
            &backend,
            &handle,
            &StateRepresentationSpec::new(
                layout(),
                exact_root(),
                StateEncodingPhase::AtRest,
                exact_lineage_root(),
            ),
        )
        .expect("materialized");
    let request = StateBindingRequest::new(tenant(), scope(), request());

    assert!(matches!(
        runtime.bind(&backend, &handle, &at_rest, &request),
        Err(StateRefusal::AccessPhaseMismatch { .. })
    ));

    // Naming the access profile does not widen it: a kernel that reads `InUse` still refuses.
    let reads_in_use = tenta_device::state::StateKernelAccessProfile {
        operation: tenta_device::state::StateAccessOperation::Read,
        encoding: tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1)
            .expect("a pattern"),
        phase: StateEncodingPhase::InUse,
        layout: StateLayoutClass::Paged,
        alignment: tenta_device::state::AlignmentRequirement(256),
        mutable_access: false,
    };
    assert!(matches!(
        runtime.bind(
            &backend,
            &handle,
            &at_rest,
            &request.clone().for_access(reads_in_use.clone())
        ),
        Err(StateRefusal::AccessPhaseMismatch { .. })
    ));

    // A kernel that actually reads `AtRest` binds it, and the layout is compared too.
    let reads_at_rest = tenta_device::state::StateKernelAccessProfile {
        phase: StateEncodingPhase::AtRest,
        ..reads_in_use.clone()
    };
    assert!(
        runtime
            .bind(
                &backend,
                &handle,
                &at_rest,
                &request.clone().for_access(reads_at_rest.clone())
            )
            .is_ok()
    );
    let wrong_layout = tenta_device::state::StateKernelAccessProfile {
        layout: StateLayoutClass::Contiguous,
        ..reads_at_rest
    };
    assert!(matches!(
        runtime.bind(
            &backend,
            &handle,
            &at_rest,
            &request.clone().for_access(wrong_layout)
        ),
        Err(StateRefusal::AccessLayoutMismatch { .. })
    ));

    // And the planner plans to the profile rather than to a node somebody supplied beside it.
    let graph = StateTranscodeGraph::versioned(1);
    let from = StateEncodingNode::new(
        tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1).expect("a pattern"),
        StateEncodingPhase::AtRest,
        layout(),
    );
    assert!(matches!(
        graph.plan_to_access(&from, &reads_in_use, &std::collections::BTreeMap::new()),
        Err(StateRefusal::NoTranscodePath)
    ));
}

#[test]
fn a_binding_keeps_the_security_envelope() {
    let (runtime, backend, handle, representation) = prepared();
    let binding_request = StateBindingRequest::new(tenant(), scope(), request());
    let binding = runtime
        .bind(&backend, &handle, &representation, &binding_request)
        .expect("bound");
    assert_eq!(binding.request(), binding_request.request());
    assert_eq!(binding.representation(), representation.id());

    // Another tenant's binding request is refused before the backend is called.
    let foreign = StateBindingRequest::new(
        TenantId::new(8).expect("nonzero tenant"),
        scope(),
        request(),
    );
    assert!(matches!(
        runtime.bind(&backend, &handle, &representation, &foreign),
        Err(StateRefusal::CrossScopeResolution { .. })
    ));
}

#[test]
fn every_named_kind_and_every_edge_kind_is_expressible() {
    // Seven of the ten named `StateKind`s and four of the eight `TranscodeEdgeKind`s had no
    // constructor anywhere in the workspace — tests included. An arm nothing constructs is an arm
    // nothing has executed, and both enums are lists this card's scope names item by item.
    let mut names = std::collections::BTreeSet::new();
    let mut fingerprints = std::collections::BTreeSet::new();
    for kind in StateKind::NAMED {
        assert!(names.insert(kind.as_str()), "{kind} shares a name");
        assert_eq!(StateKind::parse(kind.as_str()), Ok(kind));

        // And the kind is carried through creation into the semantic fingerprint, so two states
        // that differ only in their kind are not the same state.
        let runtime = StateRuntime::new(Arc::new(InMemoryVersionStore::new()));
        let handle = runtime.create(creation(kind)).expect("created");
        assert_eq!(handle.kind(), kind);
        assert!(
            fingerprints.insert(runtime.fingerprint(handle.id()).expect("a fingerprint")),
            "{kind} shares a fingerprint with another kind"
        );
    }
    assert_eq!(names.len(), StateKind::NAMED.len());

    let mut edge_names = std::collections::BTreeSet::new();
    for kind in TranscodeEdgeKind::ALL {
        assert!(edge_names.insert(kind.as_str()), "{kind} shares a name");
        assert_eq!(TranscodeEdgeKind::parse(kind.as_str()), Ok(kind));
    }
    assert_eq!(edge_names.len(), TranscodeEdgeKind::ALL.len());
    assert!(matches!(
        TranscodeEdgeKind::parse("rotate"),
        Err(StateRefusal::UnknownVariant { .. })
    ));

    // Every kind is declarable on an edge, and the kind is part of what the graph carries: a copy
    // and an encrypt between the same two nodes are two different capabilities.
    let from = StateEncodingNode::new(
        tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1).expect("a pattern"),
        tenta_device::state::StateEncodingPhase::InUse,
        StateLayout::new(tenta_device::state::StateLayoutClass::Paged, 16).expect("a layout"),
    );
    let to = StateEncodingNode::new(
        tenta_device::state::StateEncodingProfilePattern::new("kv-fp16", 1).expect("a pattern"),
        tenta_device::state::StateEncodingPhase::AtRest,
        StateLayout::new(tenta_device::state::StateLayoutClass::Paged, 16).expect("a layout"),
    );
    let mut declared = std::collections::BTreeSet::new();
    for kind in TranscodeEdgeKind::ALL {
        let mut graph = StateTranscodeGraph::versioned(1);
        graph
            .declare(StateTranscodeEdge::new(
                from.clone(),
                to.clone(),
                kind,
                ResolvedTranscodeExactness::Exact,
                tenta_device::state::KernelCapabilityId::new("state-transcode", 1)
                    .expect("a capability"),
                0,
                1,
                true,
            ))
            .expect("declared");
        let plan = graph.exact_plan(&from, &to).expect("a plan");
        assert!(
            declared.insert(kind),
            "{kind} was declared twice in one sweep"
        );
        assert_eq!(plan.edges().len(), 1);
        assert_eq!(plan.edges()[0].kind(), kind, "the plan lost the edge kind");
    }
}

#[test]
fn every_merkle_fold_keeps_its_empty_root_out_of_its_node_domain() {
    // `canonical::merkle_fold` asks the caller for a node schema *and* an empty schema, and the
    // contract at its definition says why: the three roots this crate computes have to stay in
    // different domains and an empty root must not be able to compare equal to an internal node.
    // Two of the three call sites passed the same schema twice — `encoding/map.rs` used
    // `state-encoding-map/1` for both and `tiering/manifest.rs` used `state-block-replica-root/1`
    // for both — which collapses exactly what the second parameter exists to separate.
    //
    // The collapse is invisible to every artifact this crate generates, because a fold of one leaf
    // never reaches the node schema and a fold of none never reaches the node label. It is checked
    // here directly instead.
    for (node_label, node, empty_label, empty) in [
        (
            "lineage-node",
            crate::canonical::schema("state-lineage-node", 1).expect("a schema"),
            "lineage-empty",
            crate::canonical::schema("state-lineage-root", 1).expect("a schema"),
        ),
        (
            "encoding-map-node",
            crate::canonical::schema("state-encoding-map-node", 1).expect("a schema"),
            "encoding-map-empty",
            crate::canonical::schema("state-encoding-map", 1).expect("a schema"),
        ),
        (
            "state-block-replica-node",
            crate::canonical::schema("state-block-replica-node", 1).expect("a schema"),
            "state-block-replica-root-empty",
            crate::canonical::schema("state-block-replica-root", 1).expect("a schema"),
        ),
    ] {
        assert_ne!(
            node, empty,
            "{node_label} and {empty_label} share a schema, so an empty root and an internal node \
             are in one domain"
        );

        let leaves = vec![hash("leaf-one"), hash("leaf-two")];
        let folded = crate::canonical::merkle_fold(
            leaves,
            node_label,
            node.clone(),
            empty_label,
            empty.clone(),
        )
        .expect("a root");
        let none = crate::canonical::merkle_fold(
            Vec::new(),
            node_label,
            node.clone(),
            empty_label,
            empty.clone(),
        )
        .expect("an empty root");
        assert_eq!(folded.domain(), &node);
        assert_eq!(none.domain(), &empty);
        assert_ne!(folded, none);
    }
}

// ---- the P01 store ---------------------------------------------------------------------------------

#[test]
fn every_publication_kind_round_trips_and_is_its_own_slot() {
    use super::p01::{Publication, PublicationKind, SecurityScope, StateStore, StepKind};

    // `Convolution` and `Recurrent` had no constructor anywhere in the workspace: the store's
    // enum carried three arms and one of them had ever been written. A kind nothing constructs is
    // an arm nothing has executed, and the store keys its publications by kind — so "one slot per
    // kind" was a claim about a map that had only ever held one key.
    let scope = SecurityScope::new(4, 5);
    let mut store = StateStore::new();
    let genesis = store.create(scope).expect("genesis");
    let kinds = [
        PublicationKind::KvCache,
        PublicationKind::Convolution,
        PublicationKind::Recurrent,
    ];
    let prepared = store
        .prepare(
            scope,
            genesis,
            StepKind::PrefillChunk,
            kinds
                .iter()
                .enumerate()
                .map(|(index, kind)| Publication {
                    kind: *kind,
                    bytes: vec![index as u8 + 1],
                })
                .collect(),
        )
        .expect("prepare");
    store.commit(prepared).expect("commit");

    for (index, kind) in kinds.iter().enumerate() {
        assert_eq!(
            store.read(scope, *kind),
            Ok(Some(&[index as u8 + 1][..])),
            "{kind:?} did not come back as its own publication"
        );
    }
    // Distinct kinds are distinct slots, which is the property the enum exists for.
    assert_ne!(
        store.read(scope, PublicationKind::Convolution),
        store.read(scope, PublicationKind::Recurrent)
    );
}

#[test]
fn the_p01_store_behaves_as_it_did() {
    use super::p01::{
        Publication, PublicationKind, SecurityScope, StateAnchor, StateError, StateStore, StepKind,
    };

    // The two tests TF-P01-015 shipped, with their assertions unchanged. What changed is what is
    // underneath: an anchor is a `StateVersion` and a commit is a compare-and-swap.
    let scope = SecurityScope::new(1, 2);
    let mut store = StateStore::new();
    let genesis = store.create(scope).expect("genesis");
    let prepared = store
        .prepare(
            scope,
            genesis,
            StepKind::PrefillChunk,
            vec![Publication {
                kind: PublicationKind::KvCache,
                bytes: vec![7],
            }],
        )
        .expect("prepare");
    assert_eq!(store.read(scope, PublicationKind::KvCache), Ok(None));
    assert_eq!(store.commit(prepared), Ok(StateAnchor { version: 1 }));
    assert_eq!(
        store.read(scope, PublicationKind::KvCache),
        Ok(Some(&[7][..]))
    );

    let scope = SecurityScope::new(1, 3);
    let mut store = StateStore::new();
    let genesis = store.create(scope).expect("genesis");
    assert_eq!(
        store.read(SecurityScope::new(9, 2), PublicationKind::KvCache),
        Err(StateError::UnknownScope)
    );
    assert!(matches!(
        store.prepare(
            scope,
            genesis,
            StepKind::PrefillChunk,
            vec![
                Publication {
                    kind: PublicationKind::KvCache,
                    bytes: vec![1]
                },
                Publication {
                    kind: PublicationKind::KvCache,
                    bytes: vec![2]
                },
            ],
        ),
        Err(StateError::DuplicatePublication(PublicationKind::KvCache))
    ));
    let prepared = store
        .prepare(scope, genesis, StepKind::PrefillChunk, Vec::new())
        .expect("prepare");
    store.commit(prepared).expect("commit");
    assert!(matches!(
        store.prepare(scope, genesis, StepKind::Decode, Vec::new()),
        Err(StateError::StaleAnchor)
    ));

    // The one new behaviour, stated in the module's documentation: zero is not an identity.
    let mut store = StateStore::new();
    assert_eq!(
        store.create(SecurityScope::new(0, 1)).map(|_| ()),
        Err(StateError::ZeroIdentity)
    );
    assert_eq!(
        store.create(SecurityScope::new(1, 0)).map(|_| ()),
        Err(StateError::ZeroIdentity)
    );

    // And the versioned surface underneath is real: the store's scope has a writer epoch.
    let scope = SecurityScope::new(4, 5);
    let mut store = StateStore::new();
    store.create(scope).expect("genesis");
    assert!(store.writer_epoch(scope).is_some());
}

// ---- structure -------------------------------------------------------------------------------------

#[test]
fn the_state_crate_depends_on_exactly_these_crates() {
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the crate reads its own manifest");
    let mut section = String::new();
    let mut dependencies = Vec::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line.to_owned();
            continue;
        }
        // `[dependencies]` only. A dev-dependency is not something the shipped library carries,
        // and the rule this test keeps is about what the library depends on.
        if section == "[dependencies]"
            && !line.is_empty()
            && !line.starts_with('#')
            && let Some((name, _)) = line.split_once('=')
        {
            // `sha2.workspace = true` names the crate before the dot.
            let name = name.trim().split('.').next().unwrap_or("").to_owned();
            dependencies.push(name);
        }
    }
    dependencies.sort();
    assert_eq!(
        dependencies,
        vec![
            "sha2".to_owned(),
            "tenta-core-types".to_owned(),
            "tenta-device".to_owned(),
            "tenta-ir".to_owned(),
            "tenta-memory".to_owned(),
            "tenta-plan".to_owned(),
            "tenta-quant".to_owned(),
            "tenta-tensor".to_owned(),
        ],
        "the state runtime grew a dependency nobody in this card asked for"
    );
    // And the dev-dependencies, separately, so adding one is still a decision rather than a
    // side effect.
    let mut development = Vec::new();
    let mut section = String::new();
    for line in manifest.lines() {
        let line = line.trim();
        if line.starts_with('[') {
            section = line.to_owned();
            continue;
        }
        if section == "[dev-dependencies]"
            && !line.is_empty()
            && !line.starts_with('#')
            && let Some((name, _)) = line.split_once('=')
        {
            development.push(name.trim().split('.').next().unwrap_or("").to_owned());
        }
    }
    development.sort();
    assert!(development.is_empty());
    // No backend, and no cache: the cache runtime consumes this crate, not the other way round.
    for forbidden in [
        "backends/",
        "tenta-cache",
        "tenta-scheduler",
        "tenta-serving",
    ] {
        assert!(
            !manifest.contains(forbidden),
            "the state runtime depends on {forbidden}"
        );
    }
}

#[test]
fn nothing_outside_the_tests_unwraps() {
    // The same directory walk as the publication sweep, for the same reason: a list of file names
    // stops covering the crate the day a file is added to it.
    for (name, file) in library_sources() {
        let code = code_only(&file);
        for forbidden in [
            ".unwrap()",
            ".expect(",
            "panic!(",
            "unreachable!(",
            "todo!(",
        ] {
            assert!(!code.contains(forbidden), "{name} contains {forbidden}");
        }
    }
}
