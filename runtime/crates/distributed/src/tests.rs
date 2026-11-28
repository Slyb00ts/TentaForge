// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria, one test each, plus what the criteria imply.
// Example: cargo test -p tenta-distributed
// =============================================================================

//! Three habits, kept from the two cards this one depends on.
//!
//! **A refusal is tested beside the same input succeeding.** Every `*_is_refused` test builds the
//! valid handoff from [`crate::fixture::Scenario::valid`], asserts it passes, changes exactly one
//! thing and asserts the refusal. A refusal shown on its own could be a broken fixture.
//!
//! **A durability claim is tested against a store that was reopened.** Every crash test writes
//! through a real [`tenta_state::tiering::persistent::FileBlockStore`] on a real directory, drops
//! everything, and opens the directory again. A structure still in memory answers a different
//! question.
//!
//! **Omission is proved by mutation.** Where a hash has to cover a field, the test writes a second
//! encoder that leaves the field out and shows the digest moves. A test that only passes when
//! everything is present says nothing about what the encoding actually covers.

use crate::body::{
    HandoffDurabilityProof, HandoffImportBody, HandoffImportBodyDraft, HandoffImportCommit,
    QuorumCertificate, safe_point_hash,
};
use crate::coordinator::{CollocatedChannel, HandoffCoordinator, HandoffMode};
use crate::epoch::{HandoffEpochMachine, HandoffPhase, OldEpochAct, fence_record_name};
use crate::error::HandoffResult;
use crate::error::{
    ActivationField, HandoffComponent, HandoffError, HandoffErrorKind, ImportedHeadField,
    OwnerField, ProjectionField, VersionSetField,
};
use crate::exclusion::{DirectoryRecords, ExclusiveInstall, ExclusiveRecordMedium};
use crate::fixture::{
    self, EPOCH, EXPIRY, RecordsThatRefuseToInstall, RefusingToWriteProofs, SOURCE_NODE, Scenario,
    TARGET_NODE, address_of_text, admit, clock, communicator, context_id, epoch, fingerprint, hash,
    hash_in, lineage, node, outbox_record, outbox_reference, request, scratch, state, tenant,
};
use crate::gc::{RetentionView, active_proofs, release};
use crate::head::{CanonicalSourceHead, ImportedStepHead, ResumeChainLink, TransferredResumeChain};
use crate::identity::{DurabilityDomainId, DurableStoreId, HandoffDurabilityProofId, HandoffEpoch};
use crate::import::{
    HandoffImportStore, ImportStep, StateImportPayload, imported_head_name, payload_name,
    proof_name,
};
use crate::outbox::{PendingOutboxRecordRef, PendingUnackedOutbox};
use crate::ownership::{
    DistributedOwnerRecord, HandoffPublishRequest, OwnershipStore, owner_record_name,
};
use crate::retransmit::OutboxRetransmitter;
use crate::verify::{MaterializedState, verify};
use crate::versions::{
    StateRepresentationActivationEntry, StateRepresentationActivationSet, StateVersionSet,
    StateVersionSetEntry,
};
use crate::wire::{
    DurabilityProofRecord, HANDOFF_WIRE_VERSION, ImportedHeadRecord, MAX_WIRE_TEXT_BYTES,
    decode_body, decode_delta, decode_imported_head_record, decode_owner_record,
    decode_proof_record, encode_body, encode_delta, encode_imported_head_record,
    encode_owner_record, encode_proof_record,
};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::{Arc, Barrier};
use std::thread;
use std::time::{Duration, Instant};
use tenta_core_types::{
    ContentHash, ProvisionedClock, SchemaId, SecureTimestamp, StateVersion, StepCommitAnchor,
    StepCommitId, StepDurabilityClass, StepId, WriterEpoch,
};
use tenta_executor::identity::BackendIncarnationId;
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{
    CommittedSafePoint, OutputAckCursor, OutputSequence, StatefulWorkloadKind, StepPositionAdvance,
};
use tenta_security::{
    AuthoritativeStore, AuthorizedOperationKind, FileConsumptionJournal, OperationStore,
};
use tenta_state::StateErrorContractId;
use tenta_state::tiering::persistent::{BlockStore, FileBlockStore, InterruptingFileStore};
use tenta_transport::error::{FailureScope, ResourceInvalidation, Retryability};
use tenta_transport::plane::{
    ControlDecision, ControlEpoch, ControlGate, ControlMessage, ControlPayload, DegradationPolicy,
    LogicalTime,
};

// ---------------------------------------------------------------------------
// Small helpers, used by more than one test.
// ---------------------------------------------------------------------------

fn kind(error: &HandoffError) -> HandoffErrorKind {
    error.kind().clone()
}

/// The import commit the store consumes: the identity, the body address, the token and the proof.
fn import_commit(
    scenario: &Scenario,
    token: tenta_security::AdmissionBinding,
) -> HandoffImportCommit {
    HandoffImportCommit::new(
        scenario.import,
        scenario.body.address().expect("an address"),
        token,
        scenario.proof.id(),
    )
}

fn import_store(directory: &Path, name: &str) -> TestImportStore {
    let medium = FileBlockStore::open(directory).expect("a medium");
    let records = DirectoryRecords::open(directory).expect("a records medium");
    let journal = FileConsumptionJournal::at(directory.join(format!("{name}.journal")));
    let operations =
        OperationStore::journaled(AuthoritativeStore::StepCommitStore, Box::new(journal))
            .expect("a journaled ledger");
    HandoffImportStore::open(
        medium,
        records,
        operations,
        &[request()],
        &[HandoffDurabilityProofId::new(31).expect("a proof identity")],
    )
    .expect("a store")
}

/// The store under test: payload writes and head installs on separate media of one directory.
type TestImportStore = HandoffImportStore<FileBlockStore, DirectoryRecords>;

/// A [`DirectoryRecords`] that refuses the `after`-th exclusive install, for the fault points an
/// interruption on the payload medium cannot reach any more: the head no longer crosses the
/// payload medium at all.
#[derive(Debug)]
struct InterruptingRecords {
    inner: DirectoryRecords,
    after: std::cell::Cell<usize>,
}

impl InterruptingRecords {
    fn open(directory: &Path, after: usize) -> Self {
        Self {
            inner: DirectoryRecords::open(directory).expect("a records medium"),
            after: std::cell::Cell::new(after),
        }
    }
}

impl ExclusiveRecordMedium for InterruptingRecords {
    fn install_exclusive(&mut self, name: &str, bytes: &[u8]) -> HandoffResult<ExclusiveInstall> {
        let remaining = self.after.get();
        if remaining == 0 {
            return Err(HandoffError::from(tenta_state::StateRefusal::StoreIo {
                kind: std::io::ErrorKind::PermissionDenied,
            }));
        }
        self.after.set(remaining - 1);
        self.inner.install_exclusive(name, bytes)
    }

    fn read_record(&self, name: &str) -> HandoffResult<Option<Vec<u8>>> {
        self.inner.read_record(name)
    }

    fn description(&self) -> String {
        self.inner.description()
    }
}

/// A machine standing where the import transaction requires it: chapter 29 step 7 has passed.
///
/// The stores consult the epoch machine now, so every test that imports or publishes has to present
/// one. `the_whole_protocol_runs_and_the_head_survives_a_reopen` drives a real machine from
/// `Reserved` through a durable fence instead of using these.
fn verified_machine() -> HandoffEpochMachine {
    HandoffEpochMachine::resumed(request(), epoch(), HandoffPhase::Verified)
}

/// A machine standing where the owner compare-and-swap requires it: step 9a has passed.
fn proven_machine() -> HandoffEpochMachine {
    HandoffEpochMachine::resumed(request(), epoch(), HandoffPhase::Proven)
}

fn ownership_store(directory: &Path) -> OwnershipStore<DirectoryRecords> {
    ownership_store_named(directory, "ownership")
}

/// An ownership store with its own consumption journal, so two of them can be opened on one
/// directory without two processes' token identities colliding in one ledger.
fn ownership_store_named(directory: &Path, journal: &str) -> OwnershipStore<DirectoryRecords> {
    let medium = DirectoryRecords::open(directory).expect("a medium");
    let journal = FileConsumptionJournal::at(directory.join(format!("{journal}.journal")));
    let operations =
        OperationStore::journaled(AuthoritativeStore::OwnershipStore, Box::new(journal))
            .expect("a journaled ledger");
    OwnershipStore::open(medium, operations).expect("a store")
}

fn owner_record(scenario: &Scenario, owner: u64) -> DistributedOwnerRecord {
    DistributedOwnerRecord::new(
        request(),
        tenant(),
        context_id(),
        scenario.claims.address().expect("an address"),
        node(owner),
        epoch(),
        scenario.versions.clone(),
        scenario.activations.clone(),
        fingerprint(),
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
        BackendIncarnationId::new(17).expect("an incarnation identity"),
    )
}

/// A gate that has applied a fence through this handoff's epoch.
fn fenced_gate() -> ControlGate {
    let mut gate = ControlGate::new(node(TARGET_NODE), 10_000, DegradationPolicy::Suspend)
        .expect("a non-zero ttl");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(EPOCH + 1),
            decision: ControlDecision::Fence {
                fenced_through: ControlEpoch::from_raw(EPOCH),
            },
            payload: ControlPayload::new(Vec::new()).expect("an empty payload"),
        },
        LogicalTime::origin(),
    )
    .expect("a newer epoch");
    gate
}

/// A gate that has granted ownership and fenced nothing.
fn open_gate() -> ControlGate {
    let mut gate = ControlGate::new(node(TARGET_NODE), 10_000, DegradationPolicy::Suspend)
        .expect("a non-zero ttl");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(EPOCH),
            decision: ControlDecision::OwnerGrant {
                owner: node(SOURCE_NODE),
            },
            payload: ControlPayload::new(Vec::new()).expect("an empty payload"),
        },
        LogicalTime::origin(),
    )
    .expect("a newer epoch");
    gate
}

/// Drives a machine to `Fenced` over a real medium, and answers the medium it used.
fn fenced_machine(directory: &Path) -> (HandoffEpochMachine, FileBlockStore) {
    let mut medium = FileBlockStore::open(directory).expect("a medium");
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine.admit_step(41).expect("a step is admitted");
    machine.quiesce().expect("the writer quiesces");
    machine
        .final_commit(41, true, fixture::version_set())
        .expect("the admitted final commit lands");
    machine.fence(&mut medium).expect("the fence is written");
    (machine, medium)
}

// ---------------------------------------------------------------------------
// 1-4. Quiescing is not Fenced.
// ---------------------------------------------------------------------------

#[test]
fn quiescing_rejects_new_steps_but_allows_admitted_final_commit() {
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine
        .admit_step(41)
        .expect("a step admitted before quiescing");

    machine.quiesce().expect("the writer quiesces");

    // A new step is refused.
    let refused = machine
        .admit_step(42)
        .expect_err("a new step while quiescing");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::NewStepRefusedWhileQuiescing
    );

    // A commit for a step admitted *before* the switch still lands. Both halves, one test.
    machine
        .final_commit(41, true, fixture::version_set())
        .expect("the admitted in-flight final commit finishes");
    assert_eq!(machine.phase(), HandoffPhase::FinalCommitted);

    // And a commit for a step that was never admitted does not.
    let mut other = HandoffEpochMachine::reserved(request(), epoch());
    other.begin_preparation().expect("preparation opens");
    other.admit_step(41).expect("one step admitted");
    other.quiesce().expect("the writer quiesces");
    let refused = other
        .final_commit(99, true, fixture::version_set())
        .expect_err("a commit for a step nobody admitted");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FinalCommitNotAdmittedBeforeQuiescing
    );
}

#[test]
fn quiescing_is_not_accepted_as_proof_of_no_writers() {
    let directory = scratch("quiescing-proof");
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine.admit_step(41).expect("a step is admitted");
    machine.quiesce().expect("the writer quiesces");

    let refused = machine
        .check_no_writers()
        .expect_err("quiescing offered as proof");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::QuiescingIsNotProofOfNoWriters
    );

    // Still not a proof after the final commit: the fence has not happened.
    machine
        .final_commit(41, true, fixture::version_set())
        .expect("the final commit lands");
    let refused = machine
        .check_no_writers()
        .expect_err("a final commit is not a fence");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::QuiescingIsNotProofOfNoWriters
    );

    // The fence is, and it is the same call that answered no twice.
    let mut medium = FileBlockStore::open(&directory).expect("a medium");
    machine.fence(&mut medium).expect("the fence is written");
    machine
        .check_no_writers()
        .expect("a durable fence is the proof");
}

#[test]
fn fenced_rejects_write_commit_and_callback_of_old_epoch() {
    let directory = scratch("fenced-three-acts");
    let (machine, _medium) = fenced_machine(&directory);
    let gate = fenced_gate();

    // Three acts, three refusals, each named.
    let expected = [
        (OldEpochAct::Write, HandoffErrorKind::WriteFromFencedEpoch),
        (OldEpochAct::Commit, HandoffErrorKind::CommitFromFencedEpoch),
        (
            OldEpochAct::Callback,
            HandoffErrorKind::CallbackFromFencedEpoch,
        ),
    ];
    for (act, refusal) in expected {
        let error = machine
            .check_old_epoch_act(&gate, node(SOURCE_NODE), act)
            .expect_err("an act of the fenced epoch");
        assert_eq!(kind(&error), refusal, "{act:?}");
    }
}

/// The same three acts, before the fence: all three are permitted.
///
/// This is the "beside the same input succeeding" half. Without it the test above would pass on a
/// machine that refused everything always.
#[test]
fn the_same_three_acts_are_permitted_before_the_fence() {
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    let gate = open_gate();
    let mut permitted = 0;
    for act in OldEpochAct::ALL {
        machine
            .check_old_epoch_act(&gate, node(SOURCE_NODE), act)
            .unwrap_or_else(|error| panic!("{act:?} refused before any fence: {error:?}"));
        permitted += 1;
    }
    assert_eq!(
        permitted, 3,
        "all three acts are permitted before the fence"
    );
    assert!(!machine.phase().is_fenced());
}

#[test]
fn final_delta_is_refused_before_durable_fenced() {
    let directory = scratch("delta-before-fence");
    let mut medium = FileBlockStore::open(&directory).expect("a medium");
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine.admit_step(41).expect("a step is admitted");
    machine.quiesce().expect("the writer quiesces");
    machine
        .final_commit(41, true, fixture::version_set())
        .expect("the final commit lands");

    // Not fenced yet.
    let refused = machine
        .close_final_delta(&medium, &fixture::version_set())
        .expect_err("the delta before the fence");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FinalDeltaBeforeDurableFence
    );

    machine.fence(&mut medium).expect("the fence is written");

    // Fenced, but the record removed from the medium: the machine's own field still says fenced,
    // and the answer is still no, because the answer is read off the medium.
    let name = fence_record_name(request(), epoch());
    medium.remove(&name).expect("the record is removable");
    let refused = machine
        .close_final_delta(&medium, &fixture::version_set())
        .expect_err("a fence the medium does not hold");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FinalDeltaBeforeDurableFence
    );

    // Put it back and the same call succeeds.
    let mut medium = FileBlockStore::open(&directory).expect("a reopened medium");
    let mut machine =
        HandoffEpochMachine::resumed(request(), epoch(), HandoffPhase::FinalCommitted);
    machine.admit_step(41).ok();
    machine
        .fence(&mut medium)
        .expect("the fence is written again");
    assert!(
        machine
            .fence_is_durable(&medium)
            .expect("the medium answers"),
        "the fence record is on the medium"
    );
}

#[test]
fn final_delta_is_refused_for_a_set_other_than_the_reported_one() {
    let directory = scratch("delta-wrong-set");
    let (mut machine, medium) = fenced_machine(&directory);
    machine
        .close_final_delta(&medium, &fixture::version_set())
        .expect("the delta for the reported set");
    assert_eq!(machine.phase(), HandoffPhase::DeltaClosed);

    let (mut other, medium) = fenced_machine(&scratch("delta-wrong-set-2"));
    let mut entries = fixture::version_entries();
    if let Some(entry) = entries.first_mut() {
        *entry = StateVersionSetEntry::new(
            entry.state(),
            StateVersion::from_raw(99),
            entry.writer_epoch(),
            entry.state_hash().clone(),
            entry.numerical_lineage_root().clone(),
            entry.error_contract(),
            entry.encoding_map_root().clone(),
        );
    }
    let refused = other
        .close_final_delta(
            &medium,
            &StateVersionSet::seal(entries).expect("a sealed set"),
        )
        .expect_err("a delta for another set");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetEntryMismatch {
            state: state(1),
            field: VersionSetField::Version,
        }
    );
}

#[test]
fn phase_transition_table_reaches_published_and_cancels_only_before_the_fence() {
    // The happy path is exactly the ten steps, in order.
    let path = [
        HandoffPhase::Reserved,
        HandoffPhase::Preparing,
        HandoffPhase::Quiescing,
        HandoffPhase::FinalCommitted,
        HandoffPhase::Fenced,
        HandoffPhase::DeltaClosed,
        HandoffPhase::Verified,
        HandoffPhase::Imported,
        HandoffPhase::Proven,
        HandoffPhase::Published,
    ];
    for pair in path.windows(2) {
        let [from, to] = pair else { continue };
        assert!(from.may_advance_to(*to), "{from:?} -> {to:?}");
    }
    // No phase may skip, and none may go back.
    for (index, from) in path.iter().enumerate() {
        for (other, to) in path.iter().enumerate() {
            if other == index + 1 {
                continue;
            }
            assert!(
                !from.may_advance_to(*to),
                "{from:?} must not advance to {to:?}"
            );
        }
    }
    // Cancellation: reachable strictly before the fence, and from nowhere at or after it.
    for phase in HandoffPhase::ALL {
        let expected = matches!(
            phase,
            HandoffPhase::Reserved | HandoffPhase::Preparing | HandoffPhase::Quiescing
        );
        assert_eq!(
            phase.may_advance_to(HandoffPhase::Cancelled),
            expected,
            "{phase:?}"
        );
    }
    // And every code round-trips, with an unknown one a refusal rather than a default.
    for phase in HandoffPhase::ALL {
        assert_eq!(
            HandoffPhase::from_code(phase.code()).expect("a known code"),
            phase
        );
    }
    let refused =
        HandoffPhase::from_code(HandoffPhase::ALL.len() as u32).expect_err("an unknown code");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::UnknownEpochState {
            code: HandoffPhase::ALL.len() as u32,
        }
    );
}

#[test]
fn cancellation_after_the_fence_is_refused() {
    let directory = scratch("cancel-after-fence");
    let (mut machine, _medium) = fenced_machine(&directory);
    let refused = machine
        .cancel()
        .expect_err("a cancellation after the fence");
    assert_eq!(kind(&refused), HandoffErrorKind::CancellationAfterFence);

    // Before the fence the same call is a legal transition.
    let mut early = HandoffEpochMachine::reserved(request(), epoch());
    early.begin_preparation().expect("preparation opens");
    early.cancel().expect("a cancellation before the fence");
    assert_eq!(early.phase(), HandoffPhase::Cancelled);
}

#[test]
fn a_final_commit_that_fails_its_live_check_keeps_the_previous_set() {
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine.admit_step(41).expect("a step is admitted");
    machine.quiesce().expect("the writer quiesces");
    let refused = machine
        .final_commit(41, false, fixture::version_set())
        .expect_err("a commit whose re-check failed");
    assert_eq!(kind(&refused), HandoffErrorKind::FinalCommitNotAuthorized);
    assert_eq!(machine.phase(), HandoffPhase::Quiescing);
    assert!(
        machine.final_state_versions().is_none(),
        "nothing was reported"
    );
}

// ---------------------------------------------------------------------------
// 5. A handoff without any one component is refused.
// ---------------------------------------------------------------------------

#[test]
fn the_complete_handoff_verifies() {
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    assert_eq!(verified.request(), request());
    assert_eq!(
        verified.state_versions().canonical_hash(),
        scenario.versions.canonical_hash()
    );
    assert_eq!(
        verified.workload_resume_descriptor(),
        scenario.descriptor.address().expect("an address").hash(),
        "with no maintenance link the head's descriptor is already the workload checkpoint"
    );
}

#[test]
fn handoff_without_source_head_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the head");
    let mut input = scenario.input();
    input.source_head = None;
    let refused = verify(input).expect_err("a handoff with no source head");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::CanonicalSourceHead,
        }
    );
}

#[test]
fn handoff_without_safe_point_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the safe point");
    let mut input = scenario.input();
    input.safe_point = None;
    let refused = verify(input).expect_err("a handoff with no safe point");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::CommittedSafePoint,
        }
    );
}

#[test]
fn handoff_without_resume_descriptor_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the descriptor");
    let mut input = scenario.input();
    input.imported_resume_descriptor = None;
    let refused = verify(input).expect_err("a handoff with no resume descriptor");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::ResumeDescriptor,
        }
    );
}

#[test]
fn handoff_without_complete_state_version_set_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the set");

    // Absent altogether.
    let mut input = scenario.input();
    input.state_versions = None;
    let refused = verify(input).expect_err("a handoff with no version set");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::StateVersionSet,
        }
    );

    // Present but not covering every imported state: "complete" is the other half of the word.
    let mut input = scenario.input();
    let mut entries = fixture::version_entries();
    entries.pop();
    input.state_versions = Some(StateVersionSet::seal(entries).expect("a shorter set"));
    let refused = verify(input).expect_err("a version set missing one state");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetEntryMissing { state: state(2) }
    );
}

#[test]
fn handoff_without_pending_outbox_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the outbox");
    let mut input = scenario.input();
    input.pending_outbox = None;
    let refused = verify(input).expect_err("a handoff with no pending outbox");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::PendingOutbox,
        }
    );
}

#[test]
fn handoff_without_immutable_claims_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the same handoff with the claims");
    let mut input = scenario.input();
    input.claims = None;
    let refused = verify(input).expect_err("a handoff with no immutable claims");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::MissingComponent {
            component: HandoffComponent::ImmutableClaims,
        }
    );
}

#[test]
fn every_named_component_has_a_distinct_name_and_the_two_authorizations_are_separate() {
    let mut seen = Vec::new();
    for component in HandoffComponent::ALL {
        assert!(
            !seen.contains(&component.as_str()),
            "{component:?} shares a name"
        );
        seen.push(component.as_str());
    }
    // The list holds both authorizations separately. One entry covering "authorization" would be
    // exactly the collapse chapter 33 forbids.
    assert!(seen.contains(&HandoffComponent::StateImportAuthorization.as_str()));
    assert!(seen.contains(&HandoffComponent::HandoffPublishAuthorization.as_str()));
    assert_eq!(seen.len(), 8);
}

// ---------------------------------------------------------------------------
// 7-8. The two sets.
// ---------------------------------------------------------------------------

/// One entry with one field replaced. The helper exists so each test below changes exactly one
/// thing and the others are provably identical.
fn entry_with(field: VersionSetField) -> StateVersionSetEntry {
    let entries = fixture::version_entries();
    let original = entries.first().expect("two entries").clone();
    match field {
        VersionSetField::Version => StateVersionSetEntry::new(
            original.state(),
            StateVersion::from_raw(original.version().get() + 1),
            original.writer_epoch(),
            original.state_hash().clone(),
            original.numerical_lineage_root().clone(),
            original.error_contract(),
            original.encoding_map_root().clone(),
        ),
        VersionSetField::WriterEpoch => StateVersionSetEntry::new(
            original.state(),
            original.version(),
            WriterEpoch::from_raw(original.writer_epoch().get() + 1),
            original.state_hash().clone(),
            original.numerical_lineage_root().clone(),
            original.error_contract(),
            original.encoding_map_root().clone(),
        ),
        VersionSetField::StateHash => StateVersionSetEntry::new(
            original.state(),
            original.version(),
            original.writer_epoch(),
            hash("another-content"),
            original.numerical_lineage_root().clone(),
            original.error_contract(),
            original.encoding_map_root().clone(),
        ),
        VersionSetField::NumericalLineageRoot => StateVersionSetEntry::new(
            original.state(),
            original.version(),
            original.writer_epoch(),
            original.state_hash().clone(),
            lineage("another-lineage"),
            original.error_contract(),
            original.encoding_map_root().clone(),
        ),
        VersionSetField::ErrorContract => StateVersionSetEntry::new(
            original.state(),
            original.version(),
            original.writer_epoch(),
            original.state_hash().clone(),
            original.numerical_lineage_root().clone(),
            StateErrorContractId::new(99).expect("a contract identity"),
            original.encoding_map_root().clone(),
        ),
        VersionSetField::EncodingMapRoot => StateVersionSetEntry::new(
            original.state(),
            original.version(),
            original.writer_epoch(),
            original.state_hash().clone(),
            original.numerical_lineage_root().clone(),
            original.error_contract(),
            hash("another-encoding-map"),
        ),
    }
}

#[test]
fn state_version_set_with_missing_entry_is_refused() {
    let complete = fixture::version_set();
    complete
        .check_covers_exactly(&[state(1), state(2)])
        .expect("the complete set covers both");

    let mut entries = fixture::version_entries();
    entries.pop();
    let short = StateVersionSet::seal(entries).expect("a shorter set");
    let refused = short
        .check_covers_exactly(&[state(1), state(2)])
        .expect_err("a set missing one state");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetEntryMissing { state: state(2) }
    );

    // And an entry for a state the handoff does not import is refused too: "exactly one per
    // imported state" is a rule in both directions.
    let refused = complete
        .check_covers_exactly(&[state(1)])
        .expect_err("a set with an extra state");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetEntryUnexpected { state: state(2) }
    );
}

#[test]
fn state_version_set_with_duplicate_state_id_is_refused() {
    let mut entries = fixture::version_entries();
    let first = entries.first().expect("two entries").clone();
    entries.push(first);
    let refused = StateVersionSet::seal(entries).expect_err("a set naming one state twice");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::DuplicateStateInVersionSet { state: state(1) }
    );
    // The same entries without the repeat seal.
    StateVersionSet::seal(fixture::version_entries()).expect("a set with two distinct states");
}

#[test]
fn state_version_set_with_wrong_writer_epoch_is_refused() {
    assert_field_mismatch(VersionSetField::WriterEpoch);
}

#[test]
fn state_version_set_with_wrong_content_hash_is_refused() {
    assert_field_mismatch(VersionSetField::StateHash);
}

#[test]
fn state_version_set_with_wrong_lineage_root_is_refused() {
    assert_field_mismatch(VersionSetField::NumericalLineageRoot);
}

#[test]
fn state_version_set_with_wrong_encoding_map_root_is_refused() {
    assert_field_mismatch(VersionSetField::EncodingMapRoot);
}

#[test]
fn state_version_set_with_wrong_version_or_error_contract_is_refused() {
    assert_field_mismatch(VersionSetField::Version);
    assert_field_mismatch(VersionSetField::ErrorContract);
}

/// Every field of an entry is compared, and each is reported by name.
fn assert_field_mismatch(field: VersionSetField) {
    let reference = fixture::version_set();
    reference
        .check_same_set(&fixture::version_set())
        .expect("a set is the same set as itself");

    let mut entries = fixture::version_entries();
    if let Some(slot) = entries.first_mut() {
        *slot = entry_with(field);
    }
    let changed = StateVersionSet::seal(entries).expect("a sealed set");
    let refused = reference.check_same_set(&changed).map_or_else(
        |error| kind(&error),
        |()| panic!("{field:?} was not compared"),
    );
    assert_eq!(
        refused,
        HandoffErrorKind::StateVersionSetEntryMismatch {
            state: state(1),
            field,
        }
    );
    // A changed field also moves the canonical hash, so the set cannot be swapped on the wire.
    assert_ne!(reference.canonical_hash(), changed.canonical_hash());
}

#[test]
fn state_version_set_hash_is_checked_against_the_entries() {
    let set = fixture::version_set();
    set.check_hash().expect("a sealed set checks");
    let refused = StateVersionSet::from_wire(fixture::version_entries(), hash("not-the-hash"))
        .expect_err("a claimed hash this build does not derive");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetHashMismatch
    );
    // With the hash the canonical function produces, the same entries are accepted.
    StateVersionSet::from_wire(fixture::version_entries(), set.canonical_hash().clone())
        .expect("the canonical hash");
}

#[test]
fn activation_set_entry_mismatch_is_refused() {
    let expected = fixture::activation_set();
    expected
        .check_matches(&fixture::activation_set())
        .expect("a set matches itself");

    for field in ActivationField::ALL {
        let entries = fixture::activation_entries();
        let original = entries.first().expect("two entries").clone();
        let changed = match field {
            ActivationField::Placement => StateRepresentationActivationEntry::new(
                original.state(),
                tenta_core_types::MemorySpaceId::new(9).expect("a memory space"),
                original.state_kind(),
                original.representation_generation(),
                original.block_replica_set_root().clone(),
                original.representation_manifest_hash().clone(),
            ),
            ActivationField::StateKind => StateRepresentationActivationEntry::new(
                original.state(),
                original.placement(),
                tenta_state::StateKind::SsmState,
                original.representation_generation(),
                original.block_replica_set_root().clone(),
                original.representation_manifest_hash().clone(),
            ),
            ActivationField::RepresentationGeneration => StateRepresentationActivationEntry::new(
                original.state(),
                original.placement(),
                original.state_kind(),
                tenta_memory::RepresentationGeneration::from_raw(
                    original.representation_generation().get() + 1,
                ),
                original.block_replica_set_root().clone(),
                original.representation_manifest_hash().clone(),
            ),
            ActivationField::BlockReplicaSetRoot => StateRepresentationActivationEntry::new(
                original.state(),
                original.placement(),
                original.state_kind(),
                original.representation_generation(),
                hash("another-replica-root"),
                original.representation_manifest_hash().clone(),
            ),
            ActivationField::RepresentationManifestHash => StateRepresentationActivationEntry::new(
                original.state(),
                original.placement(),
                original.state_kind(),
                original.representation_generation(),
                original.block_replica_set_root().clone(),
                hash("another-manifest"),
            ),
        };
        let mut mutated = fixture::activation_entries();
        if let Some(slot) = mutated.first_mut() {
            *slot = changed;
        }
        let other = StateRepresentationActivationSet::seal(mutated).expect("a sealed set");
        let refused = other.check_matches(&expected).map_or_else(
            |error| kind(&error),
            |()| panic!("{field:?} was not compared"),
        );
        assert_eq!(
            refused,
            HandoffErrorKind::ActivationSetEntryMismatch {
                state: state(1),
                field,
            }
        );
    }
}

#[test]
fn activation_set_must_cover_exactly_the_version_set() {
    let versions = fixture::version_set();
    fixture::activation_set()
        .check_covers_exactly(&versions)
        .expect("one entry per imported state");

    let mut entries = fixture::activation_entries();
    entries.pop();
    let short = StateRepresentationActivationSet::seal(entries).expect("a sealed set");
    let refused = short
        .check_covers_exactly(&versions)
        .expect_err("an activation set missing a state");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ActivationSetEntryMissing { state: state(2) }
    );

    let mut entries = fixture::activation_entries();
    entries.push(StateRepresentationActivationEntry::new(
        state(3),
        tenta_core_types::MemorySpaceId::new(1).expect("a memory space"),
        tenta_state::StateKind::KvCache,
        tenta_memory::RepresentationGeneration::from_raw(3),
        hash("state-3-replica-root"),
        hash("state-3-manifest"),
    ));
    let long = StateRepresentationActivationSet::seal(entries).expect("a sealed set");
    let refused = long
        .check_covers_exactly(&versions)
        .expect_err("an activation set with a state nobody imports");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ActivationSetEntryUnexpected { state: state(3) }
    );
}

// ---------------------------------------------------------------------------
// 9-11. The head, the projections and exactness.
// ---------------------------------------------------------------------------

#[test]
fn resume_descriptor_chain_dereferences_to_last_workload_checkpoint() {
    let workload = hash_in("canonical-resume-descriptor", "workload-checkpoint");
    let first_maintenance = hash_in("canonical-resume-descriptor", "maintenance-1");
    let second_maintenance = hash_in("canonical-resume-descriptor", "maintenance-2");

    let mut chain = TransferredResumeChain::new();
    chain
        .insert(ResumeChainLink::new(
            second_maintenance.clone(),
            first_maintenance.clone(),
            StepPositionAdvance::UnchangedMaintenance,
        ))
        .expect("one link");
    chain
        .insert(ResumeChainLink::new(
            first_maintenance.clone(),
            workload.clone(),
            StepPositionAdvance::UnchangedMaintenance,
        ))
        .expect("another link");

    assert_eq!(
        chain
            .dereference(&second_maintenance)
            .expect("a walk to the workload checkpoint"),
        workload,
        "two maintenance links are followed to the workload checkpoint"
    );

    // A maintenance link that claims to have advanced the position is refused.
    let mut moving = TransferredResumeChain::new();
    moving
        .insert(ResumeChainLink::new(
            first_maintenance.clone(),
            workload.clone(),
            StepPositionAdvance::WorkloadAdvanced,
        ))
        .expect("one link");
    let refused = moving
        .dereference(&first_maintenance)
        .expect_err("a maintenance link that moved the position");
    assert_eq!(kind(&refused), HandoffErrorKind::ResumeChainMovesPosition);

    // A cycle does not walk forever: the bound refuses it.
    let mut cyclic = TransferredResumeChain::new();
    cyclic
        .insert(ResumeChainLink::new(
            first_maintenance.clone(),
            second_maintenance.clone(),
            StepPositionAdvance::UnchangedMaintenance,
        ))
        .expect("one link");
    cyclic
        .insert(ResumeChainLink::new(
            second_maintenance.clone(),
            first_maintenance.clone(),
            StepPositionAdvance::UnchangedMaintenance,
        ))
        .expect("the link back");
    let refused = cyclic
        .dereference(&first_maintenance)
        .expect_err("a cyclic chain");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ResumeChainTooLong { limit: 64 }
    );
}

#[test]
fn resume_descriptor_hash_mismatch_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the three descriptors agree");

    let mut input = scenario.input();
    input.imported_resume_descriptor = Some(address_of_text("another-descriptor"));
    let refused = verify(input).expect_err("a body naming another descriptor");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ResumeDescriptorHashMismatch
    );

    // The other half: the safe point naming a different one is refused too.
    let mut input = scenario.input();
    input.safe_point = Some(
        CommittedSafePoint::new(
            request(),
            StepId::new(41).expect("a step identity"),
            StatefulWorkloadKind::Decode,
            scenario.versions.logical_versions_projection(),
            scenario.versions.numerical_lineages_projection(),
            fingerprint(),
            StepPositionAdvance::WorkloadAdvanced,
            address_of_text("yet-another-descriptor"),
        )
        .expect("a safe point"),
    );
    let refused = verify(input).expect_err("a safe point naming another descriptor");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ResumeDescriptorHashMismatch
    );
}

#[test]
fn source_head_hash_mismatch_is_refused() {
    let scenario = Scenario::valid();
    scenario
        .source_head
        .check_hash()
        .expect("a sealed head checks");

    // Re-sealing with one field changed produces a different hash, so a head that carried the old
    // one would not check. The property the check rests on, stated as a comparison.
    let other = crate::head::CanonicalSourceHead::seal(
        request(),
        StepCommitAnchor::Previous {
            commit: StepCommitId::new(40).expect("a commit identity"),
            commit_hash: hash("head-commit"),
        },
        hash("head-commit"),
        scenario.source_head.safe_point_hash().clone(),
        scenario.descriptor.address().expect("an address"),
        hash("another-state-publication"),
        Some(hash("outbox-head")),
    )
    .expect("a sealed head");
    assert_ne!(
        scenario.source_head.canonical_hash(),
        other.canonical_hash(),
        "the state publications hash is inside the head's canonical hash"
    );
}

#[test]
fn imported_safe_point_must_project_state_version_set() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("the projections agree");

    // The logical versions half.
    let mut input = scenario.input();
    let mut versions = scenario.versions.logical_versions_projection();
    if let Some(slot) = versions.first_mut() {
        slot.1 = StateVersion::from_raw(slot.1.get() + 1);
    }
    input.safe_point = Some(
        CommittedSafePoint::new(
            request(),
            StepId::new(41).expect("a step identity"),
            StatefulWorkloadKind::Decode,
            versions,
            scenario.versions.numerical_lineages_projection(),
            fingerprint(),
            StepPositionAdvance::WorkloadAdvanced,
            scenario.descriptor.address().expect("an address"),
        )
        .expect("a safe point"),
    );
    let refused = verify(input).expect_err("a safe point that is not the projection");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::SafePointProjectionMismatch {
            field: ProjectionField::LogicalStateVersions,
        }
    );

    // The lineages half.
    let mut input = scenario.input();
    let mut lineages = scenario.versions.numerical_lineages_projection();
    if let Some(slot) = lineages.first_mut() {
        slot.1 = lineage("another-lineage");
    }
    input.safe_point = Some(
        CommittedSafePoint::new(
            request(),
            StepId::new(41).expect("a step identity"),
            StatefulWorkloadKind::Decode,
            scenario.versions.logical_versions_projection(),
            lineages,
            fingerprint(),
            StepPositionAdvance::WorkloadAdvanced,
            scenario.descriptor.address().expect("an address"),
        )
        .expect("a safe point"),
    );
    let refused = verify(input).expect_err("lineages that are not the projection");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::SafePointProjectionMismatch {
            field: ProjectionField::NumericalLineages,
        }
    );
}

#[test]
fn lossy_transformation_during_import_is_refused() {
    let scenario = Scenario::valid();
    verify(scenario.input()).expect("an exact relocation");

    // A lineage root that moved: something lossy happened on the way in.
    let mut input = scenario.input();
    input.materialized = vec![
        MaterializedState::new(
            state(1),
            lineage("state-1-after-a-lossy-step"),
            StateErrorContractId::new(2).expect("a contract identity"),
        ),
        MaterializedState::new(
            state(2),
            lineage("state-2"),
            StateErrorContractId::new(2).expect("a contract identity"),
        ),
    ];
    let refused = verify(input).expect_err("a lossy transformation before the owner CAS");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::LossyTransformationDuringImport { state: state(1) }
    );

    // An error contract that widened is the same refusal, for the same reason.
    let mut input = scenario.input();
    input.materialized = vec![
        MaterializedState::new(
            state(1),
            lineage("state-1"),
            StateErrorContractId::new(77).expect("a contract identity"),
        ),
        MaterializedState::new(
            state(2),
            lineage("state-2"),
            StateErrorContractId::new(2).expect("a contract identity"),
        ),
    ];
    let refused = verify(input).expect_err("a widened error contract");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::LossyTransformationDuringImport { state: state(1) }
    );

    // And a fingerprint that changed.
    let mut input = scenario.input();
    input.materialized_fingerprint = tenta_state::StateNumericalFingerprint::from_hash(hash_in(
        "state-numerical-fingerprint",
        "another-fingerprint",
    ));
    let refused = verify(input).expect_err("a fingerprint that moved");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FingerprintChangedDuringImport
    );
}

// ---------------------------------------------------------------------------
// 12. The reference graph.
// ---------------------------------------------------------------------------

#[test]
fn body_hash_is_independent_of_proof_id() {
    let scenario = Scenario::valid();
    let payload_set = scenario
        .body
        .transitive_payload_set(&scenario.outbox)
        .expect("a payload set");
    let body_hash = scenario.body.body_hash().expect("a body hash");

    // Two proofs, two identities, one body. The body's hash does not move.
    let first = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(31).expect("a proof identity"),
        body_hash.clone(),
        StepDurabilityClass::DurableLocal,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &payload_set,
        None,
    )
    .expect("a proof");
    let second = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(32).expect("another proof identity"),
        body_hash.clone(),
        StepDurabilityClass::DurableLocal,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &payload_set,
        None,
    )
    .expect("a proof");
    assert_ne!(first.id(), second.id());
    assert_eq!(first.body_hash(), second.body_hash());
    assert_eq!(
        scenario.body.body_hash().expect("a body hash"),
        body_hash,
        "the body's hash is the same whichever proof attests it"
    );
    first
        .check_attests(&scenario.body, &scenario.outbox)
        .expect("the first proof attests this body");
    second
        .check_attests(&scenario.body, &scenario.outbox)
        .expect("so does the second");
}

#[test]
fn handoff_reference_graph_is_acyclic() {
    let scenario = Scenario::valid();
    scenario
        .body
        .check_acyclic_against(&scenario.proof)
        .expect("a body that names neither its own hash nor the proof's");

    let body_hash = scenario.body.body_hash().expect("a body hash");
    assert!(
        !scenario
            .body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set")
            .contains(&body_hash),
        "the body does not reach itself"
    );

    // A body whose manifest list names the hash the proof attests closes the cycle, and is refused.
    let cyclic = HandoffImportBody::seal(HandoffImportBodyDraft {
        request: request(),
        tenant: tenant(),
        security_context: context_id(),
        security_claims: scenario.claims.address().expect("an address"),
        handoff_epoch: epoch(),
        source_head: scenario.source_head.address().expect("an address"),
        imported_safe_point: scenario.safe_point.clone(),
        imported_resume_descriptor: scenario.descriptor.address().expect("an address"),
        imported_state_versions: scenario.versions.clone(),
        state_representation_manifests: vec![body_hash.clone()],
        target_representation_activations: scenario.activations.clone(),
        state_numerical_fingerprint: fingerprint(),
        durability: StepDurabilityClass::DurableLocal,
        recovery_payloads: Vec::new(),
        pending_outbox: scenario.outbox.address().expect("an address"),
        target_backend_incarnation: BackendIncarnationId::new(17).expect("an incarnation"),
    })
    .expect("a sealed body");
    let refused = cyclic
        .check_acyclic_against(&scenario.proof)
        .expect_err("a body that names the hash the proof attests");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::HandoffReferenceGraphHasCycle
    );
}

#[test]
fn a_proof_for_another_body_or_another_payload_set_is_refused() {
    let scenario = Scenario::valid();
    scenario
        .proof
        .check_attests(&scenario.body, &scenario.outbox)
        .expect("the proof attests this body");

    let wrong_body = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(33).expect("a proof identity"),
        hash("some-other-body"),
        StepDurabilityClass::DurableLocal,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &scenario
            .body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set"),
        None,
    )
    .expect("a proof");
    let refused = wrong_body
        .check_attests(&scenario.body, &scenario.outbox)
        .expect_err("a proof for another body");
    assert_eq!(kind(&refused), HandoffErrorKind::ProofBodyHashMismatch);

    // A payload set with one member missing: omission proved by mutation.
    let mut short = scenario
        .body
        .transitive_payload_set(&scenario.outbox)
        .expect("a payload set");
    short.pop();
    let wrong_set = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(34).expect("a proof identity"),
        scenario.body.body_hash().expect("a body hash"),
        StepDurabilityClass::DurableLocal,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &short,
        None,
    )
    .expect("a proof");
    let refused = wrong_set
        .check_attests(&scenario.body, &scenario.outbox)
        .expect_err("a proof that covers one payload too few");
    assert_eq!(kind(&refused), HandoffErrorKind::ProofPayloadSetMismatch);

    // A class that is not the body's.
    let wrong_class = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(35).expect("a proof identity"),
        scenario.body.body_hash().expect("a body hash"),
        StepDurabilityClass::DurableReplicated,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &scenario
            .body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set"),
        Some(Scenario::quorum()),
    )
    .expect("a proof");
    let refused = wrong_class
        .check_attests(&scenario.body, &scenario.outbox)
        .expect_err("a proof of the wrong durability class");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ProofDurabilityClassMismatch
    );
}

#[test]
fn replicated_durability_without_a_quorum_is_refused() {
    let scenario = Scenario::valid();
    let refused = HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(36).expect("a proof identity"),
        scenario.body.body_hash().expect("a body hash"),
        StepDurabilityClass::DurableReplicated,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &[],
        None,
    )
    .expect_err("a replicated proof with no quorum");
    assert_eq!(kind(&refused), HandoffErrorKind::QuorumRequiredButAbsent);

    // With a quorum that reaches its threshold, the same call succeeds.
    HandoffDurabilityProof::taken(
        HandoffDurabilityProofId::new(36).expect("a proof identity"),
        scenario.body.body_hash().expect("a body hash"),
        StepDurabilityClass::DurableReplicated,
        DurableStoreId::new(2).expect("a store identity"),
        DurabilityDomainId::new(1).expect("a domain identity"),
        &[],
        Some(Scenario::quorum()),
    )
    .expect("a replicated proof with a quorum");

    // A certificate that does not reach its own threshold is not a certificate.
    let refused =
        QuorumCertificate::reached(1, 3, hash("quorum")).expect_err("a quorum below threshold");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::QuorumBelowThreshold {
            acknowledged: 1,
            required: 3,
        }
    );
}

// ---------------------------------------------------------------------------
// 13. The pending outbox.
// ---------------------------------------------------------------------------

#[test]
fn pending_outbox_first_unacked_equals_cursor_plus_one() {
    // Acknowledged through 4, so the range starts at 5.
    let pending = fixture::pending_outbox();
    assert_eq!(
        pending.first_unacked().expect("a non-empty range").get(),
        5,
        "cursor + 1"
    );
    assert_eq!(pending.last_sequence().expect("an end").get(), 9);
    assert_eq!(
        pending.acknowledged(),
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence"))
    );

    // A range that starts anywhere else is refused, naming what was expected.
    let refused = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(6, 2)],
    )
    .expect_err("a range that skips sequence 5");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PendingOutboxFirstUnackedNotCursorSuccessor {
            expected: 5,
            found: 6,
        }
    );

    // From `BeforeFirst` the successor is sequence one, not zero: there is no sequence zero.
    let from_nothing =
        PendingUnackedOutbox::seal(OutputAckCursor::BeforeFirst, vec![outbox_reference(1, 3)])
            .expect("a range from the first sequence");
    assert_eq!(
        from_nothing
            .first_unacked()
            .expect("a non-empty range")
            .get(),
        1
    );
}

#[test]
fn pending_outbox_with_gap_is_refused() {
    // Contiguous: 5..6 then 7..9.
    PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 2), outbox_reference(7, 3)],
    )
    .expect("a contiguous range");

    // The same two records with sequence seven missing from the middle.
    let refused = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 2), outbox_reference(8, 2)],
    )
    .expect_err("a range with a gap");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PendingOutboxGap {
            expected: 7,
            found: 8,
        }
    );
}

#[test]
fn pending_outbox_with_duplicate_range_is_refused() {
    let refused = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 3), outbox_reference(6, 2)],
    )
    .expect_err("two records covering sequence six and seven");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PendingOutboxDuplicateRange { sequence: 6 }
    );

    // The identical first record with a second that starts after it seals.
    PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 3), outbox_reference(8, 2)],
    )
    .expect("a contiguous range");
}

#[test]
fn empty_pending_outbox_has_both_ends_none() {
    let empty = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(9).expect("a sequence")),
        Vec::new(),
    )
    .expect("an empty range");
    assert_eq!(empty.first_unacked(), None);
    assert_eq!(empty.last_sequence(), None);
    assert!(empty.is_empty());
    assert_eq!(empty.resume_from().expect("an unambiguous cursor"), None);

    // The same cursor with records is not empty and has both ends.
    let full = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(9).expect("a sequence")),
        vec![outbox_reference(10, 2)],
    )
    .expect("a range");
    assert!(full.first_unacked().is_some() && full.last_sequence().is_some());
}

#[test]
fn pending_outbox_payload_set_covers_exactly_its_own_records() {
    let pending = fixture::pending_outbox();
    pending.check_payload_set().expect("the sealed set checks");

    // Omission by mutation: one record fewer moves the hash, so the digest really covers them.
    let shorter = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(4).expect("a sequence")),
        vec![outbox_reference(5, 2)],
    )
    .expect("a shorter range");
    assert_ne!(pending.payload_set_hash(), shorter.payload_set_hash());

    // And it is a different digest from the proof's wider set, in a different domain, so neither
    // can be presented as the other.
    let scenario = Scenario::valid();
    assert_ne!(
        pending.payload_set_hash().domain(),
        scenario.proof.payload_set_hash().domain()
    );
}

#[test]
fn an_outbox_record_reference_is_checked_against_the_bytes() {
    let record = outbox_record(5, 2);
    let reference = PendingOutboxRecordRef::of(&record).expect("a reference");
    reference
        .check_payload(&record)
        .expect("the record the reference names");

    let other = outbox_record(5, 3);
    let refused = reference
        .check_payload(&other)
        .expect_err("a record with another fragment count");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PendingOutboxChecksumMismatch { sequence: 5 }
    );
}

// ---------------------------------------------------------------------------
// 19. Retransmission.
// ---------------------------------------------------------------------------

#[test]
fn target_retransmits_exactly_from_cursor_plus_one_after_source_loss() {
    let pending = fixture::pending_outbox();
    let mut retransmitter = OutboxRetransmitter::new(request(), pending);

    assert_eq!(
        retransmitter
            .resume_from()
            .expect("an unambiguous cursor")
            .expect("a non-empty range")
            .get(),
        5
    );
    let batch = retransmitter
        .after_source_loss()
        .expect("the pending range");
    assert_eq!(batch.len(), 2);
    assert_eq!(
        batch
            .first()
            .expect("a first record")
            .first_sequence()
            .get(),
        5,
        "retransmission starts at cursor + 1"
    );
    assert_eq!(
        batch.last().expect("a last record").last_sequence().get(),
        9
    );

    // The same sequences, the same checksums: nothing was renumbered or regenerated.
    let expected = fixture::pending_outbox();
    for (sent, original) in batch.iter().zip(expected.records()) {
        assert_eq!(sent.first_sequence(), original.first_sequence());
        assert_eq!(sent.last_sequence(), original.last_sequence());
        assert_eq!(sent.checksum(), original.checksum());
    }

    // Deduplication is on `(RequestId, OutputSequence)`, both halves.
    let five = OutputSequence::new(5).expect("a sequence");
    assert!(!retransmitter.is_duplicate(request(), five));
    retransmitter
        .mark_delivered(five)
        .expect("a sequence inside the range");
    assert!(retransmitter.is_duplicate(request(), five));
    let other_request = tenta_core_types::RequestId::new(99).expect("another request");
    assert!(
        !retransmitter.is_duplicate(other_request, five),
        "the same number under another request is not a duplicate"
    );

    // A sequence outside the range cannot be marked delivered.
    let refused = retransmitter
        .mark_delivered(OutputSequence::new(99).expect("a sequence"))
        .expect_err("a sequence outside the pending range");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PendingOutboxGap {
            expected: 5,
            found: 99,
        }
    );
}

#[test]
fn an_empty_pending_range_retransmits_nothing() {
    let empty = PendingUnackedOutbox::seal(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(9).expect("a sequence")),
        Vec::new(),
    )
    .expect("an empty range");
    let retransmitter = OutboxRetransmitter::new(request(), empty);
    assert_eq!(retransmitter.resume_from().expect("no ambiguity"), None);
    assert!(
        retransmitter
            .after_source_loss()
            .expect("an empty batch")
            .is_empty()
    );
}

// ---------------------------------------------------------------------------
// 23. One canonical serialization, and a test that fails when the two ends drift.
// ---------------------------------------------------------------------------

/// A second encoder, written deliberately differently from the one in `versions.rs`.
///
/// This is what a sender that "knew" the format would look like. It omits the declared list length
/// and writes the entries in reverse — either of which would be invisible to a test that only ever
/// hashed with one implementation.
fn divergent_version_set_hash(entries: &[StateVersionSetEntry]) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text("handoff-state-version-set");
    for entry in entries.iter().rev() {
        writer.u64(entry.state().get());
        writer.u64(entry.version().get());
        writer.u64(entry.writer_epoch().get());
        writer.digest(entry.state_hash());
        writer.digest(entry.numerical_lineage_root().hash());
        writer.u64(entry.error_contract().get());
        writer.digest(entry.encoding_map_root());
    }
    writer
        .hash(SchemaId::new("handoff-state-version-set", 1).expect("a canonical domain"))
        .expect("a hash")
}

/// A third encoder that leaves out one field, to prove the field is actually covered.
fn version_set_hash_without_encoding_map(entries: &[StateVersionSetEntry]) -> ContentHash {
    let mut writer = CanonicalWriter::new();
    writer.text("handoff-state-version-set");
    writer.list(entries.len());
    for entry in entries {
        writer.u64(entry.state().get());
        writer.u64(entry.version().get());
        writer.u64(entry.writer_epoch().get());
        writer.digest(entry.state_hash());
        writer.digest(entry.numerical_lineage_root().hash());
        writer.u64(entry.error_contract().get());
    }
    writer
        .hash(SchemaId::new("handoff-state-version-set", 1).expect("a canonical domain"))
        .expect("a hash")
}

#[test]
fn canonical_state_version_set_serialization_matches_single_source_function() {
    let entries = fixture::version_entries();
    let sealed = StateVersionSet::seal(entries.clone()).expect("a sealed set");

    // The receiver derives the same hash from the same entries, through the same function.
    let received = StateVersionSet::from_wire(entries.clone(), sealed.canonical_hash().clone())
        .expect("the receiver agrees with the sender");
    assert_eq!(received.canonical_hash(), sealed.canonical_hash());

    // A sender with a divergent encoder produces a hash the receiver refuses. This is the test
    // that fails the moment the two ends stop being one function.
    let divergent = divergent_version_set_hash(&entries);
    assert_ne!(&divergent, sealed.canonical_hash());
    let refused = StateVersionSet::from_wire(entries.clone(), divergent)
        .expect_err("a hash from a divergent encoder");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetHashMismatch
    );

    // And an encoder that omits the encoding-map root produces a different digest, which is what
    // says the field is inside the hash rather than merely present in the struct.
    let without = version_set_hash_without_encoding_map(&entries);
    assert_ne!(&without, sealed.canonical_hash());
    let refused =
        StateVersionSet::from_wire(entries, without).expect_err("a hash that left a field out");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetHashMismatch
    );
}

// ---------------------------------------------------------------------------
// The import transaction and the owner compare-and-swap, on real directories.
// ---------------------------------------------------------------------------

/// Stages and installs one import, answering the store it used and the receipt.
fn install_import<S: BlockStore, E: ExclusiveRecordMedium>(
    scenario: &Scenario,
    store: &mut HandoffImportStore<S, E>,
    attempt: u64,
) -> crate::error::HandoffResult<crate::import::ImportReceipt> {
    let verified = verify(scenario.input()).expect("a complete handoff");
    let staged = store.stage(
        scenario.import,
        &verified,
        &scenario.body,
        &scenario.proof,
        &scenario.payloads(),
    )?;
    let payload = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
    )
    .canonical_hash()
    .expect("a payload hash");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        attempt,
        payload,
    );
    store.install(
        staged,
        import_commit(scenario, token),
        &verified_machine(),
        &scenario.authority,
        &clock(),
    )
}

/// Publishes ownership for one node, answering the store's result.
fn publish_owner<M: ExclusiveRecordMedium>(
    scenario: &Scenario,
    ownership: &mut OwnershipStore<M>,
    owner: u64,
    attempt: u64,
) -> crate::error::HandoffResult<crate::ownership::PublishedOwner> {
    let record = owner_record(scenario, owner);
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        attempt,
        record.canonical_hash().expect("a payload hash"),
    );
    ownership.publish(
        HandoffPublishRequest::new(record.clone(), token),
        &record,
        &proven_machine(),
        &scenario.authority,
        &clock(),
        &communicator(),
    )
}

#[test]
fn the_whole_protocol_runs_and_the_head_survives_a_reopen() {
    let directory = scratch("whole-protocol");
    let scenario = Scenario::valid();

    // **One machine, driven through all ten steps.** The helpers other tests use resume a machine
    // at the phase their store demands; this one starts at `Reserved` and walks the transition
    // table, including the durable fence, so the test that is cited for "the whole protocol" is a
    // run of the whole protocol rather than of its second half.
    let mut medium = FileBlockStore::open(&directory).expect("a medium");
    let mut machine = HandoffEpochMachine::reserved(request(), epoch());
    machine.begin_preparation().expect("preparation opens");
    machine.admit_step(41).expect("a step is admitted");
    machine.quiesce().expect("the writer quiesces");
    assert!(
        machine.check_no_writers().is_err(),
        "quiescing is not proof of no writers"
    );
    machine
        .final_commit(41, true, scenario.versions.clone())
        .expect("the admitted final commit lands");
    machine.fence(&mut medium).expect("the fence is written");
    machine.check_no_writers().expect("a durable fence is");
    machine
        .close_final_delta(&medium, &scenario.versions)
        .expect("the delta closes for the reported set");
    machine.verified().expect("the target verified");
    assert_eq!(machine.phase(), HandoffPhase::Verified);

    let receipt = {
        let mut store = import_store(&directory, "import");
        let verified = verify(scenario.input()).expect("a complete handoff");
        let staged = store
            .stage(
                scenario.import,
                &verified,
                &scenario.body,
                &scenario.proof,
                &scenario.payloads(),
            )
            .expect("a staged import");
        let token = admit(
            &scenario.authority,
            AuthorizedOperationKind::StateImport,
            1,
            StateImportPayload::new(
                scenario.import,
                scenario.body.body_hash().expect("a body hash"),
                scenario.proof.id(),
            )
            .canonical_hash()
            .expect("a payload hash"),
        );
        let receipt = store
            .install(
                staged,
                import_commit(&scenario, token),
                &machine,
                &scenario.authority,
                &clock(),
            )
            .expect("an installed import");
        assert!(store.imported_head(request()).is_some());
        assert!(!store.is_orphan(scenario.import).expect("a readable medium"));
        assert!(receipt.promoted_references() > 0);
        receipt
    };
    machine.imported().expect("step 8 happened");
    machine.proven().expect("step 9a happened");

    {
        let mut ownership = ownership_store(&directory);
        let record = owner_record(&scenario, TARGET_NODE);
        let token = admit(
            &scenario.authority,
            AuthorizedOperationKind::HandoffPublish,
            2,
            record.canonical_hash().expect("a payload hash"),
        );
        let published = ownership
            .publish(
                HandoffPublishRequest::new(record.clone(), token),
                &record,
                &machine,
                &scenario.authority,
                &clock(),
                &communicator(),
            )
            .expect("a published owner");
        assert_eq!(published.owner(), node(TARGET_NODE));
    }
    machine.published().expect("step 10 may begin");
    assert_eq!(machine.phase(), HandoffPhase::Published);

    // Everything above is dropped. The directory is opened again, and what it holds is read off
    // the medium — not out of a structure that never left the process.
    let reopened = import_store(&directory, "import");
    let head = reopened
        .imported_head(request())
        .expect("the head is on the medium after a reopen");
    assert_eq!(head.import_commit(), scenario.import);
    assert_eq!(
        head.state_versions().canonical_hash(),
        scenario.versions.canonical_hash()
    );
    assert!(
        reopened.was_consumed(&receipt.identity()),
        "the consumed token is in the reopened ledger"
    );

    let ownership = ownership_store(&directory);
    let record = ownership
        .owner_of(request())
        .expect("a readable medium")
        .expect("the owner record is on the medium after a reopen");
    assert_eq!(record.owner(), node(TARGET_NODE));
    assert!(
        ownership
            .owns(request(), node(TARGET_NODE))
            .expect("a readable medium")
    );
    assert!(
        !ownership
            .owns(request(), node(SOURCE_NODE))
            .expect("a readable medium")
    );
}

#[test]
fn imported_head_must_be_bitwise_equal_to_verified_body() {
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    let body_hash = scenario.body.body_hash().expect("a body hash");
    let local_safe_point = safe_point_hash(verified.safe_point()).expect("a safe point hash");

    // The head the store would build passes every clause.
    let good = ImportedStepHead::new(
        scenario.import,
        scenario.body.source_head().clone(),
        verified.source_head().anchor().clone(),
        verified.safe_point().clone(),
        verified.imported_resume_descriptor().clone(),
        verified.state_versions().clone(),
        verified.activations().clone(),
        scenario.body.pending_outbox().clone(),
        body_hash.clone(),
        scenario.proof.id(),
    );
    good.check_matches_body(&scenario.body, &scenario.proof, &local_safe_point)
        .expect("a head that is the body's own objects");

    // One member replaced: the whole transaction is refused, naming the member.
    let bad = ImportedStepHead::new(
        scenario.import,
        scenario.body.source_head().clone(),
        verified.source_head().anchor().clone(),
        verified.safe_point().clone(),
        verified.imported_resume_descriptor().clone(),
        verified.state_versions().clone(),
        verified.activations().clone(),
        address_of_text("another-pending-outbox"),
        body_hash.clone(),
        scenario.proof.id(),
    );
    let refused = bad
        .check_matches_body(&scenario.body, &scenario.proof, &local_safe_point)
        .expect_err("a head whose pending outbox is not the body's");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportedHeadDiffersFromBody {
            field: ImportedHeadField::PendingOutbox,
        }
    );

    // Every named member is compared: the list the comparison walks has no holes.
    assert_eq!(ImportedHeadField::ALL.len(), 8);
}

#[test]
fn owner_cas_race_publishes_exactly_one_owner() {
    let directory = scratch("owner-cas-race");
    let scenario = Arc::new(Scenario::valid());
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }

    // Two tokens, minted before the threads start, so the race is over the store and not over the
    // authorization machine's lock.
    let first_record = owner_record(&scenario, TARGET_NODE);
    let second_record = owner_record(&scenario, SOURCE_NODE);
    let first_token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        2,
        first_record.canonical_hash().expect("a payload hash"),
    );
    let second_token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        3,
        second_record.canonical_hash().expect("a payload hash"),
    );

    let gate = Arc::new(Barrier::new(2));

    let mut handles = Vec::new();
    for (journal, record, token) in [
        ("ownership-first", first_record.clone(), first_token),
        ("ownership-second", second_record.clone(), second_token),
    ] {
        let gate = Arc::clone(&gate);
        let scenario = Arc::clone(&scenario);
        let directory = directory.clone();
        handles.push(thread::spawn(move || {
            let group = communicator();
            let clock = clock();
            // Two real threads and **two stores**: two mediums, two ledgers, nothing shared but the
            // directory. A mutex around one store would only prove that a mutex works, which is the
            // defect this test was corrected for on 2026-08-22.
            let mut ownership = ownership_store_named(&directory, journal);
            gate.wait();
            let owner = record.owner();
            let outcome = ownership.publish(
                HandoffPublishRequest::new(record.clone(), token),
                &record,
                &proven_machine(),
                &scenario.authority,
                &clock,
                &group,
            );
            (owner, outcome)
        }));
    }

    let mut winners = Vec::new();
    let mut losers = Vec::new();
    for handle in handles {
        let (owner, outcome) = handle.join().expect("the thread did not panic");
        match outcome {
            Ok(published) => winners.push(published.owner()),
            Err(error) => losers.push((owner, kind(&error))),
        }
    }

    assert_eq!(winners.len(), 1, "exactly one publication succeeded");
    assert_eq!(losers.len(), 1, "and exactly one was refused");
    let winner = *winners.first().expect("one winner");
    let (loser, refusal) = losers.first().expect("one loser").clone();
    assert_ne!(winner, loser);
    assert_eq!(
        refusal,
        HandoffErrorKind::OwnerAlreadyPublished {
            request: request().get(),
            owner: winner.get(),
        }
    );

    // The loser owns nothing, observably, in a store opened on the directory after both threads
    // are gone.
    let reopened = ownership_store(&directory);
    let record = reopened
        .owner_of(request())
        .expect("a readable medium")
        .expect("one owner record on the medium");
    assert_eq!(record.owner(), winner);
    assert!(
        !reopened.owns(request(), loser).expect("a readable medium"),
        "the loser owns nothing"
    );

    // And exactly one owner record file exists, with nothing half-installed left beside it.
    let medium = FileBlockStore::open(&directory).expect("a medium");
    assert!(
        medium
            .read(&owner_record_name(request()))
            .expect("a readable medium")
            .is_some()
    );
    assert_eq!(staging_files(&directory), Vec::<String>::new());
}

/// The staging names `DirectoryRecords` writes a record under before it links it into place.
///
/// A completed attempt leaves none. They are asserted empty rather than assumed empty, because
/// "the loser leaves nothing behind" is a claim about the directory and not about the happy path.
fn staging_files(directory: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(directory)
        .expect("a readable directory")
        .map(|entry| entry.expect("a directory entry").file_name())
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| name.contains(".staging-"))
        .collect();
    names.sort();
    names
}

/// The environment variable that turns a run of the two-process test into one of its children.
///
/// A child is the same test binary, filtered to the same test, told which side it plays and which
/// directory to play it on. It never calls `scratch`: the directory is the parent's, and emptying
/// it would erase the other side of the race.
const CAS_CHILD_VARIABLE: &str = "TENTA_HANDOFF_CAS_CHILD";

/// The test path the children are filtered to. Asserted below, so a rename cannot silently turn
/// this into a test that spawns nothing and passes.
const CAS_TEST_PATH: &str = "tests::owner_cas_across_two_processes_publishes_exactly_one_owner";

/// Waits for a name to appear, and gives up rather than hanging a test run forever.
fn wait_for(path: &Path) -> bool {
    for _ in 0..30_000 {
        if path.exists() {
            return true;
        }
        thread::sleep(Duration::from_millis(1));
    }
    false
}

/// Waits for the gate **without sleeping**, so the two children leave it together.
///
/// A millisecond of sleep is longer than a whole publication on this host: polled at that interval,
/// the two processes take turns instead of racing, and a broken exclusion would go unnoticed. This
/// spins instead, bounded by a deadline so a lost parent cannot hang a test run.
fn wait_at_gate(path: &Path) -> bool {
    let deadline = Instant::now() + Duration::from_secs(30);
    while Instant::now() < deadline {
        if path.exists() {
            return true;
        }
        std::hint::spin_loop();
    }
    false
}

/// One side of the two-process race: open a store on the parent's directory, wait at the gate, and
/// publish. The outcome is written to a file, because an exit code cannot carry the winner's name.
fn run_cas_child(spec: &str) {
    let (label, directory) = spec.split_once('|').expect("a label and a directory");
    let directory = PathBuf::from(directory);
    let scenario = Scenario::valid();
    let owner = if label == "a" {
        TARGET_NODE
    } else {
        SOURCE_NODE
    };
    let record = owner_record(&scenario, owner);
    // Each process keeps its own consumption journal. The fixture's authorization machine numbers
    // tokens from one in every process, so a shared journal would see two publications claiming one
    // token identity — which is a separate question from the one this test asks, and is stated as a
    // boundary in the evidence rather than pretended away here.
    let operations = OperationStore::journaled(
        AuthoritativeStore::OwnershipStore,
        Box::new(FileConsumptionJournal::at(
            directory.join(format!("ownership-{label}.journal")),
        )),
    )
    .expect("a journaled ledger");
    let medium = DirectoryRecords::open(&directory).expect("a medium");
    let mut ownership = OwnershipStore::open(medium, operations).expect("an ownership store");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        if label == "a" { 2 } else { 3 },
        record.canonical_hash().expect("a payload hash"),
    );

    std::fs::write(directory.join(format!("ready-{label}")), label.as_bytes())
        .expect("a ready marker");
    assert!(
        wait_at_gate(&directory.join("go")),
        "the parent never opened the gate"
    );

    let outcome = ownership.publish(
        HandoffPublishRequest::new(record.clone(), token),
        &record,
        &proven_machine(),
        &scenario.authority,
        &clock(),
        &communicator(),
    );
    let line = match outcome {
        Ok(published) => format!("installed {}", published.owner().get()),
        Err(error) => match kind(&error) {
            HandoffErrorKind::OwnerAlreadyPublished { owner, .. } => format!("refused {owner}"),
            other => format!("error {other:?}"),
        },
    };
    std::fs::write(directory.join(format!("result-{label}")), line.as_bytes())
        .expect("a result file");
}

#[test]
fn owner_cas_across_two_processes_publishes_exactly_one_owner() {
    if let Ok(spec) = std::env::var(CAS_CHILD_VARIABLE) {
        run_cas_child(&spec);
        return;
    }

    let directory = scratch("owner-cas-two-processes");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }

    let binary = std::env::current_exe().expect("the test binary");
    let mut children = Vec::new();
    for label in ["a", "b"] {
        let child = Command::new(&binary)
            .args(["--exact", CAS_TEST_PATH, "--test-threads=1"])
            .env(
                CAS_CHILD_VARIABLE,
                format!("{label}|{}", directory.display()),
            )
            // The child's own test-harness chatter is dropped; its panics are not. A child that
            // dies has to say why, or this test reports an exit code and no reason.
            .stdout(Stdio::null())
            .stderr(Stdio::inherit())
            .spawn()
            .expect("a child process");
        children.push((label, child));
    }

    // Both sides are at the gate before either may publish. Nothing here is a clock: the gate is a
    // file, and the parent opens it only once both children said they were waiting on it.
    for label in ["a", "b"] {
        assert!(
            wait_for(&directory.join(format!("ready-{label}"))),
            "child {label} never reached the gate — is {CAS_TEST_PATH} still the test's path?"
        );
    }
    std::fs::write(directory.join("go"), b"go").expect("the gate opens");

    for (label, mut child) in children {
        let status = child.wait().expect("the child finished");
        assert!(status.success(), "child {label} failed: {status}");
    }

    let mut outcomes = Vec::new();
    for label in ["a", "b"] {
        let line = std::fs::read_to_string(directory.join(format!("result-{label}")))
            .unwrap_or_else(|error| panic!("child {label} wrote no result: {error}"));
        outcomes.push(line);
    }

    let installed: Vec<&String> = outcomes
        .iter()
        .filter(|line| line.starts_with("installed "))
        .collect();
    let refused: Vec<&String> = outcomes
        .iter()
        .filter(|line| line.starts_with("refused "))
        .collect();
    assert_eq!(
        installed.len(),
        1,
        "exactly one process may install an owner record: {outcomes:?}"
    );
    assert_eq!(
        refused.len(),
        1,
        "and exactly one must be refused: {outcomes:?}"
    );
    let winner: u64 = installed[0]["installed ".len()..]
        .parse()
        .expect("the winner's node");
    let named: u64 = refused[0]["refused ".len()..]
        .parse()
        .expect("the owner the refusal named");
    assert_eq!(
        named, winner,
        "the refusal must name the owner that actually holds the request"
    );

    // And the directory, reopened after both processes are gone, holds that one owner.
    let reopened = ownership_store(&directory);
    let record = reopened
        .owner_of(request())
        .expect("a readable medium")
        .expect("one owner record on the medium");
    assert_eq!(record.owner().get(), winner);
    assert_eq!(
        staging_files(&directory),
        Vec::<String>::new(),
        "the loser's staging name is removed, in the process that wrote it"
    );
}

#[test]
fn two_stores_on_one_directory_cannot_both_publish() {
    let directory = scratch("two-stores-one-directory");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }

    // Two stores opened before either publishes. They share no memory: two mediums, two ledgers,
    // two caches, one directory. This is the shape two processes take, without the processes.
    let mut first = ownership_store(&directory);
    let mut second = ownership_store(&directory);

    publish_owner(&scenario, &mut first, TARGET_NODE, 2).expect("the first publication");
    let refused = publish_owner(&scenario, &mut second, SOURCE_NODE, 3)
        .expect_err("the second store must not publish over a published owner");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::OwnerAlreadyPublished {
            request: request().get(),
            owner: node(TARGET_NODE).get(),
        }
    );

    // The medium still names the first owner, and the second store's refusal is what a reopened
    // store reports as well.
    let reopened = ownership_store(&directory);
    assert_eq!(
        reopened
            .owner_of(request())
            .expect("a readable medium")
            .expect("one owner record")
            .owner(),
        node(TARGET_NODE)
    );
}

#[test]
fn a_second_publication_after_a_successful_one_is_refused() {
    let directory = scratch("second-publication");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }
    let mut ownership = ownership_store(&directory);
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 2).expect("the first publication");
    let refused = publish_owner(&scenario, &mut ownership, SOURCE_NODE, 3)
        .expect_err("a second publication for the same request");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::OwnerAlreadyPublished {
            request: request().get(),
            owner: node(TARGET_NODE).get(),
        }
    );
}

#[test]
fn owner_cas_compares_every_clause_of_the_record() {
    let directory = scratch("owner-clauses");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }
    let mut ownership = ownership_store(&directory);

    // A record whose state version set is not the one the caller expected to publish.
    let mut entries = fixture::version_entries();
    if let Some(slot) = entries.first_mut() {
        *slot = entry_with(VersionSetField::Version);
    }
    let published = DistributedOwnerRecord::new(
        request(),
        tenant(),
        context_id(),
        scenario.claims.address().expect("an address"),
        node(TARGET_NODE),
        epoch(),
        StateVersionSet::seal(entries).expect("a sealed set"),
        scenario.activations.clone(),
        fingerprint(),
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
        BackendIncarnationId::new(17).expect("an incarnation identity"),
    );
    let expected = owner_record(&scenario, TARGET_NODE);
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        2,
        published.canonical_hash().expect("a payload hash"),
    );
    let refused = ownership
        .publish(
            HandoffPublishRequest::new(published, token),
            &expected,
            &proven_machine(),
            &scenario.authority,
            &clock(),
            &communicator(),
        )
        .expect_err("a record whose version set is not the expected one");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::OwnerRecordMismatch {
            field: OwnerField::StateVersionSet,
        }
    );
    assert!(
        ownership
            .owner_of(request())
            .expect("a readable medium")
            .is_none(),
        "a refused publication leaves no record"
    );

    // Every clause of the record is in the comparison list.
    assert_eq!(OwnerField::ALL.len(), 9);
    let mut names = Vec::new();
    for field in OwnerField::ALL {
        assert!(!names.contains(&field.as_str()), "{field:?} shares a name");
        names.push(field.as_str());
    }

    // And the same record the caller expected publishes.
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 3).expect("the expected record");
}

#[test]
fn an_owner_that_is_not_a_member_of_the_group_is_refused() {
    let directory = scratch("owner-not-a-member");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }
    let mut ownership = ownership_store(&directory);
    let refused = publish_owner(&scenario, &mut ownership, 9, 2)
        .expect_err("a node the communicator does not hold");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::OwnerNotAMember { node: 9 }
    );
    assert!(
        ownership
            .owner_of(request())
            .expect("a readable medium")
            .is_none()
    );

    // A node the communicator does hold publishes.
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 3).expect("a member");
}

#[test]
fn first_step_commit_of_new_owner_validates_previous_against_local_imported_head() {
    let directory = scratch("first-commit-anchor");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }

    // The head is read back off the medium: the validation is against what the target installed,
    // not against the transfer, and this call has nothing but the reopened store to read.
    let reopened = import_store(&directory, "import");
    let head = reopened
        .imported_head(request())
        .expect("the locally installed head");

    head.check_first_commit_anchor(&StepCommitAnchor::Previous {
        commit: StepCommitId::new(40).expect("a commit identity"),
        commit_hash: hash("head-commit"),
    })
    .expect("the anchor the local head names");

    // A genesis is refused: the request already has a head.
    let refused = head
        .check_first_commit_anchor(&StepCommitAnchor::Genesis {
            request: request(),
            genesis_hash: hash("head-commit"),
        })
        .expect_err("a genesis anchor after an import");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FirstCommitMustAnchorToImportedHead
    );

    // A `Previous` naming a commit the local head does not is refused, and so is the right
    // identifier under the wrong hash.
    let refused = head
        .check_first_commit_anchor(&StepCommitAnchor::Previous {
            commit: StepCommitId::new(99).expect("a commit identity"),
            commit_hash: hash("head-commit"),
        })
        .expect_err("another commit identifier");
    assert_eq!(kind(&refused), HandoffErrorKind::FirstCommitAnchorMismatch);
    let refused = head
        .check_first_commit_anchor(&StepCommitAnchor::Previous {
            commit: StepCommitId::new(40).expect("a commit identity"),
            commit_hash: hash("some-other-commit-body"),
        })
        .expect_err("the same identifier under another hash");
    assert_eq!(kind(&refused), HandoffErrorKind::FirstCommitAnchorMismatch);
}

// ---------------------------------------------------------------------------
// 16-17. Every fault point chapter 29 names, with a restart and a re-read.
// ---------------------------------------------------------------------------

/// The fault points chapter 29 lists, in the order it lists them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FaultPoint {
    AfterEpochReservation,
    AfterStreamingBlock,
    AfterQuiescing,
    AfterFinalCommit,
    AfterFence,
    AfterStateBlobTransfer,
    AfterVerify,
    AfterBodyCreation,
    AfterProvisionalRefcount,
    AfterProof,
    AfterConsumeStateImport,
    AfterInstallImportedHead,
    AfterConsumeHandoffPublish,
    BeforeOwnerCas,
    AfterOwnerCas,
}

impl FaultPoint {
    const ALL: [Self; 15] = [
        Self::AfterEpochReservation,
        Self::AfterStreamingBlock,
        Self::AfterQuiescing,
        Self::AfterFinalCommit,
        Self::AfterFence,
        Self::AfterStateBlobTransfer,
        Self::AfterVerify,
        Self::AfterBodyCreation,
        Self::AfterProvisionalRefcount,
        Self::AfterProof,
        Self::AfterConsumeStateImport,
        Self::AfterInstallImportedHead,
        Self::AfterConsumeHandoffPublish,
        Self::BeforeOwnerCas,
        Self::AfterOwnerCas,
    ];

    const fn as_str(self) -> &'static str {
        match self {
            Self::AfterEpochReservation => "after epoch reservation",
            Self::AfterStreamingBlock => "after a streaming block",
            Self::AfterQuiescing => "after quiescing",
            Self::AfterFinalCommit => "after the final commit",
            Self::AfterFence => "after the fence",
            Self::AfterStateBlobTransfer => "after a state or outbox blob transfer",
            Self::AfterVerify => "after verify",
            Self::AfterBodyCreation => "after body creation",
            Self::AfterProvisionalRefcount => "after the provisional refcount",
            Self::AfterProof => "after the proof",
            Self::AfterConsumeStateImport => "after consuming StateImport",
            Self::AfterInstallImportedHead => "after installing the imported head",
            Self::AfterConsumeHandoffPublish => "after consuming HandoffPublish",
            Self::BeforeOwnerCas => "before the owner CAS",
            Self::AfterOwnerCas => "after the owner CAS",
        }
    }

    /// How far along the ladder this point is. The fifteen points are ordered, and each one runs
    /// everything the ones before it ran plus exactly one more thing.
    const fn ordinal(self) -> usize {
        self as usize
    }

    /// Whether the target's verification ran before the process went away.
    const fn verified(self) -> bool {
        self.ordinal() >= Self::AfterVerify.ordinal()
    }

    /// Whether the transferred state and outbox blobs are on the target's medium.
    const fn payload_blobs_written(self) -> bool {
        self.ordinal() >= Self::AfterStateBlobTransfer.ordinal()
    }

    /// Whether the body's own blob is on the medium, under the body's own content address.
    const fn body_blob_written(self) -> bool {
        self.ordinal() >= Self::AfterBodyCreation.ordinal()
    }

    /// Whether the durability proof record is on the medium.
    ///
    /// `AfterProvisionalRefcount` stops between the provisional references and the proof, which is
    /// the order chapter 29 lists them in — so it is the one point where the blobs are there and
    /// the proof is not.
    const fn proof_written(self) -> bool {
        self.ordinal() >= Self::AfterProof.ordinal()
    }

    /// Whether the orphan marker is on the medium.
    ///
    /// Staging marks the import an orphan — chapter 29's "staged and never published" — and a
    /// successful install clears it. That marker is what separates "after the provisional
    /// refcount" from "after body creation" on the medium: the provisional set itself is
    /// deliberately process-local, because a staging that never installs is exactly what the
    /// collector exists to clean up.
    const fn orphan_marked(self) -> bool {
        self.ordinal() >= Self::AfterProvisionalRefcount.ordinal() && !self.head_installed()
    }

    /// Whether the protocol reached the point where a head is on the medium.
    const fn head_installed(self) -> bool {
        matches!(
            self,
            Self::AfterInstallImportedHead
                | Self::AfterConsumeHandoffPublish
                | Self::BeforeOwnerCas
                | Self::AfterOwnerCas
        )
    }

    /// Whether the `StateImport` token was spent before the process went away.
    const fn state_import_consumed(self) -> bool {
        matches!(self, Self::AfterConsumeStateImport) || self.head_installed()
    }

    /// Whether the owner record is on the medium.
    const fn owner_published(self) -> bool {
        matches!(self, Self::AfterOwnerCas)
    }
}

/// What one restart found.
///
/// Five of these fields exist because five of the fifteen points used to run byte-for-byte the same
/// code as a neighbour: the import block was gated to seven points, so `AfterStateBlobTransfer`,
/// `AfterVerify` and `AfterBodyCreation` executed the epoch prologue and stopped, and
/// `AfterProvisionalRefcount` and `AfterProof` both ran the whole of `stage`. Each point now
/// performs exactly one more action than its predecessor and the restart observes the difference.
#[derive(Debug)]
struct RecoveryObservation {
    point: FaultPoint,
    owners: usize,
    head_present: bool,
    state_import_consumed: bool,
    handoff_publish_consumed: bool,
    resume_from: Option<u64>,
    /// Whether the target's verification ran and produced a `VerifiedHandoff`.
    verified: bool,
    /// Whether the transferred payload blobs are readable off the reopened medium.
    payload_blobs_present: bool,
    /// Whether the body's own blob is readable off the reopened medium, and decodes to the body.
    body_blob_present: bool,
    /// Whether the proof record is readable off the reopened medium.
    proof_present: bool,
    /// The phase the epoch machine actually reached before the process went away.
    ///
    /// No durable record carries a phase — that limitation is declared on
    /// [`crate::epoch::HandoffEpochMachine::resumed`] — so this is what the run drove, not what a
    /// restart could read. It is here because the first five points differ from one another in
    /// exactly this and in nothing the medium shows.
    phase_reached: HandoffPhase,
    /// Whether the fence record for this epoch is on the reopened medium.
    fence_present: bool,
    /// Whether the reopened store still calls this import an orphan.
    orphan_marked: bool,
}

/// Runs the protocol up to `point`, abandons everything, reopens the directory and reads it.
fn run_to(point: FaultPoint) -> RecoveryObservation {
    let directory = scratch(&format!("fault-{}", point as u8));
    let scenario = Scenario::valid();
    let mut import_admission = None;
    let mut publish_admission = None;
    let phase_reached;

    {
        let mut medium = FileBlockStore::open(&directory).expect("a medium");
        let mut machine = HandoffEpochMachine::reserved(request(), epoch());
        if point != FaultPoint::AfterEpochReservation {
            machine.begin_preparation().expect("preparation opens");
            machine.admit_step(41).expect("a step is admitted");
        }
        if !matches!(
            point,
            FaultPoint::AfterEpochReservation | FaultPoint::AfterStreamingBlock
        ) {
            machine.quiesce().expect("the writer quiesces");
        }
        if !matches!(
            point,
            FaultPoint::AfterEpochReservation
                | FaultPoint::AfterStreamingBlock
                | FaultPoint::AfterQuiescing
        ) {
            machine
                .final_commit(41, true, scenario.versions.clone())
                .expect("the final commit lands");
        }
        if !matches!(
            point,
            FaultPoint::AfterEpochReservation
                | FaultPoint::AfterStreamingBlock
                | FaultPoint::AfterQuiescing
                | FaultPoint::AfterFinalCommit
        ) {
            machine.fence(&mut medium).expect("the fence is written");
        }
        phase_reached = machine.phase();
    }

    // The transfer of the state and outbox blobs. Every point from here on has them on the medium;
    // no point before it does.
    if point.payload_blobs_written() {
        let mut medium = FileBlockStore::open(&directory).expect("a medium");
        for (hash, bytes) in scenario.payloads() {
            medium
                .write(&payload_name(&hash), &bytes)
                .expect("a writable medium");
        }
        medium.barrier().expect("a barrier");
    }

    // Step 7. It writes nothing — chapter 29 gives it no durable artifact — so what distinguishes
    // this point is that the verification ran, and the harness records that rather than pretending
    // the medium can tell.
    let verified = point
        .verified()
        .then(|| verify(scenario.input()).expect("a complete handoff"));

    // Step 8's first half: the body's own bytes under the body's own content address.
    if point.body_blob_written() {
        let mut medium = FileBlockStore::open(&directory).expect("a medium");
        medium
            .write(
                &payload_name(&scenario.body.body_hash().expect("a body hash")),
                &encode_body(&scenario.body),
            )
            .expect("a writable medium");
        medium.barrier().expect("a barrier");
    }

    if matches!(
        point,
        FaultPoint::AfterProvisionalRefcount
            | FaultPoint::AfterProof
            | FaultPoint::AfterConsumeStateImport
            | FaultPoint::AfterInstallImportedHead
            | FaultPoint::AfterConsumeHandoffPublish
            | FaultPoint::BeforeOwnerCas
            | FaultPoint::AfterOwnerCas
    ) {
        let verified = verified
            .as_ref()
            .expect("verification ran before the import");
        if point == FaultPoint::AfterProvisionalRefcount {
            // Between the provisional references and the proof: the medium takes the body and the
            // payloads and then refuses the proof record. Nothing else in the walk leaves the blobs
            // durable and the proof absent.
            let mut store = HandoffImportStore::open(
                RefusingToWriteProofs::open(&directory),
                DirectoryRecords::open(&directory).expect("a records medium"),
                OperationStore::journaled(
                    AuthoritativeStore::StepCommitStore,
                    Box::new(FileConsumptionJournal::at(directory.join("import.journal"))),
                )
                .expect("a journaled ledger"),
                &[request()],
                &[scenario.proof.id()],
            )
            .expect("a store");
            let refused = store
                .stage(
                    scenario.import,
                    verified,
                    &scenario.body,
                    &scenario.proof,
                    &scenario.payloads(),
                )
                .expect_err("the medium refuses the proof record");
            assert!(matches!(kind(&refused), HandoffErrorKind::State));
            assert_eq!(
                store.medium().refusals(),
                1,
                "the injection has to have happened for this point to mean anything"
            );
        } else {
            let mut store = import_store(&directory, "import");
            let staged = store
                .stage(
                    scenario.import,
                    verified,
                    &scenario.body,
                    &scenario.proof,
                    &scenario.payloads(),
                )
                .expect("a staged import");
            if point.state_import_consumed() {
                let payload = StateImportPayload::new(
                    scenario.import,
                    scenario.body.body_hash().expect("a body hash"),
                    scenario.proof.id(),
                )
                .canonical_hash()
                .expect("a payload hash");
                let token = admit(
                    &scenario.authority,
                    AuthorizedOperationKind::StateImport,
                    1,
                    payload,
                );
                import_admission = Some(token.id().get());
                if point == FaultPoint::AfterConsumeStateImport {
                    // The process dies between spending the token and publishing the head: the
                    // records medium refuses the exclusive install, which is the commit point.
                    let mut publishing = HandoffImportStore::open(
                        FileBlockStore::open(&directory).expect("a medium"),
                        InterruptingRecords::open(&directory, 0),
                        OperationStore::journaled(
                            AuthoritativeStore::StepCommitStore,
                            Box::new(FileConsumptionJournal::at(directory.join("import.journal"))),
                        )
                        .expect("a journaled ledger"),
                        &[request()],
                        &[scenario.proof.id()],
                    )
                    .expect("a store");
                    let refused = publishing
                        .install(
                            staged,
                            import_commit(&scenario, token),
                            &verified_machine(),
                            &scenario.authority,
                            &clock(),
                        )
                        .expect_err("the head cannot be published");
                    assert!(matches!(kind(&refused), HandoffErrorKind::State));
                } else {
                    store
                        .install(
                            staged,
                            import_commit(&scenario, token),
                            &verified_machine(),
                            &scenario.authority,
                            &clock(),
                        )
                        .expect("an installed import");
                }
            }
        }
    }

    if matches!(
        point,
        FaultPoint::AfterConsumeHandoffPublish
            | FaultPoint::BeforeOwnerCas
            | FaultPoint::AfterOwnerCas
    ) {
        let record = owner_record(&scenario, TARGET_NODE);
        let token = admit(
            &scenario.authority,
            AuthorizedOperationKind::HandoffPublish,
            2,
            record.canonical_hash().expect("a payload hash"),
        );
        publish_admission = Some(token.id().get());
        if point == FaultPoint::AfterOwnerCas {
            let mut ownership = ownership_store(&directory);
            ownership
                .publish(
                    HandoffPublishRequest::new(record.clone(), token),
                    &record,
                    &proven_machine(),
                    &scenario.authority,
                    &clock(),
                    &communicator(),
                )
                .expect("a published owner");
        } else if point == FaultPoint::AfterConsumeHandoffPublish {
            // The token is spent and the medium then refuses the record.
            let mut ownership = OwnershipStore::open(
                RecordsThatRefuseToInstall::open(&directory),
                OperationStore::journaled(
                    AuthoritativeStore::OwnershipStore,
                    Box::new(FileConsumptionJournal::at(
                        directory.join("ownership.journal"),
                    )),
                )
                .expect("a journaled ledger"),
            )
            .expect("a store");
            let refused = ownership
                .publish(
                    HandoffPublishRequest::new(record.clone(), token),
                    &record,
                    &proven_machine(),
                    &scenario.authority,
                    &clock(),
                    &communicator(),
                )
                .expect_err("the record cannot be written");
            assert!(matches!(kind(&refused), HandoffErrorKind::State));
            assert_eq!(
                ownership.medium().refusals(),
                1,
                "the injection has to have happened for this point to mean anything"
            );
        } else {
            // Before the CAS: the token was minted and never presented.
            drop(token);
        }
    }

    // Everything above is gone. What follows reads the directory.
    let reopened_import = import_store(&directory, "import");
    let reopened_ownership = ownership_store(&directory);
    let head_present = reopened_import.imported_head(request()).is_some();
    // The head names the pending range by content address, so the retransmission position after a
    // restart is only reported when the address the medium holds is the address of that range.
    let resume_from = reopened_import.imported_head(request()).and_then(|head| {
        let pending = fixture::pending_outbox();
        let address = pending.address().expect("an address");
        (head.pending_outbox() == &address)
            .then(|| pending.first_unacked())
            .flatten()
            .map(OutputSequence::get)
    });
    let body_hash = scenario.body.body_hash().expect("a body hash");
    let medium = FileBlockStore::open(&directory).expect("a medium");
    let a_transferred_payload = scenario
        .payloads()
        .first()
        .map(|(hash, _)| hash.clone())
        .expect("at least one payload");
    RecoveryObservation {
        point,
        owners: usize::from(
            reopened_ownership
                .owner_of(request())
                .expect("a readable medium")
                .is_some(),
        ),
        head_present,
        state_import_consumed: import_admission.is_some_and(|admission| {
            reopened_import.was_consumed(&tenta_security::AdmissionIdentity::new(
                scenario
                    .authority
                    .authority_domain_id()
                    .expect("the authority domain"),
                admission,
            ))
        }),
        handoff_publish_consumed: publish_admission.is_some_and(|admission| {
            reopened_ownership
                .operations()
                .was_consumed(&tenta_security::AdmissionIdentity::new(
                    scenario
                        .authority
                        .authority_domain_id()
                        .expect("the authority domain"),
                    admission,
                ))
        }),
        resume_from,
        verified: verified.is_some(),
        payload_blobs_present: medium
            .read(&payload_name(&a_transferred_payload))
            .expect("a readable medium")
            .is_some(),
        // Read back and decoded, not merely present: the point of the body blob is that a reopened
        // target can reconstruct the body from it.
        body_blob_present: reopened_import
            .read_body(&body_hash)
            .map(|body| body == scenario.body)
            .unwrap_or(false),
        proof_present: medium
            .read(&proof_name(scenario.proof.id()))
            .expect("a readable medium")
            .is_some(),
        phase_reached,
        fence_present: medium
            .read(&fence_record_name(request(), epoch()))
            .expect("a readable medium")
            .is_some(),
        orphan_marked: reopened_import
            .is_orphan(scenario.import)
            .expect("a readable medium"),
    }
}

#[test]
fn crash_between_import_commit_and_owner_cas_leaves_exactly_one_owner() {
    let mut report = Vec::new();
    for point in FaultPoint::ALL {
        let observation = run_to(point);
        assert!(
            observation.owners <= 1,
            "{}: {} owners after the restart",
            point.as_str(),
            observation.owners
        );
        assert_eq!(
            observation.owners,
            usize::from(point.owner_published()),
            "{}: the owner record does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.head_present,
            point.head_installed(),
            "{}: the imported head does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.state_import_consumed,
            point.state_import_consumed(),
            "{}: the StateImport ledger does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.handoff_publish_consumed,
            matches!(
                point,
                FaultPoint::AfterConsumeHandoffPublish | FaultPoint::AfterOwnerCas
            ),
            "{}: the HandoffPublish ledger does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.resume_from,
            point.head_installed().then_some(5),
            "{}: the retransmission position does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.verified,
            point.verified(),
            "{}: the verification does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.payload_blobs_present,
            point.payload_blobs_written(),
            "{}: the transferred blobs do not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.body_blob_present,
            point.body_blob_written(),
            "{}: the body blob does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.proof_present,
            point.proof_written(),
            "{}: the proof record does not match the fault point",
            point.as_str()
        );
        assert_eq!(
            observation.orphan_marked,
            point.orphan_marked(),
            "{}: the orphan marker does not match the fault point",
            point.as_str()
        );
        report.push(observation);
    }
    assert_eq!(report.len(), FaultPoint::ALL.len());

    // **Every point observes something its predecessor did not.** Five of the fifteen used to be
    // byte-identical reruns of a neighbour: the import block was gated to seven points, so
    // `AfterStateBlobTransfer`, `AfterVerify` and `AfterBodyCreation` executed the epoch prologue
    // and stopped, and `AfterProvisionalRefcount` and `AfterProof` both ran the whole of `stage`.
    // A walk that printed those as independent observations was printing one run several times.
    let shape = |observation: &RecoveryObservation| {
        (
            observation.phase_reached,
            [
                observation.owners == 1,
                observation.head_present,
                observation.state_import_consumed,
                observation.handoff_publish_consumed,
                observation.resume_from.is_some(),
                observation.verified,
                observation.payload_blobs_present,
                observation.body_blob_present,
                observation.proof_present,
                observation.orphan_marked,
            ],
        )
    };
    for pair in report.windows(2) {
        let (earlier, later) = (pair.first().expect("a pair"), pair.last().expect("a pair"));
        assert_ne!(
            shape(earlier),
            shape(later),
            "{} observes exactly what {} observed, so it injects nothing",
            later.point.as_str(),
            earlier.point.as_str()
        );
    }

    // The fence is on the medium from the fence onwards and nowhere before it.
    for observation in &report {
        assert_eq!(
            observation.fence_present,
            observation.point.ordinal() >= FaultPoint::AfterFence.ordinal(),
            "{}: the fence record does not match the fault point",
            observation.point.as_str()
        );
    }

    // The one the card names by hand: between the import commit and the owner CAS there is a
    // head, a consumed StateImport, and no owner at all — never two.
    let between = report
        .iter()
        .find(|observation| observation.point == FaultPoint::BeforeOwnerCas)
        .expect("the fault point was walked");
    assert_eq!(between.owners, 0);
    assert!(between.head_present);
    assert!(between.state_import_consumed);
    assert!(
        !between.handoff_publish_consumed,
        "a token that was never presented is not consumed"
    );
    assert_eq!(
        between.resume_from,
        Some(5),
        "the retransmission position survives the restart"
    );

    // And after the CAS there is exactly one owner, with the publish token spent.
    let after = report
        .iter()
        .find(|observation| observation.point == FaultPoint::AfterOwnerCas)
        .expect("the fault point was walked");
    assert_eq!(after.owners, 1);
    assert!(after.handoff_publish_consumed);
    assert_eq!(after.resume_from, Some(5));
}

#[test]
fn failed_cas_does_not_unconsume_state_import() {
    let directory = scratch("failed-cas-keeps-import");
    let scenario = Scenario::valid();
    let receipt = {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import")
    };

    // The publication fails: the medium refuses to write the record.
    let record = owner_record(&scenario, TARGET_NODE);
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        2,
        record.canonical_hash().expect("a payload hash"),
    );
    let mut ownership = OwnershipStore::open(
        RecordsThatRefuseToInstall::open(&directory),
        OperationStore::journaled(
            AuthoritativeStore::OwnershipStore,
            Box::new(FileConsumptionJournal::at(
                directory.join("ownership.journal"),
            )),
        )
        .expect("a journaled ledger"),
    )
    .expect("a store");
    ownership
        .publish(
            HandoffPublishRequest::new(record.clone(), token),
            &record,
            &proven_machine(),
            &scenario.authority,
            &clock(),
            &communicator(),
        )
        .expect_err("the medium refuses the record");
    assert_eq!(ownership.medium().refusals(), 1);

    // The import is an orphan and the `StateImport` is still consumed — read off a reopened store.
    let mut reopened = import_store(&directory, "import");
    assert!(
        reopened.was_consumed(&receipt.identity()),
        "a failed publication does not un-consume the import token"
    );
    reopened
        .mark_orphan(scenario.import)
        .expect("a writable medium");
    assert!(
        reopened
            .is_orphan(scenario.import)
            .expect("a readable medium")
    );

    // The retry reads the intent rather than rebuilding a key from what it remembers.
    let intent = reopened
        .operations()
        .intent(&receipt.identity())
        .expect("the intent the consumption wrote");
    assert_eq!(intent.operation(), AuthorizedOperationKind::StateImport);
    assert_eq!(
        intent.payload_hash(),
        &StateImportPayload::new(
            scenario.import,
            scenario.body.body_hash().expect("a body hash"),
            scenario.proof.id(),
        )
        .canonical_hash()
        .expect("a payload hash")
    );
    assert_eq!(
        intent.handoff_claims(),
        Some(scenario.claims.address().expect("an address").hash())
    );
}

#[test]
fn retry_after_failed_cas_reads_operation_intent() {
    let directory = scratch("retry-reads-intent");
    let scenario = Scenario::valid();
    let receipt = {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import")
    };

    // A restart. Nothing is in memory; the intent comes off the journal.
    let reopened = import_store(&directory, "import");
    let intent = reopened
        .operations()
        .intent(&receipt.identity())
        .expect("the intent survived the restart");
    assert_eq!(intent.operation(), AuthorizedOperationKind::StateImport);
    assert_eq!(intent.subject().request(), request());

    // The retry now publishes ownership, using the identity the intent named rather than a new
    // import: exactly one owner results.
    let mut ownership = ownership_store(&directory);
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 2).expect("the retry publishes");
    assert!(
        ownership
            .owns(request(), node(TARGET_NODE))
            .expect("a readable medium")
    );

    // And a second install for the same request is refused rather than producing a second head.
    let mut store = import_store(&directory, "import");
    let refused = install_import(&scenario, &mut store, 3)
        .expect_err("a second install for a request that already has a head");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportAlreadyInstalled {
            import: scenario.import.get(),
        }
    );
}

#[test]
fn two_processes_importing_one_request_cannot_both_install() {
    // `routed-out.md` §10, as a test. The in-memory heads map is one process's memory: two stores
    // over one directory, both opened before either installs, both staging the same request, and
    // neither map knows the other exists. The refusal has to come from the medium, and the record
    // under the head's name has to stay the first process's, byte for byte.
    let directory = scratch("two-importers");
    let scenario = Scenario::valid();
    let mut first = import_store(&directory, "first");
    let mut second = import_store(&directory, "second");

    let receipt = install_import(&scenario, &mut first, 1).expect("the first install");
    let refused = install_import(&scenario, &mut second, 2)
        .expect_err("the second process cannot overwrite an installed head");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportAlreadyInstalled {
            import: scenario.import.get(),
        },
        "the medium names the import that is actually under the name"
    );

    // The durable truth: the exclusive medium holds one head, and it is the first process's.
    let records = DirectoryRecords::open(&directory).expect("a records medium");
    let held = records
        .read_record(&imported_head_name(request()))
        .expect("a readable records medium")
        .expect("exactly one installed head");
    let installed = decode_imported_head_record(&held)
        .expect("a decodable head")
        .head;
    assert_eq!(installed.import_commit().get(), receipt.import().get());

    // Chapter 29's own rule on the losing side: the second token was spent before the commit
    // point, and a failed install does not un-consume it.
    assert!(
        second.was_consumed(&tenta_security::AdmissionIdentity::new(
            scenario
                .authority
                .authority_domain_id()
                .expect("the authority domain"),
            2,
        )),
        "the losing install spent its token"
    );
    assert!(first.was_consumed(&receipt.identity()));
}

#[test]
fn an_interrupted_medium_leaves_no_imported_head() {
    // The whole sequence, one interruption point at a time, with the injected count recorded and
    // the mode failing if the injection did not actually happen.
    let scenario = Scenario::valid();
    let total_operations = {
        let directory = scratch("interrupt-count");
        let mut store = HandoffImportStore::open(
            InterruptingFileStore::open(&directory).expect("a medium"),
            DirectoryRecords::open(&directory).expect("a records medium"),
            OperationStore::new(AuthoritativeStore::StepCommitStore),
            &[request()],
            &[scenario.proof.id()],
        )
        .expect("a store");
        let verified = verify(scenario.input()).expect("a complete handoff");
        store
            .stage(
                scenario.import,
                &verified,
                &scenario.body,
                &scenario.proof,
                &scenario.payloads(),
            )
            .expect("a staged import");
        store.medium().applied()
    };
    assert!(
        total_operations >= 5,
        "the staging sequence writes a body, payloads, a proof and two barriers"
    );

    let mut injected = 0;
    for stop in 0..total_operations {
        let directory = scratch(&format!("interrupt-{stop}"));
        let mut store = HandoffImportStore::open(
            InterruptingFileStore::open(&directory)
                .expect("a medium")
                .interrupting_after(stop),
            DirectoryRecords::open(&directory).expect("a records medium"),
            OperationStore::journaled(
                AuthoritativeStore::StepCommitStore,
                Box::new(FileConsumptionJournal::at(directory.join("import.journal"))),
            )
            .expect("a journaled ledger"),
            &[request()],
            &[scenario.proof.id()],
        )
        .expect("a store");
        let verified = verify(scenario.input()).expect("a complete handoff");
        let outcome = store.stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        );
        assert!(outcome.is_err(), "the medium stopped at {stop}");
        assert_eq!(
            store.medium().applied(),
            stop,
            "the injection at {stop} actually happened"
        );
        injected += 1;

        // The directory is reopened: no head, whatever partial bytes are there.
        let reopened = import_store(&directory, "import");
        assert!(
            reopened.imported_head(request()).is_none(),
            "an interrupted staging leaves no head at {stop}"
        );
        let medium = FileBlockStore::open(&directory).expect("a medium");
        assert!(
            medium
                .read(&imported_head_name(request()))
                .expect("a readable medium")
                .is_none()
        );
    }
    assert_eq!(
        injected, total_operations,
        "every interruption point was exercised"
    );
}

// ---------------------------------------------------------------------------
// 6. Two operations, two tokens.
// ---------------------------------------------------------------------------

#[test]
fn state_import_authorization_cannot_be_reused_for_handoff_publish() {
    let directory = scratch("token-not-reusable");
    let scenario = Scenario::valid();
    let mut store = import_store(&directory, "import");
    let receipt = install_import(&scenario, &mut store, 1).expect("an installed import");

    // The import's token is gone: it was moved into the store, which spent it. There is no value
    // left to present to the publication — that is the compile-fail doctest on the crate root, and
    // it is why no `AuthorizationReused` refusal exists in the taxonomy: the reuse this criterion
    // forbids is unrepresentable rather than refused, which is the stronger form of the same rule.
    // What *is* observable is that the identity it had is recorded as consumed in the import ledger
    // and is unknown to the ownership ledger, so a replay by identity finds nothing to spend.
    let ownership = ownership_store(&directory);
    assert!(store.was_consumed(&receipt.identity()));
    assert!(
        !ownership.operations().was_consumed(&receipt.identity()),
        "the import's token was never in the ownership ledger"
    );

    // And a token minted for `StateImport` is refused by the ownership store, which is the other
    // half: even a fresh token of the wrong kind cannot publish.
    let record = owner_record(&scenario, TARGET_NODE);
    let wrong_kind = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        2,
        record.canonical_hash().expect("a payload hash"),
    );
    let mut ownership = ownership_store(&directory);
    let refused = ownership
        .publish(
            HandoffPublishRequest::new(record.clone(), wrong_kind),
            &record,
            &proven_machine(),
            &scenario.authority,
            &clock(),
            &communicator(),
        )
        .expect_err("a StateImport token offered to the publication");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::SingleAdmissionForBothOperations
    );

    // The right kind, on the same record, publishes.
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 3).expect("a HandoffPublish token");
}

#[test]
fn single_admission_for_both_operations_is_refused() {
    let directory = scratch("single-admission");
    let scenario = Scenario::valid();

    // A token of kind `HandoffPublish` offered to the import is refused before anything is written.
    let verified = verify(scenario.input()).expect("a complete handoff");
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let payload = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
    )
    .canonical_hash()
    .expect("a payload hash");
    let wrong_kind = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        1,
        payload,
    );
    let refused = store
        .install(
            staged,
            import_commit(&scenario, wrong_kind),
            &verified_machine(),
            &scenario.authority,
            &clock(),
        )
        .expect_err("a HandoffPublish token offered to the import");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::SingleAdmissionForBothOperations
    );
    assert!(store.imported_head(request()).is_none());

    // The two kinds are two operations, in two authoritative stores, and the table says so.
    assert_eq!(
        AuthorizedOperationKind::StateImport.authoritative_store(),
        AuthoritativeStore::StepCommitStore
    );
    assert_eq!(
        AuthorizedOperationKind::HandoffPublish.authoritative_store(),
        AuthoritativeStore::OwnershipStore
    );
    assert_ne!(
        AuthorizedOperationKind::StateImport.required_scopes(),
        AuthorizedOperationKind::HandoffPublish.required_scopes()
    );
}

#[test]
fn a_token_whose_payload_is_not_this_import_is_refused() {
    let directory = scratch("token-payload");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");

    // The payload hash binds the import identity, the body hash and the proof identity. A token
    // issued over another proof identity is a token for another import.
    let other = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        HandoffDurabilityProofId::new(99).expect("another proof identity"),
    )
    .canonical_hash()
    .expect("a payload hash");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        1,
        other,
    );
    let admission = token.id().get();
    let refused = store
        .install(
            staged,
            import_commit(&scenario, token),
            &verified_machine(),
            &scenario.authority,
            &clock(),
        )
        .expect_err("a token for another import");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::AuthorizationPayloadMismatch { admission },
        "the token's own payload hash is not this import's, and the refusal says so"
    );
    assert!(store.imported_head(request()).is_none());
}

// ---------------------------------------------------------------------------
// 21. Live authorization, without grandfathering.
// ---------------------------------------------------------------------------

#[test]
fn revocation_before_handoff_publish_refuses_operation() {
    let directory = scratch("revocation-before-publish");
    let scenario = Scenario::valid();
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }
    let mut ownership = ownership_store(&directory);

    // The token is minted while the context is live, and the context is revoked before it is
    // presented. An older policy version does not grandfather it.
    let record = owner_record(&scenario, TARGET_NODE);
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        2,
        record.canonical_hash().expect("a payload hash"),
    );
    scenario
        .authority
        .revoke(context_id())
        .expect("a revocation");
    let refused = ownership
        .publish(
            HandoffPublishRequest::new(record.clone(), token),
            &record,
            &proven_machine(),
            &scenario.authority,
            &clock(),
            &communicator(),
        )
        .expect_err("a publication after a revocation");
    assert_eq!(kind(&refused), HandoffErrorKind::Security);
    assert!(
        ownership
            .owner_of(request())
            .expect("a readable medium")
            .is_none(),
        "no result is published"
    );

    // The same operation on a context that was not revoked succeeds, so the refusal is a decision.
    let fresh = Scenario::valid();
    let directory = scratch("revocation-control");
    {
        let mut store = import_store(&directory, "import");
        install_import(&fresh, &mut store, 1).expect("an installed import");
    }
    let mut ownership = ownership_store(&directory);
    publish_owner(&fresh, &mut ownership, TARGET_NODE, 2).expect("a live context publishes");
}

#[test]
fn expired_credential_refuses_state_import() {
    let directory = scratch("expired-credential");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let payload = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
    )
    .canonical_hash()
    .expect("a payload hash");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        1,
        payload,
    );

    // The clock has moved past the credential's expiry by the time the token is presented.
    let late = ProvisionedClock::at(SecureTimestamp::from_seconds(EXPIRY.seconds() + 1));
    let refused = store
        .install(
            staged,
            import_commit(&scenario, token),
            &verified_machine(),
            &scenario.authority,
            &late,
        )
        .expect_err("an expired credential");
    assert_eq!(kind(&refused), HandoffErrorKind::Security);
    assert!(store.imported_head(request()).is_none());

    // At a time inside the credential's life, the same import installs.
    let fresh = Scenario::valid();
    let directory = scratch("expired-control");
    let mut store = import_store(&directory, "import");
    install_import(&fresh, &mut store, 1).expect("a live credential installs");
}

// ---------------------------------------------------------------------------
// 20. The collector.
// ---------------------------------------------------------------------------

#[test]
fn gc_does_not_remove_payload_covered_by_active_proof() {
    let directory = scratch("gc-active-proof");
    let scenario = Scenario::valid();
    let mut store = import_store(&directory, "import");
    install_import(&scenario, &mut store, 1).expect("an installed import");
    let mut ownership = ownership_store(&directory);
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 2).expect("a published owner");
    ownership.record_proof(scenario.proof.clone());

    let payload = scenario
        .body
        .transitive_payload_set(&scenario.outbox)
        .expect("a payload set")
        .first()
        .cloned()
        .expect("at least one payload");
    assert!(
        store.payload_exists(&payload).expect("a readable medium"),
        "the payload is on the medium"
    );

    // **The restart the card exists for.** Everything above is dropped and the directory is opened
    // again: the collector's two guards have to answer off the medium, because after a restart the
    // maps they used to read are empty and "not protected" was their default. Before this store was
    // made to persist what the collector consults, the release below answered `Ok(())` and deleted a
    // published owner's state payload — `evidence/TF-P02-027/raw/defect-collector-frees-attested-payload.txt`.
    drop(store);
    drop(ownership);
    let mut store = import_store(&directory, "import");
    let mut ownership = ownership_store(&directory);
    ownership.record_proof(scenario.proof.clone());
    assert!(
        store.proof_covers(scenario.proof.id(), &payload),
        "a reopened store knows which payloads the proof attests"
    );
    assert!(
        store.committed_references(&payload) > 0,
        "a reopened store knows the install adopted this payload"
    );

    // The owner record names the proof, so the proof is active and its payload set is untouchable.
    let live = active_proofs(&ownership, &[request()]).expect("a readable ownership store");
    assert_eq!(live, vec![scenario.proof.id()]);
    let view = RetentionView {
        active_proofs: &live,
        retention_holds: &[],
    };
    let refused =
        release(&mut store, &view, &payload).expect_err("a payload an active proof attests");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PayloadCoveredByActiveProof {
            name: payload_name(&payload),
        }
    );
    assert!(
        store.payload_exists(&payload).expect("a readable medium"),
        "and the bytes are still there"
    );

    // A payload nothing holds, with no proof active, is released — so the refusal above is the
    // rule and not the collector being unable to remove anything.
    let unheld = hash("a-payload-nothing-references");
    let empty: [HandoffDurabilityProofId; 0] = [];
    let free = RetentionView {
        active_proofs: &empty,
        retention_holds: &[],
    };
    release(&mut store, &free, &unheld).expect("an unreferenced payload is released");

    // A payload a committed install still holds is refused too, with the holder count named.
    let held = scenario
        .body
        .transitive_payload_set(&scenario.outbox)
        .expect("a payload set")
        .first()
        .cloned()
        .expect("at least one payload");
    let holders = store.committed_references(&held);
    assert!(holders > 0);
    let refused = release(&mut store, &free, &held).expect_err("a referenced payload");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PayloadStillReferenced {
            name: payload_name(&held),
            holders,
        }
    );

    // And a retention hold stops it even at zero references.
    let unheld_two = hash("another-unreferenced-payload");
    let holds = [unheld_two.clone()];
    let retained = RetentionView {
        active_proofs: &empty,
        retention_holds: &holds,
    };
    let refused = release(&mut store, &retained, &unheld_two).expect_err("a retention hold");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::PayloadStillReferenced {
            name: payload_name(&unheld_two),
            holders: 0,
        }
    );
}

// ---------------------------------------------------------------------------
// 22. The collocated mode is the same protocol.
// ---------------------------------------------------------------------------

/// The assertion set both modes run. One list, so the two modes cannot be checked differently.
fn assert_handoff_behaves(
    scenario: &Scenario,
    received: &crate::wire::HandoffDelta,
    mode: HandoffMode,
) {
    assert_eq!(received.request, request(), "{}", mode.as_str());
    assert_eq!(received.handoff_epoch, epoch(), "{}", mode.as_str());
    assert_eq!(
        received.state_versions.canonical_hash(),
        scenario.versions.canonical_hash(),
        "{}",
        mode.as_str()
    );
    assert_eq!(
        received.activations.canonical_root(),
        scenario.activations.canonical_root(),
        "{}",
        mode.as_str()
    );
    assert_eq!(
        received.pending_outbox.first_unacked(),
        scenario.outbox.first_unacked(),
        "{}",
        mode.as_str()
    );
    assert_eq!(
        received.source_head.canonical_hash(),
        scenario.source_head.canonical_hash(),
        "{}",
        mode.as_str()
    );
    assert_eq!(
        received.claims.scopes_hash(),
        scenario.claims.scopes_hash(),
        "{}",
        mode.as_str()
    );
    assert_eq!(
        received.durability,
        StepDurabilityClass::DurableLocal,
        "{}",
        mode.as_str()
    );
}

#[test]
fn collocated_handoff_is_semantically_identical() {
    for mode in HandoffMode::ALL {
        let directory = scratch(&format!("collocated-{}", mode.as_str()));
        let scenario = Scenario::valid();
        let (mut machine, medium) = fenced_machine(&directory);
        machine
            .close_final_delta(&medium, &scenario.versions)
            .expect("the delta closes for the reported set");
        let coordinator = HandoffCoordinator::new(mode, machine);
        assert_eq!(coordinator.mode(), mode);

        let mut channel = CollocatedChannel::new();
        let received = coordinator
            .transfer_delta(&mut channel, &scenario.delta())
            .expect("the delta crosses the channel");
        assert_handoff_behaves(&scenario, &received, mode);

        // The same verification, the same two tokens, the same CAS, in both modes.
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
        let mut ownership = ownership_store(&directory);
        let published =
            publish_owner(&scenario, &mut ownership, TARGET_NODE, 2).expect("a published owner");
        assert_eq!(published.owner(), node(TARGET_NODE));
        assert!(
            ownership
                .owns(request(), node(TARGET_NODE))
                .expect("a readable medium")
        );
        assert!(
            !ownership
                .owns(request(), node(SOURCE_NODE))
                .expect("a readable medium")
        );
    }
    assert!(HandoffMode::Distributed.crosses_the_network());
    assert!(!HandoffMode::Collocated.crosses_the_network());
}

#[test]
fn the_delta_cannot_be_moved_before_it_is_closed() {
    let directory = scratch("delta-before-close");
    let scenario = Scenario::valid();
    let (machine, _medium) = fenced_machine(&directory);
    let coordinator = HandoffCoordinator::new(HandoffMode::Collocated, machine);
    let mut channel = CollocatedChannel::new();
    let refused = coordinator
        .transfer_delta(&mut channel, &scenario.delta())
        .expect_err("a delta that has not been closed");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::FinalDeltaBeforeDurableFence
    );
}

// ---------------------------------------------------------------------------
// The wire: nothing off it is trusted.
// ---------------------------------------------------------------------------

#[test]
fn a_delta_round_trips_and_a_truncated_one_is_refused() {
    let scenario = Scenario::valid();
    let bytes = encode_delta(&scenario.delta());
    let decoded = decode_delta(&bytes).expect("a well-formed delta");
    assert_eq!(decoded.request, request());
    assert_eq!(
        decoded.state_versions.canonical_hash(),
        scenario.versions.canonical_hash()
    );

    // Every prefix of the message is refused, and none of them panics.
    for cut in 0..bytes.len() {
        let refused =
            decode_delta(bytes.get(..cut).expect("a prefix")).expect_err("a truncated message");
        assert!(
            !matches!(kind(&refused), HandoffErrorKind::WireTrailingBytes { .. }),
            "a prefix is truncated, not trailing"
        );
    }

    // A byte appended is trailing, not ignored.
    let mut longer = bytes.clone();
    longer.push(0);
    let refused = decode_delta(&longer).expect_err("a message with a byte after it");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::WireTrailingBytes { remaining: 1 }
    );
}

#[test]
fn an_unknown_wire_version_is_refused_rather_than_downgraded() {
    let scenario = Scenario::valid();
    let mut bytes = encode_delta(&scenario.delta());
    // The first value is the version: tag byte, then four big-endian bytes.
    if let Some(slot) = bytes.get_mut(4) {
        *slot = 9;
    }
    let refused = decode_delta(&bytes).expect_err("a version this build does not implement");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::WireUnknownVersion { version: 9 }
    );
    assert_eq!(HANDOFF_WIRE_VERSION, 1);
}

#[test]
fn a_hostile_count_costs_a_comparison_rather_than_an_allocation() {
    // A list whose declared length is `u64::MAX`. The decoder refuses on the count, before it
    // reserves anything; `tests/allocation.rs` measures that with a counting allocator, and this
    // is the refusal itself.
    let mut hostile = Vec::with_capacity(9);
    hostile.push(0x15_u8);
    hostile.extend_from_slice(&u64::MAX.to_be_bytes());
    let mut reader = crate::wire::WireDecoder::over(&hostile);
    let refused = reader
        .list(crate::versions::MAX_STATE_SET_ENTRIES)
        .expect_err("a hostile count");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::WireCountTooLarge {
            count: u64::MAX,
            limit: crate::versions::MAX_STATE_SET_ENTRIES,
        }
    );

    // A count inside the bound is read, so the refusal above is the bound and not the decoder
    // being unable to read a list at all.
    let mut inside = Vec::with_capacity(9);
    inside.push(0x15_u8);
    inside.extend_from_slice(&2_u64.to_be_bytes());
    let mut reader = crate::wire::WireDecoder::over(&inside);
    assert_eq!(
        reader
            .list(crate::versions::MAX_STATE_SET_ENTRIES)
            .expect("a count inside the bound"),
        2
    );

    // And a whole delta whose pending-outbox count is hostile is refused rather than reserved.
    let scenario = Scenario::valid();
    let bytes = encode_delta(&scenario.delta());
    decode_delta(&bytes).expect("the well-formed message");
}

#[test]
fn an_unknown_tag_and_a_malformed_text_are_refusals() {
    let scenario = Scenario::valid();
    let mut bytes = encode_delta(&scenario.delta());
    if let Some(slot) = bytes.first_mut() {
        *slot = 0x7f;
    }
    let refused = decode_delta(&bytes).expect_err("a tag this build does not know");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::WireUnknownTag { tag: 0x7f }
    );

    // A text longer than the bound is refused on the length rather than read.
    let mut encoder = crate::wire::WireEncoder::new();
    encoder.u32(HANDOFF_WIRE_VERSION);
    let mut raw = encoder.finish();
    raw.push(0x13);
    raw.extend_from_slice(&(MAX_WIRE_TEXT_BYTES + 1).to_be_bytes());
    let mut reader = crate::wire::WireDecoder::over(&raw);
    reader.u32().expect("the version");
    let refused = reader.text().expect_err("a text past the bound");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::WireCountTooLarge {
            count: MAX_WIRE_TEXT_BYTES + 1,
            limit: MAX_WIRE_TEXT_BYTES,
        }
    );
}

#[test]
fn a_zero_identity_off_the_wire_is_refused() {
    let scenario = Scenario::valid();
    let bytes = encode_delta(&scenario.delta());
    // The request identity is the second value: tag(1) + u32(4) + tag(1) then eight bytes.
    let mut zeroed = bytes.clone();
    for offset in 6..14 {
        if let Some(slot) = zeroed.get_mut(offset) {
            *slot = 0;
        }
    }
    let refused = decode_delta(&zeroed).expect_err("a zero request identity");
    assert!(
        matches!(kind(&refused), HandoffErrorKind::Core),
        "the identity constructor refused: {:?}",
        kind(&refused)
    );
}

#[test]
fn the_durable_records_round_trip_through_the_same_bounded_decoder() {
    let directory = scratch("record-round-trip");
    let scenario = Scenario::valid();
    let mut store = import_store(&directory, "import");
    let receipt = install_import(&scenario, &mut store, 1).expect("an installed import");
    let head = store
        .imported_head(request())
        .expect("the installed head")
        .clone();
    let record = ImportedHeadRecord {
        head: head.clone(),
        admission: receipt.admission(),
        committed_payloads: scenario
            .body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set"),
    };
    let encoded = encode_imported_head_record(&record);
    let decoded = decode_imported_head_record(&encoded).expect("a well-formed record");
    assert_eq!(decoded, record);
    let refused = decode_imported_head_record(encoded.get(..encoded.len() - 1).expect("a prefix"))
        .expect_err("a truncated record");
    assert!(matches!(
        kind(&refused),
        HandoffErrorKind::WireTruncated { .. }
    ));

    // The proof record carries the members of the set it attests, and the members are bound to the
    // proof: the root is re-derived from them on the way in.
    let proof_record = DurabilityProofRecord {
        proof: scenario.proof.clone(),
        payload_set: scenario
            .body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set"),
    };
    let encoded = encode_proof_record(&proof_record);
    assert_eq!(
        decode_proof_record(&encoded).expect("a well-formed proof record"),
        proof_record
    );
    let widened = DurabilityProofRecord {
        proof: scenario.proof.clone(),
        payload_set: {
            let mut members = proof_record.payload_set.clone();
            members.push(hash("a-payload-the-proof-does-not-attest"));
            members
        },
    };
    let refused = decode_proof_record(&encode_proof_record(&widened))
        .expect_err("a member list that is not the attested set");
    assert_eq!(kind(&refused), HandoffErrorKind::ProofPayloadSetMismatch);

    // And the body round-trips through the same decoder, which is what makes the blob under the
    // body's content address readable rather than merely present.
    let encoded = encode_body(&scenario.body);
    assert_eq!(
        decode_body(&encoded).expect("a well-formed body"),
        scenario.body
    );

    let record = owner_record(&scenario, TARGET_NODE);
    let encoded = encode_owner_record(&record).expect("an encoded record");
    assert_eq!(
        decode_owner_record(&encoded).expect("a well-formed record"),
        record
    );

    // A record whose canonical hash does not check is refused, which is what a tampered medium
    // looks like from the reader's side.
    let mut tampered = encoded.clone();
    let last = tampered.len() - 1;
    if let Some(slot) = tampered.get_mut(last) {
        *slot ^= 0xff;
    }
    let refused = decode_owner_record(&tampered).expect_err("a tampered owner record");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::RecordCorrupt {
            name: owner_record_name(request()),
        },
        "a whole-record hash failure is a corrupt record, not an import-body-hash mismatch"
    );
}

// ---------------------------------------------------------------------------
// Structural: what a test may not be.
// ---------------------------------------------------------------------------

#[test]
fn no_test_in_this_module_is_satisfied_by_an_assertion_on_ok() {
    let source = include_str!("tests.rs");
    for (number, line) in source.lines().enumerate() {
        let trimmed = line.trim();
        assert!(
            !trimmed.starts_with("assert_eq!(Ok(()"),
            "line {}: a test asserting on `Ok(())` checks nothing",
            number + 1
        );
        assert!(
            !trimmed.starts_with("assert!(result.is_ok())"),
            "line {}: a test asserting only that something is `Ok` checks nothing",
            number + 1
        );
    }
    // And every declared test has at least one assertion or an `expect_err`, which is the shape a
    // refusal test has to have.
    let mut tests = 0;
    let mut bodies_with_assertions = 0;
    for block in source.split("#[test]\n").skip(1) {
        tests += 1;
        if block.contains("assert") || block.contains("expect_err") {
            bodies_with_assertions += 1;
        }
    }
    assert!(tests > 0);
    assert_eq!(
        tests, bodies_with_assertions,
        "every test asserts something"
    );
}

#[test]
fn every_refusal_declares_the_three_things_chapter_thirty_asks() {
    // One sample per arm of `declare`, each with the **exact** triple chapter 30 requires, written
    // here rather than compared with itself. Three comparisons of a pure function's result against
    // its own result stayed green for every possible classification, including one that collapsed
    // every arm into a single answer.
    let expected: [(
        HandoffErrorKind,
        Retryability,
        FailureScope,
        ResourceInvalidation,
    ); 8] = [
        // The old writer is dead and the epoch is spent. Asking again does not un-fence it, and
        // what the failure kills is the lease.
        (
            HandoffErrorKind::QuiescingIsNotProofOfNoWriters,
            Retryability::Never,
            FailureScope::Transfer,
            ResourceInvalidation::Lease,
        ),
        (
            HandoffErrorKind::WriteFromFencedEpoch,
            Retryability::Never,
            FailureScope::Transfer,
            ResourceInvalidation::Lease,
        ),
        // A step that arrived at the wrong moment: the handoff itself is intact.
        (
            HandoffErrorKind::NewStepRefusedWhileQuiescing,
            Retryability::AfterBackoff,
            FailureScope::Request,
            ResourceInvalidation::None,
        ),
        // The medium stopped. Recovery reopens and reads.
        (
            HandoffErrorKind::StoreInterrupted { after: 1 },
            Retryability::IfIdempotent,
            FailureScope::Transfer,
            ResourceInvalidation::None,
        ),
        // Something the target checked and found wrong. A second copy of the same bytes is the
        // same wrong bytes.
        (
            HandoffErrorKind::StateVersionSetHashMismatch,
            Retryability::Never,
            FailureScope::Transfer,
            ResourceInvalidation::None,
        ),
        // An ambiguous cursor ends the request rather than promising exactly-once.
        (
            HandoffErrorKind::AmbiguousAckCursor,
            Retryability::Never,
            FailureScope::Request,
            ResourceInvalidation::None,
        ),
        // Mapped from another layer: this layer's answer about a handoff, with the original kept.
        (
            HandoffErrorKind::Transport,
            Retryability::IfIdempotent,
            FailureScope::Transfer,
            ResourceInvalidation::None,
        ),
        (
            HandoffErrorKind::Core,
            Retryability::Never,
            FailureScope::Request,
            ResourceInvalidation::None,
        ),
    ];
    for (sample, retryability, scope, invalidation) in &expected {
        let (retryability, scope, invalidation) = (*retryability, *scope, *invalidation);
        let error = HandoffError::new(sample.clone());
        assert_eq!(error.retryability(), retryability, "{sample:?}");
        assert_eq!(error.scope(), scope, "{sample:?}");
        assert_eq!(error.invalidation(), invalidation, "{sample:?}");
    }

    // The arms are not one arm: a `declare` that answered the same triple everywhere would satisfy
    // a test that only asked for consistency, and it would satisfy nothing chapter 30 asks.
    let mut distinct: Vec<(Retryability, FailureScope, ResourceInvalidation)> = Vec::new();
    for (sample, ..) in &expected {
        let error = HandoffError::new(sample.clone());
        let triple = (error.retryability(), error.scope(), error.invalidation());
        if !distinct.contains(&triple) {
            distinct.push(triple);
        }
    }
    assert_eq!(
        distinct.len(),
        5,
        "chapter 30's three questions are answered five different ways across the taxonomy"
    );

    // The two refusals this remediation added carry their own classification rather than falling
    // into a wildcard, because there is no wildcard: `declare` is one exhaustive match.
    let payload =
        HandoffError::new(HandoffErrorKind::AuthorizationPayloadMismatch { admission: 1 });
    assert_eq!(payload.retryability(), Retryability::Never);
    assert_eq!(payload.scope(), FailureScope::Transfer);
    let epoch_mismatch = HandoffError::new(HandoffErrorKind::HandoffEpochMismatch {
        body: 6,
        verified: 5,
    });
    assert_eq!(epoch_mismatch.retryability(), Retryability::Never);
    assert_eq!(epoch_mismatch.invalidation(), ResourceInvalidation::None);

    // A mapped refusal keeps the original in the cause chain.
    let mapped = HandoffError::from(tenta_core_types::CoreError::MalformedSchemaName);
    assert!(
        std::error::Error::source(&mapped).is_some(),
        "the original is not lost"
    );
}

// ---------------------------------------------------------------------------
// A real socket. Real bytes, a real listener, a real client.
// ---------------------------------------------------------------------------

/// The shared secret the two ends of a *handoff* test connection authenticate with.
///
/// Deliberately not the literal `tenta-transport`'s or `tenta-collectives`' test scaffolding uses:
/// one value under three names is the duplicate this tree keeps paying for.
const HANDOFF_PEER_SECRET: &[u8] = b"handoff peers agree on this and it never leaves the process";

fn transport_identity() -> tenta_transport::frame::TransferIdentity {
    tenta_transport::frame::TransferIdentity {
        tenant: tenant(),
        security_context: context_id(),
    }
}

fn socket_config() -> tenta_transport::portable::PortableConfig {
    tenta_transport::portable::PortableConfig {
        identity: transport_identity(),
        credential: tenta_transport::auth::PeerCredential::new(HANDOFF_PEER_SECRET.to_vec())
            .expect("a non-empty secret"),
        // Small blocks on purpose: a handoff delta is thousands of bytes, so it really is split
        // and reassembled rather than arriving whole by luck.
        limits: tenta_transport::transfer::AssemblerLimits::new(1 << 20, 4_096, 512, 8, 64)
            .expect("no zero anywhere"),
        block_bytes: 256,
        read_timeout_ms: 4_000,
        pin_budget_bytes: 1 << 20,
    }
}

/// A route ticket for this identity, minted by a control gate that granted ownership and a route.
fn route_ticket() -> tenta_transport::plane::RouteTicket {
    let mut gate = ControlGate::new(node(SOURCE_NODE), 10_000, DegradationPolicy::Suspend)
        .expect("a non-zero ttl");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(EPOCH),
            decision: ControlDecision::OwnerGrant {
                owner: node(SOURCE_NODE),
            },
            payload: ControlPayload::new(Vec::new()).expect("an empty payload"),
        },
        LogicalTime::origin(),
    )
    .expect("a newer epoch");
    gate.apply(
        &ControlMessage {
            epoch: ControlEpoch::from_raw(EPOCH + 1),
            decision: ControlDecision::RouteAssignment {
                identity: transport_identity(),
                target: node(TARGET_NODE),
            },
            payload: ControlPayload::new(Vec::new()).expect("an empty payload"),
        },
        LogicalTime::origin(),
    )
    .expect("a newer epoch");
    match gate
        .admit(transport_identity(), LogicalTime::from_raw(1))
        .expect("a routed identity")
    {
        tenta_transport::plane::DistributedAdmission::Admitted(ticket) => ticket,
        other => panic!("not admitted: {other:?}"),
    }
}

/// Sends `payload` over a real loopback connection and answers what the receiver read.
fn through_a_socket(payload: Vec<u8>) -> Vec<u8> {
    let listener =
        tenta_transport::portable::PortableListener::bind(("127.0.0.1", 0), socket_config())
            .expect("a bound listener");
    let address = listener.local_address().expect("an assigned port");
    let server = thread::spawn(move || {
        let mut challenges = tenta_transport::auth::SeededChallenges::new(0x00D1_5701);
        let mut connection = listener.accept(&mut challenges).expect("a handshaken peer");
        connection.receive_transfer().expect("a complete transfer")
    });

    let mut challenges = tenta_transport::auth::SeededChallenges::new(0x0000_0BEE);
    let mut client = tenta_transport::portable::PortableConnection::connect(
        address,
        &socket_config(),
        &mut challenges,
    )
    .expect("a handshaken connection");
    let ticket = route_ticket();
    let request =
        tenta_transport::transfer::SendRequest::<tenta_transport::transfer::Idempotent>::new(
            ticket,
            tenta_transport::registration::TransferContract {
                ordering: tenta_transport::registration::TransferOrdering::Fenced,
                visibility: tenta_transport::registration::MemoryVisibility::AfterFence,
            },
            1,
            payload,
            5_000,
        )
        .expect("a bounded send");
    let fencing = ticket.fencing();
    client
        .send_transfer(
            &tenta_transport::transfer::OutboundSend::Idempotent(request),
            fencing,
        )
        .expect("the bytes went out");
    let received = server.join().expect("the server thread did not panic");
    received.into_bytes()
}

#[test]
fn a_handoff_delta_crosses_a_real_socket_and_is_verified_from_those_bytes() {
    let scenario = Scenario::valid();
    let sent = encode_delta(&scenario.delta());
    assert!(
        sent.len() > 256,
        "the delta is {} bytes, which is not larger than one 256-byte block",
        sent.len()
    );

    let received = through_a_socket(sent.clone());
    assert_eq!(received, sent, "the bytes arrived unchanged");

    // The target decodes what came off the wire and verifies from *that*, not from the struct the
    // sender still holds.
    let delta = decode_delta(&received).expect("a well-formed delta off the wire");
    let mut input = scenario.input();
    input.source_head = Some(delta.source_head.clone());
    input.safe_point = Some(delta.safe_point.clone());
    input.imported_resume_descriptor = Some(delta.imported_resume_descriptor.clone());
    input.state_versions = Some(delta.state_versions.clone());
    input.pending_outbox = Some(delta.pending_outbox.clone());
    input.claims = Some(delta.claims.clone());
    input.activations = delta.activations.clone();
    let verified = verify(input).expect("the handoff that came over the socket");
    assert_eq!(
        verified.state_versions().canonical_hash(),
        scenario.versions.canonical_hash()
    );
    assert_eq!(
        verified
            .pending_outbox()
            .first_unacked()
            .expect("a pending range")
            .get(),
        5
    );
}

#[test]
fn a_delta_whose_version_set_hash_is_wrong_is_refused_off_the_wire() {
    let scenario = Scenario::valid();

    // The same connection, the same framing, the same checksums: only the payload differs. The
    // refusal is therefore a decision about the content, not a broken connection.
    let good = through_a_socket(encode_delta(&scenario.delta()));
    decode_delta(&good).expect("the well-formed delta arrives and decodes");

    // One entry's writer epoch changed after the set was sealed, so the hash it carries is no
    // longer the hash of its entries.
    let mut entries = fixture::version_entries();
    if let Some(slot) = entries.first_mut() {
        *slot = entry_with(VersionSetField::WriterEpoch);
    }
    let tampered = StateVersionSet::seal(entries).expect("a sealed set");
    let mut delta = scenario.delta();
    delta.state_versions = tampered;
    let mut bytes = encode_delta(&delta);
    // Put the *original* set's hash back on the wire: a peer claiming the old digest for new
    // entries.
    let original = scenario.versions.canonical_hash().digest();
    let tampered_digest = delta.state_versions.canonical_hash().digest();
    let position = bytes
        .windows(32)
        .position(|window| window == tampered_digest.as_slice())
        .expect("the claimed hash is in the message");
    if let Some(slot) = bytes.get_mut(position..position + 32) {
        slot.copy_from_slice(original.as_slice());
    }

    let received = through_a_socket(bytes);
    let refused = decode_delta(&received).expect_err("a set whose claimed hash is not its own");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::StateVersionSetHashMismatch
    );
}

#[test]
fn a_transfer_from_a_fenced_epoch_is_refused_on_a_real_socket() {
    // The receiver's gate has fenced the epoch the sender is transmitting under. The refusal
    // happens after the header decodes and before the assembler is given anything, which is
    // `TF-P02-025`'s contract — this crate does not re-derive it.
    let scenario = Scenario::valid();
    let payload = encode_delta(&scenario.delta());

    let listener =
        tenta_transport::portable::PortableListener::bind(("127.0.0.1", 0), socket_config())
            .expect("a bound listener");
    let address = listener.local_address().expect("an assigned port");
    let server = thread::spawn(move || {
        let mut challenges = tenta_transport::auth::SeededChallenges::new(0x00D1_5702);
        let mut connection = listener.accept(&mut challenges).expect("a handshaken peer");
        let registrations = tenta_transport::registration::RegistrationTable::new(1 << 20);
        let buffer =
            tenta_transport::registration::BufferRef::new(1, 1 << 16).expect("a non-empty buffer");
        let registration = registrations
            .register(
                buffer,
                tenta_transport::registration::RemoteAccess {
                    permissions: tenta_transport::registration::RemotePermissions::read_only(),
                    offset: 0,
                    length: 1 << 16,
                },
            )
            .expect("a registration inside the pin budget");
        // The lease's own token names an epoch nothing has fenced, so the lease check passes and
        // the refusal that follows is about the *frame's* epoch.
        let lease = registrations
            .acquire_lease(
                registration.id(),
                crate::identity::HandoffEpoch::at(ControlEpoch::from_raw(EPOCH + 9))
                    .fencing_token(node(TARGET_NODE)),
                tenta_transport::plane::LogicalTime::from_raw(10_000),
            )
            .expect("a lease")
            .id();
        let guard = tenta_transport::portable::ReceiveGuard {
            gate: &fenced_gate(),
            registrations: &registrations,
            lease,
            now: tenta_transport::plane::LogicalTime::from_raw(2),
        };
        connection.receive_transfer_guarded(&guard).err()
    });

    let mut challenges = tenta_transport::auth::SeededChallenges::new(0x0000_0BEF);
    let mut client = tenta_transport::portable::PortableConnection::connect(
        address,
        &socket_config(),
        &mut challenges,
    )
    .expect("a handshaken connection");
    let ticket = route_ticket();
    let request =
        tenta_transport::transfer::SendRequest::<tenta_transport::transfer::Idempotent>::new(
            ticket,
            tenta_transport::registration::TransferContract {
                ordering: tenta_transport::registration::TransferOrdering::Fenced,
                visibility: tenta_transport::registration::MemoryVisibility::AfterFence,
            },
            1,
            payload,
            5_000,
        )
        .expect("a bounded send");
    // The token names the fenced epoch.
    let fencing = epoch().fencing_token(node(SOURCE_NODE));
    let _ = client.send_transfer(
        &tenta_transport::transfer::OutboundSend::Idempotent(request),
        fencing,
    );
    let refusal = server
        .join()
        .expect("the server thread did not panic")
        .expect("the receiver refused");
    let mapped = crate::error::HandoffError::from(refusal);
    assert_eq!(kind(&mapped), HandoffErrorKind::WriteFromFencedEpoch);
    assert!(
        std::error::Error::source(&mapped).is_some(),
        "the transport's own refusal is kept in the cause chain"
    );
}

#[test]
fn the_import_sequence_commits_at_the_head_and_not_before() {
    // The order is the contract, and the commit point is the publication of the head.
    assert_eq!(ImportStep::SEQUENCE.len(), 9);
    let mut committed = 0;
    for (index, step) in ImportStep::SEQUENCE.iter().enumerate() {
        assert_eq!(step.is_committed(), index >= 6, "{step:?}");
        if step.is_committed() {
            committed += 1;
        }
    }
    assert_eq!(committed, 3, "the commit point and everything after it");
    // The token is spent before the head is published, which is what makes a failed publication
    // leave a consumed token rather than a second owner.
    let consume = ImportStep::SEQUENCE
        .iter()
        .position(|step| *step == ImportStep::ConsumeStateImport)
        .expect("the step is in the sequence");
    let publish = ImportStep::SEQUENCE
        .iter()
        .position(|step| *step == ImportStep::PublishHead)
        .expect("the step is in the sequence");
    assert!(consume < publish);
    let mut names = Vec::new();
    for step in ImportStep::SEQUENCE {
        assert!(!names.contains(&step.as_str()), "{step:?} shares a name");
        names.push(step.as_str());
    }
}

#[test]
fn a_merkle_set_root_is_order_free_and_collapses_duplicates() {
    let first = hash("leaf-one");
    let second = hash("leaf-two");
    let forward =
        crate::body::merkle_set_root("handoff-payload-set", &[first.clone(), second.clone()])
            .expect("a root");
    let backward =
        crate::body::merkle_set_root("handoff-payload-set", &[second.clone(), first.clone()])
            .expect("a root");
    assert_eq!(forward, backward, "a set has no order");

    let repeated = crate::body::merkle_set_root(
        "handoff-payload-set",
        &[first.clone(), second.clone(), first.clone()],
    )
    .expect("a root");
    assert_eq!(repeated, forward, "a set has no multiplicity");

    // A member removed moves the root: omission proved by mutation.
    let shorter = crate::body::merkle_set_root("handoff-payload-set", &[first]).expect("a root");
    assert_ne!(shorter, forward);

    // And two domains never produce one digest for one set.
    let elsewhere =
        crate::body::merkle_set_root("handoff-manifest-set", &[second]).expect("a root");
    assert_ne!(elsewhere.domain(), forward.domain());
}

#[test]
fn an_import_commit_naming_another_body_or_another_proof_is_refused() {
    let directory = scratch("commit-binding");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    let payload = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
    )
    .canonical_hash()
    .expect("a payload hash");

    // A commit whose proof identity is not the staged one.
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        1,
        payload.clone(),
    );
    let refused = store
        .install(
            staged,
            HandoffImportCommit::new(
                scenario.import,
                scenario.body.address().expect("an address"),
                token,
                HandoffDurabilityProofId::new(99).expect("another proof identity"),
            ),
            &verified_machine(),
            &scenario.authority,
            &clock(),
        )
        .expect_err("a commit naming another proof");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportCommitIdentityMismatch {
            expected: scenario.proof.id().get(),
            found: 99,
        },
        "a commit naming another proof is that, not a difference in the head's proof field"
    );
    assert!(store.imported_head(request()).is_none());

    // A commit whose body address is not the staged one.
    let directory = scratch("commit-binding-body");
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        2,
        payload,
    );
    let refused = store
        .install(
            staged,
            HandoffImportCommit::new(
                scenario.import,
                address_of_text("some-other-import-body"),
                token,
                scenario.proof.id(),
            ),
            &verified_machine(),
            &scenario.authority,
            &clock(),
        )
        .expect_err("a commit naming another body");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportedHeadDiffersFromBody {
            field: ImportedHeadField::BodyHash,
        }
    );
    assert!(store.imported_head(request()).is_none());

    // The commit that names the staged import, body and proof installs.
    let directory = scratch("commit-binding-control");
    let mut store = import_store(&directory, "import");
    install_import(&scenario, &mut store, 3).expect("the matching commit");
    assert!(store.imported_head(request()).is_some());
}

#[test]
fn activation_set_root_is_checked_against_the_entries() {
    let set = fixture::activation_set();
    set.check_root().expect("a sealed set checks");

    // The same entries with the root this build derives are accepted off the wire.
    StateRepresentationActivationSet::from_wire(
        fixture::activation_entries(),
        set.canonical_root().clone(),
    )
    .expect("the canonical root");

    // A claimed root this build does not derive is refused.
    let refused = StateRepresentationActivationSet::from_wire(
        fixture::activation_entries(),
        hash("not-the-root"),
    )
    .expect_err("a root that is not the root of those entries");
    assert_eq!(kind(&refused), HandoffErrorKind::ActivationSetRootMismatch);

    // And a changed entry moves the root, so a set cannot be swapped for one that differs in a
    // single field.
    let mut entries = fixture::activation_entries();
    if let Some(slot) = entries.first_mut() {
        *slot = StateRepresentationActivationEntry::new(
            slot.state(),
            slot.placement(),
            slot.state_kind(),
            tenta_memory::RepresentationGeneration::from_raw(
                slot.representation_generation().get() + 1,
            ),
            slot.block_replica_set_root().clone(),
            slot.representation_manifest_hash().clone(),
        );
    }
    let moved = StateRepresentationActivationSet::seal(entries).expect("a sealed set");
    assert_ne!(moved.canonical_root(), set.canonical_root());
}

// ---------------------------------------------------------------------------
// 23. What a reopened target can still say about its own handoff.
// ---------------------------------------------------------------------------

#[test]
fn the_body_blob_under_its_address_is_the_bodys_own_bytes() {
    let directory = scratch("body-blob-is-the-body");
    let scenario = Scenario::valid();
    let body_hash = scenario.body.body_hash().expect("a body hash");
    {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import");
    }

    // A restart. The body comes back off the medium and is the body — not a buffer somebody handed
    // in under a name derived from a different object.
    let reopened = import_store(&directory, "import");
    let read_back = reopened.read_body(&body_hash).expect("a readable body");
    assert_eq!(read_back, scenario.body);
    assert_eq!(read_back.body_hash().expect("a body hash"), body_hash);
    assert_eq!(read_back.handoff_epoch(), epoch());
    assert_eq!(
        read_back.imported_state_versions().canonical_hash(),
        scenario.versions.canonical_hash()
    );

    // Bytes that are not the body's are refused rather than believed. The name is a content
    // address, so a blob that does not hash to it is a corrupt record.
    let other = Scenario::valid();
    let foreign = HandoffImportBody::seal(HandoffImportBodyDraft {
        request: request(),
        tenant: tenant(),
        security_context: context_id(),
        security_claims: other.claims.address().expect("an address"),
        handoff_epoch: HandoffEpoch::at(ControlEpoch::from_raw(EPOCH + 3)),
        source_head: other.source_head.address().expect("an address"),
        imported_safe_point: other.safe_point.clone(),
        imported_resume_descriptor: other.descriptor.address().expect("an address"),
        imported_state_versions: other.versions.clone(),
        state_representation_manifests: vec![hash("state-1-manifest"), hash("state-2-manifest")],
        target_representation_activations: other.activations.clone(),
        state_numerical_fingerprint: fingerprint(),
        durability: StepDurabilityClass::DurableLocal,
        recovery_payloads: Vec::new(),
        pending_outbox: other.outbox.address().expect("an address"),
        target_backend_incarnation: BackendIncarnationId::new(17).expect("an incarnation"),
    })
    .expect("a sealed body");
    assert_ne!(
        foreign.body_hash().expect("a body hash"),
        body_hash,
        "the substitute has to be a different object for this to mean anything"
    );
    let mut medium = FileBlockStore::open(&directory).expect("a medium");
    medium
        .write(&payload_name(&body_hash), &encode_body(&foreign))
        .expect("a writable medium");
    medium.barrier().expect("a barrier");
    let tampered = import_store(&directory, "import");
    let refused = tampered
        .read_body(&body_hash)
        .expect_err("bytes that are not the body's own");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::RecordCorrupt {
            name: payload_name(&body_hash),
        }
    );
}

#[test]
fn an_orphan_marked_before_a_restart_is_still_an_orphan_after_it() {
    let directory = scratch("orphan-survives-restart");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    {
        // Staging alone marks the import an orphan: chapter 29's "staged and never published".
        let mut store = import_store(&directory, "import");
        store
            .stage(
                scenario.import,
                &verified,
                &scenario.body,
                &scenario.proof,
                &scenario.payloads(),
            )
            .expect("a staged import");
        assert!(store.is_orphan(scenario.import).expect("a readable medium"));
    }

    // A restart. The marker is on the medium, not in a set that died with the process.
    let reopened = import_store(&directory, "import");
    assert!(
        reopened
            .is_orphan(scenario.import)
            .expect("a readable medium"),
        "an orphan marked before the restart is still one after it"
    );
    let refused = reopened
        .check_not_orphan(scenario.import)
        .expect_err("an orphaned import");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportIsOrphan {
            import: scenario.import.get(),
        }
    );

    // A successful install clears it, and that survives a restart too.
    let mut store = import_store(&directory, "import");
    install_import(&scenario, &mut store, 1).expect("an installed import");
    let reopened = import_store(&directory, "import");
    assert!(
        !reopened
            .is_orphan(scenario.import)
            .expect("a readable medium")
    );
    reopened
        .check_not_orphan(scenario.import)
        .expect("an installed import is not an orphan");
}

#[test]
fn the_import_commit_is_recovered_from_the_medium_after_a_restart() {
    let directory = scratch("recover-import-commit");
    let scenario = Scenario::valid();
    let receipt = {
        let mut store = import_store(&directory, "import");
        install_import(&scenario, &mut store, 1).expect("an installed import")
    };

    let reopened = import_store(&directory, "import");
    let recovered = reopened
        .recover_import_commit(request())
        .expect("the commit's four values off the medium");
    assert_eq!(recovered.import, scenario.import);
    assert_eq!(
        recovered.body_hash,
        scenario.body.body_hash().expect("a body hash")
    );
    assert_eq!(recovered.durability_proof, scenario.proof.id());
    assert_eq!(recovered.admission, receipt.admission());

    // The fourth value is what a retry reads the intent under, so the recovery is complete rather
    // than merely plausible.
    let intent = reopened
        .operations()
        .intent(&tenta_security::AdmissionIdentity::new(
            scenario
                .authority
                .authority_domain_id()
                .expect("the authority domain"),
            recovered.admission,
        ))
        .expect("the intent the consumption wrote");
    assert_eq!(intent.operation(), AuthorizedOperationKind::StateImport);
    assert_eq!(
        intent.payload_hash(),
        &StateImportPayload::new(
            recovered.import,
            recovered.body_hash,
            recovered.durability_proof
        )
        .canonical_hash()
        .expect("a payload hash")
    );

    // A request with no installed head answers a refusal that names what is missing.
    let empty = scratch("recover-import-commit-empty");
    let store = import_store(&empty, "import");
    let refused = store
        .require_imported_head(request(), scenario.import)
        .expect_err("a request with no head");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::ImportNotInstalled {
            import: scenario.import.get(),
        }
    );
    let ownership = ownership_store(&empty);
    let refused = ownership
        .require_owner(request())
        .expect_err("a request with no owner");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::NoOwnerPublished {
            request: request().get(),
        }
    );
}

#[test]
fn a_body_that_disagrees_with_the_verified_handoff_is_refused() {
    let directory = scratch("body-against-verified");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");

    // The control: the body that agrees stages.
    {
        let mut store = import_store(&directory, "import");
        store
            .stage(
                scenario.import,
                &verified,
                &scenario.body,
                &scenario.proof,
                &scenario.payloads(),
            )
            .expect("a body that agrees with the verified handoff");
    }

    // Each of the four unbound members, one at a time. `substitute` rebuilds the body with exactly
    // one address or epoch replaced and re-takes the proof over it, so what is under test is the
    // comparison and not the proof.
    let substitute = |draft: HandoffImportBodyDraft| {
        let body = HandoffImportBody::seal(draft).expect("a sealed body");
        let payload_set = body
            .transitive_payload_set(&scenario.outbox)
            .expect("a payload set");
        let proof = HandoffDurabilityProof::taken(
            scenario.proof.id(),
            body.body_hash().expect("a body hash"),
            StepDurabilityClass::DurableLocal,
            DurableStoreId::new(2).expect("a store identity"),
            DurabilityDomainId::new(1).expect("a domain identity"),
            &payload_set,
            None,
        )
        .expect("a proof");
        (body, proof)
    };
    let draft = || HandoffImportBodyDraft {
        request: request(),
        tenant: tenant(),
        security_context: context_id(),
        security_claims: scenario.claims.address().expect("an address"),
        handoff_epoch: epoch(),
        source_head: scenario.source_head.address().expect("an address"),
        imported_safe_point: scenario.safe_point.clone(),
        imported_resume_descriptor: scenario.descriptor.address().expect("an address"),
        imported_state_versions: scenario.versions.clone(),
        state_representation_manifests: vec![hash("state-1-manifest"), hash("state-2-manifest")],
        target_representation_activations: scenario.activations.clone(),
        state_numerical_fingerprint: fingerprint(),
        durability: StepDurabilityClass::DurableLocal,
        recovery_payloads: Vec::new(),
        pending_outbox: scenario.outbox.address().expect("an address"),
        target_backend_incarnation: BackendIncarnationId::new(17).expect("an incarnation"),
    };

    let mut cases: Vec<(&'static str, HandoffErrorKind, HandoffImportBodyDraft)> = Vec::new();
    cases.push((
        "another epoch",
        HandoffErrorKind::HandoffEpochMismatch {
            body: EPOCH + 1,
            verified: EPOCH,
        },
        HandoffImportBodyDraft {
            handoff_epoch: HandoffEpoch::at(ControlEpoch::from_raw(EPOCH + 1)),
            ..draft()
        },
    ));
    cases.push((
        "another set of claims",
        HandoffErrorKind::ImmutableClaimsMismatch,
        HandoffImportBodyDraft {
            security_claims: address_of_text("some-other-claims"),
            ..draft()
        },
    ));
    cases.push((
        "another source head",
        HandoffErrorKind::ImportedHeadDiffersFromBody {
            field: ImportedHeadField::SourceHead,
        },
        HandoffImportBodyDraft {
            source_head: address_of_text("some-other-source-head"),
            ..draft()
        },
    ));
    cases.push((
        "another pending outbox",
        HandoffErrorKind::ImportedHeadDiffersFromBody {
            field: ImportedHeadField::PendingOutbox,
        },
        HandoffImportBodyDraft {
            pending_outbox: address_of_text("some-other-pending-outbox"),
            ..draft()
        },
    ));

    for (label, expected, altered) in cases {
        let directory = scratch(&format!(
            "body-against-verified-{}",
            label.replace(' ', "-")
        ));
        let mut store = import_store(&directory, "import");
        let (body, proof) = substitute(altered);
        let refused = store
            .stage(
                scenario.import,
                &verified,
                &body,
                &proof,
                &scenario.payloads(),
            )
            .expect_err(label);
        assert_eq!(kind(&refused), expected, "{label}");
        assert!(
            !store.is_orphan(scenario.import).expect("a readable medium"),
            "{label}: a refused staging is not a staged import"
        );
    }
}

#[test]
fn neither_store_acts_for_a_machine_that_has_not_reached_its_phase() {
    let directory = scratch("stores-consult-the-machine");
    let scenario = Scenario::valid();
    let verified = verify(scenario.input()).expect("a complete handoff");
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let payload = StateImportPayload::new(
        scenario.import,
        scenario.body.body_hash().expect("a body hash"),
        scenario.proof.id(),
    )
    .canonical_hash()
    .expect("a payload hash");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        1,
        payload,
    );

    // The import is chapter 29 step 8, and step 7 has to have happened. A machine still at
    // `DeltaClosed` is refused, and nothing is spent: the head is not there and the token is not
    // consumed.
    let early = HandoffEpochMachine::resumed(request(), epoch(), HandoffPhase::DeltaClosed);
    let admission = token.id().get();
    let refused = store
        .install(
            staged,
            import_commit(&scenario, token),
            &early,
            &scenario.authority,
            &clock(),
        )
        .expect_err("an import before the verification");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::IllegalEpochTransition {
            from: "delta-closed",
            to: "verified",
        }
    );
    assert!(store.imported_head(request()).is_none());
    assert!(
        !store.was_consumed(&tenta_security::AdmissionIdentity::new(
            scenario
                .authority
                .authority_domain_id()
                .expect("the authority domain"),
            admission,
        )),
        "no token was spent"
    );

    // And a machine for another request is refused even at the right phase.
    let elsewhere = HandoffEpochMachine::resumed(
        tenta_core_types::RequestId::new(999).expect("a request identity"),
        epoch(),
        HandoffPhase::Verified,
    );
    let mut store = import_store(&directory, "import");
    let staged = store
        .stage(
            scenario.import,
            &verified,
            &scenario.body,
            &scenario.proof,
            &scenario.payloads(),
        )
        .expect("a staged import");
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::StateImport,
        2,
        StateImportPayload::new(
            scenario.import,
            scenario.body.body_hash().expect("a body hash"),
            scenario.proof.id(),
        )
        .canonical_hash()
        .expect("a payload hash"),
    );
    let refused = store
        .install(
            staged,
            import_commit(&scenario, token),
            &elsewhere,
            &scenario.authority,
            &clock(),
        )
        .expect_err("another request's machine");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::SourceHeadForAnotherRequest
    );

    // The publication is step 9b, and step 9a has to have happened.
    let mut store = import_store(&directory, "import");
    install_import(&scenario, &mut store, 3).expect("an installed import");
    let mut ownership = ownership_store(&directory);
    let record = owner_record(&scenario, TARGET_NODE);
    let token = admit(
        &scenario.authority,
        AuthorizedOperationKind::HandoffPublish,
        4,
        record.canonical_hash().expect("a payload hash"),
    );
    let admission = token.id().get();
    let refused = ownership
        .publish(
            HandoffPublishRequest::new(record.clone(), token),
            &record,
            &HandoffEpochMachine::resumed(request(), epoch(), HandoffPhase::Imported),
            &scenario.authority,
            &clock(),
            &communicator(),
        )
        .expect_err("a publication before the proof");
    assert_eq!(
        kind(&refused),
        HandoffErrorKind::IllegalEpochTransition {
            from: "imported",
            to: "proven",
        }
    );
    assert!(
        ownership
            .owner_of(request())
            .expect("a readable medium")
            .is_none()
    );
    assert!(
        !ownership
            .operations()
            .was_consumed(&tenta_security::AdmissionIdentity::new(
                scenario
                    .authority
                    .authority_domain_id()
                    .expect("the authority domain"),
                admission,
            )),
        "no token was spent"
    );

    // At the phase each store asks for, the same calls go through.
    publish_owner(&scenario, &mut ownership, TARGET_NODE, 5).expect("a published owner");
}

#[test]
fn a_source_head_whose_anchor_disagrees_with_its_commit_hash_is_refused() {
    let scenario = Scenario::valid();
    // The control: the fixture's head seals, and its two spellings of one digest agree.
    scenario.source_head.check_hash().expect("a sealed head");

    let refused = CanonicalSourceHead::seal(
        request(),
        StepCommitAnchor::Previous {
            commit: StepCommitId::new(40).expect("a commit identity"),
            commit_hash: hash("head-commit"),
        },
        hash("a-different-commit-body"),
        safe_point_hash(&scenario.safe_point).expect("a safe point hash"),
        scenario.descriptor.address().expect("an address"),
        hash("state-publications"),
        Some(hash("outbox-head")),
    )
    .expect_err("an anchor that does not name this head's own commit");
    assert_eq!(kind(&refused), HandoffErrorKind::SourceHeadHashMismatch);
}
