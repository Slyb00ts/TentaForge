// =============================================================================
// File: tests.rs
// Description: The card's acceptance criteria as tests, including the fault-injection harness.
// Example: cargo test -p tenta-request-runtime
// =============================================================================

use crate::address::address_of;
use crate::commit::{CommittedSafePoint, StepCommit, StepCommitDraft};
use crate::consumption::{AdmissionConsumption, ConsumedAdmission, ProcessLocalConsumptionJournal};
use crate::coordinator::StepCommitCoordinator;
use crate::durability::{
    DurabilityDowngradeConsent, DurabilityTransitionCommit, DurabilityTransitionDirection,
    FullRequestCheckpoint,
};
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{
    AdmissionBinding, DurabilitySlaVersion, OutputSequence, StatefulWorkloadKind, StepCommitAnchor,
    StepCommitId, TokenId,
};
use crate::intake::PromptWindowPolicy;
use crate::outbox::{OutputAckCursor, OutputFragment, StepOutboxRecord, StepOutputFragment};
use crate::payload::{
    DecodeStepPayload, ListRule, ListSubject, OutputRule, PayloadVariant, PrefillChunkPayload,
    SolverStepPayload, StateMaintenancePayload, StepCommitPayload, StepPositionAdvance,
};
use crate::publication::{
    CommittedStatePublication, RecoveryRecordKind, ReplayDescriptor, StatePublicationContract,
    StateRecoveryRecord,
};
use crate::reservation::ReservationKind;
use crate::resume::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload,
};
use crate::store::{CommitStep, InMemoryStepCommitStore, StepCommitStore, WalStepCommitStore};
use crate::verify::{SubmissionIntent, expected_fingerprint};
use std::collections::BTreeSet;
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, SchemaId, SecurityContextId, StateVersion,
    StepDurabilityClass, StepId, WriterEpoch,
};
use tenta_memory::RepresentationGeneration;
use tenta_state::encoding::{NumericalLineage, NumericalLineageRoot, StateErrorContractId};
use tenta_state::identity::{StateId, StateRange};
use tenta_state::tiering::persistent::RecordingStore;

// ---- helpers ------------------------------------------------------------------------------------

fn hash(label: &str) -> ContentHash {
    let domain = SchemaId::new("step-commit-test", 1).expect("a schema");
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    ContentHash::new(domain, digest)
}

/// A live token for one operation.
///
/// It goes through the authorization machine like any other: `TF-P02-018` made
/// `AdmissionBinding` constructible only there, so a test cannot assemble one either — which is
/// the point of the type being linear and privately built.
fn admission(token: u64) -> AdmissionBinding {
    admission_from(&machine(), token)
}

/// One authorization machine with this file's context open in it.
///
/// A token can only be spent in a consumption built over the machine that minted it — chapter 33's
/// live check includes *"that this machine issued this identity"* — so a test that consumes
/// anything holds the machine rather than minting from an anonymous one.
fn machine() -> std::sync::Arc<tenta_security::AuthorizationStateMachine> {
    use tenta_security::{
        AuthorizationStateMachine, PolicyVersion, RevocationEpoch, ScopeSet, SecureTimestamp,
        SecurityContext, SubjectId,
    };
    let authority = AuthorizationStateMachine::new().expect("secure installation entropy");
    authority
        .open(SecurityContext::issued(
            context(),
            TenantId::new(7).expect("a tenant"),
            SubjectId::new("test").expect("a subject"),
            ScopeSet::all(),
            PolicyVersion::new(1),
            RevocationEpoch::new(1),
            SecureTimestamp::from_seconds(u64::MAX),
        ))
        .expect("a context");
    std::sync::Arc::new(authority)
}

/// The clock every token in this file is minted and spent under.
fn test_clock() -> tenta_security::ProvisionedClock {
    tenta_security::ProvisionedClock::at(tenta_security::SecureTimestamp::from_seconds(1))
}

/// Where a journal test spends its tokens.
///
/// A process-local journal, because the store these tests stand in for is the `Ephemeral` one:
/// `InMemoryStepCommitStore::ephemeral` installs exactly this.
fn consumption(
    authority: &std::sync::Arc<tenta_security::AuthorizationStateMachine>,
) -> AdmissionConsumption {
    AdmissionConsumption::over(
        std::sync::Arc::clone(authority),
        ProcessLocalConsumptionJournal::boxed(),
    )
    .expect("a consumption over a fresh journal")
}

fn admission_from(
    authority: &tenta_security::AuthorizationStateMachine,
    token: u64,
) -> AdmissionBinding {
    use tenta_security::{
        AdmissionRequest, AdmissionSubject, AuthorizedOperationKind, SecureTimestamp,
    };
    let forever = SecureTimestamp::from_seconds(u64::MAX);
    authority
        .admit(
            &test_clock(),
            AdmissionRequest {
                context: context(),
                operation: AuthorizedOperationKind::StepCommit,
                subject: AdmissionSubject::Request {
                    request: request(),
                    tenant: TenantId::new(7).expect("a tenant"),
                    security_context: context(),
                },
                attempt: tenta_executor::identity::OperationAttemptId::new(token)
                    .expect("an attempt"),
                idempotency_key: tenta_executor::recovery::OperationIdempotencyKey::new(hash(
                    &format!("attempt-{token}"),
                )),
                payload_hash: hash(&format!("payload-{token}")),
                expires_at: forever,
            },
        )
        .expect("an admission")
}

/// The identity of a token that was spent, for the records that hold one.
///
/// A commit and a durability transition record *which* authorisation they were made under, not the
/// token: the token is consumed in `tenta_security::OperationStore` and does not survive the
/// transaction that spends it. These tests are about the canonical encoding of that record, so they
/// mint a real token and read its identity — there is still no way to invent one.
fn spent(token: u64) -> ConsumedAdmission {
    ConsumedAdmission::of(&admission(token))
}

fn request() -> RequestId {
    RequestId::new(7).expect("a request")
}

fn context() -> SecurityContextId {
    SecurityContextId::new(3).expect("a context")
}

fn state() -> StateId {
    StateId::new(11).expect("a state")
}

fn lineage() -> NumericalLineageRoot {
    NumericalLineage::exact().root().expect("a root")
}

fn contract_id() -> StateErrorContractId {
    StateErrorContractId::new(1).expect("a contract")
}

fn checkpoint(kind: CheckpointKind, label: &str) -> Checkpoint {
    Checkpoint::new(kind, hash(label))
}

fn decode_payload() -> (StepCommitPayload, ResumeCheckpointPayload) {
    let rng = checkpoint(CheckpointKind::Rng, "rng");
    let sampler = checkpoint(CheckpointKind::Sampler, "sampler");
    let constraints = checkpoint(CheckpointKind::Constraint, "constraints");
    let speculation = checkpoint(CheckpointKind::Speculation, "speculation");
    let detokenizer = checkpoint(CheckpointKind::Detokenizer, "detokenizer");
    (
        StepCommitPayload::Decode(
            DecodeStepPayload::new(
                vec![TokenId::new(283)],
                rng.clone(),
                sampler.clone(),
                constraints.clone(),
                speculation.clone(),
                detokenizer.clone(),
            )
            .expect("a decode payload"),
        ),
        ResumeCheckpointPayload::Decode {
            rng,
            sampler,
            constraints,
            speculation,
            detokenizer,
        },
    )
}

fn contract(expected: StateVersion) -> StatePublicationContract {
    StatePublicationContract::new(state(), expected, WriterEpoch::from_raw(1), contract_id())
}

fn publication(expected: StateVersion, published: StateVersion) -> CommittedStatePublication {
    CommittedStatePublication::new(
        state(),
        expected,
        published,
        WriterEpoch::from_raw(1),
        lineage(),
        contract_id(),
        hash("encoding-map"),
        RepresentationGeneration::initial(),
        hash("replica-set"),
        None,
    )
}

fn recovery() -> StateRecoveryRecord {
    StateRecoveryRecord::DurableCheckpoint {
        state: state(),
        checkpoint: hash("checkpoint"),
        manifest: hash("manifest"),
    }
}

/// A workload step: everything a decode commit needs, with the knobs the tests turn.
struct StepBuilder {
    step: u64,
    commit: u64,
    anchor: StepCommitAnchor,
    expected: StateVersion,
    published: StateVersion,
    output: Option<StepOutboxRecord>,
    authorization: ConsumedAdmission,
    /// A second state, so the fault-injection harness has a point *between* two publications.
    second_state: Option<StateId>,
}

impl StepBuilder {
    fn new(step: u64, commit: u64, anchor: StepCommitAnchor) -> Self {
        Self {
            step,
            commit,
            anchor,
            expected: StateVersion::from_raw(step),
            published: StateVersion::from_raw(step + 1),
            output: None,
            authorization: spent(commit),
            second_state: None,
        }
    }

    /// Publishes a second state as well.
    fn over_two_states(mut self) -> Self {
        self.second_state = Some(StateId::new(12).expect("a second state"));
        self
    }

    fn contracts(&self) -> Vec<StatePublicationContract> {
        let mut contracts = vec![contract(self.expected)];
        if let Some(second) = self.second_state {
            contracts.push(StatePublicationContract::new(
                second,
                self.expected,
                WriterEpoch::from_raw(1),
                contract_id(),
            ));
        }
        contracts
    }

    fn emitting(mut self, first: u64, text: &str) -> Self {
        self.output = Some(
            StepOutboxRecord::new(
                request(),
                OutputSequence::new(first).expect("a sequence"),
                vec![StepOutputFragment::TokenText(OutputFragment::new(text))],
            )
            .expect("an outbox record"),
        );
        self
    }

    fn parts(&self) -> (StepCommitDraft, CanonicalResumeDescriptor) {
        let step = StepId::new(self.step).expect("a step");
        let (payload, checkpoints) = decode_payload();
        let descriptor = CanonicalResumeDescriptor::seal(
            request(),
            step,
            StatefulWorkloadKind::Decode,
            checkpoints,
        )
        .expect("a descriptor");
        let mut lineages = vec![(state(), lineage())];
        let mut versions = vec![(state(), self.published)];
        let mut publications = vec![publication(self.expected, self.published)];
        let mut recoveries = vec![recovery()];
        if let Some(second) = self.second_state {
            lineages.push((second, lineage()));
            versions.push((second, self.published));
            publications.push(CommittedStatePublication::new(
                second,
                self.expected,
                self.published,
                WriterEpoch::from_raw(1),
                lineage(),
                contract_id(),
                hash("encoding-map"),
                RepresentationGeneration::initial(),
                hash("replica-set"),
                None,
            ));
            recoveries.push(StateRecoveryRecord::DurableCheckpoint {
                state: second,
                checkpoint: hash("checkpoint-2"),
                manifest: hash("manifest-2"),
            });
        }
        let safe_point = CommittedSafePoint::new(
            request(),
            step,
            StatefulWorkloadKind::Decode,
            versions,
            lineages.clone(),
            expected_fingerprint(&lineages).expect("a fingerprint"),
            StepPositionAdvance::WorkloadAdvanced,
            address_of(&descriptor).expect("an address"),
        )
        .expect("a safe point");
        let draft = StepCommitDraft {
            request: request(),
            step,
            idempotency_key: StepCommitId::new(self.commit).expect("a commit id"),
            expected_previous_commit: self.anchor.clone(),
            plan_epoch: PlanEpoch::from_raw(1),
            durability: StepDurabilityClass::Ephemeral,
            authorization: self.authorization.clone(),
            safe_point,
            payload,
            expected_state_publications: self.contracts(),
            state_publications: publications,
            state_recovery: recoveries,
            output: self.output.clone(),
        };
        (draft, descriptor)
    }

    fn intent(&self) -> SubmissionIntent {
        SubmissionIntent::record(
            request(),
            StepId::new(self.step).expect("a step"),
            PlanEpoch::from_raw(1),
            self.contracts(),
        )
        .expect("an intent")
    }
}

fn genesis_hash() -> ContentHash {
    hash("genesis")
}

fn genesis_anchor() -> StepCommitAnchor {
    StepCommitAnchor::Genesis {
        request: request(),
        genesis_hash: genesis_hash(),
    }
}

/// An open request on the in-memory store, with the first step's intent recorded.
fn open_store() -> InMemoryStepCommitStore {
    let mut store = InMemoryStepCommitStore::new();
    store
        .open_request(request(), StepDurabilityClass::Ephemeral, genesis_hash())
        .expect("a request");
    store
}

fn commit_step(
    store: &mut impl StepCommitStore,
    builder: &StepBuilder,
) -> Result<crate::store::StepCommitReceipt, StepCommitRefusal> {
    store.record_intent(builder.intent())?;
    let (draft, descriptor) = builder.parts();
    StepCommitCoordinator::new().commit(store, draft, descriptor)
}

// ---- anchors ------------------------------------------------------------------------------------

#[test]
fn genesis_requires_absent_head_and_matching_hash() {
    let mut store = open_store();

    // A genesis whose hash is not the request's admission record.
    let mut wrong = StepBuilder::new(
        1,
        1,
        StepCommitAnchor::Genesis {
            request: request(),
            genesis_hash: hash("another admission"),
        },
    );
    wrong.authorization = spent(9);
    assert_eq!(
        commit_step(&mut store, &wrong).map(|_| ()),
        Err(StepCommitRefusal::GenesisHashMismatch)
    );

    // The right one commits.
    let first = StepBuilder::new(1, 1, genesis_anchor());
    let receipt = commit_step(&mut store, &first).expect("the genesis commits");
    assert!(!receipt.idempotent_repeat());

    // And a second genesis is refused, because the request now has a head.
    let second = StepBuilder::new(2, 2, genesis_anchor());
    assert_eq!(
        commit_step(&mut store, &second).map(|_| ()),
        Err(StepCommitRefusal::GenesisWithExistingHead {
            head: StepCommitId::new(1).expect("a commit id"),
        })
    );
}

#[test]
fn previous_anchor_requires_both_id_and_hash() {
    let mut store = open_store();
    let first = StepBuilder::new(1, 1, genesis_anchor());
    let receipt = commit_step(&mut store, &first).expect("the genesis commits");
    let head = receipt.anchor().clone();
    let StepCommitAnchor::Previous {
        commit,
        commit_hash,
    } = head.clone()
    else {
        panic!("the head is a previous-commit anchor");
    };

    // The identifier alone is not an anchor. This is the case the card names: the body behind an
    // identifier can be a different body.
    let forged = StepCommitAnchor::Previous {
        commit,
        commit_hash: hash("some other body"),
    };
    let mismatched = StepBuilder::new(2, 2, forged);
    assert_eq!(
        commit_step(&mut store, &mismatched).map(|_| ()),
        Err(StepCommitRefusal::AnchorHashMismatch { commit })
    );

    // A hash that is right and an identifier that is not is refused too.
    let wrong_id = StepCommitAnchor::Previous {
        commit: StepCommitId::new(99).expect("a commit id"),
        commit_hash: commit_hash.clone(),
    };
    let renamed = StepBuilder::new(2, 3, wrong_id);
    assert_eq!(
        commit_step(&mut store, &renamed).map(|_| ()),
        Err(StepCommitRefusal::AnchorIsNotHead {
            expected: commit,
            found: StepCommitId::new(99).expect("a commit id"),
        })
    );

    // Both together commit.
    let second = StepBuilder::new(2, 2, head);
    commit_step(&mut store, &second).expect("the second step commits");
    assert_eq!(
        store.chain(request()).expect("a chain"),
        vec![
            StepCommitId::new(1).expect("a commit id"),
            StepCommitId::new(2).expect("a commit id")
        ]
    );
}

// ---- the conflict table -------------------------------------------------------------------------

/// Every hand-written table of variants in this crate, bound to its enum by an ordinal.
///
/// `ALL` (and `ResolverStep::SEQUENCE`) are arrays a person types, and nothing about an array makes
/// it agree with its enum. Five of the ten tables already had the binding this crate uses — a
/// `code` that is an exhaustive match and a `from_code` that indexes the table — and five did not;
/// they are all on it now, and this is the one test that holds every one of them to it.
///
/// What it catches: a table whose entries were reordered, one that lost an entry, one that holds a
/// variant twice, and one that answers for a code it has no entry for. Each of those makes some
/// ordinal stop indexing back to its own variant, and every consumer that walks a table — the five
/// reservations `ReservationSet::complete` requires, the state machine `IntentState` drives, the
/// codes the write-ahead log decodes — reads it through exactly that identity.
///
/// What it cannot catch, said plainly rather than implied: a variant added to an enum *and* given
/// the next ordinal *and* left out of the table. Nothing iterates an enum in stable Rust without a
/// derive macro, so no test in this crate can enumerate what the table failed to list. The compile
/// error on `code`'s exhaustive match is what makes the author of a new variant look at the table;
/// after that it is review, and `from_code` answering `None` for the ordinal it forgot is
/// fail-closed at the first decode.
#[test]
fn all_tables_are_bound_to_their_enum_by_an_ordinal() {
    macro_rules! bound_by_ordinal {
        ($name:literal, $type:ty, $table:expr) => {{
            let table: &[$type] = &$table;
            let mut seen = BTreeSet::new();
            for (index, variant) in table.iter().enumerate() {
                assert!(seen.insert(*variant), "{} lists {variant} twice", $name);
                assert_eq!(
                    variant.code() as usize,
                    index,
                    "{}'s ordinal for {variant} is not its position in the table",
                    $name
                );
                assert_eq!(
                    <$type>::from_code(variant.code()),
                    Some(*variant),
                    "{}'s table does not answer for {variant}",
                    $name
                );
            }
            assert_eq!(seen.len(), table.len());
            assert_eq!(
                <$type>::from_code(table.len() as u32),
                None,
                "{} answers past the end of its table",
                $name
            );
        }};
    }

    bound_by_ordinal!("ReservationKind", ReservationKind, *ReservationKind::ALL);
    bound_by_ordinal!(
        "PromptWindowPolicy",
        PromptWindowPolicy,
        *PromptWindowPolicy::ALL
    );
    bound_by_ordinal!(
        "StatefulWorkloadKind",
        StatefulWorkloadKind,
        *StatefulWorkloadKind::ALL
    );
    bound_by_ordinal!("PayloadVariant", PayloadVariant, *PayloadVariant::ALL);
    bound_by_ordinal!("CheckpointKind", CheckpointKind, *CheckpointKind::ALL);
    bound_by_ordinal!(
        "RecoveryRecordKind",
        RecoveryRecordKind,
        *RecoveryRecordKind::ALL
    );
    bound_by_ordinal!("IntentState", IntentState, *IntentState::ALL);
    bound_by_ordinal!(
        "LeaseReleaseEvidence",
        LeaseReleaseEvidence,
        *LeaseReleaseEvidence::ALL
    );
    bound_by_ordinal!("AllocationState", AllocationState, *AllocationState::ALL);
    bound_by_ordinal!("ResolverStep", ResolverStep, ResolverStep::SEQUENCE);
    bound_by_ordinal!(
        "JournalRecordKind",
        crate::journal::JournalRecordKind,
        *crate::journal::JournalRecordKind::ALL
    );
}

#[test]
fn payload_conflict_table_covers_every_variant() {
    // Every variant has exactly one row, and the row is reachable.
    let mut seen = BTreeSet::new();
    for variant in PayloadVariant::ALL {
        assert!(
            seen.insert(variant.code()),
            "{variant} appears twice in ALL"
        );
        let rules = variant.rules();
        match variant {
            PayloadVariant::StateMaintenance => {
                assert_eq!(
                    rules.position_advance,
                    StepPositionAdvance::UnchangedMaintenance
                );
                assert_eq!(rules.state_publications, ListRule::Forbidden);
                assert_eq!(rules.transitions, ListRule::RequiredNonEmpty);
                assert_eq!(rules.output, OutputRule::AlwaysAbsent);
            }
            _ => {
                assert_eq!(
                    rules.position_advance,
                    StepPositionAdvance::WorkloadAdvanced
                );
                assert_eq!(rules.state_publications, ListRule::Allowed);
                assert_eq!(rules.transitions, ListRule::Forbidden);
                assert_eq!(rules.output, OutputRule::ByWorkload);
            }
        }
        assert_eq!(PayloadVariant::from_code(variant.code()), Some(*variant));
    }
    assert_eq!(seen.len(), PayloadVariant::ALL.len());
    // A code past the end is nothing, never a default.
    assert_eq!(
        PayloadVariant::from_code(PayloadVariant::ALL.len() as u32),
        None
    );

    // And every constructible payload maps onto a row. The `variant` match has no wildcard, so a
    // variant added to the enum does not compile until it has one; this is the other half — a
    // variant added to the enum and forgotten in `ALL`.
    let (decode, _) = decode_payload();
    let prefill = StepCommitPayload::PrefillChunk(
        PrefillChunkPayload::new(
            StateRange::of(0, 4).expect("a range"),
            checkpoint(CheckpointKind::Preprocessing, "pre"),
            checkpoint(CheckpointKind::Position, "pos"),
        )
        .expect("a prefill payload"),
    );
    let solver = StepCommitPayload::Solver(
        SolverStepPayload::new(
            checkpoint(CheckpointKind::Solver, "solver"),
            checkpoint(CheckpointKind::SolverSchedule, "schedule"),
            checkpoint(CheckpointKind::Conditioning, "conditioning"),
            checkpoint(CheckpointKind::Rng, "rng"),
        )
        .expect("a solver payload"),
    );
    let flush = StepCommitPayload::Flush(
        crate::FlushStepPayload::new(checkpoint(CheckpointKind::Detokenizer, "detokenizer"))
            .expect("a flush payload"),
    );
    let constructed: BTreeSet<u32> = [decode, prefill, solver, flush]
        .iter()
        .map(|payload| payload.variant().code())
        .collect();
    for variant in PayloadVariant::ALL {
        if *variant == PayloadVariant::StateMaintenance {
            continue;
        }
        assert!(
            constructed.contains(&variant.code()),
            "{variant} has a row and nothing constructs it here"
        );
    }
}

#[test]
fn workload_commit_rejects_transitions() {
    // A workload payload cannot carry a transition, and the type says so: `StepCommitPayload` has
    // no variant that is both a workload and a transition list. What is reachable is the other
    // direction of the same rule — a workload row whose position advance is not the workload one.
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("an intent");
    let (mut draft, descriptor) = builder.parts();
    let step = StepId::new(1).expect("a step");
    let lineages = vec![(state(), lineage())];
    draft.safe_point = CommittedSafePoint::new(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        vec![(state(), StateVersion::from_raw(2))],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        // The maintenance advance on a decode payload.
        StepPositionAdvance::UnchangedMaintenance,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::PositionAdvanceMismatch {
            variant: PayloadVariant::Decode,
            expected: StepPositionAdvance::WorkloadAdvanced,
            found: StepPositionAdvance::UnchangedMaintenance,
        })
    );

    // The structural half: no workload payload names a transition type.
    let source = code_only(include_str!("payload.rs"));
    let decode = source
        .split("pub struct DecodeStepPayload")
        .nth(1)
        .expect("the decode payload");
    let decode = decode.split("pub struct").next().expect("its end");
    assert!(!decode.contains("NumericalRepresentationTransition"));
}

#[test]
fn maintenance_commit_rejects_publications_and_output() {
    let rules = PayloadVariant::StateMaintenance.rules();
    assert_eq!(rules.state_publications, ListRule::Forbidden);
    assert_eq!(rules.output, OutputRule::AlwaysAbsent);
    assert_eq!(rules.transitions, ListRule::RequiredNonEmpty);

    // A maintenance payload with no transitions is refused at construction, so the required-list
    // rule cannot be violated by anything that exists.
    let descriptor = CanonicalResumeDescriptor::seal(
        request(),
        StepId::new(1).expect("a step"),
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng: checkpoint(CheckpointKind::Rng, "rng"),
            sampler: checkpoint(CheckpointKind::Sampler, "sampler"),
            constraints: checkpoint(CheckpointKind::Constraint, "constraints"),
            speculation: checkpoint(CheckpointKind::Speculation, "speculation"),
            detokenizer: checkpoint(CheckpointKind::Detokenizer, "detokenizer"),
        },
    )
    .expect("a descriptor");
    assert_eq!(
        StateMaintenancePayload::new(Vec::new(), address_of(&descriptor).expect("an address"))
            .map(|_| ()),
        Err(StepCommitRefusal::MaintenanceWithoutTransitions)
    );
}

// ---- publications -------------------------------------------------------------------------------

#[test]
fn expected_publications_must_match_submission_intent_bitwise() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());

    // No intent at all.
    let (draft, descriptor) = builder.parts();
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::NoSubmissionIntent {
            request: request(),
            step: StepId::new(1).expect("a step"),
        })
    );

    // An intent that promised a different writer epoch. The commit's list is well formed and is
    // still not the one that was recorded.
    store
        .record_intent(
            SubmissionIntent::record(
                request(),
                StepId::new(1).expect("a step"),
                PlanEpoch::from_raw(1),
                vec![StatePublicationContract::new(
                    state(),
                    StateVersion::from_raw(1),
                    WriterEpoch::from_raw(9),
                    contract_id(),
                )],
            )
            .expect("an intent"),
        )
        .expect("recorded");
    let (draft, descriptor) = builder.parts();
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::ExpectedPublicationsDoNotMatchIntent)
    );

    // The matching intent, with a result missing.
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.state_publications.clear();
    // The safe point has to agree with the (now empty) publication list or it fails first.
    let step = StepId::new(1).expect("a step");
    draft.safe_point = CommittedSafePoint::new(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        Vec::new(),
        Vec::new(),
        expected_fingerprint(&[]).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::MissingPublicationResult { state: state() })
    );

    // And with one result too many.
    let other = StateId::new(12).expect("another state");
    let (mut draft, descriptor) = builder.parts();
    draft
        .state_publications
        .push(CommittedStatePublication::new(
            other,
            StateVersion::from_raw(1),
            StateVersion::from_raw(2),
            WriterEpoch::from_raw(1),
            lineage(),
            contract_id(),
            hash("encoding-map"),
            RepresentationGeneration::initial(),
            hash("replica-set"),
            None,
        ));
    let lineages = vec![(state(), lineage()), (other, lineage())];
    draft.safe_point = CommittedSafePoint::new(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        vec![
            (state(), StateVersion::from_raw(2)),
            (other, StateVersion::from_raw(2)),
        ],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::UnexpectedPublicationResult { state: other })
    );
}

#[test]
fn publication_lists_are_canonically_sorted_without_duplicates() {
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    let (mut draft, _) = builder.parts();
    draft.state_publications.push(publication(
        StateVersion::from_raw(1),
        StateVersion::from_raw(2),
    ));
    assert_eq!(
        StepCommit::seal(draft).map(|_| ()),
        Err(StepCommitRefusal::DuplicateStateInList {
            list: ListSubject::ActualPublications,
            state: state(),
        })
    );

    // Out of order is not a refusal — it is corrected, and the checksum is the same either way.
    // That is what makes the checksum a statement about content rather than about assembly order.
    let other = StateId::new(2).expect("another state");
    let base = StepBuilder::new(1, 1, genesis_anchor());
    let build = |reversed: bool| {
        let (mut draft, _) = base.parts();
        let mut contracts = vec![
            contract(StateVersion::from_raw(1)),
            StatePublicationContract::new(
                other,
                StateVersion::from_raw(1),
                WriterEpoch::from_raw(1),
                contract_id(),
            ),
        ];
        if reversed {
            contracts.reverse();
        }
        draft.expected_state_publications = contracts;
        draft.state_publications = Vec::new();
        StepCommit::seal(draft).expect("a commit")
    };
    let forward = build(false);
    let backward = build(true);
    assert_eq!(forward.checksum(), backward.checksum());
    assert_eq!(
        forward
            .expected_state_publications()
            .iter()
            .map(StatePublicationContract::state)
            .collect::<Vec<_>>(),
        vec![other, state()]
    );
}

// ---- safe point ---------------------------------------------------------------------------------

#[test]
fn safe_point_must_match_payload() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");

    let step = StepId::new(1).expect("a step");
    let lineages = vec![(state(), lineage())];

    // Another step.
    let (mut draft, descriptor) = builder.parts();
    draft.safe_point = CommittedSafePoint::new(
        request(),
        StepId::new(9).expect("another step"),
        StatefulWorkloadKind::Decode,
        vec![(state(), StateVersion::from_raw(2))],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert!(matches!(
        StepCommitCoordinator::new().commit(&mut store, draft, descriptor),
        Err(StepCommitRefusal::SafePointIsForAnotherStep { .. })
    ));

    // Another version.
    let (mut draft, descriptor) = builder.parts();
    draft.safe_point = CommittedSafePoint::new(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        vec![(state(), StateVersion::from_raw(99))],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::SafePointVersionMismatch {
            state: state(),
            published: StateVersion::from_raw(2),
            point: StateVersion::from_raw(99),
        })
    );

    // A fingerprint that is not the one the contents imply.
    let (mut draft, descriptor) = builder.parts();
    let wrong = expected_fingerprint(&[(
        StateId::new(4).expect("a state"),
        NumericalLineageRoot::from_hash(hash("elsewhere")),
    )])
    .expect("a fingerprint");
    draft.safe_point = CommittedSafePoint::new(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        vec![(state(), StateVersion::from_raw(2))],
        lineages,
        wrong,
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::SafePointFingerprintMismatch)
    );

    // A safe point pointing at a descriptor that is not the one supplied.
    let (draft, _) = builder.parts();
    let elsewhere = CanonicalResumeDescriptor::seal(
        request(),
        step,
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng: checkpoint(CheckpointKind::Rng, "another rng"),
            sampler: checkpoint(CheckpointKind::Sampler, "sampler"),
            constraints: checkpoint(CheckpointKind::Constraint, "constraints"),
            speculation: checkpoint(CheckpointKind::Speculation, "speculation"),
            detokenizer: checkpoint(CheckpointKind::Detokenizer, "detokenizer"),
        },
    )
    .expect("a descriptor");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, elsewhere)
            .map(|_| ()),
        Err(StepCommitRefusal::SafePointResumeMismatch)
    );
}

// ---- idempotence and conflict -------------------------------------------------------------------

#[test]
fn duplicate_commit_id_with_same_body_is_idempotent() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    let first = commit_step(&mut store, &builder).expect("committed");
    assert!(!first.idempotent_repeat());

    let second = commit_step(&mut store, &builder).expect("the retry is idempotent");
    assert!(second.idempotent_repeat());
    assert_eq!(second.commit(), first.commit());
    assert_eq!(store.chain(request()).expect("a chain").len(), 1);
}

#[test]
fn same_anchor_with_different_body_is_conflict() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    commit_step(&mut store, &builder).expect("committed");

    // The same identifier and the same anchor, a different body.
    let different = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "hello");
    assert_eq!(
        commit_step(&mut store, &different).map(|_| ()),
        Err(StepCommitRefusal::CommitConflict {
            id: StepCommitId::new(1).expect("a commit id"),
        })
    );
    // And the head did not move.
    assert_eq!(store.chain(request()).expect("a chain").len(), 1);
}

// ---- durability ---------------------------------------------------------------------------------

#[test]
fn durability_class_is_pinned_at_admission() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::DurabilityClassMismatch {
            pinned: StepDurabilityClass::Ephemeral,
            declared: StepDurabilityClass::DurableLocal,
        })
    );
    // And an in-memory store refuses to hold a class it cannot honour in the first place.
    let mut fresh = InMemoryStepCommitStore::new();
    assert_eq!(
        fresh
            .open_request(
                RequestId::new(8).expect("a request"),
                StepDurabilityClass::DurableLocal,
                genesis_hash()
            )
            .map(|_| ()),
        Err(StepCommitRefusal::StoreCannotHoldClass {
            store: "an in-memory store",
            class: StepDurabilityClass::DurableLocal,
        })
    );
}

#[test]
fn durability_transition_direction_is_strict() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    let receipt = commit_step(&mut store, &builder).expect("committed");
    let head = receipt.anchor().clone();

    // A downgrade from the weakest class is not a downgrade. The source is read from the record.
    let consent = DurabilityDowngradeConsent::from_client(
        request(),
        "interactive",
        DurabilitySlaVersion::new(1).expect("an sla"),
        hash("client token"),
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(50).expect("a commit id"),
        request(),
        head.clone(),
        spent(50),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: consent.clone(),
            sla: DurabilitySlaVersion::new(1).expect("an sla"),
            acknowledged_through: OutputAckCursor::BeforeFirst,
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None).map(|_| ()),
        Err(StepCommitRefusal::DurabilityTransitionNotStrict {
            source: StepDurabilityClass::Ephemeral,
            target: StepDurabilityClass::Ephemeral,
        })
    );

    // An upgrade to the class it already is, likewise.
    let checkpoint = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        hash("head"),
        hash("state root"),
        StepDurabilityClass::DurableLocal,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(51).expect("a commit id"),
        request(),
        head,
        spent(51),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::Ephemeral,
            full_checkpoint: address_of(&checkpoint).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store
            .transition_durability(transition, Some(&checkpoint))
            .map(|_| ()),
        Err(StepCommitRefusal::DurabilityTransitionNotStrict {
            source: StepDurabilityClass::Ephemeral,
            target: StepDurabilityClass::Ephemeral,
        })
    );
}

#[test]
fn upgrade_requires_full_checkpoint_in_target_class() {
    // A store that *can* hold `DurableLocal`. Round 2 ran this on an in-memory store, which cannot,
    // and its final assertion recorded the upgrade succeeding there as correct behaviour — the
    // store's own admission rule bypassed by the transition path. The refusal that case should get
    // is `a_durability_transition_cannot_exceed_what_the_store_can_hold`; what this test is about
    // is the checkpoint, so it runs where the target class is legal.
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::Ephemeral, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    let receipt = commit_step(&mut store, &builder).expect("committed");
    let head = receipt.anchor().clone();
    let head_hash = match &head {
        StepCommitAnchor::Previous { commit_hash, .. } => commit_hash.clone(),
        StepCommitAnchor::Genesis { .. } => panic!("the head is a commit"),
    };

    // No checkpoint at all.
    let none = DurabilityTransitionCommit::seal(
        StepCommitId::new(60).expect("a commit id"),
        request(),
        head.clone(),
        spent(60),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableLocal,
            full_checkpoint: address_of(&FullRequestCheckpoint::new(
                request(),
                receipt.commit(),
                head_hash.clone(),
                hash("state root"),
                StepDurabilityClass::DurableLocal,
            ))
            .expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(none, None).map(|_| ()),
        Err(StepCommitRefusal::UpgradeCheckpointDoesNotMatchRequest)
    );

    // A checkpoint that is only durable in the class being left.
    let weak = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        head_hash.clone(),
        hash("state root"),
        StepDurabilityClass::Ephemeral,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(61).expect("a commit id"),
        request(),
        head.clone(),
        spent(61),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableLocal,
            full_checkpoint: address_of(&weak).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store
            .transition_durability(transition, Some(&weak))
            .map(|_| ()),
        Err(StepCommitRefusal::UpgradeCheckpointNotDurableInTarget {
            target: StepDurabilityClass::DurableLocal,
            durable_in: StepDurabilityClass::Ephemeral,
        })
    );

    // The right one moves the class.
    let good = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        head_hash,
        hash("state root"),
        StepDurabilityClass::DurableLocal,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(62).expect("a commit id"),
        request(),
        head,
        spent(62),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableLocal,
            full_checkpoint: address_of(&good).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, Some(&good)),
        Ok(StepDurabilityClass::DurableLocal)
    );
    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal
    );
}

#[test]
fn downgrade_requires_consent_sla_and_full_ack() {
    // Start at `DurableLocal` so a downgrade is strict, on a store that can hold it.
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "hello");
    let mut draft_builder = builder;
    draft_builder.authorization = spent(1);
    store
        .record_intent(draft_builder.intent())
        .expect("recorded");
    let (mut draft, descriptor) = draft_builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    let head = receipt.anchor().clone();
    let sla = DurabilitySlaVersion::new(4).expect("an sla");

    // Consent for another request.
    let foreign = DurabilityDowngradeConsent::from_client(
        RequestId::new(9).expect("another request"),
        "interactive",
        sla,
        hash("client token"),
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(70).expect("a commit id"),
        request(),
        head.clone(),
        spent(70),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: foreign,
            sla,
            acknowledged_through: OutputAckCursor::AcknowledgedThrough(
                OutputSequence::new(1).expect("a sequence"),
            ),
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None).map(|_| ()),
        Err(StepCommitRefusal::ConsentForAnotherRequest {
            expected: request(),
            found: RequestId::new(9).expect("another request"),
        })
    );

    // Consent given under another sla version.
    let consent = DurabilityDowngradeConsent::from_client(
        request(),
        "interactive",
        DurabilitySlaVersion::new(3).expect("an sla"),
        hash("client token"),
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(71).expect("a commit id"),
        request(),
        head.clone(),
        spent(71),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: consent.clone(),
            sla,
            acknowledged_through: OutputAckCursor::AcknowledgedThrough(
                OutputSequence::new(1).expect("a sequence"),
            ),
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None).map(|_| ()),
        Err(StepCommitRefusal::ConsentSlaMismatch)
    );

    // The right consent, with an acknowledgement that does not cover the outbox.
    let consent = DurabilityDowngradeConsent::from_tenant_policy(
        request(),
        "interactive",
        sla,
        tenta_core_types::TenantId::new(3).expect("a tenant"),
        hash("audit record"),
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(72).expect("a commit id"),
        request(),
        head.clone(),
        spent(72),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: consent.clone(),
            sla,
            acknowledged_through: OutputAckCursor::BeforeFirst,
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None).map(|_| ()),
        Err(StepCommitRefusal::DowngradeOutboxNotFullyAcknowledged {
            acknowledged: OutputAckCursor::BeforeFirst,
            committed_through: Some(OutputSequence::new(1).expect("a sequence")),
        })
    );

    // And the whole outbox acknowledged.
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(73).expect("a commit id"),
        request(),
        head,
        spent(73),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent,
            sla,
            acknowledged_through: OutputAckCursor::AcknowledgedThrough(
                OutputSequence::new(1).expect("a sequence"),
            ),
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None),
        Ok(StepDurabilityClass::Ephemeral)
    );
}

#[test]
fn downgrade_with_before_first_cursor_requires_empty_outbox() {
    // `BeforeFirst` is a complete acknowledgement exactly when there was nothing to acknowledge.
    assert!(OutputAckCursor::BeforeFirst.covers_all(None));
    assert!(
        !OutputAckCursor::BeforeFirst.covers_all(Some(OutputSequence::new(1).expect("a sequence")))
    );
    assert!(
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(2).expect("a sequence"))
            .covers_all(Some(OutputSequence::new(2).expect("a sequence")))
    );
    assert!(
        !OutputAckCursor::AcknowledgedThrough(OutputSequence::new(1).expect("a sequence"))
            .covers_all(Some(OutputSequence::new(2).expect("a sequence")))
    );
    // And a cursor past the end of an empty outbox does not cover it either.
    assert!(
        !OutputAckCursor::AcknowledgedThrough(OutputSequence::new(1).expect("a sequence"))
            .covers_all(None)
    );

    // End to end: a request that never emitted downgrades on `BeforeFirst`.
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    let sla = DurabilitySlaVersion::new(1).expect("an sla");
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(80).expect("a commit id"),
        request(),
        receipt.anchor().clone(),
        spent(80),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: DurabilityDowngradeConsent::from_client(
                request(),
                "batch",
                sla,
                hash("client token"),
            ),
            sla,
            acknowledged_through: OutputAckCursor::BeforeFirst,
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None),
        Ok(StepDurabilityClass::Ephemeral)
    );
}

// ---- outbox -------------------------------------------------------------------------------------

#[test]
fn ack_cursor_is_monotonic_and_rejects_gap() {
    let mut store = open_store();
    let first = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "one");
    let receipt = commit_step(&mut store, &first).expect("committed");
    let second = StepBuilder::new(2, 2, receipt.anchor().clone()).emitting(2, "two");
    commit_step(&mut store, &second).expect("committed");

    let one = OutputSequence::new(1).expect("a sequence");
    let two = OutputSequence::new(2).expect("a sequence");

    // Forward, one at a time.
    assert_eq!(
        store.acknowledge(request(), OutputAckCursor::AcknowledgedThrough(one)),
        Ok(OutputAckCursor::AcknowledgedThrough(one))
    );
    assert_eq!(
        store.acknowledge(request(), OutputAckCursor::AcknowledgedThrough(two)),
        Ok(OutputAckCursor::AcknowledgedThrough(two))
    );
    // The same value again is not a retreat.
    assert_eq!(
        store.acknowledge(request(), OutputAckCursor::AcknowledgedThrough(two)),
        Ok(OutputAckCursor::AcknowledgedThrough(two))
    );
    // Backwards is refused.
    assert_eq!(
        store
            .acknowledge(request(), OutputAckCursor::AcknowledgedThrough(one))
            .map(|_| ()),
        Err(StepCommitRefusal::AckCursorRetreated {
            from: OutputAckCursor::AcknowledgedThrough(two),
            to: OutputAckCursor::AcknowledgedThrough(one),
        })
    );
    // And past what was committed.
    let three = OutputSequence::new(3).expect("a sequence");
    assert_eq!(
        store
            .acknowledge(request(), OutputAckCursor::AcknowledgedThrough(three))
            .map(|_| ()),
        Err(StepCommitRefusal::AckBeyondCommittedOutput {
            acknowledged: three,
            committed: Some(two),
        })
    );

    // A gap in the outbox itself: a step whose record does not continue where the last one stopped.
    let mut fresh = InMemoryStepCommitStore::new();
    let other = RequestId::new(21).expect("a request");
    fresh
        .open_request(other, StepDurabilityClass::Ephemeral, genesis_hash())
        .expect("a request");
    let gapped = StepOutboxRecord::new(
        request(),
        OutputSequence::new(4).expect("a sequence"),
        vec![StepOutputFragment::TokenText(OutputFragment::new("gap"))],
    )
    .expect("a record");
    assert_eq!(
        gapped.follows(Some(two)).map(|_| ()),
        Err(StepCommitRefusal::OutboxSequenceGap {
            expected: OutputSequence::new(3).expect("a sequence"),
            found: OutputSequence::new(4).expect("a sequence"),
        })
    );
}

#[test]
fn output_only_from_outbox_after_commit() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "hello");
    store.record_intent(builder.intent()).expect("recorded");

    // Before the commit there is nothing to emit.
    assert!(
        store
            .committed_outbox(request())
            .expect("an outbox")
            .is_empty()
    );
    let (draft, descriptor) = builder.parts();
    let verified = StepCommitCoordinator::new()
        .prepare(&store, draft, descriptor)
        .expect("verified");
    // Even a verified commit that has not been stored emits nothing.
    assert!(
        store
            .committed_outbox(request())
            .expect("an outbox")
            .is_empty()
    );

    store.commit(verified).expect("committed");
    let outbox = store.committed_outbox(request()).expect("an outbox");
    assert_eq!(outbox.len(), 1);
    assert_eq!(
        outbox[0].fragments(),
        &[StepOutputFragment::TokenText(OutputFragment::new("hello"))]
    );

    // The structural half of the rule: no workload payload can carry emission content, because
    // there is nowhere to put it. Neither fragment type is named outside `outbox.rs`.
    let payload = code_only(include_str!("payload.rs"));
    for forbidden in [
        "OutputFragment",
        "ArtifactOutboxFragment",
        "StepOutboxRecord",
    ] {
        assert!(
            !payload.contains(forbidden),
            "a workload payload names {forbidden}"
        );
    }
    // And a maintenance commit that tried to carry output is refused by the table.
    assert_eq!(
        PayloadVariant::StateMaintenance.rules().output,
        OutputRule::AlwaysAbsent
    );
}

// ---- replay -------------------------------------------------------------------------------------

#[test]
fn replay_descriptor_rejects_ephemeral_device_handle() {
    // Every input has to be there. A descriptor with an unset field is refused, and there is no
    // field for a device handle at all — the type has seven content addresses and nothing else.
    let complete = ReplayDescriptor::new(
        hash("model"),
        hash("adapters"),
        hash("inputs"),
        hash("previous"),
        hash("fingerprint"),
        hash("numerics"),
        hash("rng"),
    );
    let record = StateRecoveryRecord::deterministic_replay(state(), &complete).expect("a record");
    assert_eq!(record.kind(), RecoveryRecordKind::DeterministicReplay);

    let empty = ContentHash::new(
        SchemaId::new("step-commit-test", 1).expect("a schema"),
        [0_u8; 32],
    );
    for index in 0..7 {
        let mut fields = [
            hash("model"),
            hash("adapters"),
            hash("inputs"),
            hash("previous"),
            hash("fingerprint"),
            hash("numerics"),
            hash("rng"),
        ];
        fields[index] = empty.clone();
        let [
            model,
            adapters,
            inputs,
            previous,
            fingerprint,
            numerics,
            rng,
        ] = fields;
        let incomplete = ReplayDescriptor::new(
            model,
            adapters,
            inputs,
            previous,
            fingerprint,
            numerics,
            rng,
        );
        assert!(
            matches!(
                StateRecoveryRecord::deterministic_replay(state(), &incomplete),
                Err(StepCommitRefusal::ReplayDescriptorIncomplete { .. })
            ),
            "input {index} was admitted unset"
        );
    }

    // Structural: nothing about a device can be named here.
    let source = code_only(include_str!("publication.rs"));
    let start = source
        .find("pub struct ReplayDescriptor {")
        .expect("the descriptor");
    let end = source[start..].find('}').expect("its end") + start;
    let fields = &source[start..end];
    for forbidden in ["Device", "device", "handle", "va", "address"] {
        assert!(
            !fields.contains(forbidden),
            "the replay descriptor names {forbidden}"
        );
    }
}

// ---- the state runtime's surface ----------------------------------------------------------------

#[test]
fn state_version_publication_has_no_path_outside_store() {
    // `TF-P02-012` left `StateRuntime::publish` public. Chapter 21.2 makes a request-bound version
    // publication an entry of a step commit, so this card closed that door: the compare-and-swap is
    // `pub(crate)`, and the only way it is reachable from outside is a `fixture`-gated harness door
    // that the shipped library does not have.
    let source = code_only(include_str!("../../state/src/runtime.rs"));
    assert!(
        source.contains("pub(crate) fn publish(\n"),
        "StateRuntime::publish is public again"
    );
    let harness = source
        .find("pub fn publish_for_harness(")
        .expect("the harness door exists");
    // The gate is whichever `cfg` names the `fixture` feature. The exact predicate is that crate's
    // to choose — `feature = "fixture"` alone and `any(test, feature = "fixture")` both keep the
    // door out of the shipped library, which is the property under test. Matching one spelling made
    // this test a statement about the other crate's formatting rather than about its surface.
    let gate = source[..harness]
        .rfind("#[cfg(")
        .expect("the harness door is gated");
    assert!(
        source[gate..harness].contains("feature = \"fixture\""),
        "the harness door is not behind the fixture feature"
    );
    // And the gate has to be the attribute immediately above it, not one somewhere earlier.
    assert!(
        source[gate..harness].lines().count() <= 2,
        "the harness door is not the item the fixture gate applies to"
    );

    // And no other public function of the state runtime hands back a published version from a
    // record a caller supplied.
    for line in source.lines() {
        let trimmed = line.trim_start();
        if !trimmed.starts_with("pub fn ") && !trimmed.starts_with("pub const fn ") {
            continue;
        }
        assert!(
            !trimmed.contains("record: PublicationRecord"),
            "a public entry point still takes a publication record: {trimmed}"
        );
    }
}

// ---- helpers ------------------------------------------------------------------------------------

/// Source with comments removed, so a structural check reads code rather than prose about code.
fn code_only(source: &str) -> String {
    let mut kept = String::new();
    for line in source.lines() {
        if line.trim_start().starts_with("//") {
            continue;
        }
        kept.push_str(line);
        kept.push('\n');
    }
    kept
}

// ---- maintenance ---------------------------------------------------------------------------------

use std::collections::BTreeMap;
use tenta_device::state::{StateEncodingPhase, StateLayoutClass, StateTierKind};
use tenta_state::encoding::ResolvedStateEncodingMap;
use tenta_state::encoding::profile::StateEncodingProfileRef;
use tenta_state::encoding::schema::StateEncodingSchemaRef;
use tenta_state::encoding::transition::{AdmissionToken, ProvisionalStateRefSet};
use tenta_state::encoding::transition::{
    NumericalRepresentationTransition, NumericalRepresentationTransitionId,
    StateRepresentationRequirement,
};
use tenta_state::tiering::persistent::BlockStore;

/// A transition against a named source commit. Everything not under test is minimal on purpose.
fn transition(
    id: u64,
    version: StateVersion,
    source_commit: StepCommitAnchor,
) -> NumericalRepresentationTransition {
    let schema = StateEncodingSchemaRef::new("kv-schema", 1, hash("schema")).expect("a schema ref");
    let profile =
        StateEncodingProfileRef::new("kv-profile", 1, hash("profile"), schema).expect("a profile");
    let lineage = NumericalLineage::exact();
    NumericalRepresentationTransition::new(
        NumericalRepresentationTransitionId::new(id).expect("an id"),
        state(),
        StateRepresentationRequirement::new(
            version,
            profile,
            StateEncodingPhase::InUse,
            tenta_state::representation::StateLayout::new(StateLayoutClass::Paged, 16)
                .expect("a layout"),
            StateTierKind::DeviceLocal,
        ),
        WriterEpoch::from_raw(1),
        source_commit,
        version,
        ResolvedStateEncodingMap::of(StateRange::empty_at(0), Vec::new(), &BTreeMap::new())
            .expect("an empty map"),
        lineage.root().expect("a root"),
        lineage.fingerprint().expect("a fingerprint"),
        contract_id(),
        hash("prepared-manifest"),
        None,
        StepDurabilityClass::Ephemeral,
        ProvisionalStateRefSet::of(
            vec![hash("orphan-manifest")],
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
        .expect("a ref set"),
        AdmissionToken::new(hash("transition-admission")),
    )
    .expect("a transition")
}

/// A maintenance commit deferring to the head's resume descriptor.
fn maintenance_parts(
    step: u64,
    commit: u64,
    head: &crate::store::StepCommitReceipt,
    head_descriptor: &CanonicalResumeDescriptor,
    source_commit: StepCommitAnchor,
    version: StateVersion,
) -> (StepCommitDraft, CanonicalResumeDescriptor) {
    maintenance_parts_with_source(
        step,
        commit,
        head,
        head_descriptor,
        source_commit,
        version,
        version,
    )
}

/// The same, with the transition's source version separated from the head's published one.
///
/// The two are equal in the ordinary case, and the case where they differ is exactly the source
/// compare-and-swap losing: the safe point still restates the head, and the transition names a
/// representation the store no longer holds active.
#[allow(clippy::too_many_arguments)]
fn maintenance_parts_with_source(
    step: u64,
    commit: u64,
    head: &crate::store::StepCommitReceipt,
    head_descriptor: &CanonicalResumeDescriptor,
    source_commit: StepCommitAnchor,
    head_version: StateVersion,
    source_version: StateVersion,
) -> (StepCommitDraft, CanonicalResumeDescriptor) {
    let step_id = StepId::new(step).expect("a step");
    let deferred = address_of(head_descriptor).expect("an address");
    let payload = StateMaintenancePayload::new(
        vec![transition(commit, source_version, source_commit)],
        deferred.clone(),
    )
    .expect("a maintenance payload");
    let descriptor = CanonicalResumeDescriptor::seal(
        request(),
        step_id,
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::StateMaintenance {
            unchanged_workload_resume: deferred,
        },
    )
    .expect("a descriptor");
    let lineages = vec![(state(), NumericalLineage::exact().root().expect("a root"))];
    let safe_point = CommittedSafePoint::new(
        request(),
        step_id,
        StatefulWorkloadKind::Decode,
        vec![(state(), head_version)],
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::UnchangedMaintenance,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    let draft = StepCommitDraft {
        request: request(),
        step: step_id,
        idempotency_key: StepCommitId::new(commit).expect("a commit id"),
        expected_previous_commit: head.anchor().clone(),
        plan_epoch: PlanEpoch::from_raw(1),
        durability: StepDurabilityClass::Ephemeral,
        authorization: spent(commit),
        safe_point,
        payload: StepCommitPayload::StateMaintenance(payload),
        expected_state_publications: Vec::new(),
        state_publications: Vec::new(),
        state_recovery: Vec::new(),
        output: None,
    };
    (draft, descriptor)
}

#[test]
fn maintenance_requires_source_commit_equal_to_head() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (draft, head_descriptor) = builder.parts();
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, head_descriptor.clone())
        .expect("committed");
    let published = StateVersion::from_raw(2);

    // A transition prepared against a commit that is not the head.
    let elsewhere = StepCommitAnchor::Previous {
        commit: StepCommitId::new(99).expect("a commit id"),
        commit_hash: hash("some other head"),
    };
    let (draft, descriptor) =
        maintenance_parts(2, 2, &head, &head_descriptor, elsewhere, published);
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::MaintenanceSourceCommitMismatch { state: state() })
    );
    // Nothing was activated: the head has not moved.
    assert_eq!(store.chain(request()).expect("a chain").len(), 1);

    // A writer in flight for the state makes this not a gap between steps.
    let (draft, descriptor) = maintenance_parts(
        2,
        3,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        published,
    );
    store
        .open_writer(request(), state().get())
        .expect("a writer");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::MaintenanceWriterInFlight { state: state() })
    );
    store
        .close_writer(request(), state().get())
        .expect("the writer left");

    // A descriptor that defers to something other than the head's.
    let stranger = CanonicalResumeDescriptor::seal(
        request(),
        StepId::new(1).expect("a step"),
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng: checkpoint(CheckpointKind::Rng, "another rng"),
            sampler: checkpoint(CheckpointKind::Sampler, "sampler"),
            constraints: checkpoint(CheckpointKind::Constraint, "constraints"),
            speculation: checkpoint(CheckpointKind::Speculation, "speculation"),
            detokenizer: checkpoint(CheckpointKind::Detokenizer, "detokenizer"),
        },
    )
    .expect("a descriptor");
    let (draft, descriptor) =
        maintenance_parts(2, 4, &head, &stranger, head.anchor().clone(), published);
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::ResumeChainBroken)
    );

    // All three agreeing commits, and the position does not move.
    let (draft, descriptor) = maintenance_parts(
        2,
        5,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        published,
    );
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("the maintenance commits");
    assert!(!receipt.idempotent_repeat());
    assert_eq!(store.chain(request()).expect("a chain").len(), 2);
    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .state_versions(),
        &[(state(), published)]
    );
}

// ---- atomicity -----------------------------------------------------------------------------------

/// A durable store with one commit behind it and the next step's intent already recorded.
///
/// The intent is recorded before the medium is handed back so that the operation counting below
/// covers the commit sequence alone.
fn durable_with_first_commit() -> (RecordingStore, crate::store::StepCommitReceipt) {
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let first = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "one");
    store.record_intent(first.intent()).expect("recorded");
    let (mut draft, descriptor) = first.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    let second = second_step(&receipt);
    store.record_intent(second.intent()).expect("recorded");
    (store.medium().restarted(), receipt)
}

/// The step whose commit the harness interrupts: two publications, so there is a real point
/// *between* two state versions, and an outbox record, so a partial commit would be visible.
fn second_step(receipt: &crate::store::StepCommitReceipt) -> StepBuilder {
    StepBuilder::new(2, 2, receipt.anchor().clone())
        .over_two_states()
        .emitting(2, "two")
}

fn second_parts(
    receipt: &crate::store::StepCommitReceipt,
) -> (StepCommitDraft, CanonicalResumeDescriptor) {
    let (mut draft, descriptor) = second_step(receipt).parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    (draft, descriptor)
}

/// Runs the second commit to completion on a scratch store and returns the operation labels.
fn commit_operations() -> Vec<String> {
    let (medium, receipt) = durable_with_first_commit();
    let mut store = WalStepCommitStore::recover(medium).expect("recovered");
    let (draft, descriptor) = second_parts(&receipt);
    StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    store
        .medium()
        .operations()
        .iter()
        .map(tenta_state::tiering::persistent::StoreOperation::label)
        .collect()
}

/// Interrupts the second commit after `stop` operations and returns the head after a restart.
fn head_after_interruption(stop: usize) -> Option<StepCommitId> {
    let (medium, receipt) = durable_with_first_commit();
    let mut store =
        WalStepCommitStore::recover(medium.interrupting_after(stop)).expect("recovered");
    let (draft, descriptor) = second_parts(&receipt);
    let outcome = StepCommitCoordinator::new().commit(&mut store, draft, descriptor);
    // The restart sees the medium as it was left, and nothing about how it got there.
    let restarted = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    let head = restarted
        .request_record(request())
        .expect("a record")
        .head()
        .map(crate::verify::HeadRecord::commit);
    // Whatever the head is, the outbox is the outbox of the commits that are actually there.
    let outbox = restarted.committed_outbox(request()).expect("an outbox");
    let expected = match head {
        Some(id) if id.get() == 2 => 2,
        _ => 1,
    };
    assert_eq!(
        outbox.len(),
        expected,
        "an interruption after {stop} operations left {} outbox records under head {head:?}",
        outbox.len()
    );
    assert!(
        outcome.is_err() || head.map(StepCommitId::get) == Some(2),
        "the commit reported success and the head did not move"
    );
    head
}

/// The index of the first operation whose label matches, from the whole sequence.
fn operation_index(labels: &[String], predicate: impl Fn(&str) -> bool) -> usize {
    labels
        .iter()
        .position(|label| predicate(label))
        .unwrap_or_else(|| panic!("no operation matched in {labels:?}"))
}

#[test]
fn interrupt_after_recovery_payloads_leaves_head_unchanged() {
    let labels = commit_operations();
    // Right after the recovery payload is on the medium, before its barrier.
    let stop = operation_index(&labels, |label| label.starts_with("write recovery-")) + 1;
    assert_eq!(
        head_after_interruption(stop),
        Some(StepCommitId::new(1).expect("a commit id"))
    );
}

#[test]
fn interrupt_between_state_publications_leaves_head_unchanged() {
    let labels = commit_operations();
    let first = operation_index(&labels, |label| label.starts_with("write version-"));
    // The commit publishes two states, so there is a point between them.
    assert!(
        labels
            .iter()
            .filter(|label| label.starts_with("write version-"))
            .count()
            >= 2,
        "the harness step publishes fewer than two states: {labels:?}"
    );
    assert_eq!(
        head_after_interruption(first + 1),
        Some(StepCommitId::new(1).expect("a commit id"))
    );
}

#[test]
fn interrupt_between_publication_and_outbox_leaves_head_unchanged() {
    let labels = commit_operations();
    let outbox = operation_index(&labels, |label| label.starts_with("write outbox-"));
    assert_eq!(
        head_after_interruption(outbox),
        Some(StepCommitId::new(1).expect("a commit id"))
    );
    // And the outbox record written but not committed is invisible, which the assertion inside
    // `head_after_interruption` checks for every point.
}

#[test]
fn interrupt_before_fsync_leaves_head_unchanged() {
    let labels = commit_operations();
    let publish = operation_index(&labels, |label| label.starts_with("publish head-"));
    // Interrupting *at* the head installation: the head is still the old one.
    assert_eq!(
        head_after_interruption(publish),
        Some(StepCommitId::new(1).expect("a commit id"))
    );
    // Interrupting after it but before the barrier that makes it durable: the head is the new one,
    // whole. Either answer is legal; a mixture is not, and that is what the outbox assertion in
    // `head_after_interruption` rules out.
    assert_eq!(
        head_after_interruption(publish + 1),
        Some(StepCommitId::new(2).expect("a commit id"))
    );
}

#[test]
fn every_interruption_point_leaves_one_head_or_the_other() {
    let labels = commit_operations();
    let mut old = 0;
    let mut new = 0;
    for stop in 0..=labels.len() {
        match head_after_interruption(stop) {
            Some(id) if id.get() == 1 => old += 1,
            Some(id) if id.get() == 2 => new += 1,
            other => panic!("an interruption after {stop} operations left head {other:?}"),
        }
    }
    // Both answers occur, so the sweep is not passing because everything failed early.
    assert!(old > 0 && new > 0, "old={old} new={new}");
    assert_eq!(old + new, labels.len() + 1);
}

// ---- recovery ------------------------------------------------------------------------------------

#[test]
fn recovery_reconstructs_longest_valid_chain() {
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let mut anchor = genesis_anchor();
    let mut receipts = Vec::new();
    for step in 1..=3_u64 {
        let builder = StepBuilder::new(step, step, anchor.clone()).emitting(step, "text");
        store.record_intent(builder.intent()).expect("recorded");
        let (mut draft, descriptor) = builder.parts();
        draft.durability = StepDurabilityClass::DurableLocal;
        let receipt = StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .expect("committed");
        anchor = receipt.anchor().clone();
        receipts.push(receipt);
    }
    assert_eq!(store.chain(request()).expect("a chain").len(), 3);

    // A restart with the medium intact returns all three, and the durability class comes back from
    // the record rather than from which files are there.
    let intact = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(intact.chain(request()).expect("a chain").len(), 3);
    assert_eq!(
        intact
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal
    );
    assert_eq!(
        intact.committed_outbox(request()).expect("an outbox").len(),
        3
    );

    // A tail whose body changed on the medium is dropped, and everything before it stays.
    let mut damaged = store.medium().restarted();
    let name = format!("commit-{}-3", request().get());
    let mut body = damaged
        .read(&name)
        .expect("a read")
        .expect("the third commit is there");
    let last = body.len() - 1;
    body[last] ^= 0x01;
    damaged.write(&name, &body).expect("overwritten");
    let recovered = WalStepCommitStore::recover(damaged).expect("recovered");
    assert_eq!(
        recovered.chain(request()).expect("a chain"),
        vec![
            StepCommitId::new(1).expect("a commit id"),
            StepCommitId::new(2).expect("a commit id")
        ]
    );
    assert_eq!(
        recovered
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .commit(),
        StepCommitId::new(2).expect("a commit id")
    );
    // The outbox stops with the chain: the third step's record is not behind a commit any more.
    assert_eq!(
        recovered
            .committed_outbox(request())
            .expect("an outbox")
            .len(),
        2
    );

    // A tail whose body is gone entirely is dropped the same way.
    let mut missing = store.medium().restarted();
    missing.remove(&name).expect("removed");
    let recovered = WalStepCommitStore::recover(missing).expect("recovered");
    assert_eq!(recovered.chain(request()).expect("a chain").len(), 2);
}

#[test]
fn orphan_preparation_is_released_idempotently() {
    let (medium, receipt) = durable_with_first_commit();
    // Interrupt before the commit point, so the preparation owns payloads nothing adopted.
    let labels = commit_operations();
    let publish = operation_index(&labels, |label| label.starts_with("publish head-"));
    let mut store =
        WalStepCommitStore::recover(medium.interrupting_after(publish)).expect("recovered");
    let (draft, descriptor) = second_parts(&receipt);
    assert!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .is_err(),
        "the interrupted commit reported success"
    );

    // The collector that runs is a **new process** over the medium the dead one left. That is the
    // case the sentence is about — a preparation that never committed, collected after a restart —
    // and it is only reachable because the provisional set is written to the medium and replayed
    // out of it. Before this card's second pass, a restart found an empty set and freed nothing.
    let orphaned = format!("recovery-{}-2-{}", request().get(), state().get());
    let mut collector = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert!(
        collector
            .medium()
            .read(&orphaned)
            .expect("a read")
            .is_some(),
        "the interrupted preparation left no payload to collect"
    );

    let orphan = StepCommitId::new(2).expect("a commit id");
    let first = collector.release_orphans(orphan).expect("released");
    assert!(
        first > 0,
        "a restarted collector found nothing the dead preparation owned"
    );
    // Freed, not flagged: the name is gone from the medium.
    assert!(
        collector
            .medium()
            .read(&orphaned)
            .expect("a read")
            .is_none(),
        "the orphaned payload is still on the medium"
    );

    // Running it twice frees nothing the second time, because the first left a tombstone — and the
    // tombstone survives a second restart, which is what makes a crashed collector safe to rerun.
    let second = collector.release_orphans(orphan).expect("released");
    assert_eq!(second, 0);
    let mut again = WalStepCommitStore::recover(collector.medium().restarted()).expect("recovered");
    assert_eq!(again.release_orphans(orphan).expect("released"), 0);

    // A payload a commit did adopt is not this collector's to free. The first commit's recovery
    // payload is still there after every run.
    assert_eq!(
        again.chain(request()).expect("a chain"),
        vec![StepCommitId::new(1).expect("a commit id")]
    );
    let committed = again
        .medium()
        .read(&format!("recovery-{}-1-{}", request().get(), state().get()))
        .expect("a read");
    assert!(
        committed.is_some(),
        "the committed step's recovery payload was collected"
    );
}

#[test]
fn the_commit_sequence_is_the_declared_order() {
    // The fault points are named, in order, and the commit point is where the head is installed.
    let names: Vec<&str> = CommitStep::SEQUENCE
        .iter()
        .map(|step| step.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "write recovery payloads",
            "register provisional",
            "recovery barrier",
            "write orphan refs",
            "write state version",
            "publication barrier",
            "write outbox",
            "write commit",
            "commit barrier",
            "publish head",
            "head barrier",
            "clear orphan refs",
        ]
    );
    let committed: Vec<&str> = CommitStep::SEQUENCE
        .iter()
        .filter(|step| step.is_committed())
        .map(|step| step.as_str())
        .collect();
    assert_eq!(
        committed,
        vec!["publish head", "head barrier", "clear orphan refs"]
    );

    // And the sequence the store actually writes is that order, with one state-version write per
    // publication. A step added to the enum and not to the store fails here.
    let labels = commit_operations();
    let prefixes: Vec<&str> = labels
        .iter()
        .map(|label| {
            label
                .split(['-', ' '])
                .take(2)
                .collect::<Vec<_>>()
                .join(" ")
                .leak() as &str
        })
        .collect();
    assert_eq!(
        prefixes,
        vec![
            "write recovery",
            "write recovery",
            "write requests",
            "barrier",
            "write orphans",
            "write version",
            "write version",
            "barrier",
            "write outbox",
            "write commit",
            "barrier",
            "publish head",
            "barrier",
            "remove orphans",
        ]
    );
}

// ---- TF-P02-018 realised here: spending the token -----------------------------------------------

/// The in-memory store refuses every class that would outlive it.
///
/// This is what carries the argument for `ProcessLocalConsumptionJournal`. A consumption record has
/// to be exactly as durable as the commit it authorises, and `AuthoritativeStore::StepCommitStore`
/// requires a journal without being able to say *how* durable — it is a per-kind constant in
/// `tenta-security` and cannot depend on a request's `StepDurabilityClass`. What closes the gap is
/// this refusal: an in-memory step commit store cannot hold a class that survives process loss, so
/// a process-local consumption under it can never sit beneath a durable commit.
///
/// If this test ever stops refusing, `InMemoryStepCommitStore::ephemeral` is unsound and the two
/// serving runtimes that call it are the first things to look at.
#[test]
fn an_in_memory_store_refuses_every_class_that_outlives_it() {
    for class in [
        StepDurabilityClass::DurableLocal,
        StepDurabilityClass::DurableReplicated,
    ] {
        assert!(class.survives_process_loss());
        let mut store = InMemoryStepCommitStore::ephemeral();
        assert_eq!(
            store.open_request(request(), class, hash("genesis")),
            Err(StepCommitRefusal::StoreCannotHoldClass {
                store: "an in-memory store",
                class,
            }),
            "an in-memory store admitted {class}"
        );
    }
    // And the one class it does hold, it holds.
    let mut store = InMemoryStepCommitStore::ephemeral();
    store
        .open_request(request(), StepDurabilityClass::Ephemeral, hash("genesis"))
        .expect("the ephemeral class");
}

/// A consumption written through a real medium is there after the store is reopened.
///
/// `ConsumptionJournal::append` promises the record survives the loss of the process, and this is
/// that promise taken literally: the token is spent through a `FileConsumptionJournal`, a **second**
/// `OperationStore` is built over the same path — which is what a restart does, nothing is carried
/// over in memory — and the intent the consumption wrote is read back from it. Nothing in the
/// process answers; the file does.
#[test]
fn a_consumption_survives_a_reopen_of_its_journal() {
    use tenta_security::{AuthoritativeStore, FileConsumptionJournal, OperationStore};

    let path = std::env::temp_dir().join(format!(
        "tenta-request-runtime-consumption-{}.journal",
        std::process::id()
    ));
    let _ignored = std::fs::remove_file(&path);

    let authority = machine();
    let mut consumption = AdmissionConsumption::over(
        std::sync::Arc::clone(&authority),
        Box::new(FileConsumptionJournal::at(&path)),
    )
    .expect("a consumption over a file journal");
    let token = admission_from(&authority, 7);
    let admission_id = token.id().get();
    let spent = consumption
        .consume(token, &test_clock())
        .expect("a spent token");
    assert_eq!(spent.work(), admission_id);
    let identity = spent.identity();

    // The restart. Nothing of the store above reaches this one.
    let reopened = OperationStore::journaled(
        AuthoritativeStore::StepCommitStore,
        Box::new(FileConsumptionJournal::at(&path)),
    )
    .expect("a store reopened over the same journal");
    assert!(
        reopened.was_consumed(&identity),
        "the consumption did not survive the reopen"
    );
    let intent = reopened.intent(&identity).expect("the intent it wrote");
    assert_eq!(intent.operation(), spent.operation());
    assert_eq!(intent.payload_hash(), spent.payload_hash());
    assert_eq!(spent.authority_domain_id(), intent.authority_domain_id());
    assert_eq!(
        intent.subject(),
        tenta_security::AdmissionSubject::Request {
            request: request(),
            tenant: TenantId::new(7).expect("a tenant"),
            security_context: context(),
        }
    );

    let _ignored = std::fs::remove_file(&path);
}

/// The commit's canonical bytes include every field of the consumed admission identity.
///
/// The expected sequence is written from a live token and compared with the consumed record, so a
/// field that changed source, order or width would fail here rather than silently move every commit
/// fingerprint in the tree.
#[test]
fn a_commit_encodes_the_complete_admission_identity() {
    let token = admission(7);

    let mut expected = crate::canonical::CanonicalWriter::new();
    expected.text("admission-binding");
    expected.digest(token.authority_domain_id().as_content_hash());
    expected.u64(token.id().get());
    expected.u32(token.operation().code());
    expected.digest(token.payload_hash());
    expected.u64(token.expires_at().seconds());
    expected.u64(token.linearization_index().get());
    let expected = expected
        .hash(crate::canonical::schema("admission-encoding-check", 1).expect("a schema"))
        .expect("a digest");

    let mut actual = crate::canonical::CanonicalWriter::new();
    crate::commit::write_admission(&ConsumedAdmission::of(&token), &mut actual);
    let actual = actual
        .hash(crate::canonical::schema("admission-encoding-check", 1).expect("a schema"))
        .expect("a digest");

    assert_eq!(
        actual, expected,
        "the admission's canonical encoding moved when the token stopped being carried"
    );
}

// ---- TF-P02-017: the submission intent ----------------------------------------------------------

use crate::submission::{
    AllocationKey, AllocationState, AttemptKey, IntentState, LeaseReleaseEvidence, NoDispatchProof,
    ResolvedStateSnapshot, ResolverStep, StatePrecondition, SubmissionJournal,
};
use tenta_core_types::{BindingGeneration, TenantId};
use tenta_executor::identity::{StateReadLeaseId, SubmissionIntentId};

fn attempt_key() -> AttemptKey {
    AttemptKey::seal(
        request(),
        StepId::new(1).expect("a step"),
        TenantId::new(7).expect("a tenant"),
        context(),
        PlanEpoch::from_raw(1),
        BindingGeneration::from_raw(1),
        hash("payload"),
        hash("claims"),
    )
    .expect("a key")
}

fn precondition(state_raw: u64) -> StatePrecondition {
    StatePrecondition::new(
        StateId::new(state_raw).expect("a state"),
        StateVersion::from_raw(1),
        WriterEpoch::from_raw(1),
        hash("anchor"),
        hash("fingerprint"),
        lineage(),
        contract_id(),
        hash("encoding-map"),
        RepresentationGeneration::initial(),
        hash("replica-set"),
    )
}

fn publication_intent() -> SubmissionIntent {
    SubmissionIntent::record(
        request(),
        StepId::new(1).expect("a step"),
        PlanEpoch::from_raw(1),
        vec![contract(StateVersion::from_raw(1))],
    )
    .expect("an intent")
}

/// The whole resolution, over a journal that may stop part way.
fn resolve<S: tenta_state::tiering::persistent::BlockStore>(
    journal: &mut SubmissionJournal<S>,
) -> StepCommitResult<SubmissionIntentId> {
    let authority = machine();
    let mut consumption = consumption(&authority);
    let preconditions = vec![precondition(11), precondition(12)];
    let intent = journal.open(
        attempt_key(),
        publication_intent(),
        preconditions.clone(),
        admission_from(&authority, 7),
        &mut consumption,
        &test_clock(),
    )?;
    let mut pins = Vec::new();
    for (ordinal, precondition) in preconditions.iter().enumerate() {
        let key = AllocationKey::seal(intent, ordinal as u32, precondition.requirement_hash()?)?;
        journal.record_allocation(key.clone())?;
        let lease = StateReadLeaseId::new(ordinal as u64 + 1)
            .map_err(|_| StepCommitRefusal::SequenceExhausted)?;
        journal.record_allocated(&key, lease)?;
        pins.push((precondition.state(), lease));
    }
    let snapshot = ResolvedStateSnapshot::seal(&preconditions, pins)?;
    journal.publish_prepared(intent, snapshot)?;
    Ok(intent)
}

#[test]
fn submission_intent_resolving_is_durable_before_resolve() {
    // The first write is the intent record, and it carries the whole attempt key, the publication
    // contracts and the consumed admission — before anything is resolved.
    let authority = machine();
    let mut consumption = consumption(&authority);
    let mut journal = SubmissionJournal::new().interrupting_after(1);
    let preconditions = vec![precondition(11)];
    let token = admission_from(&authority, 7);
    let admission_id = token.id().get();
    let intent = journal
        .open(
            attempt_key(),
            publication_intent(),
            preconditions,
            token,
            &mut consumption,
            &test_clock(),
        )
        .expect("the record is written first");
    let record = journal.record(intent).expect("a record");
    assert_eq!(record.state(), IntentState::Resolving);
    assert_eq!(record.key(), &attempt_key());
    // The consumed admission is the real one `TF-P02-018` mints, by its work identifier and the
    // canonical hash of the body it was granted for — not a counter that resembles one.
    assert_eq!(
        record.admission().work(),
        admission_id,
        "the record names the admission that was consumed"
    );
    assert_eq!(record.admission().payload_hash(), &hash("payload-7"));
    assert!(record.admission().authorization_log_index().get() > 0);
    let restarted = SubmissionJournal::recover(journal.medium().restarted())
        .expect("the resolving record survives reopen");
    let reopened_record = restarted
        .record(intent)
        .expect("the reopened resolving record");
    assert_eq!(
        reopened_record.admission().authority_domain_id(),
        record.admission().authority_domain_id()
    );
    assert_eq!(
        reopened_record.admission().authorization_log_index(),
        record.admission().authorization_log_index()
    );
    assert_eq!(record.expected_state_publications().len(), 1);
    assert!(record.snapshot().is_none());

    // And it really was consumed, in the authoritative store rather than in a map beside it: the
    // intent the consumption wrote is on file under the same identity, and the token's own ledger
    // does not list it as abandoned.
    assert!(
        consumption.was_consumed(&record.admission().identity()),
        "the token was recorded as spent"
    );
    // Empty, not merely "does not contain this one". This test mints exactly one token, so the
    // two are the same sentence here — and the weaker one would go on passing if a second token
    // were ever minted and dropped on this path.
    let abandoned = authority.abandoned_admissions();
    assert!(
        abandoned.is_empty(),
        "tokens issued and never spent: {abandoned:?}"
    );

    // And it cannot be offered a second time, because there is nothing left to offer: `open` takes
    // the `AdmissionBinding` **by value** and hands it to the consumption, which moves it into
    // `OperationStore::consume`. Until 2026-08-25 this took `&AdmissionBinding`, and the shared
    // reference is exactly why a second one-shot registry had to exist here to catch the second
    // presentation. The signature is what removes it, so the signature is what is asserted:
    let source = include_str!("submission.rs");
    assert!(
        source.contains(
            "        admission: AdmissionBinding,\n        consumption: &mut AdmissionConsumption,"
        ),
        "SubmissionJournal::open takes the token by value"
    );
    assert!(
        !source.contains("consumed: BTreeMap<u64, SubmissionIntentId>"),
        "the journal kept a second one-shot registry beside the authoritative store"
    );

    // And nothing resolves past the interruption: the next write is refused.
    let key = AllocationKey::seal(intent, 0, hash("requirement")).expect("a key");
    assert!(matches!(
        journal.record_allocation(key),
        Err(StepCommitRefusal::JournalInterrupted { .. })
    ));
}

#[test]
fn prepared_is_never_visible_partially() {
    // How many writes a whole resolution takes, so every point is covered.
    let mut counted = SubmissionJournal::new();
    let intent = resolve(&mut counted).expect("a resolution");
    let writes = counted.writes();
    assert!(
        writes >= 4,
        "a resolution of two states takes {writes} writes"
    );

    for stop in 0..=writes {
        let mut journal = SubmissionJournal::new().interrupting_after(stop);
        let outcome = resolve(&mut journal);
        // What a restart sees: a journal replayed from the records the medium actually holds,
        // with nothing of this process carried across.
        let restarted = SubmissionJournal::recover(journal.medium().restarted())
            .expect("a journal replayed from the medium");
        match restarted.record(intent) {
            Err(StepCommitRefusal::UnknownIntent { .. }) => {
                assert!(outcome.is_err(), "no record and the resolution succeeded");
            }
            Ok(record) => match record.state() {
                IntentState::Resolving => {
                    // Never a partial snapshot: while resolving there is none at all.
                    assert!(
                        record.snapshot().is_none(),
                        "an interruption after {stop} writes left a snapshot under Resolving"
                    );
                }
                IntentState::Prepared => {
                    let snapshot = record
                        .snapshot()
                        .expect("Prepared without a snapshot is not reachable");
                    // And the snapshot is whole: a pin for every precondition.
                    assert_eq!(
                        snapshot.pins().len(),
                        record.preconditions().len(),
                        "an interruption after {stop} writes left a partial snapshot"
                    );
                    assert!(outcome.is_ok());
                }
                other => panic!("an interruption after {stop} writes left {other}"),
            },
            Err(other) => panic!("an interruption after {stop} writes: {other}"),
        }
    }
}

/// Settles an attempt that [`resolve`] prepared: the device answered and its pins were released on that.
fn settle<S: tenta_state::tiering::persistent::BlockStore>(
    journal: &mut SubmissionJournal<S>,
    intent: SubmissionIntentId,
) {
    for state in [IntentState::Dispatched, IntentState::Running] {
        journal.advance(intent, state).expect("the device's answer");
    }
    journal
        .release_pins(intent, LeaseReleaseEvidence::Completion)
        .expect("the pins go on a completion");
}

/// The settled attempts before the newest go, with their allocations; an unsettled one stays and keeps what lies behind it.
/// The key of an attempt that was let go makes no second lease.
#[test]
fn settled_attempts_go_and_an_unsettled_one_stays() {
    let mut journal = SubmissionJournal::new();
    let attempts: Vec<_> = (0..4)
        .map(|_| resolve(&mut journal).expect("a resolution"))
        .collect();
    assert_eq!(journal.collect_settled().expect("nothing is settled"), 0);
    for settled in [0, 1, 3] {
        settle(&mut journal, attempts[settled]);
    }
    assert_eq!(journal.collect_settled().expect("two go"), 2);
    assert_eq!(journal.collect_settled().expect("no more go"), 0);
    for gone in [0, 1] {
        assert!(matches!(
            journal.record(attempts[gone]),
            Err(StepCommitRefusal::UnknownIntent { .. })
        ));
        assert!(journal.allocations_of(attempts[gone]).is_empty());
        let key = AllocationKey::seal(attempts[gone], 0, hash("requirement")).expect("a key");
        assert!(matches!(
            journal.record_allocation(key),
            Err(StepCommitRefusal::UnknownIntent { .. })
        ));
    }
    assert_eq!(journal.unresolved(), vec![attempts[2]]);
    // the last one is settled too, and it stays as the newest
    settle(&mut journal, attempts[2]);
    assert_eq!(journal.collect_settled().expect("one goes"), 1);
    assert_eq!(journal.held().1, 1);
    let next = resolve(&mut journal).expect("a resolution behind the collection");
    assert_eq!(
        next.get(),
        attempts[3].get() + 1,
        "an identity is never used again"
    );
}

/// **A process that dies inside a collection loses nothing that was not settled**: whatever operation the medium stops at,
/// the reopened journal holds every attempt from the unsettled one on, as it was, and its position.
///
/// **Mutation.** Remove the records before the head is written: the reopened journal is empty and this fails.
#[test]
fn a_crash_inside_a_collection_keeps_every_unsettled_attempt() {
    use tenta_state::tiering::persistent::RecordingStore;
    let build = |medium: RecordingStore| {
        let mut journal = SubmissionJournal::over(medium);
        let attempts: Vec<_> = (0..3)
            .map(|_| resolve(&mut journal).expect("a resolution"))
            .collect();
        settle(&mut journal, attempts[0]);
        settle(&mut journal, attempts[1]);
        (journal, attempts)
    };
    let (mut whole, _) = build(RecordingStore::new());
    let before = whole.medium().operations().len();
    assert_eq!(whole.collect_settled().expect("a collection"), 2);
    let after = whole.medium().operations().len();
    assert!(after > before + 2, "a head, a barrier and the records");
    for stop in before..=after {
        let (mut journal, attempts) = build(RecordingStore::new().interrupting_after(stop));
        assert_eq!(journal.collect_settled().is_ok(), stop == after, "{stop}");
        let reopened = SubmissionJournal::recover(journal.medium().restarted())
            .expect("a journal replayed from the medium");
        assert_eq!(reopened.position(), journal.position(), "{stop}");
        assert_eq!(reopened.unresolved(), vec![attempts[2]], "{stop}");
        assert_eq!(
            reopened.record(attempts[2]).expect("the unsettled attempt"),
            journal.record(attempts[2]).expect("the unsettled attempt"),
            "{stop}"
        );
    }
}

#[test]
fn intent_state_machine_rejects_skipped_and_reversed_states() {
    // Every ordered pair against the one table.
    let mut legal = Vec::new();
    for from in IntentState::ALL {
        for to in IntentState::ALL {
            if from.may_move_to(*to) {
                legal.push((from.as_str(), to.as_str()));
            }
        }
    }
    assert_eq!(
        legal,
        vec![
            ("resolving", "prepared"),
            ("resolving", "terminal"),
            ("prepared", "dispatched"),
            ("prepared", "terminal"),
            ("dispatched", "running"),
            // Chapter 22, in as many words: "`Dispatched → Terminal` po terminal query". Without
            // it the only route for a definitively answered dispatched attempt ran through
            // `Ambiguous`, and an ambiguous attempt is refused every pin release.
            ("dispatched", "terminal"),
            ("dispatched", "ambiguous"),
            ("running", "terminal"),
            ("running", "ambiguous"),
            ("ambiguous", "terminal"),
        ]
    );
    // Nothing leaves terminal, and nothing is its own successor.
    for state in IntentState::ALL {
        assert!(!IntentState::Terminal.may_move_to(*state));
        assert!(!state.may_move_to(*state));
    }

    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");

    // `Running` without a durable `Dispatched`. Its absence is the proof no authorised call was
    // made, so skipping it is the one thing that must not work.
    assert_eq!(
        journal.advance(intent, IntentState::Running),
        Err(StepCommitRefusal::IllegalIntentTransition {
            intent: intent.get(),
            from: IntentState::Prepared,
            to: IntentState::Running,
        })
    );
    journal
        .advance(intent, IntentState::Dispatched)
        .expect("dispatched is durable");
    journal
        .advance(intent, IntentState::Running)
        .expect("and now running");
    journal
        .advance(intent, IntentState::Terminal)
        .expect("and finished");

    // A terminal state does not walk back.
    for state in IntentState::ALL {
        assert!(matches!(
            journal.advance(intent, *state),
            Err(StepCommitRefusal::IllegalIntentTransition { .. })
        ));
    }

    // And `Prepared` is reachable only through the write that carries the snapshot.
    let authority = machine();
    let mut consumption = consumption(&authority);
    let mut other = SubmissionJournal::new();
    let fresh = other
        .open(
            attempt_key(),
            publication_intent(),
            Vec::new(),
            admission_from(&authority, 9),
            &mut consumption,
            &test_clock(),
        )
        .expect("an attempt");
    assert_eq!(
        other.advance(fresh, IntentState::Prepared),
        Err(StepCommitRefusal::PreparedWithoutSnapshot {
            intent: fresh.get(),
        })
    );
}

#[test]
fn allocation_key_lookup_is_idempotent_and_collision_checked() {
    let authority = machine();
    let mut consumption = consumption(&authority);
    let mut journal = SubmissionJournal::new();
    let preconditions = vec![precondition(11)];
    let intent = journal
        .open(
            attempt_key(),
            publication_intent(),
            preconditions.clone(),
            admission_from(&authority, 7),
            &mut consumption,
            &test_clock(),
        )
        .expect("an attempt");
    let requirement = preconditions[0].requirement_hash().expect("a requirement");
    let key = AllocationKey::seal(intent, 0, requirement.clone()).expect("a key");

    let first = journal.record_allocation(key.clone()).expect("recorded");
    assert_eq!(first.state(), AllocationState::Recorded);
    let writes = journal.writes();

    // The same key again finds its own entry rather than making a second allocation. That is what
    // makes a crash between the record and the allocator survivable.
    let second = journal
        .record_allocation(key.clone())
        .expect("recorded again");
    assert_eq!(second, first);
    assert_eq!(journal.writes(), writes, "the retry wrote a second record");

    // A key whose hash matches nothing else but whose fields differ is a collision, and the fields
    // are what decide.
    let other = AllocationKey::seal(intent, 0, hash("another requirement")).expect("a key");
    assert_ne!(other.canonical_hash(), key.canonical_hash());
    assert!(!other.same_as(&key));
    assert_eq!(
        journal.record_allocation(other).map(|_| ()),
        Err(StepCommitRefusal::AllocationKeyCollision {
            intent: intent.get(),
            ordinal: 0,
        })
    );

    // The lease goes on file, and putting the same one on twice is idempotent.
    let lease = StateReadLeaseId::new(1).expect("a lease");
    journal.record_allocated(&key, lease).expect("allocated");
    let writes = journal.writes();
    journal.record_allocated(&key, lease).expect("again");
    assert_eq!(journal.writes(), writes);
    assert_eq!(
        journal.allocation(intent, 0).expect("a record").lease(),
        Some(lease)
    );
}

#[test]
fn orphan_allocation_requires_no_dispatch_proof_then_tombstones() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");

    // A proof about another attempt is not a proof about this one.
    let foreign = NoDispatchProof::new(hash("another attempt"), 1);
    assert_eq!(
        journal.begin_release(intent, &foreign).map(|_| ()),
        Err(StepCommitRefusal::NoDispatchProofForAnotherAttempt {
            intent: intent.get(),
        })
    );

    // The position is the journal's own linearisation point, read at the moment the proof is taken.
    // A number picked out of the air would be compared against nothing.
    let proof = NoDispatchProof::new(attempt_key().canonical_hash().clone(), journal.position());
    assert_eq!(journal.begin_release(intent, &proof).expect("released"), 2);
    // Rerunnable: the second call moves nothing and refuses nothing.
    assert_eq!(journal.begin_release(intent, &proof).expect("again"), 0);

    // The released state is refused while any entry lacks a tombstone.
    assert_eq!(
        journal.finish_release(intent),
        Err(StepCommitRefusal::AllocationWithoutTombstone {
            intent: intent.get(),
            ordinal: 0,
        })
    );
    journal
        .tombstone(intent, 0, LeaseReleaseEvidence::Completion)
        .expect("a tombstone");
    assert_eq!(
        journal.finish_release(intent),
        Err(StepCommitRefusal::AllocationWithoutTombstone {
            intent: intent.get(),
            ordinal: 1,
        })
    );
    // Writing the same tombstone again is what a rerun of a crashed collector does.
    journal
        .tombstone(intent, 0, LeaseReleaseEvidence::Completion)
        .expect("again");
    journal
        .tombstone(intent, 1, LeaseReleaseEvidence::ConfirmedFence)
        .expect("a tombstone");
    journal.finish_release(intent).expect("the whole set");

    for ordinal in 0..2 {
        let record = journal.allocation(intent, ordinal).expect("a record");
        assert_eq!(record.state(), AllocationState::Released);
        assert!(record.has_tombstone());
    }
    assert_eq!(
        journal.record(intent).expect("a record").state(),
        IntentState::Terminal
    );
    // And neither releasing nor released goes back onto the preparation path.
    assert!(!AllocationState::Releasing.may_move_to(AllocationState::Allocated));
    assert!(!AllocationState::Released.may_move_to(AllocationState::Allocated));
    assert!(!AllocationState::Released.may_move_to(AllocationState::Recorded));
}

#[test]
fn state_read_lease_is_not_released_by_timeout_cancel_or_ambiguity() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    journal
        .advance(intent, IntentState::Dispatched)
        .expect("dispatched");
    journal
        .advance(intent, IntentState::Ambiguous)
        .expect("the backend did not say");

    // An ambiguous attempt may have been dispatched, so its allocations are not taken back.
    let proof = NoDispatchProof::new(attempt_key().canonical_hash().clone(), journal.position());
    assert_eq!(
        journal.begin_release(intent, &proof).map(|_| ()),
        Err(StepCommitRefusal::IntentMayHaveDispatched {
            intent: intent.get(),
            state: IntentState::Ambiguous,
        })
    );
    // The pins are still there.
    for ordinal in 0..2 {
        assert_eq!(
            journal
                .allocation(intent, ordinal)
                .expect("a record")
                .state(),
            AllocationState::Allocated
        );
    }

    // And there is no variant for a timeout, a cancellation, a crash or an ambiguous answer: the
    // four things that are evidence are the four that exist.
    assert_eq!(
        LeaseReleaseEvidence::ALL
            .iter()
            .map(|evidence| evidence.as_str())
            .collect::<Vec<_>>(),
        vec![
            "a terminal query",
            "a completion",
            "a confirmed fence",
            "a device reset"
        ]
    );
    let source: String = include_str!("submission.rs")
        .lines()
        .filter(|line| !line.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n");
    let start = source
        .find("pub enum LeaseReleaseEvidence {")
        .expect("the evidence");
    let end = source[start..].find('}').expect("its end") + start;
    for forbidden in ["Timeout", "Cancel", "Crash", "Ambiguous"] {
        assert!(
            !source[start..end].contains(forbidden),
            "{forbidden} is evidence"
        );
    }
}

#[test]
fn state_read_lease_released_on_each_evidence_kind() {
    for evidence in LeaseReleaseEvidence::ALL {
        let mut journal = SubmissionJournal::new();
        let intent = resolve(&mut journal).expect("a resolution");
        journal
            .advance(intent, IntentState::Dispatched)
            .expect("dispatched");
        journal
            .advance(intent, IntentState::Running)
            .expect("running");
        journal
            .advance(intent, IntentState::Terminal)
            .expect("finished");
        let released = journal
            .release_pins(intent, *evidence)
            .expect("the pins go on evidence");
        assert_eq!(
            released.len(),
            2,
            "{evidence} released {} pins",
            released.len()
        );
        // And the tombstone names *what* released it. A bare boolean could not tell an audit which
        // of the four facts justified letting the pin go, and every one of them would have looked
        // identical — which is what the evidence parameter being dropped meant in practice.
        for record in journal.allocations_of(intent) {
            assert_eq!(
                record.tombstone_evidence(),
                Some(*evidence),
                "the tombstone did not record the evidence that produced it"
            );
        }
        // The complete tombstone set is bound by one hash, and the hash covers the evidence: two
        // releases differing only in which fact retired the lease do not share one.
        let bound = journal
            .record(intent)
            .expect("a record")
            .tombstones_hash()
            .expect("the release finished")
            .clone();
        let mut other = SubmissionJournal::new();
        let second = resolve(&mut other).expect("a resolution");
        other
            .advance(second, IntentState::Dispatched)
            .expect("dispatched");
        other
            .advance(second, IntentState::Running)
            .expect("running");
        other
            .advance(second, IntentState::Terminal)
            .expect("finished");
        let contrast = if *evidence == LeaseReleaseEvidence::Completion {
            LeaseReleaseEvidence::DeviceReset
        } else {
            LeaseReleaseEvidence::Completion
        };
        other
            .release_pins(second, contrast)
            .expect("the pins go on evidence");
        assert_ne!(
            other
                .record(second)
                .expect("a record")
                .tombstones_hash()
                .expect("the release finished"),
            &bound,
            "two releases on different evidence share one tombstone hash"
        );
    }
}

/// A rerun offering different evidence is not the same collection.
#[test]
fn a_tombstone_is_idempotent_only_for_the_same_evidence() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    let proof = NoDispatchProof::new(attempt_key().canonical_hash().clone(), journal.position());
    journal
        .begin_release(intent, &proof)
        .expect("the release begins");
    journal
        .tombstone(intent, 0, LeaseReleaseEvidence::Completion)
        .expect("a tombstone");
    // A rerun with the same evidence is the same collection, and writes the same thing.
    journal
        .tombstone(intent, 0, LeaseReleaseEvidence::Completion)
        .expect("the same tombstone");
    // A rerun with different evidence is not, and rewriting would lose which fact released the pin.
    assert_eq!(
        journal.tombstone(intent, 0, LeaseReleaseEvidence::DeviceReset),
        Err(StepCommitRefusal::TombstoneEvidenceConflict {
            intent: intent.get(),
            ordinal: 0,
            recorded: LeaseReleaseEvidence::Completion,
            offered: LeaseReleaseEvidence::DeviceReset,
        })
    );
}

/// A proof read before a write that could have recorded a dispatch is not a proof.
#[test]
fn a_no_dispatch_proof_at_a_stale_position_is_refused() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    // Read at the position the journal was at *before* the resolution's writes.
    let stale = NoDispatchProof::new(attempt_key().canonical_hash().clone(), 0);
    let at = journal.position();
    assert_eq!(
        journal.begin_release(intent, &stale).map(|_| ()),
        Err(StepCommitRefusal::NoDispatchProofIsStale {
            intent: intent.get(),
            proof_position: 0,
            journal_position: at,
        })
    );
    // Nothing moved: the pins are exactly where they were.
    for record in journal.allocations_of(intent) {
        assert_eq!(record.state(), AllocationState::Allocated);
    }

    // A proof read at the journal's current position rules out everything up to it, and the release
    // records which proof authorised it.
    let fresh = NoDispatchProof::new(attempt_key().canonical_hash().clone(), at);
    journal
        .begin_release(intent, &fresh)
        .expect("the release begins");
    assert_eq!(
        journal
            .record(intent)
            .expect("a record")
            .release_proof()
            .expect("the proof is on file"),
        &fresh,
        "the release did not record the proof that authorised it"
    );
}

#[test]
fn the_resolver_sequence_is_the_declared_order() {
    let names: Vec<&str> = ResolverStep::SEQUENCE
        .iter()
        .map(|step| step.as_str())
        .collect();
    assert_eq!(
        names,
        vec![
            "journal resolving",
            "record allocation key",
            "record allocated lease",
            "publish prepared",
        ]
    );
    // A resolution of two states takes one intent write, two key writes, two lease writes and one
    // publication: six.
    let mut journal = SubmissionJournal::new();
    resolve(&mut journal).expect("a resolution");
    assert_eq!(journal.writes(), 6);
}

// ---------------------------------------------------------------------------
// Round 2: the rules the first pass stated and did not enforce
// ---------------------------------------------------------------------------

/// Both commit kinds anchor through one function, so the rule cannot drift between them.
#[test]
fn anchor_legality_is_one_rule_for_both_commit_kinds() {
    // The structural half. `apply_transition` calls the verifier's rule; it does not rebuild one.
    let source = include_str!("store.rs");
    let body = source
        .split_once("fn validate_transition(")
        .map(|(_, rest)| rest)
        .expect("validate_transition is in this file");
    let body = body
        .split_once("\n}\n")
        .map(|(body, _)| body)
        .expect("it has a body");
    assert!(
        body.contains("crate::verify::check_anchor_against_head("),
        "the transition path derives the anchor rule again instead of calling it"
    );
    assert!(
        !body.contains("StepCommitAnchor::Genesis {"),
        "the transition path still builds its own head anchor"
    );

    // The behavioural half: a transition whose `Previous` names the right commit with the wrong
    // hash is refused by the same named refusal a step commit gets, not by a coarser fallback.
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    let StepCommitAnchor::Previous { commit, .. } = receipt.anchor().clone() else {
        panic!("the head anchors as a previous commit");
    };
    let lying = StepCommitAnchor::Previous {
        commit,
        commit_hash: hash("a hash the head does not have"),
    };
    let checkpoint = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        hash("head"),
        hash("state root"),
        StepDurabilityClass::DurableLocal,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(90).expect("a commit id"),
        request(),
        lying,
        spent(90),
        DurabilityTransitionDirection::Downgrade {
            target: StepDurabilityClass::Ephemeral,
            consent: DurabilityDowngradeConsent::from_client(
                request(),
                "interactive",
                DurabilitySlaVersion::new(1).expect("an sla"),
                hash("client token"),
            ),
            sla: DurabilitySlaVersion::new(1).expect("an sla"),
            acknowledged_through: OutputAckCursor::BeforeFirst,
        },
    )
    .expect("a transition");
    assert_eq!(
        store.transition_durability(transition, None).map(|_| ()),
        Err(StepCommitRefusal::AnchorHashMismatch { commit })
    );

    // And an anchor naming another commit entirely gets the identifier-level refusal, which the
    // hand-rolled whole-struct comparison could never produce.
    let stranger = StepCommitAnchor::Previous {
        commit: StepCommitId::new(99).expect("a commit id"),
        commit_hash: hash("head"),
    };
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(91).expect("a commit id"),
        request(),
        stranger,
        spent(91),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableReplicated,
            full_checkpoint: address_of(&checkpoint).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store
            .transition_durability(transition, Some(&checkpoint))
            .map(|_| ()),
        Err(StepCommitRefusal::AnchorIsNotHead {
            expected: commit,
            found: StepCommitId::new(99).expect("a commit id"),
        })
    );
}

/// A safe point whose lists are a different length from the commit's is refused, always.
#[test]
fn safe_point_state_set_length_is_refused_even_with_no_state_to_name() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();

    // The exact case the conditional refusal let through: a commit that publishes nothing, whose
    // safe point nevertheless carries a lineage root. There is no state to name, so a refusal that
    // needed one was skipped, the zip iterated zero times, and the fingerprint agreed with itself.
    draft.expected_state_publications = Vec::new();
    draft.state_publications = Vec::new();
    draft.state_recovery = Vec::new();
    let lineages = vec![(state(), lineage())];
    draft.safe_point = CommittedSafePoint::new(
        request(),
        StepId::new(1).expect("a step"),
        StatefulWorkloadKind::Decode,
        Vec::new(),
        lineages.clone(),
        expected_fingerprint(&lineages).expect("a fingerprint"),
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor).expect("an address"),
    )
    .expect("a safe point");
    store
        .record_intent(
            SubmissionIntent::record(
                request(),
                StepId::new(1).expect("a step"),
                PlanEpoch::from_raw(1),
                Vec::new(),
            )
            .expect("an intent"),
        )
        .expect("recorded");
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::SafePointStateSetSizeMismatch {
            subject: "numerical lineages",
            expected: 0,
            found: 1,
        })
    );
    assert!(store.chain(request()).expect("a chain").is_empty());
}

/// A commit written under an epoch other than its durable intent's is refused.
#[test]
fn commit_plan_epoch_must_match_the_durable_intent() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    // The intent was resolved under epoch 1; the commit names 2.
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.plan_epoch = PlanEpoch::from_raw(2);
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::CommitPlanEpochDoesNotMatchIntent {
            request: request(),
            step: StepId::new(1).expect("a step"),
            intent: PlanEpoch::from_raw(1),
            commit: PlanEpoch::from_raw(2),
        })
    );
    assert!(store.chain(request()).expect("a chain").is_empty());
}

/// The store is the register of active representation roots, and maintenance moves them.
#[test]
fn maintenance_moves_the_active_representation_root() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (draft, head_descriptor) = builder.parts();
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, head_descriptor.clone())
        .expect("committed");

    // A workload commit publishes a version, and the root moves with it.
    let published = StateVersion::from_raw(2);
    let before = store
        .active_representation(request(), state().get())
        .expect("a lookup")
        .expect("a root")
        .clone();
    assert_eq!(before.version(), published);
    assert_eq!(before.writer_epoch(), WriterEpoch::from_raw(1));

    // A maintenance commit publishes no logical version and still moves the root: that is the whole
    // point of the register holding the numerical half as well as the logical one.
    let (draft, descriptor) = maintenance_parts(
        2,
        2,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        published,
    );
    StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("the maintenance commits");
    let after = store
        .active_representation(request(), state().get())
        .expect("a lookup")
        .expect("a root")
        .clone();
    assert_eq!(after.version(), published, "maintenance moved the version");
    assert!(
        after.generation() > before.generation(),
        "the representation generation did not move"
    );
}

/// A transition prepared against a source the store no longer holds active aborts.
#[test]
fn maintenance_against_a_stale_source_version_aborts() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (draft, head_descriptor) = builder.parts();
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, head_descriptor.clone())
        .expect("committed");

    // The head published version 2. A transition prepared against version 1 lost the source
    // compare-and-swap, and the rule is that the whole maintenance aborts rather than rebasing.
    let (draft, descriptor) = maintenance_parts_with_source(
        2,
        2,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        StateVersion::from_raw(2),
        StateVersion::from_raw(1),
    );
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::MaintenanceSourceNotActive {
            state: state(),
            expected: StateVersion::from_raw(1),
            active: Some(StateVersion::from_raw(2)),
        })
    );
    assert_eq!(store.chain(request()).expect("a chain").len(), 1);
}

/// Recovery dereferences a maintenance resume chain back to the last workload checkpoint.
#[test]
fn resume_chain_dereferences_to_the_last_workload_checkpoint() {
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, workload_descriptor) = builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, workload_descriptor.clone())
        .expect("committed");
    let workload_address = address_of(&workload_descriptor).expect("an address");

    // One maintenance commit on top, then a second on top of that. The head's own descriptor is a
    // maintenance one both times, and a resume that stopped there would restore no workload.
    let published = StateVersion::from_raw(2);
    let (mut draft, first) = maintenance_parts(
        2,
        2,
        &head,
        &workload_descriptor,
        head.anchor().clone(),
        published,
    );
    draft.durability = StepDurabilityClass::DurableLocal;
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, first.clone())
        .expect("the first maintenance");
    let (mut draft, second) =
        maintenance_parts(3, 3, &head, &first, head.anchor().clone(), published);
    draft.durability = StepDurabilityClass::DurableLocal;
    StepCommitCoordinator::new()
        .commit(&mut store, draft, second.clone())
        .expect("the second maintenance");

    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .resume_descriptor(),
        address_of(&second).expect("an address").hash(),
        "the head's own descriptor is the maintenance one"
    );
    assert_eq!(
        store
            .workload_resume_descriptor(request())
            .expect("a dereferenced chain"),
        *workload_address.hash(),
        "the chain did not dereference to the workload checkpoint"
    );

    // And it survives a restart, because the deferral edges are on the medium rather than in this
    // process. Before this pass the map was written and read by nothing.
    let reopened = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened
            .workload_resume_descriptor(request())
            .expect("a dereferenced chain"),
        *workload_address.hash()
    );
}

/// Recovery keeps only the longest chain whose links and payloads both check out.
#[test]
fn recovery_drops_a_link_whose_anchor_or_payload_does_not_check_out() {
    // A commit whose recovery payload is gone cannot be resumed from, so it is not a head.
    let (medium, receipt) = durable_with_first_commit();
    let mut store = WalStepCommitStore::recover(medium).expect("recovered");
    let (draft, descriptor) = second_parts(&receipt);
    StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    assert_eq!(store.chain(request()).expect("a chain").len(), 2);

    let mut without_payload = store.medium().restarted();
    without_payload
        .remove(&format!("recovery-{}-2-{}", request().get(), state().get()))
        .expect("removed");
    let recovered = WalStepCommitStore::recover(without_payload).expect("recovered");
    assert_eq!(
        recovered.chain(request()).expect("a chain").len(),
        1,
        "a commit whose recovery payload is gone was installed as the head"
    );

    // And a record whose anchor names something other than its predecessor is not a link. The
    // forged body is one the store itself produced — for the same commit identifier, anchored at
    // the genesis instead of at commit 1 — so it decodes and checksums cleanly and the anchor is
    // the only thing wrong with it. A test that hand-assembled the bytes would be a second encoder.
    let mut elsewhere = WalStepCommitStore::new(RecordingStore::new());
    elsewhere
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let genesis_second = StepBuilder::new(2, 2, genesis_anchor())
        .over_two_states()
        .emitting(1, "two");
    elsewhere
        .record_intent(genesis_second.intent())
        .expect("recorded");
    let (mut draft, descriptor) = genesis_second.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    StepCommitCoordinator::new()
        .commit(&mut elsewhere, draft, descriptor)
        .expect("committed");
    let forged = elsewhere
        .medium()
        .read(&format!("commit-{}-2", request().get()))
        .expect("a read")
        .expect("the record is there");

    let mut lying = store.medium().restarted();
    lying
        .write(&format!("commit-{}-2", request().get()), &forged)
        .expect("written");
    let recovered = WalStepCommitStore::recover(lying).expect("recovered");
    assert_eq!(
        recovered.chain(request()).expect("a chain").len(),
        1,
        "a record whose anchor lies was accepted as a chain link"
    );
}

/// The request index is checksummed like every other durable file this store writes.
#[test]
fn request_index_is_framed_with_a_checksum() {
    let (medium, _) = durable_with_first_commit();
    let mut corrupt = medium.restarted();
    let mut bytes = corrupt
        .read("requests")
        .expect("a read")
        .expect("the index is there");
    // One bit inside the body — the region that holds the class, the genesis digest and the
    // intents. Before this pass it was the one durable file with no integrity protection at all,
    // so a flipped byte in a genesis digest replayed as truth.
    let target = bytes.len() / 2;
    bytes[target] ^= 0x01;
    corrupt.write("requests", &bytes).expect("written");
    assert_eq!(
        WalStepCommitStore::recover(corrupt).map(|_| ()),
        Err(StepCommitRefusal::ChecksumMismatch),
        "a corrupt request index was replayed rather than escalated"
    );
}

/// The whole commit, interrupt and recover cycle, over a real filesystem.
///
/// Everything else in this file runs over `RecordingStore`, which is a `BTreeMap`: it proves the
/// **ordering** of the write-ahead sequence and nothing about a medium. `DurableLocal` is defined
/// as "acknowledged after the local WAL and its recovery payload are fsynced", and this is the one
/// test that exercises that definition — `FileBlockStore` opens real files, `sync_all`s them and
/// syncs the directory. The path is printed so the evidence can record which filesystem the run
/// was taken on, which is the card's own named risk.
#[test]
fn wal_over_a_real_filesystem_survives_a_reopen_and_a_torn_commit() {
    use std::fs;
    use tenta_state::tiering::persistent::FileBlockStore;

    // The card's named risk is `fsync` on WSL2 over `/mnt/d`, which is not where a default `cargo
    // test` run puts its scratch. `TENTA_WAL_TEST_DIR` is how an operator points this at that
    // filesystem; whichever it ran on, the medium's own description names the mount and the
    // evidence records it.
    let base =
        std::env::var("TENTA_WAL_TEST_DIR").map_or_else(|_| std::env::temp_dir(), Into::into);
    let root = base.join(format!(
        "tenta-request-runtime-wal-{}-{}",
        std::process::id(),
        request().get()
    ));
    let _ = fs::remove_dir_all(&root);
    let medium = FileBlockStore::open(&root).expect("a file-backed medium");
    let mut store = WalStepCommitStore::new(medium);
    eprintln!(
        "durable-local WAL test medium: {} at {}",
        store.description(),
        root.display()
    );
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let first = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "one");
    store.record_intent(first.intent()).expect("recorded");
    let (mut draft, descriptor) = first.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");

    // A snapshot of the directory as it stands after commit 1. This is what a crash *before* the
    // second commit's head install leaves behind, byte for byte.
    let after_first: Vec<(String, Vec<u8>)> = fs::read_dir(&root)
        .expect("a directory")
        .map(|entry| {
            let entry = entry.expect("an entry");
            let name = entry.file_name().to_string_lossy().into_owned();
            let bytes = fs::read(entry.path()).expect("a file");
            (name, bytes)
        })
        .collect();

    let second = second_step(&receipt);
    store.record_intent(second.intent()).expect("recorded");
    let (mut draft, descriptor) = second_parts(&receipt);
    draft.durability = StepDurabilityClass::DurableLocal;
    let _ = second;
    StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    drop(store);

    // Reopened from the filesystem, in a store that shares nothing with the one that wrote it.
    let reopened =
        WalStepCommitStore::recover(FileBlockStore::open(&root).expect("a file-backed medium"))
            .expect("recovered");
    assert_eq!(
        reopened.chain(request()).expect("a chain"),
        vec![
            StepCommitId::new(1).expect("a commit id"),
            StepCommitId::new(2).expect("a commit id"),
        ]
    );
    assert_eq!(
        reopened
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal,
        "the class came back from the record, not from which files are present"
    );
    assert_eq!(
        reopened
            .committed_outbox(request())
            .expect("an outbox")
            .len(),
        2
    );

    // The torn commit: the head file is put back to what it was after commit 1, which is exactly
    // what an interruption before `PublishHead` leaves. Everything the second commit wrote is still
    // on disk, and the head is the only thing that decides what is reachable.
    let head_name = format!("head-{}", request().get());
    let (_, before) = after_first
        .iter()
        .find(|(name, _)| *name == head_name)
        .expect("the head file existed after the first commit");
    fs::write(root.join(&head_name), before).expect("the head is rolled back");
    let torn =
        WalStepCommitStore::recover(FileBlockStore::open(&root).expect("a file-backed medium"))
            .expect("recovered");
    assert_eq!(
        torn.chain(request()).expect("a chain"),
        vec![StepCommitId::new(1).expect("a commit id")],
        "a commit whose head never installed was still reachable"
    );
    assert_eq!(
        torn.committed_outbox(request()).expect("an outbox").len(),
        1
    );

    // And a corrupt commit body on the real medium ends the chain rather than being guessed at.
    let mut bytes = fs::read(root.join(format!("commit-{}-1", request().get()))).expect("a record");
    let target = bytes.len() / 2;
    bytes[target] ^= 0x01;
    fs::write(root.join(format!("commit-{}-1", request().get())), &bytes).expect("corrupted");
    let corrupt =
        WalStepCommitStore::recover(FileBlockStore::open(&root).expect("a file-backed medium"))
            .expect("recovered");
    assert!(
        corrupt.chain(request()).expect("a chain").is_empty(),
        "a corrupt record on a real filesystem was accepted"
    );

    fs::remove_dir_all(&root).expect("the scratch directory is removed");
}

/// The hashed-field list of an allocation key is the struct's field list, checked structurally.
#[test]
fn allocation_key_hash_covers_every_field() {
    // `seal` writes the hashed fields by hand. This is the pair the campaign's third trap is about:
    // a field added to the struct and forgotten in `seal` would silently drop out of the hash and
    // break the collision resistance the card requires two paragraphs later. Reading the source is
    // how `tenta-plan` keeps the same kind of pair honest.
    let source = include_str!("submission.rs");
    let fields = struct_fields(source, "pub struct AllocationKey {");
    // The self-hash is the output, not an input.
    let hashed: Vec<&String> = fields
        .iter()
        .filter(|name| *name != "canonical_hash")
        .collect();
    assert_eq!(hashed.len(), 3, "the key's field list changed: {fields:?}");
    let body = source
        .split_once("    pub fn seal(\n        intent: SubmissionIntentId,")
        .map(|(_, rest)| rest)
        .expect("AllocationKey::seal is in this file");
    let body = body
        .split_once("        Ok(Self {")
        .map(|(body, _)| body)
        .expect("seal has a body");
    for field in hashed {
        assert!(
            body.contains(field.as_str()),
            "field {field} of AllocationKey is not written into its canonical hash"
        );
    }
}

/// The body of one function, read out of a module's own source.
///
/// The first `\n    }\n` after the signature, which is the closing brace of a method at one level
/// of indentation. It panics rather than returning an empty string: a header that stopped matching
/// would otherwise make every assertion over the body pass vacuously.
fn function_body<'source>(source: &'source str, header: &str) -> &'source str {
    let rest = source
        .split_once(header)
        .map(|(_, rest)| rest)
        .unwrap_or_else(|| panic!("{header} is not in this source"));
    let body = rest
        .split_once("\n    }\n")
        .map(|(body, _)| body)
        .unwrap_or_else(|| panic!("{header} has no body"));
    assert!(!body.trim().is_empty(), "{header} has an empty body");
    body
}

/// The field names a struct declares, read out of the module's own source.
fn struct_fields(source: &str, header: &str) -> Vec<String> {
    let body = source
        .split_once(header)
        .map(|(_, rest)| rest)
        .unwrap_or_else(|| panic!("{header} is not in this source"));
    let body = body
        .split_once("\n}\n")
        .map(|(body, _)| body)
        .expect("the struct has a body");
    body.lines()
        .map(str::trim)
        .filter(|line| {
            !line.is_empty()
                && !line.starts_with("///")
                && !line.starts_with("//")
                && !line.starts_with('#')
        })
        .filter_map(|line| line.split_once(':'))
        .map(|(name, _)| name.trim().to_owned())
        .collect()
}

/// Nothing is offered to a client that the request record does not account for as committed.
#[test]
fn emission_before_commit_is_refused() {
    // The structural half: the dispatch loop compares every delivery against the request record's
    // `committed_through` and refuses with `EmissionBeforeCommit`. Before this pass the variant was
    // declared, formatted and constructed nowhere — a refusal with no producer.
    let source = include_str!("dispatch.rs");
    let loop_body = function_body(
        source,
        "fn attempt<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(",
    );
    assert!(
        loop_body.contains("record.committed_through()")
            && loop_body.contains("EmissionBeforeCommit"),
        "the dispatch loop offers deliveries the request record does not account for"
    );
    // Both doors go through that one loop. A second loop with its own reading of the outbox is
    // exactly how the guard above would stop covering half the traffic without anything failing:
    // `stream` was added on 2026-08-25 and would have been that second loop if it had been written
    // as a copy.
    for door in [
        "pub fn dispatch<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(",
        "pub fn stream<S: StepCommitStore + ?Sized, T: OutputTransport + ?Sized>(",
    ] {
        let body = function_body(source, door);
        assert!(
            body.contains("self.attempt("),
            "an outbox door reads the outbox without going through the guarded loop: {door}"
        );
        assert!(
            !body.contains("transport.send("),
            "an outbox door sends without going through the guarded loop: {door}"
        );
    }

    // The behavioural half: a committed record is offered, and an interrupted commit leaves nothing
    // for the loop to find at all — the ordering is structural, so the guard is the second line of
    // defence rather than the first.
    let (medium, receipt) = durable_with_first_commit();
    let store = WalStepCommitStore::recover(medium).expect("recovered");
    assert_eq!(
        store.committed_outbox(request()).expect("an outbox").len(),
        1
    );
    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .committed_through()
            .map(crate::identity::OutputSequence::get),
        Some(1)
    );

    let labels = commit_operations();
    let head = operation_index(&labels, |label| label.starts_with("publish head-"));
    let mut torn = WalStepCommitStore::recover(store.medium().restarted().interrupting_after(head))
        .expect("recovered");
    let (draft, descriptor) = second_parts(&receipt);
    assert!(
        StepCommitCoordinator::new()
            .commit(&mut torn, draft, descriptor)
            .is_err()
    );
    let reopened = WalStepCommitStore::recover(torn.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened
            .committed_outbox(request())
            .expect("an outbox")
            .len(),
        1,
        "an interrupted step left an outbox record behind the head"
    );
}

// ---- round 3: the four blockers ------------------------------------------------------------------

/// A durable store with one committed `DurableLocal` step and nothing else.
fn durable_store_with_one_commit() -> (
    WalStepCommitStore<RecordingStore>,
    crate::store::StepCommitReceipt,
) {
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    store.record_intent(builder.intent()).expect("recorded");
    let (mut draft, descriptor) = builder.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    (store, receipt)
}

/// The promotion a successful commit performs has to survive the process that performed it.
///
/// Chapter 21.2 and invariant 43: a content-addressed preparation payload has a provisional
/// refcount which a successful compare-and-swap promotes to committed. A promotion that lives only
/// in the process's own map is not a promotion — after a restart the collector reads a durable
/// record that still says "provisional", and frees the recovery payload of the committed head.
#[test]
fn a_committed_payload_is_not_collectable_after_a_restart() {
    let (store, _) = durable_store_with_one_commit();
    let adopted = format!("recovery-{}-1-{}", request().get(), state().get());

    // A new process over the medium the committed one left, running the documented idempotent
    // collector for the identifier of a commit that succeeded.
    let mut collector = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        collector
            .release_orphans(StepCommitId::new(1).expect("a commit id"))
            .expect("released"),
        0,
        "the collector freed a payload the committed head still needs"
    );
    assert!(
        collector.medium().read(&adopted).expect("a read").is_some(),
        "the committed head's recovery payload was removed from the medium"
    );

    // And the head is still a head after the collector ran and the process died again.
    let reopened = WalStepCommitStore::recover(collector.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened.chain(request()).expect("a chain"),
        vec![StepCommitId::new(1).expect("a commit id")],
        "the request lost its head after a collector run"
    );
}

/// The active representation roots come back at the head, not at the commit before it.
///
/// Chapter 21.2 makes the store the authoritative register of the active numerical representation
/// roots. A register that is one commit behind its own head accepts a maintenance transition
/// prepared against a source the head already superseded, and refuses one prepared against the
/// source that is actually active — exactly backwards.
#[test]
fn active_representation_roots_recover_at_the_head() {
    let (mut store, first) = durable_store_with_one_commit();
    let second = StepBuilder::new(2, 2, first.anchor().clone());
    store.record_intent(second.intent()).expect("recorded");
    let (mut draft, head_descriptor) = second.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let head = StepCommitCoordinator::new()
        .commit(&mut store, draft, head_descriptor.clone())
        .expect("committed");

    let published = StateVersion::from_raw(3);
    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .state_versions(),
        &[(state(), published)]
    );

    let mut restarted = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        restarted
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .state_versions(),
        &[(state(), published)],
        "the recovered head is not the head that was committed"
    );
    assert_eq!(
        restarted
            .active_representation(request(), state().get())
            .expect("a lookup")
            .expect("a root")
            .version(),
        published,
        "the recovered active representation root is behind the recovered head"
    );

    // The behavioural half, in both directions. A transition against the version the head replaced
    // loses the source compare-and-swap.
    let (mut draft, descriptor) = maintenance_parts_with_source(
        3,
        3,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        published,
        StateVersion::from_raw(2),
    );
    draft.durability = StepDurabilityClass::DurableLocal;
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut restarted, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::MaintenanceSourceNotActive {
            state: state(),
            expected: StateVersion::from_raw(2),
            active: Some(published),
        }),
        "a transition against a superseded source passed the recovered store's compare-and-swap"
    );

    // And one against the version the head actually published commits.
    let (mut draft, descriptor) = maintenance_parts(
        3,
        4,
        &head,
        &head_descriptor,
        head.anchor().clone(),
        published,
    );
    draft.durability = StepDurabilityClass::DurableLocal;
    StepCommitCoordinator::new()
        .commit(&mut restarted, draft, descriptor)
        .expect("a transition against the active root commits after a restart");
}

/// Two commits verified against one head cannot both be appended.
///
/// Chapter 21.2: "the store atomically verifies the `StepCommitAnchor` and ... appends the commit".
/// `prepare` is public and hands out a verified commit the caller holds; the anchor it was verified
/// against is not necessarily the head any more by the time the store is asked to append it.
#[test]
fn two_commits_verified_against_one_head_cannot_both_be_appended() {
    let (mut store, first) = durable_store_with_one_commit();
    let second = StepBuilder::new(2, 2, first.anchor().clone());
    store.record_intent(second.intent()).expect("recorded");
    let third = StepBuilder::new(3, 3, first.anchor().clone());
    store.record_intent(third.intent()).expect("recorded");

    let coordinator = StepCommitCoordinator::new();
    let (mut second_draft, second_descriptor) = second.parts();
    second_draft.durability = StepDurabilityClass::DurableLocal;
    let verified_second = coordinator
        .prepare(&store, second_draft, second_descriptor)
        .expect("verified against the head");
    let (mut third_draft, third_descriptor) = third.parts();
    third_draft.durability = StepDurabilityClass::DurableLocal;
    let verified_third = coordinator
        .prepare(&store, third_draft, third_descriptor)
        .expect("verified against the same head");

    store
        .commit(verified_second)
        .expect("the first one appends");
    assert_eq!(
        store.commit(verified_third).map(|_| ()),
        Err(StepCommitRefusal::AnchorIsNotHead {
            expected: StepCommitId::new(2).expect("a commit id"),
            found: StepCommitId::new(1).expect("a commit id"),
        }),
        "a commit anchored to a head that has moved was appended anyway"
    );
    assert_eq!(
        store.chain(request()).expect("a chain"),
        vec![
            StepCommitId::new(1).expect("a commit id"),
            StepCommitId::new(2).expect("a commit id")
        ]
    );

    // The live store and a store recovered from the same medium agree about the head. A commit the
    // store acknowledged and recovery then drops is the shape this refusal exists to prevent.
    let reopened = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened.chain(request()).expect("a chain"),
        store.chain(request()).expect("a chain"),
        "the live store and the recovered store disagree about the chain"
    );
}

/// The same rule as at admission: a store cannot be talked into a class it cannot hold.
///
/// `open_request` refuses `DurableLocal` on an in-memory store and `DurableReplicated` on a local
/// write-ahead log. A `DurabilityTransitionCommit` is a change of the same field in the same record
/// and is held to the same rule; otherwise the transition is a second door into the store, and
/// every commit afterwards is acknowledged as fsync-durable with nothing on any medium.
#[test]
fn a_durability_transition_cannot_exceed_what_the_store_can_hold() {
    let mut store = open_store();
    let builder = StepBuilder::new(1, 1, genesis_anchor());
    let receipt = commit_step(&mut store, &builder).expect("committed");
    let head = receipt.anchor().clone();
    let StepCommitAnchor::Previous { commit_hash, .. } = head.clone() else {
        panic!("the head is a commit");
    };
    let checkpoint = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        commit_hash,
        hash("state root"),
        StepDurabilityClass::DurableLocal,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(80).expect("a commit id"),
        request(),
        head,
        spent(80),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableLocal,
            full_checkpoint: address_of(&checkpoint).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        store
            .transition_durability(transition, Some(&checkpoint))
            .map(|_| ()),
        Err(StepCommitRefusal::StoreCannotHoldClass {
            store: "an in-memory store",
            class: StepDurabilityClass::DurableLocal,
        }),
        "an in-memory store was upgraded into a class it refuses at admission"
    );
    assert_eq!(
        store
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::Ephemeral,
        "the refused transition moved the class anyway"
    );
    // And nothing is acknowledged as durable afterwards.
    let next = StepBuilder::new(2, 2, receipt.anchor().clone());
    store.record_intent(next.intent()).expect("recorded");
    let (mut draft, descriptor) = next.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    assert_eq!(
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
        Err(StepCommitRefusal::DurabilityClassMismatch {
            pinned: StepDurabilityClass::Ephemeral,
            declared: StepDurabilityClass::DurableLocal,
        })
    );

    // The same shape one class up: a local log is not a quorum, at a transition as at admission.
    let (mut wal, receipt) = durable_store_with_one_commit();
    let head = receipt.anchor().clone();
    let StepCommitAnchor::Previous { commit_hash, .. } = head.clone() else {
        panic!("the head is a commit");
    };
    let checkpoint = FullRequestCheckpoint::new(
        request(),
        receipt.commit(),
        commit_hash,
        hash("state root"),
        StepDurabilityClass::DurableReplicated,
    );
    let transition = DurabilityTransitionCommit::seal(
        StepCommitId::new(81).expect("a commit id"),
        request(),
        head,
        spent(81),
        DurabilityTransitionDirection::Upgrade {
            target: StepDurabilityClass::DurableReplicated,
            full_checkpoint: address_of(&checkpoint).expect("an address"),
        },
    )
    .expect("a transition");
    assert_eq!(
        wal.transition_durability(transition, Some(&checkpoint))
            .map(|_| ()),
        Err(StepCommitRefusal::QuorumUnavailable),
        "a local write-ahead log was upgraded to a replicated class"
    );
    assert_eq!(
        wal.request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal
    );
}

/// The transition record reaches the medium before the class the process holds moves.
///
/// The card ticked this criterion by name in round 2 and no test of that name existed anywhere in
/// the tree. `apply_transition` is split into `validate_transition`, which changes nothing, and
/// `apply_transition_record`, which is called only after the record and its barrier are on the
/// medium — this is the behavioural proof of that order.
#[test]
fn durability_transition_is_durable_before_it_is_applied() {
    let (store, receipt) = durable_store_with_one_commit();
    let head = receipt.anchor().clone();
    let StepCommitAnchor::Previous { commit_hash, .. } = head.clone() else {
        panic!("the head is a commit");
    };
    let consent = DurabilityDowngradeConsent::from_client(
        request(),
        "interactive",
        DurabilitySlaVersion::new(2).expect("an sla"),
        hash("client token"),
    );
    let downgrade = |id: u64| {
        DurabilityTransitionCommit::seal(
            StepCommitId::new(id).expect("a commit id"),
            request(),
            head.clone(),
            spent(id),
            DurabilityTransitionDirection::Downgrade {
                target: StepDurabilityClass::Ephemeral,
                consent: consent.clone(),
                sla: DurabilitySlaVersion::new(2).expect("an sla"),
                acknowledged_through: OutputAckCursor::BeforeFirst,
            },
        )
        .expect("a transition")
    };
    let _ = &commit_hash;

    // The order, read off the medium: the transition record and its barrier come before the index
    // that carries the new class.
    let mut applied = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        applied.transition_durability(downgrade(84), None),
        Ok(StepDurabilityClass::Ephemeral)
    );
    let labels: Vec<String> = applied
        .medium()
        .operations()
        .iter()
        .map(tenta_state::tiering::persistent::StoreOperation::label)
        .collect();
    let record = operation_index(&labels, |label| label.starts_with("write transition-"));
    let index = operation_index(&labels, |label| label == "write requests");
    assert!(
        record < index && labels.get(record + 1).map(String::as_str) == Some("barrier"),
        "the class reached the index before the transition record was durable: {labels:?}"
    );

    // And a medium that stops before the transition record is written leaves the class where it
    // was, in this process and in the next one. The class the process holds never runs ahead of
    // the medium, which is the whole of the split.
    let mut interrupted =
        WalStepCommitStore::recover(store.medium().restarted().interrupting_after(0))
            .expect("recovered");
    assert!(
        interrupted
            .transition_durability(downgrade(85), None)
            .is_err(),
        "an interrupted transition reported success"
    );
    assert_eq!(
        interrupted
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal,
        "the class moved although nothing reached the medium"
    );
    let reopened =
        WalStepCommitStore::recover(interrupted.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened
            .request_record(request())
            .expect("a record")
            .durability(),
        StepDurabilityClass::DurableLocal
    );
}

// ---- the acknowledgement cursor reaches the medium before the store reports it -------------------

/// A durable store with two committed steps, each carrying one outbox record.
///
/// Built over a medium the caller supplies, so the same sequence can be run once to count the
/// operations it costs and once over a medium that stops at a chosen one of them.
fn durable_store_with_two_emitting_commits(
    medium: RecordingStore,
) -> WalStepCommitStore<RecordingStore> {
    let mut store = WalStepCommitStore::new(medium);
    store
        .open_request(request(), StepDurabilityClass::DurableLocal, genesis_hash())
        .expect("a request");
    let first = StepBuilder::new(1, 1, genesis_anchor()).emitting(1, "one");
    store.record_intent(first.intent()).expect("recorded");
    let (mut draft, descriptor) = first.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    let receipt = StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    let second = StepBuilder::new(2, 2, receipt.anchor().clone()).emitting(2, "two");
    store.record_intent(second.intent()).expect("recorded");
    let (mut draft, descriptor) = second.parts();
    draft.durability = StepDurabilityClass::DurableLocal;
    StepCommitCoordinator::new()
        .commit(&mut store, draft, descriptor)
        .expect("committed");
    store
}

/// An acknowledgement the medium refused is not reported as durable.
///
/// `durably_acknowledged` is the whole of the outbox collector's second disjunct: the dispatcher
/// frees a record once the store says the acknowledgement covering it is durable. It answers from
/// the in-memory ledger, so the ledger must never move ahead of the medium. The first
/// acknowledgement here lands and is durable; the second one's index write is refused, and the
/// store must still answer with the first.
#[test]
fn an_acknowledgement_the_medium_refused_is_not_reported_as_durable() {
    let through_commits = durable_store_with_two_emitting_commits(RecordingStore::new())
        .medium()
        .operations()
        .len();
    // One acknowledgement is a write and a barrier, so the medium stops on the second one's write.
    let mut store = durable_store_with_two_emitting_commits(
        RecordingStore::new().interrupting_after(through_commits + 2),
    );

    let first = OutputAckCursor::AcknowledgedThrough(OutputSequence::new(1).expect("a sequence"));
    store
        .acknowledge(request(), first)
        .expect("an acknowledgement the medium accepted");
    assert_eq!(
        store
            .durably_acknowledged(request())
            .expect("a durable cursor"),
        OutputSequence::new(1).ok(),
        "an acknowledgement that reached the medium is not reported as durable"
    );

    let second = OutputAckCursor::AcknowledgedThrough(OutputSequence::new(2).expect("a sequence"));
    store
        .acknowledge(request(), second)
        .expect_err("the medium refused the index write");
    assert_eq!(
        store
            .durably_acknowledged(request())
            .expect("a durable cursor"),
        OutputSequence::new(1).ok(),
        "an acknowledgement the medium refused is reported as durable"
    );

    // And the process that restarts over the medium agrees with what this one now reports.
    let reopened = WalStepCommitStore::recover(store.medium().restarted()).expect("recovered");
    assert_eq!(
        reopened
            .durably_acknowledged(request())
            .expect("a durable cursor"),
        OutputSequence::new(1).ok()
    );
}

// ---- step 19's carrier refuses what chapter 21 says it must ---------------------------------------

/// Every refusal `sample.rs` declares, run.
///
/// `TF-P02-034` names `fail_closed_tests` as required evidence and the module the card is built
/// around had none: grepping each refusal's reason string across the workspace returned only the
/// definition site. A guard nothing runs is a guard nothing keeps — turning `of_token`'s `ok_or`
/// into a default, or `replace`'s length check into a resize, passed the whole suite.
mod step_nineteen_refusals {
    use crate::error::StepCommitRefusal;
    use crate::sample::{RowPick, StepLogits, TokenSelection};

    /// A step answered with the device's pick holds no values: a reader of the row finds none, the
    /// pick is what it holds, and it can be neither transformed nor replaced (ADR-0063).
    #[test]
    fn a_pick_only_step_holds_no_row_to_read_or_change() {
        let pick = RowPick {
            token: 2,
            candidates: 3,
            value: 0.5,
        };
        let mut logits = StepLogits::peak_only(3, pick).expect("a pick");
        assert_eq!(logits.pick(), Some(pick));
        assert_eq!(logits.vocabulary(), 3);
        assert!(logits.values().is_empty());
        assert_eq!(logits.of_token(2).expect("the peak's logit"), 0.5);
        assert!(logits.of_token(1).is_err(), "only the peak's logit is held");
        assert!(logits.replace(vec![0.0, 1.0, 2.0]).is_err());
        assert!(
            logits
                .transform(|values| Ok((vec![0.0, 1.0, 2.0], values.len())))
                .is_err()
        );
        assert_eq!(StepLogits::of(vec![0.0]).expect("a row").pick(), None);
        assert!(StepLogits::peak_only(0, pick).is_err());
    }

    /// A step with no token to choose between has no answer, and token zero is not one.
    #[test]
    fn a_logit_vector_with_no_tokens_is_refused() {
        assert_eq!(
            StepLogits::of(Vec::new()).expect_err("an empty logit vector"),
            StepCommitRefusal::BackendAnswerRefused {
                reason: "offers a logit vector with no tokens in it",
            }
        );
        // And the shape rule itself, over the length the vector would have had.
        assert_eq!(
            StepLogits::vocabulary_for(0).expect_err("a vocabulary of no tokens"),
            StepCommitRefusal::BackendAnswerRefused {
                reason: "offers a logit vector with no tokens in it",
            }
        );
    }

    /// More logits than a token identifier can name.
    ///
    /// Driven over the length rather than over sixteen gigabytes of allocation; it is the same
    /// branch `StepLogits::of` takes, through the same call.
    #[test]
    fn more_logits_than_a_token_identifier_can_name_are_refused() {
        let past_the_end = usize::try_from(u64::from(u32::MAX) + 1).expect("a 64-bit host");
        assert_eq!(
            StepLogits::vocabulary_for(past_the_end)
                .expect_err("a vocabulary no token identifier can index"),
            StepCommitRefusal::BackendAnswerRefused {
                reason: "offers more logits than a token identifier can name",
            }
        );
        // The largest length that is nameable is not refused, so the boundary is where it says.
        assert_eq!(
            StepLogits::vocabulary_for(u32::MAX as usize).expect("the last nameable vocabulary"),
            u32::MAX
        );
    }

    /// A token outside the vector: the first of the two checks the flow makes after `apply`.
    #[test]
    fn a_token_the_logits_do_not_hold_is_refused() {
        let logits = StepLogits::of(vec![0.5, 0.25, 0.125]).expect("a logit vector");
        assert_eq!(logits.vocabulary(), 3);
        assert_eq!(logits.of_token(2).expect("the last token"), 0.125);
        assert_eq!(
            logits.of_token(3).expect_err("a token past the vector"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "names a token the step's logits do not hold",
            }
        );
        assert_eq!(
            logits
                .of_token(u32::MAX)
                .expect_err("a token far past the vector"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "names a token the step's logits do not hold",
            }
        );
    }

    /// A transform that hands back a different number of logits changed the vocabulary underneath
    /// the step, so the identifiers on either side of it no longer mean the same thing.
    #[test]
    fn a_transform_that_changes_the_number_of_logits_is_refused() {
        let mut logits = StepLogits::of(vec![0.5, 0.25, 0.125]).expect("a logit vector");
        assert_eq!(
            logits
                .replace(vec![1.0, 2.0])
                .expect_err("a shorter vector"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "returned a different number of logits than the step gave it",
            }
        );
        assert_eq!(
            logits
                .replace(vec![1.0, 2.0, 3.0, 4.0])
                .expect_err("a longer vector"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "returned a different number of logits than the step gave it",
            }
        );
        // The refused replacements left the vector where it was.
        assert_eq!(logits.values(), &[0.5, 0.25, 0.125]);
        logits
            .replace(vec![1.0, 2.0, 3.0])
            .expect("a vector of the length the step gave it");
        assert_eq!(logits.values(), &[1.0, 2.0, 3.0]);
        assert_eq!(logits.vocabulary(), 3);
    }

    /// Every stage having rejected every token is a result, not an occasion to pick one anyway.
    #[test]
    fn a_selection_out_of_no_surviving_candidates_is_refused() {
        assert_eq!(
            TokenSelection::of(4, 0).expect_err("a selection out of nothing"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "reports no surviving candidate, so there was nothing to select from",
            }
        );
        let selection = TokenSelection::of(4, 1).expect("one surviving candidate");
        assert_eq!(selection.token(), 4);
        assert_eq!(selection.candidates(), 1);
    }

    /// **The row moves into the transform and the transformed row moves back.**
    ///
    /// `StepLogits::transform` exists so the sampled program stops copying the row twice per
    /// decoded token — `logits.values().to_vec()` on the way in and `values.values().to_vec()` on
    /// the way out, each a vocabulary-sized allocation and a megabyte of `memcpy` at
    /// `qwen38-27b-Q4_K_M`. What has to hold for the move to be the same thing as the pair of
    /// copies is asserted here rather than argued:
    ///
    /// - the transform is handed the numbers the step held, bit for bit;
    /// - the step ends up holding the numbers the transform answered with, bit for bit;
    /// - the transform's own answer comes back out.
    #[test]
    fn a_transform_is_handed_the_row_and_the_step_keeps_what_it_answers() {
        let row = vec![0.5, -0.25, f32::NEG_INFINITY, 0.0];
        let mut logits = StepLogits::of(row.clone()).expect("a logit vector");
        let seen = std::cell::RefCell::new(Vec::new());
        let answer = logits
            .transform(|handed| {
                seen.borrow_mut()
                    .extend(handed.iter().map(|value| value.to_bits()));
                let transformed = handed.iter().map(|value| value * 2.0).collect();
                Ok((transformed, "the transform's own answer"))
            })
            .expect("a transform that answered");
        assert_eq!(answer, "the transform's own answer");
        assert_eq!(
            *seen.borrow(),
            row.iter().map(|value| value.to_bits()).collect::<Vec<_>>(),
            "the transform was not handed the numbers the step held"
        );
        assert_eq!(
            logits
                .values()
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            [1.0_f32, -0.5, f32::NEG_INFINITY, 0.0]
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            "the step is not holding the row the transform answered with"
        );
        assert_eq!(logits.vocabulary(), 4);
    }

    /// The length rule of `replace`, applied to a transform that moved the row instead of copying
    /// it. A shorter answer and a longer answer are the same refusal, with the same words.
    #[test]
    fn a_transform_that_moves_the_row_still_cannot_change_its_length() {
        for answer in [vec![1.0, 2.0], vec![1.0, 2.0, 3.0, 4.0]] {
            let mut logits = StepLogits::of(vec![0.5, 0.25, 0.125]).expect("a logit vector");
            assert_eq!(
                logits
                    .transform(|_| Ok((answer.clone(), ())))
                    .expect_err("a row of another length"),
                StepCommitRefusal::OutputTransformAnswerRefused {
                    reason: "returned a different number of logits than the step gave it",
                }
            );
        }
        // And the length that was lent is accepted, so the boundary is where it says.
        let mut logits = StepLogits::of(vec![0.5, 0.25, 0.125]).expect("a logit vector");
        logits
            .transform(|_| Ok((vec![1.0, 2.0, 3.0], ())))
            .expect("a row of the length the step lent");
        assert_eq!(logits.values(), &[1.0, 2.0, 3.0]);
    }

    /// **A transform that refuses keeps the row, and the step it left answers refusals.**
    ///
    /// This is the cost of moving the row instead of copying it, and it is written down rather
    /// than left to be discovered: for the length of the call the step holds nothing, so a
    /// transform that returns a refusal takes the row with it. The state that leaves behind has to
    /// be one that refuses rather than one that answers, and that is what is asserted — `of_token`
    /// refuses every token, and `replace` refuses every row, including one of the length the step
    /// was built with.
    ///
    /// Nothing on the serving path observes it: `RequestFlow::sample_positions` builds the value
    /// it lends as a local of one loop iteration and drops it on the refusal that comes back out.
    #[test]
    fn a_refused_transform_leaves_the_step_refusing() {
        let mut logits = StepLogits::of(vec![0.5, 0.25, 0.125]).expect("a logit vector");
        let refusal = StepCommitRefusal::OutputTransformRefused {
            refusal: "the transform refused".to_string(),
        };
        assert_eq!(
            logits
                .transform::<()>(|_| Err(refusal.clone()))
                .expect_err("the transform's own refusal"),
            refusal,
            "a refusal from inside the transform was not the refusal that came out"
        );
        assert!(
            logits.values().is_empty(),
            "the row came back from a transform that refused"
        );
        for token in [0_u32, 1, 2, 3, u32::MAX] {
            assert_eq!(
                logits
                    .of_token(token)
                    .expect_err("a step that no longer holds its row"),
                StepCommitRefusal::OutputTransformAnswerRefused {
                    reason: "names a token the step's logits do not hold",
                }
            );
        }
        assert_eq!(
            logits
                .replace(vec![1.0, 2.0, 3.0])
                .expect_err("a step that no longer holds its row"),
            StepCommitRefusal::OutputTransformAnswerRefused {
                reason: "returned a different number of logits than the step gave it",
            }
        );
    }
}

/// A terminal query on a dispatched attempt reaches `Terminal` without passing through `Ambiguous`.
///
/// Chapter 22 names `Dispatched → Terminal` and the table omitted it. The cost of the omission was
/// not an inconvenience: the only route left ran through `Ambiguous`, which marks a definitively
/// answered attempt as unanswered, and `release_pins` then refuses every release for an ambiguous
/// attempt — so a finished attempt held its pins for good.
#[test]
fn a_terminal_query_takes_a_dispatched_attempt_straight_to_terminal() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    journal
        .advance(intent, IntentState::Dispatched)
        .expect("dispatched");

    // The transition itself.
    journal
        .advance(intent, IntentState::Terminal)
        .expect("a terminal query answers a dispatched attempt");
    assert_eq!(
        journal.record(intent).expect("a record").state(),
        IntentState::Terminal
    );

    // And the pins it was holding come back on that evidence, which is the half the omission cost.
    let mut second = SubmissionJournal::new();
    let other = resolve(&mut second).expect("a resolution");
    second
        .advance(other, IntentState::Dispatched)
        .expect("dispatched");
    let released = second
        .release_pins(other, LeaseReleaseEvidence::TerminalQuery)
        .expect("the pins come back on a terminal query");
    assert_eq!(released.len(), 2);
    assert_eq!(
        second.record(other).expect("a record").state(),
        IntentState::Terminal
    );
    for record in second.allocations_of(other) {
        assert_eq!(record.state(), AllocationState::Released);
        assert_eq!(
            record.tombstone_evidence(),
            Some(LeaseReleaseEvidence::TerminalQuery)
        );
    }
}

/// `finish_release` writes nothing at all when it refuses.
///
/// It used to write first: every allocation to `Released`, the tombstones hash onto the intent, and
/// only then check the intent's own transition. A refusal therefore left the journal saying the
/// attempt's pins were all gone while the attempt said it might still be running, and
/// `AllocationState::may_move_to` forbids `Released` going back, so the record could never be
/// repaired. This drives it into a refusal with a complete tombstone set — the state in which the
/// old order had already finished writing — and looks at the ledger.
#[test]
fn finish_release_writes_nothing_when_it_refuses() {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");

    // A proved orphan release begins and every entry gets its tombstone.
    let proof = NoDispatchProof::new(attempt_key().canonical_hash().clone(), journal.position());
    journal
        .begin_release(intent, &proof)
        .expect("the release begins");
    for ordinal in 0..2 {
        journal
            .tombstone(intent, ordinal, LeaseReleaseEvidence::ConfirmedFence)
            .expect("a tombstone");
    }

    // Meanwhile the attempt turns out to have been handed to the backend after all, and the answer
    // is lost. An ambiguous attempt may still be read by the device, so its pins stay.
    journal
        .advance(intent, IntentState::Dispatched)
        .expect("dispatched");
    journal
        .advance(intent, IntentState::Ambiguous)
        .expect("no answer");

    assert_eq!(
        journal.finish_release(intent),
        Err(StepCommitRefusal::IntentMayHaveDispatched {
            intent: intent.get(),
            state: IntentState::Ambiguous,
        })
    );

    // Nothing was written. Not one allocation moved, and no tombstones hash was bound.
    for ordinal in 0..2 {
        let record = journal.allocation(intent, ordinal).expect("a record");
        assert_eq!(
            record.state(),
            AllocationState::Releasing,
            "ordinal {ordinal} was released by a call that refused"
        );
    }
    let record = journal.record(intent).expect("a record");
    assert_eq!(record.state(), IntentState::Ambiguous);
    assert!(
        record.tombstones_hash().is_none(),
        "a refused release bound the tombstones hash anyway"
    );

    // And the refusal is repairable: the attempt resolves, and the release then completes.
    journal
        .advance(intent, IntentState::Terminal)
        .expect("a terminal query resolves it");
    journal.finish_release(intent).expect("the whole set");
    for ordinal in 0..2 {
        assert_eq!(
            journal
                .allocation(intent, ordinal)
                .expect("a record")
                .state(),
            AllocationState::Released
        );
    }
    assert!(
        journal
            .record(intent)
            .expect("a record")
            .tombstones_hash()
            .is_some()
    );
}

// ---- TF-P02-045 T4: the submission journal's medium ---------------------------------------------

/// What a resolution followed by a whole release does to the medium, in order.
fn journal_operations() -> Vec<String> {
    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    journal
        .release_pins(intent, LeaseReleaseEvidence::Completion)
        .expect("released");
    journal
        .medium()
        .operations()
        .iter()
        .map(tenta_state::tiering::persistent::StoreOperation::label)
        .collect()
}

/// What one attempt looks like after a restart.
#[derive(Debug, PartialEq, Eq)]
enum RecoveredAttempt {
    /// The medium holds nothing about it.
    Absent,
    /// Journalled, nothing resolved.
    Resolving,
    /// Prepared, with a pin per precondition.
    Prepared,
    /// Finished, with every allocation released under a tombstone.
    Released,
}

/// Interrupts the **medium** after `stop` operations, replays a fresh journal from the bytes that
/// were installed, and says what the attempt looks like there.
///
/// Nothing of the interrupted process crosses over: [`RecordingStore::restarted`] hands back the
/// names and bytes it holds and no history, and [`SubmissionJournal::recover`] builds its maps from
/// those and from nothing else.
fn journal_after_interruption(stop: usize) -> RecoveredAttempt {
    let mut journal = SubmissionJournal::over(RecordingStore::new().interrupting_after(stop));
    let outcome = resolve(&mut journal);
    if let Ok(intent) = outcome {
        // A poisoned journal refuses this; that is the interruption, not a second failure.
        let _ = journal.release_pins(intent, LeaseReleaseEvidence::Completion);
    }
    let restarted =
        SubmissionJournal::recover(journal.medium().restarted()).expect("a replayed journal");
    let identifier = SubmissionIntentId::new(1).expect("an intent");
    match restarted.record(identifier) {
        Err(StepCommitRefusal::UnknownIntent { .. }) => RecoveredAttempt::Absent,
        Err(other) => panic!("an interruption after {stop} operations: {other}"),
        Ok(record) => {
            // The position a restart answers with is the number of records the medium held, not a
            // counter carried over from the process that wrote them — and a no-dispatch proof is
            // compared against it, so a replay that restarted it at zero would make every stale
            // proof look fresh. The journal has applied none of its own writes yet.
            assert_eq!(restarted.writes(), 0);
            assert!(
                restarted.position() >= 1,
                "an attempt was replayed from no records"
            );
            match record.state() {
                IntentState::Resolving => {
                    assert!(
                        record.snapshot().is_none(),
                        "an interruption after {stop} operations replayed a snapshot under Resolving"
                    );
                    RecoveredAttempt::Resolving
                }
                IntentState::Prepared => {
                    let snapshot = record
                        .snapshot()
                        .expect("Prepared without a snapshot is not reachable");
                    assert_eq!(
                        snapshot.pins().len(),
                        record.preconditions().len(),
                        "an interruption after {stop} operations replayed a partial snapshot"
                    );
                    // The pins are what a collector has to find, so every one of them is on an
                    // allocation record with the lease it took.
                    for (ordinal, (_, lease)) in snapshot.pins().iter().enumerate() {
                        let allocation = restarted
                            .allocation(identifier, u32::try_from(ordinal).expect("an ordinal"))
                            .expect("an allocation the replay rebuilt");
                        assert_eq!(allocation.lease(), Some(*lease));
                    }
                    RecoveredAttempt::Prepared
                }
                IntentState::Terminal => {
                    for allocation in restarted.allocations_of(identifier) {
                        assert_eq!(
                            allocation.state(),
                            AllocationState::Released,
                            "a terminal attempt replayed with an allocation that is not released"
                        );
                        assert!(
                            allocation.has_tombstone(),
                            "a released allocation replayed without its tombstone"
                        );
                    }
                    assert!(
                        record.tombstones_hash().is_some(),
                        "a terminal attempt replayed without the tombstone set bound"
                    );
                    RecoveredAttempt::Released
                }
                other => panic!("an interruption after {stop} operations replayed {other}"),
            }
        }
    }
}

#[test]
fn every_journal_interruption_point_replays_a_whole_state_and_never_half_of_one() {
    let labels = journal_operations();
    eprintln!("journal medium operations ({}): {labels:?}", labels.len());
    assert!(
        labels.len() >= 8,
        "a resolution and a release take {} medium operations: {labels:?}",
        labels.len()
    );
    let mut absent = 0;
    let mut resolving = 0;
    let mut prepared = 0;
    let mut released = 0;
    for stop in 0..=labels.len() {
        match journal_after_interruption(stop) {
            RecoveredAttempt::Absent => absent += 1,
            RecoveredAttempt::Resolving => resolving += 1,
            RecoveredAttempt::Prepared => prepared += 1,
            RecoveredAttempt::Released => released += 1,
        }
    }
    // Every point is accounted for, and — the half that makes this a test rather than a sweep that
    // passes because everything failed early — the *finished* outcome occurs as well as the
    // unfinished ones. A harness that only ever reached `Absent` would prove nothing about replay.
    assert_eq!(absent + resolving + prepared + released, labels.len() + 1);
    eprintln!(
        "replayed outcomes: absent={absent} resolving={resolving} prepared={prepared} released={released}"
    );
    assert!(
        absent > 0 && resolving > 0 && prepared > 0 && released > 0,
        "absent={absent} resolving={resolving} prepared={prepared} released={released}"
    );
}

#[test]
fn the_journal_replays_over_a_real_filesystem_from_bytes_alone() {
    use std::fs;
    use tenta_state::tiering::persistent::{FileBlockStore, InterruptingFileStore};

    // The same operator switch the commit store's filesystem test uses. Whichever filesystem it
    // ran on, the medium's own description names the mount and the evidence records it.
    let base =
        std::env::var("TENTA_WAL_TEST_DIR").map_or_else(|_| std::env::temp_dir(), Into::into);
    let base: std::path::PathBuf = base;
    let root = base.join(format!(
        "tenta-submission-journal-{}-{}",
        std::process::id(),
        request().get()
    ));
    let _ = fs::remove_dir_all(&root);

    // How many medium operations a whole resolution takes on a real store.
    let counting = InterruptingFileStore::open(&root.join("counting")).expect("a medium");
    let mut journal = SubmissionJournal::over(counting);
    resolve(&mut journal).expect("a resolution");
    let operations = journal.medium().applied();
    eprintln!(
        "submission journal medium: {} ({operations} operations for one resolution)",
        journal.medium().description()
    );
    assert!(
        operations >= 8,
        "{operations} operations for one resolution"
    );

    let mut resolving = 0;
    let mut prepared = 0;
    for stop in 0..=operations {
        let directory = root.join(format!("stop-{stop}"));
        {
            let medium = InterruptingFileStore::open(&directory)
                .expect("a medium")
                .interrupting_after(stop);
            let mut journal = SubmissionJournal::over(medium);
            let _ = resolve(&mut journal);
        }
        // Everything of the writing process is gone. What opens here is a second
        // `FileBlockStore` over the directory, so the replay reads bytes off a filesystem.
        let reopened = FileBlockStore::open(&directory).expect("a medium");
        let restarted = SubmissionJournal::recover(reopened).expect("a replayed journal");
        let identifier = SubmissionIntentId::new(1).expect("an intent");
        match restarted.record(identifier) {
            Err(StepCommitRefusal::UnknownIntent { .. }) => {}
            Ok(record) => match record.state() {
                IntentState::Resolving => {
                    assert!(record.snapshot().is_none());
                    resolving += 1;
                }
                IntentState::Prepared => {
                    assert_eq!(
                        record.snapshot().expect("a snapshot").pins().len(),
                        record.preconditions().len()
                    );
                    prepared += 1;
                }
                other => panic!("an interruption after {stop} operations replayed {other}"),
            },
            Err(other) => panic!("an interruption after {stop} operations: {other}"),
        }
    }
    assert!(
        resolving > 0 && prepared > 0,
        "resolving={resolving} prepared={prepared} — the filesystem sweep never finished a resolution"
    );
    let _ = fs::remove_dir_all(&root);
}

#[test]
fn a_real_filesystem_reopen_preserves_the_complete_admission_identity() {
    use std::fs;
    use tenta_state::tiering::persistent::FileBlockStore;

    let root = std::env::temp_dir().join(format!(
        "tenta-submission-admission-{}-{}",
        std::process::id(),
        request().get()
    ));
    let _ = fs::remove_dir_all(&root);
    let mut journal = SubmissionJournal::over(FileBlockStore::open(&root).expect("a medium"));
    let intent = resolve(&mut journal).expect("a resolution");
    let original = journal
        .record(intent)
        .expect("the original record")
        .admission()
        .clone();
    drop(journal);

    let reopened =
        SubmissionJournal::recover(FileBlockStore::open(&root).expect("the reopened medium"))
            .expect("the journal reopens");
    let restored = reopened
        .record(intent)
        .expect("the reopened record")
        .admission();
    assert_eq!(restored, &original);
    assert_eq!(
        restored.authority_domain_id(),
        original.authority_domain_id()
    );
    assert_eq!(
        restored.authorization_log_index(),
        original.authorization_log_index()
    );
    fs::remove_dir_all(&root).expect("the scratch directory is removed");
}

#[test]
fn valid_checksum_opened_records_refuse_legacy_and_zero_admission_identity() {
    use crate::canonical::CanonicalWriter;
    use crate::journal::{
        JOURNAL_SCHEMA_VERSION, JournalRecord, JournalRecordKind, OpenedRecord, decode_record,
        encode_record,
    };

    let mut journal = SubmissionJournal::new();
    let intent = resolve(&mut journal).expect("a resolution");
    let source = journal.record(intent).expect("the source record");
    let admission = source.admission().clone();
    let make_record = |admission| {
        JournalRecord::Opened(Box::new(OpenedRecord {
            id: source.id().get(),
            key: source.key().clone(),
            intent: source.intent().clone(),
            preconditions: source.preconditions().to_vec(),
            admission,
        }))
    };

    let zero_admission = tenta_security::AuthorizationLogIndex::from_raw(0);
    let zero_work = ConsumedAdmission::from_record(
        admission.authority_domain_id().clone(),
        0,
        admission.operation(),
        admission.payload_hash().clone(),
        admission.expires_at(),
        admission.authorization_log_index(),
    );
    assert_eq!(
        decode_record(
            &encode_record(1, &make_record(zero_work)).expect("a checksummed record"),
            1
        ),
        Err(StepCommitRefusal::ZeroIdentity {
            subject: "admission"
        })
    );

    let zero_index = ConsumedAdmission::from_record(
        admission.authority_domain_id().clone(),
        admission.work(),
        admission.operation(),
        admission.payload_hash().clone(),
        admission.expires_at(),
        zero_admission,
    );
    assert_eq!(
        decode_record(
            &encode_record(1, &make_record(zero_index)).expect("a checksummed record"),
            1
        ),
        Err(StepCommitRefusal::ZeroIdentity {
            subject: "authorization log index"
        })
    );

    let mut legacy_body = CanonicalWriter::new();
    legacy_body.u32(JournalRecordKind::Opened.code());
    legacy_body.u64(source.id().get());
    let key = source.key();
    legacy_body.u64(key.request().get());
    legacy_body.u64(key.step().get());
    legacy_body.u64(key.tenant().get());
    legacy_body.u64(key.context().get());
    legacy_body.u64(key.plan_epoch().get());
    legacy_body.u64(key.binding_generation().get());
    legacy_body.digest(key.payload_hash());
    legacy_body.digest(key.claims_root());
    legacy_body.digest(key.canonical_hash());
    let submission = source.intent();
    legacy_body.u64(submission.request().get());
    legacy_body.u64(submission.step().get());
    legacy_body.u64(submission.plan_epoch().get());
    let contracts = submission.expected_state_publications();
    legacy_body.list(contracts.len());
    for contract in contracts {
        legacy_body.u64(contract.state().get());
        legacy_body.u64(contract.expected_version().get());
        legacy_body.u64(contract.writer_epoch().get());
        legacy_body.u64(contract.error_contract().get());
    }
    legacy_body.digest(submission.canonical_hash());
    legacy_body.list(source.preconditions().len());
    for precondition in source.preconditions() {
        precondition.write_record(&mut legacy_body);
    }
    // This is the pre-domain, pre-index admission sequence from the old codec.
    legacy_body.u64(admission.work());
    legacy_body.u32(admission.operation().code());
    legacy_body.digest(admission.payload_hash());
    legacy_body.u64(admission.expires_at().seconds());
    let legacy_body = legacy_body.into_bytes();
    let mut checksum_input = CanonicalWriter::new();
    checksum_input.text("submission-journal-record");
    checksum_input.u32(JOURNAL_SCHEMA_VERSION);
    checksum_input.u64(1);
    checksum_input.bytes(&legacy_body);
    let checksum = checksum_input
        .hash(crate::canonical::schema("submission-journal-record", 1).expect("a schema"))
        .expect("a checksum");
    let mut legacy = CanonicalWriter::new();
    legacy.u32(JOURNAL_SCHEMA_VERSION);
    legacy.u64(1);
    legacy.bytes(&legacy_body);
    legacy.digest(&checksum);
    assert!(
        decode_record(&legacy.into_bytes(), 1).is_err(),
        "a valid-checksum legacy Opened record was accepted"
    );
}

#[test]
fn a_journal_record_does_not_decode_at_another_position() {
    use crate::journal::{JournalRecord, decode_record, encode_record};

    let record = JournalRecord::Advanced {
        intent: 1,
        state: IntentState::Dispatched,
    };
    let bytes = encode_record(4, &record).expect("a record");
    assert_eq!(decode_record(&bytes, 4), Ok(record));
    // The position is inside the digest, so a record copied to another name is refused there
    // rather than replayed in an order its writer never wrote.
    assert_eq!(
        decode_record(&bytes, 5),
        Err(StepCommitRefusal::ChecksumMismatch)
    );
}

#[test]
fn a_damaged_journal_record_is_refused_rather_than_partly_read() {
    use crate::journal::{JournalRecord, decode_record, encode_record};

    let record = JournalRecord::Tombstoned {
        intent: 1,
        ordinal: 0,
        evidence: LeaseReleaseEvidence::Completion,
    };
    let bytes = encode_record(1, &record).expect("a record");
    for index in 0..bytes.len() {
        let mut damaged = bytes.clone();
        damaged[index] ^= 0x01;
        assert!(
            decode_record(&damaged, 1) != Ok(record.clone()),
            "flipping byte {index} produced the same record"
        );
        // And a truncation is a refusal, never a shorter record that still parses.
        assert!(decode_record(&bytes[..index], 1).is_err());
    }
}

#[test]
fn a_journal_record_kind_outside_the_table_is_refused() {
    use crate::error::VariantSubject;
    use crate::journal::{JournalRecordKind, decode_record};

    // A body whose kind ordinal is past the end of the table. Built through the canonical writer
    // so everything except the ordinal is exactly what the encoder would have written.
    let past = JournalRecordKind::ALL.len() as u32;
    let body = {
        let mut writer = crate::canonical::CanonicalWriter::new();
        writer.u32(past);
        writer.into_bytes()
    };
    let checksum = {
        let mut writer = crate::canonical::CanonicalWriter::new();
        writer.text("submission-journal-record");
        writer.u32(crate::journal::JOURNAL_SCHEMA_VERSION);
        writer.u64(1);
        writer.bytes(&body);
        writer
            .hash(crate::canonical::schema("submission-journal-record", 1).expect("a schema"))
            .expect("a digest")
    };
    let mut writer = crate::canonical::CanonicalWriter::new();
    writer.u32(crate::journal::JOURNAL_SCHEMA_VERSION);
    writer.u64(1);
    writer.bytes(&body);
    writer.digest(&checksum);
    let bytes = writer.into_bytes();
    assert_eq!(
        decode_record(&bytes, 1),
        Err(StepCommitRefusal::UnknownVariant {
            subject: VariantSubject::RecordKind,
            code: past,
        })
    );
}

#[test]
fn a_journal_whose_medium_refused_a_write_answers_nothing_afterwards() {
    // The medium stops in the middle of the resolution.
    let mut journal = SubmissionJournal::over(RecordingStore::new().interrupting_after(1));
    let outcome = resolve(&mut journal);
    assert!(
        outcome.is_err(),
        "the interrupted resolution reported success"
    );
    // Every later call is refused: the record whose `publish` landed and whose `barrier` did not
    // leaves a medium this process can no longer describe, so it does not answer from its own copy.
    let identifier = SubmissionIntentId::new(1).expect("an intent");
    assert!(matches!(
        journal.advance(identifier, IntentState::Dispatched),
        Err(StepCommitRefusal::JournalMediumRefused { .. })
    ));
    assert!(matches!(
        journal.release_pins(identifier, LeaseReleaseEvidence::Completion),
        Err(StepCommitRefusal::JournalMediumRefused { .. })
    ));
}

// ---- TF-P02-045: the committed safe point is attested against the store -------------------------

/// Interrupts the second commit after `stop` operations and hands back a store replayed from the
/// medium as it was left — the same reconstruction the head sweep uses, with the store kept.
fn store_after_interruption(
    stop: usize,
) -> (WalStepCommitStore<RecordingStore>, ContentHash, ContentHash) {
    let (medium, receipt) = durable_with_first_commit();
    let StepCommitAnchor::Previous {
        commit_hash: first_hash,
        ..
    } = receipt.anchor().clone()
    else {
        panic!("the first commit did not produce a previous anchor");
    };
    let (draft, descriptor) = second_parts(&receipt);
    let second_hash = StepCommit::seal(draft.clone())
        .expect("the probe second commit")
        .checksum()
        .clone();
    let mut store =
        WalStepCommitStore::recover(medium.interrupting_after(stop)).expect("recovered");
    let _ = StepCommitCoordinator::new().commit(&mut store, draft, descriptor);
    (
        WalStepCommitStore::recover(store.medium().restarted()).expect("recovered"),
        first_hash,
        second_hash,
    )
}

#[test]
fn a_replayed_old_commit_hash_is_refused_by_a_store_recovered_from_its_medium() {
    use crate::safe_point::HeadSafePoint;
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::mutation::CommittedSafePointRef;

    let labels = commit_operations();
    let mut stood_on_first = 0;
    let mut stood_on_second = 0;

    for stop in 0..=labels.len() {
        let (store, first, second) = store_after_interruption(stop);
        assert_ne!(first, second, "the two commits hash alike");
        let head = store
            .request_record(request())
            .expect("a record")
            .head()
            .expect("a head")
            .commit();
        let authority = HeadSafePoint::new(&store, request());
        // Whichever head the interruption left, exactly one of the two hashes is the safe point the
        // request stands on — and the other is refused. When the head is the second commit, the
        // refused one is the **first commit's real hash**: a value that names a commit that
        // genuinely happened, replayed out of the chain. That is the value this whole change
        // exists to stop, and before it the only question either door asked was whether the digest
        // was non-zero.
        let (current, superseded) = match head.get() {
            1 => {
                stood_on_first += 1;
                (&first, &second)
            }
            2 => {
                stood_on_second += 1;
                (&second, &first)
            }
            other => panic!("an interruption after {stop} operations left head {other}"),
        };
        CommittedSafePointRef::attested_by(&authority, current.clone())
            .expect("the head's own commit is the safe point");
        assert!(
            matches!(
                CommittedSafePointRef::attested_by(&authority, superseded.clone()),
                Err(ExecutorRefusal::SafePointNotCommitted { .. })
            ),
            "an interruption after {stop} operations attested a commit the head does not stand on"
        );
    }

    // Both answers occur, so the sweep is not passing because every commit failed early and the
    // head never moved.
    eprintln!(
        "safe point sweep over {} interruption points: head was the first commit {stood_on_first} \
         times and the second {stood_on_second} times; the other hash was refused every time",
        labels.len() + 1
    );
    assert!(
        stood_on_first > 0 && stood_on_second > 0,
        "first={stood_on_first} second={stood_on_second}"
    );
}

#[test]
fn a_store_with_no_committed_head_stands_on_no_safe_point() {
    use crate::safe_point::HeadSafePoint;
    use tenta_executor::error::ExecutorRefusal;
    use tenta_executor::mutation::CommittedSafePointRef;

    let mut store = InMemoryStepCommitStore::new();
    store
        .open_request(request(), StepDurabilityClass::Ephemeral, genesis_hash())
        .expect("a request");
    let authority = HeadSafePoint::new(&store, request());
    // Nothing has been committed. Answering "the genesis" here would be inventing a safe point that
    // no commit published.
    assert!(matches!(
        CommittedSafePointRef::attested_by(&authority, genesis_hash()),
        Err(ExecutorRefusal::SafePointNotCommitted { .. })
    ));
    // And a request the store has never heard of is a refusal, not a silent "no".
    let stranger = RequestId::new(request().get() + 1).expect("a request");
    let authority = HeadSafePoint::new(&store, stranger);
    assert!(matches!(
        CommittedSafePointRef::attested_by(&authority, genesis_hash()),
        Err(ExecutorRefusal::SafePointNotCommitted { .. })
    ));
}
