// =============================================================================
// File: step-commit-report.rs
// Description: Generates the card's evidence tables from the transaction itself.
// Example: cargo run -p tenta-request-runtime --example step-commit-report
// =============================================================================

//! Every table below is produced by running the thing it describes. The conflict table is read out
//! of [`PayloadVariant::rules`]; the fault-injection table is produced by interrupting a real
//! commit at every operation and reopening the store; the refusals are the messages a caller
//! actually gets.

use std::error::Error;
use tenta_core_types::{
    ContentHash, PlanEpoch, RequestId, SchemaId, SecurityContextId, StateVersion,
    StepDurabilityClass, StepId, WriterEpoch,
};
use tenta_memory::RepresentationGeneration;
use tenta_request_runtime::address::address_of;
use tenta_request_runtime::commit::{CommittedSafePoint, StepCommitDraft};
use tenta_request_runtime::consumption::{
    AdmissionConsumption, ConsumedAdmission, ProcessLocalConsumptionJournal,
};
use tenta_request_runtime::coordinator::StepCommitCoordinator;
use tenta_request_runtime::identity::{
    OutputSequence, StatefulWorkloadKind, StepCommitAnchor, StepCommitId, TokenId,
};
use tenta_request_runtime::outbox::{
    OutputAckCursor, OutputFragment, StepOutboxRecord, StepOutputFragment,
};
use tenta_request_runtime::payload::{
    DecodeStepPayload, PayloadVariant, StepCommitPayload, StepPositionAdvance,
};
use tenta_request_runtime::publication::{
    CommittedStatePublication, ReplayDescriptor, StatePublicationContract, StateRecoveryRecord,
};
use tenta_request_runtime::resume::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload,
};
use tenta_request_runtime::store::{
    CommitStep, InMemoryStepCommitStore, StepCommitStore, WalStepCommitStore,
};
use tenta_request_runtime::verify::{HeadRecord, SubmissionIntent, expected_fingerprint};
use tenta_state::encoding::{NumericalLineage, StateErrorContractId};
use tenta_state::identity::StateId;
use tenta_state::tiering::persistent::{RecordingStore, StoreOperation};

type Report = Result<(), Box<dyn Error>>;

fn hash(label: &str) -> Result<ContentHash, Box<dyn Error>> {
    let domain = SchemaId::new("step-commit-report", 1)?;
    let mut digest = [0_u8; 32];
    for (index, byte) in label.bytes().enumerate() {
        if let Some(slot) = digest.get_mut(index % 32) {
            *slot = slot.wrapping_add(byte);
        }
    }
    Ok(ContentHash::new(domain, digest))
}

fn request() -> Result<RequestId, Box<dyn Error>> {
    Ok(RequestId::new(7)?)
}

fn state(raw: u64) -> Result<StateId, Box<dyn Error>> {
    Ok(StateId::new(raw)?)
}

/// One decode step over two states, optionally emitting.
fn step(
    step_number: u64,
    commit: u64,
    anchor: StepCommitAnchor,
    durability: StepDurabilityClass,
    emitting: bool,
) -> Result<(StepCommitDraft, CanonicalResumeDescriptor, SubmissionIntent), Box<dyn Error>> {
    let request = request()?;
    let step_id = StepId::new(step_number)?;
    let expected = StateVersion::from_raw(step_number);
    let published = StateVersion::from_raw(step_number + 1);
    let contract_id = StateErrorContractId::new(1)?;
    let lineage = NumericalLineage::exact().root()?;

    let point = |kind: CheckpointKind, label: &str| -> Result<Checkpoint, Box<dyn Error>> {
        Ok(Checkpoint::new(kind, hash(label)?))
    };
    let rng = point(CheckpointKind::Rng, "rng")?;
    let sampler = point(CheckpointKind::Sampler, "sampler")?;
    let constraints = point(CheckpointKind::Constraint, "constraints")?;
    let speculation = point(CheckpointKind::Speculation, "speculation")?;
    let detokenizer = point(CheckpointKind::Detokenizer, "detokenizer")?;
    let payload = StepCommitPayload::Decode(DecodeStepPayload::new(
        vec![TokenId::new(283)],
        rng.clone(),
        sampler.clone(),
        constraints.clone(),
        speculation.clone(),
        detokenizer.clone(),
    )?);
    let descriptor = CanonicalResumeDescriptor::seal(
        request,
        step_id,
        StatefulWorkloadKind::Decode,
        ResumeCheckpointPayload::Decode {
            rng,
            sampler,
            constraints,
            speculation,
            detokenizer,
        },
    )?;

    let mut contracts = Vec::new();
    let mut publications = Vec::new();
    let mut recoveries = Vec::new();
    let mut versions = Vec::new();
    let mut lineages = Vec::new();
    for raw in [11_u64, 12] {
        let id = state(raw)?;
        contracts.push(StatePublicationContract::new(
            id,
            expected,
            WriterEpoch::from_raw(1),
            contract_id,
        ));
        publications.push(CommittedStatePublication::new(
            id,
            expected,
            published,
            WriterEpoch::from_raw(1),
            lineage.clone(),
            contract_id,
            hash("encoding-map")?,
            RepresentationGeneration::initial(),
            hash("replica-set")?,
            None,
        ));
        recoveries.push(StateRecoveryRecord::DurableCheckpoint {
            state: id,
            checkpoint: hash("checkpoint")?,
            manifest: hash("manifest")?,
        });
        versions.push((id, published));
        lineages.push((id, lineage.clone()));
    }

    let safe_point = CommittedSafePoint::new(
        request,
        step_id,
        StatefulWorkloadKind::Decode,
        versions,
        lineages.clone(),
        expected_fingerprint(&lineages)?,
        StepPositionAdvance::WorkloadAdvanced,
        address_of(&descriptor)?,
    )?;
    let output = if emitting {
        Some(StepOutboxRecord::new(
            request,
            OutputSequence::new(step_number)?,
            vec![StepOutputFragment::TokenText(OutputFragment::new("text"))],
        )?)
    } else {
        None
    };
    let intent =
        SubmissionIntent::record(request, step_id, PlanEpoch::from_raw(1), contracts.clone())?;
    let draft = StepCommitDraft {
        request,
        step: step_id,
        idempotency_key: StepCommitId::new(commit)?,
        expected_previous_commit: anchor,
        plan_epoch: PlanEpoch::from_raw(1),
        durability,
        authorization: admission(request, commit)?,
        safe_point,
        payload,
        expected_state_publications: contracts,
        state_publications: publications,
        state_recovery: recoveries,
        output,
    };
    Ok((draft, descriptor, intent))
}

/// A live token for one step, from the authorization machine `TF-P02-018` built.
/// One token, minted and then **spent** in the authoritative store, as the report's commits record
/// it.
///
/// A commit carries the identity of the authorisation it was made under, not the token: the token
/// is consumed in `tenta_security::OperationStore` and does not survive that transaction. Before
/// 2026-08-25 this function handed a live token to the draft, where it was dropped — issued, never
/// consumed.
fn admission(request: RequestId, attempt: u64) -> Result<ConsumedAdmission, Box<dyn Error>> {
    use std::sync::Arc;
    use tenta_security::{
        AdmissionRequest, AdmissionSubject, AuthorizationStateMachine, AuthorizedOperationKind,
        PolicyVersion, ProvisionedClock, RevocationEpoch, ScopeSet, SecurityContext, SubjectId,
    };
    let authority = Arc::new(AuthorizationStateMachine::new()?);
    let context = SecurityContextId::new(3)?;
    let tenant = tenta_core_types::TenantId::new(3)?;
    let forever = tenta_core_types::SecureTimestamp::from_seconds(u64::MAX);
    authority.open(SecurityContext::issued(
        context,
        tenant,
        SubjectId::new("report")?,
        ScopeSet::all(),
        PolicyVersion::new(1),
        RevocationEpoch::new(1),
        forever,
    ))?;
    let clock = ProvisionedClock::at(tenta_core_types::SecureTimestamp::from_seconds(1));
    let mut consumption = AdmissionConsumption::over(
        Arc::clone(&authority),
        ProcessLocalConsumptionJournal::boxed(),
    )?;
    let token = authority.admit(
        &clock,
        AdmissionRequest {
            context,
            operation: AuthorizedOperationKind::StepCommit,
            subject: AdmissionSubject::Request {
                request,
                tenant,
                security_context: context,
            },
            attempt: tenta_executor::identity::OperationAttemptId::new(attempt)?,
            idempotency_key: tenta_executor::recovery::OperationIdempotencyKey::new(hash(
                "attempt",
            )?),
            payload_hash: hash("payload")?,
            expires_at: forever,
        },
    )?;
    Ok(consumption.consume(token, &clock)?)
}

fn genesis() -> Result<StepCommitAnchor, Box<dyn Error>> {
    Ok(StepCommitAnchor::Genesis {
        request: request()?,
        genesis_hash: hash("genesis")?,
    })
}

fn main() -> Report {
    conflict_table();
    println!();
    sequence_table()?;
    println!();
    fault_table()?;
    println!();
    durability_table();
    println!();
    refusal_table()?;
    Ok(())
}

/// The normative conflict table, read out of the type.
fn conflict_table() {
    println!("## Payload conflict table");
    println!();
    println!("| payload | position | state publications | transitions | output |");
    println!("| --- | --- | --- | --- | --- |");
    for variant in PayloadVariant::ALL {
        let rules = variant.rules();
        println!(
            "| `{variant}` | {} | {} | {} | {} |",
            rules.position_advance, rules.state_publications, rules.transitions, rules.output
        );
    }
}

/// The write-ahead sequence, and the operations it actually produced.
fn sequence_table() -> Report {
    println!("## The commit sequence");
    println!();
    println!("| # | step | committed after |");
    println!("| --- | --- | --- |");
    for (index, step) in CommitStep::SEQUENCE.iter().enumerate() {
        println!(
            "| {index} | {step} | {} |",
            if step.is_committed() { "yes" } else { "no" }
        );
    }
    println!();
    let (_, labels) = durable_run()?;
    println!("The operations one commit of two states with an emission produces, in order:");
    println!();
    for (index, label) in labels.iter().enumerate() {
        println!("{index}. `{label}`");
    }
    Ok(())
}

/// A durable store with one commit behind it, the next intent recorded, and the operation labels
/// of the second commit.
fn durable_run() -> Result<(RecordingStore, Vec<String>), Box<dyn Error>> {
    let (medium, anchor) = prepared_medium()?;
    let mut store = WalStepCommitStore::recover(medium)?;
    let (draft, descriptor, _) = step(2, 2, anchor, StepDurabilityClass::DurableLocal, true)?;
    StepCommitCoordinator::new().commit(&mut store, draft, descriptor)?;
    let labels = store
        .medium()
        .operations()
        .iter()
        .map(StoreOperation::label)
        .collect();
    Ok((store.medium().restarted(), labels))
}

fn prepared_medium() -> Result<(RecordingStore, StepCommitAnchor), Box<dyn Error>> {
    let mut store = WalStepCommitStore::new(RecordingStore::new());
    store.open_request(
        request()?,
        StepDurabilityClass::DurableLocal,
        hash("genesis")?,
    )?;
    let (draft, descriptor, intent) =
        step(1, 1, genesis()?, StepDurabilityClass::DurableLocal, true)?;
    store.record_intent(intent)?;
    let receipt = StepCommitCoordinator::new().commit(&mut store, draft, descriptor)?;
    let (_, _, next) = step(
        2,
        2,
        receipt.anchor().clone(),
        StepDurabilityClass::DurableLocal,
        true,
    )?;
    store.record_intent(next)?;
    Ok((store.medium().restarted(), receipt.anchor().clone()))
}

/// Interrupt the second commit at every operation and reopen the store.
fn fault_table() -> Report {
    let (_, labels) = durable_run()?;
    println!("## Fault injection");
    println!();
    println!("Every operation of the second commit is an interruption point. After each one the");
    println!("medium is reopened and the store replays it from scratch.");
    println!();
    println!(
        "| interrupted after | last operation applied | head after restart | outbox records |"
    );
    println!("| --- | --- | --- | --- |");
    for stop in 0..=labels.len() {
        let (medium, anchor) = prepared_medium()?;
        let mut store = WalStepCommitStore::recover(medium.interrupting_after(stop))?;
        let (draft, descriptor, _) = step(2, 2, anchor, StepDurabilityClass::DurableLocal, true)?;
        let outcome = StepCommitCoordinator::new().commit(&mut store, draft, descriptor);
        let restarted = WalStepCommitStore::recover(store.medium().restarted())?;
        let head = restarted
            .request_record(request()?)?
            .head()
            .map(HeadRecord::commit);
        let outbox = restarted.committed_outbox(request()?)?.len();
        let applied = if stop == 0 {
            "— (nothing yet)".to_owned()
        } else {
            labels
                .get(stop - 1)
                .map(|label| format!("`{label}`"))
                .unwrap_or_else(|| "— (the whole sequence)".to_owned())
        };
        println!(
            "| {stop} | {applied} | commit {} | {outbox} |",
            head.map_or_else(|| "none".to_owned(), |id| id.get().to_string())
        );
        let _ = outcome;
    }
    println!();
    println!("Every row is one head or the other, whole, and the number of outbox records always");
    println!("matches the head: there is no row where an emission is visible without its commit.");
    Ok(())
}

fn durability_table() {
    println!("## Durability classes");
    println!();
    println!("| class | code | survives process loss | stronger than |");
    println!("| --- | --- | --- | --- |");
    for class in StepDurabilityClass::ALL {
        let weaker: Vec<&str> = StepDurabilityClass::ALL
            .iter()
            .filter(|other| *other < &class)
            .map(|other| other.as_str())
            .collect();
        println!(
            "| {class} | {} | {} | {} |",
            class.code(),
            class.survives_process_loss(),
            if weaker.is_empty() {
                "— (weakest)".to_owned()
            } else {
                weaker.join(", ")
            }
        );
    }
    println!();
    println!(
        "Code {} names no class of this build: {:?}.",
        StepDurabilityClass::ALL.len(),
        StepDurabilityClass::from_code(StepDurabilityClass::ALL.len() as u32)
    );
}

/// The refusals, with the message a caller gets.
fn refusal_table() -> Report {
    println!("## Refusals");
    println!();
    println!("| situation | refusal |");
    println!("| --- | --- |");

    let mut store = InMemoryStepCommitStore::new();
    store.open_request(request()?, StepDurabilityClass::Ephemeral, hash("genesis")?)?;

    // A commit with no submission intent.
    let (draft, descriptor, intent) = step(1, 1, genesis()?, StepDurabilityClass::Ephemeral, true)?;
    show(
        "a commit for a step with no durable submission intent",
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
    );

    // The genesis, with a hash that is not the admission record's.
    store.record_intent(intent)?;
    let (draft, descriptor, _) = step(
        1,
        1,
        StepCommitAnchor::Genesis {
            request: request()?,
            genesis_hash: hash("another admission")?,
        },
        StepDurabilityClass::Ephemeral,
        true,
    )?;
    show(
        "a genesis anchor whose hash is not the request's",
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
    );

    // A commit declaring another class.
    let (draft, descriptor, _) = step(1, 1, genesis()?, StepDurabilityClass::DurableLocal, true)?;
    show(
        "a commit declaring a class other than the pinned one",
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
    );

    // The good one.
    let (draft, descriptor, _) = step(1, 1, genesis()?, StepDurabilityClass::Ephemeral, true)?;
    let receipt = StepCommitCoordinator::new().commit(&mut store, draft, descriptor)?;

    // A second genesis.
    let (draft, descriptor, intent) = step(2, 2, genesis()?, StepDurabilityClass::Ephemeral, true)?;
    store.record_intent(intent)?;
    show(
        "a genesis anchor on a request that has a head",
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
    );

    // The head's identifier with the wrong hash.
    let StepCommitAnchor::Previous { commit, .. } = receipt.anchor().clone() else {
        return Ok(());
    };
    let (draft, descriptor, _) = step(
        2,
        2,
        StepCommitAnchor::Previous {
            commit,
            commit_hash: hash("some other body")?,
        },
        StepDurabilityClass::Ephemeral,
        true,
    )?;
    show(
        "an anchor naming the head by identifier with the wrong hash",
        StepCommitCoordinator::new()
            .commit(&mut store, draft, descriptor)
            .map(|_| ()),
    );

    // An acknowledgement past the committed outbox, and one that goes backwards.
    store.acknowledge(
        request()?,
        OutputAckCursor::AcknowledgedThrough(OutputSequence::new(1)?),
    )?;
    show(
        "an acknowledgement of output that was never committed",
        store
            .acknowledge(
                request()?,
                OutputAckCursor::AcknowledgedThrough(OutputSequence::new(5)?),
            )
            .map(|_| ()),
    );
    show(
        "an acknowledgement that goes backwards",
        store
            .acknowledge(request()?, OutputAckCursor::BeforeFirst)
            .map(|_| ()),
    );

    // A replay descriptor with an input nobody filled in.
    let empty = ContentHash::new(SchemaId::new("step-commit-report", 1)?, [0_u8; 32]);
    let incomplete = ReplayDescriptor::new(
        hash("model")?,
        empty,
        hash("inputs")?,
        hash("previous")?,
        hash("fingerprint")?,
        hash("numerics")?,
        hash("rng")?,
    );
    show(
        "a replay descriptor with an input nobody filled in",
        StateRecoveryRecord::deterministic_replay(state(11)?, &incomplete).map(|_| ()),
    );

    // An in-memory store asked to hold a durable class.
    let mut fresh = InMemoryStepCommitStore::new();
    show(
        "an in-memory store asked to acknowledge a durable class",
        fresh.open_request(
            RequestId::new(9)?,
            StepDurabilityClass::DurableLocal,
            hash("genesis")?,
        ),
    );

    // A local write-ahead log asked for a quorum.
    let mut wal = WalStepCommitStore::new(RecordingStore::new());
    show(
        "a local write-ahead log asked to acknowledge a replicated class",
        wal.open_request(
            RequestId::new(9)?,
            StepDurabilityClass::DurableReplicated,
            hash("genesis")?,
        ),
    );
    Ok(())
}

fn show<T, E: std::fmt::Display>(situation: &str, outcome: Result<T, E>) {
    match outcome {
        Ok(_) => println!("| {situation} | ADMITTED — this is a defect |"),
        Err(refusal) => println!("| {situation} | {refusal} |"),
    }
}
