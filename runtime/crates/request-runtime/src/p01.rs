// =============================================================================
// File: p01.rs
// Description: The synthetic request surface TF-P01-015 left, now standing on the real transaction.
// Example: RequestRuntime::new().create(SecurityScope::new(1, 1))
// =============================================================================

//! `TF-P01-015` needed something that could hold a request's steps and its output and move an
//! anchor forward atomically. It got a hundred and seventy-six lines: a state store, a map from
//! anchor to output bytes, and a `commit` that wrote to both.
//!
//! This card does not delete that surface — `crates/model-runtime/`'s smoke example is written
//! against it — but it moves it onto the transaction underneath, and one thing genuinely changes as
//! a result. The output map is gone. A committed output now lives in the outbox of a real
//! [`crate::store::StepCommitStore`], addressed by a fragment in a [`crate::outbox::StepOutboxRecord`]
//! that only exists behind a commit. So "the output of an uncommitted step is not visible" stopped
//! being a property of the order of two inserts and became a property of where the output lives.
//!
//! What is the same: every method, every error, every observable answer, and the example's numbers.
//!
//! Two things here are the facade's own bookkeeping and are worth naming rather than hiding. The
//! checkpoints in the payload are derived from the publication bytes, because a synthetic step has
//! no sampler and no detokenizer to check point; and the output bytes are carried as an artifact
//! fragment addressing a content-addressed payload, because a `StepOutboxRecord` holds text and
//! artifacts and a P01 output is neither.

use crate::address::address_of;
use crate::canonical::{CanonicalWriter, schema};
use crate::commit::{CommittedSafePoint, StepCommitDraft};
use crate::consumption::{AdmissionConsumption, ProcessLocalConsumptionJournal};
use crate::coordinator::StepCommitCoordinator;
use crate::error::StepCommitRefusal;
use crate::identity::{
    AdmissionBinding, OutputSequence, StatefulWorkloadKind, StepCommitAnchor, StepCommitId,
};
use crate::outbox::{ArtifactOutboxFragment, StepOutboxRecord, StepOutputFragment};
use crate::payload::{
    DecodeStepPayload, PrefillChunkPayload, StepCommitPayload, StepPositionAdvance,
};
use crate::publication::{
    CommittedStatePublication, StatePublicationContract, StateRecoveryRecord,
};
use crate::resume::{
    CanonicalResumeDescriptor, Checkpoint, CheckpointKind, ResumeCheckpointPayload,
};
use crate::store::{InMemoryStepCommitStore, StepCommitStore};
use crate::verify::{SubmissionIntent, expected_fingerprint};
use std::collections::BTreeMap;
use std::fmt;
use std::sync::Arc;
use tenta_core_types::{
    ContentHash, RequestId, SecurityContextId, StateVersion, StepDurabilityClass, StepId,
};
use tenta_security::{
    AdmissionRequest, AdmissionSubject, AuthorizationStateMachine, AuthorizedOperationKind,
    CanonicalWriter as SecurityWriter, PolicyVersion, ProvisionedClock, RevocationEpoch, ScopeSet,
    SecureTimestamp, SecurityContext, SubjectId,
};
use tenta_state::encoding::NumericalLineage;
use tenta_state::identity::StateRange;
use tenta_state::{
    PreparedState, Publication, SecurityScope, StateAnchor, StateError, StateStore, StepKind,
};

pub const MAX_OUTPUT_BYTES: usize = 1024 * 1024;

/// A step that has been checked and not yet committed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedStep {
    state: PreparedState,
    output: Vec<u8>,
}

impl PreparedStep {
    #[must_use]
    pub const fn next_anchor(&self) -> StateAnchor {
        self.state.next_anchor()
    }
}

/// One scope's bookkeeping for the transaction underneath.
#[derive(Debug)]
struct ScopeRecord {
    request: RequestId,
    context: SecurityContextId,
    next_step: u64,
    next_commit: u64,
    anchor: StepCommitAnchor,
    token: u64,
}

/// The P01 surface, over the real transaction.
#[derive(Debug)]
pub struct RequestRuntime {
    state: StateStore,
    store: InMemoryStepCommitStore,
    coordinator: StepCommitCoordinator,
    /// The authorization machine every step's token comes from.
    ///
    /// `TF-P02-018` built it, and wiring it in here is what stops it being a set of types nobody
    /// calls: the P01 surface now opens a context, issues a live token per step, **spends it in the
    /// authoritative store** and puts its identity in the commit. The whole chain is exercised by
    /// `crates/model-runtime`'s smoke example.
    ///
    /// Behind an `Arc` because [`crate::consumption::AdmissionConsumption`] holds a handle to the
    /// same machine: the live check that decides a consumption is taken inside the consuming
    /// transaction, and a second machine would be a second order of admissions and revocations for
    /// one `SecurityContextId`.
    authority: Arc<AuthorizationStateMachine>,
    /// Where this surface's tokens are spent. One per surface, over the same process-local journal
    /// its `Ephemeral` step commit store uses.
    ///
    /// `Option`, and fail-closed rather than infallible. `AdmissionConsumption::over` refuses
    /// exactly what its journal's `read` refuses; a journal that was just created holds nothing to
    /// read, so in practice this is always `Some`. But `new` returns `Self` — the P01 surface
    /// `crates/model-runtime` compiles against has no error to return — and this crate denies
    /// `panic`, `unwrap` and `expect` outside tests. So the absence is carried to the one place
    /// that has a refusal to give: a step with nowhere to spend its token does not commit.
    consumption: Option<AdmissionConsumption>,
    clock: ProvisionedClock,
    scopes: BTreeMap<SecurityScope, ScopeRecord>,
    /// The bytes an artifact fragment addresses. Content-addressed, so a fragment names them and
    /// the fragment only exists behind a commit.
    payloads: BTreeMap<Vec<u8>, Vec<u8>>,
    /// When the credential this surface issues its contexts under expires.
    ///
    /// One value, read twice: [`Self::create`] issues the `SecurityContext` with it, and
    /// [`Self::issue_admission`] puts it on every token. Written as a literal in both places it
    /// would be two facts that must agree and can be changed one at a time, which is the shape
    /// this tree keeps paying for — and a token that outlives its credential is refused by
    /// `tenta-security`, so the two disagreeing is not a cosmetic problem.
    credential_expiry: SecureTimestamp,
}

impl RequestRuntime {
    pub fn new() -> Result<Self, crate::error::StepCommitRefusal> {
        let authority = Arc::new(
            AuthorizationStateMachine::new()
                .map_err(crate::error::StepCommitRefusal::Authorization)?,
        );
        let consumption = AdmissionConsumption::over(
            Arc::clone(&authority),
            ProcessLocalConsumptionJournal::boxed(),
        )
        .ok();
        Ok(Self {
            state: StateStore::new(),
            store: InMemoryStepCommitStore::ephemeral(),
            coordinator: StepCommitCoordinator::new(),
            authority,
            consumption,
            // A provisioned clock: this surface has no trusted time source of its own, and the
            // alternative — the process clock — is what `SecureTimestamp` exists to refuse.
            clock: ProvisionedClock::at(SecureTimestamp::from_seconds(1_000)),
            scopes: BTreeMap::new(),
            payloads: BTreeMap::new(),
            // The P01 surface has no credential authority behind it and issues its own context;
            // this is that context's credential expiry, and it is what every token it mints
            // expires at.
            credential_expiry: SecureTimestamp::from_seconds(u64::MAX),
        })
    }

    pub fn create(&mut self, scope: SecurityScope) -> Result<StateAnchor, RuntimeError> {
        let anchor = self.state.create(scope).map_err(RuntimeError::State)?;
        let request = RequestId::new(scope.request_id).map_err(|_| RuntimeError::ZeroIdentity)?;
        let context =
            SecurityContextId::new(scope.tenant_id).map_err(|_| RuntimeError::ZeroIdentity)?;
        let genesis_hash = Self::hash("p01-genesis", scope.tenant_id, scope.request_id)
            .map_err(RuntimeError::Transaction)?;
        self.store
            .open_request(
                request,
                StepDurabilityClass::Ephemeral,
                genesis_hash.clone(),
            )
            .map_err(RuntimeError::Transaction)?;
        let context_id =
            SecurityContextId::new(scope.tenant_id).map_err(|_| RuntimeError::ZeroIdentity)?;
        let tenant = tenta_core_types::TenantId::new(scope.tenant_id)
            .map_err(|_| RuntimeError::ZeroIdentity)?;
        self.authority
            .open(SecurityContext::issued(
                context_id,
                tenant,
                SubjectId::new("p01").map_err(RuntimeError::Authorization)?,
                ScopeSet::all(),
                PolicyVersion::new(1),
                RevocationEpoch::new(1),
                self.credential_expiry,
            ))
            .map_err(RuntimeError::Authorization)?;
        self.scopes.insert(
            scope,
            ScopeRecord {
                request,
                context,
                next_step: 1,
                next_commit: 1,
                anchor: StepCommitAnchor::Genesis {
                    request,
                    genesis_hash,
                },
                token: 1,
            },
        );
        Ok(anchor)
    }

    pub fn prepare(
        &self,
        scope: SecurityScope,
        anchor: StateAnchor,
        step: StepKind,
        publications: Vec<Publication>,
        output: Vec<u8>,
    ) -> Result<PreparedStep, RuntimeError> {
        if output.len() > MAX_OUTPUT_BYTES {
            return Err(RuntimeError::OutputLimitExceeded);
        }
        let state = self
            .state
            .prepare(scope, anchor, step, publications)
            .map_err(RuntimeError::State)?;
        Ok(PreparedStep { state, output })
    }

    pub fn commit(
        &mut self,
        scope: SecurityScope,
        prepared: PreparedStep,
    ) -> Result<StateAnchor, RuntimeError> {
        if prepared.state.scope() != scope {
            return Err(RuntimeError::State(StateError::UnknownScope));
        }
        if !self.scopes.contains_key(&scope) {
            return Err(RuntimeError::State(StateError::UnknownScope));
        }
        let expected_version = StateVersion::from_raw(
            self.state
                .runtime()
                .published(self.state_id(scope)?)
                .map_err(|_| RuntimeError::State(StateError::UnknownScope))?
                .get(),
        );
        let state_id = self.state_id(scope)?;
        let epoch = self
            .state
            .writer_epoch(scope)
            .ok_or(RuntimeError::State(StateError::UnknownScope))?;
        let kind = prepared.state.step();
        let output_bytes = prepared.output.clone();

        // The state half first: the P01 store is still the one that moves the logical version, and
        // a refused commit there leaves nothing behind here.
        let next_anchor = self
            .state
            .commit(prepared.state)
            .map_err(RuntimeError::State)?;

        self.record_step(
            scope,
            state_id,
            kind,
            expected_version,
            StateVersion::from_raw(next_anchor.version),
            epoch,
            output_bytes,
        )
        .map_err(RuntimeError::Transaction)?;
        Ok(next_anchor)
    }

    /// The output of a committed step.
    ///
    /// It is read out of the committed outbox. An anchor whose step was not committed has no record
    /// there, which is the same answer P01 gave and a different reason for it.
    pub fn output(&self, scope: SecurityScope, anchor: StateAnchor) -> Result<&[u8], RuntimeError> {
        let record = self
            .scopes
            .get(&scope)
            .ok_or(RuntimeError::OutputNotCommitted)?;
        let sequence =
            OutputSequence::new(anchor.version).map_err(|_| RuntimeError::OutputNotCommitted)?;
        let outbox = self
            .store
            .committed_outbox(record.request)
            .map_err(|_| RuntimeError::OutputNotCommitted)?;
        for entry in outbox {
            if entry.first_sequence() != sequence {
                continue;
            }
            let Some(StepOutputFragment::Artifact(fragment)) = entry.fragments().first() else {
                continue;
            };
            return self
                .payloads
                .get(fragment.content().digest().as_slice())
                .map(Vec::as_slice)
                .ok_or(RuntimeError::OutputNotCommitted);
        }
        Err(RuntimeError::OutputNotCommitted)
    }

    #[must_use]
    pub const fn state(&self) -> &StateStore {
        &self.state
    }

    /// The transaction store underneath, for a caller that wants the real surface.
    #[must_use]
    pub const fn transactions(&self) -> &InMemoryStepCommitStore {
        &self.store
    }

    fn state_id(
        &self,
        scope: SecurityScope,
    ) -> Result<tenta_state::identity::StateId, RuntimeError> {
        self.state
            .state_id(scope)
            .ok_or(RuntimeError::State(StateError::UnknownScope))
    }

    #[allow(clippy::too_many_arguments)]
    fn record_step(
        &mut self,
        scope: SecurityScope,
        state_id: tenta_state::identity::StateId,
        kind: StepKind,
        expected_version: StateVersion,
        published_version: StateVersion,
        epoch: tenta_core_types::WriterEpoch,
        output: Vec<u8>,
    ) -> Result<(), StepCommitRefusal> {
        let record = self
            .scopes
            .get(&scope)
            .ok_or(StepCommitRefusal::UnknownRequest {
                request: RequestId::new(scope.request_id)?,
            })?;
        let request = record.request;
        let context = record.context;
        let step = StepId::new(record.next_step)?;
        let commit_id = StepCommitId::new(record.next_commit)?;
        let anchor = record.anchor.clone();
        let token = record.token;

        let lineage_root = NumericalLineage::exact().root()?;
        let error_contract = tenta_state::encoding::StateErrorContractId::new(1)?;
        let contract =
            StatePublicationContract::new(state_id, expected_version, epoch, error_contract);
        let publication = CommittedStatePublication::new(
            state_id,
            expected_version,
            published_version,
            epoch,
            lineage_root.clone(),
            error_contract,
            Self::hash("p01-encoding-map", state_id.get(), published_version.get())?,
            tenta_memory::RepresentationGeneration::initial(),
            Self::hash("p01-replica-set", state_id.get(), published_version.get())?,
            None,
        );
        let recovery = StateRecoveryRecord::DurableCheckpoint {
            state: state_id,
            checkpoint: Self::hash("p01-checkpoint", state_id.get(), published_version.get())?,
            manifest: Self::hash("p01-manifest", state_id.get(), published_version.get())?,
        };

        let (workload, payload, checkpoints) =
            Self::payload_for(kind, state_id, published_version)?;
        let descriptor = CanonicalResumeDescriptor::seal(request, step, workload, checkpoints)?;
        let lineages = vec![(state_id, lineage_root)];
        let safe_point = CommittedSafePoint::new(
            request,
            step,
            workload,
            vec![(state_id, published_version)],
            lineages.clone(),
            expected_fingerprint(&lineages)?,
            StepPositionAdvance::WorkloadAdvanced,
            address_of(&descriptor)?,
        );
        let safe_point = safe_point?;

        let outbox = if output.is_empty() {
            None
        } else {
            let content = Self::hash_bytes("p01-output", &output)?;
            self.payloads
                .insert(content.digest().to_vec(), output.clone());
            Some(StepOutboxRecord::new(
                request,
                OutputSequence::new(published_version.get())?,
                vec![StepOutputFragment::Artifact(ArtifactOutboxFragment::new(
                    "p01-output",
                    1,
                    content,
                ))],
            )?)
        };

        // The epoch the intent is resolved under, and the one the draft below names. One value,
        // read twice, so the verifier's comparison of the two is a comparison of the same thing.
        let plan_epoch = tenta_core_types::PlanEpoch::from_raw(1);
        self.store.record_intent(SubmissionIntent::record(
            request,
            step,
            plan_epoch,
            vec![contract.clone()],
        )?)?;
        // The body the admission is issued for. A token is a permission for one body, so the hash
        // is taken before the draft is built and the draft carries the token that names it.
        let draft_hash = {
            let mut writer = SecurityWriter::new();
            writer.text("p01-step-commit");
            writer.u64(request.get());
            writer.u64(step.get());
            writer.u64(commit_id.get());
            writer.u64(published_version.get());
            writer.hash(tenta_core_types::SchemaId::new("p01-step-commit", 1)?)?
        };
        // Minted and then **spent**, in that order and in one place. Until 2026-08-25 the draft
        // below took a live token and dropped it with the commit — issued, never consumed, and
        // recorded in `AbandonedAdmissions` as such. What the commit carries now is the identity of
        // a permission that no longer exists.
        let minted = self.issue_admission(context, request, token, &draft_hash)?;
        let clock = self.clock;
        let authorization = self
            .consumption
            .as_mut()
            .ok_or(StepCommitRefusal::ConsumptionHasNowhereToGo {
                store: "the P01 surface's step commit store".to_owned(),
            })?
            .consume(minted, &clock)?;
        let draft = StepCommitDraft {
            request,
            step,
            idempotency_key: commit_id,
            expected_previous_commit: anchor,
            plan_epoch,
            durability: StepDurabilityClass::Ephemeral,
            authorization,
            safe_point,
            payload,
            expected_state_publications: vec![contract],
            state_publications: vec![publication],
            state_recovery: vec![recovery],
            output: outbox,
        };
        let receipt = self
            .coordinator
            .commit(&mut self.store, draft, descriptor)?;

        let record = self
            .scopes
            .get_mut(&scope)
            .ok_or(StepCommitRefusal::UnknownRequest { request })?;
        record.next_step += 1;
        record.next_commit += 1;
        record.token += 1;
        record.anchor = receipt.anchor().clone();
        Ok(())
    }

    /// Issues the token for one step, live, from the authorization machine.
    ///
    /// It goes through the same path any other caller would: the machine reads the published policy
    /// and epoch under its own lock and hands back a linear token, which is then moved into the
    /// draft. There is no way to make one here without it.
    fn issue_admission(
        &self,
        context: SecurityContextId,
        request: RequestId,
        token: u64,
        payload_hash: &ContentHash,
    ) -> Result<AdmissionBinding, StepCommitRefusal> {
        self.authority
            .admit(
                &self.clock,
                AdmissionRequest {
                    context,
                    operation: AuthorizedOperationKind::StepCommit,
                    subject: AdmissionSubject::Request {
                        request,
                        tenant: tenta_core_types::TenantId::new(context.get())?,
                        security_context: context,
                    },
                    attempt: tenta_executor::identity::OperationAttemptId::new(token).map_err(
                        |_| StepCommitRefusal::ZeroIdentity {
                            subject: "operation attempt",
                        },
                    )?,
                    idempotency_key: tenta_executor::recovery::OperationIdempotencyKey::new(
                        payload_hash.clone(),
                    ),
                    // From the credential, not a literal. The two must agree, and they agree
                    // because they are one field.
                    payload_hash: payload_hash.clone(),
                    expires_at: self.credential_expiry,
                },
            )
            .map_err(StepCommitRefusal::Authorization)
    }

    /// A payload for a synthetic step. The checkpoints are derived from what the step published,
    /// because there is no sampler or detokenizer here to checkpoint.
    fn payload_for(
        kind: StepKind,
        state: tenta_state::identity::StateId,
        version: StateVersion,
    ) -> Result<
        (
            StatefulWorkloadKind,
            StepCommitPayload,
            ResumeCheckpointPayload,
        ),
        StepCommitRefusal,
    > {
        let point = |label: &str, kind: CheckpointKind| -> Result<Checkpoint, StepCommitRefusal> {
            Ok(Checkpoint::new(
                kind,
                Self::hash(label, state.get(), version.get())?,
            ))
        };
        match kind {
            StepKind::PrefillChunk => {
                let range = StateRange::of(0, version.get())?;
                let preprocessing = point("p01-preprocessing", CheckpointKind::Preprocessing)?;
                let position = point("p01-position", CheckpointKind::Position)?;
                Ok((
                    StatefulWorkloadKind::PrefillChunk,
                    StepCommitPayload::PrefillChunk(PrefillChunkPayload::new(
                        range,
                        preprocessing.clone(),
                        position.clone(),
                    )?),
                    ResumeCheckpointPayload::PrefillChunk {
                        committed_range: range,
                        preprocessing,
                        position,
                    },
                ))
            }
            StepKind::Decode => {
                let rng = point("p01-rng", CheckpointKind::Rng)?;
                let sampler = point("p01-sampler", CheckpointKind::Sampler)?;
                let constraints = point("p01-constraints", CheckpointKind::Constraint)?;
                let speculation = point("p01-speculation", CheckpointKind::Speculation)?;
                let detokenizer = point("p01-detokenizer", CheckpointKind::Detokenizer)?;
                Ok((
                    StatefulWorkloadKind::Decode,
                    StepCommitPayload::Decode(DecodeStepPayload::new(
                        Vec::new(),
                        rng.clone(),
                        sampler.clone(),
                        constraints.clone(),
                        speculation.clone(),
                        detokenizer.clone(),
                    )?),
                    ResumeCheckpointPayload::Decode {
                        rng,
                        sampler,
                        constraints,
                        speculation,
                        detokenizer,
                    },
                ))
            }
        }
    }

    fn hash(label: &str, first: u64, second: u64) -> Result<ContentHash, StepCommitRefusal> {
        let mut writer = CanonicalWriter::new();
        writer.text(label);
        writer.u64(first);
        writer.u64(second);
        writer.hash(schema("p01-synthetic", 1)?)
    }

    fn hash_bytes(label: &str, bytes: &[u8]) -> Result<ContentHash, StepCommitRefusal> {
        let mut writer = CanonicalWriter::new();
        writer.text(label);
        writer.bytes(bytes);
        writer.hash(schema("p01-synthetic", 1)?)
    }
}

/// Every refusal of the P01 surface.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RuntimeError {
    State(StateError),
    OutputLimitExceeded,
    DuplicateOutput,
    OutputNotCommitted,
    /// A scope naming a zero tenant or a zero request.
    ZeroIdentity,
    /// The authorization machine refused. New with the move onto a real token.
    Authorization(tenta_security::SecurityRefusal),
    /// The transaction underneath refused. New with the move onto the real commit.
    Transaction(StepCommitRefusal),
}

impl fmt::Display for RuntimeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::State(error) => write!(formatter, "{error}"),
            Self::Transaction(error) => write!(formatter, "{error}"),
            Self::Authorization(error) => write!(formatter, "{error}"),
            other => write!(formatter, "{other:?}"),
        }
    }
}

impl std::error::Error for RuntimeError {}
