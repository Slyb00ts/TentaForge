// =============================================================================
// File: ownership.rs
// Description: The control plane's ownership store: one owner per request, decided by one CAS.
// Example: let published = store.publish(request, expectation, authority, &clock, &group)?;
// =============================================================================

//! This is where a split brain is made impossible rather than unlikely.
//!
//! Publishing ownership is a **separate operation** from the import. It takes its own live check,
//! its own [`tenta_security::AdmissionBinding`] of kind `HandoffPublish`, its own
//! [`tenta_security::OperationIntent`], and it compares the whole owner record — the handoff epoch,
//! the full canonical `StateVersionSet`, the target activation set, the import identity, the body
//! hash, the proof identity, the incarnation and the security claims — before it writes anything.
//!
//! ## Where the compare happens (corrected 2026-08-22)
//!
//! The compare used to read a `BTreeMap` this store filled when it was opened. That excluded two
//! threads sharing one store and **did not** exclude two stores opened on one directory: both
//! published, and the second overwrote the first. The compare is now taken on the medium, in two
//! layers with two different jobs:
//!
//! 1. a **read of the medium** before anything is spent, so a publication offered against a request
//!    that already has an owner is refused having written no bytes and having spent no token;
//! 2. an **exclusive install** — [`crate::exclusion::ExclusiveRecordMedium::install_exclusive`],
//!    `link(2)` on a directory — as the decision itself, so two processes that both passed the read
//!    at the same instant are separated by the kernel and not by a cache.
//!
//! A loser of layer 2 has already consumed its `HandoffPublish` token, because the card's contract
//! fixes the order "consume, then publish". What that leaves is the orphan chapter 29 describes: a
//! consumed admission, an immutable intent, and no publication. It is never a second owner.
//! `owner_cas_across_two_processes_publishes_exactly_one_owner` runs it in two real processes and
//! `two_stores_on_one_directory_cannot_both_publish` runs the sequential shape of it.
//!
//! Every read of an owner — [`OwnershipStore::owner_of`], [`OwnershipStore::owns`] — goes to the
//! medium for the same reason. This store remembers no owner at all.
//!
//! ## Membership at the moment of publication
//!
//! `TF-P02-026` left "agreement on membership at the moment of the collective, rather than at the
//! moment the communicator was created". The handoff needs the same thing one step earlier: an
//! owner that is not a member of the group at the applied epoch is not an owner. So the CAS takes a
//! [`Communicator`] and asks it — [`Communicator::check_active`], [`Communicator::check_epoch`] and
//! [`Communicator::rank_of`] — rather than keeping a second member list here.

use crate::body::HandoffDurabilityProof;
use crate::claims::ImmutableHandoffClaims;
use crate::epoch::{HandoffEpochMachine, HandoffPhase};
use crate::error::{HandoffError, HandoffErrorKind, HandoffResult, OwnerField};
use crate::exclusion::{ExclusiveInstall, ExclusiveRecordMedium};
use crate::identity::{HandoffDurabilityProofId, HandoffEpoch, HandoffImportCommitId};
use crate::versions::{StateRepresentationActivationSet, StateVersionSet};
use crate::wire::{decode_owner_record, encode_owner_record};
use std::collections::BTreeMap;
use tenta_collectives::Communicator;
use tenta_core_types::{
    ContentAddress, ContentHash, RequestId, SecureClock, SecurityContextId, TenantId,
};
use tenta_executor::identity::BackendIncarnationId;
use tenta_security::{
    AdmissionBinding, AuthoritativeStore, AuthorizationStateMachine, AuthorizedOperationKind,
    OperationIntent, OperationStore,
};
use tenta_security::{AuthorizedBody, payload_hash};
use tenta_state::StateNumericalFingerprint;
use tenta_transport::plane::TransportNodeId;

/// The name one request's owner record lives under.
#[must_use]
pub fn owner_record_name(request: RequestId) -> String {
    format!("handoff-owner-{}", request.get())
}

/// Who owns one request, and everything the compare-and-swap compares.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistributedOwnerRecord {
    request: RequestId,
    tenant: TenantId,
    security_context: SecurityContextId,
    security_claims: ContentAddress<ImmutableHandoffClaims>,
    owner: TransportNodeId,
    handoff_epoch: HandoffEpoch,
    state_versions: StateVersionSet,
    target_representation_activations: StateRepresentationActivationSet,
    state_numerical_fingerprint: StateNumericalFingerprint,
    import_commit: HandoffImportCommitId,
    import_body_hash: ContentHash,
    durability_proof: HandoffDurabilityProofId,
    target_backend_incarnation: BackendIncarnationId,
}

impl DistributedOwnerRecord {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        request: RequestId,
        tenant: TenantId,
        security_context: SecurityContextId,
        security_claims: ContentAddress<ImmutableHandoffClaims>,
        owner: TransportNodeId,
        handoff_epoch: HandoffEpoch,
        state_versions: StateVersionSet,
        target_representation_activations: StateRepresentationActivationSet,
        state_numerical_fingerprint: StateNumericalFingerprint,
        import_commit: HandoffImportCommitId,
        import_body_hash: ContentHash,
        durability_proof: HandoffDurabilityProofId,
        target_backend_incarnation: BackendIncarnationId,
    ) -> Self {
        Self {
            request,
            tenant,
            security_context,
            security_claims,
            owner,
            handoff_epoch,
            state_versions,
            target_representation_activations,
            state_numerical_fingerprint,
            import_commit,
            import_body_hash,
            durability_proof,
            target_backend_incarnation,
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn tenant(&self) -> TenantId {
        self.tenant
    }

    #[must_use]
    pub const fn security_context(&self) -> SecurityContextId {
        self.security_context
    }

    #[must_use]
    pub const fn security_claims(&self) -> &ContentAddress<ImmutableHandoffClaims> {
        &self.security_claims
    }

    #[must_use]
    pub const fn owner(&self) -> TransportNodeId {
        self.owner
    }

    #[must_use]
    pub const fn handoff_epoch(&self) -> HandoffEpoch {
        self.handoff_epoch
    }

    #[must_use]
    pub const fn state_versions(&self) -> &StateVersionSet {
        &self.state_versions
    }

    #[must_use]
    pub const fn target_representation_activations(&self) -> &StateRepresentationActivationSet {
        &self.target_representation_activations
    }

    #[must_use]
    pub const fn state_numerical_fingerprint(&self) -> &StateNumericalFingerprint {
        &self.state_numerical_fingerprint
    }

    #[must_use]
    pub const fn import_commit(&self) -> HandoffImportCommitId {
        self.import_commit
    }

    #[must_use]
    pub const fn import_body_hash(&self) -> &ContentHash {
        &self.import_body_hash
    }

    #[must_use]
    pub const fn durability_proof(&self) -> HandoffDurabilityProofId {
        self.durability_proof
    }

    #[must_use]
    pub const fn target_backend_incarnation(&self) -> BackendIncarnationId {
        self.target_backend_incarnation
    }

    /// The canonical hash the `HandoffPublish` token's payload binds.
    ///
    /// Taken by [`tenta_security::payload_hash`], which is the function the authorization state
    /// machine issued the token under. A second hash of the same body computed here would be the
    /// pair that must agree and is changed one at a time.
    pub fn canonical_hash(&self) -> HandoffResult<ContentHash> {
        Ok(payload_hash(AuthorizedOperationKind::HandoffPublish, self)?)
    }

    /// Which of the nine clauses differs from `expected`, in [`OwnerField::ALL`]'s order.
    ///
    /// One list, read by the comparison and by the report. This is the **caller-side half** of the
    /// enforcement, not the whole of it: the other half is the authority-issued token, whose
    /// `payload_hash` covers the entire record — `request`, `tenant`, `security_context` and
    /// `owner` included — and is compared in [`OwnershipStore::publish`]. A tenth clause added to
    /// the record and forgotten here would still be covered by that hash; what walking
    /// `OwnerField::ALL` buys is a refusal that *names* the clause.
    #[must_use]
    pub fn first_difference(&self, expected: &Self) -> Option<OwnerField> {
        for field in OwnerField::ALL {
            let same = match field {
                OwnerField::HandoffEpoch => self.handoff_epoch == expected.handoff_epoch,
                OwnerField::StateVersionSet => {
                    self.state_versions.canonical_hash() == expected.state_versions.canonical_hash()
                }
                OwnerField::ActivationSet => {
                    self.target_representation_activations.canonical_root()
                        == expected.target_representation_activations.canonical_root()
                }
                OwnerField::ImportCommit => self.import_commit == expected.import_commit,
                OwnerField::ImportBodyHash => self.import_body_hash == expected.import_body_hash,
                OwnerField::DurabilityProof => self.durability_proof == expected.durability_proof,
                OwnerField::BackendIncarnation => {
                    self.target_backend_incarnation == expected.target_backend_incarnation
                }
                OwnerField::SecurityClaims => self.security_claims == expected.security_claims,
                OwnerField::StateFingerprint => {
                    self.state_numerical_fingerprint == expected.state_numerical_fingerprint
                }
            };
            if !same {
                return Some(field);
            }
        }
        None
    }
}

impl AuthorizedBody for DistributedOwnerRecord {
    /// The whole record. It has no authorization field, so nothing is excluded — which is what
    /// chapter 33 asks: the payload hash covers the body and excludes only the authorization.
    fn write_canonical_without_authorization(&self, writer: &mut tenta_security::CanonicalWriter) {
        writer.text("distributed-owner-record");
        writer.u64(self.request.get());
        writer.u64(self.tenant.get());
        writer.u64(self.security_context.get());
        writer.digest(self.security_claims.hash());
        writer.u64(self.owner.get());
        writer.u64(self.handoff_epoch.get());
        writer.digest(self.state_versions.canonical_hash());
        writer.digest(self.target_representation_activations.canonical_root());
        writer.digest(self.state_numerical_fingerprint.hash());
        writer.u64(self.import_commit.get());
        writer.digest(&self.import_body_hash);
        writer.u64(self.durability_proof.get());
        writer.u64(self.target_backend_incarnation.get());
    }
}

/// One publication attempt: the record and the token that authorises it.
///
/// The token is held by value and is moved into the store. There is no way to keep it.
#[derive(Debug)]
pub struct HandoffPublishRequest {
    owner: DistributedOwnerRecord,
    authorization: AdmissionBinding,
}

impl HandoffPublishRequest {
    #[must_use]
    pub const fn new(owner: DistributedOwnerRecord, authorization: AdmissionBinding) -> Self {
        Self {
            owner,
            authorization,
        }
    }

    #[must_use]
    pub const fn owner(&self) -> &DistributedOwnerRecord {
        &self.owner
    }

    #[must_use]
    pub fn into_parts(self) -> (DistributedOwnerRecord, AdmissionBinding) {
        (self.owner, self.authorization)
    }
}

/// What one successful publication produced.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedOwner {
    request: RequestId,
    owner: TransportNodeId,
    admission: u64,
}

impl PublishedOwner {
    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn owner(&self) -> TransportNodeId {
        self.owner
    }

    /// The token identity this publication spent. What a retry reads the intent under.
    #[must_use]
    pub const fn admission(&self) -> u64 {
        self.admission
    }
}

/// The control plane's ownership store.
///
/// **The declared limitation, with its exact boundary.** Chapter 28 requires the control plane's
/// authoritative state to live in a replicated store with strong consistency, and this is one local
/// medium.
///
/// What the exclusion covers: every writer that installs owner records into **one directory**, over
/// any number of store instances, threads and processes on **one host and one filesystem**, proved
/// by `owner_cas_across_two_processes_publishes_exactly_one_owner` in two real processes.
///
/// What it does not cover: two directories, which are two authorities and where nothing prevents
/// two owners; a network filesystem, since nothing here has been run on NFS and `link(2)`'s
/// guarantee there is a claim this card has not measured; and the `HandoffPublish` token itself
/// across processes, since each process replays its own consumption journal. It is **not** a
/// replicated control plane. The card asks for exactly this limitation to be written down rather
/// than implied, and the evidence records it.
#[derive(Debug)]
pub struct OwnershipStore<M: ExclusiveRecordMedium> {
    medium: M,
    operations: OperationStore,
    proofs: BTreeMap<u64, HandoffDurabilityProof>,
}

impl<M: ExclusiveRecordMedium> OwnershipStore<M> {
    /// Opens a store over a medium.
    ///
    /// It reads nothing here, because it caches nothing: there is no list of known requests to
    /// warm, and a store opened on a directory another process is publishing into is not one
    /// snapshot behind. Every answer about an owner is a read of the medium at the moment it is
    /// asked.
    pub const fn open(medium: M, operations: OperationStore) -> HandoffResult<Self> {
        Ok(Self {
            medium,
            operations,
            proofs: BTreeMap::new(),
        })
    }

    #[must_use]
    pub const fn medium(&self) -> &M {
        &self.medium
    }

    /// The operation ledger, for a retry that reads the intent it wrote.
    #[must_use]
    pub const fn operations(&self) -> &OperationStore {
        &self.operations
    }

    /// Records the proof a published owner stands on, so the collector can ask about it.
    pub fn record_proof(&mut self, proof: HandoffDurabilityProof) {
        self.proofs.insert(proof.id().get(), proof);
    }

    /// The proof one identity names, if this store holds it.
    #[must_use]
    pub fn proof(&self, id: HandoffDurabilityProofId) -> Option<&HandoffDurabilityProof> {
        self.proofs.get(&id.get())
    }

    /// The published owner of one request, read from the medium, or nothing.
    ///
    /// It answers a value rather than a reference on purpose: a reference would have to be into
    /// something this store kept, and what this store kept was the defect.
    pub fn owner_of(&self, request: RequestId) -> HandoffResult<Option<DistributedOwnerRecord>> {
        match self.medium.read_record(&owner_record_name(request))? {
            Some(bytes) => Ok(Some(decode_owner_record(&bytes)?)),
            None => Ok(None),
        }
    }

    /// Whether one node owns one request. `None` published is **not** "yes".
    pub fn owns(&self, request: RequestId, node: TransportNodeId) -> HandoffResult<bool> {
        Ok(self
            .owner_of(request)?
            .is_some_and(|record| record.owner == node))
    }

    /// The published owner of one request, or a refusal naming the request.
    ///
    /// Chapter 29: after a successful compare-and-swap a retry only *reads* the owner and checks
    /// what it names. "There is no owner" is a refusal at that point, not an `Option` a caller may
    /// read as "not yet".
    pub fn require_owner(&self, request: RequestId) -> HandoffResult<DistributedOwnerRecord> {
        self.owner_of(request)?.ok_or_else(|| {
            HandoffError::new(HandoffErrorKind::NoOwnerPublished {
                request: request.get(),
            })
        })
    }

    /// Step 9b: the owner compare-and-swap.
    ///
    /// The order is the contract:
    ///
    /// 0. the epoch machine must stand at [`HandoffPhase::Proven`] for this request;
    /// 1. the record is compared, clause by clause, against what the caller expected to publish;
    /// 2. the group is asked whether the proposed owner is a member at the applied epoch;
    /// 3. **the medium** is read for an existing owner — the compare half of the swap;
    /// 4. the token is consumed and the intent written, with the live check taken inside that
    ///    transaction by `tenta-security`;
    /// 5. the record is installed **exclusively**, and a second offer for the same request is
    ///    refused by the medium rather than by anything this process remembers.
    ///
    /// Nothing before step 4 writes anything, and step 4 writes only the operation journal, so a
    /// publication refused at step 3 has left no record and spent no token. That is the ordinary
    /// shape of a second publication. Step 5 is the decision for the case step 3 cannot settle —
    /// two writers that read the medium at the same instant and both found it free. Its loser has
    /// spent its token and published nothing, which is the orphan chapter 29 describes and which
    /// does **not** un-consume the token; a medium that refuses at step 5 for any other reason
    /// leaves the same orphan.
    ///
    /// The exclusion this gives is per **directory**, and the boundary is written down rather than
    /// implied: see [`crate::exclusion`] and `evidence/TF-P02-027/recovery-tests.md`.
    pub fn publish(
        &mut self,
        publication: HandoffPublishRequest,
        expected: &DistributedOwnerRecord,
        machine: &HandoffEpochMachine,
        authority: &AuthorizationStateMachine,
        clock: &dyn SecureClock,
        group: &Communicator,
    ) -> HandoffResult<PublishedOwner> {
        let (record, authorization) = publication.into_parts();
        // Step 0, and it is a step: chapter 29 orders `Imported → Proven → Published`, and a store
        // that never asked left that ordering to whoever happened to be calling.
        machine.check_phase(record.request, HandoffPhase::Proven)?;
        if let Some(field) = record.first_difference(expected) {
            return Err(HandoffError::new(HandoffErrorKind::OwnerRecordMismatch {
                field,
            }));
        }
        if authorization.operation() != AuthorizedOperationKind::HandoffPublish {
            return Err(HandoffError::new(
                HandoffErrorKind::SingleAdmissionForBothOperations,
            ));
        }
        group.check_active()?;
        group.check_epoch(record.handoff_epoch.control_epoch())?;
        if group.rank_of(record.owner).is_err() {
            return Err(HandoffError::new(HandoffErrorKind::OwnerNotAMember {
                node: record.owner.get(),
            }));
        }
        if let Some(existing) = self.owner_of(record.request)? {
            return Err(HandoffError::new(HandoffErrorKind::OwnerAlreadyPublished {
                request: record.request.get(),
                owner: existing.owner.get(),
            }));
        }
        let admission = authorization.id().get();
        let payload_hash = record.canonical_hash()?;
        if authorization.payload_hash() != &payload_hash {
            // The token's own payload hash is not the hash of this record. Not a difference in the
            // import body hash, and reported as what it is.
            return Err(HandoffError::new(
                HandoffErrorKind::AuthorizationPayloadMismatch { admission },
            ));
        }
        let intent = OperationIntent::new(
            authorization.authority_domain_id().clone(),
            AuthorizedOperationKind::HandoffPublish,
            authorization.subject(),
            authorization.attempt(),
            authorization.idempotency_key().clone(),
            payload_hash,
            Some(record.security_claims.hash().clone()),
            None,
        );
        self.operations
            .consume(authorization, intent, authority, clock)?;
        let bytes = encode_owner_record(&record)?;
        match self
            .medium
            .install_exclusive(&owner_record_name(record.request), &bytes)?
        {
            ExclusiveInstall::Installed => Ok(PublishedOwner {
                request: record.request,
                owner: record.owner,
                admission,
            }),
            // The medium refused because somebody else's record is already under the name. It is
            // read back rather than guessed at, so the refusal names the owner that actually holds
            // the request and not the one this process expected to lose to.
            ExclusiveInstall::AlreadyHeld(held) => {
                let existing = decode_owner_record(&held)?;
                Err(HandoffError::new(HandoffErrorKind::OwnerAlreadyPublished {
                    request: record.request.get(),
                    owner: existing.owner.get(),
                }))
            }
        }
    }

    /// What the store is, for the evidence artifact.
    #[must_use]
    pub fn description(&self) -> String {
        format!(
            "ownership store on {} with the {} ledger",
            self.medium.description(),
            AuthoritativeStore::OwnershipStore
        )
    }
}
