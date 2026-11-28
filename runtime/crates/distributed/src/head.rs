// =============================================================================
// File: head.rs
// Description: The source's canonical head, and the head the target installs before it may run.
// Example: source_head.check_resume_agreement(&safe_point, &imported_descriptor)?;
// =============================================================================

//! Chapter 29: the target does not open a continuation through a loose transfer record. It installs
//! a normative head, and three descriptors have to be the same descriptor before it will.
//!
//! `imported_safe_point.resume_descriptor`, `imported_resume_descriptor` and the source head's own
//! descriptor must name **one** content hash. When the head is a maintenance commit the descriptor
//! defers to the previous one and is dereferenced, through as many links as there are, to the last
//! workload checkpoint — and dereferencing must not move the position. Chapter 21.2 already puts
//! that walk on recovery's side in `StepCommitStore::workload_resume_descriptor`; this module walks
//! the *transferred* chain, which the store has never seen, with the same rule and a declared bound.

use crate::body::{HandoffDurabilityProof, HandoffImportBody};
use crate::canonical::domain;
use crate::error::{
    HandoffComponent, HandoffError, HandoffErrorKind, HandoffResult, ImportedHeadField,
};
use crate::identity::{HandoffDurabilityProofId, HandoffImportCommitId};
use crate::outbox::PendingUnackedOutbox;
use crate::versions::{StateRepresentationActivationSet, StateVersionSet};
use std::collections::BTreeMap;
use tenta_core_types::{AddressedBody, ContentAddress, ContentHash, RequestId, StepCommitAnchor};
use tenta_request_runtime::address::{ContentAddressed, address_of};
use tenta_request_runtime::canonical::CanonicalWriter;
use tenta_request_runtime::{CanonicalResumeDescriptor, CommittedSafePoint, StepPositionAdvance};

/// How many maintenance links a transferred resume chain may hold before it is refused.
///
/// A bound rather than a loop that trusts the peer: the chain arrives from the network, and a
/// cyclic one would otherwise be an infinite walk.
pub const MAX_RESUME_CHAIN_LINKS: u64 = 64;

/// Writes a step commit anchor canonically.
///
/// `StepCommitAnchor` is `tenta-core-types`' and carries no encoder, because that crate holds no
/// digest algorithm on purpose. Two variants, matched exhaustively.
pub(crate) fn write_anchor(anchor: &StepCommitAnchor, writer: &mut CanonicalWriter) {
    match anchor {
        StepCommitAnchor::Genesis {
            request,
            genesis_hash,
        } => {
            writer.text("genesis");
            writer.u64(request.get());
            writer.digest(genesis_hash);
        }
        StepCommitAnchor::Previous {
            commit,
            commit_hash,
        } => {
            writer.text("previous");
            writer.u64(commit.get());
            writer.digest(commit_hash);
        }
    }
}

/// The source's head, content-addressed, with everything a continuation needs to be anchored to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalSourceHead {
    request: RequestId,
    anchor: StepCommitAnchor,
    commit_hash: ContentHash,
    safe_point_hash: ContentHash,
    resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    state_publications_hash: ContentHash,
    outbox_head_hash: Option<ContentHash>,
    canonical_hash: ContentHash,
}

impl CanonicalSourceHead {
    /// Seals a head. The canonical hash is computed here and covers every field but itself.
    pub fn seal(
        request: RequestId,
        anchor: StepCommitAnchor,
        commit_hash: ContentHash,
        safe_point_hash: ContentHash,
        resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
        state_publications_hash: ContentHash,
        outbox_head_hash: Option<ContentHash>,
    ) -> HandoffResult<Self> {
        let mut head = Self {
            request,
            anchor,
            commit_hash,
            safe_point_hash,
            resume_descriptor,
            state_publications_hash,
            outbox_head_hash,
            // Replaced below. The field cannot be left out of the struct, and the value it is built
            // with is never the value it keeps: `canonical_hash_of` writes every other field.
            canonical_hash: ContentHash::new(domain("handoff-source-head", 1)?, [0_u8; 32]),
        };
        head.canonical_hash = head.canonical_hash_of()?;
        head.check_anchor_agrees_with_commit()?;
        Ok(head)
    }

    /// The anchor and `commit_hash` are two spellings of one digest, so they must agree.
    ///
    /// The anchor a head carries is the one its successor must present, so its `commit_hash` is the
    /// hash of this head's own commit — which is what the `commit_hash` field holds. Nothing bound
    /// them, so a producer could ship a head whose two copies of one digest disagreed and no
    /// consumer would notice. A `Genesis` anchor carries a genesis hash rather than a commit hash
    /// and is not compared.
    fn check_anchor_agrees_with_commit(&self) -> HandoffResult<()> {
        if let StepCommitAnchor::Previous { commit_hash, .. } = &self.anchor
            && commit_hash != &self.commit_hash
        {
            return Err(HandoffError::new(HandoffErrorKind::SourceHeadHashMismatch));
        }
        Ok(())
    }

    fn canonical_hash_of(&self) -> HandoffResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.write_canonical(&mut writer);
        Ok(writer.hash(domain("handoff-source-head", 1)?)?)
    }

    /// Refuses a head whose declared hash is not the hash of its own fields.
    pub fn check_hash(&self) -> HandoffResult<()> {
        if self.canonical_hash_of()? != self.canonical_hash {
            return Err(HandoffError::new(HandoffErrorKind::SourceHeadHashMismatch));
        }
        Ok(())
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn anchor(&self) -> &StepCommitAnchor {
        &self.anchor
    }

    #[must_use]
    pub const fn commit_hash(&self) -> &ContentHash {
        &self.commit_hash
    }

    #[must_use]
    pub const fn safe_point_hash(&self) -> &ContentHash {
        &self.safe_point_hash
    }

    #[must_use]
    pub const fn resume_descriptor(&self) -> &ContentAddress<CanonicalResumeDescriptor> {
        &self.resume_descriptor
    }

    #[must_use]
    pub const fn state_publications_hash(&self) -> &ContentHash {
        &self.state_publications_hash
    }

    #[must_use]
    pub const fn outbox_head_hash(&self) -> Option<&ContentHash> {
        self.outbox_head_hash.as_ref()
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    pub fn address(&self) -> HandoffResult<ContentAddress<Self>> {
        Ok(address_of(self)?)
    }

    /// The three descriptors are one descriptor.
    ///
    /// Chapter 29 names them: the safe point's, the body's own, and this head's. A handoff whose
    /// three disagree is refused before anything is written.
    pub fn check_resume_agreement(
        &self,
        safe_point: &CommittedSafePoint,
        imported_resume: &ContentAddress<CanonicalResumeDescriptor>,
    ) -> HandoffResult<()> {
        if safe_point.request() != self.request {
            return Err(HandoffError::new(
                HandoffErrorKind::SafePointForAnotherRequest,
            ));
        }
        if safe_point.resume_descriptor() != &self.resume_descriptor
            || imported_resume != &self.resume_descriptor
        {
            return Err(HandoffError::new(
                HandoffErrorKind::ResumeDescriptorHashMismatch,
            ));
        }
        Ok(())
    }
}

impl AddressedBody for CanonicalSourceHead {
    const DOMAIN: &'static str = "canonical-source-head";
    const DOMAIN_VERSION: u32 = 1;
}

impl ContentAddressed for CanonicalSourceHead {
    /// Everything but the self-hash, which is the rule every body in this tree is hashed under.
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("canonical-source-head");
        writer.u64(self.request.get());
        write_anchor(&self.anchor, writer);
        writer.digest(&self.commit_hash);
        writer.digest(&self.safe_point_hash);
        writer.digest(self.resume_descriptor.hash());
        writer.digest(&self.state_publications_hash);
        match &self.outbox_head_hash {
            Some(hash) => {
                writer.text("outbox-head");
                writer.digest(hash);
            }
            None => writer.text("no-outbox-head"),
        }
    }
}

/// One link of a transferred resume chain: a maintenance descriptor and what it defers to.
///
/// The chain is data the peer sent, so the walk over it is bounded and every link is looked up
/// rather than followed blindly.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResumeChainLink {
    descriptor: ContentHash,
    defers_to: ContentHash,
    advance: StepPositionAdvance,
}

impl ResumeChainLink {
    #[must_use]
    pub const fn new(
        descriptor: ContentHash,
        defers_to: ContentHash,
        advance: StepPositionAdvance,
    ) -> Self {
        Self {
            descriptor,
            defers_to,
            advance,
        }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &ContentHash {
        &self.descriptor
    }

    #[must_use]
    pub const fn defers_to(&self) -> &ContentHash {
        &self.defers_to
    }

    #[must_use]
    pub const fn advance(&self) -> StepPositionAdvance {
        self.advance
    }
}

/// The transferred maintenance chain, walked to the last workload checkpoint.
///
/// The store's own `workload_resume_descriptor` walks the chain a *local* commit log holds. This
/// walks the one that arrived over the network, which the store has never seen, with the same rule:
/// a maintenance descriptor defers to the head it suspended, dereferencing does not move the
/// position, and the walk ends at a workload checkpoint.
#[derive(Debug, Default)]
pub struct TransferredResumeChain {
    links: BTreeMap<Vec<u8>, ResumeChainLink>,
}

impl TransferredResumeChain {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds one link. A second link for the same descriptor replaces nothing: it is refused,
    /// because two answers for one descriptor is not a chain.
    pub fn insert(&mut self, link: ResumeChainLink) -> HandoffResult<()> {
        let key = link.descriptor.digest().to_vec();
        if self.links.contains_key(&key) {
            return Err(HandoffError::new(HandoffErrorKind::ResumeChainBroken));
        }
        self.links.insert(key, link);
        Ok(())
    }

    /// Dereferences `from` to the last workload checkpoint.
    ///
    /// A descriptor with no link is already a workload checkpoint and is the answer. A link that
    /// declares [`StepPositionAdvance::WorkloadAdvanced`] is a maintenance record claiming to have
    /// moved the position, which maintenance may never do.
    pub fn dereference(&self, from: &ContentHash) -> HandoffResult<ContentHash> {
        let mut current = from.clone();
        let mut steps = 0_u64;
        loop {
            let Some(link) = self.links.get(current.digest().as_slice()) else {
                return Ok(current);
            };
            if link.advance != StepPositionAdvance::UnchangedMaintenance {
                return Err(HandoffError::new(
                    HandoffErrorKind::ResumeChainMovesPosition,
                ));
            }
            steps = steps
                .checked_add(1)
                .ok_or_else(|| HandoffError::new(HandoffErrorKind::WireArithmeticOverflow))?;
            if steps > MAX_RESUME_CHAIN_LINKS {
                return Err(HandoffError::new(HandoffErrorKind::ResumeChainTooLong {
                    limit: MAX_RESUME_CHAIN_LINKS,
                }));
            }
            current = link.defers_to.clone();
        }
    }
}

/// The local authoritative head the target installs, not yet admitted to execution.
///
/// Chapter 29 step 8. Its three transferred members must be bit-for-bit the objects the verified
/// body named, and [`ImportedStepHead::check_matches_body`] is where that is decided.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportedStepHead {
    import_commit: HandoffImportCommitId,
    source_head: ContentAddress<CanonicalSourceHead>,
    anchor: StepCommitAnchor,
    safe_point: CommittedSafePoint,
    resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
    state_versions: StateVersionSet,
    target_representation_activations: StateRepresentationActivationSet,
    pending_outbox: ContentAddress<PendingUnackedOutbox>,
    body_hash: ContentHash,
    durability_proof: HandoffDurabilityProofId,
}

impl ImportedStepHead {
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub const fn new(
        import_commit: HandoffImportCommitId,
        source_head: ContentAddress<CanonicalSourceHead>,
        anchor: StepCommitAnchor,
        safe_point: CommittedSafePoint,
        resume_descriptor: ContentAddress<CanonicalResumeDescriptor>,
        state_versions: StateVersionSet,
        target_representation_activations: StateRepresentationActivationSet,
        pending_outbox: ContentAddress<PendingUnackedOutbox>,
        body_hash: ContentHash,
        durability_proof: HandoffDurabilityProofId,
    ) -> Self {
        Self {
            import_commit,
            source_head,
            anchor,
            safe_point,
            resume_descriptor,
            state_versions,
            target_representation_activations,
            pending_outbox,
            body_hash,
            durability_proof,
        }
    }

    #[must_use]
    pub const fn import_commit(&self) -> HandoffImportCommitId {
        self.import_commit
    }

    #[must_use]
    pub const fn source_head(&self) -> &ContentAddress<CanonicalSourceHead> {
        &self.source_head
    }

    #[must_use]
    pub const fn anchor(&self) -> &StepCommitAnchor {
        &self.anchor
    }

    #[must_use]
    pub const fn safe_point(&self) -> &CommittedSafePoint {
        &self.safe_point
    }

    #[must_use]
    pub const fn resume_descriptor(&self) -> &ContentAddress<CanonicalResumeDescriptor> {
        &self.resume_descriptor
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
    pub const fn pending_outbox(&self) -> &ContentAddress<PendingUnackedOutbox> {
        &self.pending_outbox
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    #[must_use]
    pub const fn durability_proof(&self) -> HandoffDurabilityProofId {
        self.durability_proof
    }

    /// The transferred members are bit-for-bit the objects the verified body named.
    ///
    /// Chapter 29 says a mismatch refuses the **whole** transaction, so this answers the first
    /// field that differs and the caller aborts on it. [`ImportedHeadField::ALL`] is walked, so a
    /// member added to the head and forgotten here would be a member the import does not compare.
    ///
    /// **Every clause compares two independently obtained values.** The head is built from the
    /// objects [`crate::verify::verify`] validated and from the proof; the body is the peer's
    /// object. Four clauses used to compare the body against members copied out of that same body
    /// a few lines earlier, which is a comparison whose answer was settled before it was asked —
    /// `source_head` and `pending_outbox` in particular were addresses written straight into the
    /// durable head without ever being checked against the verified objects.
    pub fn check_matches_body(
        &self,
        body: &HandoffImportBody,
        proof: &HandoffDurabilityProof,
        local_safe_point_hash: &ContentHash,
    ) -> HandoffResult<()> {
        let body_hash = body.body_hash()?;
        for field in ImportedHeadField::ALL {
            let same = match field {
                ImportedHeadField::StateVersions => {
                    self.state_versions.canonical_hash()
                        == body.imported_state_versions().canonical_hash()
                        && self.state_versions.entries() == body.imported_state_versions().entries()
                }
                ImportedHeadField::TargetRepresentationActivations => {
                    self.target_representation_activations.canonical_root()
                        == body.target_representation_activations().canonical_root()
                        && self.target_representation_activations.entries()
                            == body.target_representation_activations().entries()
                }
                ImportedHeadField::PendingOutbox => &self.pending_outbox == body.pending_outbox(),
                ImportedHeadField::SourceHead => &self.source_head == body.source_head(),
                ImportedHeadField::SafePoint => {
                    local_safe_point_hash == body.imported_safe_point_hash()
                }
                ImportedHeadField::ResumeDescriptor => {
                    &self.resume_descriptor == body.imported_resume_descriptor()
                }
                // The head takes its body hash from the proof, and the proof's attestation is the
                // other end of the comparison: `check_attests` has tied the proof to the body, and
                // this ties the head to both.
                ImportedHeadField::BodyHash => {
                    self.body_hash == body_hash && proof.body_hash() == &body_hash
                }
                ImportedHeadField::DurabilityProof => self.durability_proof == proof.id(),
            };
            if !same {
                return Err(HandoffError::new(
                    HandoffErrorKind::ImportedHeadDiffersFromBody { field },
                ));
            }
        }
        Ok(())
    }

    /// The anchor the new owner's first commit must present.
    ///
    /// A `Previous` naming this head's own commit and hash. Chapter 29 is explicit that the
    /// validation is against the **locally installed** head — so this reads the head the store gave
    /// back, and a caller that had only the transfer would have nothing to call it on.
    pub fn check_first_commit_anchor(&self, offered: &StepCommitAnchor) -> HandoffResult<()> {
        let StepCommitAnchor::Previous {
            commit,
            commit_hash,
        } = offered
        else {
            return Err(HandoffError::new(
                HandoffErrorKind::FirstCommitMustAnchorToImportedHead,
            ));
        };
        let StepCommitAnchor::Previous {
            commit: expected,
            commit_hash: expected_hash,
        } = &self.anchor
        else {
            // The anchor a head carries is the one its **successor** must present — that is the
            // convention `tenta-request-runtime` builds heads under, and a `CanonicalSourceHead`
            // carries no `StepCommitId` of its own, so it is the only reading under which the new
            // owner can form the `Previous` chapter 29 demands. A `Genesis` here therefore means a
            // source with **zero** commits, which cannot also carry a `CommittedSafePoint`: the
            // handoff is incomplete rather than the anchor being wrong.
            return Err(HandoffError::new(HandoffErrorKind::MissingComponent {
                component: HandoffComponent::CanonicalSourceHead,
            }));
        };
        if commit != expected || commit_hash != expected_hash {
            return Err(HandoffError::new(
                HandoffErrorKind::FirstCommitAnchorMismatch,
            ));
        }
        Ok(())
    }
}
