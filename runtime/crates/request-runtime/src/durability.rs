// =============================================================================
// File: durability.rs
// Description: What a commit's acknowledgement is worth, and the only way that changes.
// Example: DurabilityTransitionDirection::upgrade(StepDurabilityClass::DurableLocal, checkpoint)?
// =============================================================================

//! Three classes with an order and three different meanings of "committed":
//!
//! - [`StepDurabilityClass::Ephemeral`] is memory. A lost process is a lost request, and the class
//!   says so rather than leaving a caller to find out.
//! - [`StepDurabilityClass::DurableLocal`] acknowledges after the local write-ahead log and the
//!   recovery payload have reached the medium.
//! - [`StepDurabilityClass::DurableReplicated`] acknowledges after a quorum has the entry.
//!
//! The class is chosen at admission and pinned in the request record. Every commit declares it and
//! a commit declaring a different one is refused — a request whose durability could drift per step
//! has no durability at all.
//!
//! Changing it is [`DurabilityTransitionCommit`] and nothing else. The direction is strict in both
//! senses: an upgrade must name a strictly stronger class and carry a full checkpoint already
//! durable in that class, and a downgrade must name a strictly weaker one and carry the request
//! owner's consent, the service-level agreement version it was given under, and an acknowledgement
//! covering the whole committed outbox. The source class is read from the request record, never
//! from an argument, because an argument is a caller's opinion about the state of the world.

use crate::canonical::CanonicalWriter;
use crate::consumption::ConsumedAdmission;
use crate::error::{StepCommitRefusal, StepCommitResult};
use crate::identity::{DurabilitySlaVersion, StepCommitAnchor, StepCommitId};
use crate::outbox::OutputAckCursor;
use tenta_core_types::{ContentHash, RequestId, TenantId};

// The class itself is `tenta-core-types`': `tenta-state` carries one on a numerical transition and
// `tenta-telemetry` splits a latency by one, and three definitions of one ordered enum is how the
// halves of a rule drift apart. What lives here is what the class *means* for a transaction.
pub use tenta_core_types::StepDurabilityClass;

/// The request owner's consent to a weaker durability guarantee.
///
/// Chapter 21.2 is explicit that neither the scheduler nor an operator synthesises one. That is
/// enforced by there being exactly two constructors and neither of them being reachable from
/// something that only knows a request identifier: [`Self::from_client`] needs the token the client
/// sent, and [`Self::from_tenant_policy`] needs the audited policy record for a named service class.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DurabilityDowngradeConsent {
    origin: ConsentOrigin,
    request: RequestId,
    service_class: String,
    sla: DurabilitySlaVersion,
}

/// Where a consent came from. There is no third origin, and no `Default`.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ConsentOrigin {
    /// The client said so, and this is the token it said it with.
    Client { token: ContentHash },
    /// An audited tenant policy said so, and this is the audit record it was read from.
    TenantPolicy {
        tenant: TenantId,
        audit: ContentHash,
    },
}

impl DurabilityDowngradeConsent {
    /// Consent carried by an explicit client parameter.
    #[must_use]
    pub fn from_client(
        request: RequestId,
        service_class: &str,
        sla: DurabilitySlaVersion,
        token: ContentHash,
    ) -> Self {
        Self {
            origin: ConsentOrigin::Client { token },
            request,
            service_class: service_class.to_owned(),
            sla,
        }
    }

    /// Consent carried by an audited tenant policy for a named service class.
    #[must_use]
    pub fn from_tenant_policy(
        request: RequestId,
        service_class: &str,
        sla: DurabilitySlaVersion,
        tenant: TenantId,
        audit: ContentHash,
    ) -> Self {
        Self {
            origin: ConsentOrigin::TenantPolicy { tenant, audit },
            request,
            service_class: service_class.to_owned(),
            sla,
        }
    }

    #[must_use]
    pub const fn origin(&self) -> &ConsentOrigin {
        &self.origin
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub fn service_class(&self) -> &str {
        &self.service_class
    }

    #[must_use]
    pub const fn sla(&self) -> DurabilitySlaVersion {
        self.sla
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("durability-downgrade-consent");
        match &self.origin {
            ConsentOrigin::Client { token } => {
                writer.text("client");
                writer.digest(token);
            }
            ConsentOrigin::TenantPolicy { tenant, audit } => {
                writer.text("tenant-policy");
                writer.u64(tenant.get());
                writer.digest(audit);
            }
        }
        writer.u64(self.request.get());
        writer.text(&self.service_class);
        writer.u64(self.sla.get());
    }
}

/// A full, content-addressed checkpoint of one request.
///
/// The body an upgrade has to have already made durable in the class it is upgrading to. It is
/// carried by address rather than by value, because what matters is that the bytes are there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FullRequestCheckpoint {
    request: RequestId,
    head: StepCommitId,
    head_hash: ContentHash,
    state_root: ContentHash,
    /// The class this checkpoint was made durable in. An upgrade whose checkpoint is durable only
    /// in the class being left is not an upgrade.
    durable_in: StepDurabilityClass,
}

impl FullRequestCheckpoint {
    #[must_use]
    pub const fn new(
        request: RequestId,
        head: StepCommitId,
        head_hash: ContentHash,
        state_root: ContentHash,
        durable_in: StepDurabilityClass,
    ) -> Self {
        Self {
            request,
            head,
            head_hash,
            state_root,
            durable_in,
        }
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn head(&self) -> StepCommitId {
        self.head
    }

    #[must_use]
    pub const fn head_hash(&self) -> &ContentHash {
        &self.head_hash
    }

    #[must_use]
    pub const fn state_root(&self) -> &ContentHash {
        &self.state_root
    }

    #[must_use]
    pub const fn durable_in(&self) -> StepDurabilityClass {
        self.durable_in
    }
}

impl tenta_core_types::AddressedBody for FullRequestCheckpoint {
    const DOMAIN: &'static str = "full-request-checkpoint";
    const DOMAIN_VERSION: u32 = 1;
}

impl crate::address::ContentAddressed for FullRequestCheckpoint {
    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.text("full-request-checkpoint");
        writer.u64(self.request.get());
        writer.u64(self.head.get());
        writer.digest(&self.head_hash);
        writer.digest(&self.state_root);
        writer.u32(self.durable_in.code());
    }
}

/// Which way a durability transition goes, and what it has to carry to go that way.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum DurabilityTransitionDirection {
    Upgrade {
        target: StepDurabilityClass,
        full_checkpoint: tenta_core_types::ContentAddress<FullRequestCheckpoint>,
    },
    Downgrade {
        target: StepDurabilityClass,
        consent: DurabilityDowngradeConsent,
        sla: DurabilitySlaVersion,
        acknowledged_through: OutputAckCursor,
    },
}

impl DurabilityTransitionDirection {
    #[must_use]
    pub const fn target(&self) -> StepDurabilityClass {
        match self {
            Self::Upgrade { target, .. } | Self::Downgrade { target, .. } => *target,
        }
    }

    pub(crate) fn write_canonical(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Upgrade {
                target,
                full_checkpoint,
            } => {
                writer.text("upgrade");
                writer.u32(target.code());
                writer.digest(full_checkpoint.hash());
            }
            Self::Downgrade {
                target,
                consent,
                sla,
                acknowledged_through,
            } => {
                writer.text("downgrade");
                writer.u32(target.code());
                consent.write_canonical(writer);
                writer.u64(sla.get());
                acknowledged_through.write_canonical(writer);
            }
        }
    }
}

/// The only operation that changes a request's durability class.
///
/// The anchor compare-and-swap, the transition record and the class change are one store
/// operation. There is no setter anywhere in this crate.
#[derive(Debug, PartialEq, Eq)]
pub struct DurabilityTransitionCommit {
    id: StepCommitId,
    request: RequestId,
    expected_previous_commit: StepCommitAnchor,
    authorization: ConsumedAdmission,
    direction: DurabilityTransitionDirection,
    checksum: ContentHash,
}

impl DurabilityTransitionCommit {
    /// Seals a transition. The checksum covers the whole body except itself.
    pub fn seal(
        id: StepCommitId,
        request: RequestId,
        expected_previous_commit: StepCommitAnchor,
        authorization: ConsumedAdmission,
        direction: DurabilityTransitionDirection,
    ) -> StepCommitResult<Self> {
        let mut writer = CanonicalWriter::new();
        writer.text("durability-transition-commit");
        writer.u64(id.get());
        writer.u64(request.get());
        crate::commit::write_anchor(&expected_previous_commit, &mut writer);
        crate::commit::write_admission(&authorization, &mut writer);
        direction.write_canonical(&mut writer);
        let checksum = writer.hash(crate::canonical::schema("durability-transition-commit", 1)?)?;
        Ok(Self {
            id,
            request,
            expected_previous_commit,
            authorization,
            direction,
            checksum,
        })
    }

    #[must_use]
    pub const fn id(&self) -> StepCommitId {
        self.id
    }

    #[must_use]
    pub const fn request(&self) -> RequestId {
        self.request
    }

    #[must_use]
    pub const fn expected_previous_commit(&self) -> &StepCommitAnchor {
        &self.expected_previous_commit
    }

    #[must_use]
    pub const fn authorization(&self) -> &ConsumedAdmission {
        &self.authorization
    }

    #[must_use]
    pub const fn direction(&self) -> &DurabilityTransitionDirection {
        &self.direction
    }

    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    /// Whether the direction is strict against the class the request record actually holds.
    ///
    /// The source is a parameter of this function and comes from the store's request record. It is
    /// never read out of the transition, which is the point: a transition that carried its own idea
    /// of where it started could be applied twice.
    pub fn direction_is_strict(&self, source: StepDurabilityClass) -> StepCommitResult<()> {
        let target = self.direction.target();
        let strict = match &self.direction {
            DurabilityTransitionDirection::Upgrade { .. } => target > source,
            DurabilityTransitionDirection::Downgrade { .. } => target < source,
        };
        if strict {
            return Ok(());
        }
        Err(StepCommitRefusal::DurabilityTransitionNotStrict { source, target })
    }
}
