// =============================================================================
// File: error.rs
// Description: Every way the transport refuses, and the three things chapter 30 requires each
//              refusal to declare: retryability, scope, and whether it invalidates a resource.
// Example: TransportError::new(TransportErrorKind::TenantMismatch).with_cause(io_error)
// =============================================================================

use crate::access::{PathAbsence, TransportAccessClass};
use std::error::Error;
use std::fmt;

/// The result every fallible entry point of this crate returns.
pub type TransportResult<T> = Result<T, TransportError>;

/// Why a class of network address is refused by the egress policy.
///
/// Carried as data rather than as a sentence, because the caller's audit record branches on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockedAddressClass {
    Loopback,
    LinkLocal,
    Private,
    /// The cloud instance metadata endpoints. Reachable from inside almost every deployment and
    /// the first thing an SSRF is aimed at, so it is its own class rather than a private-range
    /// coincidence.
    Metadata,
    Unspecified,
    Multicast,
    Broadcast,
}

impl BlockedAddressClass {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Loopback => "loopback",
            Self::LinkLocal => "link-local",
            Self::Private => "private",
            Self::Metadata => "metadata",
            Self::Unspecified => "unspecified",
            Self::Multicast => "multicast",
            Self::Broadcast => "broadcast",
        }
    }
}

impl fmt::Display for BlockedAddressClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The closed taxonomy of transport refusals.
///
/// There is no `Other`, no `Unknown` and no `Default`. A situation nobody has named must not decode
/// as one somebody already handles, and a caller that matches exhaustively has to be recompiled
/// when a new refusal appears — which is the point.
///
/// Chapter 30's `ErrorClass` — the seven-arm enum that carries `Request`, `Resource`, `Backend`,
/// `Device`, `Transport`, `Cluster` and `Internal` across every layer — **does not exist in this
/// workspace yet**, and this crate does not invent a private copy of it. `TransportError` is shaped
/// to be exactly what its `Transport(..)` arm holds: the three declarations chapter 30 demands, plus
/// the cause chain that stops a mapped error from losing its original.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum TransportErrorKind {
    // ---- negotiation -------------------------------------------------------
    /// A protocol version this build does not implement. Never a downgrade to something familiar.
    UnsupportedProtocolVersion {
        local: u16,
        peer: u16,
    },
    /// The two ends disagree about the state-block schema. Chapter 28: nodes with incompatible
    /// schema versions do not take part in a mutual state transfer at all — not "as much as fits".
    IncompatibleStateSchemaVersion {
        local: u32,
        peer: u32,
    },
    /// A frame kind code this build does not know.
    UnknownFrameKind {
        code: u16,
    },
    /// A transport access-class code this build does not know.
    ///
    /// This is the *wire-parsing* refusal, produced by
    /// [`TransportAccessClass::from_code`](crate::access::TransportAccessClass::from_code) over
    /// untrusted input. It is **not** the answer for a class this build knows perfectly well and
    /// whose path is simply not there — that is [`Self::PathAbsent`].
    UnknownAccessClass {
        code: u16,
    },
    /// A transport path this build knows about, asked for on a node where it is not present.
    ///
    /// Separate from [`Self::UnknownAccessClass`] because the operator's answer differs, which is
    /// the whole reason [`PathAbsence`] is carried as data rather than as a sentence: a missing
    /// library is an install, an unsupported platform is not. Until 2026-08-25
    /// `TransportPathSet::require` answered both cases with `UnknownAccessClass`, so an absent
    /// `libibverbs` was reported as "access class 2 is not known to this build" — a false
    /// statement about a class the type system had already proved this build knows, and one that
    /// threw away the reason the prober had supplied one call earlier.
    PathAbsent {
        class: TransportAccessClass,
        reason: PathAbsence,
    },
    /// The handshake did not complete before the frame that needed it.
    HandshakeIncomplete,
    /// A receive was asked for reassembly bounds this connection was not built with.
    ///
    /// The bounds are fixed when the connection is established, because they size what a hostile
    /// sender can make the receiver hold. A request naming different ones is refused rather than
    /// silently ignored, which is what it was until 2026-08-24.
    ReceiveLimitsMismatch,

    // ---- framing -----------------------------------------------------------
    /// The magic prefix is not this protocol's.
    BadMagic,
    /// An identity field on the wire was zero. Zero is the vacant slot: a header read out of a
    /// buffer nobody wrote decodes as all-zero, and admitting it would let untouched memory answer
    /// as a live tenant.
    ZeroIdentityField {
        field: &'static str,
    },
    /// The frame's sequence number is at or beyond the total it declares, so it cannot belong to
    /// the transfer it names.
    FrameSequenceOutOfRange {
        sequence: u64,
        total: u64,
    },
    /// A field the sender must leave zero was not zero. Ignoring it would let a later version's
    /// meaning pass silently through an older reader.
    ReservedFieldNotZero,
    /// A data frame did not declare the transfer's retry semantics, or declared a code this build
    /// does not know.
    ///
    /// Chapter 30 permits a retry only inside known semantics. Until 2026-08-24 the wire carried no
    /// declaration at all and the receive path minted `Idempotent` for every arriving transfer, so
    /// `permit_retry` granted the permission the sender had withheld. The absence is now a refusal
    /// rather than a guess.
    UndeclaredSendSemantics {
        flags: u16,
    },
    /// The stream ended inside a frame. A short read is never a complete frame.
    TruncatedFrame {
        expected: usize,
        available: usize,
    },
    /// The declared payload length is beyond what this endpoint will ever accept. Checked before
    /// anything is reserved, so a hostile length costs a comparison and not an allocation.
    PayloadTooLarge {
        declared: u64,
        limit: u64,
    },
    /// The declared length and the bytes that actually followed disagree.
    PayloadLengthMismatch {
        declared: u64,
        received: u64,
    },
    /// The header's own checksum does not cover the header that arrived.
    HeaderChecksumMismatch,
    /// The block checksum does not cover the payload that arrived.
    PayloadChecksumMismatch,
    /// A length or offset computed from wire fields would have overflowed. Refused rather than
    /// wrapped: a wrapped length is a smaller number than the attacker wrote.
    HeaderArithmeticOverflow,

    // ---- planes ------------------------------------------------------------
    /// A control-plane message carried more bytes than the control plane will ever carry. The
    /// control plane does not move tensors.
    ControlPayloadTooLarge {
        declared: u64,
        limit: u64,
    },
    /// The control plane could not be reached. In-flight transfers finish; new leases do not
    /// happen. This is the refusal for the new work, not for the old.
    ControlPlaneUnavailable,

    // ---- epochs and leases -------------------------------------------------
    /// A control-plane decision from an epoch at or below the one already applied.
    StaleEpoch {
        applied: u64,
        offered: u64,
    },
    /// The writer's epoch has been fenced. Nothing from it publishes again.
    FencedEpoch {
        fencing: u64,
        current: u64,
    },
    /// The routing cache entry outlived its bounded time to live.
    RoutingCacheExpired {
        issued_at: u64,
        ttl: u64,
        now: u64,
    },
    /// The lease that authorised the operation is no longer live.
    LeaseExpired {
        lease: u64,
        deadline: u64,
        now: u64,
    },
    /// Invariant 13: a resource under a live lease is not released.
    ResourceStillLeased {
        outstanding: usize,
    },

    // ---- registration ------------------------------------------------------
    /// The pinned-memory budget would be exceeded.
    PinBudgetExhausted {
        requested: u64,
        remaining: u64,
    },
    /// No such registration, or it was invalidated.
    RegistrationNotFound,
    /// The registration exists but has been invalidated; its remote keys are dead.
    RegistrationInvalidated,
    /// The remote key does not carry the permission the operation needs. Least privilege is a
    /// check, not a comment.
    PermissionNotGranted,
    /// The scatter-gather list addresses outside the registered region.
    RegionOutOfBounds {
        offset: u64,
        length: u64,
        registered: u64,
    },

    // ---- flow control ------------------------------------------------------
    /// The bounded queue is full. An unbounded queue is not a load-control mechanism, so this is
    /// the mechanism.
    QueueFull {
        capacity: usize,
        occupancy: usize,
    },
    /// Frames arrived further out of order than the bounded reassembly window allows. Growing the
    /// window on demand would be the unbounded queue again.
    ReorderWindowExceeded {
        window: usize,
        gap: u64,
    },

    // ---- security ----------------------------------------------------------
    /// The peer did not prove possession of a credential this endpoint accepts.
    PeerUnauthenticated,
    /// The transfer's tenant is not the one this endpoint accepts on this connection.
    TenantMismatch,
    /// The transfer's security context is not the one this endpoint accepts on this connection.
    SecurityContextMismatch,

    // ---- retry -------------------------------------------------------------
    /// A retry was asked for on an operation that never declared itself idempotent. The type
    /// system refuses this first; this is the same refusal for a value that crossed the wire.
    RetryNotIdempotent,
    /// The transfer did not complete within its deadline.
    TransferTimeout {
        deadline_ms: u64,
    },
    /// The connection went away mid-transfer.
    ConnectionLost,
    /// Some frames of the transfer arrived and some did not. The caller is told; it is never
    /// handed the part that arrived as if it were the whole.
    PartialTransfer {
        expected: u64,
        received: u64,
    },

    // ---- egress / SSRF -----------------------------------------------------
    EgressSchemeNotAllowed,
    EgressHostNotAllowed,
    EgressAddressBlocked {
        class: BlockedAddressClass,
    },
    EgressRedirectOutsideAllowlist,
    EgressRedirectLimitExceeded {
        limit: u32,
    },
    EgressSizeLimitExceeded {
        limit: u64,
    },
    EgressTimeLimitExceeded {
        limit_ms: u64,
    },
    EgressBandwidthLimitExceeded {
        limit_bytes_per_second: u64,
    },
    /// The policy requires TLS with hostname verification and the request did not offer it.
    EgressTlsRequired,
    /// The bytes in quarantine do not hash to what the caller said they would. Nothing is
    /// published.
    EgressDigestMismatch,
    /// The name did not resolve, or resolved to nothing.
    EgressResolutionFailed,

    // ---- host --------------------------------------------------------------
    /// An operating-system error. The original is kept in the cause chain.
    Io,
}

/// Whether the operation may be tried again, and under what condition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Retryability {
    /// Retrying cannot change the answer, or would be unsafe. A version mismatch does not become
    /// compatible on the second attempt.
    Never,
    /// A transient condition. Retrying is legal for any operation.
    AfterBackoff,
    /// Retrying is legal only for an operation that declared itself idempotent. The type system
    /// enforces the condition; this value states it for a caller reading a report.
    IfIdempotent,
}

/// How far the failure reaches. Chapter 30 names exactly these three.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FailureScope {
    /// One request is affected; other work on the same connection is not.
    Request,
    /// One registered memory region is affected.
    Region,
    /// One transfer is affected, up to and including the connection carrying it.
    Transfer,
}

/// What the failure invalidates, if anything.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceInvalidation {
    /// Nothing has to be torn down.
    None,
    /// The memory registration and its remote keys are dead.
    Registration,
    /// The lease is dead; a new one must be taken with a higher epoch.
    Lease,
    /// The connection is dead; the handshake must run again.
    Connection,
}

/// One refusal: what happened, what it means for retry, scope and resources, and — when this layer
/// mapped somebody else's failure — the original.
///
/// The three declarations are not fields a constructor could get wrong. They are computed from the
/// kind by one `match`, so adding a kind is a compilation failure until it has been classified.
#[derive(Debug)]
pub struct TransportError {
    kind: TransportErrorKind,
    cause: Option<Box<dyn Error + Send + Sync + 'static>>,
}

impl TransportError {
    #[must_use]
    pub const fn new(kind: TransportErrorKind) -> Self {
        Self { kind, cause: None }
    }

    /// Attaches the original failure this one was mapped from.
    ///
    /// Chapter 30: a layer does not map another layer's error onto its own class without keeping
    /// the original in the cause chain.
    #[must_use]
    pub fn with_cause<E>(mut self, cause: E) -> Self
    where
        E: Error + Send + Sync + 'static,
    {
        self.cause = Some(Box::new(cause));
        self
    }

    #[must_use]
    pub const fn kind(&self) -> TransportErrorKind {
        self.kind
    }

    /// Whether a retry is legal, and under what condition.
    #[must_use]
    pub const fn retryability(&self) -> Retryability {
        match self.kind {
            // A disagreement about protocol, schema, identity or permission does not resolve by
            // being asked again.
            TransportErrorKind::UnsupportedProtocolVersion { .. }
            | TransportErrorKind::IncompatibleStateSchemaVersion { .. }
            | TransportErrorKind::UnknownFrameKind { .. }
            | TransportErrorKind::UnknownAccessClass { .. }
            | TransportErrorKind::PathAbsent { .. }
            | TransportErrorKind::BadMagic
            | TransportErrorKind::ReservedFieldNotZero
            | TransportErrorKind::UndeclaredSendSemantics { .. }
            | TransportErrorKind::ReceiveLimitsMismatch
            | TransportErrorKind::ZeroIdentityField { .. }
            | TransportErrorKind::FrameSequenceOutOfRange { .. }
            | TransportErrorKind::PayloadTooLarge { .. }
            | TransportErrorKind::ControlPayloadTooLarge { .. }
            | TransportErrorKind::HeaderArithmeticOverflow
            | TransportErrorKind::RegionOutOfBounds { .. }
            | TransportErrorKind::PeerUnauthenticated
            | TransportErrorKind::TenantMismatch
            | TransportErrorKind::SecurityContextMismatch
            | TransportErrorKind::PermissionNotGranted
            | TransportErrorKind::RetryNotIdempotent
            | TransportErrorKind::EgressSchemeNotAllowed
            | TransportErrorKind::EgressHostNotAllowed
            | TransportErrorKind::EgressAddressBlocked { .. }
            | TransportErrorKind::EgressRedirectOutsideAllowlist
            | TransportErrorKind::EgressRedirectLimitExceeded { .. }
            | TransportErrorKind::EgressSizeLimitExceeded { .. }
            | TransportErrorKind::EgressTlsRequired
            | TransportErrorKind::EgressDigestMismatch
            | TransportErrorKind::StaleEpoch { .. }
            | TransportErrorKind::FencedEpoch { .. }
            | TransportErrorKind::ResourceStillLeased { .. } => Retryability::Never,

            // A transient shortage or a control plane that will come back.
            TransportErrorKind::ControlPlaneUnavailable
            | TransportErrorKind::QueueFull { .. }
            | TransportErrorKind::PinBudgetExhausted { .. }
            | TransportErrorKind::RoutingCacheExpired { .. }
            | TransportErrorKind::LeaseExpired { .. }
            | TransportErrorKind::RegistrationNotFound
            | TransportErrorKind::RegistrationInvalidated
            | TransportErrorKind::EgressBandwidthLimitExceeded { .. }
            | TransportErrorKind::EgressTimeLimitExceeded { .. }
            | TransportErrorKind::EgressResolutionFailed => Retryability::AfterBackoff,

            // The transfer may or may not have had an effect. Repeating it is safe only when the
            // operation says repeating it is safe.
            TransportErrorKind::HandshakeIncomplete
            | TransportErrorKind::TruncatedFrame { .. }
            | TransportErrorKind::PayloadLengthMismatch { .. }
            | TransportErrorKind::HeaderChecksumMismatch
            | TransportErrorKind::PayloadChecksumMismatch
            | TransportErrorKind::ReorderWindowExceeded { .. }
            | TransportErrorKind::TransferTimeout { .. }
            | TransportErrorKind::ConnectionLost
            | TransportErrorKind::PartialTransfer { .. }
            | TransportErrorKind::Io => Retryability::IfIdempotent,
        }
    }

    /// How far the failure reaches.
    #[must_use]
    pub const fn scope(&self) -> FailureScope {
        match self.kind {
            TransportErrorKind::PinBudgetExhausted { .. }
            | TransportErrorKind::RegistrationNotFound
            | TransportErrorKind::RegistrationInvalidated
            | TransportErrorKind::PermissionNotGranted
            | TransportErrorKind::RegionOutOfBounds { .. }
            | TransportErrorKind::ResourceStillLeased { .. } => FailureScope::Region,

            TransportErrorKind::ControlPlaneUnavailable
            | TransportErrorKind::ControlPayloadTooLarge { .. }
            | TransportErrorKind::QueueFull { .. }
            | TransportErrorKind::RetryNotIdempotent
            | TransportErrorKind::ReceiveLimitsMismatch
            | TransportErrorKind::RoutingCacheExpired { .. }
            | TransportErrorKind::EgressSchemeNotAllowed
            | TransportErrorKind::EgressHostNotAllowed
            | TransportErrorKind::EgressAddressBlocked { .. }
            | TransportErrorKind::EgressRedirectOutsideAllowlist
            | TransportErrorKind::EgressRedirectLimitExceeded { .. }
            | TransportErrorKind::EgressSizeLimitExceeded { .. }
            | TransportErrorKind::EgressTimeLimitExceeded { .. }
            | TransportErrorKind::EgressBandwidthLimitExceeded { .. }
            | TransportErrorKind::EgressTlsRequired
            | TransportErrorKind::EgressDigestMismatch
            | TransportErrorKind::EgressResolutionFailed => FailureScope::Request,

            TransportErrorKind::UnsupportedProtocolVersion { .. }
            | TransportErrorKind::IncompatibleStateSchemaVersion { .. }
            | TransportErrorKind::UnknownFrameKind { .. }
            | TransportErrorKind::UnknownAccessClass { .. }
            | TransportErrorKind::PathAbsent { .. }
            | TransportErrorKind::HandshakeIncomplete
            | TransportErrorKind::BadMagic
            | TransportErrorKind::ReservedFieldNotZero
            | TransportErrorKind::UndeclaredSendSemantics { .. }
            | TransportErrorKind::ZeroIdentityField { .. }
            | TransportErrorKind::FrameSequenceOutOfRange { .. }
            | TransportErrorKind::TruncatedFrame { .. }
            | TransportErrorKind::PayloadTooLarge { .. }
            | TransportErrorKind::PayloadLengthMismatch { .. }
            | TransportErrorKind::HeaderChecksumMismatch
            | TransportErrorKind::PayloadChecksumMismatch
            | TransportErrorKind::HeaderArithmeticOverflow
            | TransportErrorKind::StaleEpoch { .. }
            | TransportErrorKind::FencedEpoch { .. }
            | TransportErrorKind::LeaseExpired { .. }
            | TransportErrorKind::ReorderWindowExceeded { .. }
            | TransportErrorKind::PeerUnauthenticated
            | TransportErrorKind::TenantMismatch
            | TransportErrorKind::SecurityContextMismatch
            | TransportErrorKind::TransferTimeout { .. }
            | TransportErrorKind::ConnectionLost
            | TransportErrorKind::PartialTransfer { .. }
            | TransportErrorKind::Io => FailureScope::Transfer,
        }
    }

    /// What the caller has to consider dead.
    #[must_use]
    pub const fn invalidates(&self) -> ResourceInvalidation {
        match self.kind {
            TransportErrorKind::RegistrationInvalidated
            | TransportErrorKind::RegistrationNotFound
            | TransportErrorKind::RegionOutOfBounds { .. }
            | TransportErrorKind::PermissionNotGranted => ResourceInvalidation::Registration,

            TransportErrorKind::LeaseExpired { .. }
            | TransportErrorKind::StaleEpoch { .. }
            | TransportErrorKind::FencedEpoch { .. }
            | TransportErrorKind::RoutingCacheExpired { .. } => ResourceInvalidation::Lease,

            // Anything that means the byte stream is no longer trustworthy kills the connection.
            // Continuing to read a stream after a framing violation is how a parser gets driven.
            TransportErrorKind::UnsupportedProtocolVersion { .. }
            | TransportErrorKind::IncompatibleStateSchemaVersion { .. }
            | TransportErrorKind::UnknownFrameKind { .. }
            | TransportErrorKind::HandshakeIncomplete
            | TransportErrorKind::BadMagic
            | TransportErrorKind::ReservedFieldNotZero
            | TransportErrorKind::UndeclaredSendSemantics { .. }
            | TransportErrorKind::ZeroIdentityField { .. }
            | TransportErrorKind::FrameSequenceOutOfRange { .. }
            | TransportErrorKind::TruncatedFrame { .. }
            | TransportErrorKind::PayloadTooLarge { .. }
            | TransportErrorKind::PayloadLengthMismatch { .. }
            | TransportErrorKind::HeaderChecksumMismatch
            | TransportErrorKind::HeaderArithmeticOverflow
            | TransportErrorKind::PeerUnauthenticated
            | TransportErrorKind::TenantMismatch
            | TransportErrorKind::SecurityContextMismatch
            | TransportErrorKind::ConnectionLost
            | TransportErrorKind::Io => ResourceInvalidation::Connection,

            TransportErrorKind::UnknownAccessClass { .. }
            | TransportErrorKind::PathAbsent { .. }
            | TransportErrorKind::ControlPayloadTooLarge { .. }
            | TransportErrorKind::ControlPlaneUnavailable
            | TransportErrorKind::ResourceStillLeased { .. }
            | TransportErrorKind::PinBudgetExhausted { .. }
            | TransportErrorKind::QueueFull { .. }
            | TransportErrorKind::ReceiveLimitsMismatch
            | TransportErrorKind::ReorderWindowExceeded { .. }
            | TransportErrorKind::PayloadChecksumMismatch
            | TransportErrorKind::RetryNotIdempotent
            | TransportErrorKind::TransferTimeout { .. }
            | TransportErrorKind::PartialTransfer { .. }
            | TransportErrorKind::EgressSchemeNotAllowed
            | TransportErrorKind::EgressHostNotAllowed
            | TransportErrorKind::EgressAddressBlocked { .. }
            | TransportErrorKind::EgressRedirectOutsideAllowlist
            | TransportErrorKind::EgressRedirectLimitExceeded { .. }
            | TransportErrorKind::EgressSizeLimitExceeded { .. }
            | TransportErrorKind::EgressTimeLimitExceeded { .. }
            | TransportErrorKind::EgressBandwidthLimitExceeded { .. }
            | TransportErrorKind::EgressTlsRequired
            | TransportErrorKind::EgressDigestMismatch
            | TransportErrorKind::EgressResolutionFailed => ResourceInvalidation::None,
        }
    }
}

impl fmt::Display for TransportError {
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per refusal; a table, not a branch"
    )]
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.kind {
            TransportErrorKind::UnsupportedProtocolVersion { local, peer } => write!(
                formatter,
                "peer speaks transport protocol {peer}, this build speaks {local}"
            ),
            TransportErrorKind::IncompatibleStateSchemaVersion { local, peer } => write!(
                formatter,
                "peer carries state schema {peer}, this build carries {local}; no mutual state \
                 transfer"
            ),
            TransportErrorKind::UnknownFrameKind { code } => {
                write!(formatter, "frame kind {code} is not known to this build")
            }
            TransportErrorKind::UnknownAccessClass { code } => {
                write!(formatter, "access class {code} is not known to this build")
            }
            TransportErrorKind::PathAbsent { class, reason } => {
                let cause = match reason {
                    PathAbsence::LibraryNotPresent => "its runtime library is not present",
                    PathAbsence::DeviceNotPresent => "the device or its driver is not present",
                    PathAbsence::NotImplementedInThisBuild => "this build does not implement it",
                    PathAbsence::DisabledByPolicy => "policy forbids it on this node",
                };
                write!(
                    formatter,
                    "access class {} is known to this build but not available here: {cause}",
                    class.code()
                )
            }
            TransportErrorKind::HandshakeIncomplete => {
                formatter.write_str("the connection has not completed its handshake")
            }
            TransportErrorKind::BadMagic => formatter.write_str("frame magic is not this protocol"),
            TransportErrorKind::ReservedFieldNotZero => {
                formatter.write_str("a reserved header field was not zero")
            }
            TransportErrorKind::UndeclaredSendSemantics { flags } => write!(
                formatter,
                "data frame flags {flags:#06x} declare no known send semantics; a retry \
                 permission is never assumed"
            ),
            TransportErrorKind::ReceiveLimitsMismatch => formatter.write_str(
                "the receive request names reassembly bounds this connection was not built with",
            ),
            TransportErrorKind::ZeroIdentityField { field } => {
                write!(
                    formatter,
                    "header field {field} is zero, which is the vacant slot"
                )
            }
            TransportErrorKind::FrameSequenceOutOfRange { sequence, total } => write!(
                formatter,
                "frame {sequence} is outside the {total} frames the transfer declares"
            ),
            TransportErrorKind::TruncatedFrame {
                expected,
                available,
            } => write!(
                formatter,
                "frame needs {expected} bytes and only {available} arrived"
            ),
            TransportErrorKind::PayloadTooLarge { declared, limit } => write!(
                formatter,
                "declared payload of {declared} bytes exceeds the {limit}-byte limit"
            ),
            TransportErrorKind::PayloadLengthMismatch { declared, received } => write!(
                formatter,
                "header declared {declared} payload bytes and {received} arrived"
            ),
            TransportErrorKind::HeaderChecksumMismatch => {
                formatter.write_str("header checksum does not cover the header that arrived")
            }
            TransportErrorKind::PayloadChecksumMismatch => {
                formatter.write_str("block checksum does not cover the payload that arrived")
            }
            TransportErrorKind::HeaderArithmeticOverflow => {
                formatter.write_str("a length computed from header fields would overflow")
            }
            TransportErrorKind::ControlPayloadTooLarge { declared, limit } => write!(
                formatter,
                "control plane message of {declared} bytes exceeds the {limit}-byte limit; the \
                 control plane does not move bulk payload"
            ),
            TransportErrorKind::ControlPlaneUnavailable => {
                formatter.write_str("control plane is unreachable; no new lease is issued")
            }
            TransportErrorKind::StaleEpoch { applied, offered } => write!(
                formatter,
                "control decision at epoch {offered} is not newer than the applied epoch {applied}"
            ),
            TransportErrorKind::FencedEpoch { fencing, current } => {
                write!(formatter, "fencing token {fencing} is fenced by {current}")
            }
            TransportErrorKind::RoutingCacheExpired {
                issued_at,
                ttl,
                now,
            } => write!(
                formatter,
                "routing entry issued at {issued_at} with ttl {ttl} is expired at {now}"
            ),
            TransportErrorKind::LeaseExpired {
                lease,
                deadline,
                now,
            } => write!(
                formatter,
                "lease {lease} expired at {deadline}; now is {now}"
            ),
            TransportErrorKind::ResourceStillLeased { outstanding } => write!(
                formatter,
                "{outstanding} lease(s) still protect this resource; it is not released"
            ),
            TransportErrorKind::PinBudgetExhausted {
                requested,
                remaining,
            } => write!(
                formatter,
                "pinning {requested} bytes exceeds the {remaining} bytes of budget left"
            ),
            TransportErrorKind::RegistrationNotFound => {
                formatter.write_str("no such memory registration")
            }
            TransportErrorKind::RegistrationInvalidated => {
                formatter.write_str("the memory registration has been invalidated")
            }
            TransportErrorKind::PermissionNotGranted => {
                formatter.write_str("the remote key does not carry the required permission")
            }
            TransportErrorKind::RegionOutOfBounds {
                offset,
                length,
                registered,
            } => write!(
                formatter,
                "offset {offset} length {length} addresses outside the {registered} registered bytes"
            ),
            TransportErrorKind::QueueFull {
                capacity,
                occupancy,
            } => write!(
                formatter,
                "bounded queue holds {occupancy} of {capacity}; the caller takes the backpressure"
            ),
            TransportErrorKind::ReorderWindowExceeded { window, gap } => write!(
                formatter,
                "a gap of {gap} frames exceeds the {window}-frame reassembly window"
            ),
            TransportErrorKind::PeerUnauthenticated => {
                formatter.write_str("the peer did not authenticate")
            }
            TransportErrorKind::TenantMismatch => {
                formatter.write_str("the transfer names a tenant this connection does not carry")
            }
            TransportErrorKind::SecurityContextMismatch => formatter
                .write_str("the transfer names a security context this connection does not carry"),
            TransportErrorKind::RetryNotIdempotent => {
                formatter.write_str("the operation did not declare itself idempotent")
            }
            TransportErrorKind::TransferTimeout { deadline_ms } => {
                write!(
                    formatter,
                    "the transfer exceeded its {deadline_ms} ms deadline"
                )
            }
            TransportErrorKind::ConnectionLost => formatter.write_str("the connection was lost"),
            TransportErrorKind::PartialTransfer { expected, received } => write!(
                formatter,
                "{received} of {expected} frames arrived; the partial result is not delivered"
            ),
            TransportErrorKind::EgressSchemeNotAllowed => {
                formatter.write_str("the scheme is not on the egress allowlist")
            }
            TransportErrorKind::EgressHostNotAllowed => {
                formatter.write_str("the host is not on the egress allowlist")
            }
            TransportErrorKind::EgressAddressBlocked { class } => {
                write!(formatter, "the host resolves to a {class} address")
            }
            TransportErrorKind::EgressRedirectOutsideAllowlist => {
                formatter.write_str("the redirect leaves the egress allowlist")
            }
            TransportErrorKind::EgressRedirectLimitExceeded { limit } => {
                write!(formatter, "more than {limit} redirects")
            }
            TransportErrorKind::EgressSizeLimitExceeded { limit } => {
                write!(formatter, "the body exceeds the {limit}-byte limit")
            }
            TransportErrorKind::EgressTimeLimitExceeded { limit_ms } => {
                write!(formatter, "the fetch exceeded its {limit_ms} ms limit")
            }
            TransportErrorKind::EgressBandwidthLimitExceeded {
                limit_bytes_per_second,
            } => write!(
                formatter,
                "the fetch exceeded {limit_bytes_per_second} bytes per second"
            ),
            TransportErrorKind::EgressTlsRequired => {
                formatter.write_str("the policy requires TLS with hostname verification")
            }
            TransportErrorKind::EgressDigestMismatch => {
                formatter.write_str("the quarantined bytes do not match the expected digest")
            }
            TransportErrorKind::EgressResolutionFailed => {
                formatter.write_str("the host did not resolve to any address")
            }
            TransportErrorKind::Io => formatter.write_str("an operating system error"),
        }
    }
}

impl Error for TransportError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        // The `&**` is what keeps the original reachable rather than summarised. A layer that
        // mapped somebody else's failure onto `TransportErrorKind::Io` and dropped the cause would
        // satisfy the type and lose the diagnosis.
        self.cause
            .as_ref()
            .map(|cause| &**cause as &(dyn Error + 'static))
    }
}

impl PartialEq for TransportError {
    /// Two refusals are equal when they are the same refusal. The cause is diagnostic and is not
    /// part of the identity: an `io::Error` has no `PartialEq` at all.
    fn eq(&self, other: &Self) -> bool {
        self.kind == other.kind
    }
}

impl Eq for TransportError {}

impl From<std::io::Error> for TransportError {
    /// Maps the host's failure without losing it: the original is the cause.
    fn from(error: std::io::Error) -> Self {
        let kind = match error.kind() {
            std::io::ErrorKind::TimedOut | std::io::ErrorKind::WouldBlock => {
                TransportErrorKind::TransferTimeout { deadline_ms: 0 }
            }
            std::io::ErrorKind::UnexpectedEof
            | std::io::ErrorKind::ConnectionReset
            | std::io::ErrorKind::ConnectionAborted
            | std::io::ErrorKind::BrokenPipe => TransportErrorKind::ConnectionLost,
            // A wildcard over `std::io::ErrorKind`, which is `#[non_exhaustive]` and carries
            // dozens of host-specific variants this crate has no distinct answer for. It is not a
            // wildcard over a closed enum of ours: `TransportErrorKind` is matched exhaustively in
            // `retryability`, `scope` and `invalidates`, and every host error that lands here still
            // keeps its original in the cause chain.
            _ => TransportErrorKind::Io,
        };
        Self::new(kind).with_cause(error)
    }
}
