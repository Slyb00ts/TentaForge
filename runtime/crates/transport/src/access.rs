// =============================================================================
// File: access.rs
// Description: Chapter 28.3's four access classes, what each adapter declares it can do, and the
//              rule that a missing library removes a path rather than stopping the process.
// Example: let paths = TransportPathSet::probe(&probes);
// =============================================================================

use crate::error::{TransportError, TransportErrorKind, TransportResult};
use crate::plane::RouteTicket;
use crate::registration::{BufferRef, Registration, RemoteAccess};
use crate::transfer::{OutboundSend, TransportTransferTicket};
use std::sync::Arc;

/// How an adapter talks to the network.
///
/// Chapter 28.3's table, exactly. Related to but **not** the same vocabulary as
/// `tenta_device::HardwareAccessClass`, whose four variants are `DriverDirect`, `SystemFramework`,
/// `PortableApi` and `ExternalRuntime` — a different set for a different table, in chapter 11.2.
/// The two overlap on `DriverDirect` and diverge on the other three, so they are two types and the
/// overlap is stated here rather than being hidden by a shared name that would be wrong for six of
/// the eight variants.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum TransportAccessClass {
    /// A documented kernel UAPI — a project-owned verbs UAPI, for instance. Optional, and held to
    /// the same versioning discipline as a GPU backend.
    DriverDirect,
    /// A system component loaded at runtime: `libibverbs`/rdma-core on Linux, Network Direct on
    /// Windows. The primary RDMA path, and a system component rather than a vendor SDK.
    SystemLibrary,
    /// A vendor provider loaded by the system loader. Local to the adapter, no build-time
    /// dependency.
    VendorProvider,
    /// TCP or QUIC through the standard system API. **Always available.**
    Portable,
}

impl TransportAccessClass {
    pub const ALL: [Self; 4] = [
        Self::DriverDirect,
        Self::SystemLibrary,
        Self::VendorProvider,
        Self::Portable,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DriverDirect => "driver-direct",
            Self::SystemLibrary => "system-library",
            Self::VendorProvider => "vendor-provider",
            Self::Portable => "portable",
        }
    }

    #[must_use]
    pub const fn code(self) -> u16 {
        match self {
            Self::DriverDirect => 1,
            Self::SystemLibrary => 2,
            Self::VendorProvider => 3,
            Self::Portable => 4,
        }
    }

    /// Reads a class out of untrusted input. Unknown is a refusal, never the portable fallback —
    /// silently answering "portable" would let a peer negotiate a path nobody chose.
    pub fn from_code(code: u16) -> TransportResult<Self> {
        match Self::ALL.iter().copied().find(|class| class.code() == code) {
            Some(class) => Ok(class),
            None => Err(TransportError::new(
                TransportErrorKind::UnknownAccessClass { code },
            )),
        }
    }
}

/// Why a transport path is not there.
///
/// Carried as data because the operator's answer differs: a missing library is an install, an
/// unsupported platform is not.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathAbsence {
    /// The runtime library this path needs was not found.
    LibraryNotPresent,
    /// The device or its driver is not present.
    DeviceNotPresent,
    /// This build does not implement the path at all.
    NotImplementedInThisBuild,
    /// Policy forbids the path on this node.
    DisabledByPolicy,
}

impl PathAbsence {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::LibraryNotPresent => "library-not-present",
            Self::DeviceNotPresent => "device-not-present",
            Self::NotImplementedInThisBuild => "not-implemented-in-this-build",
            Self::DisabledByPolicy => "disabled-by-policy",
        }
    }
}

/// Whether one access class is usable on this node.
///
/// Chapter 28.3: the absence of a transport library means the absence of that path, **not** a
/// startup error. So absence is a value with a reason, not an `Err` from a constructor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PathAvailability {
    Available,
    Absent(PathAbsence),
}

/// The set of paths this node has.
///
/// Building one cannot fail. That is the whole content of
/// `missing_transport_library_is_absent_path_not_startup_error`: probing every class, finding three
/// of them missing, and still having a working set with `Portable` in it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TransportPathSet {
    entries: [(TransportAccessClass, PathAvailability); 4],
}

impl TransportPathSet {
    /// Probes every class. `Portable` is not probed: it is standard system API and chapter 28.3
    /// calls it the always-available fallback, so it is declared available by construction and the
    /// prober is not given a chance to remove it.
    #[must_use]
    pub fn probe(probe: &dyn Fn(TransportAccessClass) -> PathAvailability) -> Self {
        let mut entries = [
            (
                TransportAccessClass::DriverDirect,
                PathAvailability::Absent(PathAbsence::NotImplementedInThisBuild),
            ),
            (
                TransportAccessClass::SystemLibrary,
                PathAvailability::Absent(PathAbsence::NotImplementedInThisBuild),
            ),
            (
                TransportAccessClass::VendorProvider,
                PathAvailability::Absent(PathAbsence::NotImplementedInThisBuild),
            ),
            (TransportAccessClass::Portable, PathAvailability::Available),
        ];
        for entry in &mut entries {
            if entry.0 != TransportAccessClass::Portable {
                entry.1 = probe(entry.0);
            }
        }
        Self { entries }
    }

    #[must_use]
    pub fn availability(&self, class: TransportAccessClass) -> PathAvailability {
        self.entries
            .iter()
            .find(|(candidate, _)| *candidate == class)
            .map_or(
                PathAvailability::Absent(PathAbsence::NotImplementedInThisBuild),
                |(_, availability)| *availability,
            )
    }

    #[must_use]
    pub fn available(&self) -> Vec<TransportAccessClass> {
        self.entries
            .iter()
            .filter(|(_, availability)| *availability == PathAvailability::Available)
            .map(|(class, _)| *class)
            .collect()
    }

    /// The class the cost model chose, or a refusal if it is not there.
    ///
    /// Chapter 28.3 again: RDMA is not assumed faster. The choice is the caller's cost model, and
    /// this only says whether the choice exists.
    pub fn require(&self, class: TransportAccessClass) -> TransportResult<TransportAccessClass> {
        match self.availability(class) {
            PathAvailability::Available => Ok(class),
            // The reason travels with the refusal. Until 2026-08-25 this bound `Absent(_)` and
            // answered `UnknownAccessClass { code: class.code() }`, which was false twice over:
            // the parameter is a `TransportAccessClass`, so the type system has already ruled out
            // a code this build does not know, and `class.code()` is total over four variants —
            // the error could not carry an unknown code even in principle. What it did carry was
            // a sentence telling the operator to go looking for a build that understands class 2,
            // when the actual answer was "install the library". `availability()` still knew.
            PathAvailability::Absent(reason) => {
                Err(TransportError::new(TransportErrorKind::PathAbsent {
                    class,
                    reason,
                }))
            }
        }
    }
}

/// What encryption in transit an adapter offers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncryptionInTransit {
    /// The adapter always encrypts.
    Always,
    /// The adapter can encrypt if asked.
    OnRequest,
    /// The adapter cannot encrypt. A data class whose policy requires it does not use this path.
    NotOffered,
}

/// Whether the tenant's data-class policy demands encryption in transit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EncryptionRequirement {
    RequiredByPolicy,
    NotRequired,
}

/// What an adapter can do.
///
/// Every field is declared, and nothing is inferred from the access class. Two `SystemLibrary`
/// adapters may differ on all of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TransportCapabilities {
    pub access_class: TransportAccessClass,
    pub max_payload_bytes: u64,
    pub max_block_bytes: u64,
    pub scatter_gather: bool,
    pub remote_atomics: bool,
    /// Whether registered memory is transferred without a staging copy.
    pub zero_copy_registration: bool,
    pub encryption_in_transit: EncryptionInTransit,
    pub max_concurrent_transfers: usize,
    pub completion_queue_depth: usize,
}

impl TransportCapabilities {
    /// Whether this path may carry data of a class whose policy requires encryption.
    ///
    /// `NotOffered` against `RequiredByPolicy` is a refusal, not a warning and not a downgrade.
    pub fn admit_data_class(
        &self,
        requirement: EncryptionRequirement,
    ) -> TransportResult<EncryptionInTransit> {
        match (requirement, self.encryption_in_transit) {
            (EncryptionRequirement::RequiredByPolicy, EncryptionInTransit::NotOffered) => {
                Err(TransportError::new(TransportErrorKind::EgressTlsRequired))
            }
            (_, offered) => Ok(offered),
        }
    }
}

/// What a receiver is prepared to accept.
///
/// Every field is read by [`PointToPointTransport::receive`]. `expected`, `limits` and
/// `deadline_ms` can each refuse; `writer` names the authority the returned ticket's fencing token
/// belongs to; `contract` is carried onto the ticket and is **not** enforced by the portable path,
/// which is recorded rather than implied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReceiveRequest {
    pub expected: crate::frame::TransferIdentity,
    /// The reassembly bounds this receive is prepared to work under. They must be the bounds the
    /// connection was established with: they size what a hostile sender can make the receiver hold,
    /// so a per-call value that quietly did nothing would be worse than a refusal.
    pub limits: crate::transfer::AssemblerLimits,
    /// The ordering and visibility the receiver will honour. Declared, because "whatever the
    /// adapter does" is the answer that differs between adapters.
    pub contract: crate::registration::TransferContract,
    /// How long this one receive may wait. Armed on the socket for the call.
    pub deadline_ms: u64,
    /// The node this receiver holds responsible for the frames it is about to read.
    ///
    /// The wire carries an epoch but no node, so the holder half of the fencing token on the
    /// returned ticket has to be declared by the caller. It is declared here rather than invented
    /// in the adapter, which is what happened until 2026-08-24.
    pub writer: crate::plane::TransportNodeId,
}

/// Chapter 28.1's point-to-point transport.
///
/// The four methods of the architecture's trait, with the send request erased to
/// [`OutboundSend`] so the trait stays object safe while the idempotent/at-most-once distinction
/// survives as data. `register` hands back an `Arc` because a registration is shared by every
/// transfer that names it and must not be copied per transfer.
pub trait PointToPointTransport: Send + Sync {
    fn register(
        &self,
        memory: BufferRef,
        access: RemoteAccess,
    ) -> TransportResult<Arc<Registration>>;

    fn send(&self, request: OutboundSend) -> TransportResult<TransportTransferTicket>;

    fn receive(&self, request: ReceiveRequest) -> TransportResult<TransportTransferTicket>;

    fn capabilities(&self) -> TransportCapabilities;
}

/// The route a caller intends to use, together with the class it was chosen from. Kept together so
/// a report can say which path a transfer actually took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChosenPath {
    pub class: TransportAccessClass,
    pub ticket: RouteTicket,
}
