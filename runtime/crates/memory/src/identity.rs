// =============================================================================
// File: identity.rs
// Description: The nominal identities and monotonic generations of the memory runtime. Nothing
//              here is an address, an offset into a device aperture or a driver handle.
// Example: let buffer = BufferId::new(7)?; let next = ContentGeneration::initial().successor()?;
// =============================================================================

use crate::error::{MemoryRefusal, MemoryResult};
use std::fmt;
use std::num::NonZeroU64;

/// Which identity refused, for the boundaries where the type is no longer carrying the
/// distinction.
///
/// There is no `Unknown`. A kind this build does not know is a refusal, because a value that
/// decodes as "some identity" is exactly what the distinct types exist to prevent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum MemoryIdentityKind {
    Buffer,
    BufferLease,
    Event,
    Transfer,
    Reservation,
    Representation,
    LogicalStateBlock,
    StateReplica,
    LogicalSequence,
    ExecutionRegion,
}

impl MemoryIdentityKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::BufferLease => "buffer-lease",
            Self::Event => "event",
            Self::Transfer => "transfer",
            Self::Reservation => "reservation",
            Self::Representation => "representation",
            Self::LogicalStateBlock => "logical-state-block",
            Self::StateReplica => "state-replica",
            Self::LogicalSequence => "logical-sequence",
            Self::ExecutionRegion => "execution-region",
        }
    }
}

impl fmt::Display for MemoryIdentityKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

macro_rules! memory_id {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// A nominal type over a non-zero number. It carries no pointer, no device address and no
        /// driver handle: a physical location is not semantics, so nothing here can leak one.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(NonZeroU64);

        impl $name {
            /// The kind this identity is, for the refusal it produces.
            pub const KIND: MemoryIdentityKind = $kind;

            /// The smallest legal value, for the `const` contexts that need a representative.
            pub const ONE: Self = Self(NonZeroU64::MIN);

            /// Builds the identity, refusing zero.
            ///
            /// Zero is the vacant slot: a buffer nobody allocated, a lease read out of memory that
            /// was never written. Admitting it would let untouched bytes answer as a live resource.
            pub fn new(raw: u64) -> MemoryResult<Self> {
                match NonZeroU64::new(raw) {
                    Some(value) => Ok(Self(value)),
                    None => Err(MemoryRefusal::ZeroIdentity { kind: Self::KIND }),
                }
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0.get()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}:{}", Self::KIND.as_str(), self.0.get())
            }
        }
    };
}

memory_id!(
    BufferId,
    MemoryIdentityKind::Buffer,
    "One physical allocation inside one memory space."
);
memory_id!(
    BufferLeaseId,
    MemoryIdentityKind::BufferLease,
    "One reader's or writer's claim on a buffer. A buffer is not released while one of these is \
     alive, however many events are still outstanding behind it."
);
memory_id!(
    EventId,
    MemoryIdentityKind::Event,
    "One asynchronous completion a lease waits on. Prefetch, writeback, eviction and migration \
     are all of them events."
);
memory_id!(
    TransferId,
    MemoryIdentityKind::Transfer,
    "One data movement between memory spaces, together with the cost that had to be admitted \
     before it was issued."
);
memory_id!(
    ReservationId,
    MemoryIdentityKind::Reservation,
    "One admitted claim on capacity of a memory space, held before any allocation runs."
);
memory_id!(
    RepresentationId,
    MemoryIdentityKind::Representation,
    "One physical representation of a logical tensor. Distinct from the tensor: a tensor may have \
     several, sharded or replicated across spaces."
);
memory_id!(
    LogicalStateBlockId,
    MemoryIdentityKind::LogicalStateBlock,
    "One logical block of state. Logical: it names no tier and no space on its own."
);
memory_id!(
    StateReplicaId,
    MemoryIdentityKind::StateReplica,
    "One replica of a logical state block. Which tier it sits in is a property of its placement, \
     not of its identity."
);
memory_id!(
    LogicalSequenceId,
    MemoryIdentityKind::LogicalSequence,
    "One long-lived variable-length resource — a request's key/value or recurrent state — mapped \
     onto a list of fixed-size blocks."
);
memory_id!(
    ExecutionRegionId,
    MemoryIdentityKind::ExecutionRegion,
    "One execution region. An activation buffer does not outlive it."
);

/// Which generation counter refused, so a caller can tell the exhausted one from the others
/// without parsing a message.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GenerationKind {
    Content,
    ReplicaSet,
    Representation,
    Region,
}

impl GenerationKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Content => "content generation",
            Self::ReplicaSet => "replica-set generation",
            Self::Representation => "representation generation",
            Self::Region => "region generation",
        }
    }
}

impl fmt::Display for GenerationKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

macro_rules! generation {
    ($name:ident, $kind:expr, $doc:literal) => {
        #[doc = $doc]
        ///
        /// The order is the numeric one and it is total, because a comparison between two values
        /// of this counter is what decides whether a publication is stale.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
        pub struct $name(u64);

        impl $name {
            /// Which counter this is, for the refusal it produces when exhausted.
            pub const KIND: GenerationKind = $kind;

            /// The value a generation starts at.
            pub const INITIAL: Self = Self(0);

            #[must_use]
            pub const fn initial() -> Self {
                Self::INITIAL
            }

            /// Takes a generation as it was read back from a durable record. Any value is a legal
            /// generation; the rule this type enforces is about advancing one.
            #[must_use]
            pub const fn from_raw(raw: u64) -> Self {
                Self(raw)
            }

            #[must_use]
            pub const fn get(self) -> u64 {
                self.0
            }

            /// The next value, refusing at the maximum.
            ///
            /// Wrapping would republish a generation that has already been published, and every
            /// compare-and-swap that compares this counter would then accept a stale writer.
            pub fn successor(self) -> MemoryResult<Self> {
                match self.0.checked_add(1) {
                    Some(next) => Ok(Self(next)),
                    None => Err(MemoryRefusal::GenerationExhausted {
                        counter: Self::KIND,
                        at: self.0,
                    }),
                }
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                write!(formatter, "{}", self.0)
            }
        }
    };
}

generation!(
    ContentGeneration,
    GenerationKind::Content,
    "The generation of the *content* of one state block. A copy-on-write append opens a new one; \
     an exact relocation does not."
);
generation!(
    ReplicaSetGeneration,
    GenerationKind::ReplicaSet,
    "The generation of the replica set of one block. Publishing a placement compares this exact \
     value, so a preparation built against an older set cannot win."
);
generation!(
    RepresentationGeneration,
    GenerationKind::Representation,
    "The generation of the published physical representation of a tensor. Prefetch and exact \
     relocation change this and nothing about the logical version."
);
generation!(
    RegionGeneration,
    GenerationKind::Region,
    "The generation of an execution region. Reopening a region advances it, so a handle from the \
     closed region cannot be mistaken for one of the new region."
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identities_refuse_zero_and_do_not_interconvert() {
        assert_eq!(
            BufferId::new(0),
            Err(MemoryRefusal::ZeroIdentity {
                kind: MemoryIdentityKind::Buffer
            })
        );
        assert_eq!(
            EventId::new(0),
            Err(MemoryRefusal::ZeroIdentity {
                kind: MemoryIdentityKind::Event
            })
        );
        let buffer = BufferId::new(7).expect("non-zero");
        assert_eq!(buffer.to_string(), "buffer:7");
        assert_eq!(buffer.get(), 7);
    }

    #[test]
    fn a_generation_refuses_to_wrap() {
        assert_eq!(
            ContentGeneration::from_raw(u64::MAX).successor(),
            Err(MemoryRefusal::GenerationExhausted {
                counter: GenerationKind::Content,
                at: u64::MAX
            })
        );
        assert_eq!(
            ContentGeneration::initial()
                .successor()
                .expect("a successor")
                .get(),
            1
        );
    }
}

/// The identities do not interconvert, and the proof is a compilation that must fail.
///
/// ```compile_fail
/// use tenta_memory::identity::{BufferId, BufferLeaseId};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let buffer = BufferId::new(1)?;
/// let lease: BufferLeaseId = buffer;
/// # Ok(())
/// # }
/// ```
///
/// The *accessor* direction is closed: no identity here can be turned back into an address,
/// because there is no method that returns one. The constructor direction is not, and the snippet
/// below says so by casting a pointer into `new` on its second line — any `u64` is a legal
/// identity number, and nothing at this level could tell one that came from an address apart from
/// one that came from a counter. What the type guarantees is that the number cannot get *out* as
/// a pointer, which is what stops a device address travelling inside a logical handle.
///
/// ```compile_fail
/// use tenta_memory::identity::BufferId;
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let address: *const u8 = std::ptr::null();
/// let buffer = BufferId::new(address as u64)?;
/// let back: *const u8 = buffer.as_ptr();
/// # Ok(())
/// # }
/// ```
pub mod memory_identities_do_not_interconvert {}
