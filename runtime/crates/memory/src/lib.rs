// =============================================================================
// File: lib.rs
// Description: The memory runtime: spaces with declared properties, tiers bound to them, a closed
//              residency machine, leases that defer release, and three allocators kept apart.
// Example: manager.allocate(AllocationRequest { .. })?
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `memory` is where the runtime says what memory *is*: a graph of spaces with different declared
//! properties, not one flat pool. It sits on `core-types`, `tensor` and `device`, and it depends on
//! no backend — a backend implements [`manager::SpaceAllocator`] for its own space, and everything
//! above it is the same for every vendor.
//!
//! Five rules shape it, and each of them is a test rather than a paragraph:
//!
//! - **a property comes from a declaration, never from a name.** `DeviceLocal` grants no kernel
//!   access and `LocalPersistent` grants no durability; reading a property nobody declared is
//!   [`error::MemoryRefusal::PropertyNotDeclared`], and a tier's durability is compared against
//!   every space behind it rather than taken from its label;
//! - **the transition table is the only statement of what may happen.**
//!   [`residency::RESIDENCY_TRANSITIONS`] is one constant; the validator scans it, the guards live
//!   in it, and the illegal-pair corpus is its complement over all 121 pairs. There is no second
//!   list;
//! - **a resource outlives its release request.** A buffer with a live lease is not freed, and the
//!   call says so — a deferral dressed as `Ok` is indistinguishable from a free;
//! - **a publication is a compare-and-swap on an exact generation.** The loser gets
//!   [`error::MemoryRefusal::PublicationStale`] with both numbers, and a reader of a representation
//!   sees one complete version or another, never a value being assembled;
//! - **admission refuses before the allocator runs.** A request that would take an admitted
//!   reservation's bytes is refused with the numbers, not discovered halfway through a decode step.
//!
//! Nothing here is an address. No type in this crate can be built from a pointer and none can be
//! turned into one; a physical location is not semantics, and the identities are nominal numbers
//! precisely so a device address cannot travel inside a logical handle.
//!
//! The P01 host pool is still here, unchanged, in [`host`]. It is one backend of one space now.

pub mod admission;
pub mod allocator;
pub mod backing;
pub mod error;
pub mod host;
pub mod identity;
pub mod lease;
pub mod manager;
pub mod paging;
pub mod representation;
pub mod residency;
pub mod space;
pub mod tier;
pub mod workload;

pub use admission::{AdmissionControl, MemoryReservation, ReservationRequest};
pub use allocator::{
    ActivationArena, ActivationHandle, BlockAllocator, BlockIndex, FragmentationReport, SpacePools,
    WeightSegmentAllocator, WeightSegmentId,
};
pub use backing::{BackingRefusal, EvictionBacking, ReplicaExactness, StateBackingRule};
pub use error::{ArithmeticSite, MemoryRefusal, MemoryResult, PoolKind, SizeSubject, Subject};
pub use host::{HostMemory, LeaseId, MAX_HOST_MEMORY_BYTES, MemoryError};
pub use identity::{
    BufferId, BufferLeaseId, ContentGeneration, EventId, ExecutionRegionId, GenerationKind,
    LogicalSequenceId, LogicalStateBlockId, MemoryIdentityKind, RegionGeneration,
    ReplicaSetGeneration, RepresentationGeneration, RepresentationId, ReservationId,
    StateReplicaId, TransferId,
};
pub use lease::{
    BufferLease, LeaseLedger, LeaseObservation, StagingPlan, TransferCost, TransferKind,
    TransferTicket,
};
pub use manager::{
    AllocationRequest, HostPageablePool, MemoryManager, MemoryTarget, MovePolicy, PlacementIntent,
    ResidencyInfo, ResourceId, RuntimeMemoryManager, SpaceAllocator,
};
pub use paging::{
    PageCandidate, PageScore, PagingPolicy, PagingPolicySet, RecomputeCost, ResourceClass,
};
pub use representation::{
    CoherenceState, CoherenceTag, PhysicalLayout, PhysicalRepresentation, PhysicalShard,
    PublishedRepresentation, RepresentationSlot, StorageEncodingRef,
};
pub use residency::{
    ExpectedContentIdentity, RESIDENCY_TRANSITIONS, ResidencyKind, ResidencyTransition,
    SealComponent, StateBlockPlacement, StateBlockResidency, TransitionContext, TransitionGuard,
    lookup,
};
pub use space::{
    DmaRegistration, DurabilityClass, KernelAccess, MemorySpaceDescriptor, MemorySpaceRegistry,
    SPACE_CAPABILITY_NAMESPACE, SpaceBandwidth, SpaceLatency, SpaceProperty,
};
pub use tier::{
    CrossTierReplicaPolicy, MinimumHotResidency, StateEvictionPolicy, StatePrefetchPolicy,
    StateTierCapability, StateTierPolicy, StateWritebackPolicy, TierAccess, TierDataMovement,
    TierRegistry,
};

#[cfg(test)]
mod tests {
    use std::fs;

    #[test]
    fn memory_has_no_backend_or_serving_dependency() {
        // The rule read out of the manifest rather than remembered at review. A memory runtime
        // that depended on a backend would have to know what a device address is, and the first
        // thing it would do with that knowledge is put one in a handle.
        let manifest = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("the crate can read its own manifest");

        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            if section.contains("dependencies")
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, value)) = line.split_once('=')
            {
                dependencies.push((name.trim().to_owned(), value.trim().to_owned()));
            }
        }

        for (name, value) in &dependencies {
            assert!(
                !value.contains("backends/"),
                "memory must not path-depend on anything under runtime/backends/: `{name}`"
            );
            assert!(
                value.contains("path = \"../"),
                "every dependency of this crate is a workspace path dependency: `{name}`"
            );
        }
        // The exact list is the assertion that can actually fail usefully. A nineteen-substring
        // blocklist beside it was decoration: every name it forbade was already excluded by this
        // line, and a blocklist that can only agree with the list beside it is not a second check.
        assert_eq!(
            dependencies
                .iter()
                .map(|(name, _)| name.as_str())
                .collect::<Vec<_>>(),
            vec!["tenta-core-types", "tenta-device", "tenta-tensor"],
            "the crate grew a dependency nobody in this card asked for"
        );
    }
}

/// A physical location is not semantics, and the proof is a compilation that must fail.
///
/// There is no constructor anywhere in this crate that takes a pointer or a device address, and no
/// accessor that returns one. The identities are nominal numbers; the placements name a tier and a
/// space; the shards name offsets *within a representation*, which is a layout question rather
/// than a location.
///
/// ```compile_fail
/// use tenta_memory::{MemorySpaceDescriptor, PhysicalShard};
///
/// # fn main() -> Result<(), Box<dyn std::error::Error>> {
/// let shard: PhysicalShard = todo!();
/// let address: *const u8 = shard.device_address();
/// # Ok(())
/// # }
/// ```
///
/// A tier is likewise not something a value can be relabelled into: [`tier::StateTierCapability`]
/// has no public constructor other than `declare`, which compares the claim against the spaces.
///
/// ```compile_fail
/// use tenta_memory::{DurabilityClass, StateTierCapability};
/// use tenta_device::state::{AlignmentRequirement, StateTierKind};
///
/// # fn main() {
/// let tier = StateTierCapability {
///     tier: StateTierKind::LocalPersistent,
///     memory_spaces: Vec::new(),
///     persistence: DurabilityClass::SurvivesPowerLoss,
///     alignment: AlignmentRequirement(4096),
///     maximum_transfer: None,
/// };
/// # }
/// ```
pub mod a_location_is_not_semantics {}

/// A replica-set generation is advanced by the manager or by nobody, and the proof is a
/// compilation that must fail.
///
/// `StateBlockPlacement::with_next_set_generation` is `pub(crate)`. Chapter 16's rule is that
/// nothing a live event protects is removed or replaced before the event ends, and a *public* value
/// transform that produced a placement in a newer generation handed every caller a candidate to
/// publish in place of the real one — which is why `TF-P02-014` recorded the generation half of
/// `lease_blocks_eviction_and_generation_change` as unprovable. The only path is
/// [`MemoryManager::publish_placement`], which observes its own [`lease::LeaseLedger`], looks the
/// pair up in [`residency::RESIDENCY_TRANSITIONS`], and advances nothing when a guard refuses.
///
/// ```compile_fail
/// use tenta_memory::StateBlockPlacement;
///
/// # fn main() {
/// let placement: StateBlockPlacement = todo!();
/// let next = placement.with_next_set_generation();
/// # }
/// ```
pub mod a_generation_is_advanced_by_the_manager {}
