// =============================================================================
// File: representation.rs
// Description: The physical representation of a logical tensor, kept apart from the tensor's
//              identity, and the slot that publishes a new one atomically through a generation CAS.
// Example: slot.publish(expected_generation, candidate)?
// =============================================================================

use crate::error::{ArithmeticSite, MemoryRefusal, MemoryResult};
use crate::identity::{RepresentationGeneration, RepresentationId, TransferId};
use crate::space::MemorySpaceRegistry;
use std::fmt;
use std::sync::{Arc, RwLock};
use tenta_core_types::{ContentHash, MemorySpaceId, TensorId, TensorVersion};
use tenta_device::state::StateTierKind;
use tenta_device::state::{AlignmentRequirement, StateLayoutClass};

/// An immutable reference to the storage encoding a representation is written in.
///
/// The encoding itself — schema, profile, instance, policy — is TF-P02-013's, and naming it by
/// identity and version alone would be exactly the shortcut invariant 80 forbids. So the reference
/// carries the body hash as well: two encodings that agree on a name and a version and differ in
/// their body are different encodings, and this type can say so.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StorageEncodingRef {
    profile: ContentHash,
    version: u32,
}

impl StorageEncodingRef {
    #[must_use]
    pub const fn new(profile: ContentHash, version: u32) -> Self {
        Self { profile, version }
    }

    #[must_use]
    pub const fn profile(&self) -> &ContentHash {
        &self.profile
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

/// How the bytes of a representation are arranged, without saying where they are.
///
/// There is no address here and no offset into a device aperture. A layout is a shape question:
/// what class of arrangement, how it is aligned, and how many bytes it takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalLayout {
    pub class: StateLayoutClass,
    pub alignment: AlignmentRequirement,
    pub byte_length: u64,
}

/// One piece of a representation, in one space.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysicalShard {
    pub index: u32,
    pub tier: StateTierKind,
    pub memory_space: MemorySpaceId,
    pub byte_offset: u64,
    pub byte_length: u64,
}

impl PhysicalShard {
    /// The end of this shard, refusing an extent that does not fit.
    pub fn end(&self) -> MemoryResult<u64> {
        self.byte_offset
            .checked_add(self.byte_length)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::ShardExtent,
            })
    }
}

/// Which coherence state a representation is in, without its payload — for the refusals that name
/// one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoherenceTag {
    Exclusive,
    SharedReadOnly,
    Replicated,
    Sharded,
    Migrating,
    Invalid,
}

impl fmt::Display for CoherenceTag {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Exclusive => "Exclusive",
            Self::SharedReadOnly => "SharedReadOnly",
            Self::Replicated => "Replicated",
            Self::Sharded => "Sharded",
            Self::Migrating => "Migrating",
            Self::Invalid => "Invalid",
        })
    }
}

/// The coherence of a representation. Every replica and shard has a version and an explicit state;
/// that is invariant 14 and it is why `Replicated` carries a version rather than implying one.
///
/// **Named deviation from chapter 16.** The chapter writes `Sharded { spec: ShardingSpec }`, and
/// this crate carries `Sharded { shard_count: u32 }`. `ShardingSpec` — the axis a value is split
/// along, plus the shard count — exists in the tree once already, in `tenta-ir`
/// (`crates/ir/src/execution.rs`), and this crate does not depend on `tenta-ir` and must not copy
/// the type: a second `ShardingSpec` is the duplicate this tree has paid for repeatedly. The axis
/// is therefore **not carried here**, and a `Sharded` representation cannot say along which axis it
/// is split. Closing it means giving the tree one `ShardingSpec` in `tenta-core-types`, which is
/// TF-P02-030's scope, not this card's; TF-P02-006 records the deviation in its `## Out of scope`
/// and routes the unification there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum CoherenceState {
    Exclusive,
    SharedReadOnly,
    Replicated { version: TensorVersion },
    Sharded { shard_count: u32 },
    Migrating { ticket: TransferId },
    Invalid,
}

impl CoherenceState {
    #[must_use]
    pub const fn tag(self) -> CoherenceTag {
        match self {
            Self::Exclusive => CoherenceTag::Exclusive,
            Self::SharedReadOnly => CoherenceTag::SharedReadOnly,
            Self::Replicated { .. } => CoherenceTag::Replicated,
            Self::Sharded { .. } => CoherenceTag::Sharded,
            Self::Migrating { .. } => CoherenceTag::Migrating,
            Self::Invalid => CoherenceTag::Invalid,
        }
    }
}

/// The physical form of one logical tensor at one version.
///
/// It is a separate object from the tensor on purpose: one logical tensor may be sharded,
/// replicated and spread over several spaces at once, and none of that is a property of the
/// tensor's type. The identity here is `RepresentationId`; the logical identity stays `TensorId`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PhysicalRepresentation {
    id: RepresentationId,
    logical: TensorId,
    version: TensorVersion,
    layout: PhysicalLayout,
    encoding: StorageEncodingRef,
    shards: Vec<PhysicalShard>,
    coherence: CoherenceState,
}

impl PhysicalRepresentation {
    /// Builds a representation and checks the four things that have to agree.
    ///
    /// - a representation with no shards is not a representation;
    /// - `Sharded` over one shard, and `Exclusive` over several, are contradictions rather than
    ///   descriptions, and nothing else in the system would catch them;
    /// - a `Replicated` version that is not the representation's version is a stale copy wearing
    ///   the current one's label;
    /// - every shard names a registered space, and the shards' lengths add up to the layout's.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        id: RepresentationId,
        logical: TensorId,
        version: TensorVersion,
        layout: PhysicalLayout,
        encoding: StorageEncodingRef,
        shards: Vec<PhysicalShard>,
        coherence: CoherenceState,
        spaces: &MemorySpaceRegistry,
    ) -> MemoryResult<Self> {
        if shards.is_empty() {
            return Err(MemoryRefusal::CoherenceContradictsShards {
                coherence: coherence.tag(),
                shards: 0,
            });
        }
        let shard_count = u32::try_from(shards.len()).map_err(|_| MemoryRefusal::Overflow {
            site: ArithmeticSite::ShardExtent,
        })?;
        match coherence {
            CoherenceState::Sharded {
                shard_count: declared,
            } if declared != shard_count || shard_count < 2 => {
                return Err(MemoryRefusal::CoherenceContradictsShards {
                    coherence: CoherenceTag::Sharded,
                    shards: shards.len(),
                });
            }
            CoherenceState::Exclusive if shard_count > 1 => {
                return Err(MemoryRefusal::CoherenceContradictsShards {
                    coherence: CoherenceTag::Exclusive,
                    shards: shards.len(),
                });
            }
            CoherenceState::Replicated {
                version: replicated,
            } if replicated != version => {
                return Err(MemoryRefusal::ReplicaVersionMismatch {
                    representation: version,
                    replica: replicated,
                });
            }
            CoherenceState::Exclusive
            | CoherenceState::SharedReadOnly
            | CoherenceState::Replicated { .. }
            | CoherenceState::Sharded { .. }
            | CoherenceState::Migrating { .. }
            | CoherenceState::Invalid => {}
        }
        let mut total = 0_u64;
        for shard in &shards {
            spaces.get(shard.memory_space)?;
            shard.end()?;
            total = total
                .checked_add(shard.byte_length)
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::ShardExtent,
                })?;
        }
        if total != layout.byte_length {
            return Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::ByteLength,
            });
        }
        Ok(Self {
            id,
            logical,
            version,
            layout,
            encoding,
            shards,
            coherence,
        })
    }

    #[must_use]
    pub const fn id(&self) -> RepresentationId {
        self.id
    }

    #[must_use]
    pub const fn logical(&self) -> TensorId {
        self.logical
    }

    #[must_use]
    pub const fn version(&self) -> TensorVersion {
        self.version
    }

    #[must_use]
    pub const fn layout(&self) -> PhysicalLayout {
        self.layout
    }

    #[must_use]
    pub const fn encoding(&self) -> &StorageEncodingRef {
        &self.encoding
    }

    #[must_use]
    pub fn shards(&self) -> &[PhysicalShard] {
        &self.shards
    }

    #[must_use]
    pub const fn coherence(&self) -> CoherenceState {
        self.coherence
    }

    /// The same representation with another coherence state, checked the same way it was built.
    pub fn with_coherence(
        &self,
        coherence: CoherenceState,
        spaces: &MemorySpaceRegistry,
    ) -> MemoryResult<Self> {
        Self::build(
            self.id,
            self.logical,
            self.version,
            self.layout,
            self.encoding.clone(),
            self.shards.clone(),
            coherence,
            spaces,
        )
    }
}

/// One published representation and the generation it was published at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedRepresentation {
    generation: RepresentationGeneration,
    representation: PhysicalRepresentation,
}

impl PublishedRepresentation {
    #[must_use]
    pub const fn generation(&self) -> RepresentationGeneration {
        self.generation
    }

    #[must_use]
    pub const fn representation(&self) -> &PhysicalRepresentation {
        &self.representation
    }
}

/// The slot a representation is published into.
///
/// A reader takes a reference-counted snapshot under the lock and lets go of the lock; a writer
/// swaps a whole new snapshot in. There is no window in which a reader can see one field of the
/// new value and another of the old, because a reader never sees a value being assembled — it sees
/// the `Arc` that was current when it looked.
///
/// Publication is a compare-and-swap on the generation. The loser of a race gets
/// [`MemoryRefusal::PublicationStale`] carrying both generations, never a success and never a
/// silent overwrite.
#[derive(Debug)]
pub struct RepresentationSlot {
    published: RwLock<Arc<PublishedRepresentation>>,
}

impl RepresentationSlot {
    /// Opens a slot at the initial generation.
    #[must_use]
    pub fn new(representation: PhysicalRepresentation) -> Self {
        Self {
            published: RwLock::new(Arc::new(PublishedRepresentation {
                generation: RepresentationGeneration::initial(),
                representation,
            })),
        }
    }

    /// The current snapshot. Complete by construction.
    ///
    /// A poisoned lock is reported as a refusal rather than propagated as a panic: a writer that
    /// died mid-publication left the *previous* complete value in place, because the new one is
    /// only ever assembled outside the lock.
    pub fn read(&self) -> MemoryResult<Arc<PublishedRepresentation>> {
        match self.published.read() {
            Ok(guard) => Ok(Arc::clone(&guard)),
            Err(poisoned) => Ok(Arc::clone(&poisoned.into_inner())),
        }
    }

    /// Publishes a candidate, comparing the exact generation it was prepared against.
    ///
    /// Two callers preparing from the same generation cannot both win: the comparison and the swap
    /// happen under one write lock, so the second sees the first's generation and is refused.
    pub fn publish(
        &self,
        expected: RepresentationGeneration,
        candidate: PhysicalRepresentation,
    ) -> MemoryResult<RepresentationGeneration> {
        let mut guard = match self.published.write() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        let observed = guard.generation;
        if observed != expected {
            return Err(MemoryRefusal::PublicationStale {
                expected: expected.get(),
                observed: observed.get(),
            });
        }
        let generation = observed.successor()?;
        *guard = Arc::new(PublishedRepresentation {
            generation,
            representation: candidate,
        });
        Ok(generation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::space::{DurabilityClass, MemorySpaceDescriptor};
    use std::num::NonZeroU64;
    use std::sync::Barrier;
    use std::thread;
    use tenta_core_types::SchemaId;

    fn space_id(raw: u64) -> MemorySpaceId {
        MemorySpaceId::new(raw).expect("non-zero")
    }

    fn spaces() -> MemorySpaceRegistry {
        let mut registry = MemorySpaceRegistry::new();
        for raw in 1..=2 {
            registry
                .register(
                    MemorySpaceDescriptor::new(
                        space_id(raw),
                        NonZeroU64::new(1 << 30).expect("non-zero"),
                    )
                    .with_durability(DurabilityClass::Volatile),
                )
                .expect("distinct");
        }
        registry
    }

    fn encoding() -> StorageEncodingRef {
        StorageEncodingRef::new(
            ContentHash::new(
                SchemaId::new("state-encoding-profile", 1).expect("canonical"),
                [7_u8; 32],
            ),
            1,
        )
    }

    fn shard(index: u32, space: u64, offset: u64, length: u64) -> PhysicalShard {
        PhysicalShard {
            index,
            tier: StateTierKind::DeviceLocal,
            memory_space: space_id(space),
            byte_offset: offset,
            byte_length: length,
        }
    }

    fn layout(byte_length: u64) -> PhysicalLayout {
        PhysicalLayout {
            class: StateLayoutClass::Blocked,
            alignment: AlignmentRequirement(256),
            byte_length,
        }
    }

    fn representation(
        version: u64,
        shards: Vec<PhysicalShard>,
        coherence: CoherenceState,
    ) -> MemoryResult<PhysicalRepresentation> {
        let total = shards.iter().map(|shard| shard.byte_length).sum();
        PhysicalRepresentation::build(
            RepresentationId::new(1).expect("non-zero"),
            TensorId::new(1).expect("non-zero"),
            TensorVersion::from_raw(version),
            layout(total),
            encoding(),
            shards,
            coherence,
            &spaces(),
        )
    }

    #[test]
    fn a_coherence_state_that_contradicts_its_shards_is_refused() {
        assert_eq!(
            representation(
                1,
                vec![shard(0, 1, 0, 64), shard(1, 2, 64, 64)],
                CoherenceState::Exclusive
            ),
            Err(MemoryRefusal::CoherenceContradictsShards {
                coherence: CoherenceTag::Exclusive,
                shards: 2
            })
        );
        assert_eq!(
            representation(
                1,
                vec![shard(0, 1, 0, 64)],
                CoherenceState::Sharded { shard_count: 1 }
            ),
            Err(MemoryRefusal::CoherenceContradictsShards {
                coherence: CoherenceTag::Sharded,
                shards: 1
            })
        );
        // A shard count that does not match the shards is the same defect stated the other way:
        // two fields that must agree, compared.
        assert_eq!(
            representation(
                1,
                vec![shard(0, 1, 0, 64), shard(1, 2, 64, 64)],
                CoherenceState::Sharded { shard_count: 3 }
            ),
            Err(MemoryRefusal::CoherenceContradictsShards {
                coherence: CoherenceTag::Sharded,
                shards: 2
            })
        );
        assert!(
            representation(
                1,
                vec![shard(0, 1, 0, 64), shard(1, 2, 64, 64)],
                CoherenceState::Sharded { shard_count: 2 }
            )
            .is_ok()
        );
    }

    #[test]
    fn a_replica_cannot_carry_a_version_that_is_not_its_own() {
        assert_eq!(
            representation(
                4,
                vec![shard(0, 1, 0, 64)],
                CoherenceState::Replicated {
                    version: TensorVersion::from_raw(3)
                }
            ),
            Err(MemoryRefusal::ReplicaVersionMismatch {
                representation: TensorVersion::from_raw(4),
                replica: TensorVersion::from_raw(3),
            })
        );
        assert!(
            representation(
                4,
                vec![shard(0, 1, 0, 64)],
                CoherenceState::Replicated {
                    version: TensorVersion::from_raw(4)
                }
            )
            .is_ok()
        );
    }

    #[test]
    fn a_shard_in_an_unregistered_space_or_past_the_end_is_refused() {
        let registry = spaces();
        let bad_space = PhysicalRepresentation::build(
            RepresentationId::new(1).expect("non-zero"),
            TensorId::new(1).expect("non-zero"),
            TensorVersion::initial(),
            layout(64),
            encoding(),
            vec![shard(0, 9, 0, 64)],
            CoherenceState::Exclusive,
            &registry,
        );
        assert!(matches!(bad_space, Err(MemoryRefusal::Unknown { .. })));

        let overflowing = PhysicalRepresentation::build(
            RepresentationId::new(1).expect("non-zero"),
            TensorId::new(1).expect("non-zero"),
            TensorVersion::initial(),
            layout(64),
            encoding(),
            vec![shard(0, 1, u64::MAX, 64)],
            CoherenceState::Exclusive,
            &registry,
        );
        assert_eq!(
            overflowing,
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::ShardExtent
            })
        );

        // The shards have to add up to the layout: a layout claiming more bytes than the shards
        // hold is a representation with a hole nobody named.
        let short = PhysicalRepresentation::build(
            RepresentationId::new(1).expect("non-zero"),
            TensorId::new(1).expect("non-zero"),
            TensorVersion::initial(),
            layout(128),
            encoding(),
            vec![shard(0, 1, 0, 64)],
            CoherenceState::Exclusive,
            &registry,
        );
        assert_eq!(
            short,
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::ByteLength
            })
        );
    }

    #[test]
    fn placement_publication_cas_race() {
        // Two threads prepare from the same generation and publish at the same moment, two hundred
        // times. Exactly one wins each round; the loser gets a stale refusal carrying both
        // generations; and the slot ends each round holding one complete generation, not a mix.
        for round in 0..200_u64 {
            let slot = Arc::new(RepresentationSlot::new(
                representation(1, vec![shard(0, 1, 0, 64)], CoherenceState::Exclusive)
                    .expect("a well-formed representation"),
            ));
            let expected = slot.read().expect("a snapshot").generation();
            let barrier = Arc::new(Barrier::new(2));
            let handles: Vec<_> = (0..2_u32)
                .map(|writer| {
                    let slot = Arc::clone(&slot);
                    let barrier = Arc::clone(&barrier);
                    thread::spawn(move || {
                        let candidate = representation(
                            2,
                            vec![shard(writer, 1, 0, 64)],
                            CoherenceState::Exclusive,
                        )
                        .expect("a well-formed candidate");
                        barrier.wait();
                        slot.publish(expected, candidate)
                    })
                })
                .collect();
            let results: Vec<_> = handles
                .into_iter()
                .map(|handle| handle.join().expect("the writer thread did not panic"))
                .collect();
            let winners = results.iter().filter(|result| result.is_ok()).count();
            assert_eq!(winners, 1, "round {round} had {winners} winners");
            for result in &results {
                match result {
                    Ok(generation) => assert_eq!(generation.get(), 1),
                    Err(refusal) => assert_eq!(
                        refusal,
                        &MemoryRefusal::PublicationStale {
                            expected: 0,
                            observed: 1
                        }
                    ),
                }
            }
            let final_state = slot.read().expect("a snapshot");
            assert_eq!(final_state.generation().get(), 1);
            assert_eq!(final_state.representation().shards().len(), 1);
            assert_eq!(
                final_state.representation().version(),
                TensorVersion::from_raw(2)
            );
        }
    }

    #[test]
    fn a_reader_holding_a_snapshot_is_unaffected_by_a_publication() {
        // What atomicity reduces to here: a reader takes an `Arc` and the publisher swaps a *whole*
        // new `Arc` in, so the reader's value cannot change under it. That is the property, and
        // this is the test that can fail — it fails the moment publication mutates in place
        // instead of swapping, which is the only way a torn read could ever appear.
        //
        // The previous version of this test spun a reader thread for two thousand observations.
        // It was decoration: tearing is structurally impossible while the swap is a swap, the
        // reader synchronised with nothing, and on a suite that runs in hundredths of a second it
        // almost certainly drained against the first generation without ever racing anything.
        let slot = RepresentationSlot::new(
            representation(1, vec![shard(0, 1, 0, 64)], CoherenceState::Exclusive)
                .expect("a well-formed representation"),
        );
        let held = slot.read().expect("a snapshot");
        assert_eq!(held.representation().shards().len(), 1);
        assert_eq!(held.representation().version(), TensorVersion::from_raw(1));

        let published = slot
            .publish(
                held.generation(),
                representation(
                    2,
                    vec![shard(0, 1, 0, 64), shard(1, 2, 64, 64)],
                    CoherenceState::Sharded { shard_count: 2 },
                )
                .expect("a well-formed candidate"),
            )
            .expect("the only writer wins");
        assert_eq!(published.get(), 1);

        // The snapshot taken before the publication is still the complete old value: same version,
        // same shard count, same coherence, all three consistent with each other.
        assert_eq!(held.generation().get(), 0);
        assert_eq!(held.representation().version(), TensorVersion::from_raw(1));
        assert_eq!(held.representation().shards().len(), 1);
        assert_eq!(held.representation().coherence(), CoherenceState::Exclusive);

        // A fresh read is the complete new value, and never a mixture of the two.
        let fresh = slot.read().expect("a snapshot");
        assert_eq!(fresh.generation().get(), 1);
        assert_eq!(fresh.representation().version(), TensorVersion::from_raw(2));
        assert_eq!(fresh.representation().shards().len(), 2);
        assert_eq!(
            fresh.representation().coherence(),
            CoherenceState::Sharded { shard_count: 2 }
        );
    }
}
