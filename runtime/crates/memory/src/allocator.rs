// =============================================================================
// File: allocator.rs
// Description: Three allocators kept apart on purpose — fixed-size blocks for long-lived variable
//              length state, an arena bounded to an execution region, and weight segments.
// Example: pools.blocks(ResourceClass::State)?.allocate(sequence, 9_000)?
// =============================================================================

use crate::admission::AdmissionControl;
use crate::error::{ArithmeticSite, MemoryRefusal, MemoryResult, PoolKind, SizeSubject, Subject};
use crate::identity::{ExecutionRegionId, LogicalSequenceId, RegionGeneration};
use crate::paging::ResourceClass;
use crate::space::MemorySpaceDescriptor;
use std::collections::BTreeMap;
use std::fmt;
use std::num::NonZeroU64;
use tenta_core_types::MemorySpaceId;

/// One block of a fixed-size pool, by position. Not an address: the pool decides what a block
/// index means, and nothing outside can turn one into a pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockIndex(u32);

impl BlockIndex {
    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

/// How much of a pool is wasted, measured.
///
/// There is exactly one waste this pool can have and it is internal: the padding inside the last
/// block of each sequence. **There is no external-fragmentation field**, and its absence is the
/// honest form of the claim. An earlier version carried one and set it to the literal `0`; a test
/// then asserted that literal against itself, and the trace printed the word "measured" over a
/// constant. The property external fragmentation would have described — that a free block
/// satisfies any block request, so no free byte is unusable — is structural, and what witnesses it
/// is the probe in `block_allocator_fixed_size_no_fragmentation`, which allocates exactly the
/// remaining free capacity and can fail.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FragmentationReport {
    pub class: ResourceClass,
    pub total_blocks: u32,
    pub used_blocks: u32,
    pub live_sequences: u32,
    /// Padding inside allocated blocks, in parts per thousand of the allocated bytes.
    pub internal_per_mille: u32,
    /// The ceiling this pool was declared with, carried so a reader of the report does not have to
    /// go and find it.
    pub declared_ceiling_per_mille: u32,
}

impl FragmentationReport {
    /// Whether the pool is inside the ceiling its class declared.
    #[must_use]
    pub const fn within_declared_ceiling(&self) -> bool {
        self.internal_per_mille <= self.declared_ceiling_per_mille
    }
}

/// Fixed-size blocks for long-lived resources of variable length.
///
/// One block size per resource class, a list of blocks per logical sequence. This is the
/// anti-fragmentation invariant of chapter 16 rather than an optimization: since every block is
/// the same size, a free block satisfies any request, so a pool that has *n* free blocks can serve
/// any allocation of *n* blocks regardless of the order in which its history happened.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BlockAllocator {
    class: ResourceClass,
    space: MemorySpaceId,
    block_bytes: NonZeroU64,
    total_blocks: u32,
    /// The internal-padding ceiling declared for this resource class, in parts per thousand.
    ceiling_per_mille: u32,
    free: Vec<BlockIndex>,
    sequences: BTreeMap<LogicalSequenceId, SequenceBlocks>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct SequenceBlocks {
    blocks: Vec<BlockIndex>,
    logical_bytes: u64,
}

impl BlockAllocator {
    /// Opens a pool of `total_blocks` blocks of `block_bytes` each, under a declared ceiling.
    ///
    /// The ceiling is per resource class because the pool is per resource class, and it lives in
    /// the API rather than in a test assertion: the card requires the threshold to be *declared*,
    /// and a number that appears only inside one `assert!` is not a declaration anybody can read.
    /// It is a property of the block size and of the length distribution the class actually sees,
    /// so it is an argument rather than a constant.
    pub fn new(
        class: ResourceClass,
        space: MemorySpaceId,
        block_bytes: NonZeroU64,
        total_blocks: u32,
        ceiling_per_mille: u32,
    ) -> MemoryResult<Self> {
        if total_blocks == 0 {
            return Err(MemoryRefusal::ZeroSize {
                subject: SizeSubject::Capacity,
            });
        }
        // The pool's whole capacity has to be a number, not a wrap-around.
        u64::from(total_blocks)
            .checked_mul(block_bytes.get())
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCapacity,
            })?;
        if ceiling_per_mille > 1000 {
            return Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCapacity,
            });
        }
        Ok(Self {
            class,
            space,
            block_bytes,
            total_blocks,
            ceiling_per_mille,
            free: (0..total_blocks).map(BlockIndex).collect(),
            sequences: BTreeMap::new(),
        })
    }

    #[must_use]
    pub const fn class(&self) -> ResourceClass {
        self.class
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    #[must_use]
    pub const fn block_bytes(&self) -> u64 {
        self.block_bytes.get()
    }

    /// The internal-padding ceiling this class was declared with.
    #[must_use]
    pub const fn ceiling_per_mille(&self) -> u32 {
        self.ceiling_per_mille
    }

    #[must_use]
    pub fn free_blocks(&self) -> u32 {
        u32::try_from(self.free.len()).unwrap_or(u32::MAX)
    }

    #[must_use]
    pub const fn total_blocks(&self) -> u32 {
        self.total_blocks
    }

    /// How many blocks a logical length needs, with the rounding checked.
    ///
    /// This is the arithmetic that meets numbers from outside the process, so it is written once
    /// and checked: a length near `u64::MAX` produces a refusal, never a small block count from a
    /// wrapped addition.
    pub fn blocks_for(&self, logical_bytes: u64) -> MemoryResult<u32> {
        if logical_bytes == 0 {
            return Err(MemoryRefusal::ZeroSize {
                subject: SizeSubject::Allocation,
            });
        }
        let block = self.block_bytes.get();
        let rounded = logical_bytes
            .checked_add(block - 1)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCount,
            })?;
        u32::try_from(rounded / block).map_err(|_| MemoryRefusal::Overflow {
            site: ArithmeticSite::BlockCount,
        })
    }

    /// Allocates the blocks one logical sequence needs.
    pub fn allocate(
        &mut self,
        sequence: LogicalSequenceId,
        logical_bytes: u64,
    ) -> MemoryResult<&[BlockIndex]> {
        if self.sequences.contains_key(&sequence) {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Sequence(sequence),
            });
        }
        let needed = self.blocks_for(logical_bytes)?;
        if needed > self.free_blocks() {
            return Err(MemoryRefusal::Exhausted {
                pool: PoolKind::BlockPool(self.class),
                requested: u64::from(needed),
                available: u64::from(self.free_blocks()),
            });
        }
        let mut blocks = Vec::with_capacity(needed as usize);
        for _ in 0..needed {
            let block = self.free.pop().ok_or(MemoryRefusal::Exhausted {
                pool: PoolKind::BlockPool(self.class),
                requested: u64::from(needed),
                available: 0,
            })?;
            blocks.push(block);
        }
        self.sequences.insert(
            sequence,
            SequenceBlocks {
                blocks,
                logical_bytes,
            },
        );
        self.blocks_of(sequence)
    }

    /// The blocks of a sequence, in order.
    pub fn blocks_of(&self, sequence: LogicalSequenceId) -> MemoryResult<&[BlockIndex]> {
        self.sequences
            .get(&sequence)
            .map(|entry| entry.blocks.as_slice())
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Sequence(sequence),
            })
    }

    /// Gives a sequence's blocks back.
    pub fn release(&mut self, sequence: LogicalSequenceId) -> MemoryResult<u32> {
        let entry = self
            .sequences
            .remove(&sequence)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::Sequence(sequence),
            })?;
        let returned = u32::try_from(entry.blocks.len()).unwrap_or(u32::MAX);
        self.free.extend(entry.blocks);
        Ok(returned)
    }

    /// What this pool is wasting right now.
    pub fn fragmentation(&self) -> MemoryResult<FragmentationReport> {
        let block = self.block_bytes.get();
        let mut allocated_bytes = 0_u64;
        let mut logical_bytes = 0_u64;
        for entry in self.sequences.values() {
            let held = u64::try_from(entry.blocks.len())
                .ok()
                .and_then(|blocks| blocks.checked_mul(block))
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::BlockCapacity,
                })?;
            allocated_bytes = allocated_bytes
                .checked_add(held)
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::BlockCapacity,
                })?;
            logical_bytes =
                logical_bytes
                    .checked_add(entry.logical_bytes)
                    .ok_or(MemoryRefusal::Overflow {
                        site: ArithmeticSite::ByteLength,
                    })?;
        }
        let padding = allocated_bytes.saturating_sub(logical_bytes);
        let internal_per_mille = padding
            .saturating_mul(1000)
            .checked_div(allocated_bytes)
            .and_then(|value| u32::try_from(value).ok())
            .unwrap_or(0);
        let used_blocks = self.total_blocks.saturating_sub(self.free_blocks());
        Ok(FragmentationReport {
            class: self.class,
            total_blocks: self.total_blocks,
            used_blocks,
            live_sequences: u32::try_from(self.sequences.len()).unwrap_or(u32::MAX),
            internal_per_mille,
            declared_ceiling_per_mille: self.ceiling_per_mille,
        })
    }
}

/// A bump arena whose allocations do not outlive one execution region.
///
/// Closing the region advances its generation, so a handle from a closed region is not merely
/// stale — it names an incarnation that no longer exists, and reopening cannot make it valid again.
/// That is the difference between a use-after-free that is caught and one that reads somebody
/// else's activations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActivationArena {
    space: MemorySpaceId,
    capacity_bytes: u64,
    region: ExecutionRegionId,
    generation: RegionGeneration,
    open: bool,
    cursor: u64,
}

/// A claim on arena bytes, valid only inside the region and generation it came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivationHandle {
    region: ExecutionRegionId,
    generation: RegionGeneration,
    offset: u64,
    bytes: u64,
}

impl ActivationHandle {
    #[must_use]
    pub const fn region(&self) -> ExecutionRegionId {
        self.region
    }

    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn offset(&self) -> u64 {
        self.offset
    }
}

impl ActivationArena {
    /// Opens an arena for one region, closed until somebody opens the region.
    #[must_use]
    pub fn new(space: MemorySpaceId, capacity_bytes: u64, region: ExecutionRegionId) -> Self {
        Self {
            space,
            capacity_bytes,
            region,
            generation: RegionGeneration::initial(),
            open: false,
            cursor: 0,
        }
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[must_use]
    pub const fn generation(&self) -> RegionGeneration {
        self.generation
    }

    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.open
    }

    /// Opens the region. The cursor goes back to the beginning: the ring is reused, which is the
    /// point of an arena, and the generation is what keeps the reuse from being confusable with
    /// the previous occupancy.
    pub fn open_region(&mut self) -> MemoryResult<RegionGeneration> {
        if self.open {
            return Err(MemoryRefusal::Duplicate {
                subject: Subject::Region(self.region),
            });
        }
        self.open = true;
        self.cursor = 0;
        Ok(self.generation)
    }

    /// Closes the region and advances the generation, invalidating every handle it issued.
    pub fn close_region(&mut self) -> MemoryResult<()> {
        if !self.open {
            return Err(MemoryRefusal::RegionClosed {
                region: self.region,
            });
        }
        self.generation = self.generation.successor()?;
        self.open = false;
        self.cursor = 0;
        Ok(())
    }

    /// Takes bytes from the arena.
    pub fn allocate(&mut self, bytes: NonZeroU64) -> MemoryResult<ActivationHandle> {
        if !self.open {
            return Err(MemoryRefusal::RegionClosed {
                region: self.region,
            });
        }
        let end = self
            .cursor
            .checked_add(bytes.get())
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::ArenaCursor,
            })?;
        if end > self.capacity_bytes {
            return Err(MemoryRefusal::Exhausted {
                pool: PoolKind::ActivationArena(self.region),
                requested: bytes.get(),
                available: self.capacity_bytes.saturating_sub(self.cursor),
            });
        }
        let handle = ActivationHandle {
            region: self.region,
            generation: self.generation,
            offset: self.cursor,
            bytes: bytes.get(),
        };
        self.cursor = end;
        Ok(handle)
    }

    /// Turns a handle back into a byte range, or refuses.
    ///
    /// Two refusals, and they are different: the region is closed, or the handle belongs to an
    /// earlier incarnation of it. The second is the one an arena without generations would answer
    /// "fine" to.
    pub fn resolve(&self, handle: ActivationHandle) -> MemoryResult<(u64, u64)> {
        if handle.region != self.region {
            return Err(MemoryRefusal::Unknown {
                subject: Subject::Region(handle.region),
            });
        }
        if handle.generation != self.generation {
            return Err(MemoryRefusal::RegionGenerationMismatch {
                region: self.region,
                expected: self.generation.get(),
                found: handle.generation.get(),
            });
        }
        if !self.open {
            return Err(MemoryRefusal::RegionClosed {
                region: self.region,
            });
        }
        Ok((handle.offset, handle.bytes))
    }

    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.cursor
    }
}

/// One long-lived weight segment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct WeightSegmentId(u32);

impl fmt::Display for WeightSegmentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "weight-segment:{}", self.0)
    }
}

/// Large, long-lived segments, kept out of the dynamic pool.
///
/// Separate because weights are allocated once and live for the process, while state and
/// activations churn. Mixing them is how a pool that is nominally large enough stops being able to
/// serve a decode step: the churn leaves the free bytes in the wrong shape.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightSegmentAllocator {
    space: MemorySpaceId,
    capacity_bytes: u64,
    used_bytes: u64,
    segments: BTreeMap<WeightSegmentId, u64>,
    next_segment: u32,
}

impl WeightSegmentAllocator {
    #[must_use]
    pub const fn new(space: MemorySpaceId, capacity_bytes: u64) -> Self {
        Self {
            space,
            capacity_bytes,
            used_bytes: 0,
            segments: BTreeMap::new(),
            next_segment: 0,
        }
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    #[must_use]
    pub const fn capacity_bytes(&self) -> u64 {
        self.capacity_bytes
    }

    #[must_use]
    pub const fn used_bytes(&self) -> u64 {
        self.used_bytes
    }

    #[must_use]
    pub const fn available_bytes(&self) -> u64 {
        self.capacity_bytes.saturating_sub(self.used_bytes)
    }

    pub fn allocate(&mut self, bytes: NonZeroU64) -> MemoryResult<WeightSegmentId> {
        let used = self
            .used_bytes
            .checked_add(bytes.get())
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::ByteLength,
            })?;
        if used > self.capacity_bytes {
            return Err(MemoryRefusal::Exhausted {
                pool: PoolKind::WeightSegments(self.space),
                requested: bytes.get(),
                available: self.available_bytes(),
            });
        }
        let next = self
            .next_segment
            .checked_add(1)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::IdentityCounter,
            })?;
        let id = WeightSegmentId(next);
        self.segments.insert(id, bytes.get());
        self.used_bytes = used;
        self.next_segment = next;
        Ok(id)
    }

    pub fn release(&mut self, segment: WeightSegmentId) -> MemoryResult<u64> {
        let bytes = self
            .segments
            .remove(&segment)
            .ok_or(MemoryRefusal::Unknown {
                subject: Subject::WeightSegment(segment),
            })?;
        self.used_bytes = self.used_bytes.saturating_sub(bytes);
        Ok(bytes)
    }
}

/// The three pools of one memory space, with their budgets carved out of its capacity.
///
/// Carving them at construction is what makes "weights do not fragment the dynamic pool" a fact
/// rather than a hope: the weight allocator cannot reach the block pool's bytes because it was
/// never given them. The sum is compared to the space's capacity, which is the one place these
/// three numbers and the space could otherwise disagree.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpacePools {
    space: MemorySpaceId,
    blocks: BTreeMap<ResourceClass, BlockAllocator>,
    arena: ActivationArena,
    weights: WeightSegmentAllocator,
}

impl SpacePools {
    /// Carves a space into block pools, an arena and a weight pool, charging the whole carving
    /// against the space's admission control.
    ///
    /// Two things are deliberate here, and both were defects before:
    ///
    /// - the capacity is **read** off the descriptor rather than passed in. A caller-supplied
    ///   capacity is a second copy of a number the registry already holds, and the two could
    ///   disagree with nothing to notice;
    /// - the carved total is charged as an unreserved allocation against the same
    ///   [`AdmissionControl`] that [`crate::manager::MemoryManager::allocate`] goes through. The
    ///   pools used to spend the space's capacity a second time: admission believed the bytes were
    ///   free while the pools were already handing them out, which is exactly the mid-step
    ///   out-of-memory admission exists to prevent. A carving the admission control cannot honour
    ///   is refused, and nothing is carved.
    pub fn carve(
        space: &MemorySpaceDescriptor,
        admission: &mut AdmissionControl,
        blocks: Vec<BlockAllocator>,
        arena_bytes: u64,
        weight_bytes: u64,
        region: ExecutionRegionId,
    ) -> MemoryResult<Self> {
        let capacity_bytes = space.capacity_bytes();
        let space = space.id();
        let mut total = arena_bytes
            .checked_add(weight_bytes)
            .ok_or(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCapacity,
            })?;
        let mut pools = BTreeMap::new();
        for allocator in blocks {
            if allocator.space() != space {
                return Err(MemoryRefusal::SpaceMismatch {
                    expected: space,
                    found: allocator.space(),
                });
            }
            let pool_bytes = u64::from(allocator.total_blocks())
                .checked_mul(allocator.block_bytes())
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::BlockCapacity,
                })?;
            total = total
                .checked_add(pool_bytes)
                .ok_or(MemoryRefusal::Overflow {
                    site: ArithmeticSite::BlockCapacity,
                })?;
            let class = allocator.class();
            if pools.insert(class, allocator).is_some() {
                return Err(MemoryRefusal::Duplicate {
                    subject: Subject::BlockPool(class),
                });
            }
        }
        if total > capacity_bytes {
            return Err(MemoryRefusal::PoolBudgetsExceedCapacity {
                space,
                pools: total,
                capacity: capacity_bytes,
            });
        }
        // Charged before anything is built: a carving that would eat an admitted reservation is
        // refused with the numbers, and the pools do not come into existence at all.
        if let Some(charged) = NonZeroU64::new(total) {
            admission.charge(space, charged, None)?;
        }
        Ok(Self {
            space,
            blocks: pools,
            arena: ActivationArena::new(space, arena_bytes, region),
            weights: WeightSegmentAllocator::new(space, weight_bytes),
        })
    }

    #[must_use]
    pub const fn space(&self) -> MemorySpaceId {
        self.space
    }

    pub fn blocks(&mut self, class: ResourceClass) -> MemoryResult<&mut BlockAllocator> {
        self.blocks.get_mut(&class).ok_or(MemoryRefusal::Unknown {
            subject: Subject::BlockPool(class),
        })
    }

    pub fn block_pool(&self, class: ResourceClass) -> MemoryResult<&BlockAllocator> {
        self.blocks.get(&class).ok_or(MemoryRefusal::Unknown {
            subject: Subject::BlockPool(class),
        })
    }

    pub const fn arena(&mut self) -> &mut ActivationArena {
        &mut self.arena
    }

    #[must_use]
    pub const fn arena_ref(&self) -> &ActivationArena {
        &self.arena
    }

    pub const fn weights(&mut self) -> &mut WeightSegmentAllocator {
        &mut self.weights
    }

    #[must_use]
    pub const fn weights_ref(&self) -> &WeightSegmentAllocator {
        &self.weights
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn space() -> MemorySpaceId {
        MemorySpaceId::new(1).expect("non-zero")
    }

    /// A registry holding one space of the given capacity, and the admission control over it.
    ///
    /// Carving now goes through admission, so a test that carves has to say how big the space is
    /// once — in the descriptor — rather than hand `carve` a number of its own.
    fn admitted_space(capacity: u64) -> (MemorySpaceDescriptor, AdmissionControl) {
        let descriptor = MemorySpaceDescriptor::new(space(), bytes(capacity));
        let mut registry = crate::space::MemorySpaceRegistry::new();
        registry
            .register(descriptor.clone())
            .expect("a fresh registry");
        let admission = AdmissionControl::over(&registry).expect("one space");
        (descriptor, admission)
    }

    fn region() -> ExecutionRegionId {
        ExecutionRegionId::new(1).expect("non-zero")
    }

    fn bytes(raw: u64) -> NonZeroU64 {
        NonZeroU64::new(raw).expect("non-zero")
    }

    fn sequence(raw: u64) -> LogicalSequenceId {
        LogicalSequenceId::new(raw).expect("non-zero")
    }

    // The seed, the block geometry, the cycle count, the declared ceiling and the generator all
    // come from `crate::workload`, which is the same module `examples/allocation-trace.rs` reads.
    // They were two independently edited copies; a change to either one silently stopped the
    // evidence from describing the run this test asserts.
    use crate::workload::{
        STATE_CEILING_PER_MILLE, TRACE_BLOCK_BYTES as BLOCK_BYTES, TRACE_CYCLES,
        TRACE_TOTAL_BLOCKS as TOTAL_BLOCKS, TRACE_WORST_INTERNAL_PER_MILLE, TraceGenerator,
    };

    #[test]
    fn block_allocator_fixed_size_no_fragmentation() {
        // One thousand allocate/release cycles at random logical lengths. Two claims are checked,
        // and both can fail: the internal padding stays inside the ceiling the *class declared*,
        // and after every cycle the pool can still serve an allocation of exactly its remaining
        // free blocks — whatever order its history happened in. The second is the whole
        // anti-fragmentation statement, and it is a behaviour rather than a printed constant.
        let mut pool = BlockAllocator::new(
            ResourceClass::State,
            space(),
            bytes(BLOCK_BYTES),
            TOTAL_BLOCKS,
            STATE_CEILING_PER_MILLE,
        )
        .expect("a pool");
        let mut random = TraceGenerator::seeded();
        let mut live: Vec<LogicalSequenceId> = Vec::new();
        let mut worst_internal = 0_u32;
        let mut probes_attempted = 0_u32;
        let mut probes_served = 0_u32;

        for cycle in 0..TRACE_CYCLES {
            let length = 1 + (random.next_u64() % (BLOCK_BYTES * 8));
            let id = sequence(u64::from(cycle) + 1);
            match pool.allocate(id, length) {
                Ok(_) => live.push(id),
                Err(MemoryRefusal::Exhausted { .. }) => {
                    if !live.is_empty() {
                        let victim = live.remove(0);
                        pool.release(victim).expect("a live sequence");
                    }
                }
                Err(other) => panic!("cycle {cycle} refused unexpectedly: {other}"),
            }
            if random.next_u64().is_multiple_of(3) && !live.is_empty() {
                let victim_index = (random.next_u64() as usize) % live.len();
                let victim = live.remove(victim_index);
                pool.release(victim).expect("a live sequence");
            }
            let report = pool.fragmentation().expect("a report");
            worst_internal = worst_internal.max(report.internal_per_mille);
            assert!(
                report.within_declared_ceiling(),
                "cycle {cycle} reached {} per mille against a declared ceiling of {}",
                report.internal_per_mille,
                report.declared_ceiling_per_mille
            );

            let free = pool.free_blocks();
            if free > 0 {
                probes_attempted += 1;
                let probe = sequence(u64::MAX - u64::from(cycle));
                if pool.allocate(probe, u64::from(free) * BLOCK_BYTES).is_ok() {
                    probes_served += 1;
                    pool.release(probe).expect("the probe");
                }
            }
        }

        // Counted separately, so the ratio can express a failure.
        assert_eq!(
            probes_served, probes_attempted,
            "a free block did not satisfy a block request"
        );
        assert!(probes_attempted > 900, "the probe barely ran");
        assert_eq!(
            worst_internal, TRACE_WORST_INTERNAL_PER_MILLE,
            "the measured figure the ceiling is set from"
        );
    }

    #[test]
    fn internal_padding_is_a_property_of_the_workload() {
        // The same pool, the same ceiling, a different length distribution: lengths uniform over
        // one byte to one block instead of one to eight. The padding roughly doubles and the
        // declared ceiling is breached — which is the point. 250 per mille describes the workload
        // the trace ran, not the allocator, and this test is what stops the number being quoted as
        // if it were a property of the code.
        let mut pool = BlockAllocator::new(
            ResourceClass::State,
            space(),
            bytes(BLOCK_BYTES),
            TOTAL_BLOCKS,
            STATE_CEILING_PER_MILLE,
        )
        .expect("a pool");
        let mut random = TraceGenerator::seeded();
        let mut worst = 0_u32;
        for cycle in 0..200_u64 {
            let length = 1 + (random.next_u64() % BLOCK_BYTES);
            if pool.allocate(sequence(cycle + 1), length).is_err() {
                break;
            }
            worst = worst.max(pool.fragmentation().expect("a report").internal_per_mille);
        }
        assert!(
            worst > STATE_CEILING_PER_MILLE,
            "the short-length workload reached only {worst} per mille, so the ceiling says nothing"
        );
    }

    #[test]
    fn overflow_inputs_fail_closed() {
        let mut pool = BlockAllocator::new(ResourceClass::State, space(), bytes(4096), 8, 500)
            .expect("a pool");
        assert_eq!(
            pool.blocks_for(u64::MAX),
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCount
            })
        );
        assert_eq!(
            pool.blocks_for(0),
            Err(MemoryRefusal::ZeroSize {
                subject: SizeSubject::Allocation
            })
        );
        assert_eq!(
            pool.allocate(sequence(1), u64::MAX),
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCount
            })
        );
        // A length that does not overflow the rounding but overflows the pool is a different
        // refusal, and it carries the numbers.
        assert_eq!(
            pool.allocate(sequence(1), 4096 * 9),
            Err(MemoryRefusal::Exhausted {
                pool: PoolKind::BlockPool(ResourceClass::State),
                requested: 9,
                available: 8,
            })
        );
        // A pool whose capacity would not fit in a u64 is refused at construction.
        assert_eq!(
            BlockAllocator::new(ResourceClass::State, space(), bytes(u64::MAX), 2, 500),
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::BlockCapacity
            })
        );
        // And the arena's cursor arithmetic is checked the same way.
        let mut arena = ActivationArena::new(space(), u64::MAX, region());
        arena.open_region().expect("open");
        arena.allocate(bytes(u64::MAX)).expect("the whole arena");
        assert_eq!(
            arena.allocate(bytes(1)),
            Err(MemoryRefusal::Overflow {
                site: ArithmeticSite::ArenaCursor
            })
        );
    }

    #[test]
    fn activation_arena_bounded_to_region() {
        let mut arena = ActivationArena::new(space(), 8192, region());
        assert_eq!(
            arena.allocate(bytes(64)),
            Err(MemoryRefusal::RegionClosed { region: region() }),
            "an arena with no open region allocates nothing"
        );
        arena.open_region().expect("open");
        let handle = arena.allocate(bytes(64)).expect("room");
        assert_eq!(arena.resolve(handle), Ok((0, 64)));

        arena.close_region().expect("open");
        assert_eq!(
            arena.resolve(handle),
            Err(MemoryRefusal::RegionGenerationMismatch {
                region: region(),
                expected: 1,
                found: 0
            }),
            "an activation buffer does not outlive its region"
        );

        // And reopening does not resurrect it: the generation is what stops a handle from the
        // previous region reading the next region's activations.
        arena.open_region().expect("open again");
        assert_eq!(
            arena.resolve(handle),
            Err(MemoryRefusal::RegionGenerationMismatch {
                region: region(),
                expected: 1,
                found: 0
            })
        );
        let fresh = arena.allocate(bytes(64)).expect("room");
        assert_eq!(arena.resolve(fresh), Ok((0, 64)));
        assert!(matches!(
            arena.allocate(bytes(1 << 20)),
            Err(MemoryRefusal::Exhausted { .. })
        ));
    }

    #[test]
    fn weight_segments_isolated_from_dynamic_pool() {
        let block_pool = BlockAllocator::new(ResourceClass::State, space(), bytes(4096), 16, 500)
            .expect("a pool");
        let (descriptor, mut admission) = admitted_space(4096 * 16 + 8192 + 65_536);
        let mut pools = SpacePools::carve(
            &descriptor,
            &mut admission,
            vec![block_pool],
            8192,
            65_536,
            region(),
        )
        .expect("the pools fit the space");

        let free_before = pools
            .block_pool(ResourceClass::State)
            .expect("a pool")
            .free_blocks();
        let arena_before = pools.arena_ref().used_bytes();

        // Fill the weight pool completely.
        let segment = pools
            .weights()
            .allocate(bytes(65_536))
            .expect("the whole weight budget");
        assert_eq!(pools.weights_ref().available_bytes(), 0);

        // The dynamic pool and the arena are untouched, and both still serve their whole budget.
        assert_eq!(
            pools
                .block_pool(ResourceClass::State)
                .expect("a pool")
                .free_blocks(),
            free_before
        );
        assert_eq!(pools.arena_ref().used_bytes(), arena_before);
        pools
            .blocks(ResourceClass::State)
            .expect("a pool")
            .allocate(sequence(1), 4096 * 16)
            .expect("every block of the dynamic pool is still there");

        // And the weight pool cannot borrow from them when it runs out.
        assert!(matches!(
            pools.weights().allocate(bytes(1)),
            Err(MemoryRefusal::Exhausted {
                pool: PoolKind::WeightSegments(_),
                ..
            })
        ));
        pools.weights().release(segment).expect("held");
        assert_eq!(pools.weights_ref().available_bytes(), 65_536);
    }

    #[test]
    fn pools_carved_larger_than_the_space_are_refused() {
        let block_pool = BlockAllocator::new(ResourceClass::State, space(), bytes(4096), 16, 500)
            .expect("a pool");
        let (small, mut admission) = admitted_space(1024);
        assert_eq!(
            SpacePools::carve(
                &small,
                &mut admission,
                vec![block_pool],
                8192,
                65_536,
                region()
            ),
            Err(MemoryRefusal::PoolBudgetsExceedCapacity {
                space: space(),
                pools: 4096 * 16 + 8192 + 65_536,
                capacity: 1024,
            })
        );
        assert_eq!(
            admission.unreserved_available(space()).expect("registered"),
            1024,
            "a refused carving charged nothing"
        );
        // A block pool belonging to another space cannot be carved into this one.
        let other = MemorySpaceId::new(2).expect("non-zero");
        let foreign =
            BlockAllocator::new(ResourceClass::State, other, bytes(4096), 1, 500).expect("a pool");
        let (large, mut admission) = admitted_space(1 << 30);
        assert_eq!(
            SpacePools::carve(&large, &mut admission, vec![foreign], 0, 0, region()),
            Err(MemoryRefusal::SpaceMismatch {
                expected: space(),
                found: other
            })
        );
    }

    #[test]
    fn a_sequence_maps_to_a_list_of_blocks_and_is_allocated_once() {
        let mut pool = BlockAllocator::new(ResourceClass::State, space(), bytes(4096), 8, 500)
            .expect("a pool");
        let blocks = pool
            .allocate(sequence(1), 4096 * 2 + 1)
            .expect("three blocks")
            .to_vec();
        assert_eq!(blocks.len(), 3, "a partial block is still a whole block");
        assert_eq!(
            pool.blocks_of(sequence(1)).expect("live"),
            blocks.as_slice()
        );
        assert_eq!(
            pool.allocate(sequence(1), 4096),
            Err(MemoryRefusal::Duplicate {
                subject: Subject::Sequence(sequence(1))
            })
        );
        assert_eq!(pool.release(sequence(1)), Ok(3));
        assert_eq!(
            pool.release(sequence(1)),
            Err(MemoryRefusal::Unknown {
                subject: Subject::Sequence(sequence(1))
            })
        );
        assert_eq!(pool.free_blocks(), 8);
    }
}
