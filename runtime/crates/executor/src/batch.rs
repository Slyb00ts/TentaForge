// =============================================================================
// File: batch.rs
// Description: The batch index: the one source of the active mask and the permutation.
// Example: let binding = BatchIndexBinding::build(entries, &registry)?;
// =============================================================================

//! Chapter 22 gives the batch index one job and says it is the *only* thing with that job: the
//! active mask and the permutation come from here and from nowhere else. A second source — a
//! length vector beside the index, a count the kernel was told separately — is how a batch ends up
//! executing a slot that was vacated, with every individual piece of data looking correct.
//!
//! So [`BatchIndexBinding::active_mask`] and [`BatchIndexBinding::permutation`] are computed from
//! the entries, and there is no constructor that takes either of them.
//!
//! ## What a vacant entry is
//!
//! [`VacantBatchIndexEntry`] carries a slot, a generation and a zeroization proof. It does not
//! carry a lease identifier, a request, a tenant, a security context, ragged metadata or a block
//! table — and not as a matter of discipline: the struct has no such field, so there is nothing to
//! read. `vacant_entry_carries_no_request_data` is a test over the type rather than over a value.
//!
//! ## The three bijections
//!
//! - `logical_index` covers `0..cardinality` exactly once. It is the position in the batch.
//! - `physical_index` covers the backend's whole slot range exactly once. A gap would be a slot the
//!   backend has and nothing addresses.
//! - `request_slot_index` covers `0..occupied` exactly once. It is the position in the request-slot
//!   vector, so an occupied entry names exactly one slot binding.

use crate::canonical::{CanonicalWriter, schema};
use crate::error::{ExecutorRefusal, ExecutorResult};
use crate::identity::RequestSlotLeaseId;
use crate::slot::{
    RequestSlotId, RequestSlotLease, SlotGeneration, SlotLeaseState, SlotRegistry, ZeroizationProof,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use tenta_core_types::{ContentHash, RequestId, SecurityContextId, TenantId};

/// A position, either in the batch or in the backend's slot range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BatchIndex(u32);

impl BatchIndex {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for BatchIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "index {}", self.0)
    }
}

/// Where in the request-slot vector an occupied entry's binding is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RequestSlotIndex(u32);

impl RequestSlotIndex {
    #[must_use]
    pub const fn new(index: u32) -> Self {
        Self(index)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for RequestSlotIndex {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "request slot {}", self.0)
    }
}

/// Where one request's ragged sequence sits inside the packed batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RaggedSlotBinding {
    first_token: u32,
    token_count: u32,
}

impl RaggedSlotBinding {
    #[must_use]
    pub const fn new(first_token: u32, token_count: u32) -> Self {
        Self {
            first_token,
            token_count,
        }
    }

    #[must_use]
    pub const fn first_token(self) -> u32 {
        self.first_token
    }

    #[must_use]
    pub const fn token_count(self) -> u32 {
        self.token_count
    }
}

/// Which blocks of a paged cache one request's state occupies.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BlockTableSlotBinding {
    blocks: Vec<u32>,
}

impl BlockTableSlotBinding {
    #[must_use]
    pub const fn new(blocks: Vec<u32>) -> Self {
        Self { blocks }
    }

    #[must_use]
    pub fn blocks(&self) -> &[u32] {
        &self.blocks
    }
}

/// A batch position holding a request.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OccupiedBatchIndexEntry {
    logical_index: BatchIndex,
    physical_index: BatchIndex,
    request_slot_index: RequestSlotIndex,
    lease_id: RequestSlotLeaseId,
    slot: RequestSlotId,
    generation: SlotGeneration,
    request: RequestId,
    tenant: TenantId,
    context: SecurityContextId,
    ragged_metadata: Option<RaggedSlotBinding>,
    block_table: Option<BlockTableSlotBinding>,
}

impl OccupiedBatchIndexEntry {
    /// Builds an occupied entry from the lease that owns the slot.
    ///
    /// The claims are taken from the lease rather than accepted beside it, which is what makes
    /// `occupied_entry_claims_must_equal_lease` a property of construction: an entry whose request
    /// differs from its lease's cannot be built here, and one built elsewhere does not exist.
    #[must_use]
    pub const fn of(
        logical_index: BatchIndex,
        physical_index: BatchIndex,
        request_slot_index: RequestSlotIndex,
        lease: &RequestSlotLease,
    ) -> Self {
        Self {
            logical_index,
            physical_index,
            request_slot_index,
            lease_id: lease.id(),
            slot: lease.slot(),
            generation: lease.generation(),
            request: lease.request(),
            tenant: lease.tenant(),
            context: lease.context(),
            ragged_metadata: None,
            block_table: None,
        }
    }

    /// Attaches the ragged metadata. Resolved after the claims, never before.
    #[must_use]
    pub fn with_ragged(mut self, ragged: RaggedSlotBinding) -> Self {
        self.ragged_metadata = Some(ragged);
        self
    }

    /// Attaches the block table.
    #[must_use]
    pub fn with_block_table(mut self, blocks: BlockTableSlotBinding) -> Self {
        self.block_table = Some(blocks);
        self
    }

    #[must_use]
    pub const fn logical_index(&self) -> BatchIndex {
        self.logical_index
    }

    #[must_use]
    pub const fn physical_index(&self) -> BatchIndex {
        self.physical_index
    }

    #[must_use]
    pub const fn request_slot_index(&self) -> RequestSlotIndex {
        self.request_slot_index
    }

    #[must_use]
    pub const fn lease_id(&self) -> RequestSlotLeaseId {
        self.lease_id
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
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
    pub const fn context(&self) -> SecurityContextId {
        self.context
    }

    #[must_use]
    pub const fn ragged_metadata(&self) -> Option<&RaggedSlotBinding> {
        self.ragged_metadata.as_ref()
    }

    #[must_use]
    pub const fn block_table(&self) -> Option<&BlockTableSlotBinding> {
        self.block_table.as_ref()
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x30);
        writer.u32(self.logical_index.get());
        writer.u32(self.physical_index.get());
        writer.u32(self.request_slot_index.get());
        writer.u64(self.lease_id.get());
        writer.u32(self.slot.get());
        writer.u64(self.generation.get());
        writer.u64(self.request.get());
        writer.u64(self.tenant.get());
        writer.u64(self.context.get());
        match &self.ragged_metadata {
            Some(ragged) => {
                writer.tag(1);
                writer.u32(ragged.first_token());
                writer.u32(ragged.token_count());
            }
            None => {
                writer.tag(0);
            }
        }
        match &self.block_table {
            Some(table) => {
                writer.tag(1);
                writer.count(table.blocks().len());
                for block in table.blocks() {
                    writer.u32(*block);
                }
            }
            None => {
                writer.tag(0);
            }
        }
    }
}

/// What a vacant position binds to: nothing that belongs to anybody.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZeroedSlotBinding {
    slot: RequestSlotId,
    generation: SlotGeneration,
    zeroization_proof: ZeroizationProof,
}

impl ZeroedSlotBinding {
    #[must_use]
    pub const fn new(
        slot: RequestSlotId,
        generation: SlotGeneration,
        zeroization_proof: ZeroizationProof,
    ) -> Self {
        Self {
            slot,
            generation,
            zeroization_proof,
        }
    }

    #[must_use]
    pub const fn slot(&self) -> RequestSlotId {
        self.slot
    }

    #[must_use]
    pub const fn generation(&self) -> SlotGeneration {
        self.generation
    }

    #[must_use]
    pub const fn zeroization_proof(&self) -> &ZeroizationProof {
        &self.zeroization_proof
    }
}

/// A batch position holding nobody.
///
/// Three fields, and none of them is a request's. There is no lease identifier here, because a
/// lease is somebody's; there is no tenant, no security context, no ragged metadata and no block
/// table, because all four are things a request brought with it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VacantBatchIndexEntry {
    logical_index: BatchIndex,
    physical_index: BatchIndex,
    zeroed_slot: ZeroedSlotBinding,
}

impl VacantBatchIndexEntry {
    #[must_use]
    pub const fn new(
        logical_index: BatchIndex,
        physical_index: BatchIndex,
        zeroed_slot: ZeroedSlotBinding,
    ) -> Self {
        Self {
            logical_index,
            physical_index,
            zeroed_slot,
        }
    }

    #[must_use]
    pub const fn logical_index(&self) -> BatchIndex {
        self.logical_index
    }

    #[must_use]
    pub const fn physical_index(&self) -> BatchIndex {
        self.physical_index
    }

    #[must_use]
    pub const fn zeroed_slot(&self) -> &ZeroedSlotBinding {
        &self.zeroed_slot
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x31);
        writer.u32(self.logical_index.get());
        writer.u32(self.physical_index.get());
        writer.u32(self.zeroed_slot.slot().get());
        writer.u64(self.zeroed_slot.generation().get());
        writer.digest(self.zeroed_slot.zeroization_proof().witness());
    }
}

/// One position in the batch.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum BatchIndexEntry {
    Occupied(OccupiedBatchIndexEntry),
    Vacant(VacantBatchIndexEntry),
}

impl BatchIndexEntry {
    #[must_use]
    pub const fn logical_index(&self) -> BatchIndex {
        match self {
            Self::Occupied(entry) => entry.logical_index(),
            Self::Vacant(entry) => entry.logical_index(),
        }
    }

    #[must_use]
    pub const fn physical_index(&self) -> BatchIndex {
        match self {
            Self::Occupied(entry) => entry.physical_index(),
            Self::Vacant(entry) => entry.physical_index(),
        }
    }

    #[must_use]
    pub const fn is_occupied(&self) -> bool {
        matches!(self, Self::Occupied(_))
    }

    /// The occupied entry, if this is one.
    ///
    /// The only way to reach a request's data from an entry, and it answers `None` for a vacant
    /// one — which is what "no state and no request resource can be resolved from `Vacant`" means
    /// when it is a type rather than a rule.
    #[must_use]
    pub const fn occupied(&self) -> Option<&OccupiedBatchIndexEntry> {
        match self {
            Self::Occupied(entry) => Some(entry),
            Self::Vacant(_) => None,
        }
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::Occupied(entry) => entry.encode(writer),
            Self::Vacant(entry) => entry.encode(writer),
        }
    }
}

/// The composition of one batch.
///
/// Built through [`Self::build`], which checks every rule against the slot registry. There is no
/// other constructor, so a binding that exists is a binding whose indices are bijections and whose
/// occupied entries name leases the registry agrees are live.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BatchIndexBinding {
    entries: Vec<BatchIndexEntry>,
    canonical_hash: ContentHash,
}

impl BatchIndexBinding {
    /// Builds and validates a batch index against the registry that owns the slots.
    pub fn build(
        mut entries: Vec<BatchIndexEntry>,
        registry: &SlotRegistry,
    ) -> ExecutorResult<Self> {
        let cardinality = registry.capacity();
        if entries.len() != cardinality {
            return Err(ExecutorRefusal::BatchCardinalityMismatch {
                declared: cardinality,
                entries: entries.len(),
            });
        }
        entries.sort_by_key(|entry| entry.logical_index().get());

        // The logical index is the position in the batch: every position, exactly once.
        let mut logical = BTreeSet::new();
        for entry in &entries {
            let index = entry.logical_index().get();
            if !logical.insert(index) {
                return Err(ExecutorRefusal::DuplicateBatchIndex {
                    index,
                    physical: false,
                });
            }
            if index as usize >= cardinality {
                return Err(ExecutorRefusal::BatchIndexOutsideRange {
                    index,
                    cardinality,
                    physical: false,
                });
            }
        }

        // The physical index is the backend's slot range: every slot, exactly once. A gap is a slot
        // the backend has and nothing addresses.
        let mut physical = BTreeSet::new();
        for entry in &entries {
            let index = entry.physical_index().get();
            if !physical.insert(index) {
                return Err(ExecutorRefusal::DuplicateBatchIndex {
                    index,
                    physical: true,
                });
            }
            if index as usize >= cardinality {
                return Err(ExecutorRefusal::BatchIndexOutsideRange {
                    index,
                    cardinality,
                    physical: true,
                });
            }
        }

        // The request-slot index: every occupied entry names exactly one binding, and the vector
        // has no holes.
        //
        // And the slot itself, which the three index bijections do not cover: two entries can hold
        // distinct logical, physical and request-slot indices and name the same `RequestSlotId`.
        // Chapter 22 says an occupied entry "points to exactly one element of `request_slots`", and
        // the counting that stands on it — one admission per occupied slot — counts a set of slot
        // identifiers, so a slot appearing twice is one token authorising two positions.
        let mut request_slots = BTreeSet::new();
        let mut slots = BTreeSet::new();
        let occupied = entries.iter().filter(|entry| entry.is_occupied()).count();
        for entry in &entries {
            let Some(entry) = entry.occupied() else {
                continue;
            };
            let index = entry.request_slot_index().get();
            if !request_slots.insert(index) {
                return Err(ExecutorRefusal::DuplicateRequestSlotIndex { index });
            }
            if index as usize >= occupied {
                return Err(ExecutorRefusal::RequestSlotIndexOutsideRange { index, occupied });
            }
            if !slots.insert(entry.slot().get()) {
                return Err(ExecutorRefusal::SlotOccupiesTwoBatchPositions {
                    slot: entry.slot().get(),
                });
            }
        }

        for entry in &entries {
            match entry {
                BatchIndexEntry::Occupied(occupied) => {
                    Self::admit_occupied(occupied, registry)?;
                }
                BatchIndexEntry::Vacant(vacant) => Self::admit_vacant(vacant, registry)?,
            }
        }

        Self::admit_disjoint_extents(&entries)?;

        let mut writer = CanonicalWriter::new();
        writer.tag(0x32);
        writer.count(entries.len());
        for entry in &entries {
            entry.encode(&mut writer);
        }
        let canonical_hash = writer.finish(schema("batch-index-binding", 1)?);
        Ok(Self {
            entries,
            canonical_hash,
        })
    }

    /// An occupied entry names a live lease whose claims are exactly the entry's.
    fn admit_occupied(
        entry: &OccupiedBatchIndexEntry,
        registry: &SlotRegistry,
    ) -> ExecutorResult<()> {
        let Some(lease) = registry.lease_of(entry.slot())? else {
            return Err(ExecutorRefusal::SlotLeaseNotActive {
                slot: entry.slot().get(),
                kind: crate::slot::SlotWorkKind::Submit,
            });
        };
        if lease.id() != entry.lease_id() {
            return Err(ExecutorRefusal::SlotLeaseNotActive {
                slot: entry.slot().get(),
                kind: crate::slot::SlotWorkKind::Submit,
            });
        }
        if lease.generation() != entry.generation() {
            return Err(ExecutorRefusal::StaleSlotGeneration {
                slot: entry.slot().get(),
                current: lease.generation().get(),
                presented: entry.generation().get(),
                kind: crate::slot::SlotWorkKind::Submit,
            });
        }
        lease.claims_match(entry.request(), entry.tenant(), entry.context())?;
        // And only now the ragged metadata and the block table. Chapter 22 orders these two
        // explicitly — an occupied entry's "claims must be identical to the lease **before**
        // `ragged_metadata` or `block_table` is resolved" — because an offset is validated
        // against the owner's resources and until the claims are checked, whose resources they are
        // is not settled.
        Self::admit_owned_extents(entry)
    }

    /// The offsets and block references of one entry, inside that entry's own resources.
    ///
    /// `ARCHITECTURE.md:2765` closes its paragraph with "offsets, sequence ranges and block
    /// references are validated only within the resources of the entry's owner", and this is that
    /// sentence at the single-owner scale: a range that covers no tokens is not a request, and a
    /// range whose end does not fit in the index it is written in reaches somewhere nobody
    /// intended. A block named twice by one entry is the same block counted twice — harmless to
    /// read and wrong to write, and this crate does not know which of the two it will be.
    ///
    /// The cross-owner half is in [`Self::admit_disjoint_extents`], because it is a property of the
    /// batch rather than of an entry.
    fn admit_owned_extents(entry: &OccupiedBatchIndexEntry) -> ExecutorResult<()> {
        if let Some(ragged) = entry.ragged_metadata() {
            if ragged.token_count() == 0 {
                return Err(ExecutorRefusal::RaggedRangeIsEmpty {
                    slot: entry.slot().get(),
                });
            }
            if ragged
                .first_token()
                .checked_add(ragged.token_count())
                .is_none()
            {
                return Err(ExecutorRefusal::RaggedRangeOverflows {
                    slot: entry.slot().get(),
                });
            }
        }
        if let Some(table) = entry.block_table() {
            let mut seen = BTreeSet::new();
            for block in table.blocks() {
                if !seen.insert(*block) {
                    return Err(ExecutorRefusal::BlockNamedTwiceBySlot {
                        slot: entry.slot().get(),
                        block: *block,
                    });
                }
            }
        }
        Ok(())
    }

    /// No owner's extents reach into another owner's.
    ///
    /// Two failures, and both are one request reading or writing another request's bytes with
    /// every individual value looking correct: two packed token ranges that overlap, and one cache
    /// block named by two entries. The second is the sharper one — a block table is how a paged KV
    /// cache says which physical blocks a sequence owns, and a block in two tables is one
    /// request's attention reading another tenant's keys.
    ///
    /// Prefix sharing is not what this refuses: a shared prefix is shared by forking it, which
    /// produces two logical states with their own blocks. One block reachable from two *slots* of
    /// one batch is not that.
    fn admit_disjoint_extents(entries: &[BatchIndexEntry]) -> ExecutorResult<()> {
        let mut ranges: Vec<(u32, u32, u32)> = Vec::new();
        let mut blocks: BTreeMap<u32, u32> = BTreeMap::new();
        for entry in entries {
            let Some(entry) = entry.occupied() else {
                continue;
            };
            if let Some(ragged) = entry.ragged_metadata() {
                let start = ragged.first_token();
                let end = start.saturating_add(ragged.token_count());
                for (other_start, other_end, other_slot) in &ranges {
                    if start < *other_end && *other_start < end {
                        return Err(ExecutorRefusal::RaggedRangesOverlap {
                            first: *other_slot,
                            second: entry.slot().get(),
                        });
                    }
                }
                ranges.push((start, end, entry.slot().get()));
            }
            if let Some(table) = entry.block_table() {
                for block in table.blocks() {
                    if let Some(first) = blocks.insert(*block, entry.slot().get()) {
                        return Err(ExecutorRefusal::BlockNamedByTwoSlots {
                            block: *block,
                            first,
                            second: entry.slot().get(),
                        });
                    }
                }
            }
        }
        Ok(())
    }

    /// A vacant entry names a slot the registry says is free, at the generation it says, with the
    /// proof it has on file.
    fn admit_vacant(entry: &VacantBatchIndexEntry, registry: &SlotRegistry) -> ExecutorResult<()> {
        let binding = entry.zeroed_slot();
        let state = registry.state_of(binding.slot())?;
        if state != SlotLeaseState::Released {
            return Err(ExecutorRefusal::VacantSlotNotReleased {
                slot: binding.slot().get(),
                state,
            });
        }
        let current = registry.generation_of(binding.slot())?;
        if current != binding.generation() {
            return Err(ExecutorRefusal::StaleSlotGeneration {
                slot: binding.slot().get(),
                current: current.get(),
                presented: binding.generation().get(),
                kind: crate::slot::SlotWorkKind::Submit,
            });
        }
        // The proof is for the occupancy that was vacated, which is the one before the current
        // generation. A proof for the current one would be a proof of something that has not
        // happened.
        let Some(on_file) = registry.zeroization_proof(binding.slot())? else {
            return Err(ExecutorRefusal::SlotNotZeroized {
                slot: binding.slot().get(),
            });
        };
        if on_file != binding.zeroization_proof() {
            return Err(ExecutorRefusal::ZeroizationProofForAnotherOccupancy {
                slot: binding.slot().get(),
                expected: on_file.generation().get(),
                found: binding.zeroization_proof().generation().get(),
            });
        }
        Ok(())
    }

    #[must_use]
    pub fn entries(&self) -> &[BatchIndexEntry] {
        &self.entries
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// How many positions the batch has.
    #[must_use]
    pub fn cardinality(&self) -> usize {
        self.entries.len()
    }

    /// How many of them hold a request.
    #[must_use]
    pub fn occupied(&self) -> usize {
        self.entries
            .iter()
            .filter(|entry| entry.is_occupied())
            .count()
    }

    /// The active mask, computed from the entries.
    ///
    /// There is no field holding it and no constructor taking it, which is the whole of "the batch
    /// index is the only source".
    #[must_use]
    pub fn active_mask(&self) -> Vec<bool> {
        self.entries
            .iter()
            .map(BatchIndexEntry::is_occupied)
            .collect()
    }

    /// The permutation from logical position to physical slot, computed the same way.
    #[must_use]
    pub fn permutation(&self) -> Vec<u32> {
        self.entries
            .iter()
            .map(|entry| entry.physical_index().get())
            .collect()
    }

    /// The entry at one logical position.
    pub fn at(&self, logical: BatchIndex) -> ExecutorResult<&BatchIndexEntry> {
        self.entries
            .iter()
            .find(|entry| entry.logical_index() == logical)
            .ok_or(ExecutorRefusal::BatchIndexOutsideRange {
                index: logical.get(),
                cardinality: self.entries.len(),
                physical: false,
            })
    }
}
