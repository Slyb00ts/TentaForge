// =============================================================================
// File: place.rs
// Description: The ids and places the manager and a device speak (ADR-0069 step 2b-1): device addresses, arena, region and fence ids, an arena's geometry declared once at the cut, the places a copy reads or writes, and one copy.
// Example: let copy = CopyOp { dst: Loc::Block { arena, block: 100, offset: 0 }, src: Loc::Block { arena, block: 4, offset: 0 }, bytes: 4096 };
// =============================================================================

//! **All handles are `Copy` ids the device numbers.** The manager never holds device memory, only
//! ids, so the ownership rules are the device's and the shared code has no `Drop` order to get
//! wrong.

/// **What a resolved place is on its device**: a virtual address (AMD), a `CUdeviceptr` (NVIDIA),
/// an offset (Apple's current buffer).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct DeviceAddr(pub u64);

/// **An arena of the pool**, numbered by the device in its declaration order (AMD: every cached
/// layer's key arena, then every value arena).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ArenaId(pub u32);

/// **A registered host region** (ABI 54 group 44), numbered by the device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct HostRegionId(pub u64);

/// **A submission's place in its queue.** Monotonic per queue: completing `n` completes every
/// `m <= n` (AMD's SDMA indices, a CUDA event on one stream, a Metal shared event's value). A
/// device whose fences were not monotonic would break every drain, so this is a requirement on the
/// device.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Fence(pub u64);

/// **What an arena holds.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArenaKind {
    /// A cached attention layer's keys (the layer's index among the cached layers).
    Key { layer: u32 },
    /// A cached attention layer's values.
    Value { layer: u32 },
    /// Records of the one budget: state pages, verify shadows, rings (step 4).
    Records,
    /// A staging bank a copy queue reaches (step 6's KV ring).
    RingBank,
}

/// **One arena's geometry, declared once at the cut.** The manager expands block moves with it and
/// never computes an address: a place is resolved by the device ([`crate::Resolve`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaGeometry {
    pub kind: ArenaKind,
    /// Where block zero (or slot zero) starts (AMD `CacheArena::va`).
    pub base: DeviceAddr,
    /// The bytes of one block (AMD: an extent's slot bytes over the blocks an extent holds); of one
    /// record for [`ArenaKind::Records`]. Zero for an arena not backed in extents.
    pub block_bytes: u64,
    /// The bytes one extent of this arena maps (AMD `SlotArena::slot_bytes`).
    pub extent_bytes: u64,
    /// The card extents the arena spans.
    pub extents: u32,
    /// The store extents after them (zero without `DeviceCaps::host_extents`).
    pub host_extents: u32,
    /// **A block mapped at the cut at the pool's top, never handed out, spilled or unmapped**: the
    /// block a padded graph row reads (NVIDIA's `pool_blocks + 1`). `None` on AMD, whose kernels
    /// read slack blocks past the last block instead.
    pub scratch_block: Option<u32>,
}

/// **A place a copy reads or writes.** The device resolves it; the manager never computes an
/// address. AMD resolves a
/// block to `base + block * block_bytes + offset` for card and store ids alike (store ids are host
/// extents of the same arena), and a record to its records arena's `base + slot * stride + offset`;
/// NVIDIA resolves a store id into its `[layer][side][slot]` chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Loc {
    /// `offset` bytes into block `block` of `arena` (a card or a store id).
    Block {
        arena: ArenaId,
        block: u32,
        offset: u64,
    },
    /// `offset` bytes into record `slot` of a records arena (step 4).
    Record {
        arena: ArenaId,
        slot: u32,
        offset: u64,
    },
    /// `offset` bytes into a registered host region (group 44, step 3).
    Region { region: HostRegionId, offset: u64 },
}

impl Loc {
    /// **The place `bytes` further on**: the same block, record or region, its offset `bytes` larger
    /// (a place names its first byte, and what follows it lies on in the same piece, so an offset
    /// may pass one block within a run of blocks the device holds together); `None` past a `u64`.
    #[must_use]
    pub const fn past(self, bytes: u64) -> Option<Self> {
        match self {
            Self::Block {
                arena,
                block,
                offset,
            } => match offset.checked_add(bytes) {
                Some(offset) => Some(Self::Block {
                    arena,
                    block,
                    offset,
                }),
                None => None,
            },
            Self::Record {
                arena,
                slot,
                offset,
            } => match offset.checked_add(bytes) {
                Some(offset) => Some(Self::Record {
                    arena,
                    slot,
                    offset,
                }),
                None => None,
            },
            Self::Region { region, offset } => match offset.checked_add(bytes) {
                Some(offset) => Some(Self::Region { region, offset }),
                None => None,
            },
        }
    }
}

/// **One copy of `bytes` from `src` to `dst`**, both places the device resolves (the shape's
/// `Copy`, named apart from the `Copy` trait).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub dst: Loc,
    pub src: Loc,
    pub bytes: u64,
}
