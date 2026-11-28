// =============================================================================
// File: caps.rs
// Description: What a device has (ADR-0069 step 2b-1, 2b-A): extents, whether a map or an unmap moves an arena, a host store, a copy queue, unified memory, when an unmapped extent's bytes come back, which queue a spill rides (none without a host store), whether a fresh map reads zero, whether a lost copy queue is a lost device, and whether host pages register off the plugin thread.
// Example: if device.caps().copy_queue && whole_on_one_card { /* spill and fill jobs */ }
// =============================================================================

//! A backend that lacks a capability says so here; the manager never fakes one. **The caps are the
//! device's or the group's the model runs on, never a backend constant** (the 3090's review): an
//! NVIDIA card has extents and a store, an NVIDIA tensor group fixed pools and no store.
//!
//! The shape's `room_rule` is not here: since step 2a the room rule is the ledger's
//! (`tenta_cache::device_ledger::DeviceLedger::with_room`), and the device builds its ledger with
//! it (plan §3.1 item 2).

/// **What a device has.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)] // each flag is one capability the shape names
pub struct DeviceCaps {
    /// Extents can be mapped and unmapped at run time (AMD, NVIDIA VMM, Apple heaps). `false`: the
    /// device backs whole arenas at the cut only, and [`crate::PoolArena::map_extent`] is never
    /// called.
    pub extents: bool,
    /// **A map, an unmap or a cut may replace an arena's memory** (ADR-0069 2b-A, the Apple's ask 1,
    /// `evidence/TF-P02-104/adr0069-apple-asks-answer-20261121.md`): the Apple GPU re-cuts an arena's
    /// buffer at every map and unmap. Where it is true the manager keeps no [`crate::DeviceAddr`] and
    /// no [`crate::Resolve::pieces`] answer across a map, an unmap or a cut; before either it settles
    /// the card's copy jobs (none may stay pending: a job still pending is refused by name, never
    /// waited out) and quiesces the compute order ([`crate::seat_pool::recut_wait`]), and the
    /// no-quiesce exception of [`crate::PoolArena::unmap_extent`] is void. `false` on AMD, on NVIDIA's
    /// VMM arenas (one address range reserved whole, granules mapped inside it) and on the CPU (no
    /// arena).
    pub arenas_move: bool,
    /// The device addresses registered host memory as blocks of an arena (AMD `map_host`, NVIDIA
    /// pinned and mapped). `false`: no host store (CPU, Apple GPU, GB10), so spills answer 0.
    pub host_extents: bool,
    /// An asynchronous copy queue exists. `false`: spill and fill jobs, group 44 and the KV ring
    /// are off, and synchronous moves use [`crate::ComputeOrder::copy_now`].
    pub copy_queue: bool,
    /// The device and the host share one address space (CPU, Apple GPU, GB10).
    pub unified: bool,
    /// When an unmapped extent's bytes come back to the ledger.
    pub unmap_credit: UnmapCredit,
    /// **Which queue a spill's copies ride**, `None` for a device with no host store that spills
    /// nothing (the CPU, the Apple GPU; ask 4). A capability of the device, not of a pool: an AMD
    /// pool whose seats rewind cuts no store and its device still answers `Some`, so a pool's
    /// [`crate::StoreGeometry`] may be `None` beside `Some`. `None` implies `host_extents` false,
    /// never the reverse ([`crate::DeviceRow::new`]).
    pub spill_road: Option<SpillRoad>,
    /// A freshly mapped extent or record reads zero (NVIDIA's `map_beside` zeroes). `false`: the
    /// manager zeroes what a kernel reads before it is written (AMD: the driver's pages are not
    /// promised zero).
    pub zeroed_at_map: bool,
    /// A lost copy queue is a lost device (CUDA: a fault on any stream poisons the context), so any
    /// loss fences every model on the device. AMD's SDMA queue is given up alone: `false`.
    pub queue_loss_is_device_loss: bool,
    /// Host pages may come back registered from the helper thread that placed them (NVIDIA's
    /// store); `false`: registration stays on the plugin thread.
    pub registers_off_thread: bool,
}

impl DeviceCaps {
    /// **How this device gives memory back** (the design's section 8 point 2, binding for the room
    /// road): a device whose arenas move ([`Self::arenas_move`], the Apple GPU) frees memory only by
    /// re-cutting every arena, the new buffers made beside the old ones for the length of one cut;
    /// every other device unmaps an extent in place. Read off `arenas_move` rather than stated twice:
    /// the cap already says a map, an unmap or a cut may replace an arena's memory, and a second flag
    /// could disagree with it.
    #[must_use]
    pub const fn give_rule(&self) -> GiveRule {
        if self.arenas_move {
            GiveRule::ReCut
        } else {
            GiveRule::InPlace
        }
    }
}

/// **How a device gives an extent's memory back** ([`DeviceCaps::give_rule`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GiveRule {
    /// An extent is unmapped in place and its bytes go back (AMD, NVIDIA's VMM arenas, the CPU): a
    /// spill made for room frees what it frees, and a give asks nothing of the room.
    InPlace,
    /// **Memory goes back only by re-cutting every arena** (the Apple GPU): the new, smaller
    /// buffers are made beside the old ones, so a give holds a transient peak of the new buffers
    /// (the ledger's `request_transient`) and frees nothing unless the cut lands. The room road
    /// sizes a spill made for room to at least one extent's blocks (what one re-cut can give back),
    /// never asks a give whose peak the room cannot hold, and counts room as given only when the
    /// cut lands.
    ReCut,
}

/// **When an unmapped extent's bytes come back to the ledger.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnmapCredit {
    /// Parked until every queue of the card is waited and credited at its retirement (AMD,
    /// ADR-0032: [`crate::PoolArena::retired`], and the card's parked credits beside another
    /// workspace).
    AtRetirement,
    /// Credited inside the unmap (NVIDIA VMM, Apple, CPU): zeroize, then drop, then credit. The
    /// caller proves no queued work reads the extent: the manager unmaps only after
    /// [`crate::ComputeOrder::quiesce`] and above every job's and every lost queue's reach.
    AtUnmap,
}

/// **Which queue a spill's copies ride.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpillRoad {
    /// Synchronous spills ride the compute queue, ordered behind the pass by the queue; the freed
    /// card blocks are handed out only after the copy returned.
    Compute,
    /// Spill jobs ride the copy queue; a job's freed card blocks are handed out only at its commit
    /// at rest, so no fence is needed before a pass reads them. AMD: one whole card only.
    CopyQueueJobs,
}
