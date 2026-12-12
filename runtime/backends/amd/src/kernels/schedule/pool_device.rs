// =============================================================================
// File: pool_device.rs
// Description: AMD's implementation of the shared pool manager's device traits (ADR-0069 steps 2b-1 and 2b-2): the arenas' extents over SlotArena, where a block lies, the SDMA copy queue of CardTransfer, the compute queue's quiesce, copies and table rows, the engine's views and its PoolHost (the shared pool's backing and give-back run over these arenas), the pool constants row and the pool refusals as AMD's errors. It wraps today's calls.
// Example: cargo test -p tenta-backend-amd --lib pool_device
// =============================================================================

//! **What this is.** `tenta-pool-runtime` declares what a device gives the shared seat and
//! key/value pool manager (ADR-0069, `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md` slices
//! 2b-1 and 2b-2). This file is AMD's answer, each call the one AMD's pool code made before the
//! move. Since 2b-2 the engine holds the shared pool and its backing (`back_kv`) and give-back
//! (`give_back_kv_past`) run over [`AmdArenas`] and [`AmdCompute`]; the spill jobs, the room road
//! and the copy queue's other users are still AMD's own (slices 2b-3 and 2b-4), and nothing calls
//! the copy queue or the host regions through the traits yet:
//!
//! | Trait call | Today's call |
//! |---|---|
//! | `PoolArena::map_extent` | `back_kv_extents`' loop: `SlotArena::map` arena by arena; an arena refused `OutOfMemory`/`ResourceBusy` answers `NeedsRoom`, and the manager gives the spare records back once an arena and unmaps the extent whole at a second refusal (the manager's once-an-arena rule) |
//! | `PoolArena::unmap_extent` | `unmap_extent`: `SlotArena::unmap` on every arena |
//! | `PoolArena::map_host_extent` | `reserve_store`'s loop: `SlotArena::map_host` on every arena, the ones done unmapped on a refusal; held to the index (at or past the card's extents), since the store is reserved before the pool states its store extents |
//! | `PoolArena::retired` | `give_back_unneeded_extents`' settle: `SlotArena::trim` on every arena, then `PoolLedger::sweep` |
//! | `PoolArena::free_now` | `device_memory().available()` |
//! | `Resolve` | `kv_block_layout`: `va + block * block_bytes` for card and store ids alike |
//! | `CopyQueue` | `CardTransfer`'s SDMA queue (`CardQueue`, the shared job table's queue since slice 3a-0): the blocks kept at their places and resolved at submit (`ResolvedQueue`, the engine's resolve lent for the call), `copy_linear` packets one submission (a tracked submission goes through `CardTransfer::submit_tracked`, the shared table's `Pool` key); `completed` as `poll`, `wait`, `lose_queue` as `lose`, `wait_banks` as `settle_staging`; no `Done`, no cap on batches or bytes, `TRANSFER_WAIT` |
//! | `ComputeOrder` | `finish_pending` + `wait_behind`; `copy_exact` + `runner.submit` in chunks of `HOST_TIER_COPIES_A_SUBMIT`; `block_table.write` (the grid's `append_table.write`) |
//! | `PoolCut::cut_to` (on `Paired<AmdArenas, AmdCompute>`, the crate's default) | `relocate_kv_from`'s `finish_pending` + `wait_behind`, then a `runner.submit` of a block's `copy_exact` in every arena; then `give_back_kv_past`'s `finish_pending` + `wait_behind` and `SlotArena::unmap` from the top down (since slice 2b-4b-1) |
//! | `DeviceErrors::torn` | the card's error unchanged ([`amd_torn`]) |
//! | `BlockMoveOrder` (on [`AmdCopies`]) | `CardTransfer::jobs_idle` and `CardTransfer::order_before_block_moves` |
//! | the engine views | `settle_ahead`, the drafter's `note_promise`, `recover_kv_ring`, `transfer_holds_seat`, `import_chain_blocks`, the record charges, `give_back_spare_records` |
//!
//! **Borrowing.** [`ScheduleEngine::pool_device`] builds the device from the engine's disjoint
//! fields in one place (the arenas, the runner, the block table, the transfer, the ledger); since
//! slice 2b-4b-1 the relocation, the trims and every give-back run over the arenas and the compute
//! queue as one device (`tenta_pool_runtime::Paired`), ordered by the copy queue; the
//! engine views are the engine itself. A view of the device lives only between two engine hooks: a
//! hook needs the whole engine, so the device is built again after one runs. That is why
//! `map_extent` answers `NeedsRoom` rather than calling the records' give-back: the give-back
//! (`give_back_spare_records`) is an engine hook.
//!
//! **What `quiesce` covers on AMD** (the 3090's A5: every queue that reads or writes pool memory):
//!
//! - **the compute queue**: `DispatchRunner::finish_pending` waits the chained greedy passes of both
//!   lanes and the plan left pending (`kernels/qwen.rs:1835`), then `wait_behind` the plan enqueued
//!   behind (`:1888`);
//! - **the KV ring's SDMA queue** (`KvStream`, its own queue): a streamed pass waits its own copies
//!   before its word returns, one card after its last segment (`KvStream::finish_pass`,
//!   `schedule/kv_stream.rs:1102`) and a tensor group at the pass's end (`finish_kv_pass`,
//!   `schedule.rs:20423`), so at a word boundary no ring copy is in flight. The one exception is a
//!   pass that failed, whose ring stays in flight until the next streamed pass takes it back
//!   (`recover_kv_ring`, `schedule.rs:17576` and `:17616`); the manager asks that hook
//!   (`EngineHooks::recover_ring`) before `quiesce` where it unmaps;
//! - **the transfer SDMA queue** (`CardTransfer`'s jobs, banks and the pool's own submissions): not
//!   quiesced, by the shape's carve-out. A block move is ordered behind the copies that touch it
//!   (`order_before_block_moves`) and an extent is unmapped only above every job's card reach. Its
//!   unmap credit is `AtRetirement` anyway: a parked piece is retired only once every queue of the
//!   card is waited (ADR-0032).

use super::ScheduleEngine;
use super::kv_budget::{
    AMD_EXTENTS, HOST_TIER_COPIES_A_SUBMIT, ImportRoomShort, PoolNeverHolds, PoolRoomShort,
    RISE_IN_FLIGHT, SPILL_BLOCKS,
};
use super::spill_jobs::{IMPORT_SPILL_WAIT, STEP_SPILL_WAIT};
use crate::kernels::program::Dispatch;
use crate::kernels::qwen::DispatchRunner;
use crate::kernels::transfer::{COPIES_A_SUBMISSION, CardTransfer, JobProgress, TRANSFER_WAIT};
use crate::memory::{CacheArena, MemoryBuffer, PoolLedger, SlotArena};
use crate::queue::sdma::{COPY_BYTES_MOST, COPY_DWORDS, copy_linear};
use crate::submit::NativeContext;
use std::collections::BTreeSet;
use std::io;
use std::time::Duration;
use tenta_cache::device_ledger::Account;
use tenta_cache::kv_extents::KvExtents;
use tenta_pool_runtime::transfer::CopyDirection;
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ArenaKind, BatchAt, BlockMoveOrder, ComputeOrder, CopyOp, CopyQueue,
    DeviceAddr, DeviceCaps, DeviceErrors, EngineHooks, Failure, Fence, FenceState, InFlight,
    JobWay, Loc, MapOutcome, MoveHolds, PoolArena, PoolConstants, PoolHost, PoolRefusal, RecordAsk,
    RecordCharges, RecordDemand, RecordDevice, RecordKind, RecordMapped, RecordResize, RecordSlot,
    RecordTable, Resolve, RoomDevice, RoomHost, RoomOrder, RoomStep, RowTable, SeatPool, Short,
    SpillConstants, SpillDevice, SpillHost, SpillQueue, SpillRoad, StepWrite, StoreBase,
    StoreGeometry, StoreOrder, Submitted, UnmapCredit,
};

/// **What AMD's pool logs start with**: the a49 scripts read the lines by it.
const LOG_PREFIX: &str = "tenta-backend-amd";

/// **A pool refusal as AMD's error**: the payloads `plugin/error.rs` classifies, each sentence the
/// refusal's own, so the plugin answers exactly what it answers today (`PoolRoomShort` and
/// `ImportRoomShort` the ordinary `BUSY`, `PoolNeverHolds` `INVALID`, worded).
pub(crate) fn pool_refusal_error(refusal: PoolRefusal) -> io::Error {
    match refusal {
        // the shortfall it may carry is dropped: AMD's sentence is the detail alone
        PoolRefusal::RoomShort { detail, .. } => {
            io::Error::new(io::ErrorKind::OutOfMemory, PoolRoomShort { detail })
        }
        PoolRefusal::NeverHolds { detail } => io::Error::other(PoolNeverHolds { detail }),
        // the manager's own fault, by name and recorded `OTHER` (never answered here: AMD's arenas
        // never move)
        PoolRefusal::Fault { detail } => {
            io::Error::other(crate::plugin::AmdPluginRefusal::PoolFault(detail))
        }
        // the table's own refusal keeps its payload, which the plugin classifies
        PoolRefusal::Table(refusal) => io::Error::other(refusal),
        refusal @ (PoolRefusal::ImportShort { .. } | PoolRefusal::Landing { .. }) => {
            io::Error::new(
                io::ErrorKind::OutOfMemory,
                ImportRoomShort {
                    detail: refusal.to_string(),
                },
            )
        }
    }
}

/// **AMD's row of the pool constants**: today's constants verbatim, the engine's widest pass and
/// its store's geometry.
pub(crate) const fn amd_pool_constants(
    prompt_pass: usize,
    store: Option<StoreGeometry>,
) -> PoolConstants {
    PoolConstants {
        extents: AMD_EXTENTS,
        spill: Some(SpillConstants {
            spill_blocks: SPILL_BLOCKS,
            step_spill_wait: STEP_SPILL_WAIT,
            import_spill_wait: IMPORT_SPILL_WAIT,
        }),
        copies_a_compute_submit: HOST_TIER_COPIES_A_SUBMIT,
        prompt_pass,
        store,
        log_prefix: LOG_PREFIX,
    }
}

// ---- where a block lies -------------------------------------------------------------------------

/// **The records arena of a mixed engine's state records** as a transfer names it
/// ([`Loc::Record`]: a seat's recurrent state and window in its record slot). AMD's own number,
/// past every key and value arena (an engine holds far fewer than 2^16 attention layers), so it
/// never moves with the layer count.
pub(crate) const STATE_RECORDS: ArenaId = ArenaId(1 << 16);

/// **The snapshot pages of a mixed engine** as a transfer names them: a held page is the record of
/// its slot (`SnapshotPages`' own number for it, kept while the page is held).
pub(crate) const SNAPSHOT_PAGES: ArenaId = ArenaId((1 << 16) + 1);

/// **The first of a DFlash drafter's ring arenas** as a transfer names them: arena
/// `DRAFTER_RINGS + k` is the drafter's `k`-th ring buffer (one a layer's keys or values on rings
/// backed at the load, one for all on rings of the one byte budget), a ring the record of its
/// region.
pub(crate) const DRAFTER_RINGS: ArenaId = ArenaId((1 << 16) + 2);

/// **A records arena as a transfer resolves it** ([`Loc::Record`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum RecordArena {
    /// Slot `s` at `base + s * stride`, `slots` of them (the state records, a drafter's rings).
    Strided { base: u64, stride: u64, slots: u64 },
    /// Each slot its own buffer: a slot's address and bytes (the snapshot pages).
    Pages(std::collections::BTreeMap<u32, (u64, u64)>),
}

impl RecordArena {
    /// The address of `offset` bytes into `slot`; `None` for a slot the arena does not hold.
    fn resolve(&self, slot: u32, offset: u64) -> Option<u64> {
        match self {
            Self::Strided { base, stride, .. } => u64::from(slot)
                .checked_mul(*stride)
                .and_then(|at| at.checked_add(offset))
                .and_then(|at| base.checked_add(at)),
            Self::Pages(pages) => pages
                .get(&slot)
                .and_then(|(base, _)| base.checked_add(offset)),
        }
    }

    /// The slot and the offset in it of `address`, `None` outside every slot.
    fn place_of(&self, address: u64) -> Option<(u32, u64)> {
        match self {
            Self::Strided {
                base,
                stride,
                slots,
            } => {
                let at = address.checked_sub(*base)?;
                let slot = at.checked_div(*stride)?;
                if slot >= *slots {
                    return None;
                }
                Some((u32::try_from(slot).ok()?, at % stride))
            }
            Self::Pages(pages) => pages.iter().find_map(|(slot, (base, bytes))| {
                let at = address.checked_sub(*base)?;
                (at < *bytes).then_some((*slot, at))
            }),
        }
    }
}

/// **Where a block or a record lies on the card**: every key and value arena's address and the
/// bytes of one of its blocks, keys first ([`ScheduleEngine::kv_block_layout`], or the cache's
/// geometry for a transfer, [`ScheduleEngine::transfer_resolve`]), and the records arenas a
/// transfer names ([`STATE_RECORDS`], [`SNAPSHOT_PAGES`], [`DRAFTER_RINGS`]). A store id is a block
/// of the same arena past the card's extents, so card and store ids resolve alike; a record is its
/// slot's address plus the offset.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AmdResolve {
    arenas: Vec<(u64, u64)>,
    records: std::collections::BTreeMap<ArenaId, RecordArena>,
    /// **The block ids that lie on the key/value disk tier** (the table's deep slots, below the
    /// host store): such a block is no address of the card's and resolves into the tier's own
    /// space (`tenta_pool_runtime::host_copy::DISK_SPACE`), as the queue over the tier answers it.
    deep: Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>>,
}

/// The card's own answer for a block, whatever its id ([`AmdResolve`] without its disk tier).
struct OnCard<'a>(&'a AmdResolve);

impl Resolve for OnCard<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.0.card_pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.0.card_resolve(place)
    }
}

impl AmdResolve {
    pub(crate) fn new(vas: &[u64], block_bytes: &[u64]) -> Self {
        Self {
            arenas: vas
                .iter()
                .copied()
                .zip(block_bytes.iter().copied())
                .collect(),
            records: std::collections::BTreeMap::new(),
            deep: None,
        }
    }

    /// **The same resolve over a pool whose table has deep slots** (`None`: a pool with no disk
    /// tier, every id the card's).
    #[must_use]
    pub(crate) fn with_deep(
        mut self,
        deep: Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>>,
    ) -> Self {
        self.deep = deep;
        self
    }

    /// **The same resolve with `arena` a records arena too.**
    #[must_use]
    pub(crate) fn with_records(mut self, arena: ArenaId, records: RecordArena) -> Self {
        self.records.insert(arena, records);
        self
    }

    /// **The record `address` lies in**, in the first records arena that holds it, as a place
    /// (`offset` bytes into its slot); `None` outside every records arena. What a copy plan that
    /// names addresses (a state restore's) is turned into a transfer's places by: resolving the
    /// place answers `address` again.
    pub(crate) fn record_place_of(&self, address: u64) -> Option<Loc> {
        self.records.iter().find_map(|(arena, records)| {
            let (slot, offset) = records.place_of(address)?;
            Some(Loc::Record {
                arena: *arena,
                slot,
                offset,
            })
        })
    }

    /// The arenas in declaration order (what a spill job's moves expand over; the shared road reads
    /// them off the arenas' geometry since slice 2b-3b's 3b-2, the packet tests here).
    #[cfg(test)]
    pub(crate) fn arenas(&self) -> Vec<ArenaId> {
        (0..self.arenas.len())
            .filter_map(|index| u32::try_from(index).ok().map(ArenaId))
            .collect()
    }

    fn arena(&self, arena: ArenaId) -> Option<(u64, u64)> {
        self.arenas.get(arena.0 as usize).copied()
    }

    /// A copy's `(destination, source, bytes)` as addresses of the card.
    fn addresses(&self, copy: &CopyOp) -> io::Result<(u64, u64, u64)> {
        match (self.resolve(copy.dst), self.resolve(copy.src)) {
            (Some(destination), Some(source))
                if (destination.0 | source.0) & tenta_pool_runtime::host_copy::DISK_SPACE != 0 =>
            {
                Err(io::Error::new(
                    io::ErrorKind::InvalidInput,
                    "a copy names a block of the key/value disk tier, which only the tier's own \
                     queue copies",
                ))
            }
            (Some(destination), Some(source)) => Ok((destination.0, source.0, copy.bytes)),
            _ => Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a copy names a place the pool's arenas do not hold",
            )),
        }
    }
}

impl Resolve for AmdResolve {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        match self.deep.as_deref() {
            Some(geometry) => tenta_pool_runtime::host_copy::pieces_over_disk(
                geometry,
                &OnCard(self),
                arena,
                first,
                count,
            ),
            None => self.card_pieces(arena, first, count),
        }
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        match self.deep.as_deref() {
            Some(geometry) => {
                tenta_pool_runtime::host_copy::resolve_over_disk(geometry, &OnCard(self), place)
            }
            None => self.card_resolve(place),
        }
    }
}

impl AmdResolve {
    fn card_pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        let Some((va, bytes)) = self.arena(arena) else {
            return Vec::new();
        };
        if bytes == 0 || count == 0 {
            return Vec::new();
        }
        let at = u64::from(first)
            .checked_mul(bytes)
            .and_then(|offset| va.checked_add(offset));
        match (at, u64::from(count).checked_mul(bytes)) {
            (Some(at), Some(length)) => vec![(DeviceAddr(at), length)],
            _ => Vec::new(),
        }
    }

    fn card_resolve(&self, place: Loc) -> Option<DeviceAddr> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            // a record of a records arena this resolve holds; a region is the card queue's
            return match place {
                Loc::Record {
                    arena,
                    slot,
                    offset,
                } => self
                    .records
                    .get(&arena)
                    .and_then(|records| records.resolve(slot, offset))
                    .map(DeviceAddr),
                _ => None,
            };
        };
        let (va, bytes) = self.arena(arena)?;
        u64::from(block)
            .checked_mul(bytes)
            .and_then(|at| at.checked_add(offset))
            .and_then(|at| va.checked_add(at))
            .map(DeviceAddr)
    }
}

/// **`copies` as SDMA linear-copy packets**, one a copy (what `spill_copies` built until slice
/// 2b-3b's 3b-1). A spill job's copies keep their places and are resolved at submit
/// ([`ResolvedQueue`]); this is the check they pass before they are handed to the card's table, its
/// refusal the sentence and kind the spill road answered.
///
/// # Errors
/// A place no arena holds, or a copy of no byte or past [`COPY_BYTES_MOST`].
pub(crate) fn sdma_packets(
    resolve: &AmdResolve,
    copies: &[CopyOp],
) -> io::Result<Vec<[u32; COPY_DWORDS]>> {
    copies
        .iter()
        .map(|copy| {
            let (destination, source, bytes) = resolve.addresses(copy)?;
            copy_linear(
                destination,
                source,
                usize::try_from(bytes).map_err(io::Error::other)?,
            )
        })
        .collect()
}

/// **`copies` as compute copies**, one `copy_exact` dispatch a copy (what `block_move_copies`
/// builds today).
///
/// # Errors
/// A place no arena holds.
pub(crate) fn compute_dispatches(
    resolve: &AmdResolve,
    copies: &[CopyOp],
) -> io::Result<Vec<Dispatch>> {
    copies
        .iter()
        .map(|copy| {
            let (destination, source, bytes) = resolve.addresses(copy)?;
            Ok(crate::kernels::stage::copy_exact(
                destination,
                source,
                usize::try_from(bytes).map_err(io::Error::other)?,
            ))
        })
        .collect()
}

/// **Whether AMD's `error` is the ordinary `BUSY`**, by the plugin's one classification of an
/// engine's error (the step-1 refusal layer's `RefusalClass::Busy`).
pub(crate) fn io_ordinary_busy(error: &io::Error) -> bool {
    crate::plugin::error::device_refusal(error).refusal_class()
        == tenta_device::plugin::refusal::RefusalClass::Busy
}

/// **A cut that failed after the block table moved, as AMD's error** (`DeviceErrors::torn`): the
/// card's own error unchanged. AMD's relocation answered a failed copy, row write or unmap with the
/// card's error before the move (ADR-0069 2b-4b-1), and its plugin classifies that error (a card
/// that refuses a wait or a submission is its lost class), so its refusal golden lines and the
/// group 39 sentences stay byte for byte.
pub(crate) const fn amd_torn(error: io::Error) -> io::Error {
    error
}

// ---- the arenas --------------------------------------------------------------------------------

/// **How one slot of an arena is mapped, unmapped and trimmed**: KFD on the card ([`KfdSlots`]), a
/// scripted seam in the host tests.
pub(crate) trait SlotCalls {
    fn map(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool>;
    fn map_host(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool>;
    fn unmap(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool>;
    fn trim(&mut self, slots: &mut SlotArena);
    fn free_now(&mut self) -> u64;
}

/// **The card's own calls**, over a clone of the runner's context (as `back_kv_extents` takes it).
pub(crate) struct KfdSlots {
    context: NativeContext,
}

impl KfdSlots {
    /// The slot calls of the card `context` is opened on.
    pub(crate) const fn on(context: NativeContext) -> Self {
        Self { context }
    }
}

impl SlotCalls for KfdSlots {
    fn map(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
        slots.map(&self.context, slot)
    }

    fn map_host(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
        slots.map_host(&self.context, slot)
    }

    fn unmap(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
        slots.unmap(&self.context, slot)
    }

    fn trim(&mut self, slots: &mut SlotArena) {
        let _ = slots.trim(&self.context);
    }

    fn free_now(&mut self) -> u64 {
        self.context
            .device_memory()
            .map_or(0, |memory| memory.available())
    }
}

/// **The pool's key and value arenas, keys first**, mapped an extent at a time against the grants
/// each slot takes of the ledger it draws on.
pub(crate) struct AmdArenas<'a, C> {
    keys: &'a mut [CacheArena],
    values: &'a mut [CacheArena],
    calls: C,
    ledger: Option<&'a PoolLedger>,
    extents: Option<KvExtents>,
    /// No stage, no tensor rank, not sharded: whether spills may run as jobs.
    whole_on_one_card: bool,
}

/// Arena `arena` of `keys` then `values` as extents.
fn extent_slots<'s>(
    keys: &'s mut [CacheArena],
    values: &'s mut [CacheArena],
    arena: usize,
) -> io::Result<&'s mut SlotArena> {
    let keys_len = keys.len();
    if arena < keys_len {
        keys.get_mut(arena)
    } else {
        values.get_mut(arena - keys_len)
    }
    .and_then(CacheArena::extents_mut)
    .ok_or_else(|| io::Error::other("a budget pool of arenas cut at their size"))
}

/// **Every arena of the pool, keys first, as the shared pool reads it**: each one's address, its
/// blocks' and its extent's bytes (zero for an arena cut at its size), the card's and the store's
/// extents; AMD's kernels read slack past the last block, so no arena has a scratch block.
pub(crate) fn arena_geometry(
    keys: &[CacheArena],
    values: &[CacheArena],
    extents: Option<KvExtents>,
) -> Vec<ArenaGeometry> {
    let per_extent = extents
        .map_or(1, |extents| extents.extent_blocks as u64)
        .max(1);
    let (card, host) = extents.map_or((0, 0), |extents| {
        (
            u32::try_from(extents.extents).unwrap_or(u32::MAX),
            u32::try_from(extents.host_extents).unwrap_or(u32::MAX),
        )
    });
    let layers = keys.len();
    keys.iter()
        .chain(values.iter())
        .enumerate()
        .map(|(index, arena)| {
            let layer = u32::try_from(index % layers.max(1)).unwrap_or(u32::MAX);
            let extent_bytes = arena.extents().map_or(0, SlotArena::slot_bytes);
            ArenaGeometry {
                kind: if index < layers {
                    ArenaKind::Key { layer }
                } else {
                    ArenaKind::Value { layer }
                },
                base: DeviceAddr(arena.va()),
                block_bytes: extent_bytes / per_extent,
                extent_bytes,
                extents: card,
                host_extents: host,
                scratch_block: None,
            }
        })
        .collect()
}

impl<'a, C: SlotCalls> AmdArenas<'a, C> {
    pub(crate) fn new(
        keys: &'a mut [CacheArena],
        values: &'a mut [CacheArena],
        calls: C,
        ledger: Option<&'a PoolLedger>,
        extents: Option<KvExtents>,
        whole_on_one_card: bool,
    ) -> Self {
        Self {
            keys,
            values,
            calls,
            ledger,
            extents,
            whole_on_one_card,
        }
    }

    fn arena_count(&self) -> usize {
        self.keys.len() + self.values.len()
    }
}

impl<C> DeviceErrors for AmdArenas<'_, C> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

impl<C: SlotCalls> PoolArena for AmdArenas<'_, C> {
    fn caps(&self) -> DeviceCaps {
        DeviceCaps {
            extents: self.extents.is_some(),
            // a slot is mapped and unmapped in place: an arena's address never moves
            arenas_move: false,
            host_extents: self.extents.is_some_and(|extents| extents.host_extents > 0),
            copy_queue: true,
            unified: false,
            unmap_credit: UnmapCredit::AtRetirement,
            // a capability of the card, so a pool with no store keeps its road too
            spill_road: Some(if self.whole_on_one_card {
                SpillRoad::CopyQueueJobs
            } else {
                SpillRoad::Compute
            }),
            zeroed_at_map: false,
            queue_loss_is_device_loss: false,
            registers_off_thread: false,
        }
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        arena_geometry(self.keys, self.values, self.extents)
    }

    fn account(&self) -> Option<&Account> {
        self.ledger.map(|ledger| &**ledger)
    }

    fn map_extent(&mut self, index: u32) -> io::Result<MapOutcome> {
        let slot = index as usize;
        let mut mapped = false;
        for arena in 0..self.arena_count() {
            let slots = extent_slots(self.keys, self.values, arena)?;
            // a slot already held answers `false` before the ledger is asked, so asking again after
            // a give-back resumes here with nothing taken twice
            match self.calls.map(slots, slot) {
                Ok(now) => mapped |= now,
                Err(error)
                    if matches!(
                        error.kind(),
                        io::ErrorKind::OutOfMemory | io::ErrorKind::ResourceBusy
                    ) =>
                {
                    return Ok(MapOutcome::NeedsRoom {
                        arena: ArenaId(u32::try_from(arena).map_err(io::Error::other)?),
                        // the driver or the slot's grant refused: `DriverRefuses` says no more
                        short: Short::Device,
                    });
                }
                Err(error) => return Err(error),
            }
        }
        Ok(if mapped {
            MapOutcome::Mapped
        } else {
            MapOutcome::WasMapped
        })
    }

    fn unmap_extent(&mut self, index: u32) -> io::Result<bool> {
        let mut unmapped = false;
        for arena in self.keys.iter_mut().chain(self.values.iter_mut()) {
            if let Some(slots) = arena.extents_mut() {
                unmapped |= self.calls.unmap(slots, index as usize)?;
            }
        }
        Ok(unmapped)
    }

    fn map_host_extent(&mut self, index: u32) -> io::Result<bool> {
        let Some(extents) = self.extents else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "a pool not backed in extents maps no store extent",
            ));
        };
        // store extents count from the first past the card's (`StoreBase::PastCardExtents`), each
        // a card extent's blocks
        let slot = extents.extents.checked_add(index as usize).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidInput, "a store extent past the range")
        })?;
        let mut mapped = false;
        let mut done = 0;
        let mut refused = None;
        for arena in self.keys.iter_mut().chain(self.values.iter_mut()) {
            let Some(slots) = arena.extents_mut() else {
                continue;
            };
            match self.calls.map_host(slots, slot) {
                Ok(now) => mapped |= now,
                Err(error) => {
                    refused = Some(error);
                    break;
                }
            }
            done += 1;
        }
        let Some(error) = refused else {
            return Ok(mapped);
        };
        for arena in self
            .keys
            .iter_mut()
            .chain(self.values.iter_mut())
            .take(done)
        {
            if let Some(slots) = arena.extents_mut() {
                let _ = self.calls.unmap(slots, slot);
            }
        }
        Err(error)
    }

    fn retired(&mut self) -> u64 {
        let before = self.ledger.map_or(0, |ledger| ledger.own_mapped());
        for arena in self.keys.iter_mut().chain(self.values.iter_mut()) {
            if let Some(slots) = arena.extents_mut() {
                self.calls.trim(slots);
            }
        }
        // what the drain retired is credited now, the pieces it could not retire once it does
        let _ = self.ledger.map(PoolLedger::sweep);
        let after = self.ledger.map_or(0, |ledger| ledger.own_mapped());
        before.saturating_sub(after)
    }

    fn free_now(&mut self) -> u64 {
        self.calls.free_now()
    }
}

// ---- the compute queue -------------------------------------------------------------------------

/// **The compute queue as the pool sees it**: the runner, the card's block table (and a grid card's
/// append table), where a block lies, and what was in flight when the view was built.
pub(crate) struct AmdCompute<'a> {
    runner: &'a mut DispatchRunner,
    block_table: &'a mut MemoryBuffer,
    append_table: Option<&'a mut MemoryBuffer>,
    resolve: AmdResolve,
    in_flight: InFlight,
}

impl DeviceErrors for AmdCompute<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

impl Resolve for AmdCompute<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.resolve.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.resolve.resolve(place)
    }
}

impl ComputeOrder for AmdCompute<'_> {
    fn quiesce(&mut self) -> io::Result<()> {
        self.runner.finish_pending()?;
        self.runner.wait_behind()
    }

    fn in_flight(&self) -> InFlight {
        self.in_flight
    }

    /// **Never asked**: AMD maps and unmaps a slot in place, so no arena moves and no re-cut waits
    /// (`DeviceCaps::arenas_move` is false).
    fn settle_copy_jobs(&mut self) -> io::Result<()> {
        Ok(())
    }

    fn copy_now(&mut self, copies: &[CopyOp]) -> io::Result<()> {
        let dispatches = compute_dispatches(&self.resolve, copies)?;
        // the copies run and are waited before a row names their target
        for chunk in dispatches.chunks(HOST_TIER_COPIES_A_SUBMIT) {
            self.runner.submit(chunk)?;
        }
        Ok(())
    }

    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> io::Result<()> {
        match table {
            RowTable::Pool => self.block_table.write(at, bytes),
            RowTable::GridAppend => self
                .append_table
                .as_deref_mut()
                .ok_or_else(|| io::Error::other("a sliced table on a card of no grid"))?
                .write(at, bytes),
        }
    }
}

// ---- the copy queue ----------------------------------------------------------------------------

/// **The card's SDMA queue as the pool sees it**: the card's transfer (its queue, banks and jobs),
/// the context its queue is made on, and where a block or a record lies
/// ([`ScheduleEngine::transfer_resolve`]: every job of the card's table is fed through it, a
/// transfer's as well as a spill's).
pub(crate) struct AmdCopies<'a> {
    transfer: &'a mut CardTransfer,
    context: NativeContext,
    resolve: AmdResolve,
}

impl DeviceErrors for AmdCopies<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

impl Resolve for AmdCopies<'_> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.resolve.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.resolve.resolve(place)
    }
}

impl CopyQueue for AmdCopies<'_> {
    fn copy_bytes_most(&self) -> u64 {
        COPY_BYTES_MOST as u64
    }

    fn copies_a_submission(&self) -> usize {
        COPIES_A_SUBMISSION
    }

    fn batches_in_flight(&self) -> Option<usize> {
        None
    }

    /// No cap, at every point and in both directions.
    fn max_batch_bytes(&self, _toward: CopyDirection, _at: BatchAt) -> Option<u64> {
        None
    }

    /// The card's queue's own (`CardQueue`'s answer), zero before it is made.
    fn batches_held_on_card(&self) -> usize {
        self.transfer.batches_held()
    }

    fn after_compute(&mut self) -> io::Result<()> {
        Ok(())
    }

    /// **The raw SDMA submit** (slice 3a-0): the blocks checked ([`sdma_packets`]), then one
    /// submission on the card's queue, made if this card has none, the places resolved at submit
    /// ([`ResolvedQueue`]). The shared job table tracks a submission itself (`Jobs::submit_tracked`
    /// through [`CardTransfer::submit_tracked`]).
    fn try_submit(&mut self, copies: &[CopyOp]) -> io::Result<Submitted> {
        if copies.len() > COPIES_A_SUBMISSION {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "{} copies in one submission (at most {COPIES_A_SUBMISSION})",
                    copies.len()
                ),
            ));
        }
        // refused as the spill road refused it, before the queue is made; a sink's or a rise's
        // copies are the disk tier's queue's and no packets of the card
        if !self.transfer.deep_takes(copies)? {
            sdma_packets(&self.resolve, copies)?;
        }
        self.transfer.prepare_queue(&self.context)?;
        self.transfer
            .lent(&self.resolve)
            .ok_or_else(|| io::Error::other("this card has no transfer queue"))?
            .try_submit(copies)
    }

    fn poll(&mut self, fence: Fence) -> FenceState {
        match self.transfer.lent(&self.resolve) {
            Some(mut queue) => queue.poll(fence),
            None => FenceState::Failed(if self.transfer.uncertain() {
                Failure::DeviceLost
            } else {
                Failure::MoveFailed
            }),
        }
    }

    fn wait(&mut self, fence: Fence, timeout: Duration) -> io::Result<()> {
        self.transfer
            .lent(&self.resolve)
            .ok_or_else(|| io::Error::other("this card has no transfer queue"))?
            .wait(fence, timeout)
    }

    fn stall_is_loss(&self) -> Duration {
        TRANSFER_WAIT
    }

    fn lose(&mut self) -> Failure {
        self.transfer.give_up_queue()
    }

    /// The banks waited; **refused after a loss without a certain retirement**, now or before
    /// (ADR-0032: `CardTransfer::order_before_block_moves`'s refusal, its text), so the shared
    /// table's `order_before` and `drain` refuse a block move as AMD's own road does.
    fn settle_staging(&mut self) -> io::Result<()> {
        if self.transfer.uncertain() {
            return Err(io::Error::other(
                self.transfer.lost_detail("no block moves"),
            ));
        }
        match self.transfer.lent(&self.resolve) {
            Some(mut queue) => queue.settle_staging(),
            None => Ok(()),
        }
    }
}

/// **How a block move is ordered on this card** (the plan §3.1 item 10): the card's transfer, as
/// AMD's relocation asked it before the move.
impl BlockMoveOrder for AmdCopies<'_> {
    fn jobs_idle(&self) -> bool {
        self.transfer.jobs_idle()
    }

    fn order_before_block_moves(&mut self, touched: &[(DeviceAddr, DeviceAddr)]) -> io::Result<()> {
        let touched: Vec<(u64, u64)> = touched
            .iter()
            .map(|(start, end)| (start.0, end.0))
            .collect();
        self.transfer
            .order_before_block_moves(&touched, &self.resolve)
    }
}

/// **The card's transfer as a pool's spill jobs use it** (ADR-0069 slice 2b-3b, commit 3b-2): its
/// engine jobs ([`CardTransfer::enqueue_engine_job`] and the rest), the copies kept at their blocks
/// and resolved at submit to the very packets a spill job's copies made before the move.
impl SpillQueue for AmdCopies<'_> {
    fn lost_uncertainly(&self) -> bool {
        self.transfer.uncertain()
    }

    /// The disk tier's own queue was given up ([`CardTransfer::deep_lost`]).
    fn deep_lost(&self) -> bool {
        self.transfer.deep_lost()
    }

    /// The expansion's copies checked as SDMA packets ([`sdma_packets`], what `enqueue_moves` built
    /// before the move), then the job of those copies on the card's table, the queue made if this
    /// card has none.
    fn enqueue_engine_job(
        &mut self,
        id: u64,
        way: JobWay,
        copies: Vec<CopyOp>,
        touches: Vec<(DeviceAddr, DeviceAddr)>,
    ) -> io::Result<()> {
        // (a sink's or a rise's copies are the disk tier's queue's and no packets of the card)
        if !self.transfer.deep_takes(&copies)? {
            sdma_packets(&self.resolve, &copies)?;
        }
        self.transfer
            .enqueue_engine_job(&self.context, id, way, copies, touches, &self.resolve)
    }

    fn advance_jobs(&mut self) {
        self.transfer.advance(&self.resolve);
    }

    fn engine_job(&self, id: u64) -> Option<JobProgress> {
        self.transfer.engine_job(id)
    }

    fn retire_engine_job(&mut self, id: u64) -> Option<JobProgress> {
        self.transfer.retire_engine_job(id, &self.resolve)
    }

    fn wait_engine_job(&mut self, id: u64, deadline: std::time::Instant) -> Option<JobProgress> {
        self.transfer.wait_engine_job(id, deadline, &self.resolve)
    }

    /// A plain error of the sentence, as the spill road answered it before the move (the plugin
    /// fences the model by it).
    fn host_jobs_pending(&self) -> bool {
        self.transfer.host_jobs_pending()
    }

    fn lost(detail: String) -> io::Error {
        io::Error::other(detail)
    }
}

// ---- the device and the engine's views ---------------------------------------------------------

/// **AMD's pool device**: its arenas, its compute queue and its copy queue, each borrowing its own
/// fields of the engine, beside the pool's constants.
pub(crate) struct AmdPoolDevice<'a> {
    pub(crate) arenas: AmdArenas<'a, KfdSlots>,
    pub(crate) compute: AmdCompute<'a>,
    pub(crate) copies: AmdCopies<'a>,
    pub(crate) constants: PoolConstants,
}

/// **What a pool device is built over** ([`AmdPoolDevice::over`]): an engine's own fields, each
/// borrowed apart from its pool.
pub(crate) struct AmdPoolFields<'a> {
    pub(crate) keys: &'a mut [CacheArena],
    pub(crate) values: &'a mut [CacheArena],
    pub(crate) runner: &'a mut DispatchRunner,
    pub(crate) block_table: &'a mut MemoryBuffer,
    pub(crate) transfer: &'a mut CardTransfer,
    pub(crate) ledger: Option<&'a PoolLedger>,
}

impl<'a> AmdPoolDevice<'a> {
    /// **The pool device over an engine with one block table** (the dense engine's; the mixed
    /// engine builds its own in [`ScheduleEngine::pool_parts`], a grid card's append table with
    /// it): the arenas under `extents`, the compute queue over the runner and the card's copy of
    /// the table, and the copy queue over the card's transfer, `resolve` where a block lies for
    /// both.
    pub(crate) fn over(
        fields: AmdPoolFields<'a>,
        extents: Option<KvExtents>,
        resolve: AmdResolve,
        in_flight: InFlight,
        whole_on_one_card: bool,
        constants: PoolConstants,
    ) -> Self {
        let context = fields.runner.context().clone();
        Self {
            arenas: AmdArenas::new(
                fields.keys,
                fields.values,
                KfdSlots::on(context.clone()),
                fields.ledger,
                extents,
                whole_on_one_card,
            ),
            compute: AmdCompute {
                runner: fields.runner,
                block_table: fields.block_table,
                append_table: None,
                resolve: resolve.clone(),
                in_flight,
            },
            copies: AmdCopies {
                transfer: fields.transfer,
                context,
                resolve,
            },
            constants,
        }
    }
}

impl ScheduleEngine {
    /// **The shared pool, and the pool device over this engine's arenas, runner, block table,
    /// transfer and ledger**, built from disjoint fields in this one place; what was in flight is
    /// read now.
    pub(crate) fn pool_parts(&mut self) -> (&mut SeatPool, AmdPoolDevice<'_>) {
        let context = self.runner.context().clone();
        let (vas, block_bytes) = self.kv_block_layout();
        let resolve = AmdResolve::new(&vas, &block_bytes).with_deep(self.transfer.deep_geometry());
        // the copy queue feeds the card's every job, a transfer's records among them: its resolve is
        // the transfer's (the same block bytes as the pool's wherever the pool has extents)
        let copies_resolve = self.transfer_resolve();
        let in_flight = InFlight {
            chained: self.chained.len(),
            ahead: self.ahead.is_some(),
            pending_verify: self.pending.iter().any(Option::is_some),
        };
        let whole_on_one_card = self.stage.is_none() && self.tensor.is_none() && !self.sharded;
        let store = self
            .pool
            .extents
            .filter(|extents| extents.host_extents > 0)
            .map(|extents| StoreGeometry {
                chunk_bytes: self
                    .working
                    .keys
                    .iter()
                    .chain(&self.working.values)
                    .filter_map(|arena| arena.extents().map(SlotArena::slot_bytes))
                    .sum(),
                // a store extent is a card extent's blocks of every arena
                chunk_blocks: u32::try_from(extents.extent_blocks).unwrap_or(u32::MAX),
                base: StoreBase::PastCardExtents,
                order: StoreOrder::InItsArena,
            });
        let constants = amd_pool_constants(self.pass, store);
        let extents = self.pool.extents;
        let Self {
            working,
            runner,
            block_table,
            grid,
            transfer,
            record_ledger,
            pool,
            ..
        } = self;
        let device = AmdPoolDevice {
            arenas: AmdArenas::new(
                &mut working.keys,
                &mut working.values,
                KfdSlots {
                    context: context.clone(),
                },
                record_ledger.as_ref(),
                extents,
                whole_on_one_card,
            ),
            compute: AmdCompute {
                runner,
                block_table,
                append_table: grid.as_mut().map(|grid| &mut grid.append_table),
                resolve,
                in_flight,
            },
            copies: AmdCopies {
                transfer,
                context,
                resolve: copies_resolve,
            },
            constants,
        };
        (pool, device)
    }
}

impl DeviceErrors for AmdPoolDevice<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

/// **AMD's pool device as a spill road reaches it** (ADR-0069 slice 2b-3b, commit 3b-2): its three
/// views and its constants.
impl<'a> SpillDevice for AmdPoolDevice<'a> {
    type Arena = AmdArenas<'a, KfdSlots>;
    type Compute = AmdCompute<'a>;
    type Queue = AmdCopies<'a>;

    fn arena(&self) -> &AmdArenas<'a, KfdSlots> {
        &self.arenas
    }

    fn compute(&self) -> &AmdCompute<'a> {
        &self.compute
    }

    fn compute_mut(&mut self) -> &mut AmdCompute<'a> {
        &mut self.compute
    }

    fn queue(&self) -> &AmdCopies<'a> {
        &self.copies
    }

    fn queue_mut(&mut self) -> &mut AmdCopies<'a> {
        &mut self.copies
    }

    fn constants(&self) -> &PoolConstants {
        &self.constants
    }

    fn split_mut(
        &mut self,
    ) -> (
        &mut AmdArenas<'a, KfdSlots>,
        &mut AmdCompute<'a>,
        &mut AmdCopies<'a>,
    ) {
        (&mut self.arenas, &mut self.compute, &mut self.copies)
    }
}

/// **What AMD's pool host asks of the engine it stands over** (ADR-0069 amendment of 2026-11-25,
/// step 3): the mixed engine ([`ScheduleEngine`]) and the dense engine
/// (`kernels::chunk::NativePrefillEngine`) each answer from their own fields, and [`AmdPoolHost`]
/// is the shared pool's host over either. Every word is one the shared traits ask
/// ([`PoolHost`], [`RecordDemand`], [`MoveHolds`], [`SpillHost`], [`RoomHost`]).
pub(crate) trait AmdPoolEngine {
    /// The shared pool alone.
    fn pool_mut(&mut self) -> &mut SeatPool;

    /// Whether a seat of this engine may step below what it holds (a model with no recurrence):
    /// the engines whose passes ask the write's word ([`write_ready_for_pass`]).
    fn rewinds(&self) -> bool;

    /// A cut for a write gave `seat`'s last store slot back ([`cut_for_write`]): the engine's
    /// store line.
    fn store_released(&mut self, seat: usize);

    /// The pool and the arenas alone (what a backing maps through), from disjoint fields.
    fn pool_and_arenas(&mut self) -> (&mut SeatPool, AmdArenas<'_, KfdSlots>);

    /// The pool and the whole pool device (arenas, compute queue, copy queue), from disjoint fields.
    fn pool_parts(&mut self) -> (&mut SeatPool, AmdPoolDevice<'_>);

    /// [`RecordDemand::record_granule`]: `None` for an engine with no records under the budget.
    fn record_granule(&self) -> Option<u64>;

    /// [`RecordDemand::spare_record_bytes`].
    fn spare_record_bytes(&self) -> u64;

    /// [`RecordDemand::records_still_wanted`].
    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64;

    /// [`RecordDemand::verify_records_of`]: zero for an engine whose verify takes no record of the one budget.
    fn verify_records_of(&self, _seat: usize) -> u64 {
        0
    }

    /// [`RecordDemand::seat_record_charges`].
    fn seat_record_charges(&self) -> RecordCharges;

    /// [`RecordDemand::give_back_spare_records`].
    fn give_back_spare_records(&mut self) -> io::Result<()>;

    /// [`MoveHolds::holds_seat`].
    fn transfer_holds_seat(&self, seat: usize) -> bool;

    /// [`MoveHolds::chain_blocks`].
    fn import_chain_blocks(&self) -> BTreeSet<u32>;

    /// [`SpillHost::records_beside_the_free_room`].
    fn records_beside_the_free_room(&self, optional: bool) -> u64;

    /// [`SpillHost::first_blocks_stored`].
    fn first_blocks_stored(&mut self, seat: usize);

    /// [`RoomHost::settle_ahead`].
    fn settle_ahead(&mut self);

    /// [`RoomHost::whole_on_one_card`].
    fn whole_on_one_card(&self) -> bool;

    /// [`RoomHost::hold_promised_records`].
    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall>;

    /// [`RoomHost::store_registered_bytes`].
    fn store_registered_bytes(&self) -> u64;
}

/// **Raises the blocks of a pass's `seats` from the disk tier into the host store before any of
/// them maps its row**, over either engine (`SeatPool::rise_before_step`, each seat asked with the
/// whole pass as its step; ADR-0069's amendment of 2026-11-23, decisions 3 and 4): nothing on a
/// pool without the tier or for seats with no block there. Every seat's rise is asked, so the
/// copies of all of them run together; while any is in flight the step is refused with the
/// ordinary `BUSY` (`a step is in flight: a-transfer-in-flight`), before any dispatch.
///
/// # Errors
/// The step's wait, the pool's room refusal where no slot can be made for a rise, or a job the
/// tier's queue refuses.
pub(crate) fn rise_for_pass<E: AmdPoolEngine>(engine: &mut E, seats: &[usize]) -> io::Result<()> {
    if engine.pool_mut().table.deep_slots() == 0 {
        return Ok(());
    }
    let mut waits = false;
    for &seat in seats {
        waits |= matches!(
            SeatPool::rise_before_step(&mut AmdPoolHost(engine), seat, seats)?,
            tenta_pool_runtime::StepRise::InFlight { .. }
        );
    }
    if waits {
        return Err(io::Error::other(
            crate::plugin::AmdPluginRefusal::StepInFlight(RISE_IN_FLIGHT),
        ));
    }
    Ok(())
}

/// **Gives the pool's backed tail back where another workspace shares the card's budget**, over
/// either engine (the memory plan's A12, after a release, a truncation or a dropped prefix): the
/// engine's spare records first, then the shared pool's trim (`SeatPool::trim_shared_tail`: the
/// single-holder blocks moved below the extents the blocks in use need, every top extent no block
/// is held in or promised from unmapped), and the promised seats' hold stated again. A pool alone
/// on its card keeps its tail mapped (the next growth would map it again), a stage of a span and
/// a rank of a group keep their backing alike, and a pool cut at its size has none. Answers the
/// extents given back.
///
/// **With `land`, the spills in flight land first, for the step's wait at most**
/// (`STEP_SPILL_WAIT`; the two-model cell of 2026-11-26): a spill ahead of need whose seat was
/// just released moves blocks nobody holds, yet its reach keeps the tail's extents mapped, a copy
/// pending allows no relocation, and its copies leave the card's copy queue committed, so what
/// the trim unmaps stays parked and charged until this model's next word (the neighbour's promise
/// then answered a room of zero and its request was refused as one that never fits). Only at
/// rest (the caller's `land`: no step or chained round of the model in flight; and no chained
/// pass, draft ahead or verify waiting for its commit on this card, since a landed spill's
/// commit takes the compute queue's plans), and only where a spill other than a sink or a rise
/// is in flight (those commit at a word's settle alone, so a wait for them here gives nothing).
/// A spill that does not land in the wait is left to the model's next settle, and the trim gives
/// what it can.
///
/// # Errors
/// A card that refuses a wait, a copy or an unmap; a spill job's commit or its queue lost (the
/// caller fences the model where the copy queue was lost uncertainly, as the settle does).
pub(crate) fn trim_shared_tail<E: AmdPoolEngine>(engine: &mut E, land: bool) -> io::Result<usize> {
    let whole = engine.whole_on_one_card();
    let shared = {
        let (pool, arenas) = engine.pool_and_arenas();
        pool.extents.is_some() && pool.shares_one_card(arenas.account(), whole)
    };
    if !shared {
        return Ok(0);
    }
    let lands = land && {
        let (pool, device) = engine.pool_parts();
        device.compute.in_flight().at_rest()
            && (0..pool.spill_jobs.len()).any(|at| {
                pool.spill_jobs.get(at).is_some_and(|job| {
                    !matches!(
                        job.cause(),
                        tenta_pool_runtime::SpillCause::Sink | tenta_pool_runtime::SpillCause::Rise
                    )
                })
            })
    };
    if lands {
        let _ = SeatPool::land_spill_jobs(
            &mut AmdPoolHost(engine),
            std::time::Instant::now() + STEP_SPILL_WAIT,
        )?;
    }
    engine.give_back_spare_records()?;
    let chain = engine.import_chain_blocks();
    let reach = (engine.pool_mut().spill_jobs.card_reach(), whole);
    let given = {
        let (pool, mut device) = engine.pool_parts();
        pool.trim_shared_tail(
            &mut tenta_pool_runtime::Paired::new(&mut device.arenas, &mut device.compute),
            &mut device.copies,
            &chain,
            reach,
        )?
    };
    // a smaller hold, or the same, always fits
    let _ = engine.hold_promised_records();
    Ok(given)
}

/// **Raises a pass's seats from the disk tier, makes the blocks the pass writes the card's, then
/// the card's room for the pass**, over either engine: every road that maps a seat's row asks its
/// room here, so this is where the rise is asked ([`rise_for_pass`], `seat` with every member of
/// its pass in `writes`, each one's rise asked before the first maps its row; ADR-0069's amendment
/// of 2026-11-23, decision 3), then [`write_ready_for_pass`] for `seat` at `position` and every
/// other member (the amendment of 2026-11-25, decision 2), then the shared room road
/// (`SeatPool::card_room_for`) for `seat`'s mapping through `reach`. A cut gives slots and card
/// blocks back before the room is made.
///
/// # Errors
/// The pass's wait, the pool's room refusal, a cut the table refuses, or a job the queue refuses.
pub(crate) fn room_for_pass<E: AmdPoolEngine>(
    engine: &mut E,
    seat: usize,
    position: usize,
    reach: usize,
    writes: &[(usize, usize)],
) -> io::Result<()> {
    if engine.pool_mut().table.deep_slots() > 0 {
        let mut members: Vec<usize> = std::iter::once(seat)
            .chain(writes.iter().map(|&(member, _)| member))
            .collect();
        members.sort_unstable();
        members.dedup();
        rise_for_pass(engine, &members)?;
    }
    write_ready_for_pass(engine, seat, position, writes)?;
    SeatPool::card_room_for(&mut AmdPoolHost(engine), seat, position, reach, writes)
}

/// **Makes the card's room for an image restored into the empty `seat`**, each lane from the head the image begins it
/// at (`SeatPool::card_room_for_image`, the room `SeatLanes::image_runs` then maps): a restore or an import of a seat of
/// ring lanes, which an empty seat's origins would otherwise ask over every lane from position zero.
///
/// # Errors
/// The room short, or a backing, drain, copy or row the card refuses.
pub(crate) fn room_for_image<E: AmdPoolEngine>(
    engine: &mut E,
    seat: usize,
    end: usize,
) -> io::Result<()> {
    SeatPool::card_room_for_image(&mut AmdPoolHost(engine), seat, end)
}

/// **Makes the blocks a pass writes the card's, for every seat of it that rewinds**
/// (`SeatPool::write_ready_before_step`, ADR-0069's amendment of 2026-11-25, decision 2):
/// `seat` at `position` and every other member of the pass at its own base (`writes`), asked
/// after the mixed engine's rise (no block of them is deep) and after each word admitted its
/// base as unfrozen (`admit_base`). Nothing for a model whose seats cannot rewind (its step
/// begins where its seat stands, so the keep tail holds what it writes) and for a pool without a
/// store.
///
/// A seat whose blocks from its base are below the card, or leaving in a spill in flight, is
/// **cut to its base once** ([`cut_for_write`]) and asked again; while the block its base lies
/// inside fills back the pass is refused with the ordinary `BUSY` (`a step is in flight:
/// a-transfer-in-flight`), before any dispatch, and its seats step again once the copy landed.
/// Every member is asked, so the fills of all of them run together. (A fold that maps its
/// rows one seat after another keeps the rows mapped before the seat that waits, as it does
/// for a rise's `BUSY`: the retried pass maps the same rows.)
///
/// # Errors
/// The pass's wait, the pool's room refusal where no card block can be made for a fill, a cut
/// the table refuses, or a job the queue refuses.
pub(crate) fn write_ready_for_pass<E: AmdPoolEngine>(
    engine: &mut E,
    seat: usize,
    position: usize,
    writes: &[(usize, usize)],
) -> io::Result<()> {
    if !engine.rewinds() || !engine.pool_mut().table.has_store() {
        return Ok(());
    }
    let mut waits = false;
    let mut asked: Vec<usize> = Vec::with_capacity(1 + writes.len());
    for (member, base) in std::iter::once((seat, position)).chain(writes.iter().copied()) {
        if asked.contains(&member) {
            continue;
        }
        asked.push(member);
        let mut answer =
            SeatPool::write_ready_before_step(&mut AmdPoolHost(&mut *engine), member, base)?;
        // (cut on this answer only: a cut repeated while the fill is in flight would void it)
        if let StepWrite::Cut { to, .. } = answer {
            cut_for_write(engine, member, to)?;
            answer =
                SeatPool::write_ready_before_step(&mut AmdPoolHost(&mut *engine), member, base)?;
        }
        match answer {
            StepWrite::Ready => {}
            StepWrite::InFlight => waits = true,
            StepWrite::Cut { to, past } => {
                return Err(io::Error::other(format!(
                    "seat {member} cut to {to} for its step still holds {past} blocks below \
                     the card from there"
                )));
            }
        }
    }
    if waits {
        return Err(io::Error::other(
            crate::plugin::AmdPluginRefusal::StepInFlight(RISE_IN_FLIGHT),
        ));
    }
    Ok(())
}

/// **Cuts `seat`'s row to `positions` for the step about to write from there**
/// ([`write_ready_for_pass`]): the table's cut alone (every block past the cut unmapped, a store
/// slot going back with its last holder, the planned moves of those blocks and of the block the
/// cut ends inside void) and the row sent. Nothing else of the seat moves: a step below what its
/// seat holds on a pool that spilled nothing changes no drafter, rope or fold either, and this is
/// that step on a pool that did.
fn cut_for_write<E: AmdPoolEngine>(
    engine: &mut E,
    seat: usize,
    positions: usize,
) -> io::Result<()> {
    // **a seat of ring lanes is cut by its lanes** (`SeatLanes::rewind`, ADR-0069 amendment of 2026-12-05): every
    // lane to the base from its own head, each lane's row sent; the step that asked stands where its rings hold the
    // window (its admission), so a cut that would release the seat whole is the engine's fault, named
    if engine.pool_mut().lanes.lanes() > 1 {
        let names_store = {
            let pool = engine.pool_mut();
            pool.extents.is_some()
                && pool
                    .lanes
                    .lane_regions(seat)
                    .into_iter()
                    .any(|(region, first)| {
                        pool.table
                            .release_leaves_store(region, positions.saturating_sub(first))
                    })
        };
        {
            let (pool, mut device) = engine.pool_parts();
            let tenta_pool_runtime::SeatPool { table, lanes, .. } = pool;
            let tenta_cache::kv_table::KvTable::Whole(table) = table else {
                return Err(io::Error::other(format!(
                    "seat {seat} of a pool of ring lanes over a table that is not one card's"
                )));
            };
            let (rewound, rows, _returned) = lanes
                .rewind(table, seat, positions)
                .map_err(io::Error::other)?;
            for row in &rows {
                if let Some(sent) = row.to_send() {
                    device.compute.send_row(RowTable::Pool, row.at(), sent)?;
                }
            }
            if rewound != tenta_pool_runtime::Rewound::Kept {
                return Err(io::Error::other(format!(
                    "seat {seat} cut to {positions} for its write released its rings: its step reads a window they \
                     dropped"
                )));
            }
        }
        if names_store {
            engine.store_released(seat);
        }
        return Ok(());
    }
    let names_store = {
        let pool = engine.pool_mut();
        pool.extents.is_some() && pool.table.release_leaves_store(seat, positions)
    };
    {
        let (pool, mut device) = engine.pool_parts();
        let (mapped, _returned) = pool
            .table
            .truncate_and_row(seat, positions)
            .map_err(io::Error::other)?;
        if mapped.region() != seat {
            return Err(io::Error::other(format!(
                "a cut of seat {seat} was handed a row mapped for region {}",
                mapped.region()
            )));
        }
        if let Some(row) = mapped.to_send() {
            device.compute.send_row(RowTable::Pool, mapped.at(), row)?;
        }
    }
    if names_store {
        engine.store_released(seat);
    }
    Ok(())
}

/// **An engine as the shared pool's host** ([`PoolHost`]): the backing borrows the pool and the
/// arenas together, and gives the spare records back through the whole engine between two tries of
/// an arena.
pub(crate) struct AmdPoolHost<'e, E: AmdPoolEngine = ScheduleEngine>(pub(crate) &'e mut E);

impl<E: AmdPoolEngine> DeviceErrors for AmdPoolHost<'_, E> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

/// **The shared pool's records demand over the engine's one records table** (ADR-0069 step 4): every
/// reading is the shared table's (`PoolRecords`, its notes set from the housings first), the
/// give-back of every spare `RecordsOn`'s over [`EngineRecords`]; no figure of AMD's own is left.
/// The host is a [`RecordDemand`] because `PoolHost` is one.
impl<E: AmdPoolEngine> RecordDemand for AmdPoolHost<'_, E> {
    fn record_granule(&self) -> Option<u64> {
        self.0.record_granule()
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        self.0.spare_record_bytes()
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.0.records_still_wanted(region, optional)
    }

    fn verify_records_of(&self, seat: usize) -> u64 {
        self.0.verify_records_of(seat)
    }

    fn seat_record_charges(&self) -> RecordCharges {
        self.0.seat_record_charges()
    }

    fn give_back_spare_records(&mut self) -> io::Result<()> {
        self.0.give_back_spare_records()
    }
}

/// **The device steps of a record's map room** ([`BACK_RECORD_ORDER`]): the top key/value extents no
/// block is held in, as many as cover a record (`give_back_kv_for`), asked again while they give.
pub(super) const ROOM_KV_EXTENTS: u32 = 0;

/// **Under a host store, the key/value blocks spilled off the top extents** (`make_kv_room_for`),
/// once.
pub(super) const ROOM_KV_SPILL: u32 = 1;

/// **The order a state record's map is given room in** (`back_record`, ADR-0069 step 4): the spare
/// state records and shadows one at a time, the map asked after each; then every spare drafter ring
/// (once the card can read none of them), asked once; then the top key/value extents no block is
/// held in, asked after each give; then, under a host store, the oldest key/value blocks spilled so
/// the top extents empty, asked once. Key/value extents are not records: they are the device's steps.
pub(super) const BACK_RECORD_ORDER: RoomOrder = RoomOrder(&[
    RoomStep::EachSpare(&[RecordKind::State, RecordKind::Shadow]),
    RoomStep::EverySpare(&[RecordKind::Ring]),
    RoomStep::Device {
        step: ROOM_KV_EXTENTS,
        repeat: true,
    },
    RoomStep::Device {
        step: ROOM_KV_SPILL,
        repeat: false,
    },
]);

/// **AMD's records as the shared tables' device** (ADR-0069 step 4): the engine's state records
/// ([`super::state_records::StateRecords`]) and its drafter's rings
/// ([`crate::kernels::ring_cache::RingCache`]) mapped and unmapped by slot, and, for a walk of
/// [`BACK_RECORD_ORDER`], the state record `asked` and the engine's key/value steps. The housings keep
/// which slot holds memory; the table's notes are set from them before every reading.
pub(crate) struct EngineRecords<'e> {
    engine: &'e mut ScheduleEngine,
    /// The state slot a walk backs, `None` for a give-back alone.
    asked: Option<usize>,
}

impl<'e> EngineRecords<'e> {
    /// The device for a give-back of spares alone.
    pub(crate) const fn new(engine: &'e mut ScheduleEngine) -> Self {
        Self {
            engine,
            asked: None,
        }
    }

    /// The device for a walk backing state slot `slot`.
    pub(crate) const fn asking(engine: &'e mut ScheduleEngine, slot: usize) -> Self {
        Self {
            engine,
            asked: Some(slot),
        }
    }

    fn slot_of(slot: RecordSlot) -> usize {
        usize::try_from(slot.slot).unwrap_or(usize::MAX)
    }
}

impl DeviceErrors for EngineRecords<'_> {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

impl RecordDevice for EngineRecords<'_> {
    /// A state record mapped from the budget, a ring through its housing's take rule; a want of room
    /// is the budget's (the driver's refusal shrank it).
    fn map_record(&mut self, ask: RecordAsk<'_>) -> io::Result<RecordMapped> {
        let slot = Self::slot_of(ask.slot);
        let context = self.engine.runner.context().clone();
        let mapped = match ask.slot.table {
            RecordTable::States => self.engine.working.state_records.map_now(&context, slot)?,
            RecordTable::Rings => match self.engine.drafter.as_deref_mut() {
                Some(drafter) => drafter.ring_cache_mut().back(slot)?,
                None => false,
            },
            RecordTable::Lanes | RecordTable::Replay | RecordTable::PassScratch => {
                return Err(pool_refusal_error(PoolRefusal::Fault {
                    detail: format!("AMD holds no {:?} record", ask.slot.table),
                }));
            }
        };
        Ok(if mapped {
            RecordMapped::Mapped
        } else {
            RecordMapped::NeedsRoom {
                short: tenta_pool_runtime::Short::Device,
            }
        })
    }

    /// AMD's records have one size.
    fn resize_record(&mut self, ask: RecordResize<'_>) -> io::Result<RecordMapped> {
        Err(pool_refusal_error(PoolRefusal::Fault {
            detail: format!("a resize of AMD's record {:?}", ask.slot),
        }))
    }

    /// The record's charge where it held memory, zero where it held none.
    fn unmap_record(&mut self, slot: RecordSlot) -> io::Result<u64> {
        let at = Self::slot_of(slot);
        let context = self.engine.runner.context().clone();
        match slot.table {
            RecordTable::States => {
                let records = &mut self.engine.working.state_records;
                let charge = records.record_charge();
                Ok(if records.unmap(&context, at)? {
                    charge
                } else {
                    0
                })
            }
            RecordTable::Rings => match self.engine.drafter.as_deref_mut() {
                Some(drafter) => {
                    let rings = drafter.ring_cache_mut();
                    let charge = rings.record_charge();
                    Ok(if rings.give_back(&[at])? > 0 {
                        charge
                    } else {
                        0
                    })
                }
                None => Ok(0),
            },
            RecordTable::Lanes | RecordTable::Replay | RecordTable::PassScratch => Ok(0),
        }
    }

    /// AMD zeroes a record where it hands it out (a state's carried clearing, the rings' zero plan).
    fn zero_record(&mut self, _slot: RecordSlot) -> io::Result<()> {
        Ok(())
    }
}

impl RoomDevice for EngineRecords<'_> {
    fn ask_map(&mut self, settle: bool) -> io::Result<bool> {
        let Some(slot) = self.asked else {
            return Ok(false);
        };
        let context = self.engine.runner.context().clone();
        let records = &mut self.engine.working.state_records;
        if settle {
            Ok(records.back(&context, slot)? != super::state_records::Backed::Dry)
        } else {
            records.map_now(&context, slot)
        }
    }

    /// The drafter's rings are given back only once the card can read none of them.
    fn before_every_spare(&mut self, kinds: &[RecordKind]) -> io::Result<()> {
        if kinds.contains(&RecordKind::Ring)
            && self
                .engine
                .drafter
                .as_deref()
                .is_some_and(|drafter| drafter.ring_cache().on_demand())
        {
            self.engine.runner.wait_behind()?;
        }
        Ok(())
    }

    fn room_step(&mut self, step: u32) -> io::Result<bool> {
        let record = self.engine.record_layout.stride();
        match step {
            ROOM_KV_EXTENTS => Ok(self.engine.give_back_kv_for(record)? > 0),
            ROOM_KV_SPILL => self.engine.make_kv_room_for(record),
            _ => Ok(false),
        }
    }
}

impl<E: AmdPoolEngine> PoolHost for AmdPoolHost<'_, E> {
    type Arena<'a>
        = AmdArenas<'a, KfdSlots>
    where
        Self: 'a;

    fn pool_mut(&mut self) -> &mut SeatPool {
        self.0.pool_mut()
    }

    /// The pool and the arenas alone (what the backing maps through), with no copy queue and no
    /// compute view ([`AmdPoolEngine::pool_and_arenas`]).
    fn pool_and_arena(&mut self) -> (&mut SeatPool, AmdArenas<'_, KfdSlots>) {
        self.0.pool_and_arenas()
    }

    /// **Never asked**: AMD's arenas never move (`DeviceCaps::arenas_move` is false).
    fn recut_wait(&mut self) -> io::Result<()> {
        Ok(())
    }
}

impl<E: AmdPoolEngine> MoveHolds for AmdPoolHost<'_, E> {
    fn holds_seat(&self, seat: usize) -> bool {
        self.0.transfer_holds_seat(seat)
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        self.0.import_chain_blocks()
    }
}

/// **An engine as the host of the shared pool's spill roads** (ADR-0069 slice 2b-3b, commit 3b-2):
/// the pool and its device ([`AmdPoolEngine::pool_parts`]), the records beside the free room as the
/// placement report reads them, and the `kv_store` line of the store's first blocks.
impl<E: AmdPoolEngine> SpillHost for AmdPoolHost<'_, E> {
    type Device<'a>
        = AmdPoolDevice<'a>
    where
        Self: 'a;

    fn spill_parts(&mut self) -> (&mut SeatPool, AmdPoolDevice<'_>) {
        self.0.pool_parts()
    }

    fn records_beside_the_free_room(&self, optional: bool) -> u64 {
        self.0.records_beside_the_free_room(optional)
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        self.0.first_blocks_stored(seat);
    }
}

/// **An engine as the host of the shared pool's room roads** (ADR-0069 slice 2b-3b, commits 3b-3a
/// and 3b-3b): the draft run ahead read, whether the model is whole on this card, the hold of the
/// promised records, the store's registered bytes and a store's refusal of an import's lead, each
/// the engine's own call.
impl<E: AmdPoolEngine> RoomHost for AmdPoolHost<'_, E> {
    fn settle_ahead(&mut self) {
        self.0.settle_ahead();
    }

    fn whole_on_one_card(&self) -> bool {
        self.0.whole_on_one_card()
    }

    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        self.0.hold_promised_records()
    }

    fn store_registered_bytes(&self) -> u64 {
        self.0.store_registered_bytes()
    }

    fn seats_rewind(&self) -> bool {
        self.0.rewinds()
    }

    /// An `OutOfMemory` error of the sentence, as `place_import_lead` answered before the move.
    fn store_refused(detail: String) -> io::Error {
        io::Error::new(io::ErrorKind::OutOfMemory, detail)
    }
}

/// **The mixed engine under the pool's host**: each word the engine's own, as the host asked it
/// before the host was made to stand over either engine.
impl AmdPoolEngine for ScheduleEngine {
    fn pool_mut(&mut self) -> &mut SeatPool {
        &mut self.pool
    }

    fn rewinds(&self) -> bool {
        self.shape.rewinds()
    }

    fn store_released(&mut self, seat: usize) {
        self.report_kv_store(super::kv_budget::KvStoreAt::Release, seat);
    }

    /// A clone of the runner's context, as the backing took it before the move.
    fn pool_and_arenas(&mut self) -> (&mut SeatPool, AmdArenas<'_, KfdSlots>) {
        let whole_on_one_card = self.stage.is_none() && self.tensor.is_none() && !self.sharded;
        let extents = self.pool.extents;
        let context = self.runner.context().clone();
        let Self {
            working,
            record_ledger,
            pool,
            ..
        } = self;
        (
            pool,
            AmdArenas::new(
                &mut working.keys,
                &mut working.values,
                KfdSlots { context },
                record_ledger.as_ref(),
                extents,
                whole_on_one_card,
            ),
        )
    }

    fn pool_parts(&mut self) -> (&mut SeatPool, AmdPoolDevice<'_>) {
        Self::pool_parts(self)
    }

    fn record_granule(&self) -> Option<u64> {
        self.records().rule().granule
    }

    fn spare_record_bytes(&self) -> u64 {
        // (and the shared drafter's spare context extents, records of `P` its give-back returns)
        self.records().spare_record_bytes() + self.shared_drafter_spare_bytes()
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.records().records_still_wanted(region, optional)
    }

    fn verify_records_of(&self, seat: usize) -> u64 {
        self.records().verify_records_of(seat)
    }

    fn seat_record_charges(&self) -> RecordCharges {
        self.records().seat_record_charges()
    }

    fn give_back_spare_records(&mut self) -> io::Result<()> {
        Self::give_back_spare_records(self)
    }

    fn transfer_holds_seat(&self, seat: usize) -> bool {
        Self::transfer_holds_seat(self, seat)
    }

    fn import_chain_blocks(&self) -> BTreeSet<u32> {
        Self::import_chain_blocks(self)
    }

    /// The riding rings left out, as `card_free_blocks_past` reads them (the ring rule's review, M2).
    fn records_beside_the_free_room(&self, optional: bool) -> u64 {
        self.records_still_wanted_riding(None, optional, false)
    }

    fn first_blocks_stored(&mut self, seat: usize) {
        self.report_kv_store(super::kv_budget::KvStoreAt::Spill, seat);
    }

    fn settle_ahead(&mut self) {
        Self::settle_ahead(self);
    }

    fn whole_on_one_card(&self) -> bool {
        Self::whole_on_one_card(self)
    }

    fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        Self::hold_promised_records(self)
    }

    fn store_registered_bytes(&self) -> u64 {
        Self::store_registered_bytes(self)
    }
}

impl DeviceErrors for ScheduleEngine {
    type Error = io::Error;

    fn pool_refusal(refusal: PoolRefusal) -> io::Error {
        pool_refusal_error(refusal)
    }

    fn is_ordinary_busy(error: &io::Error) -> bool {
        io_ordinary_busy(error)
    }

    /// AMD's error as it is ([`amd_torn`]).
    fn torn(error: io::Error) -> io::Error {
        amd_torn(error)
    }
}

impl EngineHooks for ScheduleEngine {
    fn settle_ahead(&mut self) {
        Self::settle_ahead(self);
    }

    fn note_promise(&mut self, seat: usize, promised: bool) {
        self.state_pages.records_mut().promise(seat, promised);
    }

    fn recover_ring(&mut self) {
        self.recover_kv_ring();
    }
}

impl MoveHolds for ScheduleEngine {
    fn holds_seat(&self, seat: usize) -> bool {
        self.transfer_holds_seat(seat)
    }

    fn chain_blocks(&self) -> BTreeSet<u32> {
        self.import_chain_blocks()
    }
}

/// **The engine's records demand, the shared table's** (as [`AmdPoolHost`]'s): `SeatPool`'s readers
/// take the engine itself.
impl RecordDemand for ScheduleEngine {
    fn record_granule(&self) -> Option<u64> {
        self.records().rule().granule
    }

    fn spare_record_bytes(&self, _granule: u64) -> u64 {
        self.records().spare_record_bytes()
    }

    fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.records().records_still_wanted(region, optional)
    }

    fn verify_records_of(&self, seat: usize) -> u64 {
        self.records().verify_records_of(seat)
    }

    fn seat_record_charges(&self) -> RecordCharges {
        self.records().seat_record_charges()
    }

    fn give_back_spare_records(&mut self) -> io::Result<()> {
        Self::give_back_spare_records(self)
    }
}

#[cfg(test)]
mod tests {
    use super::super::kv_budget::ImportRoomShort;
    use super::*;
    use tenta_pool_runtime::{BlockMove, Cut, CutDone, Paired, PoolCut, expand_moves, move_runs};

    /// **The copies of a move of blocks the synchronous spill made before ADR-0069 commit 3b-3a**
    /// (`kv_budget.rs`'s `block_move_copies`, kept here as the frozen reference the shared expansion
    /// is held to): (or within the card): for
    /// every arena at `vas` with blocks of `block_bytes`, one copy a run of consecutive moves (`from`
    /// and `to` both one past the run's last), so a move of a seat's history is a few copies an arena.
    fn block_move_copies(
        moves: &[(u32, u32)],
        vas: &[u64],
        block_bytes: &[u64],
    ) -> Vec<crate::kernels::program::Dispatch> {
        let mut runs: Vec<(u32, u32, u32)> = Vec::new();
        for &(from, to) in moves {
            match runs.last_mut() {
                Some((first, target, count))
                    if *first + *count == from && *target + *count == to =>
                {
                    *count += 1;
                }
                _ => runs.push((from, to, 1)),
            }
        }
        let mut copies = Vec::with_capacity(runs.len() * vas.len());
        for (va, bytes) in vas.iter().zip(block_bytes) {
            for &(from, to, count) in &runs {
                copies.push(crate::kernels::stage::copy_exact(
                    va + u64::from(to) * bytes,
                    va + u64::from(from) * bytes,
                    usize::try_from(u64::from(count) * bytes).unwrap_or(0),
                ));
            }
        }
        copies
    }

    /// **An import the card's room cannot place now, as the error AMD built before commit 3b-3b**
    /// (`kv_budget.rs`'s `import_room_short`, the frozen reference of `PoolRefusal::ImportShort`) (`ImportRoomShort` once it crosses):
    /// the image's `blocks` and the bytes the card's account lacks.
    fn import_room_short(blocks: usize, bytes_short: u64) -> io::Error {
        io::Error::new(
            io::ErrorKind::OutOfMemory,
            ImportRoomShort {
                detail: format!(
                    "the card cannot place an image of {blocks} blocks now beside its other workspaces \
                     bytes_short={bytes_short}"
                ),
            },
        )
    }

    /// A move list and its arenas' addresses and block bytes.
    type Recorded = (Vec<(u32, u32)>, Vec<u64>, Vec<u64>);

    /// The move lists the host tests replay: today's spill test's, one past an SDMA packet's most
    /// bytes, a card-to-card relocation, and one beside an arena of no bytes.
    fn recorded() -> Vec<Recorded> {
        vec![
            (
                vec![(4, 100), (5, 101), (6, 102), (9, 103), (10, 105)],
                vec![0x1000_0000, 0x8000_0000],
                vec![256, 512],
            ),
            (
                // three blocks of 512 MiB: a run of 1.5 GiB, cut at the packet's 1 GiB
                vec![(0, 7), (1, 8), (2, 9), (5, 3)],
                vec![0x10_0000_0000, 0x40_0000_0000, 0x70_0000_0000],
                vec![512 << 20, 384 << 20, 128 << 20],
            ),
            (
                vec![(40, 2), (41, 3), (60, 4), (12, 5), (13, 6), (14, 7)],
                vec![0x2000_0000, 0x6000_0000, 0xa000_0000, 0xe000_0000],
                vec![4096, 4096, 8192, 8192],
            ),
            (
                vec![(3, 20), (4, 21), (8, 22)],
                vec![0x3000_0000, 0x5000_0000, 0x7000_0000],
                vec![1024, 0, 2048],
            ),
        ]
    }

    /// **`spill_copies`'s copies of [`recorded`]'s moves**, frozen before slice 2b-3b's 3b-1 deleted
    /// it (`raw/adr0069-3b1-20261121/capture-frozen-spill-copies.txt`): each packet as its
    /// `(destination, source, bytes)` (the very arguments it passed `copy_linear`), then its ranges.
    #[allow(clippy::type_complexity)]
    fn frozen_spill_copies() -> Vec<(Vec<(u64, u64, u64)>, Vec<(u64, u64)>)> {
        vec![
            (
                vec![
                    (0x1000_6400, 0x1000_0400, 0x300),
                    (0x1000_6700, 0x1000_0900, 0x100),
                    (0x1000_6900, 0x1000_0a00, 0x100),
                    (0x8000_c800, 0x8000_0800, 0x600),
                    (0x8000_ce00, 0x8000_1200, 0x200),
                    (0x8000_d200, 0x8000_1400, 0x200),
                ],
                vec![
                    (0x1000_0400, 0x1000_0700),
                    (0x1000_6400, 0x1000_6700),
                    (0x1000_0900, 0x1000_0a00),
                    (0x1000_6700, 0x1000_6800),
                    (0x1000_0a00, 0x1000_0b00),
                    (0x1000_6900, 0x1000_6a00),
                    (0x8000_0800, 0x8000_0e00),
                    (0x8000_c800, 0x8000_ce00),
                    (0x8000_1200, 0x8000_1400),
                    (0x8000_ce00, 0x8000_d000),
                    (0x8000_1400, 0x8000_1600),
                    (0x8000_d200, 0x8000_d400),
                ],
            ),
            (
                vec![
                    (0x10_e000_0000, 0x10_0000_0000, 0x4000_0000),
                    (0x11_2000_0000, 0x10_4000_0000, 0x2000_0000),
                    (0x10_6000_0000, 0x10_a000_0000, 0x2000_0000),
                    (0x40_a800_0000, 0x40_0000_0000, 0x4000_0000),
                    (0x40_e800_0000, 0x40_4000_0000, 0x800_0000),
                    (0x40_4800_0000, 0x40_7800_0000, 0x1800_0000),
                    (0x70_3800_0000, 0x70_0000_0000, 0x1800_0000),
                    (0x70_1800_0000, 0x70_2800_0000, 0x800_0000),
                ],
                vec![
                    (0x10_0000_0000, 0x10_6000_0000),
                    (0x10_e000_0000, 0x11_4000_0000),
                    (0x10_a000_0000, 0x10_c000_0000),
                    (0x10_6000_0000, 0x10_8000_0000),
                    (0x40_0000_0000, 0x40_4800_0000),
                    (0x40_a800_0000, 0x40_f000_0000),
                    (0x40_7800_0000, 0x40_9000_0000),
                    (0x40_4800_0000, 0x40_6000_0000),
                    (0x70_0000_0000, 0x70_1800_0000),
                    (0x70_3800_0000, 0x70_5000_0000),
                    (0x70_2800_0000, 0x70_3000_0000),
                    (0x70_1800_0000, 0x70_2000_0000),
                ],
            ),
            (
                vec![
                    (0x2000_2000, 0x2002_8000, 0x2000),
                    (0x2000_4000, 0x2003_c000, 0x1000),
                    (0x2000_5000, 0x2000_c000, 0x3000),
                    (0x6000_2000, 0x6002_8000, 0x2000),
                    (0x6000_4000, 0x6003_c000, 0x1000),
                    (0x6000_5000, 0x6000_c000, 0x3000),
                    (0xa000_4000, 0xa005_0000, 0x4000),
                    (0xa000_8000, 0xa007_8000, 0x2000),
                    (0xa000_a000, 0xa001_8000, 0x6000),
                    (0xe000_4000, 0xe005_0000, 0x4000),
                    (0xe000_8000, 0xe007_8000, 0x2000),
                    (0xe000_a000, 0xe001_8000, 0x6000),
                ],
                vec![
                    (0x2002_8000, 0x2002_a000),
                    (0x2000_2000, 0x2000_4000),
                    (0x2003_c000, 0x2003_d000),
                    (0x2000_4000, 0x2000_5000),
                    (0x2000_c000, 0x2000_f000),
                    (0x2000_5000, 0x2000_8000),
                    (0x6002_8000, 0x6002_a000),
                    (0x6000_2000, 0x6000_4000),
                    (0x6003_c000, 0x6003_d000),
                    (0x6000_4000, 0x6000_5000),
                    (0x6000_c000, 0x6000_f000),
                    (0x6000_5000, 0x6000_8000),
                    (0xa005_0000, 0xa005_4000),
                    (0xa000_4000, 0xa000_8000),
                    (0xa007_8000, 0xa007_a000),
                    (0xa000_8000, 0xa000_a000),
                    (0xa001_8000, 0xa001_e000),
                    (0xa000_a000, 0xa001_0000),
                    (0xe005_0000, 0xe005_4000),
                    (0xe000_4000, 0xe000_8000),
                    (0xe007_8000, 0xe007_a000),
                    (0xe000_8000, 0xe000_a000),
                    (0xe001_8000, 0xe001_e000),
                    (0xe000_a000, 0xe001_0000),
                ],
            ),
            (
                vec![
                    (0x3000_5000, 0x3000_0c00, 0x800),
                    (0x3000_5800, 0x3000_2000, 0x400),
                    (0x7000_a000, 0x7000_1800, 0x1000),
                    (0x7000_b000, 0x7000_4000, 0x800),
                ],
                vec![
                    (0x3000_0c00, 0x3000_1400),
                    (0x3000_5000, 0x3000_5800),
                    (0x3000_2000, 0x3000_2400),
                    (0x3000_5800, 0x3000_5c00),
                    (0x7000_1800, 0x7000_2800),
                    (0x7000_a000, 0x7000_b000),
                    (0x7000_4000, 0x7000_4800),
                    (0x7000_b000, 0x7000_b800),
                ],
            ),
        ]
    }

    /// **The shared expansion over AMD's resolve gives the spill copies `spill_copies` built packet
    /// for packet** ([`frozen_spill_copies`], each through `copy_linear` as `spill_copies` called
    /// it), and its ranges; uncut, it gives today's compute copies dispatch for dispatch but for the
    /// arenas of no bytes, where `block_move_copies` writes a copy of nothing (no workgroup, no
    /// quad) that the expansion leaves out (the shape §3.8 risk 1). An arena of extents always has
    /// bytes, so no served pool meets one.
    ///
    /// **Mutation caught:** a block resolved off its arena's address, the arenas expanded out of
    /// order, the cut at the packet's most bytes moved, or the packet's destination and source
    /// swapped.
    #[test]
    fn the_shared_expansion_gives_todays_copies_packet_for_packet() {
        for ((moves, vas, block_bytes), (frozen, touches)) in
            recorded().into_iter().zip(frozen_spill_copies())
        {
            let resolve = AmdResolve::new(&vas, &block_bytes);
            let arenas = resolve.arenas();
            let cut = expand_moves(&moves, &arenas, &resolve, COPY_BYTES_MOST as u64)
                .expect("every run resolved");
            let packets: Vec<_> = frozen
                .iter()
                .map(|&(destination, source, bytes)| {
                    copy_linear(destination, source, bytes as usize).expect("a frozen packet")
                })
                .collect();
            assert_eq!(
                sdma_packets(&resolve, &cut.copies).expect("packets"),
                packets,
                "{moves:?}"
            );
            let shared: Vec<(u64, u64)> = cut
                .touches
                .iter()
                .map(|(start, end)| (start.0, end.0))
                .collect();
            assert_eq!(shared, touches, "{moves:?}");

            let uncut =
                expand_moves(&moves, &arenas, &resolve, u64::MAX).expect("every run resolved");
            let dispatches = compute_dispatches(&resolve, &uncut.copies).expect("dispatches");
            let (today, empty): (Vec<_>, Vec<_>) = block_move_copies(&moves, &vas, &block_bytes)
                .into_iter()
                .partition(|dispatch| dispatch.workgroups > 0);
            assert!(
                empty
                    .iter()
                    .all(|dispatch| dispatch.arguments.get(2) == Some(&(16, 0))),
                "only copies of nothing are left out"
            );
            assert_eq!(
                empty.len(),
                block_bytes.iter().filter(|bytes| **bytes == 0).count() * move_runs(&moves).len()
            );
            assert_eq!(dispatches.len(), today.len(), "{moves:?}");
            for (shared, today) in dispatches.iter().zip(&today) {
                assert_eq!(shared.program, today.program);
                assert_eq!(shared.workgroups, today.workgroups);
                assert_eq!(shared.barrier, today.barrier);
                assert_eq!(shared.arguments, today.arguments, "{moves:?}");
            }
        }
        // the 1.5 GiB run is two packets in the widest arena
        let (moves, vas, block_bytes) = recorded().swap_remove(1);
        let resolve = AmdResolve::new(&vas, &block_bytes);
        let cut = expand_moves(&moves, &resolve.arenas(), &resolve, COPY_BYTES_MOST as u64)
            .expect("every run resolved");
        assert!(cut.copies.len() > 3 * 2, "the long run was cut");
        assert_eq!(frozen_spill_copies()[1].0.len(), cut.copies.len());
    }

    /// **A view of `n` arenas for the cut's default**: nothing mapped or unmapped but logged.
    struct LoggedArenas {
        arenas: usize,
        log: Vec<String>,
    }

    impl DeviceErrors for LoggedArenas {
        type Error = io::Error;

        fn pool_refusal(refusal: PoolRefusal) -> io::Error {
            pool_refusal_error(refusal)
        }

        fn is_ordinary_busy(error: &io::Error) -> bool {
            io_ordinary_busy(error)
        }

        fn torn(error: io::Error) -> io::Error {
            amd_torn(error)
        }
    }

    impl PoolArena for LoggedArenas {
        fn caps(&self) -> DeviceCaps {
            DeviceCaps {
                extents: true,
                arenas_move: false,
                host_extents: false,
                copy_queue: true,
                unified: false,
                unmap_credit: UnmapCredit::AtRetirement,
                spill_road: Some(SpillRoad::CopyQueueJobs),
                zeroed_at_map: false,
                queue_loss_is_device_loss: false,
                registers_off_thread: false,
            }
        }

        fn geometry(&self) -> Vec<ArenaGeometry> {
            (0..self.arenas)
                .map(|_| ArenaGeometry {
                    kind: ArenaKind::Key { layer: 0 },
                    base: DeviceAddr(0),
                    block_bytes: 0,
                    extent_bytes: 0,
                    extents: 0,
                    host_extents: 0,
                    scratch_block: None,
                })
                .collect()
        }

        fn account(&self) -> Option<&Account> {
            None
        }

        fn map_extent(&mut self, _index: u32) -> io::Result<MapOutcome> {
            Ok(MapOutcome::WasMapped)
        }

        fn unmap_extent(&mut self, index: u32) -> io::Result<bool> {
            self.log.push(format!("unmap {index}"));
            Ok(true)
        }

        fn map_host_extent(&mut self, _index: u32) -> io::Result<bool> {
            Ok(false)
        }

        fn retired(&mut self) -> u64 {
            0
        }

        fn free_now(&mut self) -> u64 {
            0
        }
    }

    /// **AMD's compute queue as the cut sees it, every `copy_now` recorded as the dispatches
    /// `AmdCompute::copy_now` submits** (`compute_dispatches` over AMD's resolve).
    struct RecordedCompute {
        resolve: AmdResolve,
        /// Every `copy_now` call, as the submissions `AmdCompute::copy_now` makes of it.
        calls: Vec<Vec<Vec<Dispatch>>>,
        waits: usize,
    }

    impl DeviceErrors for RecordedCompute {
        type Error = io::Error;

        fn pool_refusal(refusal: PoolRefusal) -> io::Error {
            pool_refusal_error(refusal)
        }

        fn is_ordinary_busy(error: &io::Error) -> bool {
            io_ordinary_busy(error)
        }

        fn torn(error: io::Error) -> io::Error {
            amd_torn(error)
        }
    }

    impl Resolve for RecordedCompute {
        fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
            self.resolve.pieces(arena, first, count)
        }

        fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
            self.resolve.resolve(place)
        }
    }

    impl ComputeOrder for RecordedCompute {
        fn quiesce(&mut self) -> io::Result<()> {
            self.waits += 1;
            Ok(())
        }

        fn in_flight(&self) -> InFlight {
            InFlight::default()
        }

        fn settle_copy_jobs(&mut self) -> io::Result<()> {
            Ok(())
        }

        /// `AmdCompute::copy_now`'s submissions: the dispatches cut at `HOST_TIER_COPIES_A_SUBMIT`.
        fn copy_now(&mut self, copies: &[CopyOp]) -> io::Result<()> {
            let dispatches = compute_dispatches(&self.resolve, copies)?;
            self.calls.push(
                dispatches
                    .chunks(HOST_TIER_COPIES_A_SUBMIT)
                    .map(<[Dispatch]>::to_vec)
                    .collect(),
            );
            Ok(())
        }

        fn send_row(&mut self, _table: RowTable, _at: usize, _bytes: &[u8]) -> io::Result<()> {
            Ok(())
        }
    }

    /// **A relocation's copies through the shared cut are today's dispatches, packet for packet, in
    /// one call** (ADR-0069 2b-4b-1; the one-call cut of 2026-11-22): the cut's default over
    /// `Paired<_, AmdCompute's copies>` makes **one** `copy_now` for every move, cut into submissions
    /// of `HOST_TIER_COPIES_A_SUBMIT` (256) dispatches as `AmdCompute::copy_now` cuts it, and the
    /// submissions laid end to end are exactly what `relocate_kv_from` submitted before the move, block
    /// after block, `copy_exact(va + to * b, va + from * b, b)` in every arena, keys before values;
    /// one wait before the first copy and one after the last (`finish_pending` + `wait_behind`, as
    /// the relocation's and the give-back's), the unmaps from the top down. A cut of 300 moves over four
    /// arenas (1,200 dispatches) is five submissions, 256 four times and 176. An arena of no bytes
    /// (none in a pool of extents) is the expansion's to leave out.
    ///
    /// **Mutation caught:** a call a move, a submission past 256 dispatches, a move's copies
    /// coalesced with the next or ordered arena by arena, an arena out of order, the source and the
    /// destination swapped, or a block resolved off its arena's address.
    #[test]
    fn relocation_copies_are_todays_dispatches() {
        // today's relocation of one block: every arena, keys first
        let today = |vas: &[u64], block_bytes: &[u64], one: &BlockMove| -> Vec<Dispatch> {
            vas.iter()
                .zip(block_bytes)
                .filter(|(_, bytes)| **bytes > 0)
                .map(|(va, bytes)| {
                    crate::kernels::stage::copy_exact(
                        va + u64::from(one.to) * bytes,
                        va + u64::from(one.from) * bytes,
                        usize::try_from(*bytes).unwrap_or(0),
                    )
                })
                .collect()
        };
        let small = [
            BlockMove { from: 40, to: 2 },
            BlockMove { from: 41, to: 3 },
            BlockMove { from: 60, to: 4 },
            BlockMove { from: 12, to: 5 },
        ];
        let many: Vec<BlockMove> = (0..300)
            .map(|at| BlockMove {
                from: 1_000 + at,
                to: at,
            })
            .collect();
        for (_, vas, block_bytes) in recorded() {
            let arenas_with_bytes = block_bytes.iter().filter(|bytes| **bytes > 0).count();
            for moves in [&small[..], &many[..]] {
                let mut arenas = LoggedArenas {
                    arenas: vas.len(),
                    log: Vec::new(),
                };
                let mut compute = RecordedCompute {
                    resolve: AmdResolve::new(&vas, &block_bytes),
                    calls: Vec::new(),
                    waits: 0,
                };
                let done = Paired::new(&mut arenas, &mut compute)
                    .cut_to(Cut {
                        backed: 16,
                        keep: 14,
                        moves,
                    })
                    .expect("the cut");
                assert_eq!(
                    done,
                    CutDone {
                        backed: 14,
                        given: 2
                    }
                );
                assert_eq!(compute.calls.len(), 1, "one call for the cut");
                assert_eq!(compute.waits, 2);
                assert_eq!(arenas.log, ["unmap 15", "unmap 14"]);
                let submissions = &compute.calls[0];
                let dispatches = moves.len() * arenas_with_bytes;
                assert_eq!(
                    submissions.iter().map(Vec::len).collect::<Vec<_>>(),
                    (0..dispatches.div_ceil(HOST_TIER_COPIES_A_SUBMIT))
                        .map(|at| (dispatches - at * HOST_TIER_COPIES_A_SUBMIT)
                            .min(HOST_TIER_COPIES_A_SUBMIT))
                        .collect::<Vec<_>>(),
                    "{} moves over {arenas_with_bytes} arenas cut at {HOST_TIER_COPIES_A_SUBMIT}",
                    moves.len()
                );
                let shared: Vec<&Dispatch> = submissions.iter().flatten().collect();
                let todays: Vec<Dispatch> = moves
                    .iter()
                    .flat_map(|one| today(&vas, &block_bytes, one))
                    .collect();
                assert_eq!(shared.len(), todays.len());
                for (at, (shared, today)) in shared.iter().zip(&todays).enumerate() {
                    assert_eq!(shared.program, today.program, "dispatch {at}");
                    assert_eq!(shared.workgroups, today.workgroups, "dispatch {at}");
                    assert_eq!(shared.barrier, today.barrier, "dispatch {at}");
                    assert_eq!(shared.arguments, today.arguments, "dispatch {at}");
                }
            }
        }
        // the 300 moves over four arenas: five submissions
        let (_, vas, block_bytes) = recorded().swap_remove(2);
        assert_eq!(block_bytes.len(), 4);
        let mut compute = RecordedCompute {
            resolve: AmdResolve::new(&vas, &block_bytes),
            calls: Vec::new(),
            waits: 0,
        };
        Paired::new(
            &mut LoggedArenas {
                arenas: vas.len(),
                log: Vec::new(),
            },
            &mut compute,
        )
        .cut_to(Cut {
            backed: 16,
            keep: 16,
            moves: &many,
        })
        .expect("the cut");
        assert_eq!(
            compute.calls[0].iter().map(Vec::len).collect::<Vec<_>>(),
            [256, 256, 256, 256, 176]
        );
    }

    /// **A record resolves at its slot, and an address finds its record** (ADR-0069 step 3, commit
    /// 2b): a strided records arena answers `base + slot * stride + offset`, a pages arena its
    /// slot's page plus the offset, and the place an address in either lies at resolves to that
    /// address again; an address outside every slot (past the last slot, between pages) finds none,
    /// and a block never names a record arena nor a record a block arena.
    ///
    /// **Mutation.** Take the slot past the last, or the offset from the arena's base instead of the
    /// slot's: this fails.
    #[test]
    fn a_record_resolves_at_its_slot_and_an_address_finds_its_record() {
        let pages: std::collections::BTreeMap<u32, (u64, u64)> =
            [(0, (0x7000_0000, 4096)), (3, (0x5000_0000, 8192))].into();
        let resolve = AmdResolve::new(&[0x1000], &[256])
            .with_records(
                STATE_RECORDS,
                RecordArena::Strided {
                    base: 0x10_0000,
                    stride: 0x1000,
                    slots: 4,
                },
            )
            .with_records(SNAPSHOT_PAGES, RecordArena::Pages(pages));
        let record = |arena, slot, offset| Loc::Record {
            arena,
            slot,
            offset,
        };
        assert_eq!(
            resolve.resolve(record(STATE_RECORDS, 2, 0x18)),
            Some(DeviceAddr(0x10_2018))
        );
        assert_eq!(
            resolve.resolve(record(SNAPSHOT_PAGES, 3, 16)),
            Some(DeviceAddr(0x5000_0010))
        );
        assert_eq!(resolve.resolve(record(SNAPSHOT_PAGES, 1, 0)), None);
        assert_eq!(resolve.resolve(record(ArenaId(0), 0, 0)), None);
        assert_eq!(
            resolve.resolve(Loc::Block {
                arena: STATE_RECORDS,
                block: 0,
                offset: 0
            }),
            None
        );
        for address in [0x10_0000, 0x10_2018, 0x10_3fff, 0x7000_0fff, 0x5000_1000] {
            let place = resolve.record_place_of(address).unwrap();
            assert_eq!(resolve.resolve(place), Some(DeviceAddr(address)));
        }
        assert_eq!(
            resolve.record_place_of(0x10_2018),
            Some(record(STATE_RECORDS, 2, 0x18))
        );
        assert_eq!(
            resolve.record_place_of(0x5000_1000),
            Some(record(SNAPSHOT_PAGES, 3, 0x1000))
        );
        for outside in [0x10_4000, 0xf_ffff, 0x7000_1000, 0x1000] {
            assert_eq!(resolve.record_place_of(outside), None, "{outside:#x}");
        }
    }

    /// **A copy names a place in an arena or is refused**: AMD resolves blocks of its arenas, never
    /// a record or a region (steps 4 and 3).
    #[test]
    fn a_copy_names_a_block_of_an_arena_or_is_refused() {
        let resolve = AmdResolve::new(&[0x1000], &[256]);
        let block = |block| Loc::Block {
            arena: ArenaId(0),
            block,
            offset: 8,
        };
        assert_eq!(
            resolve.resolve(block(3)),
            Some(DeviceAddr(0x1000 + 768 + 8))
        );
        assert_eq!(
            resolve.resolve(Loc::Block {
                arena: ArenaId(1),
                block: 0,
                offset: 0
            }),
            None
        );
        for place in [
            Loc::Record {
                arena: ArenaId(0),
                slot: 0,
                offset: 0,
            },
            Loc::Region {
                region: tenta_pool_runtime::HostRegionId(1),
                offset: 0,
            },
        ] {
            assert_eq!(resolve.resolve(place), None);
            let copy = CopyOp {
                dst: place,
                src: block(0),
                bytes: 256,
            };
            assert!(sdma_packets(&resolve, &[copy]).is_err());
            assert!(compute_dispatches(&resolve, &[copy]).is_err());
        }
        assert!(resolve.pieces(ArenaId(0), 0, 0).is_empty());
        assert!(
            AmdResolve::new(&[0x1000], &[0])
                .pieces(ArenaId(0), 0, 4)
                .is_empty()
        );
    }

    /// **Every pool refusal is the error AMD builds today, and the plugin answers it as it does
    /// today**: `PoolRoomShort` and `ImportRoomShort` the ordinary `BUSY` with their sentences,
    /// `PoolNeverHolds` `INVALID`, worded; the import's sentence is `import_room_short`'s and the
    /// landing's `split_import`'s (`plugin/resident.rs`).
    ///
    /// **Mutation caught:** a refusal answered under another payload, a kind changed, or a sentence
    /// reworded.
    #[test]
    fn every_pool_refusal_is_the_error_amd_builds_today() {
        use crate::plugin::AmdPluginRefusal;
        use crate::plugin::error::device_refusal;
        let detail =
            "pool_room_short: seat 2's step needs 3 blocks and the card and its store give \
                      1 now landing=0 bytes_short=4096"
                .to_owned();
        let room = pool_refusal_error(PoolRefusal::RoomShort {
            detail: detail.clone(),
            short: None,
            bytes_short: 4096,
        });
        // a shortfall carried changes nothing of AMD's error
        let carried = pool_refusal_error(PoolRefusal::RoomShort {
            detail: detail.clone(),
            short: Some(Short::Device),
            bytes_short: 4096,
        });
        assert_eq!(device_refusal(&carried), device_refusal(&room));
        assert_eq!(carried.to_string(), room.to_string());
        assert_eq!(room.kind(), io::ErrorKind::OutOfMemory);
        assert_eq!(
            device_refusal(&room),
            AmdPluginRefusal::PoolRoomShort(detail.clone())
        );
        assert!(
            io_ordinary_busy(&room),
            "a step's room short is the ordinary BUSY"
        );
        let never = pool_refusal_error(PoolRefusal::NeverHolds {
            detail: detail.clone(),
        });
        assert_eq!(
            device_refusal(&never),
            AmdPluginRefusal::CacheRefused(detail)
        );
        assert!(
            !io_ordinary_busy(&never),
            "a claim never held is the caller's"
        );
        // the manager's fault is its own refusal, not a claim never held and not a lost device
        let fault = pool_refusal_error(PoolRefusal::Fault {
            detail: "recut_jobs: 1 copy jobs".to_owned(),
        });
        assert_eq!(
            device_refusal(&fault),
            AmdPluginRefusal::PoolFault("recut_jobs: 1 copy jobs".to_owned())
        );
        assert!(!io_ordinary_busy(&fault));
        assert!(!io_ordinary_busy(&io::Error::other("a lost queue")));
        let import = pool_refusal_error(PoolRefusal::ImportShort {
            blocks: 14_080,
            bytes_short: 1 << 20,
        });
        let today = import_room_short(14_080, 1 << 20);
        assert_eq!(import.kind(), today.kind());
        assert_eq!(import.to_string(), today.to_string());
        assert_eq!(device_refusal(&import), device_refusal(&today));
        assert!(io_ordinary_busy(&import));
        let landing = pool_refusal_error(PoolRefusal::Landing {
            landing: 64,
            blocks: 900,
            bytes_short: 1 << 21,
        });
        let (landing_count, blocks) = (64, 900);
        assert_eq!(
            device_refusal(&landing),
            AmdPluginRefusal::ImportRoomShort(format!(
                "spill_landing: {landing_count} blocks of idle seats are moving to the host store \
                 for an image of {blocks} blocks bytes_short=2097152"
            ))
        );
    }

    /// **AMD's constants row is today's constants**, and its keep tail and free marks are the
    /// engine's `keep_tail_blocks` and `free_marks` arithmetic.
    #[test]
    fn amds_constants_row_is_todays_constants() {
        let constants = amd_pool_constants(256, None);
        assert_eq!(constants.extents.block_positions, 16);
        assert_eq!(constants.extents.extent_bytes, 32 << 20);
        assert_eq!(constants.extents.granule, 2 << 20);
        assert_eq!(constants.extents.page_bytes, 4096);
        assert_eq!(constants.extents.most_pieces, 16_384);
        assert_eq!(constants.extents.extents_in_p, 8);
        let spill = constants.spill.expect("AMD spills");
        assert_eq!(spill.spill_blocks, 64);
        assert_eq!(constants.copies_a_compute_submit, 256);
        assert_eq!(spill.step_spill_wait, Duration::from_millis(20));
        assert_eq!(spill.import_spill_wait, Duration::from_secs(10));
        assert_eq!(constants.log_prefix, "tenta-backend-amd");
        for pass in [1, 16, 17, 256, 2048] {
            let constants = amd_pool_constants(pass, None);
            let tail = pass.div_ceil(crate::kernels::chunk::KV_BLOCK_POSITIONS) + 1;
            assert_eq!(constants.keep_tail_blocks(), tail);
            assert_eq!(constants.free_marks(5), (tail + 5, 2 * (tail + 5)));
        }
    }

    #[cfg(target_os = "linux")]
    mod arenas {
        use super::super::*;
        use crate::memory::SharedRange;
        use crate::memory::retention::tests::{EINVAL, PAGE, ScriptedNativeCalls, owner};
        use crate::uapi::Entered;

        /// The card's calls on the scripted seam: a host map stands in for the store's registration
        /// (no `USERPTR` on the host), a trim is counted.
        struct Scripted<'s> {
            calls: &'s ScriptedNativeCalls,
            trims: usize,
        }

        impl SlotCalls for Scripted<'_> {
            fn map(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
                slots.map_through(
                    &mut self.calls.placement(),
                    &mut self.calls.retirement(),
                    &mut || u64::MAX,
                    slot,
                )
            }

            fn map_host(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
                self.map(slots, slot)
            }

            fn unmap(&mut self, slots: &mut SlotArena, slot: usize) -> io::Result<bool> {
                slots.unmap_through(&mut self.calls.retirement(), slot)
            }

            fn trim(&mut self, _slots: &mut SlotArena) {
                self.trims += 1;
            }

            fn free_now(&mut self) -> u64 {
                7
            }
        }

        const SLOTS: usize = 4;

        /// Two layers' key and value arenas of four extents of one granule each, in one range,
        /// drawing on a ledger of `p` granules.
        fn pool(p: u64) -> (Vec<CacheArena>, Vec<CacheArena>, PoolLedger, u64) {
            let granule = 2 * PAGE;
            let ledger = PoolLedger::alone(p * granule, granule);
            let range = SharedRange::reserve_through(&owner(), 4 * SLOTS as u64 * granule)
                .expect("one range");
            let arena = |index: u64| {
                let mut slots =
                    SlotArena::within(&range, index * SLOTS as u64 * granule, SLOTS, granule)
                        .expect("an arena");
                slots.draw_on(ledger.clone());
                CacheArena::Extents(slots)
            };
            let keys = vec![arena(0), arena(1)];
            let values = vec![arena(2), arena(3)];
            (keys, values, ledger, granule)
        }

        fn extents(host_extents: usize) -> KvExtents {
            KvExtents {
                extent_blocks: 2,
                slack_blocks: 0,
                extents: SLOTS - host_extents,
                pool_blocks: 2 * (SLOTS - host_extents),
                backed: 0,
                host_extents,
            }
        }

        fn mapped(arenas: &[CacheArena], slot: usize) -> Vec<bool> {
            arenas
                .iter()
                .map(|arena| arena.extents().expect("extents").is_mapped(slot))
                .collect()
        }

        /// **The manager's road over AMD's arenas** (what 2b-2 writes): map, give back where
        /// [`tenta_pool_runtime::ExtentRoom`] says so, give the extent back whole where the pool is
        /// short. `false` for a shortfall.
        fn back_extent<C: SlotCalls>(
            arenas: &mut AmdArenas<'_, C>,
            index: u32,
            give_back: &mut dyn FnMut() -> io::Result<()>,
        ) -> io::Result<bool> {
            let mut room = tenta_pool_runtime::ExtentRoom::default();
            loop {
                match room.after(arenas.map_extent(index)?) {
                    tenta_pool_runtime::ExtentStep::Done => return Ok(true),
                    tenta_pool_runtime::ExtentStep::GiveBack => give_back()?,
                    tenta_pool_runtime::ExtentStep::Short => {
                        arenas.unmap_extent(index)?;
                        return Ok(false);
                    }
                }
            }
        }

        /// **An arena short of the budget answers `NeedsRoom` and keeps what this call mapped; under
        /// the manager's rule it gets one give-back, and needing room again gives the extent back
        /// whole**, as `back_kv_extents` does: the ledger holds what the extents that stand hold,
        /// and room the records free lets the map resume.
        ///
        /// **Mutation caught:** the records given back twice in one arena or never, a short extent
        /// left half mapped, a held extent answered `Mapped`, an arena that needs room answered
        /// as mapped, or another refusal taken for a short pool.
        #[test]
        fn a_map_falls_short_like_back_kv_extents() {
            let calls = ScriptedNativeCalls::default();
            let (mut keys, mut values, ledger, granule) = pool(6);
            let mut arenas = AmdArenas::new(
                &mut keys,
                &mut values,
                Scripted {
                    calls: &calls,
                    trims: 0,
                },
                Some(&ledger),
                Some(extents(0)),
                true,
            );
            assert_eq!(arenas.map_extent(0).expect("mapped"), MapOutcome::Mapped);
            assert_eq!(arenas.map_extent(0).expect("held"), MapOutcome::WasMapped);
            // two granules left: the key arenas of extent 1 map, the first value arena needs room
            assert_eq!(
                arenas.map_extent(1).expect("answered"),
                MapOutcome::NeedsRoom {
                    arena: ArenaId(2),
                    short: Short::Device
                }
            );
            assert_eq!(
                mapped(arenas.keys, 1),
                [true, true],
                "the arenas before it keep theirs"
            );
            // asked again without room, the same arena needs room again and nothing more is taken
            assert_eq!(
                arenas.map_extent(1).expect("answered"),
                MapOutcome::NeedsRoom {
                    arena: ArenaId(2),
                    short: Short::Device
                }
            );
            assert_eq!(ledger.own_mapped(), 6 * granule);
            // under the manager's rule: one give-back, then the extent goes back whole
            let mut gave = 0;
            assert!(
                !back_extent(&mut arenas, 1, &mut || {
                    gave += 1;
                    Ok(())
                })
                .expect("answered")
            );
            assert_eq!(gave, 1);
            assert_eq!(ledger.own_mapped(), 4 * granule);
            assert_eq!(arenas.free_now(), 7);
            assert_eq!(arenas.retired(), 0);
            assert_eq!(arenas.calls.trims, 4, "every arena trimmed once");
            assert_eq!(mapped(&keys, 0), [true, true]);
            assert_eq!(mapped(&values, 0), [true, true]);
            assert_eq!(mapped(&keys, 1), [false, false]);
            assert_eq!(mapped(&values, 1), [false, false]);

            // records that free the room let the map resume: the first short arena's give-back
            // frees two granules, the next short arena gets its own give-back, which frees none
            let held = std::cell::Cell::new(ledger.request(2 * granule).ok());
            let mut arenas = AmdArenas::new(
                &mut keys,
                &mut values,
                Scripted {
                    calls: &calls,
                    trims: 0,
                },
                Some(&ledger),
                Some(extents(0)),
                true,
            );
            assert_eq!(ledger.free(), 0);
            let mut made = 0;
            let mut make_room = || {
                made += 1;
                if let Some(grant) = held.take() {
                    ledger.cancelled(grant);
                }
                Ok(())
            };
            assert!(!back_extent(&mut arenas, 1, &mut make_room).expect("answered"));
            assert_eq!(made, 2, "once in the first short arena, once in the next");

            // a refusal that is not the pool's is the device's error, no room asked
            calls.alloc([Entered::Failed { errno: EINVAL }]);
            let error = arenas.map_extent(2).expect_err("refused");
            assert_ne!(error.kind(), io::ErrorKind::OutOfMemory);
            assert!(!arenas.unmap_extent(3).expect("nothing to unmap"));
        }

        /// **A store extent maps in every arena or in none**, as `reserve_store` does: a refusal on
        /// one arena gives back the arenas this call mapped. Store extents count from the first
        /// past the card's (the 3090's ask, store ids from `StoreBase`), held to the index, not to
        /// the pool's stated store: the store is reserved before the pool states it, so store
        /// extent zero maps there, and an index past the arena is refused.
        ///
        /// **Mutation caught:** the arenas done left mapped after a refusal, a store extent counted
        /// from the card's first extent, or a store extent refused while the store is being reserved.
        #[test]
        fn a_store_extent_maps_in_every_arena_or_none() {
            let calls = ScriptedNativeCalls::default();
            let (mut keys, mut values, ledger, _) = pool(16);
            let mut arenas = AmdArenas::new(
                &mut keys,
                &mut values,
                Scripted {
                    calls: &calls,
                    trims: 0,
                },
                Some(&ledger),
                Some(extents(1)),
                false,
            );
            assert!(arenas.caps().host_extents);
            assert_eq!(arenas.caps().spill_road, Some(SpillRoad::Compute));
            assert!(!arenas.caps().arenas_move);
            assert!(
                tenta_pool_runtime::DeviceRow::new(arenas.caps(), amd_pool_constants(256, None))
                    .is_ok()
            );
            calls.alloc([
                Entered::Returned,
                Entered::Returned,
                Entered::Failed { errno: EINVAL },
            ]);
            // store extent 0 is the slot after the card's three
            assert!(arenas.map_host_extent(0).is_err());
            // the two arenas the refused call mapped went back
            assert_eq!(mapped(arenas.keys, 3), [false, false]);
            assert_eq!(mapped(arenas.values, 3), [false, false]);
            assert!(arenas.map_host_extent(0).expect("mapped"));
            let geometry = arenas.geometry();
            assert_eq!(geometry.len(), 4);
            assert_eq!(geometry[0].kind, ArenaKind::Key { layer: 0 });
            assert_eq!(geometry[3].kind, ArenaKind::Value { layer: 1 });
            assert_eq!((geometry[1].extents, geometry[1].host_extents), (3, 1));
            assert_eq!(geometry[2].block_bytes * 2, geometry[2].extent_bytes);
            assert_eq!(mapped(&keys, 3), [true, true]);
            assert_eq!(mapped(&values, 3), [true, true]);

            let (mut keys, mut values, ledger, _) = pool(16);
            let mut arenas = AmdArenas::new(
                &mut keys,
                &mut values,
                Scripted {
                    calls: &calls,
                    trims: 0,
                },
                Some(&ledger),
                Some(extents(0)),
                true,
            );
            assert_eq!(
                arenas
                    .map_host_extent(0)
                    .expect_err("past the range")
                    .kind(),
                io::ErrorKind::InvalidInput
            );
            assert_eq!(arenas.caps().spill_road, Some(SpillRoad::CopyQueueJobs));
            assert!(
                tenta_pool_runtime::DeviceRow::new(arenas.caps(), amd_pool_constants(256, None))
                    .is_ok()
            );

            // the store being reserved: three card extents, no store stated yet
            let (mut keys, mut values, ledger, _) = pool(16);
            let reserving = KvExtents {
                host_extents: 0,
                ..extents(1)
            };
            let mut arenas = AmdArenas::new(
                &mut keys,
                &mut values,
                Scripted {
                    calls: &calls,
                    trims: 0,
                },
                Some(&ledger),
                Some(reserving),
                true,
            );
            assert!(!arenas.caps().host_extents);
            assert!(arenas.map_host_extent(0).expect("a store extent"));
            assert_eq!(
                arenas
                    .map_host_extent(1)
                    .expect_err("past the range")
                    .kind(),
                io::ErrorKind::InvalidInput
            );
        }
    }

    // ---- slice 3a-1: the codec over `Resolve::pieces` is the old arithmetic (H7) ----------------

    /// An image piece as the old codec held it: `(image, device, bytes)`.
    type OldPiece = (usize, u64, usize);

    /// **`image_pieces` as main `a31aef344` computed it**, verbatim: `va + block * bytes`.
    fn old_image_pieces(
        layers: &[(u64, u64)],
        runs: &[(u32, usize)],
        (key_block, value_block): (usize, usize),
    ) -> (Vec<OldPiece>, usize) {
        let blocks: usize = runs.iter().map(|(_, count)| *count).sum();
        let bytes = (key_block + value_block) * blocks * layers.len();
        let layer_bytes = (key_block + value_block) * blocks;
        let mut pieces = Vec::new();
        for (layer, (key_va, value_va)) in layers.iter().enumerate() {
            let streams = [
                (*key_va, key_block, 0),
                (*value_va, value_block, key_block * blocks),
            ];
            for (va, block_bytes, stream) in streams {
                let mut index = 0;
                for (first, count) in runs {
                    pieces.push((
                        layer * layer_bytes + stream + index * block_bytes,
                        va + u64::from(*first) * block_bytes as u64,
                        count * block_bytes,
                    ));
                    index += count;
                }
            }
        }
        (pieces, bytes)
    }

    /// **`span_copies` as main `a31aef344` built its packets**, verbatim (the spans `(address,
    /// bytes)`, the cut [`COPY_BYTES_MOST`]).
    /// **Spans at old host addresses as regions**: each `(address, bytes)` a region of its own,
    /// numbered from one, which the card maps at that address.
    fn region_spans(
        addresses: &[(u64, usize)],
    ) -> (
        Vec<tenta_pool_runtime::transfer::HostSpan>,
        crate::kernels::transfer::CardRegions,
    ) {
        let spans = addresses
            .iter()
            .enumerate()
            .map(
                |(index, (_, bytes))| tenta_pool_runtime::transfer::HostSpan {
                    region: tenta_pool_runtime::HostRegionId(index as u64 + 1),
                    offset: 0,
                    bytes: *bytes,
                },
            )
            .collect();
        let regions = addresses
            .iter()
            .enumerate()
            .map(|(index, (address, bytes))| (index as u64 + 1, (*address, *bytes as u64)))
            .collect();
        (spans, regions)
    }

    fn old_span_copies(
        pieces: &[OldPiece],
        spans: &[(u64, usize)],
        out: bool,
    ) -> Vec<[u32; COPY_DWORDS]> {
        let mut copies = Vec::new();
        let (mut index, mut span_start) = (0_usize, 0_usize);
        for (image, device, bytes) in pieces {
            let end = image + bytes;
            let mut at = *image;
            while at < end {
                while let Some(span) = spans.get(index)
                    && span_start + span.1 <= at
                {
                    span_start += span.1;
                    index += 1;
                }
                let span = spans[index];
                let length = (end.min(span_start + span.1) - at).min(COPY_BYTES_MOST);
                let card = device + (at - image) as u64;
                let host = span.0 + (at - span_start) as u64;
                copies.push(if out {
                    copy_linear(host, card, length).unwrap()
                } else {
                    copy_linear(card, host, length).unwrap()
                });
                at += length;
            }
        }
        copies
    }

    /// **The codec over `Resolve::pieces` lays every image AMD laid, and cuts the same packets**
    /// (slice 3a-1, the note's H7): for block sizes of the served caches (FP8 16,640 B, f16 16 KiB and
    /// 32 KiB, a dense engine's unequal keys and values), with extents of several sizes cut as the
    /// pool cuts them (`extent_blocks_of` at 64 KiB, 1 MiB, 4 MiB and 32 MiB of the widest arena, a
    /// few blocks to thousands), block lists that cross extent edges, leave gaps, and name store ids past the card's extents, the new pieces are the old
    /// arithmetic's, over the resolve the codec builds from the layers and over the one the pool
    /// device declares from its extents (`slot_bytes / extent_blocks`), which answers the same bytes
    /// a block; then every packet of an export's and an import's span copies over uneven spans, and
    /// of a copy longer than [`COPY_BYTES_MOST`], is the old packet in order and each 1,024-copy
    /// batch the old submission, every copy's places resolved as the queue resolves them at submit
    /// (the pool device's resolve and the card's regions).
    ///
    /// **Mutation.** Give `image_resolve` the value arenas' bytes for the keys, or give the card a
    /// batch cap (`CARD_MAX_BATCH_BYTES` of 1 MiB): this fails (both run).
    #[test]
    fn the_codec_over_amd_resolve_is_the_old_arithmetic_packet_for_packet() {
        use crate::kernels::schedule::kv_budget::KV_EXTENT_BYTES;
        use crate::kernels::transfer::{
            CopyDirection, ImagePiece, batch_packets, block_runs, copy_packet, image_pieces,
            image_resolve, span_copies,
        };
        use tenta_cache::kv_extents::extent_blocks_of;
        let mut checked = (0_usize, 0_usize);
        // every block size at several extent sizes, small ones included: the widest arena's bytes of
        // an extent, its blocks whole pages as the cut makes them
        let sizes = [
            (16_640_usize, 16_640_usize),
            (16_384, 16_384),
            (32_768, 32_768),
            (8_192, 16_384),
        ];
        let extents = [64_u64 << 10, 1 << 20, 4 << 20, KV_EXTENT_BYTES];
        let mut seen_extents = std::collections::BTreeSet::new();
        for (key, value, widest) in sizes
            .iter()
            .flat_map(|(key, value)| extents.iter().map(move |widest| (*key, *value, *widest)))
        {
            let block = [key as u64, value as u64];
            let per_extent = extent_blocks_of(&AMD_EXTENTS, &block, widest);
            seen_extents.insert(per_extent);
            let per = per_extent as u32;
            let card_extents = 5_u32;
            let card_blocks = card_extents * per;
            let layers: Vec<(u64, u64)> = (0..3_u64)
                .map(|layer| {
                    (
                        0x10_0000_0000 + (layer << 36),
                        0x40_0000_0000 + (layer << 36),
                    )
                })
                .collect();
            // the pool device's resolve: each arena's extent `per_extent` blocks, its block bytes read
            // back as `ScheduleEngine::kv_block_layout` reads them
            let vas: Vec<u64> = layers
                .iter()
                .map(|l| l.0)
                .chain(layers.iter().map(|l| l.1))
                .collect();
            let declared: Vec<u64> = std::iter::repeat_n(key as u64, 3)
                .chain(std::iter::repeat_n(value as u64, 3))
                .map(|bytes| (per_extent as u64 * bytes) / per_extent as u64)
                .collect();
            // an arena's extent is whole pages, so its slot divides into whole blocks: the layout's
            // block bytes are the geometry's whatever the extent's size
            assert!(
                block
                    .iter()
                    .all(|bytes| (per_extent as u64 * bytes).is_multiple_of(4_096))
            );
            assert_eq!(declared[0], key as u64);
            let pool_resolve = AmdResolve::new(&vas, &declared);
            let lists: Vec<Vec<u32>> = vec![
                // across extent edges
                (per.saturating_sub(3)..per + 3)
                    .chain(2 * per - 1..2 * per + 1)
                    .collect(),
                // gaps
                vec![0, 2, 4, per, 3 * per + 1, 4 * per - 1],
                // the card's last blocks and store ids past its extents
                (card_blocks - 2..card_blocks + 4)
                    .chain(card_blocks + per + 5..card_blocks + per + 10)
                    .collect(),
                // fragmented: single blocks, reversed, card and store, past one batch of copies
                (0..300_u32)
                    .rev()
                    .map(|at| at * 3 % (card_blocks + 2 * per))
                    .chain(card_blocks + 7..card_blocks + 200)
                    .collect(),
            ];
            for list in &lists {
                let runs = block_runs(list);
                let (old, old_bytes) = old_image_pieces(&layers, &runs, (key, value));
                let (new, bytes) = image_pieces(&layers, &runs, (key, value)).unwrap();
                // a piece's place where a resolve puts it: the codec's own and the pool device's
                // put every one at the old address
                let (codec_resolve, arenas) = image_resolve(&layers, (key, value));
                let flat = |pieces: &[ImagePiece], resolve: &AmdResolve| -> Vec<OldPiece> {
                    pieces
                        .iter()
                        .map(|piece| {
                            (
                                piece.image,
                                resolve.resolve(piece.place).unwrap().0,
                                piece.bytes,
                            )
                        })
                        .collect()
                };
                assert_eq!(bytes, old_bytes);
                assert_eq!(flat(&new, &codec_resolve), old, "{key}/{value} {list:?}");
                assert_eq!(flat(&new, &pool_resolve), old, "{key}/{value} {list:?}");
                // the pool device's resolve answers the same pieces
                let (declared_pieces, _) = tenta_pool_runtime::transfer::image_pieces(
                    &pool_resolve,
                    &arenas,
                    &runs,
                    (key, value),
                )
                .unwrap();
                assert_eq!(declared_pieces, new);
                // uneven spans at unrelated addresses, the last one the rest
                let lengths = [4_096_usize, 0, 3 * 4_096, 777 * 16];
                // each span a region of its own, which this card maps at the old address
                let mut addresses: Vec<(u64, usize)> = lengths
                    .iter()
                    .enumerate()
                    .map(|(index, bytes)| (0x7000_0000_0000 + (index as u64) * (1 << 32), *bytes))
                    .collect();
                addresses.push((0x7f00_0000_1000, bytes - lengths.iter().sum::<usize>()));
                let (spans, regions) = region_spans(&addresses);
                for direction in [CopyDirection::Out, CopyDirection::In] {
                    let copies =
                        span_copies(&new, &spans, direction, &pool_resolve, &regions).unwrap();
                    let packets =
                        old_span_copies(&old, &addresses, direction == CopyDirection::Out);
                    let again: Vec<[u32; COPY_DWORDS]> = copies
                        .iter()
                        .map(|copy| copy_packet(copy, &pool_resolve, &regions).unwrap())
                        .collect();
                    assert_eq!(again, packets, "{key}/{value} {direction:?}");
                    for (batch, old) in copies
                        .chunks(COPIES_A_SUBMISSION)
                        .zip(packets.chunks(COPIES_A_SUBMISSION))
                    {
                        let old: Vec<u32> = old.iter().flatten().copied().collect();
                        assert_eq!(batch_packets(batch, &pool_resolve, &regions).unwrap(), old);
                    }
                    checked.0 += packets.len();
                    checked.1 = checked.1.max(packets.len());
                }
            }
        }
        assert!(
            seen_extents.len() >= 6 && seen_extents.first().is_some_and(|least| *least <= 4),
            "extents of several sizes, small ones included: {seen_extents:?}"
        );
        eprintln!("extents of {seen_extents:?} blocks");
        assert!(
            checked.1 > COPIES_A_SUBMISSION,
            "a part of more than one batch"
        );
        // a copy longer than the queue's most is cut at 1 GiB, as before
        let long = (2 * COPY_BYTES_MOST + 12_288, 0x5_0000_0000_u64);
        let old = [(0_usize, long.1, long.0)];
        let piece = [ImagePiece {
            image: 0,
            place: Loc::Block {
                arena: ArenaId(0),
                block: 0,
                offset: 0,
            },
            bytes: long.0,
        }];
        let (span, regions) = region_spans(&[(0x7200_0000_0000, long.0)]);
        let resolve = AmdResolve::new(&[long.1], &[4_096]);
        let copies = span_copies(&piece, &span, CopyDirection::Out, &resolve, &regions).unwrap();
        let again: Vec<[u32; COPY_DWORDS]> = copies
            .iter()
            .map(|copy| copy_packet(copy, &resolve, &regions).unwrap())
            .collect();
        assert_eq!(
            again,
            old_span_copies(&old, &[(0x7200_0000_0000, long.0)], true)
        );
        assert_eq!(copies.len(), 3);
        eprintln!(
            "codec packets checked against the old arithmetic: {}",
            checked.0 + 3
        );
    }
}
