// =============================================================================
// File: pool_device.rs
// Description: NVIDIA's implementation of the shared pool manager's device traits (ADR-0069 step 2b-1, beside AMD's): the
//              pools' extents over the growable buffers, where a block lies (a pool's block or a store chunk's piece), the
//              compute stream's quiesce, copies and table rows, the pool constants row and the pool refusals as NVIDIA's;
//              and the pure plans a tensor group's spill copies issue from. A compaction's copies go through its cut
//              (`PoolCut`, slice 4b-1N), one card's spills through the shared room road (ADR-0069 N1).
// Example: let device = engine.pool_device(InFlight::default()); device.map_extent(0)?;
// =============================================================================
#![allow(dead_code)]
// the views the shared manager's roads do not ask yet (the constants row, a host region) stay declared

//! **What this is.** `tenta-pool-runtime` declares what a device gives the shared seat and key/value pool manager
//! (ADR-0069, `evidence/TF-P02-104/adr0069-step2b1-traits-20261119.md`). This file is NVIDIA's answer, each call the one
//! NVIDIA's pool code makes today:
//!
//! | Trait call | Today's call |
//! |---|---|
//! | `PoolArena::map_extents` (and `map_extent`, one extent) | `map_pool_for`'s loop: one `GrowableBuffer::map_beside` a pool over the whole range, each pool's unmapped granules held to the card's free memory first (`POOL_FULL` today, `NeedsRoom` here: `Short::Ledger` with the ledger's shortfall where the one budget refused, `Short::Device` where the card did); a refused range is asked again shorter until the most extents every pool takes are held (`most_extents_held`), so a short backing keeps what the card took; the mapped frontier moved as `map_pool_for` moves it |
//! | `PoolArena::unmap_extent` | `GrowableBuffer::unmap` of the extent on every pool (each unmap waits the card's context first), the frontier lowered to the extent |
//! | `PoolArena::map_host_extent` | nothing: the store is reserved whole at start (`Ok(false)`) |
//! | `PoolArena::free_now` | `Card::free_memory` |
//! | `Resolve` | a pool's block at `base + block * block_bytes`; a store slot in its `[layer][side][slot]` chunk, a lane's slot past the sides' (`StoreLayout::pieces`) |
//! | `ComputeOrder` | `Card::synchronize` (the context: the compute stream, the KV ring's copy stream, every lane's stream, a chained step); `read_async`/`write_async`/`copy_to_async` on the compute stream; `write_table_row` (`set_table_row` less its map: the manager maps extents itself) |
//!
//! **An extent is a pool's growable extent** (`GrowableBuffer::extent_bytes`: the granules of `TRIM_BLOCKS` blocks, 8 MiB
//! of the 27B's f16 pools): no mapped run crosses one, so an extent unmapped whole gives every run in it back, which an
//! extent of one granule inside a run of several would not (the correction of the trait shape's §6.2 item 1). An extent
//! counts the whole blocks that fit in it ([`pool_extent`]): where its bytes hold no whole number of blocks (an E4M3
//! pool's 16,896-byte blocks in 6 MiB) a block may cross a granule or an extent edge inside the backed bytes, never the
//! frontier, and an arena is reserved as whole extents. A fixed pool (outside the one budget) is not backed in extents.
//! `HostRegions` and group 44's `CopyQueue` are not implemented here: they are group 44's device side
//! (`engine::copy_queue`). The spill roads' queue is the card's one job table and its copy queue, lent per call
//! ([`NvidiaPoolDevice::with_jobs`]): an engine that streams a host store spills as jobs on it
//! (`SpillRoad::CopyQueueJobs`), every other spills nothing.
//!
//! **Arena order** is NVIDIA's: every attention layer's keys, then its values (`[L0K, L0V, L1K, ...]`, the order of the
//! pool maps and of a transfer image), so arena `2l + s` is layer `l`'s side `s`.

use super::kv_stream::StoreLayout;
use super::{Engine, EngineError, Mixer};
use crate::driver::{Card, DeviceBuffer, DriverError, GrowableBuffer, PinnedBuffer, Stream};
use crate::plugin::error::{NvidiaRefusal, NvidiaResult};
use tenta_cache::device_ledger::Account;
use tenta_device::plugin::refusal::RefusalClass;
use tenta_pool_runtime::move_runs;
use tenta_pool_runtime::{
    ArenaGeometry, ArenaId, ArenaKind, ComputeOrder, CopyOp, DeviceAddr, DeviceCaps, DeviceErrors,
    ExtentsMapped, InFlight, Loc, MapOutcome, PoolArena, PoolConstants, PoolCut, PoolRefusal,
    RelocationRule, Resolve, RowTable, Short, SpillConstants, SpillRoad, StoreBase, StoreGeometry,
    StoreOrder, UnmapCredit,
};

/// **What NVIDIA's pool logs start with**: scripts read the lines by it.
pub(crate) const LOG_PREFIX: &str = "tenta-backend-nvidia";

/// **A pool refusal as NVIDIA's**: the room short now (a step, an import, a landing) is the ordinary `BUSY`, a claim the pool
/// can never hold `INVALID`, each with the manager's sentence.
pub(crate) fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
    match refusal {
        PoolRefusal::NeverHolds { .. } => NvidiaRefusal::PoolNeverHolds(refusal.to_string()),
        // the manager's own fault, by name (never answered here: NVIDIA's arenas never move)
        PoolRefusal::Fault { .. } => NvidiaRefusal::NotComputed(refusal.to_string()),
        PoolRefusal::RoomShort { .. }
        | PoolRefusal::ImportShort { .. }
        | PoolRefusal::Landing { .. } => NvidiaRefusal::PoolShort {
            bytes_short: refusal.bytes_short(),
            sentence: refusal.to_string(),
        },
        // the block table's own, as the seat pool answers it (`plugin::seats`)
        PoolRefusal::Table(tenta_cache::CapacityRefusal::PoolExhausted { .. }) => {
            NvidiaRefusal::OutOfDeviceMemory
        }
        PoolRefusal::Table(_) => NvidiaRefusal::TooLarge,
    }
}

/// Whether `refusal` is the ordinary `BUSY` (done with no effect): the step-1 refusal layer's class.
pub(crate) const fn ordinary_busy(refusal: &NvidiaRefusal) -> bool {
    matches!(refusal.refusal_class(), RefusalClass::Busy)
}

/// **A pool cut that failed after the block table moved** (`DeviceErrors::torn`, ADR-0069 2b-4b-1):
/// the card's lost class, a driver call named `pool-cut` (a driver's own refusal kept as it is), so
/// a refused copy after the table moved fences the model (`compact_below`'s rule).
pub(crate) fn torn(refusal: NvidiaRefusal) -> NvidiaRefusal {
    match refusal {
        driver @ NvidiaRefusal::Driver { .. } => driver,
        _ => NvidiaRefusal::Driver {
            call: "pool-cut",
            code: -1,
        },
    }
}

// ---- the plans today's copies issue from ----------------------------------------------------------------------------

/// **One copy of a spill** (`Engine::spill_blocks`): layer `layer`'s side `side`, `bytes` from byte `pool_offset` of its
/// pool into store chunk `chunk` (`None`: the spare slot's buffer) at byte `chunk_offset`, the piece's first store slot
/// `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SpillPiece {
    pub layer: usize,
    pub side: usize,
    pub pool_offset: usize,
    pub chunk: Option<usize>,
    pub chunk_offset: usize,
    pub bytes: usize,
    pub slot: usize,
}

/// **The copies of a spill of `moves`** (`(card, store)` block ids, the store's from `resident`) over `layers` attention
/// layers of `one` bytes a block a side, in the order `Engine::spill_blocks` queues them: layer by layer, run by run (the
/// shared `move_runs`), keys then values, each run cut at the store's chunk boundaries.
pub(crate) fn spill_pieces(
    moves: &[(u32, u32)],
    layers: usize,
    resident: u32,
    layout: StoreLayout,
    one: usize,
) -> Vec<SpillPiece> {
    let runs = move_runs(moves);
    let mut pieces = Vec::new();
    for layer in 0..layers {
        for &(card, store, count) in &runs {
            let slot = (store - resident) as usize;
            for side in 0..2 {
                for piece in layout.pieces(layer * 2 + side, slot, count as usize) {
                    pieces.push(SpillPiece {
                        layer,
                        side,
                        pool_offset: card as usize * one + piece.first * one,
                        chunk: piece.chunk,
                        chunk_offset: piece.offset,
                        bytes: piece.length * one,
                        slot: slot + piece.first,
                    });
                }
            }
        }
    }
    pieces
}

/// **The copies of a compaction in one pool as the engine made them before the shared cut** (`(from byte, to byte,
/// bytes)`: one block a move, in move order): the definition the cut's expansion is held to
/// (`a_compaction_expands_to_todays_bytes_over_the_same_ranges`). A compaction's sources lie at or past its target and its
/// targets below it, so no copy overlaps another.
#[cfg(test)]
pub(crate) fn block_move_pieces(moves: &[(u32, u32)], one: usize) -> Vec<(usize, usize, usize)> {
    moves
        .iter()
        .map(|&(from, to)| (from as usize * one, to as usize * one, one))
        .collect()
}

// ---- where a block lies ---------------------------------------------------------------------------------------------

/// **Where NVIDIA's blocks lie**: every pool's base (arena `2l + s`), a block's bytes in a pool, the first store id, and
/// the host store's layout and registered chunks. A store chunk's address is the host pointer of its pinned pages:
/// `cuMemHostRegister` maps registered pages at the same address on the device (unified addressing), so a copy names
/// them by it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct NvidiaResolve {
    pub pools: Vec<u64>,
    pub block_bytes: u64,
    /// **Each pool arena's bytes a block**, where the arenas' blocks are not all [`Self::block_bytes`] (the `Stream` engine's
    /// indexer lanes beside its key and value pools); empty where every arena's block is [`Self::block_bytes`].
    pub arena_block_bytes: Vec<u64>,
    pub resident: u32,
    pub store: Option<StoreSpots>,
    /// The snapshot pages a transfer may name ([`SNAPSHOT_PAGES`]); none but where a word that moves pages lists them.
    pub pages: Vec<PageSpot>,
    /// The card blocks every pool maps now (the mapped frontier of a growable pool; a fixed pool's every card block).
    pub mapped: u32,
    /// **The key/value disk tier's ids**, where the pool has one below its store: a run of them is one piece at its
    /// file range in the tier's space (`pieces_over_disk`), so a sink's and a rise's touches order the slots on the card's
    /// one job table as the tier's queue resolves them; no address of that space is a place the card holds.
    pub disk: Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>>,
}

/// **The records arena NVIDIA's snapshot pages are named in** (`Loc::Record { arena: SNAPSHOT_PAGES, slot, offset }`, the
/// AMD coordinator's answer to the group 44 note's question 8): one arena of NVIDIA's own numbering, past every pool arena
/// (`2l + s` of at most a few hundred layers), so ADR-0069 step 4's records adopt it without a rename. A record's slot is
/// its page's id; its bytes are one piece.
pub(crate) const SNAPSHOT_PAGES: ArenaId = ArenaId(1 << 30);

/// **One snapshot page a copy may name**: its slot in [`SNAPSHOT_PAGES`], the address the card reads it at (a card
/// record's device address, or the host address of page-locked pages, the same on the card under unified addressing) and
/// its bytes. A page in ordinary host memory is never one: it is no copy's source.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PageSpot {
    pub slot: u32,
    pub address: u64,
    pub bytes: u64,
}

/// **The host store's places**: its layout, and the address and bytes of every registered chunk.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StoreSpots {
    pub layout: StoreLayout,
    pub chunks: Vec<u64>,
    pub chunk_bytes: Vec<u64>,
}

/// **Where a place lies**: a byte of a pool (arena `2l + s`), or a byte of a registered store chunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Located {
    Pool { arena: usize, at: u64 },
    Store { chunk: usize, at: u64 },
}

impl NvidiaResolve {
    /// **The bytes one card block takes in pool arena `arena`** ([`Self::arena_block_bytes`], else [`Self::block_bytes`]).
    pub(crate) fn block_of(&self, arena: usize) -> u64 {
        self.arena_block_bytes
            .get(arena)
            .copied()
            .unwrap_or(self.block_bytes)
    }

    /// **Where `place` lies**: a byte of a card block in its pool, or of a store slot in its registered chunk; `None` for a
    /// record, a region, an arena past the pools, a slot past the store or in a chunk not registered.
    pub(crate) fn locate(&self, place: Loc) -> Option<Located> {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return None;
        };
        let index = arena.0 as usize;
        self.pools.get(index)?;
        let bytes = if block >= self.resident {
            self.store.as_ref()?.layout.arena_bytes(index) as u64
        } else {
            self.block_of(index)
        }
        .max(1);
        let at = block.checked_add(u32::try_from(offset / bytes).ok()?)?;
        let within = offset % bytes;
        if at < self.resident {
            return Some(Located::Pool {
                arena: index,
                at: u64::from(at) * bytes + within,
            });
        }
        let store = self.store.as_ref()?;
        let piece = store
            .layout
            .pieces(index, (at - self.resident) as usize, 1)
            .next()?;
        let chunk = piece.chunk?;
        store.chunks.get(chunk)?;
        Some(Located::Store {
            chunk,
            at: piece.offset as u64 + within,
        })
    }

    /// **Whether `bytes` at `address` lie wholly inside one place this card holds**: a pool's mapped card blocks (below
    /// [`Self::mapped`]), a registered store chunk or a listed snapshot page. What every address a transfer copies is
    /// held to.
    pub(crate) fn holds(&self, address: u64, bytes: u64) -> bool {
        let Some(end) = address.checked_add(bytes) else {
            return false;
        };
        let inside = |base: u64, length: u64| address >= base && end <= base.saturating_add(length);
        let card = u64::from(self.mapped.min(self.resident));
        self.pools
            .iter()
            .enumerate()
            .any(|(arena, &base)| inside(base, card * self.block_of(arena)))
            || self.store.as_ref().is_some_and(|store| {
                store
                    .chunks
                    .iter()
                    .zip(&store.chunk_bytes)
                    .any(|(&base, &length)| inside(base, length))
            })
            || self
                .pages
                .iter()
                .any(|page| inside(page.address, page.bytes))
    }

    /// The address of a located place.
    fn address(&self, located: Located) -> Option<DeviceAddr> {
        match located {
            Located::Pool { arena, at } => self.pools.get(arena).map(|base| DeviceAddr(base + at)),
            Located::Store { chunk, at } => self
                .store
                .as_ref()?
                .chunks
                .get(chunk)
                .map(|base| DeviceAddr(base + at)),
        }
    }
}

impl Resolve for NvidiaResolve {
    /// A run of card blocks is one piece of its pool; a run of store slots is cut at the store's chunk boundaries, each slot
    /// its arena's bytes in the store (a lane's past the sides, [`StoreLayout::arena_bytes`], the bytes of its card block);
    /// a run across the card's last block, past the store, or into a chunk not registered is no place (empty): the
    /// device's spill road registers the store through a spill's top slot before it plans the copies, as `spill_blocks`
    /// does.
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        if let Some(disk) = self.disk.as_deref() {
            return tenta_pool_runtime::host_copy::pieces_over_disk(
                disk,
                &Self {
                    disk: None,
                    ..self.clone()
                },
                arena,
                first,
                count,
            );
        }
        let Some(&base) = self.pools.get(arena.0 as usize) else {
            return Vec::new();
        };
        let Some(end) = first.checked_add(count).filter(|_| count > 0) else {
            return Vec::new();
        };
        if end <= self.resident {
            let block = self.block_of(arena.0 as usize);
            return vec![(
                DeviceAddr(base + u64::from(first) * block),
                u64::from(count) * block,
            )];
        }
        let Some(store) = self.store.as_ref().filter(|_| first >= self.resident) else {
            return Vec::new();
        };
        let block = store.layout.arena_bytes(arena.0 as usize) as u64;
        let mut pieces = Vec::new();
        for piece in store.layout.pieces(
            arena.0 as usize,
            (first - self.resident) as usize,
            count as usize,
        ) {
            let Some(&chunk) = piece.chunk.and_then(|chunk| store.chunks.get(chunk)) else {
                return Vec::new();
            };
            pieces.push((
                DeviceAddr(chunk + piece.offset as u64),
                piece.length as u64 * block,
            ));
        }
        pieces
    }

    /// A block through [`NvidiaResolve::locate`]; a snapshot page's byte, `offset` into the page [`SNAPSHOT_PAGES`]
    /// lists under `slot`, at the page's address.
    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        if let Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot,
            offset,
        } = place
        {
            let page = self.pages.iter().find(|page| page.slot == slot)?;
            return (offset < page.bytes).then(|| DeviceAddr(page.address + offset));
        }
        if let Some(disk) = self.disk.as_deref()
            && let Loc::Block { block, .. } = place
            && disk.slot_of(block).is_some()
        {
            return tenta_pool_runtime::host_copy::resolve_over_disk(disk, self, place);
        }
        self.address(self.locate(place)?)
    }
}

// ---- the device over one card's engine ------------------------------------------------------------------------------

/// **One card's engine as the pool manager's device** (one model, one card): its pools, its store and its compute stream.
/// `in_flight` is read when the view is made (the plugin's verify and chained steps); `resolve`, where its blocks lie, is
/// read once then and again only where a store chunk is registered (a compaction resolves every move of every arena).
pub(crate) struct NvidiaPoolDevice<'a, E: PoolEngine + ?Sized = Engine> {
    engine: &'a mut E,
    in_flight: InFlight,
    resolve: NvidiaResolve,
}

/// **A card of a tensor group beside the first one** ([`PoolEngine::following_cards`]): its pools in the first card's arena
/// order, each of the same bytes, and the stream that its blocks are moved on.
pub(crate) struct FollowingCard {
    pub card: std::sync::Arc<Card>,
    pub maps: Vec<GrowableBuffer>,
    pub stream: Stream,
}

/// **What the pool device reads its engine through** (ADR-0069: one device for every NVIDIA engine whose pool is backed in
/// growable extents, the hybrid [`Engine`] and the dense `DenseEngine`): the pools' growable buffers (every attention
/// layer's keys, then its values, the arenas' order), the true bytes of one block of one pool, the card's blocks and the
/// mapped frontier, whether the pool is growable at all, the card, the compute stream, a table row's blocks and its write
/// (the manager maps the extents a row names itself), the attention pools and whether a scratch block follows the card's
/// blocks (the hybrid's padded graph rows write one; the dense engine has a decode graph a row count and none). The host
/// store is the hybrid's alone: its methods answer none by default.
pub(crate) trait PoolEngine {
    /// **The other cards of a tensor group whose cards hold the same blocks**: what the first card's pools back, give back
    /// and move, these do too, or none of them does. The pool manager counts the first card's bytes alone.
    fn following_cards(&self) -> &[FollowingCard] {
        &[]
    }
    /// The same, to map and unmap.
    fn following_cards_mut(&mut self) -> &mut [FollowingCard] {
        &mut []
    }
    /// The pools' growable buffers, arena order (empty for a fixed pool).
    fn pool_maps(&self) -> &[GrowableBuffer];
    /// The same, to map and unmap.
    fn pool_maps_mut(&mut self) -> &mut [GrowableBuffer];
    /// **The bytes one block takes in one pool**, the kernels' own (never a reservation over the block count): the first
    /// arena's, whose growable extent counts the extent's blocks ([`extent_blocks_for`]).
    fn pool_block_size(&self) -> usize;
    /// **The bytes one block takes in arena `arena`** (arena order): [`Self::pool_block_size`] for every arena of an engine
    /// whose arenas' blocks are one size (the hybrid and the dense engine); the `Stream` engine's indexer lanes take fewer.
    /// Every range the device maps, gives back, resolves or copies in an arena is its blocks times this.
    fn arena_block_size(&self, arena: usize) -> usize {
        let _ = arena;
        self.pool_block_size()
    }
    /// **Every arena's buffer, arena order** (one a growable map of [`Self::pool_maps`] in the one-budget mode): the
    /// attention pools' keys then values a layer ([`Self::kv_pools`]) unless the engine holds arenas past them.
    fn arena_buffers(&self) -> Vec<&DeviceBuffer> {
        self.kv_pools().into_iter().flatten().collect()
    }
    /// The blocks the card's pool holds (the table hands out at most these).
    fn card_pool_blocks(&self) -> usize;
    /// The blocks mapped now from the pool's start.
    fn pool_frontier(&self) -> usize;
    /// Sets the mapped frontier.
    fn set_pool_frontier(&mut self, blocks: usize);
    /// Whether the pool is growable (the one-budget mode): its frontier is what is mapped; otherwise all of it is.
    fn maps_its_pool(&self) -> bool;
    /// The card.
    fn pool_card(&self) -> &Card;
    /// The compute stream the copies are queued on.
    fn pool_stream(&self) -> &Stream;
    /// **The card's transfer jobs beside the compute stream**, borrowed apart (disjoint fields): the spill road's job
    /// queue is built from both for each call.
    fn transfer_parts(&mut self) -> (&mut super::transfer::TransferJobs, &Stream);
    /// The blocks a table row holds.
    fn row_blocks(&self) -> usize;
    /// **Writes seat `seat`'s table row** with no map of its own.
    ///
    /// # Errors
    /// A row outside the table's limits.
    fn write_row(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError>;
    /// The attention layers' pools, keys then values a layer.
    fn kv_pools(&self) -> Vec<[&DeviceBuffer; 2]>;
    /// Whether a scratch block (a padded graph row's) follows the card's blocks, mapped at the cut and never given back.
    fn holds_scratch_block(&self) -> bool;
    /// Where the host store's chunks lie, `None` for an engine that streams no store.
    fn pool_store_spots(&self) -> Option<StoreSpots>;
    /// Whether the engine streams a host store.
    fn streams_a_store(&self) -> bool;
    /// **Waits until the engine's own threads have queued what they were given**, so that the card's waits and the order of
    /// its streams hold for it. Nothing for an engine whose words queue their work themselves.
    ///
    /// # Errors
    /// The failure of a thread.
    fn settle_work(&self) -> Result<(), EngineError> {
        Ok(())
    }
    /// **The store is the tier** (one depth, `engine::tier_store`): the engine's store is the disk itself.
    fn store_is_the_tier(&self) -> bool {
        false
    }
    /// Which block ids lie on the key/value disk tier below the store, `None` without one.
    fn deep_geometry(&self) -> Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>> {
        None
    }
    /// Whether the key/value disk tier's queue was given up (`SpillQueue::deep_lost`): no sink is planned onto it.
    fn deep_lost(&self) -> bool {
        false
    }
    /// The staging a spill and a fill cross in two legs (`SpillQueue::tier_staging`), `None` but on one depth.
    fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        None
    }
    /// **The host store's indexer lanes kept on the card** ([`tenta_pool_runtime::stored_lanes`]), `None` for an engine that keeps none.
    fn stored_lanes(&self) -> Option<&tenta_pool_runtime::StoredLanes> {
        None
    }
    /// **Waits for the stored lanes' landing in flight** (`StoredLanes::landing_covers`): a synchronous copy into a slot
    /// it covers is issued only after it.
    ///
    /// # Errors
    /// A landing that did not end.
    fn wait_stored_landing(&mut self) -> Result<(), EngineError> {
        Ok(())
    }
    /// The store chunk `index`, registered; `None` where it is not (or there is no store).
    fn store_chunk(&self, index: usize) -> Option<&PinnedBuffer>;
    /// **Whether store extent `index` was newly registered** ([`PoolArena::map_host_extent`]'s body): never, the store
    /// being reserved whole at start ([`store_extent_of`]).
    ///
    /// # Errors
    /// An engine with no store, or an extent past it.
    fn register_store_extent(&mut self, index: u32) -> NvidiaResult<bool>;
}

impl PoolEngine for Engine {
    fn pool_maps(&self) -> &[GrowableBuffer] {
        &self.pool_maps
    }

    fn pool_maps_mut(&mut self) -> &mut [GrowableBuffer] {
        &mut self.pool_maps
    }

    fn pool_block_size(&self) -> usize {
        self.pool_block_bytes
    }

    fn card_pool_blocks(&self) -> usize {
        self.card_blocks()
    }

    fn pool_frontier(&self) -> usize {
        self.mapped_blocks
    }

    fn set_pool_frontier(&mut self, blocks: usize) {
        self.mapped_blocks = blocks;
    }

    fn maps_its_pool(&self) -> bool {
        self.maps_pool()
    }

    fn pool_card(&self) -> &Card {
        &self.card
    }

    fn pool_stream(&self) -> &Stream {
        &self.stream
    }

    fn transfer_parts(&mut self) -> (&mut super::transfer::TransferJobs, &Stream) {
        (&mut self.transfer, &self.stream)
    }

    fn row_blocks(&self) -> usize {
        self.limits.max_blocks
    }

    fn write_row(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError> {
        self.write_table_row(seat, row)
    }

    fn kv_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        self.attention_pools()
    }

    fn holds_scratch_block(&self) -> bool {
        true
    }

    /// A host store's chunks; none where the store is the tier (its ids are the tier's, answered by its queue).
    fn pool_store_spots(&self) -> Option<StoreSpots> {
        if !self.streams_a_host_store() {
            return None;
        }
        store_spots_of(&self.kv)
    }

    fn streams_a_store(&self) -> bool {
        self.streams_a_host_store()
    }

    fn store_is_the_tier(&self) -> bool {
        Self::store_is_the_tier(self)
    }

    fn deep_geometry(&self) -> Option<std::sync::Arc<tenta_pool_runtime::KvDiskGeometry>> {
        self.transfer.deep_geometry()
    }

    fn deep_lost(&self) -> bool {
        self.transfer.deep_lost()
    }

    fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        self.transfer.tier_staging()
    }

    fn store_chunk(&self, index: usize) -> Option<&PinnedBuffer> {
        store_chunk_of(&self.kv, index)
    }

    fn register_store_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        store_extent_of(&self.kv, index)
    }
}

/// **Where a streamed engine's host store's chunks lie** (either engine's [`PoolEngine::pool_store_spots`]): the
/// store's layout and each registered chunk's address and bytes; `None` for an engine that streams nothing.
pub(crate) fn store_spots_of(kv: &super::kv_stream::KvStreamSide) -> Option<StoreSpots> {
    kv.streaming.as_ref().map(|streaming| {
        let buffers: Vec<_> = (0..streaming.store_chunks())
            .filter_map(|chunk| streaming.store_buffer(Some(chunk)).ok())
            .collect();
        StoreSpots {
            layout: streaming.store_layout(),
            chunks: buffers
                .iter()
                .map(|buffer| buffer.as_slice().as_ptr() as u64)
                .collect(),
            chunk_bytes: buffers.iter().map(|buffer| buffer.len() as u64).collect(),
        }
    })
}

/// The store chunk `index` of a streamed engine, registered (either engine's [`PoolEngine::store_chunk`]).
pub(crate) fn store_chunk_of(
    kv: &super::kv_stream::KvStreamSide,
    index: usize,
) -> Option<&PinnedBuffer> {
    kv.streaming
        .as_ref()
        .and_then(|streaming| streaming.store_buffer(Some(index)).ok())
}

/// **Store extent `index` is registered already** (either engine's [`PoolEngine::register_store_extent`]; store
/// extents count from the store's first id, one store chunk an extent: the trait shape's §6.2 item 5,
/// `StoreGeometry::chunk_blocks`): the store was reserved whole when the engine began to stream, so nothing is newly
/// registered.
///
/// # Errors
/// An engine that streams nothing, or an extent past its store.
pub(crate) fn store_extent_of(
    kv: &super::kv_stream::KvStreamSide,
    index: u32,
) -> NvidiaResult<bool> {
    let streaming = kv.streaming.as_ref().ok_or_else(|| {
        NvidiaRefusal::NotComputed("an engine that does not stream has no host store".to_owned())
    })?;
    if index as usize >= streaming.store_chunks() {
        return Err(NvidiaRefusal::InvalidCall("a store extent past the store"));
    }
    Ok(false)
}

/// **Where `engine`'s blocks lie** ([`NvidiaResolve`]): its pools' addresses, its true block bytes, its card blocks, its
/// store's chunks and its mapped frontier (every card block where its pool is fixed).
pub(crate) fn resolve_of(engine: &(impl PoolEngine + ?Sized)) -> NvidiaResolve {
    let pools: Vec<u64> = engine
        .arena_buffers()
        .into_iter()
        .map(DeviceBuffer::address)
        .collect();
    let block = engine.pool_block_size();
    let arena_block_bytes = if (0..pools.len()).all(|arena| engine.arena_block_size(arena) == block)
    {
        Vec::new()
    } else {
        (0..pools.len())
            .map(|arena| engine.arena_block_size(arena) as u64)
            .collect()
    };
    NvidiaResolve {
        pools,
        block_bytes: block as u64,
        arena_block_bytes,
        resident: u32::try_from(engine.card_pool_blocks()).unwrap_or(u32::MAX),
        store: engine.pool_store_spots(),
        pages: Vec::new(),
        disk: engine.deep_geometry(),
        mapped: u32::try_from(if engine.maps_its_pool() {
            engine.pool_frontier()
        } else {
            engine.card_pool_blocks()
        })
        .unwrap_or(u32::MAX),
    }
}

/// **The blocks one extent of `engine`'s pool counts**: the whole blocks in a pool's growable extent ([`pool_extent`]: the
/// f16 27B's 8 MiB, 256 blocks; Bielik's E4M3 6 MiB, 372 blocks); zero for a fixed pool.
pub(crate) fn extent_blocks_for(engine: &(impl PoolEngine + ?Sized)) -> usize {
    engine.pool_maps().first().map_or(0, |pool| {
        extent_blocks_of(pool.extent_bytes(), engine.pool_block_size())
    })
}

/// **The bytes of one extent of `engine`'s pool in each arena**: a pool's growable extent, whole granules (no mapped run
/// crosses one, so an extent unmapped whole gives every run in it back); zero for a fixed pool. Every extent index turns
/// into bytes by it, never by its blocks' bytes, which an extent that holds no whole number of blocks exceeds.
pub(crate) fn extent_bytes_for(engine: &(impl PoolEngine + ?Sized)) -> usize {
    engine
        .pool_maps()
        .first()
        .map_or(0, crate::driver::GrowableBuffer::extent_bytes)
}

/// **The bytes of one extent of `engine`'s pool in arena `arena`**: [`extent_bytes_for`] where the arena's blocks are the
/// pool's ([`PoolEngine::pool_block_size`]), else the extent's blocks times the arena's block ([`extent_blocks_for`] times
/// [`PoolEngine::arena_block_size`]): extent `i` of arena `a` is the bytes of the same blocks in every arena. An engine
/// whose arenas' blocks differ chooses an extent whose blocks are whole granules in every arena (the `Stream` engine's
/// `stream::stream_extent_blocks`), so no granule lies in two extents of any arena.
pub(crate) fn arena_extent_bytes_for(engine: &(impl PoolEngine + ?Sized), arena: usize) -> usize {
    arena_extent_bytes(
        (extent_bytes_for(engine), extent_blocks_for(engine)),
        engine.pool_block_size(),
        engine.arena_block_size(arena),
    )
}

/// [`arena_extent_bytes_for`] from its figures: the pool's extent `(bytes, blocks)` over blocks of `pool_block`, an arena
/// of blocks of `arena_block`.
#[must_use]
pub(crate) const fn arena_extent_bytes(
    (extent_bytes, extent_blocks): (usize, usize),
    pool_block: usize,
    arena_block: usize,
) -> usize {
    if arena_block == pool_block {
        extent_bytes
    } else {
        extent_blocks * arena_block
    }
}

/// **The byte range of extent `index` in an arena of extents of `extent` bytes**, cut at its reservation of `reserved`
/// bytes; `None` past it or without extents.
#[must_use]
pub(crate) fn extent_range_in(
    extent: usize,
    index: u32,
    reserved: usize,
) -> Option<(usize, usize)> {
    if extent == 0 {
        return None;
    }
    let from = (index as usize).checked_mul(extent)?;
    (from < reserved).then(|| (from, extent.min(reserved - from)))
}

/// **A one-budget pool's extent over blocks of `block` bytes**, `(bytes, blocks)`: the whole granules of `granule` bytes
/// that hold [`crate::engine::TRIM_BLOCKS`] blocks, `k = ceil(TRIM_BLOCKS * block / granule)` (so a block past a granule
/// still has `TRIM_BLOCKS` of them an extent), and the whole blocks that fit in them, `floor(k * granule / block)`. The
/// table hands out `n` extents' blocks where `n` are backed, and they end inside the `n * k * granule` bytes mapped, so a
/// block may cross a granule or an extent edge inside the backed bytes, never the frontier; the cost against counting the
/// blocks that straddle is `(k * granule) mod block` bytes an extent.
pub(crate) const fn pool_extent(block: usize, granule: usize) -> (usize, usize) {
    let granule = if granule == 0 { 1 } else { granule };
    let bytes = (crate::engine::TRIM_BLOCKS * block).div_ceil(granule) * granule;
    let bytes = if bytes == 0 { granule } else { bytes };
    (bytes, extent_blocks_of(bytes, block))
}

/// **The bytes a one-budget pool of `bytes` in blocks of `block` reserves**: whole extents ([`pool_extent`]), as many as
/// the table counts over its blocks, so every extent the manager backs lies in the reservation (an extent's bytes pass
/// its blocks' by the remainder [`pool_extent`] names, and `n` of them pass a reservation cut at the blocks').
pub(crate) const fn pool_reservation(bytes: usize, block: usize, granule: usize) -> usize {
    let (extent, extent_blocks) = pool_extent(block, granule);
    if extent_blocks == 0 {
        return bytes.div_ceil(extent) * extent;
    }
    bytes.div_ceil(block).div_ceil(extent_blocks) * extent
}

/// **How `engine`'s pool is backed in extents of the one byte budget** ([`pool_extents_spanning`] over its extent, its card
/// blocks, the scratch block after them where it holds one, and its mapped frontier); `None` for a fixed pool.
pub(crate) fn pool_extents_for(
    engine: &(impl PoolEngine + ?Sized),
) -> Option<tenta_cache::kv_extents::KvExtents> {
    let card = engine.card_pool_blocks();
    pool_extents_spanning(
        extent_blocks_for(engine),
        card + usize::from(engine.holds_scratch_block()),
        card,
        if engine.maps_its_pool() {
            engine.pool_frontier()
        } else {
            0
        },
    )
}

impl<'a, E: PoolEngine + ?Sized> NvidiaPoolDevice<'a, E> {
    /// **`engine` as the pool manager's device**, `in_flight` what holds blocks now.
    pub(crate) fn over(engine: &'a mut E, in_flight: InFlight) -> Self {
        let resolve = resolve_of(&*engine);
        Self {
            engine,
            in_flight,
            resolve,
        }
    }
}

impl Engine {
    /// **This engine as the pool manager's device**, `in_flight` what holds blocks now.
    pub(crate) fn pool_device(&mut self, in_flight: InFlight) -> NvidiaPoolDevice<'_> {
        NvidiaPoolDevice::over(self, in_flight)
    }

    /// The attention layers' pools, keys then values a layer.
    pub(crate) fn attention_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                Mixer::Attention { k_pool, v_pool, .. } => Some([k_pool, v_pool]),
                _ => None,
            })
            .collect()
    }

    /// **Where this engine's blocks lie** ([`resolve_of`]).
    pub(crate) fn pool_resolve(&self) -> NvidiaResolve {
        resolve_of(self)
    }

    /// **How this engine's pool is backed in extents of the one byte budget** ([`pool_extents_for`]); `None` for a fixed
    /// pool.
    pub(crate) fn pool_extents(&self) -> Option<tenta_cache::kv_extents::KvExtents> {
        pool_extents_for(self)
    }

    /// **NVIDIA's row of the pool constants**: a block of 16 positions, an extent of one pool's growable extent, the
    /// engine's widest pass `max_rows`, the store's spill quantum `quantum` (one split of the window's longest row, the
    /// pool's own) and its 256 MiB chunks from the first store id. No jobs: the waits are zero and the compute stream takes
    /// any number of copies.
    pub(crate) fn pool_constants(&self, quantum: usize) -> PoolConstants {
        nvidia_pool_constants(
            self.pool_maps
                .first()
                .map_or(0, |pool| pool.granule() as u64),
            extent_bytes_for(self) as u64,
            self.limits.max_rows,
            quantum,
            // a store that is the tier has no host chunks: its geometry is none, as the Apple GPU's
            self.kv
                .streaming
                .as_ref()
                .filter(|_| self.streams_a_host_store())
                .map(|streaming| {
                    (
                        streaming.resident_blocks(),
                        u32::try_from(streaming.store_layout().chunk_slots).unwrap_or(u32::MAX),
                    )
                }),
        )
    }
}

/// [`Engine::pool_constants`] from its figures: the pools' granule, an extent's bytes (zero: no extents), the widest pass,
/// the spill quantum and the first store id (`None`: no store).
pub(crate) fn nvidia_pool_constants(
    granule: u64,
    extent_bytes: u64,
    max_rows: usize,
    quantum: usize,
    store: Option<(u32, u32)>,
) -> PoolConstants {
    PoolConstants {
        extents: tenta_cache::kv_extents::ExtentConstants {
            block_positions: crate::engine::CUDA_POOL_BLOCK_POSITIONS as usize,
            extent_bytes,
            granule,
            // the host page the store's chunks are pinned in
            page_bytes: 4096,
            most_pieces: u64::MAX,
            extents_in_p: 1,
        },
        spill: Some(SpillConstants {
            spill_blocks: quantum,
            step_spill_wait: STEP_SPILL_WAIT,
            import_spill_wait: IMPORT_SPILL_WAIT,
        }),
        copies_a_compute_submit: usize::MAX,
        prompt_pass: max_rows,
        store: store.map(|(base, chunk_slots)| StoreGeometry {
            chunk_bytes: super::kv_stream::STORE_CHUNK_BYTES as u64,
            chunk_blocks: chunk_slots,
            base: StoreBase::At(base),
            order: StoreOrder::LayerSideSlot,
        }),
        log_prefix: LOG_PREFIX,
    }
}

/// **A pool of `card` blocks backed in extents of `extent_blocks` blocks**, `mapped` blocks mapped now (the frontier every
/// pool maps below): the extents span the card's blocks and the scratch block after them (the arenas' geometry), the table
/// hands out at most the card's blocks, no kernel reads a block past the last one (the scratch block is a block of its own),
/// and the extents backed are the whole ones below the frontier (all of them once it reaches the card's end, a map capping
/// it there). `None` for a fixed pool (no extent).
pub(crate) const fn pool_extents_of(
    extent_blocks: usize,
    card: usize,
    mapped: usize,
) -> Option<tenta_cache::kv_extents::KvExtents> {
    pool_extents_spanning(extent_blocks, card + 1, card, mapped)
}

/// **[`pool_extents_of`] over the blocks the extents span** (`spanned`: the card's blocks, and the scratch block after
/// them where the engine holds one): a dense pool's extents span its card blocks alone.
pub(crate) const fn pool_extents_spanning(
    extent_blocks: usize,
    spanned: usize,
    card: usize,
    mapped: usize,
) -> Option<tenta_cache::kv_extents::KvExtents> {
    if extent_blocks == 0 {
        return None;
    }
    let extents = spanned.div_ceil(extent_blocks);
    Some(tenta_cache::kv_extents::KvExtents {
        extent_blocks,
        slack_blocks: 0,
        extents,
        pool_blocks: card,
        backed: if mapped >= card {
            extents
        } else {
            mapped / extent_blocks
        },
        host_extents: 0,
    })
}

/// The whole blocks of `block` bytes in an extent of `extent` bytes (zero for a block of none).
pub(crate) const fn extent_blocks_of(extent: usize, block: usize) -> usize {
    match extent.checked_div(block) {
        Some(blocks) => blocks,
        None => 0,
    }
}

/// Whether the byte range `from..from + len` holds a byte of `scratch` (`start..end`).
const fn holds_scratch(from: usize, len: usize, scratch: Option<(usize, usize)>) -> bool {
    match scratch {
        Some((start, end)) => from < end && start < from + len,
        None => false,
    }
}

fn refused(error: DriverError) -> NvidiaRefusal {
    NvidiaRefusal::from(error)
}

impl<E: PoolEngine + ?Sized> NvidiaPoolDevice<'_, E> {
    /// Whether the card's key/value disk tier's queue was given up ([`PoolEngine::deep_lost`]).
    pub(crate) fn deep_lost(&self) -> bool {
        self.engine.deep_lost()
    }

    /// [`PoolEngine::settle_work`], its failure the device's.
    fn settle_work(&self) -> NvidiaResult<()> {
        self.engine
            .settle_work()
            .map_err(crate::plugin::engine_failed("engine-settle-work"))
    }

    /// The staging the card's two-leg moves cross ([`PoolEngine::tier_staging`]).
    pub(crate) fn tier_staging(&self) -> Option<tenta_pool_runtime::TierStaging> {
        self.engine.tier_staging()
    }

    /// **The card's jobs and its copy queue lent to `call`**: the engine's transfer jobs beside its compute stream, every
    /// place resolved through this device's resolve (read after its last map, trim or unmap).
    pub(crate) fn with_jobs<R>(
        &mut self,
        call: impl FnOnce(&mut tenta_pool_runtime::CardJobs, super::copy_queue::NvidiaCopies<'_>) -> R,
    ) -> R {
        let (transfer, compute) = self.engine.transfer_parts();
        transfer.with_queue(compute, &self.resolve, call)
    }

    /// The byte range of extent `index` in arena `arena`, cut at the arena's reservation; `None` past it or without
    /// extents ([`arena_extent_bytes_for`]).
    fn extent_range(&self, arena: usize, index: u32, reserved: usize) -> Option<(usize, usize)> {
        extent_range_in(
            arena_extent_bytes_for(&*self.engine, arena),
            index,
            reserved,
        )
    }

    /// Pool `arena` of the first card, or of the group's card `card`.
    fn pool_of(&mut self, card: usize, arena: usize) -> &mut GrowableBuffer {
        match card.checked_sub(1) {
            None => &mut self.engine.pool_maps_mut()[arena],
            Some(other) => &mut self.engine.following_cards_mut()[other].maps[arena],
        }
    }

    /// The bytes of the scratch block a padded graph row writes (the block after the card's blocks), `None` for an engine
    /// that holds none: a block that may cross an extent's edge.
    fn scratch_bytes(&self) -> Option<(usize, usize)> {
        self.engine.holds_scratch_block().then(|| {
            let block = self.engine.pool_block_size();
            let start = self.engine.card_pool_blocks() * block;
            (start, start + block)
        })
    }

    /// Try a prefix in card order. Save only the runs that this call mapped, never
    /// the pre-existing scratch block or a previously backed extent.
    fn map_range(
        &mut self,
        first: u32,
        count: u32,
        mapped: &mut Vec<(usize, usize, Vec<usize>)>,
    ) -> NvidiaResult<Option<(ArenaId, Short)>> {
        let end_extent = first.saturating_add(count);
        let cards = 1 + self.engine.following_cards().len();
        let pools = self.engine.pool_maps().len();
        let mut free = 0;
        for (card, arena) in (0..cards).flat_map(|card| (0..pools).map(move |arena| (card, arena)))
        {
            if arena == 0 {
                free = match card.checked_sub(1) {
                    None => self.engine.pool_card().free_memory(),
                    Some(other) => self.engine.following_cards()[other].card.free_memory(),
                }
                .map_err(refused)?;
            }
            let reserved = self.engine.pool_maps()[arena].reserved();
            let (from, _) = self
                .extent_range(arena, first, reserved)
                .ok_or(NvidiaRefusal::InvalidCall("an extent past the pool"))?;
            let (last, last_len) = self
                .extent_range(arena, end_extent.saturating_sub(1).max(first), reserved)
                .ok_or(NvidiaRefusal::InvalidCall("an extent past the pool"))?;
            let to = last + last_len;
            let pool = self.pool_of(card, arena);
            let granule = pool.granule();
            let wanted = (from / granule..to.div_ceil(granule))
                .filter(|g| !pool.is_mapped(g * granule, granule))
                .count()
                * granule;
            if wanted == 0 {
                continue;
            }
            let index = arena;
            let arena = ArenaId(u32::try_from(arena).unwrap_or(u32::MAX));
            let short = if wanted as u64 > free {
                Short::Device
            } else {
                match pool.map_beside(from, to - from, free) {
                    Ok(bytes) => {
                        free = free.saturating_sub(bytes as u64);
                        mapped.push((card, index, pool.take_last_map()));
                        continue;
                    }
                    Err(error) if error.is_budget_short() => pool
                        .take_budget_shortfall()
                        .map_or(Short::Device, Short::Ledger),
                    Err(error)
                        if error.is_out_of_memory()
                            || error.name == crate::driver::ROOM_PRECHECK_SHORT =>
                    {
                        Short::Device
                    }
                    Err(error) => return Err(refused(error)),
                }
            };
            return Ok(Some((arena, short)));
        }
        Ok(None)
    }
}

/// Map one try of a group. A short try leaves the last successful prefix in place.
/// A hard failure aborts the entire search before it publishes a frontier. Undo
/// every new map in reverse order even when one undo fails. A failed undo wins
/// over the original refusal so the caller fences instead of trying a smaller map.
pub(crate) fn try_maps<D: ?Sized, K, S, E>(
    device: &mut D,
    mapped: &mut Vec<K>,
    apply: impl FnOnce(&mut D, &mut Vec<K>) -> Result<Option<S>, E>,
    mut undo: impl FnMut(&mut D, K) -> Result<(), E>,
) -> Result<Option<S>, E> {
    let before = mapped.len();
    let result = apply(device, mapped);
    let keep = match result {
        Ok(None) => return result,
        Ok(Some(_)) => before,
        Err(_) => 0,
    };
    let mut rollback = Ok(());
    while mapped.len() > keep || (rollback.is_err() && !mapped.is_empty()) {
        if let Some(key) = mapped.pop() {
            rollback = rollback.and(undo(device, key));
        }
    }
    rollback?;
    result
}

/// **The most of `count` extents from a range's start every pool holds**, each try asked of `try_map` (a count from the
/// start: `Ok(None)` held in every pool, `Ok(Some(why))` refused with what it was short of): the whole range first, then a
/// search between the most held and the least refused, so a card that takes part of a range keeps the most it takes.
/// Answers the extents held and the refusal of the count one past them (`None` where the whole range is held).
///
/// # Errors
/// What a try answers as an error (a driver refusal), at once.
pub(crate) fn most_extents_held<W, E>(
    count: u32,
    mut try_map: impl FnMut(u32) -> Result<Option<W>, E>,
) -> Result<(u32, Option<W>), E> {
    let Some(mut why) = try_map(count)? else {
        return Ok((count, None));
    };
    let (mut held, mut refused_at) = (0, count);
    while refused_at - held > 1 {
        let ask = held + (refused_at - held) / 2;
        match try_map(ask)? {
            None => held = ask,
            Some(short) => {
                refused_at = ask;
                why = short;
            }
        }
    }
    Ok((held, Some(why)))
}

impl<E: PoolEngine + ?Sized> DeviceErrors for NvidiaPoolDevice<'_, E> {
    type Error = NvidiaRefusal;

    fn pool_refusal(refusal: PoolRefusal) -> NvidiaRefusal {
        pool_refusal(refusal)
    }

    fn is_ordinary_busy(error: &NvidiaRefusal) -> bool {
        ordinary_busy(error)
    }

    fn torn(error: NvidiaRefusal) -> NvidiaRefusal {
        torn(error)
    }
}

/// **The most a step waits for an idle seat's spill job to land** before the room road spills the asker's own blocks:
/// one store chunk's copy over the card's link is a few milliseconds.
const STEP_SPILL_WAIT: std::time::Duration = std::time::Duration::from_millis(20);

/// **The most an import waits for the spill jobs that make its room to land** (a group 30 or 44 import is not a step).
const IMPORT_SPILL_WAIT: std::time::Duration = std::time::Duration::from_secs(10);

/// **What an NVIDIA card has** for the shared manager, from whether its pool is backed in extents, whether its engine
/// streams a host store, whether the card is integrated (the GB10) and whether its spills are jobs on the card's copy
/// queue (an engine of one card's; the synchronous road otherwise).
pub(crate) const fn nvidia_caps(
    extents: bool,
    streaming: bool,
    integrated: bool,
    jobs: bool,
) -> DeviceCaps {
    DeviceCaps {
        extents,
        // one address range reserved whole, granules mapped inside it: no arena moves
        arenas_move: false,
        host_extents: streaming,
        copy_queue: jobs,
        unified: integrated,
        unmap_credit: UnmapCredit::AtUnmap,
        spill_road: Some(if jobs {
            SpillRoad::CopyQueueJobs
        } else {
            SpillRoad::Compute
        }),
        zeroed_at_map: true,
        queue_loss_is_device_loss: true,
        registers_off_thread: true,
    }
}

/// **A pool device's caps** ([`nvidia_caps`]): its spills are jobs on the card's copy queue where the engine streams a
/// host store or its store is the disk tier (one depth: the two-leg road's legs are jobs of both queues).
pub(crate) const fn pool_caps(
    extents: bool,
    host_store: bool,
    integrated: bool,
    store_is_the_tier: bool,
) -> DeviceCaps {
    nvidia_caps(
        extents,
        host_store,
        integrated,
        host_store || store_is_the_tier,
    )
}

impl<E: PoolEngine + ?Sized> PoolArena for NvidiaPoolDevice<'_, E> {
    /// **Every held block past a boundary moves, shared and frozen ones too** ([`RelocationRule::RenumberBelow`], AMD's
    /// ruling of 2026-11-22): a cached prefix above the blocks a release freed would otherwise keep every extent below it
    /// mapped (the Mac's compaction of 2026-11-16), so the words that name blocks are renamed from the cut's moves.
    fn relocates_by(&self) -> RelocationRule {
        RelocationRule::RenumberBelow
    }

    /// A streamed host store's spills and a store that is the disk tier's ([`PoolEngine::store_is_the_tier`]) are jobs on
    /// the card's copy queue; host extents are a host store's alone.
    fn caps(&self) -> DeviceCaps {
        pool_caps(
            extent_blocks_for(&*self.engine) > 0,
            self.engine.streams_a_store(),
            self.engine.pool_card().info().integrated,
            self.engine.store_is_the_tier(),
        )
    }

    fn geometry(&self) -> Vec<ArenaGeometry> {
        let resolve = &self.resolve;
        let extent_blocks = extent_blocks_for(&*self.engine);
        let card = self.engine.card_pool_blocks();
        let scratch = self.engine.holds_scratch_block();
        // the card's blocks and the scratch block after them where the engine holds one
        let extents = (card + usize::from(scratch)).div_ceil(extent_blocks.max(1));
        let host_extents = resolve.store.as_ref().map_or(0, |store| {
            store.layout.slots.div_ceil(store.layout.chunk_slots.max(1))
        });
        // an arena past the layers' keys and values (the `Stream` engine's indexer lane of layer `l`) is a part of the
        // layer's key half, as the host prices it
        let sides = 2 * self.engine.kv_pools().len();
        let maps = self.engine.pool_maps().len();
        resolve
            .pools
            .iter()
            .enumerate()
            .map(|(arena, &base)| {
                let layer = u32::try_from(if arena < sides {
                    arena / 2
                } else {
                    arena - sides
                })
                .unwrap_or(u32::MAX);
                ArenaGeometry {
                    kind: if arena >= sides || arena % 2 == 0 {
                        ArenaKind::Key { layer }
                    } else {
                        ArenaKind::Value { layer }
                    },
                    base: DeviceAddr(base),
                    block_bytes: resolve.block_of(arena),
                    // an arena past the extents' maps (the `Stream` engine's lanes, mapped whole) is copied block by
                    // block but never mapped or charged an extent at a time
                    extent_bytes: if arena < maps || maps == 0 {
                        arena_extent_bytes_for(&*self.engine, arena) as u64
                    } else {
                        0
                    },
                    extents: u32::try_from(extents).unwrap_or(u32::MAX),
                    host_extents: u32::try_from(host_extents).unwrap_or(u32::MAX),
                    // the block a padded graph row's key and value go to, right after the card's blocks, mapped at the
                    // cut (`pool_buffer`)
                    scratch_block: if scratch {
                        u32::try_from(card).ok()
                    } else {
                        None
                    },
                }
            })
            .collect()
    }

    fn account(&self) -> Option<&Account> {
        self.engine
            .pool_maps()
            .first()
            .and_then(|pool| pool.account())
            .map(AsRef::as_ref)
    }

    /// Maps extent `index` in every pool: [`Self::map_extents`] over the one extent.
    fn map_extent(&mut self, index: u32) -> NvidiaResult<MapOutcome> {
        self.map_extents(index, 1).map(|answer| answer.outcome)
    }

    /// **Maps as many of the `count` extents from `first` as every pool takes** ([`most_extents_held`] over
    /// [`Self::map_range`]: the whole range first, then the most from `first` the card and the budget hold, so a short
    /// backing keeps what the card took instead of giving the whole range back: the 4090's warm-up, refused whole on a
    /// card holding 2.2 GB beside a `P` of 4.5 GB, had kept nothing). The extents held answer `held`; a refused try keeps
    /// nothing of its own ([`try_maps`]), and a failed rollback fences the device. A refusal answers `NeedsRoom` with the last refused pool and what it was short of (`Short::Ledger`
    /// with the ledger's shortfall where the budget refused, `Short::Device` where the card did). The mapped frontier
    /// moves past the extents held where they continue it.
    fn map_extents(&mut self, first: u32, count: u32) -> NvidiaResult<ExtentsMapped> {
        if extent_blocks_for(&*self.engine) == 0 {
            return Err(NvidiaRefusal::NotComputed(
                "the pool is not backed in extents".to_owned(),
            ));
        }
        let end_extent = first.saturating_add(count);
        let mut mapped = Vec::new();
        let (held, short) = most_extents_held(count, |ask| {
            try_maps(
                self,
                &mut mapped,
                |device, mapped| device.map_range(first, ask, mapped),
                |device, (card, arena, runs)| {
                    device
                        .pool_of(card, arena)
                        .undo_map(runs)
                        .map(|_| ())
                        .map_err(|error| torn(refused(error)))
                },
            )
        })?;
        let extent_blocks = extent_blocks_for(&*self.engine);
        let (first_block, end_block) = (
            first as usize * extent_blocks,
            (first + held) as usize * extent_blocks,
        );
        let frontier = self.engine.pool_frontier();
        if first_block <= frontier {
            let card = self.engine.card_pool_blocks();
            self.engine
                .set_pool_frontier(frontier.max(end_block.min(card)));
        }
        Ok(ExtentsMapped {
            held,
            reached: end_extent,
            mapped_to: first + held,
            outcome: match short {
                Some((arena, short)) => MapOutcome::NeedsRoom { arena, short },
                None if !mapped.is_empty() => MapOutcome::Mapped,
                None => MapOutcome::WasMapped,
            },
        })
    }

    /// Unmaps extent `index` in every pool (each unmap waits the card's context first) and lowers the mapped frontier to
    /// it; an extent past the reservation answers `false`. An extent holding a byte of the scratch block is never given
    /// back: the manager never asks it (`scratch_extents_of`), so an ask is refused by name before any pool unmaps, and a
    /// cut that asks it fails instead of counting a give that did not happen.
    fn unmap_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        self.settle_work()?;
        let scratch = self.scratch_bytes();
        let mut freed = 0;
        for arena in 0..self.engine.pool_maps().len() {
            let reserved = self.engine.pool_maps()[arena].reserved();
            let Some((from, len)) = self.extent_range(arena, index, reserved) else {
                return Ok(false);
            };
            if holds_scratch(from, len, scratch) {
                return Err(NvidiaRefusal::InvalidCall(
                    "an extent holding a byte of the scratch block is never given back",
                ));
            }
            for card in 0..=self.engine.following_cards().len() {
                freed += self
                    .pool_of(card, arena)
                    .unmap(from, len)
                    .map_err(refused)?;
            }
        }
        let first = index as usize * extent_blocks_for(&*self.engine);
        let frontier = self.engine.pool_frontier();
        self.engine.set_pool_frontier(frontier.min(first));
        Ok(freed > 0)
    }

    /// Store extent `index` was registered with the store at start ([`PoolEngine::register_store_extent`]); `Ok(false)`.
    fn map_host_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        let registered = self.engine.register_store_extent(index)?;
        self.resolve = resolve_of(&*self.engine);
        Ok(registered)
    }

    fn retired(&mut self) -> u64 {
        0
    }

    fn free_now(&mut self) -> u64 {
        let others = self.engine.following_cards().iter();
        let others = others.map(|other| &*other.card);
        let cards = std::iter::once(self.engine.pool_card()).chain(others);
        let free = cards.map(|card| card.free_memory().unwrap_or(0));
        free.min().unwrap_or(0)
    }
}

impl<E: PoolEngine + ?Sized> Resolve for NvidiaPoolDevice<'_, E> {
    fn pieces(&self, arena: ArenaId, first: u32, count: u32) -> Vec<(DeviceAddr, u64)> {
        self.resolve.pieces(arena, first, count)
    }

    fn resolve(&self, place: Loc) -> Option<DeviceAddr> {
        self.resolve.resolve(place)
    }
}

impl<E: PoolEngine + ?Sized> ComputeOrder for NvidiaPoolDevice<'_, E> {
    /// **Waits every blocking stream of the card and its legacy stream** (`Card::synchronize` over the card's registry
    /// of streams): the compute stream, the KV ring's copy stream, every lane's stream and a chained step in
    /// flight. **Not a non-blocking stream**: the copy queue's jobs are the trait's carve-out, and a
    /// trim that waited a transfer stream would put a whole export on the loop.
    ///
    /// What that leaves to ADR-0069 step 3's NVIDIA slices, written here so they do not rediscover it:
    /// - **3a, a trim beside an export**: blocks a transfer READS are protected by the ticket book's holds, never by
    ///   this wait. The holds must keep such blocks from being trimmed, compacted or rewritten until the transfer's
    ///   collect.
    /// - **3a, what an export waits for before it reads**: the stream that WROTE its blocks, the step's stream.
    /// - **3b, an asynchronous import**: nothing of a step sees work queued on a non-blocking stream (no stream's
    ///   wait and no legacy-stream operation orders against it), so a seat's first pass after an import must make
    ///   its own stream wait for the import's event (`cuStreamWaitEvent`). An import done inside the enqueue, as 3a's
    ///   is, needs none.
    /// - **Every slice, measured on the GB10** (`evidence/TF-P02-104/nvidia-3a-pre-stream-waits-20261120.md`): the
    ///   card serves host-to-device and device-to-host copies from ONE queue across all its streams, so a step's own
    ///   copy (token ids up, a pick or a row down), every `cuMemFree` and every unmap of a pool extent (a trim)
    ///   waits behind every byte a transfer has queued, whatever the transfer's stream; this wait and
    ///   device-to-device copies do not. A transfer therefore keeps one bounded piece in the driver at a time, and
    ///   that rule is load-bearing for trims as for steps: with more than one piece in the driver a trim, or any
    ///   buffer dropped on the loop, stalls for all of them.
    fn quiesce(&mut self) -> NvidiaResult<()> {
        self.settle_work()?;
        for other in self.engine.following_cards() {
            other.card.synchronize().map_err(refused)?;
        }
        self.engine.pool_card().synchronize().map_err(refused)
    }

    fn in_flight(&self) -> InFlight {
        self.in_flight
    }

    /// **Never asked**: no arena moves (`DeviceCaps::arenas_move` is false).
    fn settle_copy_jobs(&mut self) -> NvidiaResult<()> {
        Ok(())
    }

    /// Queues every copy on the compute stream and returns: the stream orders them before any later compute work and
    /// before [`Self::quiesce`] returns. Each place is located by the resolver the expansion was made over
    /// ([`NvidiaResolve::locate`]); a place it does not locate, or a range past a pool or a chunk, is the caller's.
    fn copy_now(&mut self, copies: &[CopyOp]) -> NvidiaResult<()> {
        #[cfg(test)]
        if REFUSE_COPIES.with(std::cell::Cell::get) {
            return Err(NvidiaRefusal::Driver {
                call: "cuMemcpyDtoDAsync",
                code: 700,
            });
        }
        self.settle_work()?;
        // a copy into a stored lane the landing in flight covers waits for it: the landing may read the slot's old host
        // bytes on the transfer stream and land them over this copy's card lane (`tenta_pool_runtime::stored_lanes`)
        if self.engine.stored_lanes().is_some_and(|lanes| {
            copies
                .iter()
                .any(|copy| lanes.landing_covers(copy.dst, copy.bytes))
        }) {
            self.engine
                .wait_stored_landing()
                .map_err(|_| NvidiaRefusal::Driver {
                    call: "stored-lanes-landing",
                    code: -1,
                })?;
        }
        let resolve = &self.resolve;
        let pools = self.engine.arena_buffers();
        let engine = &*self.engine;
        let stream = engine.pool_stream();
        let range = |_| NvidiaRefusal::InvalidCall("a copy past its pool or its store chunk");
        let chunk = |index: usize| {
            engine
                .store_chunk(index)
                .ok_or(NvidiaRefusal::InvalidCall("a store chunk not registered"))
        };
        for copy in copies {
            let bytes = usize::try_from(copy.bytes).map_err(|_| NvidiaRefusal::TooLarge)?;
            let (Some(source), Some(target)) = (resolve.locate(copy.src), resolve.locate(copy.dst))
            else {
                return Err(NvidiaRefusal::InvalidCall(
                    "a copy names a place this card does not hold",
                ));
            };
            let pool = |arena: usize, at: u64| {
                let at = usize::try_from(at).map_err(|_| NvidiaRefusal::TooLarge)?;
                pools
                    .get(arena)
                    .ok_or(NvidiaRefusal::InvalidCall("a copy past the pools"))?
                    .view(at, bytes)
                    .map_err(range)
            };
            match (source, target) {
                (
                    Located::Pool { arena, at },
                    Located::Store {
                        chunk: index,
                        at: to,
                    },
                ) => {
                    let to = usize::try_from(to).map_err(|_| NvidiaRefusal::TooLarge)?;
                    pool(arena, at)?
                        .read_async(chunk(index)?, to, stream)
                        .map_err(refused)?;
                    // a store lane's copy lands at the slot's id on the card too, inside the map (`tenta_pool_runtime::stored_lanes`'s rule)
                    if let Some((lane, to_card, card_bytes)) = engine
                        .stored_lanes()
                        .and_then(|lanes| lanes.card_part(copy.dst, copy.bytes))
                    {
                        let size = |value: u64| {
                            usize::try_from(value).map_err(|_| NvidiaRefusal::TooLarge)
                        };
                        let (from, to_card, card_bytes) =
                            (size(at)?, size(to_card)?, size(card_bytes)?);
                        let arena_of = |arena: usize| {
                            pools
                                .get(arena)
                                .ok_or(NvidiaRefusal::InvalidCall("a copy past the pools"))
                        };
                        arena_of(arena)?
                            .view(from, card_bytes)
                            .map_err(range)?
                            .copy_to_async(
                                &arena_of(lane.0 as usize)?
                                    .view(to_card, card_bytes)
                                    .map_err(range)?,
                                stream,
                            )
                            .map_err(refused)?;
                    }
                }
                (
                    Located::Store {
                        chunk: index,
                        at: from,
                    },
                    Located::Pool { arena, at },
                ) => {
                    let from = usize::try_from(from).map_err(|_| NvidiaRefusal::TooLarge)?;
                    pool(arena, at)?
                        .write_async(chunk(index)?, from, stream)
                        .map_err(refused)?;
                }
                (
                    Located::Pool { arena, at },
                    Located::Pool {
                        arena: to_arena,
                        at: to,
                    },
                ) => {
                    pool(arena, at)?
                        .copy_to_async(&pool(to_arena, to)?, stream)
                        .map_err(refused)?;
                    let size = |at| usize::try_from(at).map_err(|_| NvidiaRefusal::TooLarge);
                    for other in engine.following_cards() {
                        let part = |arena: usize, at: u64| {
                            let pool = other.maps.get(arena);
                            let pool =
                                pool.ok_or(NvidiaRefusal::InvalidCall("a copy past the pools"))?;
                            pool.buffer().alias(size(at)?, bytes).map_err(range)
                        };
                        part(to_arena, to)?
                            .copy_from_async(&part(arena, at)?, bytes, &other.stream)
                            .map_err(refused)?;
                    }
                }
                (Located::Store { .. }, Located::Store { .. }) => {
                    return Err(NvidiaRefusal::InvalidCall("a copy between two store slots"));
                }
            }
        }
        Ok(())
    }

    /// Writes the seat's row a shared table's row names ([`engine_row_of`]) into the pool table (`write_table_row`: the
    /// manager maps the extents a row names itself); a grid append table is not this card's.
    fn send_row(&mut self, table: RowTable, at: usize, bytes: &[u8]) -> NvidiaResult<()> {
        if table != RowTable::Pool {
            return Err(NvidiaRefusal::NotComputed(
                "no grid append table on this card".to_owned(),
            ));
        }
        let (seat, row) = engine_row_of(at, bytes, self.engine.row_blocks().max(1))
            .ok_or(NvidiaRefusal::InvalidCall("a row not at a seat's row"))?;
        self.engine
            .write_row(seat, &row)
            .map_err(|_| NvidiaRefusal::InvalidCall("a row outside the table's limits"))
    }
}

/// **The seat and the engine's row a shared table's row names** (a relocation's `MappedRow`: `at` its offset in bytes, `bytes`
/// the row from its first entry through its end, `BlockTable::SLACK_ENTRIES` past its held blocks or the end it had before):
/// the table's rows hold `max_blocks` entries and the slack entry, which the engine's table does not keep, so a row's seat
/// is `at` over the table's row stride and the engine takes its first `max_blocks` entries, the ones past the bytes and
/// every `UNMAPPED` one past the last that names a block repeating that block ([`engine_row`]). `None` for an offset off a
/// row's start, no bytes, or bytes that are not whole entries of one row.
pub(crate) fn engine_row_of(
    at: usize,
    bytes: &[u8],
    max_blocks: usize,
) -> Option<(usize, Vec<u32>)> {
    let stride = 4 * (max_blocks + tenta_cache::capacity::BlockTable::SLACK_ENTRIES);
    if !at.is_multiple_of(stride)
        || bytes.is_empty()
        || bytes.len() > stride
        || !bytes.len().is_multiple_of(4)
    {
        return None;
    }
    Some((at / stride, engine_row(bytes, max_blocks)))
}

/// **The engine's whole row of `max_blocks` entries from a shared table's row** (`bytes`, little-endian, from its first
/// entry; the table names no block past its slack entry, `BlockTable::SLACK_ENTRIES`): every entry past the last that names
/// a block repeats it, as the engine's table has always held a row. NVIDIA's attention reads no entry past a row's last
/// mapped block ([`crate::emitter::kernels::TABLE_ENTRIES_READ_PAST`]); the engine keeps its whole rows as they were, so
/// its host code that walks a row (a stream's cut, a pool's map) sees what it saw.
pub(crate) fn engine_row(bytes: &[u8], max_blocks: usize) -> Vec<u32> {
    let words = bytes.as_chunks::<4>().0.iter().take(max_blocks);
    let row = words.map(|word| u32::from_le_bytes(*word)).collect();
    repeat_last(row, max_blocks)
}

/// The row of `max_blocks` entries whose first ones are `row`: every entry past the last that names a block repeats it.
pub(crate) fn repeat_last(mut row: Vec<u32>, max_blocks: usize) -> Vec<u32> {
    let unmapped = tenta_cache::capacity::UNMAPPED;
    let named = row.iter().rposition(|entry| *entry != unmapped);
    row.truncate(named.map_or(0, |last| last + 1));
    let repeat = row.last().copied().unwrap_or(unmapped);
    row.resize(max_blocks, repeat);
    row
}

/// **The cut's in-place default** (ADR-0069 2b-4b-1): a compaction's copies and the give-back past `keep`, the one road
/// every relocation and every trim of the pool takes.
impl<E: PoolEngine + ?Sized> PoolCut for NvidiaPoolDevice<'_, E> {}

#[cfg(test)]
thread_local! {
    /// **A card test's refused copy**: every `copy_now` of this thread answers a driver refusal while it is set (a
    /// compaction's torn cut, the fence a served cell is held to).
    pub(crate) static REFUSE_COPIES: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use tenta_pool_runtime::expand_moves;

    /// A store of `slots` slots in chunks of `chunk_slots` over `layers` attention layers, every chunk registered at its own
    /// address, beside pools of `resident` card blocks of `bytes` a block.
    fn resolve(
        layers: usize,
        resident: u32,
        slots: usize,
        chunk_slots: usize,
        bytes: u64,
    ) -> NvidiaResolve {
        let layout = StoreLayout {
            slots,
            chunk_slots,
            block_bytes: bytes as usize,
            sides: 2 * layers,
            lanes: 0,
            lane_bytes: 0,
        };
        NvidiaResolve {
            pools: (0..2 * layers as u64)
                .map(|arena| (arena + 1) << 32)
                .collect(),
            block_bytes: bytes,
            arena_block_bytes: Vec::new(),
            resident,
            store: Some(StoreSpots {
                layout,
                chunks: (0..slots.div_ceil(chunk_slots) as u64)
                    .map(|chunk| (0x1000 + chunk) << 36)
                    .collect(),
                chunk_bytes: vec![1 << 36; slots.div_ceil(chunk_slots)],
            }),
            pages: Vec::new(),
            mapped: resident,
            disk: None,
        }
    }

    /// Copies as `(source, target)` addresses a block, sorted: the same bytes over the same ranges, whatever the order and
    /// the cuts.
    fn by_block(copies: impl Iterator<Item = (u64, u64, u64)>, block: u64) -> Vec<(u64, u64)> {
        let mut blocks: Vec<(u64, u64)> = copies
            .flat_map(|(source, target, bytes)| {
                assert_eq!(bytes % block, 0, "a copy of whole blocks");
                (0..bytes / block).map(move |at| (source + at * block, target + at * block))
            })
            .collect();
        blocks.sort_unstable();
        blocks
    }

    fn expanded(moves: &[(u32, u32)], resolve: &NvidiaResolve) -> Vec<(u64, u64, u64)> {
        let arenas: Vec<ArenaId> = (0..resolve.pools.len() as u32).map(ArenaId).collect();
        let expansion =
            expand_moves(moves, &arenas, resolve, u64::MAX).expect("every run resolved");
        expansion
            .copies
            .iter()
            .map(|copy| {
                (
                    resolve.resolve(copy.src).expect("a source").0,
                    resolve.resolve(copy.dst).expect("a target").0,
                    copy.bytes,
                )
            })
            .collect()
    }

    /// **A copy named from its run's first block with an offset into a later block resolves at that later block** (the
    /// shared expansion names every copy of a run from the run's first block and cuts at the queue's one copy, so a run of
    /// a dense engine's small blocks, 32 KiB a plane, is cut inside itself): a 64-block run spilled from the card into
    /// store slots across a chunk's end, and back, cut at 1 MiB (so also inside one chunk's piece), lands every block where
    /// the block alone resolves, and some copy names an offset past its block. A spill crossing a chunk's end at the
    /// copies of today's bytes is `a_spill_expands_to_todays_bytes_over_the_same_ranges`; this adds the cut at the copy
    /// size and the way back.
    ///
    /// **Mutation.** Resolve an offset only inside the named block (`at = block`, `within = offset`): a store copy past
    /// the run's first one lands in its first slot's chunk and this fails (the card's pool is contiguous, so the card side
    /// lands the same either way).
    #[test]
    fn a_copy_cut_inside_a_run_of_small_blocks_resolves_at_its_later_block() {
        let bytes = 32_768_u64;
        let spots = resolve(1, 128, 256, 128, bytes);
        let alone = |arena: u32, block: u32| {
            spots
                .resolve(Loc::Block {
                    arena: ArenaId(arena),
                    block,
                    offset: 0,
                })
                .expect("a block alone")
                .0
        };
        let out: Vec<(u32, u32)> = (0..64).map(|k| (10 + k, 128 + 100 + k)).collect();
        let back: Vec<(u32, u32)> = out
            .iter()
            .map(|&(card, store)| (store, card + 30))
            .collect();
        for moves in [&out, &back] {
            let arenas = [ArenaId(0), ArenaId(1)];
            let expansion =
                expand_moves(moves, &arenas, &spots, 1 << 20).expect("every run resolved");
            assert!(
                expansion.copies.iter().any(|copy| matches!(
                    copy.src,
                    Loc::Block { offset, .. } if offset >= bytes
                )),
                "a copy names an offset past its block"
            );
            let copies = expansion.copies.iter().map(|copy| {
                (
                    spots.resolve(copy.src).expect("a source").0,
                    spots.resolve(copy.dst).expect("a target").0,
                    copy.bytes,
                )
            });
            let mut wanted: Vec<(u64, u64)> = arenas
                .iter()
                .flat_map(|arena| {
                    moves
                        .iter()
                        .map(|&(from, to)| (alone(arena.0, from), alone(arena.0, to)))
                })
                .collect();
            wanted.sort_unstable();
            assert_eq!(by_block(copies, bytes), wanted);
        }
    }

    /// A snapshot page is a record of [`SNAPSHOT_PAGES`] at its own address, byte by byte up to its end; another slot, a
    /// byte past the page and a record of another arena are no place, and the blocks still resolve as before. An address
    /// range is held only inside one page, a pool's mapped card blocks or a store chunk.
    #[test]
    fn a_snapshot_page_resolves_as_a_record_of_its_arena() {
        let mut spots = resolve(2, 8, 0, 1, 4096);
        spots.pages = vec![
            PageSpot {
                slot: 7,
                address: 0x7000_0000,
                bytes: 81_395_712,
            },
            PageSpot {
                slot: 9,
                address: 0x9000_0000,
                bytes: 4096,
            },
        ];
        let record = |arena, slot, offset| Loc::Record {
            arena,
            slot,
            offset,
        };
        assert_eq!(
            spots.resolve(record(SNAPSHOT_PAGES, 7, 0)),
            Some(DeviceAddr(0x7000_0000))
        );
        assert_eq!(
            spots.resolve(record(SNAPSHOT_PAGES, 7, 81_395_711)),
            Some(DeviceAddr(0x7000_0000 + 81_395_711))
        );
        assert_eq!(spots.resolve(record(SNAPSHOT_PAGES, 7, 81_395_712)), None);
        assert_eq!(
            spots.resolve(record(SNAPSHOT_PAGES, 9, 100)),
            Some(DeviceAddr(0x9000_0000 + 100))
        );
        assert_eq!(spots.resolve(record(SNAPSHOT_PAGES, 8, 0)), None);
        assert_eq!(spots.resolve(record(ArenaId(0), 7, 0)), None);
        assert_eq!(
            spots.resolve(Loc::Block {
                arena: ArenaId(1),
                block: 2,
                offset: 0
            }),
            Some(DeviceAddr((2 << 32) + 2 * 4096))
        );
        assert!(spots.pieces(SNAPSHOT_PAGES, 7, 1).is_empty());
        // an address a copy names whole is held only inside a page, a pool's card blocks or a store chunk
        assert!(spots.holds(0x7000_0000, 81_395_712));
        assert!(!spots.holds(0x7000_0001, 81_395_712));
        assert!(spots.holds(1 << 32, 8 * 4096));
        assert!(!spots.holds(1 << 32, 8 * 4096 + 1));
        // a growable pool's blocks past its mapped frontier are held by nothing
        spots.mapped = 3;
        assert!(spots.holds(1 << 32, 3 * 4096));
        assert!(!spots.holds(1 << 32, 3 * 4096 + 1));
        assert!(!spots.holds(0x5000_0000, 1));
        assert!(!spots.holds(u64::MAX, 2));
    }

    /// **The shared expansion of a spill moves the bytes today's spill moves, over the same ranges** (not the same list:
    /// today queues layer, run, side; the expansion arena by arena): moves within one store chunk, a run crossing a chunk
    /// boundary, scattered moves and none, over three attention layers, each list through `spill_pieces` (the plan
    /// `Engine::spill_blocks` queues from) and through `expand_moves` over [`NvidiaResolve`], equal block for block.
    /// **Mutation caught:** a store slot resolved in the wrong side's run of its chunk, a chunk cut missed, or a card block
    /// one off: the block lists differ.
    #[test]
    fn a_spill_expands_to_todays_bytes_over_the_same_ranges() {
        let (layers, resident, bytes) = (3, 40_u32, 4096_u64);
        let resolve = resolve(layers, resident, 50, 7, bytes);
        let layout = resolve.store.as_ref().expect("a store").layout;
        let chunks = resolve.store.as_ref().expect("a store").chunks.clone();
        for moves in [
            vec![(3, 40), (4, 41), (5, 42)],
            vec![(10, 45), (11, 46), (12, 47), (13, 48), (14, 49)],
            vec![(1, 52), (9, 41), (10, 42), (30, 60)],
            vec![(0, 89)],
            vec![],
        ] {
            let today = spill_pieces(&moves, layers, resident, layout, bytes as usize)
                .into_iter()
                .map(|piece| {
                    (
                        resolve.pools[piece.layer * 2 + piece.side] + piece.pool_offset as u64,
                        chunks[piece.chunk.expect("no spare slot")] + piece.chunk_offset as u64,
                        piece.bytes as u64,
                    )
                });
            assert_eq!(
                by_block(expanded(&moves, &resolve).into_iter(), bytes),
                by_block(today, bytes),
                "{moves:?}"
            );
        }
    }

    /// **The shared expansion of a compaction moves the bytes today's moves, over the same ranges** (today one copy a
    /// block, the expansion a run): consecutive and scattered moves in every pool of two layers. **Mutation caught:** a
    /// block one off or an arena's base skipped.
    #[test]
    fn a_compaction_expands_to_todays_bytes_over_the_same_ranges() {
        let bytes = 8192_u64;
        let resolve = resolve(2, 64, 10, 4, bytes);
        for moves in [vec![(10, 2), (11, 3), (20, 4)], vec![(63, 0)], vec![]] {
            let today = resolve.pools.iter().flat_map(|&base| {
                block_move_pieces(&moves, bytes as usize)
                    .into_iter()
                    .map(move |(from, to, len)| (base + from as u64, base + to as u64, len as u64))
            });
            assert_eq!(
                by_block(expanded(&moves, &resolve).into_iter(), bytes),
                by_block(today, bytes),
                "{moves:?}"
            );
        }
    }

    /// `resolve` with `lanes` lanes of `lane` bytes a block past its sides (the `Stream` engine's indexer lanes): a pool a
    /// lane past the sides' pools, every arena's block bytes, and the store's slots holding the lanes past the sides.
    fn with_lanes(mut resolve: NvidiaResolve, lanes: usize, lane: u64) -> NvidiaResolve {
        let sides = resolve.pools.len();
        resolve
            .pools
            .extend((sides..sides + lanes).map(|arena| (arena as u64 + 1) << 32));
        resolve.arena_block_bytes = (0..sides + lanes)
            .map(|arena| {
                if arena < sides {
                    resolve.block_bytes
                } else {
                    lane
                }
            })
            .collect();
        if let Some(store) = resolve.store.as_mut() {
            store.layout.lanes = lanes;
            store.layout.lane_bytes = usize::try_from(lane).expect("a lane's bytes");
        }
        resolve
    }

    /// **A lane's block lies in its lane pool or in its store chunk's lane region, and a side's where it lay before**
    /// (the `Stream` engine's host store): one layer of 4,096-byte sides and a lane of 256 bytes, 40 card blocks, a store
    /// of 20 slots in chunks of 7. A card run of the lane is one piece of its pool at the lane's bytes; a store run of it is
    /// cut at the chunk boundary, each piece past the chunk's sides (`2 * held * 4096`) at its slot's lane bytes; the last
    /// chunk's 6 slots lay its lane past its own 6 slots of sides; a byte of a lane block resolves there; the spare slot's
    /// lane lies past its sides; and a side's run is the one of a store with no lane. **Mutation.** Lay a lane at a
    /// side's offset or bytes, or the sides past the lanes: this fails.
    #[test]
    fn a_lane_block_lies_in_its_pool_or_its_store_chunks_lane_region() {
        let plain = resolve(1, 40, 20, 7, 4096);
        let resolve = with_lanes(plain.clone(), 1, 256);
        let store = resolve.store.as_ref().expect("a store").clone();
        assert_eq!(
            resolve.pieces(ArenaId(2), 2, 3),
            vec![(DeviceAddr((3 << 32) + 2 * 256), 3 * 256)]
        );
        // slots 5..9 of the lane: chunk 0 holds slots 0..7, its lane past its 2 x 7 side slots
        assert_eq!(
            resolve.pieces(ArenaId(2), 45, 4),
            vec![
                (
                    DeviceAddr(store.chunks[0] + 2 * 7 * 4096 + 5 * 256),
                    2 * 256
                ),
                (DeviceAddr(store.chunks[1] + 2 * 7 * 4096), 2 * 256),
            ]
        );
        // the last chunk holds slots 14..20: 6 slots
        assert_eq!(
            resolve.pieces(ArenaId(2), 55, 1),
            vec![(DeviceAddr(store.chunks[2] + 2 * 6 * 4096 + 256), 256)]
        );
        assert_eq!(
            resolve.resolve(Loc::Block {
                arena: ArenaId(2),
                block: 41,
                offset: 256 + 8
            }),
            Some(DeviceAddr(store.chunks[0] + 2 * 7 * 4096 + 2 * 256 + 8))
        );
        for arena in 0..2 {
            assert_eq!(
                resolve.pieces(ArenaId(arena), 45, 4),
                plain.pieces(ArenaId(arena), 45, 4),
                "side {arena} lies where it lay"
            );
        }
        let spare = store
            .layout
            .pieces(2, 20, 1)
            .next()
            .expect("the spare slot");
        assert_eq!((spare.chunk, spare.offset), (None, 2 * 4096));
        assert!(
            resolve.pieces(ArenaId(3), 45, 1).is_empty(),
            "no such arena"
        );
    }

    /// **A layout of no lane lays its sides as it always did** (every engine but `Stream`): side `a`'s slot `within` of a
    /// chunk of `held` at `(a * held + within) * block` and the spare slot's at `a * block`, whatever sides the layout
    /// states; and **a layout with lanes lays its sides at the same offsets**, the lanes past them. **Mutation.** Count the
    /// lanes before the sides, or let `sides` move a side of a layout of no lane: this fails.
    #[test]
    fn a_layout_of_no_lane_lays_its_sides_as_before() {
        let block = 4096;
        for (slots, chunk_slots) in [(20, 7), (8, 8), (1, 1), (10, 3)] {
            let layout = |sides, lanes| StoreLayout {
                slots,
                chunk_slots,
                block_bytes: block,
                sides,
                lanes,
                lane_bytes: if lanes > 0 { 256 } else { 0 },
            };
            for arena in 0..4 {
                for slot in 0..=slots {
                    let piece = layout(4, 0).pieces(arena, slot, 1).next().expect("a piece");
                    let today = if slot >= slots {
                        arena * block
                    } else {
                        let (chunk, within) = (slot / chunk_slots, slot % chunk_slots);
                        let held = chunk_slots.min(slots - chunk * chunk_slots);
                        (arena * held + within) * block
                    };
                    assert_eq!(
                        piece.offset, today,
                        "{slots}/{chunk_slots}: side {arena} slot {slot}"
                    );
                    for other in [layout(0, 0), layout(2, 0), layout(4, 3)] {
                        assert_eq!(
                            other.pieces(arena, slot, 1).next(),
                            Some(piece),
                            "{other:?}: side {arena} slot {slot}"
                        );
                    }
                }
            }
        }
    }

    /// **A spill over the `Stream` engine's 30 arenas covers each arena's store bytes once** (10 QSA layers: 20 key and
    /// value sides of 16,384 bytes and 10 indexer lanes of 1,024): six card blocks moved into the six slots of a store of
    /// two chunks of 3 expand, over every arena, into copies whose sources are each arena's card blocks at its own bytes
    /// and whose targets tile both chunks whole with no byte twice; and the host store's priced bytes and registrations
    /// count every slot's lanes. **Mutation.** Copy a lane at a side's bytes, lay a lane over a side, or price a slot
    /// without its lanes: this fails.
    #[test]
    fn a_spill_over_thirty_arenas_covers_each_arenas_store_bytes_once() {
        let (side, lane) = (16_384_u64, 1_024_u64);
        let slot = 20 * side + 10 * lane;
        let mut resolve = with_lanes(resolve(10, 64, 6, 3, side), 10, lane);
        resolve.store.as_mut().expect("a store").chunk_bytes = vec![3 * slot; 2];
        let moves: Vec<(u32, u32)> = (0..6).map(|at| (10 + at, 64 + at)).collect();
        let arenas: Vec<ArenaId> = (0..30).map(ArenaId).collect();
        let expansion =
            expand_moves(&moves, &arenas, &resolve, u64::MAX).expect("every run resolved");
        let mut targets = Vec::new();
        let mut sources = vec![0_u64; 30];
        for copy in &expansion.copies {
            let Loc::Block { arena, .. } = copy.src else {
                panic!("a block's copy");
            };
            let bytes = resolve.block_of(arena.0 as usize);
            assert_eq!(copy.bytes % bytes, 0, "arena {}: whole blocks", arena.0);
            let source = resolve.resolve(copy.src).expect("a source").0;
            let base = resolve.pools[arena.0 as usize];
            assert!(source >= base + 10 * bytes && source + copy.bytes <= base + 16 * bytes);
            sources[arena.0 as usize] += copy.bytes;
            targets.push((resolve.resolve(copy.dst).expect("a target").0, copy.bytes));
        }
        for (arena, moved) in sources.iter().enumerate() {
            assert_eq!(*moved, 6 * resolve.block_of(arena), "arena {arena}");
        }
        targets.sort_unstable();
        let mut tiled: Vec<(u64, u64)> = Vec::new();
        for (at, bytes) in targets {
            match tiled.last_mut() {
                Some((start, length)) if *start + *length == at => *length += bytes,
                Some((start, length)) => {
                    assert!(*start + *length < at, "a byte copied twice at {at:#x}");
                    tiled.push((at, bytes));
                }
                None => tiled.push((at, bytes)),
            }
        }
        let store = resolve.store.as_ref().expect("a store");
        assert_eq!(
            tiled,
            vec![(store.chunks[0], 3 * slot), (store.chunks[1], 3 * slot)],
            "both chunks whole"
        );
        let lanes = (10, lane as usize);
        assert_eq!(
            super::super::kv_stream::host_store_bytes(10, 6, side as usize, lanes),
            7 * slot
        );
        let pieces = super::super::kv_stream::host_store_pieces(10, 6, side as usize, lanes, false);
        assert_eq!(
            pieces,
            vec![6 * slot, slot],
            "one chunk of every slot and the spare"
        );
        assert_eq!(
            super::super::kv_stream::host_store_pieces(10, 6, side as usize, (0, 0), true),
            vec![6 * 20 * side, 20 * side],
            "a store of no lane"
        );
    }

    /// **A card run is one piece, a store run is cut at its chunk boundary, and what lies nowhere is no place**: a run
    /// across the card's last block, a store slot in a chunk not registered, past the store, a record and a region.
    #[test]
    fn a_block_lies_in_its_pool_or_its_store_chunk() {
        let mut resolve = resolve(1, 40, 20, 7, 4096);
        assert_eq!(
            resolve.pieces(ArenaId(1), 2, 3),
            vec![(DeviceAddr((2 << 32) + 2 * 4096), 3 * 4096)]
        );
        let store = resolve.store.as_ref().expect("a store").clone();
        // slots 5..9 of side 1: chunk 0 holds slots 0..7 (7 slots), its values after its keys
        let pieces = resolve.pieces(ArenaId(1), 45, 4);
        assert_eq!(
            pieces,
            vec![
                (DeviceAddr(store.chunks[0] + (7 + 5) * 4096), 2 * 4096),
                (DeviceAddr(store.chunks[1] + 7 * 4096), 2 * 4096),
            ]
        );
        assert!(
            resolve.pieces(ArenaId(0), 38, 4).is_empty(),
            "across the card's end"
        );
        assert!(resolve.pieces(ArenaId(2), 0, 1).is_empty(), "no such arena");
        assert!(
            resolve.pieces(ArenaId(0), 60, 1).is_empty(),
            "the spare slot is no store block"
        );
        resolve.store.as_mut().expect("a store").chunks.truncate(1);
        assert!(
            resolve.pieces(ArenaId(0), 47, 1).is_empty(),
            "a chunk not registered"
        );
        assert_eq!(
            resolve.resolve(Loc::Block {
                arena: ArenaId(0),
                block: 41,
                offset: 4096 + 8
            }),
            Some(DeviceAddr(store.chunks[0] + 2 * 4096 + 8))
        );
        assert_eq!(
            resolve.resolve(Loc::Record {
                arena: ArenaId(0),
                slot: 0,
                offset: 0
            }),
            None
        );
    }

    /// A later hard failure rolls back any successful prefix that the search
    /// has yet to publish. A shortage alone keeps that prefix for a smaller try.
    #[test]
    fn a_failed_extent_search_rolls_back_the_unpublished_prefix() {
        for failure in ["free query", "map", "undo"] {
            let mut mapped = Vec::new();
            let mut undone = Vec::new();
            let result = most_extents_held(8, |ask| {
                try_maps(
                    &mut undone,
                    &mut mapped,
                    |_, done| {
                        done.push((ask, 0));
                        match ask {
                            8 => Ok(Some("short")),
                            4 => {
                                done.push((ask, 1));
                                Ok(None)
                            }
                            6 if failure == "undo" => Ok(Some("short")),
                            6 => Err(failure),
                            _ => panic!("search continued after a hard failure"),
                        }
                    },
                    |log, key| {
                        log.push(key);
                        if failure == "undo" && key.0 == 6 {
                            Err("undo")
                        } else {
                            Ok(())
                        }
                    },
                )
            });
            assert_eq!(result, Err(failure));
            assert!(mapped.is_empty());
            assert_eq!(undone, [(8, 0), (6, 0), (4, 1), (4, 0)]);
        }
    }

    /// **A shared table's row names its seat by the table's row stride and the engine keeps its entries but the slack**: a
    /// table of two seats of 4 blocks, seat 1 mapped through 3 blocks; the relocated row the table answers for seat 1 is
    /// seat 1's 4 engine entries (the slack entry left out), equal to the row the seat pool hands the engine; an offset
    /// inside a row and bytes of another length are no seat's row. **Mutation caught:** the engine's stride (`4 *
    /// max_blocks`) read for the seat (seat 1 at 20 bytes is no multiple of 16), or the slack entry kept (5 entries).
    #[test]
    fn a_shared_tables_row_is_its_seats_engine_row() {
        let geometry = tenta_cache::CacheGeometry::new(64, 2, 1, 16).expect("a geometry");
        let mut table = tenta_cache::capacity::BlockTable::pooled(geometry, 8).expect("a table");
        table.map_and_row(0, 16).expect("seat 0's block");
        table.map_and_row(1, 48).expect("seat 1's blocks");
        let at = table.row_offset_bytes(1).expect("seat 1's row");
        let bytes = table.row_le_bytes(1).expect("seat 1's bytes");
        let (seat, row) = engine_row_of(at, &bytes, 4).expect("seat 1's row");
        assert_eq!(seat, 1);
        assert_eq!(row.len(), 4, "the slack entry is the table's alone");
        let entries: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        assert_eq!(row, entries[..4]);
        assert_eq!(&row[..3], &[1, 2, 3]);
        assert_eq!(engine_row_of(at + 4, &bytes, 4), None, "inside a row");
        assert_eq!(engine_row_of(at, &bytes[..6], 4), None, "not whole entries");
        assert_eq!(engine_row_of(at, &[], 4), None, "no entry");
        // the bytes a change sends (through the slack): the engine's row is the whole row, its tail the slack's block
        let (seat, sent) = engine_row_of(at, &bytes[..16], 4).expect("seat 1's changed row");
        assert_eq!((seat, sent), (1, vec![1, 2, 3, 3]));
    }

    /// **NVIDIA's constants row**: an extent of the pool's growable extent, the keep tail the store's `SpillRule::keep`
    /// (`max_rows / 16 + 1`), the pool's own quantum, the store's chunks from its first id; no store, no geometry.
    #[test]
    fn nvidias_constants_row_is_todays_figures() {
        let constants = nvidia_pool_constants(2 << 20, 8 << 20, 256, 24, Some((1_000, 512)));
        assert_eq!(constants.extents.extent_bytes, 8 << 20);
        assert_eq!(constants.extents.granule, 2 << 20);
        assert_eq!(constants.keep_tail_blocks(), 256_usize.div_ceil(16) + 1);
        assert_eq!(constants.spill.map(|spill| spill.spill_blocks), Some(24));
        assert_eq!(
            constants.store,
            Some(StoreGeometry {
                chunk_bytes: 256 << 20,
                chunk_blocks: 512,
                base: StoreBase::At(1_000),
                order: StoreOrder::LayerSideSlot,
            })
        );
        assert_eq!(constants.log_prefix, "tenta-backend-nvidia");
        assert_eq!(nvidia_pool_constants(2 << 20, 0, 256, 1, None).store, None);
        // the caps beside the row pass the manager's checks, a store streamed or not
        for streaming in [true, false] {
            let caps = nvidia_caps(true, streaming, false, streaming);
            assert!(tenta_pool_runtime::DeviceRow::new(caps, constants).is_ok());
        }
        // the store that is the tier (one depth, the GB10): spills are jobs on the copy queue, no host extents, and the
        // row (no host store's geometry) passes the manager's checks
        let one_depth = pool_caps(true, false, true, true);
        assert_eq!(
            pool_caps(true, false, true, false).spill_road,
            Some(SpillRoad::Compute),
            "a one-memory card with no tier and no store"
        );
        assert!(!one_depth.host_extents && one_depth.copy_queue && one_depth.unified);
        assert_eq!(one_depth.spill_road, Some(SpillRoad::CopyQueueJobs));
        assert!(
            tenta_pool_runtime::DeviceRow::new(
                one_depth,
                nvidia_pool_constants(2 << 20, 0, 256, 1, None)
            )
            .is_ok()
        );
    }

    /// **A pool's extents span its card blocks and the scratch block after them, and the backed ones are the whole extents
    /// below the frontier**: 10 card blocks in extents of 4 are three extents (the scratch block, block 10, in the third),
    /// the table handing out the 10 at most and nothing read past the last; a frontier of 5 backs one extent, one of 8 two,
    /// one at the card's end every extent (a map caps the frontier there); a fixed pool has none. **Mutation caught:** the
    /// scratch block left out of the span (two extents), a partial extent counted backed, or the card's end read as two.
    #[test]
    fn a_pools_extents_span_its_card_and_the_scratch_block() {
        let extents = pool_extents_of(4, 10, 0).expect("extents");
        assert_eq!(
            (
                extents.extent_blocks,
                extents.extents,
                extents.pool_blocks,
                extents.slack_blocks,
                extents.backed,
                extents.host_extents
            ),
            (4, 3, 10, 0, 0, 0)
        );
        assert_eq!(
            extents.limit(3),
            10,
            "the table hands out the card's blocks"
        );
        assert_eq!(pool_extents_of(4, 10, 5).map(|one| one.backed), Some(1));
        assert_eq!(pool_extents_of(4, 10, 8).map(|one| one.backed), Some(2));
        assert_eq!(pool_extents_of(4, 10, 10).map(|one| one.backed), Some(3));
        // a card of whole extents puts the scratch block in an extent of its own
        assert_eq!(pool_extents_of(4, 8, 0).map(|one| one.extents), Some(3));
        assert_eq!(pool_extents_of(0, 10, 0), None);
    }

    /// **A range the card takes in part keeps the most it takes**: a card holding 5 of 8 extents keeps 5 (the whole range
    /// asked first, then a search of at most four tries more) and answers the refusal of the 6th; a card holding all 8 is
    /// asked once; one holding none keeps none and answers its refusal; a driver error stops the search at once.
    /// **Mutation caught:** the whole range given back on its refusal (0 held), a halving that stops at 4, or a refusal
    /// answered for a count the card held.
    #[test]
    fn a_range_the_card_takes_in_part_keeps_the_most_it_takes() {
        let card = |room: u32| {
            let mut asked = Vec::new();
            let answer = most_extents_held::<u32, ()>(8, |ask| {
                asked.push(ask);
                Ok((ask > room).then_some(ask))
            });
            (answer, asked)
        };
        let (answer, asked) = card(5);
        assert_eq!(answer, Ok((5, Some(6))));
        assert_eq!(asked[0], 8, "the whole range first");
        assert!(asked.len() <= 5, "{asked:?}");
        assert_eq!(card(8), (Ok((8, None)), vec![8]));
        assert_eq!(card(0).0, Ok((0, Some(1))));
        let mut tries = 0;
        let failed = most_extents_held::<u32, &str>(8, |ask| {
            tries += 1;
            if ask < 8 {
                Err("driver")
            } else {
                Ok(Some(ask))
            }
        });
        assert_eq!((failed, tries), (Err("driver"), 2));
    }

    /// **An extent is whole granules counting the whole blocks that fit in it** ([`pool_extent`]): the f16 32 KiB blocks
    /// keep today's 8 MiB and 256 blocks; Bielik's and the 27B's E4M3 blocks (16,384 bytes of codes) 256 in 4 MiB,
    /// three key heads of 128 (12,288) 341 in 4 MiB, a block past a granule `TRIM_BLOCKS`. For those sizes and two odd ones,
    /// over pools that end on and off an extent: the device's count is the rule's; a reservation holds every extent the
    /// manager can back and the scratch block; the last block of `limit(n)` ends inside `n` extents' bytes, for every `n`;
    /// and a block held at index `limit(n - 1)` keeps extent `n` (the give-back's rule). A scratch block across an extent's
    /// edge is held by both extents. **Mutation.** Count the blocks that straddle (`ceil`), reserve the blocks' bytes alone,
    /// size an extent by its blocks' bytes, or check the scratch block's first byte alone: this fails.
    #[test]
    fn an_extent_is_whole_granules_counting_the_blocks_that_fit() {
        const GRANULE: usize = 2 << 20;
        let e4m3 =
            |heads, dim| crate::emitter::kernels::kv_e4m3::block_bytes(heads, 16, dim) as usize;
        assert_eq!(
            pool_extent(32 << 10, GRANULE),
            (8 << 20, 256),
            "f16: today's figure"
        );
        assert_eq!(
            pool_extent(e4m3(8, 128), GRANULE),
            (4 << 20, 256),
            "Bielik's E4M3"
        );
        assert_eq!(
            pool_extent(e4m3(4, 256), GRANULE),
            (4 << 20, 256),
            "the 27B's E4M3"
        );
        assert_eq!(
            pool_extent(12_288, GRANULE),
            (4 << 20, 341),
            "three key heads of 128"
        );
        assert_eq!(
            pool_extent((3 << 20) + 1, GRANULE).1,
            crate::engine::TRIM_BLOCKS,
            "a block past a granule"
        );
        for block in [
            32 << 10,
            e4m3(8, 128),
            e4m3(4, 256),
            12_288,
            10_000,
            (3 << 20) + 1,
        ] {
            let (bytes, blocks) = pool_extent(block, GRANULE);
            assert_eq!(bytes % GRANULE, 0, "{block}: whole granules");
            assert_eq!(
                extent_blocks_of(bytes, block),
                blocks,
                "{block}: the device's count"
            );
            assert!(
                blocks >= crate::engine::TRIM_BLOCKS,
                "{block}: the trim's step"
            );
            for card in [blocks - 1, blocks, 3 * blocks + 1, 1_117, 5_000] {
                let extents = pool_extents_of(blocks, card, 0).expect("extents");
                let reserved = pool_reservation((card + 1) * block, block, GRANULE);
                assert!(
                    extents.extents * bytes <= reserved && (card + 1) * block <= reserved,
                    "{block}, {card}: the reservation holds every extent and the scratch block"
                );
                for n in 1..=extents.extents {
                    let top = extents.limit(n);
                    assert!(
                        top * block <= n * bytes,
                        "{block}, {card}: the last block of limit({n}) ends inside {n} extents"
                    );
                    if extents.limit(n - 1) < card {
                        assert_eq!(
                            extents.extents_for(extents.limit(n - 1) + 1),
                            n,
                            "{block}, {card}: a block at limit({}) keeps extent {n}",
                            n - 1
                        );
                    }
                }
            }
        }
        // a scratch block of 16,896 bytes across the 6 MiB edge: both extents hold a byte of it
        let (bytes, block) = (6 << 20, e4m3(8, 128));
        let scratch = Some((bytes - block / 2, bytes + block / 2));
        assert!(holds_scratch(0, bytes, scratch) && holds_scratch(bytes, bytes, scratch));
        assert!(!holds_scratch(2 * bytes, bytes, scratch) && !holds_scratch(0, bytes, None));
    }

    /// **A place is located where the resolver puts it, the one road `copy_now` issues by**: a card byte in its pool, a
    /// store byte in its chunk past a run's first slot, and nothing for a chunk not registered or past the store; the
    /// address the expansion's tests read is the located place's. **Mutation caught:** a store slot's side or chunk wrong,
    /// or a carry past a block lost.
    #[test]
    fn a_place_is_located_where_its_address_lies() {
        let mut resolve = resolve(1, 40, 20, 7, 4096);
        let card = Loc::Block {
            arena: ArenaId(1),
            block: 2,
            offset: 4096 + 5,
        };
        assert_eq!(
            resolve.locate(card),
            Some(Located::Pool {
                arena: 1,
                at: 3 * 4096 + 5
            })
        );
        // slot 6 of side 1 is chunk 0's last value slot; one block on is slot 7, chunk 1's first
        let store = Loc::Block {
            arena: ArenaId(1),
            block: 46,
            offset: 4096 + 9,
        };
        assert_eq!(
            resolve.locate(store),
            Some(Located::Store {
                chunk: 1,
                at: 7 * 4096 + 9
            })
        );
        let chunks = resolve.store.as_ref().expect("a store").chunks.clone();
        assert_eq!(
            resolve.resolve(store),
            Some(DeviceAddr(chunks[1] + 7 * 4096 + 9))
        );
        assert_eq!(
            resolve.locate(Loc::Block {
                arena: ArenaId(0),
                block: 61,
                offset: 0
            }),
            None,
            "past the store"
        );
        resolve.store.as_mut().expect("a store").chunks.truncate(1);
        assert_eq!(resolve.locate(store), None, "a chunk not registered");
    }

    /// **A pool refusal answers NVIDIA's class with the manager's sentence**: the room short, an import and a landing are
    /// the ordinary `BUSY`, a claim the pool never holds is `INVALID`; only the first three are ordinary busies.
    #[test]
    fn every_pool_refusal_is_nvidias_class_with_the_managers_sentence() {
        use tenta_device::plugin::status::Status;
        for (refusal, status) in [
            (
                PoolRefusal::RoomShort {
                    detail: "pool_room_short: 3 blocks".to_owned(),
                    short: None,
                    bytes_short: 0,
                },
                Status::BUSY,
            ),
            (
                PoolRefusal::ImportShort {
                    blocks: 64,
                    bytes_short: 4096,
                },
                Status::BUSY,
            ),
            (
                PoolRefusal::Landing {
                    landing: 3,
                    blocks: 64,
                    bytes_short: 4096,
                },
                Status::BUSY,
            ),
            (
                PoolRefusal::NeverHolds {
                    detail: "a claim past the pool".to_owned(),
                },
                Status::INVALID,
            ),
        ] {
            let sentence = refusal.to_string();
            let nvidia = pool_refusal(refusal);
            assert_eq!(nvidia.status(), status);
            assert_eq!(nvidia.to_string(), sentence);
            assert_eq!(ordinary_busy(&nvidia), status == Status::BUSY);
        }
        assert!(!ordinary_busy(&NvidiaRefusal::Driver {
            call: "launch",
            code: 700
        }));
        // the manager's fault: not computed, by name, neither a claim never held nor a lost card
        let fault = pool_refusal(PoolRefusal::Fault {
            detail: "recut_jobs: 1 copy jobs".to_owned(),
        });
        assert!(
            matches!(fault, NvidiaRefusal::NotComputed(ref why) if why == "recut_jobs: 1 copy jobs")
        );
        assert!(!ordinary_busy(&fault));
    }

    /// A dense engine's resolver: `layers` attention layers' pools of `card` blocks of `bytes`, no store, every block
    /// mapped (`resolve_of` over a `DenseEngine`, whose pools need a card).
    fn dense_resolve(layers: usize, card: u32, bytes: u64) -> NvidiaResolve {
        NvidiaResolve {
            pools: (0..2 * layers as u64)
                .map(|arena| (arena + 1) << 32)
                .collect(),
            block_bytes: bytes,
            arena_block_bytes: Vec::new(),
            resident: card,
            store: None,
            pages: Vec::new(),
            mapped: card,
            disk: None,
        }
    }

    /// **A dense pool's extents span its card blocks alone** (ADR-0069, the dense engine's pool device): no scratch block
    /// follows them (a decode graph a row count, no padded row), so a pool of 8 blocks in extents of 4 is two extents,
    /// where the hybrid engine's, its scratch block after the card's, is three; both back every extent once the frontier
    /// reaches the card's end and only the whole ones below it before.
    ///
    /// **Mutation (by reading).** Span the scratch block for the dense engine: it holds three extents and this fails.
    #[test]
    fn a_dense_pools_extents_span_its_card_blocks_alone() {
        let dense = pool_extents_spanning(4, 8, 8, 5).expect("extents");
        let hybrid = pool_extents_of(4, 8, 5).expect("extents");
        assert_eq!((dense.extents, hybrid.extents), (2, 3));
        assert_eq!((dense.backed, dense.pool_blocks), (1, 8));
        assert_eq!(
            pool_extents_spanning(4, 8, 8, 8).expect("extents").backed,
            2
        );
        assert_eq!(pool_extents_spanning(0, 8, 8, 8), None, "a fixed pool");
    }

    /// **A dense compaction through the shared cut copies today's bytes over the same ranges** (the dense engine's own
    /// copy loop deleted onto the cut, as the hybrid's 4b-1N): for every layer's two pools and every move, the block
    /// `from` copied to the block `to` at the pool's own block bytes, the f16 block and the E4M3 block alike.
    ///
    /// **Mutation (by reading).** Expand at another block size: the ranges move and this fails.
    #[test]
    fn a_dense_compaction_expands_to_todays_bytes_over_the_same_ranges() {
        let moves = [(9_u32, 2_u32), (7, 3), (12, 0)];
        for bytes in [65_536_u64, 17_408] {
            let spots = dense_resolve(3, 16, bytes);
            // the deleted loop's copies: every layer's key and value pool, a block a move
            let today = spots.pools.iter().flat_map(|&base| {
                moves.iter().map(move |&(from, to)| {
                    (
                        base + u64::from(from) * bytes,
                        base + u64::from(to) * bytes,
                        bytes,
                    )
                })
            });
            assert_eq!(
                by_block(expanded(&moves, &spots).into_iter(), bytes),
                by_block(today, bytes),
                "block bytes {bytes}"
            );
        }
    }

    /// **A dense block lies in its pool at the kernels' block bytes and nowhere past it** (the bug the 3090's draft found:
    /// the old figure was the reservation over the block count, and a growable reservation rounded to its 2 MiB granule
    /// makes that larger than an E4M3 block of 17,408 bytes): every card block resolves at `block * 17,408` and the pool's
    /// last block ends at the card's end; the reservation's figure would have put block 99 past the pool's 100 blocks.
    ///
    /// **Mutation (by reading).** Resolve at the reservation's figure: block 99 lands past the pool.
    #[test]
    fn a_dense_block_lies_in_its_pool_and_nowhere_past_it() {
        let (block, card) = (17_408_u64, 100_u32);
        let spots = dense_resolve(2, card, block);
        let base = spots.pools[0];
        assert_eq!(
            spots.resolve(Loc::Block {
                arena: ArenaId(0),
                block: 99,
                offset: 0
            }),
            Some(DeviceAddr(base + 99 * block))
        );
        assert!(spots.holds(base, u64::from(card) * block));
        assert!(!spots.holds(base, u64::from(card) * block + 1));
        // the reservation's figure: the pool's bytes rounded up to the 2 MiB granule, over the block count
        let granule = 2_u64 << 20;
        let reserved = (u64::from(card) * block).div_ceil(granule) * granule;
        let old = reserved / u64::from(card);
        assert!(old > block, "the granule's rounding: {old}");
        assert!(
            !spots.holds(base + 99 * old, block),
            "block 99 at the old figure lies past the pool"
        );
    }

    /// **An E4M3 pool under one byte budget backs its blocks inside whole extents on the card** (the device's own words
    /// over the rule [`pool_extent`]): Bielik 7B's dense engine, two layers, a pool of 1,117 blocks of 16,896 bytes, four
    /// extents of 6 MiB and 372 blocks (the lcm rule's one extent of 4,096 blocks past any `P` it is sealed under). Every
    /// arena's geometry names the buffer's extent; the reservation holds every extent (`extent_range` answers each one),
    /// and the last block of `limit(n)` ends inside `n` extents' bytes for every `n`; the device maps all four and the
    /// frontier reaches the card's end; the top extent given back lowers it to three extents' blocks. **Mutation.** Turn an
    /// extent index into bytes by its blocks' bytes, or reserve the blocks' bytes alone: this fails.
    #[test]
    #[ignore = "a GPU process: opens TENTA_NVIDIA_TP_CARDS (2; CUDA_DEVICE_ORDER=PCI_BUS_ID) and reads Bielik 7B"]
    fn an_e4m3_pool_backs_its_blocks_inside_whole_extents_on_the_card() {
        let path: std::path::PathBuf = std::env::var_os("TENTA_NVIDIA_DENSE_MODEL").map_or_else(
            || tenta_test_models::path("bench/bielik-7b-Q4_K_M.gguf").into(),
            std::path::PathBuf::from,
        );
        if !path.exists() {
            skipped!("{} is not here", path.display());
            return;
        }
        let Some(ordinals) = crate::plugin::test_cards_or_skip(&[2], 1) else {
            return;
        };
        let card = crate::driver::Driver::load()
            .expect("the driver")
            .open(ordinals[0])
            .expect("a card");
        let mut file = crate::loader::GgufFile::open(&path).expect("the model file");
        let shape = crate::dense::DenseShape::of(&file).expect("a llama shape");
        let limits = super::super::EngineLimits {
            seats: 2,
            pool_blocks: 1_117,
            max_blocks: 512,
            max_rows: 256,
            verify_lanes: 0,
            state_pages: 0,
            attention_accumulate: None,
        };
        let mut engine = crate::dense::DenseEngine::from_source_kv_budget(
            &card,
            &shape,
            &mut crate::engine::GgufSource(&mut file),
            limits,
            Some(2),
            true,
            true,
        )
        .expect("the dense engine");
        let granule = card.growable_granule().expect("a granule");
        let mut device = engine.pool_device(InFlight::default());
        let geometry = device.geometry();
        let extents = pool_extents_for(&*device.engine).expect("extents");
        let block = geometry[0].block_bytes as usize;
        assert_eq!(block, 16_896, "an E4M3 block of eight heads of 128");
        assert_eq!(
            (extents.extent_blocks, extents.extents),
            (372, 4),
            "four extents of 372 blocks"
        );
        for arena in &geometry {
            assert_eq!(
                (arena.extent_bytes, arena.extents as usize),
                (pool_extent(block, granule).0 as u64, extents.extents),
                "every arena names the buffer's extent"
            );
        }
        let reserved = device.engine.pool_maps()[0].reserved();
        for n in 1..=extents.extents {
            let (from, len) = device
                .extent_range(0, u32::try_from(n - 1).expect("an index"), reserved)
                .expect("an extent in the reservation");
            assert_eq!(len, 6 << 20, "extent {n}: whole");
            assert!(
                extents.limit(n) * block <= from + len,
                "the last block of limit({n}) ends inside {n} extents' bytes"
            );
        }
        let mapped = device.map_extents(0, 4).expect("mapped");
        assert_eq!(mapped.held, 4, "the card backs every extent");
        assert_eq!(
            device.engine.pool_frontier(),
            1_117,
            "the frontier at the card's end"
        );
        assert!(
            device.unmap_extent(3).expect("given back"),
            "the top extent goes back"
        );
        assert_eq!(
            device.engine.pool_frontier(),
            3 * 372,
            "lowered to three extents' blocks"
        );
    }
}
