// =============================================================================
// File: tier_store.rs
// Description: The GB10's key/value disk tier, one depth: on a one-memory card with no host store the pool's store is
//              the tier itself (ADR-0069's amendment of 2026-11-23, decision 9). The engine predicate
//              `store_is_the_tier`, the store's slots in the tier's bytes, the card's deep queue over the tier with
//              pinned bounce and spill sets as its places, the streaming's reads of tier blocks through them, and the
//              card the one-region rule is held to.
// Example: if let Some(one) = engine.one_depth()? { engine.open_store_as_the_tier(table, &ask, ring_most)?; }
// =============================================================================

//! **The store is the tier** (decision 9 of `decisions/ADR-0069-amendment-2026-11-23-disk-below-the-host-store.md`). The
//! GB10 has one memory and plans no host store (role 19), so the store a one-depth table spills into is the disk itself:
//! [`tenta_cache::BlockTable::add_store`] of the slots role 21's bytes hold (one block of every arena a slot), the tier's
//! unnamed file over exactly those ids ([`KvDisk::create`], sealed where role 21's `parameters[1]` asks it) and the card's
//! [`super::deep_store::NvidiaDeepQueue`] over it, held beside the transfer jobs, so `NvidiaCopies::beside` hands it every
//! copy naming a tier id (a spill's and a fill's disk legs, `JobWay::Tier`) and the pool's resolve names the tier's ids in
//! its space. No deep slot, no stage window: a one-depth
//! device reads any row's store blocks through its streaming, and the table promises the store to one region at a time
//! ([`tenta_cache::BlockTable::hold_the_store_for_one_region`], set by the seat pool once the budget's card is known).
//!
//! **The queue's places are pinned bounce sets.** The pool is `cuMemMap` memory the host cannot address, so no copy of
//! the queue reads or writes a card block in place: a tier block's bytes pass through [`BOUNCE_SETS`] sets of pinned
//! pages, a block of keys and one of values a slot, **one kind**: plain pinned writable pages (`Card::alloc_pinned`),
//! allocated, touched and registered once at the attach and priced once, each at least one split
//! ([`bounce_set_slots`]). The queue names a set by its address as a snapshot page (`Loc::Record` of `SNAPSHOT_PAGES`, slot
//! `2 * set + side`), so a read of a tier block is a copy of the shared queue's disk side into a set. The spill road has
//! its own [`SPILL_SETS`] sets of the same kind, one attention layer's keys and values of the window's largest split a
//! side ([`spill_sets_bytes`]), slots `2 * (BOUNCE_SETS + set) + side` (4 to 7): a spill's or a fill's leg never writes a
//! set a streamed pass reads.
//!
//! **A streamed step's tier blocks** ([`OneDepthReads`]): the engine streams with the KV rings alone (no host store, its
//! one spare slot aside), and every store id of a seat's ring span is a tier block (`kv_stream`'s `on_the_tier` over the
//! store's whole range). A load's tier blocks are read into set `load % BOUNCE_SETS` on the encoding thread, then copied
//! into the load's ring slots on the copy stream with the load's other copies. The order: the set's last copy out has
//! landed before the read writes it (`landed`, recorded on the copy stream after the load's copies); the read's fences
//! are waited before the copy out of the set is enqueued; the layer waits for the copy's ready event (`before_layer`).
//! Nothing is written back to the tier (`refuse_tier_write_back`): a streamed seat's writes stay on the card's keep tail.
//! Several seats holding tier blocks step in one pass: no deep slot exists, so no row is refused for naming one.
//!
//! **One predicate.** [`Engine::store_is_the_tier`] (the tier opened as the store) keys every place that would otherwise
//! key on a host store, on the deep queue or on role 19: the pool device's caps (a copy queue and the spill road's jobs
//! with no host extents, no store geometry), whether the engine streams a host store ([`Engine::streams_a_host_store`]),
//! the engine's spills on its device, the host bytes it registers, and the seat pool's one-region rule.

use super::pool_device::{NvidiaResolve, PageSpot, SNAPSHOT_PAGES};
use super::{Engine, EngineError, R, fail};
use crate::driver::{Event, PinnedBuffer, PinnedPlaces};
use std::sync::Arc;
use tenta_pool_runtime::deep_queue::{DiskStoreAsk, deep_slots_for};
use tenta_pool_runtime::host_copy::HostPlaces;
use tenta_pool_runtime::stage_reads::StageReads;
use tenta_pool_runtime::stream_plan::StagedRun;
use tenta_pool_runtime::{ArenaId, CopyOp, DeviceAddr, KvDisk, KvDiskGeometry, Loc, TierStaging};

/// **The bounce sets a one-depth tier's copies pass through**: two, so a load reads into one while the card copies out of
/// the other (the stream plan's two windows).
pub(crate) const BOUNCE_SETS: usize = 2;

/// **The spill road's own sets**: two, beside the streaming pass's [`BOUNCE_SETS`], so a spill's or a fill's leg never
/// writes a set a streamed pass reads (the coordinator's ruling of 2026-11-24). Set `s` of them is named by the snapshot
/// pages `2 * (BOUNCE_SETS + s) + side`, slots 4 to 7. The count is the shared road's (`tenta_pool_runtime::staged_legs`).
pub(crate) use tenta_pool_runtime::SPILL_SETS;

/// **The snapshot pages the tier's sets take** ([`SNAPSHOT_PAGES`] slots `0..TIER_SET_PAGES`): the bounce sets' and the
/// spill sets' keys and values. A transfer's named pages start past them (`TransferJobs::name_pages`).
pub(crate) const TIER_SET_PAGES: u32 = (2 * (BOUNCE_SETS + SPILL_SETS)) as u32;

/// **Whether a key/value disk tier on a card is its store itself** (one depth), from whether the card has one memory
/// (the GB10) and whether the engine streams a host store: a one-memory card with no host store spills into the disk
/// directly, a card with a host store sinks the store's slots below it (two depths, `engine::deep_store`), and a
/// discrete card with no host store has no tier.
#[must_use]
pub(crate) const fn store_is_the_tier_on(one_memory: bool, host_store: bool) -> bool {
    one_memory && !host_store
}

/// **The store slots a one-depth tier of `bytes` holds**: whole slots of every arena (`slot_bytes`, one block of each),
/// at most the ids the table has past its `first` store id (the shared [`deep_slots_for`]'s arithmetic, which is the
/// tier's file's and not the deep queue's).
#[must_use]
pub(crate) fn tier_store_slots(bytes: u64, slot_bytes: u64, first: u32) -> u32 {
    deep_slots_for(bytes, slot_bytes, first)
}

/// **The blocks one bounce set holds a side**: a ring load's store blocks at most (the store's slots, the served window's
/// `window_blocks`, the most slots a streamed cut's ring holds, `ring_most`) and **at least one split** (`split`, the
/// largest split of the window, [`largest_split_blocks`]): the ring is made of these slots too, so a load stages no more
/// tier blocks than a set holds and a ring holds a seat's widest split whatever the tier's size. `None` where a split
/// cannot fit the ring or the window (the attach is refused by name, [`one_depth_sets_refusal`]).
#[must_use]
pub(crate) fn bounce_set_slots(
    store_slots: u32,
    window_blocks: usize,
    ring_most: u32,
    split: usize,
) -> Option<u32> {
    let window = u32::try_from(window_blocks).unwrap_or(u32::MAX);
    let split = u32::try_from(split).unwrap_or(u32::MAX).max(1);
    let most = window.min(ring_most);
    (split <= most).then(|| store_slots.min(most).max(split))
}

/// **The attach's refusal of bounce sets that cannot hold one split**, a whole sentence naming the split, the ring's most
/// and the window, all in blocks.
#[must_use]
pub(crate) fn one_depth_sets_refusal(window_blocks: usize, ring_most: u32, split: usize) -> String {
    format!(
        "the key/value disk tier's bounce sets cannot hold one split of {split} blocks: a ring holds at most {ring_most} \
         and the window {window_blocks}"
    )
}

/// **The host bytes the bounce sets pin**: [`BOUNCE_SETS`] sets of `set_slots` blocks of keys and of values, a block
/// `arena_block_bytes` (one pool side's). The one figure they are allocated by and the working set prices.
#[must_use]
pub(crate) const fn bounce_sets_bytes(set_slots: u32, arena_block_bytes: u64) -> u64 {
    (2 * BOUNCE_SETS as u64)
        .saturating_mul(set_slots as u64)
        .saturating_mul(arena_block_bytes)
}

/// **The host bytes the spill sets pin**: [`SPILL_SETS`] sets of one attention layer's keys and values, `split_blocks`
/// blocks a side (the window's largest split, [`largest_split_blocks`]: a spill moves whole quanta), a block
/// `arena_block_bytes` (one pool side's). The one figure they are allocated by and the working set prices.
#[must_use]
pub(crate) const fn spill_sets_bytes(split_blocks: usize, arena_block_bytes: u64) -> u64 {
    (2 * SPILL_SETS as u64)
        .saturating_mul(split_blocks as u64)
        .saturating_mul(arena_block_bytes)
}

/// **The card a one-depth table's one-region rule is held to** (the coordinator's ruling of 2026-11-24): the most blocks
/// of `block_bytes` this model's account can ever back for one live request, `p` (the smaller of the account's cap and
/// `P`) less the `records` the seal holds whole, that one seat's own records (`seat_records`, [`one_seat_records`]) and
/// the arenas' `slack`, rounded down (too large a figure is the harmful side), at most the table's `card_range` and at
/// least one block.
#[must_use]
pub(crate) fn tier_card_blocks(
    p: u64,
    (records, seat_records, slack): (u64, u64, u64),
    block_bytes: u64,
    card_range: usize,
) -> usize {
    let backed = p
        .saturating_sub(records)
        .saturating_sub(seat_records)
        .saturating_sub(slack)
        / block_bytes.max(1);
    usize::try_from(backed)
        .unwrap_or(usize::MAX)
        .min(card_range)
        .max(1)
}

/// **One seat's own records of `P`** beside its blocks: its state page, its drafter ring where the model drafts
/// (`ring`, zero without a drafter) and its verify lane where that is a record of `P` (`verify`, zero on today's road).
#[must_use]
pub(crate) const fn one_seat_records(page: u64, ring: u64, verify: u64) -> u64 {
    page.saturating_add(ring).saturating_add(verify)
}

/// **The least card blocks the tiered request steps with** (the one-region rule's floor): the spill rule's keep tail
/// alone (the blocks its widest step writes and one more), at least one block. A store run that ends inside a split
/// needs no whole quantum on the device: the stream plan stages the split's resident blocks through the window
/// (`KvStreamPlan::of_tail_in_place`), up to a split less one block a step, the same bits.
#[must_use]
pub(crate) const fn tier_floor_blocks(keep: usize) -> usize {
    if keep == 0 { 1 } else { keep }
}

/// **The start's refusal of a tier floor the card cannot hold**, a whole sentence: the floor in blocks and positions, the
/// card blocks the account backs for one request, and the two ways out.
#[must_use]
pub(crate) fn tier_floor_refusal(floor_blocks: usize, card_blocks: usize) -> String {
    format!(
        "the key/value disk tier's floor of {floor_blocks} blocks ({} positions) is more than the {card_blocks} card \
         blocks the account backs for one request: serve a smaller window, or give more --vram",
        floor_blocks * super::CUDA_POOL_BLOCK_POSITIONS as usize
    )
}

/// **The largest split, in blocks, the card's rule answers for a row of at most `window` positions**: the split of the
/// window's own row, since the rule's split never shrinks as a row grows (a short row's grid cut is reached by doubling
/// the same base, so the longer regime starts where the shorter one ends; the test reads every row of every target).
#[must_use]
pub(crate) fn largest_split_blocks(
    target: crate::kernel::Target,
    kv_heads: u32,
    window: usize,
) -> usize {
    let len = u32::try_from(window).unwrap_or(u32::MAX).max(1);
    let split = crate::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split(
        target, kv_heads, len,
    );
    (split / super::CUDA_POOL_BLOCK_POSITIONS).max(1) as usize
}

/// **What a seal needs to open the store as the tier**: the spill rule's keep tail and quantum (blocks), and the bytes of
/// one store slot (one block of every arena).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct OneDepth {
    pub keep: usize,
    pub quantum: usize,
    pub slot_bytes: u64,
    /// The served window's blocks (a seat's longest row).
    pub window_blocks: usize,
}

/// **The sets of a card's one-depth tier**: the streaming pass's bounce sets and the spill road's own, the pages the
/// tier's queue's places own (the queue itself is the card's [`super::deep_store::NvidiaDeepQueue`], held beside the
/// transfer jobs), held here for the card's copies.
pub(crate) struct StoreTier {
    /// Each bounce set's keys and values, a block a slot (pages `2 * set + side`).
    sets: [[Arc<PinnedBuffer>; 2]; BOUNCE_SETS],
    /// Each spill set's keys and values, one layer's split a side (pages `2 * (BOUNCE_SETS + set) + side`).
    spill: [[Arc<PinnedBuffer>; 2]; SPILL_SETS],
    /// The staging the two-leg road crosses over the spill sets ([`tier_staging_of`]), what the card's
    /// `SpillQueue::tier_staging` answers.
    staging: TierStaging,
}

impl StoreTier {
    /// The staging the two-leg road crosses (`SpillQueue::tier_staging`).
    pub(crate) const fn staging(&self) -> &TierStaging {
        &self.staging
    }

    /// The host bytes every set pins, the bounce sets' and the spill sets'.
    pub(crate) fn bounce_bytes(&self) -> u64 {
        self.sets
            .iter()
            .chain(&self.spill)
            .flatten()
            .map(|buffer| buffer.len() as u64)
            .sum()
    }

    /// **The snapshot pages the sets are named by** ([`tier_set_sides`]), what a resolve of either queue lists.
    pub(crate) fn pages(&self) -> Vec<PageSpot> {
        tier_set_sides(&self.sets, &self.spill, |buffer| {
            (buffer.as_slice().as_ptr() as u64, buffer.len() as u64)
        })
    }
}

/// **The deep slots a streamed pass's rows are refused against** (`Engine::begin_streamed_step`): a two-depth tier's
/// (`deep`, below a host store: no pass maps a row naming one), none where the store is the tier (every store id is
/// read through the bounce sets, so several seats holding tier blocks step in one pass).
#[must_use]
pub(crate) fn deep_rows_refused_against(
    deep: Option<Arc<KvDiskGeometry>>,
    store_is_the_tier: bool,
) -> Option<Arc<KvDiskGeometry>> {
    deep.filter(|_| !store_is_the_tier)
}

/// **The snapshot pages the tier's sets are named by**: the `n`-th set's side `d` at slot `2 * n + d` (the bounce sets
/// first, slots 0 to 3, then the spill sets, 4 to 7), a page the whole buffer (`spot`: its address and bytes). A spill or
/// a fill names a block of a leg at its index in the leg times that side's block bytes into the page.
pub(crate) fn tier_set_sides<B>(
    sets: &[[B; 2]; BOUNCE_SETS],
    spill: &[[B; 2]; SPILL_SETS],
    spot: impl Fn(&B) -> (u64, u64),
) -> Vec<PageSpot> {
    sets.iter()
        .chain(spill)
        .flatten()
        .map(spot)
        .enumerate()
        .map(|(slot, (address, bytes))| PageSpot {
            slot: slot as u32,
            address,
            bytes,
        })
        .collect()
}

/// **The resolve of the tier's queue** (one depth's deep queue): the card's (`card`, [`super::Engine::pool_resolve`]) with
/// the tier's geometry, so the queue answers a tier id in the tier's space, and the sets' pages ([`StoreTier::pages`]) in
/// place of any other. The card's own resolve names the tier's ids exactly where the lender answers the tier's staging
/// (`TransferJobs::deep_geometry`); where it answers none a card job naming one is refused at resolve with no effect.
pub(crate) fn tier_queue_resolve(
    card: NvidiaResolve,
    tier: &KvDiskGeometry,
    pages: Vec<PageSpot>,
) -> NvidiaResolve {
    NvidiaResolve {
        disk: Some(Arc::new(tier.clone())),
        pages,
        ..card
    }
}

/// **A copy the one-depth tier's queue may take**: one side a block of the tier (`tier`; the block its offset lands in,
/// `block + offset / block_bytes`, as `DeepQueue::takes` reads it), the other a byte of a tier set's page
/// ([`SNAPSHOT_PAGES`] below [`TIER_SET_PAGES`]): a tier leg of the two-leg road, or a streamed pass's read. A copy
/// between a tier block and a card block, a host region or another tier block is no leg, refused at the card's
/// submission before the tier's queue sees it (`NvidiaCopies::legs_only`): a backstop that fences, since every error
/// of `try_submit` loses the queue. What the card cannot move is refused at its resolve (`TransferJobs::deep_geometry`).
#[must_use]
pub(crate) fn one_depth_leg(copy: &CopyOp, tier: &KvDiskGeometry) -> bool {
    let on_tier = |place: Loc| {
        let Loc::Block {
            arena,
            block,
            offset,
        } = place
        else {
            return false;
        };
        let past = tier
            .block_bytes_of(arena)
            .filter(|bytes| *bytes > 0)
            .map_or(Some(0), |bytes| u32::try_from(offset / bytes).ok());
        past.and_then(|past| block.checked_add(past))
            .is_some_and(|lands| tier.slot_of(lands).is_some())
    };
    let set_page = |place: Loc| matches!(place, Loc::Record { arena: SNAPSHOT_PAGES, slot, .. } if slot < TIER_SET_PAGES);
    (on_tier(copy.src) && set_page(copy.dst)) || (set_page(copy.src) && on_tier(copy.dst))
}

/// **The staging the two-leg road crosses on one depth** (`SpillQueue::tier_staging`): spill set `s`'s side `d` at the
/// first byte of snapshot page `2 * (BOUNCE_SETS + s) + d` (slots 4 to 7), a side `side_bytes` (the split times a pool
/// side's block bytes: the bytes a spill set's side is pinned with), and one load an attention layer, its keys and
/// values side by side (arenas `2l` and `2l + 1`, every arena of the pool).
#[must_use]
pub(crate) fn tier_staging_of(attention_layers: usize, side_bytes: u64) -> TierStaging {
    let page = |set: usize, side: usize| Loc::Record {
        arena: SNAPSHOT_PAGES,
        slot: (2 * (BOUNCE_SETS + set) + side) as u32,
        offset: 0,
    };
    TierStaging {
        sets: std::array::from_fn(|set| [page(set, 0), page(set, 1)]),
        side_bytes,
        loads: (0..attention_layers as u32)
            .map(|layer| [ArenaId(2 * layer), ArenaId(2 * layer + 1)])
            .collect(),
    }
}

/// **Reads `runs` of attention layer `layer` into bounce set `set`** through the shared reader: the layer's keys (arena
/// `2l`) to the set's first side, its values (`2l + 1`) to its second, each run at its staging slot.
fn load_into_set(
    reads: &StageReads,
    set: usize,
    layer: usize,
    runs: &[StagedRun],
) -> std::io::Result<()> {
    let layer = layer as u32;
    reads.load(set, [ArenaId(2 * layer), ArenaId(2 * layer + 1)], runs)
}

/// **The unsealed tier's file, mapped where the tier is opened** (ADR-0069 amendment of 2026-11-25, a tier read in place):
/// the GB10's kernels read pageable host memory through the host's page tables, so a mapping of the file is the file
/// cache's own pages, the bytes [`KvDisk::write`] wrote, and a decode row's tier blocks are attended where they lie, with
/// no read into a bounce set and no copy into the ring. Nothing is registered with the driver: the pages stay the
/// system's file cache, which `--nvme` names, and the card's own count does not see them. The drop waits for the card's
/// streams first (a kernel queued before it may still read the mapping; an unmap, unlike a free, waits for nothing),
/// then unmaps, then lets the tier go (field order).
pub(crate) struct MappedTier {
    card: Arc<crate::driver::Card>,
    /// **The card's copy of a run of tier blocks from the mapping into ring slots** (`copy_words16`): what a ring launch
    /// reads of a split that mixes tier and card blocks, copied by the card at its own read rate, with no read into a
    /// bounce set.
    copy: crate::driver::Function,
    _modules: Vec<Arc<crate::driver::LoadedModule>>,
    file: crate::driver::MappedFile,
    _disk: Arc<KvDisk>,
}

impl Drop for MappedTier {
    fn drop(&mut self) {
        // a refused wait (an operation that failed) leaves nothing to read the mapping
        let _ = self.card.synchronize();
    }
}

impl MappedTier {
    /// **Maps `disk`'s file for `card`'s reads in place**, or the reason it is not (a whole sentence, printed by the
    /// start): a sealed tier lends no file (its file holds ciphertext), and a card that does not read pageable memory
    /// through the host's page tables cannot read it. A tier of more slots than the attention kernels address (`kv_values` a block position's keys, their 32-bit block
    /// offset, [`crate::plugin::kernel_block_indices`]) is not read in place: a slot past them would be read at a wrapped
    /// offset inside the mapping (the ring is held to the same bound, `ring_past_the_kernels`).
    #[cfg(not(target_os = "linux"))]
    fn of(
        _card: &Arc<crate::driver::Card>,
        _disk: &Arc<KvDisk>,
        _kv_values: u64,
    ) -> Result<Self, String> {
        Err("a tier's file is mapped for a card on Linux alone".into())
    }

    /// [`Self::of`] where a file can be mapped for a card.
    #[cfg(target_os = "linux")]
    fn of(
        card: &Arc<crate::driver::Card>,
        disk: &Arc<KvDisk>,
        kv_values: u64,
    ) -> Result<Self, String> {
        let fd = disk
            .file_to_map()
            .ok_or("the tier is sealed: its file holds ciphertext, read through the copy road")?;
        if !card
            .reads_pageable_memory()
            .map_err(|error| error.to_string())?
        {
            return Err(
                "the card does not read pageable host memory through the host's page tables".into(),
            );
        }
        let geometry = disk.geometry();
        let indices = crate::plugin::kernel_block_indices(kv_values);
        if u64::from(geometry.slots) > indices {
            return Err(format!(
                "the tier's {} slots reach past the {indices} block indices the attention kernels address",
                geometry.slots
            ));
        }
        let file = crate::driver::MappedFile::read_only(fd, disk.bytes())
            .map_err(|error| error.to_string())?;
        let target = super::target_of(card).map_err(|error| error.0)?;
        let mut modules = Vec::new();
        let copy = super::e(crate::emitter::kernels::elementwise::copy_words16(target))
            .and_then(|kernel| super::load_kernel(card, kernel, &mut modules))
            .map_err(|error| error.0)?;
        Ok(Self {
            card: Arc::clone(card),
            copy,
            _modules: modules,
            file,
            _disk: Arc::clone(disk),
        })
    }

    /// **Copies `count` tier blocks of attention layer `layer`'s side `side` (0 keys, 1 values), from tier slot `slot`,
    /// into `to`** on `stream`: the slots are consecutive in the file's arena, so the run is one copy of `count` blocks of
    /// `block_bytes`.
    ///
    /// # Errors
    /// A run past the tier, a block not of whole 16-byte words, or the driver's refusal of the launch.
    pub(crate) fn copy_run(
        &self,
        tier: &KvDiskGeometry,
        (layer, side): (usize, usize),
        (slot, count): (u32, u32),
        to: &crate::driver::DeviceView<'_>,
        stream: &crate::driver::Stream,
    ) -> R<()> {
        let arena = ArenaId(
            u32::try_from(2 * layer + side)
                .map_err(|_| EngineError("an arena past a word".into()))?,
        );
        let (Some(from), Some(block)) = (tier.offset(arena, slot), tier.block_bytes_of(arena))
        else {
            return Err(EngineError(format!(
                "tier slot {slot} of arena {} lies past the tier",
                arena.0
            )));
        };
        let bytes = block * u64::from(count);
        if slot + count > tier.slots || !bytes.is_multiple_of(16) || bytes != to.len() as u64 {
            return Err(EngineError(format!(
                "a copy of {count} tier blocks from slot {slot} into {} bytes of the ring",
                to.len()
            )));
        }
        let words =
            u32::try_from(bytes / 16).map_err(|_| EngineError("a copy past a word".into()))?;
        let Some(launch) = crate::emitter::kernels::elementwise::copy_words16_launch(words) else {
            return Ok(());
        };
        self.copy
            .launch(
                launch.grid,
                launch.block,
                0,
                &[
                    crate::driver::Arg::U64(self.file.address() + from),
                    crate::driver::Arg::View(to),
                    crate::driver::Arg::U32(words),
                ],
                Some(stream),
            )
            .map_err(fail)
    }

    /// The mapped bytes (the tier file's length).
    pub(crate) const fn bytes(&self) -> usize {
        self.file.bytes()
    }

    /// **The address of slot 0 of attention layer `layer`'s keys and values** (arenas `2l` and `2l + 1`) in the mapping: a
    /// slot `s` of them lies `s` blocks past it ([`KvDiskGeometry::offset`]).
    pub(crate) fn layer_bases(&self, tier: &KvDiskGeometry, layer: usize) -> Option<(u64, u64)> {
        let base = |side: usize| {
            let arena = ArenaId(u32::try_from(2 * layer + side).ok()?);
            tier.offset(arena, 0)
                .map(|offset| self.file.address() + offset)
        };
        Some((base(0)?, base(1)?))
    }
}

/// **The streaming's reads of the tier** (one depth): the tier's geometry (the store's whole range), the queue, the
/// bounce sets, their slots and the event that says a set's last copy out landed; and the tier's file mapped for the
/// reads in place, where it is.
pub(crate) struct OneDepthReads {
    /// The tier's file mapped ([`MappedTier`]), `None` where its blocks take the copy road alone. Declared first, so the
    /// mapping is dropped before the queue and the reader.
    mapped: Option<MappedTier>,
    tier: Arc<KvDiskGeometry>,
    /// The shared reader of the tier's queue's hands into the bounce sets (a load's slice into set `load % 2`).
    reads: StageReads,
    sets: [[Arc<PinnedBuffer>; 2]; BOUNCE_SETS],
    slots: u32,
    landed: [Event; BOUNCE_SETS],
}

impl OneDepthReads {
    /// The tier's file mapped for the reads in place, `None` where every tier block takes the copy road.
    pub(crate) const fn mapped(&self) -> Option<&MappedTier> {
        self.mapped.as_ref()
    }

    /// Which block ids lie on the tier.
    pub(crate) fn tier(&self) -> &KvDiskGeometry {
        &self.tier
    }

    /// Side `side` (0 keys, 1 values) of bounce set `set`: what a load's tier blocks are copied out of.
    pub(crate) fn set(&self, set: usize, side: usize) -> &PinnedBuffer {
        &self.sets[set % BOUNCE_SETS][side]
    }

    /// The event recorded on the copy stream after the copies out of set `set`.
    pub(crate) fn landed(&self, set: usize) -> &Event {
        &self.landed[set % BOUNCE_SETS]
    }

    /// **Reads `runs` of attention layer `layer` into set `set`**, once the copies out of its last load landed, through
    /// the shared reader ([`StageReads::load`], the tier queue's own hands): on return the set holds the blocks and the
    /// copy into the ring may be enqueued.
    ///
    /// # Errors
    /// More blocks than a set holds, the driver's refusal of the wait, or the reader's refusal.
    pub(crate) fn read(&self, set: usize, layer: usize, runs: &[StagedRun]) -> R<()> {
        let blocks: u32 = runs.iter().map(|run| run.count).sum();
        if blocks > self.slots {
            return Err(EngineError(format!(
                "a load reads {blocks} blocks of the key/value disk tier and a bounce set holds {}",
                self.slots
            )));
        }
        self.landed(set).synchronize().map_err(fail)?;
        load_into_set(&self.reads, set, layer, runs).map_err(|error| {
            EngineError(format!(
                "the read of attention layer {layer} from the key/value disk tier: {error}"
            ))
        })
    }
}

/// **An engine that opens its pool's store as the one-depth tier** (the hybrid [`Engine`] and the dense
/// `crate::dense::DenseEngine`): what the one body below reads of it, so both engines open the tier, answer its words and
/// price its sets by the same functions, each engine's methods one-line callers of them.
pub(crate) trait OneDepthEngine {
    /// The engine's card.
    fn tier_card(&self) -> &Arc<crate::driver::Card>;
    /// The card's transfer jobs, where the tier's queue and sets are held.
    fn tier_transfer(&self) -> &super::transfer::TransferJobs;
    /// The same, to hold the tier's queue and sets.
    fn tier_transfer_mut(&mut self) -> &mut super::transfer::TransferJobs;
    /// The engine's streamed key/value history.
    fn tier_kv(&self) -> &super::kv_stream::KvStreamSide;
    /// The same, to open the one-depth reads.
    fn tier_kv_mut(&mut self) -> &mut super::kv_stream::KvStreamSide;
    /// The engine's limits: its blocks a seat, rows a step and pool blocks.
    fn tier_limits(&self) -> &super::EngineLimits;
    /// The attention's key heads.
    fn tier_kv_heads(&self) -> u32;
    /// The attention's head width.
    fn tier_head_dim(&self) -> u32;
    /// The layers whose key/value blocks the pool holds.
    fn tier_cached_layers(&self) -> usize;
    /// The bytes one block takes in one pool (a layer's keys or its values), the encoding's own.
    fn tier_block_bytes(&self) -> usize;
    /// Where the engine's blocks lie.
    fn tier_resolve(&self) -> NvidiaResolve;
    /// **Streams the blocks past the pool through the KV rings alone** (no host store): the engine's
    /// `enable_streaming(total_blocks, ring_slots, part_rows, false)`.
    ///
    /// # Errors
    /// The engine's refusal to stream.
    fn tier_enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
    ) -> R<()>;
}

/// **Whether `engine` streams a host store** (role 19): it streams, and its store is not the tier.
pub(crate) fn streams_a_host_store_of<E: OneDepthEngine + ?Sized>(engine: &E) -> bool {
    engine.tier_kv().streaming.is_some() && !store_is_the_tier_of(engine)
}

/// **Whether `engine`'s store would be the tier itself** ([`store_is_the_tier_on`] of its card and its host store).
pub(crate) fn store_can_be_the_tier_of<E: OneDepthEngine + ?Sized>(engine: &E) -> bool {
    !store_is_the_tier_of(engine)
        && store_is_the_tier_on(
            engine.tier_card().info().integrated,
            streams_a_host_store_of(engine),
        )
}

/// **The store is the tier** (the module's one predicate): `engine` opened its pool's store as the disk tier
/// ([`open_store_as_the_tier_of`]).
pub(crate) fn store_is_the_tier_of<E: OneDepthEngine + ?Sized>(engine: &E) -> bool {
    engine.tier_transfer().store_tier().is_some()
}

/// The host bytes `engine`'s bounce and spill sets pin (zero where the store is not the tier).
pub(crate) fn bounce_bytes_of<E: OneDepthEngine + ?Sized>(engine: &E) -> u64 {
    engine
        .tier_transfer()
        .store_tier()
        .map_or(0, StoreTier::bounce_bytes)
}

/// **What a seal opens `engine`'s store as the tier with** ([`OneDepth`]), `None` where the store would not be the tier:
/// the keep tail of the widest step and one block more, the quantum of the largest split a row of the window can take
/// ([`largest_split_blocks`]), and one block of every cached layer's keys and values in the pool's own encoding.
///
/// # Errors
/// The card's split rule refused.
pub(crate) fn one_depth_of<E: OneDepthEngine + ?Sized>(engine: &E) -> R<Option<OneDepth>> {
    if !store_can_be_the_tier_of(engine) {
        return Ok(None);
    }
    let block = super::CUDA_POOL_BLOCK_POSITIONS as usize;
    let limits = engine.tier_limits();
    Ok(Some(OneDepth {
        keep: limits.max_rows.div_ceil(block) + 1,
        quantum: largest_split_blocks(
            super::target_of(engine.tier_card())?,
            engine.tier_kv_heads(),
            limits.max_blocks * block,
        ),
        slot_bytes: 2 * engine.tier_cached_layers() as u64 * engine.tier_block_bytes() as u64,
        window_blocks: limits.max_blocks,
    }))
}

/// **Opens `table`'s store as `engine`'s key/value disk tier** (one depth): the tier's file over the store's whole range,
/// `ask`'s directory and seal, [`BOUNCE_SETS`] bounce sets of [`bounce_set_slots`] blocks a side (a ring of at most
/// `ring_most` slots) pinned now as the queue's places, the shared queue over both, held beside the card's transfer
/// jobs, and the engine streaming its pool through the KV rings alone, its store ids read from the tier
/// ([`OneDepthReads`]); the rings are records of `P`, made where a seat first streams.
///
/// # Errors
/// A second tier, an engine whose store is not the tier, a table with no store, a file the directory refuses, a set
/// the driver refuses, the queue's thread refused, or the engine's refusal to stream.
pub(crate) fn open_store_as_the_tier_of<E: OneDepthEngine + ?Sized>(
    engine: &mut E,
    table: &tenta_cache::BlockTable,
    ask: &DiskStoreAsk,
    ring_most: u32,
) -> R<()> {
    if store_is_the_tier_of(engine) || engine.tier_transfer().deep_geometry().is_some() {
        return Err(EngineError(
            "a second key/value disk tier on one pool".into(),
        ));
    }
    if !store_can_be_the_tier_of(engine) {
        return Err(EngineError(
            "the store is the key/value disk tier only on a one-memory card with no host store"
                .into(),
        ));
    }
    let slots = u32::try_from(table.store_slots())
        .ok()
        .filter(|slots| *slots > 0)
        .ok_or_else(|| EngineError("the store that is the disk tier holds no slot".into()))?;
    if table.store_base() as usize != engine.tier_limits().pool_blocks {
        return Err(EngineError(format!(
            "the store that is the disk tier starts at id {} and the card's pool holds {} blocks",
            table.store_base(),
            engine.tier_limits().pool_blocks
        )));
    }
    let arenas = 2 * engine.tier_cached_layers();
    let geometry = KvDiskGeometry {
        first: table.store_base(),
        slots,
        block_bytes: vec![engine.tier_block_bytes() as u64; arenas],
    };
    let disk = KvDisk::create(&ask.directory, geometry)
        // sealed exactly where the plan asks it (role 21's `parameters[1]`): unsealed by default, the owner's rule
        .and_then(|disk| if ask.sealed { disk.sealed() } else { Ok(disk) })
        .map(Arc::new)
        .map_err(|error| {
            EngineError(format!(
                "the key/value disk tier's file in {} could not be made: {error}",
                ask.directory.display()
            ))
        })?;
    let split = largest_split_blocks(
        super::target_of(engine.tier_card())?,
        engine.tier_kv_heads(),
        engine.tier_limits().max_blocks * super::CUDA_POOL_BLOCK_POSITIONS as usize,
    );
    let set_slots = bounce_set_slots(slots, engine.tier_limits().max_blocks, ring_most, split)
        .ok_or_else(|| {
            EngineError(one_depth_sets_refusal(
                engine.tier_limits().max_blocks,
                ring_most,
                split,
            ))
        })?;
    let set_bytes = set_slots as usize * engine.tier_block_bytes();
    let spill_bytes = split * engine.tier_block_bytes();
    // one kind of set: plain pinned writable pages, allocated, touched and registered once here, priced once
    // (`bounce_sets_bytes`, `spill_sets_bytes`); the reads fill the bounce sets from the tier, a spill's and a fill's
    // legs pass through the spill sets
    let pinned = |bytes: usize| -> R<[Arc<PinnedBuffer>; 2]> {
        Ok([
            Arc::new(engine.tier_card().alloc_pinned(bytes).map_err(fail)?),
            Arc::new(engine.tier_card().alloc_pinned(bytes).map_err(fail)?),
        ])
    };
    let sets = [pinned(set_bytes)?, pinned(set_bytes)?];
    let spill = [pinned(spill_bytes)?, pinned(spill_bytes)?];
    // the staging the two-leg road crosses (`SpillQueue::tier_staging`): the spill sets as pinned here, a load a layer
    let staging = tier_staging_of(engine.tier_cached_layers(), spill_bytes as u64);
    let tier = StoreTier {
        sets,
        spill,
        staging,
    };
    let places = PinnedPlaces::of(
        tier.sets
            .iter()
            .chain(&tier.spill)
            .flatten()
            .map(Arc::clone)
            .collect(),
    );
    let places: Arc<dyn HostPlaces> = Arc::new(places);
    // the tier's queue is the card's deep queue (`NvidiaCopies::beside`): it answers the tier's ids through the
    // tier's space and names every set as a snapshot page; a card block is no place of its
    let resolve = tier_queue_resolve(engine.tier_resolve(), disk.geometry(), tier.pages());
    let deep = super::deep_store::NvidiaDeepQueue::start(
        resolve,
        Arc::clone(&places),
        Arc::clone(&disk),
        super::deep_store::limits(),
    )
    .map_err(|error| EngineError(format!("the disk tier's copy thread was refused: {error}")))?;
    let address = |buffer: &Arc<PinnedBuffer>| DeviceAddr(buffer.as_slice().as_ptr() as u64);
    let stage = tier.sets.each_ref().map(|set| set.each_ref().map(address));
    let reader = StageReads::over(&deep, places, stage)
        .map_err(|error| EngineError(format!("the disk tier's reader: {error:?}")))?
        .ok_or_else(|| EngineError("the disk tier's queue has no reader".into()))?;
    // the pool streams through the rings alone: no block past the card's lives in host memory
    let part_rows = u32::try_from(engine.tier_limits().max_rows).unwrap_or(u32::MAX);
    engine.tier_enable_streaming(engine.tier_limits().pool_blocks, set_slots, part_rows)?;
    let event = || engine.tier_card().create_event().map_err(fail);
    // **the read in place** (an unsealed tier on a card that reads pageable memory): the file mapped once, here, before
    // the start lines; nothing is mapped while serving
    let kv_values = u64::from(engine.tier_kv_heads()) * u64::from(engine.tier_head_dim());
    let mapped = match MappedTier::of(engine.tier_card(), &disk, kv_values) {
        Ok(mapped) => {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store read_in_place mapped={} registered=0 (the tier's file pages, read by \
                 the card where they lie, priced as the file's)",
                mapped.bytes()
            );
            Some(mapped)
        }
        Err(reason) => {
            eprintln!(
                "tenta-backend-nvidia kv_disk_store read_in_place=off reason=\"{reason}\" (every tier block takes the \
                 copy road)"
            );
            None
        }
    };
    let reads = OneDepthReads {
        mapped,
        tier: Arc::new(disk.geometry().clone()),
        reads: reader,
        sets: tier.sets.clone(),
        slots: set_slots,
        landed: [event()?, event()?],
    };
    debug_assert_eq!(
        tier.bounce_bytes(),
        bounce_sets_bytes(set_slots, engine.tier_block_bytes() as u64)
            + spill_sets_bytes(split, engine.tier_block_bytes() as u64)
    );
    // every spill side is one piece of the staging's side bytes
    let staging = tier.staging();
    debug_assert!(
        tier.spill
            .iter()
            .flatten()
            .all(|side| side.len() as u64 == staging.side_bytes)
    );
    eprintln!(
        "tenta-backend-nvidia kv_disk_store depth=one asked={} slots={slots} first={} sealed={} bounce_sets={BOUNCE_SETS} \
             set_slots={set_slots} spill_sets={SPILL_SETS} split={split} side_bytes={} loads={} bounce_bytes={}",
        ask.bytes,
        table.store_base(),
        ask.sealed,
        staging.side_bytes,
        staging.loads.len(),
        tier.bounce_bytes()
    );
    engine.tier_transfer_mut().hold_deep_store(deep);
    engine.tier_transfer_mut().hold_store_tier(tier);
    match engine.tier_kv_mut().streaming.as_mut() {
        Some(streaming) => streaming.open_one_depth(reads),
        None => Err(EngineError("the one-depth tier streams nothing".into())),
    }
}

impl OneDepthEngine for Engine {
    fn tier_card(&self) -> &Arc<crate::driver::Card> {
        &self.card
    }

    fn tier_transfer(&self) -> &super::transfer::TransferJobs {
        &self.transfer
    }

    fn tier_transfer_mut(&mut self) -> &mut super::transfer::TransferJobs {
        &mut self.transfer
    }

    fn tier_kv(&self) -> &super::kv_stream::KvStreamSide {
        &self.kv
    }

    fn tier_kv_mut(&mut self) -> &mut super::kv_stream::KvStreamSide {
        &mut self.kv
    }

    fn tier_limits(&self) -> &super::EngineLimits {
        &self.limits
    }

    fn tier_kv_heads(&self) -> u32 {
        self.shape.kv_heads
    }

    fn tier_head_dim(&self) -> u32 {
        self.shape.head_dim
    }

    fn tier_cached_layers(&self) -> usize {
        self.cached_layers()
    }

    fn tier_block_bytes(&self) -> usize {
        self.pool_block_bytes
    }

    fn tier_resolve(&self) -> NvidiaResolve {
        self.pool_resolve()
    }

    fn tier_enable_streaming(
        &mut self,
        total_blocks: usize,
        ring_slots: u32,
        part_rows: u32,
    ) -> R<()> {
        self.enable_streaming(total_blocks, ring_slots, part_rows, false)
    }
}

impl Engine {
    /// **Whether this engine streams a host store** ([`streams_a_host_store_of`]).
    pub(crate) fn streams_a_host_store(&self) -> bool {
        streams_a_host_store_of(self)
    }

    /// **The store is the tier** ([`store_is_the_tier_of`]).
    pub(crate) fn store_is_the_tier(&self) -> bool {
        store_is_the_tier_of(self)
    }

    /// The host bytes the bounce sets pin ([`bounce_bytes_of`]).
    pub(crate) fn bounce_bytes(&self) -> u64 {
        bounce_bytes_of(self)
    }

    /// **What a seal opens the store as the tier with** ([`one_depth_of`]).
    ///
    /// # Errors
    /// The card's split rule refused.
    pub(crate) fn one_depth(&self) -> R<Option<OneDepth>> {
        one_depth_of(self)
    }

    /// **Opens `table`'s store as the key/value disk tier** ([`open_store_as_the_tier_of`]).
    ///
    /// # Errors
    /// As [`open_store_as_the_tier_of`].
    pub(crate) fn open_store_as_the_tier(
        &mut self,
        table: &tenta_cache::BlockTable,
        ask: &DiskStoreAsk,
        ring_most: u32,
    ) -> R<()> {
        open_store_as_the_tier_of(self, table, ask, ring_most)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::pool_device::SNAPSHOT_PAGES;
    use tenta_pool_runtime::host_copy::DISK_SPACE;

    /// **A mapped tier's run is copied by the card from the file's pages, a sealed tier is never mapped** (the GB10):
    /// an unsealed tier of 8 slots of 4 KiB in two layers is mapped (`MappedTier::of`), blocks 12 to 15 of layer 1's
    /// values are written to the file after the mapping, and the card's copy of slots 2 to 4 (`MappedTier::copy_run`)
    /// lands their bytes in device memory, bit for bit; the same tier sealed is refused its mapping by name.
    ///
    /// **Mutation.** Copy from the run's arena 0 (keys) in `copy_run`: the bytes differ.
    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "a GPU process: opens the GB10; writes a tier file under runtime/target/"]
    fn a_mapped_tiers_run_is_copied_by_the_card_and_a_sealed_tier_is_not_mapped() {
        let driver = crate::driver::Driver::load().expect("the driver");
        let card = driver.open(0).expect("a card");
        if !card.reads_pageable_memory().expect("the attributes") {
            eprintln!("skipped: the card does not read pageable memory");
            return;
        }
        let directory =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/mapped-tier-test");
        std::fs::create_dir_all(&directory).expect("the directory");
        let geometry = || KvDiskGeometry {
            first: 10,
            slots: 8,
            block_bytes: vec![4_096; 4],
        };
        let disk = Arc::new(KvDisk::create(&directory, geometry()).expect("the tier"));
        let mapped = MappedTier::of(&card, &disk, 128).expect("the unsealed tier is mapped");
        let bytes: Vec<u8> = (0..4 * 4_096).map(|at| (at * 7 % 253) as u8).collect();
        disk.write(ArenaId(3), 12, 0, &bytes)
            .expect("written after the mapping");
        let ring = card.alloc(3 * 4_096).expect("a ring");
        let stream = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let view = ring.view(0, 3 * 4_096).expect("the slots");
        mapped
            .copy_run(disk.geometry(), (1, 1), (2, 3), &view, &stream)
            .expect("the copy");
        stream.synchronize().expect("landed");
        let mut landed = vec![0_u8; 3 * 4_096];
        ring.read(&mut landed).expect("read back");
        assert_eq!(
            landed,
            bytes[..3 * 4_096],
            "the run's bytes, from the file's pages"
        );
        let sealed = Arc::new(
            KvDisk::create(&directory, geometry())
                .and_then(KvDisk::sealed)
                .expect("a sealed tier"),
        );
        let refused = MappedTier::of(&card, &sealed, 128)
            .err()
            .expect("a sealed tier is not mapped");
        assert!(refused.contains("sealed"), "{refused}");
    }

    /// **A tiered request holding its floor on the card gives none of it** (`BlockTable::tier_gives` through the room it
    /// leaves another request): a card of 8 blocks of 16 positions, a tier of 12 slots, a keep of 2 (a floor of 2). The
    /// tiered request of 10 blocks with its keep of 2 written on the card leaves the 6 free card blocks alone; one block
    /// more on the card gives exactly that one.
    ///
    /// **Mutation.** Make the floor a block less than the keep: the first room reads 7; put the quantum but one back
    /// (a quantum of 2): the second reads 5.
    #[test]
    fn a_tiered_seat_at_its_keep_gives_no_card_block() {
        use tenta_cache::{BlockTable, CacheGeometry};
        let keep = 2;
        let floor = tier_floor_blocks(keep);
        assert_eq!(floor, 2);
        let geometry = CacheGeometry::new(256, 4, 8, 16).expect("a geometry");
        let mut table = BlockTable::pooled(geometry, 8).expect("a pool");
        table.add_store(12).expect("the tier");
        table.hold_the_store_for_one_region(8, floor).expect("set");
        table.reserve(0, 160).expect("ten blocks: tiered");
        assert_eq!(table.tiered_region(), Some(0));
        table.map_through(0, 32).expect("the keep on the card");
        assert_eq!(table.free_blocks(), 6);
        assert_eq!(table.room_for(1), Ok(6), "the free card blocks, none given");
        table.map_through(0, 48).expect("one block more");
        assert_eq!(
            table.room_for(1),
            Ok(6),
            "five free and the one above the floor"
        );
        assert_eq!(tier_floor_blocks(0), 1, "at least one block");
    }

    /// **The largest split is the largest the rule answers for any row of the window**: on every target and key-head
    /// count, at windows inside and past the long-row regime, against every row length in 16-position steps.
    ///
    /// **Mutation.** Read a shorter row than the window's (half of it, or the short regime's longest): a row fails.
    #[test]
    fn the_largest_split_is_the_rule_s_largest_over_the_window() {
        use crate::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split;
        use crate::kernel::Target;
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            for kv_heads in [1, 2, 4, 8] {
                for window in [4_096_usize, 32_768, 40_960, 131_072] {
                    let most = (16..=window)
                        .step_by(16)
                        .map(|len| {
                            (paged_flash_decode_effective_split(target, kv_heads, len as u32)
                                / super::super::CUDA_POOL_BLOCK_POSITIONS)
                                .max(1) as usize
                        })
                        .max()
                        .expect("a row");
                    assert_eq!(
                        largest_split_blocks(target, kv_heads, window),
                        most,
                        "{target:?} {kv_heads} {window}"
                    );
                }
            }
        }
    }

    /// **The store is the tier exactly on a one-memory card with no host store**: the GB10 without role 19 (one depth);
    /// a card with a host store keeps its tier below it (two depths), and a discrete card without one has none.
    ///
    /// **Mutation.** Drop either term: one of the four rows fails.
    #[test]
    fn the_store_is_the_tier_on_one_memory_without_a_host_store() {
        for (one_memory, host_store, is) in [
            (true, false, true),
            (true, true, false),
            (false, true, false),
            (false, false, false),
        ] {
            assert_eq!(
                store_is_the_tier_on(one_memory, host_store),
                is,
                "one memory {one_memory}, host store {host_store}"
            );
        }
    }

    /// **The tier's bytes hold whole slots of every arena, within the table's ids**: 64 MiB of 128 KiB slots are 512, a
    /// byte short of a slot is one fewer, bytes of no slot none, and a store whose ids would pass the table's last is cut
    /// there.
    ///
    /// **Mutation.** Round a part slot up, or drop the ids' cut: this fails.
    #[test]
    fn a_tiers_bytes_hold_whole_slots_within_the_tables_ids() {
        let slot = 128 << 10;
        assert_eq!(tier_store_slots(64 << 20, slot, 128), 512);
        assert_eq!(tier_store_slots((64 << 20) - 1, slot, 128), 511);
        assert_eq!(tier_store_slots(slot - 1, slot, 128), 0);
        let first = tenta_cache::capacity::UNMAPPED - 11;
        assert_eq!(tier_store_slots(64 << 20, slot, first), 10);
        assert_eq!(tier_store_slots(64 << 20, 0, 128), 0);
    }

    /// **A bounce set holds a ring load's store blocks at most and one split at least**: the store's slots, the window's
    /// blocks, the ring's most bound it above; a tier smaller than a split still makes sets of a split; a split past the
    /// ring or the window is refused (the attach's sentence names the three figures).
    ///
    /// **Mutation.** Leave out any of the three bounds, the split's floor, or the refusal: one row fails.
    #[test]
    fn a_bounce_set_holds_a_ring_loads_blocks_at_most_and_a_split_at_least() {
        assert_eq!(bounce_set_slots(512, 256, 4096, 16), Some(256));
        assert_eq!(bounce_set_slots(100, 256, 4096, 16), Some(100));
        assert_eq!(bounce_set_slots(u32::MAX, usize::MAX, 4096, 16), Some(4096));
        assert_eq!(
            bounce_set_slots(4, 256, 4096, 16),
            Some(16),
            "a small tier: one split"
        );
        assert_eq!(
            bounce_set_slots(512, 256, 8, 16),
            None,
            "a ring smaller than a split"
        );
        assert_eq!(
            bounce_set_slots(512, 8, 4096, 16),
            None,
            "a window smaller than a split"
        );
        assert_eq!(
            one_depth_sets_refusal(8, 4096, 16),
            "the key/value disk tier's bounce sets cannot hold one split of 16 blocks: a ring holds at most 4096 and \
             the window 8"
        );
    }

    /// **The one-region rule's card is what the budget backs beside the seal's records and one seat's smallest**: 64 MiB
    /// less 4 MiB of records, a 1 MiB page and 1 MiB of slack backs 464 blocks of 128 KiB; a larger budget is cut to the
    /// table's card, and one that backs nothing still names one block (the setter refuses none).
    ///
    /// **Mutation.** Leave the seat's page or the slack out, or the table's cut: a row fails.
    #[test]
    fn the_one_region_card_is_what_the_budget_backs() {
        let block = 128 << 10;
        let records = (4 << 20, 1 << 20, 1 << 20);
        assert_eq!(tier_card_blocks(64 << 20, records, block, 4096), 464);
        assert_eq!(tier_card_blocks(1 << 40, records, block, 4096), 4096);
        assert_eq!(tier_card_blocks(1 << 20, records, block, 4096), 1);
    }

    /// A card's resolve with no tier, as [`super::super::pool_device::resolve_of`] reads it on a card without one: two
    /// pools of `card` blocks of `block` bytes, no host store, no tier geometry and no page. One depth's names the tier
    /// beside it exactly where the staging is answered ([`crate::engine::transfer::tier_named`]).
    fn card_resolve(card: u32, block: u64) -> NvidiaResolve {
        NvidiaResolve {
            pools: vec![1 << 40, 2 << 40],
            block_bytes: block,
            arena_block_bytes: Vec::new(),
            resident: card,
            store: None,
            pages: Vec::new(),
            mapped: card,
            disk: None,
        }
    }

    /// **Pages of host memory for the tier's eight sets** (each set side `blocks(page)` blocks of `block`), as the open's
    /// [`StoreTier`] holds them: `(bounce, spill)`, keys then values a set.
    type Sides = ([[Vec<u8>; 2]; BOUNCE_SETS], [[Vec<u8>; 2]; SPILL_SETS]);
    fn set_memory(bounce_blocks: usize, spill_blocks: usize, block: usize) -> Sides {
        let side = |blocks: usize| [vec![0_u8; blocks * block], vec![0_u8; blocks * block]];
        (
            [side(bounce_blocks), side(bounce_blocks)],
            [side(spill_blocks), side(spill_blocks)],
        )
    }

    /// A page's address and bytes, as [`StoreTier::pages`] reads a pinned buffer.
    fn spot(page: &[u8]) -> (u64, u64) {
        (page.as_ptr() as u64, page.len() as u64)
    }

    /// **A spill set's place resolves where the cut names it, on the card's queue and the deep queue alike**, each read
    /// through the functions the engine builds them with: the deep queue's resolve is [`tier_queue_resolve`] of
    /// [`tier_set_sides`] (the open), the card's lists [`crate::engine::transfer::card_queue_pages`] of the same pages
    /// and a job's named page (`TransferJobs::with_queue`). Spill set `s`'s side `d` is snapshot page
    /// `2 * (BOUNCE_SETS + s) + d` (slots 4 to 7), a block of a leg at its index in the leg times that side's block bytes, at the address
    /// of that very buffer; a byte past the page is no place; a job's page follows at slot 8.
    ///
    /// **Mutation.** Chain the spill sets before the bounce sets, drop the tier's pages from the card's list, or offset a
    /// block by the set's bytes: this fails.
    #[test]
    fn a_spill_set_place_resolves_at_its_leg_index_on_both_queues() {
        use tenta_pool_runtime::Resolve;
        const BLOCK: u64 = 4096;
        let split = 5_u64;
        let (bounce, spill) = set_memory(3, split as usize, BLOCK as usize);
        let tier = KvDiskGeometry {
            first: 8,
            slots: 16,
            block_bytes: vec![BLOCK; 2],
        };
        let pages = tier_set_sides(&bounce, &spill, |page| spot(page));
        let deep = tier_queue_resolve(card_resolve(8, BLOCK), &tier, pages.clone());
        let job_page = PageSpot {
            slot: TIER_SET_PAGES,
            address: 7 << 40,
            bytes: BLOCK,
        };
        // the card's resolve where the pool reads the staging (the two-leg road): the tier named through the gate
        let card = NvidiaResolve {
            pages: crate::engine::transfer::card_queue_pages(Some(pages), &[(3, job_page)]),
            disk: crate::engine::transfer::tier_named(Some(Arc::new(tier.clone())), true, true),
            ..card_resolve(8, BLOCK)
        };
        assert_eq!(TIER_SET_PAGES, 8);
        for (name, resolve) in [("deep", &deep), ("card", &card)] {
            for (set, sides) in spill.iter().enumerate() {
                for (side, page) in sides.iter().enumerate() {
                    let slot = (2 * (BOUNCE_SETS + set) + side) as u32;
                    let base = page.as_ptr() as u64;
                    for index in [0, split - 1] {
                        let place = Loc::Record {
                            arena: SNAPSHOT_PAGES,
                            slot,
                            offset: index * BLOCK,
                        };
                        assert_eq!(
                            resolve.resolve(place),
                            Some(DeviceAddr(base + index * BLOCK)),
                            "{name}: set {set} side {side} block {index}"
                        );
                    }
                    let past = Loc::Record {
                        arena: SNAPSHOT_PAGES,
                        slot,
                        offset: split * BLOCK,
                    };
                    assert_eq!(resolve.resolve(past), None, "{name}: past the page");
                }
            }
            let bounce_keys = Loc::Record {
                arena: SNAPSHOT_PAGES,
                slot: 2,
                offset: 0,
            };
            assert_eq!(
                resolve.resolve(bounce_keys),
                Some(DeviceAddr(bounce[1][0].as_ptr() as u64)),
                "{name}: bounce set 1's keys"
            );
        }
        let job = Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot: TIER_SET_PAGES,
            offset: 0,
        };
        assert_eq!(card.resolve(job), Some(DeviceAddr(7 << 40)), "a job's page");
        // both answer a tier id in the tier's space, at the same place
        let tier_block = Loc::Block {
            arena: ArenaId(1),
            block: 9,
            offset: 0,
        };
        assert!(
            deep.resolve(tier_block)
                .is_some_and(|at| at.0 & DISK_SPACE != 0)
        );
        assert_eq!(card.resolve(tier_block), deep.resolve(tier_block));
    }

    /// **On one depth the card's resolve names the tier ids exactly where the staging is answered**, its geometry the
    /// gate's ([`crate::engine::transfer::tier_named`], what `TransferJobs::deep_geometry` answers): with no staging
    /// answered a card-block-to-tier-id move (a single-leg spill into the store) is refused at resolve, nothing made;
    /// with the staging answered the card's resolve cuts it as the deep queue's does, in the tier's space, every arena in
    /// order, so the two-leg cut gets a tier leg's pieces; a tier below a host store is named either way.
    /// [`one_depth_leg`] (the backstop at the card's submission) admits a copy between a set page and a tier block
    /// either way and refuses one between a tier block and a card block, a host region, another tier block or a job's
    /// page.
    ///
    /// **Mutation.** Name one depth's tier with no staging, leave it off with the staging answered, or admit a card
    /// block as a leg: this fails.
    #[test]
    fn only_a_leg_through_a_tier_set_is_the_tier_queues_on_one_depth() {
        use tenta_pool_runtime::{HostRegionId, expand_moves};
        const BLOCK: u64 = 4096;
        let tier = KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![BLOCK; 2],
        };
        let arenas = [ArenaId(0), ArenaId(1)];
        let deep = tier_queue_resolve(card_resolve(8, BLOCK), &tier, Vec::new());
        let gated = |one_depth, staging_answered| NvidiaResolve {
            disk: crate::engine::transfer::tier_named(
                Some(Arc::new(tier.clone())),
                one_depth,
                staging_answered,
            ),
            ..card_resolve(8, BLOCK)
        };
        // one depth, no staging answered: refused at resolve, nothing made
        let unread = gated(true, false);
        assert_eq!(unread.disk, None);
        assert!(expand_moves(&[(2, 9), (3, 10)], &arenas, &unread, u64::MAX).is_err());
        assert!(expand_moves(&[(9, 2)], &arenas, &unread, u64::MAX).is_err());
        // a tier below a host store is named, staging or not
        assert!(gated(false, false).disk.is_some());
        let card = gated(true, true);
        assert_eq!(
            expand_moves(&[(2, 9), (3, 10)], &arenas, &card, u64::MAX),
            expand_moves(&[(2, 9), (3, 10)], &arenas, &deep, u64::MAX),
            "the card's cut is the deep queue's"
        );
        let cut = expand_moves(&[(2, 9), (3, 10)], &arenas, &card, u64::MAX).expect("a cut");
        let shape: Vec<_> = cut
            .copies
            .iter()
            .map(|copy| match (copy.src, copy.dst) {
                (
                    Loc::Block {
                        arena: from, block, ..
                    },
                    Loc::Block {
                        arena: to,
                        block: id,
                        ..
                    },
                ) => {
                    assert_eq!(from, to);
                    (from.0, block, id, copy.bytes)
                }
                other => panic!("{other:?}"),
            })
            .collect();
        assert_eq!(shape, vec![(0, 2, 9, 2 * BLOCK), (1, 2, 9, 2 * BLOCK)]);
        assert_eq!(
            cut.touches
                .iter()
                .filter(|(start, _)| start.0 & DISK_SPACE != 0)
                .count(),
            2,
            "each arena's tier piece is in the tier's space"
        );
        assert!(expand_moves(&[(2, 12)], &arenas, &card, u64::MAX).is_err());
        // a card's resolve with no tier: the same ids are no place
        let no_tier = card_resolve(8, BLOCK);
        assert!(expand_moves(&[(2, 9), (3, 10)], &arenas, &no_tier, u64::MAX).is_err());
        assert!(expand_moves(&[(9, 2)], &arenas, &no_tier, u64::MAX).is_err());
        // what the tier's queue takes
        let id = |block| Loc::Block {
            arena: ArenaId(0),
            block,
            offset: 0,
        };
        let page = |slot| Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot,
            offset: 0,
        };
        let copy = |src, dst| CopyOp {
            src,
            dst,
            bytes: BLOCK,
        };
        let region = Loc::Region {
            region: HostRegionId(1),
            offset: 0,
        };
        assert!(one_depth_leg(&copy(page(4), id(9)), &tier));
        assert!(one_depth_leg(&copy(id(11), page(7)), &tier));
        assert!(one_depth_leg(&copy(id(8), page(0)), &tier), "a read");
        for (name, refused) in [
            ("card block", copy(id(2), id(9))),
            ("to a card block", copy(id(9), id(2))),
            ("region", copy(region, id(9))),
            ("tier to tier", copy(id(9), id(10))),
            ("a job's page", copy(page(TIER_SET_PAGES), id(9))),
            ("no tier id", copy(page(4), id(2))),
        ] {
            assert!(!one_depth_leg(&refused, &tier), "{name}");
        }
    }

    /// **A spill set's leg lands on the tier and back bit for bit through the card's deep queue**: the queue one depth
    /// opens ([`super::super::deep_store::NvidiaDeepQueue`] over the tier's file, every set a place, its resolve
    /// [`tier_queue_resolve`] of [`tier_set_sides`]), a block of spill set 0's keys (slot 4, the leg's second block)
    /// written to tier block 9, then read back into spill set 1's keys (slot 6) at the leg's first block; nothing else
    /// written.
    ///
    /// **Mutation.** Name spill set 0 by slot 0, or offset the leg's block by a whole page: this fails.
    #[test]
    fn a_spill_set_leg_lands_on_the_tier_and_back_through_the_deep_queue() {
        use tenta_pool_runtime::Submitted;
        const BLOCK: usize = 4096;
        let tier = KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![BLOCK as u64; 2],
        };
        let disk = Arc::new(KvDisk::create(&std::env::temp_dir(), tier.clone()).expect("the tier"));
        let (mut bounce, mut spill) = set_memory(2, 2, BLOCK);
        for (at, byte) in spill[0][0].iter_mut().enumerate() {
            *byte = (at % 251) as u8 | 1;
        }
        let pages = tier_set_sides(&bounce, &spill, |page| spot(page));
        let runs: Vec<(*mut u8, u64)> = bounce
            .iter_mut()
            .chain(spill.iter_mut())
            .flatten()
            .map(|page| (page.as_mut_ptr(), page.len() as u64))
            .collect();
        let places: Arc<dyn HostPlaces> = Arc::new(PinnedPlaces::over(runs));
        let mut deep = super::super::deep_store::NvidiaDeepQueue::start(
            tier_queue_resolve(card_resolve(8, BLOCK as u64), &tier, pages),
            places,
            disk,
            super::super::deep_store::limits(),
        )
        .expect("the queue");
        let wait = std::time::Duration::from_secs(20);
        let page = |slot, index: u64| Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot,
            offset: index * BLOCK as u64,
        };
        let tier_block = Loc::Block {
            arena: ArenaId(0),
            block: 9,
            offset: 0,
        };
        for copy in [
            CopyOp {
                src: page(4, 1),
                dst: tier_block,
                bytes: BLOCK as u64,
            },
            CopyOp {
                src: tier_block,
                dst: page(6, 0),
                bytes: BLOCK as u64,
            },
        ] {
            assert!(one_depth_leg(&copy, &tier));
            assert!(
                deep.takes(std::slice::from_ref(&copy)).expect("admitted"),
                "a disk leg"
            );
            let Submitted::At(fence) = deep.try_submit(&[copy]).expect("submitted") else {
                panic!("a disk copy is fenced");
            };
            deep.wait(fence, wait).expect("landed");
        }
        drop(deep);
        let source = spill[0][0][BLOCK..].to_vec();
        assert_eq!(
            &spill[1][0][..BLOCK],
            &source[..],
            "the leg's block came back"
        );
        assert!(spill[1][0][BLOCK..].iter().all(|byte| *byte == 0));
        assert!(
            spill[0][1]
                .iter()
                .chain(&spill[1][1])
                .all(|byte| *byte == 0)
        );
        assert!(bounce.iter().flatten().flatten().all(|byte| *byte == 0));
    }

    /// **A streamed load's tier blocks land in bounce set `load % 2` through the read path**: two layers' keys and values
    /// written to the tier (legs from a spill set), then layer 1's block 10 read by [`load_into_set`] (what
    /// [`OneDepthReads::read`] calls) over the [`StageReads`] of the real deep queue, load 3, at staging slot 1: its keys
    /// land in set 1's keys page and its values in set 1's values page at `slot_first` times a block's bytes; set 0,
    /// slot 0 and the spill sets beyond the source are untouched.
    ///
    /// **Mutation.** Swap the set or the sides (`2l + 1` to keys), or read at the run's tier id for its slot: this fails.
    #[test]
    fn a_streamed_loads_tier_block_lands_in_its_bounce_set_through_the_read_path() {
        use tenta_pool_runtime::Submitted;
        const BLOCK: usize = 4096;
        let tier = KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![BLOCK as u64; 4],
        };
        let disk = Arc::new(KvDisk::create(&std::env::temp_dir(), tier.clone()).expect("the tier"));
        let (mut bounce, mut spill) = set_memory(2, 4, BLOCK);
        // the source: spill set 0's keys page holds four distinct blocks, one for each arena
        for (at, byte) in spill[0][0].iter_mut().enumerate() {
            *byte = (((at / BLOCK) as u8 + 1) * 37) ^ (at % 199) as u8;
        }
        let source = spill[0][0].clone();
        let pages = tier_set_sides(&bounce, &spill, |page| spot(page));
        let address = |page: &Vec<u8>| DeviceAddr(page.as_ptr() as u64);
        let stage = [
            [address(&bounce[0][0]), address(&bounce[0][1])],
            [address(&bounce[1][0]), address(&bounce[1][1])],
        ];
        let runs: Vec<(*mut u8, u64)> = bounce
            .iter_mut()
            .chain(spill.iter_mut())
            .flatten()
            .map(|page| (page.as_mut_ptr(), page.len() as u64))
            .collect();
        let places: Arc<dyn HostPlaces> = Arc::new(PinnedPlaces::over(runs));
        let mut deep = super::super::deep_store::NvidiaDeepQueue::start(
            tier_queue_resolve(card_resolve(8, BLOCK as u64), &tier, pages),
            Arc::clone(&places),
            disk,
            super::super::deep_store::limits(),
        )
        .expect("the queue");
        let wait = std::time::Duration::from_secs(20);
        // arena a's block 10 from the source's block a
        for arena in 0..4_u32 {
            let copy = CopyOp {
                src: Loc::Record {
                    arena: SNAPSHOT_PAGES,
                    slot: 4,
                    offset: u64::from(arena) * BLOCK as u64,
                },
                dst: Loc::Block {
                    arena: ArenaId(arena),
                    block: 10,
                    offset: 0,
                },
                bytes: BLOCK as u64,
            };
            let Submitted::At(fence) = deep.try_submit(&[copy]).expect("submitted") else {
                panic!("a disk copy is fenced");
            };
            deep.wait(fence, wait).expect("landed");
        }
        let reads = StageReads::over(&deep, places, stage)
            .expect("a reader")
            .expect("the queue reads");
        let run = [StagedRun {
            store_first: 10,
            slot_first: 1,
            count: 1,
        }];
        load_into_set(&reads, 3, 1, &run).expect("read");
        drop(reads);
        drop(deep);
        let block = |index: usize| &source[index * BLOCK..(index + 1) * BLOCK];
        assert_eq!(&bounce[1][0][BLOCK..], block(2), "layer 1's keys (arena 2)");
        assert_eq!(
            &bounce[1][1][BLOCK..],
            block(3),
            "layer 1's values (arena 3)"
        );
        assert!(
            bounce[1][0][..BLOCK].iter().all(|byte| *byte == 0),
            "slot 0"
        );
        assert!(
            bounce[1][1][..BLOCK].iter().all(|byte| *byte == 0),
            "slot 0"
        );
        assert!(bounce[0].iter().flatten().all(|byte| *byte == 0), "set 0");
        assert_eq!(spill[0][0], source, "the source");
        assert!(
            spill[0][1]
                .iter()
                .chain(spill[1].iter().flatten())
                .all(|byte| *byte == 0),
            "the other spill pages"
        );
    }

    /// **A tier block is the block a copy's offset lands in**, as `DeepQueue::takes` reads it: a copy from card block 7
    /// one block in lands on tier block 8 and is a leg; one from tier block 9 three blocks in lands on 12, past the tier,
    /// and is none; a copy offset within its block stays on it.
    ///
    /// **Mutation.** Read the copy's first block alone: this fails.
    #[test]
    fn a_tier_block_is_the_block_a_copys_offset_lands_in() {
        const BLOCK: u64 = 4096;
        let tier = KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![BLOCK; 2],
        };
        let at = |block, offset| Loc::Block {
            arena: ArenaId(1),
            block,
            offset,
        };
        let page = Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot: 5,
            offset: 3 * BLOCK,
        };
        let leg = |src, dst| {
            one_depth_leg(
                &CopyOp {
                    src,
                    dst,
                    bytes: BLOCK,
                },
                &tier,
            )
        };
        assert!(
            leg(at(7, BLOCK), page),
            "card block 7, one block in: tier block 8"
        );
        assert!(leg(page, at(7, BLOCK + 17)));
        assert!(
            !leg(at(9, 3 * BLOCK), page),
            "tier block 9, three blocks in: block 12"
        );
        assert!(!leg(at(7, BLOCK - 1), page), "still card block 7");
        assert!(leg(at(11, BLOCK - 1), page), "still tier block 11");
        for (copy, takes) in [
            (at(7, BLOCK), true),
            (at(9, 3 * BLOCK), false),
            (at(11, 0), true),
        ] {
            let copy = CopyOp {
                src: copy,
                dst: page,
                bytes: BLOCK,
            };
            assert_eq!(
                tenta_pool_runtime::host_copy::copy_names_disk(&tier, &copy),
                takes,
                "the deep queue reads the same block"
            );
        }
    }

    /// **The card's resolve names one depth's tier exactly when the staging is answered**: the gate
    /// `TransferJobs::deep_geometry` answers through ([`crate::engine::transfer::tier_named`], its staging argument
    /// `TransferJobs::tier_staging().is_some()`) over every case: one depth with a staging names the tier, one depth with
    /// none names nothing, a tier below a host store is named either way, a card with no tier names nothing.
    ///
    /// **Mutation.** Name one depth's tier without the staging, or drop it with the staging: this fails.
    #[test]
    fn the_card_resolve_names_one_depths_tier_exactly_when_the_staging_is_answered() {
        use crate::engine::transfer::tier_named;
        let tier = Arc::new(KvDiskGeometry {
            first: 8,
            slots: 4,
            block_bytes: vec![4096; 2],
        });
        for (one_depth, staging, named) in [
            (true, true, true),
            (true, false, false),
            (false, false, true),
            (false, true, true),
        ] {
            assert_eq!(
                tier_named(Some(Arc::clone(&tier)), one_depth, staging).is_some(),
                named,
                "one depth {one_depth}, staging {staging}"
            );
            assert!(tier_named(None, one_depth, staging).is_none(), "no tier");
        }
    }

    /// **The staging the two-leg road crosses on one depth**: spill set `s`'s side `d` at the first byte of page `4 + 2s +
    /// d`, a side the split's bytes (the pinned figure, `spill_sets_bytes` over the two sets' four sides), one load an
    /// attention layer of keys `2l` and values `2l + 1`, every arena once.
    ///
    /// **Mutation.** Number the spill sets from slot zero, swap a load's sides, or leave the last layer out: this fails.
    #[test]
    fn the_tier_staging_names_the_spill_sets_and_one_load_a_layer() {
        let side_bytes = 1024 * 32_768;
        let staging = tier_staging_of(64, side_bytes);
        let page = |slot| Loc::Record {
            arena: SNAPSHOT_PAGES,
            slot,
            offset: 0,
        };
        assert_eq!(staging.sets, [[page(4), page(5)], [page(6), page(7)]]);
        assert_eq!(staging.side_bytes, side_bytes);
        assert_eq!(
            spill_sets_bytes(1024, 32_768),
            2 * SPILL_SETS as u64 * staging.side_bytes,
            "the pinned bytes are the four sides"
        );
        assert_eq!(staging.loads.len(), 64);
        assert_eq!(staging.loads[0], [ArenaId(0), ArenaId(1)]);
        assert_eq!(staging.loads[63], [ArenaId(126), ArenaId(127)]);
        let mut arenas: Vec<u32> = staging
            .loads
            .iter()
            .flatten()
            .map(|arena| arena.0)
            .collect();
        arenas.sort_unstable();
        assert_eq!(arenas, (0..128).collect::<Vec<_>>(), "every arena once");
    }

    /// **A copy is cut a way**: a card leg at the card queue's figure (the smaller of its directions' elsewhere: 32 MiB on
    /// sm_121a, 16 on sm_86 and sm_89), a tier leg, a sink and a rise at the disk tier's queue's own (16 MiB), the figure
    /// its host queue refuses a copy past; an unknown target the card's figure both ways.
    ///
    /// **Mutation.** Answer the card's figure for a tier job: this fails on sm_121a.
    #[test]
    fn a_copy_is_cut_at_its_ways_figure() {
        use crate::engine::copy_queue::copy_figures;
        use crate::kernel::Target;
        let deep = super::super::deep_store::limits().copy_bytes_most;
        assert_eq!(copy_figures(Some(Target::Sm121a)), (32 << 20, deep));
        assert_eq!(copy_figures(Some(Target::Sm86)), (16 << 20, deep));
        assert_eq!(copy_figures(Some(Target::Sm89)), (16 << 20, deep));
        assert_eq!(deep, 16 << 20);
        // a target the table does not know: the card's figure both ways
        let (card, tier) = copy_figures(None);
        assert_eq!((card, tier), (16 << 20, 16 << 20));
        assert!(tier <= deep);
    }

    /// **The spill sets' bytes are the pinned bytes**: two sets of keys and values, the split a side, the figure the
    /// open allocates and the working set prices (`placement::host_held_bytes`).
    #[test]
    fn the_spill_sets_price_two_sets_of_a_layers_split() {
        assert_eq!(spill_sets_bytes(1024, 32_768), 4 * 1024 * 32_768);
        // the 27B in f16 at a 128K window: one layer's keys and values of 1,024 blocks, twice
        assert_eq!(spill_sets_bytes(1024, 16 * 4 * 256 * 2), 134_217_728);
        assert_eq!(spill_sets_bytes(0, 32_768), 0);
    }

    /// **Two seats holding tier blocks step in one pass on one depth**: no deep slot exists where the store is the tier,
    /// so the rows are refused against nothing; the same rows under a two-depth tier's geometry are refused.
    ///
    /// **Mutation.** Keep the deep geometry where the store is the tier: the two rows are refused and this fails.
    #[test]
    fn two_tier_holding_seats_step_in_one_pass_on_one_depth() {
        use super::super::{StepRow, refuse_deep_rows};
        let tier = Arc::new(KvDiskGeometry {
            first: 8,
            slots: 8,
            block_bytes: vec![64; 2],
        });
        let row = |slot, position| StepRow {
            slot,
            token: 0,
            position,
        };
        let rows = [row(0, 40), row(1, 40)];
        let tables = [vec![8, 9, 2, 3], vec![10, 11, 4, 5]];
        assert!(deep_rows_refused_against(Some(Arc::clone(&tier)), true).is_none());
        let deep = deep_rows_refused_against(Some(tier), false).expect("two depths");
        assert!(refuse_deep_rows(&rows, &tables, &deep, None).is_err());
        assert!(deep_rows_refused_against(None, false).is_none());
    }
}
