// =============================================================================
// File: kv_budget.rs
// Description: The hybrid engine's key/value pool under the one byte budget (OneBudget(P), the memory plan's sections 3.1 and 3.4): every attention layer's two arenas and the state records in one reserved range, the arenas backed in extents as promises want them, given back when records want their bytes, and single-holder blocks relocated down so a top extent can go.
// Example: cargo test -p tenta-backend-amd --lib kv_budget
// =============================================================================

//! **The range.** One reservation holds, in order, every attention layer's key arena, then every
//! layer's value arena, then the state records. A key or value arena spans the pool the fit allows
//! (its blocks and the rows a kernel reads past the last one) in whole extents; nothing is mapped at
//! the cut, and the block table hands out no block past what is backed (`BlockTable::limit_blocks`).
//!
//! **Backing.** A promise the table cannot keep below its limit backs as many more extents as it
//! lacks, in every arena at once, from the one budget the records draw on too; where the budget is
//! out, spare records (mapped, no holder) are given back first. An extent is a whole number of
//! blocks of every arena, about [`KV_EXTENT_BYTES`] in its widest arena, so a 64 GiB pool is a few
//! thousand pieces however it is used (`tenta_cache::kv_extents::pool_pieces`).
//!
//! **Giving back.** A record that finds the budget out takes back the top extents no block is held
//! in; [`ScheduleEngine::relocate_kv`] moves single-holder blocks below a lower extent boundary so
//! one more extent can go. A move copies the block's bytes on the card and sends the moved row, so a
//! row answers as it did; it is refused `ResourceBusy` while a chained pass, a draft run ahead or a
//! verify waiting for its commit is in flight, never fenced.

use super::record_layout::RecordLayout;
use super::spill_jobs::SpillCause;
use super::{CACHE_SLACK_ROWS, ScheduleEngine, cache_half_bytes};
use crate::kernels::catalogue::CacheRow;
use crate::kernels::deep_store::StageWindow;
use crate::memory::{CacheArena, PAGE_BYTES, PoolLedger, SharedRange, SlotArena};
use std::io;
use tenta_cache::kv_extents::{
    BudgetLayout, ExtentConstants, KvExtents, extent_blocks_of, extents_for_bytes, layout_under,
    one_extent_charge,
};
use tenta_cache::{BlockTable, CacheGeometry};
use tenta_pool_runtime::{Give, Paired, RecordDemand, Relocated, SeatPool};

/// What [`ScheduleEngine::ring_ride_for_a_test`] reads.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct RingRideReading {
    pub(crate) riding: Vec<bool>,
    pub(crate) ringed: Vec<bool>,
    pub(crate) wanted: u64,
    pub(crate) riding_bytes: u64,
    pub(crate) promised: u64,
    pub(crate) ring_charge: u64,
    pub(crate) no_room: u64,
}

/// **What [`hold_promise_and_ring`] asks of the engine that holds the pool** (the ring rule of
/// 2026-11-19), so its order is one rule, read without a card.
pub(super) trait RingRide {
    /// Whether `region`'s ring rides its promise now ([`ScheduleEngine::hold_ring_ahead`]).
    fn ride(&mut self, region: usize) -> bool;
    /// The promised seats' records held ahead in the card's ledger
    /// ([`ScheduleEngine::hold_promised_records`]).
    fn hold(&self) -> Result<(), tenta_cache::one_budget::Shortfall>;
    /// Whether the budget may be given the top extents no block is held in or promised from now: a
    /// model whole on one card with nothing chained in flight.
    fn may_give_back(&self) -> bool;
    /// Gives those extents back for the records the promised seats still want, answering how many.
    fn give_back_for_records(&mut self) -> io::Result<usize>;
    /// Lets the rings riding promises go (`Some(seat)` that seat's alone, `None` every one still to
    /// be taken), each an optional record again; answers the seats whose ring went.
    fn let_rings_go(&mut self, seat: Option<usize>) -> Vec<usize>;
    /// Makes `seats`' rings ride their promises again (rings let go for a hold that still failed).
    fn ride_again(&mut self, seats: &[usize]);
    /// Whether a refused hold takes a promise that grew back ([`ScheduleEngine::shares_one_card`]).
    fn shares_one_card(&self) -> bool;
}

/// **Holds the promised seats' records with `region`'s drafter ring riding its promise** (the ring
/// rule of 2026-11-19, `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md` §8): where the ring may
/// ride ([`RingRide::ride`]) it is held ahead beside the promise, for a model alone on its card as for
/// one beside others. A hold the ledger refuses with the ring riding first gives the budget the top
/// extents no block is held in or promised from (where [`RingRide::may_give_back`]: the room the
/// ring's take would give itself at the first append), then lets `region`'s ring go, then, where the
/// refused hold would take a promise that `grew` back (a pool sharing its card), every ring still to
/// be taken: **a ring never refuses a promise**, it stays an optional record. The other seats' rings
/// go only where the hold then holds; where it still fails (the states and shadows themselves are
/// short, and the promise is taken back) they ride again, so a refused promise strips no other
/// seat's ring (the review's M1). Answers the hold's last outcome, which the caller judges as it
/// judged the states' and shadows' hold.
///
/// # Errors
/// The card's refusal of a give-back's wait or unmap.
pub(super) fn hold_promise_and_ring<H: RingRide>(
    host: &mut H,
    region: usize,
    grew: bool,
) -> io::Result<Result<(), tenta_cache::one_budget::Shortfall>> {
    let rides = host.ride(region);
    let mut hold = host.hold();
    if hold.is_err() && rides && host.may_give_back() && host.give_back_for_records()? > 0 {
        hold = host.hold();
    }
    if hold.is_err() && rides && !host.let_rings_go(Some(region)).is_empty() {
        hold = host.hold();
    }
    if hold.is_err() && grew && host.shares_one_card() {
        let gone = host.let_rings_go(None);
        if !gone.is_empty() {
            hold = host.hold();
            if hold.is_err() {
                host.ride_again(&gone);
            }
        }
    }
    Ok(hold)
}

impl RingRide for ScheduleEngine {
    fn ride(&mut self, region: usize) -> bool {
        self.hold_ring_ahead(region)
    }

    fn hold(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        self.hold_promised_records()
    }

    fn may_give_back(&self) -> bool {
        self.whole_on_one_card() && self.chained_in_flight() == 0
    }

    fn give_back_for_records(&mut self) -> io::Result<usize> {
        let wanted = self.records_still_wanted(None, false);
        self.give_back_kv_for(wanted)
    }

    fn let_rings_go(&mut self, seat: Option<usize>) -> Vec<usize> {
        self.drop_rings_ahead(|other| seat.is_none_or(|seat| seat == other))
    }

    fn ride_again(&mut self, seats: &[usize]) {
        if self.drafter.is_some() {
            let mut records = self.state_pages.records_mut();
            for &seat in seats {
                records.hold_ahead(seat, true);
            }
        }
    }

    fn shares_one_card(&self) -> bool {
        ScheduleEngine::shares_one_card(self)
    }
}

/// **The bytes of one extent in the widest arena**: what one map places.
pub(crate) const KV_EXTENT_BYTES: u64 = 32 << 20;

/// **The most pieces a pool may place** (the memory plan's M6): a quarter of the default
/// `vm.max_map_count` (65,530) a process may map, so the pool never asks the system to be changed.
pub(crate) const MOST_POOL_PIECES: u64 = 16_384;

/// **Why a step waits while its seat's blocks rise from the disk tier**: the name of a transfer
/// in flight (`a step is in flight: a-transfer-in-flight`), the ordinary `BUSY`.
pub(crate) const RISE_IN_FLIGHT: &str = "a-transfer-in-flight";

/// **Copies a submission of a host-tier move carries at most**: well inside the runner's argument
/// arena, so a move of any size is a few submissions.
pub(super) const HOST_TIER_COPIES_A_SUBMIT: usize = 256;

/// What [`budget_cache`] answers: the arenas, the records' arena, the budget and the backing, and
/// the table of a pool with a host tier (the card's blocks, then the host tier's), `None` for one
/// without.
pub(crate) struct BudgetCache {
    pub(crate) keys: Vec<CacheArena>,
    pub(crate) values: Vec<CacheArena>,
    /// The records' arena, `None` for an engine that keeps no record under the budget (the dense
    /// engine).
    pub(crate) records: Option<SlotArena>,
    pub(crate) ledger: PoolLedger,
    pub(crate) extents: KvExtents,
    pub(crate) host_table: Option<BlockTable>,
    /// The stage window behind the store, where a disk tier was asked and the bounds left one.
    pub(crate) stage: Option<StageWindow>,
}

/// **Places the window's sets and names them in every arena** ([`StageWindow`]): extent by
/// extent, the four sets' pages of the extent placed and touched, then registered behind slot
/// `first_slot + extent` of every key and value arena ([`SlotArena::map_alias`], under KFD's
/// bound). An extent a set or an arena refuses ends the window there: what that extent had
/// registered is unmapped, and the refusal is the cause. **Its sets' pages stay placed**: an
/// unmapped piece is only parked until the card proves it quiescent (ADR-0032), and a parked
/// registration still names the pages, so they are left to the range, which is released after
/// every piece of it retired (at most one extent of the four sets stays resident for nothing).
/// Answers the extents named whole. Row `r`'s arenas name set `row_sets[r]` (the keys' set, the
/// values' `2 +` it).
fn name_stage_window(
    context: &crate::submit::NativeContext,
    (keys, values): (&mut [CacheArena], &mut [CacheArena]),
    sets: &[SlotArena; 4],
    (first_slot, extents): (usize, usize),
    row_sets: &[usize],
) -> (usize, Option<String>) {
    for extent in 0..extents {
        let placed = sets.iter().try_for_each(|set| {
            set.host_page_run(extent)
                .ok_or_else(|| io::Error::other("the window's set has no pages to place"))?
                .fault_in()
        });
        let named = placed.and_then(|()| {
            let set_of = |row: usize| row_sets.get(row).copied().unwrap_or(row % 2);
            let arenas = keys
                .iter_mut()
                .enumerate()
                .map(|(row, arena)| (set_of(row), arena))
                .chain(
                    values
                        .iter_mut()
                        .enumerate()
                        .map(|(row, arena)| (2 + set_of(row), arena)),
                );
            for (set, arena) in arenas {
                let pages = std::ptr::NonNull::new(sets[set].slot_va(extent) as *mut u8)
                    .ok_or_else(|| io::Error::other("the window's set has no address"))?;
                let slots = arena
                    .extents_mut()
                    .ok_or_else(|| io::Error::other("a stage window names extent arenas"))?;
                // Safety: the pages lie in the pool's own reserved range, placed above, and stay
                // until the range is released, after every piece of every arena in it retired
                unsafe { slots.map_alias(context, first_slot + extent, pages) }?;
            }
            Ok(())
        });
        if let Err(error) = named {
            for arena in keys.iter_mut().chain(values.iter_mut()) {
                if let Some(slots) = arena.extents_mut() {
                    let _ = slots.unmap(context, first_slot + extent);
                }
            }
            return (
                extent,
                Some(format!("the window's extent {extent}: {error}")),
            );
        }
    }
    (extents, None)
}

/// **Extents of every arena `P` should hold at least**: the backing and the give-backs move in
/// extents, so a budget of a few extents is cut finer than one of thousands.
pub(crate) const EXTENTS_IN_P: u64 = 8;

/// **AMD's row of the extent arithmetic's constants** (`tenta_cache::kv_extents`, ADR-0069 step
/// 2b-0): the constant tables above and the card's granule, page and block positions, verbatim.
pub(crate) const AMD_EXTENTS: ExtentConstants = ExtentConstants {
    extent_bytes: KV_EXTENT_BYTES,
    granule: crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES,
    page_bytes: PAGE_BYTES,
    block_positions: crate::kernels::chunk::KV_BLOCK_POSITIONS,
    most_pieces: MOST_POOL_PIECES,
    extents_in_p: EXTENTS_IN_P,
};

/// **Whose budget a pool under the one byte budget draws on** (the memory plan's A12): `card`, an
/// account of the card's one ledger ([`crate::submit::NativeContext::device_ledger`]) under the
/// host's `P` of the card, shared with every other workspace on it; otherwise a ledger of its own
/// (a pool with no `P` the host named, or an emulated rank of a group, which keeps its own `P` on
/// a card it shares with its other ranks). `cap` is the most this workspace's account may hold (a
/// model's `@budget`, ABI 52 `pool-accounting`'s `parameters[1]`), `None` for none.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct LedgerShare {
    pub(crate) card: bool,
    pub(crate) cap: Option<u64>,
}

/// **The pool's account of the one byte budget**: under `share.card` and the host's `budget`, an
/// account of `ledger` (the card's), capped at `share.cap`, and refused by name where the card
/// holds another `P`; otherwise a ledger of its own of `budget` (at most `card_free`) or, with no
/// budget, of `card_free`. Either way `P_effective` is at most what is mapped on the card plus
/// `card_free` (a card with less free than `P` holds its pool to what it can give, as the
/// per-engine budget of `min(P, card_free)` did; a refused map's shrink, which a recovery takes
/// back).
pub(crate) fn pool_account(
    (ledger, credits): (
        &tenta_cache::device_ledger::DeviceLedger,
        &crate::memory::ParkedCredits,
    ),
    budget: Option<u64>,
    card_free: u64,
    share: LedgerShare,
    granule: u64,
) -> io::Result<PoolLedger> {
    // the card's retired pieces of workspaces already gone are credited first, so an account they
    // kept alive does not hold the card's `P`
    let _ = credits.sweep();
    let alone = |p: u64| PoolLedger::alone(p, granule);
    let Some(p) = budget.filter(|_| share.card) else {
        return Ok(alone(
            budget.map_or(card_free, |budget| budget.min(card_free)),
        ));
    };
    // **the card's first workspace with less free than `P` keeps the per-engine budget of
    // `min(P, free)`**, byte for byte as one model alone always had it: the card cannot give `P`
    // anyway, so there is no room another model could share
    if ledger.accounts() == 0 && card_free < p {
        return Ok(alone(card_free));
    }
    let account = ledger.account(p, granule).map_err(|mismatch| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("tenta-backend-amd one_budget refused: {mismatch}"),
        )
    })?;
    let ledger = PoolLedger::on(account, credits.clone());
    if let Some(cap) = share.cap {
        ledger.cap(cap);
    }
    // beside another workspace, a zero grant refused at what the card can give: the budget falls to
    // the card's mapped bytes and its free ones where they are short of `P_effective`, and is left
    // alone otherwise
    if ledger.shared()
        && let Ok(probe) = ledger.request(0)
    {
        let _ = ledger.refused(probe, card_free);
    }
    Ok(ledger)
}

/// **The host store a pool cuts for a model, of the bytes its plan granted** (ADR-0069's amendment
/// of 2026-11-25): the grant, but none for a model whose seats rewind on a pool with no checked
/// road for the write's fill (`fills_for_write`). A seat that rewinds may step below what it
/// holds, and the block that step begins inside fills back
/// ([`ScheduleEngine::write_ready_for_pass`]): as a job where the pool's spills are jobs (one
/// whole card), and inside the word on a pool that spills inside the word (the shared word's
/// fill of 2026-11-26), which the dense engine's ranks of a tensor group are checked for on the
/// pair of cards. The mixed engine's ranks, a span's stages and every other topology keep no
/// store for such a model and echo none until each is checked.
///
/// **Decided once, at the cut, from the topology.** A copy queue lost with an uncertain outcome
/// later moves no block, and the word then answers the manager's fault for a step that begins
/// inside a store block: a known limit, the same lost queue a recurrent model's pool still
/// spills through.
pub(crate) const fn rewinding_store_bytes(
    rewinds: bool,
    fills_for_write: bool,
    granted: u64,
) -> u64 {
    if rewinds && !fills_for_write {
        0
    } else {
        granted
    }
}

/// **The host store's bytes a pool of at most [`MOST_POOL_PIECES`] pieces holds**: `asked` where
/// `layout` (the pool laid out over `asked`) places no more, else the bytes of the store extents
/// the pieces leave beside the card's (an extent of every arena is `2 * layers` pieces). A store
/// is whatever `--ram` leaves, so a host with more memory than the pieces reach had the whole pool
/// refused at the cut, the model with it: the dense engine's 4 MiB extents over Bielik 7B's 80
/// arenas reach 68 GB of card and store together, and a default start with the prefix cache off
/// on a 62 GiB host asked for 71. A pool whose card extents alone pass the pieces keeps no store
/// and is still refused by name.
pub(crate) fn store_the_pieces_leave(
    layout: &BudgetLayout,
    layers: usize,
    block: [u64; 2],
    asked: u64,
) -> u64 {
    let over = layout.pieces.saturating_sub(MOST_POOL_PIECES);
    if over == 0 || layout.host_extents == 0 {
        return asked;
    }
    let keep = (layout.host_extents as u64).saturating_sub(over.div_ceil(2 * layers.max(1) as u64));
    keep * layers as u64 * layout.per_extent as u64 * (block[0] + block[1])
}

/// **Reserves the pool's range under the one byte budget**: `layers` key and value arenas spanning
/// `map`'s pool in extents and the records of `records` (none for an engine that keeps no record
/// under the budget), in one reservation, nothing mapped; the budget is the pool's account
/// ([`pool_account`]), never past what the card has free now. `constants` is the engine's row of
/// the extent arithmetic ([`AMD_EXTENTS`], or the dense engine's smaller extents,
/// `kernels::chunk::DENSE_EXTENTS`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn budget_cache(
    context: &crate::submit::NativeContext,
    constants: &tenta_cache::kv_extents::ExtentConstants,
    geometry: CacheGeometry,
    layers: usize,
    (key_row, value_row): (CacheRow, CacheRow),
    map: &BlockTable,
    records: Option<&RecordLayout>,
    (budget, host_store, move_pool): (Option<u64>, u64, RegionsKept),
    share: LedgerShare,
    (stage_tier, sets_of_rows): (Option<u64>, Option<&[usize]>),
) -> io::Result<BudgetCache> {
    // **the layout is cut for what this workspace may reach**: `P`, or its account's cap below it
    let reach = budget.map(|p| share.cap.map_or(p, |cap| p.min(cap)));
    let a_block = geometry.block_run_elements(1).map_err(io::Error::other)?;
    let block = [
        key_row.bytes(a_block) as u64,
        value_row.bytes(a_block) as u64,
    ];
    let pool = map.pool_blocks();
    let whole = [
        cache_half_bytes(key_row, map, CACHE_SLACK_ROWS)?,
        cache_half_bytes(value_row, map, CACHE_SLACK_ROWS)?,
    ];
    let slack_blocks = block
        .iter()
        .zip(whole)
        .map(|(block, whole)| {
            usize::try_from(whole.saturating_sub(pool as u64 * block).div_ceil(*block))
                .unwrap_or(usize::MAX)
        })
        .max()
        .unwrap_or(0);
    let record_slots = records.map_or(0, |records| records.slots().max(1));
    let record_stride = records.map_or(0, RecordLayout::stride);
    // **the host store is reserved whole at load, under KFD's system bound** (the owner's decision of
    // 2026-11-18): the bytes the role names, cut to what the bound still registers on this card
    let asked_store = host_store;
    let held_before = crate::memory::system_bound::held();
    let kept_back = store_kept_back(
        crate::memory::system_bound::promised(),
        move_pool,
        layers as u64
            * (block[0] + block[1])
            * extent_blocks_of(constants, &block, constants.extent_bytes) as u64,
    );
    let host_store = match crate::memory::system_bound::registrable() {
        Some(room) if room.saturating_sub(kept_back) < host_store => room.saturating_sub(kept_back),
        _ => host_store,
    };
    // **The extent shrinks with `P`** ([`extent_bytes_for`]): the largest power of two of the widest
    // arena's bytes that `P` holds `EXTENTS_IN_P` of over every arena, at most `KV_EXTENT_BYTES`
    // and at least a granule, doubled where the pieces it places would pass `MOST_POOL_PIECES`; a
    // pool without a budget keeps `KV_EXTENT_BYTES`
    let lay = |store: u64| {
        layout_under(
            constants,
            reach,
            geometry,
            layers,
            block,
            (pool, slack_blocks),
            store,
            record_slots,
        )
    };
    // **a stage window behind the store, where a disk tier is asked** (decision 8): the extents
    // the two bounds leave ([`stage_window_extents`]), with what KFD is charged for one of them
    // and what its sets take of host memory
    let window_of = |layout: &BudgetLayout| -> (usize, u64, u64) {
        let extent = block.map(|block| layout.per_extent as u64 * block);
        let chunk = layers as u64 * (extent[0] + extent[1]);
        let window = stage_tier
            .filter(|_| layout.host_extents > 0 && chunk > 0)
            .map_or(0, |tier| {
                stage_window_extents(StageWindowCut {
                    per_extent: layout.per_extent,
                    region_blocks: map.blocks_per_region(),
                    shallow_extents: layout.extents + layout.host_extents,
                    tier_slots: usize::try_from(
                        tier / (layers as u64 * (block[0] + block[1])).max(1),
                    )
                    .unwrap_or(usize::MAX),
                    chunk_bytes: chunk,
                    kfd_room: crate::memory::system_bound::registrable().map(|room| {
                        room.saturating_sub(kept_back)
                            .saturating_sub(layout.host_extents as u64 * chunk)
                    }),
                })
            });
        (window, chunk, STAGE_SETS_AN_ARENA * (extent[0] + extent[1]))
    };
    // **the window's sets are host memory of the store's own bytes** (decision 8, step 6c: role
    // 19 names every byte of host memory the pool holds below the card, so `--ram` holds them):
    // the store is laid out again over what the sets leave it ([`store_beside_stage_sets`]), and
    // the window is cut to what that store's whole chunks leave of the role's bytes. A store too
    // small for one chunk beside one window extent keeps its bytes and has no window
    // **the store is cut to the pieces the pool may place** ([`store_the_pieces_leave`]): the role's
    // bytes are whatever `--ram` leaves, and the pool's card extents come first
    let host_store = store_the_pieces_leave(&lay(host_store), layers, block, host_store);
    let mut layout = lay(host_store);
    let (bound, chunk, set_extent) = window_of(&layout);
    let mut window = 0;
    if bound > 0 {
        let (store, cut) = store_beside_stage_sets(host_store, bound, set_extent, chunk);
        if cut > 0 {
            let beside = lay(store);
            let (bound, chunk, set_extent) = window_of(&beside);
            window = window_the_store_leaves(
                host_store,
                (beside.host_extents, chunk),
                set_extent,
                bound,
            );
            if window > 0 {
                layout = beside;
            }
        }
        if window == 0 {
            eprintln!(
                "tenta-backend-amd kv_stage_window extents=0 asked={bound} cut=\"the host store's \
                 {host_store} B hold no store chunk beside a window extent's sets (a chunk of \
                 {chunk} B and sets of {set_extent} B an extent at the store's whole layout)\""
            );
        }
    }
    let BudgetLayout {
        per_extent,
        extents,
        mut host_table,
        host_extents,
        host_blocks,
        pool,
        spans,
        pieces,
    } = layout;
    if pieces > MOST_POOL_PIECES {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "a pool of {pool} blocks over {layers} attention layers and {record_slots} records \
                 places up to {pieces} pieces, past {MOST_POOL_PIECES}"
            ),
        ));
    }
    // **A budget that backs no block is refused by name**: one extent of every arena is the least a
    // promise maps, in whole granules
    let one_extent = one_extent_charge(constants, layers, block, per_extent);
    if let Some(budget) = reach
        && budget < one_extent
    {
        return Err(io::Error::new(
            io::ErrorKind::OutOfMemory,
            format!(
                "the one byte budget P={budget} backs no block: the smallest extent of every one of \
                 the {} key and value arenas takes {one_extent} bytes",
                2 * layers
            ),
        ));
    }
    let extent_bytes = block.map(|block| per_extent as u64 * block);
    let chunk_bytes = layers as u64 * (extent_bytes[0] + extent_bytes[1]);
    let stage_sets = window as u64 * STAGE_SETS_AN_ARENA * (extent_bytes[0] + extent_bytes[1]);
    let total = layers as u64 * (spans[0] + spans[1])
        + record_slots as u64 * record_stride
        + window as u64 * chunk_bytes
        + stage_sets;
    let range = SharedRange::reserve(context, total)?;
    // pieces of workspaces gone from the card are retired where the card is quiescent, so the sweep
    // below credits them (`pool_account`)
    let _ = context.retention().retire_parked();
    let ledger = pool_account(
        (context.device_ledger(), context.parked_credits()),
        budget,
        context.device_memory()?.available(),
        share,
        crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES,
    )?;
    let mut base = 0_u64;
    let mut arena = |slots: usize, bytes: u64| -> io::Result<SlotArena> {
        let mut arena = SlotArena::within(&range, base, slots, bytes)?;
        arena.draw_on(ledger.clone());
        base += slots as u64 * bytes;
        Ok(arena)
    };
    let slots = extents + host_extents + window;
    let keys = (0..layers)
        .map(|_| arena(slots, extent_bytes[0]).map(CacheArena::Extents))
        .collect::<io::Result<Vec<_>>>()?;
    let values = (0..layers)
        .map(|_| arena(slots, extent_bytes[1]).map(CacheArena::Extents))
        .collect::<io::Result<Vec<_>>>()?;
    let records = records
        .map(|_| arena(record_slots, record_stride))
        .transpose()?;
    // (the window's sets lie past the records: the keys' two, then the values' two)
    let sets = if window == 0 {
        None
    } else {
        Some([
            arena(window, extent_bytes[0])?,
            arena(window, extent_bytes[0])?,
            arena(window, extent_bytes[1])?,
            arena(window, extent_bytes[1])?,
        ])
    };
    // **the store placed, faulted in and registered whole now, once** (its pages touched on several
    // threads, 4 KiB pages, locked where the limit allows, then every piece registered on the card),
    // and the table given the slots of the chunks that registered; a store cut to what fits is named
    let mut keys = keys;
    let mut values = values;
    // **the card's free memory is whole before the store's tables are placed in it**
    // ([`crate::memory::make_free_memory_whole`])
    if host_extents > 0 {
        let _ = crate::memory::make_free_memory_whole(context);
    }
    let reserved = reserve_store(context, (&mut keys, &mut values), extents, host_extents);
    let first_slot = extents + host_extents;
    let host_extents = reserved.chunks;
    // (each row's set: the engine's own where its pass reads a row apart, `row % 2` elsewhere)
    let row_sets: Vec<usize> = sets_of_rows.map_or_else(
        || (0..layers).map(|row| row % 2).collect(),
        <[usize]>::to_vec,
    );
    if row_sets.len() != layers
        || row_sets
            .iter()
            .any(|set| *set >= STAGE_SETS_AN_ARENA as usize)
    {
        return Err(io::Error::other(
            "a stage window whose rows' sets are not one a row of the pool's",
        ));
    }
    let stage = sets.and_then(|sets| {
        let (named, cause) = name_stage_window(
            context,
            (&mut keys, &mut values),
            &sets,
            (first_slot, window),
            &row_sets,
        );
        eprintln!(
            "tenta-backend-amd kv_stage_window extents={named} asked={window} slots={} \
             first_block={} set_bytes={} kfd_bytes={}{}",
            named * per_extent,
            first_slot * per_extent,
            2 * named as u64 * (extent_bytes[0] + extent_bytes[1]),
            named as u64 * chunk_bytes,
            cause.map_or_else(String::new, |cause| format!(" cut=\"{cause}\"")),
        );
        (named > 0).then_some(StageWindow {
            sets,
            first_slot,
            extents: named,
            per_extent,
            row_sets: row_sets.clone(),
        })
    });
    if host_extents > 0
        && let Some(table) = host_table.as_mut()
    {
        let blocks = (host_extents * per_extent)
            .saturating_sub(slack_blocks)
            .min(host_blocks);
        table.add_store(blocks).map_err(io::Error::other)?;
    }
    if asked_store > 0 {
        let cause = reserved
            .cause
            .clone()
            .or_else(|| {
                (host_store < asked_store).then(|| {
                    format!(
                        "kfd_system_bound: {} B of system memory may still be registered past {kept_back} B \
                         kept back",
                        host_store
                    )
                })
            })
            .or_else(|| {
                (stage_sets > 0).then(|| {
                    format!("stage_window: {stage_sets} B of the store's bytes hold the window's sets")
                })
            });
        eprintln!(
            "tenta-backend-amd kv_host_store asked={asked_store} reserved={} chunks={host_extents} \
             chunk_bytes={chunk_bytes} kept_back={kept_back} move_pool={} touch_ms={:.1} \
             register_ms={:.1} register_retries={} register_retry_ms={:.1} threads={} \
             kfd_held_before={held_before} kfd_held_after={} \
             kfd_bound={}{}",
            host_extents as u64 * chunk_bytes,
            match move_pool {
                RegionsKept::Pool(bytes) => format!(
                    "{bytes} promised={}",
                    crate::memory::system_bound::promised()
                ),
                RegionsKept::Fallback => format!("none (fallback {STORE_KEPT_FOR_REGIONS})"),
                RegionsKept::Nothing => "none (a member: no region registers here)".to_owned(),
            },
            reserved.touch_ms,
            reserved.register_ms,
            crate::memory::system_bound::register_retries(),
            crate::memory::system_bound::register_retry_ms(),
            reserved.threads,
            crate::memory::system_bound::held(),
            crate::memory::system_bound::bound().unwrap_or(0),
            cause.map_or_else(String::new, |cause| format!(" cut=\"{cause}\"")),
        );
    }
    Ok(BudgetCache {
        keys,
        values,
        records,
        ledger,
        extents: KvExtents {
            extent_blocks: per_extent,
            slack_blocks,
            extents,
            pool_blocks: pool,
            backed: 0,
            host_extents,
        },
        host_table,
        stage,
    })
}

/// **What a stage window is cut from** (ADR-0069 amendment of 2026-11-23, decision 8): the pool's
/// shape and the two bounds of [`stage_window_extents`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StageWindowCut {
    /// Blocks an extent.
    pub(crate) per_extent: usize,
    /// The blocks one seat's window holds (a staged seat names no more).
    pub(crate) region_blocks: usize,
    /// The extents an arena holds before the window: the card's and the store's.
    pub(crate) shallow_extents: usize,
    /// The deep slots the tier's bytes hold.
    pub(crate) tier_slots: usize,
    /// What KFD is charged for one window extent named by every arena (an extent of every key
    /// and value arena).
    pub(crate) chunk_bytes: u64,
    /// What KFD's system bound leaves past the store and what is kept back; `None` where the
    /// bound cannot be read (the registration's own refusal then cuts the window).
    pub(crate) kfd_room: Option<u64>,
}

/// The sets of host pages a stage window keeps for one arena kind (the keys', the values'): a
/// layer's arenas name set `layer % 2` ([`tenta_pool_runtime::stage_reads::STAGE_SETS`]).
const STAGE_SETS_AN_ARENA: u64 = tenta_pool_runtime::stage_reads::STAGE_SETS as u64;

/// **What a host store keeps for its chunks once a stage window's sets are taken out of its
/// bytes** (decision 8, step 6c): `(the store's bytes, the window's extents)`. The role's bytes
/// are every byte of host memory the pool holds below the card, so a window of `window` extents,
/// each taking `set_extent_bytes` of host memory for its sets, leaves the store the rest; the
/// window is cut to what leaves the store one chunk of `chunk_bytes`, and to nothing (the store
/// whole) where the bytes do not hold a chunk beside one window extent.
#[must_use]
pub(crate) fn store_beside_stage_sets(
    host_store: u64,
    window: usize,
    set_extent_bytes: u64,
    chunk_bytes: u64,
) -> (u64, usize) {
    if set_extent_bytes == 0 || chunk_bytes == 0 {
        return (host_store, 0);
    }
    let most = host_store.saturating_sub(chunk_bytes) / set_extent_bytes;
    let window = window.min(usize::try_from(most).unwrap_or(usize::MAX));
    (host_store - window as u64 * set_extent_bytes, window)
}

/// **The window's extents a laid-out store leaves of the role's bytes**: `bound`, cut so that the
/// store's `chunks` of `chunk_bytes` and the window's sets (`set_extent_bytes` an extent) together
/// stay within `host_store` ([`store_beside_stage_sets`]'s rule read back from the layout, whose
/// extent may differ from the one the store was cut at).
#[must_use]
pub(crate) fn window_the_store_leaves(
    host_store: u64,
    (chunks, chunk_bytes): (usize, u64),
    set_extent_bytes: u64,
    bound: usize,
) -> usize {
    if set_extent_bytes == 0 || chunks == 0 {
        return 0;
    }
    let left = host_store.saturating_sub(chunks as u64 * chunk_bytes);
    bound.min(usize::try_from(left / set_extent_bytes).unwrap_or(usize::MAX))
}

/// **How many extents of every arena a stage window gets** (decision 8, "two bounds on the
/// window, both cut at the load"): the extents one seat's window fills at most, no more than the
/// tier's slots fill, cut so that the card's, the store's and the window's ids together stay
/// within [`BlockTable::MOST_ADDRESSABLE_BLOCKS`] (the kernels address `entry * stride` in 32
/// bits) and so that every arena's registration of the window stays within KFD's system bound
/// (every alias is charged, [`crate::memory::system_bound`]). Zero where a bound leaves no whole
/// extent: no seat is then staged, and a request past the card and the store is refused as
/// before.
#[must_use]
pub(crate) fn stage_window_extents(cut: StageWindowCut) -> usize {
    if cut.per_extent == 0 || cut.chunk_bytes == 0 {
        return 0;
    }
    let wanted = cut.region_blocks.div_ceil(cut.per_extent);
    let tier = cut.tier_slots / cut.per_extent;
    let ids =
        (BlockTable::MOST_ADDRESSABLE_BLOCKS / cut.per_extent).saturating_sub(cut.shallow_extents);
    let kfd = cut.kfd_room.map_or(usize::MAX, |room| {
        usize::try_from(room / cut.chunk_bytes).unwrap_or(usize::MAX)
    });
    wanted.min(tier).min(ids).min(kfd)
}

/// **The system memory kept out of the store's reservation for the host's group 44 regions where the
/// plan names no move pool** (a host that writes no `move-pool` role, ADR-0050 role 20, or a load
/// without `prefix-transfer-async`): the most the served cells registered at once
/// (`move_chunks action=register .. bytes=4026531840`), rounded up to 4 GiB.
pub(crate) const STORE_KEPT_FOR_REGIONS: u64 = 4 << 30;

/// **What a store reserved at load keeps back for the host's group 44 regions** beside the move pools
/// every model of the process promised and has not registered yet
/// ([`crate::memory::system_bound::promised`], this load's own among them): `Pool`, the plan named
/// this load's pool (promised already); `Fallback`, it named none, so [`STORE_KEPT_FOR_REGIONS`] more is
/// kept on every card; `Nothing`, a member of a group across processes, whose host registers no region
/// with this process.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RegionsKept {
    Pool(u64),
    Fallback,
    Nothing,
}

/// **The system memory kept back for the host's group 44 regions on one card**: every pool promised
/// and not yet registered, and [`STORE_KEPT_FOR_REGIONS`] more where this load names none.
#[must_use]
pub(crate) const fn regions_kept_back(promised: u64, kept: RegionsKept) -> u64 {
    match kept {
        RegionsKept::Fallback => promised + STORE_KEPT_FOR_REGIONS,
        RegionsKept::Pool(_) | RegionsKept::Nothing => promised,
    }
}

/// **The system memory a store reserved at load keeps out of KFD's bound** (the owner's decision of
/// 2026-11-18 reserves it whole, so what comes after it must still register): the host's group 44
/// regions ([`regions_kept_back`]: every move pool promised, the fallback where none is), this card's
/// transfer staging and the load's other host buffers cut after the pool
/// ([`crate::kernels::transfer::TRANSFER_STAGING_BYTES`], twice: a drafter's or another model's of the
/// same size beside it), and two of the store's chunks of `chunk_bytes`.
#[must_use]
pub(crate) const fn store_kept_back(promised: u64, kept: RegionsKept, chunk_bytes: u64) -> u64 {
    regions_kept_back(promised, kept)
        + 2 * crate::kernels::transfer::TRANSFER_STAGING_BYTES
        + 2 * chunk_bytes
}

/// **Each rank's share of KFD's system bound for its host store** (an in-process group's ranks each
/// reserve a store whole at load under the one bound of the process): what may still register, `room`,
/// less every move pool promised (a region registers on each card, so a group's pool is promised times
/// its ranks), the fallback on every rank where the plan names none, and twice
/// [`crate::kernels::transfer::TRANSFER_STAGING_BYTES`] on every rank, over the `ranks`; the whole of it
/// for one card.
#[must_use]
pub(crate) const fn group_store_share(
    room: u64,
    ranks: usize,
    promised: u64,
    kept: RegionsKept,
) -> u64 {
    let ranks = if ranks == 0 { 1 } else { ranks as u64 };
    let fallback = match kept {
        RegionsKept::Fallback => STORE_KEPT_FOR_REGIONS,
        RegionsKept::Pool(_) | RegionsKept::Nothing => 0,
    };
    let kept = promised + (fallback + 2 * crate::kernels::transfer::TRANSFER_STAGING_BYTES) * ranks;
    room.saturating_sub(kept) / ranks
}

/// **What [`reserve_store`] made of the host store at load**: the chunks placed and registered on
/// every arena, the time the touch and the registration took, the threads that touched, and why the
/// store holds fewer chunks than its layout (`None`: every one).
#[derive(Debug, Default)]
struct StoreReserve {
    chunks: usize,
    touch_ms: f64,
    register_ms: f64,
    threads: usize,
    cause: Option<String>,
}

/// **What the store's touch threads and its registrar share** ([`reserve_store`]): the spans of each
/// chunk still to touch, the first refusal of each chunk's touch, whether the registrar stopped, and
/// the touch threads that ended.
struct StoreTouch {
    left: Vec<usize>,
    refused: Vec<Option<String>>,
    stop: bool,
    exited: usize,
}

/// **The threads a store's pages are touched on at load**: the machine's parallelism, at most 8.
fn touch_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .clamp(1, 8)
}

/// **Reserves the host store whole at load** (the owner's decision of 2026-11-18): the `chunks`
/// extents of every arena past the card's `first` placed as 4 KiB anonymous pages and faulted in on
/// [`touch_threads`] threads ([`crate::memory::HostPageRun::fault_in`]: `MADV_NOHUGEPAGE`, populated,
/// `mlock` a hint), every chunk's pieces registered on the card as soon as all its spans are touched,
/// in chunk order, by a registrar on the calling thread that follows the touch threads
/// ([`SlotArena::map_host`], under KFD's system bound; the EAGAIN fix's part 3: a chunk's
/// registration no longer waits for the whole store's touch). `touch_ms` is the touch threads' wall
/// time and `register_ms` the time the registrar spent registering, which now overlap. A chunk whose touch or registration is
/// refused ends the store there: the registered pieces of that chunk are given back, every touched
/// span past it released, and the refusal named as the cause.
fn reserve_store(
    context: &crate::submit::NativeContext,
    (keys, values): (&mut [CacheArena], &mut [CacheArena]),
    first: usize,
    chunks: usize,
) -> StoreReserve {
    let mut reserve = StoreReserve {
        threads: touch_threads(),
        ..StoreReserve::default()
    };
    if chunks == 0 {
        return reserve;
    }
    // every arena's span of every chunk, chunk by chunk: `(chunk, arena, span)`
    let mut spans: Vec<(usize, usize, crate::memory::HostPageRun)> = Vec::new();
    let mut whole = chunks;
    'chunks: for chunk in 0..chunks {
        for (index, arena) in keys.iter().chain(values.iter()).enumerate() {
            match arena
                .extents()
                .and_then(|slots| slots.host_page_run(first + chunk))
            {
                Some(span) => spans.push((chunk, index, span)),
                None => {
                    whole = chunk;
                    reserve.cause =
                        Some(format!("the store's chunk {chunk} has no pages to place"));
                    break 'chunks;
                }
            }
        }
    }
    spans.retain(|(chunk, _, _)| *chunk < whole);
    // **the pages touched on several threads and every chunk registered as soon as all its spans
    // are touched** (the EAGAIN fix's part 3): the registrar on this thread follows the touch
    // threads in chunk order, so a chunk's walk reaches the card within a chunk's touch of its
    // population; the first chunk any span of which was refused (or whose touch panicked) ends the
    // store there, as does a registration the card refuses
    let threads = reserve.threads;
    type Span = (usize, usize, crate::memory::HostPageRun);
    let mut left = vec![0_usize; whole];
    let mut shares: Vec<Vec<Span>> = (0..threads).map(|_| Vec::new()).collect();
    for (index, span) in spans.into_iter().enumerate() {
        if let Some(count) = left.get_mut(span.0) {
            *count += 1;
        }
        if let Some(share) = shares.get_mut(index % threads) {
            share.push(span);
        }
    }
    let progress = std::sync::Mutex::new(StoreTouch {
        refused: vec![None; whole],
        left,
        stop: false,
        exited: 0,
    });
    let touched_all = std::sync::Condvar::new();
    let touching = std::time::Instant::now();
    let mut register_ms = 0.0_f64;
    let mut registered = 0;
    let mut partly = 0;
    // a share touched in order, each span's touch noted (a refusal, or a panic, by its chunk);
    // past a stop the spans are left untouched; the share comes back to be released
    let touch = |share: Vec<Span>| -> Vec<Span> {
        for span in &share {
            let stopped = progress.lock().map_or(true, |state| state.stop);
            let refused = if stopped {
                None
            } else {
                match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| span.2.fault_in())) {
                    Ok(Ok(())) => None,
                    Ok(Err(error)) => Some(format!(
                        "the store's chunk {} could not be placed: {error}",
                        span.0
                    )),
                    Err(_) => Some(format!("the store's chunk {}'s touch panicked", span.0)),
                }
            };
            if let Ok(mut state) = progress.lock() {
                if let Some(count) = state.left.get_mut(span.0) {
                    *count = count.saturating_sub(1);
                }
                if let Some(why) = refused
                    && let Some(slot) = state.refused.get_mut(span.0)
                    && slot.is_none()
                {
                    *slot = Some(why);
                }
            }
            touched_all.notify_all();
        }
        share
    };
    // a thread that ends however it ends is counted, so the registrar never waits on a share no
    // thread will touch
    struct Exited<'p>(&'p std::sync::Mutex<StoreTouch>, &'p std::sync::Condvar);
    impl Drop for Exited<'_> {
        fn drop(&mut self) {
            if let Ok(mut state) = self.0.lock() {
                state.exited += 1;
            }
            self.1.notify_all();
        }
    }
    let shares_len = shares.len();
    let mut released: Vec<Span> = Vec::new();
    std::thread::scope(|scope| {
        let mut workers = Vec::new();
        for share in shares {
            let (touch, progress, touched_all) = (&touch, &progress, &touched_all);
            // each share is lent to its thread through a slot it takes it from, so a share whose
            // thread could not be started is still here to touch inline
            let slot = std::sync::Arc::new(std::sync::Mutex::new(Some(share)));
            let lent = std::sync::Arc::clone(&slot);
            match std::thread::Builder::new()
                .name("tenta-amd-store-touch".to_owned())
                .spawn_scoped(scope, move || {
                    let _exited = Exited(progress, touched_all);
                    let share = lent
                        .lock()
                        .ok()
                        .and_then(|mut held| held.take())
                        .unwrap_or_default();
                    touch(share)
                }) {
                Ok(worker) => workers.push(worker),
                Err(_) => {
                    let share = slot
                        .lock()
                        .ok()
                        .and_then(|mut held| held.take())
                        .unwrap_or_default();
                    released.extend(touch(share));
                    if let Ok(mut state) = progress.lock() {
                        state.exited += 1;
                    }
                }
            }
        }
        // the registrar, chunk by chunk as each is touched whole
        'register: while registered < whole {
            let chunk = registered;
            let ready = {
                let Ok(mut state) = progress.lock() else {
                    reserve.cause = Some(format!("the store's chunk {chunk}'s touch panicked"));
                    break 'register;
                };
                loop {
                    if let Some(why) = state.refused.get(chunk).cloned().flatten() {
                        break Err(why);
                    }
                    if state.left.get(chunk).copied().unwrap_or(0) == 0 {
                        break Ok(());
                    }
                    if state.exited >= shares_len {
                        break Err(format!("the store's chunk {chunk}'s touch panicked"));
                    }
                    match touched_all.wait(state) {
                        Ok(next) => state = next,
                        Err(_) => {
                            break Err(format!("the store's chunk {chunk}'s touch panicked"));
                        }
                    }
                }
            };
            if let Err(why) = ready {
                reserve.cause = Some(why);
                break 'register;
            }
            let registering = std::time::Instant::now();
            let slot = first + chunk;
            let mut done = 0;
            for arena in keys.iter_mut().chain(values.iter_mut()) {
                let Some(slots) = arena.extents_mut() else {
                    continue;
                };
                if let Err(error) = slots.map_host(context, slot) {
                    reserve.cause = Some(format!(
                        "the store's chunk {chunk} could not be registered: {error}"
                    ));
                    for arena in keys.iter_mut().chain(values.iter_mut()).take(done) {
                        if let Some(slots) = arena.extents_mut() {
                            let _ = slots.unmap(context, slot);
                        }
                    }
                    partly = done;
                    register_ms += registering.elapsed().as_secs_f64() * 1e3;
                    break 'register;
                }
                done += 1;
            }
            register_ms += registering.elapsed().as_secs_f64() * 1e3;
            registered += 1;
        }
        // the touch threads past the store's end leave their spans untouched
        if let Ok(mut state) = progress.lock() {
            state.stop = true;
        }
        for worker in workers {
            if let Ok(share) = worker.join() {
                released.extend(share);
            }
        }
    });
    reserve.touch_ms = touching.elapsed().as_secs_f64() * 1e3;
    reserve.register_ms = register_ms;
    // the pages touched and never registered go back to the system; a piece that was registered is
    // its retirement's to restore (its pages stay under the registration until it is retired)
    for (chunk, arena, span) in &released {
        let registered_piece = *chunk == registered && *arena < partly;
        if *chunk >= registered && !registered_piece {
            let _ = span.release();
        }
    }
    reserve.chunks = registered;
    reserve
}

/// **Blocks a spill takes at least** (the spill quantum, a constant of the backend): a spill makes this
/// much room on the card beyond what the mapping that asked for it needs, so the queue is drained for it
/// once in this many blocks of the seat's growth (a decode step crosses a block every sixteen
/// positions), and the seat's store run grows in long runs.
pub(crate) const SPILL_BLOCKS: usize = 64;

impl ScheduleEngine {
    /// **Pins `seat`, or lifts its pin** (ABI 53 `pin_seat`): its blocks spill to the host store
    /// only when no unpinned seat's can ([`Self::card_room_for`]). Advisory: no block moves and no
    /// bit changes.
    pub(crate) fn pin_seat(&mut self, seat: usize, pinned: bool) {
        self.pool.pin_seat(seat, pinned);
    }

    /// **Makes room on the card for the mapping of `seat` through `reach`, writing from `position`**
    /// (the one-budget pool's host store, the memory plan's section 3.6b and the streaming contract of
    /// 2026-11-15, under the owner's plain LRU rule): nothing for a pool without a store or a mapping
    /// the card's free blocks hold; otherwise first the budget backs more extents ([`Self::back_kv`]),
    /// and only where `P` cannot, **that seat's own oldest unshared card blocks** move to the store
    /// below the block its step writes in (at least [`SPILL_BLOCKS`]); and where that is not enough (a
    /// fresh seat holds nothing), **the oldest unshared card blocks of the other seats**, exactly the
    /// shortfall, least recently mapped first ([`KvUse::least_recent_first`]), each strictly below its
    /// own keep tail
    /// ([`Self::keep_tail_blocks`]: the blocks of the engine's widest pass and one more, so every block
    /// a seat's next step can write in stays on the card), at the same safe point. A full store, or
    /// seats with nothing left to spill, leave the mapping to answer the dry pool. Every row stays the
    /// same logical sequence, read in place over the link (or through the ring) where a block is in the
    /// store, so every pass reads the same bytes in the same order and writes only card blocks. A seat
    /// mapped earlier in the same pass keeps every block its run writes (they are inside its tail),
    /// and its row is rewritten in place at the same address before the pass is submitted.
    ///
    /// **On one whole card the idle seats' spills are transfer jobs** ([`Self::room_by_spill_jobs`]):
    /// the spills in flight are counted as room first, then the idle seats (nobody promised) give
    /// theirs on the card's SDMA queue and the step waits for them at most [`STEP_SPILL_WAIT`]; only
    /// what they leave short is spilled synchronously (the asking seat's own blocks, the promised
    /// and pinned seats'), and a mapping still short answers `PoolRoomShort` with `landing` named and
    /// `bytes_short` only what no spill covers. A tensor group's ranks and a span's stages keep the
    /// synchronous spill (every rank alike).
    pub(crate) fn card_room_for(
        &mut self,
        seat: usize,
        position: usize,
        reach: usize,
        writes: &[(usize, usize)],
    ) -> io::Result<()> {
        #[cfg(test)]
        if room_short_for_tests::fails_now(self.tensor_rank().unwrap_or(0)) {
            return Err(io::Error::new(
                io::ErrorKind::OutOfMemory,
                PoolRoomShort {
                    detail: format!(
                        "pool_room_short: seat {seat}'s step through {reach} refused by a card \
                         test landing=0 bytes_short=0"
                    ),
                },
            ));
        }
        // **a seat's blocks below the host store rise before its step** (ADR-0069's amendment of
        // 2026-11-23, decision 3) **and no pass writes a block below the card** (the amendment of
        // 2026-11-25, decision 2): the rise, the write's word and the room are the pool host's
        // over either engine, in that order
        super::pool_device::room_for_pass(self, seat, position, reach, writes)
    }

    /// **Raises the blocks of a pass's `seats` from the disk tier into the host store before
    /// any of them maps its row** (`SeatPool::rise_before_step`, each seat asked with the whole
    /// pass as its step; decision 4: no member of a step's batch sinks for another member's
    /// room): nothing on a pool without the tier or for seats with no block there. Every seat's
    /// rise is asked, so the copies of all of them run together; while any is in flight the step
    /// is refused with the ordinary `BUSY` (`a step is in flight: a-transfer-in-flight`, its
    /// group 39 record under `OTHER`: a host that reads no memory record gives nothing for it),
    /// before any dispatch: nothing was mapped for the pass, and its seats wait seated and step
    /// again once the copies landed. The seats named are the word's step until
    /// its next settle, and no road sinks their slots.
    ///
    /// # Errors
    /// The step's wait, the pool's room refusal where no slot can be made for a rise, or a job
    /// the tier's queue refuses.
    pub(crate) fn rise_for_pass(&mut self, seats: &[usize]) -> io::Result<()> {
        super::pool_device::rise_for_pass(self, seats)
    }

    /// Whether the pool's host store has a disk tier below it (the table's deep slots).
    #[must_use]
    pub fn holds_disk_tier(&self) -> bool {
        self.pool.table.deep_slots() > 0
    }

    /// **Makes the room of a whole reach, or refuses it with nothing mapped** (a prompt of several
    /// passes, the ordinary `BUSY` contract of `plugin::error`): [`Self::card_room_for`] first (a
    /// pool with a host store spills and backs), then the blocks the seat still lacks through `reach`
    /// are held to what its mapping may take now (`kv_table::BlockTable::mapping_room`: the free card blocks
    /// no other seat was promised), so a pool with no store, or one whose room another seat's promise
    /// holds, answers `PoolRoomShort` with `bytes_short` before the first pass, where the later pass's
    /// mapping would have been refused after the earlier ones wrote. A grid card's rows are a slice's,
    /// and its passes make their own room.
    pub(crate) fn room_for_reach(
        &mut self,
        seat: usize,
        position: usize,
        reach: usize,
    ) -> io::Result<()> {
        self.card_room_for(seat, position, reach, &[])?;
        let Some(refusal) = self
            .pool
            .reach_short(seat, reach, &AMD_EXTENTS)
            .map_err(io::Error::other)?
        else {
            return Ok(());
        };
        // the refusal the first pass's own mapping would answer, before anything is written: the
        // shortfall `BUSY`, or the caller's `INVALID` for a reach the pool can never hold
        Err(self.mapping_refusal(seat, reach, refusal))
    }

    /// **What a pass answers for its row's mapping the block table refused** (the ordinary `BUSY`
    /// contract, `plugin::error`): a pool with too few free blocks for the claim
    /// (`CapacityRefusal::PoolExhausted`, refused before anything is spent) is `PoolRoomShort`, with
    /// `bytes_short` the one byte budget's bytes of the blocks short (zero on a pool cut in seats,
    /// as [`Self::room_for_reach`] answers); every other refusal (a position past the window, a
    /// region outside the cache) stays the block table's, `INVALID`.
    pub(crate) fn mapping_refusal(
        &self,
        seat: usize,
        reach: usize,
        refusal: tenta_cache::CapacityRefusal,
    ) -> io::Error {
        claim_refusal_error(self.pool.mapping_refusal(
            seat,
            reach,
            refusal,
            self.landing_blocks(),
            self.record_ledger.as_deref(),
            // AMD's step words its refusal from the table's figures: the backing's shortfall is not
            // carried
            None,
        ))
    }

    /// **Holds the table's blocks at and past `limit` out of every row's reach** (a card test's pool
    /// short of room with no host store, the ordinary `BUSY` contract), or with `None` reads the
    /// limit alone; answers the limit before and the extent the seats hold, so a test can give it
    /// back.
    #[cfg(test)]
    pub(crate) fn limit_kv_for_a_test(
        &mut self,
        limit: Option<usize>,
    ) -> io::Result<(usize, usize)> {
        let answer = (self.pool.table.block_limit(), self.pool.table.held_extent());
        if let Some(limit) = limit {
            self.pool
                .table
                .limit_blocks(limit)
                .map_err(io::Error::other)?;
        }
        Ok(answer)
    }

    /// **The blocks the budget can still back past what the promised seats' records want** (their
    /// drafter rings too with `optional`), in whole extents above the table's limit: what
    /// [`Self::back_kv_past_records`] adds at most, read without mapping; zero for a pool cut at its
    /// size.
    pub(crate) fn backable_blocks_past_records(&self, optional: bool) -> usize {
        self.pool.backable_blocks_past(
            self.record_ledger.as_deref(),
            self.records_still_wanted(None, optional),
        )
    }

    /// **A seat's keep tail, in blocks**: the blocks of the engine's widest pass and one more, which a
    /// spill of another seat never moves (every block the seat's next step can write in is among them).
    pub(super) fn keep_tail_blocks(&self) -> usize {
        self.pass
            .div_ceil(crate::kernels::chunk::KV_BLOCK_POSITIONS)
            + 1
    }

    /// **The shortfall of the live seats' keep tails against what the card can give** under a host
    /// store (the streaming contract's section 17.7, under the plain LRU rule): every seat with a
    /// promise holds its keep tail ([`Self::keep_tail_blocks`]) on the card, so the tail blocks the
    /// promised seats do not hold on the card yet are wanted, and the room is what the card can give
    /// them now: its free blocks, the blocks the budget can still back past the recurrent states and
    /// verify shadows the promised seats still want ([`Self::records_still_wanted`]), and every seat's own
    /// unshared card blocks below its keep tail, which a spill moves. Not the card's whole capacity:
    /// blocks a cached prefix shares, an idle seat's tail and a seat's tail are not room. `(blocks
    /// wanted, room)` where the room is short, `None` where it holds them or the pool has no store.
    /// `region` is the seat whose promise is being granted (its grant is not recorded yet); every
    /// other seat holds a promise where its last granted one named positions.
    pub(crate) fn store_promise_shortfall(&self, region: usize) -> Option<(usize, usize)> {
        self.pool.store_promise_shortfall(
            region,
            self.record_ledger.as_deref(),
            (self.keep_tail_blocks(), self.seats()),
            self,
            self,
        )
    }

    /// **The frozen blocks this card's spills moved to the host store since the last call**, `(card, store)`: the
    /// prefix handles naming `card` name `store` now (`LoadedModel::rename_shared_blocks` renames them before any
    /// prefix word reads a handle's list).
    pub fn take_renamed_blocks(&mut self) -> Vec<(u32, u32)> {
        self.pool.table.take_renamed()
    }

    /// **The card's free blocks for a promise** under a host store (the placement report's `free`, which the host's
    /// card-first room road reads, `ModelStepExecutor::card_gap`): the backed free blocks and the blocks the budget
    /// can still back past the records the promised seats still want, whole extents only; the backed free blocks
    /// for a pool cut at its size.
    pub(crate) fn card_free_blocks(&self) -> usize {
        self.card_free_blocks_past(false)
    }

    /// [`Self::card_free_blocks`] past the promised seats' records, their drafter rings too with
    /// `optional`.
    ///
    /// **The rings riding promises are left out** (the ring rule's review, M2): the figure is what
    /// main answered, so the host's room road and the spill watermark spill no idle warm seat for a
    /// drafter ring; the hold and the steps' mapping keep the riding rings' bytes.
    pub(super) fn card_free_blocks_past(&self, optional: bool) -> usize {
        self.pool.card_free_blocks_beside(
            self.record_ledger.as_deref(),
            self.records_still_wanted_riding(None, optional, false),
        )
    }

    /// **Makes this card's room for an import of `blocks` blocks into `seat`, before any card maps**
    /// (groups 30 and 44, under a host store): the seat stamped as used; the budget backing what the
    /// image wants of the card past the promised seats' states and shadows (the drafter rings, which
    /// a seat that finds none drafts without, are left out, as the steps' last backing leaves them,
    /// [`Self::card_room_for`]); where the card's free blocks are then short of the keep tail
    /// ([`Self::keep_tail_blocks`]), the other seats' oldest unshared blocks spilled for exactly the
    /// difference (least recently used first, unpinned before pinned, each keeping its own tail, no
    /// seat a transfer holds). Answers the card blocks the image may take, at most `blocks`
    /// ([`ImportRoom::Card`]), or [`ImportRoom::Short`] where even then the card cannot hold the keep
    /// tail, the bytes the card's account lacks ([`Self::one_budget_bytes_for_blocks`]). Nothing is
    /// mapped for the seat. A pool without a store backs the extents the whole image needs, or none
    /// ([`Self::back_storeless_import`]).
    ///
    /// **On one whole card the idle seats' blocks move as spill jobs** ([`Self::start_spill_job`],
    /// on the card's SDMA queue beside the steps, never inside this word): with `wait` (group 30's
    /// synchronous import) the word lands them, at most [`IMPORT_SPILL_WAIT`], and takes the room it
    /// has then; without it (group 44) the import answers [`ImportRoom::Landing`] until they landed, so
    /// its card share is what the card holds once they did.
    ///
    /// # Errors
    /// A card that refuses a backing map, a registration, a copy or a wait.
    pub(crate) fn prepare_import_room(
        &mut self,
        seat: usize,
        blocks: usize,
        wait: bool,
    ) -> io::Result<ImportRoom> {
        SeatPool::prepare_import_room(
            &mut super::pool_device::AmdPoolHost(self),
            seat,
            blocks,
            wait,
        )
    }

    /// **The bytes a pool with no host store lacks for an import of `blocks` into `seat`**, `None`
    /// where its mapping room and what the budget can still back past the records hold them, or
    /// where the pool has a store or no extents: what [`Self::back_storeless_import`] answers short
    /// before it backs (the blocks short past what the budget can back), read without backing, so a
    /// model asks every card before any card backs.
    pub(crate) fn storeless_import_short(&self, seat: usize, blocks: usize) -> Option<u64> {
        self.pool.storeless_import_short(
            seat,
            blocks,
            self.backable_blocks_past_records(true),
            self.record_ledger.as_deref(),
        )
    }

    /// **The extents a pool with no host store has backed now**, `None` for a pool with a store or
    /// none: the floor [`Self::give_back_storeless_backing`] gives an import's backing back to.
    pub(crate) fn storeless_backed_extents(&self) -> Option<usize> {
        self.pool.storeless_backed_extents()
    }

    /// **Gives back the extents a refused storeless import backed on this card**, down to `floor`
    /// ([`Self::storeless_backed_extents`] before the import), where no block is held in them or
    /// promised from them; nothing on a pool with a store. Answers the extents given back.
    ///
    /// # Errors
    /// The card's refusal of a wait or an unmap.
    pub(crate) fn give_back_storeless_backing(&mut self, floor: usize) -> io::Result<usize> {
        if self.pool.table.has_store() {
            return Ok(0);
        }
        self.give_back_kv_past(floor)
    }

    /// **The store slots an import's lead may take now** ([`Self::store_room`]), zero without a store.
    pub(crate) fn import_store_room(&self) -> usize {
        self.pool.import_store_room()
    }

    /// **Takes the card share the model decided for this import** ([`Self::cap_import_card_blocks`],
    /// the least of every card's [`Self::prepare_import_room`]), or makes this card's own where no model
    /// decided one (a card mapped alone), refusing [`ImportRoomShort`] where it cannot.
    pub(crate) fn import_card_blocks(&mut self, seat: usize, blocks: usize) -> io::Result<usize> {
        SeatPool::import_card_blocks(&mut super::pool_device::AmdPoolHost(self), seat, blocks)
    }

    /// **Places an import's leading `lead` blocks of `seat` straight in store slots** (no copy: the
    /// image's copies write them in place, read in place or through the KV ring as a spilled seat's
    /// are): the store's free slots (registered at load) holding the lead, then part by part the next
    /// blocks mapped on the card's free blocks and moved into store slots at once (they hold nothing
    /// yet), each part's row sent; the card blocks go back free for the next part and the tail.
    ///
    /// # Errors
    /// A store that cannot take the lead, or a block table that refuses a part.
    pub(crate) fn place_import_lead(&mut self, seat: usize, lead: usize) -> io::Result<()> {
        SeatPool::place_import_lead(&mut super::pool_device::AmdPoolHost(self), seat, lead)
    }

    /// **The host store's chunks registered at load** (an extent of every arena each), zero without
    /// one.
    pub(crate) fn host_store_chunks(&self) -> usize {
        self.pool.host_store_chunks()
    }

    /// **Cuts the host store to its first `chunks` chunks** while it holds nothing (the ranks of an
    /// in-process group start with one store size, the least any rank reserved): the chunks past them
    /// given back on every arena (retired once the card is quiescent, their pages restored then) and the
    /// table's store cut to the slots the kept chunks hold. Nothing where the store holds `chunks` or
    /// fewer.
    ///
    /// # Errors
    /// A store that holds a block already, or a piece the card refuses to give back.
    pub(crate) fn cut_host_store_to(&mut self, chunks: usize) -> io::Result<()> {
        SeatPool::cut_host_store_to(&mut super::pool_device::AmdPoolHost(self), chunks)
    }

    /// **The budget's bytes the promised seats still need before any drafter ring** under a host
    /// store: their recurrent states and verify shadows not backed yet, and the extents the keep-tail
    /// blocks the card cannot give them would take; zero for a pool without a store.
    pub(crate) fn seats_still_need_bytes(&self) -> u64 {
        self.pool.seats_still_need_bytes(
            self.record_ledger.as_deref(),
            (self.keep_tail_blocks(), self.seats()),
            self,
            self,
        )
    }

    /// **Spills up to `count` blocks of `seats` to the store, in the order given, each below its own
    /// block** (`(seat, before)`, [`KvTable::spill_in_order`]) at a safe point: at most the store's free
    /// slots (registered at load), every plan in flight finished (a row rewritten under a pass still to
    /// run would send it to bytes not yet copied), the blocks' bytes copied in every arena and waited,
    /// then every moved row sent. A full store spills what it holds and the mapping answers the dry
    /// pool.
    fn spill_seats(&mut self, seats: &[(usize, usize)], count: usize) -> io::Result<()> {
        SeatPool::spill_seats(&mut super::pool_device::AmdPoolHost(self), seats, count)
    }

    /// **Every key and value arena's address and the bytes of one of its blocks**, keys first.
    pub(super) fn kv_block_layout(&self) -> (Vec<u64>, Vec<u64>) {
        let per_extent = self
            .pool
            .extents
            .map_or(1, |extents| extents.extent_blocks as u64);
        self.working
            .keys
            .iter()
            .chain(&self.working.values)
            .map(|arena| {
                (
                    arena.va(),
                    arena
                        .extents()
                        .map_or(0, |slots| slots.slot_bytes() / per_extent),
                )
            })
            .unzip()
    }

    /// **The pool's host store now**: `(blocks held there, blocks it holds, bytes registered for it over
    /// every arena, blocks spilled since the cut, chunks registered at load)`; `None` for a pool without
    /// one.
    #[must_use]
    pub fn host_tier(&self) -> Option<(usize, usize, u64, u64, u64)> {
        self.pool.host_tier(self.store_registered_bytes())
    }

    /// **The blocks one staged seat reaches below the host store** (decision 8 of ADR-0069's
    /// amendment of 2026-11-23): the table's stage window, zero for a pool with none. What the
    /// seat capacity's `pool_blocks` counts past the card's blocks and the store's, so a host's
    /// "never fits" answer is the reach of one request, while the placement report's `blocks` and
    /// `store_blocks` stay what every other request is promised within.
    #[must_use]
    pub fn stage_reach_blocks(&self) -> usize {
        self.pool.table.stage_window()
    }

    /// **The bytes registered for the host store over every arena.**
    pub(super) fn store_registered_bytes(&self) -> u64 {
        self.working
            .keys
            .iter()
            .chain(&self.working.values)
            .map(CacheArena::host_tier_bytes)
            .sum()
    }

    /// **Where `seat`'s blocks lie below the host store** (a card test's reading of the disk tier):
    /// `(the tier's slots, its free slots, the seat's blocks there, the blocks sinks and rises
    /// committed since the cut)`.
    #[cfg(test)]
    pub(crate) fn disk_tier_seat(&self, seat: usize) -> io::Result<(usize, usize, usize, u64)> {
        crate::kernels::deep_store::disk_tier_seat_of(&self.pool, seat)
    }

    /// **How many of `seat`'s leading blocks lie in the disk tier** (a card test's reading of
    /// which blocks sank, not only how many).
    #[cfg(test)]
    pub(crate) fn deep_leading_seat(&self, seat: usize) -> io::Result<usize> {
        crate::kernels::deep_store::deep_leading_seat_of(&self.pool, seat)
    }

    /// **The stage window as a kernel reads it** (a card test's probe of decision 8's layout,
    /// on an engine at rest): for the first four attention layers, keys and values, the
    /// window's first and last slot are written through the set's host address, layer after
    /// layer, and read by a flat copy at the arena's own address of that slot. A layer reads
    /// what the last layer of its parity wrote (layers 0 and 2 name one set, 1 and 3 the
    /// other). Answers `(the window's slots, its first block)`, `None` for a pool without a
    /// window.
    ///
    /// # Errors
    /// A slot of an arena that does not read its set, named; or a dispatch refused.
    #[cfg(test)]
    pub(crate) fn stage_window_probe(&mut self) -> io::Result<Option<(usize, usize)>> {
        use crate::kernels::chunk::{COPY_QUAD_BYTES, COPY_QUADS_PER_WORKGROUP};
        use crate::kernels::program::{Dispatch, Program};
        let Some(stage) = self.transfer.stage_window() else {
            return Ok(None);
        };
        let (slots, first) = (stage.slots(), stage.first_block());
        let layers = self.working.keys.len().min(4);
        let mut reads = Vec::new();
        for layer in 0..layers {
            for values in [false, true] {
                for slot in [0, slots - 1] {
                    let (host, block) = stage.host_address(layer, values, slot);
                    let arena = if values {
                        &self.working.values[layer]
                    } else {
                        &self.working.keys[layer]
                    };
                    reads.push((
                        layer,
                        values,
                        slot,
                        host,
                        block as usize,
                        arena.va() + (first + slot) as u64 * block,
                    ));
                }
            }
        }
        let pattern = |layer: usize, values: bool, slot: usize, at: usize| {
            ((at as u32)
                .wrapping_mul(2_654_435_761)
                .wrapping_add((layer * 7 + usize::from(values) * 3 + slot) as u32)
                >> 8) as u8
        };
        for &(layer, values, slot, host, block, _) in &reads {
            let bytes: Vec<u8> = (0..block)
                .map(|at| pattern(layer, values, slot, at))
                .collect();
            // Safety: one block of a set's pages, placed and touched at the load and held by the
            // pool's range; no pass runs (the engine is at rest)
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), host as *mut u8, block) };
        }
        let most = reads.iter().map(|read| read.4).max().unwrap_or(0);
        let out = self.runner.allocate_device(most as u64)?;
        for &(layer, values, slot, _, block, card) in &reads {
            if !block.is_multiple_of(COPY_QUAD_BYTES) {
                return Err(io::Error::other("a block that is not whole copy quads"));
            }
            let quads = block / COPY_QUAD_BYTES;
            self.runner.submit(&[Dispatch {
                program: Program::CopyFlat,
                barrier: true,
                workgroups: quads.div_ceil(COPY_QUADS_PER_WORKGROUP) as u32,
                arguments: vec![(0, out.va()), (8, card), (16, quads as u64)],
            }])?;
            let mut got = vec![0_u8; block];
            out.read(0, &mut got)?;
            let last = if layer + 2 < layers { layer + 2 } else { layer };
            if !(0..block).all(|at| got[at] == pattern(last, values, slot, at)) {
                return Err(io::Error::other(format!(
                    "layer {layer} values={values} slot {slot}: the arena's window address does \
                     not read what layer {last} wrote into its set"
                )));
            }
        }
        Ok(Some((slots, first)))
    }

    /// **Where `seat`'s blocks live** (a card test's reading of the host tier): `(its leading blocks in
    /// the host tier, its blocks in the host tier, its blocks)`.
    #[cfg(test)]
    pub(crate) fn host_tier_seat(&self, seat: usize) -> io::Result<(usize, usize, usize)> {
        let held = self.pool.table.held(seat).map_err(io::Error::other)?;
        let blocks = self
            .pool
            .table
            .region_blocks(seat, held)
            .map_err(io::Error::other)?;
        let from = self.pool.table.store_base();
        let host = |block: &&u32| (**block as usize) >= from;
        Ok((
            blocks.iter().take_while(host).count(),
            blocks.iter().filter(host).count(),
            blocks.len(),
        ))
    }

    /// **The room a refused promise of `seat` answers** under the one byte budget
    /// ([`promise_room`]), once the backing for it stopped short: the table's `table_room`, less
    /// the backed extents the records `seat` will still take and does not hold would take back
    /// where the budget's free bytes and the spare state records do not hold them: its own
    /// recurrent state; its verify shadow, beside a drafter (without one a verify takes its shadow
    /// from free bytes or drafts nothing, `draft_skipped=no-room`, so a server under
    /// `--speculation off` is not answered a record it never takes); and its drafter ring, where the
    /// rings are records of the budget and no spare ring is left to reuse, whether or not the
    /// drafter knows the seat's context yet (a new request cuts it to nothing and takes a ring). A
    /// pool cut at its size answers `table_room` unchanged.
    pub(crate) fn one_budget_room(&self, seat: usize, table_room: usize) -> usize {
        let (Some(_), Some(ledger)) = (self.pool.extents, self.record_ledger.as_ref()) else {
            return table_room;
        };
        let granule = ledger.granule().max(1);
        let whole = |bytes: u64| bytes.div_ceil(granule) * granule;
        let records = &self.working.state_records;
        let record = whole(self.record_layout.stride());
        let mut wanted = 0;
        let mut spare = 0;
        if self.recurrent_layers > 0 && records.on_demand() {
            if self.state_pages.own(seat).is_none() {
                wanted += record;
            }
            if self.verifies_take_shadows() && self.state_pages.shadow(seat).is_none() {
                wanted += record;
            }
            // free slots still mapped: a map that finds the budget out gives them back first
            spare = self
                .state_pages
                .free_slots()
                .iter()
                .filter(|&&slot| records.is_backed(slot))
                .count() as u64
                * record;
        }
        // the ring rides the promise where one is free by count (the ring rule of 2026-11-19,
        // [`Self::hold_ring_ahead`]): the room answered leaves its bytes
        if self.drafter.is_some() {
            wanted += super::state_pages::ring_room_wanted(&self.records(), seat);
        }
        self.pool
            .one_budget_room(table_room, Some(ledger), wanted, spare)
    }

    /// **The most blocks this pool's account could ever hand out** under the one byte budget: the
    /// whole extents its reach (`P_effective`, or the model's cap below it, ABI 52) pays for, at
    /// most the pool's range, less the slack a kernel reads past the last; `None` where the pool is
    /// cut at its size. What a promise refused now is held to, to tell a pool the card's other
    /// workspaces fill from one that cannot hold the promise however long it waits.
    #[must_use]
    /// **The bytes of the card's account `blocks` more blocks take** under the one byte budget: the
    /// whole extents of every key and value arena that back them (the budget backs no less), `None`
    /// for a pool cut at its size. What a refusal names a shortfall in, in the units a host spills.
    pub(crate) fn one_budget_bytes_for_blocks(&self, blocks: usize) -> Option<u64> {
        self.pool
            .bytes_for_blocks(blocks, self.record_ledger.as_deref())
    }

    pub(crate) fn one_budget_reach_blocks(&self) -> Option<usize> {
        self.pool.reach_blocks(self.record_ledger.as_deref())
    }

    /// **The granule the one byte budget maps a record in**, `None` where the records are backed at
    /// the cut.
    pub(super) fn record_granule(&self) -> Option<u64> {
        self.record_ledger
            .as_ref()
            .map(|ledger| ledger.granule().max(1))
    }

    /// **The one records table, the housings' mapping and the charges noted into it now**
    /// (ADR-0069 step 4, [`super::state_pages::note_housings`]): what the shared demand reads. A
    /// reading of its own: the borrow ends with the word that took it.
    pub(super) fn records(&self) -> std::cell::Ref<'_, tenta_pool_runtime::PoolRecords> {
        self.note_records();
        self.state_pages.records()
    }

    /// [`Self::records`], written (the rides, the marks).
    pub(super) fn records_mut(&self) -> std::cell::RefMut<'_, tenta_pool_runtime::PoolRecords> {
        self.note_records();
        self.state_pages.records_mut()
    }

    /// **The charges of this engine's records now** ([`super::state_pages::amd_record_rule`]): its
    /// state records where it has recurrent layers and maps them on demand, a verify shadow beside
    /// each where its verifies take one, the attached drafter's rings where they are the budget's.
    pub(super) fn record_rule(&self) -> tenta_pool_runtime::RecordRule {
        let records = &self.working.state_records;
        super::state_pages::amd_record_rule(
            self.record_granule(),
            (self.recurrent_layers > 0 && records.on_demand()).then(|| self.record_layout.stride()),
            self.verifies_take_shadows(),
            self.drafter
                .as_deref()
                .map(crate::kernels::drafter::Drafter::ring_cache)
                .filter(|rings| rings.on_demand())
                .map(crate::kernels::ring_cache::RingCache::record_charge),
        )
    }

    /// **Notes the housings' mapping and the charges into the one records table** (before every
    /// reading of the demand: the housings map and unmap on their own).
    pub(super) fn note_records(&self) {
        debug_assert_eq!(
            self.state_pages.holders(),
            1 + usize::from(self.drafter.is_some()),
            "the one records table is held by its engine and its attached drafter alone"
        );
        let rule = self.record_rule();
        let states = &self.working.state_records;
        let rings = self
            .drafter
            .as_deref()
            .map(crate::kernels::drafter::Drafter::ring_cache);
        let mut records = self.state_pages.records_mut();
        super::state_pages::note_housings(
            &mut records,
            rule,
            |slot| states.on_demand() && states.is_backed(slot),
            |ring| rings.is_some_and(|rings| rings.on_demand() && rings.is_backed(ring)),
        );
        // the promise marks the demand counts are the grants (`note_drafter_promise` after every
        // write of `granted`, the attach's re-note): a mark that drifted would drop a seat's records
        debug_assert!(
            self.pool.granted.iter().enumerate().all(|(seat, granted)| {
                records.promise_mark(seat).wants_records() == (*granted > 0)
            }),
            "a promise mark drifted from the key/value pool's grants"
        );
    }

    /// **Holds `seat`'s drafter ring ahead with its promise where it may ride it** (the ring rule of
    /// 2026-11-19, step 4's first item of `evidence/TF-P02-104/adr0069-step2b-plan-20261119.md` §8):
    /// a drafter whose rings are records of the one byte budget is attached, the drafter knows the
    /// seat's context (its first append takes the ring), the seat holds no ring, and one is free by
    /// count (`PoolRecords::ride`). From then the ring is a mandatory record of the seat
    /// ([`Self::records_still_wanted`]) until it is taken: the promise's hold counts it, the room a
    /// refused promise answers leaves it and the steps' blocks map past it. Answers whether it rides;
    /// a seat that already rides keeps riding. Nothing otherwise (no drafter, rings backed at the
    /// load, a ring already held), and `false`.
    pub(super) fn hold_ring_ahead(&mut self, seat: usize) -> bool {
        if self.drafter.is_none() {
            return false;
        }
        let mut records = self.records_mut();
        let known = records.context_known(seat);
        records.ride(seat, known)
    }

    /// **Lets go of the rings riding promises** (`seats` admits which): each stays an optional
    /// record of its seat, as a ring the promise could not hold (a ring never refuses a promise).
    /// Answers the seats whose ring went.
    pub(super) fn drop_rings_ahead(&mut self, seats: impl Fn(usize) -> bool) -> Vec<usize> {
        if self.drafter.is_none() {
            return Vec::new();
        }
        self.state_pages.records_mut().drop_rings_ahead(seats)
    }

    /// **The bytes a ring's take for the seats `seats` must leave free** (`PoolRecords::ring_take_keep`,
    /// the ring rule's review M3): on every road, with or without a host store, the rings riding the
    /// promises of other seats stay theirs. The spare rings are counted once: the takers of `seats`
    /// (a known context, no ring) reuse them first, and the others' rings are charged past what is
    /// left of them. Answers `(keep, the rings riding other promises)`.
    pub(crate) fn ring_take_keep(&self, seats: &[usize]) -> (u64, u64) {
        let need = self.seats_still_need_bytes();
        super::state_pages::ring_take_keep_of(&self.records(), need, seats)
    }

    /// **The bytes the promised seats' records still want of the budget** (`region` counted as
    /// promised too), less the spare records still mapped: their recurrent states and verify
    /// shadows, the drafter rings that ride their promises (the ring rule of 2026-11-19), and with
    /// `optional` their other drafter rings too: the shared demand (`PoolRecords::wanted`) over the
    /// one records table. Under a host store the key/value pool leaves these free while its blocks
    /// can go to the store; zero where the records are backed at the cut.
    ///
    /// **With `region` named** (the room a promise of `region` is granted against, the store's
    /// keep-tail rule) the riding rings are left out: a ring never refuses a promise.
    pub(super) fn records_still_wanted(&self, region: Option<usize>, optional: bool) -> u64 {
        self.records().records_still_wanted(region, optional)
    }

    /// [`Self::records_still_wanted`], the riding rings counted where `riding` (the hold, the steps'
    /// mapping and the store's roads) and left out where not ([`Self::card_free_blocks_past`]: the
    /// placement report's `free` and the spill watermark read what main read, the review's M2).
    pub(super) fn records_still_wanted_riding(
        &self,
        region: Option<usize>,
        optional: bool,
        riding: bool,
    ) -> u64 {
        self.records().wanted(region, optional, riding)
    }

    /// **What backing one more extent of every key and value arena takes from the budget**: each
    /// arena's extent in whole granules, as the budget grants a map.
    fn kv_extent_charge(&self) -> u64 {
        self.pool.extent_charge(self.record_ledger.as_deref())
    }

    /// **The host store's and the KV ring's counters at the engine's drop**, on stderr, for a pool
    /// under the one byte budget: [`kv_store_line`] (zeros where the pool has no store or no ring). A
    /// pool cut at its size prints nothing.
    pub(super) fn report_kv_store_on_drop(&self) {
        if self.pool.extents.is_none() {
            return;
        }
        eprintln!("{}", self.kv_store_now());
    }

    /// **The same counters where the store starts and stops holding a seat's blocks**: a server
    /// killed by a signal drops no engine, so its log names a streaming pool here: when a spill puts
    /// the first block into an empty store (`at=spill`), and when a seat that held store blocks is
    /// released, cut to nothing (`at=release`, which a server asks when it takes the seat again or
    /// gives its room back). The line is [`kv_store_line`] followed by ` at=<spill|release>
    /// seat=<n> rank=<r>` (the card's tensor rank, 0 for one card). A pool that never spills prints
    /// nothing and no step pays for it.
    pub(super) fn report_kv_store(&self, at: KvStoreAt, seat: usize) {
        eprintln!(
            "{}",
            kv_store_at_line(&self.kv_store_now(), at, seat, self.tensor_rank())
        );
    }

    /// [`kv_store_line`] of the pool now.
    fn kv_store_now(&self) -> String {
        let (passes, copied) = self
            .kv_stream
            .as_ref()
            .map_or((0, 0), super::kv_stream::KvStream::counters);
        kv_store_line(
            self.pool.kv_use.spilled,
            self.pool.table.store_held(),
            passes,
            copied,
        )
    }

    /// The one byte budget's free bytes now; zero for a pool cut at its size.
    fn budget_free(&self) -> u64 {
        tenta_pool_runtime::budget_free(self.record_ledger.as_deref())
    }

    /// **The bytes one extent of every key and value arena takes on the card** (a card test's
    /// reading; what the budget is charged is [`Self::kv_extent_charge`], in whole granules).
    #[cfg(test)]
    pub(crate) fn kv_extent_bytes(&self) -> u64 {
        self.working
            .keys
            .iter()
            .chain(&self.working.values)
            .filter_map(|arena| arena.extents().map(SlotArena::slot_bytes))
            .sum()
    }

    /// **Backs the pool until the table may hand out `blocks` blocks** (the one byte budget's pool;
    /// a pool cut at its size holds them already): more extents in every arena at once, spare
    /// records given back where the budget is out. [`Backing::Short`] is a budget that cannot back
    /// them now, with the extent this call began given back.
    pub(crate) fn back_kv(&mut self, blocks: usize) -> io::Result<Backing> {
        #[cfg(test)]
        if map_refusal_for_tests::fails_now(self.tensor_rank().unwrap_or(0)) {
            return Ok(Backing::Short(tenta_pool_runtime::Short::Device));
        }
        tenta_pool_runtime::back_kv(&mut super::pool_device::AmdPoolHost(self), blocks)
    }

    /// **Gives back the top extents no block is held in or promised from** (the one byte budget's
    /// pool): the table's limit falls to the least backed boundary it admits, and the extents past it
    /// are unmapped once the card's queues are waited. Answers the extents given back. No serving
    /// road gives the whole pool back (a record or a ring takes back only what it needs,
    /// [`Self::give_back_kv_for`]); a card test's relocation does.
    #[cfg(test)]
    pub(crate) fn give_back_kv(&mut self) -> io::Result<usize> {
        self.give_back_kv_past(0)
    }

    /// **Gives back only the top extents whose bytes cover `bytes` beside the budget's free bytes**
    /// (a record or a ring that finds the budget out, [`extents_for_bytes`]): at least one, never
    /// one a block is held in or promised from. A whole give-back (`give_back_kv`) would unmap
    /// nearly the whole pool for one record, and the next prompt would map it again extent by
    /// extent.
    pub(crate) fn give_back_kv_for(&mut self, bytes: u64) -> io::Result<usize> {
        let (spill_reach, whole_on_one_card) =
            (self.pool.spill_jobs.card_reach(), self.whole_on_one_card());
        let (pool, mut device) = self.pool_parts();
        pool.give_back_kv_for(
            &mut Paired::new(&mut device.arenas, &mut device.compute),
            bytes,
            spill_reach,
            whole_on_one_card,
        )
    }

    /// **Gives back the top extents no block is held in or promised from, down to exactly `floor`**
    /// (a refused group word's give-back, [`settle_group_map`]; the shared pool's
    /// `give_back_to_floor`). Answers the extents given back.
    ///
    /// # Errors
    /// The card's refusal of a wait or an unmap.
    pub(crate) fn give_back_kv_to(&mut self, floor: usize) -> io::Result<usize> {
        let spill_reach = self.pool.spill_jobs.card_reach();
        let (pool, mut device) = self.pool_parts();
        pool.give_back_to_floor(
            &mut Paired::new(&mut device.arenas, &mut device.compute),
            floor,
            spill_reach,
        )
    }

    /// `give_back_kv` keeping at least `floor` extents backed.
    fn give_back_kv_past(&mut self, floor: usize) -> io::Result<usize> {
        let (spill_reach, whole_on_one_card) =
            (self.pool.spill_jobs.card_reach(), self.whole_on_one_card());
        let (pool, mut device) = self.pool_parts();
        pool.give_back_kv_past(
            &mut Paired::new(&mut device.arenas, &mut device.compute),
            floor,
            spill_reach,
            whole_on_one_card,
        )
    }

    /// **Moves every single-holder block in the top backed extent below it** (relocation's first
    /// version, the memory plan's section 3.4), so a give-back (`give_back_kv_for`) can unmap that
    /// extent: each block's bytes copied on the card in every arena, its row sent again
    /// (`SeatPool::relocate_kv`, the shared pool's since ADR-0069 2b-4b-1). Answers the blocks moved.
    /// Refused `ResourceBusy` with nothing moved while a chained pass, a draft run ahead or a verify
    /// waiting for its commit is in flight (this road's own caution; the room a record makes under a
    /// host store, [`Self::make_kv_room_for`], settles a draft run ahead and moves blocks beside a
    /// verify waiting for its commit, which holds no block number).
    pub fn relocate_kv(&mut self) -> io::Result<usize> {
        let chain = self.import_chain_blocks();
        let (pool, mut device) = self.pool_parts();
        match pool.relocate_kv(
            &mut Paired::new(&mut device.arenas, &mut device.compute),
            &mut device.copies,
            &chain,
        )? {
            Relocated::Moved(moved) => Ok(moved),
            Relocated::InFlight => Err(io::Error::new(
                io::ErrorKind::ResourceBusy,
                "a pass is in flight: blocks move only at a committed safe point",
            )),
        }
    }

    /// **Moves every single-holder block at or past block `boundary` onto the lowest free block below
    /// it and gives back by `give`, the moves and the give-back one cut of the card**
    /// (`SeatPool::relocate_and_cut`, the shared pool's since ADR-0069 2b-4b-1): each block's bytes
    /// copied on the card in every arena once every plan in flight finished, its row sent again after
    /// the copies; a block shared, frozen, held by an import chain (ABI 60) or without a free block
    /// below it stays, and nothing moves while a copy job is pending or after the card's transfer
    /// queue was lost uncertainly. `(blocks relocated, extents given back)`.
    fn relocate_and_cut(
        &mut self,
        boundary: Option<usize>,
        give: Give,
    ) -> io::Result<(usize, usize)> {
        let chain = self.import_chain_blocks();
        let reach = (self.pool.spill_jobs.card_reach(), self.whole_on_one_card());
        let (pool, mut device) = self.pool_parts();
        pool.relocate_and_cut(
            &mut Paired::new(&mut device.arenas, &mut device.compute),
            &mut device.copies,
            boundary,
            give,
            &chain,
            reach,
        )
    }

    /// **Makes `bytes` of the budget free for a record by moving key/value blocks off the top
    /// extents** under a host store (the owner's plain LRU rule, for a record of `P` as for a block):
    /// where the budget's free bytes and the top extents no block holds cannot give a record its
    /// bytes, the seats' oldest unshared blocks spill to the store, least recently used first, each
    /// below its own keep tail, until the blocks below the extents to give back hold the blocks past
    /// them; those move down and the extents are given back, one cut of the card
    /// ([`Self::relocate_and_cut`] with `Give::For`). Answers whether any extent was given back;
    /// nothing for a pool without a store, beside a chained pass in flight, and where a block past
    /// the extents is shared (it cannot move), checked before anything spills. Unlike [`Self::relocate_kv`] it runs beside a
    /// verify waiting for its commit (see the comment inside).
    pub(crate) fn make_kv_room_for(&mut self, bytes: u64) -> io::Result<bool> {
        let Some(extents) = self.pool.extents else {
            return Ok(false);
        };
        if !self.pool.table.has_store() {
            return Ok(false);
        }
        // the spills that landed are the room's first
        self.advance_spill_jobs()?;
        let count = extents_for_bytes(
            bytes.saturating_sub(self.budget_free()),
            self.kv_extent_charge(),
        );
        if count == 0 || count >= extents.backed {
            return Ok(false);
        }
        // **beside a chained pass nothing moves**, as for `relocate_kv`; a draft run ahead is read
        // first (it reads no block of the target), and a verify waiting for its commit holds
        // positions and saved rows, never a block's number, so its blocks may move
        if self.chained_in_flight() > 0 {
            return Ok(false);
        }
        self.settle_ahead();
        let boundary = extents.limit(extents.backed - count);
        let limit = self.pool.table.block_limit();
        let holders: Vec<u32> = (boundary..limit)
            .map(|block| u32::try_from(block).map_or(0, |block| self.pool.table.holders(block)))
            .collect();
        // a block past the boundary that a prefix shares cannot move: nothing is spilled for it
        if holders.iter().any(|holders| *holders > 1) {
            return Ok(false);
        }
        let held_past = holders.iter().filter(|holders| **holders > 0).count();
        let free_past = (limit - boundary.min(limit)).saturating_sub(held_past);
        let free_below = self.pool.table.free_blocks().saturating_sub(free_past);
        if held_past > free_below {
            // **the one spill order with no asker** (ADR-0069 section 3, slice 2b-5): the idle
            // unpinned seats, the live unpinned ones, then the pinned ones, least recently mapped
            // first in each, each keeping its own tail, no seat a transfer holds (an import in
            // flight, an export chain between its windows: a later window reads its blocks on the
            // card)
            let keep = self.keep_tail_blocks();
            let order = tenta_pool_runtime::spill_order(
                &[],
                &SeatPool::holds_of(&mut super::pool_device::AmdPoolHost(self), keep, &[])?,
            );
            let classes = [&order.idle, &order.gives, &order.live, &order.pinned];
            if self.spills_as_jobs() {
                // **the record waits for spill jobs**, a job a class: the word that asked answers
                // without it, and a later one finds the room landed
                for step in classes {
                    let short = (held_past - free_below).saturating_sub(self.landing_blocks());
                    if short == 0 || step.is_empty() {
                        continue;
                    }
                    self.start_spill_job(step, short, SpillCause::Record)?;
                }
                if self.landing_blocks() > 0 {
                    return Ok(false);
                }
            } else {
                let order: Vec<(usize, usize)> = classes.into_iter().flatten().copied().collect();
                if !order.is_empty() {
                    self.spill_seats(&order, held_past - free_below)?;
                }
            }
        }
        Ok(self.relocate_and_cut(Some(boundary), Give::For(bytes))?.1 > 0)
    }

    /// **Spills up to `blocks` of `seat`'s oldest unshared card blocks to the host store on the host's
    /// word** (ABI 56 `spill_seat`, for another account's shortfall on the card's one budget): each
    /// strictly below the seat's keep tail ([`Self::keep_tail_blocks`]), by the engine's own spill order
    /// ([`Self::spill_seats`]), every row the same logical sequence read in place. Answers the blocks
    /// moved: nothing for a pool without a store, a pinned seat (ABI 53), a seat a transfer holds (ABI
    /// 54/55), a seat holding no more than its tail or a chained pass in flight; fewer where the store
    /// is full.
    ///
    /// **Beside another workspace of the card** ([`Self::shares_one_card`]) the word's purpose is
    /// room on the card's ledger, so the pool then trims its shared tail
    /// ([`Self::give_back_after_a_spill`]: the spare records and rings, the whole top extents the
    /// spill emptied, and what one compaction of at most [`spill_compaction_bound`] blocks empties),
    /// and the answer counts only the room that left the account: the blocks moved, at most the
    /// blocks the room left for another account is worth ([`spill_room_bytes`]: the extents given
    /// back or the account's fall in mapped bytes, less what its hold ahead rose by, so a spare
    /// record the promised seats' hold takes again at once counts nothing). A spill whose
    /// blocks freed room inside extents the pool still needs (one extent of 1,024 blocks holding the
    /// rest, or a draft or verify in flight that keeps the compaction from running) answers zero,
    /// its blocks left in the store: the host reads zero as "this seat gave no room" and asks the
    /// next seat, then gives an idle seat back whole.
    /// A seat holding a promise (a live request) is not spilled at all where even the whole spill
    /// and a whole compaction could empty no extent ([`Self::spill_could_empty_an_extent`]): its
    /// request would read those blocks from host memory for nothing (the host asks live seats only
    /// for another account; its own room asks only idle seats, which always move).
    ///
    /// # Errors
    /// A card that refuses a wait, a copy, a registration or an unmap.
    pub(crate) fn spill_seat_on_word(&mut self, seat: usize, blocks: usize) -> io::Result<usize> {
        SeatPool::spill_seat_on_word(&mut super::pool_device::AmdPoolHost(self), seat, blocks)
    }

    /// **What a card test reads of the ring rule** (2026-11-19) over the first `seats` seats: whether
    /// each seat's ring rides its promise and whether it holds one, the bytes the promised seats'
    /// records still want and the part of them the riding rings are, the account's promised bytes
    /// (its hold ahead and pending grants), one ring record's charge and the ring takes the budget
    /// refused; `None` without a drafter.
    #[cfg(test)]
    pub(crate) fn ring_ride_for_a_test(&self, seats: usize) -> Option<RingRideReading> {
        let drafter = self.drafter.as_deref()?;
        let riding_bytes = {
            let records = self.records();
            records.rule().ring.map_or(0, |charge| {
                tenta_pool_runtime::riding_ring_bytes(
                    records.rings_riding(|seat| records.promise_mark(seat).wants_records()),
                    records.spares(tenta_pool_runtime::RecordTable::Rings),
                    charge,
                )
            })
        };
        let riding = {
            let records = self.records();
            (0..seats).map(|seat| records.held_ahead(seat)).collect()
        };
        Some(RingRideReading {
            riding,
            ringed: (0..seats).map(|seat| drafter.has_ring(seat)).collect(),
            wanted: self.records_still_wanted(None, false),
            riding_bytes,
            promised: self
                .pool_ledger_figures()
                .map_or(0, |(_, promised, _)| promised),
            ring_charge: drafter.ring_cache().record_charge(),
            no_room: drafter.ring_cache().no_room(),
        })
    }

    /// **Takes every free byte of the budget but `keep` as if mapped** (a card test's stand-in for
    /// another holder), answering the bytes taken; [`Self::release_budget_for_a_test`] gives them back.
    #[cfg(test)]
    pub(crate) fn hold_budget_for_a_test(&mut self, keep: u64) -> u64 {
        let Some(ledger) = self.record_ledger.as_ref() else {
            return 0;
        };
        let granule = ledger.granule();
        let taken = ledger.available().saturating_sub(keep) / granule * granule;
        if let Ok(grant) = ledger.request(taken) {
            ledger.mapped(grant);
            taken
        } else {
            0
        }
    }

    /// Gives back what [`Self::hold_budget_for_a_test`] took.
    #[cfg(test)]
    pub(crate) fn release_budget_for_a_test(&mut self, bytes: u64) {
        if let Some(ledger) = self.record_ledger.as_ref() {
            ledger.unmapped(bytes);
        }
    }

    /// **Whether this pool shares its card's budget and is a model whole on that card** (the memory
    /// plan's A12): the trims, the refused hold's rollback and the empty pool's give-back move a pool's
    /// table and backing, which the ranks of a tensor group and the stages of a span must keep alike
    /// whatever another model holds of one of their cards, so they do none of it (several models on a
    /// card under one budget are single-card models; a group's ranks keep the road they had).
    #[must_use]
    pub(crate) fn shares_one_card(&self) -> bool {
        self.pool
            .shares_one_card(self.record_ledger.as_deref(), self.whole_on_one_card())
    }

    /// **Whether this card holds the model whole**: no stage of a span, no rank of a tensor group,
    /// not sharded (the pool's topology, read at every call: a group is connected after the cut).
    pub(crate) fn whole_on_one_card(&self) -> bool {
        self.stage.is_none() && self.tensor_rank().is_none() && !self.sharded
    }

    /// **Holds ahead the records the promised seats will still map** ([`Account::hold_ahead`], the
    /// memory plan's A12, as NVIDIA's `reserve_seat` holds its promised blocks): a promise backs its
    /// key/value extents when it is made ([`Self::back_kv`]), so what it may still map is its seats'
    /// recurrent states, verify shadows and the drafter rings riding their promises
    /// ([`Self::records_still_wanted`], the ring rule of 2026-11-19; the optional rings left out: a
    /// seat without one drafts nothing). Those bytes stay free in the card's budget
    /// but no other workspace's to map. The hold is stated whole each time; nothing for a pool cut at
    /// its size.
    ///
    /// # Errors
    /// The ledger's shortfall for a larger hold than the card's budget leaves beside the others'.
    ///
    /// [`Account::hold_ahead`]: tenta_cache::device_ledger::Account::hold_ahead
    pub(crate) fn hold_promised_records(&self) -> Result<(), tenta_cache::one_budget::Shortfall> {
        self.pool
            .hold_promised_records(self.record_ledger.as_deref(), self)
    }

    /// **The bytes one block takes of the budget over every key and value arena**, at least one.
    pub(crate) fn kv_block_charge(&self) -> u64 {
        self.pool.block_charge(self.record_ledger.as_deref())
    }

    /// **Gives the pool's backed tail back where another workspace shares the card** (the memory
    /// plan's A12, at a release, a truncation or a dropped prefix, as the 3090's trim does): the
    /// spare records and rings, then (a model whole on this card, and at a committed safe point)
    /// every single-holder block past the extents the blocks in use need is moved below them and the
    /// top extents no block is held in or promised from are given back
    /// (`SeatPool::trim_shared_tail`, the shared pool's since ADR-0069 2b-4b-1, the same rows); the
    /// hold is stated again. A pool alone on its card keeps its tail mapped (the next growth would
    /// map it again), and a pool cut at its size has none. Answers the extents given back.
    ///
    /// # Errors
    /// A card that refuses a wait, a copy or an unmap.
    pub(crate) fn trim_shared_tail(&mut self, land: bool) -> io::Result<usize> {
        if !self.shares_one_card() || self.pool.extents.is_none() {
            return Ok(0);
        }
        // (either engine's one trim: the spare records, the shared pool's trim, the hold again)
        super::pool_device::trim_shared_tail(self, land)
    }

    /// **This pool's account of its card's budget now** (a card test's reading, the memory plan's
    /// A12): `(its own mapped bytes, what it may still take, the card's mapped bytes over every
    /// account, whether another workspace shares the card)`, `None` for a pool cut at its size.
    #[cfg(test)]
    pub(crate) fn account_reading(&self) -> Option<(u64, u64, u64, bool)> {
        self.pool.extents?;
        let ledger = self.record_ledger.as_ref()?;
        Some((
            ledger.own_mapped(),
            ledger.available(),
            ledger.device_mapped(),
            ledger.shared(),
        ))
    }

    /// **What the pool ledger lines (`--diagnostics seat-trace`) read of this pool's account**:
    /// `(its own mapped bytes, its promised bytes (pending grants and hold ahead), the card's mapped
    /// bytes over every pool account)`, `None` where the pool draws on no one byte budget.
    #[must_use]
    pub(crate) fn pool_ledger_figures(&self) -> Option<(u64, u64, u64)> {
        let ledger = self.record_ledger.as_ref()?;
        Some((
            ledger.own_mapped(),
            ledger.promised(),
            ledger.device_mapped(),
        ))
    }

    /// **The pool's extents** under the one byte budget, `None` for a pool cut at its size.
    #[must_use]
    pub(crate) const fn kv_extents(&self) -> Option<KvExtents> {
        self.pool.extents
    }

    /// **The pool's backing under the one byte budget**: `(extents backed, blocks the table may hand
    /// out, the budget's free bytes)`, `None` for a pool cut at its size.
    #[must_use]
    pub fn kv_backing(&self) -> Option<(usize, usize, u64)> {
        let extents = self.pool.extents?;
        let free = self.record_ledger.as_ref().map_or(0, PoolLedger::available);
        Some((extents.backed, extents.limit(extents.backed), free))
    }

    /// **What this card's budget can back now, as a rank of a group reads it** (ADR-0069 slice 2b-6,
    /// [`tenta_pool_runtime::RankReading`]): the extents backed and the extents its free bytes back
    /// plainly (with the spare records' bytes, which a plain backing gives back when an arena needs
    /// room), past the promised seats' records with their drafter rings and without them (as a
    /// backing past the records reads them), each at most the pool's range; `None` for a pool cut at
    /// its size.
    pub(crate) fn group_reading(&self) -> Option<tenta_pool_runtime::RankReading> {
        let extents = self.pool.extents?;
        let account = self.record_ledger.as_deref();
        let free = self.budget_free();
        // a plain backing gives the spare records back when an arena needs room, so their bytes
        // are its too (the review's H1)
        let spare = RecordDemand::record_granule(self)
            .map_or(0, |granule| RecordDemand::spare_record_bytes(self, granule));
        let charge = self.pool.extent_charge(account).max(1);
        let room = extents.extents.saturating_sub(extents.backed);
        let more = |records: u64| {
            usize::try_from(free.saturating_sub(records) / charge)
                .unwrap_or(usize::MAX)
                .min(room)
        };
        Some(tenta_pool_runtime::RankReading {
            backed: extents.backed,
            plain: usize::try_from(free.saturating_add(spare) / charge)
                .unwrap_or(usize::MAX)
                .min(room),
            optional: more(self.records_still_wanted(None, true)),
            required: more(self.records_still_wanted(None, false)),
        })
    }
}

/// **A tensor group's map around one word, before it** (ADR-0069 section 3, slice 2b-6, decided
/// change b): where `cards` are the ranks of one in-process tensor group (two or more, every pool
/// backed in extents), every rank is given the group's caps ([`tenta_pool_runtime::group_caps`] of
/// every rank's [`ScheduleEngine::group_reading`]: no rank backs an extent another cannot) and the
/// extents each holds backed are answered for [`settle_group_map`]; `None` (nothing set) for any
/// other model. The ranks run a word's room roads one after another on the calling thread, so the
/// caps hold for every backing the word makes.
pub(crate) fn hold_group_map(cards: &mut [&mut ScheduleEngine]) -> Option<Vec<usize>> {
    if cards.len() < 2 || cards.iter().any(|card| card.tensor_rank().is_none()) {
        return None;
    }
    let readings: Vec<_> = cards
        .iter()
        .map(|card| card.group_reading())
        .collect::<Option<_>>()?;
    let caps = tenta_pool_runtime::group_caps(&readings)?;
    for card in cards.iter_mut() {
        card.pool.group_caps = Some(caps);
    }
    Some(readings.iter().map(|reading| reading.backed).collect())
}

/// **A tensor group's map around one word, after it**: the caps lifted, and where the ranks then
/// back apart (a map a card itself refused after another mapped, the word refused) every rank
/// given back what it backed past where it stood and past the least any rank backs after the word
/// ([`tenta_pool_runtime::refused_floors`]: only extents no block is held in or promised from go),
/// so an extent the word backed on one card alone goes and one every rank backs stays (a word that
/// succeeded keeps what its answer counted, an import's card share among it); ranks still
/// apart after that (a word that went on and mapped rows in an extent one card alone holds) are
/// named, `tenta-backend-amd group_extents_apart backed=..`. Nothing where [`hold_group_map`]
/// answered `None`.
///
/// # Errors
/// A card that refuses a wait or an unmap of the give-back.
pub(crate) fn settle_group_map(
    cards: &mut [&mut ScheduleEngine],
    before: Option<Vec<usize>>,
) -> io::Result<()> {
    let Some(before) = before else {
        return Ok(());
    };
    for card in cards.iter_mut() {
        card.pool.group_caps = None;
    }
    let backed = |cards: &[&mut ScheduleEngine]| -> Vec<usize> {
        cards
            .iter()
            .map(|card| card.pool.extents.map_or(0, |extents| extents.backed))
            .collect()
    };
    let after = backed(cards);
    if after.iter().all(|extents| Some(extents) == after.first()) {
        return Ok(());
    }
    for (card, floor) in cards
        .iter_mut()
        .zip(tenta_pool_runtime::refused_floors(&before, &after))
    {
        if let Some(floor) = floor {
            // (to exactly the floor: `SeatPool::give_back_to_floor`, the refused word's growth
            // margin and an empty pool's slack extent given back too)
            card.give_back_kv_to(floor)?;
        }
    }
    let after = backed(cards);
    if after.iter().any(|extents| Some(extents) != after.first()) {
        eprintln!(
            "tenta-backend-amd group_extents_apart backed={} before={}",
            after
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
            before
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(","),
        );
    }
    Ok(())
}

/// **What [`ScheduleEngine::prepare_import_room`] answers**: the shared pool's
/// ([`tenta_pool_runtime::ImportRoom`]).
pub(crate) use tenta_pool_runtime::ImportRoom;

/// **Whether an import's image can ever be placed on one card of the model**: the shared rule
/// ([`tenta_pool_runtime::import_fit`]), which this backend feeds its fixed part and keep tail.
pub(crate) use tenta_pool_runtime::ImportFit;

impl ScheduleEngine {
    /// **This card's figures of [`ImportFit`] for an image of `blocks` blocks**: the pool's own
    /// ([`tenta_pool_runtime::SeatPool::import_fit`]) with AMD's fixed part of the budget, the KV
    /// ring's banks and one state record of the importing seat (a recurrent model whose records the
    /// budget backs, [`super::state_records::StateRecords::record_charge`]), and, where `lead` (the
    /// prefix roads, which place an image's leading blocks in the host store), the keep tail. The
    /// seat-image road maps the whole image on the card (`take_seat_image`: its room is made by
    /// spilling other seats, `card_room_for`, never by placing a lead), so it counts no store.
    #[must_use]
    pub(crate) fn import_fit(&self, blocks: usize, lead: bool) -> ImportFit {
        let record = if self.recurrent_layers > 0 {
            self.working.state_records.record_charge()
        } else {
            0
        };
        let ring = self
            .kv_stream
            .as_ref()
            .map_or(0, super::kv_stream::KvStream::charged);
        self.pool.import_fit(
            blocks,
            self.record_ledger.as_deref(),
            ring.saturating_add(record),
            lead.then(|| self.keep_tail_blocks()),
        )
    }
}

/// **What a refused claim's seat and pool stand at**: the shared pool's
/// ([`tenta_pool_runtime::ClaimRoom`]).
pub(crate) use tenta_pool_runtime::ClaimRoom;

/// **What a backing did** ([`ScheduleEngine::back_kv`], [`ScheduleEngine::back_kv_past_records`]):
/// the shared pool's ([`tenta_pool_runtime::Backing`]).
pub(crate) use tenta_pool_runtime::Backing;

/// **[`ScheduleEngine::mapping_refusal`]'s answer**, from the refusal, where the seat and the pool
/// stand, and the budget's bytes of a count of blocks: the shared pool's rule
/// ([`tenta_pool_runtime::seat_pool::mapping_refusal_of`]) as AMD's error, a claim the pool can
/// never hold `INVALID`, worded ([`PoolNeverHolds`]), a room short now [`PoolRoomShort`], and every
/// other refusal the block table's.
pub(crate) fn mapping_refusal_of(
    seat: usize,
    reach: usize,
    refusal: tenta_cache::CapacityRefusal,
    room: ClaimRoom,
    bytes_of: impl Fn(usize) -> Option<u64>,
) -> io::Error {
    // AMD words a step's refusal from the table's figures: no backing's shortfall is carried
    claim_refusal_error(tenta_pool_runtime::seat_pool::mapping_refusal_of(
        seat, reach, refusal, room, bytes_of, None,
    ))
}

/// A claim's refusal as AMD's error: the pool's through its payloads, the block table's whole.
fn claim_refusal_error(
    answer: Result<tenta_pool_runtime::PoolRefusal, tenta_cache::CapacityRefusal>,
) -> io::Error {
    match answer {
        Ok(refusal) => super::pool_device::pool_refusal_error(refusal),
        Err(refusal) => io::Error::other(refusal),
    }
}

/// **A room shortfall forced on purpose** (the ordinary `BUSY` contract's card tests): from the
/// `skip`-th call on, every [`ScheduleEngine::card_room_for`] of the card of rank `rank` (zero for
/// one card) in this process answers `PoolRoomShort` while the [`room_short_for_tests::Armed`]
/// guard lives; and while it is armed every pass counts as one that may take room
/// ([`ScheduleEngine::pass_takes_room`]), so a group rehearses it. **It cannot leak into another
/// test**: it is armed only under the plugin's lock (`plugin::executor::plugin_lock`), which every
/// test that opens a card holds for its whole length, no test without a card reaches a card's room,
/// and the guard disarms when it drops, on a panic too.
#[cfg(test)]
pub(crate) mod room_short_for_tests {
    use std::sync::MutexGuard;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RANK: AtomicUsize = AtomicUsize::new(usize::MAX);
    static SKIP: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// **The shortfall while it lives**; dropped, it disarms.
    #[must_use = "the shortfall is disarmed when the guard drops"]
    pub(crate) struct Armed;

    impl Drop for Armed {
        fn drop(&mut self) {
            disarm();
        }
    }

    /// Arms the shortfall on `rank` from its `skip`-th call, the count started again, under the
    /// plugin's lock `_held`.
    pub(crate) fn arm(_held: &MutexGuard<'static, ()>, rank: usize, skip: usize) -> Armed {
        CALLS.store(0, Ordering::SeqCst);
        SKIP.store(skip, Ordering::SeqCst);
        RANK.store(rank, Ordering::SeqCst);
        Armed
    }

    /// Disarms it.
    pub(crate) fn disarm() {
        RANK.store(usize::MAX, Ordering::SeqCst);
    }

    /// Whether it is armed.
    pub(crate) fn armed() -> bool {
        RANK.load(Ordering::SeqCst) != usize::MAX
    }

    /// Whether this call of the card of rank `rank` answers the shortfall.
    pub(crate) fn fails_now(rank: usize) -> bool {
        RANK.load(Ordering::SeqCst) == rank
            && CALLS.fetch_add(1, Ordering::SeqCst) >= SKIP.load(Ordering::SeqCst)
    }
}

/// **A step's mapping the pool cannot hold now** (`AmdPluginRefusal::PoolRoomShort`, `BUSY`): nothing
/// mapped, `bytes_short` named.
#[derive(Debug)]
pub struct PoolRoomShort {
    pub detail: String,
}

impl std::fmt::Display for PoolRoomShort {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for PoolRoomShort {}

/// **A claim the pool can never hold** ([`mapping_refusal_of`]): more blocks in all than the pool
/// could ever hand out, so no block that frees makes it fit. `INVALID`, worded
/// (`AmdPluginRefusal::CacheRefused`): the request is the caller's to cut, never an ordinary `BUSY`
/// the host would wait out.
#[derive(Debug)]
pub(crate) struct PoolNeverHolds {
    pub(crate) detail: String,
}

impl std::fmt::Display for PoolNeverHolds {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for PoolNeverHolds {}

/// **A step's run the caller named wrong, refused before any effect** (`AmdPluginRefusal::StepRefused`, `INVALID`): a
/// run starting past what its seat holds, one that reads a window its rings dropped, one past its mapped blocks or the
/// served window. Nothing ran and no block moved, so it is the request's error and never a lost device: crossed as
/// `DEVICE_LOST`, one bad request fenced the card and every model on it.
#[derive(Debug)]
pub(crate) struct StepRefused {
    pub(crate) detail: String,
}

impl std::fmt::Display for StepRefused {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for StepRefused {}

/// **`error`, a refusal of a step before any effect, as the typed [`StepRefused`]** it crosses the plugin as.
pub(crate) fn step_refused(error: std::io::Error) -> std::io::Error {
    std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        StepRefused {
            detail: error.to_string(),
        },
    )
}

/// **An import refused for the card's room** (`AmdPluginRefusal::ImportRoomShort`, `BUSY`): nothing
/// taken, `bytes_short` named.
#[derive(Debug)]
pub struct ImportRoomShort {
    pub detail: String,
}

impl std::fmt::Display for ImportRoomShort {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.detail)
    }
}

impl std::error::Error for ImportRoomShort {}

/// **Where the store's counters are named** beside the drop ([`ScheduleEngine::report_kv_store`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum KvStoreAt {
    /// A spill put the first block into an empty store.
    Spill,
    /// A seat that held store blocks was cut to nothing.
    Release,
}

/// **[`kv_store_line`] where the store starts or stops holding a seat's blocks**: the counters `now`,
/// then ` at=<spill|release> seat=<n> rank=<r>`, `rank` the card's rank in its tensor group (0 for a
/// card in none). One function for both engines: the dense engine wrote `rank=0` on every rank of a
/// group until 2026-11-26, so two ranks' lines could not be told apart.
pub(crate) fn kv_store_at_line(
    now: &str,
    at: KvStoreAt,
    seat: usize,
    rank: Option<usize>,
) -> String {
    format!(
        "{now} at={} seat={seat} rank={}",
        match at {
            KvStoreAt::Spill => "spill",
            KvStoreAt::Release => "release",
        },
        rank.unwrap_or(0)
    )
}

/// **The host store's and the KV ring's cumulative counters** as one stderr line: `tenta-backend-amd
/// kv_store spilled=<blocks spilled since the cut> store_held=<store slots holding a block now>
/// ring_passes=<passes streamed through the ring> ring_layer_blocks=<layer blocks the ring copied>`.
pub(crate) fn kv_store_line(spilled: u64, store_held: usize, passes: u64, copied: u64) -> String {
    format!(
        "tenta-backend-amd kv_store spilled={spilled} store_held={store_held} ring_passes={passes} \
         ring_layer_blocks={copied}"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A store past the pieces the pool may place is cut to them, never refused** (the served
    /// start of 2026-11-27: Bielik 7B whole on a 32 GB card, `--prefix-cache off`, the default
    /// `--ram` of a 62 GiB host, so a store of 45.6 GB below a `P` of 26 GB): the dense engine's
    /// extents over 80 arenas place 17,200 pieces there, past 16,384, and the load was refused.
    /// The cut keeps the store extents the pieces leave: the layout over what it answers is
    /// within the pieces, holds the card's extents as they were and every store extent that
    /// fits, and a store within the pieces keeps its bytes.
    ///
    /// **Mutation (run).** Answer `asked` whatever the pieces: the layout places 17,200 and this
    /// fails. Keep one extent more (`over / arenas`, rounded down): the layout is past the
    /// pieces and this fails.
    #[test]
    fn a_store_past_the_pools_pieces_is_cut_to_them() {
        use crate::kernels::catalogue::CacheStreams;
        use crate::kernels::chunk::{DENSE_EXTENTS, dense_budget_blocks, dense_geometry_of};

        const LAYERS: usize = 40;
        const P: u64 = 25_994_783_129;
        let row = crate::kernels::chunk::DenseHeads::WHOLE.kv_elements();
        let geometry = dense_geometry_of(128, 36_864, row).expect("a geometry");
        for streams in [CacheStreams::HALF, CacheStreams::FP8] {
            let (keys, values) = streams.dense_rows();
            let a_block = geometry.block_run_elements(1).expect("a block");
            let block = [keys.bytes(a_block) as u64, values.bytes(a_block) as u64];
            let blocks =
                dense_budget_blocks(P, LAYERS, (128, 36_864), row, streams).expect("a range");
            let lay = |store: u64| {
                layout_under(
                    &DENSE_EXTENTS,
                    Some(P),
                    geometry,
                    LAYERS,
                    block,
                    (blocks, 1),
                    store,
                    0,
                )
            };
            // a store within the pieces keeps its bytes
            let small = 20_u64 << 30;
            assert!(lay(small).pieces <= MOST_POOL_PIECES);
            assert_eq!(
                store_the_pieces_leave(&lay(small), LAYERS, block, small),
                small
            );
            // the served start's store passes them
            let asked = 45_602_018_508_u64;
            let whole = lay(asked);
            assert!(
                whole.pieces > MOST_POOL_PIECES,
                "{streams:?}: {} pieces",
                whole.pieces
            );
            let kept = store_the_pieces_leave(&whole, LAYERS, block, asked);
            assert!(kept < asked && kept > 30 << 30, "{streams:?}: {kept}");
            let cut = lay(kept);
            assert!(
                cut.pieces <= MOST_POOL_PIECES,
                "{streams:?}: {}",
                cut.pieces
            );
            assert_eq!(
                (cut.extents, cut.per_extent),
                (whole.extents, whole.per_extent)
            );
            // every store extent that fits: one more is past the pieces
            let chunk = LAYERS as u64 * cut.per_extent as u64 * (block[0] + block[1]);
            assert_eq!(kept % chunk, 0);
            assert!(lay(kept + chunk).pieces > MOST_POOL_PIECES);
        }
    }

    /// **A stage window's sets come out of the host store's bytes** (decision 8, step 6c): the
    /// store's chunks and the window's sets together stay within what role 19 names, the window
    /// first as far as the store keeps one chunk, and a store that holds no chunk beside one
    /// window extent keeps its bytes and has no window.
    ///
    /// **Mutation.** Leave the sets beside the store (the store's bytes unchanged), keep no chunk
    /// for the store, or read the window back without the store's chunks: each fails (run
    /// 2026-11-23).
    #[test]
    fn a_stage_windows_sets_come_out_of_the_host_stores_bytes() {
        const MIB: u64 = 1 << 20;
        // the served shape of 2026-11-23: chunks of 252 MiB, a window extent's sets 31.5 MiB
        // (an eighth of a chunk over sixteen layers), a store of 1,920 MiB, a window of 34
        let (chunk, set) = (252 * MIB, 63 * MIB / 2);
        let (store, window) = store_beside_stage_sets(1_920 * MIB, 34, set, chunk);
        assert_eq!((store, window), (1_920 * MIB - 34 * set, 34));
        let chunks = usize::try_from(store / chunk).unwrap();
        assert_eq!(chunks, 3, "seven chunks before the sets were taken out");
        let named = window_the_store_leaves(1_920 * MIB, (chunks, chunk), set, 34);
        assert_eq!(named, 34);
        assert!(chunks as u64 * chunk + named as u64 * set <= 1_920 * MIB);
        // a small store: the window is cut so the store keeps one chunk
        let (store, window) = store_beside_stage_sets(600 * MIB, 34, set, chunk);
        assert_eq!(window, 11, "(600 - 252) MiB over 31.5 MiB");
        assert!(store >= chunk && store + window as u64 * set == 600 * MIB);
        // one chunk exactly, or less: the store whole and no window
        for bytes in [252 * MIB, 252 * MIB + set - 1, 100 * MIB, 0] {
            assert_eq!(
                store_beside_stage_sets(bytes, 34, set, chunk),
                (bytes, 0),
                "{bytes}"
            );
        }
        // read back from a layout: what the chunks leave, never past the bound, none with no chunk
        assert_eq!(window_the_store_leaves(1_920 * MIB, (7, chunk), set, 34), 4);
        assert_eq!(
            window_the_store_leaves(1_920 * MIB, (1, chunk), set, 34),
            34
        );
        assert_eq!(window_the_store_leaves(1_920 * MIB, (0, chunk), set, 34), 0);
        assert_eq!(window_the_store_leaves(1_920 * MIB, (8, chunk), set, 34), 0);
        assert_eq!(
            store_beside_stage_sets(1_920 * MIB, 34, 0, chunk),
            (1_920 * MIB, 0)
        );
        assert_eq!(
            store_beside_stage_sets(1_920 * MIB, 34, set, 0),
            (1_920 * MIB, 0)
        );
    }

    /// **A stage window is cut by the seat's window, the tier, the ids and KFD's bound**
    /// (decision 8's two bounds, [`stage_window_extents`]): the extents one seat's window fills,
    /// rounded up; no more than the tier's slots fill, rounded down; no id past the kernels'
    /// 32-bit addressing behind the card's and the store's extents; no registration past what
    /// KFD's bound leaves, an extent of every arena each; none where a bound leaves no whole
    /// extent, and an unread bound cuts nothing.
    ///
    /// **Mutation.** Drop any of the four terms, round the seat's window down or the tier up,
    /// or count the ids without the extents before the window: each fails (run 2026-11-23).
    #[test]
    fn a_stage_window_is_cut_by_the_seats_window_the_tier_the_ids_and_the_bound() {
        let cut = StageWindowCut {
            per_extent: 1_024,
            region_blocks: 16_384 + 3,
            shallow_extents: 40,
            tier_slots: 1 << 20,
            chunk_bytes: 1 << 30,
            kfd_room: Some(64 << 30),
        };
        assert_eq!(
            stage_window_extents(cut),
            17,
            "one seat's window, rounded up"
        );
        assert_eq!(
            stage_window_extents(StageWindowCut {
                tier_slots: 5 * 1_024 + 1_023,
                ..cut
            }),
            5,
            "the tier's whole extents"
        );
        let most = BlockTable::MOST_ADDRESSABLE_BLOCKS / 1_024;
        assert_eq!(
            stage_window_extents(StageWindowCut {
                shallow_extents: most - 3,
                ..cut
            }),
            3,
            "the ids left behind the card and the store"
        );
        assert_eq!(
            stage_window_extents(StageWindowCut {
                kfd_room: Some((9 << 30) + 5),
                ..cut
            }),
            9,
            "what the bound still registers"
        );
        assert_eq!(
            stage_window_extents(StageWindowCut {
                kfd_room: None,
                ..cut
            }),
            17,
            "an unread bound cuts nothing"
        );
        for none in [
            StageWindowCut {
                tier_slots: 1_023,
                ..cut
            },
            StageWindowCut {
                shallow_extents: most,
                ..cut
            },
            StageWindowCut {
                kfd_room: Some((1 << 30) - 1),
                ..cut
            },
            StageWindowCut {
                per_extent: 0,
                ..cut
            },
            StageWindowCut {
                chunk_bytes: 0,
                ..cut
            },
        ] {
            assert_eq!(stage_window_extents(none), 0, "{none:?}");
        }
    }

    /// **Beside a chained pass the spill word moves nothing and answers zero, before anything
    /// moves** (ABI 56 `spill_seat`): the chained step reads the rows and blocks a spill would
    /// rewrite. Only a card reaches the road (the engine needs its runner), so this holds its order
    /// in the source: the chained check returns `Ok(0)` before the draft is settled, the ledger read
    /// and the spill made. The compaction's half (it moves nothing beside a chained pass, a draft
    /// ahead or a pending verify) is the shared pool's since ADR-0069 2b-4b-1, held by
    /// `tenta-pool-runtime`'s `relocate_compaction_moves_nothing_away_from_rest` over a scripted
    /// device; here the engine's view answers the three as the engine holds them (`pool_parts`'s
    /// `InFlight`). **Mutation caught:** the check moved after the spill, a nonzero answer there, or
    /// a view that leaves the chain, the draft ahead or the pending verify out.
    #[test]
    fn a_spill_beside_a_chained_pass_moves_nothing_and_answers_zero() {
        // the word's road is the shared pool's since ADR-0069 commit 3b-3a (`room_road.rs`)
        let road: String = include_str!("../../../../../crates/pool-runtime/src/room_road.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let body = &road[road.find("pub fn spill_seat_on_word<").expect("the word")..];
        let body = &body[..body.find("\n    }\n").expect("its end")];
        let chained = body.find("if chained > 0 {").expect("the chained check");
        // the answer inside the chained branch itself, up to its closing brace
        let branch = &body[chained..];
        let branch = &branch[..branch.find("\n        }").expect("the branch's end")];
        assert!(
            branch.contains("return Ok(0);"),
            "the chained branch answers zero"
        );
        let answer = chained + branch.len();
        for later in [
            "host.settle_ahead();",
            "readings(host)",
            "Self::spill_seats(",
        ] {
            assert!(
                body.find(later).expect(later) > answer,
                "{later} after the chained answer"
            );
        }
        // AMD's word is the shared road over this engine
        let budget: String = include_str!("kv_budget.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        assert!(budget.contains(
            "SeatPool::spill_seat_on_word(&mut super::pool_device::AmdPoolHost(self), seat, blocks)"
        ));
        // the compaction's at-rest rule is the shared pool's (`InFlight::at_rest` of the view's
        // reading); the view reads the three as the engine holds them
        let device: String = include_str!("pool_device.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let parts = &device[device
            .find("pub(crate) fn pool_parts(")
            .expect("the device's parts")..];
        let parts = &parts[..parts.find("\n    }\n").expect("its end")];
        assert!(parts.contains("chained: self.chained.len(),"));
        assert!(parts.contains("ahead: self.ahead.is_some(),"));
        assert!(parts.contains("pending_verify: self.pending.iter().any(Option::is_some),"));
    }

    /// **A spill answers only the room it left for another account**: the blocks moved where an
    /// extent went back or the account fell by their worth, fewer where it fell by less, zero where
    /// nothing went or the hold ahead took it again (the two-model cell of 2026-11-19: three spills of
    /// 179, 177 and 28 blocks freed room inside the one 1,024-block extent the 27B still needed and
    /// were read as room given; on the first rerun one gave back a spare 150 MiB record that its
    /// promised seat's hold took again at once, and was answered 150). **Mutation caught:** an
    /// answer of the blocks moved whatever was given, one past them, or a give the hold takes back
    /// counted as room.
    #[test]
    fn a_spill_answers_only_the_room_it_left_for_another_account() {
        use tenta_pool_runtime::{spill_answer, spill_room_bytes};
        let block = 1 << 20;
        let record = 150 << 20;
        assert_eq!(spill_answer(179, spill_room_bytes(0, 0, 0), block), 0);
        assert_eq!(
            spill_answer(179, spill_room_bytes(1 << 30, 0, 0), block),
            179
        );
        // an extent given back and not yet credited to the account still counts
        assert_eq!(spill_room_bytes(1 << 30, 0, 0), 1 << 30);
        // a spare record is worth 150 blocks of 1 MiB, unless the hold ahead takes it again
        assert_eq!(
            spill_answer(179, spill_room_bytes(0, record, 0), block),
            150
        );
        assert_eq!(
            spill_answer(179, spill_room_bytes(0, record, record), block),
            0
        );
        assert_eq!(spill_answer(28, spill_room_bytes(0, record, 0), block), 28);
        assert_eq!(spill_answer(5, 1 << 30, 0), 5);
    }

    /// **The pin goes with the seat** (ABI 53: it lasts until lifted, or until the seat is released or
    /// retired): `release_seat` (its untrimmed release, which an encode's passes use too) and
    /// `retire_seat` lift it on every card, and `card_room_for` spills a
    /// pinned asking seat's own blocks second, before the live seats' (the one spill order, ADR-0069
    /// slice 2b-5). **Mutation caught:** a release or a retirement that keeps the pin, or the
    /// pinned-asker swap back on either road.
    #[test]
    fn a_release_and_a_retirement_lift_the_pin_and_a_pinned_asker_spills_second() {
        let resident: String = include_str!("../../plugin/resident.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        // (`retire_seat` runs its word, `retire_untrimmed`, as the end of an export chain, ABI 55)
        for word in ["    fn release_untrimmed(", "    fn retire_untrimmed("] {
            let body = &resident[resident.find(word).expect("the word")..];
            let body = &body[..body.find("\n    }\n").expect("its end")];
            assert!(body.contains("self.set_pin(seat, false);"), "{word}");
        }
        // `release_seat` is the untrimmed release and the trim after it
        let body = &resident[resident.find("    pub fn release_seat(").expect("the word")..];
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(body.contains("model.release_untrimmed(slot)"));
        // **the room's order is the one spill order** (ADR-0069 slice 2b-5, decided change a): a
        // pinned asker's own blocks are the order's second class, before the live seats', on both
        // roads (the crate's `room_road_a_pinned_asker_spills_before_the_live_seats` holds it);
        // the pinned-asker swap is gone
        let road: String = include_str!("../../../../../crates/pool-runtime/src/room_road.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let body = &road[road.find("fn card_room_for_timed<").expect("the room")..];
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(body.contains("spill_order(&own, &holds)"));
        assert!(body.contains("for step in order.classes() {"));
        assert!(!body.contains("is_pinned(seat)"));
        let jobs = &road[road.find("fn room_by_spill_jobs<").expect("the jobs road")..];
        let jobs = &jobs[..jobs.find("\n    }\n").expect("its end")];
        assert!(jobs.contains("for step in [gives, own, live, pinned] {"));
        assert!(!jobs.contains("is_pinned(seat)"));
    }

    /// **A model whose seats rewind keeps its granted store exactly where a checked road fills
    /// its writes** ([`rewinding_store_bytes`], ADR-0069's amendment of 2026-11-25): the mixed
    /// engine where its spills are jobs, the dense engine whole on one card and as a rank of a
    /// tensor group (2026-11-26), never as a stage of a span; a model that cannot rewind keeps
    /// it on every pool, as before.
    ///
    /// **Mutation.** Answer zero for every model that rewinds (the rule before the amendment),
    /// keep the grant on a pool with no road, or cut a recurrent model's: each fails (run
    /// 2026-11-25); the dense cut asking with `whole_on_one_card` alone fails (run 2026-11-26).
    #[test]
    fn a_rewinding_model_keeps_its_store_where_a_road_fills_its_writes() {
        const GRANT: u64 = 3 << 30;
        assert_eq!(rewinding_store_bytes(true, true, GRANT), GRANT);
        assert_eq!(rewinding_store_bytes(true, false, GRANT), 0);
        assert_eq!(rewinding_store_bytes(false, true, GRANT), GRANT);
        assert_eq!(rewinding_store_bytes(false, false, GRANT), GRANT);
        assert_eq!(rewinding_store_bytes(true, true, 0), 0);
        // the cut asks it with the pool's own topology, the one a disk tier is cut by
        let schedule: String = include_str!("../schedule.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let compact: String = schedule.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(compact.contains(
            "rewinding_store_bytes( shape.rewinds(), !sharded && stage_port.is_none() && \
             !budget_range, host_store_bytes, )"
        ));
        assert!(!compact.contains("if shape.rewinds() { 0 }"));
        // the dense cut: one whole card, or a rank of a tensor group; a span's stage keeps none
        // (the production half alone: the tests' own copies of these words are no proof)
        let dense: String = include_str!("../chunk.rs")
            .split_once("\n#[cfg(test)]\npub(crate) mod tests {")
            .expect("the dense engine's tests")
            .0
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let dense: String = dense.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            dense.contains(
                "rank_of_a_group: stage.as_ref().is_some_and(|cut| cut.tensor.is_some()),"
            )
        );
        assert!(dense.contains("whole_on_one_card: stage.is_none(),"));
        assert!(dense.contains(
            "rewinding_store_bytes( true, whole_on_one_card || rank_of_a_group, \
             budget.host_store, )"
        ));
    }

    /// **The dense engine's ranks of a group serve one store** (the mixed group's rule, read from
    /// `LoadSession::cut_dense_stages`): a rank's share is clamped by [`group_store_share`] under
    /// the process's one registration bound, with the move pool promised first; after the cut
    /// every rank is cut to the least chunk count any rank reserved, and a load whose ranks still
    /// hold unequal slots is refused (`one_store`) before the pools are compared.
    ///
    /// **Mutations (run 2026-11-26).** The clamp taken out, the cut to the least taken out, or
    /// `one_store` not asked: each fails.
    #[test]
    fn the_dense_ranks_of_a_group_cut_one_agreed_store() {
        let resident: String = include_str!("../../plugin/resident.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let cut = &resident[resident
            .find("fn cut_dense_stages(")
            .expect("the dense cut")..];
        let cut = &cut[..cut.find("\n    }\n").expect("its end")];
        let cut: String = cut.split_whitespace().collect::<Vec<_>>().join(" ");
        let at = |needle: &str| {
            cut.find(needle)
                .unwrap_or_else(|| panic!("the dense group's load lacks `{needle}`"))
        };
        let promised = at("self.promise_move_pool();");
        let budget = at(
            "let (extent, mut budget) = self.dense_budget_extent(extent, &counts, row, cache)?;",
        );
        let clamp = at(
            "if group && ranks > 1 && let Some(budget) = budget.as_mut() && let Some(room) = \
             crate::memory::system_bound::registrable() { budget.host_store = budget .host_store \
             .min(crate::kernels::schedule::group_store_share( room, ranks, \
             crate::memory::system_bound::promised(), budget.move_pool, )); }",
        );
        let least = at(
            "if group { if let Some(least) = engines .iter() .map(|(engine, _)| \
             engine.host_store_chunks()) .min() { for (engine, _) in &mut engines { engine \
             .cut_host_store_to(least) .map_err(|error| load_refusal(&error))?; } } one_store( \
             engines .iter() .map(|(engine, _)| engine.host_tier().map_or(0, |(_, slots, ..)| \
             slots)), )?; }",
        );
        assert!(
            promised < budget && budget < clamp && clamp < least,
            "the move pool is promised before the budget is read, the share clamped before the \
             ranks are cut, and the ranks agree after it"
        );
    }

    /// **Every road that maps a seat's row asks the write's word before its room** (decision 2 of
    /// the same amendment), over either engine: the mixed engine's `card_room_for` asks
    /// `pool_device::room_for_pass` after its rise, and that asks
    /// `pool_device::write_ready_for_pass` before the shared room road (a cut gives slots and card
    /// blocks back first); the word is asked of an engine whose seats rewind alone, cuts on a `Cut`
    /// answer once and asks again, and answers a fill in flight as the rise's ordinary `BUSY`.
    ///
    /// **Mutation.** Drop the ask from `room_for_pass` or move it past the room, ask it of every
    /// shape, cut without asking again, cut in a loop, or answer `InFlight` as ready: each fails
    /// (run 2026-11-25; the card's
    /// `a_rewinding_seat_reused_inside_a_spilled_block_answers_the_resident_rows` holds the rows).
    #[test]
    fn a_rows_mapping_asks_the_writes_word_after_the_rise_and_before_the_room() {
        let strip = |source: &str| -> String {
            source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let body_of = |source: &str, word: &str, end: &str| -> String {
            let body = &source[source.find(word).expect("the word")..];
            body[..body.find(end).expect("its end")]
                .split_whitespace()
                .collect::<Vec<_>>()
                .join(" ")
        };
        let budget = strip(include_str!("kv_budget.rs"));
        let device = strip(include_str!("pool_device.rs"));
        let mixed = body_of(&budget, "    pub(crate) fn card_room_for(", "\n    }\n");
        assert!(
            mixed
                .contains("super::pool_device::room_for_pass(self, seat, position, reach, writes)")
                && !mixed.contains("SeatPool::card_room_for(")
        );
        let room = body_of(&device, "pub(crate) fn room_for_pass<", "\n}\n");
        let rise = room
            .find("rise_for_pass(engine, &members)?;")
            .expect("the rise");
        assert!(room.contains(
            "let mut members: Vec<usize> = std::iter::once(seat) \
             .chain(writes.iter().map(|&(member, _)| member)) .collect();"
        ));
        let write = room
            .find("write_ready_for_pass(engine, seat, position, writes)?;")
            .expect("the write's word");
        let shared = room.find("SeatPool::card_room_for(").expect("the room");
        assert!(rise < write && write < shared);
        let rises = body_of(&device, "pub(crate) fn rise_for_pass<", "\n}\n");
        assert!(rises.contains("if engine.pool_mut().table.deep_slots() == 0 { return Ok(()); }"));
        assert!(
            rises.contains("SeatPool::rise_before_step(&mut AmdPoolHost(engine), seat, seats)?")
        );
        assert!(rises.contains(
            "if waits { return Err(io::Error::other( \
             crate::plugin::AmdPluginRefusal::StepInFlight(RISE_IN_FLIGHT), )); }"
        ));
        let word = body_of(&device, "pub(crate) fn write_ready_for_pass<", "\n}\n");
        assert!(word.contains(
            "if !engine.rewinds() || !engine.pool_mut().table.has_store() { return Ok(()); }"
        ));
        assert_eq!(
            word.matches("SeatPool::write_ready_before_step(").count(),
            2
        );
        assert_eq!(
            word.matches("cut_for_write(engine, member, to)?;").count(),
            1
        );
        let cut = word
            .find("cut_for_write(engine, member, to)?;")
            .expect("the cut");
        let again = word
            .rfind("SeatPool::write_ready_before_step(")
            .expect("asked again");
        assert!(cut < again && !word.contains("loop {") && !word.contains("while "));
        assert!(word.contains("StepWrite::InFlight => waits = true,"));
        assert!(word.contains(
            "if waits { return Err(io::Error::other( \
             crate::plugin::AmdPluginRefusal::StepInFlight(RISE_IN_FLIGHT), )); }"
        ));
        // the cut is the table's alone, with the row sent
        let cut = body_of(&device, "fn cut_for_write<", "\n}\n");
        assert!(cut.contains(".truncate_and_row(seat, positions)"));
        assert!(cut.contains(".send_row(RowTable::Pool, mapped.at(), row)?"));
        assert!(!cut.contains("drafter") && !cut.contains("state_positions"));
    }

    /// **A trim answers no word** (the memory plan's A12): `release_seat`, `retire_seat`,
    /// `truncate_seat` and `drop_prefix` answer their own outcome after the trim of the pool's tail,
    /// which a card refusal leaves on stderr and the group 39 record, and the trim runs only on a
    /// model whole on one card. **Mutation caught:** a word that answers the trim's error, a
    /// retirement that leaves its record on the account until the next release, a trim decided card
    /// by card on a group, or a detach that leaves the drafter's rings on the target's account.
    #[test]
    fn a_trim_answers_no_word_and_runs_on_one_card_alone() {
        let strip = |source: &str| -> String {
            source
                .lines()
                .filter(|line| !line.trim_start().starts_with("//"))
                .collect::<Vec<_>>()
                .join("\n")
        };
        let resident = strip(include_str!("../../plugin/resident.rs"));
        assert!(!resident.contains("trim_shared_tails()?"));
        for word in [
            "    pub fn release_seat(",
            "    pub fn retire_seat(",
            "    pub fn truncate_seat(",
            "    pub fn drop_prefix(",
        ] {
            let body = &resident[resident.find(word).expect("the word")..];
            let body = &body[..body.find("\n    }\n").expect("its end")];
            assert!(body.contains("self.trim_shared_tails();"), "{word}");
        }
        let budget = strip(include_str!("kv_budget.rs"));
        let trim = &budget[budget.find("fn trim_shared_tail(").expect("the trim")..];
        assert!(
            trim[..trim.find("\n    }\n").expect("its end")].contains("self.shares_one_card()")
        );
        let schedule = strip(include_str!("../schedule.rs"));
        let detach = &schedule[schedule.find("pub fn detach_drafter(").expect("the detach")..];
        assert!(detach[..detach.find("\n    }\n").expect("its end")].contains("undraw_rings()"));
    }

    /// **The ranks of a group share the bound alike, and a rank reserving after another finds its
    /// share still there**: each rank's share is the room past every pool promised (a group's pool
    /// times its ranks) and what each rank keeps back, over the ranks; the room the first rank leaves,
    /// less what the second keeps back, still holds the second's share but for two chunks, which the
    /// cut to the least count then evens out. **Mutation.** Divide the room before taking the kept-back
    /// bytes off, keep the fallback once for a group, or not at all: this fails.
    #[test]
    fn the_ranks_of_a_group_share_the_bound_alike() {
        let staging = 2 * crate::kernels::transfer::TRANSFER_STAGING_BYTES;
        let room = 62_000_000_000_u64;
        let pool = 3_221_225_472_u64;
        let promised = 2 * pool;
        let share = group_store_share(room, 2, promised, RegionsKept::Pool(pool));
        assert_eq!(share, (room - promised - 2 * staging) / 2);
        assert_eq!(
            group_store_share(room, 1, pool, RegionsKept::Pool(pool)),
            room - pool - staging
        );
        assert_eq!(
            group_store_share(promised, 2, promised, RegionsKept::Pool(pool)),
            0,
            "nothing past what is kept back"
        );
        assert_eq!(
            group_store_share(room, 2, 0, RegionsKept::Fallback),
            (room - 2 * (STORE_KEPT_FOR_REGIONS + staging)) / 2,
            "the fallback on every rank where the plan names no move pool"
        );
        // the second rank's room past the first's reservation and what it keeps back
        let chunk = 536_739_840_u64;
        let first = share / chunk * chunk;
        let second_room = (room - first).saturating_sub(store_kept_back(
            promised,
            RegionsKept::Pool(pool),
            chunk,
        ));
        assert!(second_room.min(share) / chunk + 2 >= first / chunk);
    }

    /// **A store keeps back every move pool promised, or the stated fallback, beside the staging and
    /// two chunks**, and two models loaded back to back leave room for both pools: the second's store
    /// keeps back the first's promise too. **Mutation.** Keep back only the load's own pool, or the
    /// fallback where the plan names a pool: this fails.
    #[test]
    fn a_store_keeps_back_every_move_pool_promised() {
        let staging = 2 * crate::kernels::transfer::TRANSFER_STAGING_BYTES;
        let chunk = 536_739_840_u64;
        assert_eq!(
            store_kept_back(6 << 30, RegionsKept::Pool(6 << 30), chunk),
            (6 << 30) + staging + 2 * chunk
        );
        assert_eq!(
            store_kept_back(0, RegionsKept::Fallback, chunk),
            STORE_KEPT_FOR_REGIONS + staging + 2 * chunk
        );
        assert_eq!(regions_kept_back(1 << 28, RegionsKept::Nothing), 1 << 28);
        // two models loaded back to back, each promising its pool before its cut and both pools
        // registered after both loads: the second store leaves room for both pools
        let room = 62_352_115_200_u64;
        let pool = 8_053_063_680_u64;
        let reserve = |room: u64, promised: u64| {
            let cap =
                room.saturating_sub(store_kept_back(promised, RegionsKept::Pool(pool), chunk));
            cap.min(30_000_000_000) / chunk * chunk
        };
        let first = reserve(room, pool);
        let second = reserve(room - first, 2 * pool);
        assert!(
            room - first - second >= 2 * pool,
            "both pools still register: {} left for {}",
            room - first - second,
            2 * pool
        );
        // with only its own pool kept back (the road before), the second store took the first's room
        let own_only = {
            let cap = (room - first).saturating_sub(store_kept_back(
                pool,
                RegionsKept::Pool(pool),
                chunk,
            ));
            cap.min(30_000_000_000) / chunk * chunk
        };
        assert!(room - first - own_only < 2 * pool);
    }

    /// **A promise's room counts spillable blocks only as far as the store can take them**
    /// (`keep_tails_against_the_card`, the shared pool's since ADR-0069 step 2b-2): the card's free
    /// blocks plus the spillable blocks bounded by the store's free slots (`store_room`) and, with
    /// a disk tier below the store, the slots a sink frees (`sinkable_store_slots`, none without
    /// deep slots; held by `deep_roads_a_promises_keep_tails_count_the_slots_a_sink_frees`).
    /// **Mutation caught:** the spillable blocks counted past a full store.
    #[test]
    fn a_promise_counts_spillable_blocks_only_as_far_as_the_store_takes_them() {
        let budget: String = include_str!("../../../../../crates/pool-runtime/src/seat_pool.rs")
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
            .collect::<Vec<_>>()
            .join("\n");
        let body = &budget[budget
            .find("fn keep_tails_against_the_card<")
            .expect("the tails")..];
        let body = &body[..body.find("\n    }\n").expect("its end")];
        assert!(body.contains(
            "spillable.min(self.store_room() + self.table.sinkable_store_slots(region))"
        ));
        assert!(!body.contains("room +="));
    }

    /// **The store's line keeps its words**: a log reader greps `kv_store spilled=` and the four
    /// counters in this order, at the drop and at a release (which appends the seat and rank).
    #[test]
    fn the_store_line_names_its_four_counters_in_order() {
        assert_eq!(
            kv_store_line(12, 3, 7, 896),
            "tenta-backend-amd kv_store spilled=12 store_held=3 ring_passes=7 ring_layer_blocks=896"
        );
    }

    /// **A spill's and a release's line names the card's rank in its group**, on both engines: one
    /// function writes the words after the counters, and the dense engine hands it its own rank (it
    /// wrote `rank=0` on every rank of a group).
    ///
    /// **Mutations caught (2026-11-26):** the rank dropped from the line; the dense engine back on
    /// a literal rank.
    #[test]
    fn a_spills_line_names_the_cards_rank_on_both_engines() {
        let now = kv_store_line(12, 3, 7, 896);
        assert_eq!(
            kv_store_at_line(&now, KvStoreAt::Spill, 5, Some(1)),
            format!("{now} at=spill seat=5 rank=1")
        );
        assert_eq!(
            kv_store_at_line(&now, KvStoreAt::Release, 0, None),
            format!("{now} at=release seat=0 rank=0")
        );
        let dense = include_str!("../chunk.rs");
        assert!(
            !dense.contains("rank=0"),
            "a literal rank in the dense engine"
        );
        for at in ["Spill", "Release"] {
            let call = format!("KvStoreAt::{at}, seat, self.tensor_rank()");
            let flat: String = dense.split_whitespace().collect::<Vec<_>>().join(" ");
            assert!(flat.contains(&call), "the dense engine's {at} line: {call}");
        }
    }

    /// **Every pool under the host's `P` of a card is an account of the card's one ledger** (the
    /// memory plan's A12): two workspaces' pools take one `P` (the busy one maps what the idle one has
    /// not), a third naming another `P` is refused by name, a cap holds one account under it while the
    /// other reaches past it, a card with less free than `P` holds the whole card to what it can
    /// give, and a pool not under the card's ledger (no `P` named, or an emulated rank) is a ledger
    /// of its own of `min(P, free)`, as the per-engine budget was.
    ///
    /// **Mutation caught:** a pool given a ledger of its own under the card's `P` (the busy pool's
    /// reach stays its own `P` beside the idle one's maps), another `P` accepted, the cap dropped, or
    /// the card's free bytes left out of `P_effective`.
    #[test]
    fn pools_under_the_cards_p_are_accounts_of_one_ledger() {
        const G: u64 = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
        let card = tenta_cache::device_ledger::DeviceLedger::new();
        let credits = crate::memory::ParkedCredits::default();
        let card = (&card, &credits);
        let share = LedgerShare {
            card: true,
            cap: None,
        };
        let busy = pool_account(card, Some(100 * G), 1_000 * G, share, G).expect("busy");
        let idle = pool_account(card, Some(100 * G), 1_000 * G, share, G).expect("idle");
        assert!(busy.shared() && idle.shared());
        let held = idle.request(10 * G).expect("the idle pool's records");
        idle.mapped(held);
        assert_eq!(
            busy.available(),
            90 * G,
            "what the idle pool has not mapped"
        );
        let taken = busy.request(90 * G).expect("the busy pool takes it");
        busy.mapped(taken);
        assert_eq!(idle.available(), 0);
        busy.unmapped(40 * G);
        assert_eq!(idle.available(), 40 * G, "a give-back is the other pool's");
        let refused = pool_account(card, Some(50 * G), 1_000 * G, share, G)
            .expect_err("another P on the card");
        assert!(refused.to_string().contains("one P a device"), "{refused}");
        // a capped account is held under its cap, the other reaches past it
        let capped = pool_account(
            card,
            Some(100 * G),
            1_000 * G,
            LedgerShare {
                card: true,
                cap: Some(20 * G),
            },
            G,
        )
        .expect("capped");
        assert_eq!(capped.available(), 20 * G);
        assert_eq!(busy.available(), 40 * G);
        drop((busy, idle, capped));
        // the card's first workspace with less free than `P`: `min(P, free)` of its own, as alone
        let short = pool_account(card, Some(100 * G), 30 * G, share, G).expect("short");
        assert_eq!(
            (short.p(), short.available(), short.shared()),
            (30 * G, 30 * G, false)
        );
        assert_eq!(card.0.accounts(), 0);
        drop(short);
        // a later workspace with less free than `P`: the whole card's `P_effective` is what it can
        // give beside what the card has mapped
        let first = pool_account(card, Some(100 * G), 1_000 * G, share, G).expect("first");
        let grant = first.request(20 * G).expect("its records");
        first.mapped(grant);
        let later = pool_account(card, Some(100 * G), 30 * G, share, G).expect("later");
        assert_eq!((later.p(), later.p_effective()), (100 * G, 50 * G));
        drop((first, later));
        // a pool of its own is `min(P, free)`, alone
        let own =
            pool_account(card, Some(100 * G), 30 * G, LedgerShare::default(), G).expect("own");
        assert_eq!(
            (own.p(), own.available(), own.shared()),
            (30 * G, 30 * G, false)
        );
        assert_eq!(
            card.0.accounts(),
            0,
            "a pool of its own is no account of the card's"
        );
        let unnamed = pool_account(card, None, 30 * G, share, G).expect("no P named");
        assert_eq!(unnamed.p(), 30 * G);
        assert_eq!(card.0.accounts(), 0);
    }
}

/// **A row's mapping the room cannot hold is the ordinary `BUSY`** (the review's M1 of the ordinary
/// `BUSY` slice; the reach's own arithmetic, `tenta_cache::kv_extents::reach_shortfall`, is tested
/// where it lives).
#[cfg(test)]
mod reach_room_tests {
    /// **A row's mapping refused for want of a free block is the pool's ordinary `BUSY`; a claim the
    /// pool can never hold, and one past the window, stay `INVALID`** ([`super::mapping_refusal_of`]):
    /// `bytes_short` is the budget's bytes of the blocks short past what spills in flight free, zero
    /// on a pool cut in seats; a seat holding 3 blocks that wants 5 more of a pool that can never
    /// hand out more than 8 asks for 8 and waits, more than 8 and is refused by name.
    ///
    /// **Mutation.** Answer the block table's refusal for every refusal (the road before): the
    /// dry pool crosses as `INVALID`; answer `PoolRoomShort` for every refusal: the claim past the
    /// window does; drop the bound (`ClaimRoom::most`): the claim the pool can never hold waits.
    #[test]
    fn a_mapping_with_no_free_block_is_busy_and_one_past_the_window_invalid() {
        use super::ClaimRoom;
        use crate::plugin::AmdPluginRefusal;
        use crate::plugin::error::device_refusal;
        use tenta_cache::CapacityRefusal;
        use tenta_device::plugin::status::Status;
        let unbounded = |held, landing| ClaimRoom {
            held,
            most: None,
            landing,
        };
        let dry = super::mapping_refusal_of(
            3,
            257,
            CapacityRefusal::PoolExhausted { wanted: 5, free: 1 },
            unbounded(0, 1),
            |blocks| Some(blocks as u64 * 1_000),
        );
        let answered = device_refusal(&dry);
        assert_eq!(answered.status(), Status::BUSY, "{answered}");
        assert!(matches!(answered, AmdPluginRefusal::PoolRoomShort(_)));
        assert!(
            answered.to_string().contains("bytes_short=3000"),
            "{answered}"
        );
        let seats = super::mapping_refusal_of(
            3,
            257,
            CapacityRefusal::PoolExhausted { wanted: 5, free: 1 },
            unbounded(0, 0),
            |_| None,
        );
        assert!(device_refusal(&seats).to_string().contains("bytes_short=0"));
        let bounded = |most| ClaimRoom {
            held: 3,
            most: Some(most),
            landing: 0,
        };
        let fits = super::mapping_refusal_of(
            3,
            128,
            CapacityRefusal::PoolExhausted { wanted: 5, free: 0 },
            bounded(8),
            |_| None,
        );
        assert_eq!(device_refusal(&fits).status(), Status::BUSY);
        let never = super::mapping_refusal_of(
            3,
            144,
            CapacityRefusal::PoolExhausted { wanted: 6, free: 0 },
            bounded(8),
            |_| None,
        );
        let answered = device_refusal(&never);
        assert_eq!(answered.status(), Status::INVALID, "{answered}");
        assert!(
            matches!(&answered, AmdPluginRefusal::CacheRefused(detail)
                if detail.contains("needs 9 blocks in all") && detail.contains("never hand out more than 8")),
            "{answered:?}"
        );
        let past = super::mapping_refusal_of(
            3,
            9_000,
            CapacityRefusal::PositionOutsideCache {
                position: 9_000,
                positions: 4_096,
            },
            bounded(8),
            |_| None,
        );
        let answered = device_refusal(&past);
        assert_eq!(answered.status(), Status::INVALID, "{answered}");
        assert!(matches!(answered, AmdPluginRefusal::CacheRefused(_)));
    }
}

/// **The ring rule's order at a promise, without a card** (the ring rule of 2026-11-19,
/// [`super::hold_promise_and_ring`]): a ledger of `free` bytes holding the promised seats' states
/// and the rings riding their promises.
#[cfg(test)]
mod ring_ride_tests {
    use super::{RingRide, hold_promise_and_ring};
    use tenta_cache::one_budget::{ShortOf, Shortfall};

    const RING: u64 = 96;

    struct Ledger {
        free: u64,
        states: u64,
        riding: Vec<bool>,
        /// Whether a ring is free by count and the drafter knows the seat's context.
        rideable: bool,
        /// The bytes the top extents no block holds give back, once.
        givable: u64,
        may_give_back: bool,
        shares: bool,
        gave: usize,
    }

    impl Ledger {
        fn new(free: u64, states: u64) -> Self {
            Self {
                free,
                states,
                riding: vec![false; 4],
                rideable: true,
                givable: 0,
                may_give_back: true,
                shares: false,
                gave: 0,
            }
        }

        fn wanted(&self) -> u64 {
            self.states + RING * self.riding.iter().filter(|riding| **riding).count() as u64
        }
    }

    impl RingRide for Ledger {
        fn ride(&mut self, region: usize) -> bool {
            if self.rideable {
                self.riding[region] = true;
            }
            self.riding[region]
        }

        fn hold(&self) -> Result<(), Shortfall> {
            let asked = self.wanted();
            if asked > self.free {
                return Err(Shortfall {
                    asked,
                    free: self.free,
                    why: ShortOf::Budget,
                });
            }
            Ok(())
        }

        fn may_give_back(&self) -> bool {
            self.may_give_back
        }

        fn give_back_for_records(&mut self) -> std::io::Result<usize> {
            self.gave += 1;
            let given = self.givable;
            self.free += given;
            self.givable = 0;
            Ok(usize::from(given > 0))
        }

        fn let_rings_go(&mut self, seat: Option<usize>) -> Vec<usize> {
            let mut went = Vec::new();
            for (other, riding) in self.riding.iter_mut().enumerate() {
                if *riding && seat.is_none_or(|seat| seat == other) {
                    *riding = false;
                    went.push(other);
                }
            }
            went
        }

        fn ride_again(&mut self, seats: &[usize]) {
            for &seat in seats {
                self.riding[seat] = true;
            }
        }

        fn shares_one_card(&self) -> bool {
            self.shares
        }
    }

    /// **A ring the budget holds rides the promise; one it does not is optional and the promise
    /// still held** (a model alone on its card counts it as one beside others): with room for the
    /// states and the ring the ring rides and nothing is given back; with room after the top extents
    /// are given back the ring rides; with room for the states alone the ring goes and the states'
    /// hold stands; a seat that cannot ride (no ring free by count) holds what it held.
    ///
    /// **Mutation caught:** a hold that drops the ring before giving the extents back (it rides
    /// less than it could), one that answers the ring's refusal as the promise's.
    #[test]
    fn a_ring_rides_the_promise_where_the_budget_holds_it_and_never_refuses_it() {
        let mut room = Ledger::new(1_000, 300);
        assert!(hold_promise_and_ring(&mut room, 1, true).unwrap().is_ok());
        assert!(room.riding[1], "the ring rides the promise");
        assert_eq!((room.wanted(), room.gave), (300 + RING, 0));

        let mut given = Ledger::new(350, 300);
        given.givable = 64;
        assert!(hold_promise_and_ring(&mut given, 1, true).unwrap().is_ok());
        assert!(given.riding[1], "the given-back extents hold the ring");
        assert_eq!(given.gave, 1);

        let mut short = Ledger::new(350, 300);
        assert!(
            hold_promise_and_ring(&mut short, 1, true).unwrap().is_ok(),
            "a ring never refuses a promise"
        );
        assert!(!short.riding[1], "the ring stays optional");
        assert_eq!(short.gave, 1, "the extents were asked first");

        let mut grid = Ledger::new(350, 300);
        grid.may_give_back = false;
        assert!(hold_promise_and_ring(&mut grid, 1, true).unwrap().is_ok());
        assert_eq!(grid.gave, 0, "a rank of a group gives no extent back here");

        let mut none = Ledger::new(1_000, 300);
        none.rideable = false;
        assert!(hold_promise_and_ring(&mut none, 1, true).unwrap().is_ok());
        assert!(!none.riding[1]);
    }

    /// **A promise that grew beside another workspace is never taken back for rings** (the
    /// refusal is the states' and shadows' alone): where the rings riding other promises are what
    /// the hold lacks, they go and the promise holds; on a card alone, or for a promise that did not
    /// grow, the other seats' rings stay and the hold's shortfall is answered as before (a pool
    /// alone on its card is granted it; beside others only a grown promise is taken back).
    ///
    /// **Mutation caught:** a refusal kept while the other rings would make the room; the other
    /// rings dropped on a card alone.
    #[test]
    fn rings_riding_other_promises_never_take_a_grown_promise_back() {
        let shared = |grew: bool, shares: bool| {
            let mut ledger = Ledger::new(450, 300);
            ledger.riding[0] = true;
            ledger.riding[2] = true;
            ledger.rideable = false;
            ledger.shares = shares;
            let hold = hold_promise_and_ring(&mut ledger, 1, grew).unwrap();
            (hold.is_ok(), ledger.riding[0] || ledger.riding[2])
        };
        assert_eq!(
            shared(true, true),
            (true, false),
            "the rings go, the promise holds"
        );
        assert_eq!(
            shared(false, true),
            (false, true),
            "a promise that did not grow"
        );
        assert_eq!(
            shared(true, false),
            (false, true),
            "a card alone is granted it anyway"
        );
        // a hold the states themselves exceed is the states' shortfall, rings or none
        let mut states = Ledger::new(200, 300);
        states.shares = true;
        assert!(
            hold_promise_and_ring(&mut states, 1, true)
                .unwrap()
                .is_err()
        );
        assert!(!states.riding.iter().any(|riding| *riding));
    }

    /// **A promise taken back strips no other seat's riding ring** (the review's M1): beside another
    /// workspace, a grown promise whose states the budget cannot hold even with every ring let go is
    /// taken back by the caller, and the rings riding the other seats' promises ride again, however
    /// often the host retries it; the asking seat's own ring stays let go.
    ///
    /// **Mutation caught:** the other rings let go and never ridden again (each retry would strip
    /// every rider).
    #[test]
    fn a_refused_promise_strips_no_other_seats_ring() {
        let mut ledger = Ledger::new(250, 300);
        ledger.riding[0] = true;
        ledger.riding[2] = true;
        ledger.shares = true;
        for retry in 0..3 {
            let hold = hold_promise_and_ring(&mut ledger, 1, true).unwrap();
            assert!(hold.is_err(), "the states alone are short: retry {retry}");
            assert!(
                ledger.riding[0] && ledger.riding[2],
                "the other seats' rings ride again: retry {retry}"
            );
            assert!(!ledger.riding[1], "the refused seat's own ring went");
        }
    }

    /// **Spare rings are counted once and a ring held for a rider is taken by that rider alone** (the
    /// review's M3 and Low): the riding rings' bytes are past the spare rings still mapped, and the
    /// keep a ring's take leaves is, on every road, the rings riding the other seats' promises beside
    /// what the seats still need without the riding rings (which that figure counts).
    ///
    /// **Mutation caught:** a keep of zero without a host store (a non-riding seat's take maps the
    /// bytes held for a rider), a keep that counts the riding rings twice under a store, spares
    /// subtracted twice.
    #[test]
    fn a_rings_take_leaves_the_rings_riding_other_promises() {
        use tenta_pool_runtime::{PoolRecords, RecordCaps, RecordRule, riding_ring_bytes};
        assert_eq!(riding_ring_bytes(3, 1, RING), 2 * RING);
        assert_eq!(riding_ring_bytes(1, 2, RING), 0, "a spare covers the rider");
        // the engine's one table: seats 0 and 1 promised, their rings riding; the take serves seat 1
        let rule = RecordRule {
            granule: Some(2 << 20),
            ring: Some(RING),
            ..RecordRule::default()
        };
        let mut records = PoolRecords::new(4, RecordCaps::counted(0, 0, 0, 4), rule);
        let mut plain = records.clone();
        for seat in [0, 1] {
            records.promise(seat, true);
            assert!(records.ride(seat, true));
            plain.promise(seat, true);
        }
        // no host store: the seats need nothing, the others' rings are kept
        assert_eq!(records.ring_take_keep(0, &[1], 1), (RING, RING));
        assert_eq!(
            plain.ring_take_keep(0, &[1], 1),
            (0, 0),
            "main's road without riders"
        );
        // a host store: its need counts every riding ring once; this take's rider is not kept
        let need = 500 + 2 * RING;
        assert_eq!(records.ring_take_keep(need, &[1], 1), (500 + RING, RING));
        assert_eq!(
            plain.ring_take_keep(500, &[1], 1),
            (500, 0),
            "main's road without riders"
        );
    }
}

/// **A map refused on one card on purpose** (ADR-0069 slice 2b-6's card test): from its `skip`-th
/// backing of a promise the card of rank `rank` answers the device's refusal with nothing mapped,
/// after the earlier ranks mapped, so the group's give-back is what the test reads.
#[cfg(test)]
pub(crate) mod map_refusal_for_tests {
    use std::sync::MutexGuard;
    use std::sync::atomic::{AtomicUsize, Ordering};

    static RANK: AtomicUsize = AtomicUsize::new(usize::MAX);
    static SKIP: AtomicUsize = AtomicUsize::new(0);
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    /// **The refusal while it lives**; dropped, it disarms.
    #[must_use = "the refusal is disarmed when the guard drops"]
    pub(crate) struct Armed;

    impl Drop for Armed {
        fn drop(&mut self) {
            RANK.store(usize::MAX, Ordering::SeqCst);
        }
    }

    /// Arms the refusal on `rank` from its `skip`-th backing, under the plugin's lock `_held`.
    pub(crate) fn arm(_held: &MutexGuard<'static, ()>, rank: usize, skip: usize) -> Armed {
        CALLS.store(0, Ordering::SeqCst);
        SKIP.store(skip, Ordering::SeqCst);
        RANK.store(rank, Ordering::SeqCst);
        Armed
    }

    /// Whether this backing of the card of rank `rank` is refused.
    pub(crate) fn fails_now(rank: usize) -> bool {
        RANK.load(Ordering::SeqCst) == rank
            && CALLS.fetch_add(1, Ordering::SeqCst) >= SKIP.load(Ordering::SeqCst)
    }
}
