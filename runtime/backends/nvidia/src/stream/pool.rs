// =============================================================================
// File: stream/pool.rs
// Description: The `Stream` engine under the one byte budget (ADR-0067, ADR-0069): its key/value pools and indexer lanes
//              reserved in extents the shared pool manager maps (`PoolEngine`, arenas of two block sizes), its seats'
//              recurrent pages reserved whole and mapped up to a frontier as seats take them (records of `P` on the
//              shared page table, `engine::pages`), and every map charged to the card's ledger.
// Example: let device = NvidiaPoolDevice::over(&mut engine, InFlight::default()); device.map_extents(0, 1)?;
// =============================================================================

//! **The arenas.** The pool's arenas are every QSA layer's key pool and value pool (a block of 16 positions, two key heads
//! of 256 `f16` values: 16,384 bytes). The shared manager maps extent `i` of every arena as the bytes of the same blocks;
//! [`stream_extent_blocks`] chooses the extent whose bytes are whole granules in each (256 blocks on a card of 2 MiB
//! granules: 4 MiB of a pool, 4,096 positions), so an extent given back unmaps whole granules. Every QSA layer's indexer
//! lane (the pooled keys of a block's four indexer blocks: 1,024 bytes) is mapped whole for every block of the pool
//! ([`lane_arena`]): an extent of the lanes' own would be 2,048 blocks, 671 MB of the pools on the 3090, so a card whose
//! `P` held less than one such extent beside a seat's record gave a request no block.
//!
//! **The host store** (plan role `kv-host-store`, [`NvidiaStreamEngine::enable_store`]) is the block ids past the card's
//! pool, each slot every QSA layer's key and value block and, past them, its indexer lanes' blocks
//! (`kv_stream::StoreLayout`): a block spilled by the shared room road takes its lane with it, so arena `2L + l` of a store
//! id resolves into the slot's lane region at the lane's bytes. The store is one chunk mapped into the card's address
//! space, read where it lies, as Gemma 4's on the dense engine.
//!
//! **The recurrent pages** are the hybrid engine's road (`engine.rs`'s `arena_buffer`, `StateMaps`, `EnginePages`): every
//! part of a page (each GDN layer's state and window, the n-gram history, each QSA layer's ring of raw indexer keys) is an
//! arena reserved for every page and mapped from page zero up to a frontier, a page mapped when a seat takes it and the
//! pages past the highest one held given back by the trim.

use std::sync::{Arc, PoisonError};

use super::NvidiaStreamEngine;
use crate::driver::{Card, DeviceBuffer, GrowableBuffer, PinnedBuffer, Stream};
use crate::engine::pages::{self, PageMemory};
use crate::engine::pool_device::PoolEngine;
use crate::engine::{EngineError, NO_STATE_PAGE, NO_STATE_PAGE_ROOM, POOL_FULL, TRIM_BLOCKS, fail};
use crate::plugin::error::NvidiaResult;

type R<T> = Result<T, EngineError>;

/// **The stream engine's extent, in blocks** (its own table of one row: the arenas' block sizes on a card of `granule`
/// bytes): the fewest blocks, and at least [`TRIM_BLOCKS`], whose bytes are whole granules in every arena of blocks of
/// `blocks` bytes, so each arena's extent ([`crate::engine::pool_device::arena_extent_bytes_for`]) is whole granules.
/// Qwen4-35B-A3B's pools (16,384-byte blocks) on a card of 2 MiB granules want 128 a granule, so [`TRIM_BLOCKS`].
#[must_use]
pub(crate) fn stream_extent_blocks(blocks: &[usize], granule: usize) -> usize {
    const fn gcd(mut a: usize, mut b: usize) -> usize {
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    }
    let granule = granule.max(1);
    let whole = blocks
        .iter()
        .filter(|block| **block > 0)
        .fold(1_usize, |most, &block| {
            let one = granule / gcd(granule, block);
            most / gcd(most, one) * one
        });
    TRIM_BLOCKS.div_ceil(whole) * whole
}

/// **A pool arena of `blocks` blocks of `block` bytes**: a plain zeroed allocation, or under the one budget a reservation of
/// whole extents of `extent_blocks` blocks with nothing mapped (its growable extent the extent's bytes), pushed on `maps`.
pub(crate) fn pool_arena(
    card: &Arc<Card>,
    (blocks, block): (usize, usize),
    extent_blocks: Option<usize>,
    maps: &mut Vec<GrowableBuffer>,
) -> R<DeviceBuffer> {
    let Some(extent_blocks) = extent_blocks else {
        return crate::engine::zeros(card, blocks.max(1) * block);
    };
    let extent = extent_blocks * block;
    let arena = card
        .reserve_growable(blocks.max(1).div_ceil(extent_blocks) * extent, extent)
        .map_err(fail)?;
    let view = arena.buffer();
    maps.push(arena);
    Ok(view)
}

/// **An indexer lane of `blocks` blocks of `block` bytes**: a plain zeroed allocation, or under the one budget (`granule`
/// the card's) a reservation of whole granules mapped whole now, pushed on `maps`: its blocks are a thirty-second of a key
/// or value block's, so an extent of the pools' (whole granules of theirs) holds no whole granule of a lane, and the lane
/// is taken for every block of the pool at once instead (a few percent of `P`, charged when the engine joins the ledger).
pub(crate) fn lane_arena(
    card: &Arc<Card>,
    (blocks, block): (usize, usize),
    granule: Option<usize>,
    maps: &mut Vec<GrowableBuffer>,
) -> R<DeviceBuffer> {
    let Some(granule) = granule else {
        return crate::engine::zeros(card, blocks.max(1) * block);
    };
    let bytes = (blocks.max(1) * block).next_multiple_of(granule.max(1));
    let mut arena = card.reserve_growable(bytes, bytes).map_err(fail)?;
    arena.map(0, bytes).map_err(fail)?;
    let view = arena.buffer();
    maps.push(arena);
    Ok(view)
}

/// **A page arena of `pages` pages of `page` bytes**: a zeroed step buffer, or under the one budget a reservation with
/// nothing mapped whose unit is one page, pushed on `maps` with its page's bytes.
pub(crate) fn page_arena(
    card: &Arc<Card>,
    (pages, page): (usize, usize),
    one_budget: bool,
    maps: &mut Vec<(GrowableBuffer, usize)>,
) -> R<DeviceBuffer> {
    if !one_budget {
        return crate::engine::held::step_zeros(card, pages * page);
    }
    let arena = card
        .reserve_growable((pages * page).max(16), page)
        .map_err(fail)?;
    let view = arena.buffer();
    maps.push((arena, page));
    Ok(view)
}

/// **The ranges mapping the pages up to and including `page` asks of arenas of `pages` bytes a page** (each `(page
/// bytes, granule)`), from `mapped` pages, and the bytes those maps take in whole granules: the frontier's map, every
/// arena at its own page.
#[must_use]
pub(crate) fn page_ranges(
    arenas: &[(usize, usize)],
    mapped: usize,
    page: usize,
) -> (Vec<(usize, usize)>, usize) {
    let pages = (page + 1).saturating_sub(mapped);
    let mut needed = 0;
    let ranges = arenas
        .iter()
        .map(|&(one, granule)| {
            let (from, len) = (mapped * one, pages * one);
            needed += ((from + len).div_ceil(granule) - from.div_ceil(granule)) * granule;
            (from, len)
        })
        .collect();
    (ranges, needed)
}

/// **The range of an arena of `one` bytes a page (granule `granule`, `reserved` bytes) a trim from `mapped` pages to
/// `live` unmaps**: from the first page past the live ones to the end of the granule holding the last mapped page, `None`
/// where nothing is past them. A granule a live page shares is never in it.
#[must_use]
pub(crate) fn trim_range(
    (one, granule, reserved): (usize, usize, usize),
    mapped: usize,
    live: usize,
) -> Option<(usize, usize)> {
    let from = live * one;
    let end = (mapped * one)
        .next_multiple_of(granule.max(1))
        .min(reserved);
    (end > from).then(|| (from, end - from))
}

/// **The recurrent page arenas of the one budget**: each arena with its page's bytes, and the pages mapped in every one
/// from page zero (the frontier). Empty outside the one budget.
pub(crate) struct PageMaps {
    pub(crate) arenas: Vec<(GrowableBuffer, usize)>,
    pub(crate) mapped_pages: usize,
}

impl PageMaps {
    /// The range of each arena that mapping the pages up to and including `page` asks for (from the frontier), and the bytes
    /// those maps take in whole granules.
    pub(crate) fn ranges_up_to(&self, page: usize) -> (Vec<(usize, usize)>, usize) {
        let arenas: Vec<(usize, usize)> = self
            .arenas
            .iter()
            .map(|(arena, one)| (*one, arena.granule()))
            .collect();
        page_ranges(&arenas, self.mapped_pages, page)
    }

    /// **Maps every arena's pages up to and including `page`**, all or none, held to `free` bytes of the card: `Ok(false)`
    /// where the card or the ledger cannot back them, nothing kept mapped.
    ///
    /// # Errors
    /// A driver refusal that is not a want of room.
    pub(crate) fn map_up_to(&mut self, page: usize, free: u64) -> R<bool> {
        if self.arenas.is_empty() || page < self.mapped_pages {
            return Ok(true);
        }
        let (ranges, needed) = self.ranges_up_to(page);
        if needed as u64 > free {
            return Ok(false);
        }
        for (index, &(from, len)) in ranges.iter().enumerate() {
            if let Err(error) = self.arenas[index].0.map_beside(from, len, free) {
                for (done, _) in &mut self.arenas[..=index] {
                    // a rollback's unmap the driver refuses leaves the granules mapped and charged: room held until a
                    // later map takes them or a trim gives them back; said
                    if let Err(refused) = done.undo_last_map() {
                        eprintln!(
                            "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                        );
                    }
                }
                if error.is_budget_short() || error.is_out_of_memory() {
                    return Ok(false);
                }
                return Err(fail(error));
            }
        }
        self.mapped_pages = page + 1;
        Ok(true)
    }

    /// **Unmaps every arena past `live` pages** (the granule holding the end of the mapped pages too, where no live page
    /// lies in it), answering the bytes given back.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn trim(&mut self, live: usize) -> R<usize> {
        if self.arenas.is_empty() || live >= self.mapped_pages {
            return Ok(0);
        }
        // the pages past `live` are no longer counted mapped before any is unmapped: a refusal part-way leaves granules
        // a later map skips, never a page taken as mapped over unmapped granules
        let mapped = std::mem::replace(&mut self.mapped_pages, live);
        let mut freed = 0;
        for (arena, one) in &mut self.arenas {
            if let Some((from, len)) =
                trim_range((*one, arena.granule(), arena.reserved()), mapped, live)
            {
                freed += arena.unmap(from, len).map_err(fail)?;
            }
        }
        Ok(freed)
    }

    /// The bytes the arenas hold mapped now.
    pub(crate) fn mapped_bytes(&self) -> usize {
        self.arenas
            .iter()
            .map(|(arena, _)| arena.mapped_bytes())
            .sum()
    }

    /// The bytes the next page's map takes, granules rounded: zero where `lowest`, the page the next seat is given, is
    /// mapped already.
    pub(crate) fn next_map_bytes(&self, lowest: Option<u32>) -> u64 {
        if self.arenas.is_empty() || lowest.is_some_and(|page| (page as usize) < self.mapped_pages)
        {
            return 0;
        }
        self.ranges_up_to(self.mapped_pages).1 as u64
    }

    /// **The bytes mapping the arenas up to and including `page` takes**, granules rounded: zero where it is mapped
    /// already (or the pages are whole); with no page named (fewer free than asked: the take is refused by count), the
    /// next page's.
    pub(crate) fn map_bytes_up_to(&self, page: Option<u32>) -> u64 {
        if self.arenas.is_empty() {
            return 0;
        }
        let page = page.map_or(self.mapped_pages, |page| page as usize);
        if page < self.mapped_pages {
            return 0;
        }
        self.ranges_up_to(page).1 as u64
    }

    /// The frontier under the one budget, `None` where the pages are whole.
    pub(crate) fn frontier(&self) -> Option<usize> {
        (!self.arenas.is_empty()).then_some(self.mapped_pages)
    }
}

/// **The engine's page arenas as the shared page table's memory** (the hybrid engine's `EnginePages`): the frontier map
/// and the zeroing of a page are the engine's.
pub(super) struct StreamPages<'a>(pub(super) &'a NvidiaStreamEngine);

impl PageMemory for StreamPages<'_> {
    fn map_up_to(&mut self, page: usize) -> R<bool> {
        let mut maps = self
            .0
            .page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if maps.arenas.is_empty() || page < maps.mapped_pages {
            return Ok(true);
        }
        // one reading of the card's free memory for every arena, as the pools take theirs
        let free = self.0._card.free_memory().map_err(fail)?;
        maps.map_up_to(page, free)
    }

    fn zero(&mut self, page: usize) -> R<()> {
        self.0.zero_page(page)
    }

    fn frontier(&self) -> Option<usize> {
        self.0
            .page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .frontier()
    }
}

impl NvidiaStreamEngine {
    /// **The page seat `slot` holds, taken now where it holds none** (the shared page table, ADR-0069 step 4b): mapped up
    /// to it under the one budget, zeroed where a seat held it before.
    ///
    /// # Errors
    /// A seat outside the engine's, [`NO_STATE_PAGE`] where every page is held, [`NO_STATE_PAGE_ROOM`] where the card or
    /// its ledger cannot map a free one, or a driver refusal.
    pub(crate) fn page_for(&self, slot: usize) -> R<u32> {
        if slot >= self.limits.seats {
            return Err(EngineError(format!("seat {slot} is outside the engine's")));
        }
        let taken = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take(slot, &mut StreamPages(self))?;
        match taken {
            pages::PageTake::Taken(page) => Ok(page as u32),
            pages::PageTake::NoPage => Err(EngineError(NO_STATE_PAGE.into())),
            pages::PageTake::NoRoom => Err(EngineError(NO_STATE_PAGE_ROOM.into())),
        }
    }

    /// The page seat `slot` holds, if any.
    pub(crate) fn page_held(&self, slot: usize) -> Option<u32> {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .page(slot)
    }

    /// The pages no seat holds.
    pub(crate) fn free_pages(&self) -> usize {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .free_pages()
    }

    /// The free pages with memory behind them (below the frontier under the one budget).
    pub(crate) fn spare_pages(&self) -> usize {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .spare_pages()
    }

    /// The pages of `seats` that hold none yet.
    pub(crate) fn pages_missing(&self, seats: &[usize]) -> usize {
        let pool = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        seats
            .iter()
            .filter(|seat| **seat < self.limits.seats && pool.page(**seat).is_none())
            .count()
    }

    /// **The bytes the seats `promised` names still want of `P` for their pages** (the shared demand over the page table).
    pub(crate) fn records_still_wanted(&self, promised: &[usize]) -> u64 {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .records_still_wanted(|seat| promised.contains(&seat))
    }

    /// **The bytes seat `seat`'s verify shadow adds to what the seats `promised` names still want of `P`**.
    pub(crate) fn verify_records_of(&self, promised: &[usize], seat: usize) -> u64 {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .verify_records_of(|other| other == seat || promised.contains(&other), seat)
    }

    /// **Notes whether seat `seat`'s request drafts**: an undrafted seat wants no verify shadow of `P`.
    pub(crate) fn draft_state(&self, seat: usize, drafts: bool) {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .draft(seat, drafts);
    }

    /// **Whether `seat`'s request drafts** (the page pool's mark, [`Self::draft_state`]).
    pub(crate) fn state_drafts_of(&self, seat: usize) -> bool {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .drafts(seat)
    }

    /// **Gives seat `slot`'s page back** to the table; it is zeroed when it is next taken.
    pub(crate) fn give_page_back(&self, slot: usize) {
        self.state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .give_back(slot);
    }

    /// **Gives the pages above the highest one a seat holds back to the card** (the one budget), answering the bytes.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn trim_pages(&self) -> R<usize> {
        let mut pool = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let mut maps = self
            .page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let freed = maps.trim(pool.top());
        pool.note_frontier(maps.frontier());
        freed
    }

    /// The bytes the page arenas hold mapped now (records of `P` under the one budget; zero outside it).
    pub(crate) fn pages_mapped_bytes(&self) -> u64 {
        self.page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .mapped_bytes() as u64
    }

    /// The bytes the next page's map takes (the one budget; zero where the lowest free page is mapped, or outside it).
    /// **The bytes `takes` more pages or shadows map before they are taken**: each take is the lowest free page, so the
    /// arenas are mapped up to the `takes`-th lowest free one (granules rounded); zero where it is mapped already or no
    /// take is asked, and the next page's where fewer pages are free (such a take is refused by count).
    pub(crate) fn takes_map_bytes(&self, takes: usize) -> u64 {
        let Some(last) = takes.checked_sub(1) else {
            return 0;
        };
        let page = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .nth_free(last);
        self.page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .map_bytes_up_to(page)
    }

    pub(crate) fn next_page_map_bytes(&self) -> u64 {
        let lowest = self
            .state_pages
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .lowest_free();
        self.page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .next_map_bytes(lowest)
    }

    /// **Whether the engine is under the one byte budget**: its pools are reservations the shared manager maps.
    pub(crate) fn is_one_budget(&self) -> bool {
        !self.pool_maps.is_empty()
    }

    /// The bytes of one granule of the engine's growable maps (zero outside the one budget).
    pub(crate) fn growable_granule_bytes(&self) -> u64 {
        self.pool_maps
            .first()
            .map_or(0, |pool| pool.granule() as u64)
    }

    /// **The most bytes the arenas hold mapped past what blocks and pages need**: a granule over every pool arena and page
    /// arena (the hybrid engine's rule); zero outside the one budget.
    pub(crate) fn fixed_slack(&self) -> u64 {
        let pages = self
            .page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .arenas
            .len();
        (self.pool_maps.len() + pages) as u64 * self.growable_granule_bytes()
    }

    /// **The bytes the indexer lanes hold mapped** (whole from the start under the one budget, [`lane_arena`]): held by
    /// the account beside the blocks, outside a block's price, so counted with the state's records.
    pub(crate) fn lanes_mapped_bytes(&self) -> u64 {
        self.lane_maps
            .iter()
            .map(|lane| lane.mapped_bytes() as u64)
            .sum()
    }

    /// The bytes the pool arenas hold mapped now.
    pub(crate) fn pool_mapped_bytes(&self) -> u64 {
        self.pool_maps
            .iter()
            .map(|pool| pool.mapped_bytes() as u64)
            .sum()
    }

    /// **Charges every map of the engine to `account`** (the card's ledger): the pools' and the page arenas' bytes mapped
    /// now are registered, every later map a grant of the device's one byte budget.
    ///
    /// # Errors
    /// The budget has no room for what the engine holds mapped already.
    pub(crate) fn attach_ledger(
        &mut self,
        account: &Arc<tenta_cache::device_ledger::Account>,
    ) -> R<()> {
        for pool in self.pool_maps.iter_mut().chain(&mut self.lane_maps) {
            pool.attach_account(Arc::clone(account)).map_err(fail)?;
        }
        let mut maps = self
            .page_maps
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        for (arena, _) in &mut maps.arenas {
            arena.attach_account(Arc::clone(account)).map_err(fail)?;
        }
        drop(maps);
        // the pass scratch's tails and the staging windows: their maps are records of `P` too
        self.tails.attach_account(account)?;
        if let Some(windows) = self.kv.staged_windows_mut() {
            windows.charge_later_maps(account);
        }
        self.ledger = Some(Arc::clone(account));
        // the drafter's contexts draw on the same account from now on
        let card = Arc::clone(&self._card);
        if let Some(drafter) = self.shared_drafter_mut() {
            drafter.draw_contexts_on(&card, Some(account))?;
        }
        Ok(())
    }

    /// **Maps the pool blocks `row` names** (the one budget; nothing outside it): every arena gets the blocks from the
    /// frontier up to the row's highest, each at its own block's bytes, or none of them (the hybrid engine's
    /// `map_pool_for`). The shared manager backs the extents a row names before it writes it, so this maps nothing then.
    ///
    /// # Errors
    /// [`POOL_FULL`] where the card or the budget cannot map them, or a driver refusal.
    pub(crate) fn map_pool_for(&mut self, row: &[u32]) -> R<()> {
        if self.pool_maps.is_empty() {
            return Ok(());
        }
        let card = self.limits.pool_blocks;
        let Some(top) = row
            .iter()
            .filter(|block| (**block as usize) < card)
            .max()
            .map(|block| *block as usize + 1)
        else {
            return Ok(());
        };
        let frontier = self.pool_frontier;
        if top <= frontier {
            return Ok(());
        }
        let free = self._card.free_memory().map_err(fail)?;
        let ranges: Vec<(usize, usize)> = (0..self.pool_maps.len())
            .map(|arena| {
                let block = self.arena_block_size(arena);
                (frontier * block, (top - frontier) * block)
            })
            .collect();
        let needed: usize = ranges
            .iter()
            .zip(&self.pool_maps)
            .map(|(&(from, len), pool)| {
                let granule = pool.granule();
                ((from + len).div_ceil(granule) - from.div_ceil(granule)) * granule
            })
            .sum();
        if needed as u64 > free {
            return Err(EngineError(POOL_FULL.into()));
        }
        for (index, &(from, len)) in ranges.iter().enumerate() {
            if let Err(error) = self.pool_maps[index].map_beside(from, len, free) {
                for done in &mut self.pool_maps[..=index] {
                    if let Err(refused) = done.undo_last_map() {
                        eprintln!(
                            "tenta-backend-nvidia rollback_unmap=refused kept=mapped-and-charged refusal={refused:?}"
                        );
                    }
                }
                if error.is_budget_short() || error.is_out_of_memory() {
                    return Err(EngineError(POOL_FULL.into()));
                }
                return Err(fail(error));
            }
        }
        self.pool_frontier = top;
        Ok(())
    }

    /// **Writes seat `slot`'s table row** where the pass reads it, mapping nothing.
    ///
    /// # Errors
    /// A seat or a row outside the limits.
    pub(crate) fn write_table_row(&mut self, slot: usize, row: &[u32]) -> R<()> {
        let width = self.limits.max_blocks;
        if slot >= self.limits.seats || row.len() > width {
            return Err(EngineError(format!(
                "a table row of {} blocks for seat {slot}; the engine holds {} seats of {width}",
                row.len(),
                self.limits.seats
            )));
        }
        let at = slot * width;
        self.tables[at..at + row.len()].copy_from_slice(row);
        self.tables[at + row.len()..at + width].fill(0);
        Ok(())
    }

    /// **Streams the blocks past this engine's pool into a host store read in place** (plan role `kv-host-store`; the dense
    /// engine's Gemma 4 road over the one member, `kv_stream::KvStreamSide::enable`): the block ids from the card's pool
    /// (`limits.pool_blocks`, which stays the card's count: the pools' and the lanes' maps are sized by it) up to
    /// `total_blocks` are slots of one chunk of registered host memory mapped into the card's address space, each slot
    /// every QSA layer's keys and values and, past them, every QSA layer's indexer lane, so a spilled block's lane lies
    /// beside it. No ring: a decode, a verify and a packed prompt pass read a stored block where it lies. A lone prompt's
    /// pass stages its stored history into the staging windows opened here (`engine::staged_reads`, one window of a
    /// whole history: every block of the window's reach, a side and a lane a slot), reserved now, mapped as a record of
    /// `P` while a seat promised past the card writes its prompt. **Call before the first graph is recorded**: a recorded
    /// pass names no store.
    ///
    /// # Errors
    /// A decode or verify graph recorded already, a second store, or `KvStreamSide::enable`'s refusal (fewer total blocks
    /// than the pool, a driver refusal), or the windows' reservation refused.
    pub(crate) fn enable_store(&mut self, total_blocks: usize) -> R<()> {
        if self.graph_set.recorded() > 0 || self.verify_graphs.recorded() > 0 {
            return Err(EngineError(
                "a store read in place is made before the first decode graph is recorded".into(),
            ));
        }
        if self.kv.streams() {
            return Err(EngineError(
                "the stream engine streams one host store".into(),
            ));
        }
        let layers = self.shape.engine.attention_layers();
        let lane = usize::try_from(self.shape.index_lane_bytes()).map_err(fail)?;
        self.kv.enable(
            crate::engine::attention_of(&self._card, &self.shape.engine, &self.limits),
            true,
            (total_blocks, layers),
            (self.pool_block_size(), (layers, lane)),
            (0, 0),
            (false, true),
        )?;
        // (the staged table goes up as the pass's own table rows, so the windows' table row is none: nothing past the
        // reservation is allocated at the load, and the post-load parts price nothing new)
        let slots = u32::try_from(self.limits.max_blocks).map_err(fail)?;
        self.kv.open_staged_windows(
            &self._card,
            (slots, self.pool_block_size(), lane, 0),
            (0, crate::engine::staged_reads::StagedParts::Whole),
            self.ledger.as_ref(),
        )
    }

    /// The QSA layers' key and value pools, in layer order.
    pub(crate) fn qsa_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        self.layers
            .iter()
            .filter_map(|layer| match &layer.mixer {
                super::StreamMixer::Qsa(qsa) => Some([&qsa.k_pool, &qsa.v_pool]),
                super::StreamMixer::Gdn(_) => None,
            })
            .collect()
    }
}

/// **The stream engine as the shared pool manager's device's engine** (ADR-0069): its arenas are every QSA layer's keys
/// and values, then every QSA layer's indexer lane (a block of [`super::StreamEngineShape::index_lane_bytes`]); no scratch
/// block (no graph pads a row), no image moves, and where the seal granted one its host store
/// ([`NvidiaStreamEngine::enable_store`]) through the shared helpers the dense engine's store answers by.
impl PoolEngine for NvidiaStreamEngine {
    fn pool_maps(&self) -> &[GrowableBuffer] {
        &self.pool_maps
    }

    fn pool_maps_mut(&mut self) -> &mut [GrowableBuffer] {
        &mut self.pool_maps
    }

    /// A key or a value pool's block (the first arena's).
    fn pool_block_size(&self) -> usize {
        (self.shape.engine.kv_block_bytes_per_layer() / 2) as usize
    }

    /// A key or a value pool's block, or past them a lane's (mapped whole, [`lane_arena`], outside the extents' maps, but
    /// an arena of every block's copies: a moved, spilled or imaged block carries its lane).
    fn arena_block_size(&self, arena: usize) -> usize {
        if arena < 2 * self.shape.engine.attention_layers() {
            self.pool_block_size()
        } else {
            self.shape.index_lane_bytes() as usize
        }
    }

    fn arena_buffers(&self) -> Vec<&DeviceBuffer> {
        let mut buffers: Vec<&DeviceBuffer> = self.qsa_pools().into_iter().flatten().collect();
        buffers.extend(self.layers.iter().filter_map(|layer| match &layer.mixer {
            super::StreamMixer::Qsa(qsa) => Some(&qsa.index_keys),
            super::StreamMixer::Gdn(_) => None,
        }));
        buffers
    }

    fn card_pool_blocks(&self) -> usize {
        self.limits.pool_blocks
    }

    fn pool_frontier(&self) -> usize {
        self.pool_frontier
    }

    fn set_pool_frontier(&mut self, blocks: usize) {
        self.pool_frontier = blocks;
    }

    fn maps_its_pool(&self) -> bool {
        self.is_one_budget()
    }

    fn pool_card(&self) -> &Card {
        &self._card
    }

    fn pool_stream(&self) -> &Stream {
        &self.stream
    }

    fn transfer_parts(&mut self) -> (&mut crate::engine::transfer::TransferJobs, &Stream) {
        (&mut self.transfer, &self.stream)
    }

    fn row_blocks(&self) -> usize {
        self.limits.max_blocks
    }

    fn write_row(&mut self, seat: usize, row: &[u32]) -> Result<(), EngineError> {
        self.write_table_row(seat, row)
    }

    fn kv_pools(&self) -> Vec<[&DeviceBuffer; 2]> {
        self.qsa_pools()
    }

    fn holds_scratch_block(&self) -> bool {
        false
    }

    /// The host store's chunk and its layout of keys, values and lanes; `None` before the seal grants one.
    fn pool_store_spots(&self) -> Option<crate::engine::pool_device::StoreSpots> {
        crate::engine::pool_device::store_spots_of(&self.kv)
    }

    fn streams_a_store(&self) -> bool {
        self.kv.streams()
    }

    fn store_chunk(&self, index: usize) -> Option<&PinnedBuffer> {
        crate::engine::pool_device::store_chunk_of(&self.kv, index)
    }

    fn register_store_extent(&mut self, index: u32) -> NvidiaResult<bool> {
        crate::engine::pool_device::store_extent_of(&self.kv, index)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The stream engine's extent is whole granules in every arena**: Qwen4-35B-A3B's pools (16,384-byte blocks) and
    /// lanes (1,024-byte blocks) on a 2 MiB granule take 2,048 blocks an extent, 32 MiB and 2 MiB; a granule the blocks
    /// fill sooner still takes [`TRIM_BLOCKS`] at least; an arena set of one block size takes the fewest whole-granule
    /// blocks past it.
    ///
    /// **Mutation.** Take the pools' block alone (128 blocks), or drop the floor: this fails.
    #[test]
    fn the_extent_is_whole_granules_in_every_arena() {
        let granule = 2 << 20;
        let blocks = stream_extent_blocks(&[16_384, 1_024], granule);
        assert_eq!(blocks, 2_048);
        assert_eq!(blocks * 16_384, 32 << 20);
        assert_eq!(blocks * 1_024, 2 << 20);
        assert_eq!(stream_extent_blocks(&[16_384], granule), TRIM_BLOCKS);
        assert_eq!(
            stream_extent_blocks(&[16_384, 1_024], 64 << 10),
            TRIM_BLOCKS
        );
        // a block that holds no power of two: the granule's whole multiples of it
        let odd = stream_extent_blocks(&[3 * 1_024, 1_024], granule);
        assert!((odd * 3 * 1_024).is_multiple_of(granule) && (odd * 1_024).is_multiple_of(granule));
    }
}
