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
        // the budget is asked for the whole page before its first arena is mapped: a page it cannot hold is refused at once,
        // never mapped arena by arena up to the refusal and unmapped again while others wait for their next token
        if needed as u64 > free || self.arenas[0].0.budget_refuses(needed as u64, free) {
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

    /// The room of a page as a refusal names it: the budget's free bytes and the card's.
    pub(crate) fn record_room_words(&self) -> String {
        format!(
            "budget_free={} card_free={}",
            tenta_pool_runtime::budget_free(self.ledger.as_deref()),
            self._card.free_memory().unwrap_or(0)
        )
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

    /// **The most bytes the arenas hold mapped past what blocks and pages need**: a granule over every pool arena; a page is
    /// whole granules, so its record is all it maps. Zero outside the one budget.
    pub(crate) fn fixed_slack(&self) -> u64 {
        self.pool_maps.len() as u64 * self.growable_granule_bytes()
    }

    /// **The bytes the indexer lanes hold mapped** (whole from the start under the one budget, [`lane_arena`]): held by
    /// the account beside the blocks, outside a block's price, so counted with the state's records.
    pub(crate) fn lanes_mapped_bytes(&self) -> u64 {
        let mapped: u64 = self
            .lane_maps
            .iter()
            .map(|lane| lane.mapped_bytes() as u64)
            .sum();
        // the store's part is the pool's stored hold (`tenta_pool_runtime::StoredHold`), never a record of the state
        mapped.saturating_sub(self.lane_store.as_ref().map_or(0, |store| {
            ((store.mapped_end - store.card_end) * self.lane_maps.len()) as u64
        }))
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
        )?;
        self.lay_lanes_over_the_store(total_blocks)
    }

    /// **Lays every QSA layer's indexer lane over every block id** (the card's blocks, then the store's slots; ADR-0069
    /// amendment of 2026-12-13): a reservation of whole granules, each granule its own map, the card's part mapped now as
    /// before and the store's part mapped by the pool's stored hold ([`Self::hold_store_lanes`]). Nothing under a plain
    /// allocation (outside the one budget): the lanes stay the card's alone and a stored lane is read where it lies.
    ///
    /// # Errors
    /// The reservation or the card part's map refused, or the reach word's allocation.
    fn lay_lanes_over_the_store(&mut self, total_blocks: usize) -> R<()> {
        if self.lane_maps.is_empty() {
            return Ok(());
        }
        let lane = usize::try_from(self.shape.index_lane_bytes()).map_err(fail)?;
        let granule = usize::try_from(self.growable_granule_bytes())
            .map_err(fail)?
            .max(1);
        let resident = self.limits.pool_blocks;
        let card_end = (resident.max(1) * lane).next_multiple_of(granule);
        let reserved = (total_blocks * lane)
            .next_multiple_of(granule)
            .max(card_end);
        let mut laid = Vec::with_capacity(self.lane_maps.len());
        for _ in &self.lane_maps {
            let mut arena = self
                ._card
                .reserve_growable(reserved, granule)
                .map_err(fail)?;
            arena.map(0, card_end).map_err(fail)?;
            laid.push(arena);
        }
        let mut lanes = laid.iter();
        for layer in &mut self.layers {
            if let super::StreamMixer::Qsa(qsa) = &mut layer.mixer {
                qsa.index_keys = lanes
                    .next()
                    .ok_or_else(|| EngineError("a QSA layer past the lanes".into()))?
                    .buffer();
            }
        }
        // the lanes laid at the build go (their maps given back to the account) and the new ones are charged
        self.lane_maps = laid;
        if let Some(account) = &self.ledger {
            for arena in &mut self.lane_maps {
                arena.attach_account(Arc::clone(account)).map_err(fail)?;
            }
        }
        let first = u32::try_from(resident).map_err(fail)?;
        let card = tenta_pool_runtime::StoredLanes::new(
            u32::try_from(2 * self.shape.engine.attention_layers()).map_err(fail)?,
            u32::try_from(self.lane_maps.len()).map_err(fail)?,
            first,
            lane as u64,
        );
        // the slots past the card's blocks inside its last granule are mapped already: a copy writes their lanes too
        card.set_mapped(u32::try_from((card_end / lane).saturating_sub(resident)).map_err(fail)?);
        let reach_word = crate::engine::zeros(&self._card, 4)?;
        reach_word
            .view(0, 4)
            .map_err(fail)?
            .write_on(&first.to_le_bytes(), &self.stream)
            .map_err(fail)?;
        self.transfer.hold_stored_lanes(Some(card.clone()));
        self.lane_store = Some(LaneStore {
            lanes: card,
            landing: tenta_pool_runtime::LaneLanding::default(),
            card_end,
            mapped_end: card_end,
            reserved,
            granule,
            reach_word,
            reach_written: first,
            refused_at: None,
        });
        Ok(())
    }

    /// **The card bytes one stored block keeps** (every QSA layer's lane), the store slots one granule of them maps, and
    /// the store slots the card's own map covers already (its last granule past the card's blocks, the origin the
    /// granules are counted from); `None` without the lanes laid over the store.
    pub(crate) fn stored_lane_hold(&self) -> Option<(u64, usize, usize)> {
        let store = self.lane_store.as_ref()?;
        let lane = store.lanes.part_bytes();
        Some((
            lane * self.lane_maps.len() as u64,
            usize::try_from(store.granule as u64 / lane.max(1)).ok()?,
            (store.card_end / usize::try_from(lane.max(1)).ok()?)
                .saturating_sub(store.lanes.resident() as usize),
        ))
    }

    /// **Settles the landing in flight** (`tenta_pool_runtime::stored_lanes`): the card's jobs are advanced first, so a
    /// fence the copy queue completed is read now and not only at the next spill's advance; with `wait` a landing still
    /// pending is waited for. Done, the map it was planned over has landed; ended moving nothing, nothing more did.
    ///
    /// # Errors
    /// A landing waited for that did not end.
    fn settle_landing(&mut self, wait: bool) -> R<()> {
        let Some(id) = self
            .lane_store
            .as_ref()
            .and_then(|store| store.landing.in_flight())
        else {
            return Ok(());
        };
        let key = tenta_pool_runtime::JobKey::Engine(id);
        let resolve = crate::engine::pool_device::resolve_of(&*self);
        let progress = self
            .transfer
            .with_queue(&self.stream, &resolve, |jobs, mut queue| {
                jobs.advance(&mut queue, tenta_pool_runtime::BatchAt::Elsewhere);
                let mut progress = jobs.job(key);
                if wait
                    && progress
                        .is_some_and(|job| job.state == tenta_pool_runtime::JobState::Pending)
                {
                    progress = jobs.wait(
                        &mut queue,
                        key,
                        std::time::Instant::now() + std::time::Duration::from_secs(60),
                    );
                }
                if progress.is_some_and(|job| job.state != tenta_pool_runtime::JobState::Pending) {
                    jobs.retire(&mut queue, key);
                }
                progress
            });
        let store = self
            .lane_store
            .as_mut()
            .ok_or_else(|| EngineError("the lanes went".into()))?;
        match progress.map(|job| job.state) {
            Some(tenta_pool_runtime::JobState::Pending) if wait => {
                return Err(EngineError("the stored lanes' landing did not end".into()));
            }
            Some(tenta_pool_runtime::JobState::Pending) => {}
            Some(tenta_pool_runtime::JobState::Done) => store.landing.finish(&store.lanes),
            _ => store.landing.cancel(&store.lanes),
        }
        Ok(())
    }

    /// **Waits for the landing in flight** before a synchronous copy into a slot it covers
    /// (`StoredLanes::landing_covers`): the landing could otherwise land a slot's old host bytes over the copy's card
    /// lane.
    ///
    /// # Errors
    /// As [`Self::settle_landing`].
    pub(crate) fn wait_stored_landing(&mut self) -> R<()> {
        self.settle_landing(true)
    }

    /// **Maps the lanes of the store's first `slots` slots on the card** (the pool's stored hold, its map slots: none
    /// while a seat writes its prompt, none past what the budget leaves beside the promised records) and **lands the
    /// lanes the store held** (`extent`, one past its highest held slot) as a job of the card's one job table
    /// (`tenta_pool_runtime::stored_lanes`'s rule), numbered by `next_id`; the reach the kernels read rises over the
    /// landed slots once that job is done. `quiet` (the store holds nothing and no copy is in flight) waits for a landing
    /// in flight and gives back what is mapped past `slots`. A granule the card or the budget refuses is left to the
    /// link: what is mapped stays; a refusal of another kind gives back what this call mapped. Answers the bytes the
    /// store's slots hold mapped in every lane past the card's own granules (the hold's `backed`).
    ///
    /// # Errors
    /// A driver refusal other than the budget's or the card's room, the landing's enqueue or wait, or the reach word's
    /// write.
    pub(crate) fn hold_store_lanes(
        &mut self,
        slots: usize,
        quiet: bool,
        extent: usize,
        next_id: &mut dyn FnMut() -> u64,
    ) -> R<u64> {
        if self.lane_store.is_none() {
            return Ok(0);
        }
        self.settle_landing(quiet)?;
        let Some(store) = self.lane_store.as_mut() else {
            return Ok(0);
        };
        let lane = store.lanes.part_bytes() as usize;
        let resident = store.lanes.resident() as usize;
        let want = ((resident + slots) * lane)
            .next_multiple_of(store.granule)
            .clamp(store.card_end, store.reserved);
        let entry_end = store.mapped_end;
        let mut failed = None;
        while store.mapped_end < want {
            let at = store.mapped_end;
            let mut refused = None;
            for index in 0..self.lane_maps.len() {
                if let Err(error) = self.lane_maps[index].map(at, store.granule) {
                    let _ = self.lane_maps[index].take_budget_shortfall();
                    refused = Some((index, error));
                    break;
                }
            }
            if let Some((index, error)) = refused {
                for done in &mut self.lane_maps[..index] {
                    done.unmap(at, store.granule).map_err(fail)?;
                }
                if error.is_budget_short() || error.is_out_of_memory() {
                    // named once an offset: the room road asks again at every pass while the budget is short
                    if store.refused_at != Some(at) {
                        store.refused_at = Some(at);
                        eprintln!(
                            "tenta-backend-nvidia store_lanes refused at={at} want={want} budget_short={} out_of_memory={} \
                         cut=\"the rest of the store's lanes is read over the link\"",
                            error.is_budget_short(),
                            error.is_out_of_memory()
                        );
                    }
                    break;
                }
                failed = Some(fail(error));
                break;
            }
            store.mapped_end += store.granule;
        }
        if let Some(error) = failed {
            // what this call mapped goes back, so the hold's backed bytes noted last stay what is mapped
            if store.mapped_end > entry_end {
                for arena in &mut self.lane_maps {
                    arena
                        .unmap(entry_end, store.mapped_end - entry_end)
                        .map_err(fail)?;
                }
                store.mapped_end = entry_end;
            }
            return Err(error);
        }
        let slots_of =
            |end: usize| u32::try_from((end / lane).saturating_sub(resident)).map_err(fail);
        // a copy into a slot below the map writes the card's lane too from here on (`StoredLanes::card_part`)
        store.lanes.set_mapped(slots_of(store.mapped_end)?);
        if quiet && store.landing.in_flight().is_none() && want < store.mapped_end {
            // no row names a slot and no copy writes one: the map falls first, then the reach, then the lanes past it go
            let kept = slots_of(want)?;
            store.lanes.set_mapped(kept);
            store.landing.cut(kept);
            let reach = store.landing.reach(store.lanes.resident());
            Self::write_reach(store, &self.stream, reach)?;
            for arena in &mut self.lane_maps {
                arena.unmap(want, store.mapped_end - want).map_err(fail)?;
            }
            store.mapped_end = want;
        }
        // the lanes the store held when the map was made are landed by one job behind every copy queued before it
        let mapped = store.lanes.mapped();
        let held = u32::try_from(extent).map_err(fail)?;
        if slots > 0
            && let Some((from, to)) = store.landing.next(mapped, held)
        {
            let id = next_id();
            let lanes = store.lanes.clone();
            let resolve = crate::engine::pool_device::resolve_of(&*self);
            let first = lanes.resident();
            let part = lanes.part_bytes();
            self.transfer
                .with_queue(&self.stream, &resolve, |jobs, mut queue| {
                    use tenta_pool_runtime::CopyQueue as _;
                    use tenta_pool_runtime::device::Resolve as _;
                    let most = queue.copy_bytes_most().min(
                        queue
                            .max_batch_bytes(
                                tenta_pool_runtime::transfer::CopyDirection::In,
                                tenta_pool_runtime::BatchAt::Elsewhere,
                            )
                            .unwrap_or(u64::MAX),
                    );
                    let copies = lanes.landing_copies((from, to), most, |arena, slot, count| {
                        resolve
                            .pieces(
                                tenta_pool_runtime::place::ArenaId(arena),
                                first + slot,
                                count,
                            )
                            .first()
                            .map_or(1, |&(_, bytes)| {
                                u32::try_from(bytes / part.max(1)).unwrap_or(1)
                            })
                    });
                    queue.after_compute()?;
                    jobs.enqueue(
                        &mut queue,
                        tenta_pool_runtime::BatchAt::Elsewhere,
                        tenta_pool_runtime::JobKey::Engine(id),
                        Some(tenta_pool_runtime::transfer::CopyDirection::In),
                        copies,
                        Vec::new(),
                    )
                })
                .map_err(|error| EngineError(format!("the stored lanes' landing: {error:?}")))?;
            let store = self
                .lane_store
                .as_mut()
                .ok_or_else(|| EngineError("the lanes went".into()))?;
            store.landing.start(&store.lanes, id, mapped, (from, to));
        }
        let store = self
            .lane_store
            .as_mut()
            .ok_or_else(|| EngineError("the lanes went".into()))?;
        let reach = store.landing.reach(store.lanes.resident());
        Self::write_reach(store, &self.stream, reach)?;
        Ok(((store.mapped_end - store.card_end) * self.lane_maps.len()) as u64)
    }

    /// **Gives the store's lanes on the card up** (a disk tier opened below the store): the kernels read every stored
    /// lane where it lies, no copy lands on the card, a landing in flight is cancelled (what it submitted drains on the
    /// card's one queue before any later copy), and the store's part is unmapped once the card's copies are done.
    ///
    /// # Errors
    /// The reach word's write, the card's wait, or a driver refusal of the unmap.
    pub(crate) fn drop_store_lanes(&mut self) -> R<()> {
        let Some(mut store) = self.lane_store.take() else {
            return Ok(());
        };
        store.lanes.set_mapped(0);
        self.transfer.hold_stored_lanes(None);
        if let Some(id) = store.landing.in_flight() {
            // a landing's copies already submitted still write the lanes: they end before the unmap
            let resolve = crate::engine::pool_device::resolve_of(&*self);
            let key = tenta_pool_runtime::JobKey::Engine(id);
            let progress = self
                .transfer
                .with_queue(&self.stream, &resolve, |jobs, mut queue| {
                    jobs.cancel(key);
                    let progress = jobs.wait(
                        &mut queue,
                        key,
                        std::time::Instant::now() + std::time::Duration::from_secs(60),
                    );
                    jobs.retire(&mut queue, key);
                    progress
                });
            if progress
                .is_none_or(|progress| progress.state == tenta_pool_runtime::JobState::Pending)
            {
                return Err(EngineError("the stored lanes' landing did not end".into()));
            }
            store.landing.cancel(&store.lanes);
        }
        let resident = store.lanes.resident();
        Self::write_reach(&mut store, &self.stream, resident)?;
        for arena in &mut self.lane_maps {
            arena
                .unmap(store.card_end, store.mapped_end - store.card_end)
                .map_err(fail)?;
        }
        Ok(())
    }

    /// The reach the kernels read, written where it changed (the word on the compute stream, behind every pass queued
    /// there).
    fn write_reach(store: &mut LaneStore, stream: &crate::driver::Stream, reach: u32) -> R<()> {
        if reach != store.reach_written {
            store
                .reach_word
                .view(0, 4)
                .map_err(fail)?
                .write_on(&reach.to_le_bytes(), stream)
                .map_err(fail)?;
            store.reach_written = reach;
        }
        Ok(())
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

/// **The host store's indexer lanes on the card** (ADR-0069 amendment of 2026-12-13, [`tenta_pool_runtime::stored_lanes`]):
/// every lane arena is reserved over every block id, its card part mapped at `card_end` and its store part up to
/// `mapped_end` (whole granules, each its own map), and the kernels read a stored lane on the card below the reach word.
pub(crate) struct LaneStore {
    /// The stored lanes as every copy reads them: their arenas and the slots mapped.
    pub lanes: tenta_pool_runtime::StoredLanes,
    /// The landing of the lanes stored before their map: the slots landed (the reach) and the job in flight.
    pub landing: tenta_pool_runtime::LaneLanding,
    /// The bytes of every lane the card's blocks map (whole granules).
    pub card_end: usize,
    /// The bytes of every lane mapped from its start: the card's part and the store's.
    pub mapped_end: usize,
    /// The bytes every lane reserves (every block id's lane).
    pub reserved: usize,
    /// The card's granule.
    pub granule: usize,
    /// The reach the kernels read (one `u32` on the card).
    pub reach_word: DeviceBuffer,
    /// The reach written in the word last.
    pub reach_written: u32,
    /// The offset whose map the budget or the card refused last (named once on stderr).
    pub refused_at: Option<usize>,
}

/// **The stream engine as the shared pool manager's device's engine** (ADR-0069): its arenas are every QSA layer's keys
/// and values, then every QSA layer's indexer lane (a block of [`super::StreamEngineShape::index_lane_bytes`]); no scratch
/// block (no graph pads a row), and where the seal granted one its host store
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
        self.shape.kv_half_bytes() as usize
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

    fn stored_lanes(&self) -> Option<&tenta_pool_runtime::StoredLanes> {
        self.lane_store.as_ref().map(|store| &store.lanes)
    }

    fn wait_stored_landing(&mut self) -> Result<(), EngineError> {
        Self::wait_stored_landing(self)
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
