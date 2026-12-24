// =============================================================================
// File: pages.rs
// Description: The recurrent state page pool of a hybrid engine on the shared record tables (ADR-0069 step 4b): a seat's
//              place in the layers' window and state arenas is a State record of tenta-pool-runtime's PoolRecords, taken
//              when the seat first needs state and given back when the seat is released; the frontier map and the zeroing
//              of a dirty page are the engine's, behind the RecordDevice the take calls.
// Example: match pages.take(seat, &mut memory)? { PageTake::Taken(page) => { /* the kernels read `page` */ } _ => {} }
// =============================================================================
//! **The recurrent state page pool of a hybrid engine**: a seat's convolution window and recurrent
//! state of every delta layer sit in one page of the layer's arena, and the seat names its page through the `slots`
//! array the recurrence kernels already read (a state-arena index a row), not through its own id. A page is taken from
//! the pool when the seat first needs state and goes back when the seat is released; a page that was used is zeroed
//! before it is given again, so a new request never reads a former one's state. The indirection changes where a row
//! reads and writes, never what it computes or in which order.
//!
//! **The bookkeeping is the shared table's** (ADR-0069 step 4b, `tenta_pool_runtime::PoolRecords`, the `State` kind):
//! which page each seat holds, the free pages lowest first ([`tenta_pool_runtime::FreeOrder::Lowest`]), and which pages
//! have memory behind them. **The memory is the engine's** ([`PageMemory`], the coordinator's ruling 5): under the one
//! byte budget the arenas are mapped from page zero up to a frontier, layer-major, so "map this page" maps every page
//! up to it, and a page below the frontier is backed; beside a pool of seats the arenas are whole and a page is backed
//! from its first take. A take prefers a backed free page, which on both roads is the lowest free one (the backed pages
//! are a prefix of the free order), so the order seats are given pages is the one before the move.
//!
//! **What is kept as it was**: a dirty page (one a seat held before) is zeroed when it is next taken, a clean one never;
//! a take that cannot be backed takes nothing; the pool's size is the engine's `limits.pages()` (a counted table: the
//! arenas are reserved at that size, so ruling 4's uncapped table waits for arenas that grow past it).

use super::{EngineError, R};
use tenta_pool_runtime::{
    DeviceErrors, PoolRecords, PoolRefusal, RecordAsk, RecordCaps, RecordDevice, RecordKind,
    RecordMapped, RecordPart, RecordPlace, RecordResize, RecordRule, RecordSlot, RecordTable,
    Short, SlotBacking, TakeOutcome,
};

/// **The engine's side of a page**: the arenas' map and their zeroing.
pub(crate) trait PageMemory {
    /// **Maps every arena's pages up to and including `page`**, all or none; `Ok(false)` where the card (or its ledger)
    /// cannot back them now, nothing mapped. Beside a pool of seats the arenas are whole and this maps nothing.
    ///
    /// # Errors
    /// A driver refusal that is not a want of room.
    fn map_up_to(&mut self, page: usize) -> R<bool>;

    /// **Zeroes `page`** in every arena.
    ///
    /// # Errors
    /// A driver refusal.
    fn zero(&mut self, page: usize) -> R<()>;

    /// **The pages mapped from page zero** under the one byte budget (the frontier); `None` where the arenas are whole.
    fn frontier(&self) -> Option<usize>;
}

/// What a page's take answered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PageTake {
    /// The seat holds this page (taken now, or the one it held), backed and zeroed where it was dirty.
    Taken(usize),
    /// Every page is held by a seat: a wait on a slot.
    NoPage,
    /// A page is free by count, but the card cannot map it now: a want of memory.
    NoRoom,
}

/// Which page each seat holds, which pages are free and which were used.
pub(crate) struct RecurrentPagePool {
    table: PoolRecords,
    /// Pages a seat has held since the arena was allocated: zeroed when next taken.
    dirty: Vec<bool>,
    /// The bytes of one page over every arena (the record's one part).
    page_bytes: u64,
}

/// **The page table's device**: [`PageMemory`] behind the shared [`RecordDevice`]. `zero` is whether a dirty page is
/// zeroed as it is taken: a seat's own page is, a verify shadow (which its pass writes whole before anything reads it) is
/// not.
struct PageDevice<'a, M> {
    memory: &'a mut M,
    dirty: &'a [bool],
    zero: bool,
}

impl<M> DeviceErrors for PageDevice<'_, M> {
    type Error = EngineError;

    fn pool_refusal(refusal: PoolRefusal) -> EngineError {
        EngineError(refusal.to_string())
    }

    fn is_ordinary_busy(_error: &EngineError) -> bool {
        false
    }

    fn torn(error: EngineError) -> EngineError {
        error
    }
}

impl<M: PageMemory> PageDevice<'_, M> {
    fn zero_if_dirty(&mut self, page: usize) -> R<()> {
        if self.zero && self.dirty.get(page).copied().unwrap_or(false) {
            self.memory.zero(page)?;
        }
        Ok(())
    }
}

impl<M: PageMemory> RecordDevice for PageDevice<'_, M> {
    /// Maps the arenas up to the page (the frontier), then zeroes it where a seat held it before.
    fn map_record(&mut self, ask: RecordAsk<'_>) -> R<RecordMapped> {
        let page = ask.slot.slot as usize;
        if !self.memory.map_up_to(page)? {
            return Ok(RecordMapped::NeedsRoom {
                short: Short::Device,
            });
        }
        self.zero_if_dirty(page)?;
        Ok(RecordMapped::Mapped)
    }

    /// A page never changes size.
    fn resize_record(&mut self, _ask: RecordResize<'_>) -> R<RecordMapped> {
        Err(EngineError("a state page is never resized".into()))
    }

    /// A page is given back by the frontier's trim ([`super::Engine::trim_state_pages`]), never one by one.
    fn unmap_record(&mut self, _slot: RecordSlot) -> R<u64> {
        Err(EngineError(
            "a state page is given back by the frontier's trim".into(),
        ))
    }

    /// A spare page handed to a seat is zeroed where a seat held it before.
    fn zero_record(&mut self, slot: RecordSlot) -> R<()> {
        self.zero_if_dirty(slot.slot as usize)
    }
}

impl RecurrentPagePool {
    /// A pool of `pages` pages for `seats` seat ids, a page `page_bytes` over every arena.
    pub(crate) fn new(seats: usize, pages: usize, page_bytes: u64) -> Self {
        Self::with_shadows(seats, pages, 0, false, page_bytes)
    }

    /// **A pool of `pages` pages and `shadows` verify shadows** (the Stream engine's verify lanes, ADR-0069 step 4b's note
    /// of 2026-12-09): a shadow is a page of the same arenas, the shared table's `Shadow` kind in the states table, at most
    /// `shadows` held at once; the arenas hold `pages + shadows` pages. `verifies`: the pool's seats verify (its verify
    /// lanes, not the prompt cut's walked copies alone), so every promised seat is charged a shadow.
    pub(crate) fn with_shadows(
        seats: usize,
        pages: usize,
        shadows: usize,
        verifies: bool,
        page_bytes: u64,
    ) -> Self {
        Self {
            table: PoolRecords::new(
                seats,
                RecordCaps::counted(pages, shadows, 0, 0),
                // a page is charged whole (`granule` its own bytes): the shared demand reads the table
                // (`Self::records_still_wanted`); nothing else reads the granule. **A pool that verifies charges every
                // promised seat its shadow too** (a page of the same arenas a verify pass maps): left out, a promise and
                // the extents backed past the records counted the states alone, and eight drafting 8K prompts' verify
                // passes mapped their shadows out of the budget the first chunks' extents were promised from, so a
                // seated prompt found no block and was refused after the drain bound (the 3090's 429s of 2026-12-12)
                RecordRule {
                    granule: Some(page_bytes.max(1)),
                    state: Some(page_bytes),
                    shadow: verifies.then_some(page_bytes),
                    ..RecordRule::default()
                },
            ),
            dirty: vec![false; pages + shadows],
            page_bytes,
        }
    }

    /// The bytes of one page over every arena.
    pub(crate) const fn page_bytes(&self) -> u64 {
        self.page_bytes
    }

    /// The seat's page, if it holds one.
    pub(crate) fn page(&self, seat: usize) -> Option<u32> {
        self.table.slot(RecordKind::State, seat)
    }

    /// **The seat's page, taking a free one when it holds none**: backed through `memory` (the arenas mapped up to it,
    /// or nothing taken) and zeroed where a seat held it before. A seat outside the pool's ids is [`PageTake::NoPage`].
    ///
    /// # Errors
    /// A driver refusal (nothing taken; a dirty page stays dirty, so the next taker zeroes it again).
    pub(crate) fn take(&mut self, seat: usize, memory: &mut impl PageMemory) -> R<PageTake> {
        self.take_kind(RecordKind::State, seat, memory)
    }

    /// **The seat's verify shadow, taking a free page when it holds none** (the Stream engine's verify lane): backed as
    /// [`Self::take`] backs a page, never zeroed (the verify pass writes every part of it the commit reads). Past the
    /// shadows' cap, or with no page free, [`PageTake::NoPage`].
    ///
    /// # Errors
    /// As [`Self::take`].
    pub(crate) fn take_shadow(&mut self, seat: usize, memory: &mut impl PageMemory) -> R<PageTake> {
        self.take_kind(RecordKind::Shadow, seat, memory)
    }

    /// A take of `kind` (a seat's page or its shadow) through `memory`.
    fn take_kind(
        &mut self,
        kind: RecordKind,
        seat: usize,
        memory: &mut impl PageMemory,
    ) -> R<PageTake> {
        let part = [RecordPart {
            place: RecordPlace::Card(0),
            bytes: self.page_bytes,
        }];
        let outcome = self.table.take_mapped(
            &mut PageDevice {
                memory: &mut *memory,
                dirty: &self.dirty,
                zero: kind == RecordKind::State,
            },
            kind,
            seat,
            &part,
            (self.page_bytes, self.page_bytes),
        );
        self.note_frontier(memory.frontier());
        Ok(match outcome? {
            TakeOutcome::Taken { slot, .. } => {
                if let Some(dirty) = self.dirty.get_mut(slot as usize) {
                    *dirty = true;
                }
                PageTake::Taken(slot as usize)
            }
            TakeOutcome::NoSlot => PageTake::NoPage,
            TakeOutcome::Dry { .. } => PageTake::NoRoom,
        })
    }

    /// **Notes the arenas' frontier** (the one byte budget): the pages below it have memory behind them, the pages at or
    /// past it none; nothing beside a pool of seats, whose pages are backed from their first take on.
    pub(crate) fn note_frontier(&mut self, frontier: Option<usize>) {
        let Some(frontier) = frontier else {
            return;
        };
        for page in 0..self.pages() {
            let at = RecordSlot {
                table: RecordTable::States,
                slot: page as u32,
            };
            let backed = self.table.backing(at).is_some();
            if page < frontier && !backed {
                self.table.set_backing(
                    at,
                    Some(SlotBacking {
                        parts: vec![RecordPart {
                            place: RecordPlace::Card(0),
                            bytes: self.page_bytes,
                        }],
                        backed: self.page_bytes,
                        reserve: self.page_bytes,
                    }),
                );
            } else if page >= frontier && backed {
                self.table.set_backing(at, None);
            }
        }
    }

    /// Gives the seat's page back; the page is zeroed when it is next taken.
    pub(crate) fn give_back(&mut self, seat: usize) {
        let _ = self.table.give(RecordKind::State, seat);
    }

    /// The seat's verify shadow, if it holds one.
    pub(crate) fn shadow(&self, seat: usize) -> Option<u32> {
        self.table.slot(RecordKind::Shadow, seat)
    }

    /// Gives the seat's verify shadow back (a spare: zeroed where a seat takes it as its own page).
    pub(crate) fn give_back_shadow(&mut self, seat: usize) {
        let _ = self.table.give(RecordKind::Shadow, seat);
    }

    /// **The seat's shadow becomes its page** (a verify run kept whole, the shared table's `adopt`): the page it held goes
    /// back (zeroed when a seat next takes it as its own). Answers the page the seat holds now; `None` where it held no
    /// shadow (nothing moves).
    pub(crate) fn adopt_shadow(&mut self, seat: usize) -> Option<u32> {
        self.shadow(seat)?;
        let _ = self.table.adopt(seat);
        self.page(seat)
    }

    /// The verify shadows held now.
    pub(crate) fn shadows_held(&self) -> usize {
        self.table.held(RecordKind::Shadow)
    }

    /// The verify shadows free by count (the shadows' cap past those held).
    pub(crate) fn free_shadows(&self) -> usize {
        self.table.takeable(RecordKind::Shadow)
    }

    /// One past the highest page a seat holds as its page or its shadow (zero when none): the pages a one-budget engine
    /// keeps mapped.
    pub(crate) fn top(&self) -> usize {
        (0..self.table.seats())
            .flat_map(|seat| [self.page(seat), self.shadow(seat)])
            .flatten()
            .map(|page| page as usize + 1)
            .max()
            .unwrap_or(0)
    }

    /// The page the next seat without one is given: the lowest free one.
    pub(crate) fn lowest_free(&self) -> Option<u32> {
        self.table.free_slots(RecordTable::States).first().copied()
    }

    /// The `n`-th lowest free page (from zero), the one the `n + 1`-th take is given.
    pub(crate) fn nth_free(&self, n: usize) -> Option<u32> {
        self.table.free_slots(RecordTable::States).get(n).copied()
    }

    pub(crate) fn free_pages(&self) -> usize {
        self.table.takeable(RecordKind::State)
    }

    /// **The free pages with memory behind them** (below the arenas' frontier): what seats that hold no page take with
    /// nothing more mapped.
    pub(crate) fn spare_pages(&self) -> usize {
        self.table
            .free_slots(RecordTable::States)
            .iter()
            .filter(|&&slot| {
                self.table
                    .backing(RecordSlot {
                        table: RecordTable::States,
                        slot,
                    })
                    .is_some()
            })
            .count()
    }

    pub(crate) fn pages(&self) -> usize {
        self.dirty.len()
    }

    /// **The bytes the promised seats' pages still want of `P`** (the shared demand, ADR-0069 step 4b's serving part:
    /// `PoolRecords::records_still_wanted` over this table with the seats `promised` names marked promised): one page for
    /// each such seat that holds none, past the free pages still backed. What the serving road's `RecordDemand` answers in
    /// place of its own count, the same figure (`the_shared_demand_answers_the_pages_old_count`).
    pub(crate) fn records_still_wanted(&self, promised: impl Fn(usize) -> bool) -> u64 {
        self.promised_view(promised)
            .records_still_wanted(None, false)
    }

    /// **The bytes `seat`'s verify shadow adds to what the seats `promised` names still want** (the shared
    /// `PoolRecords::verify_records_of`): what the seat leaves of `P` by running undrafted.
    pub(crate) fn verify_records_of(&self, promised: impl Fn(usize) -> bool, seat: usize) -> u64 {
        self.promised_view(promised).verify_records_of(seat)
    }

    /// **Notes whether `seat`'s request drafts** (the shared `PoolRecords::draft`): an undrafted seat wants no shadow.
    pub(crate) fn draft(&mut self, seat: usize, drafts: bool) {
        self.table.draft(seat, drafts);
    }

    /// **Whether `seat`'s request drafts** (the shared `PoolRecords::drafts`).
    pub(crate) fn drafts(&self, seat: usize) -> bool {
        self.table.drafts(seat)
    }

    /// The table with the seats `promised` names marked promised.
    fn promised_view(&self, promised: impl Fn(usize) -> bool) -> PoolRecords {
        let mut view = self.table.clone();
        for seat in 0..view.seats() {
            view.promise(seat, promised(seat));
        }
        view
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Scripted arenas**: a frontier under the one budget (`None`: whole arenas), a room in pages past which a map is
    /// refused, and every map and zero logged.
    struct Arenas {
        frontier: Option<usize>,
        room: usize,
        maps: Vec<usize>,
        zeroed: Vec<usize>,
    }

    impl Arenas {
        fn whole() -> Self {
            Self {
                frontier: None,
                room: usize::MAX,
                maps: Vec::new(),
                zeroed: Vec::new(),
            }
        }

        fn one_budget(room: usize) -> Self {
            Self {
                frontier: Some(0),
                ..Self::whole()
            }
            .with_room(room)
        }

        fn with_room(mut self, room: usize) -> Self {
            self.room = room;
            self
        }
    }

    impl PageMemory for Arenas {
        fn map_up_to(&mut self, page: usize) -> R<bool> {
            self.maps.push(page);
            let Some(frontier) = self.frontier else {
                return Ok(true);
            };
            if page < frontier {
                return Ok(true);
            }
            if page >= self.room {
                return Ok(false);
            }
            self.frontier = Some(page + 1);
            Ok(true)
        }

        fn zero(&mut self, page: usize) -> R<()> {
            self.zeroed.push(page);
            Ok(())
        }

        fn frontier(&self) -> Option<usize> {
            self.frontier
        }
    }

    /// Pages go to seats lowest first, a seat keeps its page until it gives it back, an exhausted pool answers
    /// [`PageTake::NoPage`] without taking anything, and a page that was used is zeroed when it is taken again (a clean
    /// one never). The shared table's port of the pool's own test of before the move.
    ///
    /// **Mutation.** Give a page back without freeing it, or zero a clean page / skip a dirty one: this fails.
    #[test]
    fn a_seat_keeps_its_page_until_it_gives_it_back_and_a_reused_page_is_dirty() {
        let mut arenas = Arenas::whole();
        let mut pool = RecurrentPagePool::new(4, 2, 64);
        assert_eq!(pool.take(3, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(pool.take(3, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(pool.take(1, &mut arenas).unwrap(), PageTake::Taken(1));
        assert_eq!(
            pool.take(0, &mut arenas).unwrap(),
            PageTake::NoPage,
            "an empty pool took a page"
        );
        assert_eq!(pool.free_pages(), 0);
        assert!(arenas.zeroed.is_empty(), "a clean page is never zeroed");
        pool.give_back(3);
        assert_eq!(pool.page(3), None);
        assert_eq!(pool.take(0, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(arenas.zeroed, vec![0], "the reused page is zeroed");
    }

    /// **The page a word's `n + 1`-th take lands on is `nth_free(n)`**, a seat's page and a verify shadow alike, so the
    /// verify word's admission prices its shadows' maps up to the page the pass maps (a shadow its admission left out met
    /// the shortage inside the pass, answered `PARTIAL`).
    ///
    /// **Mutation.** Count only the seats' own kind in `nth_free`, or skip the held pages: this fails.
    #[test]
    fn the_nth_free_page_is_where_the_word_s_takes_land() {
        let mut arenas = Arenas::one_budget(usize::MAX);
        let mut pool = RecurrentPagePool::with_shadows(4, 3, 2, true, 64);
        assert_eq!((pool.nth_free(0), pool.nth_free(1)), (Some(0), Some(1)));
        assert_eq!(pool.take(2, &mut arenas).unwrap(), PageTake::Taken(0));
        let (page, shadow) = (pool.nth_free(0), pool.nth_free(1));
        assert_eq!(
            pool.take(0, &mut arenas).unwrap(),
            PageTake::Taken(page.unwrap() as usize)
        );
        assert_eq!(
            pool.take_shadow(0, &mut arenas).unwrap(),
            PageTake::Taken(shadow.unwrap() as usize),
            "the second take of a word lands on the second free page"
        );
        assert_eq!(
            arenas.frontier,
            Some(3),
            "the arenas mapped up to the shadow"
        );
        pool.give_back(2);
        assert_eq!(
            pool.nth_free(0),
            Some(0),
            "a page given back is the lowest free again"
        );
        assert_eq!(pool.nth_free(2), Some(4));
        assert_eq!(pool.nth_free(3), None);
    }

    /// **A verify shadow is a page of the same arenas** (the Stream engine's verify lanes): taken past the seats' pages'
    /// cap only up to the shadows' cap, never zeroed when taken, counted by `top`, and adopted whole: the seat holds the
    /// shadow's page, its old page is free and zeroed at its next take as a seat's page.
    ///
    /// **Mutation.** Zero a shadow on its take, leave shadows out of `top`, or keep the old page held at the adoption:
    /// this fails.
    #[test]
    fn a_verify_shadow_is_a_page_taken_unzeroed_and_adopted_whole() {
        let mut arenas = Arenas::whole();
        let mut pool = RecurrentPagePool::with_shadows(4, 3, 1, true, 64);
        assert_eq!(
            pool.pages(),
            4,
            "the arenas hold the shadows past the pages"
        );
        assert_eq!(pool.take(0, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(pool.take(1, &mut arenas).unwrap(), PageTake::Taken(1));
        assert_eq!(pool.free_shadows(), 1);
        assert_eq!(
            pool.take_shadow(0, &mut arenas).unwrap(),
            PageTake::Taken(2)
        );
        assert_eq!(
            pool.take_shadow(1, &mut arenas).unwrap(),
            PageTake::NoPage,
            "the shadows' cap"
        );
        assert_eq!((pool.shadow(0), pool.top()), (Some(2), 3));
        // a returned shadow taken again: dirty, and still not zeroed
        pool.give_back_shadow(0);
        assert_eq!(
            pool.take_shadow(1, &mut arenas).unwrap(),
            PageTake::Taken(2)
        );
        assert!(arenas.zeroed.is_empty(), "a shadow is never zeroed");
        assert_eq!(pool.adopt_shadow(1), Some(2));
        assert_eq!(
            (pool.page(1), pool.shadow(1), pool.shadows_held()),
            (Some(2), None, 0)
        );
        assert_eq!(pool.lowest_free(), Some(1), "the old page went back");
        assert_eq!(pool.take(3, &mut arenas).unwrap(), PageTake::Taken(1));
        assert_eq!(arenas.zeroed, vec![1], "the old page is zeroed as a seat's");
        assert_eq!(
            pool.take(2, &mut arenas).unwrap(),
            PageTake::NoPage,
            "the pages' cap"
        );
        assert_eq!(pool.adopt_shadow(0), None, "no shadow, nothing moves");
    }

    /// `top` is one past the highest page a seat holds, and falls when that seat gives its page back.
    ///
    /// **Mutation.** Count free pages in `top`, or never lower it: this fails.
    #[test]
    fn the_top_is_one_past_the_highest_page_in_use() {
        let mut arenas = Arenas::whole();
        let mut pool = RecurrentPagePool::new(4, 4, 64);
        assert_eq!(pool.top(), 0);
        for seat in 0..3 {
            assert_eq!(pool.take(seat, &mut arenas).unwrap(), PageTake::Taken(seat));
        }
        assert_eq!(pool.top(), 3);
        pool.give_back(1);
        assert_eq!(pool.top(), 3, "page 2 is still held");
        pool.give_back(2);
        assert_eq!(pool.top(), 1);
        pool.give_back(0);
        assert_eq!(pool.top(), 0);
    }

    /// **Under the one budget the frontier is the backing**: a take maps up to its page, a page below the frontier asks
    /// the arenas no map, a page the card cannot map takes nothing ([`PageTake::NoRoom`], the slot left free), and after
    /// a trim lowers the frontier the pages past it are taken again through a map, zeroed where dirty, lowest first.
    ///
    /// **Mutation.** Leave the pages past a lowered frontier backed (the take skips its map), take a page on a refused
    /// map, or prefer a higher backed page over the lowest free: this fails.
    #[test]
    fn under_one_budget_a_page_is_backed_by_the_frontier() {
        let mut arenas = Arenas::one_budget(2);
        let mut pool = RecurrentPagePool::new(4, 4, 64);
        assert_eq!(pool.take(0, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(pool.take(1, &mut arenas).unwrap(), PageTake::Taken(1));
        assert_eq!(arenas.maps, vec![0, 1]);
        assert_eq!(
            pool.take(2, &mut arenas).unwrap(),
            PageTake::NoRoom,
            "the card cannot map page 2"
        );
        assert_eq!(pool.page(2), None, "nothing taken");
        assert_eq!(pool.lowest_free(), Some(2), "the page stays free");
        // seat 1 goes, the frontier is trimmed to the top (1): page 1 has no memory now
        pool.give_back(1);
        arenas.frontier = Some(pool.top());
        pool.note_frontier(arenas.frontier);
        arenas.maps.clear();
        assert_eq!(pool.take(3, &mut arenas).unwrap(), PageTake::Taken(1));
        assert_eq!(arenas.maps, vec![1], "a page past the frontier is mapped");
        assert_eq!(arenas.zeroed, vec![1], "and zeroed: seat 1 held it");
        // seat 3 gives page 1 back below the frontier: the next take maps nothing and zeroes it
        pool.give_back(3);
        arenas.maps.clear();
        assert_eq!(pool.take(2, &mut arenas).unwrap(), PageTake::Taken(1));
        assert!(arenas.maps.is_empty(), "a backed page asks no map");
        assert_eq!(arenas.zeroed, vec![1, 1]);
    }

    /// **The shared demand answers the pages' old count** (ADR-0069 step 4b's serving part, the switch of the serving
    /// road's `RecordDemand` to the shared tables): over 2,000 random standings of the one budget (takes, refused maps,
    /// gives, trims of the frontier) and random promised sets, `records_still_wanted` is the count it replaces, the
    /// promised seats holding no page past the spare pages, times a page's bytes.
    ///
    /// **Mutation.** Count a held page, or drop the spares: this fails.
    #[test]
    fn the_shared_demand_answers_the_pages_old_count() {
        let mut seed = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move |bound: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % bound as u64) as usize
        };
        for _ in 0..2_000 {
            let (seats, pages) = (1 + next(8), 1 + next(8));
            let mut arenas = Arenas::one_budget(1 + next(pages));
            let mut pool = RecurrentPagePool::new(seats, pages, 64);
            for _ in 0..next(24) {
                let seat = next(seats);
                match next(3) {
                    0 | 1 => {
                        let _ = pool.take(seat, &mut arenas).unwrap();
                    }
                    _ => {
                        pool.give_back(seat);
                        if next(2) == 0 {
                            arenas.frontier = Some(pool.top());
                            pool.note_frontier(arenas.frontier);
                        }
                    }
                }
            }
            let promised: Vec<bool> = (0..seats).map(|_| next(2) == 0).collect();
            let missing = (0..seats)
                .filter(|&seat| promised[seat] && pool.page(seat).is_none())
                .count();
            let old = missing.saturating_sub(pool.spare_pages()) as u64 * 64;
            assert_eq!(pool.records_still_wanted(|seat| promised[seat]), old);
        }
    }

    /// **A pool that verifies charges every promised seat its shadow beside its page** (the shared rule's `shadow`):
    /// two promised seats holding nothing want four pages, a seat holding its page still wants its shadow, a seat holding
    /// both wants nothing, and a pool whose shadows are the prompt cut's walked copies alone charges pages only.
    ///
    /// **Mutation.** Leave the shadow out of the rule, or charge it where the pool does not verify: this fails.
    #[test]
    fn a_verifying_pool_charges_each_promised_seat_its_shadow() {
        let mut arenas = Arenas::whole();
        let mut pool = RecurrentPagePool::with_shadows(4, 4, 2, true, 64);
        assert_eq!(pool.records_still_wanted(|seat| seat < 2), 4 * 64);
        assert_eq!(pool.take(0, &mut arenas).unwrap(), PageTake::Taken(0));
        assert_eq!(
            pool.records_still_wanted(|seat| seat == 0),
            64,
            "its shadow"
        );
        assert_eq!(
            pool.take_shadow(0, &mut arenas).unwrap(),
            PageTake::Taken(1)
        );
        assert_eq!(pool.records_still_wanted(|seat| seat == 0), 0);
        let cut_only = RecurrentPagePool::with_shadows(4, 4, 1, false, 64);
        assert_eq!(cut_only.records_still_wanted(|seat| seat < 2), 2 * 64);
    }
}
