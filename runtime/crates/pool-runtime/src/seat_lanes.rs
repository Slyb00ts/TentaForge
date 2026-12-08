// =============================================================================
// File: seat_lanes.rs
// Description: A seat's lanes over the one block table (ADR-0069 amendment of 2026-12-05, decisions 2 to 6): lane l of seat s is region s * L + l; a seat is promised, mapped, rewound and released over all its lanes at once (a refusal leaves no lane changed); a windowed lane is a ring whose head drops at a pass's commit to the pass's mark, held against what the seat committed; no seat stands at a position whose window its ring dropped; a seat counts once.
// Example: let lanes = SeatLanes::of(&rows.lanes(), 16, seats, pass_rows)?; lanes.reserve(&mut table, seat, reach)?;
// =============================================================================

//! **One seat, several regions.** A pool with windowed lanes ([`crate::KvRows::lanes`]) gives each lane of a seat its
//! own region of the one [`BlockTable`]: region `seat * L + lane`. Every road below the card (spill, the stores, the
//! disk tier, relocation, renumbering) already acts on regions, so it acts on a lane as it acts on a seat of one lane.
//! What it must not do is act on half a seat, or count a seat `L` times: this type is the one place a seat's lanes
//! are promised, mapped, cut and released together, and the one place a seat is counted.
//!
//! **A windowed lane is a ring.** Its row holds only the blocks its window still reads: a pass whose first row is
//! `first` reads the lane from the tile of `first − (window − 1)`, and the blocks wholly below that tile, for the oldest
//! pass still to read the seat, are the **mark** ([`SeatLanes::mark`]). A mark is a number: taking it moves nothing, and
//! the marked blocks stay in the row. Only a commit ([`SeatLanes::commit`]) drops the head to it (`BlockTable::drop_head`), and the row keeps the
//! blocks from the new head on, from its start: the lane's **origin** (the blocks dropped) says where its row begins, and
//! a program reads position `p` at entry `p / block − origin`. A pass that commits nothing (a fence, an ordinary `BUSY`
//! with no effect, a discarded chained pass) never reaches the commit, so its mark is gone with it and the head stays.
//! A release gives back every block of every lane, the marked ones with the rest.
//!
//! **One lane is what a pool was.** A shape of one kind has one unwindowed lane: its seat is its region, its origin is
//! zero, and every call is the table's own call, so its table is byte for byte what it was.

use tenta_cache::capacity::MappedRow;
use tenta_cache::{BlockTable, CapacityRefusal, CapacityResult};

use crate::kv_rows::KvLanes;

/// **A seat's lanes over one block table** (see the module).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatLanes {
    /// One a lane: its window (`None`: full attention, never dropped).
    windows: Vec<Option<usize>>,
    /// One a lane: the blocks its ring is promised ([`ring_blocks`]); zero for a full lane.
    rings: Vec<usize>,
    /// Positions a block.
    block: usize,
    /// **`W`, the rows of one seat written and not committed at once** (decision 4), the rings' bound is cut for; zero
    /// for one lane.
    word_rows: usize,
    /// One a region (`seat * L + lane`): the blocks its ring dropped.
    origins: Vec<usize>,
    /// One a seat: its request's generation, raised at every release (and at a cut below a pending mark's head), so a
    /// mark of an earlier request is refused.
    generations: Vec<u64>,
    /// One a region: the highest head a mark of the seat's generation names (zero for none).
    marked: Vec<usize>,
    /// **One a seat: the word its rings are promised for** (2026-12-07): `word_rows` while its runs write a prompt, the
    /// decode word ([`Self::decode_word`]) once they are decode runs and its rings have dropped to that word's bound
    /// ([`Self::word_of_run`]); `word_rows` again whenever the seat is released or cut to nothing (a cut that keeps
    /// positions keeps its word).
    words: Vec<usize>,
    /// **The wide word** (2026-12-08): the rows of a lone prompt's run of several words in one pass the device runs
    /// ([`Self::widen`]), past `word_rows`; zero for none. A seat is promised its rings for it only for such a run
    /// ([`Self::word_of_run`]), never at its cut, so the pool's figures are the prompt word's.
    wide_rows: usize,
}

/// **What [`SeatLanes::image_runs`] answers**: the rows a claim mapped (to send, in lane order; none for a read) and the
/// image's `(first physical block, count)` runs, lane by lane from each lane's head.
pub type ImageRuns = (Vec<MappedRow>, Vec<(u32, usize)>);

/// **A pass's mark** ([`SeatLanes::mark`]): the seat and, one a lane, the block its head may drop to once the pass
/// commits (zero for a full lane), and the seat's generation it was taken in: a seat released and seated again
/// refuses it ([`CapacityRefusal::StaleMark`]). Neither `Clone` nor `Copy`: it is the pass's, and ends with it.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "a mark drops nothing unless its pass commits"]
pub struct LaneMark {
    seat: usize,
    generation: u64,
    heads: Vec<usize>,
}

impl LaneMark {
    /// The seat whose pass took it.
    #[must_use]
    pub const fn seat(&self) -> usize {
        self.seat
    }
}

/// **What a cut of a seat did** ([`SeatLanes::rewind`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rewound {
    /// Every lane kept the seat's prefix: the seat stands at the position asked.
    Kept,
    /// A windowed lane had dropped the window the position needs: the seat was released whole, every lane empty.
    Released,
}

/// **The ring's bound** (decision 4): `ceil((window − 1 + rows) / block) + 1` blocks, `rows` the most rows of one seat
/// written and not yet committed at once.
#[must_use]
pub const fn ring_blocks(window: usize, rows: usize, block: usize) -> usize {
    (window.saturating_sub(1) + rows).div_ceil(block) + 1
}

/// **The positions a lane is promised for a seat that reaches `positions` from its head** (decision 5): a full lane
/// (`ring` zero) its whole reach, a ring at most its bound of `ring` blocks. The one rule the device's promise
/// ([`SeatLanes::reserve`]) and the host's figures ([`KvLanes::request_blocks`]) read.
#[must_use]
pub const fn lane_reach(ring: usize, positions: usize, block: usize) -> usize {
    match ring {
        0 => positions,
        ring => {
            let bound = ring.saturating_mul(block);
            if positions < bound { positions } else { bound }
        }
    }
}

/// **The blocks a request is promised over a pool's lanes** ([`KvLanes::request_blocks`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RequestBlocks {
    /// The rings' blocks: a live request's sliding lanes never leave the card (decision 3).
    pub card_only: usize,
    /// The full lanes' blocks: on the card, or in the host store and the disk tier below it.
    pub may_go_below: usize,
}

impl RequestBlocks {
    /// **One lane's request, as before the lanes**: `ceil(positions / block)` blocks that may go below, none on the
    /// card alone; nothing for a zero block.
    #[must_use]
    pub const fn one_lane(positions: usize, block: usize) -> Self {
        Self {
            card_only: 0,
            may_go_below: if block == 0 {
                0
            } else {
                positions.div_ceil(block)
            },
        }
    }

    /// Every block of the request.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.card_only.saturating_add(self.may_go_below)
    }
}

impl KvLanes {
    /// **The blocks a seat of these lanes is promised to reach `positions` from position zero**, in blocks of `block`
    /// positions (decision 5): each full lane `ceil(positions / block)`, which may go below the card; each windowed lane
    /// at most its ring's bound ([`ring_blocks`] over `word_rows`), which stays on the card. `word_rows` is `W` of
    /// decision 4: the rows of **one seat** written and not committed at once, the composition's prompt word; a mixed
    /// pass's riders are other seats' rows and never enter it. One lane answers [`RequestBlocks::one_lane`]. The host
    /// reads its card gap, its promise and its staged gap from this, and [`SeatLanes::reserve`] promises the same blocks.
    ///
    /// **A `word_rows` of zero** (a composition that set no `W`) counts each windowed lane at its whole reach on the card:
    /// never below what any `W` promises, so the host over-counts and never under-counts the device.
    ///
    /// **A ring is counted from position zero**, as a fresh seat is promised; the device counts a seat's ring from its head
    /// (`SeatLanes::reserve`), at most the bound either way, so the host's figure for a seat that already stepped past its
    /// window may pass the device's by the head's part of a block and ask a spill the step did not need. The host reads no
    /// seat's head (no ABI word carries it), and the bound caps the over-count at one ring's blocks.
    #[must_use]
    pub fn request_blocks(
        &self,
        positions: usize,
        word_rows: usize,
        block: usize,
    ) -> RequestBlocks {
        if block == 0 {
            return RequestBlocks::default();
        }
        let mut blocks = RequestBlocks::default();
        for lane in self.lanes() {
            let ring = match (lane.window, word_rows) {
                (Some(window), 1..) => ring_blocks(window, word_rows, block),
                _ => 0,
            };
            let lane_blocks = lane_reach(ring, positions, block).div_ceil(block);
            if lane.window.is_none() {
                blocks.may_go_below += lane_blocks;
            } else {
                blocks.card_only += lane_blocks;
            }
        }
        blocks
    }
}

impl SeatLanes {
    /// **One unwindowed lane for `seats` seats**: a pool of one kind, its seat its region.
    #[must_use]
    pub fn one(seats: usize, block: usize) -> Self {
        Self {
            windows: vec![None],
            rings: vec![0],
            block,
            word_rows: 0,
            origins: vec![0; seats],
            generations: vec![0; seats],
            marked: vec![0; seats],
            wide_rows: 0,
            words: vec![0; seats],
        }
    }

    /// **The lanes of `lanes` for `seats` seats**, each windowed lane's ring bound from `rows`, the most rows one seat
    /// writes and has not committed at once (decision 4). `None` for no lane, a zero block or a seat count whose
    /// regions pass `usize`.
    #[must_use]
    pub fn of(lanes: &KvLanes, block: usize, seats: usize, rows: usize) -> Option<Self> {
        let windows: Vec<Option<usize>> = lanes.lanes().iter().map(|lane| lane.window).collect();
        if windows.is_empty() || block == 0 {
            return None;
        }
        let ringed = windows.iter().any(Option::is_some);
        let rings = windows
            .iter()
            .map(|window| window.map_or(0, |window| ring_blocks(window, rows, block)))
            .collect();
        let regions = seats.checked_mul(windows.len())?;
        Some(Self {
            windows,
            rings,
            block,
            // (a pool with no ring is cut for no word: one lane of every row is `Self::one`)
            word_rows: if ringed { rows } else { 0 },
            origins: vec![0; regions],
            generations: vec![0; seats],
            marked: vec![0; regions],
            wide_rows: 0,
            words: vec![if ringed { rows } else { 0 }; seats],
        })
    }

    /// **Lanes of `windows` for `seats` seats, each region's origin `origins[region]` blocks** (the roads' tests: a pool of
    /// lanes with no model shape behind it).
    #[cfg(test)]
    pub(crate) fn for_tests(
        windows: &[Option<usize>],
        block: usize,
        seats: usize,
        rows: usize,
        origins: &[usize],
    ) -> Self {
        let regions = seats * windows.len();
        let mut lanes = Self {
            windows: windows.to_vec(),
            rings: windows
                .iter()
                .map(|window| window.map_or(0, |window| ring_blocks(window, rows, block)))
                .collect(),
            block,
            word_rows: rows,
            origins: vec![0; regions],
            generations: vec![0; seats],
            marked: vec![0; regions],
            wide_rows: 0,
            words: vec![rows; seats],
        };
        for (region, &origin) in origins.iter().enumerate() {
            lanes.origins[region] = origin;
        }
        lanes
    }

    /// **Makes every windowed lane of every seat a ring of `table`** (`BlockTable::hold_ring_on_card`): a promised
    /// ring is never spilled or sunk. Called once, on the table the lanes were cut for.
    pub fn hold_rings(&self, table: &mut BlockTable) -> CapacityResult<()> {
        for seat in 0..self.seats() {
            for lane in 0..self.lanes() {
                if self.window(lane).is_some() {
                    table.hold_ring_on_card(self.region(seat, lane))?;
                }
            }
        }
        Ok(())
    }

    /// **The positions a block of the table holds.**
    #[must_use]
    pub const fn block(&self) -> usize {
        self.block
    }

    /// **`W`, the most rows one seat writes and has not committed at once**, the rings were cut for (decision 4): a run
    /// of one seat wider than it is the composition's error. Zero for one lane, which holds no ring.
    #[must_use]
    pub const fn word_rows(&self) -> usize {
        self.word_rows
    }

    /// **The device runs a lone prompt's run of up to `rows` rows of one seat in one pass** (2026-12-08, the wide word;
    /// ADR-0013 amendment of 2026-12-08): a run past `W` and no wider than `rows` asks its seat's rings promised for
    /// `rows` ([`Self::word_of_run`], refused without effect where the pool is short of the blocks). Nothing on a pool
    /// with no ring or for `rows` no wider than `W`.
    pub fn widen(&mut self, rows: usize) {
        if self.word_rows > 0 && rows > self.word_rows {
            self.wide_rows = rows;
        }
    }

    /// **The widest run of one seat the rings may be promised for**: the wide word where the device runs one
    /// ([`Self::widen`]), `W` otherwise. A run wider than it is the composition's error.
    #[must_use]
    pub const fn widest_word(&self) -> usize {
        if self.wide_rows > self.word_rows {
            self.wide_rows
        } else {
            self.word_rows
        }
    }

    /// The lanes a seat holds (`L`).
    #[must_use]
    pub fn lanes(&self) -> usize {
        self.windows.len()
    }

    /// **The regions the table is cut for**: every seat's lanes.
    #[must_use]
    pub fn regions(&self) -> usize {
        self.origins.len()
    }

    /// The seats.
    #[must_use]
    pub fn seats(&self) -> usize {
        self.origins.len() / self.lanes().max(1)
    }

    /// **Seat `seat`'s regions, each with the first position its row holds** (its lane's origin in positions), in lane
    /// order: what every shared road a device names a seat to reads the table by (ADR-0069 amendment of 2026-12-05,
    /// decision 9: a lane's block is a block). A position `p` of the seat is `p − first` in the region's row. One lane
    /// answers `[(seat, 0)]`, the seat its region, so every road is what it was.
    #[must_use]
    pub fn lane_regions(&self, seat: usize) -> Vec<(usize, usize)> {
        (0..self.lanes())
            .map(|lane| {
                (
                    self.region(seat, lane),
                    self.origin(seat, lane) * self.block,
                )
            })
            .collect()
    }

    /// **The seat region `region` is a lane of**: `region / L`; one lane's region is its seat.
    #[must_use]
    pub fn seat_of(&self, region: usize) -> usize {
        region / self.lanes().max(1)
    }

    /// **Lane `lane` of seat `seat`'s region**: `seat * L + lane`.
    #[must_use]
    pub fn region(&self, seat: usize, lane: usize) -> usize {
        seat * self.lanes() + lane
    }

    /// **The blocks lane `lane` of seat `seat` dropped**: where its row begins. A program reads position `p` at entry
    /// `p / block − origin`.
    #[must_use]
    pub fn origin(&self, seat: usize, lane: usize) -> usize {
        self.origins
            .get(self.region(seat, lane))
            .copied()
            .unwrap_or(0)
    }

    /// **The window of lane `lane`**: `None` for a full lane.
    #[must_use]
    pub fn window(&self, lane: usize) -> Option<usize> {
        self.windows.get(lane).copied().flatten()
    }

    /// **The block a pass whose first row is `first` reads lane `lane` from**: the tile of `first − (window − 1)`, zero
    /// for a full lane.
    fn first_read(&self, lane: usize, first: usize) -> usize {
        self.window(lane).map_or(0, |window| {
            first.saturating_sub(window.saturating_sub(1)) / self.block
        })
    }

    fn check(&self, seat: usize) -> CapacityResult<()> {
        if seat < self.seats() {
            Ok(())
        } else {
            Err(CapacityRefusal::RegionOutsideCache {
                region: seat,
                regions: self.seats(),
            })
        }
    }

    /// **The positions lane `lane` of `seat` maps for a seat that reaches `positions`**: the positions from its head.
    fn lane_positions(&self, seat: usize, lane: usize, positions: usize) -> usize {
        positions.saturating_sub(self.origin(seat, lane) * self.block)
    }

    /// **The positions lane `lane` of `seat` is promised for a seat that reaches `positions`**: a full lane's whole
    /// reach, a ring's blocks from its head and at most its bound (decision 5).
    fn lane_promise(&self, seat: usize, lane: usize, positions: usize) -> usize {
        lane_reach(
            self.seat_ring(seat, lane),
            self.lane_positions(seat, lane, positions),
            self.block,
        )
    }

    /// **The blocks lane `lane` of `seat` is promised as a ring** for the seat's word ([`Self::word_of_run`]): its
    /// bound over `word_rows` while the seat writes a prompt, the decode bound ([`Self::decode_ring`]) once it decodes;
    /// zero for a full lane.
    fn seat_ring(&self, seat: usize, lane: usize) -> usize {
        match (self.window(lane), self.words.get(seat).copied()) {
            (Some(window), Some(word @ 1..)) if word != self.word_rows => {
                self.ring_of_word(window, word)
            }
            _ => self.rings.get(lane).copied().unwrap_or(0),
        }
    }

    /// **A ring's bound at `window` for a seat promised for `word`**: the decode bound below `W`, the wide word's bound
    /// past it ([`Self::widen`]), the bound the rings were cut for at `W`.
    fn ring_of_word(&self, window: usize, word: usize) -> usize {
        if (1..self.word_rows).contains(&word) {
            self.decode_ring(window)
        } else {
            ring_blocks(window, word.max(self.word_rows), self.block)
        }
    }

    /// **A decoding seat's ring bound at `window`**: the ring's blocks over two decode words. A decode, verify or chained
    /// run marks at its own first row (`next_pass_first`), so once it commits its ring still holds every row it wrote,
    /// and the next run (another verify block, or a chain) writes up to a decode word past them before its own drop;
    /// never past the prompt word's bound.
    fn decode_ring(&self, window: usize) -> usize {
        let rows = 2 * self.decode_word();
        ring_blocks(
            window,
            if rows < self.word_rows {
                rows
            } else {
                self.word_rows
            },
            self.block,
        )
    }

    /// **The decode word**: the rows a seat's ring grows by between drops once its runs are decode runs, a chain's
    /// ([`crate::RING_CHAIN`]: a decode row, a verify run and a chained round each write at most that many before a
    /// drop), never past the prompt word.
    #[must_use]
    pub const fn decode_word(&self) -> usize {
        if crate::RING_CHAIN < self.word_rows {
            crate::RING_CHAIN
        } else {
            self.word_rows
        }
    }

    /// **A run of `rows` rows of `seat` is about to be mapped: its rings are promised for its word** (2026-12-07, the
    /// 32-client note's lever). A seat's rings are cut for the prompt word `W` (decision 4: 81 blocks of a window of 1,024
    /// at `W` 256), but a decoding seat's ring holds at most the decode bound ([`Self::decode_ring`], 67: a run marks at its
    /// own first row, so the ring holds two decode words past the window) once its head dropped, so the rest of the
    /// promise was dead room no other seat could be promised: about 14 % of a Gemma 4 31B seat. A decode run (at most
    /// [`Self::decode_word`] rows) lowers the promise once every ring of the seat holds no more than the decode bound (its
    /// head dropped there: a ring above it would ask a new block past its promise before its next drop); a prompt run of
    /// a seat promised for the decode word asks the prompt word's promise back first, the table's refusal (`BUSY`, the
    /// pool short) leaving the seat's word as it was. A lowering refused (it asks no new block) leaves the promise.
    /// Nothing on a pool with no ring.
    ///
    /// # Errors
    ///
    /// The table's refusal of a raised promise.
    pub fn word_of_run(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        rows: usize,
    ) -> CapacityResult<()> {
        self.check(seat)?;
        let decode = self.decode_word();
        let Some(word) = self.words.get(seat).copied() else {
            return Ok(());
        };
        if self.word_rows == 0 || decode >= self.word_rows {
            return Ok(());
        }
        let target = if rows <= decode {
            decode
        } else if rows > self.word_rows && rows <= self.wide_rows {
            // (a lone prompt's run of several words in one pass: its rings promised for the wide word)
            self.wide_rows
        } else {
            self.word_rows
        };
        if target == word {
            return Ok(());
        }
        let reach = self.promised_reach(table, seat)?;
        if target < word {
            // (only once every ring dropped to the lower word's bound)
            for lane in 0..self.lanes() {
                if let Some(window) = self.window(lane)
                    && table.held(self.region(seat, lane))? > self.ring_of_word(window, target)
                {
                    return Ok(());
                }
            }
        }
        if let Some(slot) = self.words.get_mut(seat) {
            *slot = target;
        }
        if reach == 0 {
            return Ok(());
        }
        match self.reserve(table, seat, reach) {
            Ok(()) => Ok(()),
            Err(refusal) => {
                if let Some(slot) = self.words.get_mut(seat) {
                    *slot = word;
                }
                if target < word { Ok(()) } else { Err(refusal) }
            }
        }
    }

    /// **One pass's runs `(seat, rows)` are about to be mapped: each seat's rings are promised for its word**
    /// ([`Self::word_of_run`]), as one: the raises are asked first and a refused one lowers the seats this pass raised
    /// back (each held no more than the decode bound when it was raised, and nothing was mapped since), so a refusal
    /// leaves every seat's word and promise as they were; the lowerings, never refused, follow.
    ///
    /// # Errors
    ///
    /// The table's refusal of a raised promise.
    pub fn words_of_runs(
        &mut self,
        table: &mut BlockTable,
        runs: &[(usize, usize)],
    ) -> CapacityResult<()> {
        let decode = self.decode_word();
        let mut raised = Vec::new();
        let raises = runs.iter().filter(|&&(_, rows)| rows > decode);
        let rest = runs.iter().filter(|&&(_, rows)| rows <= decode);
        for &(seat, rows) in raises.chain(rest) {
            let before = self.words.get(seat).copied();
            if let Err(refusal) = self.word_of_run(table, seat, rows) {
                for &seat in raised.iter().rev() {
                    self.word_of_run(table, seat, 1)?;
                }
                return Err(refusal);
            }
            if rows > decode && self.words.get(seat).copied() != before {
                raised.push(seat);
            }
        }
        Ok(())
    }

    /// **Promises a seat enough blocks to reach `positions`, every lane at once** (ADR-0055 by lane): a full lane its
    /// whole reach, a windowed lane its ring (`BlockTable::reserve_together`: a refusal puts every lane's promise and
    /// the table's stage and tier back exactly, so it changes nothing; the refusal is the lane's own). Zero releases the
    /// seat's promise.
    pub fn reserve(
        &self,
        table: &mut BlockTable,
        seat: usize,
        positions: usize,
    ) -> CapacityResult<()> {
        self.check(seat)?;
        let promises: Vec<(usize, usize)> = (0..self.lanes())
            .map(|lane| {
                let promise = if positions == 0 {
                    0
                } else {
                    self.lane_promise(seat, lane, positions)
                };
                (self.region(seat, lane), promise)
            })
            .collect();
        table.reserve_together(&promises)
    }

    /// **Maps a seat's every lane through `positions`**, answering each lane's row (in lane order) to send
    /// (`BlockTable::map_and_rows`: a lane refused cuts every lane before it back to what it held and the high-water
    /// mark back, so a refusal maps nothing; the free list keeps the same blocks in another order, which no take sees).
    pub fn map_and_rows(
        &self,
        table: &mut BlockTable,
        seat: usize,
        positions: usize,
    ) -> CapacityResult<Vec<MappedRow>> {
        self.check(seat)?;
        let maps: Vec<(usize, usize)> = (0..self.lanes())
            .map(|lane| {
                (
                    self.region(seat, lane),
                    self.lane_positions(seat, lane, positions),
                )
            })
            .collect();
        table.map_and_rows(&maps)
    }

    /// **One past the last block a seat holds**, counted from position zero: its first lane's head and row. Every lane
    /// of a seat is mapped through one reach, so every lane answers the same.
    pub fn held_end(&self, table: &BlockTable, seat: usize) -> CapacityResult<usize> {
        self.check(seat)?;
        Ok(self.origin(seat, 0) + table.held(self.region(seat, 0))?)
    }

    /// **A mark** (decision 3): one a lane, the block a windowed lane's head may drop to, read for `first`, the first
    /// row of the oldest pass that still reads the seat (the pass in flight, or the next one where none is), and never
    /// past the seat's committed position `committed` (a mark is held against what the seat really committed). Zero for
    /// a full lane. Moves nothing. A pass's commit takes the mark of the oldest pass still to read the seat, so a chained
    /// pass's walk never loses a block it reads. The seat remembers the highest head its marks name, so a cut below it
    /// makes them stale ([`Self::rewind`]).
    pub fn mark(&mut self, seat: usize, first: usize, committed: usize) -> LaneMark {
        let from = first.min(committed);
        let heads: Vec<usize> = (0..self.lanes())
            .map(|lane| self.first_read(lane, from))
            .collect();
        for (lane, head) in heads.iter().enumerate() {
            let region = self.region(seat, lane);
            if let Some(marked) = self.marked.get_mut(region) {
                *marked = (*marked).max(*head);
            }
        }
        LaneMark {
            seat,
            generation: self.generations.get(seat).copied().unwrap_or(0),
            heads,
        }
    }

    /// **Makes every mark the seat's request took stale**: its generation raised, its marked heads forgotten.
    fn new_generation(&mut self, seat: usize) {
        if let Some(generation) = self.generations.get_mut(seat) {
            *generation = generation.wrapping_add(1);
        }
        for lane in 0..self.lanes() {
            let region = self.region(seat, lane);
            if let Some(marked) = self.marked.get_mut(region) {
                *marked = 0;
            }
        }
    }

    /// **A pass committed: each windowed lane drops its head to the mark** (`BlockTable::drop_head`); its promise
    /// stays, the blocks dropped being the room the ring grows into. A lane whose row a planned move names (a fill or
    /// a rise that brings an idle seat's ring back; a live ring is never spilled or sunk) keeps its head now and drops
    /// at a later commit. A mark below a lane's head drops nothing.
    ///
    /// **Answers the row of every lane whose head moved** and the blocks that reached the free list, in lane order:
    /// a dropped head moves the row whether or not a block was freed, and the next [`Self::map_and_rows`] may map no new
    /// block (it answers no row to send then), so these rows are the only word of the move. The device reads the lane
    /// at its new origin only once its row is sent; a pass already in flight holds the old row and the old origin, so
    /// the row is written after it (or into a row buffer it does not read).
    ///
    /// A mark taken before the seat was released ([`CapacityRefusal::StaleMark`]) is refused, with nothing dropped: its
    /// heads name an earlier request's blocks.
    pub fn commit(
        &mut self,
        table: &mut BlockTable,
        mark: LaneMark,
    ) -> CapacityResult<(Vec<MappedRow>, usize)> {
        self.check(mark.seat)?;
        if self.generations.get(mark.seat).copied() != Some(mark.generation) {
            return Err(CapacityRefusal::StaleMark { seat: mark.seat });
        }
        let mut rows = Vec::new();
        let mut returned = 0;
        for (lane, head) in mark.heads.iter().copied().enumerate() {
            if self.window(lane).is_none() {
                continue;
            }
            let region = self.region(mark.seat, lane);
            let origin = self.origin(mark.seat, lane);
            let drop = head.saturating_sub(origin).min(table.held(region)?);
            if drop == 0 {
                continue;
            }
            match table.drop_head(region, drop) {
                Ok((row, freed)) => {
                    rows.push(row);
                    returned += freed;
                    if let Some(slot) = self.origins.get_mut(region) {
                        *slot = origin + drop;
                    }
                }
                Err(CapacityRefusal::HeadHeld { .. }) => {}
                Err(refusal) => return Err(refusal),
            }
        }
        Ok((rows, returned))
    }

    /// **Commits the marks of passes that ran, oldest first** ([`Self::commit`] each): a stale mark (one its seat's
    /// request no longer owns, its seat released or cut below it since) drops nothing and is no refusal, so a pass that
    /// ran over a seat the host released meanwhile commits as the nothing it now owns. Answers every moved row, in the
    /// marks' order, and the blocks that reached the free list.
    ///
    /// # Errors
    ///
    /// Any refusal but a stale mark's, at the mark it met (the marks before it committed: their rows are not answered,
    /// so a caller treats it as a table the card no longer agrees with).
    pub fn commit_marks(
        &mut self,
        table: &mut BlockTable,
        marks: impl IntoIterator<Item = LaneMark>,
    ) -> CapacityResult<(Vec<MappedRow>, usize)> {
        let mut rows = Vec::new();
        let mut returned = 0;
        for mark in marks {
            match self.commit(table, mark) {
                Ok((moved, freed)) => {
                    rows.extend(moved);
                    returned += freed;
                }
                Err(CapacityRefusal::StaleMark { .. }) => {}
                Err(refusal) => return Err(refusal),
            }
        }
        Ok((rows, returned))
    }

    /// **Whether seat `seat` can stand at `position`** (decision 6): every windowed lane holds the tile of
    /// `position − (window − 1)`, so a step that begins there reads no entry its ring dropped.
    #[must_use]
    pub fn stands_at(&self, seat: usize, position: usize) -> bool {
        (0..self.lanes()).all(|lane| {
            self.window(lane).is_none()
                || self.first_read(lane, position) >= self.origin(seat, lane)
        })
    }

    /// **The block each lane of an image of a seat's `[0, end)` begins at** (ADR-0013 amendment of 2026-12-05, ring
    /// images; ADR-0069 amendment of 2026-12-05, decisions 7 and 9): zero for a full lane, and for a windowed lane the
    /// tile a step at `end` reads it from, `(end − (window − 1)) / block`, so a seat the image is restored into stands at
    /// `end` ([`Self::stands_at`]) and holds nothing below its window. One lane is `[0]`: the image of a pool of one lane
    /// is what it was.
    #[must_use]
    pub fn image_heads(&self, end: usize) -> Vec<usize> {
        (0..self.lanes())
            .map(|lane| self.first_read(lane, end))
            .collect()
    }

    /// **The blocks an image of a seat's `[0, end)` holds**, over every lane from its head ([`Self::image_heads`]): `L`
    /// times the range's blocks less what the windowed lanes leave below their heads.
    #[must_use]
    pub fn image_blocks(&self, end: usize) -> usize {
        let blocks = end.div_ceil(self.block);
        self.image_heads(end)
            .iter()
            .map(|head| blocks.saturating_sub(*head))
            .sum()
    }

    /// **What a restore of an image of `[0, end)` into the empty seat `seat` maps**, lane by lane: each lane's region and
    /// the positions from the head the image begins it at ([`Self::image_heads`]) through the range's last block, the
    /// blocks [`Self::image_runs`] claims; together [`Self::image_blocks`]. One lane: the seat's `end` on its block grid.
    #[must_use]
    pub fn image_room(&self, seat: usize, end: usize) -> Vec<(usize, usize)> {
        let blocks = end.div_ceil(self.block);
        self.image_heads(end)
            .into_iter()
            .enumerate()
            .map(|(lane, head)| {
                (
                    self.region(seat, lane),
                    blocks.saturating_sub(head) * self.block,
                )
            })
            .collect()
    }

    /// **The runs of seat `seat`'s blocks an image of `[0, end)` holds** (ADR-0013 amendment of 2026-12-05, ring images):
    /// lane by lane in lane order, each lane's blocks from its head ([`Self::image_heads`]) to the range's last block,
    /// as `(first physical block, count)` runs; the image's bytes walk them in this order.
    ///
    /// **A read** (`claiming` false: a park, an export) reads what the lanes hold and maps nothing; a lane that dropped
    /// past its head ([`CapacityRefusal::WindowDropped`]) or holds short of the end is refused, nothing moved. **A claim**
    /// (`claiming` true: a restore, an import) takes an empty seat: every lane's head becomes its origin and every lane is
    /// mapped through the end at once (`BlockTable::map_and_rows`: a refusal maps nothing and the heads go back to zero);
    /// the rows to send come back in lane order. A seat holding a block is refused ([`CapacityRefusal::RegionHoldsBlocks`]).
    pub fn image_runs(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        end: usize,
        claiming: bool,
    ) -> CapacityResult<ImageRuns> {
        self.check(seat)?;
        let blocks = end.div_ceil(self.block);
        let heads = self.image_heads(end);
        let mut rows = Vec::new();
        if claiming {
            for lane in 0..self.lanes() {
                let region = self.region(seat, lane);
                let held = table.held(region)?;
                if held != 0 {
                    return Err(CapacityRefusal::RegionHoldsBlocks { region, held });
                }
            }
            for (lane, head) in heads.iter().enumerate() {
                let region = self.region(seat, lane);
                if let Some(origin) = self.origins.get_mut(region) {
                    *origin = *head;
                }
            }
            let maps: Vec<(usize, usize)> = (0..self.lanes())
                .map(|lane| {
                    (
                        self.region(seat, lane),
                        self.lane_positions(seat, lane, blocks * self.block),
                    )
                })
                .collect();
            match table.map_and_rows(&maps) {
                Ok(mapped) => rows = mapped,
                Err(refusal) => {
                    for lane in 0..self.lanes() {
                        let region = self.region(seat, lane);
                        if let Some(origin) = self.origins.get_mut(region) {
                            *origin = 0;
                        }
                    }
                    return Err(refusal);
                }
            }
        }
        let mut runs: Vec<(u32, usize)> = Vec::new();
        for (lane, head) in heads.iter().copied().enumerate() {
            let region = self.region(seat, lane);
            let origin = self.origin(seat, lane);
            if head < origin {
                return Err(CapacityRefusal::WindowDropped { region, head });
            }
            let (_, lane_runs) = table.claim_runs(region, head - origin..blocks - origin, false)?;
            runs.extend(lane_runs);
        }
        Ok((rows, runs))
    }

    /// **A prefix handle over seat `seat`'s `[0, end)`** (ADR-0069 amendment of 2026-12-05, decision 7; ABI 73's handle at
    /// its own end): every lane's blocks from its head ([`Self::image_heads`]) through the end, lane by lane in lane
    /// order, each taken by [`BlockTable::share_run`] and frozen in its lane. The handle holds exactly the window its
    /// end reads, the blocks an image of the same range holds ([`Self::image_blocks`]). A lane that dropped past its head
    /// is refused ([`CapacityRefusal::WindowDropped`]) before any reference is taken; a later lane's refusal gives the
    /// earlier lanes' references back, so a refusal leaves no reference held.
    pub fn share_lanes(
        &self,
        table: &mut BlockTable,
        seat: usize,
        end: usize,
    ) -> CapacityResult<Vec<u32>> {
        self.check(seat)?;
        let blocks = end.div_ceil(self.block);
        let heads = self.image_heads(end);
        for (lane, head) in heads.iter().copied().enumerate() {
            if head < self.origin(seat, lane) {
                let region = self.region(seat, lane);
                return Err(CapacityRefusal::WindowDropped { region, head });
            }
        }
        let mut shared = Vec::new();
        for (lane, head) in heads.iter().copied().enumerate() {
            let origin = self.origin(seat, lane);
            match table.share_run(self.region(seat, lane), head - origin..blocks - origin) {
                Ok(lane_blocks) => shared.extend(lane_blocks),
                Err(refusal) => {
                    if !shared.is_empty() {
                        table.unshare(&shared)?;
                    }
                    return Err(refusal);
                }
            }
        }
        Ok(shared)
    }

    /// **Maps a handle of [`Self::share_lanes`] over `[0, end)` into the empty seat `seat`**: each lane's head becomes its
    /// origin and the lane adopts its part of `physical` ([`BlockTable::adopt`]), so the seat stands at `end` with every
    /// block frozen, its rings holding exactly the window there. Answers the rows to send, in lane order. Refused, with
    /// nothing changed, for a seat holding a block ([`CapacityRefusal::RegionHoldsBlocks`]) and for a list that is not
    /// the handle's count ([`CapacityRefusal::PositionOutsideCache`]); a later lane's refusal releases the earlier lanes
    /// and puts the origins back.
    pub fn adopt_lanes(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        end: usize,
        physical: &[u32],
    ) -> CapacityResult<Vec<MappedRow>> {
        self.check(seat)?;
        for lane in 0..self.lanes() {
            let region = self.region(seat, lane);
            let held = table.held(region)?;
            if held != 0 {
                return Err(CapacityRefusal::RegionHoldsBlocks { region, held });
            }
        }
        let blocks = end.div_ceil(self.block);
        let heads = self.image_heads(end);
        if physical.len() != self.image_blocks(end) {
            return Err(CapacityRefusal::PositionOutsideCache {
                position: physical.len(),
                positions: self.image_blocks(end),
            });
        }
        let mut rows = Vec::with_capacity(self.lanes());
        let mut at = 0;
        for (lane, head) in heads.iter().copied().enumerate() {
            let region = self.region(seat, lane);
            let count = blocks - head;
            let part = physical.get(at..at + count).unwrap_or_default();
            at += count;
            if let Some(origin) = self.origins.get_mut(region) {
                *origin = head;
            }
            match table.adopt(region, part) {
                Ok(row) => rows.push(row),
                Err(refusal) => {
                    for earlier in 0..=lane {
                        let region = self.region(seat, earlier);
                        if earlier < lane {
                            let _gone = table.release(region)?;
                        }
                        if let Some(origin) = self.origins.get_mut(region) {
                            *origin = 0;
                        }
                    }
                    return Err(refusal);
                }
            }
        }
        Ok(rows)
    }

    /// **How many of seat `seat`'s blocks the seat is the last holder of**, over every lane: what a cut of the seat to
    /// nothing would free (ABI 26 `get_prefix_holding`'s seat half). A ring's blocks below its origin are gone already.
    pub fn last_held(&self, table: &BlockTable, seat: usize) -> CapacityResult<usize> {
        self.check(seat)?;
        let mut held = 0;
        for lane in 0..self.lanes() {
            held += table.region_last_held(self.region(seat, lane))?;
        }
        Ok(held)
    }

    /// **The positions of seat `seat` no step may write**, from position zero: past every lane's frozen blocks, a lane's
    /// counted from its origin (a ring's frozen count is of the blocks it still holds). Zero for a seat with nothing
    /// frozen.
    pub fn frozen_end(&self, table: &BlockTable, seat: usize) -> CapacityResult<usize> {
        self.check(seat)?;
        let mut end = 0;
        for lane in 0..self.lanes() {
            let frozen = table.frozen_positions(self.region(seat, lane))?;
            if frozen > 0 {
                end = end.max(frozen + self.origin(seat, lane) * self.block);
            }
        }
        Ok(end)
    }

    /// **How far a seat's request is promised**, in positions from zero: its full lanes' promise, each counted from
    /// position zero (a full lane never drops); on a seat of rings alone, the farthest promise past a ring's head.
    /// Zero for a seat with no promise.
    pub fn promised_reach(&self, table: &BlockTable, seat: usize) -> CapacityResult<usize> {
        self.check(seat)?;
        let (mut full, mut rings) = (None, 0);
        for lane in 0..self.lanes() {
            let promised = table.promised(self.region(seat, lane))?;
            if self.window(lane).is_none() {
                full = Some(full.unwrap_or(0).max(promised * self.block));
            } else if promised > 0 {
                rings = rings.max((promised + self.origin(seat, lane)) * self.block);
            }
        }
        Ok(full.unwrap_or(rings))
    }

    /// **Cuts a seat to `position`** (a rewind, a next turn's shared prefix, an idle seat cut to a kept prefix): every
    /// lane keeps its blocks through `position` where the seat can stand there ([`Self::stands_at`]); otherwise the seat
    /// is released whole ([`Self::release`]), every lane, its promise kept (the request goes on), and its next step
    /// begins at position zero or at a prefix that holds its window, each lane's promise kept and the reach from zero
    /// asked on top where the pool gives it now (never a refusal for room). A frozen block a lane's cut would end inside is the table's refusal, with no lane cut. Answers
    /// what the cut did, the row of every lane it touched (in lane order, each to send where its bytes are `Some`, as
    /// `BlockTable::truncate_and_row` answers it) and the blocks that reached the free list. **A cut
    /// below the head a pending mark names** (a step at `position` reads from a tile below it) makes the seat's marks
    /// stale, so their commits drop nothing the cut seat still reads; a mark already committed lies at or below every
    /// head, and a cut the seat stands at reads from past it, so it raises nothing.
    pub fn rewind(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        position: usize,
    ) -> CapacityResult<(Rewound, Vec<MappedRow>, usize)> {
        self.check(seat)?;
        if !self.stands_at(seat, position) {
            // **a rewind keeps its request's promise** (only the blocks and heads go): the seat's request goes on, its next
            // step at position zero or at a prefix that holds its window, promised its reach again from heads at zero. A
            // release that cleared it left a seated request mapping against room no promise held, and one that kept each
            // lane's blocks kept a ring promised from its dropped head, short of its reach from zero
            let reach = self.promised_reach(table, seat)?;
            // **the blocks and heads go, each lane's promise stays, and the reach from zero is asked on top**: the ask
            // changes nothing where the pool cannot give it now (`BlockTable::reserve_together`), so the cut never
            // refuses for room and its rows are always sent; a ring promised short of that reach finds its missing
            // blocks as any step does (the step's ordinary `BUSY` while the pool drains), never the request's error
            let (rows, returned) = self.release_lanes(table, seat, false)?;
            if reach > 0 {
                let _short = self.reserve(table, seat, reach);
            }
            return Ok((Rewound::Released, rows, returned));
        }
        // a frozen block a cut ends inside is refused before any lane is cut
        if !position.is_multiple_of(self.block) {
            for lane in 0..self.lanes() {
                let region = self.region(seat, lane);
                let inside = self.lane_positions(seat, lane, position) / self.block;
                if inside < table.frozen_positions(region)?.div_ceil(self.block) {
                    return Err(CapacityRefusal::FrozenBlock {
                        region,
                        block: inside,
                    });
                }
            }
        }
        let mut rows = Vec::with_capacity(self.lanes());
        let mut returned = 0;
        for lane in 0..self.lanes() {
            let region = self.region(seat, lane);
            let (row, freed) =
                table.truncate_and_row(region, self.lane_positions(seat, lane, position))?;
            rows.push(row);
            returned += freed;
        }
        let below = (0..self.lanes()).any(|lane| {
            self.window(lane).is_some()
                && self.first_read(lane, position)
                    < self
                        .marked
                        .get(self.region(seat, lane))
                        .copied()
                        .unwrap_or(0)
        });
        if below {
            self.new_generation(seat);
        }
        // **a seat cut to nothing writes a prompt next**: its rings are promised for the prompt word again, as a release's
        // (the 31B on one 3090, 2026-12-07: an idle seat cut to position zero kept the decode word, so the next request's
        // promise was measured at the decode bound, held where its prompt never could, and its first prompt run waited
        // two seconds for a raise no drain would free, a 429 where the request is one the pool never fits); the reach is
        // asked again on top where the pool gives it now, never a refusal for room
        if position == 0
            && self
                .words
                .get(seat)
                .is_some_and(|word| *word != self.word_rows)
        {
            let reach = self.promised_reach(table, seat)?;
            let prompt = self.word_rows;
            if let Some(word) = self.words.get_mut(seat) {
                *word = prompt;
            }
            if reach > 0 {
                let _short = self.reserve(table, seat, reach);
            }
        }
        Ok((Rewound::Kept, rows, returned))
    }

    /// **Releases a seat whole**: every lane's blocks back (a block another holder has stays that holder's), every
    /// lane's promise and head cleared, and the seat's generation raised, so a mark its request took drops nothing of
    /// the next one's. Answers the row of every lane (in lane order, each to send where its bytes are `Some`) and the
    /// blocks that reached the free list.
    pub fn release(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
    ) -> CapacityResult<(Vec<MappedRow>, usize)> {
        self.release_lanes(table, seat, true)
    }

    /// [`Self::release`], each lane's promise cleared where `clear` says (a rewind's release keeps it).
    fn release_lanes(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        clear: bool,
    ) -> CapacityResult<(Vec<MappedRow>, usize)> {
        self.check(seat)?;
        self.new_generation(seat);
        // (a seat released writes a prompt next: its rings are promised for the prompt word again, whether its promise
        // is cleared here or asked again by a rewind; a cut that keeps the seat keeps its word with its promise)
        let prompt = self.word_rows;
        if let Some(word) = self.words.get_mut(seat) {
            *word = prompt;
        }
        let mut rows = Vec::with_capacity(self.lanes());
        let mut returned = 0;
        for lane in 0..self.lanes() {
            let region = self.region(seat, lane);
            if clear {
                table.reserve(region, 0)?;
            }
            let (row, freed) = table.truncate_and_row(region, 0)?;
            rows.push(row);
            returned += freed;
            if let Some(origin) = self.origins.get_mut(region) {
                *origin = 0;
            }
        }
        Ok((rows, returned))
    }

    /// **How many seats hold a promise**: a seat once, whatever its lanes (condition 2 of the series: nothing that
    /// counts seats sees `L` of them).
    #[must_use]
    pub fn promised_seats(&self, table: &BlockTable) -> usize {
        (0..self.seats())
            .filter(|seat| {
                (0..self.lanes())
                    .any(|lane| table.promised(self.region(*seat, lane)).unwrap_or(0) != 0)
            })
            .count()
    }
}

/// **A seat's promise on a pool backed on demand** (the dense engines' rule at a promise): `ask` promises the seat's lanes
/// and answers the shortfall `(wanted, room)`, `back` backs `blocks` more of the pool and answers whether the pool grew.
/// The table refuses a seat of several lanes by its first lane short, with that lane's own lack, so the pool is backed
/// and asked again at most `asks` times (a seat's lanes: once a lane; zero on a pool not backed on demand), stopping
/// where a backing adds no block. A refused promise never answers room for itself.
///
/// # Errors
///
/// `ask`'s or `back`'s.
pub fn promise_backed<E, X>(
    engine: &mut E,
    asks: usize,
    mut ask: impl FnMut(&mut E) -> Result<Option<(usize, usize)>, X>,
    mut back: impl FnMut(&mut E, usize) -> Result<bool, X>,
) -> Result<Option<(usize, usize)>, X> {
    let mut answer = ask(engine)?;
    let mut asked = 0;
    while let Some((wanted, room)) = answer
        && asked < asks
    {
        asked += 1;
        let grew = back(engine, wanted.saturating_sub(room))?;
        answer = ask(engine)?.map(|(wanted, room)| (wanted, room.min(wanted.saturating_sub(1))));
        if !grew {
            break;
        }
    }
    Ok(answer)
}

#[cfg(test)]
#[path = "seat_lanes_tests.rs"]
mod tests;
