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
use tenta_cache::kv_table::KvTable;
use tenta_cache::{BlockTable, CapacityRefusal, CapacityResult};

use crate::kv_rows::KvLanes;

/// **A seat's lanes over one block table** (see the module).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SeatLanes {
    /// One a lane: its window (`None`: full attention, never dropped).
    windows: Vec<Option<usize>>,
    /// Positions a block.
    block: usize,
    /// **`W`, the most rows of one seat written and not committed at once** (decision 4): the widest prompt word a seat
    /// is seated at, what the engine's passes and ring tables are cut for; zero for one lane.
    word_rows: usize,
    /// **The floor word** (the coordinator's ruling of 2026-12-08): the narrowest prompt word a seat is seated at, the
    /// one a seat holding blocks or a pool short of a wider promise takes; `word_rows` on a pool of one word.
    floor_rows: usize,
    /// **One a seat: the prompt word of its request** ([`Self::seat_word`]): fixed at its seating, raised only by a run of
    /// its own wider than it ([`Self::word_of_run`]), the floor again once the seat is released.
    prompt_words: Vec<usize>,
    /// One a region (`seat * L + lane`): the blocks its ring dropped.
    origins: Vec<usize>,
    /// One a seat: its request's generation, raised at every release (and at a cut below a pending mark's head), so a
    /// mark of an earlier request is refused.
    generations: Vec<u64>,
    /// One a region: the highest head a mark of the seat's generation names (zero for none).
    marked: Vec<usize>,
    /// **One a seat: the word its rings are promised for** (2026-12-07): its prompt word while its runs write a prompt,
    /// the decode word ([`Self::decode_word`]) once they are decode runs and its rings have dropped to that word's bound
    /// ([`Self::word_of_run`]); its prompt word again whenever the seat is released or cut to nothing (a cut that keeps
    /// positions keeps its word).
    words: Vec<usize>,
    /// **The wide word** (2026-12-08): the rows of a lone prompt's run of several words in one pass the device runs
    /// ([`Self::widen`]), past `word_rows`; zero for none. A seat is promised its rings for it only for such a run
    /// ([`Self::word_of_run`]), never at its cut, so the pool's figures are the prompt word's.
    wide_rows: usize,
    /// **One a seat: whether it leans on the pass scratch** (the coordinator's design of 2026-12-08): seated at a word past
    /// the floor ([`Self::seat_word`]) and writing its prompt, until its first decode run ([`Self::word_of_run`]) or its
    /// release; the pool-scoped region stays held while any seat leans ([`Self::wide_scratch_word`]).
    leans: Vec<bool>,
}

/// **What a run of one seat writes**, as the pass that maps it says it ([`SeatLanes::word_of_run`]). Its rows do not say it: a
/// prompt that starts behind a cached prefix off its chunk grid opens with a run as short as a decoder's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunKind {
    /// Rows of a prompt, however few.
    Prompt,
    /// A decode row, a verify run or a chained round's row: the seat's prompt is written.
    Decode,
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

/// **A table row's entries in `tiles` tiles a block** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): the
/// group's table holds `16 · tiles` positions a block, and a lane cut by key heads holds every position of a block, so its
/// programs read block `b`'s tile `k` at entry `tiles · b + k`, a pool row of the lane's width a position (its origin
/// `tiles` times the table's). Entry `b` of `row` (little-endian `u32` words) becomes `tiles · b + k` for `k` below
/// `tiles`, an unmapped entry (`u32::MAX`) unmapped in each. AMD's mirror and NVIDIA's step rows read this one rule.
#[must_use]
pub fn tiled_entries(row: &[u8], tiles: usize) -> Vec<u8> {
    let tiles = tiles.max(1);
    row.as_chunks::<4>()
        .0
        .iter()
        .flat_map(|word| {
            let entry = u32::from_le_bytes(*word);
            (0..tiles).flat_map(move |tile| {
                if entry == u32::MAX {
                    u32::MAX
                } else {
                    entry
                        .saturating_mul(tiles as u32)
                        .saturating_add(tile as u32)
                }
                .to_le_bytes()
            })
        })
        .collect()
}

/// **Which pool lanes are read through a tiled table** (ADR-0049 amendment of 2026-12-12, each kind by its own rule): in
/// a group whose table holds `16 · s` positions a block, a lane whose layers are cut by key heads (every position of a
/// block on the card, `s` tiles of sixteen rows, [`tiled_entries`]); `sliced` holds one word a layer, whether the shared
/// rule cuts it in sequence slices, and the answer is empty where no layer is sliced. AMD's and NVIDIA's ranks read this
/// one rule.
///
/// # Errors
///
/// A lane whose layers are cut unlike one another.
pub fn tiled_lanes(
    sliced: &[bool],
    rows: &crate::KvRows,
    lanes: &crate::KvLanes,
) -> Result<Vec<bool>, &'static str> {
    if !sliced.iter().any(|sliced| *sliced) {
        return Ok(Vec::new());
    }
    let mut tiled: Vec<Option<bool>> = vec![None; lanes.lanes().len()];
    for (layer, sliced) in sliced.iter().enumerate() {
        let Some((lane, _)) = rows.place(layer).and_then(|row| lanes.of_row(row.row)) else {
            continue;
        };
        let keys = !sliced;
        match tiled.get_mut(lane) {
            Some(slot @ None) => *slot = Some(keys),
            Some(Some(was)) if *was == keys => {}
            _ => return Err("a Gemma 4 pool lane whose layers are cut unlike one another"),
        }
    }
    Ok(tiled
        .into_iter()
        .map(|lane| lane.unwrap_or(false))
        .collect())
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
            block,
            word_rows: 0,
            floor_rows: 0,
            prompt_words: vec![0; seats],
            origins: vec![0; seats],
            generations: vec![0; seats],
            marked: vec![0; seats],
            wide_rows: 0,
            words: vec![0; seats],
            leans: vec![false; seats],
        }
    }

    /// **The lanes of `lanes` for `seats` seats**, each windowed lane's ring bound from `rows`, the most rows one seat
    /// writes and has not committed at once (decision 4): one word, every seat's. `None` for no lane, a zero block or a
    /// seat count whose regions pass `usize`.
    #[must_use]
    pub fn of(lanes: &KvLanes, block: usize, seats: usize, rows: usize) -> Option<Self> {
        let windows: Vec<Option<usize>> = lanes.lanes().iter().map(|lane| lane.window).collect();
        if windows.is_empty() || block == 0 {
            return None;
        }
        let ringed = windows.iter().any(Option::is_some);
        let regions = seats.checked_mul(windows.len())?;
        // (a pool with no ring is cut for no word: one lane of every row is `Self::one`)
        let word = if ringed { rows } else { 0 };
        Some(Self {
            windows,
            block,
            word_rows: word,
            floor_rows: word,
            prompt_words: vec![word; seats],
            origins: vec![0; regions],
            generations: vec![0; seats],
            marked: vec![0; regions],
            wide_rows: 0,
            words: vec![word; seats],
            leans: vec![false; seats],
        })
    }

    /// **The same lanes offering every seat a prompt word from `floor` to [`Self::word_rows`]** (the coordinator's ruling
    /// of 2026-12-08): every seat stands at the floor until it is seated wider ([`Self::seat_word`]). `None` for a floor
    /// of zero or past the widest word on a pool of rings, or for a pool already in use (a seat at another word); a pool
    /// with no ring is itself.
    #[must_use]
    pub fn offering(mut self, floor: usize) -> Option<Self> {
        if self.word_rows == 0 {
            return Some(self);
        }
        if floor == 0
            || floor > self.word_rows
            || self
                .prompt_words
                .iter()
                .any(|word| *word != self.floor_rows)
        {
            return None;
        }
        self.floor_rows = floor;
        self.prompt_words.fill(floor);
        self.words.fill(floor);
        Some(self)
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
            block,
            word_rows: rows,
            floor_rows: rows,
            prompt_words: vec![rows; seats],
            origins: vec![0; regions],
            generations: vec![0; seats],
            marked: vec![0; regions],
            wide_rows: 0,
            words: vec![rows; seats],
            leans: vec![false; seats],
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
    /// bound over the seat's prompt word ([`Self::prompt_word`]) while the seat writes a prompt, the wide word's for a
    /// lone prompt's wide run ([`Self::widen`]), the decode bound ([`Self::decode_ring`]) once it decodes; zero for a
    /// full lane.
    fn seat_ring(&self, seat: usize, lane: usize) -> usize {
        let Some(window) = self.window(lane) else {
            return 0;
        };
        let prompt = self.prompt_word(seat);
        self.words
            .get(seat)
            .map_or(ring_blocks(window, prompt, self.block), |&word| {
                self.ring_of_word(window, word, prompt)
            })
    }

    /// **A ring's bound at `window` for a seat at prompt word `prompt` promised for `word`**: the decode bound below its
    /// prompt word, the wide word's bound past it (a lone prompt's run of several words, [`Self::widen`]), its prompt
    /// word's bound at it.
    fn ring_of_word(&self, window: usize, word: usize, prompt: usize) -> usize {
        if (1..prompt).contains(&word) {
            self.decode_ring(window, prompt)
        } else {
            ring_blocks(window, word.max(prompt), self.block)
        }
    }

    /// **A decoding seat's ring bound at `window`**: the ring's blocks over two decode words. A decode, verify or chained
    /// run marks at its own first row (`next_pass_first`), so once it commits its ring still holds every row it wrote,
    /// and the next run (another verify block, or a chain) writes up to a decode word past them before its own drop;
    /// never past the bound of the seat's prompt word `prompt`.
    fn decode_ring(&self, window: usize, prompt: usize) -> usize {
        let rows = 2 * self.decode_word();
        ring_blocks(
            window,
            if rows < prompt { rows } else { prompt },
            self.block,
        )
    }

    /// **The decode word**: the rows a seat's ring grows by between drops once its runs are decode runs, a chain's
    /// ([`crate::RING_CHAIN`]: a decode row, a verify run and a chained round each write at most that many before a
    /// drop), never past the floor word, so it lies under every seat's prompt word.
    #[must_use]
    pub const fn decode_word(&self) -> usize {
        if crate::RING_CHAIN < self.floor_rows {
            crate::RING_CHAIN
        } else {
            self.floor_rows
        }
    }

    /// **The floor word** (the coordinator's ruling of 2026-12-08): the narrowest prompt word a seat is seated at, the
    /// word of a seat that holds blocks when it is seated, of a seat released, and of a request the pool cannot promise a
    /// wider one; [`Self::word_rows`] on a pool of one word. Zero for one lane.
    #[must_use]
    pub const fn floor_rows(&self) -> usize {
        self.floor_rows
    }

    /// **Seat `seat`'s prompt word**: the rows of its request's prompt chunks, its rings' bound while it writes a prompt
    /// ([`Self::seat_word`]); the floor for a seat outside the pool.
    #[must_use]
    pub fn prompt_word(&self, seat: usize) -> usize {
        self.prompt_words
            .get(seat)
            .copied()
            .unwrap_or(self.floor_rows)
    }

    /// **The prompt words the pool offers a seat, widest first**: [`Self::word_rows`], the words of
    /// [`crate::RING_PROMPT_WORDS`] between it and the floor, and the floor. One word on a pool of one word; none on a
    /// pool with no ring.
    #[must_use]
    pub fn offered_words(&self) -> Vec<usize> {
        if self.word_rows == 0 {
            return Vec::new();
        }
        let mut words = vec![self.word_rows];
        words.extend(
            crate::RING_PROMPT_WORDS
                .into_iter()
                .filter(|word| (self.floor_rows + 1..self.word_rows).contains(word)),
        );
        if self.floor_rows < self.word_rows {
            words.push(self.floor_rows);
        }
        words
    }

    /// **The prompt words seat `seat` may be seated at now, widest first** ([`seat_at_the_widest_word`]'s list): every
    /// offered word for a seat that holds no promise and no block (a request starting from position zero); the floor
    /// alone for one that holds blocks and no promise (a warm context a request continues: its chunks begin off the wider
    /// words' grid, and its idle rings hold no more than their window, under the floor's bound); none for a seat whose
    /// request holds a promise, which keeps its word.
    pub fn seating_words(&self, table: &BlockTable, seat: usize) -> CapacityResult<Vec<usize>> {
        self.check(seat)?;
        if self.word_rows == 0 {
            return Ok(Vec::new());
        }
        let mut promised = false;
        let mut held = false;
        for lane in 0..self.lanes() {
            let region = self.region(seat, lane);
            promised |= table.promised(region)? > 0;
            held |= table.held(region)? > 0;
        }
        Ok(match (promised, held) {
            (true, _) => Vec::new(),
            (false, true) => vec![self.floor_rows],
            (false, false) => self.offered_words(),
        })
    }

    /// **Seats seat `seat`'s request at prompt word `word`** (the coordinator's ruling of 2026-12-08): its rings are
    /// promised for that word from its next promise ([`Self::reserve`]), and its prompt runs are cut to it. Answers whether
    /// it did: a word not among the seat's seating words ([`Self::seating_words`]) changes nothing.
    pub fn seat_word(
        &mut self,
        table: &BlockTable,
        seat: usize,
        word: usize,
    ) -> CapacityResult<bool> {
        if !self.seating_words(table, seat)?.contains(&word) {
            return Ok(false);
        }
        if let Some(slot) = self.prompt_words.get_mut(seat) {
            *slot = word;
        }
        if let Some(slot) = self.words.get_mut(seat) {
            *slot = word;
        }
        if let Some(lean) = self.leans.get_mut(seat) {
            *lean = word > self.floor_rows;
        }
        Ok(true)
    }

    /// **Whether seat `seat` leans on the pass scratch** (seated past the floor and writing its prompt).
    #[must_use]
    pub fn leans(&self, seat: usize) -> bool {
        self.leans.get(seat).copied().unwrap_or(false)
    }

    /// **The word the pass scratch is held for**: the widest prompt word of a seat that leans on it, `None` where no seat
    /// does (the region then goes back, kept as the one spare).
    #[must_use]
    pub fn wide_scratch_word(&self) -> Option<usize> {
        self.leans
            .iter()
            .enumerate()
            .filter(|(_, lean)| **lean)
            .map(|(seat, _)| self.prompt_word(seat))
            .max()
    }

    /// **No seat leans on the pass scratch any more** (a room road took the region between passes): the seats that leant
    /// run their remaining chunks at the floor's passes, the same bits, and their words stand.
    pub fn end_leans(&mut self) {
        self.leans.fill(false);
    }

    /// **The prompt word a prompt run of `rows` rows of a seat at prompt word `prompt` is promised for**: its own word
    /// where the run fits it, else the narrowest offered word that holds the run (a request seated again with a chunk
    /// already cut wider, as a swap's return), at most [`Self::word_rows`].
    fn run_word(&self, prompt: usize, rows: usize) -> usize {
        if rows <= prompt {
            return prompt;
        }
        self.offered_words()
            .into_iter()
            .rev()
            .find(|word| *word >= rows)
            .unwrap_or(self.word_rows)
    }

    /// **A run of `rows` rows of `seat` is about to be mapped, a prompt's or a decoder's (`kind`): its rings are promised for
    /// its word** (2026-12-07, the 32-client note's lever). A seat's rings are cut for its prompt word (decision 4: 81 blocks
    /// of a window of 1,024 at a word of 256), but a decoding seat's ring holds at most the decode bound
    /// ([`Self::decode_ring`], 67: a run marks at its own first row, so the ring holds two decode words past the window) once
    /// its head dropped, so the rest of the promise was dead room no other seat could be promised: about 14 % of a Gemma 4
    /// 31B seat. A decode run (at most [`Self::decode_word`] rows) lowers the promise once every ring of the seat holds no
    /// more than the decode bound (its head dropped there: a ring above it would ask a new block past its promise before its
    /// next drop); a prompt run of a seat promised for the decode word asks its prompt word's promise back first, and a
    /// prompt run wider than its prompt word raises that word to the run's ([`Self::run_word`]), the table's refusal (`BUSY`,
    /// the pool short) leaving the seat's words as they were. **A prompt run of at most [`Self::decode_word`] rows leaves the
    /// promise as it stands**, whichever word it is for: every word holds such a run, and room given away in the middle of a
    /// prompt is not there for its next chunk. A lowering refused (it asks no new block) leaves the promise. Nothing on a
    /// pool with no ring.
    ///
    /// # Errors
    ///
    /// The table's refusal of a raised promise.
    pub fn word_of_run(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        rows: usize,
        kind: RunKind,
    ) -> CapacityResult<()> {
        self.check(seat)?;
        let decode = self.decode_word();
        match kind {
            RunKind::Prompt if rows <= decode => return Ok(()),
            RunKind::Prompt => {}
            // (the seat's prompt is written, so it leans on the pass scratch no more)
            RunKind::Decode => {
                if let Some(lean) = self.leans.get_mut(seat) {
                    *lean = false;
                }
            }
        }
        let Some(word) = self.words.get(seat).copied() else {
            return Ok(());
        };
        if self.word_rows == 0 {
            return Ok(());
        }
        let prompt = self.prompt_word(seat);
        let target = if rows <= decode {
            decode
        } else if rows > self.word_rows && rows <= self.wide_rows {
            // (a lone prompt's run of several words in one pass: its rings promised for the wide word)
            self.wide_rows
        } else {
            self.run_word(prompt, rows)
        };
        if target == word {
            return Ok(());
        }
        if target < word {
            // (only once every ring dropped to the lower word's bound)
            for lane in 0..self.lanes() {
                if let Some(window) = self.window(lane)
                    && table.held(self.region(seat, lane))?
                        > self.ring_of_word(window, target, prompt)
                {
                    return Ok(());
                }
            }
        }
        // (a wide run raises the rings' word past the seat's prompt word for that run alone: the seat keeps its prompt
        // word, and its next run lowers the rings back once their heads allow)
        let prompt = if target > self.word_rows {
            prompt
        } else {
            target.max(prompt).min(self.word_rows)
        };
        self.word_again(table, seat, target, prompt)
            .or_else(|refusal| if target < word { Ok(()) } else { Err(refusal) })
    }

    /// **Seat `seat`'s words set to `word` and its prompt word to `prompt`, its promise asked again for them**: a refusal
    /// (the pool short of a raised promise) puts both words back, the promise untouched.
    fn word_again(
        &mut self,
        table: &mut BlockTable,
        seat: usize,
        word: usize,
        prompt: usize,
    ) -> CapacityResult<()> {
        let before = (
            self.words.get(seat).copied().unwrap_or(0),
            self.prompt_word(seat),
        );
        let reach = self.promised_reach(table, seat)?;
        let set = |lanes: &mut Self, (word, prompt): (usize, usize)| {
            if let Some(slot) = lanes.words.get_mut(seat) {
                *slot = word;
            }
            if let Some(slot) = lanes.prompt_words.get_mut(seat) {
                *slot = prompt;
            }
        };
        set(self, (word, prompt));
        if reach == 0 {
            return Ok(());
        }
        self.reserve(table, seat, reach)
            .inspect_err(|_| set(self, before))
    }

    /// **One pass's runs `(seat, rows, kind)` are about to be mapped: each seat's rings are promised for its word**
    /// ([`Self::word_of_run`]), as one: the raises are asked first and a refused one puts the seats this pass raised back
    /// to their words (each held no more than its earlier promise when it was raised, and nothing was mapped since), so a
    /// refusal leaves every seat's words and promise as they were; the lowerings, never refused, follow.
    ///
    /// # Errors
    ///
    /// The table's refusal of a raised promise.
    pub fn words_of_runs(
        &mut self,
        table: &mut BlockTable,
        runs: &[(usize, usize, RunKind)],
    ) -> CapacityResult<()> {
        let decode = self.decode_word();
        let mut raised = Vec::new();
        let raises = runs.iter().filter(|&&(_, rows, _)| rows > decode);
        let rest = runs.iter().filter(|&&(_, rows, _)| rows <= decode);
        for &(seat, rows, kind) in raises.chain(rest) {
            let before = (self.words.get(seat).copied(), self.prompt_word(seat));
            if let Err(refusal) = self.word_of_run(table, seat, rows, kind) {
                for &(seat, (word, prompt)) in raised.iter().rev() {
                    self.word_again(table, seat, word, prompt)?;
                }
                return Err(refusal);
            }
            if rows > decode
                && let (Some(word), prompt) = before
                && (self.words.get(seat).copied(), self.prompt_word(seat)) != (Some(word), prompt)
            {
                raised.push((seat, (word, prompt)));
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
        table.reserve_together(&promises)?;
        // **each ring says the head blocks it still drops under the promise**: the blocks of the seat's reach past the
        // block its row ends at (`BlockTable::note_ring_advance`), what a block it holds beside a published prefix costs
        for lane in (0..self.lanes()).filter(|&lane| self.window(lane).is_some()) {
            let region = self.region(seat, lane);
            let end = self.origin(seat, lane) + table.held(region)?;
            table.note_ring_advance(region, positions.div_ceil(self.block).saturating_sub(end))?;
        }
        Ok(())
    }

    /// **The positions a block of the table holds** (the block the lanes were cut with): sixteen, or a sliced group's
    /// `16 · s` (ADR-0049 amendment of 2026-12-12).
    #[must_use]
    pub const fn block_positions(&self) -> usize {
        self.block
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

    /// **Whether a pass over `rows` (each a seat, the position its rows begin at and the position they reach) may be
    /// refused for room on `table`'s card**: never without a store, whose mappings the host's promise holds; with one,
    /// where the write's word has something to do for a lane (a block from its rows' first position on lies below the
    /// card or is leaving it) or where the blocks the lanes still lack pass the card's free blocks any of them may map now.
    /// **Each lane by its own region and its own first position** ([`Self::lane_regions`], as the room road reads them;
    /// one lane: the seat from zero): a Gemma 4 seat's first region is a sliding lane's ring, which holds its window
    /// alone, and read as the seat from position zero it lacked every block of the prompt, so beside a cached prefix's
    /// blocks each step of a 63K request was refused its chain and ran unchained, 3 to 6 % slower than with the cache off
    /// (AMD, 2026-12-09). A table it cannot read answers that the pass may be refused.
    #[must_use]
    pub fn pass_takes_room(&self, table: &KvTable, rows: &[(usize, usize, usize)]) -> bool {
        if !table.has_store() {
            return false;
        }
        let mut blocks = 0_usize;
        let mut room = usize::MAX;
        for &(seat, base, reach) in rows {
            if self.check(seat).is_err() {
                return true;
            }
            for (region, first) in self.lane_regions(seat) {
                let (base, reach) = (base.saturating_sub(first), reach.saturating_sub(first));
                let (Ok(held), Ok(free)) = (table.held(region), table.mapping_room(region)) else {
                    return true;
                };
                // (the write's word's own first reading: nothing below the card from the base on is nothing for it to
                // cut or fill)
                match table.writes_below_the_card(region, base) {
                    Ok(writes) if writes == tenta_cache::WritesBelow::default() => {}
                    _ => return true,
                }
                blocks = blocks.saturating_add(reach.div_ceil(self.block).saturating_sub(held));
                room = room.min(free);
            }
        }
        blocks > room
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
                .is_some_and(|word| *word != self.prompt_word(seat))
        {
            let reach = self.promised_reach(table, seat)?;
            let prompt = self.prompt_word(seat);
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
        // (a seat released writes a prompt next: its rings are promised for its prompt word again where a rewind asks its
        // promise again, the request going on at its word, and for the floor where the release clears it, the next
        // request seated anew; a cut that keeps the seat keeps its word with its promise)
        if clear && let Some(word) = self.prompt_words.get_mut(seat) {
            *word = self.floor_rows;
        }
        if clear && let Some(lean) = self.leans.get_mut(seat) {
            *lean = false;
        }
        let prompt = self.prompt_word(seat);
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
/// The table names a seat of several lanes its whole lack from the refused lane's room (`BlockTable::reserve_together`),
/// and a lane promised from another room (a full lane past the card) answers its own at a later ask, so the pool is
/// backed and asked again at most `asks` times (a seat's lanes; zero on a pool not backed on demand), stopping where a
/// backing adds no block. A refused promise never answers room for itself.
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

/// **A request seated at the widest prompt word whose promise the pool gives now** (the coordinator's ruling of
/// 2026-12-08): `words` are the seat's seating words, widest first ([`SeatLanes::seating_words`]); each but the last is
/// tried by `seat` (seats the request at the word, [`SeatLanes::seat_word`]) and `fits` (asks its promise with no give:
/// `true` granted, `false` refused with nothing promised), and the first granted is the seat's word. Otherwise the request
/// is seated at the last, the floor, whose promise the caller asks by its whole road (gives, waits and refusals are the
/// floor's alone), and `None` is answered. A function of the request's own reach and the pool's room at its seating,
/// never of a batch or a caller. Nothing for no words.
///
/// # Errors
///
/// `seat`'s or `fits`'.
pub fn seat_at_the_widest_word<E, X>(
    engine: &mut E,
    words: &[usize],
    mut seat: impl FnMut(&mut E, usize) -> Result<(), X>,
    mut fits: impl FnMut(&mut E) -> Result<bool, X>,
) -> Result<Option<usize>, X> {
    let Some((&floor, wider)) = words.split_last() else {
        return Ok(None);
    };
    for &word in wider {
        seat(engine, word)?;
        if fits(engine)? {
            return Ok(Some(word));
        }
    }
    seat(engine, floor)?;
    Ok(None)
}

#[cfg(test)]
#[path = "seat_lanes_tests.rs"]
mod tests;
