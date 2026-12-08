// =============================================================================
// File: lane_rings.rs
// Description: An engine's side of the sliding-window ring every backend runs the same way (ADR-0069 amendment of 2026-12-05, decisions 2 to 9): the prompt word a ring is cut for, where a pass's mark stands, the marks of the passes on the card (taken at a submit, committed once nothing in flight reads below them, the chain broken once a block), the fault a failed drop leaves, a pool asked in positions as lane positions, and an image's lanes and blocks. Moved from AMD's Gemma 4 program.
// Example: let marks = RingMarks::take(&mut pool.lanes, runs); rings.commit(&mut pool.lanes, table, marks)?; block_table_bytes(seats, lanes, window, 16)?
// =============================================================================

//! **The ring's bookkeeping is the engine's, its arithmetic is [`SeatLanes`]'.** A backend whose pool has windowed
//! lanes takes a pass's marks as it puts the pass to the card ([`RingMarks::take`]), commits them once no pass in flight
//! reads below them ([`RingMarks::commit`]) and sends each row the commit moved to its card's table; a chained pass's
//! marks wait with it ([`RingMarks::submitted`], [`RingMarks::completed`]) and a seat breaks its chain once a block
//! ([`RingMarks::chain_refused`]). A drop that fails after its pass's effect is the engine's fault
//! ([`RingMarks::fault_with`]): every later step is refused by name, since the card's rows may no longer be the host's.
//! On a pool of one lane every call is empty, so such a pool runs as it did.

use std::collections::VecDeque;
use std::io;

use tenta_cache::capacity::MappedRow;
use tenta_cache::{BlockTable, CacheGeometry};
use tenta_placement_host::KvPoolSize;

use crate::kv_rows::KvLanes;
use crate::seat_lanes::{LaneMark, SeatLanes};

/// **The chained steps a seat with a ring runs before its chain is drained** (`C` of the amendment's decision 4: one
/// block): a head drops only at a commit with no chained pass in flight, so a ring grows by at most `C` rows between
/// drops, whatever the length of the response.
pub const RING_CHAIN: usize = 16;

/// **The prompt words a pool of ring lanes may be cut for**, widest first (ADR-0069 amendment of 2026-12-05, decision 4: a
/// ring is bounded by its window and the word `W`, the rows of one seat's prompt pass): the widest pass of 1,024 rows and
/// its halves down to the cut grid of 256 rows, each held to the widest's bits by a permanent card test (NVIDIA's
/// `gemma4_step::a_rows_bits_and_the_pool_do_not_depend_on_the_prompt_word`). A narrower word costs the prompt its rate
/// (each pass reads every weight) and gives the pool back each ring's word. Every word is a multiple of the narrowest,
/// so a chunk end of a seat at any word lies on every seat's grid.
pub const RING_PROMPT_WORDS: [usize; 3] = [1_024, 512, 256];

/// **The refusal of a ring pool whose prompt word is not one piece of a pass** (decision 4): `W` is the policy's prompt
/// chunk, the rows of one seat's word the host cuts (a mixed pass's riders are other seats); a ring is cut for it, so it
/// lies between a chain's rows and the widest pass the engine's programs run.
pub const RING_WORD_REFUSED: &str = "a Gemma 4 pool of ring lanes is cut for a prompt word of one seat \
     from a chain's rows to one pass's (ADR-0069 amendment of 2026-12-05, decision 4)";

/// **`W` of a pool of `lanes` lanes cut for the host's prompt word of `word_rows` rows** (decision 4): the word itself
/// where it lies from [`RING_CHAIN`] rows to `widest`, the rows of the engine's widest pass ([`RING_WORD_REFUSED`]
/// otherwise); one lane holds no ring and takes any word.
///
/// # Errors
///
/// A ring pool's word outside those bounds.
pub fn ring_word_rows(lanes: usize, word_rows: usize, widest: usize) -> io::Result<usize> {
    if lanes > 1 && !(RING_CHAIN..=widest).contains(&word_rows) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("{RING_WORD_REFUSED}: {word_rows} rows"),
        ));
    }
    Ok(word_rows)
}

/// **Where a run's mark stands** (decision 3: the first row of the pass after it that may read the seat): a prompt
/// piece of several rows whose rows are not every one read is followed at its end, since no road gives a written prompt
/// piece back; a verify run (`every_row_read`) may be rolled back to its own first row; a decode row (one row, chained or
/// not) stays at its own row, since a chained round settled into staging may be given up and its position stepped again
/// (the one row `R` counts in `C`). A mark at a prompt piece's own first row held its ring a whole piece past the window,
/// past `R`.
#[must_use]
pub const fn next_pass_first(first: usize, rows: usize, every_row_read: bool) -> usize {
    if rows > 1 && !every_row_read {
        first + rows
    } else {
        first
    }
}

/// **A pool asked in positions, as lane positions** (decision 2): the host prices a position at every row, and a block
/// of a pool of `lanes` lanes holds one lane's rows (a lane is `g` rows, every lane as wide, so a whole position is
/// `lanes` lane positions); the same bytes are `lanes` times the positions. A fit reads its blocks from the card at the
/// lane's own size, and a whole pool is every region's blocks: both as asked. One lane is the pool as asked. **At most
/// `most` lane positions** (the blocks the table and the programs can address): a lane's block holds a third of E2B's
/// rows, so the bytes the host priced a pool of one lane by are three times its blocks, and a default start's 26 GB was
/// 270,333 blocks against the table's 131,072 and refused the load; the bytes past them are memory no claim can reach,
/// as a declared pool's are.
///
/// # Errors
///
/// A figure past the address space.
pub fn lane_pool(pool: KvPoolSize, lanes: usize, most: usize) -> io::Result<KvPoolSize> {
    match pool {
        KvPoolSize::Positions(positions) => positions
            .checked_mul(lanes.max(1))
            .map(|positions| KvPoolSize::Positions(positions.min(most)))
            .ok_or_else(|| {
                io::Error::other("a Gemma 4 pool's lane positions past the address space")
            }),
        other => Ok(other),
    }
}

/// **The bytes of a lane-laid pool's block table** for `seats` seats of `lanes` lanes over a window of `window`
/// positions in blocks of `block` (ADR-0069 amendment of 2026-12-05, decision 8): a row a lane of a seat, the window's
/// blocks and the slack entry a row, four bytes an entry (the bytes `BlockTable::to_le_bytes` answers for the seats'
/// lane regions). One lane is the seats' own table. Moved from AMD's Gemma 4 program, priced alike by every backend.
///
/// # Errors
///
/// A window or block the geometry refuses, or a figure past the address space.
pub fn block_table_bytes(
    seats: usize,
    lanes: usize,
    window: usize,
    block: usize,
) -> io::Result<u64> {
    let blocks = window.div_ceil(block.max(1)).max(1);
    let geometry = blocks
        .checked_mul(block)
        .ok_or_else(|| io::Error::other("a block table's window past the address space"))
        .and_then(|positions| {
            CacheGeometry::new(positions, seats.max(1), 1, block).map_err(io::Error::other)
        })?;
    let entries = geometry.blocks() + BlockTable::SLACK_ENTRIES;
    seats
        .max(1)
        .checked_mul(lanes)
        .and_then(|rows| rows.checked_mul(entries))
        .and_then(|entries| entries.checked_mul(4))
        .map(|bytes| bytes as u64)
        .ok_or_else(|| io::Error::other("a block table past the address space"))
}

/// **The lanes of a pool as an image's header names them** (ADR-0013 amendment of 2026-12-05): one a lane, its window
/// (zero for full attention), its first layer row and its rows; none for a pool of one lane, whose header is what it
/// was.
///
/// # Errors
///
/// A figure past a header's word.
pub fn image_lanes_of(lanes: &KvLanes) -> io::Result<Vec<(u32, u32, u32)>> {
    if lanes.lanes().len() == 1 {
        return Ok(Vec::new());
    }
    let word = |value: usize| {
        u32::try_from(value).map_err(|_| io::Error::other("a lane's figure past an image's word"))
    };
    lanes
        .lanes()
        .iter()
        .map(|lane| {
            Ok((
                word(lane.window.unwrap_or(0))?,
                word(lane.rows.first().copied().unwrap_or(0))?,
                word(lane.rows.len())?,
            ))
        })
        .collect()
}

/// **The blocks an image of a seat standing at `positions` holds** (ADR-0013 amendment of 2026-12-05, ring images): over
/// ring lanes every lane's blocks from its head through the block `positions` ends in ([`SeatLanes::image_blocks`]),
/// since a ring seat is parked at an exact position; over one lane a prefix is a whole number of blocks, as before.
///
/// # Errors
///
/// No positions, or a pool of one lane asked off its block grid.
pub fn image_blocks_of(lanes: &SeatLanes, positions: usize) -> io::Result<usize> {
    let block = lanes.block();
    if positions == 0 || (lanes.lanes() == 1 && !positions.is_multiple_of(block)) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a prefix is a whole number of the cache's own blocks",
        ));
    }
    Ok(if lanes.lanes() > 1 {
        lanes.image_blocks(positions)
    } else {
        positions / block
    })
}

/// **An engine's marks of its ring passes** (see the module): the chained passes' marks on the card, oldest first, each
/// taken at its pass's submit (a mark is its request's: a seat released or cut below it meanwhile makes it stale); one a
/// seat, its chained passes since its rings last dropped; and the first drop that failed after its pass's effect.
#[derive(Debug, Default)]
pub struct RingMarks {
    chained: VecDeque<Vec<LaneMark>>,
    since_drop: Vec<usize>,
    fault: Option<String>,
}

impl RingMarks {
    /// The marks of an engine of `seats` seats, none taken.
    #[must_use]
    pub fn new(seats: usize) -> Self {
        Self {
            chained: VecDeque::new(),
            since_drop: vec![0; seats],
            fault: None,
        }
    }

    /// **The marks of a pass's runs `(seat, next)`**, `next` the first row of the pass after it ([`next_pass_first`]; no
    /// pass after it reads below the tile of that row less the window), taken as the pass is put to the card; none on a
    /// pool of one lane.
    pub fn take(
        lanes: &mut SeatLanes,
        runs: impl Iterator<Item = (usize, usize)>,
    ) -> Vec<LaneMark> {
        if lanes.lanes() == 1 {
            return Vec::new();
        }
        runs.map(|(seat, first)| lanes.mark(seat, first, first))
            .collect()
    }

    /// **The fault a drop left**: every later step is refused by name, before any effect.
    #[must_use]
    pub fn fault(&self) -> Option<&str> {
        self.fault.as_deref()
    }

    /// **Keeps the first fault**: a drop, or the sending of a row it moved, failed after its pass's effect.
    pub fn fault_with(&mut self, error: &io::Error) {
        self.fault.get_or_insert_with(|| error.to_string());
    }

    /// **Whether a chained pass over `seats` must wait for its chain to drain** (decision 4's `C`): a seat with a ring
    /// that has run [`RING_CHAIN`] chained passes since its rings last dropped; never on a pool of one lane.
    #[must_use]
    pub fn chain_refused(&self, lanes: &SeatLanes, mut seats: impl Iterator<Item = usize>) -> bool {
        lanes.lanes() > 1
            && seats.any(|seat| {
                self.since_drop
                    .get(seat)
                    .is_some_and(|count| *count >= RING_CHAIN)
            })
    }

    /// **A chained pass over `seats` is on the card with its `marks`**, kept with it until the chain drains.
    pub fn submitted(&mut self, marks: Vec<LaneMark>, seats: impl Iterator<Item = usize>) {
        self.chained.push_back(marks);
        for seat in seats {
            if let Some(count) = self.since_drop.get_mut(seat) {
                *count += 1;
            }
        }
    }

    /// **The oldest chained pass completed** (`completed`) or did not: a pass that did not complete commits nothing, and
    /// its marks go with it. Once the chain has `drained`, the marks of the passes it ran are answered to commit (none
    /// where this one did not complete); before that, none.
    pub fn completed(&mut self, completed: bool, drained: bool) -> Vec<LaneMark> {
        if !completed {
            let _ = self.chained.pop_front();
        }
        if !drained {
            return Vec::new();
        }
        let marks: Vec<LaneMark> = self.chained.drain(..).flatten().collect();
        if completed { marks } else { Vec::new() }
    }

    /// **Forgets `seat`'s chain count**: its request ended (a release) or its rings start again at position zero (a
    /// restart), and the count bounds how far the rings of the request that owns them grow between drops, which a
    /// released or restarted seat's rings no longer hold anything of. Without it, a request that ran [`RING_CHAIN`]
    /// chained passes that never drained (failed or abandoned) left the seat's next request refused by
    /// [`Self::chain_refused`] until a plain step committed. The passes still on the card keep their marks in the chain,
    /// answered by [`Self::completed`] as before: a mark taken before a release, or before a cut below its head, is stale
    /// and drops nothing, and [`SeatLanes::commit_marks`] refuses nothing for it, so committing it beside the next
    /// request's marks moves none of that request's rings.
    pub fn forget(&mut self, seat: usize) {
        if let Some(count) = self.since_drop.get_mut(seat) {
            *count = 0;
        }
    }

    /// **The chained passes whose marks wait on the card.**
    #[must_use]
    pub fn chained(&self) -> usize {
        self.chained.len()
    }

    /// **Drops the rings of passes that ran to their `marks`** ([`SeatLanes::commit_marks`]: a stale mark drops nothing
    /// and refuses nothing) and answers the rows the drops moved, each to be sent to the card's table before any pass
    /// reads the lane at its new origin. Called only where no pass in flight reads a row a drop moves, and after the
    /// passes' effects; each mark's seat starts its chain count again. The caller keeps a failure here, or in sending a
    /// row, as the engine's fault ([`Self::fault_with`]), never as the passes' answers.
    ///
    /// # Errors
    ///
    /// The table's refusal of a drop.
    pub fn commit(
        &mut self,
        lanes: &mut SeatLanes,
        table: &mut BlockTable,
        marks: Vec<LaneMark>,
    ) -> io::Result<Vec<MappedRow>> {
        if marks.is_empty() {
            return Ok(Vec::new());
        }
        for mark in &marks {
            if let Some(count) = self.since_drop.get_mut(mark.seat()) {
                *count = 0;
            }
        }
        lanes
            .commit_marks(table, marks)
            .map(|(rows, _freed)| rows)
            .map_err(io::Error::other)
    }
}

#[cfg(test)]
#[path = "lane_rings_tests.rs"]
mod tests;
