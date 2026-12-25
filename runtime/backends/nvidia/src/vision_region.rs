// =============================================================================
// File: vision_region.rs
// Description: What every vision tower on NVIDIA has, whatever its graph: its seats, the pool of image rows they share, a
//              window's admission and its walk through the graph's blocks, and the reading of a seat's rows.
// Example: let mut engine = NvidiaVisionEngine::cut_of(&card, frame, (seats, blocks), |fill| Graph::cut(&card, fill))?;
// =============================================================================

//! **The region** is a pool of blocks of 16 rows (`projection` half-precision values a row) shared by every seat; a seat's
//! windows' rows are laid end to end in the blocks its table names (the seat pool maps them as the windows arrive and
//! takes them back at `drop_cross`), so a seat holds what its images need and nothing is allocated while a window is encoded.
//!
//! **A graph** ([`TowerGraph`]) has its weights and the buffers of its largest window. It runs a window as a start, its
//! blocks and a landing; between two of them it holds nothing but those buffers. So a window may stop at a block's end and
//! go on later ([`TowerWalk`]), with any other work on the card in between.

use std::sync::Arc;
use std::time::Duration;

use tenta_schedule::image_rows::{ImageWindowRefusal, WindowBounds};
use tenta_schedule::tower_walk::{TowerSegment, TowerWalk};

use crate::driver::{Card, DeviceBuffer, Stream};
use crate::engine::held::{self, HeldKind};
use crate::engine::{EngineError, fail};
use crate::weight_fill::{EngineCut, WeightFill};

type R<T> = Result<T, EngineError>;

/// The spatial merge: a merged row is a `PATCH_MERGE x PATCH_MERGE` group of patches.
pub(crate) const PATCH_MERGE: usize = 2;
/// The rows one block of the region pool holds (the pool block of the seat pool: 16 positions).
pub const REGION_BLOCK_ROWS: usize = 16;

/// **What a tower takes and leaves.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TowerFrame {
    /// Values of one patch vector.
    pub patch_values: usize,
    /// The width of an image row, the text model's hidden width.
    pub projection: usize,
    /// The most patches of a window, and the most a side of one.
    pub max_patches: usize,
    pub max_side: usize,
    /// The most rows one window leaves, and the most a seat's region may hold over all its windows.
    pub most_rows: usize,
    pub seat_rows: usize,
    /// Whether a row of its own stands between two lines of merged rows.
    pub breaks: bool,
}

impl TowerFrame {
    /// What bounds the tower's windows, the rule every backend asks.
    const fn bounds(&self) -> WindowBounds {
        WindowBounds {
            patches: self.max_patches,
            side: Some(self.max_side),
            seat_rows: self.seat_rows,
            breaks: self.breaks,
        }
    }

    /// The rows a window of `grid` patches (across, down) leaves.
    #[must_use]
    pub const fn rows_of(&self, [across, down]: [usize; 2]) -> usize {
        let (across, down) = (across / PATCH_MERGE, down / PATCH_MERGE);
        across * down
            + if self.breaks {
                down.saturating_sub(1)
            } else {
                0
            }
    }

    /// The bytes one block of the region pool takes: [`REGION_BLOCK_ROWS`] rows of `projection` half-precision values.
    #[must_use]
    pub const fn region_block_bytes(&self) -> u64 {
        (REGION_BLOCK_ROWS * self.projection * 2) as u64
    }

    /// The most bytes one window leaves in the region pool (what `get_cross_region` answers beside its rows; the seats draw
    /// their blocks from one pool).
    #[must_use]
    pub const fn region_bytes(&self) -> u64 {
        (self.most_rows * self.projection * 2) as u64
    }

    /// The bytes of one window's block table.
    pub(crate) const fn table_bytes(&self) -> u64 {
        4 * (self.seat_rows.div_ceil(REGION_BLOCK_ROWS) as u64 + 2)
    }
}

/// Where a window's rows go: the pool, the blocks from the window's first on (on the card), and the row of the first of
/// them that the window begins at.
pub(crate) struct RegionRows<'r> {
    pub(crate) pool: &'r DeviceBuffer,
    pub(crate) table: &'r DeviceBuffer,
    pub(crate) first: u32,
}

/// **A tower's graph over one window** of `grid` patches (across, down), its launches queued on `stream` in order.
pub(crate) trait TowerGraph: Send {
    /// The blocks a window goes through.
    fn blocks(&self) -> usize;

    /// The window's patch vectors taken up to the first block.
    ///
    /// # Errors
    /// A driver refusal.
    fn start(&self, stream: &Stream, grid: [usize; 2], patches: &[f32]) -> R<()>;

    /// Block `at`.
    ///
    /// # Errors
    /// A driver refusal.
    fn block(&self, stream: &Stream, grid: [usize; 2], at: usize) -> R<()>;

    /// The window's rows, from the last block to the region.
    ///
    /// # Errors
    /// A driver refusal.
    fn land(&self, stream: &Stream, grid: [usize; 2], rows: &RegionRows<'_>) -> R<()>;
}

/// **The vision tower of one model on one card.**
pub struct NvidiaVisionEngine {
    card: Arc<Card>,
    stream: Stream,
    frame: TowerFrame,
    seats: usize,
    graph: Box<dyn TowerGraph>,
    /// The window the graph's buffers hold where one stopped, and what a block takes.
    walk: TowerWalk,
    /// The region pool: `[block][row of the block][projection]`, half precision, the blocks every seat's windows are laid
    /// in (a seat's table names them in row order).
    /// A text model that reads its rows there holds it too.
    region: Arc<DeviceBuffer>,
    pool_blocks: usize,
    /// The pool blocks each seat's rows lie in, in row order (the seat pool's table row, set before a window is encoded).
    tables: Vec<Vec<u32>>,
    /// The block table of the window being written, on the card.
    table_d: DeviceBuffer,
    /// The windows each seat holds: the merged grid `(columns, rows)` of each, in call order.
    windows: Vec<Vec<(u32, u32)>>,
    /// What the build's weights and step buffers take on the card ([`Self::held_on_card_bytes`]).
    weights_held: u64,
    steps_held: u64,
    /// Of `steps_held`, the seats' region of merged rows ([`Self::seat_caches_bytes`]).
    seat_caches_held: u64,
    /// The reservations the small weights and the small step buffers lie in: kept while the tower lives, and
    /// dropped after every buffer above that is a range of them.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    /// The weights and the step buffers as accounts of the card's ledger (ADR-0069 step 2a), given back with the
    /// tower.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

/// Why a word was refused; every rule is checked before any work.
#[derive(Debug, PartialEq, Eq)]
pub enum NvidiaVisionError {
    /// The seat is not in the state the word needs: the ADR's `BUSY`.
    Busy(&'static str),
    /// The call names something the model or the seat cannot hold: the ADR's `INVALID`.
    Invalid(&'static str),
    /// A driver or kernel failure.
    Engine(EngineError),
}

impl std::fmt::Display for NvidiaVisionError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(why) => write!(formatter, "busy: {why}"),
            Self::Invalid(why) => write!(formatter, "invalid: {why}"),
            Self::Engine(error) => write!(formatter, "{error:?}"),
        }
    }
}

impl std::error::Error for NvidiaVisionError {}

impl From<EngineError> for NvidiaVisionError {
    fn from(error: EngineError) -> Self {
        Self::Engine(error)
    }
}

const OUTSIDE: NvidiaVisionError = NvidiaVisionError::Invalid("a seat outside the engine's");
const NO_BLOCK: NvidiaVisionError =
    NvidiaVisionError::Invalid("a row in a block the seat was not given");

impl NvidiaVisionEngine {
    /// **A tower cut for `seats` seats over a pool of `pool_blocks` blocks, for its weights to be placed as they arrive**
    /// ([`EngineCut`]): `graph` allocates its weights, named in the fill, then its window's buffers.
    ///
    /// # Errors
    /// No seat, a pool no kernel addresses, or what `graph` refuses.
    pub(crate) fn cut_of<G: TowerGraph + 'static>(
        card: &Arc<Card>,
        frame: TowerFrame,
        (seats, pool_blocks): (usize, usize),
        graph: impl FnOnce(&mut WeightFill) -> R<G>,
    ) -> R<EngineCut<Self>> {
        // every buffer the build allocates is counted at what its allocation takes (the memory contract's C6): the
        // weights, and as step buffers the window's scratch (one window's table among it) and the seats' region of merged rows
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let steps_held = held::Held::open(card, HeldKind::Steps);
        if seats == 0
            || pool_blocks == 0
            || (pool_blocks * REGION_BLOCK_ROWS * frame.projection) as u64 >= 1 << 40
        {
            return Err(EngineError(
                "no seat, or seats the tower does not hold".into(),
            ));
        }
        let mut fill = WeightFill::default();
        let graph = Box::new(graph(&mut fill)?);
        let zeros = |bytes: u64| held::step_zeros(card, usize::try_from(bytes).map_err(fail)?);
        let before_seat_caches = steps_held.taken();
        let region = zeros(pool_blocks as u64 * frame.region_block_bytes())?;
        let seat_caches_held = steps_held.taken() - before_seat_caches;
        // one window's block table, rewritten a window: scratch, not a seat's
        let table_d = zeros(frame.table_bytes())?;
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        let engine = Self {
            card: Arc::clone(card),
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            frame,
            seats,
            walk: TowerWalk::of(graph.blocks()),
            graph,
            region: Arc::new(region),
            pool_blocks,
            tables: vec![Vec::new(); seats],
            table_d,
            windows: vec![Vec::new(); seats],
            weights_held,
            steps_held,
            seat_caches_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        };
        Ok(EngineCut::of(engine, fill))
    }

    /// **The bytes the tower's weights and its step buffers hold on the card**, as the build counted them
    /// (`engine::held`): what its `Weights` and `Fixed` accounts of the card's ledger hold.
    #[must_use]
    pub const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// **The part of the step buffers' count that is the seats' region of merged rows** (charged to `Fixed` with the scratch: this
    /// engine cuts them whole for its seats at the build, seats-mode; the host prices them outside the working set).
    /// The pass scratch is the step buffers' count less this.
    #[must_use]
    pub const fn seat_caches_bytes(&self) -> u64 {
        self.seat_caches_held
    }

    /// The seats the engine holds regions for.
    #[must_use]
    pub const fn seats(&self) -> usize {
        self.seats
    }

    /// What the tower takes and leaves.
    #[must_use]
    pub(crate) const fn frame(&self) -> &TowerFrame {
        &self.frame
    }

    /// The most patches one window may hold.
    #[must_use]
    pub const fn max_patches(&self) -> usize {
        self.frame.max_patches
    }

    /// The rows the seat's region holds.
    #[must_use]
    pub fn rows(&self, slot: usize) -> usize {
        self.windows.get(slot).map_or(0, |windows| {
            windows
                .iter()
                .map(|(x, y)| {
                    self.frame
                        .rows_of([*x as usize * PATCH_MERGE, *y as usize * PATCH_MERGE])
                })
                .sum()
        })
    }

    /// The merged grids `(columns, rows)` of the windows the seat holds, in call order.
    #[must_use]
    pub fn window_grids(&self, slot: usize) -> &[(u32, u32)] {
        self.windows.get(slot).map_or(&[], Vec::as_slice)
    }

    /// The device buffer of the region pool, `[block][row of the block][projection]` half precision.
    #[must_use]
    pub fn region(&self) -> Arc<DeviceBuffer> {
        Arc::clone(&self.region)
    }

    /// The blocks the region pool holds.
    #[must_use]
    pub const fn pool_blocks(&self) -> usize {
        self.pool_blocks
    }

    /// **Names the pool blocks the seat's rows lie in**, in row order: the block ids of the seat pool's table row for the seat.
    /// A window is written only into blocks named here.
    ///
    /// # Errors
    /// A seat outside the engine's or a block outside the pool.
    pub fn set_table(&mut self, slot: usize, row: &[u32]) -> Result<(), NvidiaVisionError> {
        let table = self.tables.get_mut(slot).ok_or(OUTSIDE)?;
        if row.iter().any(|block| *block as usize >= self.pool_blocks) {
            return Err(NvidiaVisionError::Invalid(
                "a block outside the region pool",
            ));
        }
        row.clone_into(table);
        Ok(())
    }

    /// **Releases the seat's region**: its windows are forgotten, one that stopped among them, and its blocks are the seat
    /// pool's to hand out again.
    ///
    /// # Errors
    /// A seat outside the engine's.
    pub fn drop_region(&mut self, slot: usize) -> Result<(), NvidiaVisionError> {
        self.windows.get_mut(slot).ok_or(OUTSIDE)?.clear();
        self.walk.give_up(slot as u32);
        if let Some(table) = self.tables.get_mut(slot) {
            table.clear();
        }
        Ok(())
    }

    /// **Reads the seat's rows back** as half-precision bits, `rows * projection` of them.
    ///
    /// # Errors
    /// A seat outside the engine's or a driver failure.
    pub fn read_rows(&self, slot: usize) -> Result<Vec<u16>, NvidiaVisionError> {
        self.read_rows_range(slot, 0, self.rows(slot))
    }

    fn admit_rows(&self, slot: usize, first: usize, count: usize) -> Result<(), NvidiaVisionError> {
        if slot >= self.seats {
            return Err(OUTSIDE);
        }
        let end = first.checked_add(count);
        if end.is_none_or(|end| end > self.rows(slot)) {
            return Err(NvidiaVisionError::Invalid(
                "rows past the ones the region holds",
            ));
        }
        Ok(())
    }

    /// **Where each of `count` rows of the seat's region from row `first` lies on the card**, for a text model that reads them
    /// there.
    ///
    /// # Errors
    /// As [`Self::read_rows_range`], but for the driver.
    pub fn row_places(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u64>, NvidiaVisionError> {
        self.admit_rows(slot, first, count)?;
        let width = self.frame.projection * 2;
        let place = |row: usize| {
            let block = *self.tables[slot]
                .get(row / REGION_BLOCK_ROWS)
                .ok_or(NO_BLOCK)? as usize;
            let row = block * REGION_BLOCK_ROWS + row % REGION_BLOCK_ROWS;
            Ok(self.region.address() + (row * width) as u64)
        };
        (first..first + count).map(place).collect()
    }

    /// **Reads `count` rows of the seat's region from row `first`** as half-precision bits, gathered from the blocks the rows
    /// lie in (adjacent blocks in one read).
    ///
    /// # Errors
    /// A seat outside the engine's, a range past the rows held or blocks not named, or a driver failure.
    pub fn read_rows_range(
        &self,
        slot: usize,
        first: usize,
        count: usize,
    ) -> Result<Vec<u16>, NvidiaVisionError> {
        self.admit_rows(slot, first, count)?;
        let width = self.frame.projection * 2;
        let table = &self.tables[slot];
        let mut bytes = vec![0u8; count * width];
        let mut done = 0;
        while done < count {
            let row = first + done;
            let (block, within) = (row / REGION_BLOCK_ROWS, row % REGION_BLOCK_ROWS);
            let start = *table.get(block).ok_or(NO_BLOCK)? as usize;
            // rows of this block and of the blocks after it that follow it in the pool
            let mut run = (REGION_BLOCK_ROWS - within).min(count - done);
            let mut next = block + 1;
            while done + run < count
                && table
                    .get(next)
                    .is_some_and(|b| *b as usize == start + (next - block))
            {
                run = (run + REGION_BLOCK_ROWS).min(count - done);
                next += 1;
            }
            let at = (start * REGION_BLOCK_ROWS + within) * width;
            self.region
                .view(at, run * width)
                .map_err(fail)?
                .read(&mut bytes[done * width..(done + run) * width])
                .map_err(fail)?;
            done += run;
        }
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect())
    }

    /// **Runs the tower on one window** and appends its rows to the seat's region. `grid` is the patches across and down
    /// before the merge (both even); `patches` are their vectors of `patch_values` values in the order the tower's graph
    /// reads them. Answers the rows appended, or `None` where the window stopped at a block's end within `budget`: the seat
    /// then stands as it stood, and the same call goes on from there with the same rows in the end. A window without a
    /// budget runs whole.
    ///
    /// # Errors
    /// [`NvidiaVisionError::Invalid`] for a seat or a window the tower does not take (an odd or empty grid, a buffer of another
    /// length, a value that is not finite, a window past the engine's, a region past the rows a seat holds), or a driver
    /// failure (which leaves the seat as it was).
    pub fn encode_window(
        &mut self,
        slot: usize,
        grid: [usize; 2],
        patches: &[f32],
        budget: Option<Duration>,
    ) -> Result<Option<usize>, NvidiaVisionError> {
        if slot >= self.seats {
            return Err(OUTSIDE);
        }
        let held = self.rows(slot);
        // a side past the word becomes an odd one, which is no grid
        let sides = grid.map(|side| u16::try_from(side).unwrap_or(u16::MAX));
        let rows = (self.frame.bounds())
            .admit(sides.into(), held)
            .map_err(|refused| {
                NvidiaVisionError::Invalid(match refused {
                    ImageWindowRefusal::PastTheSeat { .. } => "a region past the rows a seat holds",
                    _ => "a grid the tower does not take",
                })
            })?;
        let [across, down] = grid;
        let n = across * down;
        let window = (slot as u32, grid);
        let stood = self.walk.stands(window, patches);
        // a window that stopped here was looked through when it began
        if patches.len() != n * self.frame.patch_values
            || (stood.is_none() && !patches.iter().all(|v| v.is_finite()))
        {
            return Err(NvidiaVisionError::Invalid(
                "patch values that are not the grid's, or not finite",
            ));
        }
        let blocks = held / REGION_BLOCK_ROWS..(held + rows).div_ceil(REGION_BLOCK_ROWS);
        let Some(table) = self.tables[slot].get(blocks) else {
            return Err(NvidiaVisionError::Invalid(
                "the seat's rows are not mapped to region blocks",
            ));
        };
        let table: Vec<u8> = table.iter().flat_map(|b| b.to_le_bytes()).collect();
        let segment = self.walk.segment(stood, n, budget);
        let ran = self.run_segment(segment, grid, patches, (&table, held % REGION_BLOCK_ROWS));
        if let Err(error) = ran {
            // launches already queued still use the window's buffers
            let _ = self.card.synchronize();
            self.walk.forget();
            return Err(error.into());
        }
        if !self.walk.ran(segment, window, patches) {
            return Ok(None);
        }
        self.windows[slot].push(((across / PATCH_MERGE) as u32, (down / PATCH_MERGE) as u32));
        Ok(Some(rows))
    }

    /// The parts of a pass that `segment` names, done when it answers: the start, the blocks from part 1 on, the landing.
    fn run_segment(
        &self,
        segment: TowerSegment,
        grid: [usize; 2],
        patches: &[f32],
        (table, first): (&[u8], usize),
    ) -> R<()> {
        for part in segment.from..segment.to {
            match part {
                0 => self.graph.start(&self.stream, grid, patches)?,
                part if part <= self.graph.blocks() => {
                    self.graph.block(&self.stream, grid, part - 1)?;
                }
                _ => {
                    self.table_d.write(table).map_err(fail)?;
                    let rows = RegionRows {
                        pool: &self.region,
                        table: &self.table_d,
                        first: u32::try_from(first).map_err(fail)?,
                    };
                    self.graph.land(&self.stream, grid, &rows)?;
                }
            }
        }
        self.stream.synchronize().map_err(fail)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A break row stands between two lines of merged rows and behind none**, and only in a tower that writes them.
    #[test]
    fn a_windows_rows_are_its_cells_and_the_breaks_between_its_lines() {
        let frame = |breaks| TowerFrame {
            patch_values: 588,
            projection: 3072,
            max_patches: 110 * 110,
            max_side: 110,
            most_rows: 3079,
            seat_rows: 3079 * 16,
            breaks,
        };
        assert_eq!(frame(true).rows_of([110, 110]), 3079);
        assert_eq!(frame(false).rows_of([110, 110]), 3025);
        assert_eq!(frame(true).rows_of([4, 2]), 2);
        assert_eq!(frame(true).region_block_bytes(), 16 * 3072 * 2);
    }
}
