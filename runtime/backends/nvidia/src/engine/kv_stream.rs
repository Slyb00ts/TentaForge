// =============================================================================
// File: kv_stream.rs
// Description: The streamed full-attention history of a step's seats: the blocks past a resident prefix live in
//              registered host memory, are copied into one of two device rings on a copy stream ahead of the attention
//              layer that reads them, and the blocks a step writes go back. Every row's attention (a decode row, a
//              prompt chunk's rows, a verify run's rows) is dispatched in up to three spans of its splits (the resident
//              span over the layer's own pool, the ring span over the ring, the seat's resident tail after its last
//              host block over the layer's own pool again), so the kernels' arithmetic and the combine are the
//              resident run's.
// Example: streaming.begin_step(&rows, kv_heads, target)?; streaming.before_layer(0, stream)?; streaming.after_layer(0, stream)?;
// =============================================================================

use super::{
    CUDA_POOL_BLOCK_POSITIONS, EngineLimits, VERIFY_MAX_TOKENS, flash_decode_plan, ring_slots_for,
    target_of,
};
use super::{EngineError, R, fail};
use crate::driver::Card;
use crate::driver::{DeviceBuffer, Event, PinnedBuffer, Stream};
use crate::emitter::kernels::paged_flash_split;
use std::cell::RefCell;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tenta_cache::device_ledger::Account;
use tenta_pool_runtime::stage_reads::{STAGE_SETS, StageReads, StageTook};
use tenta_pool_runtime::stream_plan::{
    KvStreamPlan, STREAM_WINDOWS, SpanPart, StagedRun, StreamGeometry,
};
pub(super) use tenta_pool_runtime::stream_plan::{NOT_STREAMED, StreamRow};
use tenta_pool_runtime::{ArenaId, KvDiskGeometry};

/// The two rings a layer's attention alternates between: keys, values.
struct Ring {
    keys: DeviceBuffer,
    values: DeviceBuffer,
}

/// An attention layer's own pools (keys, values): the resident blocks a ring span holds are copied from them and back.
pub(crate) type LayerPool<'a> = (&'a DeviceBuffer, &'a DeviceBuffer);

/// What the attention of one layer reads and writes in place of its own pool: a row's blocks from its ring span on
/// are in the ring, read and written through the ring's table row of it.
pub(crate) struct LayerRing<'a> {
    /// The entries of a row of [`Self::table`] and [`Self::scratch`] (the kernels' `max_blocks` for them).
    pub table_blocks: u32,
    /// The round's rows, `[first, end)`.
    pub rows: (u32, u32),
    /// The part of its seat's ring span the round holds, or `None` for a round that holds its seats' whole spans.
    pub part: Option<SpanPart>,
    pub ring_from: &'a [u32],
    /// A row of the pass: the position its seat's ring span ends at ([`NOT_STREAMED`] for a resident row). A seat's
    /// blocks from there to its reach are its resident tail: attended in the layer's own pool through the pool table,
    /// after the ring span's last part, in the same splits, and written there in place.
    pub ring_until: &'a [u32],
    pub decode_first_split: &'a [u32],
    pub row_split: &'a [u32],
    pub row_position: &'a [u32],
    pub keys: &'a DeviceBuffer,
    pub values: &'a DeviceBuffer,
    pub table: &'a DeviceBuffer,
    /// A table whose every entry names the ring's spare slot: what a part before a span's last writes its rows' keys and
    /// values through (the block they belong to is staged in the last part).
    pub scratch: &'a DeviceBuffer,
    /// The records of a seat past the ring, kept from part to part until the last combines them: a row of the round at
    /// its launch's own record width from the round's first (a prompt run's every head's records of its run's splits, a
    /// decode row's of the window's), `records_floats` floats in all.
    pub records: &'a DeviceBuffer,
    pub records_floats: usize,
    /// The floats of a decode row's records (the window's splits): a prompt run's row is kept at this width where the
    /// records hold the whole row group at it (a row that reaches a doubling, whose tiles' rows the decode kernel
    /// attends beside them), else at its run's own.
    pub row_records: usize,
    /// **The part of the rows' spans read in place** (the one-depth tier's file mapped), `None` where no row of the
    /// step reads one.
    pub in_place: Option<InPlaceSpan<'a>>,
}

/// **What a layer's one-row attention reads in place of the ring** (the one-depth tier's file mapped,
/// `engine::tier_store::MappedTier`): the layer's keys and values at their tier slot 0 in the mapping, the first id that
/// names a tier slot (`tier_from`, the tier's first store id), and each row's parts read in place. A row's splits inside
/// those parts are attended through the row's **pool table**, whose entries there keep the blocks' own ids
/// ([`Streaming::pool_table_cut`]): the kernel reads a card id over the layer's pool and a tier id over the mapping
/// (`paged_flash_decode`'s `tier_from`), with the same offset arithmetic, so a split's records are the same bytes
/// whichever memory holds its blocks. Its other ring splits are attended over the ring through the ring table, as
/// before. Every launch of the step over the pool table carries the tier's bases, so the key tile a launch loads past
/// its last split reads only ids of the row's own table.
#[derive(Clone, Copy)]
pub(crate) struct InPlaceSpan<'a> {
    pub keys: u64,
    pub values: u64,
    pub tier_from: u32,
    /// A row of the pass: its parts read in place, `[from, end)` positions on the row's split grid, in order.
    pub parts: &'a [Vec<(u32, u32)>],
}

/// **The rows a seat steps below which they read their tier blocks in place**: a decode row's and a verify run's. A
/// prompt run's row groups read each block many times, which the ring serves (the Apple GPU's
/// `ATTENTION_PROMPT_MIN_ROWS`, measured there 1.1 % slower read in place). One constant of the seat's own rows, never of
/// the batch.
pub(crate) const IN_PLACE_ROWS_BELOW: usize = 32;

/// **What a streamed pass writes over a row's pool table** ([`Streaming::pool_table_cut`]): the entries of its ring span
/// `[from, until)` (positions) at block zero unless the row reads parts in place, and every entry from its seat's reach
/// in the step on. Every field is its seat's but `keeps_span`, so the rows of a seat share one cut where they agree on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PoolTableCut {
    from: u32,
    until: u32,
    reach: u32,
    keeps_span: bool,
}

impl PoolTableCut {
    /// Writes the cut over a pool table row (`table`, its entries' bytes).
    pub(crate) fn apply(self, table: &mut [u8]) {
        let block = super::CUDA_POOL_BLOCK_POSITIONS;
        let entry = |blocks: u32| (blocks as usize * 4).min(table.len());
        let (first, until) = (entry(self.from / block), entry(self.until / block));
        let reach = entry(self.reach.div_ceil(block)).max(until);
        // a row that reads parts in place keeps its span's own ids: every launch of its over the pool table reads a
        // card id over the pool and a tier id over the mapping (`InPlaceSpan`)
        if !self.keeps_span {
            table[first..until].fill(0);
        }
        table[reach..].fill(0);
    }
}

/// **The cut of pass row `row`'s pool table** under `plan`, its seat's reach in the step (`seat_reach`, a row each) and
/// the rows' parts read in place: `None` for a row whose seat the plan does not stream.
fn pool_table_cut_of(
    plan: &KvStreamPlan,
    seat_reach: &[u32],
    in_place_parts: &[Vec<(u32, u32)>],
    row: usize,
) -> Option<PoolTableCut> {
    let from = plan.stream_from[row];
    (from != NOT_STREAMED).then(|| PoolTableCut {
        from,
        until: plan.stream_until[row],
        reach: seat_reach[row],
        keeps_span: in_place_parts
            .get(row)
            .is_some_and(|parts| !parts.is_empty()),
    })
}

/// **A step's reads in place** ([`in_place_reads`]): each pass row's parts read in place (positions, empty for none)
/// and the blocks the stage-in skips (no row reads them from the ring).
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct InPlaceReads {
    pub parts: Vec<Vec<(u32, u32)>>,
    pub blocks: std::collections::BTreeSet<u32>,
}

/// **The step's reads in place**, from the plan and the rows' own tables alone: a streamed row of a seat that steps fewer
/// than [`IN_PLACE_ROWS_BELOW`] rows reads in place every whole split of its own split inside its span that ends at or
/// before the block its seat's step first writes (consecutive splits joined into one part), its card blocks over the
/// layer's pool and its tier blocks over the mapping. The written block takes the ring and its write-back, as before. A split
/// the span cuts and every block of a prompt run are staged into the ring as before, and a block is skipped by the
/// stage-in only where no row reads it from the ring.
pub(crate) fn in_place_reads(
    rows: &[StreamRow<'_>],
    plan: &KvStreamPlan,
    tier: &KvDiskGeometry,
    table_blocks: usize,
) -> InPlaceReads {
    let block = super::CUDA_POOL_BLOCK_POSITIONS;
    let mut seat_rows = std::collections::BTreeMap::<u32, usize>::new();
    // the first position each seat's step writes: its block goes through the ring (`LayerRing::write_to`) and is written
    // back, so no part read in place reaches it
    let mut seat_writes = std::collections::BTreeMap::<u32, u32>::new();
    for row in rows {
        *seat_rows.entry(row.slot).or_insert(0) += 1;
        let first = seat_writes.entry(row.slot).or_insert(row.position);
        *first = (*first).min(row.position);
    }
    let mut reads = InPlaceReads {
        parts: vec![Vec::new(); rows.len()],
        ..InPlaceReads::default()
    };
    let span_of = |at: usize| {
        let from = plan.stream_from.get(at).copied().unwrap_or(NOT_STREAMED);
        let until = plan.stream_until.get(at).copied().unwrap_or(NOT_STREAMED);
        (from != NOT_STREAMED && until != NOT_STREAMED && from < until).then_some((from, until))
    };
    // a card block (below the tier's first id) or a tier slot: never another store's id
    let held = |table: &[u32], index: u32| {
        (index as usize) < table_blocks
            && table
                .get(index as usize)
                .is_some_and(|id| *id < tier.first || tier.slot_of(*id).is_some())
    };
    for (at, row) in rows.iter().enumerate() {
        let Some((from, span_end)) = span_of(at) else {
            continue;
        };
        let split = plan.row_split.get(at).copied().unwrap_or(0);
        if split == 0 || !split.is_multiple_of(block) || seat_rows[&row.slot] >= IN_PLACE_ROWS_BELOW
        {
            continue;
        }
        let parts = &mut reads.parts[at];
        let written = seat_writes[&row.slot] / block * block;
        let mut start = from.div_ceil(split) * split;
        while start + split <= span_end.min(written) {
            if (start / block..(start + split) / block).all(|index| held(row.table, index)) {
                match parts.last_mut() {
                    Some(part) if part.1 == start => part.1 = start + split,
                    _ => parts.push((start, start + split)),
                }
                for index in start / block..(start + split) / block {
                    reads.blocks.insert(row.table[index as usize]);
                }
            }
            start += split;
        }
    }
    // a block another row reads from the ring (a block of a row's span outside its parts read in place) is still staged
    for (at, row) in rows.iter().enumerate() {
        let Some((from, span_end)) = span_of(at) else {
            continue;
        };
        let parts = &reads.parts[at];
        for index in from / block..span_end.div_ceil(block) {
            let position = index * block;
            if parts
                .iter()
                .any(|(first, end)| (*first..*end).contains(&position))
            {
                continue;
            }
            if let Some(id) = row.table.get(index as usize) {
                reads.blocks.remove(id);
            }
        }
    }
    reads
}

/// The layer-blocks the stage-in skipped because every row that names them reads them in place (a card test's count).
#[cfg(test)]
pub(crate) static READ_IN_PLACE_BLOCKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// **What a streaming ring is made to carry beyond its slots**: ring table rows of `table_blocks` entries and records of
/// `records_floats` floats (both at most the cut's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Carries {
    pub table_blocks: usize,
    pub records_floats: usize,
}

/// Where a pass row's key and value go in a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WriteTo {
    /// The layer's own pool (a row of a seat whose step is resident).
    Pool,
    /// The ring, through the ring table.
    Ring,
    /// The ring's spare slot: a row of a part of its seat's span that does not hold the block it writes.
    Scratch,
}

impl LayerRing<'_> {
    /// Where pass row `row` writes its key and value in this round.
    pub(super) fn write_to(&self, row: usize) -> WriteTo {
        if self.ring_from[row] == NOT_STREAMED {
            return WriteTo::Pool;
        }
        let block = super::CUDA_POOL_BLOCK_POSITIONS;
        if self.row_position[row] / block * block >= self.ring_until[row] {
            return WriteTo::Pool;
        }
        match self.part {
            Some(part)
                if !(part.first..part.end).contains(&(self.row_position[row] / block * block)) =>
            {
                WriteTo::Scratch
            }
            _ => WriteTo::Ring,
        }
    }

    /// The first split of pass row `row`'s resident tail at splits of `split` positions, at most `splits`: the ring
    /// span's splits end there and the tail's begin. `splits` for a row that attends no position at or past its span's
    /// end (a resident row, a seat with no tail, a prompt row before the tail), whose ring span runs to `splits` as it
    /// did before the tail. Where the row attends the tail, `split` divides the span's end ([`Streaming::begin_step`]
    /// refuses a plan where a row's own split would not).
    ///
    /// # Errors
    /// A launch split that does not divide the span's end of a row that attends the tail.
    pub(super) fn tail_first_split(&self, row: usize, split: u32, splits: u32) -> R<u32> {
        let until = self.ring_until[row];
        if until == NOT_STREAMED || until > self.row_position[row] {
            return Ok(splits);
        }
        let split = split.max(1);
        if !until.is_multiple_of(split) {
            return Err(EngineError(format!(
                "row {row}'s ring span ends at position {until}, inside a launch's split of {split} positions"
            )));
        }
        Ok((until / split).min(splits))
    }
}

/// **The rings, the ring table, the spare slot's table and the records of a streamed engine**: its card bytes beside the
/// pools ([`device_bytes`]), made where a seat streams.
struct RingSide {
    ring_slots: u32,
    /// The entries of a ring table row: the blocks of the longest row the ring is made for and one split past them.
    table_blocks: usize,
    /// The rows of a seat past the ring one row group holds: its records are kept from part to part.
    part_rows: u32,
    rings: [Ring; STREAM_WINDOWS],
    table: DeviceBuffer,
    scratch: DeviceBuffer,
    /// The records a seat past the ring keeps from part to part: `records_floats` floats.
    records: DeviceBuffer,
    records_floats: usize,
}

impl RingSide {
    fn new(card: &Arc<Card>, shape: DeviceShape) -> R<Self> {
        let DeviceShape {
            arena_block_bytes,
            ring_slots,
            max_blocks,
            max_rows,
            part_rows,
            records_floats,
            ..
        } = shape;
        // the ring's slots and the spare one a part before a span's last writes to
        let ring = || -> R<Ring> {
            let bytes = (ring_slots as usize + 1) * arena_block_bytes;
            Ok(Ring {
                keys: super::zeros(card, bytes)?,
                values: super::zeros(card, bytes)?,
            })
        };
        Ok(Self {
            ring_slots,
            table_blocks: max_blocks,
            part_rows,
            rings: [ring()?, ring()?],
            table: super::zeros(card, 4 * max_blocks * max_rows)?,
            scratch: {
                let scratch = super::zeros(card, 4 * max_blocks * max_rows)?;
                scratch
                    .write(&ring_slots.to_le_bytes().repeat(max_blocks * max_rows))
                    .map_err(fail)?;
                scratch
            },
            records: super::zeros(card, (4 * records_floats).max(16))?,
            records_floats,
        })
    }

    fn bytes(&self) -> u64 {
        self.rings
            .iter()
            .map(|ring| (ring.keys.len() + ring.values.len()) as u64)
            .sum::<u64>()
            + (self.table.len() + self.scratch.len() + self.records.len()) as u64
    }
}

/// **The host store, the rings and the copy stream of a streamed engine.**
pub(super) struct Streaming {
    card: Arc<Card>,
    resident_blocks: u32,
    /// The ring slots the cut allows at most; the ring made holds as many as the streaming seats need, at most these.
    ring_most: u32,
    arena_block_bytes: usize,
    max_blocks: usize,
    max_rows: usize,
    attention_layers: usize,
    /// The host store, registered a chunk at a time as spills reach it ([`HostStore`]).
    store: HostStore,
    /// The card side, `None` until a seat streams ([`Self::make_rings`]).
    rings: Option<RingSide>,
    part_rows: u32,
    row_records: usize,
    copy: Stream,
    ready: [Event; STREAM_WINDOWS],
    consumed: [Event; STREAM_WINDOWS],
    /// Recorded on the compute stream as a step begins: the copy stream waits for it before the step's first copy.
    begun: Event,
    /// Recorded on the copy stream after the step's last write-back: the compute stream waits for it before what
    /// follows the step reads a pool block written back.
    finished: Event,
    plan: Option<KvStreamPlan>,
    /// A row of the step in flight: its seat's reach in the step (the last position any row of the seat attends, plus
    /// one), the same in every row of the seat.
    seat_reach: Vec<u32>,
    /// The staged seat's reads of the disk tier, `None` where no stage window was opened ([`Self::open_tier_stage`]).
    tier: Option<TierStage>,
    /// The blocks a staging set may hold at most: what the host store's cut left of role 19's bytes for the sets.
    stage_slots_most: u32,
    /// The seat the pool stages from the disk tier now: the one seat whose rows may name the tier's blocks.
    staged_seat: Option<u32>,
    /// **The one-depth tier's reads** (`engine::tier_store`), where the store is the tier: every store id is a tier
    /// block, read into a bounce set and copied into the ring.
    one_depth: Option<super::tier_store::OneDepthReads>,
    /// **The step's reads in place** ([`in_place_reads`]): each pass row's parts read in place (empty where no row
    /// reads one), the pool table entries naming tier slots, and the blocks the stage-in skips.
    in_place_parts: Vec<Vec<(u32, u32)>>,
    in_place_blocks: std::collections::BTreeSet<u32>,
    /// The load whose tier read the next staged pass fails (a card test's hook).
    #[cfg(test)]
    fail_tier_read_at: std::cell::Cell<Option<usize>>,
    /// The rows of the steps so far that attended a resident tail (a diagnostic of tests).
    #[cfg(test)]
    tail_rows: u64,
    /// The most rounds a streamed step's plan cut its attention into so far (a diagnostic of tests).
    #[cfg(test)]
    most_rounds: usize,
    /// The copy stream's clock: the steps since it was last read (a diagnostic of tests) or printed (the
    /// `nvidia-copy-clock` instrument, [`crate::diagnostics::copy_clock`]).
    marks: RefCell<CopyMarks>,
}

/// The streamed steps a `copy_clock` line covers.
const CLOCK_STEPS: usize = 16;

/// The kinds of bytes the copy clock counts, by where a copy comes from and goes: a host block into the ring, a resident
/// block into the ring, a disk tier block (from its staging set) into the ring, the ring back to a host block, the ring
/// back to a resident block.
const CLOCK_KINDS: [&str; 5] = ["host_in", "pool_in", "deep_in", "host_back", "pool_back"];

/// **The copy stream's clock**: a pair of timing events each load's copies fall between and the pairs used, the bytes
/// moved (in all and by kind, [`CLOCK_KINDS`]) and the copies queued; under the instrument (`clock`) each step's span
/// from its begin on the compute stream to its last write-back on the copy stream, and the host's clock since the
/// line's first step.
struct CopyMarks {
    card: Arc<Card>,
    on: bool,
    clock: bool,
    pairs: Vec<(Event, Event)>,
    used: usize,
    bytes: u64,
    kinds: [u64; 5],
    copies: u64,
    /// The steps' rows' streamed spans in blocks, and the blocks their rounds stage a layer.
    span_blocks: u64,
    staged_blocks: u64,
    spans: Vec<(Event, Event)>,
    steps: usize,
    /// A step began and has not ended.
    open: bool,
    since: Option<Instant>,
    /// The plain copies' rates, measured once at the first line.
    plain: Option<String>,
}

impl CopyMarks {
    /// Records a step's begin on `compute`, the pair made where the line has none for it yet.
    fn begin(&mut self, compute: &Stream) -> R<()> {
        if self.steps == self.spans.len() {
            let pair = (
                self.card.create_event().map_err(fail)?,
                self.card.create_event().map_err(fail)?,
            );
            self.spans.push(pair);
        }
        self.spans[self.steps]
            .0
            .record(Some(compute))
            .map_err(fail)?;
        self.open = true;
        if self.since.is_none() {
            self.since = Some(Instant::now());
        }
        Ok(())
    }

    /// Starts a line again: its steps, copies, bytes and blocks dropped (the events and the plain rates kept).
    fn restart(&mut self) {
        self.steps = 0;
        self.open = false;
        self.since = None;
        self.used = 0;
        self.bytes = 0;
        self.kinds = [0; 5];
        self.copies = 0;
        self.span_blocks = 0;
        self.staged_blocks = 0;
    }
}

/// Where a part of a run lives: a slot of the host store, a byte offset in the layer's pool, or the disk tier (its
/// blocks reach the ring through a staging set).
#[derive(Clone, Copy)]
enum Home {
    Host(usize),
    Pool(usize),
    Deep,
}

/// **The staged seat's reads of the disk tier** (decision 8 of ADR-0069's amendment of 2026-11-23): a load's blocks on the
/// tier are read on the encoding thread into staging set `load % STAGE_SETS` (pinned pages the card only copies out of,
/// reserved once at load), then copied into the load's ring slots on the copy stream with the load's other copies. A set is read
/// into again only once the copies out of it landed (`landed`).
struct TierStage {
    tier: Arc<KvDiskGeometry>,
    reads: StageReads,
    /// Each set's keys and values, `slots` blocks a side: the pages `reads` reads into.
    sets: [[Arc<PinnedBuffer>; 2]; STAGE_SETS],
    slots: u32,
    landed: [Event; STAGE_SETS],
    took: RefCell<StageTook>,
    pass: RefCell<StagedPass>,
}

/// What the step in flight spent on the tier.
#[derive(Default)]
struct StagedPass {
    begun: Option<Instant>,
    staged: bool,
    read: Duration,
    gate: Duration,
    /// The tier's blocks the first attention layer read: each block of the pass once.
    runs: Vec<StagedRun>,
}

/// **Whether block `id`'s bytes are on the disk tier**: the one test of a block's tier home (on a device whose store is
/// itself the tier, the tier's geometry starts at the store's first id).
fn on_the_tier(tier: Option<&KvDiskGeometry>, id: u32) -> bool {
    tier.is_some_and(|tier| tier.slot_of(id).is_some())
}

/// **`run` cut where its blocks' home changes**: card blocks, host store blocks and tier blocks each in parts of their
/// own, in order, each part's slots following its blocks.
fn parts_by_home(
    run: StagedRun,
    resident_blocks: u32,
    tier: Option<&KvDiskGeometry>,
) -> Vec<StagedRun> {
    let side = |id: u32| {
        if on_the_tier(tier, id) {
            2_u8
        } else {
            u8::from(id >= resident_blocks)
        }
    };
    let mut parts = Vec::new();
    let mut done = 0;
    while done < run.count {
        let first = run.store_first + done;
        let count = (done..run.count)
            .take_while(|at| side(run.store_first + at) == side(first))
            .count() as u32;
        parts.push(StagedRun {
            store_first: first,
            slot_first: run.slot_first + done,
            count,
        });
        done += count;
    }
    parts
}

/// **Refuses a step whose write-back names a block of the disk tier**: no ring slot is written back to the tier (a
/// staged seat's writes land on the card, its tier blocks are only read).
///
/// # Errors
/// The first such block, by name.
fn refuse_tier_write_back<'a>(
    runs: impl IntoIterator<Item = &'a StagedRun>,
    tier: Option<&KvDiskGeometry>,
) -> R<()> {
    for run in runs {
        if let Some(id) =
            (run.store_first..run.store_first + run.count).find(|id| on_the_tier(tier, *id))
        {
            return Err(EngineError(format!(
                "the streamed step writes back block id {id} from ring slot {}, a block of the key/value disk tier: \
                 no step writes the tier",
                run.slot_first + (id - run.store_first)
            )));
        }
    }
    Ok(())
}

/// The words a refusal to register more of the store begins with: the dry pool for the seat that needed the block.
const STORE_REFUSED: &str = "the host key/value store could not register more pages";

/// **The bytes of host memory one chunk of the store registers at most** (the ring design note's 17.10): 256 MiB, laid out
/// `[layer][side][slot][block]` and then `[lane][slot][block]` ([`StoreLayout`]), so a run of consecutive slots of one
/// arena is consecutive bytes of one chunk.
pub(crate) const STORE_CHUNK_BYTES: usize = 256 << 20;

/// **The host store of a streamed engine, reserved whole at start** (owner, 2026-11-18): the store's `slots` slots of every
/// attention layer's keys and values, and of every lane past them (the `Stream` engine's indexer lanes: a block's lane
/// moves with the block), in pinned chunks of [`STORE_CHUNK_BYTES`], each allocated, touched and registered when the store
/// is made (on [`RESERVE_THREADS`] threads at most), and the one spare slot (padding rows and parts write to it) in a
/// block of its own. Nothing registers while serving. A chunk the OS refuses ends the store there: the slots of the
/// chunks before it are the store, and the refusal is named on stderr.
struct HostStore {
    block_bytes: usize,
    /// The key/value sides a slot holds (every attention layer's keys and values: `2 * layers`).
    sides: usize,
    /// The lanes a slot holds past its sides and the bytes of each lane's block (none for every engine but `Stream`).
    lanes: (usize, usize),
    slots: usize,
    chunk_slots: usize,
    /// Shared with the disk tier's queue, whose places own the pages they read and write
    /// (`deep_store::StorePlaces`): a copy thread given up on a hung disk keeps its chunks alive.
    chunks: Vec<Arc<PinnedBuffer>>,
    spare: PinnedBuffer,
    /// **The card address of a store read in place** ([`HostStore::new`]'s `mapped`): its one chunk, mapped into the
    /// card's address space; `None` for a store the card only copies out of and into.
    mapped: Option<u64>,
}

/// **The slots one chunk of a store of `slots` slots of `slot_bytes` holds**: as many as [`STORE_CHUNK_BYTES`] holds, one
/// at least and the store's at most.
fn store_chunk_slots(slot_bytes: usize, slots: usize) -> usize {
    (STORE_CHUNK_BYTES / slot_bytes).clamp(1, slots.max(1))
}

/// The threads a store's chunks are allocated, touched and registered on at most.
const RESERVE_THREADS: usize = 8;

impl HostStore {
    /// A store read in place (`mapped`) is one chunk of every slot, mapped into the card's address space, so a layer
    /// side's slots lie at one stride from one base ([`Streaming::read_in_place`]), and a lane's at one stride past the
    /// sides. `lanes` are the lanes a slot holds past its `2 * layers` key/value sides and each lane's block bytes
    /// ([`StoreLayout`]).
    ///
    /// # Errors
    /// The spare slot refused, or not one chunk of a store of `slots > 0` registered (named, as [`STORE_REFUSED`]).
    fn new(
        card: &Arc<Card>,
        (layers, block_bytes): (usize, usize),
        lanes: (usize, usize),
        slots: usize,
        mapped: bool,
    ) -> R<Self> {
        let whole_slot = store_slot_bytes((2 * layers, block_bytes), lanes);
        let slot_bytes = whole_slot.max(1);
        let chunk_slots = if mapped {
            slots.max(1)
        } else {
            store_chunk_slots(slot_bytes, slots)
        };
        let chunk_bytes =
            |index: usize| whole_slot * chunk_slots.min(slots.saturating_sub(index * chunk_slots));
        let count = slots.div_ceil(chunk_slots);
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .clamp(1, RESERVE_THREADS)
            .min(count.max(1));
        let started = std::time::Instant::now();
        type Placed = Result<(PinnedBuffer, Option<u64>), crate::driver::DriverError>;
        let mut placed: Vec<Option<Placed>> = (0..count).map(|_| None).collect();
        std::thread::scope(|scope| {
            let shares: Vec<_> = (0..threads)
                .map(|share| {
                    scope.spawn(move || {
                        (share..count)
                            .step_by(threads)
                            .map(|index| {
                                let bytes = chunk_bytes(index);
                                let chunk = if mapped {
                                    card.alloc_pinned_mapped(bytes)
                                        .map(|(chunk, address)| (chunk, Some(address)))
                                } else {
                                    card.alloc_pinned(bytes).map(|chunk| (chunk, None))
                                };
                                (index, chunk)
                            })
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            for share in shares {
                // a panicked share leaves its chunks unplaced, which ends the store at the first of them
                for (index, chunk) in share.join().unwrap_or_default() {
                    placed[index] = Some(chunk);
                }
            }
        });
        let mut chunks = Vec::with_capacity(count);
        let mut cause = None;
        let mut address = None;
        for (index, chunk) in placed.into_iter().enumerate() {
            match chunk {
                Some(Ok((chunk, mapped_at))) if cause.is_none() => {
                    address = address.or(mapped_at);
                    chunks.push(Arc::new(chunk));
                }
                Some(Ok(_)) => {}
                Some(Err(error)) if cause.is_none() => {
                    cause = Some(format!("chunk {index}: {error}"));
                }
                None if cause.is_none() => cause = Some(format!("chunk {index}: no answer")),
                _ => {}
            }
        }
        let registered = (chunks.len() * chunk_slots).min(slots);
        if slots > 0 {
            eprintln!(
                "tenta-backend-nvidia kv_host_store asked={} reserved={} chunks={} chunk_bytes={} register_ms={:.1} \
                 threads={threads}{}",
                whole_slot * slots,
                whole_slot * registered,
                chunks.len(),
                chunk_bytes(0),
                started.elapsed().as_secs_f64() * 1e3,
                cause
                    .as_ref()
                    .map_or(String::new(), |cause| format!(" cut={cause}")),
            );
        }
        if slots > 0 && registered == 0 {
            return Err(EngineError(format!(
                "{STORE_REFUSED}: not one of its {slots} slots ({})",
                cause.unwrap_or_default()
            )));
        }
        Ok(Self {
            block_bytes,
            sides: 2 * layers,
            lanes,
            slots: registered,
            chunk_slots,
            chunks,
            spare: card.alloc_pinned(slot_bytes).map_err(fail)?,
            mapped: address,
        })
    }

    /// The bytes registered now.
    fn registered_bytes(&self) -> u64 {
        self.chunks
            .iter()
            .map(|chunk| &**chunk)
            .chain(std::iter::once(&self.spare))
            .map(|chunk| chunk.len() as u64)
            .sum()
    }

    /// **Runs `body` over the pieces of `count` consecutive slots from `slot` of layer `layer`'s side `side`** (0 keys, 1
    /// values): `(buffer, byte offset, the piece's first slot from `slot`, its slots)`, cut at chunk boundaries and at the
    /// spare slot (the one past the store's), as [`StoreLayout::pieces`] cuts them.
    fn pieces(
        &self,
        (layer, side): (usize, usize),
        slot: usize,
        count: usize,
        mut body: impl FnMut(&PinnedBuffer, usize, usize, usize) -> R<()>,
    ) -> R<()> {
        for piece in self.layout().pieces(layer * 2 + side, slot, count) {
            let buffer: &PinnedBuffer = match piece.chunk {
                None => &self.spare,
                Some(chunk) => self
                    .chunks
                    .get(chunk)
                    .map(|chunk| &**chunk)
                    .ok_or_else(|| {
                        EngineError(format!(
                            "slot {} of the host store is not registered",
                            slot + piece.first
                        ))
                    })?,
            };
            body(buffer, piece.offset, piece.first, piece.length)?;
        }
        Ok(())
    }

    /// The store's layout: where every slot of every layer's side and every lane lies.
    pub(super) const fn layout(&self) -> StoreLayout {
        StoreLayout {
            slots: self.slots,
            chunk_slots: self.chunk_slots,
            block_bytes: self.block_bytes,
            sides: self.sides,
            lanes: self.lanes.0,
            lane_bytes: self.lanes.1,
        }
    }
}

/// **The bytes one store slot holds**: `sides` key/value sides of `block_bytes` and `lanes` lanes of `lane_bytes` past them.
pub(crate) const fn store_slot_bytes(
    (sides, block_bytes): (usize, usize),
    (lanes, lane_bytes): (usize, usize),
) -> usize {
    sides * block_bytes + lanes * lane_bytes
}

/// **Where the host store keeps a slot**: `slots` slots in chunks of `chunk_slots`, each chunk laid out
/// `[layer][side][slot][block]` over the slots it holds (`sides` key/value sides of `block_bytes`), then **the lanes past
/// them** `[lane][slot][block]` (`lanes` lanes of `lane_bytes`: the `Stream` engine's indexer lanes, arena `sides + l`, so a
/// block's lane moves with the block; none for every other engine, whose offsets are the sides' alone), and one spare slot
/// past the store's in a buffer of its own, laid out the same as a chunk of one slot. In a chunk of `held` slots, slot
/// `within` of side `a` lies at `(a * held + within) * block_bytes` and of lane `l` at
/// `sides * held * block_bytes + (l * held + within) * lane_bytes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StoreLayout {
    pub slots: usize,
    pub chunk_slots: usize,
    pub block_bytes: usize,
    /// The key/value sides a slot holds (`2 * layers`): arenas `0..sides`.
    pub sides: usize,
    /// The lanes a slot holds past its sides: arenas `sides..sides + lanes`.
    pub lanes: usize,
    /// The bytes of one lane's block.
    pub lane_bytes: usize,
}

/// **One piece of a run of store slots**: its chunk (`None`: the spare slot's buffer), its byte offset there, its first
/// slot from the run's and its slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StorePiece {
    pub chunk: Option<usize>,
    pub offset: usize,
    pub first: usize,
    pub length: usize,
}

impl StoreLayout {
    /// **The pieces of `count` consecutive slots from `slot` of arena `arena`** (a side `layer * 2 + side`, or a lane past
    /// the sides), cut at chunk boundaries; a slot past the store's is the spare slot, a piece of its own. An iterator: the
    /// ring's staging asks it every streamed step, so nothing is allocated.
    pub(crate) const fn pieces(&self, arena: usize, slot: usize, count: usize) -> StorePieces {
        StorePieces {
            layout: *self,
            layer_side: arena,
            slot,
            count,
            done: 0,
        }
    }

    /// **The bytes one slot of arena `arena` takes**: a lane's past the sides, a side's otherwise (every arena of a layout
    /// with no lane).
    pub(crate) const fn arena_bytes(&self, arena: usize) -> usize {
        if self.lanes > 0 && arena >= self.sides {
            self.lane_bytes
        } else {
            self.block_bytes
        }
    }

    /// **Where slot `within` of arena `arena` lies in a chunk of `held` slots** (the spare slot's buffer is a chunk of one):
    /// a side's slots first, `[side][slot]`, then a lane's past every side's, `[lane][slot]`.
    pub(crate) const fn offset(&self, arena: usize, held: usize, within: usize) -> usize {
        if self.lanes > 0 && arena >= self.sides {
            self.sides * held * self.block_bytes
                + ((arena - self.sides) * held + within) * self.lane_bytes
        } else {
            (arena * held + within) * self.block_bytes
        }
    }
}

/// The pieces [`StoreLayout::pieces`] answers, one at a time.
pub(crate) struct StorePieces {
    layout: StoreLayout,
    layer_side: usize,
    slot: usize,
    count: usize,
    done: usize,
}

impl Iterator for StorePieces {
    type Item = StorePiece;

    fn next(&mut self) -> Option<StorePiece> {
        if self.done >= self.count {
            return None;
        }
        let StoreLayout {
            slots, chunk_slots, ..
        } = self.layout;
        let (done, at) = (self.done, self.slot + self.done);
        if at >= slots {
            self.done += 1;
            return Some(StorePiece {
                chunk: None,
                offset: self.layout.offset(self.layer_side, 1, 0),
                first: done,
                length: 1,
            });
        }
        let (chunk, within) = (at / chunk_slots, at % chunk_slots);
        let held = chunk_slots.min(slots - chunk * chunk_slots);
        let length = (held - within).min(self.count - done).min(slots - at);
        self.done += length;
        Some(StorePiece {
            chunk: Some(chunk),
            offset: self.layout.offset(self.layer_side, held, within),
            first: done,
            length,
        })
    }
}

/// **The host bytes of a streamed engine's store**: for every attention layer, the keys and the values of the
/// `streamed_blocks` block ids past the resident prefix (and the one spare block), and the same slots of every lane past
/// them (`lanes`: the lanes and each lane's block bytes, the `Stream` engine's indexer lanes; none elsewhere), in registered
/// pages. The one figure the store is allocated by and the host charges under its RAM ceiling.
pub(super) const fn host_store_bytes(
    attention_layers: usize,
    streamed_blocks: usize,
    arena_block_bytes: usize,
    lanes: (usize, usize),
) -> u64 {
    (streamed_blocks as u64 + 1)
        * store_slot_bytes((2 * attention_layers, arena_block_bytes), lanes) as u64
}

/// **The registrations of a store of [`host_store_bytes`], one entry a piece**: the chunks [`HostStore`] registers its
/// `streamed_blocks` slots in (whole chunks of [`store_chunk_slots`] slots and the rest; one chunk of every slot for a
/// store read in place, `mapped`) and its spare slot, every slot its sides' and its lanes' bytes.
pub(super) fn host_store_pieces(
    attention_layers: usize,
    streamed_blocks: usize,
    arena_block_bytes: usize,
    lanes: (usize, usize),
    mapped: bool,
) -> Vec<u64> {
    let slot_bytes = store_slot_bytes((2 * attention_layers, arena_block_bytes), lanes) as u64;
    let chunk_slots = if mapped {
        streamed_blocks.max(1)
    } else {
        store_chunk_slots((slot_bytes as usize).max(1), streamed_blocks)
    };
    let whole = streamed_blocks / chunk_slots;
    let rest = streamed_blocks % chunk_slots;
    std::iter::repeat_n(chunk_slots as u64 * slot_bytes, whole)
        .chain((rest > 0).then_some(rest as u64 * slot_bytes))
        .chain(std::iter::once(slot_bytes))
        .collect()
}

/// The shape of a streamed engine's device buffers: the block of one pool side, the ring's slots, the ring table's rows of
/// `max_blocks` entries (at most the pool table's), the rows a seat past the ring steps at most and the floats of one
/// row's records.
#[derive(Clone, Copy, Debug)]
pub(super) struct DeviceShape {
    pub arena_block_bytes: usize,
    pub ring_slots: u32,
    pub max_blocks: usize,
    pub max_rows: usize,
    pub part_rows: u32,
    /// The floats of one row's records over the window's splits (a decode row's).
    pub row_records: usize,
    /// The floats of the records a seat past the ring keeps (at most `part_rows` rows of `row_records`).
    pub records_floats: usize,
}

/// **The card bytes a streamed engine holds beside its pools**: two rings of keys and values of `ring_slots` slots and the
/// spare one, the ring table and the spare slot's table (`max_rows` rows of `max_blocks` entries), and the records a
/// seat past the ring keeps from part to part (`records_floats`). The one figure they are allocated by and the working
/// set charges.
pub(super) const fn device_bytes(shape: DeviceShape) -> u64 {
    let rings = 2 * 2 * (shape.ring_slots as u64 + 1) * shape.arena_block_bytes as u64;
    let tables = 2 * 4 * (shape.max_blocks * shape.max_rows) as u64;
    rings + tables + 4 * shape.records_floats as u64
}

/// **Whether a ring made with `made` (slots, row groups, what it carries) is kept for a row `asked` the same at the row
/// groups the rings' road chose**: it is at least as large in every part, and its records also hold `own`, what the row
/// needs at the made ring's own row groups (the row groups a span past the ring is attended in, which
/// `Engine::rings_carry` asks): a ring of more row groups whose records a longer row outgrows is made again.
pub(super) const fn ring_kept(
    made: (u32, u32, Carries),
    asked: (u32, u32, Carries),
    own: Carries,
) -> bool {
    made.0 >= asked.0
        && made.1 >= asked.1
        && made.2.table_blocks >= asked.2.table_blocks
        && made.2.records_floats >= asked.2.records_floats
        && made.2.records_floats >= own.records_floats
}

impl Streaming {
    /// The card bytes this engine's streaming holds beside the pools.
    pub(super) fn device_bytes(&self) -> u64 {
        self.rings.as_ref().map_or(0, RingSide::bytes)
    }

    /// The card bytes the rings of `ring_slots` slots, row groups of `part_rows` rows and what they `carry` take
    /// ([`device_bytes`]).
    pub(super) const fn ring_bytes(&self, ring_slots: u32, part_rows: u32, carry: Carries) -> u64 {
        device_bytes(self.shape_of(ring_slots, part_rows, carry))
    }

    const fn shape_of(&self, ring_slots: u32, part_rows: u32, carry: Carries) -> DeviceShape {
        let records_most = part_rows as usize * self.row_records;
        DeviceShape {
            arena_block_bytes: self.arena_block_bytes,
            ring_slots,
            max_blocks: if carry.table_blocks < self.max_blocks {
                carry.table_blocks
            } else {
                self.max_blocks
            },
            max_rows: self.max_rows,
            part_rows,
            row_records: self.row_records,
            records_floats: if carry.records_floats < records_most {
                carry.records_floats
            } else {
                records_most
            },
        }
    }

    /// What the ring made carries (nothing with no ring made).
    pub(super) fn carries(&self) -> Carries {
        self.rings.as_ref().map_or(
            Carries {
                table_blocks: 0,
                records_floats: 0,
            },
            |side| Carries {
                table_blocks: side.table_blocks,
                records_floats: side.records_floats,
            },
        )
    }

    /// The floats of one row's records over the window's splits (a decode row's).
    pub(super) const fn row_records(&self) -> usize {
        self.row_records
    }

    /// The rows of a seat past the ring a row group holds at most (the cut's: the widest step's).
    pub(super) const fn part_rows_most(&self) -> u32 {
        self.part_rows
    }

    /// The ring's slots now (zero with no ring made).
    pub(super) fn ring_slots(&self) -> u32 {
        self.rings.as_ref().map_or(0, |side| side.ring_slots)
    }

    /// The rows of a seat past the ring one row group of the ring made holds (zero with no ring made).
    pub(super) fn part_rows(&self) -> u32 {
        self.rings.as_ref().map_or(0, |side| side.part_rows)
    }

    /// The ring slots the cut allows at most.
    pub(super) const fn ring_most(&self) -> u32 {
        self.ring_most
    }

    /// The rows of the steps so far that attended their seat's resident tail.
    #[cfg(test)]
    pub(super) const fn tail_rows(&self) -> u64 {
        self.tail_rows
    }

    /// The most rounds a streamed step's plan cut its attention into so far.
    #[cfg(test)]
    pub(super) const fn most_rounds(&self) -> usize {
        self.most_rounds
    }

    /// Whether the step in flight streams a row (it has a plan): a step of resident rows alone is the resident engine's.
    pub(super) const fn streams_this_step(&self) -> bool {
        self.plan.is_some()
    }

    /// **Holds the ring to `slots` slots and its row groups to `part_rows` rows** (a test's floor): the cut allows no more,
    /// and a ring made larger is made again at that size.
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(super) fn hold_ring_to(&mut self, slots: u32, part_rows: u32) -> R<()> {
        self.ring_most = slots;
        self.part_rows = part_rows.clamp(1, self.part_rows);
        if self
            .rings
            .as_ref()
            .is_some_and(|side| side.ring_slots > slots || side.part_rows > self.part_rows)
        {
            self.drop_rings()?;
            let carry = Carries {
                table_blocks: self.max_blocks,
                records_floats: self.part_rows as usize * self.row_records,
            };
            self.make_rings(slots, self.part_rows, carry, carry)?;
        }
        Ok(())
    }

    /// **Makes the card side with a ring of `ring_slots` slots** (at most the cut's), row groups of `part_rows` rows (at
    /// most the cut's) and what it is to `carry` (table rows and records, at most the cut's), or keeps one at least that
    /// large that also holds `own`, what the row needs at the kept ring's own row groups ([`ring_kept`]); another is
    /// given back first, once the copy stream has finished.
    ///
    /// # Errors
    /// A driver refusal: nothing is left made.
    pub(super) fn make_rings(
        &mut self,
        ring_slots: u32,
        part_rows: u32,
        carry: Carries,
        own: Carries,
    ) -> R<()> {
        let ring_slots = ring_slots.clamp(1, self.ring_most);
        // a row group is whole tiles of the prompt attention
        let tile = crate::emitter::kernels::paged_flash::PAGED_FLASH_ROWS.min(self.part_rows);
        let part_rows = part_rows.clamp(tile, self.part_rows);
        let carry = self.shape_of(ring_slots, part_rows, carry);
        if self.rings.as_ref().is_some_and(|side| {
            ring_kept(
                (
                    side.ring_slots,
                    side.part_rows,
                    Carries {
                        table_blocks: side.table_blocks,
                        records_floats: side.records_floats,
                    },
                ),
                (
                    ring_slots,
                    part_rows,
                    Carries {
                        table_blocks: carry.max_blocks,
                        records_floats: carry.records_floats,
                    },
                ),
                own,
            )
        }) {
            return Ok(());
        }
        self.drop_rings()?;
        self.rings = Some(RingSide::new(&self.card, carry)?);
        Ok(())
    }

    /// **Gives the card side back** once the copy stream has finished every copy; the next streaming seat makes it again.
    ///
    /// # Errors
    /// A driver refusal while waiting.
    pub(super) fn drop_rings(&mut self) -> R<()> {
        if self.rings.is_some() {
            self.copy.synchronize().map_err(fail)?;
            self.rings = None;
        }
        Ok(())
    }

    /// The bytes of host memory the store has registered now (the host prices the whole grant).
    pub(super) fn host_bytes(&self) -> u64 {
        self.store.registered_bytes()
    }

    /// The host bytes the streaming registers at most: the store's every slot and the spare one ([`host_store_bytes`]), and
    /// the staging sets a disk tier's stage window pinned beside it.
    pub(super) fn host_capacity(&self) -> u64 {
        host_store_bytes(
            self.attention_layers,
            self.store.slots,
            self.arena_block_bytes,
            self.store.lanes,
        ) + self.tier.as_ref().map_or(0, |tier| {
            tier.sets.iter().flatten().map(|set| set.len() as u64).sum()
        })
    }

    /// The streaming of a pool of `pool_blocks` whose first `resident_blocks` are the card's, its card side made now
    /// (`rings_now`) or where a seat first streams; its store's slots hold `lanes` lanes past the attention layers' sides
    /// ([`StoreLayout`]).
    pub(super) fn new(
        card: &Arc<Card>,
        resident_blocks: u32,
        shape: DeviceShape,
        (pool_blocks, attention_layers, lanes): (usize, usize, (usize, usize)),
        (rings_now, in_place): (bool, bool),
    ) -> R<Self> {
        let DeviceShape {
            arena_block_bytes,
            ring_slots,
            max_blocks,
            max_rows,
            part_rows,
            row_records,
            ..
        } = shape;
        let streamed_blocks = pool_blocks
            .checked_sub(resident_blocks as usize)
            .ok_or_else(|| EngineError("the resident prefix is longer than the pool".into()))?;
        let store = HostStore::new(
            card,
            (attention_layers, arena_block_bytes),
            lanes,
            streamed_blocks,
            in_place,
        )?;
        let event = || card.create_event().map_err(fail);
        Ok(Self {
            card: Arc::clone(card),
            resident_blocks,
            ring_most: ring_slots,
            arena_block_bytes,
            max_blocks,
            max_rows,
            attention_layers,
            store,
            rings: if rings_now {
                Some(RingSide::new(card, shape)?)
            } else {
                None
            },
            part_rows,
            row_records,
            copy: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            ready: [event()?, event()?],
            consumed: [event()?, event()?],
            begun: event()?,
            finished: event()?,
            plan: None,
            seat_reach: Vec::new(),
            tier: None,
            stage_slots_most: 0,
            staged_seat: None,
            one_depth: None,
            in_place_parts: Vec::new(),
            in_place_blocks: std::collections::BTreeSet::new(),
            #[cfg(test)]
            fail_tier_read_at: std::cell::Cell::new(None),
            #[cfg(test)]
            tail_rows: 0,
            #[cfg(test)]
            most_rounds: 0,
            marks: RefCell::new(CopyMarks {
                card: Arc::clone(card),
                on: crate::diagnostics::copy_clock_on(),
                clock: crate::diagnostics::copy_clock_on(),
                pairs: Vec::new(),
                used: 0,
                bytes: 0,
                kinds: [0; 5],
                copies: 0,
                span_blocks: 0,
                staged_blocks: 0,
                spans: Vec::new(),
                steps: 0,
                open: false,
                since: None,
                plain: None,
            }),
        })
    }

    /// The host store of attention layer `layer`: its keys and values of the slots `[0, count)`, gathered (a slot of a
    /// chunk not registered reads zeros).
    #[cfg(test)]
    pub(super) fn host(&self, layer: usize, count: usize) -> (Vec<u8>, Vec<u8>) {
        let mut sides = (
            vec![0_u8; count * self.arena_block_bytes],
            vec![0_u8; count * self.arena_block_bytes],
        );
        for (side, out) in [(0, &mut sides.0), (1, &mut sides.1)] {
            for slot in 0..count {
                let _ = self
                    .store
                    .pieces((layer, side), slot, 1, |buffer, offset, _, _| {
                        out[slot * self.arena_block_bytes..(slot + 1) * self.arena_block_bytes]
                            .copy_from_slice(
                                &buffer.as_slice()[offset..offset + self.arena_block_bytes],
                            );
                        Ok(())
                    });
            }
        }
        sides
    }

    /// The host store's layout ([`StoreLayout`]).
    pub(super) const fn store_layout(&self) -> StoreLayout {
        self.store.layout()
    }

    /// **The pinned buffer a store piece lies in** (`None`: the spare slot's).
    ///
    /// # Errors
    /// A chunk not registered yet.
    pub(super) fn store_buffer(&self, chunk: Option<usize>) -> R<&PinnedBuffer> {
        match chunk {
            None => Ok(&self.store.spare),
            Some(chunk) => self
                .store
                .chunks
                .get(chunk)
                .map(|chunk| &**chunk)
                .ok_or_else(|| {
                    EngineError(format!("chunk {chunk} of the host store is not registered"))
                }),
        }
    }

    /// **The host store's chunks as shared owners**: what the disk tier's queue holds, so its pages outlive its thread.
    pub(super) fn store_chunk_owners(&self) -> Vec<Arc<PinnedBuffer>> {
        self.store.chunks.iter().map(Arc::clone).collect()
    }

    /// The store chunks registered now.
    pub(super) fn store_chunks(&self) -> usize {
        self.store.chunks.len()
    }

    /// The first block id the host store holds: the pool's block range (every id below it is a block of the card).
    pub(super) const fn resident_blocks(&self) -> u32 {
        self.resident_blocks
    }

    /// **Where the attention reads layer `layer`'s blocks of a store read in place**: its keys' and values' bases (slot
    /// 0 of the layer's sides in the store's one mapped chunk, laid out `[layer][side][slot]`) and the first store id;
    /// `None` for a store the card only copies (or a layer past the store's).
    pub(super) fn read_in_place(&self, layer: usize) -> Option<(u64, u64, u32)> {
        let base = self.store.mapped?;
        if layer >= self.attention_layers {
            return None;
        }
        let side = |side: usize| {
            base + ((layer * 2 + side) * self.store.chunk_slots * self.arena_block_bytes) as u64
        };
        Some((side(0), side(1), self.resident_blocks))
    }

    /// **Where lane `lane`'s blocks of a store read in place lie** (the `Stream` engine's indexer lanes): slot 0 of the
    /// lane's region in the store's one mapped chunk, past every side's slots ([`StoreLayout::offset`]), a slot a lane's
    /// block bytes from it, and the first store id; `None` for a store the card only copies, or a lane past the store's.
    pub(super) fn lane_in_place(&self, lane: usize) -> Option<(u64, u32)> {
        let base = self.store.mapped?;
        let at = self.lane_source(lane)?;
        Some((base + at as u64, self.resident_blocks))
    }

    /// Whether the store is read in place ([`Self::read_in_place`]): its passes plan no ring.
    pub(super) const fn reads_in_place(&self) -> bool {
        self.store.mapped.is_some()
    }

    /// **A store read in place's one chunk, and where layer `layer`'s keys and values lie in it at slot zero**, with the
    /// bytes of a slot of one side: what a staged pass copies from ([`super::staged_reads`]); `None` for a store the card
    /// only copies out of and into, or a layer past the store's.
    pub(super) fn store_source(
        &self,
        layer: usize,
    ) -> Option<(&PinnedBuffer, usize, usize, usize)> {
        self.store.mapped?;
        if layer >= self.attention_layers {
            return None;
        }
        let chunk = self.store.chunks.first()?;
        let side =
            |side: usize| (layer * 2 + side) * self.store.chunk_slots * self.arena_block_bytes;
        Some((chunk, side(0), side(1), self.arena_block_bytes))
    }

    /// **Where lane `lane`'s slot zero lies in a store read in place's one chunk** ([`Self::lane_in_place`]'s offset): what a
    /// staged pass copies a layer's lanes from; `None` for a store the card only copies, or a lane past the store's.
    pub(super) fn lane_source(&self, lane: usize) -> Option<usize> {
        self.store.mapped?;
        let layout = self.store.layout();
        (lane < layout.lanes).then(|| layout.offset(layout.sides + lane, layout.chunk_slots, 0))
    }

    /// The bytes of one block of one pool side.
    pub(super) const fn block_bytes(&self) -> usize {
        self.arena_block_bytes
    }

    /// Holds a staging set to `slots` blocks at most: what the host store's cut left of role 19's bytes for the sets.
    pub(super) const fn reserve_stage_sets(&mut self, slots: u32) {
        self.stage_slots_most = slots;
    }

    /// The seat the pool stages from the disk tier now (`None`: none).
    pub(super) const fn stage_seat(&mut self, seat: Option<u32>) {
        self.staged_seat = seat;
    }

    /// The seat the pool stages from the disk tier now.
    pub(super) const fn staged_seat(&self) -> Option<u32> {
        self.staged_seat
    }

    /// **Opens the staged seat's reads of the disk tier under `deep`** for a stage window of `window` blocks: two staging
    /// sets of a ring load's blocks at most (the ring's slots, the window's and the reservation's least), each a block of
    /// keys and of values a slot, pinned, touched and registered here (the card only copies out of them; the 3090's driver
    /// refuses a read-only registration, `CUDA_ERROR_NOT_SUPPORTED`), owned by the places the tier's reader writes. Answers the window the sets carry: `window`, or the sets' slots where the reservation
    /// cut them below a load's most; zero, with nothing made, where no set slot is reserved.
    ///
    /// # Errors
    /// A second opening, the driver's refusal of a set, a queue given up, or a queue that reads no window.
    pub(super) fn open_tier_stage(
        &mut self,
        deep: &super::deep_store::NvidiaDeepQueue,
        window: usize,
    ) -> R<usize> {
        if self.tier.is_some() {
            return Err(EngineError(
                "a second stage window over one disk tier".into(),
            ));
        }
        if let Err(refusal) = self.card.stream_wait_gate() {
            return Err(EngineError(format!(
                "a stage window on a card whose copy stream does not wait on a host word (kv_stage_gate \
                 refused:{refusal})"
            )));
        }
        let load_most = self
            .ring_most
            .min(u32::try_from(window).unwrap_or(u32::MAX));
        let slots = load_most.min(self.stage_slots_most);
        if slots == 0 {
            eprintln!(
                "tenta-backend-nvidia kv_stage_sets slots=0 window={window} reserved={} cut=\"no staging set fits \
                 beside the host store\"",
                self.stage_slots_most
            );
            return Ok(0);
        }
        let started = Instant::now();
        let set_bytes = slots as usize * self.arena_block_bytes;
        let mut buffers = Vec::with_capacity(2 * STAGE_SETS);
        for _ in 0..2 * STAGE_SETS {
            buffers.push(Arc::new(self.card.alloc_pinned(set_bytes).map_err(fail)?));
        }
        let places = crate::driver::PinnedPlaces::of(buffers.clone());
        let firsts = places.firsts();
        let sets = [[firsts[0], firsts[1]], [firsts[2], firsts[3]]];
        let reads = StageReads::over(deep, Arc::new(places), sets)
            .map_err(|refusal| EngineError(format!("the staged seat's tier reads: {refusal}")))?
            .ok_or_else(|| {
                EngineError(
                    "the key/value disk tier's queue reads no window: no seat is staged from it"
                        .into(),
                )
            })?;
        let event = || self.card.create_event().map_err(fail);
        let landed = [event()?, event()?];
        let [keys0, values0, keys1, values1]: [Arc<PinnedBuffer>; 4] = buffers
            .try_into()
            .map_err(|_| EngineError("the staging sets".into()))?;
        eprintln!(
            "tenta-backend-nvidia kv_stage_sets slots={slots} sets={STAGE_SETS} bytes={} window={window} \
             register_ms={:.1}",
            2 * STAGE_SETS * set_bytes,
            started.elapsed().as_secs_f64() * 1e3
        );
        self.tier = Some(TierStage {
            tier: Arc::clone(deep.geometry()),
            reads,
            sets: [[keys0, values0], [keys1, values1]],
            slots,
            landed,
            took: RefCell::new(StageTook::default()),
            pass: RefCell::new(StagedPass::default()),
        });
        Ok(if slots < load_most {
            slots as usize
        } else {
            window
        })
    }

    /// Makes the next staged pass's read of load `load` fail (a card test's hook).
    #[cfg(test)]
    pub(super) fn fail_tier_read_at(&self, load: Option<usize>) {
        self.fail_tier_read_at.set(load);
    }

    /// The staged passes and the tier's blocks they read so far (a diagnostic of tests).
    #[cfg(test)]
    pub(super) fn staged_took(&self) -> Option<StageTook> {
        self.tier.as_ref().map(|stage| *stage.took.borrow())
    }

    /// The disk tier's geometry where a stage window reads it, or the one-depth tier's (the store's whole range).
    fn tier(&self) -> Option<&KvDiskGeometry> {
        self.tier.as_ref().map(|stage| &*stage.tier).or_else(|| {
            self.one_depth
                .as_ref()
                .map(super::tier_store::OneDepthReads::tier)
        })
    }

    /// **Reads every store id of this pool from the one-depth tier** (`engine::tier_store`): the tier's first id is the
    /// card's block count, so no store id is a host slot.
    ///
    /// # Errors
    /// A second tier, or a tier that does not start at the card's last block.
    pub(super) fn open_one_depth(&mut self, reads: super::tier_store::OneDepthReads) -> R<()> {
        if self.tier.is_some() || self.one_depth.is_some() {
            return Err(EngineError(
                "a second key/value disk tier on one streaming".into(),
            ));
        }
        if reads.tier().first != self.resident_blocks {
            return Err(EngineError(format!(
                "the one-depth tier starts at id {} and the card holds {} blocks",
                reads.tier().first,
                self.resident_blocks
            )));
        }
        self.one_depth = Some(reads);
        Ok(())
    }

    /// Plans the step of `rows` (each seat's rows contiguous or not, a seat's table the same in every row of it) and
    /// queues the first attention layer's staging (after the work `compute` holds, so the copies read what it left). A
    /// seat whose blocks the step reads are all resident stages nothing and is read and written in the layer's own
    /// pool; the ring span of any other seat starts at the last block, at or before both the end of its resident prefix
    /// and the first block the step writes, that every split of its rows in the step divides, and ends at the first
    /// split boundary at or past its last host block ([`KvStreamPlan::of_tail_in_place`]). Every block of the span is in
    /// the ring: a host block copied from the host store, a resident one (a chunk across the resident prefix, a prefix
    /// that is not a whole number of splits, a resident block between host ones) from the layer's pool, each written
    /// back where it lives. The blocks past the span (the seat's resident tail: the room road spills a seat's oldest
    /// blocks, so a stretched seat's host blocks come first) stay in the pool and are attended there.
    ///
    /// # Errors
    /// A ring too small for the step's distinct blocks, a ring span whose end a row's own split does not divide (the
    /// tail would start inside a split), or a driver refusal.
    pub(super) fn begin_step(
        &mut self,
        rows: &[StreamRow<'_>],
        (kv_heads, target): (u32, crate::kernel::Target),
        compute: &Stream,
        pools: &[LayerPool<'_>],
        in_place_rows: bool,
    ) -> R<()> {
        self.in_place_parts.clear();
        self.in_place_blocks.clear();
        let side = self.rings.as_ref();
        let geometry = StreamGeometry {
            store_first: self.resident_blocks,
            block_positions: super::CUDA_POOL_BLOCK_POSITIONS,
            window_slots: self.ring_slots(),
            part_rows: side.map_or(0, |side| side.part_rows),
            table_blocks: side.map_or(0, |side| side.table_blocks),
            max_rows: self.max_rows,
        };
        let planned = KvStreamPlan::of_tail_in_place(rows, geometry, |len| {
            crate::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split(
                target, kv_heads, len,
            )
        })
        .map_err(|refusal| EngineError(refusal.to_string()))?;
        let Some(plan) = planned else {
            self.plan = None;
            return Ok(());
        };
        tail_on_the_split_grid(&plan)?;
        refuse_tier_write_back(
            plan.rounds.iter().flat_map(|round| &round.write_back),
            self.tier(),
        )?;
        // **the reads in place** (the one-depth tier's file mapped, a pass whose rows take the one-row attention): the
        // rows' pool table entries over their parts read in place name the tier slots ([`Self::pool_table_cut`]), and
        // the blocks no row reads from the ring are not staged
        if in_place_rows
            && let Some(reads) = self.one_depth.as_ref()
            && reads.mapped().is_some()
        {
            let reads = in_place_reads(rows, &plan, reads.tier(), self.max_blocks);
            if reads.parts.iter().any(|parts| !parts.is_empty()) {
                #[cfg(test)]
                READ_IN_PLACE_BLOCKS.fetch_add(
                    (reads.blocks.len() * self.attention_layers) as u64,
                    std::sync::atomic::Ordering::Relaxed,
                );
                self.in_place_parts = reads.parts;
                self.in_place_blocks = reads.blocks;
            }
        }
        if let Some(stage) = self.tier.as_ref() {
            *stage.pass.borrow_mut() = StagedPass {
                begun: Some(Instant::now()),
                ..StagedPass::default()
            };
        }
        let mut reach = std::collections::BTreeMap::<u32, u32>::new();
        for row in rows {
            let seat = reach.entry(row.slot).or_insert(0);
            *seat = (*seat).max(row.position + 1);
        }
        self.seat_reach = rows.iter().map(|row| reach[&row.slot]).collect();
        #[cfg(test)]
        {
            self.tail_rows += plan
                .stream_until
                .iter()
                .zip(&plan.row_position)
                .filter(|(until, position)| **until != NOT_STREAMED && **until <= **position)
                .count() as u64;
            self.most_rounds = self.most_rounds.max(plan.rounds.len());
        }
        self.rings
            .as_ref()
            .ok_or_else(|| EngineError("the streaming rings are not made".into()))?
            .table
            .write(
                &plan
                    .table
                    .iter()
                    .flat_map(|slot| slot.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .map_err(fail)?;
        self.plan = Some(plan);
        // the first layer's copies read the pools and the host store as the work queued before the step left them
        self.begun.record(Some(compute)).map_err(fail)?;
        self.copy.wait_event(&self.begun).map_err(fail)?;
        self.clock_begin(compute);
        self.stage(0, pools)
    }

    /// **The cut of pass row `row`'s pool table** (`4 * max_blocks` bytes, [`PoolTableCut::apply`]): the entries over its
    /// ring span at block zero, a block every layer's pool holds: the resident span's launches attend no position there,
    /// but the kernels read the block ids of the key tile ahead of the one they attend, and a host block's id is past the
    /// layer's pool (its resident blocks alone). Only the entries of the seat's resident tail, from the span's end to the
    /// seat's reach in the step, are left as they are: the tail's launches and the rows' writes go through them, and every
    /// row of a seat keeps the same table (a prompt tile reads its rows' keys through one). `None` for a resident row,
    /// whose table is left as it is. **A row that reads parts in place** ([`in_place_reads`]) keeps its span's ids: its
    /// launches over the pool table carry the tier's bases, so a tier id is read over the mapping, never past the pool.
    pub(super) fn pool_table_cut(&self, row: usize) -> Option<PoolTableCut> {
        pool_table_cut_of(
            self.plan.as_ref()?,
            &self.seat_reach,
            &self.in_place_parts,
            row,
        )
    }

    /// **Clears the step's plan**: a pass none of whose rows reaches below the card (`begin_streamed_step`) is the
    /// resident pass, as [`Self::begin_step`] leaves it where [`KvStreamPlan::of_tail_in_place`] plans none.
    pub(super) fn clear_plan(&mut self) {
        self.plan = None;
        self.in_place_parts.clear();
        self.in_place_blocks.clear();
    }

    /// The rows the window table holds, the plan's bound ([`StreamGeometry::max_rows`]).
    pub(super) const fn max_rows(&self) -> usize {
        self.max_rows
    }

    /// **Whether the step planned last streams a row** (its plan names a ring span; none where every row is resident).
    pub(super) const fn streams_a_row(&self) -> bool {
        self.plan.is_some()
    }

    /// The rounds every attention layer of the step runs its attention in (one where nothing is streamed).
    pub(super) fn rounds(&self) -> usize {
        self.plan.as_ref().map_or(1, |plan| plan.rounds.len())
    }

    /// The step's load of round `round` of attention layer `layer` ([`KvStreamPlan::load_of`]): loads are staged in this
    /// order, each into its window's ring ([`KvStreamPlan::window_of`]).
    fn load(&self, layer: usize, round: usize) -> usize {
        self.plan
            .as_ref()
            .map_or(layer + round, |plan| plan.load_of(layer, round))
    }

    /// The ring of round `round` of attention layer `layer` (the `layer`-th attention layer of the pass), or `None` when
    /// every row of the step is resident.
    pub(super) fn layer(&self, layer: usize, round: usize) -> Option<LayerRing<'_>> {
        let plan = self.plan.as_ref()?;
        let side = self.rings.as_ref()?;
        let ring = &side.rings[KvStreamPlan::window_of(self.load(layer, round))];
        Some(LayerRing {
            table_blocks: side.table_blocks as u32,
            rows: plan.rounds[round].rows,
            part: plan.rounds[round].part,
            ring_from: &plan.stream_from,
            ring_until: &plan.stream_until,
            decode_first_split: &plan.decode_first_split,
            row_split: &plan.row_split,
            row_position: &plan.row_position,
            keys: &ring.keys,
            values: &ring.values,
            table: &side.table,
            scratch: &side.scratch,
            records: &side.records,
            records_floats: side.records_floats,
            row_records: self.row_records,
            in_place: self.in_place_of(layer),
        })
    }

    /// **The one-depth tier's file mapped, with the tier's geometry** (`None` where its blocks take the bounce sets):
    /// every tier block a step stages is then copied by the card from the mapping ([`Self::copies`]).
    fn mapped_tier(&self) -> Option<(&super::tier_store::MappedTier, &KvDiskGeometry)> {
        let reads = self.one_depth.as_ref()?;
        Some((reads.mapped()?, reads.tier()))
    }

    /// **What attention layer `layer` reads in place** ([`InPlaceSpan`]): `None` where no row of the step reads a part
    /// in place.
    fn in_place_of(&self, layer: usize) -> Option<InPlaceSpan<'_>> {
        if self.in_place_parts.is_empty() {
            return None;
        }
        let reads = self.one_depth.as_ref()?;
        let (keys, values) = reads.mapped()?.layer_bases(reads.tier(), layer)?;
        Some(InPlaceSpan {
            keys,
            values,
            tier_from: reads.tier().first,
            parts: &self.in_place_parts,
        })
    }

    /// **`run` cut where its blocks' home changes** ([`parts_by_home`]), with the blocks every row reads in place left
    /// out (`in_place_blocks`): no read into a bounce set and no copy into the ring for them.
    fn staged_parts(&self, run: StagedRun) -> Vec<StagedRun> {
        let parts = parts_by_home(run, self.resident_blocks, self.tier());
        if self.in_place_blocks.is_empty() {
            return parts;
        }
        let mut staged = Vec::with_capacity(parts.len());
        for part in parts {
            let mut done = 0;
            while done < part.count {
                let skipped = |at: u32| self.in_place_blocks.contains(&(part.store_first + at));
                if skipped(done) {
                    done += 1;
                    continue;
                }
                let count = (done..part.count).take_while(|at| !skipped(*at)).count() as u32;
                staged.push(StagedRun {
                    store_first: part.store_first + done,
                    slot_first: part.slot_first + done,
                    count,
                });
                done += count;
            }
        }
        staged
    }

    /// Queues the copies of load `load` (a round of an attention layer) into its ring on the copy stream and the event
    /// that says they landed: the runs of host blocks from the host store, the runs of resident blocks from the layer's
    /// pool.
    fn stage(&self, load: usize, pools: &[LayerPool<'_>]) -> R<()> {
        let staged = self.read_tier(load)?;
        self.copies(load, pools, false)?;
        if staged && let Some(stage) = self.tier.as_ref() {
            stage.landed[load % STAGE_SETS]
                .record(Some(&self.copy))
                .map_err(fail)?;
        }
        // a bounce set is read into again only once the copies out of it landed
        if staged && let Some(reads) = self.one_depth.as_ref() {
            reads.landed(load).record(Some(&self.copy)).map_err(fail)?;
        }
        self.ready[KvStreamPlan::window_of(load)]
            .record(Some(&self.copy))
            .map_err(fail)
    }

    /// **The tier's runs of load `load`**, in the order [`Self::copies`] copies them: each run of tier blocks with the
    /// staging slots it takes, the set's slots in that order from zero.
    fn tier_runs(&self, load: usize) -> Vec<StagedRun> {
        let Some(plan) = self.plan.as_ref() else {
            return Vec::new();
        };
        let Some((_, round)) = plan.layer_and_round_of(load) else {
            return Vec::new();
        };
        // a mapped tier's blocks are copied by the card from the mapping (`copies`): none is read into a bounce set
        if self.mapped_tier().is_some() {
            return Vec::new();
        }
        let mut staging = 0;
        let mut runs = Vec::new();
        for run in &plan.rounds[round].stage_in {
            for part in self.staged_parts(*run) {
                if on_the_tier(self.tier(), part.store_first) {
                    runs.push(StagedRun {
                        slot_first: staging,
                        ..part
                    });
                    staging += part.count;
                }
            }
        }
        runs
    }

    /// **Reads load `load`'s tier blocks into its staging set** on this thread, once the copies out of the set's last
    /// load landed: `false` for a load with no block on the tier.
    ///
    /// # Errors
    /// More tier blocks than a set holds, the driver's refusal of the wait, or the tier's refusal of a read; the step is
    /// then lost (loads may be queued behind it).
    fn read_tier(&self, load: usize) -> R<bool> {
        if let Some(reads) = self.one_depth.as_ref() {
            let Some((layer, _)) = self
                .plan
                .as_ref()
                .and_then(|plan| plan.layer_and_round_of(load))
            else {
                return Ok(false);
            };
            let runs = self.tier_runs(load);
            if runs.is_empty() {
                return Ok(false);
            }
            reads.read(load, layer, &runs)?;
            return Ok(true);
        }
        let (Some(stage), Some(plan)) = (self.tier.as_ref(), self.plan.as_ref()) else {
            return Ok(false);
        };
        let Some((layer, _)) = plan.layer_and_round_of(load) else {
            return Ok(false);
        };
        let runs = self.tier_runs(load);
        if runs.is_empty() {
            return Ok(false);
        }
        let blocks: u32 = runs.iter().map(|run| run.count).sum();
        if blocks > stage.slots {
            return Err(EngineError(format!(
                "load {load} stages {blocks} blocks of the key/value disk tier and a staging set holds {}",
                stage.slots
            )));
        }
        let mut pass = stage.pass.borrow_mut();
        let waited = Instant::now();
        stage.landed[load % STAGE_SETS]
            .synchronize()
            .map_err(fail)?;
        pass.gate += waited.elapsed();
        let arena = |side: usize| {
            u32::try_from(2 * layer + side)
                .map(ArenaId)
                .map_err(|_| EngineError("an arena past a word".into()))
        };
        let reading = Instant::now();
        #[cfg(test)]
        if self.fail_tier_read_at.get() == Some(load) {
            return Err(EngineError(format!(
                "the staged seat's read of attention layer {layer} from the key/value disk tier (load {load}): an \
                 injected failure of the tier's read"
            )));
        }
        stage
            .reads
            .load(load, [arena(0)?, arena(1)?], &runs)
            .map_err(|error| {
                EngineError(format!(
                    "the staged seat's read of attention layer {layer} from the key/value disk tier (load {load}): \
                     {error}"
                ))
            })?;
        pass.read += reading.elapsed();
        pass.staged = true;
        if layer == 0 {
            pass.runs.extend_from_slice(&runs);
        }
        Ok(true)
    }

    /// **Closes a step that read the disk tier**: a staged pass is never left in flight (its copies out of the sets and
    /// its write-backs are waited here), and every [`tenta_pool_runtime::stage_reads::STAGE_LINE_EVERY`] passes the
    /// `kv_stage` line goes to stderr.
    ///
    /// # Errors
    /// The driver's refusal of the wait.
    fn close_staged_pass(&self) -> R<()> {
        let Some(stage) = self.tier.as_ref() else {
            return Ok(());
        };
        let pass = std::mem::take(&mut *stage.pass.borrow_mut());
        let (Some(begun), true) = (pass.begun, pass.staged) else {
            return Ok(());
        };
        self.finished.synchronize().map_err(fail)?;
        if let Some(line) = stage.took.borrow_mut().pass(
            "tenta-backend-nvidia",
            &pass.runs,
            pass.read,
            pass.gate,
            begun.elapsed(),
        ) {
            eprintln!("{line}");
        }
        Ok(())
    }

    /// Queues the copy stream's wait for load `load`'s last reader, then the write-back of the blocks it wrote (to the
    /// host store, or a resident block to the layer's pool): the ring is free for the next copies once both are queued
    /// ahead of them.
    fn write_back(&self, load: usize, pools: &[LayerPool<'_>]) -> R<()> {
        self.copy
            .wait_event(&self.consumed[KvStreamPlan::window_of(load)])
            .map_err(fail)?;
        self.copies(load, pools, true)
    }

    /// The copies of load `load`: its round's runs into its ring, or (`back`) the runs it wrote out of it.
    fn copies(&self, load: usize, pools: &[LayerPool<'_>], back: bool) -> R<()> {
        let Some(plan) = self.plan.as_ref() else {
            return Ok(());
        };
        let Some((layer, round)) = plan.layer_and_round_of(load) else {
            return Ok(());
        };
        let round = &plan.rounds[round];
        let ring = &self
            .rings
            .as_ref()
            .ok_or_else(|| EngineError("the streaming rings are not made".into()))?
            .rings[KvStreamPlan::window_of(load)];
        let (keys, values) = pools[layer];
        self.mark(true)?;
        // the staging slot of the load's next tier block: `tier_runs` hands them out in this order
        let mut staging = 0_usize;
        for run in if back {
            &round.write_back
        } else {
            &round.stage_in
        } {
            self.copy_run(*run, back, |part| {
                let home = self.home(part);
                let (at, length) = (
                    part.slot_first as usize * self.arena_block_bytes,
                    part.count as usize * self.arena_block_bytes,
                );
                for (index, (side, pool)) in [(&ring.keys, keys), (&ring.values, values)]
                    .into_iter()
                    .enumerate()
                {
                    let slot = side.view(at, length).map_err(fail)?;
                    // a host part is copied a chunk piece at a time, any other part in one copy
                    let mut copies = 1;
                    match home {
                        Home::Deep if !back && let Some((mapped, tier)) = self.mapped_tier() => {
                            mapped.copy_run(
                                tier,
                                (layer, index),
                                (part.store_first - tier.first, part.count),
                                &slot,
                                &self.copy,
                            )?;
                        }
                        Home::Deep => {
                            let set = match (self.tier.as_ref(), self.one_depth.as_ref()) {
                                (Some(stage), _) if !back => Some(&*stage.sets[load % STAGE_SETS][index]),
                                (None, Some(reads)) if !back => Some(reads.set(load, index)),
                                _ => None,
                            }
                            .ok_or_else(|| {
                                EngineError(format!(
                                    "block id {} of the key/value disk tier has no staging set to copy it {}",
                                    part.store_first,
                                    if back { "back to" } else { "from" }
                                ))
                            })?;
                            slot.write_async(set, staging * self.arena_block_bytes, &self.copy)
                                .map_err(fail)?;
                        }
                        Home::Host(first) => self.store.pieces(
                            (layer, index),
                            first,
                            part.count as usize,
                            |host, offset, from, count| {
                                copies += u64::from(from > 0);
                                let ring_slot = side
                                    .view(
                                        at + from * self.arena_block_bytes,
                                        count * self.arena_block_bytes,
                                    )
                                    .map_err(fail)?;
                                if back {
                                    ring_slot.read_async(host, offset, &self.copy)
                                } else {
                                    ring_slot.write_async(host, offset, &self.copy)
                                }
                                .map_err(fail)
                            },
                        )?,
                        Home::Pool(offset) => {
                            if back {
                                pool.view(offset, length)
                                    .and_then(|block| slot.copy_to_async(&block, &self.copy))
                            } else {
                                pool.view(offset, length)
                                    .and_then(|block| block.copy_to_async(&slot, &self.copy))
                            }
                            .map_err(fail)?;
                        }
                    }
                    let kind = match (home, back) {
                        (Home::Host(_), false) => 0,
                        (Home::Pool(_), false) => 1,
                        (Home::Deep, _) => 2,
                        (Home::Host(_), true) => 3,
                        (Home::Pool(_), true) => 4,
                    };
                    self.count(kind, length as u64, copies);
                }
                if matches!(home, Home::Deep) {
                    staging += part.count as usize;
                }
                Ok(())
            })?;
        }
        self.mark(false)?;
        Ok(())
    }

    /// Counts `bytes` of kind `kind` ([`CLOCK_KINDS`]) in `copies` copies, when timing is on.
    fn count(&self, kind: usize, bytes: u64, copies: u64) {
        let mut marks = self.marks.borrow_mut();
        if marks.on {
            marks.bytes += bytes;
            marks.kinds[kind] += bytes;
            marks.copies += copies;
        }
    }

    /// Under the instrument, records the step's begin on the compute stream (the first of a line's steps starts the
    /// host's clock). A step that began and never ended was lost: the line's figures are dropped and it starts again.
    /// The instrument never fails a step: a refusal of its own is printed and the line starts again.
    fn clock_begin(&self, compute: &Stream) {
        let mut marks = self.marks.borrow_mut();
        if !marks.clock {
            return;
        }
        if marks.open {
            marks.restart();
        }
        if let Err(why) = marks.begin(compute) {
            eprintln!("tenta-backend-nvidia copy_clock refused=\"{why}\"");
            marks.restart();
            return;
        }
        if let Some(plan) = self.plan.as_ref() {
            let block = CUDA_POOL_BLOCK_POSITIONS;
            marks.span_blocks += plan
                .stream_from
                .iter()
                .zip(&plan.stream_until)
                .filter(|(from, _)| **from != NOT_STREAMED)
                .map(|(from, until)| u64::from(until.saturating_sub(*from) / block))
                .sum::<u64>();
            marks.staged_blocks += plan
                .rounds
                .iter()
                .flat_map(|round| &round.stage_in)
                .map(|run| u64::from(run.count))
                .sum::<u64>();
        }
    }

    /// Under the instrument, records the step's end on the copy stream (after its last write-back) and prints a line
    /// every [`CLOCK_STEPS`] steps; a refusal of its own is printed and the line starts again, never the step's.
    fn clock_end(&self) {
        let mut marks = self.marks.borrow_mut();
        if !marks.clock || !marks.open {
            return;
        }
        let step = marks.steps;
        if let Err(why) = marks.spans[step].1.record(Some(&self.copy)) {
            eprintln!("tenta-backend-nvidia copy_clock refused=\"{why}\"");
            marks.restart();
            return;
        }
        marks.open = false;
        marks.steps += 1;
        if marks.steps < CLOCK_STEPS {
            return;
        }
        match self.clock_line(&mut marks) {
            Ok(line) => eprintln!("{line}"),
            Err(why) => eprintln!("tenta-backend-nvidia copy_clock refused=\"{why}\""),
        }
        marks.restart();
    }

    /// The instrument's line over the steps of `marks`, once the last step's copies landed (the plain copies' rates
    /// measured at the first line).
    ///
    /// # Errors
    /// The driver's refusal of a wait or an event's time.
    fn clock_line(&self, marks: &mut CopyMarks) -> R<String> {
        let steps = marks.steps;
        marks.spans[steps - 1].1.synchronize().map_err(fail)?;
        let wall = marks
            .since
            .map_or(0.0, |since| since.elapsed().as_secs_f64() * 1e3);
        let mut span = 0.0;
        for (start, end) in &marks.spans[..steps] {
            span += f64::from(end.elapsed_ms_since(start).map_err(fail)?);
        }
        let mut busy = 0.0;
        for (start, end) in &marks.pairs[..marks.used] {
            busy += f64::from(end.elapsed_ms_since(start).map_err(fail)?);
        }
        if marks.plain.is_none() {
            marks.plain = Some(
                self.plain_rates(&marks.card)
                    .unwrap_or_else(|why| format!("plain=refused:\"{why}\"")),
            );
        }
        let per = |count: u64| count / steps as u64;
        let kinds: Vec<String> = CLOCK_KINDS
            .iter()
            .zip(marks.kinds)
            .map(|(name, bytes)| format!("{name}={}", per(bytes)))
            .collect();
        Ok(format!(
            "tenta-backend-nvidia copy_clock steps={steps} span_blocks={} staged_blocks_a_layer={} {} copies={} \
             bytes={} copy_busy_ms={:.3} copy_gbps={:.2} step_span_ms={:.3} step_wall_ms={:.3} {}",
            per(marks.span_blocks),
            per(marks.staged_blocks),
            kinds.join(" "),
            per(marks.copies),
            per(marks.bytes),
            busy / steps as f64,
            if busy > 0.0 {
                marks.bytes as f64 / (busy * 1e6)
            } else {
                0.0
            },
            span / steps as f64,
            wall / steps as f64,
            marks.plain.as_deref().unwrap_or_default(),
        ))
    }

    /// **The rates of plain host-to-card copies over the host store's own pages** (the instrument's, once, between two
    /// steps): the first slots of layer 0's keys, as many as ring window 0 holds, copied into that ring in one copy a
    /// chunk piece, then one copy a block, timed on the copy stream. The ring is staged again by every step's own
    /// copies, which the copy stream orders after these.
    ///
    /// # Errors
    /// No ring made, or the driver's refusal of a copy or an event.
    fn plain_rates(&self, card: &Arc<Card>) -> R<String> {
        let rings = self
            .rings
            .as_ref()
            .ok_or_else(|| EngineError("the streaming rings are not made".into()))?;
        let slots = (rings.ring_slots as usize).min(self.store.slots);
        if slots == 0 {
            return Ok("plain=none".to_owned());
        }
        let ring = &rings.rings[0];
        let block = self.arena_block_bytes;
        let mut rates = Vec::new();
        for (name, piece) in [("plain_run", slots), ("plain_block", 1)] {
            let (start, end) = (
                card.create_event().map_err(fail)?,
                card.create_event().map_err(fail)?,
            );
            start.record(Some(&self.copy)).map_err(fail)?;
            for first in (0..slots).step_by(piece.max(1)) {
                let count = piece.min(slots - first);
                self.store
                    .pieces((0, 0), first, count, |host, offset, from, length| {
                        ring.keys
                            .view((first + from) * block, length * block)
                            .and_then(|slot| slot.write_async(host, offset, &self.copy))
                            .map_err(fail)
                    })?;
            }
            end.record(Some(&self.copy)).map_err(fail)?;
            end.synchronize().map_err(fail)?;
            let ms = f64::from(end.elapsed_ms_since(&start).map_err(fail)?);
            let bytes = (slots * block) as f64;
            rates.push(format!(
                "{name}_bytes={} {name}_gbps={:.2}",
                slots * block,
                if ms > 0.0 { bytes / (ms * 1e6) } else { 0.0 }
            ));
        }
        Ok(rates.join(" "))
    }

    /// Records the copy stream's timing event before (`start`) or after a load's copies, when timing is on.
    fn mark(&self, start: bool) -> R<()> {
        let mut marks = self.marks.borrow_mut();
        if !marks.on {
            return Ok(());
        }
        if start && marks.used == marks.pairs.len() {
            let pair = (
                marks.card.create_event().map_err(fail)?,
                marks.card.create_event().map_err(fail)?,
            );
            marks.pairs.push(pair);
        }
        let index = if start { marks.used } else { marks.used - 1 };
        let event = if start {
            &marks.pairs[index].0
        } else {
            &marks.pairs[index].1
        };
        event.record(Some(&self.copy)).map_err(fail)?;
        if start {
            marks.used += 1;
        }
        Ok(())
    }

    /// Turns the copy stream's timing on or off (a diagnostic of tests).
    #[cfg(test)]
    pub(super) fn time_copies(&self, on: bool) {
        let mut marks = self.marks.borrow_mut();
        marks.on = on;
        marks.used = 0;
        marks.bytes = 0;
    }

    /// The milliseconds the copy stream spent copying since the last read (every load's copies, from the first to the
    /// last of each, waits between loads excluded) and the bytes they moved; the marks are reset. Waits for the copies.
    #[cfg(test)]
    pub(super) fn copy_time(&self) -> R<(f64, u64)> {
        let mut marks = self.marks.borrow_mut();
        let mut ms = 0.0;
        for (start, end) in &marks.pairs[..marks.used] {
            end.synchronize().map_err(fail)?;
            ms += f64::from(end.elapsed_ms_since(start).map_err(fail)?);
        }
        let bytes = marks.bytes;
        marks.used = 0;
        marks.bytes = 0;
        Ok((ms, bytes))
    }

    /// Runs `copy` over the parts of `run` of one home each ([`parts_by_home`]): resident blocks, host ones, tier ones.
    /// A stage-in leaves out the blocks read in place ([`Self::staged_parts`]); a write-back (`back`) copies every block
    /// of its run back, as the copy road does (no block a step writes is read in place, [`in_place_reads`]).
    fn copy_run(&self, run: StagedRun, back: bool, copy: impl FnMut(StagedRun) -> R<()>) -> R<()> {
        if back {
            return parts_by_home(run, self.resident_blocks, self.tier())
                .into_iter()
                .try_for_each(copy);
        }
        self.staged_parts(run).into_iter().try_for_each(copy)
    }

    /// Where the blocks of a part of a run (all of one home) live: the disk tier, or the byte offset in the host store
    /// or in the layer's pool.
    fn home(&self, part: StagedRun) -> Home {
        if on_the_tier(self.tier(), part.store_first) {
            Home::Deep
        } else if part.store_first >= self.resident_blocks {
            Home::Host((part.store_first - self.resident_blocks) as usize)
        } else {
            Home::Pool(part.store_first as usize * self.arena_block_bytes)
        }
    }

    /// Makes the compute stream wait for the copies of round `round` of attention layer `layer`.
    pub(super) fn before_layer(&self, layer: usize, round: usize, compute: &Stream) -> R<()> {
        if self.plan.is_none() {
            return Ok(());
        }
        compute
            .wait_event(&self.ready[KvStreamPlan::window_of(self.load(layer, round))])
            .map_err(fail)
    }

    /// After round `round` of attention layer `layer` is queued: its ring may be reused once the compute stream passes
    /// it; the load before it writes its blocks back and the next load (the layer's next round, or the next layer's
    /// first) is staged into the ring that load freed, while the work between runs.
    pub(super) fn after_layer(
        &self,
        (layer, round): (usize, usize),
        compute: &Stream,
        pools: &[LayerPool<'_>],
    ) -> R<()> {
        if self.plan.is_none() {
            return Ok(());
        }
        let load = self.load(layer, round);
        self.consumed[KvStreamPlan::window_of(load)]
            .record(Some(compute))
            .map_err(fail)?;
        if load >= 1 {
            self.write_back(load - 1, pools)?;
        }
        if load + 1 < self.attention_layers * self.rounds() {
            // a seat's next row group reads the blocks this one wrote: they are written back before it is staged
            if self.plan.as_ref().is_some_and(|plan| {
                plan.layer_and_round_of(load + 1)
                    .is_some_and(|(_, round)| plan.rounds[round].fresh_group)
            }) {
                self.write_back(load, pools)?;
            }
            self.stage(load + 1, pools)?;
        } else {
            self.write_back(load, pools)?;
            // what follows the step on the compute stream reads the pools the write-backs wrote
            self.finished.record(Some(&self.copy)).map_err(fail)?;
            compute.wait_event(&self.finished).map_err(fail)?;
            self.clock_end();
            self.close_staged_pass()?;
        }
        Ok(())
    }
}

/// **Refuses a plan whose ring span ends inside a split of a row that attends past it**: the row's ring span launch
/// ends and its resident tail's launch begins at that end, so it must be one of the row's own splits' boundaries (the
/// prompt tiles split as the decode rows do where they run). A row whose positions all lie before its span's end
/// attends no tail and is not asked.
///
/// # Errors
/// The first such row, by name.
fn tail_on_the_split_grid(plan: &KvStreamPlan) -> R<()> {
    for (row, (&until, (&split, &position))) in plan
        .stream_until
        .iter()
        .zip(plan.row_split.iter().zip(&plan.row_position))
        .enumerate()
    {
        if until != NOT_STREAMED && until <= position && !until.is_multiple_of(split.max(1)) {
            return Err(EngineError(format!(
                "row {row} of the streamed step: its ring span ends at position {until}, inside a split of {split} \
                 positions of its attention (at position {position}), so its resident tail would start inside a split"
            )));
        }
    }
    Ok(())
}

/// **The attention a streamed history is read by**: the card, the key and query heads, the head width and the window's
/// limits. The one-row decode attention's split rule and what a ring carries are functions of these alone, the same
/// for the hybrid and the dense engine.
#[derive(Clone, Copy)]
pub(crate) struct StreamAttention<'a> {
    pub(crate) card: &'a Arc<Card>,
    pub(crate) kv_heads: u32,
    pub(crate) q_heads: u32,
    pub(crate) head_dim: u32,
    pub(crate) limits: &'a EngineLimits,
}

impl StreamAttention<'_> {
    /// **The blocks one split of a row of `len` positions covers** on the card and key heads (the one-row decode
    /// attention's split rule): what a seat's store run grows by at a spill.
    ///
    /// # Errors
    /// A card without kernels.
    pub(crate) fn split_blocks_at(&self, len: usize) -> R<usize> {
        let split = crate::emitter::kernels::paged_flash_decode::paged_flash_decode_effective_split(
            target_of(self.card)?,
            self.kv_heads,
            u32::try_from(len).unwrap_or(u32::MAX),
        );
        Ok((split / CUDA_POOL_BLOCK_POSITIONS).max(1) as usize)
    }

    /// One split of a row of `longest` positions, in blocks ([`Self::split_blocks_at`]): the fewest slots a ring that
    /// carries such a row is made with (a part of a span past the ring holds whole splits of its row's own length).
    fn ring_floor(&self, longest: usize) -> usize {
        self.split_blocks_at(longest.max(1)).unwrap_or(1)
    }

    /// The entries of a ring table row that carries rows of `longest` positions: its blocks to a whole split and one split
    /// past them (the kernels read the block ids of the key tile ahead of the one they attend), at most the pool table's.
    pub(crate) fn table_blocks_for(&self, longest: usize) -> usize {
        let split = self.ring_floor(longest).max(1);
        let block = CUDA_POOL_BLOCK_POSITIONS as usize;
        (longest.max(1).div_ceil(block).div_ceil(split) * split + split).min(self.limits.max_blocks)
    }
}

/// **An engine's streamed key/value history**: the [`Streaming`] state, `None` until the engine streams the blocks past
/// its pool, and the bytes its rings are charged to the card's account. One member the hybrid and the dense engine hold
/// alike; every answer of an engine that streams nothing is the one of an engine with no store.
#[derive(Default)]
pub(crate) struct KvStreamSide {
    pub(super) streaming: Option<Streaming>,
    /// **The staging windows of a store read in place** (`super::staged_reads`, a record of `P` mapped with the pass
    /// scratch past its floor); `None` for an engine whose store is not read in place.
    staged: Option<super::staged_reads::StagedWindows>,
    /// **The bytes the streaming rings are charged to the engine's account** (a record of `P` made where a seat streams):
    /// what the rings made hold, so the budget's free bytes, which the pool backs extents from, never count them.
    rings_charged: u64,
}

/// **The device buffers a streamed engine holds beside its pools** for the attention heads `(q_heads, kv_heads,
/// head_dim)` at `limits` on `target`, a pool block of `arena_block_bytes` a side, with `ring_slots` slots a ring and the
/// records of `part_rows` rows of a seat past the ring (every query head's records of every split of the window the
/// one-row attention cuts a row into, [`flash_decode_plan`]), held in records of `f32` columns whatever the accumulation:
/// the placement prices a streamed cut before the plan names one, and records of half columns fill half of them.
pub(super) fn device_shape_of(
    (q_heads, kv_heads, head_dim): (u32, u32, u32),
    limits: &EngineLimits,
    target: crate::kernel::Target,
    arena_block_bytes: usize,
    (ring_slots, part_rows): (u32, u32),
) -> DeviceShape {
    let row_records =
        flash_decode_plan(target, head_dim, q_heads, kv_heads, limits).map_or(0, |plan| {
            q_heads as usize
                * plan.splits as usize
                * paged_flash_split::split_record_floats(
                    head_dim,
                    crate::emitter::kernels::paged_flash::AttentionAccumulate::F32,
                ) as usize
        });
    DeviceShape {
        arena_block_bytes,
        ring_slots,
        max_blocks: limits.max_blocks,
        max_rows: limits.max_rows,
        part_rows,
        row_records,
        records_floats: part_rows as usize * row_records,
    }
}

impl KvStreamSide {
    /// **Streams the blocks past an engine's pool**: the pool the engine was cut for (`attention.limits.pool_blocks`,
    /// every block it holds on the card) stays the resident part, and the block ids from its end up to `total_blocks`
    /// live in registered host memory (registered once, here) for its `attention_layers`, staged through two rings of
    /// `ring_slots` blocks of `arena_block_bytes` a side, with the records of `part_rows` rows of a seat past the ring.
    /// A seat's blocks are in id order, the first ids resident. The engine then counts its pool to `total_blocks`.
    /// **A store read in place** (`in_place`: Gemma 4's program and the `Stream` engine, whose attention reads a store
    /// slot over the store's base, [`Self::read_in_place`]) is one chunk mapped into the card's address space and makes no
    /// ring: its passes plan none. **A store slot holds `lanes` lanes past the keys and values** (the lanes and each
    /// lane's block bytes: the `Stream` engine's indexer lanes, so a spilled block's lane lies beside it in the store;
    /// `(0, 0)` for every other engine, whose store is the keys and values alone, [`StoreLayout`]).
    ///
    /// # Errors
    /// An engine without a one-row flash decode (`one_row_attention`), a pool of no block, fewer total blocks than the
    /// pool holds, a ring past the block indices the kernels address, or a driver refusal.
    pub(crate) fn enable(
        &mut self,
        attention: StreamAttention<'_>,
        one_row_attention: bool,
        (total_blocks, attention_layers): (usize, usize),
        (arena_block_bytes, lanes): (usize, (usize, usize)),
        (ring_slots, part_rows): (u32, u32),
        (rings_now, in_place): (bool, bool),
    ) -> R<()> {
        let resident_blocks = attention.limits.pool_blocks;
        if !one_row_attention || resident_blocks == 0 || total_blocks < resident_blocks {
            return Err(EngineError(
                "streaming needs the one-row flash decode, a pool of blocks on the card and the blocks past it".into(),
            ));
        }
        if let Some(indices) = super::ring_past_the_kernels(
            ring_slots,
            u64::from(attention.kv_heads) * u64::from(attention.head_dim),
        ) {
            return Err(EngineError(format!(
                "ring_past_the_kernels: a ring of {ring_slots} slots and its spare reach past the {indices} block indices \
                 the attention kernels address"
            )));
        }
        let streaming = Streaming::new(
            attention.card,
            u32::try_from(resident_blocks).map_err(|_| EngineError("resident blocks".into()))?,
            device_shape_of(
                (attention.q_heads, attention.kv_heads, attention.head_dim),
                attention.limits,
                target_of(attention.card)?,
                arena_block_bytes,
                (ring_slots, part_rows),
            ),
            (total_blocks, attention_layers, lanes),
            (rings_now && !in_place, in_place),
        )?;
        self.streaming = Some(streaming);
        Ok(())
    }

    /// **Plans a streamed engine's pass over `rows`** (before the rows are written, which reads the plan) and queues the
    /// first attention layer's staging; an engine that streams nothing needs nothing. `tables` are the host's block
    /// tables (`max_blocks` ids a seat), `deep` the disk tier's geometry where a row naming a deep slot is refused,
    /// `pools` every attention layer's own pools, `one_row_attention` whether the engine's pass takes the one-row
    /// attention (the only one that reads a ring: the half-probability prompt attention, taken without it, reads the
    /// layer's own pool), `in_place_rows` whether every row of the pass takes the one-row attention row by row (no prompt
    /// tiles: those read a span through the ring alone), so a decode or verify row may read its whole tier splits in
    /// place ([`in_place_reads`]).
    ///
    /// **A pass none of whose rows reaches a block below the card is the resident pass**
    /// ([`super::tables_of_a_streamed_pass`]): decided per pass from its rows' own blocks, read in place, before anything
    /// else; its plan is cleared and no row's table is copied, no ring made or dropped and no stream waited on.
    ///
    /// # Errors
    /// More rows than the ring's plan holds, a streamed pass of an engine without the one-row attention (by name,
    /// before any effect), a row naming a deep slot, or a row the ring cannot stage.
    pub(crate) fn begin_pass<'p>(
        &mut self,
        rows: &[super::StepRow],
        (tables, max_blocks): (&[u8], usize),
        deep: Option<Arc<KvDiskGeometry>>,
        (kv_heads, target, one_row_attention, in_place_rows): (
            u32,
            crate::kernel::Target,
            bool,
            bool,
        ),
        stream: &Stream,
        pools: impl FnOnce() -> Vec<LayerPool<'p>>,
    ) -> R<()> {
        let Some(streaming) = self.streaming.as_mut() else {
            return Ok(());
        };
        // a store read in place plans no ring: the attention reads a store slot where it lies
        if streaming.reads_in_place() {
            streaming.clear_plan();
            return Ok(());
        }
        let Some(seats) = super::tables_of_a_streamed_pass(
            rows,
            tables,
            (max_blocks, streaming.max_rows()),
            streaming.resident_blocks(),
        )
        .map_err(|refusal| EngineError(refusal.to_string()))?
        else {
            streaming.clear_plan();
            return Ok(());
        };
        if !one_row_attention {
            return Err(EngineError(
                "a-ring-without-the-one-row-attention: a pass that reaches below the card reads its blocks through \
                 the ring, which only the one-row attention reads; the half-probability prompt attention reads the \
                 layer's own pool"
                    .into(),
            ));
        }
        let row_tables = super::row_tables_of(rows, &seats);
        // **no pass maps a row naming a deep slot** (the disk tier below the store, ADR-0069 amendment of 2026-11-23,
        // decision 3): the rise before the step's room raises every one; a row that still names one is refused here,
        // before the rows are written and before any launch (a deep id is no slot of the store the ring stages from)
        if let Some(deep) = deep {
            super::refuse_deep_rows(rows, &row_tables, &deep, streaming.staged_seat())?;
        }
        let streamed: Vec<StreamRow<'_>> = rows
            .iter()
            .zip(row_tables)
            .map(|(row, table)| StreamRow {
                slot: row.slot,
                position: row.position,
                table,
            })
            .collect();
        streaming.begin_step(
            &streamed,
            (kv_heads, target),
            stream,
            &pools(),
            in_place_rows,
        )
    }

    /// **Whether this engine streams a host store**: its spills are its pool device's copies.
    pub(crate) const fn streams(&self) -> bool {
        self.streaming.is_some()
    }

    /// **Where the attention reads layer `layer`'s blocks of a store read in place** ([`Streaming::read_in_place`]): its
    /// keys' and values' bases and the first store id; `None` without such a store.
    pub(crate) fn read_in_place(&self, layer: usize) -> Option<(u64, u64, u32)> {
        self.streaming.as_ref()?.read_in_place(layer)
    }

    /// **Where lane `lane`'s blocks of a store read in place lie** ([`Streaming::lane_in_place`]): the lane region's base
    /// and the first store id; `None` without such a store or such a lane.
    pub(crate) fn lane_in_place(&self, lane: usize) -> Option<(u64, u32)> {
        self.streaming.as_ref()?.lane_in_place(lane)
    }

    /// **Opens the staging windows of a store read in place**: at most `slots` slots of `slot_bytes` a side and
    /// `lane_bytes` a lane a window and `records_bytes` of split records, reserved and not mapped (mapped as the parts
    /// size a seat's reach), their later maps charged to `account` where given, with a table row of `max_blocks` entries.
    ///
    /// # Errors
    /// No store read in place, or a driver refusal.
    pub(crate) fn open_staged_windows(
        &mut self,
        card: &Arc<Card>,
        (slots, slot_bytes, lane_bytes, max_blocks): (u32, usize, usize, usize),
        records: (usize, super::staged_reads::StagedParts),
        account: Option<&Arc<Account>>,
    ) -> R<()> {
        if !self.reads_in_place() {
            return Err(EngineError(
                "staging windows open over a store read in place alone".into(),
            ));
        }
        let mut windows = super::staged_reads::StagedWindows::new(
            card,
            (slots, slot_bytes, lane_bytes),
            records,
            max_blocks,
        )?;
        if let Some(account) = account {
            windows.charge_later_maps(account);
        }
        self.staged = Some(windows);
        Ok(())
    }

    /// The staging windows ([`Self::open_staged_windows`]).
    pub(crate) const fn staged_windows(&self) -> Option<&super::staged_reads::StagedWindows> {
        self.staged.as_ref()
    }

    /// The staging windows, to map, plan or clear.
    pub(crate) const fn staged_windows_mut(
        &mut self,
    ) -> Option<&mut super::staged_reads::StagedWindows> {
        self.staged.as_mut()
    }

    /// **What attention layer `layer` (its pool pair's index in the store) of lane `lane` reads staged**, its key heads
    /// `width` bytes a position at `offset` bytes of a store row of `pitch` bytes (elements of `element_bytes`), and its indexer lane where the store
    /// holds lanes (the `Stream` engine's, the layer's `layer`-th): `None` where the pass in flight stages nothing of the
    /// lane.
    pub(crate) fn staged_layer(
        &self,
        (lane, layer): (usize, usize),
        (width, pitch, offset, element_bytes): (usize, usize, usize, usize),
    ) -> Option<super::staged_reads::StagedLayer<'_>> {
        let streaming = self.streaming.as_ref()?;
        let (store, keys_at, values_at, block_bytes) = streaming.store_source(layer)?;
        let lanes_at = streaming.lane_source(layer);
        self.staged.as_ref()?.layer(
            lane,
            store,
            super::staged_reads::StagedSource {
                width,
                element_bytes,
                pitch,
                block_bytes,
                keys_at: keys_at + offset,
                values_at: values_at + offset,
                lanes_at,
            },
        )
    }

    /// Whether the engine's store is read in place ([`Self::read_in_place`]): it makes no streaming ring.
    pub(crate) fn reads_in_place(&self) -> bool {
        self.streaming
            .as_ref()
            .is_some_and(Streaming::reads_in_place)
    }

    /// **What points pass row `row`'s pool table (its `max_blocks` entries) over its ring span at block zero** where the
    /// pass planned now streams it ([`Streaming::pool_table_cut`]): the kernels read the block id of the key tile ahead
    /// of the one they attend, and a host block's id lies past the layer's pool. `None` where nothing streams.
    pub(crate) fn pool_table_cut(&self, row: usize) -> Option<PoolTableCut> {
        self.streaming.as_ref()?.pool_table_cut(row)
    }

    /// **Whether the pass planned now streams a row** (its plan reaches below the card): such a pass launches its
    /// kernels directly, never a recorded graph.
    pub(crate) fn streams_this_step(&self) -> bool {
        self.streaming
            .as_ref()
            .is_some_and(Streaming::streams_this_step)
    }

    /// **The blocks of the card's pool** of an engine cut for `pool_blocks`: every block id below it is a block of the
    /// card, every id at or past it (a streamed engine's) a slot of the host store.
    pub(crate) fn card_blocks(&self, pool_blocks: usize) -> usize {
        self.streaming.as_ref().map_or(pool_blocks, |streaming| {
            streaming.resident_blocks() as usize
        })
    }

    /// **Holds the staging sets of a stage window to `slots` blocks a set** (decision 8 of ADR-0069's amendment of
    /// 2026-11-23): what the host store's cut left of role 19's bytes for them. Nothing on an engine that streams nothing.
    pub(crate) fn reserve_stage_sets(&mut self, slots: u32) {
        if let Some(streaming) = self.streaming.as_mut() {
            streaming.reserve_stage_sets(slots);
        }
    }

    /// **The seat the pool stages from the disk tier now** (`BlockTable::staged_region`): the one seat whose rows may name
    /// the tier's blocks in a streamed step.
    pub(crate) fn stage_seat(&mut self, seat: Option<usize>) {
        if let Some(streaming) = self.streaming.as_mut() {
            streaming.stage_seat(seat.and_then(|seat| u32::try_from(seat).ok()));
        }
    }

    /// **The card bytes the streaming rings take for `streamed_blocks` blocks of the store**, row groups of `part_rows`
    /// rows and rows of at most `longest` positions: a ring of as many slots, at least one split of the longest row and at
    /// most the cut's, the tables (rows of the longest row's blocks) and the records of the row group; zero for an engine
    /// that is not streamed.
    pub(crate) fn ring_bytes_for(
        &self,
        attention: StreamAttention<'_>,
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> u64 {
        let floor = attention.ring_floor(longest);
        self.streaming
            .as_ref()
            .filter(|streaming| !streaming.reads_in_place())
            .map_or(0, |streaming| {
                streaming.ring_bytes(
                    ring_slots_for(streaming.ring_most(), floor, streamed_blocks),
                    part_rows.clamp(1, streaming.part_rows_most()),
                    self.carries_for(
                        attention,
                        longest,
                        part_rows.clamp(1, streaming.part_rows_most()),
                    ),
                )
            })
    }

    /// **Whether the rings made carry rows of `longest` positions**: a slot a block of one split of such a row, table
    /// rows of its blocks and the records of such a row in row groups of the rows the ring was made for (a ring of fewer
    /// rows than the widest step's attends a span past it in more parts, the same bits; an engine that is not streamed, or
    /// one with no ring made, carries none).
    pub(crate) fn rings_carry(&self, attention: StreamAttention<'_>, longest: usize) -> bool {
        // a store read in place needs no ring to carry a row
        if self.reads_in_place() {
            return true;
        }
        self.streaming.as_ref().is_some_and(|streaming| {
            streaming.ring_slots() as usize
                >= attention
                    .ring_floor(longest)
                    .min(streaming.ring_most() as usize)
                && {
                    let made = streaming.carries();
                    let wanted = self.carries_for(attention, longest, streaming.part_rows());
                    made.table_blocks >= wanted.table_blocks
                        && made.records_floats >= wanted.records_floats
                }
        })
    }

    /// The rows of a seat past the ring a row group holds at most (the widest step's); zero for an engine that is not
    /// streamed.
    pub(crate) fn part_rows_most(&self) -> u32 {
        self.streaming
            .as_ref()
            .filter(|streaming| !streaming.reads_in_place())
            .map_or(0, Streaming::part_rows_most)
    }

    /// **Makes the streaming rings for `streamed_blocks` blocks of the store** (see [`Self::ring_bytes_for`]), or keeps
    /// rings at least that large, once `stream` (the engine's compute stream) has run what reads them, and charges them to
    /// `account`; nothing for an engine that is not streamed.
    ///
    /// # Errors
    /// A driver refusal or the budget's shortfall: no ring is left made.
    pub(crate) fn make_rings(
        &mut self,
        (attention, stream, account): (StreamAttention<'_>, &Stream, Option<&Arc<Account>>),
        streamed_blocks: usize,
        part_rows: u32,
        longest: usize,
    ) -> R<()> {
        let floor = attention.ring_floor(longest);
        let carry = self.carries_for(
            attention,
            longest,
            self.streaming.as_ref().map_or(1, |streaming| {
                part_rows.clamp(1, streaming.part_rows_most())
            }),
        );
        // what the row needs at a made ring's own row groups, which `rings_carry` asks
        let own = self.carries_for(
            attention,
            longest,
            self.streaming.as_ref().map_or(1, Streaming::part_rows),
        );
        let Some(streaming) = self.streaming.as_mut() else {
            return Ok(());
        };
        stream.synchronize().map_err(fail)?;
        let made = streaming.make_rings(
            ring_slots_for(streaming.ring_most(), floor, streamed_blocks),
            part_rows,
            carry,
            own,
        );
        let charged = self.charge_rings(account);
        made.and(charged)
    }

    /// **Charges the streaming rings made now to `account`** (the card's, [`Self::rings_charged`]): what they held before
    /// is given back and what they hold now is granted, so the ledger counts exactly the rings made; where the budget
    /// cannot grant them the rings are given back too, nothing is left made and the shortfall is answered. Nothing outside
    /// the one-budget mode (no account).
    ///
    /// # Errors
    /// The budget's shortfall for the rings, named, or a driver refusal while giving them back.
    fn charge_rings(&mut self, account: Option<&Arc<Account>>) -> R<()> {
        let Some(account) = account else {
            return Ok(());
        };
        let held = self.device_bytes();
        if self.rings_charged > 0 {
            account.unmapped(self.rings_charged);
            self.rings_charged = 0;
        }
        if held == 0 {
            return Ok(());
        }
        match account.request(held) {
            Ok(grant) => {
                self.rings_charged = grant.bytes();
                account.mapped(grant);
                Ok(())
            }
            Err(short) => {
                if let Some(streaming) = self.streaming.as_mut() {
                    streaming.drop_rings()?;
                }
                Err(EngineError(format!(
                    "the one budget has no room for the streaming rings: {held} bytes asked, {} free",
                    short.free
                )))
            }
        }
    }

    /// **Gives the streaming rings back** once `stream` has run what reads them, and their charge to `account`; the next
    /// streaming seat makes them again.
    ///
    /// # Errors
    /// A driver refusal while waiting.
    pub(crate) fn drop_rings(&mut self, stream: &Stream, account: Option<&Arc<Account>>) -> R<()> {
        let Some(streaming) = self.streaming.as_mut() else {
            return Ok(());
        };
        stream.synchronize().map_err(fail)?;
        streaming.drop_rings()?;
        self.charge_rings(account)
    }

    /// **Holds the ring to `splits` splits of the window's longest row** and its row groups to `part_rows` rows, a test's
    /// small ring (one split its floor).
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(crate) fn hold_ring_to_splits(
        &mut self,
        (attention, stream): (StreamAttention<'_>, &Stream),
        splits: u32,
        part_rows: u32,
    ) -> R<()> {
        let floor = u32::try_from(
            attention.ring_floor(attention.limits.max_blocks * CUDA_POOL_BLOCK_POSITIONS as usize),
        )
        .unwrap_or(u32::MAX)
        .saturating_mul(splits.max(1));
        stream.synchronize().map_err(fail)?;
        match self.streaming.as_mut() {
            Some(streaming) => streaming.hold_ring_to(floor, part_rows),
            None => Ok(()),
        }
    }

    /// **What a ring carrying rows of at most `longest` positions in row groups of `part_rows` rows holds beside its
    /// slots** ([`Carries`]): table rows of [`StreamAttention::table_blocks_for`], and records for the widest of a prompt
    /// run's row group (its every head's records of its run's splits, at most `ceil(longest / split)` of the base split
    /// where no row reaches a doubling) and a decode or verify run of one seat (at most [`VERIFY_MAX_TOKENS`] rows, each the
    /// window's splits, the decode kernel's record width); a row that reaches a doubling of its split (a prompt tile across
    /// it is attended by the decode kernel row by row) keeps the whole row group at the window's width.
    fn carries_for(
        &self,
        attention: StreamAttention<'_>,
        longest: usize,
        part_rows: u32,
    ) -> Carries {
        let table_blocks = attention.table_blocks_for(longest);
        let Some(streaming) = self.streaming.as_ref() else {
            return Carries {
                table_blocks,
                records_floats: 0,
            };
        };
        let window_row = streaming.row_records();
        let whole = part_rows as usize * window_row;
        let plan = target_of(attention.card).ok().and_then(|target| {
            flash_decode_plan(
                target,
                attention.head_dim,
                attention.q_heads,
                attention.kv_heads,
                attention.limits,
            )
        });
        let records_floats = match plan {
            Some(plan) if longest.max(1).div_ceil(plan.split as usize) <= plan.splits as usize => {
                let prompt_row = attention.q_heads as usize
                    * longest.max(1).div_ceil(plan.split as usize)
                    * paged_flash_split::split_record_floats(attention.head_dim, plan.accumulate)
                        as usize;
                (part_rows as usize * prompt_row)
                    .max(VERIFY_MAX_TOKENS.min(part_rows as usize) * window_row)
                    .min(whole)
            }
            _ => whole,
        };
        Carries {
            table_blocks,
            records_floats,
        }
    }

    /// The host store's slots, the ones its reservation at start registered (zero for an engine that is not streamed).
    pub(crate) fn store_slots(&self) -> usize {
        self.streaming
            .as_ref()
            .map_or(0, |streaming| streaming.store_layout().slots)
    }

    /// The host bytes the store has registered now (zero for an engine that is not streamed).
    pub(crate) fn host_bytes(&self) -> u64 {
        self.streaming.as_ref().map_or(0, Streaming::host_bytes)
    }

    /// The card bytes the streaming holds beside the pools (zero for an engine that is not streamed).
    pub(crate) fn device_bytes(&self) -> u64 {
        self.streaming.as_ref().map_or(0, Streaming::device_bytes)
    }

    /// Makes the next staged pass's read of load `load` fail (a card test's hook).
    #[cfg(test)]
    pub(crate) fn fail_tier_read_at(&self, load: Option<usize>) {
        if let Some(streaming) = self.streaming.as_ref() {
            streaming.fail_tier_read_at(load);
        }
    }

    /// The staged passes and the tier's blocks they read so far (a diagnostic of tests).
    #[cfg(test)]
    pub(crate) fn staged_took(&self) -> Option<StageTook> {
        self.streaming.as_ref().and_then(Streaming::staged_took)
    }

    /// Turns the timing of the streamed copies on or off (a diagnostic of tests; nothing without streaming).
    #[cfg(test)]
    pub(crate) fn time_copies(&self, on: bool) {
        if let Some(streaming) = &self.streaming {
            streaming.time_copies(on);
        }
    }

    /// The milliseconds the copy stream spent copying since the last read and the bytes it moved (zero without
    /// streaming).
    ///
    /// # Errors
    /// A driver refusal.
    #[cfg(test)]
    pub(crate) fn copy_time(&self) -> R<(f64, u64)> {
        self.streaming
            .as_ref()
            .map_or(Ok((0.0, 0)), Streaming::copy_time)
    }

    /// The host bytes the store and a disk tier's staging sets register at most (zero for an engine that is not
    /// streamed).
    pub(crate) fn host_capacity(&self) -> u64 {
        self.streaming.as_ref().map_or(0, Streaming::host_capacity)
    }

    /// The host store of the `layer`-th attention layer: keys and values of its first `slots` slots, gathered.
    #[cfg(test)]
    pub(crate) fn host(&self, layer: usize, slots: usize) -> Option<(Vec<u8>, Vec<u8>)> {
        Some(self.streaming.as_ref()?.host(layer, slots))
    }

    /// The rows of the streamed steps so far that attended their seat's resident tail in the pool (0 unstreamed).
    #[cfg(test)]
    pub(crate) fn tail_rows(&self) -> u64 {
        self.streaming.as_ref().map_or(0, Streaming::tail_rows)
    }

    /// The most rounds a streamed step's plan cut its attention into so far (0 unstreamed).
    #[cfg(test)]
    pub(crate) fn most_rounds(&self) -> usize {
        self.streaming.as_ref().map_or(0, Streaming::most_rounds)
    }
}

/// **The streamed pool's bits on the card** (moved from NVIDIA's ring plan with ADR-0069's one stream plan): the crate's
/// window plan, read through by the real decode kernels.
#[cfg(test)]
mod card_tests {
    use std::ops::Range;
    use tenta_pool_runtime::stream_plan::{WindowGeometry, WindowRow, window_plan};

    /// **The decode attention over a streamed pool answers the resident pool's bits, on the card**: the real one-row
    /// flash decode kernel and its combine over (a) a pool of every block resident and (b) a pool of a resident prefix
    /// and a ring whose slots are filled by asynchronous copies from registered host memory on a copy stream, ordered
    /// with the compute stream by an event, through the plan's tables; rows share a prefix (staged once) and differ in
    /// length. The ring's slots are then copied back to the host and equal the host store.
    #[allow(clippy::chunks_exact_to_as_chunks, clippy::too_many_lines)]
    fn streamed_pool_answers_the_resident_pools_bits(
        q_heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) {
        use crate::driver::{Arg, Driver};
        use crate::emitter::kernels::paged_flash::AttentionAccumulate;
        use crate::emitter::kernels::paged_flash_decode::{
            paged_flash_decode_launch_config, paged_flash_decode_split_f16,
        };
        use crate::emitter::kernels::paged_flash_split::{
            paged_flash_combine_f32, paged_flash_combine_launch_config, split_workspace_floats,
        };
        let driver = Driver::load().expect("libcuda loads");
        let card = driver.open(0).expect("card");
        let target = crate::engine::target_of(&card).expect("target");
        let d = head_dim as u32;
        let load = |kernel: crate::emitter::PtxKernel| {
            let module = card.load_ptx(kernel.image.text()).expect("ptx");
            let function = module.function(&kernel.descriptor.name).expect("function");
            (module, function)
        };
        let (_flash_module, flash) =
            load(paged_flash_decode_split_f16(target, d, AttentionAccumulate::F32).expect("flash"));
        let (_combine_module, combine) =
            load(paged_flash_combine_f32(target, d, AttentionAccumulate::F32).expect("combine"));
        let block_positions = 16usize;
        let block_bytes = kv_heads * block_positions * head_dim * 2;
        let max_blocks = 512usize;
        let split_size = 256u32;
        let splits = ((max_blocks * block_positions) as u32).div_ceil(split_size);
        // three rows: a long one, one that shares its first 256 blocks and ends earlier, and one of its own blocks
        let ids = |range: Range<u32>| range.collect::<Vec<u32>>();
        let row0 = ids(0..512);
        let row1: Vec<u32> = (0..256).chain(512..756).collect();
        let row2 = ids(756..1268);
        let total_blocks = 1268usize;
        let lengths = [
            (512 * block_positions) as u32,
            (500 * block_positions - 5) as u32,
            (512 * block_positions - 3) as u32,
        ];
        let tables = [row0, row1, row2];
        let used: Vec<usize> = lengths
            .iter()
            .map(|length| (*length as usize).div_ceil(block_positions))
            .collect();
        let mut state = 0x2545_f491_4f6c_dd1d_u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // finite half values of magnitude 0.125 to 2
        let mut half_pool = |blocks: usize| -> Vec<u8> {
            (0..blocks * block_bytes / 2)
                .flat_map(|_| {
                    let bits = (next() as u16 & 0x83ff) | ((12 + (next() % 4) as u16) << 10);
                    bits.to_le_bytes()
                })
                .collect()
        };
        let k_store = half_pool(total_blocks + 1);
        let v_store = half_pool(total_blocks + 1);
        let q: Vec<u8> = (0..3 * q_heads * head_dim)
            .flat_map(|_| (((next() >> 40) as f32 / (1u64 << 24) as f32) * 4.0 - 2.0).to_le_bytes())
            .collect();
        let upload = |bytes: &[u8]| {
            let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
            buffer.write(bytes).expect("write");
            buffer
        };
        let (q_d, len_d) = (
            upload(&q),
            upload(
                &lengths
                    .iter()
                    .flat_map(|l| l.to_le_bytes())
                    .collect::<Vec<u8>>(),
            ),
        );
        let scale = 1.0 / (head_dim as f32).sqrt();
        let floats =
            split_workspace_floats(3, q_heads as u32, d, splits, AttentionAccumulate::F32) * 4;
        let compute = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("stream");
        let attend = |k: &crate::driver::DeviceBuffer,
                      v: &crate::driver::DeviceBuffer,
                      table: &[u32]|
         -> Vec<u8> {
            let table_d = upload(
                &table
                    .iter()
                    .flat_map(|t| t.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let work = card.alloc(floats).expect("workspace");
            let out = card.alloc(3 * q_heads * head_dim * 4).expect("out");
            let dc = paged_flash_decode_launch_config(3, kv_heads as u32, splits)
                .expect("decode config");
            let cc =
                paged_flash_combine_launch_config(3, q_heads as u32, d).expect("combine config");
            flash
                .launch(
                    dc.grid,
                    dc.block,
                    0,
                    &[
                        Arg::Ptr(&q_d),
                        Arg::Ptr(k),
                        Arg::Ptr(v),
                        Arg::Ptr(&table_d),
                        Arg::Ptr(&len_d),
                        Arg::Ptr(&work),
                        Arg::U32(q_heads as u32),
                        Arg::U32(kv_heads as u32),
                        Arg::U32(max_blocks as u32),
                        Arg::U32(1),
                        Arg::U32(splits),
                        Arg::U32(split_size),
                        Arg::U32(0),
                        Arg::U32(scale.to_bits()),
                        Arg::U64(0),
                        Arg::U64(0),
                        Arg::U32(u32::MAX),
                    ],
                    Some(&compute),
                )
                .expect("decode launch");
            combine
                .launch(
                    cc.grid,
                    cc.block,
                    0,
                    &[
                        Arg::Ptr(&work),
                        Arg::Ptr(&len_d),
                        Arg::Ptr(&out),
                        Arg::U32(q_heads as u32),
                        Arg::U32(splits),
                        Arg::U32(split_size),
                        Arg::U32(0),
                        Arg::U32(0),
                        Arg::U32(q_heads as u32),
                    ],
                    Some(&compute),
                )
                .expect("combine launch");
            compute.synchronize().expect("sync");
            let mut bytes = vec![0_u8; 3 * q_heads * head_dim * 4];
            out.read(&mut bytes).expect("read");
            bytes
        };
        // (a) every block resident, the identity tables
        let resident_table: Vec<u32> = tables
            .iter()
            .flat_map(|table| {
                let mut row = table.clone();
                row.resize(max_blocks, 0);
                row
            })
            .collect();
        let (k_all, v_all) = (upload(&k_store), upload(&v_store));
        let expected = attend(&k_all, &v_all, &resident_table);
        assert!(
            expected
                .chunks_exact(4)
                .all(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()),
            "the reference answer is finite"
        );
        // (b) a resident prefix of 300 blocks, a ring of 1,024 slots filled from registered host memory
        let geometry = WindowGeometry {
            resident_blocks: 300,
            window_slots: 1024,
        };
        let written = 0..0;
        let rows: Vec<WindowRow<'_>> = tables
            .iter()
            .zip(&used)
            .map(|(table, used)| WindowRow {
                table,
                used_blocks: *used,
                written: &written,
            })
            .collect();
        let plan = window_plan(geometry, &rows).expect("the ring holds the step");
        assert!(plan.staged_blocks as usize <= geometry.window_slots as usize);
        let device_blocks = (geometry.resident_blocks + geometry.window_slots + 1) as usize;
        let stream_pool = |store: &[u8]| {
            let mut host = card
                .alloc_pinned(store.len())
                .expect("registered host memory");
            host.copy_in(0, store).expect("fill the host store");
            let pool = card.alloc(device_blocks * block_bytes).expect("ring pool");
            pool.view(0, geometry.resident_blocks as usize * block_bytes)
                .expect("resident view")
                .write(&store[..geometry.resident_blocks as usize * block_bytes])
                .expect("resident blocks");
            (host, pool)
        };
        let (k_host, k_ring) = stream_pool(&k_store);
        let (v_host, v_ring) = stream_pool(&v_store);
        let copy = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("copy stream");
        for (host, ring) in [(&k_host, &k_ring), (&v_host, &v_ring)] {
            for run in &plan.stage_in {
                ring.view(
                    geometry.slot_block(run.slot_first) as usize * block_bytes,
                    run.count as usize * block_bytes,
                )
                .expect("slot view")
                .write_async(host, run.store_first as usize * block_bytes, &copy)
                .expect("stage in");
            }
        }
        let ready = card.create_event().expect("event");
        ready.record(Some(&copy)).expect("record");
        compute.wait_event(&ready).expect("wait for the copies");
        let ring_table: Vec<u32> = plan
            .tables
            .iter()
            .flat_map(|table| {
                let mut row = table.clone();
                row.resize(max_blocks, geometry.resident_blocks + geometry.window_slots);
                row
            })
            .collect();
        let streamed = attend(&k_ring, &v_ring, &ring_table);
        assert_eq!(
            streamed, expected,
            "{q_heads} query heads over {kv_heads} key heads of {head_dim}: the streamed pool's answer"
        );
        // the staged slots, copied back, are the host store's blocks
        let mut back = card
            .alloc_pinned(plan.staged_blocks as usize * block_bytes)
            .expect("pinned");
        for run in &plan.stage_in {
            k_ring
                .view(
                    geometry.slot_block(run.slot_first) as usize * block_bytes,
                    run.count as usize * block_bytes,
                )
                .expect("slot view")
                .read_async(&back, run.slot_first as usize * block_bytes, &copy)
                .expect("write back");
        }
        let done = card.create_event().expect("event");
        done.record(Some(&copy)).expect("record");
        done.synchronize().expect("wait for the write-back");
        for run in &plan.stage_in {
            let (host_at, back_at) = (
                run.store_first as usize * block_bytes,
                run.slot_first as usize * block_bytes,
            );
            let length = run.count as usize * block_bytes;
            assert_eq!(
                back.as_slice()[back_at..back_at + length],
                k_store[host_at..host_at + length],
                "the run of {} blocks from {}",
                run.count,
                run.store_first
            );
        }
        back.copy_in(0, &[]).expect("the buffer stays usable");
    }

    #[test]
    #[ignore = "opens card 0 (CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER=PCI_BUS_ID)"]
    fn a_streamed_pool_answers_the_resident_pools_bits_for_a_rank_and_for_a_card() {
        // one key head of a rank of the 27B's group of four, and the four key heads of one card
        streamed_pool_answers_the_resident_pools_bits(6, 1, 256);
        streamed_pool_answers_the_resident_pools_bits(24, 4, 256);
    }
}

/// Host tests of the resident tail's split grid.
#[cfg(test)]
mod tests {
    use super::KvStreamSide;
    use super::{Carries, ring_kept};
    use super::{KvStreamPlan, NOT_STREAMED, StreamGeometry, StreamRow, tail_on_the_split_grid};

    /// **An engine that streams nothing answers as one with no store** (the member the hybrid and the dense engine hold
    /// alike): it does not stream, every block id of its pool is a card block, its store has no slot and registers no
    /// byte, its rings hold no card byte and no row group, and a staged seat changes nothing.
    ///
    /// **Mutation.** Answer the card's blocks as none where nothing streams: every pool block would read as a store slot.
    #[test]
    fn a_side_that_streams_nothing_answers_as_an_engine_with_no_store() {
        let mut side = KvStreamSide::default();
        side.stage_seat(Some(3));
        side.reserve_stage_sets(8);
        assert!(!side.streams());
        assert_eq!(side.card_blocks(4096), 4096);
        assert_eq!(side.card_blocks(0), 0);
        assert_eq!(side.store_slots(), 0);
        assert_eq!(side.host_bytes(), 0);
        assert_eq!(side.device_bytes(), 0);
        assert_eq!(side.part_rows_most(), 0);
    }

    /// **A ring of more row groups whose records a longer row outgrows is made again** (a 256-row ring kept for a 128-row
    /// ask whose row needs, at 256 rows, more records than it holds would be refused by `rings_carry` at every retry): kept
    /// only where its records hold the row at its own row groups. **Mutation.** Drop the
    /// `own` clause: the outgrown ring is kept.
    #[test]
    fn a_ring_whose_records_a_longer_row_outgrows_at_its_own_row_groups_is_made_again() {
        let carries = |table_blocks, records_floats| Carries {
            table_blocks,
            records_floats,
        };
        let made = (470, 256, carries(560, 40_000_000));
        let asked = (470, 128, carries(560, 27_156_480));
        assert!(ring_kept(made, asked, carries(560, 40_000_000)));
        assert!(!ring_kept(made, asked, carries(560, 54_312_960)));
        assert!(!ring_kept(
            made,
            (471, 128, carries(560, 27_156_480)),
            carries(560, 1)
        ));
        assert!(!ring_kept(
            made,
            (470, 512, carries(560, 1)),
            carries(560, 1)
        ));
        assert!(!ring_kept(
            made,
            (470, 128, carries(561, 1)),
            carries(560, 1)
        ));
        assert!(!ring_kept(
            made,
            (470, 128, carries(560, 40_000_001)),
            carries(560, 1)
        ));
    }
    use tenta_pool_runtime::stream_plan::StreamRefusal;

    /// A seat of 10 host blocks (160 positions) then 30 resident ones, the first 64 ids resident: its rows at `positions`.
    fn planned(positions: std::ops::Range<u32>, split_of: impl Fn(u32) -> u32) -> KvStreamPlan {
        let table: Vec<u32> = (64..74).chain(0..30).collect();
        let rows: Vec<StreamRow<'_>> = positions
            .map(|position| StreamRow {
                slot: 0,
                position,
                table: &table,
            })
            .collect();
        let geometry = StreamGeometry {
            store_first: 64,
            block_positions: 16,
            window_slots: 64,
            part_rows: 64,
            table_blocks: 40,
            max_rows: 64,
        };
        KvStreamPlan::of_tail_in_place(&rows, geometry, split_of)
            .expect("a plan")
            .expect("the seat streams")
    }

    /// **A step's reads in place are a decode row's whole splits, less what a ring reader names** (`in_place_reads`):
    /// one-depth tier from id 64, splits of 64 positions (four blocks).
    /// - Seat 0 decodes one row at position 639 over tier ids 64 to 67, card blocks 0 to 3, tier ids 68 to 71 and card
    ///   blocks: its span is `[0, 192)`, and every split of it is read in place, its card blocks over the pool and its
    ///   tier blocks over the mapping (one part), none staged.
    /// - Seat 1 steps a prompt run of 40 rows (at or past `IN_PLACE_ROWS_BELOW`) over ids 64 to 69 and card blocks: it
    ///   reads none in place, so ids 64 to 69 are still staged and the stage-in skips ids 70 and 71 of seat 0's.
    /// - Seat 2 decodes at position 319 over a resident prefix of eight card blocks, then tier ids 72 to 83: its span
    ///   starts at 128, and every split from there is read in place but the last, which holds the block the step writes
    ///   (tier id 83, at 304).
    ///
    /// - Seat 3, alone, decodes at position 191 over tier ids 64 to 72 and card blocks 0 to 2: the span runs to 192 and
    ///   its last split holds the block the step writes (card block 2), which takes the ring and its write-back, so its
    ///   part read in place ends at 128.
    ///
    /// **Mutations.** Drop the ring readers' pass: ids 64 to 69 are skipped. Read a prompt run in place: seat 1's rows
    /// read parts. Read only splits whose blocks all lie on the tier: seat 0's card split is staged. Let a part reach the
    /// written block: seat 3's part ends at 192.
    #[test]
    fn a_decode_rows_whole_splits_are_read_in_place_and_a_ring_readers_stay_staged() {
        let tier = tenta_pool_runtime::KvDiskGeometry {
            first: 64,
            slots: 100,
            block_bytes: vec![32_768; 4],
        };
        let decode: Vec<u32> = (64..68).chain(0..4).chain(68..72).chain(4..32).collect();
        let prompt: Vec<u32> = (64..70).chain(32..63).collect();
        let prefixed: Vec<u32> = (0..8).chain(72..84).collect();
        let geometry = StreamGeometry {
            store_first: 64,
            block_positions: 16,
            window_slots: 64,
            part_rows: 64,
            table_blocks: 48,
            max_rows: 64,
        };
        let mut rows = vec![StreamRow {
            slot: 0,
            position: 639,
            table: &decode,
        }];
        let alone = KvStreamPlan::of_tail_in_place(&rows, geometry, |_| 64)
            .expect("a plan")
            .expect("the seat streams");
        let reads = super::in_place_reads(&rows, &alone, &tier, 48);
        assert_eq!(
            (alone.stream_from[0], alone.stream_until[0]),
            (0, 192),
            "the span"
        );
        assert_eq!(reads.parts, vec![vec![(0, 192)]], "every split of the span");
        assert_eq!(
            reads.blocks,
            (64..72).chain(0..4).collect(),
            "every block read in place is skipped, card and tier"
        );
        rows.extend((552..592).map(|position| StreamRow {
            slot: 1,
            position,
            table: &prompt,
        }));
        rows.push(StreamRow {
            slot: 2,
            position: 319,
            table: &prefixed,
        });
        let all = KvStreamPlan::of_tail_in_place(&rows, geometry, |_| 64)
            .expect("a plan")
            .expect("the seats stream");
        let reads = super::in_place_reads(&rows, &all, &tier, 48);
        assert_eq!(
            reads.parts[0],
            vec![(0, 192)],
            "the decode row reads the same part"
        );
        assert!(
            reads.parts[1..41].iter().all(Vec::is_empty),
            "a prompt run reads nothing in place"
        );
        let last = rows.len() - 1;
        assert_eq!(
            all.stream_from[last], 128,
            "seat 2's span starts past its resident prefix"
        );
        assert_eq!(
            reads.parts[last],
            vec![(128, 256)],
            "every split of its span but the written one"
        );
        assert_eq!(
            reads.blocks,
            (0..4).chain([70, 71]).chain(72..80).collect(),
            "a block the prompt run or a ring launch reads is staged"
        );
        let written: Vec<u32> = (64..73).chain(0..3).collect();
        let rows = [StreamRow {
            slot: 3,
            position: 191,
            table: &written,
        }];
        let plan = KvStreamPlan::of_tail_in_place(&rows, geometry, |_| 64)
            .expect("a plan")
            .expect("the seat streams");
        let reads = super::in_place_reads(&rows, &plan, &tier, 48);
        assert_eq!(
            (plan.stream_from[0], plan.stream_until[0]),
            (0, 192),
            "the span holds the written block"
        );
        assert_eq!(
            reads.parts,
            vec![vec![(0, 128)]],
            "no part reaches the block the step writes"
        );
        assert_eq!(
            reads.blocks,
            (64..72).collect(),
            "the written block's split is staged"
        );
    }

    /// **A streamed pass's table runs leave the row-by-row table on the card** (`row_staging::TableRuns` over
    /// [`super::pool_table_cut_of`], as both engines' `write_rows` cut it): one-depth tier from id 64, splits of 64
    /// positions, pool table rows of 8,193 entries (131,072 positions).
    /// - Seat 0 decodes one row at 639 and reads its span in place (its cut keeps the span's ids).
    /// - Seat 1 steps a prompt run of 40 rows over tier ids 64 to 69: every row has its seat's span and reach, so the run
    ///   is one table row from the host and the card's copies.
    /// - Seat 2 decodes at 319 past a resident prefix; seat 3 steps four rows below `IN_PLACE_ROWS_BELOW` over tier ids
    ///   84 to 93 (each row's parts read in place are its own); seat 4 steps two resident rows (no cut). The engines
    ///   read in place only on a pass of one row a seat; the test calls `in_place_reads` on this pass directly, so a
    ///   cut that reads in place is held inside a run of several rows too.
    ///
    /// **Mutation.** Make a row's cut its own (its index added to its reach): the prompt run is forty runs.
    #[test]
    fn a_streamed_passs_table_runs_leave_the_row_by_row_table() {
        use crate::engine::StepRow;
        use crate::row_staging::{TableRuns, table_on_the_card, table_row_by_row};
        let tier = tenta_pool_runtime::KvDiskGeometry {
            first: 64,
            slots: 100,
            block_bytes: vec![32_768; 4],
        };
        let decode: Vec<u32> = (64..68).chain(0..4).chain(68..72).chain(4..32).collect();
        let prompt: Vec<u32> = (64..70).chain(32..63).collect();
        let prefixed: Vec<u32> = (0..8).chain(72..84).collect();
        let verify: Vec<u32> = (84..88)
            .chain(100..104)
            .chain(88..94)
            .chain(104..126)
            .collect();
        let resident: Vec<u32> = (56..64).collect();
        let geometry = StreamGeometry {
            store_first: 64,
            block_positions: 16,
            window_slots: 64,
            part_rows: 64,
            table_blocks: 48,
            max_rows: 64,
        };
        let row = |slot, position, table| StreamRow {
            slot,
            position,
            table,
        };
        let mut rows = vec![row(0, 639, &decode[..])];
        rows.extend((552..592).map(|position| row(1, position, &prompt[..])));
        rows.push(row(2, 319, &prefixed[..]));
        rows.extend((400..404).map(|position| row(3, position, &verify[..])));
        rows.extend((100..102).map(|position| row(4, position, &resident[..])));
        let plan = KvStreamPlan::of_tail_in_place(&rows, geometry, |_| 64)
            .expect("a plan")
            .expect("the seats stream");
        let reads = super::in_place_reads(&rows, &plan, &tier, 48);
        assert!(!reads.parts[0].is_empty(), "seat 0 reads in place");
        // each seat's reach in the step, as `Streaming::begin_step` takes it
        let mut reach = std::collections::BTreeMap::<u32, u32>::new();
        for row in &rows {
            let seat = reach.entry(row.slot).or_insert(0);
            *seat = (*seat).max(row.position + 1);
        }
        let seat_reach: Vec<u32> = rows.iter().map(|row| reach[&row.slot]).collect();
        let cut = |at: usize| super::pool_table_cut_of(&plan, &seat_reach, &reads.parts, at);
        assert!(cut(rows.len() - 1).is_none(), "a resident row is not cut");
        let steps: Vec<StepRow> = rows
            .iter()
            .map(|row| StepRow {
                slot: row.slot,
                token: 0,
                position: row.position,
            })
            .collect();
        let row_bytes = 4 * 8_193;
        // the host's table row of a seat: its ids, then entries no block names
        let row_of = |at: usize, bytes: &mut [u8]| {
            bytes.fill(0xEE);
            for (entry, id) in bytes.chunks_mut(4).zip(rows[at].table) {
                entry.copy_from_slice(&id.to_le_bytes());
            }
            if let Some(cut) = cut(at) {
                cut.apply(bytes);
            }
        };
        let runs = TableRuns::of(&steps, (row_bytes, row_bytes), cut);
        assert!(
            runs.runs().contains(&(1, 40)),
            "the prompt run is one run: {:?}",
            runs.runs()
        );
        let mut host = Vec::new();
        runs.build(&mut host, row_of);
        assert!(
            table_on_the_card(&runs, &host, rows.len())
                == table_row_by_row(rows.len(), (row_bytes, row_bytes), row_of),
            "the card's table is the row-by-row table"
        );
    }

    /// **A prompt pass with no streamed row uploads the narrow table, a tier open or not**: a seat of 40 card blocks of a
    /// streamed engine (the store, or the one-depth tier, from id 64) plans no stream (the engine's plan is none), so
    /// its pass's stride is its longest row's 27 blocks; the same pass of a seat naming store ids keeps the window's 40,
    /// and a decode step keeps 40 either way.
    ///
    /// **Mutation.** Answer the wide table for a streamed engine whatever its plan (the old rule), or drop the planned
    /// row's term: a row fails.
    #[test]
    fn a_pass_with_no_streamed_row_has_the_narrow_table() {
        let geometry = StreamGeometry {
            store_first: 64,
            block_positions: 16,
            window_slots: 64,
            part_rows: 64,
            table_blocks: 40,
            max_rows: 64,
        };
        let stride = |table: &[u32]| {
            let rows: Vec<StreamRow<'_>> = (400..432)
                .map(|position| StreamRow {
                    slot: 0,
                    position,
                    table,
                })
                .collect();
            let streamed = KvStreamPlan::of_tail_in_place(&rows, geometry, |_| 64)
                .expect("a plan")
                .is_some();
            let prompt_blocks = 432_usize.div_ceil(16);
            (
                crate::engine::table_stride_of(true, streamed, prompt_blocks, 40),
                crate::engine::table_stride_of(false, streamed, prompt_blocks, 40),
            )
        };
        let resident: Vec<u32> = (0..40).collect();
        assert_eq!(stride(&resident), (27, 40), "no streamed row: narrow");
        let streamed: Vec<u32> = (64..74).chain(0..30).collect();
        assert_eq!(stride(&streamed), (40, 40), "a streamed row: the window");
    }

    /// **A pass whose rows all lie below the first id past the card copies no table and plans nothing; one block past it
    /// gives the plan `of_tail_in_place` gives** (`tables_of_a_streamed_pass`): two seats of 40 blocks in a host table
    /// of 40 ids a seat, the card's ids below 64. Seat 1's prompt rows reach block 26; its blocks 27 on name id 64, which
    /// no row reaches, so the pass is resident. A row at position 432 (block 27) reaches id 64: each seat's blocks
    /// through its reach come back once (seat 1's 28, seat 0's 40 beside it), and the plan over the rows borrowing them
    /// is the one the whole-table copy a row gives (the old road), a streamed one.
    ///
    /// The plan's refusal ahead of the early answer comes first: 65 rows of a 64-row window table are refused as
    /// `of_tail_in_place` refuses them, a pass wholly on the card too.
    ///
    /// **Mutation.** Compare with `>` for `>=` (the first id past the card read as resident), read the seats' whole tables
    /// rather than their reach, answer the tables whatever the blocks, cut a seat one block short of its reach, copy a
    /// seat's whole table, have every row borrow the first seat's blocks, or drop the row refusal: an assertion fails.
    #[test]
    fn a_pass_below_the_card_copies_no_table_and_plans_nothing() {
        use crate::engine::{StepRow, tables_of_a_streamed_pass};
        let geometry = StreamGeometry {
            store_first: 64,
            block_positions: 16,
            window_slots: 64,
            part_rows: 64,
            table_blocks: 40,
            max_rows: 64,
        };
        let seat0: Vec<u32> = (0..40).collect();
        let seat1: Vec<u32> = (100..127).chain(64..77).map(|id| id % 100).collect();
        let host: Vec<u8> = seat0
            .iter()
            .chain(&seat1)
            .flat_map(|id| id.to_le_bytes())
            .collect();
        let rows = |positions: std::ops::Range<u32>| -> Vec<StepRow> {
            positions
                .map(|position| StepRow {
                    slot: 1,
                    token: 0,
                    position,
                })
                .collect()
        };
        let plan_of = |rows: &[StepRow], tables: Vec<&[u32]>| {
            let streamed: Vec<StreamRow<'_>> = rows
                .iter()
                .zip(tables)
                .map(|(row, table)| StreamRow {
                    slot: row.slot,
                    position: row.position,
                    table,
                })
                .collect();
            KvStreamPlan::of_tail_in_place(&streamed, geometry, |_| 64)
        };
        let whole = |rows: &[StepRow]| -> Vec<&[u32]> {
            rows.iter()
                .map(|row| {
                    if row.slot == 0 {
                        seat0.as_slice()
                    } else {
                        seat1.as_slice()
                    }
                })
                .collect()
        };
        let resident = rows(400..432);
        assert!(
            tables_of_a_streamed_pass(&resident, &host, (40, 64), 64)
                .expect("rows the table holds")
                .is_none(),
            "every row below the card: no table copied"
        );
        assert!(
            plan_of(&resident, whole(&resident))
                .expect("a plan")
                .is_none(),
            "of_tail_in_place plans nothing for the same rows"
        );
        let seat0_rows: Vec<StepRow> = (620..640)
            .map(|position| StepRow {
                slot: 0,
                token: 0,
                position,
            })
            .collect();
        let mut past = seat0_rows.clone();
        past.extend(rows(400..433));
        let seats = tables_of_a_streamed_pass(&past, &host, (40, 64), 64)
            .expect("rows the table holds")
            .expect("a row reaches id 64");
        assert_eq!(
            seats,
            [(0, seat0.clone()), (1, seat1[..28].to_vec())].into(),
            "each seat's blocks through its reach, once"
        );
        let planned = plan_of(&past, crate::engine::row_tables_of(&past, &seats))
            .expect("a plan")
            .expect("the seat streams");
        assert_eq!(
            Some(planned),
            plan_of(&past, whole(&past)).expect("a plan"),
            "the plan of_tail_in_place gives over the whole tables"
        );
        assert!(
            tables_of_a_streamed_pass(&seat0_rows, &host, (40, 64), 64)
                .expect("rows the table holds")
                .is_none(),
            "a seat wholly on the card"
        );
        // the plan's refusals first: a resident pass of more rows than the window table holds is refused as the plan
        // refuses it (the same refusal, a resident pass or not)
        let over = rows(400..465);
        let refused = tables_of_a_streamed_pass(&over, &host, (40, 64), 64)
            .expect_err("65 rows of a 64-row table");
        assert_eq!(
            refused,
            StreamRefusal::RowsPastTheTable { rows: 65, most: 64 }
        );
        assert_eq!(
            plan_of(&over, whole(&over)).expect_err("the plan refuses them"),
            refused,
            "the same refusal as of_tail_in_place"
        );
        let resident_over: Vec<StepRow> = (0..65)
            .map(|position| StepRow {
                slot: 0,
                token: 0,
                position,
            })
            .collect();
        assert_eq!(
            tables_of_a_streamed_pass(&resident_over, &host, (40, 64), 64),
            Err(StreamRefusal::RowsPastTheTable { rows: 65, most: 64 }),
            "a pass wholly on the card is refused too, before its early answer"
        );
    }

    /// **Every pass that plans a stream goes through `begin_pass`, and only it builds the rows' tables**: over
    /// the production code of every `.rs` file under this crate's `src` (comments dropped, every `#[cfg(test)]` item
    /// dropped, inline test modules included, and the files a test-only `mod` declaration loads left out),
    /// `begin_streamed_step` is called by exactly the three entries that step rows, `queue_step` (`engine.rs`), the
    /// mixed pass (`engine/runs.rs`) and verify (`engine/verify.rs`); the one planner `KvStreamSide::begin_pass` by it
    /// and by the dense engine's one entry (`queue_with`, `dense.rs`); `Streaming::begin_step` and
    /// `KvStreamPlan::of_tail_in_place` each have one call, the first in `begin_pass` and the second in `begin_step`,
    /// and `tables_of_a_streamed_pass` and `row_tables_of` one each, in `begin_pass`, ahead of the plan. So the
    /// per-pass early answer (a pass below the card is the resident pass) covers every entry of both engines.
    ///
    /// **Mutation.** A fourth call of `begin_streamed_step` (one placed below `engine.rs`'s first test module too), a
    /// third of `begin_pass` (a dense entry planning its own), a second of `begin_step`, or a plan made outside
    /// `begin_pass`: an assertion fails.
    #[test]
    fn every_entry_that_plans_a_stream_goes_through_begin_pass() {
        use std::path::{Path, PathBuf};
        /// Whether the attribute text `attribute` (`#[...]`) compiles its item only under test.
        fn test_only(attribute: &str) -> bool {
            let compact: String = attribute.chars().filter(|c| !c.is_whitespace()).collect();
            compact == "#[cfg(test)]" || compact.starts_with("#[cfg(all(test,")
        }
        /// `source` with its comments dropped and every test-only item cut (its attributes, its signature, its body or
        /// its `;`), and the names (with any `#[path]`) of the test-only `mod name;` declarations it holds.
        fn production(source: &str) -> (String, Vec<(String, Option<String>)>) {
            let chars: Vec<char> = source.chars().collect();
            // the code with comments blanked and strings kept, and each code position's kind (true: code)
            let mut code = String::with_capacity(source.len());
            let mut kind = Vec::with_capacity(chars.len());
            let mut at = 0;
            while at < chars.len() {
                let rest = |n: usize| chars.get(at + n).copied().unwrap_or('\0');
                let (c, next) = (chars[at], rest(1));
                let take = |from: usize,
                            to: usize,
                            as_code: bool,
                            code: &mut String,
                            kind: &mut Vec<bool>| {
                    for &c in &chars[from..to.min(chars.len())] {
                        code.push(if as_code || c == '\n' { c } else { ' ' });
                        kind.push(false);
                    }
                };
                let end = if c == '/' && next == '/' {
                    let end = (at..chars.len())
                        .find(|&i| chars[i] == '\n')
                        .unwrap_or(chars.len());
                    take(at, end, false, &mut code, &mut kind);
                    end
                } else if c == '/' && next == '*' {
                    let mut depth = 0;
                    let mut i = at;
                    while i < chars.len() {
                        if chars[i] == '/' && chars.get(i + 1) == Some(&'*') {
                            depth += 1;
                            i += 2;
                        } else if chars[i] == '*' && chars.get(i + 1) == Some(&'/') {
                            depth -= 1;
                            i += 2;
                            if depth == 0 {
                                break;
                            }
                        } else {
                            i += 1;
                        }
                    }
                    take(at, i, false, &mut code, &mut kind);
                    i
                } else if c == 'r'
                    && (next == '"' || (next == '#' && (rest(2) == '"' || rest(2) == '#')))
                {
                    let hashes = chars[at + 1..].iter().take_while(|c| **c == '#').count();
                    let open = at + 1 + hashes + 1;
                    let closing: Vec<char> = std::iter::once('"')
                        .chain(std::iter::repeat_n('#', hashes))
                        .collect();
                    let close = (open..chars.len())
                        .find(|&i| chars[i..].starts_with(&closing))
                        .map_or(chars.len(), |i| i + closing.len());
                    take(at, close, true, &mut code, &mut kind);
                    close
                } else if c == '"' {
                    let mut i = at + 1;
                    while i < chars.len() && chars[i] != '"' {
                        i += if chars[i] == '\\' { 2 } else { 1 };
                    }
                    take(at, i + 1, true, &mut code, &mut kind);
                    i + 1
                } else if c == '\'' && (next == '\\' || rest(2) == '\'') {
                    let mut i = at + 1;
                    while i < chars.len() && chars[i] != '\'' {
                        i += if chars[i] == '\\' { 2 } else { 1 };
                    }
                    take(at, i + 1, true, &mut code, &mut kind);
                    i + 1
                } else {
                    code.push(c);
                    kind.push(true);
                    at + 1
                };
                at = end;
            }
            let text: Vec<char> = code.chars().collect();
            let is_code = |i: usize| kind.get(i).copied().unwrap_or(false);
            // the end of the bracket opened at `open` (a code `[`, `(` or `{`), past its match
            let matching = |open: usize| -> usize {
                let mut depth = 0_i32;
                for (i, &c) in text.iter().enumerate().skip(open) {
                    if !is_code(i) {
                        continue;
                    }
                    match c {
                        '[' | '(' | '{' => depth += 1,
                        ']' | ')' | '}' => {
                            depth -= 1;
                            if depth == 0 {
                                return i + 1;
                            }
                        }
                        _ => {}
                    }
                }
                text.len()
            };
            let (mut kept, mut declared) = (String::with_capacity(code.len()), Vec::new());
            let mut i = 0;
            while i < text.len() {
                if !(is_code(i) && text[i] == '#' && text.get(i + 1) == Some(&'[')) {
                    kept.push(text[i]);
                    i += 1;
                    continue;
                }
                let close = matching(i + 1);
                let attribute: String = text[i..close].iter().collect();
                if !test_only(&attribute) {
                    kept.extend(&text[i..close]);
                    i = close;
                    continue;
                }
                // the item: further attributes, then up to a `;` at depth 0 or through the first `{`'s match
                let mut j = close;
                let mut path = None;
                loop {
                    while j < text.len() && text[j].is_whitespace() {
                        j += 1;
                    }
                    if j < text.len() && text[j] == '#' && text.get(j + 1) == Some(&'[') {
                        let end = matching(j + 1);
                        let more: String = text[j..end].iter().collect();
                        if let Some(value) = more.strip_prefix("#[path = \"") {
                            path = value.split('"').next().map(str::to_owned);
                        }
                        j = end;
                    } else {
                        break;
                    }
                }
                let start = j;
                // A named struct field or initializer ends at a comma or the
                // enclosing brace. Scanning on to a semicolon can hide the
                // rest of an impl, including a real planner call.
                let name_end = (start..text.len())
                    .find(|&at| !(text[at].is_alphanumeric() || text[at] == '_'))
                    .unwrap_or(text.len());
                let field =
                    text.get(name_end) == Some(&':') && text.get(name_end + 1) != Some(&':');
                let mut end = text.len();
                let mut k = j;
                while k < text.len() {
                    if is_code(k) {
                        match text[k] {
                            ',' | '}' if field => {
                                end = k + usize::from(text[k] == ',');
                                break;
                            }
                            ';' => {
                                end = k + 1;
                                break;
                            }
                            '{' => {
                                end = matching(k);
                                break;
                            }
                            '(' | '[' => {
                                k = matching(k);
                                continue;
                            }
                            _ => {}
                        }
                    }
                    k += 1;
                }
                let item: String = text[start..end].iter().collect();
                let words: Vec<&str> = item.split_whitespace().collect();
                if let Some(at) = words.iter().position(|word| *word == "mod")
                    && let Some(name) = words.get(at + 1).and_then(|name| name.strip_suffix(';'))
                {
                    declared.push((name.to_owned(), path));
                }
                for c in &text[i..end] {
                    if *c == '\n' {
                        kept.push('\n');
                    }
                }
                i = end;
            }
            (kept, declared)
        }
        /// The production functions of `source` that call `needle`, in order (one entry a call).
        fn callers(source: &str, needle: &str) -> Vec<String> {
            let (mut found, mut function) = (Vec::new(), String::new());
            for line in source.lines() {
                let trimmed = line.trim_start();
                // a definition: `fn` behind nothing but its visibility and qualifiers
                if let Some(at) = trimmed.find("fn ")
                    && trimmed[..at].split_whitespace().all(|word| {
                        matches!(
                            word,
                            "pub" | "pub(crate)" | "pub(super)" | "const" | "unsafe" | "async"
                        )
                    })
                {
                    function = trimmed[at + 3..]
                        .chars()
                        .take_while(|c| c.is_alphanumeric() || *c == '_')
                        .collect();
                }
                if line.contains(needle)
                    && !trimmed.contains(&format!("fn {}", needle.trim_end_matches('(')))
                {
                    found.push(function.clone());
                }
            }
            found
        }
        fn walk(dir: &Path, files: &mut Vec<PathBuf>) {
            for entry in std::fs::read_dir(dir).expect("the crate's sources") {
                let path = entry.expect("an entry").path();
                if path.is_dir() {
                    walk(&path, files);
                } else if path.extension().is_some_and(|extension| extension == "rs") {
                    files.push(path);
                }
            }
        }
        let (kept, _) = production(
            "struct Rank { #[cfg(test)] fault: bool, a: u32 } fn run() { let r = Rank { #[cfg(test)] fault: false, a: 1 }; r.begin_pass(); }",
        );
        assert_eq!(
            kept,
            "struct Rank {  a: u32 } fn run() { let r = Rank {  a: 1 }; r.begin_pass(); }"
        );
        assert_eq!(callers(&kept, ".begin_pass(").len(), 1);
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
        let mut files = Vec::new();
        walk(&root, &mut files);
        files.sort();
        let mut sources: Vec<(PathBuf, String)> = Vec::new();
        let mut test_files = std::collections::BTreeSet::new();
        for file in &files {
            let (kept, declared) = production(&std::fs::read_to_string(file).expect("a source"));
            let dir = file.parent().expect("a directory");
            let stem = file
                .file_stem()
                .and_then(|stem| stem.to_str())
                .unwrap_or("");
            let children = if matches!(stem, "lib" | "mod") {
                dir.to_path_buf()
            } else {
                dir.join(stem)
            };
            for (name, path) in declared {
                match path {
                    Some(path) => {
                        test_files.insert(dir.join(path));
                    }
                    None => {
                        test_files.insert(children.join(format!("{name}.rs")));
                        test_files.insert(children.join(&name).join("mod.rs"));
                    }
                }
            }
            sources.push((file.clone(), kept));
        }
        let sources: Vec<(String, String)> = sources
            .into_iter()
            .filter(|(file, _)| !test_files.contains(file))
            .map(|(file, kept)| {
                // a source is named the same on every system: `/` between a directory and a file
                let name = file
                    .strip_prefix(&root)
                    .expect("under src")
                    .to_string_lossy()
                    .replace(std::path::MAIN_SEPARATOR, "/");
                (name, kept)
            })
            .collect();
        assert!(
            sources.len() > 100,
            "the walk found the sources: {}",
            sources.len()
        );
        assert!(
            !sources
                .iter()
                .any(|(file, _)| file == "engine/prompt_class_tests.rs"),
            "a test-only module's file is left out"
        );
        let calls = |needle: &str| -> Vec<(String, String)> {
            let mut found: Vec<(String, String)> = sources
                .iter()
                .flat_map(|(file, source)| {
                    callers(source, needle)
                        .into_iter()
                        .map(|function| (file.clone(), function))
                })
                .collect();
            found.sort();
            found
        };
        let named = |pairs: &[(&str, &str)]| -> Vec<(String, String)> {
            let mut found: Vec<(String, String)> = pairs
                .iter()
                .map(|(file, function)| ((*file).to_owned(), (*function).to_owned()))
                .collect();
            found.sort();
            found
        };
        assert_eq!(
            calls("begin_streamed_step("),
            named(&[
                ("engine.rs", "queue_step"),
                ("engine/runs.rs", "step_runs"),
                ("engine/verify.rs", "verify_step"),
            ]),
            "the entries that step rows"
        );
        assert_eq!(
            calls(".begin_pass("),
            named(&[
                ("engine.rs", "begin_streamed_step"),
                ("dense.rs", "queue_pass"),
            ]),
            "the one planner's callers: the hybrid's entries and the dense engine's"
        );
        assert_eq!(
            calls(".begin_step("),
            named(&[("engine/kv_stream.rs", "begin_pass")]),
            "the stream plan's one caller"
        );
        assert_eq!(
            calls("tables_of_a_streamed_pass("),
            named(&[("engine/kv_stream.rs", "begin_pass")]),
            "the early answer's one caller"
        );
        assert_eq!(
            calls("row_tables_of("),
            named(&[("engine/kv_stream.rs", "begin_pass")]),
            "the rows' borrow's one caller"
        );
        assert_eq!(
            calls("of_tail_in_place("),
            named(&[("engine/kv_stream.rs", "begin_step")]),
            "the plan's one maker"
        );
    }

    /// **A ring span's end on every row's split grid passes; one inside a row's split is refused by name before any
    /// dispatch**: under the card's rule (splits doubling with the length) every row's split divides the seat's, so the
    /// tail's first split is whole; a rule that gave a tail row a split of 40 positions is refused, and a row before
    /// the span's end is never asked.
    #[test]
    fn a_tail_starting_inside_a_rows_split_is_refused_by_name() {
        let plan = planned(400..432, |_| 64);
        assert_eq!(
            plan.stream_until[0], 192,
            "the span ends at the split boundary past the last host block"
        );
        assert_ne!(plan.stream_until[0], NOT_STREAMED);
        tail_on_the_split_grid(&plan).expect("every row's split divides the span's end");
        let odd = planned(400..432, |len| if len == 432 { 64 } else { 40 });
        let refused =
            tail_on_the_split_grid(&odd).expect_err("a tail row's split of 40 does not divide 192");
        assert!(
            refused
                .0
                .contains("ends at position 192, inside a split of 40 positions"),
            "{}",
            refused.0
        );
        // rows before the span's end attend no tail: a split that does not divide it is not asked
        let before = planned(150..182, |len| if len == 182 { 64 } else { 40 });
        assert!(
            before
                .stream_until
                .iter()
                .zip(&before.row_position)
                .all(|(until, position)| position < until),
            "every row lies before its span's end"
        );
        tail_on_the_split_grid(&before).expect("no row attends a tail");
    }
}

#[cfg(test)]
mod tier_tests {
    use super::{StagedRun, on_the_tier, parts_by_home, refuse_tier_write_back};
    use tenta_pool_runtime::KvDiskGeometry;

    /// Card blocks `[0, 8)`, store slots `[8, 12)`, the tier's slots `[12, 16)`.
    fn tier() -> KvDiskGeometry {
        KvDiskGeometry {
            first: 12,
            slots: 4,
            block_bytes: vec![64; 2],
        }
    }

    const fn run(store_first: u32, slot_first: u32, count: u32) -> StagedRun {
        StagedRun {
            store_first,
            slot_first,
            count,
        }
    }

    /// **A block is on the tier exactly where the tier's geometry holds it**, and nowhere without a tier: a store id, a
    /// card id and an id past the tier's slots are not; a geometry that starts at the store's first id (a device whose
    /// store is itself the tier) holds every store id.
    ///
    /// **Mutation.** Test `id >= first` alone: the id past the tier's slots passes and this fails.
    #[test]
    fn a_block_is_on_the_tier_where_the_tiers_geometry_holds_it() {
        let deep = tier();
        assert!(!on_the_tier(Some(&deep), 3));
        assert!(!on_the_tier(Some(&deep), 11));
        assert!(on_the_tier(Some(&deep), 12));
        assert!(on_the_tier(Some(&deep), 15));
        assert!(!on_the_tier(Some(&deep), 16));
        assert!(!on_the_tier(None, 12));
        let store_is_the_tier = KvDiskGeometry {
            first: 8,
            slots: 8,
            block_bytes: vec![64; 2],
        };
        assert!((8..16).all(|id| on_the_tier(Some(&store_is_the_tier), id)));
        assert!(!on_the_tier(Some(&store_is_the_tier), 7));
    }

    /// **A run is cut where its blocks' home changes**, card, store and tier parts each of their own with their slots
    /// following, and a run of one home is left whole.
    ///
    /// **Mutation.** Cut at the resident prefix alone (the old two-way cut): the store and tier blocks share a part and
    /// this fails.
    #[test]
    fn a_run_is_cut_where_its_blocks_home_changes() {
        let deep = tier();
        assert_eq!(
            parts_by_home(run(6, 2, 8), 8, Some(&deep)),
            vec![run(6, 2, 2), run(8, 4, 4), run(12, 8, 2)]
        );
        assert_eq!(
            parts_by_home(run(9, 0, 2), 8, Some(&deep)),
            vec![run(9, 0, 2)]
        );
        assert_eq!(
            parts_by_home(run(10, 0, 4), 8, None),
            vec![run(10, 0, 4)],
            "without a tier every id past the card is the store's"
        );
        assert!(parts_by_home(run(4, 0, 0), 8, Some(&deep)).is_empty());
    }

    /// **A step whose write-back names a tier block is refused by name, and no other**: card and store write-backs pass,
    /// a run reaching one tier block is named with that block's ring slot.
    ///
    /// **Mutation.** Test only a run's first block: the run that crosses into the tier passes and this fails.
    #[test]
    fn a_write_back_naming_a_tier_block_is_refused_by_name() {
        let deep = tier();
        assert!(refuse_tier_write_back(&[run(2, 0, 3), run(8, 3, 4)], Some(&deep)).is_ok());
        assert!(refuse_tier_write_back(&[run(10, 0, 4)], None).is_ok());
        let refused =
            refuse_tier_write_back(&[run(2, 0, 3), run(10, 5, 3)], Some(&deep)).unwrap_err();
        assert!(
            refused
                .0
                .contains("writes back block id 12 from ring slot 7"),
            "{}",
            refused.0
        );
    }

    /// **On one depth a store id's home is the tier** (`engine::tier_store`: the tier starts at the card's block count and
    /// holds the store's whole range): a run across the card's last block is cut into its card part and one tier part,
    /// never a host-store part, and a write-back of a tier block is still refused (a seat's writes stay on the card).
    ///
    /// **Mutation.** Start the tier one id past the card's count: the run keeps a host part and this fails.
    #[test]
    fn on_one_depth_a_store_ids_home_is_the_tier() {
        let one_depth = KvDiskGeometry {
            first: 8,
            slots: 8,
            block_bytes: vec![64; 2],
        };
        let parts = parts_by_home(run(6, 0, 6), 8, Some(&one_depth));
        assert_eq!(parts, vec![run(6, 0, 2), run(8, 2, 4)]);
        assert!(!on_the_tier(Some(&one_depth), parts[0].store_first));
        assert!(
            (parts[1].store_first..parts[1].store_first + parts[1].count)
                .all(|id| on_the_tier(Some(&one_depth), id))
        );
        assert!(refuse_tier_write_back(&[run(4, 0, 4)], Some(&one_depth)).is_ok());
        assert!(refuse_tier_write_back(&[run(7, 0, 2)], Some(&one_depth)).is_err());
    }
}
