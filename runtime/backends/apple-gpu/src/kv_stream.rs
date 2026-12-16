// =============================================================================
// File: kv_stream.rs
// Description: A pass's streamed key/value history (ADR-0069 B3, commit 3; the dense and the hybrid engine's one
//              road): a pass whose seats hold blocks on the disk tier walks the shared
//              `tenta_pool_runtime::stream_plan::KvStreamPlan` (its rounds, its parts, its staged runs), stages each
//              round's blocks of an attention layer from `Loc::Block` through the pool's one copy queue into the stream
//              window, and attends them there by parts of whole chunks; the layer's appends, the resident prefix and
//              every seat with nothing on disk are encoded as on the resident road.
// Example: let stream = StreamedPass::of(device, &pool, window, &runs)?; encode_layer(&mut batch, kernels, paging, &runs, &tables, slots, streamed)?;
// =============================================================================

//! **Nothing here is the Apple GPU's own plan.** Which blocks a step stages, the slot each takes, the rounds whose
//! windows fit at once and the parts of a seat past the window are `KvStreamPlan::of_tail_in_place`'s (the CPU's `kv_stream` and
//! NVIDIA's ring build the same plan), from the pass's rows and this device's figures: the store's first block id,
//! sixteen positions a block, the window's slots, the rows a seat past it steps at once, and a split of
//! [`ATTENTION_CHUNK_POSITIONS`] (every Apple attention kernel's chunk: a part of whole chunks is a part the kernels
//! attend with the resident bits, `attention_paged_in_part` and `attention_chunk_partials_in_part`). The copies are the
//! pool's `HostCopyQueue` (a disk read, unsealed on the copy thread, or a copy out of the pool's arena, into the
//! window's places, [`crate::pool_spill::WINDOW_KEYS_PLACE`]).
//!
//! **Where a block is read.** A seat with nothing on disk is attended in place, before the layer's first cut, as on the
//! resident road. A streamed seat's resident prefix (the entries below the plan's `stream_from`, card blocks by the
//! plan's rule) is one part read in place through the seat's *card table* (its row with every store id named as block
//! 0, which no part reads); every block from `stream_from` to the plan's `stream_until`, card or store, is read from the
//! window slot the plan's table names; the resident tail from `stream_until` on (card blocks: the room road spills a
//! seat's oldest blocks) is the row's last part, read in place through the card table after the window's parts.
//!
//! **The read-ahead.** A step's loads (a round of an attention layer, the shared plan's `KvStreamPlan::load_of`)
//! alternate between two windows (`KvStreamPlan::window_of`). At each load what is encoded is committed
//! ([`MetalBatch::flush`]), so the device runs the load before while this one is staged; a window is staged again only
//! once the command buffer of its last reader has completed ([`MetalBatch::wait_committed`]). A round that stages a block
//! the step writes waits for everything encoded instead ([`MetalBatch::flush_and_wait`]), so the layer's appends are in
//! the pool before the stage-in copies them.
//!
//! **Bits.** A row's parts name the same positions with the same bytes wherever they are read, in the same chunks:
//! a decode or verify row's chunk partials are written part by part into one partials region and combined once after
//! the layer's last round; a prompt row's running maximum, sum and accumulation are carried from part to part. So a
//! streamed row is the resident row bit for bit.
//!
//! **Nothing is written back.** A pass writes only card blocks (every seat's keep tail stays on the card), so a
//! round's write-back that names a card block is the pool's own bytes already (the append wrote the pool before the
//! stage-in) and is no copy; one naming a store id is refused by name before any dispatch ([`TIERED`]).
//!
//! **A card-only pass builds nothing here**: [`StreamedPass::of`] answers `None` from one figure of the table (no store
//! slot in use) or the seats' own rows, and the pass takes today's dispatches.

use crate::device::{MetalBatch, MetalBuffer, MetalDevice, MetalView, MetalViewMut};
use crate::kernels::{ATTENTION_CHUNK_POSITIONS, KernelSet, PromptPart};
use crate::pool_copies::PoolStore;
use crate::pool_spill::{WINDOW_KEYS_PLACE, WINDOW_VALUES_PLACE};
use crate::refusal::{AppleRefusal, AppleResult};
use crate::seats::SeatPool;
use crate::shape::{AttentionShape, KvPaging, KvPlane, PagedAppendShape};
use std::cell::Cell;
use std::time::Instant;
use tenta_pool_runtime::stream_plan::{
    KvStreamPlan, NOT_STREAMED, Round, STREAM_WINDOWS, StreamGeometry, StreamRow,
};
use tenta_pool_runtime::{ArenaId, CopyOp, CopyQueue, Fence, Loc, Submitted};

/// The positions one attention chunk holds: the split the plan cuts every span and part on.
const CHUNK: u32 = ATTENTION_CHUNK_POSITIONS as u32;

/// **The refusal of a step that would write a block on the disk tier** (the CPU's `TIERED`): a seat's keep tail never
/// spills, so a round's write-back naming a store id is a broken invariant, refused by name before any dispatch.
pub(crate) const TIERED: &str = "a streamed step would write a key/value block on the disk tier: a seat's keep tail \
                                 stays on the card, so its write-back is refused before any dispatch";

fn refused(reason: String) -> AppleRefusal {
    AppleRefusal::InputRefused(reason)
}

/// **One run's append and attention in a pass** (a seat's rows; the dense and the hybrid pass): its append's shape,
/// its attention's shape, whether it runs the chunk partials and their combine, where its partials sit, its first row
/// among the pass's rows and how many it has.
pub(crate) struct AttentionRun {
    pub(crate) append: PagedAppendShape,
    pub(crate) attention: AttentionShape,
    pub(crate) split: bool,
    pub(crate) partials_at: usize,
    pub(crate) offset: usize,
    pub(crate) rows: usize,
}

/// **The set slots one layer's appends and attention read and write**, and the bytes of a row of each.
#[derive(Clone, Copy)]
pub(crate) struct LayerSlots {
    pub(crate) key_rows: usize,
    pub(crate) value_rows: usize,
    pub(crate) keys: usize,
    pub(crate) values: usize,
    pub(crate) query: usize,
    pub(crate) attended: usize,
    pub(crate) partials: usize,
    pub(crate) kv_row_bytes: usize,
    pub(crate) query_row_bytes: usize,
}

/// **A pass's stream window** (ADR-0069 B3, commit 3; the dense and the hybrid engine each cut one): two key and two
/// value buffers of `slots` blocks of one attention layer (shared by every layer, a step's loads alternating between
/// them: the read-ahead), registered as four places of the pool's copy queue past its arenas, and the prompt's carry
/// kept from pass to pass. Cut once, where a disk store is attached.
pub(crate) struct StreamWindow {
    /// Each window's keys and values, of [`STREAM_WINDOWS`]: a step's loads alternate between them
    /// (`KvStreamPlan::window_of`).
    keys: [MetalBuffer; STREAM_WINDOWS],
    values: [MetalBuffer; STREAM_WINDOWS],
    slots: u32,
    part_rows: u32,
    carry: Option<MetalBuffer>,
    /// **The unsealed tier's file, mapped where the window is cut** ([`MappedTier`]): its blocks read in place; `None`
    /// for a sealed tier, whose blocks take the copy road.
    mapped: Option<MappedTier>,
    /// Each window: the command buffer its last reader was encoded in (the batch's serial, its index), `None` before
    /// the first load into it. **The window's, not a pass's plan's**: a Gemma 4 pass that streams several full lanes
    /// stages them through the same two windows, each lane's plan in turn, so a window is staged again only once its
    /// last reader of any plan completed (a reader of an earlier batch's serial is no reader of this one).
    readers: Cell<[Option<(u64, usize)>; STREAM_WINDOWS]>,
}

/// **The tier's file mapped read-only and shared, with the no-copy Metal buffer over it**
/// (`decisions/ADR-0069-amendment-2026-11-25-a-tier-read-in-place.md`; a one-memory device, an unsealed tier).
///
/// The borrower's contract of [`tenta_pool_runtime::KvDisk::file_to_map`]: mapped once, where the stream window is cut
/// at the tier's attach before the start lines, never while serving; read-only (`PROT_READ`, shared), nothing written
/// through the descriptor, which is used for the one `mmap` call and never cloned or kept; the buffer is dropped, then
/// the file unmapped, then the tier this holds released, so the mapping never outlives the tier.
///
/// **A read in place asks no write count**: a pass reads a slot in place only where the step's block table names a
/// tier block of the seat (`StreamedPass::in_place`, built from the table's ids alone), which it does only once the
/// spill that wrote it has committed. A spill writes the slot through the file, so a pass reads what it wrote through
/// the same pages, with no second copy.
pub(crate) struct MappedTier {
    /// The buffer over the mapping, dropped first.
    buffer: Option<MetalBuffer>,
    at: usize,
    length: usize,
    /// The tier, held past the unmapping.
    _disk: std::sync::Arc<tenta_pool_runtime::KvDisk>,
}

impl Drop for MappedTier {
    fn drop(&mut self) {
        drop(self.buffer.take());
        crate::ffi::unmap(self.at, self.length);
        crate::device::MAPPED_FILE_BYTES
            .fetch_sub(self.length as u64, std::sync::atomic::Ordering::Relaxed);
    }
}

impl MappedTier {
    /// **The mapping of `disk`'s file**: `Ok(None)` for a sealed tier, which lends no file.
    ///
    /// # Errors
    /// A mapping the system refuses or a buffer Metal refuses over it (a file past the device's largest buffer), by
    /// name: the caller reads that tier through the copy road and says so.
    fn of(
        device: &MetalDevice,
        disk: &std::sync::Arc<tenta_pool_runtime::KvDisk>,
    ) -> Result<Option<Self>, String> {
        let Some(file) = disk.file_to_map() else {
            return Ok(None);
        };
        let length = usize::try_from(disk.bytes())
            .map_err(|_| format!("a file of {} B past the address space", disk.bytes()))?
            .next_multiple_of(crate::ffi::page_bytes());
        let refused = |what: &str| format!("the file of {length} B could not be {what}");
        let at = crate::ffi::map_shared_read(std::os::fd::AsRawFd::as_raw_fd(&file), length)
            .ok_or_else(|| refused("mapped read-only"))?;
        crate::device::MAPPED_FILE_BYTES
            .fetch_add(length as u64, std::sync::atomic::Ordering::Relaxed);
        let mut tier = Self {
            buffer: None,
            at,
            length,
            _disk: std::sync::Arc::clone(disk),
        };
        tier.buffer = Some(
            device
                .wrap_mapped(at, length)
                .map_err(|error| refused(&format!("wrapped as a Metal buffer ({error})")))?,
        );
        Ok(Some(tier))
    }

    /// The bytes mapped.
    pub(crate) const fn length(&self) -> usize {
        self.length
    }
}

/// Tests: **the blocks of a layer read in place since the process started**, a layer's part counted once.
#[cfg(test)]
pub(crate) static READ_IN_PLACE_BLOCKS: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

impl StreamWindow {
    /// **The window of `slots` blocks over `pool`'s paging**, registered in its store's places, with a carry of
    /// `carry_bytes` for seats past it stepping at most `part_rows` rows at once.
    ///
    /// # Errors
    /// A pool with no store, a window of no slot or no rows, or a buffer the device refuses, by name.
    pub(crate) fn cut(
        device: &MetalDevice,
        pool: &SeatPool,
        slots: u32,
        part_rows: u32,
        carry_bytes: usize,
    ) -> AppleResult<Self> {
        let store = pool.jobs().store().ok_or_else(|| {
            AppleRefusal::PrecisionRefused(
                "a stream window on a pool with no key/value disk store".to_owned(),
            )
        })?;
        if slots == 0 || part_rows == 0 {
            return Err(AppleRefusal::PrecisionRefused(format!(
                "a stream window of {slots} slots for steps of {part_rows} rows"
            )));
        }
        let paging = pool.paging().with_blocks(slots)?;
        let keys = [
            device.allocate(paging.key_cache_bytes())?,
            device.allocate(paging.key_cache_bytes())?,
        ];
        let values = [
            device.allocate(paging.value_cache_bytes())?,
            device.allocate(paging.value_cache_bytes())?,
        ];
        let carry = device.allocate(carry_bytes.max(4))?;
        // a tier whose file the system or Metal refuses to map is read through the copy road, as a sealed one, and the
        // start says so by name
        let mapped = MappedTier::of(device, &store.disk).unwrap_or_else(|reason| {
            eprintln!(
                "tenta-backend-apple-gpu pool kv_disk_tier read_in_place=off reason=\"{reason}\" (every block of \
                 the tier takes the copy road)"
            );
            None
        });
        if let Some(tier) = &mapped {
            // **priced as the file's, never the device's**: `currentAllocatedSize` counts the no-copy buffer's whole
            // length, so every read of the device's count here is taken without it (`crate::device::device_count`)
            eprintln!(
                "tenta-backend-apple-gpu pool kv_disk_tier read_in_place mapped={} taken_out_of_the_device_count={} \
                 (the tier's file pages, priced as the file's, never the device's)",
                tier.length(),
                tier.length()
            );
        }
        // window `w`'s keys at place `WINDOW_KEYS_PLACE + 2 w`, its values at the next
        let places: Vec<(u64, &MetalBuffer)> = keys
            .iter()
            .zip(&values)
            .flat_map(|(keys, values)| {
                [
                    (paging.key_block_bytes() as u64, keys),
                    (paging.value_block_bytes() as u64, values),
                ]
            })
            .collect();
        store.places.set_windows(&places);
        Ok(Self {
            keys,
            values,
            slots,
            part_rows,
            carry: Some(carry),
            mapped,
            readers: Cell::new([None; STREAM_WINDOWS]),
        })
    }

    /// **The window an engine cuts with its pool's disk store** (the dense and the hybrid engine alike): the blocks of
    /// [`crate::pool_copies::STREAM_WINDOW_POSITIONS`] positions of one attention layer, keys and values, and the
    /// prompt's carry for a pass of `rows` rows of `heads` (query heads, head width) by `carry_bytes` (the plan's pass,
    /// the widest a seat past the window steps at once; Gemma 4's carry at its widest head); the working set prices the same figures (`crate::pool_copies::stream_window_bytes`).
    ///
    /// # Errors
    /// As [`Self::cut`].
    pub(crate) fn for_steps(
        device: &MetalDevice,
        pool: &SeatPool,
        (query_heads, head_width): (usize, usize),
        rows: usize,
        carry_bytes: fn(usize, usize, usize) -> usize,
    ) -> AppleResult<Self> {
        let slots = crate::pool_copies::STREAM_WINDOW_POSITIONS
            / u64::from(crate::engine::CACHE_BLOCK_POSITIONS);
        Self::cut(
            device,
            pool,
            u32::try_from(slots).map_err(|_| AppleRefusal::OutOfRange)?,
            u32::try_from(rows).map_err(|_| AppleRefusal::OutOfRange)?,
            carry_bytes(query_heads, rows, head_width),
        )
    }

    /// **The carry for a pass that needs `bytes`**: the kept one, or (a pass of prompt runs wider than the cut's) a
    /// larger one made now and kept after.
    ///
    /// # Errors
    /// A buffer the device refuses.
    pub(crate) fn take_carry(
        &mut self,
        device: &MetalDevice,
        bytes: usize,
    ) -> AppleResult<MetalBuffer> {
        match self.carry.take() {
            Some(carry) if carry.byte_len() >= bytes => Ok(carry),
            _ => Ok(device.allocate(bytes.max(4))?),
        }
    }

    /// Keeps `carry` for the next pass.
    pub(crate) fn keep_carry(&mut self, carry: MetalBuffer) {
        self.carry = Some(carry);
    }

    /// Tests: whether the window reads the tier in place (an unsealed tier, mapped at the cut).
    #[cfg(test)]
    pub(crate) const fn reads_in_place(&self) -> bool {
        self.mapped.is_some()
    }
}

/// **The plan of a pass's rows over `geometry`, checked for this device's kernels**: `KvStreamPlan::of_tail_in_place`
/// with a split of one chunk, `None` where no row reads a block on the disk tier. Refused by name (`INVALID`, before
/// any dispatch) where the plan refuses the rows, where a round would write back a store id ([`TIERED`]), or where a
/// boundary the kernels bind (a row's `stream_from`, a `stream_until` before the seat's reach, a part's first position,
/// the end of a part before the span's last) is not on the chunk grid: never rounded, never run in another order.
///
/// # Errors
/// As above.
pub(crate) fn checked_plan(
    rows: &[StreamRow<'_>],
    geometry: StreamGeometry,
) -> AppleResult<Option<KvStreamPlan>> {
    let Some(plan) = KvStreamPlan::of_tail_in_place(rows, geometry, |_| CHUNK)
        .map_err(|refusal| refused(format!("the stream plan: {refusal}")))?
    else {
        return Ok(None);
    };
    if plan
        .rounds
        .iter()
        .flat_map(|round| &round.write_back)
        .any(|run| run.store_first + run.count > geometry.store_first)
    {
        return Err(refused(TIERED.to_owned()));
    }
    let off_grid = |what: &str, at: u32| {
        refused(format!(
            "the stream plan's {what} at position {at} is not on the attention's grid of {CHUNK} positions: a part \
             of a span is attended only in whole chunks, refused before any dispatch"
        ))
    };
    for &from in &plan.stream_from {
        if from != NOT_STREAMED && !from.is_multiple_of(CHUNK) {
            return Err(off_grid("stream_from", from));
        }
    }
    // a seat's span ending before its reach (in whole blocks) ends where its resident tail begins, a part's boundary
    let block = geometry.block_positions.max(1);
    let mut reach: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();
    for row in rows {
        let end = (row.position + 1).div_ceil(block) * block;
        let held = reach.entry(row.slot).or_insert(end);
        *held = (*held).max(end);
    }
    for (row, &until) in rows.iter().zip(&plan.stream_until) {
        if until != NOT_STREAMED
            && reach.get(&row.slot).is_some_and(|&end| until < end)
            && !until.is_multiple_of(CHUNK)
        {
            return Err(off_grid("stream_until", until));
        }
    }
    for part in plan.rounds.iter().filter_map(|round| round.part) {
        if !part.first.is_multiple_of(CHUNK) {
            return Err(off_grid("part's first", part.first));
        }
        if !part.is_last && !part.end.is_multiple_of(CHUNK) {
            return Err(off_grid("part's end", part.end));
        }
    }
    Ok(Some(plan))
}

/// **A recurrent seat's start again at position 0 lets its old history go, tiered or not** (the coordinator's rule of
/// ADR-0069 B3: tiering never changes what a word answers): the resident road maps the seat from 0, clears its state
/// and overwrites the old rows, so a seat with blocks on the disk tier gives every block back first (its disk slots
/// with them; nothing reads the old context again) and the step runs resident. **A refused step moves nothing**: the
/// caller asks after every admission check, its state record and its backing (what the resident road also does before
/// it maps), and the give-back runs only once a trial on the table shows every reach of the step maps after it
/// ([`SeatPool::maps_once_given_back`]); the map that follows then takes only blocks the trial counted. `steps` are the
/// step's `(seat, first, reach)`; a step from where its seat stands, or a seat wholly on the card, gives nothing.
///
/// # Errors
/// The trial's refusal (nothing moved), or the pool's refusal of the give-back.
pub(crate) fn restart_lets_the_tier_go(
    pool: &mut SeatPool,
    steps: &[(usize, usize, usize)],
) -> AppleResult<()> {
    let given: Vec<usize> = steps
        .iter()
        .filter(|&&(seat, first, _)| first == 0 && pool.body_on_disk(seat))
        .map(|&(seat, _, _)| seat)
        .collect();
    if given.is_empty() {
        return Ok(());
    }
    let reaches: Vec<(usize, usize)> = steps
        .iter()
        .map(|&(seat, _, reach)| (seat, reach))
        .collect();
    pool.maps_once_given_back(&given, &reaches)?;
    for seat in given {
        pool.truncate(seat, 0)?;
    }
    Ok(())
}

/// **What a start again over the tier asks the room road for, before its give-back** (`steps` the step's `(seat,
/// first, reach)`): the trial counts the blocks the step's reaches lack once the restarting seats hold nothing
/// ([`SeatPool::shortfall_once_given_back`]: a block another holder shares stays held, the window and every promise as the
/// table has them), and the road, whose wanted figure is the asked reach's blocks less what the seat holds against the
/// free blocks, is asked for the first restarting seat's held blocks, the free blocks and that shortfall, uncapped (the
/// road maps nothing): it makes exactly the shortfall, or refuses as its shortage with nothing of the seat moved.
/// Nothing where no seat starts again over the tier or the step fits now.
///
/// # Errors
/// The table's refusal of the trial's give-back.
pub(crate) fn room_a_restart_asks(
    pool: &SeatPool,
    steps: &[(usize, usize, usize)],
) -> AppleResult<Vec<(usize, usize, usize)>> {
    let given: Vec<usize> = steps
        .iter()
        .filter(|&&(seat, first, _)| first == 0 && pool.body_on_disk(seat))
        .map(|&(seat, _, _)| seat)
        .collect();
    let Some(&asker) = given.first() else {
        return Ok(Vec::new());
    };
    let reaches: Vec<(usize, usize)> = steps
        .iter()
        .map(|&(seat, _, reach)| (seat, reach))
        .collect();
    let short = pool.shortfall_once_given_back(&given, &reaches)?;
    if short == 0 {
        return Ok(Vec::new());
    }
    let block = pool.paging().block_positions() as usize;
    let asked = (pool.held_blocks(asker) + pool.free_blocks() + short) * block;
    // every other restarting seat writes from 0 too, so the road never spills the card blocks the trial counted as
    // given back (a write of no reach asks no room of its own)
    let mut writes = vec![(asker, 0, asked)];
    writes.extend(given.iter().skip(1).map(|&seat| (seat, 0, 0)));
    Ok(writes)
}

/// **A streamed pass** (the shared plan of its rows), the runs each round attends, and the tables the kernels bind.
pub(crate) struct StreamedPass {
    plan: KvStreamPlan,
    store_first: u32,
    table_blocks: usize,
    /// Each run: the position its streamed span starts at, `None` for a run read in place.
    from: Vec<Option<u32>>,
    /// Each run: the position its resident tail starts at (the plan's `stream_until` before the run's reach), `None`
    /// for a run with no tail or read in place.
    tail: Vec<Option<u32>>,
    /// Each round: the streamed runs it attends, in row order.
    round_runs: Vec<Vec<usize>>,
    /// The plan's window table, its rows the pass's.
    table: MetalBuffer,
    /// Each streamed run: its row with every store id named as block 0 (the append's and the resident prefix's).
    card_tables: Vec<Option<MetalBuffer>>,
    /// **Each decode or verify run's span read in place** ([`MappedTier`]): the end of its leading tier blocks, cut
    /// down to the chunk grid, and the table naming their tier slots; `None` for a prompt run, a run whose span begins
    /// on a card block or holds less than a chunk of tier blocks there, and every run where the tier is not mapped.
    in_place: Vec<Option<(u32, MetalBuffer)>>,
    /// The block ids those spans name, which no round stages.
    read_in_place: std::collections::BTreeSet<u32>,
}

impl StreamedPass {
    /// **The plan of a pass of `runs`** (`(seat, first position, rows)`, the pass's order) **over lane `lane` of their
    /// seats** (lane 0 of a pool of one lane is the seat's row: the dense and the hybrid engine), `None` where no run's
    /// seat holds a block of that lane on the disk tier: the card-only road, nothing built, nothing allocated. A Gemma
    /// 4 pass of ring lanes plans each lane apart (ADR-0069 amendment of 2026-12-08 on the one-depth tier), each by
    /// absolute position ([`SeatPool::stream_blocks`]): its full lanes are rows from position zero, as a seat of one
    /// lane is, and its rings stay on the device while their request lives, so a ring is planned only where an idle
    /// seat's ring was spilled whole and the seat steps again at its end (a round below every sliding row's window is
    /// neither staged nor dispatched).
    ///
    /// # Errors
    /// A seat on disk and no stream window, the plan's refusal ([`checked_plan`]), a run cut across rounds (wider
    /// than the window's part rows), a written block on the tier, or a table the device cannot hold.
    pub(crate) fn of(
        device: &MetalDevice,
        pool: &SeatPool,
        window: Option<&StreamWindow>,
        runs: &[(usize, usize, usize)],
        lane: usize,
    ) -> AppleResult<Option<Self>> {
        if !pool.any_on_disk() || !runs.iter().any(|&(seat, ..)| pool.lane_on_disk(seat, lane)) {
            return Ok(None);
        }
        let window = window.ok_or_else(|| {
            refused(
                "a step of a seat with blocks on the key/value disk tier and no stream window to read them \
                 through, refused before any dispatch"
                    .to_owned(),
            )
        })?;
        let store_first = pool
            .store_base()
            .ok_or_else(|| refused("a seat on disk on a pool with no store".to_owned()))?;
        let block = pool.paging().block_positions() as usize;
        let ids = runs
            .iter()
            .map(|&(seat, first, count)| {
                pool.stream_blocks(seat, lane, (first + count).div_ceil(block))
            })
            .collect::<AppleResult<Vec<_>>>()?;
        let mut rows = Vec::new();
        for (&(seat, first, count), table) in runs.iter().zip(&ids) {
            for position in first..first + count {
                rows.push(StreamRow {
                    slot: u32::try_from(seat).map_err(|_| AppleRefusal::OutOfRange)?,
                    position: u32::try_from(position).map_err(|_| AppleRefusal::OutOfRange)?,
                    table,
                });
            }
        }
        let table_blocks = pool.table_row_entries();
        let geometry = StreamGeometry {
            store_first,
            block_positions: pool.paging().block_positions(),
            window_slots: window.slots,
            part_rows: window.part_rows,
            table_blocks,
            max_rows: rows.len(),
        };
        let Some(plan) = checked_plan(&rows, geometry)? else {
            return Ok(None);
        };
        // each run's first row, and where its streamed span starts
        let mut offsets = Vec::with_capacity(runs.len());
        let mut offset = 0;
        for &(_, _, count) in runs {
            offsets.push(offset);
            offset += count;
        }
        let from: Vec<Option<u32>> = offsets
            .iter()
            .map(|&row| {
                plan.stream_from
                    .get(row)
                    .copied()
                    .filter(|from| *from != NOT_STREAMED)
            })
            .collect();
        // a streamed run's resident tail: its span ends before its reach in whole blocks
        let tail: Vec<Option<u32>> = runs
            .iter()
            .zip(&offsets)
            .zip(&from)
            .map(|((&(_, first, count), &row), from)| {
                let reach = (first + count).div_ceil(block) * block;
                from.and_then(|_| plan.stream_until.get(row).copied())
                    .filter(|&until| (until as usize) < reach)
            })
            .collect();
        // every streamed run lies whole in each round that holds a row of it (its rows are one row group)
        let mut round_runs = Vec::with_capacity(plan.rounds.len());
        for round in &plan.rounds {
            let (first, end) = (round.rows.0 as usize, round.rows.1 as usize);
            let mut attended = Vec::new();
            for (run, (&(seat, _, count), &start)) in runs.iter().zip(&offsets).enumerate() {
                let (lo, hi) = (start, start + count);
                if hi <= first || lo >= end || from[run].is_none() {
                    continue;
                }
                if lo < first || hi > end {
                    return Err(refused(format!(
                        "seat {seat}'s {count} rows are cut across the stream window's rounds (its parts hold \
                         {} rows at once), refused before any dispatch",
                        window.part_rows
                    )));
                }
                attended.push(run);
            }
            round_runs.push(attended);
        }
        let mut card_tables = Vec::with_capacity(runs.len());
        for (run, (&(seat, first, _), table)) in runs.iter().zip(&ids).enumerate() {
            let Some(start) = from[run] else {
                card_tables.push(None);
                continue;
            };
            // the resident prefix and every block the step writes are card blocks (the plan's rule, the keep tail)
            let prefix = start as usize / block;
            let written = first / block;
            let in_place = tail[run].map_or(written, |until| written.min(until as usize / block));
            if table
                .iter()
                .enumerate()
                .any(|(at, id)| (at < prefix || at >= in_place) && *id >= store_first)
            {
                return Err(refused(format!(
                    "seat {seat}'s resident prefix, resident tail or written blocks name the key/value disk tier: \
                     {TIERED}"
                )));
            }
            let card: Vec<u8> = table
                .iter()
                .flat_map(|&id| if id >= store_first { 0 } else { id }.to_le_bytes())
                .collect();
            card_tables.push(Some(crate::engine::uploaded(device, &card)?));
        }
        let table_bytes: Vec<u8> = plan
            .table
            .iter()
            .flat_map(|entry| entry.to_le_bytes())
            .collect();
        let table = crate::engine::uploaded(device, &table_bytes)?;
        // **the in-place read** (an unsealed tier, mapped at the cut): each streamed decode or verify run's leading tier
        // blocks (a run of fewer rows than a prompt attention's, `ATTENTION_PROMPT_MIN_ROWS`), from where its span starts
        // to the last chunk boundary they cover, are read through the mapping; every other block of the span (a card
        // block, a chunk that mixes the two) takes the window as before, and so does a prompt run's whole span: its
        // row groups read each block many times, and a staged window serves them faster than the file's pages
        // (Qwen3.5-0.8B at 18,937 tokens, 1.1 % slower read in place). The bits are the same on either road.
        let mut in_place: Vec<Option<(u32, MetalBuffer)>> = (0..runs.len()).map(|_| None).collect();
        let mut read_in_place = std::collections::BTreeSet::new();
        if window.mapped.is_some() {
            for (run, start) in from.iter().enumerate() {
                let Some(start) = start.map(|start| start as usize) else {
                    continue;
                };
                if runs[run].2 >= crate::engine::ATTENTION_PROMPT_MIN_ROWS {
                    continue;
                }
                let from_block = start / block;
                let leading = ids[run]
                    .get(from_block..)
                    .unwrap_or_default()
                    .iter()
                    .take_while(|id| **id >= store_first)
                    .count();
                let end = (from_block + leading) * block / CHUNK as usize * CHUNK as usize;
                if end <= start {
                    continue;
                }
                let mut row = vec![0_u32; table_blocks];
                for index in from_block..end / block {
                    let id = ids[run][index];
                    row[index] = id - store_first;
                    read_in_place.insert(id);
                }
                let bytes: Vec<u8> = row.iter().flat_map(|entry| entry.to_le_bytes()).collect();
                in_place[run] = Some((
                    u32::try_from(end).map_err(|_| AppleRefusal::OutOfRange)?,
                    crate::engine::uploaded(device, &bytes)?,
                ));
            }
            // a block another run reads through the window (a block two seats share, past one's in-place part) is
            // still staged: a block is skipped only where every run that names it reads it in place
            for (run, start) in from.iter().enumerate() {
                let Some(start) = *start else {
                    continue;
                };
                let through_window =
                    in_place[run].as_ref().map_or(start, |(end, _)| *end) as usize / block;
                for id in ids[run].get(through_window..).unwrap_or_default() {
                    read_in_place.remove(id);
                }
            }
        }
        Ok(Some(Self {
            in_place,
            read_in_place,
            plan,
            store_first,
            table_blocks,
            from,
            tail,
            round_runs,
            table,
            card_tables,
        }))
    }

    /// The shared plan the pass walks.
    #[cfg(test)]
    pub(crate) const fn plan(&self) -> &KvStreamPlan {
        &self.plan
    }

    /// Where run `run`'s streamed span starts, `None` for a run read in place.
    pub(crate) fn from(&self, run: usize) -> Option<u32> {
        self.from.get(run).copied().flatten()
    }

    /// Where run `run`'s resident tail starts (attended in place after the window's parts), `None` for a run with no
    /// tail or read in place.
    pub(crate) fn tail(&self, run: usize) -> Option<u32> {
        self.tail.get(run).copied().flatten()
    }

    /// **Run `run`'s card table** (its append's and its resident prefix's), `None` for a run read in place.
    pub(crate) fn card_table(&self, run: usize) -> Option<MetalView<'_>> {
        self.card_tables
            .get(run)
            .and_then(Option::as_ref)
            .and_then(|table| MetalView::new(table, 0, table.byte_len()).ok())
    }

    /// The plan's window table row of the pass's row `row`.
    fn window_table(&self, row: usize) -> AppleResult<MetalView<'_>> {
        let bytes = self.table_blocks * 4;
        Ok(MetalView::new(&self.table, row * bytes, bytes)?)
    }

    /// **The carry each streamed prompt run keeps between its parts** (its offset and bytes, a run of the chunk
    /// partials none), and the bytes of all of them.
    pub(crate) fn carries(&self, runs: &[AttentionRun]) -> (Vec<Option<(usize, usize)>>, usize) {
        let mut end = 0;
        let carries = runs
            .iter()
            .enumerate()
            .map(|(run, planned)| {
                (self.from(run).is_some() && !planned.split).then(|| {
                    let bytes = PromptPart::carry_bytes(planned.attention);
                    let at = end;
                    end = (at + bytes).next_multiple_of(256);
                    (at, bytes)
                })
            })
            .collect();
        (carries, end)
    }

    /// **Stages round `round`'s blocks of cached layer `layer` into the window** (both sides, every block of the plan's
    /// staged runs but those the pass reads in place: a card block copied out of the pool's arena, a store block read
    /// and unsealed from the tier), through the pool's copy queue, and waits their copies. Answers the blocks staged. `layer` is the pool's ordinal of an attention layer (its arenas
    /// are the queue's places `2 layer` and `2 layer + 1`; a hybrid's recurrent layers hold none and are not counted), or
    /// for Gemma 4 the lane slot the layer reads (`KvLanes::of_row`: the slot's arenas are `2 slot` and `2 slot + 1`).
    ///
    /// # Errors
    /// The queue's refusal or its failure, or copies that do not land within the queue's stall.
    pub(crate) fn stage(
        &self,
        store: &mut PoolStore,
        round: &Round,
        layer: usize,
        window: usize,
        paging: KvPaging,
    ) -> AppleResult<u64> {
        let arena = |place: usize| ArenaId(u32::try_from(place).unwrap_or(u32::MAX));
        let mut staged = 0_u64;
        let sides = [
            (
                2 * layer,
                WINDOW_KEYS_PLACE + 2 * window,
                paging.key_block_bytes() as u64,
            ),
            (
                2 * layer + 1,
                WINDOW_VALUES_PLACE + 2 * window,
                paging.value_block_bytes() as u64,
            ),
        ];
        let queue = &mut store.queue;
        let widest = sides.iter().map(|side| side.2).max().unwrap_or(1).max(1);
        let most = u32::try_from((queue.copy_bytes_most() / widest).max(1)).unwrap_or(u32::MAX);
        let mut copies: Vec<CopyOp> = Vec::new();
        for run in &round.stage_in {
            // the run cut at the store's first id: its card blocks out of the pool, the rest from the tier
            let end = run.store_first + run.count;
            let cut = self.store_first.clamp(run.store_first, end);
            for (first, last) in [(run.store_first, cut), (cut, end)] {
                let mut id = first;
                while id < last {
                    // a block read in place is staged by no round
                    if self.read_in_place.contains(&id) {
                        id += 1;
                        continue;
                    }
                    let mut count = 1;
                    while id + count < last
                        && count < most
                        && !self.read_in_place.contains(&(id + count))
                    {
                        count += 1;
                    }
                    let slot = run.slot_first + (id - run.store_first);
                    staged += u64::from(count);
                    for (source, window, block_bytes) in sides {
                        copies.push(CopyOp {
                            dst: Loc::Block {
                                arena: arena(window),
                                block: slot,
                                offset: 0,
                            },
                            src: Loc::Block {
                                arena: arena(source),
                                block: id,
                                offset: 0,
                            },
                            bytes: u64::from(count) * block_bytes,
                        });
                    }
                    id += count;
                }
            }
        }
        let until = Instant::now() + queue.stall_is_loss();
        let mut last: Option<Fence> = None;
        let batch = queue.copies_a_submission().max(1);
        for copies in copies.chunks(batch) {
            loop {
                match queue.try_submit(copies)? {
                    Submitted::At(fence) => {
                        last = Some(fence);
                        break;
                    }
                    Submitted::Done => break,
                    Submitted::Full => {
                        // the card's batches are the copy thread's: the oldest of this stage-in landed frees one
                        if Instant::now() >= until {
                            return Err(AppleRefusal::NotComputed(
                                "the stream window's stage-in found the copy queue full past its stall"
                                    .to_owned(),
                            ));
                        }
                        match last {
                            Some(fence) => queue
                                .wait(fence, until.saturating_duration_since(Instant::now()))?,
                            None => std::thread::yield_now(),
                        }
                    }
                }
            }
        }
        if let Some(fence) = last {
            queue.wait(fence, until.saturating_duration_since(Instant::now()))?;
        }
        Ok(staged)
    }
}

/// **What a streamed layer reads through**: the pass's stream, the window, the store's queue, the set slot of the
/// carry and the cached layer (its ordinal among the pool's attention layers, [`StreamedPass::stage`]).
pub(crate) struct Streamed<'q, 's> {
    pub(crate) stream: &'s StreamedPass,
    pub(crate) window: &'s StreamWindow,
    pub(crate) store: &'q mut PoolStore,
    pub(crate) carry: usize,
    pub(crate) layer: usize,
}

/// Rows of one 64-row group of the prompt attention (`attention_prefill_paged`: four SIMD groups of sixteen rows).
const PROMPT_ATTENTION_GROUP_ROWS: u32 = 64;

/// **The rows of each dispatch of a run's prompt attention** (the coordinator's rule of 2026-11-25,
/// `evidence/TF-P02-104/apple-prompt-attention-pieces-20261125.md`): the fewest equal pieces of whole 64-row groups whose
/// `query_heads x groups x width` stays within the device's bound, the last piece what is left; the run's own rows where
/// the device states no bound or the run fits it. A function of the run's rows and the model's widths alone, never of
/// the seats or the batch: a piece is the attention a pass of its rows computes, each row's bits its own
/// (`attention_prompt_rows` walks each row to its own position).
pub(crate) fn prompt_attention_pieces(
    rows: u32,
    query_heads: u32,
    width: u32,
    bound: Option<u32>,
) -> u32 {
    let groups = rows.div_ceil(PROMPT_ATTENTION_GROUP_ROWS);
    let fits = |groups: u32| {
        u64::from(query_heads) * u64::from(groups) * u64::from(width)
            <= u64::from(bound.unwrap_or(u32::MAX))
    };
    if bound.is_none() || fits(groups) || groups <= 1 {
        return rows;
    }
    let pieces = (2..=groups)
        .find(|&pieces| fits(groups.div_ceil(pieces)))
        .unwrap_or(groups);
    groups.div_ceil(pieces) * PROMPT_ATTENTION_GROUP_ROWS
}

/// **Encodes one attention layer's appends, attention and combine** (the dense pass's,
/// `crate::engine::DenseEngine::run_pass`, and the hybrid pass's attention layers, `crate::hybrid::HybridEngine::pass`):
/// every run's append into the pool through `tables` (each run's row: the pool's own, or a streamed run's card table),
/// every run read in place attended as on the resident road; with `streamed`, each streamed run's resident prefix as
/// its first part in the same group, then each round of the plan after a cut (committed and waited), staged and
/// attended through the window, then each streamed run's resident tail in place; then every chunked run's combine. Without `streamed` these are today's dispatches,
/// exactly.
///
/// # Errors
/// A dispatch the kernels refuse, a cut the device fails, or a stage-in the queue refuses.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn encode_layer<'s>(
    batch: &mut MetalBatch<'s>,
    kernels: &'s KernelSet,
    paging: KvPaging,
    runs: &'s [AttentionRun],
    tables: &[MetalView<'s>],
    slots: LayerSlots,
    streamed: Option<Streamed<'_, 's>>,
) -> AppleResult<()> {
    let LayerSlots {
        key_rows,
        value_rows,
        keys,
        values,
        query,
        attended,
        partials: partials_slot,
        kv_row_bytes,
        query_row_bytes,
    } = slots;
    let table_of = |run: usize| tables.get(run).copied().ok_or(AppleRefusal::OutOfRange);
    // The runs' appends and attention touch only their own rows and blocks: each stage is one group behind one
    // barrier.
    let mut first_dispatch = true;
    for (source_slot, cache, plane) in [
        (key_rows, keys, KvPlane::Key),
        (value_rows, values, KvPlane::Value),
    ] {
        for (run, planned) in runs.iter().enumerate() {
            let (table, append) = (table_of(run)?, planned.append);
            let (at, length) = (planned.offset * kv_row_bytes, planned.rows * kv_row_bytes);
            encode_grouped!(batch, first_dispatch, |set| {
                let ([source], [cache]) = set.slots([source_slot], [cache])?;
                let source = MetalView::new(source, at, length)?;
                kernels.kv_append_paged(append, plane, source, table, cache)
            });
        }
    }
    let stream = streamed.as_ref().map(|streamed| streamed.stream);
    let from_of = |run: usize| stream.and_then(|stream| stream.from(run));
    let (carries, _) = stream.map_or_else(|| (Vec::new(), 0), |stream| stream.carries(runs));
    let carry_of = |run: usize| carries.get(run).copied().flatten();
    let carry_slot = streamed
        .as_ref()
        .map_or(usize::MAX, |streamed| streamed.carry);
    let mut first_dispatch = true;
    for (run, planned) in runs.iter().enumerate() {
        let (attention, table) = (planned.attention, table_of(run)?);
        let (at, length) = (
            planned.offset * query_row_bytes,
            planned.rows * query_row_bytes,
        );
        let (partials_at, partials_length) = (
            planned.partials_at,
            KernelSet::attention_chunk_bytes(attention),
        );
        // a streamed run: its resident prefix is its first part, read in place (nothing where the span starts at 0)
        let part = match from_of(run) {
            None => (0, u32::MAX),
            Some(0) => continue,
            Some(from) => (0, from),
        };
        if planned.split {
            encode_grouped!(batch, first_dispatch, |set| {
                let ([query, keys, values], [partials]) =
                    set.slots([query, keys, values], [partials_slot])?;
                let query = MetalView::new(query, at, length)?;
                let partials = MetalViewMut::new(partials, partials_at, partials_length)?;
                kernels.attention_chunk_partials_in_part(
                    attention,
                    paging,
                    (query, table),
                    (keys, values),
                    partials,
                    part,
                )
            });
        } else if let Some((carry_at, carry_bytes)) = carry_of(run) {
            let prompt = PromptPart::of(0, part.1, true, false, attention.tokens());
            encode_grouped!(batch, first_dispatch, |set| {
                let ([query, keys, values], [output, carry]) =
                    set.slots([query, keys, values], [attended, carry_slot])?;
                let query = MetalView::new(query, at, length)?;
                let output = MetalViewMut::new(output, at, length)?;
                let carry = MetalViewMut::new(carry, carry_at, carry_bytes)?;
                kernels.attention_paged_in_part(
                    attention,
                    paging,
                    (query, table),
                    (keys, values),
                    output,
                    (prompt, Some(carry)),
                )
            });
        } else {
            // **a run's prompt attention in the dispatches its own rows and the model's widths name**
            // ([`prompt_attention_pieces`]): one where the device states no bound or the run fits it, else the pieces in
            // turn, each ordered behind the one before (a piece is the attention a pass of its rows computes, row for row)
            let piece_rows = prompt_attention_pieces(
                attention.tokens(),
                attention.query_heads(),
                attention.width(),
                crate::capability::prompt_attention_bound(
                    crate::capability::PromptAttentionKernel::Paged,
                ),
            );
            let mut done = 0_u32;
            while done < attention.tokens() {
                let piece = (attention.tokens() - done).min(piece_rows);
                let shape = AttentionShape::new(
                    attention.query_heads(),
                    attention.kv_heads(),
                    attention.width(),
                    piece,
                    attention.history() + done,
                    attention.scale(),
                )?;
                let (piece_at, piece_length) = (
                    at + done as usize * query_row_bytes,
                    piece as usize * query_row_bytes,
                );
                if done == 0 {
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query, keys, values], [output]) =
                            set.slots([query, keys, values], [attended])?;
                        let query = MetalView::new(query, piece_at, piece_length)?;
                        let output = MetalViewMut::new(output, piece_at, piece_length)?;
                        kernels.attention_paged(shape, paging, query, table, (keys, values), output)
                    });
                } else {
                    batch.encode(move |set| {
                        let ([query, keys, values], [output]) =
                            set.slots([query, keys, values], [attended])?;
                        let query = MetalView::new(query, piece_at, piece_length)?;
                        let output = MetalViewMut::new(output, piece_at, piece_length)?;
                        kernels.attention_paged(shape, paging, query, table, (keys, values), output)
                    })?;
                }
                done += piece;
            }
        }
    }
    if let Some(Streamed {
        stream,
        window,
        store,
        layer,
        ..
    }) = streamed
    {
        let window_paging = paging.with_blocks(window.slots)?;
        // **the in-place read**: this layer's keys and values arenas in the tier's mapping, over the tier's slots
        let mapped = match window.mapped.as_ref().and_then(|tier| tier.buffer.as_ref()) {
            Some(buffer) => {
                let geometry = store.disk.geometry();
                let slots = geometry.slots;
                let arena =
                    |side: usize| ArenaId(u32::try_from(2 * layer + side).unwrap_or(u32::MAX));
                let at_of = |side: usize| {
                    geometry
                        .offset(arena(side), 0)
                        .and_then(|at| usize::try_from(at).ok())
                        .ok_or(AppleRefusal::OutOfRange)
                };
                Some((
                    paging.with_blocks(slots)?,
                    MetalView::new(buffer, at_of(0)?, slots as usize * paging.key_block_bytes())?,
                    MetalView::new(
                        buffer,
                        at_of(1)?,
                        slots as usize * paging.value_block_bytes(),
                    )?,
                ))
            }
            None => None,
        };
        for (index, (round, attended_runs)) in stream
            .plan
            .rounds
            .iter()
            .zip(&stream.round_runs)
            .enumerate()
        {
            if attended_runs.is_empty() {
                continue;
            }
            // each attended run's part of the span in this round, `(run, begin, end, is_first, is_last)`: a round that
            // holds the seat's whole span is its last part; a part of a span past the window is first only where no
            // resident prefix came before it; the span's last part ends where a resident tail begins, and is then not
            // the row's last
            let mut parts = Vec::with_capacity(attended_runs.len());
            for &run in attended_runs {
                let from = from_of(run).ok_or(AppleRefusal::OutOfRange)?;
                let tail = stream.tail(run);
                parts.push(match round.part {
                    None => (
                        run,
                        from,
                        tail.unwrap_or(u32::MAX),
                        from == 0,
                        tail.is_none(),
                    ),
                    Some(part) => (
                        run,
                        part.first,
                        if part.is_last {
                            tail.unwrap_or(u32::MAX)
                        } else {
                            part.end
                        },
                        part.is_first && from == 0,
                        part.is_last && tail.is_none(),
                    ),
                });
            }
            // **the part read in place** (`[begin, in_end)` of the run's leading tier blocks, whole chunks), encoded
            // before the round's cut so the device runs it while the window is staged; the rest of the part takes the
            // window after it, ordered behind it (a prompt row's carry runs through both). Each row's chunk partials
            // and carry are the same bytes in the same order wherever a block is read.
            let mut first_dispatch = true;
            for part in &mut parts {
                let (run, begin, end, is_first, is_last) = *part;
                let (Some((in_end, in_table)), Some((map_paging, map_keys, map_values))) =
                    (stream.in_place.get(run).and_then(Option::as_ref), mapped)
                else {
                    continue;
                };
                let until = end.min(*in_end);
                if begin >= until {
                    continue;
                }
                let rest = until < end;
                #[cfg(test)]
                READ_IN_PLACE_BLOCKS.fetch_add(
                    u64::from((until - begin).div_ceil(paging.block_positions())),
                    std::sync::atomic::Ordering::Relaxed,
                );
                let planned = runs.get(run).ok_or(AppleRefusal::OutOfRange)?;
                let attention = planned.attention;
                let in_table = MetalView::new(in_table, 0, in_table.byte_len())?;
                let (at, length) = (
                    planned.offset * query_row_bytes,
                    planned.rows * query_row_bytes,
                );
                if planned.split {
                    let (partials_at, partials_length) = (
                        planned.partials_at,
                        KernelSet::attention_chunk_bytes(attention),
                    );
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query], [partials]) = set.slots([query], [partials_slot])?;
                        let query = MetalView::new(query, at, length)?;
                        let partials = MetalViewMut::new(partials, partials_at, partials_length)?;
                        kernels.attention_chunk_partials_in_part(
                            attention,
                            map_paging,
                            (query, in_table),
                            (map_keys, map_values),
                            partials,
                            (begin, until),
                        )
                    });
                } else {
                    let (carry_at, carry_bytes) = carry_of(run).ok_or(AppleRefusal::OutOfRange)?;
                    let prompt = PromptPart::of(
                        begin,
                        until,
                        is_first,
                        is_last && !rest,
                        attention.tokens(),
                    );
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query], [output, carry]) =
                            set.slots([query], [attended, carry_slot])?;
                        let query = MetalView::new(query, at, length)?;
                        let output = MetalViewMut::new(output, at, length)?;
                        let carry = MetalViewMut::new(carry, carry_at, carry_bytes)?;
                        kernels.attention_paged_in_part(
                            attention,
                            map_paging,
                            (query, in_table),
                            (map_keys, map_values),
                            output,
                            (prompt, Some(carry)),
                        )
                    });
                }
                // what is left of the part starts where the in-place read ended, and is not the row's first
                *part = (run, until, end, false, is_last);
            }
            // **the read-ahead** (the shared plan's load order and windows): what is encoded is committed, so the
            // device runs it while this load is staged into the other window; that window is staged again only once
            // the command buffer of its last reader has completed. A round staging a block this step writes waits for
            // everything before it instead (the layer's appends are in the pool before the stage-in copies them).
            let load = stream.plan.load_of(layer, index);
            let into = KvStreamPlan::window_of(load);
            let (window_keys, window_values) = (&window.keys[into], &window.values[into]);
            let timed = crate::diagnostics::get().stage_times.then(Instant::now);
            if round.write_back.is_empty() && !round.fresh_group {
                batch.flush()?;
                if let Some((serial, reader)) = window.readers.get()[into]
                    && serial == batch.serial()
                {
                    batch.wait_committed(reader)?;
                }
            } else {
                batch.flush_and_wait()?;
            }
            let cut = timed.map(|start| start.elapsed());
            let staged_blocks = stream.stage(store, round, layer, into, paging)?;
            if let (Some(start), Some(cut)) = (timed, cut) {
                let bytes =
                    staged_blocks * (paging.key_block_bytes() + paging.value_block_bytes()) as u64;
                let staged = start.elapsed().saturating_sub(cut);
                eprintln!(
                    "tenta stage-times stream layer={layer} cut_ms={:.3} stage_ms={:.3} blocks={staged_blocks} \
                     bytes={bytes} gb_s={:.2}",
                    cut.as_secs_f64() * 1e3,
                    staged.as_secs_f64() * 1e3,
                    bytes as f64 / staged.as_secs_f64().max(1e-9) / 1e9
                );
            }
            let mut first_dispatch = true;
            for (run, begin, end, is_first, is_last) in parts {
                if begin >= end {
                    continue;
                }
                let planned = runs.get(run).ok_or(AppleRefusal::OutOfRange)?;
                let attention = planned.attention;
                let table = stream.window_table(planned.offset)?;
                let (at, length) = (
                    planned.offset * query_row_bytes,
                    planned.rows * query_row_bytes,
                );
                if planned.split {
                    let (partials_at, partials_length) = (
                        planned.partials_at,
                        KernelSet::attention_chunk_bytes(attention),
                    );
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query], [partials]) = set.slots([query], [partials_slot])?;
                        let query = MetalView::new(query, at, length)?;
                        let partials = MetalViewMut::new(partials, partials_at, partials_length)?;
                        kernels.attention_chunk_partials_in_part(
                            attention,
                            window_paging,
                            (query, table),
                            (window_keys, window_values),
                            partials,
                            (begin, end),
                        )
                    });
                } else {
                    let (carry_at, carry_bytes) = carry_of(run).ok_or(AppleRefusal::OutOfRange)?;
                    let prompt = PromptPart::of(begin, end, is_first, is_last, attention.tokens());
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query], [output, carry]) =
                            set.slots([query], [attended, carry_slot])?;
                        let query = MetalView::new(query, at, length)?;
                        let output = MetalViewMut::new(output, at, length)?;
                        let carry = MetalViewMut::new(carry, carry_at, carry_bytes)?;
                        kernels.attention_paged_in_part(
                            attention,
                            window_paging,
                            (query, table),
                            (window_keys, window_values),
                            output,
                            (prompt, Some(carry)),
                        )
                    });
                }
            }
            // the window's last reader: the command buffer the round's last dispatch is in
            let mut readers = window.readers.get();
            readers[into] = Some((batch.serial(), batch.committed()));
            window.readers.set(readers);
        }
        // each streamed run's resident tail, its last part: read in place through its card table, after the window's
        // parts (a chunked run's partials, combined below in the one ascending order; a prompt run's carry resumed)
        let mut first_dispatch = true;
        for (run, planned) in runs.iter().enumerate() {
            let Some(until) = stream.tail(run) else {
                continue;
            };
            let (attention, table) = (planned.attention, table_of(run)?);
            let (at, length) = (
                planned.offset * query_row_bytes,
                planned.rows * query_row_bytes,
            );
            if planned.split {
                let (partials_at, partials_length) = (
                    planned.partials_at,
                    KernelSet::attention_chunk_bytes(attention),
                );
                encode_grouped!(batch, first_dispatch, |set| {
                    let ([query, keys, values], [partials]) =
                        set.slots([query, keys, values], [partials_slot])?;
                    let query = MetalView::new(query, at, length)?;
                    let partials = MetalViewMut::new(partials, partials_at, partials_length)?;
                    kernels.attention_chunk_partials_in_part(
                        attention,
                        paging,
                        (query, table),
                        (keys, values),
                        partials,
                        (until, u32::MAX),
                    )
                });
            } else {
                let (carry_at, carry_bytes) = carry_of(run).ok_or(AppleRefusal::OutOfRange)?;
                let prompt = PromptPart::of(until, u32::MAX, false, true, attention.tokens());
                encode_grouped!(batch, first_dispatch, |set| {
                    let ([query, keys, values], [output, carry]) =
                        set.slots([query, keys, values], [attended, carry_slot])?;
                    let query = MetalView::new(query, at, length)?;
                    let output = MetalViewMut::new(output, at, length)?;
                    let carry = MetalViewMut::new(carry, carry_at, carry_bytes)?;
                    kernels.attention_paged_in_part(
                        attention,
                        paging,
                        (query, table),
                        (keys, values),
                        output,
                        (prompt, Some(carry)),
                    )
                });
            }
        }
    }
    if runs.iter().any(|planned| planned.split) {
        let mut first_dispatch = true;
        for planned in runs.iter().filter(|planned| planned.split) {
            let attention = planned.attention;
            let (at, length) = (
                planned.offset * query_row_bytes,
                planned.rows * query_row_bytes,
            );
            let (partials_at, partials_length) = (
                planned.partials_at,
                KernelSet::attention_chunk_bytes(attention),
            );
            encode_grouped!(batch, first_dispatch, |set| {
                let ([partials], [output]) = set.slots([partials_slot], [attended])?;
                let partials = MetalView::new(partials, partials_at, partials_length)?;
                let output = MetalViewMut::new(output, at, length)?;
                kernels.attention_chunk_combine(attention, paging, partials, output)
            });
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "kv_stream_tests.rs"]
mod tests;

/// **One dispatch unit of Gemma 4's attention in a layer** (the engine's `RunAttention`, seen by the stream): a prompt
/// walk over a run's rows or the decode partials of a run's rows, their bytes in the query and output roles, and a
/// decode's partials place.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Gemma4Unit {
    pub(crate) run: usize,
    /// The pass's row the unit's run starts at (its window table row).
    pub(crate) row: usize,
    pub(crate) shape: crate::shape::Gemma4AttentionShape,
    pub(crate) at: usize,
    pub(crate) length: usize,
    /// `Some(place)` for the decode partials, `None` for the prompt walk.
    pub(crate) partials_at: Option<usize>,
}

impl Gemma4Unit {
    /// **The chunk a unit's rows first see** (a sliding layer's window from its first row, 0 for a full layer): a part
    /// that ends at or below it is read by none of the unit's rows.
    fn first_seen(&self) -> u32 {
        let visible = self.shape.history() + 1;
        let low = match self.shape.window() {
            Some(window) if visible > window => visible - window,
            _ => 0,
        };
        low / CHUNK * CHUNK
    }
}

/// **Each streamed prompt walk's carry** in a Gemma 4 pass (`crate::kernels::gemma4_prompt_carry_bytes` of its shape,
/// on 256-byte bounds), and the bytes of all of them: one region a walk unit of a streamed run, every layer's walks
/// reusing it in turn.
pub(crate) fn gemma4_carries(
    stream: &StreamedPass,
    units: &[Gemma4Unit],
) -> (Vec<Option<(usize, usize)>>, usize) {
    let mut end = 0;
    let carries = units
        .iter()
        .map(|unit| {
            (stream.from(unit.run).is_some() && unit.partials_at.is_none()).then(|| {
                let bytes = crate::kernels::gemma4_prompt_carry_bytes(unit.shape);
                let at = end;
                end = (at + bytes).next_multiple_of(256);
                (at, bytes)
            })
        })
        .collect();
    (carries, end)
}

/// The slots of a Gemma 4 layer's attention in a pass's set.
#[derive(Clone, Copy)]
pub(crate) struct Gemma4Slots {
    /// The pool row's keys and values (`2 row`, `2 row + 1`).
    pub(crate) keys: usize,
    pub(crate) values: usize,
    pub(crate) query: usize,
    /// Where the queries' half copy the prompt walk reads starts in `query`'s buffer, in bytes.
    pub(crate) query_half_at: usize,
    pub(crate) attended: usize,
    pub(crate) partials: usize,
    /// The half copy the output product reads, where the pass writes it.
    pub(crate) half: Option<usize>,
}

/// **A Gemma 4 layer's streamed attention** (ADR-0069 B3 over `KvRows`, by lane since the ring lanes): the plan of the
/// layer's lane (a full lane's, or an idle seat's ring spilled whole), the window, the store, the carry's slot and the
/// units' carries, the lane slot the layer reads (`KvLanes::of_row`: its arenas `2 slot`, `2 slot + 1`, which hold the
/// slot's row of every lane's blocks, so a block id names the same bytes in the pool, in the tier and in the window)
/// and the layer's ordinal among the pass's loads.
pub(crate) struct Gemma4Streamed<'q, 's> {
    pub(crate) stream: &'s StreamedPass,
    pub(crate) window: &'s StreamWindow,
    pub(crate) store: &'q mut PoolStore,
    pub(crate) carry: usize,
    pub(crate) carries: &'s [Option<(usize, usize)>],
    pub(crate) slot: usize,
    pub(crate) layer: usize,
}

/// **Gemma 4's attention of one layer over a streamed pass** (ADR-0069 B3; the dense engine's `encode_layer`, for
/// `KvRows`): each streamed unit reads its resident prefix in place, then the window's parts round by round, then its
/// resident tail, with the prompt walk's carry between its parts and the decode partials of each part into the one
/// record of its chunk; the combines come last. A unit of a run read in place takes its one resident dispatch. Every
/// row's chunks are walked in the one ascending order, so every row has the resident pass's bits.
///
/// **A sliding layer reads only its window**: a round whose parts lie wholly below the first chunk every unit of it
/// sees is neither staged nor dispatched (its rows read nothing there, so no record or carry moves; the first part a
/// unit takes is its first).
///
/// # Errors
/// A slot or view the set refuses, the stage's refusal, a figure past a word.
pub(crate) fn encode_gemma4_attention<'s>(
    batch: &mut MetalBatch<'s>,
    kernels: &'s KernelSet,
    paging: KvPaging,
    units: &'s [Gemma4Unit],
    tables: &[MetalView<'s>],
    slots: Gemma4Slots,
    streamed: Gemma4Streamed<'_, 's>,
) -> AppleResult<()> {
    let Gemma4Slots {
        keys,
        values,
        query,
        query_half_at,
        attended,
        partials: partials_slot,
        half,
    } = slots;
    let Gemma4Streamed {
        stream,
        window,
        store,
        carry: carry_slot,
        carries,
        slot,
        layer,
    } = streamed;
    let table_of = |run: usize| tables.get(run).copied().ok_or(AppleRefusal::OutOfRange);
    let carry_of = |unit: usize| carries.get(unit).copied().flatten();
    // one dispatch of `unit` over `[begin, end)` of the arena `(paging, table, keys, values)`
    macro_rules! dispatch {
        ($first:ident, $index:expr, $unit:expr, $paging:expr, $table:expr, $keys:expr, $values:expr, $part:expr) => {{
            let (index, unit): (usize, Gemma4Unit) = ($index, $unit);
            let shape = unit.shape.with_paging($paging);
            let (at, length) = (unit.at, unit.length);
            let table = $table;
            match unit.partials_at {
                Some(partials_at) => {
                    let (begin, end, _, _) = $part;
                    let partials_length = shape.partials_bytes();
                    encode_grouped!(batch, $first, |set| {
                        let ([query, keys, values], [partials]) =
                            set.slots([query, $keys, $values], [partials_slot])?;
                        kernels.gemma4_attention_partials_in_part(
                            shape,
                            (MetalView::new(query, at, length)?, table),
                            (keys, values),
                            MetalViewMut::new(partials, partials_at, partials_length)?,
                            (begin, end),
                        )
                    });
                }
                None => {
                    let (begin, end, is_first, is_last) = $part;
                    let (carry_at, carry_bytes) =
                        carry_of(index).ok_or(AppleRefusal::OutOfRange)?;
                    let part = PromptPart::of(begin, end, is_first, is_last, shape.tokens());
                    match half {
                        Some(half_slot) => encode_grouped!(batch, $first, |set| {
                            let ([query, keys, values], [output, carry, copy]) = set.slots(
                                [query, $keys, $values],
                                [attended, carry_slot, half_slot],
                            )?;
                            kernels.gemma4_attention_prompt_in_part(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (keys, values),
                                (
                                    MetalViewMut::new(output, at, length)?,
                                    Some(MetalViewMut::new(copy, at / 2, length / 2)?),
                                ),
                                (part, Some(MetalViewMut::new(carry, carry_at, carry_bytes)?)),
                            )
                        }),
                        None => encode_grouped!(batch, $first, |set| {
                            let ([query, keys, values], [output, carry]) =
                                set.slots([query, $keys, $values], [attended, carry_slot])?;
                            kernels.gemma4_attention_prompt_in_part(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (keys, values),
                                (
                                    MetalViewMut::new(output, at, length)?,
                                    None::<MetalViewMut<'_>>,
                                ),
                                (part, Some(MetalViewMut::new(carry, carry_at, carry_bytes)?)),
                            )
                        }),
                    }
                }
            }
        }};
    }
    // whether a unit has taken a part yet: its first is the walk's first (from 0) or follows its resident prefix
    let mut started: Vec<bool> = units
        .iter()
        .map(|unit| stream.from(unit.run).is_some_and(|from| from > 0))
        .collect();
    // **the resident dispatches**: a unit of a run read in place whole; a streamed unit's resident prefix
    let mut first_dispatch = true;
    for (index, unit) in units.iter().enumerate() {
        let table = table_of(unit.run)?;
        match stream.from(unit.run) {
            None => match unit.partials_at {
                Some(_) => dispatch!(
                    first_dispatch,
                    index,
                    *unit,
                    paging,
                    table,
                    keys,
                    values,
                    (0, u32::MAX, true, true)
                ),
                None => {
                    let shape = unit.shape;
                    let (at, length) = (unit.at, unit.length);
                    match half {
                        Some(half_slot) => encode_grouped!(batch, first_dispatch, |set| {
                            let ([query, keys, values], [output, copy]) =
                                set.slots([query, keys, values], [attended, half_slot])?;
                            kernels.gemma4_attention_prompt(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (keys, values),
                                MetalViewMut::new(output, at, length)?,
                                Some(MetalViewMut::new(copy, at / 2, length / 2)?),
                            )
                        }),
                        None => encode_grouped!(batch, first_dispatch, |set| {
                            let ([query, keys, values], [output]) =
                                set.slots([query, keys, values], [attended])?;
                            kernels.gemma4_attention_prompt(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (keys, values),
                                MetalViewMut::new(output, at, length)?,
                                None::<MetalViewMut<'_>>,
                            )
                        }),
                    }
                }
            },
            Some(0) => {}
            Some(from) => {
                dispatch!(
                    first_dispatch,
                    index,
                    *unit,
                    paging,
                    table,
                    keys,
                    values,
                    (0, from, true, false)
                );
            }
        }
    }
    let window_paging = paging.with_blocks(window.slots)?;
    // **the in-place read**: the lane slot's keys and values arenas in the tier's mapping, over the tier's slots
    let mapped = match window.mapped.as_ref().and_then(|tier| tier.buffer.as_ref()) {
        Some(buffer) => {
            let geometry = store.disk.geometry();
            let slots = geometry.slots;
            let at_of = |side: usize| {
                geometry
                    .offset(
                        ArenaId(u32::try_from(2 * slot + side).unwrap_or(u32::MAX)),
                        0,
                    )
                    .and_then(|at| usize::try_from(at).ok())
                    .ok_or(AppleRefusal::OutOfRange)
            };
            Some((
                paging.with_blocks(slots)?,
                MetalView::new(buffer, at_of(0)?, slots as usize * paging.key_block_bytes())?,
                MetalView::new(
                    buffer,
                    at_of(1)?,
                    slots as usize * paging.value_block_bytes(),
                )?,
            ))
        }
        None => None,
    };
    for (index, (round, attended_runs)) in stream
        .plan
        .rounds
        .iter()
        .zip(&stream.round_runs)
        .enumerate()
    {
        // each unit of an attended run: its part of the span in this round, `(unit, begin, end, is_last)`
        let mut parts = Vec::new();
        for (unit_index, unit) in units.iter().enumerate() {
            if !attended_runs.contains(&unit.run) {
                continue;
            }
            let from = stream.from(unit.run).ok_or(AppleRefusal::OutOfRange)?;
            let tail = stream.tail(unit.run);
            let (begin, end, is_last) = match round.part {
                None => (from, tail.unwrap_or(u32::MAX), tail.is_none()),
                Some(part) => (
                    part.first,
                    if part.is_last {
                        tail.unwrap_or(u32::MAX)
                    } else {
                        part.end
                    },
                    part.is_last && tail.is_none(),
                ),
            };
            // a part wholly below every row's window: nothing of it is read
            if !is_last && end <= unit.first_seen() {
                continue;
            }
            parts.push((unit_index, begin, end, is_last));
        }
        if parts.is_empty() {
            continue;
        }
        // **the part read in place** (a decode unit's leading tier blocks, whole chunks), before the round's cut
        let mut first_dispatch = true;
        for part in &mut parts {
            let (unit_index, begin, end, is_last) = *part;
            let unit = units[unit_index];
            let (Some((in_end, in_table)), Some((map_paging, map_keys, map_values))) = (
                stream.in_place.get(unit.run).and_then(Option::as_ref),
                mapped,
            ) else {
                continue;
            };
            let until = end.min(*in_end);
            if begin >= until {
                continue;
            }
            // the plan reads in place only a decode run's span (fewer rows than a prompt walk takes)
            if unit.partials_at.is_none() {
                return Err(refused(
                    "a Gemma 4 prompt walk over blocks the stream plan reads in place, refused before its dispatch"
                        .to_owned(),
                ));
            }
            #[cfg(test)]
            READ_IN_PLACE_BLOCKS.fetch_add(
                u64::from((until - begin).div_ceil(paging.block_positions())),
                std::sync::atomic::Ordering::Relaxed,
            );
            let in_table = MetalView::new(in_table, 0, in_table.byte_len())?;
            let shape = unit.shape.with_paging(map_paging);
            let (at, length) = (unit.at, unit.length);
            let partials_at = unit.partials_at.ok_or(AppleRefusal::OutOfRange)?;
            let partials_length = shape.partials_bytes();
            encode_grouped!(batch, first_dispatch, |set| {
                let ([query], [partials]) = set.slots([query], [partials_slot])?;
                kernels.gemma4_attention_partials_in_part(
                    shape,
                    (MetalView::new(query, at, length)?, in_table),
                    (map_keys, map_values),
                    MetalViewMut::new(partials, partials_at, partials_length)?,
                    (begin, until),
                )
            });
            *part = (unit_index, until, end, is_last);
        }
        // **the read-ahead** (the dense engine's rule): the window is staged again only once its last reader completed
        let load = stream.plan.load_of(layer, index);
        let into = KvStreamPlan::window_of(load);
        let (window_keys, window_values) = (&window.keys[into], &window.values[into]);
        if round.write_back.is_empty() && !round.fresh_group {
            batch.flush()?;
            if let Some((serial, reader)) = window.readers.get()[into]
                && serial == batch.serial()
            {
                batch.wait_committed(reader)?;
            }
        } else {
            batch.flush_and_wait()?;
        }
        stream.stage(store, round, slot, into, paging)?;
        let mut first_dispatch = true;
        for (unit_index, begin, end, is_last) in parts {
            if begin >= end {
                continue;
            }
            let unit = units[unit_index];
            let table = stream.window_table(unit.row)?;
            let is_first = !std::mem::replace(&mut started[unit_index], true);
            let window_keys = MetalView::new(window_keys, 0, window_keys.byte_len())?;
            let window_values = MetalView::new(window_values, 0, window_values.byte_len())?;
            match unit.partials_at {
                Some(partials_at) => {
                    let shape = unit.shape.with_paging(window_paging);
                    let (at, length) = (unit.at, unit.length);
                    let partials_length = shape.partials_bytes();
                    encode_grouped!(batch, first_dispatch, |set| {
                        let ([query], [partials]) = set.slots([query], [partials_slot])?;
                        kernels.gemma4_attention_partials_in_part(
                            shape,
                            (MetalView::new(query, at, length)?, table),
                            (window_keys, window_values),
                            MetalViewMut::new(partials, partials_at, partials_length)?,
                            (begin, end),
                        )
                    });
                }
                None => {
                    let shape = unit.shape.with_paging(window_paging);
                    let (at, length) = (unit.at, unit.length);
                    let (carry_at, carry_bytes) =
                        carry_of(unit_index).ok_or(AppleRefusal::OutOfRange)?;
                    let part = PromptPart::of(begin, end, is_first, is_last, shape.tokens());
                    match half {
                        Some(half_slot) => encode_grouped!(batch, first_dispatch, |set| {
                            let ([query], [output, carry, copy]) =
                                set.slots([query], [attended, carry_slot, half_slot])?;
                            kernels.gemma4_attention_prompt_in_part(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (window_keys, window_values),
                                (
                                    MetalViewMut::new(output, at, length)?,
                                    Some(MetalViewMut::new(copy, at / 2, length / 2)?),
                                ),
                                (part, Some(MetalViewMut::new(carry, carry_at, carry_bytes)?)),
                            )
                        }),
                        None => encode_grouped!(batch, first_dispatch, |set| {
                            let ([query], [output, carry]) =
                                set.slots([query], [attended, carry_slot])?;
                            kernels.gemma4_attention_prompt_in_part(
                                shape,
                                (
                                    MetalView::new(query, query_half_at + at / 2, length / 2)?,
                                    table,
                                ),
                                (window_keys, window_values),
                                (
                                    MetalViewMut::new(output, at, length)?,
                                    None::<MetalViewMut<'_>>,
                                ),
                                (part, Some(MetalViewMut::new(carry, carry_at, carry_bytes)?)),
                            )
                        }),
                    }
                }
            }
        }
        let mut readers = window.readers.get();
        readers[into] = Some((batch.serial(), batch.committed()));
        window.readers.set(readers);
    }
    // each streamed unit's resident tail, its last part, through its card table
    let mut first_dispatch = true;
    for (index, unit) in units.iter().enumerate() {
        let Some(until) = stream.tail(unit.run) else {
            continue;
        };
        let is_first = !std::mem::replace(&mut started[index], true);
        let table = table_of(unit.run)?;
        dispatch!(
            first_dispatch,
            index,
            *unit,
            paging,
            table,
            keys,
            values,
            (until, u32::MAX, is_first, true)
        );
    }
    // the combines, in the one ascending order
    let mut first_dispatch = true;
    for unit in units {
        let Some(partials_at) = unit.partials_at else {
            continue;
        };
        let shape = unit.shape;
        let (at, length) = (unit.at, unit.length);
        let partials_length = shape.partials_bytes();
        encode_grouped!(batch, first_dispatch, |set| {
            let ([partials], [output]) = set.slots([partials_slot], [attended])?;
            kernels.gemma4_attention_combine(
                shape,
                MetalView::new(partials, partials_at, partials_length)?,
                MetalViewMut::new(output, at, length)?,
            )
        });
    }
    Ok(())
}
