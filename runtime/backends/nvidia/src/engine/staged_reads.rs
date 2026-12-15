// =============================================================================
// File: staged_reads.rs
// Description: NVIDIA's side of a staged pass over a host store read in place (tenta_pool_runtime::staged_pass): the
//              staging windows on the card (a record of P while a seat is promised past the card), the copy stream and its signals, the
//              staged table row, and the copies of a part's stored slots (keys, values and, for a pool with indexer lanes,
//              lanes), one layer's key heads at a time.
// Example: let layer = windows.layer(source, at)?; layer.stage(part, stream)?; /* attend the part */ layer.release(part, stream)?;
// =============================================================================

//! **The device's three things**: memory to stage into, a queue to copy on, and the signals that order the two
//! (ADR-0069 amendment of 2026-12-08, the staged pass). The plan is the shared crate's
//! ([`tenta_pool_runtime::staged_pass`]); this module copies what it names and nothing else.
//!
//! **A window slot is one block of one layer's key heads** (16 positions of `kv_heads * head_dim` halves, side by side):
//! the store's slot holds the whole lane's row of every layer at `pitch` elements a position, so a part's run is one
//! pitched copy a side, `16 * count` rows of the layer's bytes. The attention reads a staged slot at its own pitch
//! (`tier_pitch` of the windowed prompt tiles): the same bytes in the same order, so a staged split's record is the
//! in-place split's.
//!
//! **Two ways to part a history** ([`StagedParts`]). Gemma 4's windowed prompt tiles attend a pass's rows split by split,
//! so its history is staged in parts of whole splits through [`STAGED_WINDOWS`] windows. The `Stream` engine's wide pass
//! attends its pieces one after another, every piece over the whole history, so its history is one part staged into one
//! window held across every piece of a layer, never staged again for a piece (a 2,048-row pass is sixteen pieces: sixteen
//! times the bytes), with each staged block's indexer lane beside it in the window (the indexer scores every visible block's
//! lane once for each tile of 32 rows: 64 reads of a stored lane a layer of a 2,048-row pass, read in place).
//!
//! **Order** ([`STAGED_WINDOWS`] windows): the copy stream waits for the window's last release, copies, signals it
//! staged; the compute stream waits for that signal, attends, signals it released. A signal recorded on the compute
//! stream before the copy stream's wait is queued is the one waited on, so the host queues each part's copies before its
//! attention and after the attention of the part before it.

use std::sync::Arc;

use tenta_pool_runtime::staged_pass::{StagedPart, StagedPassPlan, StagedPassShape, staged_pass};

use super::{EngineError, R, fail};
use crate::driver::{Card, DeviceBuffer, Event, GrowableBuffer, PinnedBuffer, Stream};
use crate::emitter::kernels::paged_flash_decode;
use crate::kernel::Target;

/// **The windows a staged pass takes in turn** (a window one split of the longest row): the copy stream runs up to 15
/// parts ahead of the attention, so a full layer's first parts are copied while the sliding layers before it run.
pub(crate) const STAGED_WINDOWS: usize = 16;

/// **The positions a whole history's window grows by** (the `Stream` engine's wide pass, [`StagedParts::Whole`]): a word
/// maps the window for the history it reads rounded up to this step, so a lone prompt's runs map it again once a step
/// (eight times in a 128K prompt) instead of every run, and never for its whole promise up front. Qwen4-35B-A3B's window
/// on a 3090 is 34,006 bytes a block, 35 MB a step.
pub(crate) const WHOLE_WINDOW_STEP: usize = 16_384;

/// **The parts one launch of the tile kernel attends** (whole parts of consecutive splits, waited for together and
/// released together): a launch over one split of a 256-row pass is 128 blocks, under two waves of the card's SMs; four
/// keep the grid wide while the copy stream stays up to twelve parts ahead. No bit moves: every split's record is the one
/// a block of that split alone writes, whatever the launch that holds it.
pub(crate) const STAGED_PARTS_A_LAUNCH: usize = 4;

/// **A layer's place in the store and in the window**: its key heads' bytes a position (`width`), the store's bytes a
/// position (`pitch`), and where its keys and values lie in the store's chunk at slot zero (the layer's offset in a row
/// included), and its indexer lane's (`lanes_at`, a slot the windows' lane bytes) where the pool has lanes.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StagedSource {
    pub(crate) width: usize,
    /// A pool element's bytes (2, or 1 for Gemma 4's E4M3 codes): the slot pitch the tiles read is `width` over it.
    pub(crate) element_bytes: usize,
    pub(crate) pitch: usize,
    pub(crate) block_bytes: usize,
    pub(crate) keys_at: usize,
    pub(crate) values_at: usize,
    pub(crate) lanes_at: Option<usize>,
}

/// **What the windows are sized by at their map**: the full lane's key heads and the card's split rule (a window holds one
/// split of the longest row a seat's prompt reaches), the query heads, one row's record of one head and one split in bytes,
/// and the rows of a pass whose records the windows keep.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StagingShape {
    pub(crate) target: Target,
    pub(crate) kv_heads: u32,
    pub(crate) q_heads: u32,
    pub(crate) record_bytes: usize,
    pub(crate) rows: usize,
}

/// **How a staged pass's stored history is parted** (the module's doc).
#[derive(Clone, Copy, Debug)]
pub(crate) enum StagedParts {
    /// Parts of whole splits of the pass's rows, through up to [`STAGED_WINDOWS`] windows of one split of the reach's
    /// longest row each (Gemma 4's full lane, its windowed prompt tiles).
    Splits(StagingShape),
    /// **One part, the seat's whole stored history**, in one window as large as the reach's blocks, held across every
    /// piece of a layer (the `Stream` engine's wide pass); no split records.
    Whole,
}

impl StagedParts {
    /// The windows a pass's parts take in turn at most.
    const fn most_windows(&self) -> usize {
        match self {
            Self::Splits(_) => STAGED_WINDOWS,
            Self::Whole => 1,
        }
    }
}

/// **How a staged prompt's windows are cut to the room `P` leaves**: its query heads attended in `groups` groups (the
/// records hold one group's; each group stages the history again) through `windows` windows (at most
/// [`STAGED_WINDOWS`]: fewer only shorten how far the copy stream runs ahead).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StagingCut {
    pub(crate) groups: u32,
    pub(crate) windows: usize,
}

impl StagingCut {
    /// Every head in one group, through every window.
    pub(crate) const WHOLE: Self = Self {
        groups: 1,
        windows: STAGED_WINDOWS,
    };
}

/// **[`StagedWindows::sized`] before its granules**: the slots a window takes, the windows mapped, the windows' bytes and
/// the records' bytes of a prompt reaching `reach` positions, cut by `cut` (a whole history's one window is cut by
/// nothing), for windows of `slot_bytes` a side and `lane_bytes` a lane a slot and at most `most_slots` slots.
fn staging_sizes(
    parts: &StagedParts,
    (slot_bytes, lane_bytes, most_slots): (usize, usize, u32),
    reach: usize,
    cut: StagingCut,
) -> (u32, usize, usize, usize) {
    let slot = 2 * slot_bytes + lane_bytes;
    let shape = match parts {
        StagedParts::Whole => {
            let slots = reach
                .div_ceil(super::CUDA_POOL_BLOCK_POSITIONS as usize)
                .clamp(1, most_slots.max(1) as usize);
            return (slots as u32, 1, slots * slot, 0);
        }
        StagedParts::Splits(shape) => shape,
    };
    let StagingShape {
        target,
        kv_heads,
        q_heads,
        record_bytes,
        rows,
    } = *shape;
    let reach = u32::try_from(reach).unwrap_or(u32::MAX).max(1);
    let split = paged_flash_decode::paged_flash_decode_effective_split(target, kv_heads, reach);
    let slots = (split / 16).clamp(1, most_slots.max(1));
    let splits = reach
        .div_ceil(paged_flash_decode::paged_flash_decode_split_positions(target, kv_heads).max(1))
        .clamp(
            1,
            paged_flash_decode::paged_flash_decode_max_splits(target, kv_heads).max(1),
        );
    let heads = q_heads.div_ceil(cut.groups.max(1)) as usize;
    let count = cut.windows.clamp(1, STAGED_WINDOWS);
    (
        slots,
        count,
        count * slots as usize * slot,
        rows * heads * splits as usize * record_bytes,
    )
}

/// **[`StagedWindows::reach_for`] before its windows**: the reach windows parted by `parts` are mapped at for a prompt
/// promised `promised` positions whose word reads through `through`.
fn windows_reach(parts: &StagedParts, promised: usize, through: usize) -> usize {
    match parts {
        // `through` past every position (a staged prompt's whole history, `usize::MAX`) reads as the promise
        StagedParts::Whole => through
            .max(1)
            .checked_next_multiple_of(WHOLE_WINDOW_STEP)
            .unwrap_or(usize::MAX)
            .min(promised),
        StagedParts::Splits(_) => promised,
    }
}

/// `len` rounded up to whole granules of `granule`.
const fn whole_granules(len: usize, granule: usize) -> usize {
    if granule == 0 {
        len
    } else {
        len.div_ceil(granule) * granule
    }
}

/// **A staging slot's bytes a side**: a block's 16 rows of the full lane's key heads, `element_bytes` an element (2, or 1
/// for Gemma 4's E4M3 codes). A run's copy lands its slots this far apart, and the staged tiles read a slot's rows
/// [`StagedLayer::tier`]'s pitch (`width / element_bytes` elements) apart, so the two meet only at the pool's own element.
pub(crate) const fn staging_slot_bytes(kv_heads: u32, head: u32, element_bytes: usize) -> usize {
    (16 * kv_heads * head) as usize * element_bytes
}

/// **The plan of the pass in flight**: the lane it stages, the split its parts were cut for, the first staged id and
/// the plan.
struct StagedPlan {
    lane: usize,
    split: u32,
    splits: u32,
    stage_from: u32,
    plan: StagedPassPlan,
}

/// **The staging windows of a store read in place.**
pub(crate) struct StagedWindows {
    /// Every window's keys, then every window's values (`slot_bytes` a slot each), then every window's lanes (`lane_bytes`
    /// a slot): `most_windows * slots` slots of each.
    windows: GrowableBuffer,
    /// **The staged pass's split records**: every query head's records of a pass's rows at the window's most splits, so
    /// one head group attends a part and the history is staged once a layer (`StagedLayer::records`). Mapped with the
    /// windows.
    records: GrowableBuffer,
    mapped: bool,
    /// The slots a window takes as mapped now (the reach's split), at most `most_slots`.
    slots: u32,
    /// The windows mapped now, at most the parts' most ([`StagedParts::most_windows`]).
    count: usize,
    /// The slots of the window's longest row, the reservation's.
    most_slots: u32,
    /// The records' bytes mapped now (every head of a group's, at the reach's most splits).
    records_len: usize,
    slot_bytes: usize,
    /// A slot's lane bytes (zero for a pool with no lanes).
    lane_bytes: usize,
    parts: StagedParts,
    /// The staged pass's table row (`max_blocks` entries).
    table: DeviceBuffer,
    table_bytes: Vec<u8>,
    copy: Stream,
    staged: Vec<Event>,
    released: Vec<Event>,
    /// Recorded on the compute stream as a staged pass begins: the copy stream waits for it once a pass.
    begun: Event,
    pass: Option<StagedPlan>,
}

impl StagedWindows {
    /// **Windows of at most `slots` slots of `slot_bytes` a side and `lane_bytes` a lane**, parted by `parts`, and at most
    /// `records_bytes` of split records, reserved, not mapped (mapped while a seat is promised past the card, as large as
    /// its reach asks), and a table row of `max_blocks` entries.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(
        card: &Arc<Card>,
        (slots, slot_bytes, lane_bytes): (u32, usize, usize),
        (records_bytes, parts): (usize, StagedParts),
        max_blocks: usize,
    ) -> R<Self> {
        let bytes = parts.most_windows() * slots as usize * (2 * slot_bytes + lane_bytes);
        let event = || card.create_event().map_err(fail);
        Ok(Self {
            windows: card.reserve_growable(bytes, bytes).map_err(fail)?,
            records: card
                .reserve_growable(records_bytes.max(4), records_bytes.max(4))
                .map_err(fail)?,
            mapped: false,
            slots,
            count: parts.most_windows(),
            most_slots: slots,
            records_len: 0,
            slot_bytes,
            lane_bytes,
            parts,
            table: super::zeros(card, 4 * max_blocks.max(1))?,
            table_bytes: Vec::new(),
            copy: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            staged: (0..STAGED_WINDOWS).map(|_| event()).collect::<R<_>>()?,
            released: (0..STAGED_WINDOWS).map(|_| event()).collect::<R<_>>()?,
            begun: event()?,
            pass: None,
        })
    }

    /// **The windows a prompt reaching `reach` positions stages through, cut by `cut`**: the slots a window takes (one
    /// split of its longest row: a row's split grows with its length; a whole history's every block), the windows mapped,
    /// the windows' bytes and the records' bytes (a group's heads at the most splits any of its passes cuts its rows into,
    /// the rule's cap or its splits of the finest split, whichever is fewer; none for a whole history).
    fn sized(&self, reach: usize, cut: StagingCut) -> (u32, usize, usize, usize) {
        let (slots, count, windows, records) = staging_sizes(
            &self.parts,
            (self.slot_bytes, self.lane_bytes, self.most_slots),
            reach,
            cut,
        );
        let records = if records == 0 {
            0
        } else {
            whole_granules(records, self.records.granule()).min(self.records.reserved())
        };
        (
            slots,
            count,
            whole_granules(windows, self.windows.granule()).min(self.windows.reserved()),
            records,
        )
    }

    /// **The reach the windows of a prompt promised `promised` positions are mapped at for a word whose passes read
    /// through `through`**: a whole history's window holds only the history the word reads, rounded up to
    /// [`WHOLE_WINDOW_STEP`] (the window of a 128K promise up front took the room of the 2,048-row word's pass scratch
    /// from the prompt's first run: 279 MB beside 725 MB in a `P` of 983 MB, every pass of the prompt at 1,024 rows);
    /// windows of splits are sized by the promise, whose longest row sets the split.
    pub(crate) fn reach_for(&self, promised: usize, through: usize) -> usize {
        windows_reach(&self.parts, promised, through)
    }

    /// **The bytes a prompt reaching `reach` positions maps**, cut by `cut` (a record of `P`).
    pub(crate) fn bytes(&self, reach: usize, cut: StagingCut) -> u64 {
        let (_, _, windows, records) = self.sized(reach, cut);
        (windows + records) as u64
    }

    /// The bytes mapped now.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        if self.mapped {
            (self.windows.mapped_bytes() + self.records.mapped_bytes()) as u64
        } else {
            0
        }
    }

    /// **Whether the windows mapped now stage a prompt reaching `reach` positions** at most as finely cut as `cut`.
    pub(crate) fn holds(&self, reach: usize, cut: StagingCut) -> bool {
        let (slots, _, _, records) = self.sized(reach, cut);
        self.mapped && self.slots >= slots && self.records_len >= records
    }

    /// **Charges every later map to `account`** (the workspace's account of the card's ledger, `P`).
    pub(crate) fn charge_later_maps(&mut self, account: &Arc<tenta_cache::device_ledger::Account>) {
        self.windows.charge_later_maps(Arc::clone(account));
        self.records.charge_later_maps(Arc::clone(account));
    }

    /// **Maps the windows for a prompt reaching `reach` positions**, cut by `cut` ([`Self::sized`]): `false` with nothing
    /// mapped where `P` or the card cannot back them now. Windows mapped smaller are given back first.
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    pub(crate) fn map(&mut self, reach: usize, cut: StagingCut) -> R<bool> {
        let (slots, count, windows_len, records_len) = self.sized(reach, cut);
        if self.holds(reach, cut) && self.count >= count {
            return Ok(true);
        }
        self.unmap()?;
        let short = |refused: &crate::driver::DriverError| {
            refused.is_budget_short()
                || refused.name == crate::driver::ROOM_PRECHECK_SHORT
                || refused.code == crate::driver::ffi::CUDA_ERROR_OUT_OF_MEMORY
        };
        match self.windows.map(0, windows_len) {
            Ok(_) => {}
            Err(refused) if short(&refused) => return Ok(false),
            Err(refused) => return Err(fail(refused)),
        }
        let records = if records_len == 0 {
            Ok(0)
        } else {
            self.records.map(0, records_len)
        };
        match records {
            Ok(_) => {
                self.mapped = true;
                self.slots = slots;
                self.count = count;
                self.records_len = records_len;
                Ok(true)
            }
            Err(refused) => {
                self.windows
                    .unmap(0, self.windows.reserved())
                    .map_err(fail)?;
                if short(&refused) {
                    Ok(false)
                } else {
                    Err(fail(refused))
                }
            }
        }
    }

    /// **Unmaps the windows** once the copy stream has run what writes them (the unmap waits for the card's work),
    /// answering the bytes given back; the next pass reads in place until they are mapped again.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn unmap(&mut self) -> R<u64> {
        if !self.mapped {
            return Ok(0);
        }
        self.copy.synchronize().map_err(fail)?;
        self.pass = None;
        self.mapped = false;
        self.records_len = 0;
        let windows = self
            .windows
            .unmap(0, self.windows.reserved())
            .map_err(fail)?;
        let records = self
            .records
            .unmap(0, self.records.reserved())
            .map_err(fail)?;
        Ok((windows + records) as u64)
    }

    /// **Plans the pass over lane `lane`'s `entries`** for splits of `split` positions, `splits` of them, its rows writing
    /// the blocks from `written_from` ([`staged_pass`]; a whole history is one split of its every block): answers whether
    /// the pass is staged. Not staged where the windows
    /// are not mapped, nothing of the history is stored, a written block is stored or a split passes a window (the pass
    /// reads in place, as before; the last two named on stderr).
    pub(crate) fn plan(
        &mut self,
        lane: usize,
        (split, splits): (u32, u32),
        entries: &[u32],
        written_from: usize,
        (store_from, positions_a_block): (u32, u32),
    ) -> bool {
        self.pass = None;
        if !self.mapped || positions_a_block == 0 || !split.is_multiple_of(positions_a_block) {
            return false;
        }
        let shape = StagedPassShape {
            store_from,
            stage_from: store_from,
            split_blocks: split / positions_a_block,
            splits,
            window_slots: self.slots,
            windows: self.count,
        };
        match staged_pass(entries, written_from, shape) {
            Ok(Some(plan)) => {
                self.table_bytes = plan.table.iter().flat_map(|id| id.to_le_bytes()).collect();
                self.pass = Some(StagedPlan {
                    lane,
                    split,
                    splits,
                    stage_from: store_from,
                    plan,
                });
                true
            }
            Ok(None) => false,
            Err(refusal) => {
                eprintln!("tenta-backend-nvidia staged_pass=in-place reason={refusal}");
                false
            }
        }
    }

    /// **Orders the pass's copies after the work queued before it** (the stream ring's `begun`): the store's slots are read
    /// as that work left them (a spill's landing the compute stream waits for among it). Nothing for a pass that stages
    /// nothing.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn begin(&self, compute: &Stream) -> R<()> {
        if self.pass.is_none() {
            return Ok(());
        }
        self.begun.record(Some(compute)).map_err(fail)?;
        self.copy.wait_event(&self.begun).map_err(fail)
    }

    /// Clears the pass's plan (a pass that stages nothing).
    pub(crate) fn clear(&mut self) {
        self.pass = None;
    }

    /// The bytes of one side's slots of every window mapped (the keys', then the values', then the lanes').
    const fn side_bytes(&self) -> usize {
        self.count * self.slots as usize * self.slot_bytes
    }

    /// **The staged table row to upload with the pass's rows**, and its buffer; `None` where the pass stages nothing.
    pub(crate) fn table_upload(&self) -> Option<(&DeviceBuffer, &[u8])> {
        self.pass.as_ref()?;
        Some((&self.table, &self.table_bytes))
    }

    /// **What attention layer reads of lane `lane` stage** from `source` (the store's chunk and the layer's place in it):
    /// `None` where the pass stages no lane, or another.
    pub(crate) fn layer<'a>(
        &'a self,
        lane: usize,
        store: &'a PinnedBuffer,
        source: StagedSource,
    ) -> Option<StagedLayer<'a>> {
        let pass = self.pass.as_ref().filter(|pass| pass.lane == lane)?;
        Some(StagedLayer {
            windows: self,
            pass,
            store,
            source,
        })
    }
}

/// **One attention layer's staged reads of the pass in flight.**
pub(crate) struct StagedLayer<'a> {
    windows: &'a StagedWindows,
    pass: &'a StagedPlan,
    store: &'a PinnedBuffer,
    source: StagedSource,
}

impl StagedLayer<'_> {
    /// The split the parts were cut for and the splits of the rows: a tile run of another split reads in place.
    pub(crate) const fn split(&self) -> (u32, u32) {
        (self.pass.split, self.pass.splits)
    }

    /// The parts in their order.
    pub(crate) fn parts(&self) -> &[StagedPart] {
        &self.pass.plan.parts
    }

    /// The staged table row.
    pub(crate) const fn table(&self) -> &DeviceBuffer {
        &self.windows.table
    }

    /// **The split records a staged run writes and combines** (a head group's records of the pass's rows at the reach's
    /// most splits, as mapped): one head group attends each part, so the stored history is staged once a group.
    pub(crate) fn records(&self) -> Option<DeviceBuffer> {
        self.windows
            .records
            .buffer()
            .alias(0, self.windows.records_len)
            .ok()
    }

    /// **The tier the staged launches read**: the windows' keys and values, the first staged id and the pitch of a slot's
    /// rows in elements (the layer's key heads alone).
    pub(crate) fn tier(&self) -> (u64, u64, u32, u32) {
        let base = self.windows.windows.buffer().address();
        let half = self.windows.side_bytes() as u64;
        (
            base,
            base + half,
            self.pass.stage_from,
            u32::try_from(self.source.width / self.source.element_bytes).unwrap_or(u32::MAX),
        )
    }

    /// **The staged lanes' base** (a slot `lane_bytes` from it, the first staged id the keys'): `None` for windows of no
    /// lanes or a layer whose lanes the store does not hold.
    pub(crate) fn lanes(&self) -> Option<u64> {
        let windows = self.windows;
        (windows.lane_bytes > 0 && self.source.lanes_at.is_some())
            .then(|| windows.windows.buffer().address() + 2 * windows.side_bytes() as u64)
    }

    /// **Stages part `part`**: the copy stream waits for its window's release, copies its runs (keys and values, one
    /// pitched copy a run a side) and signals the window staged; `compute` waits for that signal.
    ///
    /// # Errors
    /// A part past the plan, or a driver refusal.
    pub(crate) fn stage(&self, part: usize, compute: &Stream) -> R<()> {
        let windows = self.windows;
        let part = self
            .pass
            .plan
            .parts
            .get(part)
            .ok_or_else(|| EngineError(format!("staged part {part} is past the plan")))?;
        let window = part.window;
        windows
            .copy
            .wait_event(&windows.released[window])
            .map_err(fail)?;
        let buffer = windows.windows.buffer();
        let half = windows.side_bytes();
        let StagedSource {
            width,
            pitch,
            block_bytes,
            element_bytes: _,
            keys_at,
            values_at,
            lanes_at,
        } = self.source;
        // the slots the copies land are the slots the tiles read (`staging_slot_bytes` at the pool's element)
        if 16 * width != windows.slot_bytes {
            return Err(EngineError(format!(
                "staged slots of {} bytes beside rows of {width} bytes: the windows were sized at another element",
                windows.slot_bytes
            )));
        }
        for run in &part.copies {
            let rows = 16 * run.count as usize;
            for (side, at) in [(0, keys_at), (half, values_at)] {
                let view = buffer
                    .view(
                        side + run.slot_first as usize * windows.slot_bytes,
                        run.count as usize * windows.slot_bytes,
                    )
                    .map_err(fail)?;
                view.write_rows_async(
                    self.store,
                    at + run.store_first as usize * block_bytes,
                    (width, rows, pitch, width),
                    &windows.copy,
                )
                .map_err(fail)?;
            }
            // the run's lanes: consecutive store slots into consecutive staging slots, one copy
            if let Some(lanes_at) = lanes_at.filter(|_| windows.lane_bytes > 0) {
                let lane = windows.lane_bytes;
                buffer
                    .view(
                        2 * half + run.slot_first as usize * lane,
                        run.count as usize * lane,
                    )
                    .map_err(fail)?
                    .write_async(
                        self.store,
                        lanes_at + run.store_first as usize * lane,
                        &windows.copy,
                    )
                    .map_err(fail)?;
            }
        }
        windows.staged[window]
            .record(Some(&windows.copy))
            .map_err(fail)?;
        compute.wait_event(&windows.staged[window]).map_err(fail)?;
        Ok(())
    }

    /// **Releases part `part`'s window** once `compute` has run what reads it.
    ///
    /// # Errors
    /// A part past the plan, or a driver refusal.
    pub(crate) fn release(&self, part: usize, compute: &Stream) -> R<()> {
        let window = self
            .pass
            .plan
            .parts
            .get(part)
            .ok_or_else(|| EngineError(format!("staged part {part} is past the plan")))?
            .window;
        self.windows.released[window]
            .record(Some(compute))
            .map_err(fail)
    }
}

impl Drop for StagedWindows {
    /// The windows' maps go back to `P` once the copies are done.
    fn drop(&mut self) {
        if let Err(refused) = self.unmap() {
            eprintln!("tenta-backend-nvidia staged_windows_unmap=refused refusal={refused:?}");
        }
        self.windows.detach_account();
    }
}

#[cfg(test)]
mod tests {
    use super::{
        STAGED_WINDOWS, StagedParts, StagedSource, StagedWindows, StagingCut, StagingShape,
        staging_sizes, staging_slot_bytes, whole_granules, windows_reach,
    };
    use crate::kernel::Target;

    /// **A staged pass's runs land where its tiles read them, at either element** (ignored: a card): a seat's history in
    /// store slots 0, 1, 4 and 5 (two runs, the second landing at staging slot 2) is staged into the windows of a pool
    /// of halves and one of E4M3 codes (two key heads of 64, store rows 64 bytes wider than a position's), and every
    /// staged entry of the table holds, at the address [`super::StagedLayer::tier`] names (its slot's 16 rows a pitch of
    /// `width / element_bytes` elements apart), its store block's rows, keys and values. **Mutation.** Size the slots at
    /// two bytes an element again (the windows the dense engine opened for its code pool): the second run lands at the
    /// half-precision slot and the code pool's check fails.
    #[test]
    #[ignore = "opens card 0"]
    fn a_staged_passs_runs_land_where_its_tiles_read_them() {
        let card = crate::driver::Driver::load()
            .expect("driver")
            .open(0)
            .expect("card 0");
        let compute = card
            .create_stream(crate::driver::StreamKind::blocking())
            .expect("a stream");
        let (kv_heads, head, store_blocks) = (2_u32, 64_u32, 8_usize);
        let entries = [100_u32, 101, 104, 105];
        for element_bytes in [2_usize, 1] {
            let width = (kv_heads * head) as usize * element_bytes;
            let pitch = width + 64;
            let block_bytes = 16 * pitch;
            let values_at = store_blocks * block_bytes;
            let mut store = card.alloc_pinned(2 * values_at).expect("a store");
            let bytes: Vec<u8> = (0..2 * values_at)
                .map(|i| (i.wrapping_mul(2_654_435_761) >> 13) as u8)
                .collect();
            store.copy_in(0, &bytes).expect("filled");
            let mut windows = StagedWindows::new(
                &card,
                (
                    store_blocks as u32,
                    staging_slot_bytes(kv_heads, head, element_bytes),
                    0,
                ),
                (0, StagedParts::Whole),
                store_blocks,
            )
            .expect("windows");
            let reach = 16 * entries.len();
            assert!(windows.map(reach, StagingCut::WHOLE).expect("mapped"));
            assert!(
                windows.plan(0, (reach as u32, 1), &entries, entries.len(), (100, 16)),
                "the history is staged"
            );
            let plan = windows.pass.as_ref().expect("a plan");
            assert!(
                plan.plan
                    .parts
                    .iter()
                    .map(|part| part.copies.len())
                    .sum::<usize>()
                    >= 2,
                "two runs"
            );
            let layer = windows
                .layer(
                    0,
                    &store,
                    StagedSource {
                        width,
                        element_bytes,
                        pitch,
                        block_bytes,
                        keys_at: 0,
                        values_at,
                        lanes_at: None,
                    },
                )
                .expect("the lane's layer");
            windows.begin(&compute).expect("begun");
            for part in 0..layer.parts().len() {
                layer.stage(part, &compute).expect("staged");
            }
            compute.synchronize().expect("synchronized");
            windows.copy.synchronize().expect("copied");
            let (keys, values, stage_from, tier_pitch) = layer.tier();
            let base = windows.windows.buffer().address();
            let mut staged = vec![0_u8; windows.windows.mapped_bytes()];
            windows
                .windows
                .buffer()
                .view(0, staged.len())
                .expect("a view")
                .read(&mut staged)
                .expect("read");
            let row = tier_pitch as usize * element_bytes;
            let table: Vec<u32> = windows
                .table_bytes
                .chunks(4)
                .map(|word| u32::from_le_bytes(word.try_into().expect("a word")))
                .collect();
            let mut checked = 0;
            for (entry, &id) in entries.iter().zip(&table) {
                assert!(id >= stage_from, "every block of the history is staged");
                let (slot, from) = ((id - stage_from) as usize, (entry - 100) as usize);
                for (side, store_at) in [(keys, 0), (values, values_at)] {
                    for r in 0..16 {
                        let at = (side - base) as usize + (slot * 16 + r) * row;
                        let source = store_at + from * block_bytes + r * pitch;
                        assert_eq!(
                            staged[at..at + width],
                            bytes[source..source + width],
                            "element {element_bytes}: store slot {from}'s row {r} at staged slot {slot}"
                        );
                    }
                }
                checked += 1;
            }
            assert_eq!(checked, entries.len());
        }
    }

    /// Gemma 4 31B's full lane on sm_86: four key heads of 512, 32 query heads, records of 1,040 bytes (half columns), a
    /// 256-row floor, windows of 512 slots of 64 KiB at most (the 262,400-position window's split of 8,192).
    const SHAPE: StagingShape = StagingShape {
        target: Target::Sm86,
        kv_heads: 4,
        q_heads: 32,
        record_bytes: 1_040,
        rows: 256,
    };
    const SLOTS: (usize, usize, u32) = (65_536, 0, 512);
    const GRANULE: usize = 2 << 20;

    fn mapped(reach: usize, cut: StagingCut) -> usize {
        let (_, _, windows, records) =
            staging_sizes(&StagedParts::Splits(SHAPE), SLOTS, reach, cut);
        whole_granules(windows, GRANULE) + whole_granules(records, GRANULE)
    }

    /// **The windows follow the prompt's reach, the cuts the room** (the 3090's served 31B beside its drafter, the
    /// figures its lines printed): the whole window's 1,482,686,464 bytes, a 32K prompt's 543,162,368 whole and
    /// 169,869,312 in four groups through eight windows, an 8K prompt's 316,669,952 whole and 176,160,768 in two groups.
    /// A row's split grows with its length, so a window takes the reach's split, and the records the most splits any of
    /// its passes cuts (48 from 12,288 positions). **Mutation.** Size the windows by the window's longest row again: the
    /// 32K's whole map is 1,482,686,464 bytes.
    #[test]
    fn the_windows_follow_the_prompts_reach_and_the_cuts_the_room() {
        assert_eq!(mapped(262_400, StagingCut::WHOLE), 1_482_686_464);
        assert_eq!(mapped(32_955, StagingCut::WHOLE), 543_162_368);
        assert_eq!(
            mapped(
                32_955,
                StagingCut {
                    groups: 4,
                    windows: 8
                }
            ),
            169_869_312
        );
        assert_eq!(mapped(8_419, StagingCut::WHOLE), 316_669_952);
        assert_eq!(
            mapped(
                8_419,
                StagingCut {
                    groups: 2,
                    windows: STAGED_WINDOWS
                }
            ),
            176_160_768
        );
        let (slots, ..) = staging_sizes(
            &StagedParts::Splits(SHAPE),
            SLOTS,
            32_955,
            StagingCut::WHOLE,
        );
        assert_eq!(slots, 64, "a 32K row's split is 1,024 positions");
        let (slots, ..) =
            staging_sizes(&StagedParts::Splits(SHAPE), SLOTS, 8_419, StagingCut::WHOLE);
        assert_eq!(slots, 16, "an 8K row's split is 256 positions");
        let (.., records) = staging_sizes(
            &StagedParts::Splits(SHAPE),
            SLOTS,
            12_288,
            StagingCut::WHOLE,
        );
        assert_eq!(
            records,
            256 * 32 * 48 * 1_040,
            "48 splits from 12,288 positions"
        );
    }
    /// **A whole history's one window holds every block of the reach, a slot its keys, values and lane** (Qwen4-35B-A3B's
    /// QSA layers: a side 16,384 bytes a block, a lane 1,024): a 32,768-position prompt's 2,048 slots take 69,206,016
    /// bytes, 66 MiB, whatever the cut, with no split records; the reach's blocks are cut to the window's most.
    /// **Mutation.** Size a whole history by the split rule, or leave its lanes out: the bytes move.
    #[test]
    fn a_whole_history_takes_one_window_of_every_block_and_its_lane() {
        let slots = (16_384, 1_024, 16_384);
        for cut in [
            StagingCut::WHOLE,
            StagingCut {
                groups: 8,
                windows: 8,
            },
        ] {
            assert_eq!(
                staging_sizes(&StagedParts::Whole, slots, 32_768, cut),
                (2_048, 1, 69_206_016, 0)
            );
        }
        assert_eq!(
            staging_sizes(
                &StagedParts::Whole,
                (16_384, 1_024, 1_000),
                32_768,
                StagingCut::WHOLE
            )
            .0,
            1_000
        );
        assert_eq!(
            staging_sizes(&StagedParts::Whole, slots, 17, StagingCut::WHOLE).0,
            2
        );
    }

    /// **A whole history's window is mapped for the history its word reads, a step at a time, never past the promise; a
    /// window of splits for the promise** (Qwen4-35B-A3B's 128K prompt on a 3090: its first run maps 16,384 positions, 35
    /// MB, where the promise's 279 MB took the 2,048-row word's room).
    /// **Mutation.** Size a whole history by the promise, round down, or pass the promise: an answer moves.
    #[test]
    fn a_whole_history_window_grows_with_the_history_its_word_reads() {
        let promised = 130_361;
        for (through, reach) in [
            (0, 16_384),
            (2_048, 16_384),
            (16_384, 16_384),
            (16_385, 32_768),
            (83_968, 98_304),
            (129_024, 130_361),
        ] {
            assert_eq!(windows_reach(&StagedParts::Whole, promised, through), reach);
        }
        assert_eq!(
            windows_reach(&StagedParts::Splits(SHAPE), promised, 2_048),
            promised
        );
    }
}

#[cfg(test)]
mod windows_reach_tests {
    use super::{StagedParts, WHOLE_WINDOW_STEP, windows_reach};

    /// **A whole history's reach is the word's `through` in whole steps, at most the promise**, and a `through` past every
    /// position (a staged prompt's whole history) is the promise, never a wrapped step.
    ///
    /// **Mutation caught:** the unchecked step (a debug build's overflow at `usize::MAX`, a release build's wrap to zero).
    #[test]
    fn a_whole_historys_reach_is_through_in_steps_and_the_promise_past_it() {
        let promised = 20 * WHOLE_WINDOW_STEP;
        assert_eq!(
            windows_reach(&StagedParts::Whole, promised, 1),
            WHOLE_WINDOW_STEP
        );
        assert_eq!(
            windows_reach(&StagedParts::Whole, promised, WHOLE_WINDOW_STEP + 1),
            2 * WHOLE_WINDOW_STEP
        );
        assert_eq!(
            windows_reach(&StagedParts::Whole, promised, usize::MAX),
            promised
        );
    }
}
