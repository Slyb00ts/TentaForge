// =============================================================================
// File: staged_reads.rs
// Description: NVIDIA's side of a staged pass over a host store read in place (tenta_pool_runtime::staged_pass): the
//              staging windows on the card (a record of P while a seat is promised past the card), the copy stream and its signals, the
//              staged table row, and the copies of a part's stored slots, one layer's key heads at a time.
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

/// **The parts one launch of the tile kernel attends** (whole parts of consecutive splits, waited for together and
/// released together): a launch over one split of a 256-row pass is 128 blocks, under two waves of the card's SMs; four
/// keep the grid wide while the copy stream stays up to twelve parts ahead. No bit moves: every split's record is the one
/// a block of that split alone writes, whatever the launch that holds it.
pub(crate) const STAGED_PARTS_A_LAUNCH: usize = 4;

/// **A layer's place in the store and in the window**: its key heads' bytes a position (`width`), the store's bytes a
/// position (`pitch`), and where its keys and values lie in the store's chunk at slot zero (the layer's offset in a row
/// included).
#[derive(Clone, Copy, Debug)]
pub(crate) struct StagedSource {
    pub(crate) width: usize,
    pub(crate) pitch: usize,
    pub(crate) block_bytes: usize,
    pub(crate) keys_at: usize,
    pub(crate) values_at: usize,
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

/// **[`StagedWindows::sized`] before its granules**: the slots a window takes, the windows' bytes and the records' bytes of a
/// prompt reaching `reach` positions, cut by `cut`, for windows of `slot_bytes` a slot and at most `most_slots` slots.
fn staging_sizes(
    shape: &StagingShape,
    (slot_bytes, most_slots): (usize, u32),
    reach: usize,
    cut: StagingCut,
) -> (u32, usize, usize) {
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
    let windows = 2 * cut.windows.clamp(1, STAGED_WINDOWS) * slots as usize * slot_bytes;
    (
        slots,
        windows,
        rows * heads * splits as usize * record_bytes,
    )
}

/// `len` rounded up to whole granules of `granule`.
const fn whole_granules(len: usize, granule: usize) -> usize {
    if granule == 0 {
        len
    } else {
        len.div_ceil(granule) * granule
    }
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
    /// Every window's keys, then every window's values: `2 * STAGED_WINDOWS * slots` slots of `slot_bytes`.
    windows: GrowableBuffer,
    /// **The staged pass's split records**: every query head's records of a pass's rows at the window's most splits, so
    /// one head group attends a part and the history is staged once a layer (`StagedLayer::records`). Mapped with the
    /// windows.
    records: GrowableBuffer,
    mapped: bool,
    /// The slots a window takes as mapped now (the reach's split), at most `most_slots`.
    slots: u32,
    /// The windows mapped now, at most [`STAGED_WINDOWS`].
    count: usize,
    /// The slots of the window's longest row, the reservation's.
    most_slots: u32,
    /// The records' bytes mapped now (every head of a group's, at the reach's most splits).
    records_len: usize,
    slot_bytes: usize,
    shape: StagingShape,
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
    /// **Windows of at most `slots` slots of `slot_bytes` a side** and at most `records_bytes` of split records, reserved,
    /// not mapped (mapped while a seat is promised past the card, as large as its reach asks), and a table row of
    /// `max_blocks` entries.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(
        card: &Arc<Card>,
        (slots, slot_bytes): (u32, usize),
        (records_bytes, shape): (usize, StagingShape),
        max_blocks: usize,
    ) -> R<Self> {
        let bytes = 2 * STAGED_WINDOWS * slots as usize * slot_bytes;
        let event = || card.create_event().map_err(fail);
        Ok(Self {
            windows: card.reserve_growable(bytes, bytes).map_err(fail)?,
            records: card
                .reserve_growable(records_bytes.max(4), records_bytes.max(4))
                .map_err(fail)?,
            mapped: false,
            slots,
            count: STAGED_WINDOWS,
            most_slots: slots,
            records_len: 0,
            slot_bytes,
            shape,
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
    /// split of its longest row: a row's split grows with its length), the windows' bytes and the records' bytes (a
    /// group's heads at the most splits any of its passes cuts its rows into, the rule's cap or its splits of the finest
    /// split, whichever is fewer).
    fn sized(&self, reach: usize, cut: StagingCut) -> (u32, usize, usize) {
        let (slots, windows, records) =
            staging_sizes(&self.shape, (self.slot_bytes, self.most_slots), reach, cut);
        (
            slots,
            whole_granules(windows, self.windows.granule()).min(self.windows.reserved()),
            whole_granules(records, self.records.granule()).min(self.records.reserved()),
        )
    }

    /// **The bytes a prompt reaching `reach` positions maps**, cut by `cut` (a record of `P`).
    pub(crate) fn bytes(&self, reach: usize, cut: StagingCut) -> u64 {
        let (_, windows, records) = self.sized(reach, cut);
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
        let (slots, _, records) = self.sized(reach, cut);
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
        if self.holds(reach, cut) && self.count >= cut.windows.clamp(1, STAGED_WINDOWS) {
            return Ok(true);
        }
        self.unmap()?;
        let (slots, windows_len, records_len) = self.sized(reach, cut);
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
        match self.records.map(0, records_len.max(4)) {
            Ok(_) => {
                self.mapped = true;
                self.slots = slots;
                self.count = cut.windows.clamp(1, STAGED_WINDOWS);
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
    /// the blocks from `written_from` ([`staged_pass`]): answers whether the pass is staged. Not staged where the windows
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
        let half =
            (self.windows.count * self.windows.slots as usize * self.windows.slot_bytes) as u64;
        (
            base,
            base + half,
            self.pass.stage_from,
            u32::try_from(self.source.width / 2).unwrap_or(u32::MAX),
        )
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
        let half = windows.count * windows.slots as usize * windows.slot_bytes;
        let StagedSource {
            width,
            pitch,
            block_bytes,
            keys_at,
            values_at,
        } = self.source;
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
    use super::{STAGED_WINDOWS, StagingCut, StagingShape, staging_sizes, whole_granules};
    use crate::kernel::Target;

    /// Gemma 4 31B's full lane on sm_86: four key heads of 512, 32 query heads, records of 1,040 bytes (half columns), a
    /// 256-row floor, windows of 512 slots of 64 KiB at most (the 262,400-position window's split of 8,192).
    const SHAPE: StagingShape = StagingShape {
        target: Target::Sm86,
        kv_heads: 4,
        q_heads: 32,
        record_bytes: 1_040,
        rows: 256,
    };
    const SLOTS: (usize, u32) = (65_536, 512);
    const GRANULE: usize = 2 << 20;

    fn mapped(reach: usize, cut: StagingCut) -> usize {
        let (_, windows, records) = staging_sizes(&SHAPE, SLOTS, reach, cut);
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
        let (slots, ..) = staging_sizes(&SHAPE, SLOTS, 32_955, StagingCut::WHOLE);
        assert_eq!(slots, 64, "a 32K row's split is 1,024 positions");
        let (slots, ..) = staging_sizes(&SHAPE, SLOTS, 8_419, StagingCut::WHOLE);
        assert_eq!(slots, 16, "an 8K row's split is 256 positions");
        let (_, _, records) = staging_sizes(&SHAPE, SLOTS, 12_288, StagingCut::WHOLE);
        assert_eq!(
            records,
            256 * 32 * 48 * 1_040,
            "48 splits from 12,288 positions"
        );
    }
}
