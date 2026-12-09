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
    slots: u32,
    slot_bytes: usize,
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
    /// **Windows of `slots` slots of `slot_bytes` a side** and `records_bytes` of split records, reserved, not mapped
    /// (mapped while a seat is promised past the card), and a table row of `max_blocks` entries.
    ///
    /// # Errors
    /// A driver refusal.
    pub(crate) fn new(
        card: &Arc<Card>,
        (slots, slot_bytes): (u32, usize),
        records_bytes: usize,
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
            slot_bytes,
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

    /// The bytes the windows and the records take mapped (a record of `P`).
    pub(crate) fn bytes(&self) -> u64 {
        (self.windows.reserved() + self.records.reserved()) as u64
    }

    /// The bytes mapped now.
    pub(crate) fn mapped_bytes(&self) -> u64 {
        if self.mapped { self.bytes() } else { 0 }
    }

    /// **Charges every later map to `account`** (the workspace's account of the card's ledger, `P`).
    pub(crate) fn charge_later_maps(&mut self, account: &Arc<tenta_cache::device_ledger::Account>) {
        self.windows.charge_later_maps(Arc::clone(account));
        self.records.charge_later_maps(Arc::clone(account));
    }

    /// **Maps the windows**: `false` with nothing mapped where `P` or the card cannot back them now.
    ///
    /// # Errors
    /// A driver refusal that is not for room.
    pub(crate) fn map(&mut self) -> R<bool> {
        if self.mapped {
            return Ok(true);
        }
        let short = |refused: &crate::driver::DriverError| {
            refused.is_budget_short()
                || refused.name == crate::driver::ROOM_PRECHECK_SHORT
                || refused.code == crate::driver::ffi::CUDA_ERROR_OUT_OF_MEMORY
        };
        match self.windows.map(0, self.windows.reserved()) {
            Ok(_) => {}
            Err(refused) if short(&refused) => return Ok(false),
            Err(refused) => return Err(fail(refused)),
        }
        match self.records.map(0, self.records.reserved()) {
            Ok(_) => {
                self.mapped = true;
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
            windows: STAGED_WINDOWS,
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

    /// **The split records a staged run writes and combines** (every query head's records of the pass's rows at the
    /// window's most splits): one head group attends each part, so the stored history is staged once a layer.
    pub(crate) fn records(&self) -> DeviceBuffer {
        self.windows.records.buffer()
    }

    /// **The tier the staged launches read**: the windows' keys and values, the first staged id and the pitch of a slot's
    /// rows in elements (the layer's key heads alone).
    pub(crate) fn tier(&self) -> (u64, u64, u32, u32) {
        let base = self.windows.windows.buffer().address();
        let half = (STAGED_WINDOWS * self.windows.slots as usize * self.windows.slot_bytes) as u64;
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
        let half = STAGED_WINDOWS * windows.slots as usize * windows.slot_bytes;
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
