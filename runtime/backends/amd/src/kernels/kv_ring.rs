// =============================================================================
// File: kv_ring.rs
// Description: The host plan of the streamed KV ring (memory plan of 2026-11-14, sections 3.6b and
//              3.6c): one ring of block slots a card shares across attention layers, the blocks a
//              step stages into it once for every request that reads them, the copy runs that move
//              them from registered host pages, and the cost of those copies against the layers
//              that hide them. Host arithmetic only; no queue, no kernel.
// Example: let staged = ring.stage_layer(layer, &blocks)?; ring.consume_layer(layer);
// =============================================================================

//! **What is copied from the Adaptive KV Streaming V2 design, and what is ours.** The design (a
//! llama.cpp fork, read as data in `competitors/src-adaptive-kv/repo`) keeps a model's
//! full-attention history in pinned host memory, a part of it resident on the device, and streams
//! the rest through **one ring shared by every layer**; a ring slot is reserved in first-in
//! first-out order when its copy is queued, and released the moment the last reader of it has
//! consumed it (`llama-kv-stream-prefetch.h:56-141`, `reserve`, `consume`, `occupied`); a copy
//! never starts before its producer is stable and a read never starts before its copy is ready
//! (`can_submit`, `make_ready`, `:122-132`); and the attention walks the resident span, then the
//! ring span, in **logical token order**, as separate partial-attention submissions that are folded
//! in that order (`llama-kv-stream-resident.h:62-69`, `compute_streamed`; README.md:458-482), so a
//! row's reduction order is the stock one. Copies are waved: consecutive requests that land in
//! consecutive slots form one transfer span (`ready_wave`, `:149-171`).
//!
//! **What is ours.** A request's block is a pool block id the whole model shares; a layer's two
//! arenas are indexed by it. A step stages, for each attention layer, the **host-resident blocks
//! of every stepping context that reads them, each block once** (a block with several holders is
//! one copy, `BlockTable` counts holders), in the order the layer reads them. The attention's
//! slices are independent partials whose fold is in slice order (`fp8_run_parts`, the split rule
//! is a function of the row's length), so a ring span is a run of slices dispatched with the
//! ring's base address and the fold is unchanged: a row's bits do not depend on where a block sits.
//!
//! **Not here**: the second queue, the fences, the kernels' base arguments and the host pages. This
//! file is the plan those take, and the arithmetic card test (b) compares its measurement to.

use std::collections::{HashMap, VecDeque};
use std::io;

use tenta_cache::one_budget::{Grant, OneBudget};

/// **One block of one layer staged into the ring**: the pool block id (the same in every layer),
/// the slot of the ring holding it, and whether a copy is needed (a block already staged for this
/// layer by an earlier reader of the step is not copied again).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Staged {
    pub block: u32,
    pub slot: u32,
    pub copy: bool,
}

/// **A run of consecutive blocks landing in consecutive slots**: one transfer span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyRun {
    pub first_block: u32,
    pub first_slot: u32,
    pub blocks: u32,
}

/// Why the ring could not stage a layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingRefusal {
    /// More distinct blocks than the free slots hold: the caller waits for a consumed layer, or
    /// reads the layer's host pages in place (the fallback).
    Full { needed: usize, free: usize },
    /// The layer is already staged and not yet consumed.
    Staged,
}

/// **The ring of one card**: `slots` block slots, first-in first-out reservations, one layer in
/// flight per stage call.
#[derive(Debug)]
pub struct KvRing {
    slots: usize,
    occupied: Vec<bool>,
    /// The layers staged and not yet consumed, oldest first, with the slots each holds.
    inflight: VecDeque<(u32, Vec<u32>)>,
    /// A layer's staged blocks: block id to slot.
    index: HashMap<u32, HashMap<u32, u32>>,
    write: usize,
}

impl KvRing {
    /// A ring of `slots` block slots.
    ///
    /// # Errors
    ///
    /// A ring of no slot.
    pub fn new(slots: usize) -> io::Result<Self> {
        if slots == 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "a ring of no slot",
            ));
        }
        Ok(Self {
            slots,
            occupied: vec![false; slots],
            inflight: VecDeque::new(),
            index: HashMap::new(),
            write: 0,
        })
    }

    /// Slots in the ring.
    #[must_use]
    pub const fn slots(&self) -> usize {
        self.slots
    }

    /// Slots free now.
    #[must_use]
    pub fn free(&self) -> usize {
        self.occupied.iter().filter(|held| !**held).count()
    }

    /// **Stages `blocks` (the host-resident blocks of one layer, in the order the layer reads
    /// them, repeats allowed: several requests reading one block) into the ring**, each distinct
    /// block once, and answers a [`Staged`] for every entry in the order given. Slots are
    /// reserved first-in first-out from the write head, skipping held slots, so a layer's
    /// blocks land in consecutive slots wherever the ring allows (`reserve`, prefetch.h:109-118).
    ///
    /// # Errors
    ///
    /// [`RingRefusal::Full`] when the distinct blocks outnumber the free slots (nothing is
    /// reserved), [`RingRefusal::Staged`] for a layer already in flight.
    pub fn stage_layer(&mut self, layer: u32, blocks: &[u32]) -> Result<Vec<Staged>, RingRefusal> {
        if self.index.contains_key(&layer) {
            return Err(RingRefusal::Staged);
        }
        let mut distinct: Vec<u32> = Vec::new();
        let mut seen = HashMap::new();
        for &block in blocks {
            if seen.insert(block, ()).is_none() {
                distinct.push(block);
            }
        }
        let free = self.free();
        if distinct.len() > free {
            return Err(RingRefusal::Full {
                needed: distinct.len(),
                free,
            });
        }
        let mut slot_of: HashMap<u32, u32> = HashMap::with_capacity(distinct.len());
        let mut held = Vec::with_capacity(distinct.len());
        for &block in &distinct {
            while self.occupied.get(self.write).copied().unwrap_or(false) {
                self.write = (self.write + 1) % self.slots;
            }
            let slot = self.write;
            if let Some(flag) = self.occupied.get_mut(slot) {
                *flag = true;
            }
            self.write = (slot + 1) % self.slots;
            slot_of.insert(block, slot as u32);
            held.push(slot as u32);
        }
        let mut copied: HashMap<u32, ()> = HashMap::new();
        let staged = blocks
            .iter()
            .map(|&block| {
                let slot = slot_of.get(&block).copied().unwrap_or(0);
                Staged {
                    block,
                    slot,
                    copy: copied.insert(block, ()).is_none(),
                }
            })
            .collect();
        self.index.insert(layer, slot_of);
        self.inflight.push_back((layer, held));
        Ok(staged)
    }

    /// **The last reader of `layer` has finished** (the consumed fence): its slots are free again.
    /// A layer not in flight is ignored.
    pub fn consume_layer(&mut self, layer: u32) {
        self.index.remove(&layer);
        if let Some(at) = self.inflight.iter().position(|(held, _)| *held == layer)
            && let Some((_, slots)) = self.inflight.remove(at)
        {
            for slot in slots {
                if let Some(flag) = self.occupied.get_mut(slot as usize) {
                    *flag = false;
                }
            }
        }
    }

    /// The layers in flight, oldest first.
    pub fn in_flight(&self) -> impl Iterator<Item = u32> + '_ {
        self.inflight.iter().map(|(layer, _)| *layer)
    }
}

/// **A ring of up to `wanted` slots charged to the card's one budget** (`tenta_cache::one_budget`):
/// `slot_bytes` is what one slot costs the card over every layer arena that holds ring space (a
/// shared ring is one slot of one block of keys and values). The budget answers the slots it can
/// give (fewer than `wanted` when the card is short), as a [`Grant`] the caller maps and tells the
/// budget ([`OneBudget::mapped`]) or cancels; the ring's bytes are the budget's, not a ledger of the
/// ring's own.
///
/// # Errors
///
/// A card with room for no slot, or a slot of no byte.
pub fn ring_under(
    budget: &mut OneBudget,
    slot_bytes: u64,
    wanted: usize,
) -> io::Result<(KvRing, Grant)> {
    if slot_bytes == 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "a ring slot of no byte",
        ));
    }
    let mut slots = wanted.min((budget.free() / slot_bytes) as usize);
    while slots > 0 {
        if let Ok(grant) = budget.request(slots as u64 * slot_bytes) {
            return Ok((KvRing::new(slots)?, grant));
        }
        // granule rounding of the request can push it past what is free
        slots -= 1;
    }
    Err(io::Error::new(
        io::ErrorKind::OutOfMemory,
        "the card's budget has room for no ring slot",
    ))
}

/// **The ring's block-table rows**: one table in device memory, a row of `u32` ring slots a request
/// (the slot of each logical block of its host-resident prefix, in logical order). A kernel reads a
/// ring span through such a row exactly as it reads a layer's through the pool's, so its slice
/// walks the same logical blocks in the same order; only the base address differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RingTable {
    /// The table's address in device memory.
    pub va: u64,
    /// Bytes of one request's row.
    pub row_bytes: u64,
}

/// **A ring row's address**, built only from a [`RingTable`]: the type a ring span's dispatch takes in
/// place of a mapped pool row (`chunk::RowVa::staged`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StagedRow(u64);

impl StagedRow {
    /// The row's address.
    #[must_use]
    pub const fn va(self) -> u64 {
        self.0
    }
}

impl RingTable {
    /// The row of request `index`.
    #[must_use]
    pub const fn row(&self, index: usize) -> StagedRow {
        StagedRow(self.va + index as u64 * self.row_bytes)
    }
}

/// **A request's ring row for one layer**: the slot of each of its `logical` host-resident blocks
/// (pool block ids in logical order), read off the layer's staging.
///
/// # Errors
///
/// A block the staging does not hold.
pub fn slot_row(staged: &[Staged], logical: &[u32]) -> io::Result<Vec<u32>> {
    let slot_of: HashMap<u32, u32> = staged.iter().map(|e| (e.block, e.slot)).collect();
    logical
        .iter()
        .map(|block| {
            slot_of.get(block).copied().ok_or_else(|| {
                io::Error::new(
                    io::ErrorKind::NotFound,
                    format!("block {block} is not staged in the ring"),
                )
            })
        })
        .collect()
}

/// **The slices of a row's host-resident prefix**, when the prefix is a whole number of slices of
/// `1 << shift` positions: the ring span is those slices, the resident span the rest. A prefix that
/// ends inside a slice has no ring span (a slice's blocks must all be on one side, or one kernel
/// launch would read two bases); the host aligns the prefix to the slice before it hands it over.
#[must_use]
pub const fn ring_boundary_slices(host_positions: usize, shift: u32) -> Option<usize> {
    if host_positions & ((1usize << shift) - 1) == 0 {
        Some(host_positions >> shift)
    } else {
        None
    }
}

/// **The copies of a staged layer as transfer spans**: entries that copy, sorted by block, with
/// neighbours in both block id and slot merged into one run (the host pages and the ring are both
/// laid out by block, so a run is one copy per arena).
#[must_use]
pub fn copy_runs(staged: &[Staged]) -> Vec<CopyRun> {
    let mut copies: Vec<(u32, u32)> = staged
        .iter()
        .filter(|entry| entry.copy)
        .map(|entry| (entry.block, entry.slot))
        .collect();
    copies.sort_unstable();
    let mut runs: Vec<CopyRun> = Vec::new();
    for (block, slot) in copies {
        match runs.last_mut() {
            Some(run)
                if run.first_block + run.blocks == block && run.first_slot + run.blocks == slot =>
            {
                run.blocks += 1;
            }
            _ => runs.push(CopyRun {
                first_block: block,
                first_slot: slot,
                blocks: 1,
            }),
        }
    }
    runs
}

/// **How many layers ahead the ring lets the copy queue run**, given the slots one layer needs:
/// the layer being read holds its blocks until its consumed fence, so the ring holds
/// `slots / blocks_per_layer` layers at once, of which one is being read (at least one, or a
/// layer cannot be staged at all).
#[must_use]
pub fn lookahead_layers(slots: usize, blocks_per_layer: usize) -> usize {
    if blocks_per_layer == 0 {
        return usize::MAX;
    }
    (slots / blocks_per_layer).saturating_sub(1)
}

/// **The cost of a step's copies** (memory plan 3.6c, computed not measured): the bytes every
/// layer's host-resident blocks move, the time at the link's rate, and the part of it the layers
/// between two attention layers hide.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StepCopyCost {
    /// Bytes copied a step, over every attention layer.
    pub bytes: u64,
    /// Seconds the copies take at the link's rate if nothing overlapped.
    pub copy_seconds: f64,
    /// Seconds of the copies not hidden behind compute: `copy - hidden`, never below zero.
    pub exposed_seconds: f64,
}

/// **Prices a step.** `host_blocks` distinct host-resident blocks (shared blocks counted once),
/// `attention_layers` attention layers each moving `block_bytes` a block (keys and values
/// together), over a link of `link_bytes_per_second`, with `hiding_seconds` of recurrent-layer
/// compute between one attention layer and the next hiding the next layer's copy. A layer's copy
/// is hidden up to the compute that precedes it; what is longer is exposed.
#[must_use]
pub fn step_copy_cost(
    host_blocks: u64,
    attention_layers: u64,
    block_bytes: u64,
    link_bytes_per_second: f64,
    hiding_seconds: f64,
) -> StepCopyCost {
    let bytes = host_blocks
        .saturating_mul(block_bytes)
        .saturating_mul(attention_layers);
    let per_layer = (host_blocks.saturating_mul(block_bytes)) as f64 / link_bytes_per_second;
    let exposed_per_layer = (per_layer - hiding_seconds).max(0.0);
    StepCopyCost {
        bytes,
        copy_seconds: per_layer * attention_layers as f64,
        exposed_seconds: exposed_per_layer * attention_layers as f64,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A block staged for one request is staged once for every request of the step that reads it.
    #[test]
    fn a_shared_block_is_copied_once() {
        let mut ring = KvRing::new(8).unwrap();
        // two requests share blocks 10 and 11, the second also reads 20
        let staged = ring.stage_layer(3, &[10, 11, 10, 11, 20]).unwrap();
        assert_eq!(staged.iter().filter(|entry| entry.copy).count(), 3);
        assert_eq!(staged[0].slot, staged[2].slot);
        assert_eq!(staged[1].slot, staged[3].slot);
        assert_eq!(ring.free(), 5);
    }

    /// Slots return at the consumed fence and a full ring refuses without reserving.
    #[test]
    fn slots_return_when_the_layer_is_consumed() {
        let mut ring = KvRing::new(4).unwrap();
        ring.stage_layer(0, &[1, 2, 3]).unwrap();
        assert_eq!(
            ring.stage_layer(1, &[4, 5]),
            Err(RingRefusal::Full { needed: 2, free: 1 })
        );
        assert_eq!(ring.free(), 1);
        assert_eq!(ring.stage_layer(0, &[9]), Err(RingRefusal::Staged));
        ring.consume_layer(0);
        assert_eq!(ring.free(), 4);
        ring.stage_layer(1, &[4, 5]).unwrap();
        assert_eq!(ring.in_flight().collect::<Vec<_>>(), vec![1]);
    }

    /// A layer's blocks land in consecutive slots and merge into one copy run per arena, and the
    /// write head wraps around the ring past slots a later layer still holds.
    #[test]
    fn consecutive_blocks_make_one_run_and_the_head_wraps() {
        let mut ring = KvRing::new(6).unwrap();
        let first = ring.stage_layer(0, &[100, 101, 102, 103]).unwrap();
        assert_eq!(
            copy_runs(&first),
            vec![CopyRun {
                first_block: 100,
                first_slot: 0,
                blocks: 4
            }]
        );
        ring.consume_layer(0);
        // layer 1 holds slots 4, 5, then wraps to 0
        let second = ring.stage_layer(1, &[7, 8, 9]).unwrap();
        assert_eq!(
            second.iter().map(|entry| entry.slot).collect::<Vec<_>>(),
            vec![4, 5, 0]
        );
        // blocks 7 and 8 sit in consecutive slots, block 9 wrapped: two runs
        assert_eq!(copy_runs(&second).len(), 2);
    }

    /// The lookahead is the layers the ring holds beside the one being read.
    #[test]
    fn the_lookahead_is_what_the_ring_holds_beside_the_layer_read() {
        assert_eq!(lookahead_layers(300, 100), 2);
        assert_eq!(lookahead_layers(150, 100), 0);
        assert_eq!(lookahead_layers(99, 100), 0);
        assert_eq!(lookahead_layers(10, 0), usize::MAX);
    }

    /// A ring row maps each host block to its slot, a prefix is a ring span only when it is whole
    /// slices, and a block the staging lacks is refused.
    #[test]
    fn ring_rows_and_span_boundaries() {
        let mut ring = KvRing::new(8).unwrap();
        let staged = ring.stage_layer(0, &[40, 41, 42, 41]).unwrap();
        assert_eq!(slot_row(&staged, &[40, 41, 42]).unwrap(), vec![0, 1, 2]);
        assert!(slot_row(&staged, &[43]).is_err());
        let table = RingTable {
            va: 0x1000,
            row_bytes: 256,
        };
        assert_eq!(table.row(3).va(), 0x1000 + 3 * 256);
        assert_eq!(ring_boundary_slices(2048, 9), Some(4));
        assert_eq!(ring_boundary_slices(0, 9), Some(0));
        assert_eq!(ring_boundary_slices(2000, 9), None);
    }

    /// The ring's bytes are the budget's: a short card gives fewer slots, the grant is the slots'
    /// bytes in granules, and a card with no room for one slot refuses.
    #[test]
    fn the_ring_is_charged_to_the_one_budget() {
        let granule = 2 << 20;
        let mut budget = OneBudget::new(100 * granule, granule);
        let (ring, grant) = ring_under(&mut budget, 3 * granule, 10).unwrap();
        assert_eq!(ring.slots(), 10);
        assert_eq!(grant.bytes(), 30 * granule);
        budget.mapped(grant);
        assert_eq!(budget.free(), 70 * granule);
        // 70 granules left hold 23 slots of three, not the 40 asked
        let (short, grant) = ring_under(&mut budget, 3 * granule, 40).unwrap();
        assert_eq!(short.slots(), 23);
        budget.cancelled(grant);
        assert_eq!(budget.free(), 70 * granule);
        let mut tiny = OneBudget::new(granule, granule);
        assert!(ring_under(&mut tiny, 3 * granule, 4).is_err());
        assert!(ring_under(&mut tiny, 0, 4).is_err());
    }

    /// The plan's figure: a 128K context wholly in host memory on one card, 16 attention layers
    /// of 4,096 B a position (64 KiB a position), is 8 GiB a step, about 280 ms at 28.9 GB/s; on
    /// the pair each rank moves half over its own link at the same time, so half the time.
    #[test]
    fn the_plans_128k_figure() {
        let positions = 131_072_u64;
        let block_positions = 16_u64;
        let blocks = positions / block_positions;
        // keys and values of one layer's block on one card: 16 positions x 4,096 B
        let block_bytes = block_positions * 4_096;
        let one = step_copy_cost(blocks, 16, block_bytes, 28.9e9, 0.0);
        assert_eq!(one.bytes, 8 << 30);
        assert!(
            (one.copy_seconds - 0.297).abs() < 0.005,
            "{}",
            one.copy_seconds
        );
        let rank = step_copy_cost(blocks, 16, block_bytes / 2, 28.9e9, 0.0);
        assert_eq!(rank.bytes, 4 << 30);
        assert!((rank.copy_seconds - one.copy_seconds / 2.0).abs() < 1e-9);
        // three recurrent layers of 6 ms before each attention layer hide 18 ms of its copy
        let hidden = step_copy_cost(blocks, 16, block_bytes, 28.9e9, 0.018);
        assert!(hidden.exposed_seconds < one.copy_seconds);
        assert!((one.copy_seconds - hidden.exposed_seconds - 16.0 * 0.018).abs() < 1e-9);
    }
}
