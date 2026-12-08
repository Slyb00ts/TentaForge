// =============================================================================
// File: gemma4_dflash.rs
// Description: Gemma 4 31B's DFlash drafter (z-lab/gemma-4-31B-it-DFlash) inside Gemma 4's AMD program: the
// target's hidden states captured after the six layers the drafter names, the drafter's own context keys and
// values, and the draft pass of five Qwen3 layers (four causal sliding, one full) over the target's word table
// and tied head.
// Example: Gemma4Engine::attach_dflash, then Gemma4Engine::draft
// =============================================================================

//! **Gemma 4's DFlash drafter on AMD's dense engine** (ADR-0016 amendment of 2026-12-07).
//!
//! The drafter is a child of Gemma 4's program, not a second engine: Gemma's waves copy the residual after each
//! captured layer into [`Gemma4Drafter::capture`], and after a wave has run the drafter appends those rows to its
//! seat's context (`fc` over the six layers, `hidden_norm`, then each layer's `k_proj`/`v_proj`, key norm and
//! rotary) on its own queue. A draft gathers the raw word rows of `[anchor, mask × 15]` through Gemma's gather (no
//! embedding scale: the publisher feeds the table's rows), runs the five layers on the drafter's queue, and reads
//! the proposals through Gemma's tied head and an argmax a row. The soft-cap of the drafter's logits changes no
//! argmax, so a greedy proposal never applies it.
//!
//! The context keys and values are half precision, a block of sixteen positions at a time from one pool shared by
//! every seat ([`GEMMA4_DRAFT_POSITIONS`] positions in all), a block of every layer under one entry of the seat's
//! row. **A published prefix keeps the drafter's blocks of its positions** beside the target's
//! ([`Gemma4Drafter::publish`]), and a seat that attaches it adopts them ([`Gemma4Drafter::attach`]), so a seat
//! whose prompt reused a cached prefix (a chat's next turn) drafts from its first new row. A seat whose context the
//! pool cannot hold (once the handles' blocks were given back, oldest first), or whose target started past what it
//! holds (a prefix the drafter never saw), drafts nothing until it starts again from zero: its proposals are the
//! empty answer, and the target's text is the target's.
//!
//! **A draft pass carries every seat that will ask** ([`Gemma4Engine::draft`]): the host asks seat by seat, and the
//! first ask of a round drafts every seat whose last verify named its next anchor on the card (its greedy picks), the
//! others' proposals kept for their asks.
//!
//! **A chained pass captures as an ordinary step does** (ABI 44 group 41): each chained lane has its own capture, and
//! the pass's rows are appended when it is collected, so a round run chained leaves no gap in the drafter's context.

use std::io;

use tenta_cache::{BlockTable, CacheGeometry};
use tenta_execution_artifact::{DFlashLayout, DFlashMatrix, DFlashShape, DFlashVector};

use super::Gemma4Engine;
use crate::kernels::chunk::RowVa;
use crate::kernels::dflash::{
    CACHE_ROW, add, copy, gemm, half, head_norm_rotary, q8_plane, rms, silu, vector_va,
};
use crate::kernels::program::{Dispatch, Program};
use crate::kernels::qwen::{DispatchRunner, attention_flash_wide_arguments, kv_append_arguments};
use crate::kernels::resident::{Kind, Plane};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;

/// **The target layers' rows one capture holds**: a wave of Gemma's program (`GEMMA4_WAVE_ROWS`).
pub(crate) const CAPTURE_ROWS: usize = 256;
/// **The rows a chained lane's capture holds** (lanes past zero; lane zero is the ordinary step's capture): a chained
/// pass's rows (`CHAIN_ROWS`).
const CHAINED_CAPTURE_ROWS: usize = crate::kernels::schedule::CHAIN_ROWS;
/// **Positions the drafter's context pool holds over every seat** (a constant of the first cut; the host plans the
/// drafter's bytes from it, [`Gemma4Drafter::device_bytes`]): 65,536 positions of five layers' keys and values.
pub(crate) const GEMMA4_DRAFT_POSITIONS: usize = 65_536;
/// Requests one draft pass carries at most.
pub(crate) const DRAFT_REQUESTS: usize = 8;
/// Positions of a block of the context pool and of a tile of the attention.
const BLOCK: usize = 16;
/// Bytes of one block of one layer's keys (or values): sixteen positions of the cache row in half precision.
const BLOCK_BYTES: usize = BLOCK * CACHE_ROW * 2;
/// Workgroups one seat of the all-seats attention takes, as a shift (kernel-forge's `GEMMA4_DFLASH_SEAT_SHIFT`).
const SEAT_SHIFT: u32 = 9;
/// Key splits a head's walk is cut into (kernel-forge's `GEMMA4_DFLASH_KEY_SPLITS`).
const KEY_SPLITS: usize = 8;
/// Bytes one seat's split scratch takes: every head's splits' accumulators, maxima and totals, a counter a head
/// (kernel-forge's `DFLASH_SPLIT_REGION` rule over sixty-four heads).
const SPLIT_REGION: usize =
    (64 * KEY_SPLITS * (8 * 32 * 8 * 4 + 32 * 8) + 64 * 4).next_multiple_of(4096);
/// Where the split attention reads its scratch region in a seat's record.
const SPLIT_ARGUMENT: usize = 40;
/// Bytes of one seat's record of the all-seats attention.
const SEAT_RECORD_BYTES: usize = 64;
/// Bytes of one pick's record (the selection page's).
const SELECTION_RECORD_BYTES: usize = 16;

fn refused(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message.into())
}

/// **What one device allocation of `bytes` takes of the card**: whole allocation granules, at least a page.
const fn granule_bytes(bytes: u64) -> u64 {
    let granule = crate::kernels::chunk::DEVICE_ALLOCATION_GRANULE_BYTES;
    crate::kernels::qwen::allocation_bytes(bytes).div_ceil(granule) * granule
}

fn device(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes as u64),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn host(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        crate::kernels::qwen::allocation_bytes(bytes as u64),
        MemoryKind::HostData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

/// **Whether a drafter shape is the one this module computes**: z-lab's Gemma 4 31B drafter's geometry, the two
/// attention programs' (sixty-four heads of 128 over eight, a cache row of 1,024), sliding layers of radius 2,047 and
/// full layers with no mask, no convolution and no selector.
#[must_use]
pub(crate) fn computes(shape: &DFlashShape) -> bool {
    shape.has_layer_windows()
        && shape.heads == 64
        && shape.kv_heads == 8
        && shape.head_dim == 128
        && shape.kv_width() == CACHE_ROW
        && shape.block_size == BLOCK
        && shape.conv_group == 0
        && shape.selector.is_none()
        && shape.model_dim.is_multiple_of(256)
        && shape
            .windows
            .iter()
            .all(|window| matches!(window, None | Some(2047)))
}

struct DraftLayer {
    input_norm: u64,
    post_norm: u64,
    query_norm: u64,
    key_norm: u64,
    query: Plane,
    key: Plane,
    value: Plane,
    output: Plane,
    gate: Plane,
    up: Plane,
    down: Plane,
    context_key: Plane,
    context_value: Plane,
    /// The layer's attention: the sliding program for a causal layer, the full one for a layer with no mask.
    attention: Program,
}

/// **The bytes of every buffer the drafter allocates on its card**, one field a buffer: what [`Gemma4Drafter::new`]
/// cuts and [`Gemma4Drafter::device_bytes`] prices, from one table.
struct DeviceBuffers {
    /// One layer's keys (or values) over every block of the pool and the block past them.
    arena: usize,
    capture: usize,
    accumulated: usize,
    part: usize,
    tile: usize,
    key: usize,
    value: usize,
    hidden: usize,
    normed: usize,
    query: usize,
    attended: usize,
    projected: usize,
    gate: usize,
    up: usize,
    split: usize,
    logits: usize,
}

impl DeviceBuffers {
    fn of(shape: &DFlashShape) -> Self {
        let d = shape.model_dim;
        let rows = DRAFT_REQUESTS * BLOCK;
        let widest = d.max(shape.hidden_dim).max(shape.query_width());
        let taps = shape.target_layers.len();
        Self {
            arena: (GEMMA4_DRAFT_POSITIONS / BLOCK + 1) * BLOCK_BYTES,
            // lane zero's capture holds a wave, every later chained lane's a chained pass
            capture: taps
                * (CAPTURE_ROWS
                    + (crate::kernels::whisper_runner::CHAIN_LANES - 1) * CHAINED_CAPTURE_ROWS)
                * d
                * 4,
            accumulated: CAPTURE_ROWS * d * 4,
            part: CAPTURE_ROWS * d * 4,
            tile: CAPTURE_ROWS * widest * 2,
            key: CAPTURE_ROWS * CACHE_ROW * 4,
            value: CAPTURE_ROWS * CACHE_ROW * 4,
            hidden: rows * d * 4,
            normed: rows * d * 4,
            query: rows * shape.query_width() * 4,
            attended: rows * shape.query_width() * 4,
            projected: rows * d * 4,
            gate: rows * shape.hidden_dim * 4,
            up: rows * shape.hidden_dim * 4,
            split: DRAFT_REQUESTS * SPLIT_REGION,
            logits: DRAFT_REQUESTS * (BLOCK - 1) * shape.vocabulary as usize * 4,
        }
    }

    /// Every buffer but the pool's, in whole granules.
    fn pass_bytes(&self) -> u64 {
        [
            self.capture,
            self.accumulated,
            self.part,
            self.tile,
            self.key,
            self.value,
            self.hidden,
            self.normed,
            self.query,
            self.attended,
            self.projected,
            self.gate,
            self.up,
            self.split,
            self.logits,
        ]
        .into_iter()
        .map(|bytes| granule_bytes(bytes as u64))
        .sum()
    }
}

/// **A draft kept for a seat's ask** ([`Gemma4Engine::draft`]): drafted at `position` after `anchor`.
#[derive(Clone)]
struct Kept {
    position: usize,
    anchor: u32,
    proposals: Vec<u32>,
}

/// **A published prefix's drafter blocks** ([`Gemma4Drafter::publish`]): the blocks of its first `positions`, one
/// holder's reference on each, and the order it was published in (the oldest is given back first).
struct HeldPrefix {
    blocks: Vec<u32>,
    positions: usize,
    order: u64,
}

/// **The drafter on one card**: its image, its queue, its context pool and its pass buffers.
pub(crate) struct Gemma4Drafter {
    runner: DispatchRunner,
    shape: DFlashShape,
    _image: std::rc::Rc<MemoryBuffer>,
    layers: Vec<DraftLayer>,
    context: Vec<Plane>,
    context_norm: u64,
    output_norm: u64,
    /// Each layer's key and value blocks, `[blocks + 1][16][1024]` half precision.
    keys: Vec<MemoryBuffer>,
    values: Vec<MemoryBuffer>,
    table: BlockTable,
    table_buffer: MemoryBuffer,
    /// **The positions each seat's context holds**: `None` a seat that drafts nothing until it starts from zero.
    held: Vec<Option<usize>>,
    /// **Each seat's next draft as its last verify named it on the card** (the position and the anchor its greedy picks
    /// keep), for the draft pass the first ask of a round runs over every such seat.
    expected: Vec<Option<(usize, u32)>>,
    /// **Each seat's draft run before it asked**, answered to its ask at that position after that anchor.
    kept: Vec<Option<Kept>>,
    /// **Whether each seat asked a draft since its last step** ([`Gemma4Engine::draft`]), and **the steps it took since
    /// it last asked**: a seat that drafted within a block of steps takes no chained step.
    asking: Vec<bool>,
    since_ask: Vec<usize>,
    /// **The chained steps each seat took since its last ordinary step**: a seat whose context could draft breaks its
    /// chain once a block of them, so the host's gate may try its drafts again.
    chained: Vec<usize>,
    /// **The published prefixes whose drafter blocks are held**, by handle.
    prefixes: std::collections::HashMap<u64, HeldPrefix>,
    published: u64,
    /// The target's residual after each captured layer: lane zero's `[taps][CAPTURE_ROWS][model_dim]` f32, then each
    /// later chained lane's `[taps][CHAINED_CAPTURE_ROWS][model_dim]`.
    pub(super) capture: MemoryBuffer,
    accumulated: MemoryBuffer,
    part: MemoryBuffer,
    tile: MemoryBuffer,
    key: MemoryBuffer,
    value: MemoryBuffer,
    /// The draft pass's rows: `[DRAFT_REQUESTS · 16][width]` f32 each.
    pub(super) hidden: MemoryBuffer,
    normed: MemoryBuffer,
    query: MemoryBuffer,
    attended: MemoryBuffer,
    projected: MemoryBuffer,
    gate: MemoryBuffer,
    up: MemoryBuffer,
    records: MemoryBuffer,
    split: MemoryBuffer,
    /// The proposal rows' logits, `[DRAFT_REQUESTS · 15][vocabulary]` f32, and their words and records.
    pub(super) logits: MemoryBuffer,
    pub(super) words: MemoryBuffer,
    pub(super) picks: MemoryBuffer,
    /// The seats of the step Gemma's program runs now, run by run (set by the dense engine before a step).
    pub(super) run_seats: Vec<usize>,
}

impl Gemma4Drafter {
    /// **The bytes the drafter allocates on its card besides its image**, for the host's plan: every buffer
    /// [`Self::new`] cuts, each in whole allocation granules as the allocator takes them, its block table's granule,
    /// and its own queue's (`DispatchRunner::device_allocations` on a card whose topology reports `cwsr_size`).
    #[must_use]
    pub(crate) fn device_bytes(shape: &DFlashShape, cwsr_size: u32) -> u64 {
        let buffers = DeviceBuffers::of(shape);
        let pool = 2 * shape.layers as u64 * granule_bytes(buffers.arena as u64);
        let runner: u64 =
            DispatchRunner::device_allocations(cwsr_size, DispatchRunner::kernarg_kind())
                .into_iter()
                .map(granule_bytes)
                .sum();
        // the block table: a word an entry of every seat's row, a granule for any served pool
        let table = granule_bytes(0);
        pool + buffers.pass_bytes() + table + runner
    }

    /// **Cuts the drafter on `context`'s card** over `seats` seats of a served window of `window` positions, from
    /// its image (already on the card) laid out for `shape`.
    pub(crate) fn new(
        context: &NativeContext,
        shape: DFlashShape,
        image: std::rc::Rc<MemoryBuffer>,
        seats: usize,
        window: usize,
    ) -> io::Result<Self> {
        if !computes(&shape) {
            return Err(refused(
                "the drafter is not Gemma 4 31B's DFlash geometry: sixty-four heads of 128 over eight, layers of \
                 radius 2047 or no mask, no convolution",
            ));
        }
        let layout = DFlashLayout::of(&shape).map_err(|error| refused(error.to_string()))?;
        let base = image.va();
        let mut layers = Vec::with_capacity(shape.layers);
        for (layer, window) in shape.windows.iter().enumerate() {
            let plane = |kind| q8_plane(&layout, kind, layer);
            let vector = |kind| vector_va(base, &layout, kind, layer);
            layers.push(DraftLayer {
                input_norm: vector(DFlashVector::PreMixerNorm)?,
                post_norm: vector(DFlashVector::PreMlpNorm)?,
                query_norm: vector(DFlashVector::QueryNorm)?,
                key_norm: vector(DFlashVector::KeyNorm)?,
                query: plane(DFlashMatrix::Query)?,
                key: plane(DFlashMatrix::Key)?,
                value: plane(DFlashMatrix::Value)?,
                output: plane(DFlashMatrix::Output)?,
                gate: plane(DFlashMatrix::Gate)?,
                up: plane(DFlashMatrix::Up)?,
                down: plane(DFlashMatrix::Down)?,
                context_key: plane(DFlashMatrix::ContextKey)?,
                context_value: plane(DFlashMatrix::ContextValue)?,
                attention: match window {
                    Some(_) => Program::AttentionFlashGemma4DflashSlidingSeats,
                    None => Program::AttentionFlashGemma4DflashFullSeats,
                },
            });
        }
        let context_planes = (0..shape.target_layers.len())
            .map(|index| q8_plane(&layout, DFlashMatrix::Context, index))
            .collect::<io::Result<Vec<_>>>()?;
        let context_norm = vector_va(base, &layout, DFlashVector::ContextNorm, 0)?;
        let output_norm = vector_va(base, &layout, DFlashVector::OutputNorm, 0)?;
        let seats = seats.max(1);
        let blocks = GEMMA4_DRAFT_POSITIONS / BLOCK;
        // a seat's row reaches its whole window and a block past it (the attention reads one tile past its rows)
        let geometry = CacheGeometry::new(window.max(BLOCK) + 2 * BLOCK, seats, CACHE_ROW, BLOCK)
            .map_err(io::Error::other)?;
        let table = BlockTable::pooled(geometry, blocks.min(geometry_blocks(window, seats)))
            .map_err(io::Error::other)?;
        let table_bytes = table.to_le_bytes();
        let mut table_buffer = device(context, table_bytes.len())?;
        table_buffer.write(0, &table_bytes)?;
        let sizes = DeviceBuffers::of(&shape);
        let mut keys = Vec::with_capacity(shape.layers);
        let mut values = Vec::with_capacity(shape.layers);
        for _ in 0..shape.layers {
            keys.push(device(context, sizes.arena)?);
            values.push(device(context, sizes.arena)?);
        }
        Ok(Self {
            runner: DispatchRunner::open_on(context.clone())?,
            capture: device(context, sizes.capture)?,
            accumulated: device(context, sizes.accumulated)?,
            part: device(context, sizes.part)?,
            tile: device(context, sizes.tile)?,
            key: device(context, sizes.key)?,
            value: device(context, sizes.value)?,
            hidden: device(context, sizes.hidden)?,
            normed: device(context, sizes.normed)?,
            query: device(context, sizes.query)?,
            attended: device(context, sizes.attended)?,
            projected: device(context, sizes.projected)?,
            gate: device(context, sizes.gate)?,
            up: device(context, sizes.up)?,
            records: host(context, shape.layers * DRAFT_REQUESTS * SEAT_RECORD_BYTES)?,
            split: device(context, sizes.split)?,
            logits: device(context, sizes.logits)?,
            words: host(context, DRAFT_REQUESTS * BLOCK * 4)?,
            picks: host(context, DRAFT_REQUESTS * BLOCK * SELECTION_RECORD_BYTES)?,
            held: vec![None; seats],
            expected: vec![None; seats],
            kept: vec![None; seats],
            asking: vec![false; seats],
            since_ask: vec![NEVER_ASKED; seats],
            chained: vec![0; seats],
            prefixes: std::collections::HashMap::new(),
            published: 0,
            run_seats: Vec::new(),
            layers,
            context: context_planes,
            context_norm,
            output_norm,
            keys,
            values,
            table,
            table_buffer,
            shape,
            _image: image,
        })
    }

    /// The positions `seat`'s context holds, `None` where it drafts nothing.
    pub(crate) fn held(&self, seat: usize) -> Option<usize> {
        self.held.get(seat).copied().flatten()
    }

    /// **Where lane `lane`'s capture of tap `index` begins**, and the rows it holds.
    fn capture_slot(&self, index: usize, lane: usize) -> (u64, usize) {
        let row = self.shape.model_dim * 4;
        let taps = self.shape.target_layers.len();
        if lane == 0 {
            return (
                self.capture.va() + (index * CAPTURE_ROWS * row) as u64,
                CAPTURE_ROWS,
            );
        }
        let at =
            taps * CAPTURE_ROWS * row + ((lane - 1) * taps + index) * CHAINED_CAPTURE_ROWS * row;
        (self.capture.va() + at as u64, CHAINED_CAPTURE_ROWS)
    }

    /// **The capture slot of target layer `ordinal` on lane `lane`** (zero an ordinary step's, a chained pass's own
    /// lane otherwise), where the drafter reads that layer's output, and the rows it holds: `None` a layer it does not
    /// read.
    pub(super) fn tap(&self, ordinal: usize, lane: usize) -> Option<(u64, usize)> {
        let index = self
            .shape
            .target_layers
            .iter()
            .position(|layer| *layer as usize == ordinal)?;
        Some(self.capture_slot(index, lane))
    }

    /// **A verify's commit**: `seat` keeps `positions` of its context; what a verify appended past them is written
    /// over by the rows that come next.
    pub(crate) fn keep(&mut self, seat: usize, positions: usize) {
        if let Some(held) = self.held.get_mut(seat)
            && let Some(at) = *held
        {
            *held = Some(at.min(positions));
        }
    }

    /// **A seat let go** (its release, or an image imported into it): its blocks back to the pool, its context, its
    /// expected and kept drafts gone.
    pub(crate) fn release(&mut self, seat: usize) {
        if seat < self.held.len() {
            self.held[seat] = None;
            self.expected[seat] = None;
            self.kept[seat] = None;
            self.asking[seat] = false;
            self.since_ask[seat] = NEVER_ASKED;
            self.chained[seat] = 0;
            let _ = self.table.release(seat);
        }
    }

    /// **Why a chained step of `seat` at `position` is refused** (an ordinary `BUSY`, the host runs the round
    /// unchained): its context could draft there and it asked a draft within the last block of steps (a chained step
    /// would hold its next step prepared, and the host's gate drafts nothing over a prepared step), or it took a block
    /// of chained steps since its last ordinary one (so the gate may try its drafts again). `None` where it may chain:
    /// its context could not draft there (none, or a gap), or the host's gate has held it plain for a block of steps.
    /// `in_flight` chained passes on the card have not appended their rows yet, so a seat chaining stands that many
    /// behind its position.
    pub(crate) fn chain_refusal(
        &self,
        seat: usize,
        position: usize,
        in_flight: usize,
    ) -> Option<&'static str> {
        chain_refusal_of(
            self.held(seat),
            self.since_ask.get(seat).copied().unwrap_or(NEVER_ASKED),
            self.chained.get(seat).copied().unwrap_or(0),
            (position, in_flight),
        )
    }

    /// **`seats` took a step**, chained or not: whether each asked a draft before it is kept, and its chained steps
    /// counted (a chained step) or started again (an ordinary one).
    pub(super) fn note_steps(&mut self, seats: &[usize], chained: bool) {
        for seat in seats {
            if *seat < self.held.len() {
                self.since_ask[*seat] = if std::mem::take(&mut self.asking[*seat]) {
                    0
                } else {
                    self.since_ask[*seat].saturating_add(1)
                };
                self.chained[*seat] = if chained { self.chained[*seat] + 1 } else { 0 };
            }
        }
    }

    /// **A prefix published from `seat`'s first `positions`** (`publish_prefix`): the drafter keeps its blocks of
    /// them under `handle`, where its context holds them all. A seat whose context does not reach them publishes
    /// nothing of the drafter's, and the seats that attach the handle draft nothing until they start from zero.
    pub(crate) fn publish(&mut self, seat: usize, handle: u64, positions: usize) {
        if positions == 0
            || !positions.is_multiple_of(BLOCK)
            || self.prefixes.contains_key(&handle)
            || self.held(seat).is_none_or(|held| held < positions)
        {
            return;
        }
        if let Ok(blocks) = self.table.share(seat, positions / BLOCK) {
            self.published += 1;
            self.prefixes.insert(
                handle,
                HeldPrefix {
                    blocks,
                    positions,
                    order: self.published,
                },
            );
        }
    }

    /// **A prefix attached to the empty `seat`** (`attach_prefix`): the handle's first `positions` of the drafter's
    /// context adopted where the drafter holds them, the seat drafting nothing otherwise.
    pub(crate) fn attach(&mut self, seat: usize, handle: u64, positions: usize) {
        self.release(seat);
        let Some(held) = self.prefixes.get(&handle) else {
            return;
        };
        if positions == 0 || !positions.is_multiple_of(BLOCK) || positions > held.positions {
            return;
        }
        let blocks: Vec<u32> = held.blocks[..positions / BLOCK].to_vec();
        let Ok(mapped) = self.table.adopt(seat, &blocks) else {
            return;
        };
        if let Some(row) = mapped.to_send()
            && self.table_buffer.write(mapped.at(), row).is_err()
        {
            let _ = self.table.release(seat);
            return;
        }
        self.held[seat] = Some(positions);
    }

    /// **A prefix handle dropped** (`drop_prefix`): the drafter's references on its blocks given back.
    pub(crate) fn drop_prefix(&mut self, handle: u64) {
        if let Some(held) = self.prefixes.remove(&handle) {
            let _ = self.table.unshare(&held.blocks);
        }
    }

    /// **Gives the oldest published prefix's blocks back**, for a seat the pool could not map; `false` with none held.
    fn give_back_oldest(&mut self) -> bool {
        let Some(handle) = self
            .prefixes
            .iter()
            .min_by_key(|(_, held)| held.order)
            .map(|(handle, _)| *handle)
        else {
            return false;
        };
        self.drop_prefix(handle);
        true
    }

    /// **The row of `seat`'s table mapped through `positions`**, sent to the card where it moved. A pool too dry to
    /// map it gives the published prefixes' blocks back, oldest first, before it refuses.
    fn row(&mut self, seat: usize, positions: usize) -> io::Result<RowVa> {
        let mapped = loop {
            match self.table.map_and_row(seat, positions) {
                Ok(mapped) => break mapped,
                Err(error) => {
                    if !self.give_back_oldest() {
                        return Err(io::Error::other(error));
                    }
                }
            }
        };
        if let Some(row) = mapped.to_send() {
            self.table_buffer.write(mapped.at(), row)?;
        }
        Ok(RowVa::mapped(self.table_buffer.va(), &mapped))
    }

    /// **A seat that drafts nothing until it starts again**: the pool could not map it, or its rows left a gap.
    fn forget(&mut self, seat: usize) {
        self.release(seat);
    }

    /// **Whether `seat` can draft its block at `position`**: its context stands there and the pool maps the block (a
    /// seat the pool cannot map drafts nothing until it starts again, and no other seat loses its draft).
    fn can_draft(&mut self, seat: usize, position: usize) -> bool {
        if self.held(seat) != Some(position) {
            return false;
        }
        if self.row(seat, position + 2 * BLOCK).is_err() {
            self.forget(seat);
            return false;
        }
        true
    }

    /// **Whether a seat that did not ask can draft ahead of its ask**: as [`Self::can_draft`], but its block only where
    /// the pool has it without giving a published prefix back, and a seat it cannot map is left as it stands (its own
    /// ask decides).
    fn can_draft_ahead(&mut self, seat: usize, position: usize) -> bool {
        if self.held(seat) != Some(position) {
            return false;
        }
        match self.table.map_and_row(seat, position + 2 * BLOCK) {
            Ok(mapped) => match mapped.to_send() {
                Some(row) => self.table_buffer.write(mapped.at(), row).is_ok(),
                None => true,
            },
            Err(_) => false,
        }
    }

    /// **Appends the rows lane `lane` captured** to their seats' contexts (zero an ordinary step's wave, a chained
    /// pass's own lane at its collect): `runs` are `(seat, first position, rows, row of the wave)`, every run's rows
    /// one after another in the wave. A run that does not continue its seat's context (a gap past what it holds, or a
    /// write below a published prefix) leaves that seat drafting nothing; a run from position zero starts it.
    pub(super) fn append(
        &mut self,
        runs: &[(usize, usize, usize, usize)],
        lane: usize,
    ) -> io::Result<()> {
        let count = runs.iter().map(|run| run.3 + run.2).max().unwrap_or(0);
        if count == 0 || count > self.capture_slot(0, lane).1 {
            return Ok(());
        }
        // the runs whose rows continue their seats, each mapped through its end
        let mut kept = Vec::with_capacity(runs.len());
        for &(seat, first, length, row) in runs {
            if seat >= self.held.len() {
                continue;
            }
            // whatever was drafted for the seat is behind its rows now
            self.kept[seat] = None;
            if first == 0 {
                self.release(seat);
                self.held[seat] = Some(0);
            }
            let frozen = self.table.frozen_positions(seat).unwrap_or(usize::MAX);
            match self.held[seat] {
                Some(held) if first <= held && first >= frozen => {}
                _ => {
                    self.forget(seat);
                    continue;
                }
            }
            match self.row(seat, first + length + BLOCK) {
                Ok(table_row) => kept.push((seat, first, length, row, table_row)),
                // the pool is dry: this seat drafts nothing until it starts again
                Err(_) => self.forget(seat),
            }
        }
        if kept.is_empty() {
            return Ok(());
        }
        let d = self.shape.model_dim;
        let image = self._image.va();
        // the products run a power of two of whole tiles: the rows past the wave's are rows no one appends
        let pass = count.next_power_of_two().max(BLOCK);
        let mut plan = Vec::new();
        for (index, plane) in self.context.iter().enumerate() {
            let tap = self.capture_slot(index, lane).0;
            plan.push(half(self.tile.va(), tap, d, pass));
            let out = if index == 0 {
                self.accumulated.va()
            } else {
                self.part.va()
            };
            plan.push(gemm(plane, out, self.tile.va(), image, pass)?);
            if index > 0 {
                plan.push(add(self.accumulated.va(), self.part.va(), pass * d));
            }
        }
        plan.push(rms(
            self.part.va(),
            self.accumulated.va(),
            self.context_norm,
            d,
            self.shape.epsilon,
            pass,
        ));
        plan.push(half(self.tile.va(), self.part.va(), d, pass));
        for (layer_index, layer) in self.layers.iter().enumerate() {
            plan.push(gemm(
                &layer.context_key,
                self.key.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            let mut value = gemm(
                &layer.context_value,
                self.value.va(),
                self.tile.va(),
                image,
                pass,
            )?;
            value.barrier = false;
            plan.push(value);
            for (index, (_, first, length, row, _)) in kept.iter().enumerate() {
                let mut turn = head_norm_rotary(
                    self.key.va() + (row * CACHE_ROW * 4) as u64,
                    layer.key_norm,
                    self.shape.kv_heads,
                    *first,
                    *length,
                    &self.shape,
                );
                turn.barrier = index == 0;
                plan.push(turn);
            }
            for (index, (_, first, length, row, table_row)) in kept.iter().enumerate() {
                plan.push(Dispatch {
                    program: Program::KvAppendBatched,
                    barrier: index == 0,
                    workgroups: (length * CACHE_ROW / 256) as u32,
                    arguments: kv_append_arguments(
                        self.keys[layer_index].va(),
                        self.values[layer_index].va(),
                        self.key.va() + (row * CACHE_ROW * 4) as u64,
                        self.value.va() + (row * CACHE_ROW * 4) as u64,
                        *first,
                        0,
                        *table_row,
                    ),
                });
            }
        }
        self.runner.submit(&plan)?;
        for (seat, first, length, ..) in kept {
            self.held[seat] = Some(first + length);
        }
        Ok(())
    }

    /// **The draft pass's five layers** over `requests` (`(seat, position)`, each block's rows at `position` on),
    /// the raw word rows of every block already in [`Self::hidden`]; leaves each block's normalized rows in
    /// [`Self::normed`] and copies rows `1..=want` of each into [`Self::hidden`] (compacted), for the head.
    pub(super) fn layers_pass(
        &mut self,
        requests: &[(usize, usize)],
        want: usize,
    ) -> io::Result<()> {
        let rows = requests.len() * BLOCK;
        // the products run a power of two of whole tiles (the blocks past the requests' are rows no one reads)
        let pass = rows.next_power_of_two();
        let d = self.shape.model_dim;
        let qw = self.shape.query_width();
        let image = self._image.va();
        let mut placed = Vec::with_capacity(requests.len());
        for &(seat, position) in requests {
            placed.push((position, self.row(seat, position + 2 * BLOCK)?));
        }
        // the attention's seat records, a layer's after another's
        let mut records = vec![0_u8; self.layers.len() * requests.len() * SEAT_RECORD_BYTES];
        for layer in 0..self.layers.len() {
            let first = layer * requests.len() * SEAT_RECORD_BYTES;
            for (slot, (position, row)) in placed.iter().enumerate() {
                let mut arguments = attention_flash_wide_arguments(
                    self.attended.va() + (slot * BLOCK * qw * 4) as u64,
                    self.query.va() + (slot * BLOCK * qw * 4) as u64,
                    self.keys[layer].va(),
                    self.values[layer].va(),
                    *position,
                    0,
                    BLOCK,
                    *row,
                );
                arguments.push((
                    SPLIT_ARGUMENT,
                    self.split.va() + (slot * SPLIT_REGION) as u64,
                ));
                let record = &mut records[first + slot * SEAT_RECORD_BYTES..][..SEAT_RECORD_BYTES];
                for (offset, value) in arguments {
                    record
                        .get_mut(offset..offset + 8)
                        .ok_or_else(|| refused("an attention argument past its seat record"))?
                        .copy_from_slice(&value.to_le_bytes());
                }
            }
        }
        self.records.write(0, &records)?;
        let mut plan = Vec::new();
        for (index, layer) in self.layers.iter().enumerate() {
            plan.push(rms(
                self.normed.va(),
                self.hidden.va(),
                layer.input_norm,
                d,
                self.shape.epsilon,
                pass,
            ));
            plan.push(half(self.tile.va(), self.normed.va(), d, pass));
            for (at, (plane, output)) in [
                (&layer.query, self.query.va()),
                (&layer.key, self.key.va()),
                (&layer.value, self.value.va()),
            ]
            .into_iter()
            .enumerate()
            {
                let mut product = gemm(plane, output, self.tile.va(), image, pass)?;
                product.barrier = at == 0;
                plan.push(product);
            }
            for (slot, (position, _)) in placed.iter().enumerate() {
                let mut query = head_norm_rotary(
                    self.query.va() + (slot * BLOCK * qw * 4) as u64,
                    layer.query_norm,
                    self.shape.heads,
                    *position,
                    BLOCK,
                    &self.shape,
                );
                query.barrier = slot == 0;
                plan.push(query);
                let mut key = head_norm_rotary(
                    self.key.va() + (slot * BLOCK * CACHE_ROW * 4) as u64,
                    layer.key_norm,
                    self.shape.kv_heads,
                    *position,
                    BLOCK,
                    &self.shape,
                );
                key.barrier = false;
                plan.push(key);
            }
            for (slot, (position, row)) in placed.iter().enumerate() {
                plan.push(Dispatch {
                    program: Program::KvAppendBatched,
                    barrier: slot == 0,
                    workgroups: (BLOCK * CACHE_ROW / 256) as u32,
                    arguments: kv_append_arguments(
                        self.keys[index].va(),
                        self.values[index].va(),
                        self.key.va() + (slot * BLOCK * CACHE_ROW * 4) as u64,
                        self.value.va() + (slot * BLOCK * CACHE_ROW * 4) as u64,
                        *position,
                        0,
                        *row,
                    ),
                });
            }
            plan.push(Dispatch {
                program: layer.attention,
                barrier: true,
                workgroups: (requests.len() << SEAT_SHIFT) as u32,
                arguments: vec![(
                    0,
                    self.records.va() + (index * requests.len() * SEAT_RECORD_BYTES) as u64,
                )],
            });
            plan.push(half(self.tile.va(), self.attended.va(), qw, pass));
            plan.push(gemm(
                &layer.output,
                self.projected.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            plan.push(add(self.hidden.va(), self.projected.va(), pass * d));
            plan.push(rms(
                self.normed.va(),
                self.hidden.va(),
                layer.post_norm,
                d,
                self.shape.epsilon,
                pass,
            ));
            plan.push(half(self.tile.va(), self.normed.va(), d, pass));
            plan.push(gemm(
                &layer.gate,
                self.gate.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            let mut up = gemm(&layer.up, self.up.va(), self.tile.va(), image, pass)?;
            up.barrier = false;
            plan.push(up);
            plan.push(silu(
                self.tile.va(),
                self.gate.va(),
                self.up.va(),
                self.shape.hidden_dim,
                pass,
            ));
            plan.push(gemm(
                &layer.down,
                self.projected.va(),
                self.tile.va(),
                image,
                pass,
            )?);
            plan.push(add(self.hidden.va(), self.projected.va(), pass * d));
        }
        plan.push(rms(
            self.normed.va(),
            self.hidden.va(),
            self.output_norm,
            d,
            self.shape.epsilon,
            pass,
        ));
        // the proposal rows each block's reader reads, side by side, into the hidden rows (free once read)
        let row_bytes = d * 4;
        for slot in 0..requests.len() {
            let mut moved = copy(
                self.hidden.va() + (slot * want * row_bytes) as u64,
                self.normed.va() + ((slot * BLOCK + 1) * row_bytes) as u64,
                want * row_bytes,
            );
            moved.barrier = slot == 0;
            plan.push(moved);
        }
        self.runner.submit(&plan)?;
        Ok(())
    }
}

/// **Where a verify run's seat drafts next under greedy acceptance**: the run `[anchor, proposals…]` written at
/// `first`, `picks` its rows' greedy picks; the proposals its picks name are kept, and the next draft is at the
/// position past them after the pick that ends them (the host's own acceptance at T=0). `None` for picks that are not
/// one a row.
fn next_draft(first: usize, tokens: &[u32], picks: &[u32]) -> Option<(usize, u32)> {
    if tokens.is_empty() || picks.len() != tokens.len() {
        return None;
    }
    let accepted = tokens[1..]
        .iter()
        .zip(picks)
        .take_while(|(proposal, pick)| proposal == pick)
        .count();
    Some((first + accepted + 1, picks[accepted]))
}

/// The blocks a pool over `seats` whole windows of `window` positions could address: the pool is never cut past it.
fn geometry_blocks(window: usize, seats: usize) -> usize {
    seats.saturating_mul((window.max(BLOCK) + 2 * BLOCK).div_ceil(BLOCK) + 1)
}

impl Gemma4Engine {
    /// **Attaches the drafter** to this program: every later wave captures its layers and appends its rows. On a rank of
    /// a tensor group (the group's last, the drafter's card) the residual a captured layer leaves is whole (its sums
    /// queued before the capture, on the rank's own queue) and the word table and the tied head are replicated, so the
    /// drafter captures, appends and drafts there as on a whole card.
    pub(crate) fn attach_dflash(&mut self, drafter: Box<Gemma4Drafter>) -> io::Result<()> {
        if self.skip_from.is_some() {
            return Err(refused(
                "Gemma 4's drafter drafts beside a model with no shared-key layers",
            ));
        }
        if drafter.shape.model_dim != self.figures.hidden
            || drafter.shape.vocabulary as usize != self.figures.vocabulary
            || drafter
                .shape
                .target_layers
                .iter()
                .any(|layer| *layer as usize >= self.layers.len())
        {
            return Err(refused(
                "the drafter's width, vocabulary or captured layers are not this model's",
            ));
        }
        self.dflash = Some(drafter);
        Ok(())
    }

    /// **Names the seats of the step about to run**, run by run, for the drafter's append of its waves (taken by the
    /// step, so a step whose seats were not named appends nothing).
    pub(crate) fn name_run_seats(&mut self, seats: Vec<usize>) {
        if let Some(drafter) = self.dflash.as_mut() {
            drafter.run_seats = seats;
        }
    }

    /// The seats the step about to run named, taken.
    pub(super) fn take_run_seats(&mut self) -> Vec<usize> {
        self.dflash
            .as_mut()
            .map(|drafter| std::mem::take(&mut drafter.run_seats))
            .unwrap_or_default()
    }

    /// **The rows a collected chained pass on `lane` captured, appended** at their seats (`(seat, position)` a row, in
    /// the pass's order); the seats expect no draft (a chained round is a round no seat drafted in).
    pub(super) fn append_chained(
        &mut self,
        rows: &[(usize, usize)],
        lane: usize,
    ) -> io::Result<()> {
        let Some(drafter) = self.dflash.as_mut() else {
            return Ok(());
        };
        for (seat, _) in rows {
            if let Some(expected) = drafter.expected.get_mut(*seat) {
                *expected = None;
            }
        }
        let runs: Vec<(usize, usize, usize, usize)> = rows
            .iter()
            .enumerate()
            .map(|(row, (seat, position))| (*seat, *position, 1, row))
            .collect();
        drafter.append(&runs, lane)
    }

    /// The drafter, taken back.
    pub(crate) fn detach_dflash(&mut self) -> Option<Box<Gemma4Drafter>> {
        self.dflash.take()
    }

    pub(crate) fn dflash(&self) -> Option<&Gemma4Drafter> {
        self.dflash.as_deref()
    }

    pub(crate) fn dflash_mut(&mut self) -> Option<&mut Gemma4Drafter> {
        self.dflash.as_deref_mut()
    }

    /// **The capture of target layer `ordinal`'s output**, queued in the wave behind it: the wave's `rows` rows of
    /// the residual, copied to the drafter's slot of the layer. Nothing where no drafter reads the layer.
    pub(super) fn capture_layer(
        &mut self,
        ordinal: usize,
        state: u64,
        rows: usize,
    ) -> io::Result<()> {
        let lane = self.lane;
        let Some((slot, holds)) = self
            .dflash
            .as_ref()
            .and_then(|drafter| drafter.tap(ordinal, lane))
        else {
            return Ok(());
        };
        if rows > holds {
            return Ok(());
        }
        self.dense(&copy(slot, state, rows * self.figures.hidden * 4))
    }

    /// **The drafter's append of the wave that just ran on lane `lane`**: each run's rows of `wave` (`(run, position,
    /// token)`) at their seat, `seats` naming each run's. A step whose seats the dense engine did not name appends
    /// nothing.
    pub(super) fn append_wave(
        &mut self,
        wave: &[(usize, usize, u32)],
        seats: &[usize],
        lane: usize,
    ) -> io::Result<()> {
        let Some(drafter) = self.dflash.as_mut() else {
            return Ok(());
        };
        let mut runs: Vec<(usize, usize, usize, usize)> = Vec::new();
        for (row, (run, position, _)) in wave.iter().enumerate() {
            let Some(seat) = seats.get(*run).copied() else {
                return Ok(());
            };
            match runs.last_mut() {
                Some((held, first, length, _))
                    if *held == seat && *first + *length == *position =>
                {
                    *length += 1
                }
                _ => runs.push((seat, *position, 1, row)),
            }
        }
        drafter.append(&runs, lane)
    }

    /// **What a step's picks say each seat drafts next** (the host's greedy acceptance, made on the card): a verify run
    /// of `[anchor, proposals…]` at `first` whose rows were all picked greedily keeps the proposals its picks name, and
    /// its next draft is at the position past them after the pick that ends them. Every other run's seat expects
    /// nothing (its next ask drafts on its own). `draws` are the step's, one a row it reads; `picked` its picks.
    pub(super) fn expect_drafts(
        &mut self,
        runs: &[super::Gemma4Run<'_>],
        seats: &[usize],
        draws: &[super::RowDraw],
        picked: &[super::Picked],
    ) {
        let Some(drafter) = self.dflash.as_mut() else {
            return;
        };
        let (mut drawn, mut pick) = (0, 0);
        for (index, run) in runs.iter().enumerate() {
            let read = match run.logits {
                super::RowsRead::Every => run.tokens.len(),
                super::RowsRead::Last => 1,
                super::RowsRead::None => 0,
            };
            let run_draws = draws.get(drawn..drawn + read).unwrap_or_default();
            drawn += read;
            let picks: Vec<u32> = run_draws
                .iter()
                .filter(|draw| **draw != super::RowDraw::Row)
                .filter_map(|_| {
                    let token = match picked.get(pick)? {
                        super::Picked::Greedy(record) => Some(record.token),
                        super::Picked::Sampled(_) => None,
                    };
                    pick += 1;
                    token
                })
                .collect();
            let Some(seat) = seats.get(index).copied() else {
                continue;
            };
            let Some(expected) = drafter.expected.get_mut(seat) else {
                continue;
            };
            *expected = None;
            let greedy = read > 0
                && picks.len() == read
                && run_draws.iter().all(|draw| *draw == super::RowDraw::Greedy);
            if run.logits == super::RowsRead::Every && greedy {
                *expected = next_draft(run.first, run.tokens, &picks);
            }
        }
    }

    /// **One draft call** over `requests` (`(seat, position, anchor)`): up to `want` proposals each, the empty answer
    /// for a seat whose context does not stand at `position` (or that the pool cannot map). A request a draft run
    /// before it asked already answers is answered from it; the others run in passes of [`DRAFT_REQUESTS`] that also
    /// carry every other seat whose next draft its last verify named, kept for its own ask.
    pub(crate) fn draft(
        &mut self,
        requests: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let want = want.clamp(1, BLOCK - 1);
        let Some(drafter) = self.dflash.as_mut() else {
            return Err(refused("no drafter is attached to this Gemma 4 program"));
        };
        let mut answers = vec![Vec::new(); requests.len()];
        // a chained pass on the card has not appended its rows yet: no seat drafts beside it
        if !self.chained.is_empty() {
            return Ok(answers);
        }
        let mut asked: Vec<(usize, usize, u32)> = Vec::new();
        for (index, &(seat, position, anchor)) in requests.iter().enumerate() {
            if let Some(asking) = drafter.asking.get_mut(seat) {
                *asking = true;
            }
            match drafter.kept.get_mut(seat).and_then(Option::take) {
                Some(kept)
                    if kept.position == position
                        && kept.anchor == anchor
                        && kept.proposals.len() >= want =>
                {
                    answers[index] = kept.proposals[..want].to_vec();
                }
                _ => asked.push((seat, position, anchor)),
            }
        }
        // the asks first, then every seat whose next draft is named and not yet run
        let mut drafting: Vec<(usize, usize, u32)> = Vec::new();
        for (seat, position, anchor) in asked.iter().copied() {
            if !drafting.iter().any(|(held, ..)| *held == seat) && drafter.can_draft(seat, position)
            {
                drafting.push((seat, position, anchor));
            }
        }
        if !drafting.is_empty() {
            for seat in 0..drafter.expected.len() {
                if let Some((position, anchor)) = drafter.expected[seat]
                    && drafter.kept[seat].is_none()
                    && !drafting.iter().any(|(held, ..)| *held == seat)
                    && drafter.can_draft_ahead(seat, position)
                {
                    drafting.push((seat, position, anchor));
                }
            }
        }
        for pass in drafting.chunks(DRAFT_REQUESTS) {
            let picked = self.draft_pass(pass, want)?;
            let drafter = self
                .dflash
                .as_mut()
                .ok_or_else(|| refused("the drafter left its program"))?;
            for (&(seat, position, anchor), proposals) in pass.iter().zip(picked) {
                match requests
                    .iter()
                    .position(|(asking, at, _)| *asking == seat && *at == position)
                {
                    Some(index) => answers[index] = proposals,
                    None => {
                        drafter.kept[seat] = Some(Kept {
                            position,
                            anchor,
                            proposals,
                        });
                    }
                }
            }
        }
        Ok(answers)
    }

    /// **One draft pass** over `drafting` (`(seat, position, anchor)`, at most [`DRAFT_REQUESTS`], each seat's context
    /// standing at its position and its block mapped): `want` proposals each, in order.
    fn draft_pass(
        &mut self,
        drafting: &[(usize, usize, u32)],
        want: usize,
    ) -> io::Result<Vec<Vec<u32>>> {
        let drafter = self
            .dflash
            .as_ref()
            .ok_or_else(|| refused("no drafter is attached to this Gemma 4 program"))?;
        let mask = drafter.shape.mask_token;
        let hidden_rows = drafter.hidden.va();
        let (logits, words, picks) = (drafter.logits.va(), drafter.words.va(), drafter.picks.va());
        let hidden = self.figures.hidden;
        let vocabulary = self.figures.vocabulary;
        // the block's raw word rows, through the target's gather with no scale
        let mut tokens = Vec::with_capacity(drafting.len() * BLOCK);
        for (_, _, anchor) in drafting {
            tokens.push(*anchor);
            tokens.extend(std::iter::repeat_n(mask, BLOCK - 1));
        }
        if tokens.iter().any(|token| *token as usize >= vocabulary) {
            return Err(refused("a draft token past the word table"));
        }
        self.scratch
            .tokens
            .write(0, &super::words(&tokens, u32::to_le_bytes))?;
        let ids = self.scratch.tokens.va();
        if self.embedding.kind == Kind::Bf16 {
            self.dense(&Dispatch {
                program: Program::EmbedGatherBf16,
                barrier: true,
                workgroups: tokens.len() as u32,
                arguments: crate::kernels::qwen::embed_arguments(
                    hidden_rows,
                    self.weights.card + self.embedding.offset,
                    ids,
                    hidden,
                    self.embedding.row_bytes() as usize,
                ),
            })?;
        } else {
            let args = super::GatherArguments::new(
                hidden_rows,
                self.weights.card + self.embedding.offset,
                ids,
                &tokens,
                vocabulary as u64,
                hidden as u64,
                1.0,
            )
            .and_then(|args| {
                if self.embedding.interleaves() {
                    args.interleaved()
                } else {
                    Ok(args)
                }
            })
            .map_err(super::argument)?;
            self.push(
                super::Gemma4Kernel::Gather,
                args.workgroups(),
                &args.kernarg(),
            )?;
        }
        self.flush(None)?;
        let placed: Vec<(usize, usize)> = drafting
            .iter()
            .map(|(seat, position, _)| (*seat, *position))
            .collect();
        self.dflash
            .as_mut()
            .ok_or_else(|| refused("the drafter left its program"))?
            .layers_pass(&placed, want)?;
        // the proposal rows through the tied head, an argmax a row
        let read = drafting.len() * want;
        self.tile(hidden_rows, read, hidden)?;
        let embedding = self.embedding;
        self.product(embedding, logits, read)?;
        for row in 0..read {
            let (kernel, block) = super::dense_entry(&Dispatch {
                program: Program::F32ArgmaxPick,
                workgroups: 1,
                barrier: true,
                arguments: crate::kernels::qwen::argmax_pick_arguments(
                    words + (row * 4) as u64,
                    logits + (row * vocabulary * 4) as u64,
                    vocabulary,
                    picks + (row * SELECTION_RECORD_BYTES) as u64,
                ),
            })?;
            if row == 0 {
                self.push(kernel, 1, &block)?;
            } else {
                self.runner.push_beside(kernel, 1, &block)?;
            }
        }
        self.flush(None)?;
        let mut bytes = vec![0_u8; read * 4];
        self.dflash
            .as_ref()
            .ok_or_else(|| refused("the drafter left its program"))?
            .words
            .read(0, &mut bytes)?;
        let picked: Vec<u32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| u32::from_le_bytes(*word))
            .collect();
        Ok((0..drafting.len())
            .map(|slot| picked[slot * want..(slot + 1) * want].to_vec())
            .collect())
    }
}

/// **The steps since a seat's last draft ask, for a seat that never asked one** (a new seat, or one let go): a block,
/// so it chains from its first step. It stood at zero, which read every new seat as one that had just drafted: on the
/// 31B's pair at 32 clients a seat seated with nearly every prompt refused the whole round's chain for its first block
/// of steps, every round then ran unchained beside the prompts, and the gap between tokens reached 1.2 s at p99 (the
/// drafter's cell 137 to 181 tok/s against about 198 with no drafter,
/// `evidence/TF-P02-104/gemma4-31b-amd-group-drafter-under-load-20261208.md`).
pub(crate) const NEVER_ASKED: usize = BLOCK;

/// **[`Gemma4Drafter::chain_refusal`] over one seat's figures**: its context's end (`held`), the steps since its last
/// draft ask (`since_ask`) and its chained steps since its last ordinary one (`chained`), at `position` with `in_flight`
/// chained passes on the card.
pub(crate) const fn chain_refusal_of(
    held: Option<usize>,
    since_ask: usize,
    chained: usize,
    (position, in_flight): (usize, usize),
) -> Option<&'static str> {
    match held {
        Some(held) if held <= position && held + in_flight >= position => {}
        _ => return None,
    }
    if since_ask < BLOCK {
        return Some("a seat that drafts takes no chained step");
    }
    if chained >= BLOCK {
        return Some("a seat that can draft breaks its chain once a block");
    }
    None
}

#[cfg(test)]
mod tests {
    use super::{BLOCK, NEVER_ASKED, chain_refusal_of, next_draft};

    /// **A seat chains unless it asked a draft within the last block or has chained a block**, and a seat that never
    /// asked chains from its first step.
    ///
    /// **Mutation caught:** a new seat started as one that had just asked (every round's chain refused while seats
    /// arrive), the ask's block or the chain's block not read, or a seat whose context does not stand at the step
    /// refused.
    #[test]
    fn a_seat_that_never_asked_a_draft_chains() {
        // a new seat whose context stands at its step
        assert_eq!(chain_refusal_of(Some(100), NEVER_ASKED, 0, (100, 0)), None);
        // it asked a draft within the block: no chained step
        assert!(chain_refusal_of(Some(100), 0, 0, (100, 0)).is_some());
        assert!(chain_refusal_of(Some(100), BLOCK - 1, 0, (100, 0)).is_some());
        assert_eq!(chain_refusal_of(Some(100), BLOCK, 0, (100, 0)), None);
        // a block of chained steps breaks once
        assert!(chain_refusal_of(Some(100), NEVER_ASKED, BLOCK, (100, 0)).is_some());
        // no context, or one that does not stand at the step (behind it past the passes in flight, or ahead of it)
        assert_eq!(chain_refusal_of(None, 0, BLOCK, (100, 0)), None);
        assert_eq!(chain_refusal_of(Some(97), 0, BLOCK, (100, 2)), None);
        assert!(chain_refusal_of(Some(98), 0, 0, (100, 2)).is_some());
        assert_eq!(chain_refusal_of(Some(101), 0, BLOCK, (100, 0)), None);
    }

    /// **A verify run's next draft is where the host's greedy acceptance leaves the seat**: every proposal kept, none,
    /// and a run of the anchor alone.
    ///
    /// **Mutation caught:** the position not past the kept proposals, the anchor read from the proposals instead of
    /// the picks, or acceptance that goes on past the first rejected proposal.
    #[test]
    fn a_verify_runs_next_draft_follows_greedy_acceptance() {
        // anchor 7 at 100, proposals 1 2 3; the picks keep 1 and 2, reject 3 (the target picks 9 there)
        assert_eq!(
            next_draft(100, &[7, 1, 2, 3], &[1, 2, 9, 4]),
            Some((103, 9))
        );
        // every proposal kept: the next anchor is the bonus pick
        assert_eq!(next_draft(100, &[7, 1, 2], &[1, 2, 5]), Some((103, 5)));
        // the first proposal rejected, a later one that happens to match kept by none
        assert_eq!(next_draft(10, &[7, 1, 2], &[8, 2, 5]), Some((11, 8)));
        // the anchor alone (a seat whose draft was empty)
        assert_eq!(next_draft(0, &[7], &[4]), Some((1, 4)));
        assert_eq!(next_draft(0, &[7, 1], &[4]), None);
    }
}
