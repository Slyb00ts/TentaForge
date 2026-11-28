// =============================================================================
// File: w4a8.rs
// Description: The W4A8 int8 expert product's gfx1201 programs (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a) on their own runner: the Q8B32 quantizer, an expert table's gate-and-up and down products, the combine and the census SiLU, their argument blocks and the expert table's layout; the card tests and the micro-benchmark dispatch them, and the Flash-Next engine slice will add them to `Program`.
// Example: let mut runner = W4a8Runner::open()?; runner.submit(&[W4a8Dispatch::gate_up(&arguments, slots, intermediate)])?;
// =============================================================================

//! **Not serving yet.** These programs are the expert product the Flash-Next engine (TF-P02-138 F3)
//! will dispatch; until that slice adds them to [`super::program::Program`] (and its code buffer
//! and placement figures), they are loaded here alone, so no serving composition, ledger or plan
//! changes. Every program is held bit for bit to `tenta-w4a8`'s definition by
//! `kernels::w4a8_device_tests` on the card and by `kernel-forge`'s interpreter tests off it.
//!
//! **The layouts the programs read** (the kernel-forge module `kernels::w4a8` is their source):
//!
//! - an **expert table**: [`SLOT_BYTES`] a slot, the unit's address (`u64`; the gate-and-up plane
//!   at its start, the down plane `plane_bytes(2I, H)` further), the slot's first pair and its row
//!   count; a slot's rows are the pairs `first .. first + count`;
//! - a **row list** (`u32` a pair, [`ROWS_PER_PASS`] more entries readable past the last pair): the
//!   activation row each pair reads;
//! - **activations** `Q8B32(x)`: row `r`'s codes at `r · H` bytes and its scales at `r · H/32`
//!   words; `a`'s codes and scales by pair at `p · I` and `p · I/32`; `y` by pair at `p · H` words;
//! - the matrix-unit products' **operand layout** ([`W4a8Dispatch::tile_x`]): pairs in tiles of
//!   [`TILE_PAIRS`]; pair `p` (tile `t`, token `n = 16 tt + row`) block `b`'s codes `16 s + 8 h ..`
//!   at byte `((t B + b) 32 + 16 h + row) 64 + 16 tt + 8 s`, its scale at word
//!   `((t B + b) 16 + row) 4 + tt`; a matrix-unit slot starts at a multiple of the pass width;
//! - **routes** of the combine: sixteen words a row, the count and up to fifteen pairs in ascending
//!   expert order, and beside them sixteen words, the shared gate `G` and the pairs' weights.

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::{Emitter, NativeModule};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;
use std::io;
use std::time::{Duration, Instant};

/// Bytes of one expert-table entry (kernel-forge `kernels::w4a8::SLOT_BYTES`).
pub const SLOT_BYTES: usize = 16;
/// Rows one pass of a product carries (kernel-forge `ROWS_PER_PASS`); the row list is read in
/// whole passes, so it holds this many entries past its last pair.
pub const ROWS_PER_PASS: usize = 16;
/// Threads of a product workgroup: one wave a canonical piece.
pub const PRODUCT_THREADS: usize = 256;
/// Threads of the quantizer, the combine and the SiLU program.
pub const ELEMENT_THREADS: usize = 256;
/// Threads of a matrix-unit gate-and-up workgroup: a wave a sixteen-row tile of the a-block.
pub const GATE_UP_WMMA_THREADS: usize = 128;
/// Threads of a matrix-unit down workgroup: eight row tiles of sixteen.
pub const DOWN_WMMA_THREADS: usize = 256;
/// Local memory of the gate-and-up program (kernel-forge `GATE_UP_GROUP_SEGMENT`).
pub const W4A8_GATE_UP_GROUP_SEGMENT: u32 = 32_768;
/// Local memory of the down program (kernel-forge `DOWN_GROUP_SEGMENT`).
pub const W4A8_DOWN_GROUP_SEGMENT: u32 = 16_384;
/// The pairs one combined row may name.
pub const COMBINE_SLOTS: usize = 15;
/// Bytes of the largest argument block (the matrix-unit products' 80).
pub const ARGUMENT_BYTES: usize = 80;
/// The argument arena's stride: a block a dispatch, aligned as the packet requires.
const ARGUMENT_STRIDE: usize = 128;
/// Tokens one pass of a one-tile matrix-unit product carries (kernel-forge `WMMA16_TOKENS`); a slot
/// of those products starts at a multiple of it.
pub const WMMA16_TOKENS: usize = 16;
/// Tokens one pass of a matrix-unit product carries (kernel-forge `WMMA_TOKENS`).
pub const WMMA_TOKENS: usize = 64;
/// Local memory of the matrix-unit gate-and-up program (kernel-forge
/// `GATE_UP_WMMA_GROUP_SEGMENT`): each wave's stashed tree node, the up rows' outputs and `a`.
pub const W4A8_GATE_UP_WMMA_GROUP_SEGMENT: u32 = 16_384;
/// Local memory of the matrix-unit down program (kernel-forge `DOWN_WMMA_GROUP_SEGMENT`): each
/// wave's stashed tree node.
pub const W4A8_DOWN_WMMA_GROUP_SEGMENT: u32 = 32_768;
/// Pairs a tile of the matrix-unit operand layout holds (kernel-forge `TILE_PAIRS`): a slot of the
/// matrix-unit products starts at a multiple of it, and the layout holds whole tiles.
pub const TILE_PAIRS: usize = 64;
/// Dispatches one submission carries (the argument arena's blocks).
pub const MAX_DISPATCHES: usize = 1_024;
/// Bytes a loaded program's image takes in the code buffer.
const CODE_STRIDE: u64 = 65_536;

/// One of the eight programs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W4a8Program {
    /// `Q8B32` of contiguous rows, one lane a block.
    Quantize,
    /// An expert table's gate-and-up product, the gated SiLU and `Q8B32(a)`.
    GateUp,
    /// An expert table's down product (or the plain product of a plane).
    Down,
    /// The combine of each row's expert outputs and its shared expert.
    Combine,
    /// The SiLU of an array (the census of the gate-and-up program's SiLU).
    Silu,
    /// [`Self::GateUp`] with its block integers on the matrix unit (prefill shapes), the same bits.
    GateUpWmma,
    /// [`Self::Down`] with its block integers on the matrix unit (prefill shapes), the same bits.
    DownWmma,
    /// The matrix-unit products' operand layout of each pair's `Q8B32(x)`.
    TileX,
    /// [`Self::GateUpWmma`] over passes of one token tile (16 pairs): decode shapes, the same bits.
    GateUpWmma16,
    /// [`Self::DownWmma`] over passes of one token tile: decode shapes, the same bits.
    DownWmma16,
}

impl W4a8Program {
    /// Every program, in the order of the code buffer.
    pub const ALL: [W4a8Program; 10] = [
        W4a8Program::Quantize,
        W4a8Program::GateUp,
        W4a8Program::Down,
        W4a8Program::Combine,
        W4a8Program::Silu,
        W4a8Program::GateUpWmma,
        W4a8Program::DownWmma,
        W4a8Program::TileX,
        W4a8Program::GateUpWmma16,
        W4a8Program::DownWmma16,
    ];

    pub(crate) const fn index(self) -> usize {
        match self {
            W4a8Program::Quantize => 0,
            W4a8Program::GateUp => 1,
            W4a8Program::Down => 2,
            W4a8Program::Combine => 3,
            W4a8Program::Silu => 4,
            W4a8Program::GateUpWmma => 5,
            W4a8Program::DownWmma => 6,
            W4a8Program::TileX => 7,
            W4a8Program::GateUpWmma16 => 8,
            W4a8Program::DownWmma16 => 9,
        }
    }

    pub(crate) fn module(self) -> Result<NativeModule, crate::emitter::EmitterError> {
        let emitter = Emitter::gfx1201();
        match self {
            W4a8Program::Quantize => emitter.emit_w4a8_quantize(),
            W4a8Program::GateUp => emitter.emit_w4a8_gate_up(),
            W4a8Program::Down => emitter.emit_w4a8_down(),
            W4a8Program::Combine => emitter.emit_w4a8_combine(),
            W4a8Program::Silu => emitter.emit_w4a8_silu(),
            W4a8Program::GateUpWmma => emitter.emit_w4a8_gate_up_wmma(),
            W4a8Program::DownWmma => emitter.emit_w4a8_down_wmma(),
            W4a8Program::TileX => emitter.emit_w4a8_tile_x(),
            W4a8Program::GateUpWmma16 => emitter.emit_w4a8_gate_up_wmma16(),
            W4a8Program::DownWmma16 => emitter.emit_w4a8_down_wmma16(),
        }
    }

    /// Threads of one workgroup.
    #[must_use]
    pub const fn threads(self) -> u16 {
        match self {
            W4a8Program::GateUp | W4a8Program::Down => PRODUCT_THREADS as u16,
            W4a8Program::GateUpWmma | W4a8Program::GateUpWmma16 => GATE_UP_WMMA_THREADS as u16,
            W4a8Program::DownWmma | W4a8Program::DownWmma16 => DOWN_WMMA_THREADS as u16,
            _ => ELEMENT_THREADS as u16,
        }
    }
}

/// One dispatch: a program, its workgroups and its argument block.
#[derive(Clone, Copy, Debug)]
pub struct W4a8Dispatch {
    /// The program.
    pub program: W4a8Program,
    /// Workgroups.
    pub workgroups: u32,
    /// The argument block.
    pub arguments: [u8; ARGUMENT_BYTES],
    /// Local memory a workgroup takes.
    pub group_segment: u32,
}

/// The vector products' local memory for slots of at most `rows` rows: whole groups of four rows
/// of the pass's piece sums.
fn pass_segment(full: u32, rows: u32) -> u32 {
    let held = rows.clamp(1, ROWS_PER_PASS as u32).div_ceil(4) * 4;
    full / ROWS_PER_PASS as u32 * held
}

/// `floor((2^32 - 1) / divisor)`, the high-product divisor the programs split a workgroup
/// identifier by (one correction step after it).
#[must_use]
pub const fn split_magic(divisor: u32) -> u32 {
    u32::MAX / divisor
}

/// The bytes of a plane of `rows × columns` in the `mxfp4-unit-r16` layout (an expert unit's down
/// plane starts `plane_bytes(2I, H)` past its address).
#[must_use]
pub const fn plane_bytes(rows: usize, columns: usize) -> usize {
    rows.div_ceil(16) * (columns / 32) * 272
}

fn put(block: &mut [u8; ARGUMENT_BYTES], at: usize, bytes: &[u8]) {
    block[at..at + bytes.len()].copy_from_slice(bytes);
}

/// One expert-table entry.
#[must_use]
pub fn slot_entry(unit: u64, first: u32, count: u32) -> [u8; SLOT_BYTES] {
    let mut entry = [0; SLOT_BYTES];
    entry[..8].copy_from_slice(&unit.to_le_bytes());
    entry[8..12].copy_from_slice(&first.to_le_bytes());
    entry[12..].copy_from_slice(&count.to_le_bytes());
    entry
}

impl W4a8Dispatch {
    /// `Q8B32` of `blocks` blocks of contiguous binary32 values.
    #[must_use]
    pub fn quantize(values: u64, codes: u64, scales: u64, blocks: u32) -> Self {
        let mut arguments = [0; ARGUMENT_BYTES];
        put(&mut arguments, 0, &values.to_le_bytes());
        put(&mut arguments, 8, &codes.to_le_bytes());
        put(&mut arguments, 16, &scales.to_le_bytes());
        put(&mut arguments, 24, &blocks.to_le_bytes());
        Self {
            group_segment: 0,
            program: W4a8Program::Quantize,
            workgroups: blocks.div_ceil(ELEMENT_THREADS as u32).max(1),
            arguments,
        }
    }

    /// The gate-and-up product of `slots` expert slots of widths `hidden` and `intermediate`
    /// (a multiple of 32), no slot holding more than `rows` rows: `x` the activations' codes and
    /// scales by row, `a` the output by pair.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn gate_up(
        table: u64,
        row_list: u64,
        x_codes: u64,
        x_scales: u64,
        a_codes: u64,
        a_scales: u64,
        hidden: u32,
        intermediate: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let blocks = intermediate / 32;
        let mut arguments = [0; ARGUMENT_BYTES];
        for (at, word) in [table, row_list, x_codes, x_scales, a_codes, a_scales]
            .into_iter()
            .enumerate()
        {
            put(&mut arguments, 8 * at, &word.to_le_bytes());
        }
        put(&mut arguments, 0x30, &hidden.to_le_bytes());
        put(&mut arguments, 0x34, &intermediate.to_le_bytes());
        put(&mut arguments, 0x38, &blocks.to_le_bytes());
        put(&mut arguments, 0x3c, &split_magic(blocks).to_le_bytes());
        Self {
            program: W4a8Program::GateUp,
            workgroups: slots * blocks,
            arguments,
            group_segment: pass_segment(W4A8_GATE_UP_GROUP_SEGMENT, rows),
        }
    }

    /// The down product (`out_rows` output rows, a contraction of `columns`) of `slots` slots of at
    /// most `rows` rows each, each slot's plane `plane_offset` bytes past its unit's address (zero
    /// for a plain plane).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn down(
        table: u64,
        plane_offset: u64,
        a_codes: u64,
        a_scales: u64,
        y: u64,
        out_rows: u32,
        columns: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let groups = out_rows.div_ceil(32);
        let mut arguments = [0; ARGUMENT_BYTES];
        for (at, word) in [table, plane_offset, a_codes, a_scales, y]
            .into_iter()
            .enumerate()
        {
            put(&mut arguments, 8 * at, &word.to_le_bytes());
        }
        put(&mut arguments, 0x30, &out_rows.to_le_bytes());
        put(&mut arguments, 0x34, &columns.to_le_bytes());
        put(&mut arguments, 0x38, &groups.to_le_bytes());
        put(&mut arguments, 0x3c, &split_magic(groups).to_le_bytes());
        Self {
            program: W4a8Program::Down,
            workgroups: slots * groups,
            arguments,
            group_segment: pass_segment(W4A8_DOWN_GROUP_SEGMENT, rows),
        }
    }

    /// The combine of `rows` rows of width `hidden`; `shared` zero when no shared expert is added.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn combine(
        out: u64,
        y: u64,
        routes: u64,
        weights: u64,
        shared: u64,
        hidden: u32,
        rows: u32,
    ) -> Self {
        let groups = hidden.div_ceil(ELEMENT_THREADS as u32);
        let mut arguments = [0; ARGUMENT_BYTES];
        for (at, word) in [out, y, routes, weights, shared].into_iter().enumerate() {
            put(&mut arguments, 8 * at, &word.to_le_bytes());
        }
        put(&mut arguments, 0x28, &hidden.to_le_bytes());
        put(&mut arguments, 0x2c, &groups.to_le_bytes());
        put(&mut arguments, 0x30, &split_magic(groups).to_le_bytes());
        Self {
            group_segment: 0,
            program: W4a8Program::Combine,
            workgroups: rows * groups,
            arguments,
        }
    }

    /// [`Self::gate_up`] on the matrix unit: the slots' rows in passes of [`WMMA_TOKENS`], `rows`
    /// the most any slot holds, every slot's first pair a multiple of [`TILE_PAIRS`]; `x` and `a`
    /// in the operand layout ([`Self::tile_x`]).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn gate_up_wmma(
        table: u64,
        x_codes: u64,
        x_scales: u64,
        a_codes: u64,
        a_scales: u64,
        hidden: u32,
        intermediate: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let mut dispatch = Self::gate_up(
            table,
            0,
            x_codes,
            x_scales,
            a_codes,
            a_scales,
            hidden,
            intermediate,
            slots,
            rows,
        );
        let groups = (intermediate / 32) * rows.div_ceil(WMMA_TOKENS as u32).max(1);
        put(&mut dispatch.arguments, 0x40, &groups.to_le_bytes());
        put(
            &mut dispatch.arguments,
            0x44,
            &split_magic(groups).to_le_bytes(),
        );
        dispatch.program = W4a8Program::GateUpWmma;
        dispatch.group_segment = W4A8_GATE_UP_WMMA_GROUP_SEGMENT;
        dispatch.workgroups = slots * groups;
        dispatch
    }

    /// [`Self::down`] on the matrix unit: 128 output rows a workgroup, the slots' rows in passes of
    /// [`WMMA_TOKENS`], `rows` the most any slot holds.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn down_wmma(
        table: u64,
        plane_offset: u64,
        a_codes: u64,
        a_scales: u64,
        y: u64,
        out_rows: u32,
        columns: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let mut dispatch = Self::down(
            table,
            plane_offset,
            a_codes,
            a_scales,
            y,
            out_rows,
            columns,
            slots,
            rows,
        );
        let row_blocks = out_rows.div_ceil(128);
        put(&mut dispatch.arguments, 0x38, &row_blocks.to_le_bytes());
        put(
            &mut dispatch.arguments,
            0x3c,
            &split_magic(row_blocks).to_le_bytes(),
        );
        let groups = row_blocks * rows.div_ceil(WMMA_TOKENS as u32).max(1);
        put(&mut dispatch.arguments, 0x40, &groups.to_le_bytes());
        put(
            &mut dispatch.arguments,
            0x44,
            &split_magic(groups).to_le_bytes(),
        );
        dispatch.program = W4a8Program::DownWmma;
        dispatch.group_segment = W4A8_DOWN_WMMA_GROUP_SEGMENT;
        dispatch.workgroups = slots * groups;
        dispatch
    }

    /// The operand layout of `pairs` pairs (a multiple of [`TILE_PAIRS`]; the row list names a
    /// valid row for each): pair `p`'s row `rows[p]` of `Q8B32` codes and scales of width `width`.
    #[must_use]
    pub fn tile_x(
        row_list: u64,
        x_codes: u64,
        x_scales: u64,
        layout_codes: u64,
        layout_scales: u64,
        width: u32,
        pairs: u32,
    ) -> Self {
        let blocks = width / 32;
        let threads = pairs * blocks;
        let mut arguments = [0; ARGUMENT_BYTES];
        for (at, word) in [row_list, x_codes, x_scales, layout_codes, layout_scales]
            .into_iter()
            .enumerate()
        {
            put(&mut arguments, 8 * at, &word.to_le_bytes());
        }
        put(&mut arguments, 0x28, &width.to_le_bytes());
        put(&mut arguments, 0x2c, &blocks.to_le_bytes());
        put(&mut arguments, 0x30, &split_magic(blocks).to_le_bytes());
        put(&mut arguments, 0x34, &threads.to_le_bytes());
        Self {
            group_segment: 0,
            program: W4a8Program::TileX,
            workgroups: threads.div_ceil(ELEMENT_THREADS as u32).max(1),
            arguments,
        }
    }

    /// [`Self::gate_up_wmma`] over passes of [`WMMA16_TOKENS`] pairs, every slot's first pair a
    /// multiple of it: the decode shapes on the matrix unit, the vector program's bits.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn gate_up_wmma16(
        table: u64,
        x_codes: u64,
        x_scales: u64,
        a_codes: u64,
        a_scales: u64,
        hidden: u32,
        intermediate: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let mut dispatch = Self::gate_up_wmma(
            table,
            x_codes,
            x_scales,
            a_codes,
            a_scales,
            hidden,
            intermediate,
            slots,
            rows,
        );
        let groups = (intermediate / 32) * rows.div_ceil(WMMA16_TOKENS as u32).max(1);
        put(&mut dispatch.arguments, 0x40, &groups.to_le_bytes());
        put(
            &mut dispatch.arguments,
            0x44,
            &split_magic(groups).to_le_bytes(),
        );
        dispatch.program = W4a8Program::GateUpWmma16;
        dispatch.workgroups = slots * groups;
        dispatch
    }

    /// [`Self::down_wmma`] over passes of [`WMMA16_TOKENS`] pairs.
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn down_wmma16(
        table: u64,
        plane_offset: u64,
        a_codes: u64,
        a_scales: u64,
        y: u64,
        out_rows: u32,
        columns: u32,
        slots: u32,
        rows: u32,
    ) -> Self {
        let mut dispatch = Self::down_wmma(
            table,
            plane_offset,
            a_codes,
            a_scales,
            y,
            out_rows,
            columns,
            slots,
            rows,
        );
        let groups = out_rows.div_ceil(128) * rows.div_ceil(WMMA16_TOKENS as u32).max(1);
        put(&mut dispatch.arguments, 0x40, &groups.to_le_bytes());
        put(
            &mut dispatch.arguments,
            0x44,
            &split_magic(groups).to_le_bytes(),
        );
        dispatch.program = W4a8Program::DownWmma16;
        dispatch.workgroups = slots * groups;
        dispatch
    }

    /// The SiLU of `count` values.
    #[must_use]
    pub fn silu(out: u64, values: u64, count: u32) -> Self {
        let mut arguments = [0; ARGUMENT_BYTES];
        put(&mut arguments, 0, &out.to_le_bytes());
        put(&mut arguments, 8, &values.to_le_bytes());
        put(&mut arguments, 16, &count.to_le_bytes());
        Self {
            group_segment: 0,
            program: W4a8Program::Silu,
            workgroups: count.div_ceil(ELEMENT_THREADS as u32).max(1),
            arguments,
        }
    }
}

/// **The eight programs on one queue of one card.**
pub struct W4a8Runner {
    context: NativeContext,
    queue: NativeQueue,
    signal: CompletionSignal,
    #[allow(dead_code)]
    code: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptors: [u64; 10],
}

impl W4a8Runner {
    /// Opens the selected card and loads the eight programs.
    ///
    /// # Errors
    ///
    /// A card that does not open, a program that does not emit or validate, or memory refused.
    pub fn open() -> io::Result<Self> {
        let context = NativeContext::open_primary()?;
        let mut code = MemoryBuffer::allocate(
            &context,
            CODE_STRIDE * W4a8Program::ALL.len() as u64,
            MemoryKind::DeviceCode,
        )?;
        code.zero()?;
        let mut descriptors = [0_u64; W4a8Program::ALL.len()];
        for program in W4a8Program::ALL {
            let module = program
                .module()
                .map_err(|error| io::Error::other(format!("{program:?}: {error:?}")))?;
            module
                .validate()
                .map_err(|error| io::Error::other(format!("{program:?}: {error:?}")))?;
            let at = CODE_STRIDE * program.index() as u64;
            code.write(at as usize, &module.image)?;
            descriptors[program.index()] = code.va() + at + module.descriptor_offset;
        }
        let mut kernargs = MemoryBuffer::allocate(
            &context,
            (MAX_DISPATCHES * ARGUMENT_STRIDE) as u64,
            MemoryKind::HostData,
        )?;
        kernargs.zero()?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        Ok(Self {
            context,
            queue,
            signal,
            code,
            kernargs,
            descriptors,
        })
    }

    /// Device memory of `bytes` (at least a page), zeroed.
    ///
    /// # Errors
    ///
    /// Memory refused.
    pub fn allocate_device(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let mut buffer =
            MemoryBuffer::allocate(&self.context, bytes.max(4_096), MemoryKind::DeviceData)?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Host memory the card reads over the bus (the host-reading product's operand), zeroed.
    ///
    /// # Errors
    ///
    /// Memory refused.
    pub fn allocate_host(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let mut buffer =
            MemoryBuffer::allocate(&self.context, bytes.max(4_096), MemoryKind::HostData)?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Runs `plan` in order, each dispatch after the one before it has finished, and waits: the
    /// wall time from the first packet's publication to the completion.
    ///
    /// # Errors
    ///
    /// An empty or oversized plan, an invalid packet, or a queue that fails or times out.
    pub fn submit(&mut self, plan: &[W4a8Dispatch]) -> io::Result<Duration> {
        if plan.is_empty() || plan.len() > MAX_DISPATCHES {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("a W4A8 plan of {} dispatches", plan.len()),
            ));
        }
        for (at, dispatch) in plan.iter().enumerate() {
            self.kernargs
                .write(at * ARGUMENT_STRIDE, &dispatch.arguments)?;
        }
        self.signal.arm()?;
        let started = Instant::now();
        let mut submitted = 0;
        for (at, dispatch) in plan.iter().enumerate() {
            let last = at + 1 == plan.len();
            let threads = dispatch.program.threads();
            let mut packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptors[dispatch.program.index()],
                self.kernargs.va() + (at * ARGUMENT_STRIDE) as u64,
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("a W4A8 packet: {error:?}")))?
            .with_fence_scopes(
                if at == 0 {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
                if last {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                },
            );
            packet.group_segment_size = dispatch.group_segment;
            submitted = self.queue.publish_deferred(packet)?;
        }
        self.queue.commit_deferred(submitted)?;
        self.queue
            .wait_completion(&self.signal, submitted, Duration::from_secs(60))?;
        Ok(started.elapsed())
    }
}
