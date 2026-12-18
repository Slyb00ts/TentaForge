// =============================================================================
// File: stream.rs
// Description: The Flash-Next stream engine's dispatch road on one card (schedule class 5, ADR-0068, TF-P02-138 F3b): its own code buffer of the stream programs, the W4A8 programs and the recurrence's convolution and delta rule, a queue and completion signal, a host-memory argument arena, and the typed argument block of every program with the geometry it is dispatched with.
// Example: let mut runner = StreamRunner::open(context)?; runner.publish(&plan)?; runner.wait()?;
// =============================================================================

//! **One plan a segment.** The engine cuts a pass into segments at the points the host must act
//! (the router's choice, the pair's exchange) and publishes each segment's dispatches as one
//! submission per card: every packet keeps its barrier (each reads what the one before wrote), the
//! first acquires and the last releases at system scope, and only the last signals. The two cards'
//! segments are published before either is waited for, so they run at once.
//!
//! **What runs here** (ADR-0068 §14, slice F3b): the six programs of `kernel-forge`'s `stream`
//! module, the seven W4A8 programs of [`super::w4a8`] (the expert and dense MXFP4 products), and
//! the mixed engine's `conv_causal` and `delta_rule` for Gated DeltaNet, each with its own argument
//! block below. Nothing here is in [`super::program::Program`]: the class-5 engine loads its own
//! code, so no other engine's code buffer, plan or ledger moves.

#[cfg(all(test, feature = "amd"))]
mod device_tests;
pub mod engine;
pub mod route;

use std::io;
use std::time::Duration;

use crate::aql::{FenceScope, KernelDispatchPacket};
use crate::emitter::{Emitter, NativeModule};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::queue::{CompletionSignal, NativeQueue};
use crate::submit::NativeContext;

use super::program::Program;
use super::w4a8::{self, W4a8Dispatch, W4a8Program};

/// Threads of the stream programs (`kernel-forge` `stream::THREADS`).
pub const STREAM_THREADS: usize = 256;
/// Output rows one product workgroup answers (`stream::STREAM_PRODUCT_ROWS`).
pub const STREAM_PRODUCT_ROWS: usize = 8;
/// Tokens one product workgroup carries (`stream::STREAM_PRODUCT_TOKENS`).
pub const STREAM_PRODUCT_TOKENS: usize = 16;
/// The contraction a product step covers (`stream::STREAM_PRODUCT_STEP`): a product's `K` is a multiple.
pub const STREAM_PRODUCT_STEP: usize = 256;
/// Local memory of the product (`stream::STREAM_PRODUCT_SEGMENT`).
pub const STREAM_PRODUCT_SEGMENT: u32 = 4_096;
/// Local memory of the norm and the n-gram gate (`stream::STREAM_NORM_SEGMENT`).
pub const STREAM_NORM_SEGMENT: u32 = 1_088;
/// The widest group a norm takes: sixteen elements a thread held in registers (`stream::NORM_MOST_GROUP`).
pub const STREAM_NORM_MOST_GROUP: usize = 4_096;
/// Local memory of the attention (`stream::STREAM_ATTENTION_SEGMENT`).
pub const STREAM_ATTENTION_SEGMENT: u32 = 49_152;
/// The most query heads one key/value head serves in the attention (`stream::ATTENTION_GROUP_MOST`).
pub const STREAM_ATTENTION_GROUP_MOST: usize = 16;
/// The attention's head width (`stream::STREAM_ATTENTION_HEAD`).
pub const STREAM_ATTENTION_HEAD: usize = 256;
/// Halves of one cache position (`stream::STREAM_CACHE_POSITION`): two key heads, then two value heads.
pub const STREAM_CACHE_POSITION: usize = 1_024;
/// Rows of the n-gram convolution's history (`stream::STREAM_PLE_HISTORY`): four taps at a dilation of three. Written
/// as a plain number so `kernel-forge` pairs it with its program; held to the shared crate's one rule below.
pub const STREAM_PLE_HISTORY: usize = 9;
const _: () = assert!(
    STREAM_PLE_HISTORY
        == tenta_ngram::PleConvolution {
            kernel: 4,
            dilation: 3,
        }
        .history_rows()
);

/// The elementwise family's operations (`kernel-forge` `stream::OP_*`).
pub const STREAM_OP_SILU: u32 = 0;
pub const STREAM_OP_MIX: u32 = 1;
pub const STREAM_OP_WRITE: u32 = 2;
pub const STREAM_OP_WRITE_EXCHANGE: u32 = 3;
pub const STREAM_OP_SIGMOID_GATE: u32 = 4;
pub const STREAM_OP_BROADCAST: u32 = 5;
pub const STREAM_OP_ROTARY: u32 = 6;
pub const STREAM_OP_KV_APPEND: u32 = 7;
pub const STREAM_OP_ADD: u32 = 8;
pub const STREAM_OP_WRITE_EXCHANGE_F32: u32 = 9;
/// `out = a`, every bit (kernel-forge `OP_COPY`).
pub const STREAM_OP_COPY: u32 = 10;
/// The gated addition, `out = c + a · sigmoid(b[...])`: [`STREAM_OP_SIGMOID_GATE`] and [`STREAM_OP_ADD`] in one launch,
/// the same bits.
pub const STREAM_OP_GATE_ADD: u32 = 11;
/// `out = silu(Σ a) · Σ c`, the slices of both cut contractions summed in ascending order: the `f32` rows, or a single
/// row's half form where [`StreamDispatch::with_flat_half`] names it (kernel-forge `OP_SILU_MUL`).
pub const STREAM_OP_SILU_MUL: u32 = 12;
/// **The read's mean over the stream itself** (kernel-forge `OP_MIX_STREAM`): [`STREAM_OP_MIX`]'s bits, the normed rows
/// recomputed as `(x · r) · w` from the stream (`c`), the scales a norm stored ([`StreamDispatch::with_scales`], `b`,
/// stride the groups a row) and the norm's gains ([`StreamDispatch::with_gains`]), `p0` the elements between two
/// branches' gains.
pub const STREAM_OP_MIX_STREAM: u32 = 13;

/// Bytes a dispatch's argument block is given in the arena.
const KERNARG_SLOT: usize = 256;
/// Dispatches one submission may carry.
pub const STREAM_MAX_DISPATCHES: usize = 2_048;
/// Bytes a program's image takes in the code buffer.
const CODE_STRIDE: u64 = 65_536;
/// How long one submission may run before it is reported lost.
const DEADLINE: Duration = Duration::from_secs(300);

/// Every program the class-5 engine dispatches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamProgram {
    Product,
    Norm,
    Ops,
    PleGate,
    PleConv,
    Attention,
    W4a8(W4a8Program),
    ConvCausal,
    DeltaRule,
    /// The mixed engine's device stamp (`--diagnostics gpu-stamps`, `kernels::stamp`): the 100 MHz
    /// real-time counter stored behind every dispatch before it.
    Stamp,
}

impl StreamProgram {
    /// Every program, in the order of the code buffer: the six stream programs, every W4A8 program
    /// in its own order, `conv_causal` and `delta_rule`.
    pub const ALL: [StreamProgram; 9 + W4a8Program::ALL.len()] = {
        let mut all = [StreamProgram::Product; 9 + W4a8Program::ALL.len()];
        let head = [
            StreamProgram::Product,
            StreamProgram::Norm,
            StreamProgram::Ops,
            StreamProgram::PleGate,
            StreamProgram::PleConv,
            StreamProgram::Attention,
        ];
        let mut at = 0;
        while at < head.len() {
            all[at] = head[at];
            at += 1;
        }
        let mut w4a8 = 0;
        while w4a8 < W4a8Program::ALL.len() {
            all[head.len() + w4a8] = StreamProgram::W4a8(W4a8Program::ALL[w4a8]);
            w4a8 += 1;
        }
        all[head.len() + W4a8Program::ALL.len()] = StreamProgram::ConvCausal;
        all[head.len() + W4a8Program::ALL.len() + 1] = StreamProgram::DeltaRule;
        all[head.len() + W4a8Program::ALL.len() + 2] = StreamProgram::Stamp;
        all
    };

    /// The program's place in [`Self::ALL`] and the code buffer.
    const fn index(self) -> usize {
        match self {
            Self::Product => 0,
            Self::Norm => 1,
            Self::Ops => 2,
            Self::PleGate => 3,
            Self::PleConv => 4,
            Self::Attention => 5,
            Self::W4a8(program) => 6 + program.index(),
            Self::ConvCausal => 6 + W4a8Program::ALL.len(),
            Self::DeltaRule => 7 + W4a8Program::ALL.len(),
            Self::Stamp => 8 + W4a8Program::ALL.len(),
        }
    }

    /// The program's name in the device stamps' labels.
    #[must_use]
    pub fn name(self) -> String {
        match self {
            Self::W4a8(program) => format!("{program:?}"),
            other => format!("{other:?}"),
        }
    }

    fn module(self) -> Result<NativeModule, crate::emitter::EmitterError> {
        let emitter = Emitter::gfx1201();
        match self {
            Self::Product => emitter.emit_stream_product_bf16(),
            Self::Norm => emitter.emit_stream_norm(),
            Self::Ops => emitter.emit_stream_ops(),
            Self::PleGate => emitter.emit_stream_ple_gate(),
            Self::PleConv => emitter.emit_stream_ple_conv(),
            Self::Attention => emitter.emit_stream_attention(),
            Self::W4a8(program) => program.module(),
            Self::ConvCausal => Program::ConvCausal.build(emitter),
            Self::DeltaRule => Program::DeltaRule.build(emitter),
            Self::Stamp => Program::Stamp.build(emitter),
        }
    }

    /// Threads of one workgroup.
    #[must_use]
    pub const fn threads(self) -> u16 {
        match self {
            Self::W4a8(program) => program.threads(),
            Self::ConvCausal => Program::ConvCausal.threads(),
            Self::DeltaRule => Program::DeltaRule.threads(),
            Self::Stamp => Program::Stamp.threads(),
            _ => STREAM_THREADS as u16,
        }
    }

    /// Local memory a workgroup declares, where the program fixes it.
    #[must_use]
    pub const fn group_segment(self) -> u32 {
        match self {
            Self::Product => STREAM_PRODUCT_SEGMENT,
            Self::Norm | Self::PleGate => STREAM_NORM_SEGMENT,
            Self::Attention => STREAM_ATTENTION_SEGMENT,
            Self::ConvCausal => Program::ConvCausal.group_segment(),
            Self::DeltaRule => Program::DeltaRule.group_segment(),
            _ => 0,
        }
    }
}

/// One dispatch: a program, its workgroups, its argument words and its local memory, and the stage
/// of the layer it belongs to (the device stamps' label; empty where none was named).
#[derive(Clone, Debug)]
pub struct StreamDispatch {
    pub program: StreamProgram,
    pub workgroups: u32,
    pub arguments: Vec<(usize, u64)>,
    pub group_segment: u32,
    pub stage: &'static str,
}

/// **A stream write a norm runs before itself** (`kernel-forge`'s `NORM_WRITE_ARGUMENT`, `0x50`): `R_g = R_g +
/// 2 sigmoid(v_g) · y` for each group `g` of the norm's input, a branch, `v_g` the inputs' column `first + g` summed over
/// `slices` planes `slice_stride` elements apart, as [`STREAM_OP_WRITE`] computes it, bit for bit.
#[derive(Clone, Copy, Debug)]
pub struct FusedWrite {
    pub y: Operand,
    pub inputs: Operand,
    pub first: u32,
    pub slices: u32,
    pub slice_stride: u32,
    /// The planes `y` is summed over in ascending order (one: `y` whole) and the elements between two.
    pub y_slices: u32,
    pub y_slice_stride: u32,
    /// **A pair's received partial of `y`** (the pair scaling series of 2026-12-12), `None` for none: its address,
    /// its forms (`kernel-forge`'s `stream::NORM_FOLD_ARGUMENT`: bit 0 this card's own `y` rounded to BF16, bit 1 the
    /// received stored as BF16) and the real rows the exchange carried. The write adds `0 + (y + received)`, the
    /// operands and the order of the all-reduce that summed the two into a cleared row.
    pub received: Option<(u64, u32, u32)>,
}

impl StreamDispatch {
    /// **A norm that first writes `write` into its input** (`0x50` on): the write's launch saved.
    ///
    /// # Errors
    ///
    /// A stride past 32 bits, or a gate over more than [`STREAM_GATE_MOST_SLICES`] slices.
    pub fn with_write(mut self, write: FusedWrite) -> io::Result<Self> {
        if write.slices > STREAM_GATE_MOST_SLICES {
            return Err(invalid(
                "a stream write's gate summed over more slices than the norm holds",
            ));
        }
        let fields = words(&[
            (0x50, Field::Pointer(write.y.at)),
            (0x58, Field::Pointer(write.inputs.at)),
            (0x60, Field::Word(word(write.y.stride)?)),
            (0x64, Field::Word(word(write.inputs.stride)?)),
            (0x68, Field::Word(write.first)),
            (0x6c, Field::Word(write.slices.max(1))),
            (0x70, Field::Word(write.slice_stride)),
            (0x74, Field::Word(write.y_slices.max(1))),
            (0x78, Field::Word(write.y_slice_stride)),
        ]);
        self.arguments.extend(fields);
        if let Some((received, forms, rows)) = write.received {
            if write.y_slices > 1 {
                return Err(invalid(
                    "a pair's received partial is added to a `y` of one plane",
                ));
            }
            self.arguments.extend(words(&[
                (0x88, Field::Pointer(received)),
                (0x90, Field::Word(forms)),
                (0x94, Field::Word(rows)),
            ]));
        }
        // in offset order (the norm's tile word at `0x80` stands before the fold's words)
        self.arguments.sort_by_key(|&(offset, _)| offset);
        Ok(self)
    }

    /// **A norm that stores each group's scale at `at`** (`kernel-forge`'s `stream::NORM_SCALES_ARGUMENT`, `0x98`),
    /// element `row · groups + group`: the value its rows are scaled by, which [`STREAM_OP_MIX_STREAM`] reads back.
    #[must_use]
    pub fn with_scales(mut self, at: u64) -> Self {
        self.arguments.extend(words(&[(0x98, Field::Pointer(at))]));
        self.arguments.sort_by_key(|&(offset, _)| offset);
        self
    }

    /// **The norm's gains [`STREAM_OP_MIX_STREAM`] reads** (`kernel-forge`'s `stream::OPS_GAINS_ARGUMENT`, `0x68`).
    #[must_use]
    pub fn with_gains(mut self, at: u64) -> Self {
        self.arguments.extend(words(&[(0x68, Field::Pointer(at))]));
        self.arguments.sort_by_key(|&(offset, _)| offset);
        self
    }

    /// **SiLU or the write summing a cut contraction's `slices` output planes** (`0x58`, `stride` elements apart): SiLU
    /// its `a`, the write its four `b`, added in ascending order. One slice is a contraction of one piece.
    #[must_use]
    pub fn with_slices(mut self, slices: u32, stride: u32) -> Self {
        if slices > 1 {
            self.arguments.push((0x58, u64::from(slices)));
            self.arguments.push((0x5c, u64::from(stride)));
        }
        self
    }

    /// **SiLU or the mix also writing its single row's half form at `at`** (`0x50`), the order the single-token
    /// products read (`half_flat`'s), in place of a conversion of its own.
    #[must_use]
    pub fn with_flat_half(mut self, at: u64) -> Self {
        for (offset, value) in &mut self.arguments {
            match *offset {
                0x50 => *value = at & 0xffff_ffff,
                0x54 => *value = at >> 32,
                _ => {}
            }
        }
        self
    }

    /// **SiLU, the mix or the gated activation writing several rows' half form at `at`** (`0x50`) in the products'
    /// sixteen-token tile (`kernel-forge`'s `stream::TILE_HALF_ARGUMENT`, `0x60`), `PrefillHalf`'s layout bit for bit,
    /// in place of the pass's conversion.
    #[must_use]
    pub fn with_tile_half(self, at: u64) -> Self {
        let mut dispatch = self.with_flat_half(at);
        dispatch.arguments.push((0x60, 1));
        dispatch.arguments.sort_by_key(|&(offset, _)| offset);
        dispatch
    }
}

/// **Names the stage of `plan`'s dispatches from `from` on** that have none yet (the device stamps'
/// labels, `--diagnostics gpu-stamps`).
pub fn stage(plan: &mut [StreamDispatch], from: usize, name: &'static str) {
    for dispatch in plan.iter_mut().skip(from) {
        if dispatch.stage.is_empty() {
            dispatch.stage = name;
        }
    }
}

impl StreamDispatch {
    fn new(program: StreamProgram, workgroups: u32, arguments: Vec<(usize, u64)>) -> Self {
        Self {
            program,
            workgroups: workgroups.max(1),
            arguments,
            group_segment: program.group_segment(),
            stage: "",
        }
    }

    /// A W4A8 program's dispatch as its own builder cut it.
    #[must_use]
    pub fn w4a8(dispatch: &W4a8Dispatch) -> Self {
        let arguments = dispatch
            .arguments
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
            .map(|(at, word)| (4 * at, u64::from(u32::from_le_bytes(*word))))
            .collect();
        Self {
            program: StreamProgram::W4a8(dispatch.program),
            workgroups: dispatch.workgroups.max(1),
            arguments,
            group_segment: dispatch.group_segment,
            stage: "",
        }
    }
}

impl StreamDispatch {
    /// **The same dispatch in the mixed engine's plan** (ADR-0068, schedule class 5 in the mixed engine): the stream
    /// programs the mixed code buffer carries, their argument words as written here (ascending offsets, so the mixed
    /// runner's eight-byte stores leave each word as this list wrote it).
    ///
    /// # Errors
    ///
    /// A program the mixed code buffer does not carry.
    pub(crate) fn mixed(&self) -> io::Result<super::program::Dispatch> {
        let program = match self.program {
            StreamProgram::Norm => Program::StreamNorm,
            StreamProgram::Ops => Program::StreamOps,
            StreamProgram::PleGate => Program::StreamPleGate,
            StreamProgram::PleConv => Program::StreamPleConv,
            StreamProgram::ConvCausal => Program::ConvCausal,
            StreamProgram::DeltaRule => Program::DeltaRule,
            other => {
                return Err(invalid(match other {
                    StreamProgram::Product => {
                        "the stream's BF16 product is not in the mixed code buffer"
                    }
                    StreamProgram::Attention => {
                        "the stream's attention is not in the mixed code buffer"
                    }
                    _ => "a stream program the mixed code buffer does not carry",
                }));
            }
        };
        debug_assert!(self.arguments.windows(2).all(|pair| pair[0].0 < pair[1].0));
        Ok(super::program::Dispatch {
            program,
            workgroups: self.workgroups,
            barrier: true,
            arguments: self.arguments.clone(),
        })
    }
}

/// `floor((2^32 - 1) / divisor)`, the reciprocal the programs split a workgroup identifier by.
#[must_use]
pub const fn magic(divisor: u32) -> u32 {
    u32::MAX / divisor
}

/// The arguments a word at a time: `(offset, u32)` from `(offset, u64)` pairs, so a 64-bit pointer
/// lands as two words and a 32-bit field as one.
fn words(fields: &[(usize, Field)]) -> Vec<(usize, u64)> {
    let mut out = Vec::with_capacity(fields.len() * 2);
    for (at, field) in fields {
        match field {
            Field::Pointer(value) => {
                out.push((*at, *value & 0xffff_ffff));
                out.push((*at + 4, *value >> 32));
            }
            Field::Word(value) => out.push((*at, u64::from(*value))),
            Field::Float(value) => out.push((*at, u64::from(value.to_bits()))),
        }
    }
    out
}

/// The most slices a fused write's gate inputs are summed over (`kernel-forge`'s `stream::GATE_MOST_SLICES`).
pub const STREAM_GATE_MOST_SLICES: u32 = 16;

/// An argument field.
#[derive(Clone, Copy, Debug)]
enum Field {
    Pointer(u64),
    Word(u32),
    Float(f32),
}

fn word(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| invalid("a stream argument past 32 bits"))
}

fn invalid(what: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.to_owned())
}

/// **`y[t][o] = Σ_k W[o][k] · x[t][k]`**, a BF16 matrix over `f32` rows.
///
/// # Errors
///
/// A contraction that is not whole steps, or a field past 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn product(
    y: u64,
    weights: u64,
    x: u64,
    rows: usize,
    contraction: usize,
    tokens: usize,
    x_stride: usize,
    y_stride: usize,
) -> io::Result<StreamDispatch> {
    if contraction == 0 || !contraction.is_multiple_of(STREAM_PRODUCT_STEP) || tokens == 0 {
        return Err(invalid(
            "a BF16 product of whole 256-element steps over some tokens",
        ));
    }
    let groups = word(tokens.div_ceil(STREAM_PRODUCT_TOKENS))?;
    let workgroups = word(rows.div_ceil(STREAM_PRODUCT_ROWS))?
        .checked_mul(groups)
        .ok_or_else(|| invalid("a product grid past 32 bits"))?;
    Ok(StreamDispatch::new(
        StreamProgram::Product,
        workgroups,
        words(&[
            (0x00, Field::Pointer(y)),
            (0x08, Field::Pointer(weights)),
            (0x10, Field::Pointer(x)),
            (0x18, Field::Word(word(rows)?)),
            (0x1c, Field::Word(word(contraction)?)),
            (0x20, Field::Word(word(tokens)?)),
            (0x24, Field::Word(word(x_stride)?)),
            (0x28, Field::Word(word(y_stride)?)),
            (0x2c, Field::Word(groups)),
            (0x30, Field::Word(magic(groups))),
        ]),
    ))
}

/// Where a norm reads and writes: a row stride and a group stride, in elements.
#[derive(Clone, Copy, Debug)]
pub struct NormStrides {
    pub row: usize,
    pub group: usize,
}

/// **A grouped root-mean-square norm** over `rows × groups` groups of `group` elements, the
/// effective weight `w` (one group of it, or `groups` of them).
///
/// # Errors
///
/// A field past 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn norm(
    out: u64,
    input: u64,
    weight: u64,
    group: usize,
    groups: usize,
    rows: usize,
    from: NormStrides,
    to: NormStrides,
    weight_groups: usize,
    epsilon: f32,
    quarter: Option<Quartered>,
) -> io::Result<StreamDispatch> {
    if weight_groups != 1 && weight_groups != groups {
        return Err(invalid("a norm's weight is one group or one a group"));
    }
    if group > STREAM_NORM_MOST_GROUP {
        return Err(invalid(
            "a norm's group is past the elements its threads hold",
        ));
    }
    let groups_word = word(groups)?;
    Ok(StreamDispatch::new(
        StreamProgram::Norm,
        word(rows * groups)?,
        words(&[
            (0x00, Field::Pointer(out)),
            (0x08, Field::Pointer(input)),
            (0x10, Field::Pointer(weight)),
            (0x18, Field::Word(word(group)?)),
            (0x1c, Field::Word(groups_word)),
            (0x20, Field::Word(word(from.row)?)),
            (0x24, Field::Word(word(from.group)?)),
            (0x28, Field::Word(word(to.row)?)),
            (0x2c, Field::Word(word(to.group)?)),
            (0x30, Field::Word(word(weight_groups)?)),
            (0x34, Field::Float(epsilon)),
            (0x38, Field::Float(1.0 / group as f32)),
            (0x3c, Field::Word(magic(groups_word))),
            (
                0x40,
                Field::Pointer(quarter.and_then(|quarter| quarter.rows).unwrap_or(0)),
            ),
            (
                0x48,
                Field::Pointer(quarter.and_then(|quarter| quarter.half).unwrap_or(0)),
            ),
            (
                0x80,
                Field::Word(u32::from(quarter.is_some_and(|quarter| quarter.tile))),
            ),
        ]),
    ))
}

/// **Where a norm also writes its rows times a quarter** (the routed stream's read, ADR-0068: its products read
/// the normed stream scaled by `1 / branches`), at `out`'s place, and their half form, `None` for none: one row's in
/// the single-token products' order (`half_flat`'s), or under `tile` several rows' in the products' sixteen-token tile
/// (`kernel-forge`'s `stream::NORM_TILE_HALF_ARGUMENT`, `0x80`).
#[derive(Clone, Copy, Debug)]
pub struct Quartered {
    /// The `f32` quarter rows, `None` where only their half form is read.
    pub rows: Option<u64>,
    pub half: Option<u64>,
    pub tile: bool,
}

/// One operand of the elementwise family: an address and its row stride in elements.
#[derive(Clone, Copy, Debug, Default)]
pub struct Operand {
    pub at: u64,
    pub stride: usize,
}

impl Operand {
    #[must_use]
    pub const fn new(at: u64, stride: usize) -> Self {
        Self { at, stride }
    }
}

/// **One operation of the elementwise family** over `rows × width` elements.
///
/// # Errors
///
/// A field past 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn ops(
    op: u32,
    width: usize,
    rows: usize,
    out: Operand,
    a: Operand,
    b: Operand,
    c: Operand,
    parameters: [u32; 3],
) -> io::Result<StreamDispatch> {
    let chunks = word(width.div_ceil(STREAM_THREADS))?;
    Ok(StreamDispatch::new(
        StreamProgram::Ops,
        word(rows)?
            .checked_mul(chunks)
            .ok_or_else(|| invalid("an elementwise grid past 32 bits"))?,
        words(&[
            (0x00, Field::Pointer(out.at)),
            (0x08, Field::Pointer(a.at)),
            (0x10, Field::Pointer(b.at)),
            (0x18, Field::Pointer(c.at)),
            (0x20, Field::Word(op)),
            (0x24, Field::Word(word(width)?)),
            (0x28, Field::Word(word(rows)?)),
            (0x2c, Field::Word(chunks)),
            (0x30, Field::Word(magic(chunks))),
            (0x34, Field::Word(word(a.stride)?)),
            (0x38, Field::Word(word(b.stride)?)),
            (0x3c, Field::Word(word(out.stride)?)),
            (0x40, Field::Word(word(c.stride)?)),
            (0x44, Field::Word(parameters[0])),
            (0x48, Field::Word(parameters[1])),
            (0x4c, Field::Word(parameters[2])),
            (0x50, Field::Pointer(0)),
        ]),
    ))
}

/// **The n-gram gate** of `rows` rows: `u_b = sigmoid(ssqrt((K̂_b · Q_b) / sqrt(H))) · v`.
///
/// # Errors
///
/// A field past 32 bits.
pub fn ple_gate(
    u: u64,
    keys: u64,
    queries: u64,
    values: u64,
    hidden: usize,
    branches: usize,
    rows: usize,
) -> io::Result<StreamDispatch> {
    Ok(StreamDispatch::new(
        StreamProgram::PleGate,
        word(rows)?,
        words(&[
            (0x00, Field::Pointer(u)),
            (0x08, Field::Pointer(keys)),
            (0x10, Field::Pointer(queries)),
            (0x18, Field::Pointer(values)),
            (0x20, Field::Word(word(hidden)?)),
            (0x24, Field::Word(word(branches)?)),
            (0x28, Field::Float((1.0 / (hidden as f64).sqrt()) as f32)),
            (0x2c, Field::Float(1e-6)),
        ]),
    ))
}

/// **The n-gram convolution** of `rows` rows over `channels` channels into the stream.
///
/// # Errors
///
/// A field past 32 bits.
#[allow(clippy::too_many_arguments)]
pub fn ple_conv(
    stream: u64,
    u: u64,
    normed: u64,
    weights: u64,
    history: u64,
    seats: u64,
    rows: usize,
    channels: usize,
) -> io::Result<StreamDispatch> {
    Ok(StreamDispatch::new(
        StreamProgram::PleConv,
        word(channels.div_ceil(STREAM_THREADS))?,
        words(&[
            (0x00, Field::Pointer(stream)),
            (0x08, Field::Pointer(u)),
            (0x10, Field::Pointer(normed)),
            (0x18, Field::Pointer(weights)),
            (0x20, Field::Pointer(history)),
            (0x28, Field::Pointer(seats)),
            (0x30, Field::Word(word(rows)?)),
            (0x34, Field::Word(word(channels)?)),
        ]),
    ))
}

/// **Dense causal attention** of `rows` rows over a half-precision cache of `position_halves`
/// halves a position (its value heads from `value_offset`): a workgroup a row and key/value head,
/// its `group` query heads together.
///
/// # Errors
///
/// A field past 32 bits, or a group the program does not hold.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    out: u64,
    queries: u64,
    cache: u64,
    records: u64,
    kv_heads: usize,
    group: usize,
    query_stride: usize,
    query_head_stride: usize,
    rows: usize,
    position_halves: usize,
    value_offset: usize,
) -> io::Result<StreamDispatch> {
    if group == 0 || group > STREAM_ATTENTION_GROUP_MOST {
        return Err(invalid("an attention group of one to sixteen query heads"));
    }
    let kv_word = word(kv_heads)?;
    Ok(StreamDispatch::new(
        StreamProgram::Attention,
        word(rows * kv_heads)?,
        words(&[
            (0x00, Field::Pointer(out)),
            (0x08, Field::Pointer(queries)),
            (0x10, Field::Pointer(cache)),
            (0x18, Field::Pointer(records)),
            (0x20, Field::Word(kv_word)),
            (0x24, Field::Word(word(group)?)),
            (0x28, Field::Word(word(query_stride)?)),
            (0x2c, Field::Word(word(query_head_stride)?)),
            (
                0x30,
                Field::Float(std::f32::consts::LOG2_E / (STREAM_ATTENTION_HEAD as f32).sqrt()),
            ),
            (0x34, Field::Word(magic(kv_word))),
            (0x38, Field::Word(word(position_halves)?)),
            (0x3c, Field::Word(word(value_offset)?)),
        ]),
    ))
}

/// **The recurrence's causal convolution over a seat's run of `tokens` rows** (the mixed engine's
/// `conv_causal`): one workgroup a head of 128 channels, the window the seat's, the query heads'
/// and key heads' length norms in the pass.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn conv_causal(
    output: u64,
    input: u64,
    window: u64,
    weight: u64,
    channels: usize,
    tokens: usize,
    head: usize,
    query_heads: usize,
    normalized_heads: usize,
) -> StreamDispatch {
    StreamDispatch::new(
        StreamProgram::ConvCausal,
        (channels / head) as u32,
        super::qwen::conv_arguments(
            output,
            input,
            window,
            weight,
            channels,
            4,
            tokens,
            1e-6,
            1.0 / (head as f32).sqrt(),
            query_heads,
            normalized_heads,
        ),
    )
}

/// **The gated delta rule over a seat's run of `tokens` rows** (the mixed engine's `delta_rule`):
/// one workgroup a value head, key head `head mod key_heads`; it forms the decay
/// `exp(ssm_a · softplus(a + dt_bias))` and the strength `sigmoid(b)` itself, and writes the raw
/// output (no fused norm).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn delta_rule(
    output: u64,
    state: u64,
    convolved: u64,
    key_span: usize,
    channels: usize,
    coefficients: u64,
    value_heads: usize,
    key_heads: usize,
    width: usize,
    tokens: usize,
    dt_bias: u64,
    ssm_a: u64,
) -> StreamDispatch {
    StreamDispatch::new(
        StreamProgram::DeltaRule,
        value_heads as u32,
        super::qwen::delta_arguments(
            output,
            state,
            convolved,
            width,
            convolved + (key_span * 4) as u64,
            convolved + (2 * key_span * 4) as u64,
            coefficients,
            coefficients + (value_heads * 4) as u64,
            key_heads,
            tokens,
            channels,
            value_heads * width,
            2 * value_heads,
            1e-6,
            1.0 / width as f32,
            0,
            0,
            0,
            dt_bias,
            ssm_a,
        ),
    )
}

/// **The dispatch road of one card.**
pub struct StreamRunner {
    context: NativeContext,
    queue: NativeQueue,
    signal: CompletionSignal,
    _code: MemoryBuffer,
    kernargs: MemoryBuffer,
    descriptors: [u64; StreamProgram::ALL.len()],
    /// The queue index of the plan published and not yet waited for.
    submitted: Option<u64>,
    /// Diagnostic (`--diagnostics gpu-stamps`): the device stamps of this runner's plans, a stamp
    /// behind every dispatch, labelled by stage and program.
    stamps: Option<super::stamp::Stamps>,
}

impl StreamRunner {
    /// Emits every program into a code buffer on `context`'s card and opens a queue.
    ///
    /// # Errors
    ///
    /// A program that does not emit or validate, or memory or a queue refused.
    pub fn open(context: NativeContext) -> io::Result<Self> {
        let mut code = MemoryBuffer::allocate(
            &context,
            CODE_STRIDE * StreamProgram::ALL.len() as u64,
            MemoryKind::DeviceCode,
        )?;
        code.zero()?;
        let mut descriptors = [0_u64; StreamProgram::ALL.len()];
        for program in StreamProgram::ALL {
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
            (STREAM_MAX_DISPATCHES * KERNARG_SLOT) as u64,
            MemoryKind::HostData,
        )?;
        kernargs.zero()?;
        let queue = NativeQueue::create(&context)?;
        let signal = queue.create_signal()?;
        let stamps = if super::stamp::requested() {
            Some(super::stamp::Stamps::open(&context)?)
        } else {
            None
        };
        Ok(Self {
            context,
            queue,
            signal,
            _code: code,
            kernargs,
            descriptors,
            submitted: None,
            stamps,
        })
    }

    /// **Prints the device stamps' totals so far and starts them again** (`--diagnostics
    /// gpu-stamps`): a profile of what ran since the last report.
    pub fn report_stamps(&mut self) {
        if let Some(stamps) = self.stamps.as_mut() {
            stamps.report_and_clear();
        }
    }

    /// The packet of a stamp at `arguments`, signalling `completion` when not zero.
    fn stamp_packet(&self, arguments: u64, completion: u64) -> io::Result<KernelDispatchPacket> {
        let threads = StreamProgram::Stamp.threads();
        Ok(KernelDispatchPacket::new(
            [threads, 1, 1],
            [u32::from(threads), 1, 1],
            self.descriptors[StreamProgram::Stamp.index()],
            arguments,
            completion,
        )
        .map_err(|error| io::Error::other(format!("a stamp packet: {error:?}")))?
        .with_fence_scopes(
            FenceScope::Agent,
            if completion == 0 {
                FenceScope::Agent
            } else {
                FenceScope::System
            },
        ))
    }

    #[must_use]
    pub const fn context(&self) -> &NativeContext {
        &self.context
    }

    /// **Publishes `plan` without waiting**: each dispatch after the one before it has finished.
    ///
    /// # Errors
    ///
    /// An empty or oversized plan, a plan still in flight, or an invalid packet.
    pub fn publish(&mut self, plan: &[StreamDispatch]) -> io::Result<()> {
        if self.submitted.is_some() {
            return Err(invalid("a stream plan published over one still in flight"));
        }
        if plan.is_empty() || plan.len() > STREAM_MAX_DISPATCHES {
            return Err(invalid(
                "a stream plan carries one to STREAM_MAX_DISPATCHES dispatches",
            ));
        }
        let mut blocks = vec![0_u8; plan.len() * KERNARG_SLOT];
        for (index, dispatch) in plan.iter().enumerate() {
            let base = index * KERNARG_SLOT;
            for (offset, value) in &dispatch.arguments {
                let bytes = (*value as u32).to_le_bytes();
                let wide = value >> 32;
                let field = blocks
                    .get_mut(base + offset..base + offset + 4)
                    .ok_or_else(|| invalid("an argument outside its block"))?;
                field.copy_from_slice(&bytes);
                if wide != 0 {
                    blocks
                        .get_mut(base + offset + 4..base + offset + 8)
                        .ok_or_else(|| invalid("an argument outside its block"))?
                        .copy_from_slice(&(wide as u32).to_le_bytes());
                }
            }
        }
        self.kernargs.write(0, &blocks)?;
        self.signal.arm()?;
        let mut submitted = 0;
        // diagnostic: a stamp before the plan and behind every dispatch, the last one signalling
        let stamping = self
            .stamps
            .as_ref()
            .is_some_and(|stamps| stamps.room() > plan.len() + 1);
        if stamping && let Some(at) = self.stamps.as_mut().and_then(super::stamp::Stamps::take) {
            let packet = self.stamp_packet(at, 0)?;
            submitted = self.queue.publish_deferred(packet)?;
        }
        for (index, dispatch) in plan.iter().enumerate() {
            let last = index + 1 == plan.len() && !stamping;
            let threads = dispatch.program.threads();
            let mut packet = KernelDispatchPacket::new(
                [threads, 1, 1],
                [dispatch.workgroups * u32::from(threads), 1, 1],
                self.descriptors[dispatch.program.index()],
                self.kernargs.va() + (index * KERNARG_SLOT) as u64,
                if last { self.signal.va() } else { 0 },
            )
            .map_err(|error| io::Error::other(format!("a stream packet: {error:?}")))?
            .with_fence_scopes(
                if index == 0 {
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
            if stamping && let Some(stamps) = self.stamps.as_mut() {
                stamps.note(
                    format!("{}/{}", dispatch.stage, dispatch.program.name()),
                    dispatch.workgroups,
                );
                if let Some(at) = stamps.take() {
                    let completion = if index + 1 == plan.len() {
                        self.signal.va()
                    } else {
                        0
                    };
                    let packet = self.stamp_packet(at, completion)?;
                    submitted = self.queue.publish_deferred(packet)?;
                }
            }
        }
        self.queue.commit_deferred(submitted)?;
        self.submitted = Some(submitted);
        Ok(())
    }

    /// **Waits for the plan in flight**, if there is one.
    ///
    /// # Errors
    ///
    /// A queue that fails or does not finish in time.
    pub fn wait(&mut self) -> io::Result<()> {
        if let Some(index) = self.submitted.take() {
            self.queue.wait_completion(&self.signal, index, DEADLINE)?;
            if let Some(stamps) = self.stamps.as_mut() {
                stamps.harvest()?;
            }
        }
        Ok(())
    }

    /// Publishes `plan` and waits for it.
    ///
    /// # Errors
    ///
    /// As [`Self::publish`] and [`Self::wait`].
    pub fn run(&mut self, plan: &[StreamDispatch]) -> io::Result<()> {
        self.publish(plan)?;
        self.wait()
    }

    /// Device memory of `bytes` (at least a page), zeroed.
    ///
    /// # Errors
    ///
    /// Memory refused.
    pub fn device(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let mut buffer =
            MemoryBuffer::allocate(&self.context, bytes.max(4_096), MemoryKind::DeviceData)?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Host pages both the card and the host read and write at full speed on the host side
    /// (registered user pages, coherent on the card), zeroed.
    ///
    /// # Errors
    ///
    /// Memory refused.
    pub fn shared(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let (mut buffer, _) = MemoryBuffer::allocate_user_pages(
            &self.context,
            bytes.max(4_096),
            MemoryKind::UserPagesCoherent,
        )?;
        buffer.zero()?;
        Ok(buffer)
    }

    /// Host pages the card only reads (a host-homed expert unit's home), zeroed.
    ///
    /// # Errors
    ///
    /// Memory refused.
    pub fn host_home(&self, bytes: u64) -> io::Result<MemoryBuffer> {
        let (mut buffer, _) = MemoryBuffer::allocate_user_pages(
            &self.context,
            bytes.max(4_096),
            MemoryKind::UserPages,
        )?;
        buffer.zero()?;
        Ok(buffer)
    }
}

/// The W4A8 product's activation quantizer over `rows × width` contiguous values.
#[must_use]
pub fn quantize(values: u64, codes: u64, scales: u64, rows: usize, width: usize) -> StreamDispatch {
    StreamDispatch::w4a8(&W4a8Dispatch::quantize(
        values,
        codes,
        scales,
        (rows * width / tenta_w4a8::BLOCK_LEN) as u32,
    ))
}

/// **Which W4A8 programs a dispatch runs**, chosen by the most rows any of its slots holds (F3a-2):
/// the vector programs below four rows, the one-tile matrix programs to sixteen, the four-tile ones
/// past it. F3a-2's permanent tests hold the three to one another bit for bit at every row count
/// (`the_matrix_unit_programs_answer_the_vector_programs_at_every_row_count`), so a row's bits do
/// not depend on the choice.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExpertPass {
    #[default]
    Vector,
    OneTile,
    FourTile,
}

impl ExpertPass {
    /// The programs for a dispatch whose fullest slot holds `rows` rows.
    #[must_use]
    pub const fn for_rows(rows: usize) -> Self {
        if rows < 4 {
            Self::Vector
        } else if rows <= w4a8::WMMA16_TOKENS {
            Self::OneTile
        } else {
            Self::FourTile
        }
    }

    /// The multiple a slot's first pair is placed at.
    #[must_use]
    pub const fn slot_align(self) -> usize {
        match self {
            Self::Vector => 1,
            Self::OneTile => w4a8::WMMA16_TOKENS,
            Self::FourTile => w4a8::WMMA_TOKENS,
        }
    }

    /// The pairs a dispatch over `pairs` placed pairs covers: whole operand-layout tiles for the
    /// matrix programs.
    #[must_use]
    pub const fn covered(self, pairs: usize) -> usize {
        match self {
            Self::Vector => pairs,
            Self::OneTile | Self::FourTile => pairs.next_multiple_of(w4a8::TILE_PAIRS),
        }
    }

    /// The gate-and-up product of `slots` slots (`rows` the most any holds): `x` the rows' codes
    /// and scales through the row list (vector) or in the operand layout (matrix).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn gate_up(
        self,
        table: u64,
        row_list: u64,
        x: (u64, u64),
        a: (u64, u64),
        hidden: usize,
        intermediate: usize,
        slots: usize,
        rows: usize,
    ) -> StreamDispatch {
        let (hidden, intermediate, slots, rows) = (
            hidden as u32,
            intermediate as u32,
            slots as u32,
            rows as u32,
        );
        StreamDispatch::w4a8(&match self {
            Self::Vector => W4a8Dispatch::gate_up(
                table,
                row_list,
                x.0,
                x.1,
                a.0,
                a.1,
                hidden,
                intermediate,
                slots,
                rows,
            ),
            Self::OneTile => W4a8Dispatch::gate_up_wmma16(
                table,
                x.0,
                x.1,
                a.0,
                a.1,
                hidden,
                intermediate,
                slots,
                rows,
            ),
            Self::FourTile => W4a8Dispatch::gate_up_wmma(
                table,
                x.0,
                x.1,
                a.0,
                a.1,
                hidden,
                intermediate,
                slots,
                rows,
            ),
        })
    }

    /// The down product (`out_rows` outputs of a contraction of `columns`) of `slots` slots, each
    /// slot's plane `plane_offset` bytes past its unit: `a` by pair (vector) or in the operand
    /// layout (matrix).
    #[allow(clippy::too_many_arguments)]
    #[must_use]
    pub fn down(
        self,
        table: u64,
        plane_offset: u64,
        a: (u64, u64),
        y: u64,
        out_rows: usize,
        columns: usize,
        slots: usize,
        rows: usize,
    ) -> StreamDispatch {
        let build = match self {
            Self::Vector => W4a8Dispatch::down,
            Self::OneTile => W4a8Dispatch::down_wmma16,
            Self::FourTile => W4a8Dispatch::down_wmma,
        };
        StreamDispatch::w4a8(&build(
            table,
            plane_offset,
            a.0,
            a.1,
            y,
            out_rows as u32,
            columns as u32,
            slots as u32,
            rows as u32,
        ))
    }

    /// **The operand layout of the matrix programs' input** (`w4a8_tile_x`): `pairs` pairs (a
    /// multiple of [`w4a8::TILE_PAIRS`]) of width `width`, pair `p` the row `row_list[p]` of
    /// `x`, into `layout`. The vector programs read `x` as it is (`None`).
    #[must_use]
    pub fn operand(
        self,
        row_list: u64,
        x: (u64, u64),
        layout: (u64, u64),
        width: usize,
        pairs: usize,
    ) -> Option<StreamDispatch> {
        (self != Self::Vector).then(|| {
            StreamDispatch::w4a8(&W4a8Dispatch::tile_x(
                row_list,
                x.0,
                x.1,
                layout.0,
                layout.1,
                width as u32,
                pairs as u32,
            ))
        })
    }
}

/// **A dense MXFP4 product `y = P(W, Q8B32(x))`** over `rows` rows: the down program with one slot,
/// the plane at `table`'s first entry (written by the engine), the rows' codes and scales by row
/// under the vector programs and in the operand layout under the matrix ones
/// ([`ExpertPass::for_rows`] of `rows`, [`ExpertPass::operand`] over the identity row list).
#[must_use]
pub fn dense(
    table: u64,
    x: (u64, u64),
    y: u64,
    out_rows: usize,
    columns: usize,
    rows: usize,
) -> StreamDispatch {
    ExpertPass::for_rows(rows).down(table, 0, x, y, out_rows, columns, 1, rows)
}

/// The bytes of a plane of `rows × columns` in `mxfp4-unit-r16`.
#[must_use]
pub const fn plane_bytes(rows: usize, columns: usize) -> usize {
    w4a8::plane_bytes(rows, columns)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A stream norm crosses into the mixed plan as its own program with every argument word in place, and the
    /// stream's own product is refused there.
    #[test]
    fn a_stream_dispatch_crosses_into_the_mixed_plan() {
        let strides = NormStrides {
            row: 8_192,
            group: 2_048,
        };
        let stream = norm(
            0x1000, 0x2000, 0x3000, 2_048, 4, 3, strides, strides, 4, 1e-6, None,
        )
        .expect("a norm");
        let mixed = stream.mixed().expect("carried");
        assert_eq!(mixed.program, Program::StreamNorm);
        assert_eq!(mixed.workgroups, 12);
        assert_eq!(mixed.arguments, stream.arguments);
        assert_eq!(mixed.program.group_segment(), STREAM_NORM_SEGMENT);
        let product = product(0x1000, 0x2000, 0x3000, 8, 256, 1, 256, 8).expect("a product");
        assert!(product.mixed().is_err());
    }

    #[test]
    fn every_program_has_its_own_place_in_the_code_buffer() {
        for (at, program) in StreamProgram::ALL.iter().enumerate() {
            assert_eq!(program.index(), at, "{program:?}");
        }
        for program in W4a8Program::ALL {
            assert!(
                StreamProgram::ALL.contains(&StreamProgram::W4a8(program)),
                "{program:?}"
            );
        }
    }

    #[test]
    fn the_expert_programs_follow_the_row_count() {
        assert_eq!(ExpertPass::for_rows(1), ExpertPass::Vector);
        assert_eq!(ExpertPass::for_rows(3), ExpertPass::Vector);
        assert_eq!(ExpertPass::for_rows(4), ExpertPass::OneTile);
        assert_eq!(ExpertPass::for_rows(16), ExpertPass::OneTile);
        assert_eq!(ExpertPass::for_rows(17), ExpertPass::FourTile);
        assert_eq!(ExpertPass::Vector.covered(37), 37);
        assert_eq!(ExpertPass::OneTile.covered(37), 64);
        assert_eq!(ExpertPass::FourTile.slot_align(), 64);
    }
}
