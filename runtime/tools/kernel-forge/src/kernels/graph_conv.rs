// =============================================================================
// File: graph_conv.rs
// Description: The three Conv-11 programs of a tensor graph (TF-P02-080 S6), and ConvTranspose-11 with its kernel equal to its stride (profile version 3), NCHW f32: the 1x1 pointwise product (a wave product, its own geometry), the 3x3 depthwise and the direct convolution for every admitted Conv. Lanes are output pixels, output channels of a tile sit in VGPRs, weights arrive by scalar loads, every kernel position is accumulated in the reference's order and rounding with the padding read as +0, then the bias and the F1 Relu epilogue.
// Example: kernel-forge graph-conv-direct backends/amd/asm/graph_conv_direct_gfx1201_v1.s
// =============================================================================

//! **The kernarg block the four share** (168 bytes; the backend's `graph_program::ConvArguments`):
//!
//! | offset | word |
//! | --- | --- |
//! | `0x00` | `dst` (8) |
//! | `0x08` | `x` (8) |
//! | `0x10` | `w` (8) |
//! | `0x18` | `bias` (8, zero when absent) |
//! | `0x20` | `C`, `H`, `W`, `C/g`, `M/g`, `M`, `kh`, `kw` |
//! | `0x40` | `sh`, `sw`, `pt`, `pl`, `Ho`, `Wo`, `Wo`'s multiplier and shift |
//! | `0x60` | pixel blocks and their multiplier and shift, channel tiles a group and theirs |
//! | `0x78` | `g` and its multiplier and shift, then the flags ([`RELU`], [`BIAS`]) |
//! | `0x88` | the dilations `dh`, `dw` (profile version 6; read by the direct and the depthwise program) |
//! | `0x90` | the tail ([`TAIL`]): its operations' word ([`TAIL_OPERATIONS`] fields of [`TAIL_FIELD_BITS`] bits, the first lowest), the HardSigmoid's `alpha` and `beta`, a word of zero |
//! | `0xa0` | the tail's operands (8): where the addresses of its binary operations' own operands lie, 8 bytes each, in the operations' order |
//!
//! A workgroup is `((n · g + group) · tiles + tile) · blocks + block`: 256 output pixels of one
//! plane, for a tile of [`TILE`] output channels of one group (one channel for the depthwise). The
//! pointwise program counts its own ([`pointwise`]): a wave of [`POINTWISE_WAVE_CHANNELS`] output
//! channels by 64 pixels, `(n · blocks + block) · tiles + tile`.
//!
//! **The order is the reference's, rounding for rounding.** Each output channel's accumulator
//! starts at `+0` and takes `acc = f32(acc + f32(x · w))` — a `v_mul_f32` then a `v_add_f32`, never
//! a fused multiply-add — over the group's input channels, kernel rows and kernel columns
//! ascending, every position included with the padding read as `+0` (an `∞` or NaN weight over
//! the padding gives NaN, `conv12`); then the bias is added; then the Relu select. That is the
//! S3 contract's `exact-in-order` text (§3.2), so on a card that keeps denormals these programs
//! answer the reference bit for bit, which is stronger than their class `dot-bound` (§9) asks.
//!
//! A fused multiply-add was the packet's sketch and was measured wrong on `conv08_edge_values`:
//! where the reference's product `f32(MAX · 2)` overflows to `+∞` and meets a `−∞`, giving NaN,
//! the unrounded product stays finite and the sum stays `−∞`. The class bounds finite errors and
//! cannot excuse a NaN answered as `−∞`, so the rounding is the reference's instead. The cost is
//! one VALU instruction a product, on programs bound by memory and launches.

use super::graph_common::{
    SIGMOID_SCRATCH, THREADS_SHIFT, divide_scalar, divide_vector, flat_prologue, hardsigmoid, relu,
    sigmoid,
};

use crate::asm::Source;

/// Output channels one work-item accumulates.
pub const TILE: u32 = 16;
/// Bit 0 of the flags word: the F1 Relu epilogue.
pub const RELU: u32 = 1;
/// Bit 1 of the flags word: a bias is present and is added after the sum.
pub const BIAS: u32 = 2;
/// Bit 4 of the flags word: **the SiLU epilogue** (a Sigmoid-6 and a Mul-7 the chain program ran after
/// the Conv, TF-P02-080): after the bias, each output `x` becomes `f32(x · σ(x))`, `σ` the S6 sequence
/// ([`sigmoid`]) on the same value and one rounded product, exactly the chain's instructions on the
/// values it would have loaded back, so the same bits. Never beside [`RELU`].
pub const SILU: u32 = 16;
/// Bit 5, read with [`SILU`]: the product is `σ(x) · x` (the Mul named the Sigmoid first) rather than
/// `x · σ(x)`; the two differ only in which NaN's payload a product of two NaNs keeps, and the epilogue
/// keeps the chain's operand order.
pub const SILU_SIGMOID_FIRST: u32 = 32;

/// **The SiLU epilogue** on `v{value}` for every value: `σ` into `v{sigmoid_value}` through the
/// [`SIGMOID_SCRATCH`] registers from `v{scratch}` (the chain's [`sigmoid`] instructions), then the
/// operands of the one product placed by `s{mask}` (all ones under [`SILU_SIGMOID_FIRST`], zero
/// otherwise) with two exact selects, then `v_mul_f32` (the chain's Mul) in that order. Skipped to
/// `done` without [`SILU`]; `s{flags}` is the flags word.
fn silu(
    out: &mut Source,
    values: &[u32],
    scratch: u32,
    sigmoid_value: u32,
    mask: u32,
    flags: u32,
    done: &str,
) {
    out.comment("the SiLU epilogue: x * sigmoid(x), the chain's Sigmoid and Mul on the same value");
    out.line(&format!(
        "s_bitcmp1_b32 s{flags}, {}",
        SILU.trailing_zeros()
    ));
    out.line(&format!("s_cbranch_scc0 {done}"));
    out.line(&format!(
        "s_bitcmp1_b32 s{flags}, {}",
        SILU_SIGMOID_FIRST.trailing_zeros()
    ));
    out.line(&format!("s_cselect_b32 s{mask}, -1, 0"));
    let (first, second) = (scratch, scratch + 1);
    for &value in values {
        out.line(&format!("v_mov_b32 v{sigmoid_value}, v{value}"));
        sigmoid(out, sigmoid_value, scratch);
        out.line(&format!(
            "v_cndmask_b32 v{first}, v{value}, v{sigmoid_value}, s{mask}"
        ));
        out.line(&format!(
            "v_cndmask_b32 v{second}, v{sigmoid_value}, v{value}, s{mask}"
        ));
        out.line(&format!("v_mul_f32 v{value}, v{first}, v{second}"));
    }
}

/// Which of the programs of the direct walk.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// 3x3, one input and one output channel a group, nine weights in scalars.
    Depthwise3,
    /// Every admitted Conv.
    Direct,
    /// Profile version 6: one input and one output channel a group (`group = C = M`), any kernel,
    /// stride, padding and dilation; the direct walk with a tile of one channel.
    Depthwise,
}

impl Shape {
    const fn tile(self) -> u32 {
        match self {
            Self::Direct => TILE,
            Self::Depthwise3 | Self::Depthwise => 1,
        }
    }
}

/// Bit 6 of the flags word: **the tail** (TF-P02-104, the PP-OCR detector's Convs, each followed by a
/// chain dispatch of a bias, a scale, a HardSwish and a scale again): up to [`TAIL_OPERATIONS`]
/// operations of the chain program run on each output after the bias and the Relu, in the chain's
/// order, each the chain's own instruction on the same two operands in the same order. An operation's
/// own operand is one value an output channel or one value for all, so it is the wave's or the
/// workgroup's scalar and no lane reads it. Never beside [`SILU`].
pub const TAIL: u32 = 64;
/// Operations a tail holds at most.
pub const TAIL_OPERATIONS: u32 = 6;
/// Bits of one operation's field in the tail's word: its code in the low four, then
/// [`TAIL_A_CHANNEL`]. A field of zero ends the tail.
pub const TAIL_FIELD_BITS: u32 = 5;
/// The field bit of a binary operation whose own operand is one value an output channel (clear: one
/// value for all).
pub const TAIL_A_CHANNEL: u32 = 16;
/// The tail's operation codes: the chain's Add and Mul with the stream the first operand, the same
/// with the stream the second, then the operations on the stream alone.
pub const TAIL_ADD: u32 = 1;
pub const TAIL_MUL: u32 = 2;
pub const TAIL_ADD_RIGHT: u32 = 3;
pub const TAIL_MUL_RIGHT: u32 = 4;
pub const TAIL_RELU: u32 = 5;
pub const TAIL_HARDSIGMOID: u32 = 6;
pub const TAIL_HARDSWISH: u32 = 7;
pub const TAIL_HARDSWISH_SWAPPED: u32 = 8;
/// The Sigmoid of the stream: the Unary program's sequence ([`sigmoid`]) on the value in place (the squeeze-and-excitation
/// gate of an EfficientNet, the Conv of one pixel a channel whose Sigmoid was a dispatch of its own).
pub const TAIL_SIGMOID: u32 = 9;
/// The sum of the stream and a tensor of the result's own dimensions, element for element, the stream the first
/// operand or the second (a residual connection's Add behind its block's last Conv). The tensor is a value a
/// seat computes, so its address lies in the block ([`TAIL_TENSOR_AT`]), one a tail.
pub const TAIL_SUM: u32 = 10;
pub const TAIL_SUM_RIGHT: u32 = 11;
/// Where the tail's word, `alpha` and `beta` lie in the block, the address of its operands, and the address of
/// the one tensor a [`TAIL_SUM`] adds.
pub const TAIL_AT: u32 = 0x90;
pub const TAIL_OPERANDS_AT: u32 = 0xa0;
pub const TAIL_TENSOR_AT: u32 = 0xa8;

/// A program's sum of its tail's values with a tensor of the result's dimensions: the label's name
/// and whether the stream is the first operand.
type TailSum<'a> = &'a dyn Fn(&mut Source, &str, bool);

/// The registers [`tail`] runs in.
struct TailRegisters<'a> {
    /// The VGPRs of each channel's values, a channel of the tile an entry.
    values: &'a [Vec<u32>],
    /// Two VGPRs: an operand for every lane, and a value's HardSigmoid.
    vector: [u32; 2],
    /// The first of the [`SIGMOID_SCRATCH`] VGPRs a Sigmoid clobbers (the SiLU epilogue's, which never runs beside a
    /// tail; `vector` may lie among them, no operation holds it across another).
    sigmoid: u32,
    /// Four SGPRs from a multiple of four: the operations' word, `alpha`, `beta` and the
    /// operation's code.
    head: u32,
    /// Four SGPRs from a multiple of four: the operand's address, and where the next one lies.
    record: u32,
    /// One SGPR a channel of the tile: the operation's operand.
    operands: u32,
    /// The operand's bytes a channel, and a work word.
    bytes: u32,
    work: u32,
    /// The flags word.
    flags: u32,
    /// The program's [`TAIL_SUM`], where it has one: given the operation's label and whether the stream is the
    /// first operand, it loads the tensor's element at each value's own place in the result and adds it. It may
    /// spend `record`'s first pair, `operands`, `bytes` and `work`, and the vector registers are its program's to
    /// name (the wave's spends eight from `sigmoid`, which no value of its tail holds).
    sum: Option<TailSum<'a>>,
}

/// **The tail of a Conv** ([`TAIL`]): the operations' word is read from the block (`s[0:1]`, which
/// the program must still hold), a binary operation's operand is found through the block's list of
/// addresses and loaded once a channel (`channel` writes channel `t`'s index among the Conv's
/// outputs, clamped to the last real one, into the SGPR it is given), and the operation runs on
/// every value with the chain program's instruction: `v_add_f32` or `v_mul_f32` with the stream
/// first (the operand moved to a register every lane reads) or second (the operand the scalar first
/// operand), the Relu select, the HardSigmoid sequence, the Sigmoid sequence in place, and for a HardSwish the
/// HardSigmoid of a copy and the one product in the Mul's order; where the program has one, the sum with a tensor
/// of the result's dimensions (`sum`). Skipped to `done` without the flag.
fn tail(out: &mut Source, r: &TailRegisters, channel: &dyn Fn(&mut Source, u32, u32), done: &str) {
    let (ops, alpha, beta, code) = (r.head, r.head + 1, r.head + 2, r.head + 3);
    let (address, list) = (r.record, r.record + 2);
    let [operand, held] = r.vector;
    out.comment(
        "the tail: the chain's operations on every output, their operands the tile's scalars",
    );
    out.line(&format!(
        "s_bitcmp1_b32 s{}, {}",
        r.flags,
        TAIL.trailing_zeros()
    ));
    out.line(&format!("s_cbranch_scc0 {done}"));
    out.line(&format!(
        "s_load_dwordx4 s[{}:{}], s[0:1], {TAIL_AT:#x}",
        r.head,
        r.head + 3
    ));
    out.line(&format!(
        "s_load_dwordx2 s[{list}:{}], s[0:1], {TAIL_OPERANDS_AT:#x}",
        list + 1
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.label(".Lafter_operation");
    out.line(&format!("s_and_b32 s{code}, s{ops}, 15"));
    out.line(&format!("s_cmp_ge_u32 s{code}, {TAIL_RELU}"));
    out.line("s_cbranch_scc1 .Lafter_unary");
    out.line(&format!(
        "s_load_dwordx2 s[{address}:{}], s[{list}:{}], 0x0",
        address + 1,
        list + 1
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_add_u32 s{list}, s{list}, 8"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", list + 1, list + 1));
    out.line(&format!("s_and_b32 s{}, s{ops}, {TAIL_A_CHANNEL}", r.bytes));
    out.line(&format!(
        "s_lshr_b32 s{}, s{}, {}",
        r.bytes,
        r.bytes,
        TAIL_A_CHANNEL.trailing_zeros() - 2
    ));
    for t in 0..r.values.len() as u32 {
        channel(out, t, r.work);
        out.line(&format!("s_mul_i32 s{}, s{}, s{}", r.work, r.work, r.bytes));
        out.line(&format!(
            "s_load_dword s{}, s[{address}:{}], s{}",
            r.operands + t,
            address + 1,
            r.work
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for (kind, name) in [
        (TAIL_MUL, "mul"),
        (TAIL_ADD_RIGHT, "add_right"),
        (TAIL_MUL_RIGHT, "mul_right"),
    ] {
        out.line(&format!("s_cmp_eq_u32 s{code}, {kind}"));
        out.line(&format!("s_cbranch_scc1 .Lafter_{name}"));
    }
    for (name, instruction, stream_first) in [
        ("add", "v_add_f32", true),
        ("mul", "v_mul_f32", true),
        ("add_right", "v_add_f32", false),
        ("mul_right", "v_mul_f32", false),
    ] {
        if name != "add" {
            out.label(&format!(".Lafter_{name}"));
        }
        for (t, values) in r.values.iter().enumerate() {
            let scalar = r.operands + t as u32;
            if stream_first {
                out.line(&format!("v_mov_b32 v{operand}, s{scalar}"));
            }
            for value in values {
                if stream_first {
                    out.line(&format!("{instruction} v{value}, v{value}, v{operand}"));
                } else {
                    out.line(&format!("{instruction} v{value}, s{scalar}, v{value}"));
                }
            }
        }
        out.line("s_branch .Lafter_next");
    }
    out.label(".Lafter_unary");
    for (unary, name) in [
        (TAIL_HARDSIGMOID, "hardsigmoid"),
        (TAIL_SIGMOID, "sigmoid"),
        (TAIL_HARDSWISH, "hardswish"),
        (TAIL_HARDSWISH_SWAPPED, "hardswish_swapped"),
    ] {
        out.line(&format!("s_cmp_eq_u32 s{code}, {unary}"));
        out.line(&format!("s_cbranch_scc1 .Lafter_{name}"));
    }
    if r.sum.is_some() {
        for (binary, name) in [(TAIL_SUM, "sum"), (TAIL_SUM_RIGHT, "sum_right")] {
            out.line(&format!("s_cmp_eq_u32 s{code}, {binary}"));
            out.line(&format!("s_cbranch_scc1 .Lafter_{name}"));
        }
    }
    for value in r.values.iter().flatten() {
        relu(out, *value);
    }
    out.line("s_branch .Lafter_next");
    out.label(".Lafter_hardsigmoid");
    for value in r.values.iter().flatten() {
        hardsigmoid(out, *value, alpha, beta);
    }
    out.line("s_branch .Lafter_next");
    out.label(".Lafter_sigmoid");
    for value in r.values.iter().flatten() {
        sigmoid(out, *value, r.sigmoid);
    }
    out.line("s_branch .Lafter_next");
    if let Some(sum) = r.sum {
        for (name, stream_first) in [("sum", true), ("sum_right", false)] {
            out.label(&format!(".Lafter_{name}"));
            sum(out, name, stream_first);
            out.line("s_branch .Lafter_next");
        }
    }
    for (name, value_first) in [("hardswish", true), ("hardswish_swapped", false)] {
        out.label(&format!(".Lafter_{name}"));
        for value in r.values.iter().flatten() {
            out.line(&format!("v_mov_b32 v{held}, v{value}"));
            hardsigmoid(out, held, alpha, beta);
            if value_first {
                out.line(&format!("v_mul_f32 v{value}, v{value}, v{held}"));
            } else {
                out.line(&format!("v_mul_f32 v{value}, v{held}, v{value}"));
            }
        }
        if value_first {
            out.line("s_branch .Lafter_next");
        }
    }
    out.label(".Lafter_next");
    out.line(&format!("s_lshr_b32 s{ops}, s{ops}, {TAIL_FIELD_BITS}"));
    out.line(&format!("s_cmp_lg_u32 s{ops}, 0"));
    out.line("s_cbranch_scc1 .Lafter_operation");
}

// The scalar registers, named once.
const DST: u32 = 4;
const X: u32 = 6;
const W: u32 = 8;
const BIAS_POINTER: u32 = 10;
const CHANNELS: u32 = 12;
const HEIGHT: u32 = 13;
const WIDTH: u32 = 14;
const GROUP_INPUTS: u32 = 15;
const GROUP_OUTPUTS: u32 = 16;
const OUTPUTS: u32 = 17;
const KERNEL_ROWS: u32 = 18;
const KERNEL_COLUMNS: u32 = 19;
const STRIDE_ROW: u32 = 20;
const STRIDE_COLUMN: u32 = 21;
const PAD_TOP: u32 = 22;
const PAD_LEFT: u32 = 23;
const OUT_HEIGHT: u32 = 24;
const OUT_WIDTH: u32 = 25;
const OUT_WIDTH_MAGIC: u32 = 26;
const OUT_WIDTH_SHIFT: u32 = 27;
const BLOCKS: u32 = 28;
const BLOCKS_MAGIC: u32 = 29;
const BLOCKS_SHIFT: u32 = 30;
const TILES: u32 = 31;
const TILES_MAGIC: u32 = 32;
const TILES_SHIFT: u32 = 33;
const GROUPS: u32 = 34;
const GROUPS_MAGIC: u32 = 35;
const GROUPS_SHIFT: u32 = 36;
const FLAGS: u32 = 37;
// Derived.
const QUOTIENT_BLOCKS: u32 = 38;
const BLOCK: u32 = 39;
const QUOTIENT_TILES: u32 = 40;
const TILE_INDEX: u32 = 41;
const BATCH: u32 = 42;
const GROUP: u32 = 43;
const FIRST_IN_GROUP: u32 = 44;
const FIRST_OUTPUT: u32 = 45;
const VALID: u32 = 46;
const PLANE: u32 = 47;
const SCRATCH: u32 = 48;
const KERNEL: u32 = 49;
const FILTER: u32 = 50;
const FILTER_BYTES: u32 = 51;
const OUT_PLANE: u32 = 53;
const OUT_PLANE_BYTES: u32 = 55;
const LAST: u32 = 57;
const CLAMPED: u32 = 58;
const PIXEL_BASE: u32 = 59;
const OFFSETS: u32 = 60;
const WEIGHTS: u32 = 76;
const CHANNEL: u32 = 92;
const ROW: u32 = 93;
const COLUMN: u32 = 94;
const ROW_MASK: u32 = 95;
const SAVED: u32 = 96;
const MASK: u32 = 97;
const ENTRY: u32 = 98;
const PLANE_BYTES: u32 = 99;
const DILATION_ROW: u32 = 100;
const DILATION_COLUMN: u32 = 101;
const ROW_DILATED: u32 = 102;
const COLUMN_DILATED: u32 = 103;

// The vector registers.
const PIXEL: u32 = 1;
const OUT_ROW: u32 = 2;
const OUT_COLUMN: u32 = 3;
const FIRST_ROW: u32 = 4;
const FIRST_COLUMN: u32 = 5;
const ACCUMULATORS: u32 = 6;
const IN_ROW: u32 = 22;
const ROW_OFFSET: u32 = 23;
const IN_COLUMN: u32 = 24;
const ADDRESS: u32 = 25;
const VALUE: u32 = 26;
const STORE: u32 = 27;
const PRODUCT: u32 = 28;
/// The SiLU epilogue's registers ([`silu`]): the sigmoid's scratch from `v22`, its value in `v31`.
const SILU_SCRATCH: u32 = IN_ROW;
const SILU_VALUE: u32 = 31;

/// The 3x3 depthwise Conv.
pub fn depthwise3() -> String {
    write(
        Shape::Depthwise3,
        "graph_conv_depthwise3_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Conv-11, 3x3 depthwise (group = C = M), NCHW f32: one channel a workgroup row, lanes over output pixels, nine scalar weights, every kernel position accumulated with the padding read as +0, then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.",
    )
}

/// The depthwise Conv of any kernel, stride, padding and dilation (profile version 6).
pub fn depthwise() -> String {
    write(
        Shape::Depthwise,
        "graph_conv_depthwise_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Conv-11, depthwise (group = C = M) with any kernel, stride, padding and dilation, NCHW f32: one channel a workgroup row, lanes over output pixels, kernel rows and columns ascending at their dilated positions with scalar weights and the padding read as +0 (or, under the edge flag, as the nearest element inside: a folded edge Pad), then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.",
    )
}

/// The direct Conv, for every admitted Conv.
pub fn direct() -> String {
    write(
        Shape::Direct,
        "graph_conv_direct_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Conv-11 for any admitted group, kernel, stride, padding and dilation, NCHW f32: lanes are output pixels, sixteen output channels of a group a work-item, input channels, kernel rows and kernel columns ascending at their dilated positions with scalar weights and the padding read as +0, then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.",
    )
}

fn write(shape: Shape, file: &str, description: &str) -> String {
    let tile = shape.tile();
    let mut out = Source::new(file, description);
    out.comment("the block: pointers, shapes, divisors, flags and dilations (see graph_conv.rs)");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x80");
    if matches!(shape, Shape::Direct | Shape::Depthwise) {
        out.comment("profile version 6: the dilations of the kernel rows and columns");
        out.line(&format!(
            "s_load_dwordx2 s[{DILATION_ROW}:{DILATION_COLUMN}], s[0:1], 0x88"
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");

    out.comment("the workgroup's block, tile, batch and group");
    divide_scalar(
        &mut out,
        "ttmp9",
        BLOCKS_MAGIC,
        BLOCKS_SHIFT,
        QUOTIENT_BLOCKS,
    );
    out.line(&format!(
        "s_mul_i32 s{BLOCK}, s{QUOTIENT_BLOCKS}, s{BLOCKS}"
    ));
    out.line(&format!("s_sub_u32 s{BLOCK}, ttmp9, s{BLOCK}"));
    divide_scalar(
        &mut out,
        &format!("s{QUOTIENT_BLOCKS}"),
        TILES_MAGIC,
        TILES_SHIFT,
        QUOTIENT_TILES,
    );
    out.line(&format!(
        "s_mul_i32 s{TILE_INDEX}, s{QUOTIENT_TILES}, s{TILES}"
    ));
    out.line(&format!(
        "s_sub_u32 s{TILE_INDEX}, s{QUOTIENT_BLOCKS}, s{TILE_INDEX}"
    ));
    divide_scalar(
        &mut out,
        &format!("s{QUOTIENT_TILES}"),
        GROUPS_MAGIC,
        GROUPS_SHIFT,
        BATCH,
    );
    out.line(&format!("s_mul_i32 s{GROUP}, s{BATCH}, s{GROUPS}"));
    out.line(&format!("s_sub_u32 s{GROUP}, s{QUOTIENT_TILES}, s{GROUP}"));

    out.comment("the tile's first output channel in its group and overall, and how many are real");
    out.line(&format!(
        "s_mul_i32 s{FIRST_IN_GROUP}, s{TILE_INDEX}, {tile}"
    ));
    out.line(&format!(
        "s_mul_i32 s{FIRST_OUTPUT}, s{GROUP}, s{GROUP_OUTPUTS}"
    ));
    out.line(&format!(
        "s_add_u32 s{FIRST_OUTPUT}, s{FIRST_OUTPUT}, s{FIRST_IN_GROUP}"
    ));
    out.line(&format!(
        "s_sub_u32 s{VALID}, s{GROUP_OUTPUTS}, s{FIRST_IN_GROUP}"
    ));
    out.line(&format!("s_min_u32 s{VALID}, s{VALID}, {tile}"));

    out.comment("x moves to the group's first input plane of this batch");
    out.line(&format!("s_mul_i32 s{PLANE}, s{HEIGHT}, s{WIDTH}"));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{BATCH}, s{CHANNELS}"));
    out.line(&format!("s_mul_i32 s{KERNEL}, s{GROUP}, s{GROUP_INPUTS}"));
    out.line(&format!("s_add_u32 s{SCRATCH}, s{SCRATCH}, s{KERNEL}"));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{SCRATCH}, s{PLANE}"));
    out.line(&format!("s_lshl_b32 s{SCRATCH}, s{SCRATCH}, 2"));
    out.line(&format!("s_add_u32 s{X}, s{X}, s{SCRATCH}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.line(&format!("s_lshl_b32 s{PLANE_BYTES}, s{PLANE}, 2"));

    out.comment("w moves to the tile's first filter: a filter is C/g * kh * kw weights");
    out.line(&format!(
        "s_mul_i32 s{KERNEL}, s{KERNEL_ROWS}, s{KERNEL_COLUMNS}"
    ));
    out.line(&format!("s_mul_i32 s{FILTER}, s{GROUP_INPUTS}, s{KERNEL}"));
    out.line(&format!("s_lshl_b32 s{FILTER_BYTES}, s{FILTER}, 2"));
    out.line(&format!(
        "s_mul_i32 s{SCRATCH}, s{FIRST_OUTPUT}, s{FILTER_BYTES}"
    ));
    out.line(&format!("s_add_u32 s{W}, s{W}, s{SCRATCH}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", W + 1, W + 1));

    out.comment("dst moves to the tile's first output plane; a plane further is s55 bytes");
    out.line(&format!(
        "s_mul_i32 s{OUT_PLANE}, s{OUT_HEIGHT}, s{OUT_WIDTH}"
    ));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{BATCH}, s{OUTPUTS}"));
    out.line(&format!(
        "s_add_u32 s{SCRATCH}, s{SCRATCH}, s{FIRST_OUTPUT}"
    ));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{SCRATCH}, s{OUT_PLANE}"));
    out.line(&format!("s_lshl_b32 s{SCRATCH}, s{SCRATCH}, 2"));
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s{SCRATCH}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.line(&format!("s_lshl_b32 s{OUT_PLANE_BYTES}, s{OUT_PLANE}, 2"));

    out.comment("bias moves to the tile's first channel");
    out.line(&format!("s_lshl_b32 s{SCRATCH}, s{FIRST_OUTPUT}, 2"));
    out.line(&format!(
        "s_add_u32 s{BIAS_POINTER}, s{BIAS_POINTER}, s{SCRATCH}"
    ));
    out.line(&format!(
        "s_addc_u32 s{}, s{}, 0",
        BIAS_POINTER + 1,
        BIAS_POINTER + 1
    ));

    out.comment("a channel past the last real one reads the last real one's filter, never past w");
    out.line(&format!("s_sub_u32 s{LAST}, s{VALID}, 1"));
    for t in 0..tile {
        out.line(&format!("s_min_u32 s{CLAMPED}, {t}, s{LAST}"));
        out.line(&format!(
            "s_mul_i32 s{}, s{CLAMPED}, s{FILTER_BYTES}",
            OFFSETS + t
        ));
    }

    out.comment("the pixel this lane writes, and its bound");
    out.line(&format!(
        "s_lshl_b32 s{PIXEL_BASE}, s{BLOCK}, {THREADS_SHIFT}"
    ));
    out.line(&format!("v_add_nc_u32 v{PIXEL}, s{PIXEL_BASE}, v0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{OUT_PLANE}, v{PIXEL}"));
    out.line(&format!("s_and_saveexec_b32 s{ENTRY}, vcc_lo"));
    out.line("s_cbranch_execz .Ldone");
    for t in 0..tile {
        out.line(&format!("v_mov_b32 v{}, 0", ACCUMULATORS + t));
    }

    match shape {
        Shape::Depthwise3 => depthwise_body(&mut out),
        Shape::Direct => direct_body(&mut out, tile, false),
        Shape::Depthwise => direct_body(&mut out, tile, true),
    }
    epilogue(&mut out, tile);
    out.finish()
}

/// The weights of one kernel position for every channel of the tile, then one rounded product and
/// one rounded sum each, then `w` one position on.
fn accumulate(out: &mut Source, tile: u32) {
    for t in 0..tile {
        out.line(&format!(
            "s_load_dword s{}, s[{W}:{}], s{}",
            WEIGHTS + t,
            W + 1,
            OFFSETS + t
        ));
    }
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for t in 0..tile {
        out.line(&format!("v_mul_f32 v{PRODUCT}, s{}, v{VALUE}", WEIGHTS + t));
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{PRODUCT}",
            ACCUMULATORS + t,
            ACCUMULATORS + t
        ));
    }
    out.line(&format!("s_add_u32 s{W}, s{W}, 4"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", W + 1, W + 1));
}

/// The output pixel's coordinates and its window's first input row and column, signed.
fn window(out: &mut Source) {
    out.comment("oh = pixel / Wo, ow = pixel - oh * Wo; the window starts at o * stride - pad");
    divide_vector(out, PIXEL, OUT_WIDTH_MAGIC, OUT_WIDTH_SHIFT, OUT_ROW);
    out.line(&format!(
        "v_mul_lo_u32 v{OUT_COLUMN}, v{OUT_ROW}, s{OUT_WIDTH}"
    ));
    out.line(&format!(
        "v_sub_nc_u32 v{OUT_COLUMN}, v{PIXEL}, v{OUT_COLUMN}"
    ));
    out.line(&format!(
        "v_mul_lo_u32 v{FIRST_ROW}, v{OUT_ROW}, s{STRIDE_ROW}"
    ));
    out.line(&format!(
        "v_subrev_nc_u32 v{FIRST_ROW}, s{PAD_TOP}, v{FIRST_ROW}"
    ));
    out.line(&format!(
        "v_mul_lo_u32 v{FIRST_COLUMN}, v{OUT_COLUMN}, s{STRIDE_COLUMN}"
    ));
    out.line(&format!(
        "v_subrev_nc_u32 v{FIRST_COLUMN}, s{PAD_LEFT}, v{FIRST_COLUMN}"
    ));
}

/// Bit 3 of the Conv flags word, read by the depthwise program alone: **edge padding** (a Pad-19 of
/// mode `edge` folded into the Conv): a row or column outside the plane reads the nearest one inside
/// (the coordinate clamped) instead of `+0`.
pub const EDGE: u32 = 8;
/// `s104` = `W − 1`, `s105` = `H − 1`: the clamps of [`EDGE`].
const LAST_COLUMN: u32 = 104;
const LAST_ROW: u32 = 105;

/// Under [`EDGE`], `v{coordinate}` clamped to `[0, s{last}]` as a signed value (a coordinate left of
/// the plane is negative); `label` names the skip.
fn edge_clamp(out: &mut Source, coordinate: u32, last: u32, label: &str) {
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        EDGE.trailing_zeros()
    ));
    out.line(&format!("s_cbranch_scc0 {label}"));
    out.line(&format!(
        "v_med3_i32 v{coordinate}, 0, s{last}, v{coordinate}"
    ));
    out.label(label);
}

/// The kernel row `v{IN_ROW}` = first row + `row`: whether it is inside the plane, and its offset;
/// with `edge`, clamped under [`EDGE`] first.
fn kernel_row(out: &mut Source, row: &str, edge: bool) {
    out.line(&format!("v_add_nc_u32 v{IN_ROW}, {row}, v{FIRST_ROW}"));
    if edge {
        edge_clamp(out, IN_ROW, LAST_ROW, ".Lrow_clamped");
    }
    out.line(&format!(
        "v_cmp_gt_u32_e64 s{ROW_MASK}, s{HEIGHT}, v{IN_ROW}"
    ));
    out.line(&format!("v_mul_lo_u32 v{ROW_OFFSET}, v{IN_ROW}, s{WIDTH}"));
}

/// `v{VALUE}` = the input at kernel column `column` of the current row, or `+0` in the padding.
/// Only the load is masked: every lane takes every product, so a padding tap still multiplies its
/// weight by `+0` (the packet's M4 is a kernel that skips it).
fn tap(out: &mut Source, column: &str, label: &str, edge: bool) {
    out.line(&format!(
        "v_add_nc_u32 v{IN_COLUMN}, {column}, v{FIRST_COLUMN}"
    ));
    if edge {
        edge_clamp(out, IN_COLUMN, LAST_COLUMN, &format!("{label}_clamped"));
    }
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{WIDTH}, v{IN_COLUMN}"));
    out.line(&format!("s_and_b32 s{MASK}, vcc_lo, s{ROW_MASK}"));
    out.line(&format!("v_mov_b32 v{VALUE}, 0"));
    out.line(&format!("s_and_saveexec_b32 s{SAVED}, s{MASK}"));
    out.line(&format!("s_cbranch_execz {label}"));
    out.line(&format!(
        "v_add_nc_u32 v{ADDRESS}, v{ROW_OFFSET}, v{IN_COLUMN}"
    ));
    out.line(&format!("v_lshlrev_b32 v{ADDRESS}, 2, v{ADDRESS}"));
    out.line(&format!(
        "global_load_dword v{VALUE}, v{ADDRESS}, s[{X}:{}]",
        X + 1
    ));
    out.label(label);
    out.line(&format!("s_mov_b32 exec_lo, s{SAVED}"));
}

fn depthwise_body(out: &mut Source) {
    window(out);
    out.comment("one channel: its nine weights, row-major, are the filter");
    for row in 0..3 {
        kernel_row(out, &row.to_string(), false);
        for column in 0..3 {
            tap(
                out,
                &column.to_string(),
                &format!(".Ltap{row}{column}"),
                false,
            );
            accumulate(out, 1);
        }
    }
}

fn direct_body(out: &mut Source, tile: u32, edge: bool) {
    window(out);
    if edge {
        out.comment("the clamps of edge padding: W - 1 and H - 1");
        out.line(&format!("s_sub_u32 s{LAST_COLUMN}, s{WIDTH}, 1"));
        out.line(&format!("s_sub_u32 s{LAST_ROW}, s{HEIGHT}, 1"));
    }
    out.comment("input channels, kernel rows, kernel columns ascending: w walks one filter");
    out.line(&format!("s_mov_b32 s{CHANNEL}, 0"));
    out.label(".Lchannel");
    out.line(&format!("s_mov_b32 s{ROW}, 0"));
    out.label(".Lrow");
    out.line(&format!(
        "s_mul_i32 s{ROW_DILATED}, s{ROW}, s{DILATION_ROW}"
    ));
    kernel_row(out, &format!("s{ROW_DILATED}"), edge);
    out.line(&format!("s_mov_b32 s{COLUMN}, 0"));
    out.label(".Lcolumn");
    out.line(&format!(
        "s_mul_i32 s{COLUMN_DILATED}, s{COLUMN}, s{DILATION_COLUMN}"
    ));
    tap(out, &format!("s{COLUMN_DILATED}"), ".Ltapped", edge);
    accumulate(out, tile);
    out.line(&format!("s_add_u32 s{COLUMN}, s{COLUMN}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{COLUMN}, s{KERNEL_COLUMNS}"));
    out.line("s_cbranch_scc1 .Lcolumn");
    out.line(&format!("s_add_u32 s{ROW}, s{ROW}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{ROW}, s{KERNEL_ROWS}"));
    out.line("s_cbranch_scc1 .Lrow");
    out.line(&format!("s_add_u32 s{X}, s{X}, s{PLANE_BYTES}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.line(&format!("s_add_u32 s{CHANNEL}, s{CHANNEL}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{CHANNEL}, s{GROUP_INPUTS}"));
    out.line("s_cbranch_scc1 .Lchannel");
}

/// The bias after the sum, the Relu select or the SiLU epilogue, and one store a real channel.
fn epilogue(out: &mut Source, tile: u32) {
    out.comment("the bias, after the whole sum, as the reference adds it");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        BIAS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunbiased");
    for t in 0..tile {
        out.line(&format!("s_min_u32 s{CLAMPED}, {t}, s{LAST}"));
        out.line(&format!("s_lshl_b32 s{}, s{CLAMPED}, 2", OFFSETS + t));
    }
    for t in 0..tile {
        out.line(&format!(
            "s_load_dword s{}, s[{BIAS_POINTER}:{}], s{}",
            WEIGHTS + t,
            BIAS_POINTER + 1,
            OFFSETS + t
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for t in 0..tile {
        out.line(&format!(
            "v_add_f32 v{}, s{}, v{}",
            ACCUMULATORS + t,
            WEIGHTS + t,
            ACCUMULATORS + t
        ));
    }
    out.label(".Lunbiased");
    out.comment("fusion F1: the Relu select on every channel");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        RELU.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunrectified");
    for t in 0..tile {
        relu(out, ACCUMULATORS + t);
    }
    out.label(".Lunrectified");
    // the offsets and the weights are spent after the bias: the tail's scalars
    let channels: Vec<Vec<u32>> = (0..tile).map(|t| vec![ACCUMULATORS + t]).collect();
    tail(
        out,
        &TailRegisters {
            values: &channels,
            vector: [IN_ROW, ROW_OFFSET],
            sigmoid: SILU_SCRATCH,
            head: OFFSETS,
            record: OFFSETS + 4,
            operands: WEIGHTS,
            bytes: OFFSETS + 8,
            work: OFFSETS + 9,
            flags: FLAGS,
            sum: None,
        },
        &|out, t, into| {
            out.line(&format!("s_min_u32 s{into}, {t}, s{LAST}"));
            out.line(&format!("s_add_u32 s{into}, s{into}, s{FIRST_OUTPUT}"));
        },
        ".Lafter_done",
    );
    out.label(".Lafter_done");
    // the window's registers v22 to v30 are spent after the walk; v31 is the last of the 32
    const { assert!(SILU_VALUE == SILU_SCRATCH + SIGMOID_SCRATCH && SILU_VALUE < 32) };
    let values: Vec<u32> = (0..tile).map(|t| ACCUMULATORS + t).collect();
    silu(
        out,
        &values,
        SILU_SCRATCH,
        SILU_VALUE,
        SCRATCH,
        FLAGS,
        ".Lstore",
    );
    out.label(".Lstore");
    out.line(&format!("v_lshlrev_b32 v{STORE}, 2, v{PIXEL}"));
    for t in 0..tile {
        if tile > 1 {
            out.line(&format!("s_cmp_le_u32 s{VALID}, {t}"));
            out.line("s_cbranch_scc1 .Ldone");
        }
        out.line(&format!(
            "global_store_dword v{STORE}, v{}, s[{DST}:{}]",
            ACCUMULATORS + t,
            DST + 1
        ));
        if t + 1 < tile {
            out.line(&format!(
                "v_add_nc_u32 v{STORE}, s{OUT_PLANE_BYTES}, v{STORE}"
            ));
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
}

/// **The patch matrix of a group-one Conv** (the YOLOX lowering of TF-P02-080):
/// `P[n, (c · kh + i) · kw + j, oh, ow]` is the input at row `oh · sh − pt + i · dh` and column
/// `ow · sw − pl + j · dw` of channel `c`, or `+0` where that position is padding. The tiled pointwise product over `P` with the weights read
/// as `[M, C · kh · kw]` walks exactly the direct program's terms in the direct program's order (input
/// channels, kernel rows, kernel columns ascending, a padding tap a product with `+0`), so the two answer
/// the same bits; this program only moves values (a load and a store, no arithmetic on them).
///
/// It reads the Conv's own block (see the table above; its first 144 bytes) with the channel tiles set to `C`: a
/// workgroup is `(n · C + c) · blocks + block`, 256 output pixels of one input channel, and a lane writes
/// its pixel's `kh · kw` patch rows, `Ho · Wo` elements apart.
pub fn patches() -> String {
    let mut out = Source::new(
        "graph_conv_patches_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph patch matrix of a group-one Conv-11, NCHW f32: lanes are output pixels, one input channel a workgroup row, the kernel rows and columns ascending at their dilated positions, each tap's input value (or +0 in the padding) stored to its patch row (c * kh + i) * kw + j; no arithmetic on the values.",
    );
    out.comment("the Conv's 144-byte block, the channel tiles set to C (see graph_conv.rs)");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x80");
    out.line(&format!(
        "s_load_dwordx2 s[{DILATION_ROW}:{DILATION_COLUMN}], s[0:1], 0x88"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup's block, input channel and batch (one group)");
    divide_scalar(
        &mut out,
        "ttmp9",
        BLOCKS_MAGIC,
        BLOCKS_SHIFT,
        QUOTIENT_BLOCKS,
    );
    out.line(&format!(
        "s_mul_i32 s{BLOCK}, s{QUOTIENT_BLOCKS}, s{BLOCKS}"
    ));
    out.line(&format!("s_sub_u32 s{BLOCK}, ttmp9, s{BLOCK}"));
    divide_scalar(
        &mut out,
        &format!("s{QUOTIENT_BLOCKS}"),
        TILES_MAGIC,
        TILES_SHIFT,
        QUOTIENT_TILES,
    );
    out.line(&format!(
        "s_mul_i32 s{TILE_INDEX}, s{QUOTIENT_TILES}, s{TILES}"
    ));
    out.line(&format!(
        "s_sub_u32 s{TILE_INDEX}, s{QUOTIENT_BLOCKS}, s{TILE_INDEX}"
    ));
    divide_scalar(
        &mut out,
        &format!("s{QUOTIENT_TILES}"),
        GROUPS_MAGIC,
        GROUPS_SHIFT,
        BATCH,
    );
    out.comment("s47 = (n * C + c): x moves to that input plane");
    out.line(&format!("s_mul_i32 s{PLANE}, s{HEIGHT}, s{WIDTH}"));
    out.line(&format!("s_mul_i32 s{FIRST_OUTPUT}, s{BATCH}, s{CHANNELS}"));
    out.line(&format!(
        "s_add_u32 s{FIRST_OUTPUT}, s{FIRST_OUTPUT}, s{TILE_INDEX}"
    ));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{FIRST_OUTPUT}, s{PLANE}"));
    out.line(&format!("s_lshl_b32 s{SCRATCH}, s{SCRATCH}, 2"));
    out.line(&format!("s_add_u32 s{X}, s{X}, s{SCRATCH}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.comment("dst moves to patch row (n * C + c) * kh * kw; a row further is s55 bytes");
    out.line(&format!(
        "s_mul_i32 s{OUT_PLANE}, s{OUT_HEIGHT}, s{OUT_WIDTH}"
    ));
    out.line(&format!(
        "s_mul_i32 s{KERNEL}, s{KERNEL_ROWS}, s{KERNEL_COLUMNS}"
    ));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{FIRST_OUTPUT}, s{KERNEL}"));
    out.line(&format!("s_mul_i32 s{SCRATCH}, s{SCRATCH}, s{OUT_PLANE}"));
    out.line(&format!("s_lshl_b32 s{SCRATCH}, s{SCRATCH}, 2"));
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s{SCRATCH}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.line(&format!("s_lshl_b32 s{OUT_PLANE_BYTES}, s{OUT_PLANE}, 2"));
    out.comment("the pixel this lane writes, and its bound");
    out.line(&format!(
        "s_lshl_b32 s{PIXEL_BASE}, s{BLOCK}, {THREADS_SHIFT}"
    ));
    out.line(&format!("v_add_nc_u32 v{PIXEL}, s{PIXEL_BASE}, v0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{OUT_PLANE}, v{PIXEL}"));
    out.line(&format!("s_and_saveexec_b32 s{ENTRY}, vcc_lo"));
    out.line("s_cbranch_execz .Ldone");
    window(&mut out);
    out.line(&format!("v_lshlrev_b32 v{STORE}, 2, v{PIXEL}"));
    out.comment("kernel rows, kernel columns ascending: one patch row a tap");
    out.line(&format!("s_mov_b32 s{ROW}, 0"));
    out.label(".Lrow");
    out.line(&format!(
        "s_mul_i32 s{ROW_DILATED}, s{ROW}, s{DILATION_ROW}"
    ));
    kernel_row(&mut out, &format!("s{ROW_DILATED}"), false);
    out.line(&format!("s_mov_b32 s{COLUMN}, 0"));
    out.label(".Lcolumn");
    out.line(&format!(
        "s_mul_i32 s{COLUMN_DILATED}, s{COLUMN}, s{DILATION_COLUMN}"
    ));
    tap(&mut out, &format!("s{COLUMN_DILATED}"), ".Ltapped", false);
    // the load alone: the stores before it write other rows and need no wait
    out.line("s_wait_loadcnt 0x0");
    out.line(&format!(
        "global_store_dword v{STORE}, v{VALUE}, s[{DST}:{}]",
        DST + 1
    ));
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s{OUT_PLANE_BYTES}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.line(&format!("s_add_u32 s{COLUMN}, s{COLUMN}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{COLUMN}, s{KERNEL_COLUMNS}"));
    out.line("s_cbranch_scc1 .Lcolumn");
    out.line(&format!("s_add_u32 s{ROW}, s{ROW}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{ROW}, s{KERNEL_ROWS}"));
    out.line("s_cbranch_scc1 .Lrow");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The transposed convolution's flag word: a bias is read (the backend's `GRAPH_CONV_TRANSPOSE_BIAS`).
pub const TRANSPOSE_BIAS: u32 = 1;

/// Input channels one pass of [`transpose`]'s loop loads before it accumulates them.
const TRANSPOSE_BATCH: u32 = 4;

/// **ConvTranspose-11 of the admitted subset** (`convtranspose-11-s10-v1`): one group, no
/// padding, kernel equal to stride, so output pixel `(oh, ow)` of channel `m` has one term an
/// input channel, `x[n, c, oh / kh, ow / kw] · w[c, m, oh mod kh, ow mod kw]`. One output element a
/// thread.
///
/// Kernarg block (128 bytes; the backend's `graph_program::ConvTransposeArguments`): `dst`, `x`,
/// `w`, `bias` (8 each, `bias` zero when absent), then `count`, the flags ([`TRANSPOSE_BIAS`]),
/// `C`, `H · W`, `M · kh · kw`, `C · H · W`, `W`, then `Wo`, `Ho`, `M`, `kh` and `kw` as a
/// multiplier, a shift and the divisor each, and two words of padding.
///
/// The oracle's order: the accumulator starts at `+0` and takes `acc = f32(acc + f32(x · w))`
/// over `c` ascending (a `v_mul_f32` then a `v_add_f32`, never fused), then the bias is added.
pub fn transpose() -> String {
    let mut out = Source::new(
        "graph_conv_transpose_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph ConvTranspose-11 with kernel equal to stride, one group and no padding, NCHW f32: one output a thread, one term an input channel accumulated from +0 in ascending order as acc + f32(x * w), then the bias, single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] x, s[8:9] w, s[10:11] bias, s12 count, s13 flags, s14 C");
    out.comment("s15 H*W, s16 M*kh*kw, s17 C*H*W, s18 W, s19/s20 Wo's divisor, s21 Wo");
    out.comment("s22/s23 Ho's divisor, s24 Ho, s25/s26 M's, s27 M, s28/s29 kh's, s30 kh");
    out.comment("s31/s32 kw's divisor, s33 kw");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 12, 36, 37);
    out.comment("i = ((n * M + m) * Ho + oh) * Wo + ow");
    divide_vector(&mut out, 1, 19, 20, 2);
    out.line("v_mul_lo_u32 v3, v2, s21");
    out.line("v_sub_nc_u32 v3, v1, v3");
    divide_vector(&mut out, 2, 22, 23, 4);
    out.line("v_mul_lo_u32 v5, v4, s24");
    out.line("v_sub_nc_u32 v5, v2, v5");
    divide_vector(&mut out, 4, 25, 26, 6);
    out.line("v_mul_lo_u32 v7, v6, s27");
    out.line("v_sub_nc_u32 v7, v4, v7");
    out.comment("ih = oh / kh, th = oh mod kh; iw = ow / kw, tw = ow mod kw");
    divide_vector(&mut out, 5, 28, 29, 8);
    out.line("v_mul_lo_u32 v9, v8, s30");
    out.line("v_sub_nc_u32 v9, v5, v9");
    divide_vector(&mut out, 3, 31, 32, 10);
    out.line("v_mul_lo_u32 v11, v10, s33");
    out.line("v_sub_nc_u32 v11, v3, v11");
    out.comment("v12 = x[n, 0, ih, iw] = n * C*H*W + ih * W + iw, as bytes");
    out.line("v_mul_lo_u32 v12, v6, s17");
    out.line("v_mul_lo_u32 v13, v8, s18");
    out.line("v_add_nc_u32 v12, v12, v13");
    out.line("v_add_nc_u32 v12, v12, v10");
    out.line("v_lshlrev_b32 v12, 2, v12");
    out.comment("v13 = w[0, m, th, tw] = (m * kh + th) * kw + tw, as bytes");
    out.line("v_mul_lo_u32 v13, v7, s30");
    out.line("v_add_nc_u32 v13, v13, v9");
    out.line("v_mul_lo_u32 v13, v13, s33");
    out.line("v_add_nc_u32 v13, v13, v11");
    out.line("v_lshlrev_b32 v13, 2, v13");
    out.comment("the channel strides in bytes");
    out.line("s_lshl_b32 s38, s15, 2");
    out.line("s_lshl_b32 s39, s16, 2");
    out.comment("acc = +0; c ascending");
    out.line("v_mov_b32 v14, 0");
    out.line("s_mov_b32 s40, s14");
    out.label(".Lbatch");
    out.line(&format!("s_cmp_lt_u32 s40, {TRANSPOSE_BATCH}"));
    out.line("s_cbranch_scc1 .Ltail");
    for k in 0..TRANSPOSE_BATCH {
        let (x, w) = (15 + 2 * k, 16 + 2 * k);
        out.line(&format!("global_load_dword v{x}, v12, s[6:7]"));
        out.line(&format!("global_load_dword v{w}, v13, s[8:9]"));
        out.line("v_add_nc_u32 v12, s38, v12");
        out.line("v_add_nc_u32 v13, s39, v13");
    }
    out.line("s_waitcnt vmcnt(0)");
    for k in 0..TRANSPOSE_BATCH {
        let (x, w) = (15 + 2 * k, 16 + 2 * k);
        out.line(&format!("v_mul_f32 v{x}, v{x}, v{w}"));
        out.line(&format!("v_add_f32 v14, v14, v{x}"));
    }
    out.line(&format!("s_sub_u32 s40, s40, {TRANSPOSE_BATCH}"));
    out.line("s_branch .Lbatch");
    out.label(".Ltail");
    out.line("s_cmp_eq_u32 s40, 0");
    out.line("s_cbranch_scc1 .Lbias");
    out.line("global_load_dword v15, v12, s[6:7]");
    out.line("global_load_dword v16, v13, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_mul_f32 v15, v15, v16");
    out.line("v_add_f32 v14, v14, v15");
    out.line("v_add_nc_u32 v12, s38, v12");
    out.line("v_add_nc_u32 v13, s39, v13");
    out.line("s_sub_u32 s40, s40, 1");
    out.line("s_branch .Ltail");
    out.label(".Lbias");
    out.line(&format!("s_and_b32 s41, s13, {TRANSPOSE_BIAS}"));
    out.line("s_cmp_eq_u32 s41, 0");
    out.line("s_cbranch_scc1 .Lstore");
    out.line("v_lshlrev_b32 v15, 2, v7");
    out.line("global_load_dword v16, v15, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v14, v14, v16");
    out.label(".Lstore");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v14, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Output channels and pixels of one [`pointwise_tiled`] workgroup's tile. 32 since the TF-P02-082
/// performance slice: the 64 x 64 tile of 256 lanes it replaced left most of the R9700's SIMDs idle on
/// a Conv with few outputs (the Supertonic estimator's 2048 -> 512 on 2 x 160 pixels was 48 workgroups),
/// and lost on every Supertonic shape, the vocoder's 960-pixel ones included.
pub const POINTWISE_TILE: u32 = 32;
/// Lanes of one [`pointwise_tiled`] workgroup: four by four outputs a lane.
pub const POINTWISE_THREADS: u32 = PointwiseTile::TILE.lanes();
/// Input channels one pass of a tiled pointwise product stages in local memory.
pub const POINTWISE_TILE_CHUNK: u32 = 16;
/// Local memory of [`pointwise_tiled`]: the input chunk `[16][32]` and the weight chunk's 16 padded rows.
pub const POINTWISE_GROUP_SEGMENT: u32 = PointwiseTile::TILE.group_segment();
/// Channels a tiled product reads from local memory before it waits for the first of them.
const POINTWISE_UNROLL: u32 = 4;

/// **The geometry of a tiled pointwise product**: a square tile of `side` output channels by `side`
/// pixels, four by four a lane, so `(side / 4)²` lanes a workgroup; the input chunk's 16 rows of `side`
/// pixels and the weight chunk's 16 rows of `side` output channels are staged by every lane alike.
#[derive(Clone, Copy)]
struct PointwiseTile {
    side: u32,
}

impl PointwiseTile {
    const TILE: Self = Self {
        side: POINTWISE_TILE,
    };

    /// Lanes of the workgroup: `(side / 4)²`.
    const fn lanes(self) -> u32 {
        (self.side / 4) * (self.side / 4)
    }

    /// Lanes of one row of the lane grid (`tx` runs over them).
    const fn grid(self) -> u32 {
        self.side / 4
    }

    /// Values of each staged chunk (input or weights) one lane loads: `16 · side / lanes`.
    const fn per_lane(self) -> u32 {
        POINTWISE_TILE_CHUNK * self.side / self.lanes()
    }

    /// Bytes of one staged weight row: `side` output channels and sixteen bytes of padding, so the
    /// sixteen lanes of a half wave storing one output channel's sixteen input channels hit sixteen
    /// different banks, and a row still starts on a 16-byte boundary for the walk's 16-byte reads.
    const fn weight_row(self) -> u32 {
        self.side * 4 + 16
    }

    /// Where the weight chunk starts in local memory: after the input chunk.
    const fn weights_at(self) -> u32 {
        POINTWISE_TILE_CHUNK * self.side * 4
    }

    const fn group_segment(self) -> u32 {
        self.weights_at() + POINTWISE_TILE_CHUNK * self.weight_row()
    }

    /// The staging registers of the chunk's input values (`per_lane` of them), then of its weights.
    fn staging(self) -> (Vec<u32>, Vec<u32>) {
        if self.per_lane() == 4 {
            ((7..11).collect(), (11..15).collect())
        } else {
            ((7..15).collect(), (24..32).collect())
        }
    }
}

// The tiled product's registers. **Every dual-issue pair reads four different register banks** (a
// bank is the register number mod 4; on the R9700 a pair two of whose sources share a bank issues
// slower than two single instructions, measured in the TF-P02-082 performance slice): pixels sit in
// banks 0 and 1, weights in 2 and 3, accumulators in 0 and 1, products in 2 and 3.
const TILE_X_POINTER: u32 = 22;
const TILE_W_POINTER: u32 = 23;
/// The lane's first pixel (`p0 + 4 tx`) and first output channel (`m0 + 4 ty`), read by the epilogue.
const TILE_PIXEL: u32 = 64;
const TILE_CHANNEL: u32 = 65;
/// The operand sets of a walk: set `s` is `v[96 + 8s .. 104 + 8s)`.
const TILE_OPERANDS: u32 = 96;

/// The accumulator of output `k = 4i + j` (channel `i`, pixel `j` of the lane's four by four): bank
/// `i mod 2`, in banks 0 and 1 of `v32`–`v63`.
const fn accumulator(k: u32) -> u32 {
    let (i, j) = (k / 4, k % 4);
    32 + 4 * (2 * j + i / 2) + i % 2
}

/// The product `k = 4i + j` of a walk's channel: bank `2 + j mod 2`, in banks 2 and 3 of `v32`–`v63`
/// for an even channel and of `v64`–`v95` for an odd one, so a channel's products are made while the
/// previous channel's are summed.
const fn product(channel: u32, k: u32) -> u32 {
    let (i, j) = (k / 4, k % 4);
    let span = if channel.is_multiple_of(2) { 32 } else { 64 };
    span + 4 * (2 * i + j / 2) + 2 + j % 2
}

/// Pixel `j` of operand set `set`: banks 0 and 1 (`x0 x1` then `x2 x3`, each pair one 8-byte read).
const fn pixel(set: u32, j: u32) -> u32 {
    TILE_OPERANDS + 8 * set + 4 * (j / 2) + j % 2
}

/// Weight `i` of operand set `set`: banks 2 and 3, beside the pixels.
const fn weight(set: u32, i: u32) -> u32 {
    TILE_OPERANDS + 8 * set + 2 + 4 * (i / 2) + i % 2
}

/// **The sum issued beside product `k = 4i + j`** in a dual-issue pair: output `(j ^ 1, i ^ 1)`. The
/// product reads banks `j mod 2` and `2 + i mod 2`; that sum reads its accumulator in bank `1 − j mod 2`
/// and the previous channel's product in bank `3 − i mod 2`, so the pair reads four banks, and it
/// writes registers of opposite parity (the product's is `j mod 2`). The map is a bijection, so each
/// accumulator takes exactly one term a channel.
const fn paired_sum(k: u32) -> u32 {
    let (i, j) = (k / 4, k % 4);
    4 * (j ^ 1) + (i ^ 1)
}

const _: () = {
    let mut k = 0;
    while k < 16 {
        let (i, j) = (k / 4, k % 4);
        let sum = paired_sum(k);
        let banks = [
            pixel(0, j) % 4,
            weight(0, i) % 4,
            accumulator(sum) % 4,
            product(0, sum) % 4,
        ];
        assert!(banks[0] != banks[1] && banks[0] != banks[2] && banks[0] != banks[3]);
        assert!(banks[1] != banks[2] && banks[1] != banks[3] && banks[2] != banks[3]);
        assert!(product(1, k) % 2 != accumulator(sum) % 2);
        assert!(product(0, k) % 2 != accumulator(sum) % 2);
        k += 1;
    }
};

/// Registers of the fast staging ([`pointwise_fast_setup`]): the lane's input offsets (one a pass) and
/// weight offsets (one a pass), and its two local store addresses; banks 0 and 1 of `v64`–`v95`, which
/// the odd channels' products (banks 2 and 3) leave free.
const FAST_X_OFFSET: [u32; 2] = [68, 69];
const FAST_W_OFFSET: [u32; 2] = [72, 73];
const FAST_X_STORE: u32 = 76;
const FAST_W_STORE: u32 = 77;
/// `s57` is zero when the chunk last loaded staged through the fast road (its stores read it); `s59` is
/// a chunk's step of the input offsets (`16 · P · 4` bytes).
const FAST_FLAG: u32 = 57;
const FAST_X_STEP: u32 = 59;
/// `s68` is the fast road's limit: a chunk whose `c0 + 16` is at most it stages through the fast road.
const FAST_LIMIT: u32 = 68;
/// The lanes whose output channel is real, one mask a pass of the fast weight loads.
const FAST_W_MASK: [u32; 2] = [72, 73];

impl PointwiseTile {
    /// Passes of the fast staging: 16-byte reads of four pixels (or four input channels of one output
    /// channel), `lanes` of them a pass, `16 · side / 4` of them a chunk.
    const fn fast_passes(self) -> u32 {
        POINTWISE_TILE_CHUNK * self.side / 4 / self.lanes()
    }

    /// The fast staging's registers: four a pass for the inputs, then four a pass for the weights (the
    /// same registers [`Self::staging`] names, in groups of four).
    fn fast_staging(self) -> (Vec<u32>, Vec<u32>) {
        let (inputs, weights) = self.staging();
        let quads = |values: Vec<u32>| values.chunks(4).map(|quad| quad[0]).collect::<Vec<_>>();
        (quads(inputs), quads(weights))
    }
}

/// **The row convolution's registers** (a Conv of one input row, `kh = 1`, `H = 1`, with `kw` taps at
/// dilation `dw` and left padding `pl`; the pointwise program runs it as a product over `K = C · kw`
/// virtual input channels `v = c · kw + t`, the oracle's channel-then-tap order). `s60` is the input
/// plane `H · W` (equal to the output plane `P` for a pointwise Conv), `s61` is `K`, `s62` is nonzero
/// for a row convolution (`(kw − 1) | pl | (Wo ^ W)`: more than one tap, or padding on either side), `s63` the bytes a virtual channel's input row moves when
/// its tap wraps to the next channel (`(W − kw · dw) · 4`), `s64`/`s65` the tap and the bytes sixteen
/// virtual channels move (`16 mod kw`; `(⌊16 / kw⌋ · W + (16 mod kw) · dw) · 4`), `s66`/`s67` the same
/// for two, and `s100`/`s101` the dilations.
const TILE_PLANE_IN: u32 = 60;
const TILE_K: u32 = 61;
const TILE_ROW: u32 = 62;
const ROW_WRAP: u32 = 63;
const ROW_TAP_16: u32 = 64;
const ROW_BYTES_16: u32 = 65;
const ROW_TAP_2: u32 = 66;
const ROW_BYTES_2: u32 = 67;
const ROW_DILATION: u32 = 101;
/// A row convolution's lane state, in the banks 0 and 1 of `v64`–`v95` the odd channels' products leave
/// free: the fast road's tap of each pass (`v80`, `v81`; its byte offset is the pass's input offset),
/// the general road's tap and row bytes of its first value (`v84`, `v85`), the running pair of a chunk's
/// later values (`v88`, `v89`), and the lane's pixel less `pl` (`v92`) and its bytes (`v93`).
const ROW_FAST_TAP: [u32; 2] = [80, 81];
const ROW_TAP: u32 = 84;
const ROW_BASE: u32 = 85;
const ROW_RUN_TAP: u32 = 88;
const ROW_RUN_BASE: u32 = 89;
const ROW_COLUMN: u32 = 92;
const ROW_COLUMN_BYTES: u32 = 93;

/// `s{quotient}`, `s{remainder}` = `numerator` divided by `kw` (`s19`), by subtraction: `kw` is a
/// kernel width, so the loop is short and runs once a workgroup.
fn row_divide(out: &mut Source, numerator: u32, quotient: u32, remainder: u32, label: &str) {
    out.line(&format!("s_mov_b32 s{quotient}, 0"));
    out.line(&format!("s_mov_b32 s{remainder}, {numerator}"));
    out.label(&format!(".Lrow_divide_{label}"));
    out.line(&format!("s_cmp_lt_u32 s{remainder}, s{KERNEL_COLUMNS}"));
    out.line(&format!("s_cbranch_scc1 .Lrow_divided_{label}"));
    out.line(&format!(
        "s_sub_u32 s{remainder}, s{remainder}, s{KERNEL_COLUMNS}"
    ));
    out.line(&format!("s_add_u32 s{quotient}, s{quotient}, 1"));
    out.line(&format!("s_branch .Lrow_divide_{label}"));
    out.label(&format!(".Lrow_divided_{label}"));
}

/// `s{bytes}` = `(q · W + t · dw) · 4`, the bytes `q` channels and `t` taps further.
fn row_bytes(out: &mut Source, quotient: u32, tap: u32, bytes: u32) {
    out.line(&format!("s_mul_i32 s{bytes}, s{quotient}, s{WIDTH}"));
    out.line(&format!("s_mul_i32 s70, s{tap}, s{ROW_DILATION}"));
    out.line(&format!("s_add_u32 s{bytes}, s{bytes}, s70"));
    out.line(&format!("s_lshl_b32 s{bytes}, s{bytes}, 2"));
}

/// A lane's virtual channel `v{tap}` (with `v{base}` = its tap's bytes `t · dw · 4`, channel zero)
/// split into its channel and tap: while the tap is at least `kw`, the tap loses `kw` and the bytes
/// move one channel on and back over `kw` taps (`s63`).
fn row_split(out: &mut Source, tap: u32, base: u32, label: &str) {
    out.label(&format!(".Lrow_split_{label}"));
    out.line(&format!("v_cmp_le_u32 vcc_lo, s{KERNEL_COLUMNS}, v{tap}"));
    out.line("s_cmp_eq_u32 vcc_lo, 0");
    out.line(&format!("s_cbranch_scc1 .Lrow_split_done_{label}"));
    out.line("s_and_saveexec_b32 s54, vcc_lo");
    out.line(&format!(
        "v_subrev_nc_u32 v{tap}, s{KERNEL_COLUMNS}, v{tap}"
    ));
    out.line(&format!("v_add_nc_u32 v{base}, s{ROW_WRAP}, v{base}"));
    out.line("s_mov_b32 exec_lo, s54");
    out.line(&format!("s_branch .Lrow_split_{label}"));
    out.label(&format!(".Lrow_split_done_{label}"));
}

/// A lane's virtual channel `(v{tap}, v{bytes})` moved on by the constant step `s{step_tap}`,
/// `s{step_bytes}` (a tap below `kw` and its bytes), wrapping to the next channel at `kw`.
fn row_step(out: &mut Source, tap: u32, bytes: u32, step_tap: u32, step_bytes: u32) {
    out.line(&format!("v_add_nc_u32 v{tap}, s{step_tap}, v{tap}"));
    out.line(&format!("v_add_nc_u32 v{bytes}, s{step_bytes}, v{bytes}"));
    out.line(&format!("v_cmp_le_u32 vcc_lo, s{KERNEL_COLUMNS}, v{tap}"));
    out.line("s_and_saveexec_b32 s54, vcc_lo");
    out.line(&format!(
        "v_subrev_nc_u32 v{tap}, s{KERNEL_COLUMNS}, v{tap}"
    ));
    out.line(&format!("v_add_nc_u32 v{bytes}, s{ROW_WRAP}, v{bytes}"));
    out.line("s_mov_b32 exec_lo, s54");
}

/// **A row convolution's constants and its general road's lane state**, once a workgroup (skipped for a
/// pointwise Conv).
fn row_setup(out: &mut Source) {
    out.comment(
        "a row convolution (kw > 1 or pl > 0): its steps over the virtual channels c * kw + t",
    );
    out.line(&format!("s_cmp_eq_u32 s{TILE_ROW}, 0"));
    out.line("s_cbranch_scc1 .Lrow_setup_done");
    out.line(&format!(
        "s_mul_i32 s70, s{KERNEL_COLUMNS}, s{ROW_DILATION}"
    ));
    out.line(&format!("s_sub_u32 s{ROW_WRAP}, s{WIDTH}, s70"));
    out.line(&format!("s_lshl_b32 s{ROW_WRAP}, s{ROW_WRAP}, 2"));
    row_divide(out, POINTWISE_TILE_CHUNK, 71, ROW_TAP_16, "chunk");
    row_bytes(out, 71, ROW_TAP_16, ROW_BYTES_16);
    row_divide(out, 2, 71, ROW_TAP_2, "pair");
    row_bytes(out, 71, ROW_TAP_2, ROW_BYTES_2);
    out.comment(
        "the general road: the first value's virtual channel v4, and the lane's column p - pl",
    );
    out.line(&format!("v_mov_b32 v{ROW_TAP}, v4"));
    out.line(&format!(
        "v_mul_u32_u24 v{ROW_BASE}, s{ROW_DILATION}, v{ROW_TAP}"
    ));
    out.line(&format!("v_lshlrev_b32 v{ROW_BASE}, 2, v{ROW_BASE}"));
    row_split(out, ROW_TAP, ROW_BASE, "general");
    out.line(&format!("v_subrev_nc_u32 v{ROW_COLUMN}, s{PAD_LEFT}, v3"));
    out.line(&format!(
        "v_lshlrev_b32 v{ROW_COLUMN_BYTES}, 2, v{ROW_COLUMN}"
    ));
    out.label(".Lrow_setup_done");
}

/// **Which chunks of the workgroup stage through the fast road**, and its offsets where any does. The
/// fast road reads a chunk with 16-byte loads at offsets that step by a constant a chunk (four
/// consecutive pixels of one input channel, four consecutive input channels of one output channel,
/// aligned to 4 bytes only); the general road reads one masked 4-byte load a value. A chunk takes the
/// fast road while every byte it reads lies in the tensors, which [`FAST_LIMIT`] says in channels:
///
/// - a pointwise product: every whole chunk (`c0 + 16 ≤ K`) of a pixel block inside the plane. A block
///   that passes the plane (`p0 + side > P`) reads, in the lanes past `P`, the first pixels of the
///   channels that follow (the next one, or the next `side − 1` at most where the plane is narrower
///   than a tile), values no real output takes, so only the chunks that hold the plane's last channel
///   (its last `side − 1` channels on such a plane) are the general road's. The lanes of an output
///   channel past `M` load no weights and stage zeros ([`FAST_W_MASK`]);
/// - a row convolution: all chunks or none, an interior tile (`p0 + side ≤ P`, `m0 + side ≤ M`) of a
///   Conv whose `P` is a multiple of 4 and `K` of 16 and whose every tap reads inside the row
///   (`p0 ≥ pl` and `p0 + side + (kw − 1) · dw ≤ W + pl`).
///
/// The fast chunks are the first ones, so the offsets step from the start and the general road, which
/// reads from the chunk's channel, takes over once. Both roads stage the same values at the same
/// places of local memory wherever a real output reads them, so the walk does not know which one ran.
///
/// Measured on the R9700 (YOLOX-tiny, 2026-11-30): a 13 x 13 plane has no pixel count of four, so every
/// chunk of its convolutions took the general road, sixteen loads and sixteen stores a lane.
fn pointwise_fast_setup(out: &mut Source, tile: PointwiseTile) {
    let side = tile.side;
    out.comment(&format!(
        "s{FAST_LIMIT} = the fast road's limit: a chunk with c0 + 16 <= s{FAST_LIMIT} stages through 16-byte loads"
    ));
    out.line(&format!("s_cmp_lg_u32 s{TILE_ROW}, 0"));
    out.line("s_cbranch_scc1 .Lfast_limit_row");
    out.line(&format!("s_mov_b32 s{FAST_LIMIT}, s{TILE_K}"));
    out.line(&format!("s_add_u32 s59, s45, {side}"));
    out.line("s_cmp_gt_u32 s59, s44");
    out.line("s_cbranch_scc0 .Lfast_limit_done");
    out.comment(
        "the block passes the plane: the chunks of the last channel (the last side - 1 of a plane under a tile) are the general road's",
    );
    out.line(&format!("s_cmp_ge_u32 s44, {side}"));
    out.line(&format!("s_cselect_b32 s59, 1, {}", side - 1));
    out.line(&format!("s_min_u32 s59, s59, s{TILE_K}"));
    out.line(&format!("s_sub_u32 s{FAST_LIMIT}, s{TILE_K}, s59"));
    out.line("s_branch .Lfast_limit_done");
    out.label(".Lfast_limit_row");
    out.comment("a row convolution: P % 4, K % 16, an interior tile, taps inside the row");
    out.line("s_and_b32 s58, s44, 3");
    out.line(&format!("s_and_b32 s59, s{TILE_K}, 15"));
    out.line("s_or_b32 s58, s58, s59");
    out.line(&format!("s_add_u32 s59, s45, {side}"));
    out.line("s_cmp_gt_u32 s59, s44");
    out.line("s_cselect_b32 s59, 1, 0");
    out.line("s_or_b32 s58, s58, s59");
    out.line(&format!("s_add_u32 s59, s46, {side}"));
    out.line(&format!("s_cmp_gt_u32 s59, s{OUTPUTS}"));
    out.line("s_cselect_b32 s59, 1, 0");
    out.line(&format!("s_or_b32 s{FAST_FLAG}, s58, s59"));
    out.line(&format!("s_cmp_lt_u32 s45, s{PAD_LEFT}"));
    out.line("s_cselect_b32 s59, 1, 0");
    out.line(&format!("s_or_b32 s{FAST_FLAG}, s{FAST_FLAG}, s59"));
    out.line(&format!("s_sub_u32 s58, s{KERNEL_COLUMNS}, 1"));
    out.line(&format!("s_mul_i32 s58, s58, s{ROW_DILATION}"));
    out.line("s_add_u32 s58, s58, s45");
    out.line(&format!("s_add_u32 s58, s58, {side}"));
    out.line(&format!("s_add_u32 s59, s{WIDTH}, s{PAD_LEFT}"));
    out.line("s_cmp_gt_u32 s58, s59");
    out.line("s_cselect_b32 s59, 1, 0");
    out.line(&format!("s_or_b32 s{FAST_FLAG}, s{FAST_FLAG}, s59"));
    out.line(&format!("s_cmp_eq_u32 s{FAST_FLAG}, 0"));
    out.line(&format!("s_cselect_b32 s{FAST_LIMIT}, s{TILE_K}, 0"));
    out.label(".Lfast_limit_done");
    out.line(&format!(
        "s_cmp_lt_u32 s{FAST_LIMIT}, {POINTWISE_TILE_CHUNK}"
    ));
    out.line("s_cbranch_scc1 .Lfast_setup_done");
    let groups = side / 4;
    let (group_shift, rows) = (groups.trailing_zeros(), tile.lanes() / groups);
    out.comment(&format!(
        "inputs: row lane >> {group_shift} (+ {rows} a pass), pixels p0 + 4 (lane & {}) .. + 3",
        groups - 1
    ));
    out.line(&format!("v_and_b32 v16, {}, v0", groups - 1));
    out.line("v_lshlrev_b32 v16, 2, v16");
    out.line("v_add_nc_u32 v16, s45, v16");
    out.line(&format!("s_cmp_lg_u32 s{TILE_ROW}, 0"));
    out.line("s_cbranch_scc1 .Lfast_row_inputs");
    out.line(&format!("v_lshrrev_b32 v15, {group_shift}, v0"));
    out.line(&format!("v_mul_lo_u32 v15, v15, s{TILE_PLANE_IN}"));
    out.line("v_add_nc_u32 v15, v15, v16");
    out.line(&format!("v_lshlrev_b32 v{}, 2, v15", FAST_X_OFFSET[0]));
    out.line(&format!("s_mul_i32 s58, s{TILE_PLANE_IN}, {}", rows * 4));
    for pass in 1..tile.fast_passes() {
        out.line(&format!(
            "v_add_nc_u32 v{}, s58, v{}",
            FAST_X_OFFSET[pass as usize],
            FAST_X_OFFSET[pass as usize - 1]
        ));
    }
    out.line(&format!(
        "s_mul_i32 s{FAST_X_STEP}, s{TILE_PLANE_IN}, {}",
        POINTWISE_TILE_CHUNK * 4
    ));
    out.line("s_branch .Lfast_weights");
    out.label(".Lfast_row_inputs");
    out.comment("a row convolution: each pass's virtual channel split into its channel and tap");
    out.line("v_subrev_nc_u32 v16, s23, v16");
    out.line("v_lshlrev_b32 v16, 2, v16");
    for pass in 0..tile.fast_passes() {
        let (tap, offset) = (ROW_FAST_TAP[pass as usize], FAST_X_OFFSET[pass as usize]);
        out.line(&format!("v_lshrrev_b32 v{tap}, {group_shift}, v0"));
        if pass > 0 {
            out.line(&format!("v_add_nc_u32 v{tap}, {}, v{tap}", rows * pass));
        }
        out.line(&format!("v_mul_u32_u24 v{offset}, s{ROW_DILATION}, v{tap}"));
        out.line(&format!("v_lshlrev_b32 v{offset}, 2, v{offset}"));
        row_split(out, tap, offset, &format!("fast{pass}"));
        out.line(&format!("v_add_nc_u32 v{offset}, v{offset}, v16"));
    }
    out.label(".Lfast_weights");
    let outputs = tile.lanes() / 4;
    out.comment(&format!(
        "weights: output m0 + (lane >> 2) (+ {outputs} a pass), inputs c0 + 4 (lane & 3) .. + 3"
    ));
    out.line("v_lshrrev_b32 v15, 2, v0");
    out.line("v_add_nc_u32 v15, s46, v15");
    for pass in 0..tile.fast_passes() {
        out.line(&format!("v_add_nc_u32 v16, {}, v15", outputs * pass));
        out.line(&format!(
            "v_cmp_gt_u32_e64 s{}, s{OUTPUTS}, v16",
            FAST_W_MASK[pass as usize]
        ));
    }
    out.comment("a lane past M loads nothing: its weights stay the zeros written here");
    for value in tile.staging().1 {
        out.line(&format!("v_mov_b32 v{value}, 0"));
    }
    out.line(&format!("v_mul_lo_u32 v15, v15, s{TILE_K}"));
    out.line("v_and_b32 v16, 3, v0");
    out.line("v_lshlrev_b32 v16, 2, v16");
    out.line("v_add_nc_u32 v15, v15, v16");
    out.line(&format!("v_lshlrev_b32 v{}, 2, v15", FAST_W_OFFSET[0]));
    out.line(&format!("s_mul_i32 s58, s{TILE_K}, {}", outputs * 4));
    for pass in 1..tile.fast_passes() {
        out.line(&format!(
            "v_add_nc_u32 v{}, s58, v{}",
            FAST_W_OFFSET[pass as usize],
            FAST_W_OFFSET[pass as usize - 1]
        ));
    }
    out.comment(
        "local stores: the inputs at 16 lane, the weights at 4 (lane & 3) rows + 4 (lane >> 2)",
    );
    out.line(&format!("v_lshlrev_b32 v{FAST_X_STORE}, 4, v0"));
    out.line("v_and_b32 v15, 3, v0");
    out.line(&format!(
        "v_mul_u32_u24 v15, {}, v15",
        4 * tile.weight_row()
    ));
    out.line("v_lshrrev_b32 v16, 2, v0");
    out.line("v_lshlrev_b32 v16, 2, v16");
    out.line(&format!("v_add_nc_u32 v{FAST_W_STORE}, v15, v16"));
    out.label(".Lfast_setup_done");
}

/// The chunk's loads through the road its channels take (`site` names the labels): the fast road while
/// `c0 + 16` is within [`FAST_LIMIT`], the general one after.
fn pointwise_stage_loads(out: &mut Source, rows: &mut Source, tile: PointwiseTile, site: &str) {
    out.comment("the chunk's road: fast while c0 + 16 is within the limit");
    out.line(&format!("s_add_u32 s58, s47, {POINTWISE_TILE_CHUNK}"));
    out.line(&format!("s_cmp_gt_u32 s58, s{FAST_LIMIT}"));
    out.line(&format!("s_cselect_b32 s{FAST_FLAG}, 1, 0"));
    out.line(&format!("s_cbranch_scc1 .Lgeneral_loads_{site}"));
    out.comment("the fast road: 16-byte loads, then each offset steps one chunk");
    let (inputs, weights) = tile.fast_staging();
    for (pass, value) in inputs.iter().enumerate() {
        out.line(&format!(
            "global_load_b128 v[{value}:{}], v{}, s[{X}:{}]",
            value + 3,
            FAST_X_OFFSET[pass],
            X + 1
        ));
    }
    for (pass, value) in weights.iter().enumerate() {
        out.line(&format!("s_and_saveexec_b32 s54, s{}", FAST_W_MASK[pass]));
        out.line(&format!(
            "global_load_b128 v[{value}:{}], v{}, s[{W}:{}]",
            value + 3,
            FAST_W_OFFSET[pass],
            W + 1
        ));
        out.line("s_mov_b32 exec_lo, s54");
    }
    let passes = tile.fast_passes() as usize;
    for offset in &FAST_W_OFFSET[..passes] {
        out.line(&format!(
            "v_add_nc_u32 v{offset}, {}, v{offset}",
            POINTWISE_TILE_CHUNK * 4
        ));
    }
    out.line(&format!("s_cmp_lg_u32 s{TILE_ROW}, 0"));
    out.line(&format!("s_cbranch_scc1 .Lfast_row_step_{site}"));
    for offset in &FAST_X_OFFSET[..passes] {
        out.line(&format!(
            "v_add_nc_u32 v{offset}, s{FAST_X_STEP}, v{offset}"
        ));
    }
    out.label(&format!(".Lfast_row_stepped_{site}"));
    out.line(&format!("s_branch .Lloads_done_{site}"));
    rows.label(&format!(".Lfast_row_step_{site}"));
    for pass in 0..tile.fast_passes() as usize {
        row_step(
            rows,
            ROW_FAST_TAP[pass],
            FAST_X_OFFSET[pass],
            ROW_TAP_16,
            ROW_BYTES_16,
        );
    }
    rows.line(&format!("s_branch .Lfast_row_stepped_{site}"));
    out.label(&format!(".Lgeneral_loads_{site}"));
    pointwise_load_chunk(out, rows, tile, site);
    out.label(&format!(".Lloads_done_{site}"));
}

/// The chunk's stores into local memory through the road its loads took.
fn pointwise_stage_stores(out: &mut Source, tile: PointwiseTile) {
    let (lanes, weights_at) = (tile.lanes(), tile.weights_at());
    out.line(&format!("s_cmp_lg_u32 s{FAST_FLAG}, 0"));
    out.line("s_cbranch_scc1 .Lgeneral_stores");
    let (inputs, weights) = tile.fast_staging();
    let rows = lanes / (tile.side / 4);
    for (pass, value) in inputs.iter().enumerate() {
        out.line(&format!(
            "ds_store_b128 v{FAST_X_STORE}, v[{value}:{}] offset:{}",
            value + 3,
            pass as u32 * rows * tile.side * 4
        ));
    }
    for (pass, value) in weights.iter().enumerate() {
        for e in 0..4 {
            out.line(&format!(
                "ds_store_b32 v{FAST_W_STORE}, v{} offset:{}",
                value + e,
                weights_at + e * tile.weight_row() + pass as u32 * lanes
            ));
        }
    }
    out.line("s_branch .Lstores_done");
    out.label(".Lgeneral_stores");
    let (inputs, weights) = tile.staging();
    for (r, value) in inputs.iter().enumerate() {
        out.line(&format!(
            "ds_store_b32 v19, v{value} offset:{}",
            lanes * 4 * r as u32
        ));
    }
    for (r, value) in weights.iter().enumerate() {
        out.line(&format!(
            "ds_store_b32 v20, v{value} offset:{}",
            weights_at + lanes / 16 * 4 * r as u32
        ));
    }
    out.label(".Lstores_done");
}

/// Stages the input chunk starting at virtual channel `s47` and its weights into the tile's staging
/// registers (global loads, zero outside the tensors and, for a row convolution, outside the row);
/// waited for by the caller.
fn pointwise_load_chunk(out: &mut Source, rows_out: &mut Source, tile: PointwiseTile, site: &str) {
    let (inputs, weights) = tile.staging();
    let rows = tile.lanes() / tile.side;
    out.comment(&format!(
        "the input rows c0 + row + {rows}r at pixel p, zero outside"
    ));
    out.line("v_add_nc_u32 v16, s47, v4");
    out.line(&format!("s_cmp_lg_u32 s{TILE_ROW}, 0"));
    out.line(&format!("s_cbranch_scc1 .Lgeneral_row_inputs_{site}"));
    for (r, value) in inputs.iter().enumerate() {
        out.line(&format!("v_mov_b32 v{value}, 0"));
        out.line(&format!("v_add_nc_u32 v15, {}, v16", rows * r as u32));
        out.line(&format!("v_cmp_gt_u32_e64 vcc_lo, s{TILE_K}, v15"));
        out.line("s_and_b32 vcc_lo, vcc_lo, s53");
        out.line("s_and_saveexec_b32 s54, vcc_lo");
        out.line(&format!("v_mul_lo_u32 v15, v15, s{TILE_PLANE_IN}"));
        out.line("v_add_nc_u32 v15, v15, v3");
        out.line("v_lshlrev_b32 v15, 2, v15");
        out.line(&format!(
            "global_load_dword v{value}, v15, s[{X}:{}]",
            X + 1
        ));
        out.line("s_mov_b32 exec_lo, s54");
    }
    out.label(&format!(".Lgeneral_inputs_done_{site}"));
    rows_out.label(&format!(".Lgeneral_row_inputs_{site}"));
    rows_out.comment(&format!(
        "a row convolution: value r is virtual channel c0 + row + {rows}r, its column p - pl + t dw"
    ));
    rows_out.line(&format!("v_mov_b32 v{ROW_RUN_TAP}, v{ROW_TAP}"));
    rows_out.line(&format!("v_mov_b32 v{ROW_RUN_BASE}, v{ROW_BASE}"));
    for (r, value) in inputs.iter().enumerate() {
        if r > 0 {
            row_step(rows_out, ROW_RUN_TAP, ROW_RUN_BASE, ROW_TAP_2, ROW_BYTES_2);
        }
        rows_out.line(&format!("v_mov_b32 v{value}, 0"));
        rows_out.line(&format!("v_add_nc_u32 v15, {}, v16", rows * r as u32));
        rows_out.line(&format!("v_cmp_gt_u32_e64 vcc_lo, s{TILE_K}, v15"));
        rows_out.line(&format!(
            "v_mul_u32_u24 v17, s{ROW_DILATION}, v{ROW_RUN_TAP}"
        ));
        rows_out.line(&format!("v_add_nc_u32 v17, v17, v{ROW_COLUMN}"));
        rows_out.line(&format!("v_cmp_gt_u32_e64 s70, s{WIDTH}, v17"));
        rows_out.line("s_and_b32 vcc_lo, vcc_lo, s70");
        rows_out.line("s_and_b32 vcc_lo, vcc_lo, s53");
        rows_out.line("s_and_saveexec_b32 s54, vcc_lo");
        rows_out.line(&format!(
            "v_add_nc_u32 v15, v{ROW_RUN_BASE}, v{ROW_COLUMN_BYTES}"
        ));
        rows_out.line(&format!(
            "global_load_dword v{value}, v15, s[{X}:{}]",
            X + 1
        ));
        rows_out.line("s_mov_b32 exec_lo, s54");
    }
    row_step(rows_out, ROW_TAP, ROW_BASE, ROW_TAP_16, ROW_BYTES_16);
    rows_out.line(&format!("s_branch .Lgeneral_inputs_done_{site}"));
    let channels = tile.lanes() / 16;
    out.comment(&format!(
        "the weights of channels m0 + ch + {channels}r at input c0 + column, zero outside"
    ));
    out.line("v_add_nc_u32 v17, s47, v6");
    out.line(&format!("v_cmp_gt_u32_e64 s55, s{TILE_K}, v17"));
    for (r, value) in weights.iter().enumerate() {
        out.line(&format!("v_mov_b32 v{value}, 0"));
        out.line(&format!("v_add_nc_u32 v15, {}, v5", channels * r as u32));
        out.line(&format!("v_cmp_gt_u32_e64 vcc_lo, s{OUTPUTS}, v15"));
        out.line("s_and_b32 vcc_lo, vcc_lo, s55");
        out.line("s_and_saveexec_b32 s54, vcc_lo");
        out.line(&format!("v_mul_lo_u32 v15, v15, s{TILE_K}"));
        out.line("v_add_nc_u32 v15, v15, v17");
        out.line("v_lshlrev_b32 v15, 2, v15");
        out.line(&format!(
            "global_load_dword v{value}, v15, s[{W}:{}]",
            W + 1
        ));
        out.line("s_mov_b32 exec_lo, s54");
    }
}

/// One channel's sixteen terms from the operand set `set` (four pixels, then four weights): all the
/// products first, then the sums, each rounded on its own.
fn pointwise_terms(out: &mut Source, set: u32) {
    for k in 0..16 {
        out.line(&format!(
            "v_mul_f32 v{}, v{}, v{}",
            product(0, k),
            pixel(set, k % 4),
            weight(set, k / 4)
        ));
    }
    pointwise_last_sums(out, 0);
}

/// Channel `channel` of a walk, its operands in set `set`, as dual-issue pairs: its sixteen products
/// (pixel `j` times weight `i`, rounded) each beside one of the previous channel's sixteen sums into
/// the accumulators (rounded, never fused; [`paired_sum`]), so every accumulator still takes its terms
/// one channel after another in channel order. Channel zero has no previous channel in the walk: its
/// products issue alone.
fn pointwise_dual_terms(out: &mut Source, set: u32, channel: u32) {
    if channel == 0 {
        for k in 0..16 {
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v{}",
                product(0, k),
                pixel(set, k % 4),
                weight(set, k / 4)
            ));
        }
        return;
    }
    for k in 0..16 {
        let sum = paired_sum(k);
        out.line(&format!(
            "v_dual_mul_f32 v{}, v{}, v{} :: v_dual_add_f32 v{}, v{}, v{}",
            product(channel, k),
            pixel(set, k % 4),
            weight(set, k / 4),
            accumulator(sum),
            accumulator(sum),
            product(channel - 1, sum)
        ));
    }
}

/// The sums of channel `channel`'s products, alone (the last channel of a walk).
fn pointwise_last_sums(out: &mut Source, channel: u32) {
    for k in 0..16 {
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            accumulator(k),
            accumulator(k),
            product(channel, k)
        ));
    }
}

/// Channels of a whole chunk whose operands are in flight at once in [`pointwise_whole_chunk`]: eight
/// operand sets (`v96`–`v159`), each refilled with the channel eight further once it is consumed.
const POINTWISE_PIPELINE: u32 = 8;

/// Local reads of one channel's operands: two 8-byte reads of pixels, two of weights.
const READS_A_CHANNEL: u32 = 4;

/// **A whole chunk of [`POINTWISE_TILE_CHUNK`] channels as one software pipeline**: the local reads
/// of channel `t + 8` are issued as soon as channel `t`'s products are made (its operand set is free),
/// so a wave never waits on a read it could have issued earlier; each channel's products issue beside
/// the previous channel's sums (dual issue, see [`pointwise_dual_terms`]), and the last channel's sums
/// close the chunk. Every accumulator takes the chunk's channels one after another in channel order,
/// exactly as the channel-by-channel walk does.
fn pointwise_whole_chunk(out: &mut Source, tile: PointwiseTile) {
    let chunk = POINTWISE_TILE_CHUNK;
    let mut issued = 0_u32;
    let read = |out: &mut Source, channel: u32, issued: &mut u32| {
        pointwise_read(out, channel % POINTWISE_PIPELINE, channel, tile);
        *issued += READS_A_CHANNEL;
    };
    for channel in 0..POINTWISE_PIPELINE.min(chunk) {
        read(out, channel, &mut issued);
    }
    for channel in 0..chunk {
        // the reads of `channel` are done once at most the later ones are still in flight
        let later = issued - READS_A_CHANNEL * (channel + 1);
        out.line(&format!("s_wait_dscnt 0x{later:x}"));
        pointwise_dual_terms(out, channel % POINTWISE_PIPELINE, channel);
        if channel + POINTWISE_PIPELINE < chunk {
            read(out, channel + POINTWISE_PIPELINE, &mut issued);
        }
    }
    pointwise_last_sums(out, chunk - 1);
}

/// The local reads of one channel `offset` channels past the pointers into operand set `set`: pixels
/// `0 1` and `2 3`, weights `0 1` and `2 3`, each pair one 8-byte read into its banks.
fn pointwise_read(out: &mut Source, set: u32, offset: u32, tile: PointwiseTile) {
    let (x, w) = (
        offset * tile.side * 4,
        tile.weights_at() + offset * tile.weight_row(),
    );
    for half in 0..2 {
        let to = pixel(set, 2 * half);
        out.line(&format!(
            "ds_load_b64 v[{to}:{}], v{TILE_X_POINTER} offset:{}",
            to + 1,
            x + 8 * half
        ));
    }
    for half in 0..2 {
        let to = weight(set, 2 * half);
        out.line(&format!(
            "ds_load_b64 v[{to}:{}], v{TILE_W_POINTER} offset:{}",
            to + 1,
            w + 8 * half
        ));
    }
}

/// **The 1x1 pointwise Conv as a tiled product** (profile version 6, the Supertonic estimator's and
/// vocoder's 512 → 2048 and 2048 → 512 channel mixes): a workgroup of [`POINTWISE_THREADS`] lanes owns a
/// tile of [`POINTWISE_TILE`] output channels by [`POINTWISE_TILE`] pixels, four channels by four pixels a
/// lane in sixteen accumulators. The input channels are taken [`POINTWISE_TILE_CHUNK`] at a time: the
/// lanes stage the chunk's input rows and weight columns in local memory (16-byte loads at offsets that
/// step a chunk for every whole chunk whose reads lie in the tensors, one masked load a value for the
/// rest, [`pointwise_fast_setup`]; the next chunk's loads are issued before the current one is walked), then
/// every lane walks the chunk's channels in ascending order and takes `acc = f32(acc + f32(x · w))`
/// sixteen times a channel (never fused; a channel's products issue beside the previous channel's sums
/// as dual-issue pairs that read four different register banks, and a whole chunk is one software
/// pipeline of local reads). Only real channels are walked (the last chunk stops at `C`), so each
/// accumulator takes exactly the reference's terms in the reference's order; then the bias and the F1
/// Relu select, and one store a real output. The kernarg block is the Conv family's (144 bytes); its
/// pixel blocks and channel tiles are of [`POINTWISE_TILE`].
///
/// Since the TF-P02-082 performance slice the same program also runs **a row convolution** (one input
/// row, a kernel of one row, stride one, any width, dilation and padding: the product over the virtual
/// channels `c · kw + t` in the oracle's channel-then-tap order, the weights `[M][C][1][kw]` already in
/// that order) and **a MatMul** whose summation is the oracle's (`k` ascending from `+0`): `A · B` as the
/// weights `A` (`[M][K]`, the batch folded into `M` when `B` has none) times the input `B` (`[K][N]`,
/// the batch its own), with [`BATCHED_WEIGHTS`] when each batch has its own `A`.
pub fn pointwise_tiled() -> String {
    pointwise_tiled_program(
        PointwiseTile::TILE,
        "graph_conv_pointwise_tile_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Conv-11 (1x1 pointwise, and a row convolution of one input row and a kernel of one row over the virtual channels c * kw + t) and MatMul-9 as a tiled product: 32 output channels by 32 pixels a workgroup of 64 lanes, 4 by 4 a lane, input channels staged 16 at a time in local memory (16-byte loads for every whole chunk whose reads lie in the tensors; the next chunk loaded while the current one is walked) and walked in ascending order with one rounded product and one rounded sum each (dual-issue pairs reading four register banks), then the bias and the F1 Relu select or the SiLU epilogue (the chain's Sigmoid and Mul); single-precision denormals kept.",
    )
}

/// Bit 2 of the Conv flags word, read by the tiled product alone: the weights are batched like the
/// input (a MatMul whose two operands both carry the batch), `w` moving `n · M · K` elements a batch.
pub const BATCHED_WEIGHTS: u32 = 4;

fn pointwise_tiled_program(geometry: PointwiseTile, file: &str, description: &str) -> String {
    let mut out = Source::new(file, description);
    let (tile, chunk) = (geometry.side, POINTWISE_TILE_CHUNK);
    let grid = geometry.grid();
    out.comment("the 144-byte block: pointers, shapes, divisors and flags (see graph_conv.rs)");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x80");
    out.line(&format!(
        "s_load_dwordx2 s[{}:{ROW_DILATION}], s[0:1], 0x88",
        ROW_DILATION - 1
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup's pixel block s39, channel tile s41 and batch s42 (one group)");
    divide_scalar(&mut out, "ttmp9", BLOCKS_MAGIC, BLOCKS_SHIFT, 38);
    out.line(&format!("s_mul_i32 s39, s38, s{BLOCKS}"));
    out.line("s_sub_u32 s39, ttmp9, s39");
    divide_scalar(&mut out, "s38", TILES_MAGIC, TILES_SHIFT, 40);
    out.line(&format!("s_mul_i32 s41, s40, s{TILES}"));
    out.line("s_sub_u32 s41, s38, s41");
    divide_scalar(&mut out, "s40", GROUPS_MAGIC, GROUPS_SHIFT, 42);
    out.comment("s44 = P = Ho * Wo; s45 = the first pixel, s46 = the first output channel");
    out.line(&format!("s_mul_i32 s44, s{OUT_HEIGHT}, s{OUT_WIDTH}"));
    out.line(&format!("s_mul_i32 s45, s39, {tile}"));
    out.line(&format!("s_mul_i32 s46, s41, {tile}"));
    out.comment(
        "s60 = H * W, s61 = K = C * kw (the virtual input channels), s62 = (kw - 1) | pl | (Wo ^ W): a row convolution",
    );
    out.line(&format!("s_mul_i32 s{TILE_PLANE_IN}, s{HEIGHT}, s{WIDTH}"));
    out.line(&format!(
        "s_mul_i32 s{TILE_K}, s{CHANNELS}, s{KERNEL_COLUMNS}"
    ));
    out.line(&format!("s_sub_u32 s{TILE_ROW}, s{KERNEL_COLUMNS}, 1"));
    out.line(&format!("s_or_b32 s{TILE_ROW}, s{TILE_ROW}, s{PAD_LEFT}"));
    out.comment("one tap and padding on the right alone is a row convolution too: its result is wider than its row");
    out.line(&format!("s_xor_b32 s49, s{OUT_WIDTH}, s{WIDTH}"));
    out.line(&format!("s_or_b32 s{TILE_ROW}, s{TILE_ROW}, s49"));
    out.comment("x and dst move to this batch: n * C * H * W and n * M * P elements");
    out.line(&format!("s_mul_i32 s49, s42, s{CHANNELS}"));
    out.line(&format!("s_mul_i32 s49, s49, s{TILE_PLANE_IN}"));
    out.line("s_lshl_b32 s49, s49, 2");
    out.line(&format!("s_add_u32 s{X}, s{X}, s49"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.line(&format!("s_mul_i32 s49, s42, s{OUTPUTS}"));
    out.line("s_mul_i32 s49, s49, s44");
    out.line("s_lshl_b32 s49, s49, 2");
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s49"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.comment("a MatMul with batched weights: w moves to this batch, n * M * K elements");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        BATCHED_WEIGHTS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lweights_placed");
    out.line(&format!("s_mul_i32 s49, s42, s{OUTPUTS}"));
    out.line(&format!("s_mul_i32 s49, s49, s{TILE_K}"));
    out.line("s_lshl_b32 s49, s49, 2");
    out.line(&format!("s_add_u32 s{W}, s{W}, s49"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", W + 1, W + 1));
    out.label(".Lweights_placed");
    let (grid_shift, tile_shift) = (grid.trailing_zeros(), tile.trailing_zeros());
    out.comment(&format!(
        "v1 = tx (lane & {}), v2 = ty (lane >> {grid_shift})",
        grid - 1
    ));
    out.line(&format!("v_and_b32 v1, {}, v0", grid - 1));
    out.line(&format!("v_lshrrev_b32 v2, {grid_shift}, v0"));
    out.comment(&format!(
        "the input chunk's staging: v3 = the pixel (lane & {}) + p0, v4 = its row (lane >> {tile_shift})",
        tile - 1
    ));
    out.line(&format!("v_and_b32 v3, {}, v0", tile - 1));
    out.line("v_add_nc_u32 v3, s45, v3");
    out.line(&format!("v_lshrrev_b32 v4, {tile_shift}, v0"));
    out.line("v_cmp_gt_u32_e64 s53, s44, v3");
    out.comment("the weight chunk's staging: v5 = the channel (lane >> 4) + m0, v6 = its column (lane & 15)");
    if grid == 16 {
        out.line("v_add_nc_u32 v5, s46, v2");
        out.line("v_mov_b32 v6, v1");
    } else {
        out.line("v_lshrrev_b32 v18, 4, v0");
        out.line("v_add_nc_u32 v5, s46, v18");
        out.line("v_and_b32 v6, 15, v0");
    }
    out.comment("local addresses: v19 the input chunk's store, v20 the weight chunk's");
    out.line("v_lshlrev_b32 v19, 2, v0");
    out.line(&format!("v_mul_u32_u24 v20, {}, v6", geometry.weight_row()));
    out.line(&format!(
        "v_lshlrev_b32 v21, 2, v{}",
        if grid == 16 { 2 } else { 18 }
    ));
    out.line("v_add_nc_u32 v20, v20, v21");
    out.comment(&format!(
        "the lane's four pixels and four channels: v{TILE_PIXEL} = p0 + 4 tx, v{TILE_CHANNEL} = m0 + 4 ty"
    ));
    out.line(&format!("v_lshlrev_b32 v{TILE_PIXEL}, 2, v1"));
    out.line(&format!("v_add_nc_u32 v{TILE_PIXEL}, s45, v{TILE_PIXEL}"));
    out.line(&format!("v_lshlrev_b32 v{TILE_CHANNEL}, 2, v2"));
    out.line(&format!(
        "v_add_nc_u32 v{TILE_CHANNEL}, s46, v{TILE_CHANNEL}"
    ));
    for k in 0..16 {
        out.line(&format!("v_mov_b32 v{}, 0", accumulator(k)));
    }
    row_setup(&mut out);
    pointwise_fast_setup(&mut out, geometry);
    out.comment("s47 = c0, the chunk's first virtual input channel; the first chunk's loads");
    out.line("s_mov_b32 s47, 0");
    // a row convolution's per-chunk steps live after the program's end, so the pointwise loop's code stays as compact
    // as it was
    let mut rows = Source::deferred();
    pointwise_stage_loads(&mut out, &mut rows, geometry, "first");
    out.label(".Lchunk");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("every lane is done with the previous chunk before it is overwritten");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    pointwise_stage_stores(&mut out, geometry);
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment(
        "s48 = the chunk's real channels, min(16, C - c0); the next chunk's loads issued now",
    );
    out.line(&format!("s_sub_u32 s48, s{TILE_K}, s47"));
    out.line(&format!("s_min_u32 s48, s48, {chunk}"));
    out.line(&format!("s_add_u32 s47, s47, {chunk}"));
    out.line(&format!("s_cmp_lt_u32 s47, s{TILE_K}"));
    out.line("s_cbranch_scc0 .Lwalk");
    pointwise_stage_loads(&mut out, &mut rows, geometry, "next");
    out.label(".Lwalk");
    out.line(&format!("v_lshlrev_b32 v{TILE_X_POINTER}, 4, v1"));
    out.line(&format!("v_lshlrev_b32 v{TILE_W_POINTER}, 4, v2"));
    out.line("s_mov_b32 s50, 0");
    out.comment(
        "a whole chunk is walked as one pipeline; a short one (the last) channel by channel",
    );
    out.line(&format!("s_cmp_eq_u32 s48, {chunk}"));
    out.line("s_cbranch_scc0 .Lquad");
    pointwise_whole_chunk(&mut out, geometry);
    out.line("s_branch .Lwalked");
    out.label(".Lquad");
    out.line("s_sub_u32 s51, s48, s50");
    out.line(&format!("s_cmp_lt_u32 s51, {POINTWISE_UNROLL}"));
    out.line("s_cbranch_scc1 .Ltail");
    for u in 0..POINTWISE_UNROLL {
        pointwise_read(&mut out, u, u, geometry);
    }
    for u in 0..POINTWISE_UNROLL {
        out.line(&format!(
            "s_wait_dscnt 0x{:x}",
            READS_A_CHANNEL * (POINTWISE_UNROLL - 1 - u)
        ));
        pointwise_dual_terms(&mut out, u, u);
    }
    pointwise_last_sums(&mut out, POINTWISE_UNROLL - 1);
    let step = POINTWISE_UNROLL * tile * 4;
    out.line(&format!(
        "v_add_nc_u32 v{TILE_X_POINTER}, {step}, v{TILE_X_POINTER}"
    ));
    out.line(&format!(
        "v_add_nc_u32 v{TILE_W_POINTER}, {}, v{TILE_W_POINTER}",
        POINTWISE_UNROLL * geometry.weight_row()
    ));
    out.line(&format!("s_add_u32 s50, s50, {POINTWISE_UNROLL}"));
    out.line("s_branch .Lquad");
    out.label(".Ltail");
    out.line("s_cmp_ge_u32 s50, s48");
    out.line("s_cbranch_scc1 .Lwalked");
    pointwise_read(&mut out, 0, 0, geometry);
    out.line("s_wait_dscnt 0x0");
    pointwise_terms(&mut out, 0);
    out.line(&format!(
        "v_add_nc_u32 v{TILE_X_POINTER}, {}, v{TILE_X_POINTER}",
        tile * 4
    ));
    out.line(&format!(
        "v_add_nc_u32 v{TILE_W_POINTER}, {}, v{TILE_W_POINTER}",
        geometry.weight_row()
    ));
    out.line("s_add_u32 s50, s50, 1");
    out.line("s_branch .Ltail");
    out.label(".Lwalked");
    out.line(&format!("s_cmp_lt_u32 s47, s{TILE_K}"));
    out.line("s_cbranch_scc1 .Lchunk");
    out.comment("the bias, after the whole sum");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        BIAS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunbiased");
    for i in 0..4 {
        let value = 26 + i;
        out.line(&format!("v_mov_b32 v{value}, 0"));
        out.line(&format!("v_add_nc_u32 v15, {i}, v{TILE_CHANNEL}"));
        out.line(&format!("v_cmp_gt_u32_e64 vcc_lo, s{OUTPUTS}, v15"));
        out.line("s_and_saveexec_b32 s54, vcc_lo");
        out.line("v_lshlrev_b32 v15, 2, v15");
        out.line(&format!(
            "global_load_dword v{value}, v15, s[{BIAS_POINTER}:{}]",
            BIAS_POINTER + 1
        ));
        out.line("s_mov_b32 exec_lo, s54");
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..4 {
        for j in 0..4 {
            let acc = accumulator(4 * i + j);
            out.line(&format!("v_add_f32 v{acc}, v{acc}, v{}", 26 + i));
        }
    }
    out.label(".Lunbiased");
    out.comment("fusion F1: the Relu select");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        RELU.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunrectified");
    for k in 0..16 {
        relu(&mut out, accumulator(k));
    }
    out.label(".Lunrectified");
    // the operand sets v96 to v159 are spent after the walk; s47, the walk's counter, too
    let values: Vec<u32> = (0..16).map(accumulator).collect();
    silu(
        &mut out,
        &values,
        TILE_OPERANDS,
        TILE_OPERANDS + SIGMOID_SCRATCH,
        47,
        FLAGS,
        ".Lstore",
    );
    out.label(".Lstore");
    out.comment("one store a real output: channel m0 + 4 ty + i, pixel p0 + 4 tx + j");
    for i in 0..4 {
        out.line(&format!("v_add_nc_u32 v15, {i}, v{TILE_CHANNEL}"));
        out.line(&format!("v_cmp_gt_u32_e64 s56, s{OUTPUTS}, v15"));
        out.line("v_mul_lo_u32 v16, v15, s44");
        for j in 0..4 {
            out.line(&format!("v_add_nc_u32 v21, {j}, v{TILE_PIXEL}"));
            out.line("v_cmp_gt_u32_e64 vcc_lo, s44, v21");
            out.line("s_and_b32 vcc_lo, vcc_lo, s56");
            out.line("s_and_saveexec_b32 s54, vcc_lo");
            out.line("v_add_nc_u32 v21, v16, v21");
            out.line("v_lshlrev_b32 v21, 2, v21");
            out.line(&format!(
                "global_store_dword v21, v{}, s[{DST}:{}]",
                accumulator(4 * i + j),
                DST + 1
            ));
            out.line("s_mov_b32 exec_lo, s54");
        }
    }
    out.line("s_endpgm");
    out.comment("a row convolution's chunk steps, out of the pointwise loop's line");
    out.append(rows);
    out.comment(
        "never reached: every block above ends in a branch; the program ends as every program does",
    );
    out.line("s_endpgm");
    out.finish()
}

/// Output channels one wave of [`direct_tile`] accumulates (each lane all of them).
pub const DIRECT_TILE_CHANNELS: u32 = 8;
/// Output channels one wave of the narrow programs of [`direct_tile`] accumulates.
pub const DIRECT_TILE_NARROW_CHANNELS: u32 = 4;
/// Output pixels a lane of [`direct_tile`] accumulates: four consecutive ones of one output row.
pub const DIRECT_TILE_PIXELS: u32 = 4;
/// Lanes of one [`direct_tile`] workgroup: one wave.
pub const DIRECT_TILE_THREADS: u32 = 32;

/// Chunks of input values in flight ahead of the chunk [`direct_tile`] walks.
const DIRECT_TILE_AHEAD: u32 = 2;

/// **The tiled direct Conv** (TF-P02-080, the PP-OCR detector's `96 → 24` 3x3 Convs at `240²`;
/// since TF-P02-104 every group-one 3x3 Conv of stride one or two, whose patch matrix and barrier it
/// spares): a group-one 3x3 Conv of dilation one, four programs of one generator
/// ([`direct_tile_walk`]): this one for a stride of one, [`direct_tile_strided`] for a stride of two,
/// and a narrow one of each ([`direct_tile_narrow`], [`direct_tile_strided_narrow`]). A workgroup is
/// one wave, `(n · tiles + tile) · blocks + block`: [`DIRECT_TILE_CHANNELS`] output channels (the
/// narrow programs [`DIRECT_TILE_NARROW_CHANNELS`]) by 32 quads of [`DIRECT_TILE_PIXELS`] consecutive
/// output pixels of one row (a row is `⌈Wo / 4⌉` quads, the pixels of the last one past `Wo` computed
/// and not stored), one quad a lane, an accumulator a channel and pixel. The block's `Wo` divisor
/// words divide by the quads a row.
///
/// The walk goes a kernel row of an input channel at a time (a chunk: three taps). A lane reads the
/// chunk's row of its window from the tensor, six columns at a stride of one and nine at a stride of
/// two (a padding position from a clamped address and masked to `+0`), and the weights of the chunk
/// are the wave's scalars: one load an output channel brings four words of the filter that hold the
/// row's three taps. The loads run ahead of the walk as [`pointwise`]'s do: the values of the chunk
/// [`DIRECT_TILE_AHEAD`] chunks further and the weights of the next chunk are issued before a chunk
/// is walked, and the walk waits only for its own. Past the last chunk the same reads are issued on
/// the last channel (the wait's count holds, no read leaves the tensor). An output channel past the
/// last real one of a ragged tile reads the last real one's weights and is not stored.
///
/// **Why a narrow program** (measured on the R9700, the evidence note of 2026-11-30): a wave's length
/// is its output channels by the Conv's input channels, and on a small plane the waves do not fill
/// the card, so the time of the dispatch is one wave's own; twice the waves, each half as long,
/// answer sooner there. On a large plane the wide wave reads the window once for twice the channels
/// and wins. The backend chooses by the Conv's own output plane.
///
/// **The direct program's bits**, whichever program runs. Each output's accumulator starts at `+0`
/// and takes, over the input channels, kernel rows and kernel columns ascending,
/// `acc = v_add_f32(acc, v_mul_f32(w, x))` with the weight the scalar first operand and the input
/// value the second, a padding tap a product with `+0`; then `v_add_f32(bias, acc)`, then the Relu
/// select or the SiLU epilogue: the direct program's instructions on the same operands in the same
/// order. A tap's products issue beside the previous tap's sums as dual-issue pairs (the first tap's
/// pairs add the `+0` the products start as to the `+0` accumulators): a pair reads its input value
/// in register bank 0 or 1, a product in bank 2 and an accumulator in bank 3.
///
/// It reads the Conv's block (see the table above), the channel tiles a group counted in
/// the program's output channels a wave and the pixel blocks in 128 pixels.
pub fn direct_tile() -> String {
    direct_tile_walk(
        "graph_conv_direct_tile_gfx1201_v1.s",
        DIRECT_TILE_CHANNELS,
        1,
    )
}

/// [`direct_tile`] with [`DIRECT_TILE_NARROW_CHANNELS`] output channels a wave: twice the waves, each
/// half as long, for a plane whose waves do not fill the card.
pub fn direct_tile_narrow() -> String {
    direct_tile_walk(
        "graph_conv_direct_tile_narrow_gfx1201_v1.s",
        DIRECT_TILE_NARROW_CHANNELS,
        1,
    )
}

/// [`direct_tile`] for a stride of two on both axes: a lane's window is nine columns a kernel row.
pub fn direct_tile_strided() -> String {
    direct_tile_walk(
        "graph_conv_direct_tile_strided_gfx1201_v1.s",
        DIRECT_TILE_CHANNELS,
        2,
    )
}

/// [`direct_tile_strided`] with [`DIRECT_TILE_NARROW_CHANNELS`] output channels a wave.
pub fn direct_tile_strided_narrow() -> String {
    direct_tile_walk(
        "graph_conv_direct_tile_strided_narrow_gfx1201_v1.s",
        DIRECT_TILE_NARROW_CHANNELS,
        2,
    )
}

/// [`direct_tile`]'s program for a channel tile and a stride (one or two, the same on both axes).
fn direct_tile_walk(file: &str, channels: u32, stride: u32) -> String {
    assert!(matches!(stride, 1 | 2) && matches!(channels, 4 | 8));
    let mut out = Source::new(
        file,
        &format!(
            "Project-owned gfx1201 tensor-graph Conv-11, group one, 3x3, stride {stride}, dilation one, NCHW f32: a wave is {channels} output channels by 128 output pixels, four pixels of a row and all the channels a lane; a chunk is a kernel row of an input channel, its three taps' weights in scalars and its window columns read from the tensor two chunks ahead with the padding read as +0; input channels, kernel rows and kernel columns ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept."
        ),
    );
    let (pixels, ahead) = (DIRECT_TILE_PIXELS, DIRECT_TILE_AHEAD);
    // the columns of a lane's window: its pixels' taps
    let columns = (pixels - 1) * stride + 3;
    // the n-th register of banks 0 and 1, from v4
    let low = |n: u32| 4 + 4 * (n / 2) + n % 2;
    // the first of them are the setup's and the stores' (see below)
    const LOW_SCRATCH: u32 = 11;
    // a window position's clamped byte offset in the plane and its mask (all ones inside, zero in the padding)
    let offset = |r: u32, k: u32| low(LOW_SCRATCH + columns * r + k);
    let mask = |r: u32, k: u32| low(LOW_SCRATCH + 3 * columns + columns * r + k);
    // the values of a chunk: one set more than the chunks in flight, chunk `i` in set `i mod sets`
    let sets = ahead + 1;
    let value = |s: u32, k: u32| low(LOW_SCRATCH + 6 * columns + columns * s + k);
    // bank 3: the accumulator of channel `t`, pixel `p`
    let acc = |t: u32, p: u32| 3 + 4 * (pixels * t + p);
    // bank 2: the product of channel `t`, pixel `p`, of an even (`q = 0`) or odd tap
    let product = |q: u32, t: u32, p: u32| 2 + 4 * (channels * pixels * q + pixels * t + p);
    // the setup's and the stores' vector registers
    let scratch = low;
    let (v_quad, v_row, v_column) = (scratch(0), scratch(1), scratch(2));
    let (v_row_in, v_column_in) = (scratch(3), scratch(4));
    let (v_clamped_row, v_clamped_column, v_work) = (scratch(5), scratch(6), scratch(7));
    let (v_inside, v_at, v_ragged) = (scratch(8), scratch(9), scratch(10));
    // after the walk: the Sigmoid's ten registers and a quad to store, in registers the walk has spent
    const V_SIGMOID: u32 = 128;
    const V_STORE: u32 = 140;
    // the weights of a chunk: set `s` of two, four scalars an output channel (aligned groups of four)
    let weight = |s: u32, t: u32| -> u32 {
        if s == 0 {
            12 + 4 * t
        } else if t < 5 {
            44 + 4 * t
        } else {
            80 + 4 * (t - 5)
        }
    };
    // each output channel's filter, eight pointer pairs
    const S_FILTERS: u32 = 64;
    // the scalars the walk keeps, clear of the weights
    const S_WEIGHT_OFFSET: u32 = 92;
    const S_ENTRY: u32 = 93;
    const S_CHUNK: u32 = 94;
    const S_CHUNKS: u32 = 95;
    const S_WORK: u32 = 96;
    const S_PLANE_BYTES: u32 = 97;
    const S_FIRST_OUTPUT: u32 = 98;
    const S_BATCH: u32 = 99;
    const S_LAST: u32 = 100;
    const S_SILU: u32 = 101;
    let outputs: Vec<(u32, u32)> = (0..channels)
        .flat_map(|t| (0..pixels).map(move |p| (t, p)))
        .collect();

    out.comment(
        "the block (see graph_conv.rs): s4.. dst, x, w, bias, C, H, W, C/g, M/g, M, kh, kw",
    );
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x80");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup's block, tile and batch (one group)");
    divide_scalar(&mut out, "ttmp9", 29, 30, 38);
    out.line("s_mul_i32 s39, s38, s28");
    out.line("s_sub_u32 s39, ttmp9, s39");
    divide_scalar(&mut out, "s38", 32, 33, 40);
    out.line("s_mul_i32 s41, s40, s31");
    out.line("s_sub_u32 s41, s38, s41");
    out.comment("the tile's first output channel, the batch, the last real output channel");
    out.line(&format!("s_mul_i32 s{S_FIRST_OUTPUT}, s41, {channels}"));
    out.line(&format!("s_mov_b32 s{S_BATCH}, s40"));
    out.line(&format!("s_sub_u32 s{S_LAST}, s{OUTPUTS}, 1"));
    out.comment("the quad this lane writes: q = block * 32 + lane, valid below Ho * quads a row");
    out.line(&format!("s_add_u32 s43, s25, {}", pixels - 1));
    out.line(&format!("s_lshr_b32 s43, s43, {}", pixels.trailing_zeros()));
    out.line("s_mul_i32 s42, s24, s43");
    out.line(&format!("s_mul_i32 s44, s39, {DIRECT_TILE_THREADS}"));
    out.line(&format!("v_add_nc_u32 v{v_quad}, s44, v0"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s42, v{v_quad}"));
    out.line(&format!("s_and_saveexec_b32 s{S_ENTRY}, vcc_lo"));
    out.line("s_cbranch_execz .Ldone");
    out.comment("oh = q / quads, ow = (q - oh * quads) * 4; the first pixel oh * Wo + ow; the window's first row and column, signed");
    divide_vector(&mut out, v_quad, 26, 27, v_row);
    out.line(&format!("v_mul_lo_u32 v{v_column}, v{v_row}, s43"));
    out.line(&format!("v_sub_nc_u32 v{v_column}, v{v_quad}, v{v_column}"));
    out.line(&format!(
        "v_lshlrev_b32 v{v_column}, {}, v{v_column}",
        pixels.trailing_zeros()
    ));
    out.line(&format!("v_mul_lo_u32 v{v_quad}, v{v_row}, s25"));
    out.line(&format!("v_add_nc_u32 v{v_quad}, v{v_quad}, v{v_column}"));
    out.comment("the store's byte offset in an output plane, and how many pixels of the quad lie inside the row: Wo - ow");
    out.line(&format!("v_lshlrev_b32 v{v_at}, 2, v{v_quad}"));
    out.line(&format!("v_sub_nc_u32 v{v_inside}, s25, v{v_column}"));
    if stride == 2 {
        out.line(&format!("v_lshlrev_b32 v{v_row}, 1, v{v_row}"));
        out.line(&format!("v_lshlrev_b32 v{v_column}, 1, v{v_column}"));
    }
    out.line(&format!("v_subrev_nc_u32 v{v_row}, s22, v{v_row}"));
    out.line(&format!("v_subrev_nc_u32 v{v_column}, s23, v{v_column}"));
    out.line("s_sub_u32 s45, s13, 1");
    out.line("s_sub_u32 s46, s14, 1");
    out.comment("each window position: its clamped offset in the plane, in bytes, and its mask (+0 outside)");
    for r in 0..3 {
        out.line(&format!("v_add_nc_u32 v{v_row_in}, {r}, v{v_row}"));
        out.line(&format!("v_med3_i32 v{v_clamped_row}, 0, s45, v{v_row_in}"));
        out.line(&format!("v_cmp_gt_u32 s47, s13, v{v_row_in}"));
        for k in 0..columns {
            out.line(&format!("v_add_nc_u32 v{v_column_in}, {k}, v{v_column}"));
            out.line(&format!(
                "v_med3_i32 v{v_clamped_column}, 0, s46, v{v_column_in}"
            ));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s14, v{v_column_in}"));
            out.line("s_and_b32 vcc_lo, vcc_lo, s47");
            out.line(&format!("v_cndmask_b32 v{}, 0, -1, vcc_lo", mask(r, k)));
            out.line(&format!("v_mul_lo_u32 v{v_work}, v{v_clamped_row}, s14"));
            out.line(&format!(
                "v_add_nc_u32 v{v_work}, v{v_work}, v{v_clamped_column}"
            ));
            out.line(&format!("v_lshlrev_b32 v{}, 2, v{v_work}", offset(r, k)));
        }
    }
    out.comment("x moves to this batch's first input plane; the plane's bytes; a chunk a kernel row of an input channel");
    out.line("s_mul_i32 s47, s13, s14");
    out.line(&format!("s_lshl_b32 s{S_PLANE_BYTES}, s47, 2"));
    out.line(&format!("s_mul_i32 s48, s{S_BATCH}, s12"));
    out.line(&format!("s_mul_i32 s48, s48, s{S_PLANE_BYTES}"));
    out.line("s_add_u32 s6, s6, s48");
    out.line("s_addc_u32 s7, s7, 0");
    out.line(&format!("s_mul_i32 s{S_CHUNKS}, s12, 3"));
    out.comment("each channel's filter, w + min(first + t, M - 1) * C * 9 * 4: a channel past the last real one reads the last real one's");
    out.line("s_mul_i32 s49, s12, 36");
    for t in 0..channels {
        let pair = S_FILTERS + 2 * t;
        out.line(&format!("s_add_u32 s{S_WORK}, s{S_FIRST_OUTPUT}, {t}"));
        out.line(&format!("s_min_u32 s{S_WORK}, s{S_WORK}, s{S_LAST}"));
        out.line(&format!("s_mul_i32 s{S_WORK}, s{S_WORK}, s49"));
        out.line(&format!("s_add_u32 s{pair}, s8, s{S_WORK}"));
        out.line(&format!("s_addc_u32 s{}, s9, 0", pair + 1));
    }
    out.line(&format!("s_mov_b32 s{S_CHUNK}, 0"));
    out.line(&format!("s_mov_b32 s{S_WEIGHT_OFFSET}, 0"));
    out.comment("every accumulator from +0; the products a first tap's pairs add are +0 too");
    for &(t, p) in &outputs {
        out.line(&format!("v_mov_b32 v{}, 0", acc(t, p)));
        out.line(&format!("v_mov_b32 v{}, 0", product(1, t, p)));
    }
    // the values of the chunk `further` chunks on, of kernel row `r`, into set `r`. Past the last
    // chunk the same reads of the last channel: x moves a plane on only where a chunk follows the
    // one just read
    let values = |out: &mut Source, set: u32, r: u32, further: u32| {
        for k in 0..columns {
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7]",
                value(set, k),
                offset(r, k)
            ));
        }
        if r == 2 {
            out.line(&format!("s_add_u32 s{S_WORK}, s{S_CHUNK}, {}", further + 1));
            out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_CHUNKS}"));
            out.line(&format!("s_cselect_b32 s{S_WORK}, s{S_PLANE_BYTES}, 0"));
            out.line(&format!("s_add_u32 s6, s6, s{S_WORK}"));
            out.line("s_addc_u32 s7, s7, 0");
        }
    };
    // the weights of a chunk of kernel row `r` into set `s`: the four words that hold its three taps
    // (the last row's from the word before its first tap, so the read stays in the filter)
    let weights = |out: &mut Source, s: u32, r: u32| {
        for t in 0..channels {
            let (to, pair) = (weight(s, t), S_FILTERS + 2 * t);
            out.line(&format!(
                "s_load_dwordx4 s[{to}:{}], s[{pair}:{}], s{S_WEIGHT_OFFSET}",
                to + 3,
                pair + 1
            ));
        }
        out.line(&format!(
            "s_add_u32 s{S_WEIGHT_OFFSET}, s{S_WEIGHT_OFFSET}, {}",
            [12, 8, 16][r as usize]
        ));
    };
    for first in 0..ahead {
        values(&mut out, first % sets, first % 3, first);
    }
    weights(&mut out, 0, 0);
    // the kernel rows turn over three chunks, the weight sets and the taps' parity over two, the
    // value sets over their count: the bodies are the least count all of them divide
    let bodies = (1..).map(|n| 6 * n).find(|n| n % sets == 0).unwrap_or(6);
    for body in 0..bodies {
        let (r, set) = (body % 3, body % sets);
        out.label(&format!(".Lchunk_{body}"));
        out.comment(
            "this chunk's values are in once only the next chunk's are in flight; its weights",
        );
        out.line(&format!("s_wait_loadcnt 0x{:x}", columns * (ahead - 1)));
        out.line("s_wait_kmcnt 0x0");
        values(&mut out, (body + ahead) % sets, (body + ahead) % 3, ahead);
        out.line(&format!("s_add_u32 s{S_WORK}, s{S_CHUNK}, 1"));
        out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_CHUNKS}"));
        out.line(&format!("s_cbranch_scc0 .Lwalk_{body}"));
        weights(&mut out, (body + 1) % 2, (body + 1) % 3);
        out.label(&format!(".Lwalk_{body}"));
        for k in 0..columns {
            out.line(&format!(
                "v_and_b32 v{}, v{}, v{}",
                value(set, k),
                mask(r, k),
                value(set, k)
            ));
        }
        for j in 0..3 {
            let q = (body + j) % 2;
            for &(t, p) in &outputs {
                out.line(&format!(
                    "v_dual_mul_f32 v{}, s{}, v{} :: v_dual_add_f32 v{}, v{}, v{}",
                    product(q, t, p),
                    weight(body % 2, t) + j + u32::from(r == 2),
                    value(set, p * stride + j),
                    acc(t, p),
                    acc(t, p),
                    product(1 - q, t, p)
                ));
            }
        }
        out.line(&format!("s_add_u32 s{S_CHUNK}, s{S_CHUNK}, 1"));
        out.line(&format!("s_cmp_lt_u32 s{S_CHUNK}, s{S_CHUNKS}"));
        if body + 1 == bodies {
            out.line("s_cbranch_scc1 .Lchunk_0");
        } else {
            out.line(&format!("s_cbranch_scc0 .Llast_{}", body % 2));
        }
    }
    out.comment("the last tap's sums: its products are the odd set after an odd chunk, the even set after an even one");
    for q in [1, 0] {
        out.label(&format!(".Llast_{q}"));
        for &(t, p) in &outputs {
            out.line(&format!(
                "v_add_f32 v{}, v{}, v{}",
                acc(t, p),
                acc(t, p),
                product(q, t, p)
            ));
        }
        if q == 1 {
            out.line("s_branch .Lwalked");
        }
    }
    out.label(".Lwalked");
    out.comment("every read ahead has landed before its register is used again");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the epilogue's words again: dst, bias, M, Ho, Wo and the flags");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x34");
    out.line("s_load_dwordx2 s[14:15], s[0:1], 0x50");
    out.line(&format!("s_load_dword s{FLAGS}, s[0:1], 0x84"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the bias, after the whole sum, as the reference adds it");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        BIAS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunbiased");
    // the biases land in s40.. (spent weights), clear of the flags word in s37
    const S_BIASES: u32 = 40;
    for t in 0..channels {
        out.line(&format!("s_add_u32 s{S_WORK}, s{S_FIRST_OUTPUT}, {t}"));
        out.line(&format!("s_min_u32 s{S_WORK}, s{S_WORK}, s{S_LAST}"));
        out.line(&format!("s_lshl_b32 s{S_WORK}, s{S_WORK}, 2"));
        out.line(&format!(
            "s_load_dword s{}, s[10:11], s{S_WORK}",
            S_BIASES + t
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for &(t, p) in &outputs {
        out.line(&format!(
            "v_add_f32 v{}, s{}, v{}",
            acc(t, p),
            S_BIASES + t,
            acc(t, p)
        ));
    }
    out.label(".Lunbiased");
    out.comment("fusion F1: the Relu select on every output");
    out.line(&format!(
        "s_bitcmp1_b32 s{FLAGS}, {}",
        RELU.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunrectified");
    for &(t, p) in &outputs {
        relu(&mut out, acc(t, p));
    }
    out.label(".Lunrectified");
    // the weights are spent after the walk: the tail's scalars (its operands where the biases were)
    let tiled: Vec<Vec<u32>> = (0..channels)
        .map(|t| (0..pixels).map(|p| acc(t, p)).collect())
        .collect();
    tail(
        &mut out,
        &TailRegisters {
            values: &tiled,
            vector: [V_SIGMOID, V_SIGMOID + 1],
            sigmoid: V_SIGMOID,
            head: 48,
            record: 52,
            operands: S_BIASES,
            bytes: 56,
            work: S_WORK,
            flags: FLAGS,
            sum: None,
        },
        &|out, t, into| {
            out.line(&format!("s_add_u32 s{into}, s{S_FIRST_OUTPUT}, {t}"));
            out.line(&format!("s_min_u32 s{into}, s{into}, s{S_LAST}"));
        },
        ".Lafter_done",
    );
    out.label(".Lafter_done");
    let results: Vec<u32> = outputs.iter().map(|&(t, p)| acc(t, p)).collect();
    silu(
        &mut out,
        &results,
        V_SIGMOID,
        V_SIGMOID + SIGMOID_SCRATCH,
        S_SILU,
        FLAGS,
        ".Lstore",
    );
    out.label(".Lstore");
    out.comment("dst moves to this batch's first output channel of the tile; a channel further is Ho * Wo * 4 bytes; the tile's real channels");
    out.line("s_mul_i32 s17, s14, s15");
    out.line("s_lshl_b32 s18, s17, 2");
    out.line(&format!("s_mul_i32 s19, s{S_BATCH}, s12"));
    out.line(&format!("s_add_u32 s19, s19, s{S_FIRST_OUTPUT}"));
    out.line("s_mul_i32 s19, s19, s18");
    out.line("s_add_u32 s4, s4, s19");
    out.line("s_addc_u32 s5, s5, 0");
    out.line(&format!("s_sub_u32 s16, s12, s{S_FIRST_OUTPUT}"));
    out.comment("a row of whole quads stores each channel's quad at once; a ragged row its whole quads so and its last lane pixel by pixel (a store of four words lies on a word's boundary, as the loads of two do)");
    out.line(&format!("s_and_b32 s19, s15, {}", pixels - 1));
    out.line("s_cmp_lg_u32 s19, 0");
    out.line("s_cbranch_scc1 .Lragged");
    for t in 0..channels {
        out.line(&format!("s_cmp_le_u32 s16, {t}"));
        out.line("s_cbranch_scc1 .Ldone");
        for p in 0..pixels {
            out.line(&format!("v_mov_b32 v{}, v{}", V_STORE + p, acc(t, p)));
        }
        out.line(&format!(
            "global_store_dwordx4 v{v_at}, v[{V_STORE}:{}], s[4:5]",
            V_STORE + pixels - 1
        ));
        if t + 1 < channels {
            out.line(&format!("v_add_nc_u32 v{v_at}, s18, v{v_at}"));
        }
    }
    out.line("s_branch .Ldone");
    out.label(".Lragged");
    out.comment("a lane whose quad lies whole in the row stores it as one run of bytes; the row's last lane pixel by pixel");
    out.line("s_mov_b32 s19, exec_lo");
    out.line(&format!("v_cmp_lt_u32 vcc_lo, {}, v{v_inside}", pixels - 1));
    out.line("s_and_b32 exec_lo, s19, vcc_lo");
    out.line("s_cbranch_scc0 .Lragged_rest");
    out.line(&format!("v_mov_b32 v{v_ragged}, v{v_at}"));
    for t in 0..channels {
        out.line(&format!("s_cmp_le_u32 s16, {t}"));
        out.line("s_cbranch_scc1 .Lragged_rest");
        for p in 0..pixels {
            out.line(&format!("v_mov_b32 v{}, v{}", V_STORE + p, acc(t, p)));
        }
        out.line(&format!(
            "global_store_dwordx4 v{v_ragged}, v[{V_STORE}:{}], s[4:5]",
            V_STORE + pixels - 1
        ));
        if t + 1 < channels {
            out.line(&format!("v_add_nc_u32 v{v_ragged}, s18, v{v_ragged}"));
        }
    }
    out.label(".Lragged_rest");
    out.comment("the compare answers the lanes of exec alone: every lane of the wave again");
    out.line("s_mov_b32 exec_lo, s19");
    out.line(&format!("v_cmp_ge_u32 vcc_lo, {}, v{v_inside}", pixels - 1));
    out.line("s_and_b32 s17, s19, vcc_lo");
    out.line("s_cbranch_scc0 .Ldone");
    for p in 0..pixels - 1 {
        out.line(&format!("v_cmp_lt_u32 vcc_lo, {p}, v{v_inside}"));
        out.line("s_and_b32 exec_lo, s17, vcc_lo");
        out.line(&format!("s_cbranch_scc0 .Lragged_{p}"));
        out.line(&format!("v_mov_b32 v{v_ragged}, v{v_at}"));
        for t in 0..channels {
            out.line(&format!("s_cmp_le_u32 s16, {t}"));
            out.line(&format!("s_cbranch_scc1 .Lragged_{p}"));
            out.line(&format!(
                "global_store_dword v{v_ragged}, v{}, s[4:5] offset:{}",
                acc(t, p),
                4 * p
            ));
            if t + 1 < channels {
                out.line(&format!("v_add_nc_u32 v{v_ragged}, s18, v{v_ragged}"));
            }
        }
        out.label(&format!(".Lragged_{p}"));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Output channels one wave of [`pointwise`] accumulates (each lane all of them).
pub const POINTWISE_WAVE_CHANNELS: u32 = 8;
/// Output channels one wave of [`pointwise_narrow`] accumulates.
pub const POINTWISE_WAVE_NARROW_CHANNELS: u32 = 4;
/// Output pixels a lane of [`pointwise`] accumulates: two consecutive ones of the plane.
pub const POINTWISE_WAVE_PIXELS: u32 = 2;
/// Lanes of one [`pointwise`] workgroup: one wave.
pub const POINTWISE_WAVE_THREADS: u32 = 32;
/// Input channels whose weights one scalar load of [`pointwise`] brings for an output channel.
const POINTWISE_WAVE_CHUNK: u32 = 4;
/// Chunks of input values in flight ahead of the chunk [`pointwise`] walks.
const POINTWISE_WAVE_AHEAD: u32 = 3;

/// **The 1x1 pointwise Conv, a wave product** (TF-P02-104, the YOLO detectors' Convs and patch
/// matrices; it replaced the program of sixteen channels by one pixel a lane, whose every channel
/// waited on sixteen scalar loads): a workgroup is one wave, `(n · blocks + block) · tiles + tile`:
/// [`POINTWISE_WAVE_CHANNELS`] output channels by 64 pixels, [`POINTWISE_WAVE_PIXELS`] pixels and all
/// eight channels a lane in sixteen accumulators. The weights are the wave's scalars: for each output
/// channel one load brings the weights of [`POINTWISE_WAVE_CHUNK`] input channels (the row
/// `w[m][c0 .. c0 + 4]`), and a lane loads its two input values of a channel with one 8-byte read
/// from the tensor. Nothing passes through local memory: on the R9700 the tiled product spent 29 % of
/// its time reading its staged chunk back and 14 % staging it (measured, the evidence note of
/// 2026-11-30), and the arithmetic was not its bound.
///
/// The loads run ahead of the walk: the input values of the chunk [`POINTWISE_WAVE_AHEAD`] chunks
/// further and the weights of the next chunk are issued before a chunk is walked, the walk waits
/// only for its own. A chunk past the last whole one loads nothing new (the same count of reads of a
/// channel already read, so the wait's count holds). The whole chunks stop before the last input
/// channel: the 8-byte read of a lane whose second pixel lies past the plane takes the first value
/// of the next channel, which no real output takes, and the last one to four channels are walked one
/// at a time with a read a pixel under its own mask, so no load leaves its tensor.
///
/// **Its bits are the direct program's.** Each output's accumulator starts at `+0` and takes, over
/// the input channels ascending, `acc = v_add_f32(acc, v_mul_f32(w, x))` with the weight the scalar
/// first operand; then `v_add_f32(bias, acc)`, then the Relu select or the SiLU epilogue. A channel's
/// products issue beside the previous channel's sums as dual-issue pairs (the first channel's pairs
/// add the `+0` the products start as to the `+0` accumulators): the pair reads its input value in
/// register bank 0 or 1, a product in bank 2 and an accumulator in bank 3.
///
/// It reads the Conv's block (see the table above), the channel tiles counted in
/// [`POINTWISE_WAVE_CHANNELS`] and the pixel blocks in 64 pixels. The tile is the fastest index of the
/// workgroup, so the waves that read one block of pixels are launched together.
pub fn pointwise() -> String {
    pointwise_wave("graph_conv_pointwise_gfx1201_v1.s", POINTWISE_WAVE_CHANNELS)
}

/// [`pointwise`] with [`POINTWISE_WAVE_NARROW_CHANNELS`] output channels a wave: twice the waves, each
/// half as long, for a plane whose waves do not fill the card. A wave of four channels walks a chunk in
/// half the instructions, so the weights of the next chunk alone would not be in when it ends: a load
/// brings an output channel the weights of two chunks (the row `w[m][c0 .. c0 + 8]`, eight scalars),
/// issued two chunks before its first is walked, and a last whole chunk with no whole chunk behind it
/// is loaded as four. Scalar loads may return out of order, so a walk still waits for every one
/// issued; the wait falls on every second chunk. The same terms in the same order, so the same bits.
pub fn pointwise_narrow() -> String {
    pointwise_wave(
        "graph_conv_pointwise_narrow_gfx1201_v1.s",
        POINTWISE_WAVE_NARROW_CHANNELS,
    )
}

/// [`pointwise`]'s program for a channel tile.
fn pointwise_wave(file: &str, channels: u32) -> String {
    assert!(matches!(
        channels,
        POINTWISE_WAVE_CHANNELS | POINTWISE_WAVE_NARROW_CHANNELS
    ));
    let narrow = channels == POINTWISE_WAVE_NARROW_CHANNELS;
    let mut out = Source::new(
        file,
        if narrow {
            "Project-owned gfx1201 tensor-graph Conv-11, 1x1 pointwise, NCHW f32, as a wave product: a wave is four output channels by 64 pixels, two pixels and all four channels a lane, the weights of eight input channels an output channel in scalars, issued two chunks of four ahead, the input values read from the tensor three chunks ahead, no local memory; input channels ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept."
        } else {
            "Project-owned gfx1201 tensor-graph Conv-11, 1x1 pointwise, NCHW f32, as a wave product: a wave is eight output channels by 64 pixels, two pixels and all eight channels a lane, the weights of four input channels an output channel in scalars, the input values read from the tensor three chunks ahead, no local memory; input channels ascending with one rounded product and one rounded sum a term (dual-issue pairs), then the bias and the F1 Relu select or the SiLU epilogue; single-precision denormals kept."
        },
    );
    // the scalars the walk keeps: everything below s12 and above s91, the weights' registers between
    // s2, not s0: the block's address stays in s[0:1] for the tail's records
    const S_FLAGS: u32 = 2;
    const S_WEIGHT_OFFSET: u32 = 92;
    const S_ENTRY: u32 = 93;
    const S_SECOND: u32 = 94;
    const S_FIRST_OUTPUT: u32 = 95;
    const S_WORK: u32 = 96;
    const S_LAST: u32 = 97;
    const S_VALID: u32 = 98;
    const S_SILU: u32 = 99;
    const S_OUTPUTS: u32 = 100;
    const S_PLANE: u32 = 101;
    const S_INPUTS: u32 = 102;
    const S_WHOLE: u32 = 103;
    const S_PLANE_BYTES: u32 = 104;
    const S_CHANNEL: u32 = 105;
    // each output channel's row of weights, eight pointer pairs
    const S_ROWS: u32 = 64;
    // the lane's first pixel and its byte offset in a plane
    const V_PIXEL: u32 = 1;
    const V_OFFSET: u32 = 2;
    const V_WORK: u32 = 3;
    const V_SIGMOID: u32 = 8;
    let (pixels, chunk, ahead) = (
        POINTWISE_WAVE_PIXELS,
        POINTWISE_WAVE_CHUNK,
        POINTWISE_WAVE_AHEAD,
    );
    // the weights of a chunk: set `s` of two, four scalars an output channel (aligned groups of four);
    // the narrow wave's set holds two chunks, eight scalars an output channel (aligned groups of
    // eight, two of them where the wide wave keeps its last four row pointers)
    let weight = |s: u32, i: u32| -> u32 {
        if narrow {
            match s * channels + i {
                group @ 0..=5 => 12 + 8 * group,
                6 => 72,
                _ => 80,
            }
        } else if s == 0 {
            12 + 4 * i
        } else if i < 5 {
            44 + 4 * i
        } else {
            80 + 4 * (i - 5)
        }
    };
    // bank 3: the accumulator of channel `i`, pixel `j`
    let acc = |i: u32, j: u32| 67 + 4 * (pixels * i + j);
    // bank 2: the product of channel `i`, pixel `j`, of an even (`q = 0`) or odd input channel
    let product = |q: u32, i: u32, j: u32| 66 + 64 * q + 4 * (pixels * i + j);
    // banks 0 and 1: the two input values of channel `u` of the chunk in set `s` of four
    let pixel = |s: u32, u: u32, j: u32| 192 + 16 * s + 4 * u + j;
    let outputs: Vec<(u32, u32)> = (0..channels)
        .flat_map(|i| (0..pixels).map(move |j| (i, j)))
        .collect();

    out.comment("the block (see graph_conv.rs)");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.line("s_load_dwordx2 s[36:37], s[0:1], 0x80");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(if narrow {
        "the flags leave the block's words: the weights take s12 to s59 and s72 to s87"
    } else {
        "the flags leave the block's words: the weights take s12 to s63 and s80 to s91"
    });
    out.line(&format!("s_mov_b32 s{S_FLAGS}, s{FLAGS}"));
    out.comment(
        "the workgroup's tile s39, block s41 and batch s40: (n * blocks + block) * tiles + tile",
    );
    divide_scalar(&mut out, "ttmp9", TILES_MAGIC, TILES_SHIFT, 38);
    out.line(&format!("s_mul_i32 s39, s38, s{TILES}"));
    out.line("s_sub_u32 s39, ttmp9, s39");
    divide_scalar(&mut out, "s38", BLOCKS_MAGIC, BLOCKS_SHIFT, 40);
    out.line(&format!("s_mul_i32 s41, s40, s{BLOCKS}"));
    out.line("s_sub_u32 s41, s38, s41");
    out.comment(
        "M, P = Ho * Wo, K = C * kw, the input plane's bytes, the tile's first output channel",
    );
    out.line(&format!("s_mov_b32 s{S_OUTPUTS}, s{OUTPUTS}"));
    out.line(&format!(
        "s_mul_i32 s{S_PLANE}, s{OUT_HEIGHT}, s{OUT_WIDTH}"
    ));
    out.line(&format!(
        "s_mul_i32 s{S_INPUTS}, s{CHANNELS}, s{KERNEL_COLUMNS}"
    ));
    out.line(&format!("s_mul_i32 s{S_PLANE_BYTES}, s{HEIGHT}, s{WIDTH}"));
    out.line(&format!("s_lshl_b32 s{S_PLANE_BYTES}, s{S_PLANE_BYTES}, 2"));
    out.line(&format!(
        "s_lshl_b32 s{S_FIRST_OUTPUT}, s39, {}",
        channels.trailing_zeros()
    ));
    out.comment("x and dst move to this batch: n * C * H * W and n * M * P elements");
    out.line(&format!("s_mul_i32 s{S_WORK}, s40, s{CHANNELS}"));
    out.line(&format!("s_mul_i32 s{S_WORK}, s{S_WORK}, s{S_PLANE_BYTES}"));
    out.line(&format!("s_add_u32 s{X}, s{X}, s{S_WORK}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.line(&format!("s_mul_i32 s{S_WORK}, s40, s{S_OUTPUTS}"));
    out.line(&format!("s_mul_i32 s{S_WORK}, s{S_WORK}, s{S_PLANE}"));
    out.line(&format!("s_lshl_b32 s{S_WORK}, s{S_WORK}, 2"));
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s{S_WORK}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.comment(
        "the lane's first pixel, block * 64 + 2 * lane; the lanes that have one, and a second",
    );
    out.line(&format!(
        "s_mul_i32 s41, s41, {}",
        POINTWISE_WAVE_THREADS * pixels
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{V_PIXEL}, {}, v0",
        pixels.trailing_zeros()
    ));
    out.line(&format!("v_add_nc_u32 v{V_PIXEL}, s41, v{V_PIXEL}"));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{S_PLANE}, v{V_PIXEL}"));
    out.line(&format!("s_and_saveexec_b32 s{S_ENTRY}, vcc_lo"));
    out.line("s_cbranch_execz .Ldone");
    out.line(&format!("v_add_nc_u32 v{V_WORK}, 1, v{V_PIXEL}"));
    out.line(&format!(
        "v_cmp_gt_u32_e64 s{S_SECOND}, s{S_PLANE}, v{V_WORK}"
    ));
    out.line(&format!("v_lshlrev_b32 v{V_OFFSET}, 2, v{V_PIXEL}"));
    out.comment("each channel's row of weights, w + min(m0 + i, M - 1) * K * 4: a channel past the last real one reads the last real one's");
    out.line(&format!("s_sub_u32 s{S_LAST}, s{S_OUTPUTS}, 1"));
    for i in 0..channels {
        let pair = S_ROWS + 2 * i;
        out.line(&format!("s_add_u32 s{S_WORK}, s{S_FIRST_OUTPUT}, {i}"));
        out.line(&format!("s_min_u32 s{S_WORK}, s{S_WORK}, s{S_LAST}"));
        out.line(&format!("s_mul_i32 s{S_WORK}, s{S_WORK}, s{S_INPUTS}"));
        out.line(&format!("s_lshl_b32 s{S_WORK}, s{S_WORK}, 2"));
        out.line(&format!("s_add_u32 s{pair}, s{W}, s{S_WORK}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", pair + 1, W + 1));
    }
    out.comment("the whole chunks end before the last input channel: (K - 1) & -4");
    out.line(&format!("s_sub_u32 s{S_WHOLE}, s{S_INPUTS}, 1"));
    out.line(&format!("s_and_b32 s{S_WHOLE}, s{S_WHOLE}, -{chunk}"));
    out.line(&format!("s_mov_b32 s{S_CHANNEL}, 0"));
    out.line(&format!("s_mov_b32 s{S_WEIGHT_OFFSET}, 0"));
    out.comment("every accumulator from +0; the products a first channel's pairs add are +0 too");
    for &(i, j) in &outputs {
        out.line(&format!("v_mov_b32 v{}, 0", acc(i, j)));
        out.line(&format!("v_mov_b32 v{}, 0", product(1, i, j)));
    }
    // the input values of the chunk `chunks` further into set `s`; past the whole chunks, as many reads of a
    // channel already read
    let values = |out: &mut Source, s: u32, chunks: u32, tag: &str| {
        out.line(&format!(
            "s_add_u32 s{S_WORK}, s{S_CHANNEL}, {}",
            chunk * chunks
        ));
        out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_WHOLE}"));
        out.line(&format!("s_cbranch_scc0 .Lspent_{tag}"));
        for u in 0..chunk {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{V_OFFSET}, s[{X}:{}]",
                pixel(s, u, 0),
                pixel(s, u, 1),
                X + 1
            ));
            out.line(&format!("s_add_u32 s{X}, s{X}, s{S_PLANE_BYTES}"));
            out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
        }
        out.line(&format!("s_branch .Lissued_{tag}"));
        out.label(&format!(".Lspent_{tag}"));
        for u in 0..chunk {
            out.line(&format!(
                "global_load_dword v{}, v{V_OFFSET}, s[{X}:{}]",
                pixel(s, u, 0),
                X + 1
            ));
        }
        out.label(&format!(".Lissued_{tag}"));
    };
    let weights = |out: &mut Source, s: u32| {
        for i in 0..channels {
            let (to, pair) = (weight(s, i), S_ROWS + 2 * i);
            out.line(&format!(
                "s_load_dwordx4 s[{to}:{}], s[{pair}:{}], s{S_WEIGHT_OFFSET}",
                to + 3,
                pair + 1
            ));
        }
        out.line(&format!(
            "s_add_u32 s{S_WEIGHT_OFFSET}, s{S_WEIGHT_OFFSET}, {}",
            4 * chunk
        ));
    };
    out.line(&format!("s_cmp_lt_u32 s{S_CHANNEL}, s{S_WHOLE}"));
    out.line("s_cbranch_scc0 .Lwhole_done");
    // the narrow wave's weights of the two chunks `further` channels on, into set `s`: eight scalars an
    // output channel where both chunks are whole, four where the first alone is, none past them
    let weights_of_two = |out: &mut Source, s: u32, further: u32, tag: &str| {
        if further > 0 {
            out.line(&format!("s_add_u32 s{S_WORK}, s{S_CHANNEL}, {further}"));
            out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_WHOLE}"));
            out.line(&format!("s_cbranch_scc0 .Lweights_none_{tag}"));
        }
        out.line(&format!(
            "s_add_u32 s{S_WORK}, s{S_CHANNEL}, {}",
            further + chunk
        ));
        out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_WHOLE}"));
        out.line(&format!("s_cbranch_scc0 .Lweights_one_{tag}"));
        for (words, label) in [(2 * chunk, "none"), (chunk, "one")] {
            if words == chunk {
                out.label(&format!(".Lweights_one_{tag}"));
            }
            for i in 0..channels {
                let (to, pair) = (weight(s, i), S_ROWS + 2 * i);
                out.line(&format!(
                    "s_load_dwordx{words} s[{to}:{}], s[{pair}:{}], s{S_WEIGHT_OFFSET}",
                    to + words - 1,
                    pair + 1
                ));
            }
            out.line(&format!(
                "s_add_u32 s{S_WEIGHT_OFFSET}, s{S_WEIGHT_OFFSET}, {}",
                4 * words
            ));
            if words != chunk {
                out.line(&format!("s_branch .Lweights_{label}_{tag}"));
            }
        }
        out.label(&format!(".Lweights_none_{tag}"));
    };
    for first in 0..ahead {
        values(&mut out, first, first, &format!("first_{first}"));
    }
    if narrow {
        weights_of_two(&mut out, 0, 0, "first");
    } else {
        weights(&mut out, 0);
    }
    // four bodies: the value sets turn over four chunks, the weight sets over two
    let sets = ahead + 1;
    for body in 0..sets {
        out.label(&format!(".Lchunk_{body}"));
        out.comment(
            "this chunk's values are in once only the later chunks' are in flight; its weights",
        );
        out.line(&format!("s_wait_loadcnt 0x{:x}", chunk * (ahead - 1)));
        // the narrow wave's set is two chunks: its second chunk waits for nothing
        if !narrow || body % 2 == 0 {
            out.line("s_wait_kmcnt 0x0");
        }
        values(
            &mut out,
            (body + ahead) % sets,
            ahead,
            &format!("next_{body}"),
        );
        if narrow {
            if body % 2 == 0 {
                weights_of_two(
                    &mut out,
                    (body / 2 + 1) % 2,
                    2 * chunk,
                    &format!("next_{body}"),
                );
            }
        } else {
            out.line(&format!("s_add_u32 s{S_WORK}, s{S_CHANNEL}, {chunk}"));
            out.line(&format!("s_cmp_lt_u32 s{S_WORK}, s{S_WHOLE}"));
            out.line(&format!("s_cbranch_scc0 .Lwalk_{body}"));
            weights(&mut out, (body + 1) % 2);
            out.label(&format!(".Lwalk_{body}"));
        }
        for u in 0..chunk {
            let q = u % 2;
            for &(i, j) in &outputs {
                out.line(&format!(
                    "v_dual_mul_f32 v{}, s{}, v{} :: v_dual_add_f32 v{}, v{}, v{}",
                    product(q, i, j),
                    if narrow {
                        weight(body / 2, i) + chunk * (body % 2) + u
                    } else {
                        weight(body % 2, i) + u
                    },
                    pixel(body, u, j),
                    acc(i, j),
                    acc(i, j),
                    product(1 - q, i, j)
                ));
            }
        }
        out.line(&format!("s_add_u32 s{S_CHANNEL}, s{S_CHANNEL}, {chunk}"));
        out.line(&format!("s_cmp_lt_u32 s{S_CHANNEL}, s{S_WHOLE}"));
        if body + 1 == sets {
            out.line("s_cbranch_scc1 .Lchunk_0");
        } else {
            out.line("s_cbranch_scc0 .Lwhole_done");
        }
    }
    out.label(".Lwhole_done");
    out.comment("the last whole channel's sums (+0 where no chunk was whole)");
    for &(i, j) in &outputs {
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            acc(i, j),
            acc(i, j),
            product(1, i, j)
        ));
    }
    out.comment("the last one to four channels, one at a time, a read a pixel inside the tensor");
    out.label(".Ltail");
    out.line(&format!(
        "global_load_dword v{}, v{V_OFFSET}, s[{X}:{}]",
        pixel(0, 0, 0),
        X + 1
    ));
    out.line(&format!("s_mov_b32 s{S_WORK}, exec_lo"));
    out.line(&format!("s_and_b32 exec_lo, exec_lo, s{S_SECOND}"));
    out.line(&format!(
        "global_load_dword v{}, v{V_OFFSET}, s[{X}:{}] offset:4",
        pixel(0, 0, 1),
        X + 1
    ));
    out.line(&format!("s_mov_b32 exec_lo, s{S_WORK}"));
    for i in 0..channels {
        let pair = S_ROWS + 2 * i;
        out.line(&format!(
            "s_load_dword s{}, s[{pair}:{}], s{S_WEIGHT_OFFSET}",
            weight(0, i),
            pair + 1
        ));
    }
    out.line("s_waitcnt vmcnt(0) lgkmcnt(0)");
    for &(i, j) in &outputs {
        out.line(&format!(
            "v_mul_f32 v{}, s{}, v{}",
            product(0, i, j),
            weight(0, i),
            pixel(0, 0, j)
        ));
        out.line(&format!(
            "v_add_f32 v{}, v{}, v{}",
            acc(i, j),
            acc(i, j),
            product(0, i, j)
        ));
    }
    out.line(&format!("s_add_u32 s{X}, s{X}, s{S_PLANE_BYTES}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", X + 1, X + 1));
    out.line(&format!(
        "s_add_u32 s{S_WEIGHT_OFFSET}, s{S_WEIGHT_OFFSET}, 4"
    ));
    out.line(&format!("s_add_u32 s{S_CHANNEL}, s{S_CHANNEL}, 1"));
    out.line(&format!("s_cmp_lt_u32 s{S_CHANNEL}, s{S_INPUTS}"));
    out.line("s_cbranch_scc1 .Ltail");
    out.comment("the bias, after the whole sum: bias + acc");
    out.line(&format!(
        "s_bitcmp1_b32 s{S_FLAGS}, {}",
        BIAS.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunbiased");
    for i in 0..channels {
        out.line(&format!("s_add_u32 s{S_WORK}, s{S_FIRST_OUTPUT}, {i}"));
        out.line(&format!("s_min_u32 s{S_WORK}, s{S_WORK}, s{S_LAST}"));
        out.line(&format!("s_lshl_b32 s{S_WORK}, s{S_WORK}, 2"));
        out.line(&format!(
            "s_load_dword s{}, s[{BIAS_POINTER}:{}], s{S_WORK}",
            weight(0, i),
            BIAS_POINTER + 1
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for &(i, j) in &outputs {
        out.line(&format!(
            "v_add_f32 v{}, s{}, v{}",
            acc(i, j),
            weight(0, i),
            acc(i, j)
        ));
    }
    out.label(".Lunbiased");
    out.comment("fusion F1: the Relu select");
    out.line(&format!(
        "s_bitcmp1_b32 s{S_FLAGS}, {}",
        RELU.trailing_zeros()
    ));
    out.line("s_cbranch_scc0 .Lunrectified");
    for &(i, j) in &outputs {
        relu(&mut out, acc(i, j));
    }
    out.label(".Lunrectified");
    // the second weight set and the row pointers are spent after the walk: the tail's scalars
    let tiled: Vec<Vec<u32>> = (0..channels)
        .map(|i| (0..pixels).map(|j| acc(i, j)).collect())
        .collect();
    // the sum with a tensor: a value's element lies in the tensor where its store will lie in dst
    let sum = |out: &mut Source, name: &str, stream_first: bool| {
        let (tensor, moved, plane, real, entry) = (56, 44, 45, 46, 47);
        out.comment("the tensor's address in the block, moved as dst has moved to this batch, then to the tile's first channel");
        out.line(&format!(
            "s_load_dwordx2 s[{tensor}:{}], s[0:1], {TAIL_TENSOR_AT:#x}",
            tensor + 1
        ));
        out.line(&format!(
            "s_load_dwordx2 s[{moved}:{}], s[0:1], 0x0",
            moved + 1
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!("s_sub_u32 s{moved}, s{DST}, s{moved}"));
        out.line(&format!("s_add_u32 s{tensor}, s{tensor}, s{moved}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", tensor + 1, tensor + 1));
        out.line(&format!(
            "s_mul_i32 s{moved}, s{S_FIRST_OUTPUT}, s{S_PLANE}"
        ));
        out.line(&format!("s_lshl_b32 s{moved}, s{moved}, 2"));
        out.line(&format!("s_add_u32 s{tensor}, s{tensor}, s{moved}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", tensor + 1, tensor + 1));
        out.line(&format!("s_lshl_b32 s{plane}, s{S_PLANE}, 2"));
        out.line(&format!(
            "s_sub_u32 s{real}, s{S_OUTPUTS}, s{S_FIRST_OUTPUT}"
        ));
        out.line(&format!("s_mov_b32 s{entry}, exec_lo"));
        out.comment("four channels at a time: a real channel's two pixels (the second under its mask), then the sums");
        let tile: Vec<u32> = (0..channels).collect();
        for (batch, four) in tile.chunks(4).enumerate() {
            for (k, &i) in four.iter().enumerate() {
                let loaded = V_SIGMOID + pixels * k as u32;
                out.line(&format!("s_cmp_le_u32 s{real}, {i}"));
                out.line(&format!("s_cbranch_scc1 .Lafter_{name}_loaded_{batch}"));
                for j in 0..pixels {
                    if j == 1 {
                        out.line(&format!("s_and_b32 exec_lo, s{entry}, s{S_SECOND}"));
                    }
                    out.line(&format!(
                        "global_load_dword v{}, v{V_OFFSET}, s[{tensor}:{}]{}",
                        loaded + j,
                        tensor + 1,
                        if j == 1 { " offset:4" } else { "" }
                    ));
                }
                out.line(&format!("s_mov_b32 exec_lo, s{entry}"));
                out.line(&format!("s_add_u32 s{tensor}, s{tensor}, s{plane}"));
                out.line(&format!("s_addc_u32 s{}, s{}, 0", tensor + 1, tensor + 1));
            }
            out.label(&format!(".Lafter_{name}_loaded_{batch}"));
            out.line("s_waitcnt vmcnt(0)");
            for (k, &i) in four.iter().enumerate() {
                for j in 0..pixels {
                    let (value, loaded) = (acc(i, j), V_SIGMOID + pixels * k as u32 + j);
                    if stream_first {
                        out.line(&format!("v_add_f32 v{value}, v{value}, v{loaded}"));
                    } else {
                        out.line(&format!("v_add_f32 v{value}, v{loaded}, v{value}"));
                    }
                }
            }
        }
    };
    tail(
        &mut out,
        &TailRegisters {
            values: &tiled,
            vector: [V_SIGMOID, V_SIGMOID + 1],
            sigmoid: V_SIGMOID,
            head: 52,
            record: 56,
            operands: 44,
            bytes: 60,
            work: S_WORK,
            flags: S_FLAGS,
            sum: Some(&sum),
        },
        &|out, i, into| {
            out.line(&format!("s_add_u32 s{into}, s{S_FIRST_OUTPUT}, {i}"));
            out.line(&format!("s_min_u32 s{into}, s{into}, s{S_LAST}"));
        },
        ".Lafter_done",
    );
    out.label(".Lafter_done");
    let results: Vec<u32> = outputs.iter().map(|&(i, j)| acc(i, j)).collect();
    silu(
        &mut out,
        &results,
        V_SIGMOID,
        V_SIGMOID + SIGMOID_SCRATCH,
        S_SILU,
        S_FLAGS,
        ".Lstore",
    );
    out.label(".Lstore");
    out.comment("one store a real output: dst + ((m0 + i) * P + p + j) * 4; the second pixels under their mask");
    out.line(&format!(
        "s_sub_u32 s{S_VALID}, s{S_OUTPUTS}, s{S_FIRST_OUTPUT}"
    ));
    out.line(&format!(
        "s_mul_i32 s{S_WORK}, s{S_FIRST_OUTPUT}, s{S_PLANE}"
    ));
    out.line(&format!("s_lshl_b32 s{S_WORK}, s{S_WORK}, 2"));
    out.line(&format!("s_add_u32 s{DST}, s{DST}, s{S_WORK}"));
    out.line(&format!("s_addc_u32 s{}, s{}, 0", DST + 1, DST + 1));
    out.line(&format!("s_lshl_b32 s{S_LAST}, s{S_PLANE}, 2"));
    // a lane's two pixels lie side by side, so the lanes that hold both store them as one run of
    // bytes; a lane with the first alone (the last of an odd plane) stores its one
    out.line(&format!("s_mov_b32 s{S_WORK}, exec_lo"));
    out.line(&format!("s_mov_b32 s{W}, s{DST}"));
    out.line(&format!("s_mov_b32 s{}, s{}", W + 1, DST + 1));
    out.line(&format!("s_and_b32 exec_lo, s{S_WORK}, s{S_SECOND}"));
    out.line("s_cbranch_scc0 .Lstored_0");
    for i in 0..channels {
        out.line(&format!("s_cmp_le_u32 s{S_VALID}, {i}"));
        out.line("s_cbranch_scc1 .Lstored_0");
        for j in 0..pixels {
            out.line(&format!("v_mov_b32 v{}, v{}", V_SIGMOID + j, acc(i, j)));
        }
        out.line(&format!(
            "global_store_dwordx2 v{V_OFFSET}, v[{}:{}], s[{W}:{}]",
            V_SIGMOID,
            V_SIGMOID + 1,
            W + 1
        ));
        out.line(&format!("s_add_u32 s{W}, s{W}, s{S_LAST}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", W + 1, W + 1));
    }
    out.label(".Lstored_0");
    out.line(&format!("s_mov_b32 s{W}, s{DST}"));
    out.line(&format!("s_mov_b32 s{}, s{}", W + 1, DST + 1));
    out.line(&format!("s_and_not1_b32 exec_lo, s{S_WORK}, s{S_SECOND}"));
    out.line("s_cbranch_scc0 .Ldone");
    for i in 0..channels {
        out.line(&format!("s_cmp_le_u32 s{S_VALID}, {i}"));
        out.line("s_cbranch_scc1 .Ldone");
        out.line(&format!(
            "global_store_dword v{V_OFFSET}, v{}, s[{W}:{}]",
            acc(i, 0),
            W + 1
        ));
        out.line(&format!("s_add_u32 s{W}, s{W}, s{S_LAST}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", W + 1, W + 1));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}
