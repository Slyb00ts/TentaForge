// =============================================================================
// File: graph_gather.rs
// Description: The four tensor-graph programs (TF-P02-080 S6, profile versions 2 and 6) that read every operand element through a per-axis geometry: Add-7, Mul-7, Sub-7, Div-7, PRelu-16 and Equal-19 with multidirectional broadcast and the F2 Resize gather, Where-16 over three broadcast operands, the strided copy of Transpose/Reshape/Identity/Slice, the Concat scatter and the F3 port copy with its optional Sigmoid, and the standalone nearest Resize. Each thread writes one destination element in row-major order.
// Example: kernel-forge graph-add backends/amd/asm/graph_add_gfx1201_v1.s
// =============================================================================

//! **The geometry block** (written by the backend's `graph_program::GatherGeometry`, one per dispatch,
//! in the load's constant memory). For each destination axis `k`, outermost first, a 32-byte
//! record: `extent`, the division multiplier and shift of `extent` (see
//! `graph_common::divide_vector`), a mode word, then one word per operand. Bit `j` of the mode
//! makes operand `j` read the axis through a table — its word is then the index, in 32-bit words
//! from the start of the block, of that axis's table of element offsets (a Resize index map,
//! already multiplied by the operand's stride) — and otherwise its word is the operand's element
//! stride on the axis (zero on a broadcast axis). The tables follow the records in the same block.
//!
//! A thread splits its destination index into coordinates innermost axis first and sums one
//! offset per axis and operand. Offsets are element counts below 2³⁰, so every byte offset fits 32 bits; the host refuses more.

use super::graph_common::{
    SIGMOID_SCRATCH, divide_scalar, divide_vector, flat_prologue, hardsigmoid, relu, sigmoid, sqrt,
};
use super::sampling::divide_f32;
use crate::asm::Source;

/// The VGPR each operand's element offset accumulates in: operands 0 and 1 in `v3` and `v4`, Where's
/// third in `v9` (the axis walk's quotient and scratch take `v5` to `v7`).
const OFFSET_REGISTERS: [u32; 3] = [3, 4, 9];

/// The first SGPR the axis records are loaded into, all eight at the program's start (64 SGPRs, `s40` to `s103`); the axis walk
/// reads a record through `M0` (`s_movrels`) instead of a scalar load an axis.
const RECORDS_AT: u32 = 40;

/// Bytes of one axis record of the geometry block.
pub const AXIS_RECORD_BYTES: u32 = 32;

/// Bit 0 of the copy's flags word: apply the Sigmoid epilogue (fusion F3 with Sigmoid).
pub const COPY_SIGMOID: u32 = 1;

/// Bit 1 of the Add program's flags word: one IEEE multiply instead of the add (Mul-7). The
/// family's flag bits are disjoint, so a flag given to the wrong program is refused by its value.
pub const ADD_MUL: u32 = 2;

/// Bit 3 of the Add program's flags word: one IEEE subtraction `src0 − src1` instead of the add
/// (Sub-7, profile version 4).
pub const ADD_SUB: u32 = 8;

/// Bit 4 of the Add program's flags word: the correctly rounded IEEE quotient `src0 / src1`
/// instead of the add (Div-7, profile version 4), the division idiom with denormals kept.
pub const ADD_DIV: u32 = 16;

/// Bit 5 of the Add program's flags word: PRelu-16 (profile version 6), `src0 < 0 ? f32(src1 · src0)
/// : src0`, operand 1 the slope broadcast to operand 0.
pub const ADD_PRELU: u32 = 32;

/// Bit 6 of the Add program's flags word: Equal-19 on f32 (profile version 6), `src0 == src1` into the
/// bool byte (1 or 0; `+0 == −0`, a NaN equals nothing), written one byte an element.
pub const ADD_EQUAL: u32 = 64;

/// Bit 2 of the copy's flags word: write the element at operand 1's offset instead of at the
/// thread's own index (a scatter: one Concat operand into its part of the result). The geometry's
/// operand-1 words are then the destination's strides.
pub const COPY_SCATTER: u32 = 4;

/// Bit 7 of the copy's flags word: Pad-19 `constant` (profile version 7). The geometry's operand-1 column counts, per element,
/// the axes on which the destination coordinate lies outside the source's window (a table of 0 and 1 on each padded axis); where
/// it is not zero the element is the fill value, the low word of the `src1` slot, else the gathered source element.
pub const COPY_PAD: u32 = 128;

/// What a program of this family does with the gathered elements.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Shape {
    /// `dst = src0 + src1`, one IEEE add, or (by the flags) one IEEE multiply, subtraction or
    /// correctly rounded division.
    Add,
    /// `dst = src0`, then the Sigmoid when the flags say so, written at the thread's index or (a
    /// scatter) at operand 1's offset.
    Copy,
    /// `dst = src0`.
    Resize,
    /// Where-16 (profile version 6): `dst = src0 != 0 ? src1 : src2`, `src0` the bool byte, the three
    /// broadcast to the result.
    Where,
}

impl Shape {
    /// The operand offsets the walk forms: the copy's second is its scatter destination.
    const fn operands(self) -> u32 {
        match self {
            Self::Add | Self::Copy => 2,
            Self::Resize => 1,
            Self::Where => 3,
        }
    }
}

/// Kernarg block, shared by the three: `dst` (8), `src0` (8), `src1` (8, the Add's alone),
/// `geometry` (8), `count` (4), `flags` (4), `rank` (4), `base` (4): the element offset operand 0
/// starts at (a Slice's first element; zero otherwise), so a negative per-axis stride never
/// takes an offset below zero.
pub fn add() -> String {
    write(
        Shape::Add,
        "graph_add_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Add-7, Mul-7, Sub-7, Div-7, PRelu-16 and Equal-19: multidirectional broadcast by per-axis strides (zero on a broadcast axis) and fusion F2's Resize-nearest gather through load-time index maps, one IEEE add (or, by flag, one IEEE multiply, subtraction, correctly rounded quotient, the PRelu select of a rounded product, or the comparison into a bool byte) per destination element, single-precision denormals kept.",
    )
}

/// The strided copy: Transpose, Reshape and Identity as copies, and fusion F3's output-port copy.
pub fn copy_strided() -> String {
    write(
        Shape::Copy,
        "graph_copy_strided_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph strided copy: Transpose, Reshape, Identity and Slice as element copies through per-axis (possibly negative) strides from a base offset, rank up to eight, lanes over the destination's innermost axis, with fusion F3's optional Sigmoid epilogue (the S6 packet's exact sequence), Pad-19's constant fill through a window column, and a scatter mode that writes one Concat operand into its part of the result, single-precision denormals kept.",
    )
}

/// **Where-16** (profile version 6): the condition (one byte an element), `x` and `y` read through
/// the same per-axis geometry with a third operand column (word 6 of each axis record); the
/// kernarg block adds `src2` (`y`) at `0x30` after the shared 48 bytes.
pub fn where_select() -> String {
    write(
        Shape::Where,
        "graph_where_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Where-16: condition ? x : y with the three operands broadcast to the result by per-axis strides, the condition one byte an element, x and y f32, one destination element a thread; a copy, so every bit of the chosen element is kept.",
    )
}

/// The standalone Resize-11, nearest, asymmetric, floor.
pub fn resize_nearest() -> String {
    write(
        Shape::Resize,
        "graph_resize_nearest_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Resize-11 (nearest, asymmetric, floor): an element gather through per-axis index maps the host computes at load by the contract's binary64 rule, so the program does no index arithmetic beyond the table walk.",
    )
}

fn write(shape: Shape, file: &str, description: &str) -> String {
    let mut out = Source::new(file, description);
    out.comment("s[4:5] dst, s[6:7] src0, s[8:9] src1, s[10:11] geometry");
    out.comment("s12 count, s13 flags, s14 rank, s15 operand 0's base offset");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    if shape == Shape::Where {
        out.comment("s[32:33] src2 (Where's y)");
        out.line("s_load_dwordx2 s[32:33], s[0:1], 0x30");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 12, 16, 17);
    out.comment("v2 what is left of the index, v3 and v4 the operands' element offsets");
    out.comment("(32-bit wrapping sums: a negative stride is its two's complement)");
    out.line("v_mov_b32 v2, v1");
    out.line("v_mov_b32 v3, s15");
    out.line("v_mov_b32 v4, 0");
    if shape == Shape::Where {
        out.line(&format!("v_mov_b32 v{}, 0", OFFSET_REGISTERS[2]));
    }
    out.line("s_cmp_eq_u32 s14, 0");
    out.line("s_cbranch_scc1 .Lgathered");
    out.comment("every axis record at once: the eight a block can hold, into s[40:103] (a slot reserves the eight)");
    for k in 0..4 {
        out.line(&format!(
            "s_load_dwordx16 s[{}:{}], s[10:11], {:#x}",
            RECORDS_AT + 16 * k,
            RECORDS_AT + 16 * k + 15,
            64 * k
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "s18 = the innermost record's first SGPR, relative to s40; s19 counts the axes left",
    );
    out.line("s_sub_u32 s18, s14, 1");
    out.line(&format!(
        "s_lshl_b32 s18, s18, {}",
        (AXIS_RECORD_BYTES / 4).trailing_zeros()
    ));
    out.line("s_mov_b32 s19, s14");
    out.label(".Laxis");
    out.comment("s24 extent, s25 multiplier, s26 shift, s27 mode, s28 operand 0, s29 operand 1, s30 operand 2");
    out.line("s_mov_b32 m0, s18");
    for pair in 0..4 {
        out.line(&format!(
            "s_movrels_b64 s[{}:{}], s[{}:{}]",
            24 + 2 * pair,
            25 + 2 * pair,
            RECORDS_AT + 2 * pair,
            RECORDS_AT + 1 + 2 * pair
        ));
    }
    divide_vector(&mut out, 2, 25, 26, 5);
    out.line("v_mul_lo_u32 v6, v5, s24");
    out.line("v_sub_u32 v6, v2, v6");
    out.line("v_mov_b32 v2, v5");
    for operand in 0..shape.operands() {
        let word = 28 + operand;
        let offset = OFFSET_REGISTERS[operand as usize];
        out.comment(&format!(
            "operand {operand}: a table entry when mode bit {operand} is set, else c * stride"
        ));
        out.line(&format!("s_bitcmp1_b32 s27, {operand}"));
        out.line(&format!("s_cbranch_scc1 .Ltable{operand}"));
        out.line(&format!("v_mul_lo_u32 v7, v6, s{word}"));
        out.line(&format!("v_add_u32 v{offset}, v{offset}, v7"));
        out.line(&format!("s_branch .Lnext{operand}"));
        out.label(&format!(".Ltable{operand}"));
        out.line(&format!("v_add_u32 v7, s{word}, v6"));
        out.line("v_lshlrev_b32 v7, 2, v7");
        out.line("global_load_dword v7, v7, s[10:11]");
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_add_u32 v{offset}, v{offset}, v7"));
        out.label(&format!(".Lnext{operand}"));
    }
    out.line(&format!("s_sub_u32 s18, s18, {}", AXIS_RECORD_BYTES / 4));
    out.line("s_sub_u32 s19, s19, 1");
    out.line("s_cmp_lg_u32 s19, 0");
    out.line("s_cbranch_scc1 .Laxis");
    out.label(".Lgathered");
    if shape == Shape::Where {
        out.comment("the condition byte, then x and y");
        out.line("global_load_ubyte v8, v3, s[6:7]");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line("global_load_dword v10, v4, s[8:9]");
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", OFFSET_REGISTERS[2]));
        out.line(&format!(
            "global_load_dword v11, v{}, s[32:33]",
            OFFSET_REGISTERS[2]
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.line("v_cmp_ne_u32 vcc_lo, 0, v8");
        out.line("v_cndmask_b32 v8, v11, v10, vcc_lo");
        out.line("v_lshlrev_b32 v1, 2, v1");
        out.line("global_store_dword v1, v8, s[4:5]");
        out.label(".Ldone");
        out.line("s_endpgm");
        return out.finish();
    }
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v8, v3, s[6:7]");
    if shape == Shape::Add {
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line("global_load_dword v9, v4, s[8:9]");
    }
    out.line("s_waitcnt vmcnt(0)");
    match shape {
        Shape::Add => {
            out.comment("Mul-7, Sub-7 or Div-7 when the flags ask for it, else Add-7");
            out.line(&format!("s_bitcmp1_b32 s13, {}", ADD_MUL.trailing_zeros()));
            out.line("s_cbranch_scc1 .Lmultiply");
            out.line(&format!("s_bitcmp1_b32 s13, {}", ADD_SUB.trailing_zeros()));
            out.line("s_cbranch_scc1 .Lsubtract");
            out.line(&format!("s_bitcmp1_b32 s13, {}", ADD_DIV.trailing_zeros()));
            out.line("s_cbranch_scc1 .Ldivide");
            out.line(&format!(
                "s_bitcmp1_b32 s13, {}",
                ADD_PRELU.trailing_zeros()
            ));
            out.line("s_cbranch_scc1 .Lprelu");
            out.line(&format!(
                "s_bitcmp1_b32 s13, {}",
                ADD_EQUAL.trailing_zeros()
            ));
            out.line("s_cbranch_scc1 .Lequal");
            out.line("v_add_f32 v8, v8, v9");
            out.line("s_branch .Lstore");
            out.label(".Lmultiply");
            out.line("v_mul_f32 v8, v8, v9");
            out.line("s_branch .Lstore");
            out.label(".Lsubtract");
            out.line("v_sub_f32 v8, v8, v9");
            out.line("s_branch .Lstore");
            out.label(".Lprelu");
            out.comment("PRelu-16: x < 0 ? slope * x : x (a NaN x fails the compare and is kept)");
            out.line("v_mul_f32 v10, v9, v8");
            out.line("v_cmp_gt_f32 vcc_lo, 0, v8");
            out.line("v_cndmask_b32 v8, v8, v10, vcc_lo");
            out.line("s_branch .Lstore");
            out.label(".Lequal");
            out.comment("Equal-19: a == b into the bool byte, one byte an element");
            out.line("v_cmp_eq_f32 vcc_lo, v8, v9");
            out.line("v_cndmask_b32_e64 v8, 0, 1, vcc_lo");
            out.line("global_store_byte v1, v8, s[4:5]");
            out.line("s_branch .Ldone");
            out.label(".Ldivide");
            divide_f32(&mut out, 8, 8, 9, [10, 11, 12, 13, 14]);
            out.label(".Lstore");
        }
        Shape::Copy => {
            out.comment("fusion F3: the port's Sigmoid, when the flags ask for it");
            out.line(&format!(
                "s_bitcmp1_b32 s13, {}",
                COPY_SIGMOID.trailing_zeros()
            ));
            out.line("s_cbranch_scc0 .Lstore");
            sigmoid(&mut out, 8, 10);
            out.label(".Lstore");
            out.comment(
                "Pad-19 constant: the fill where operand 1 counts an axis outside the window",
            );
            out.line(&format!("s_bitcmp1_b32 s13, {}", COPY_PAD.trailing_zeros()));
            out.line("s_cbranch_scc0 .Lunpadded");
            out.line("v_mov_b32 v10, s8");
            out.line("v_cmp_ne_u32 vcc_lo, 0, v4");
            out.line("v_cndmask_b32 v8, v8, v10, vcc_lo");
            out.label(".Lunpadded");
            out.comment("a scatter writes at operand 1's offset, not at the thread's index");
            out.line(&format!(
                "s_bitcmp1_b32 s13, {}",
                COPY_SCATTER.trailing_zeros()
            ));
            out.line("s_cbranch_scc0 .Lindexed");
            out.line("v_mov_b32 v1, v4");
            out.label(".Lindexed");
        }
        Shape::Resize | Shape::Where => {}
    }
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v8, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    const { assert!(10 + SIGMOID_SCRATCH <= 24) };
    out.finish()
}

/// **The embedding lookup** (profile version 7, Gather-11 on axis 0): one destination element a thread.
///
/// Kernarg block (48 bytes; the backend's `graph_program::EmbeddingArguments`): `dst` (8), `table` (8), `ids` (8), `count`
/// (the destination's elements), `row` (the table's row length), `row`'s division multiplier and shift, `rows` (the table's
/// row count) and a word of padding.
///
/// Element `t` is column `c = t mod row` of index `k = t / row`. The index is the little-endian `int64` at `ids + 8k`; a
/// negative one counts once from the end (`id + rows`, a 64-bit sum), and one outside `[0, rows)` after that gives `+0.0`
/// (the CPU oracle's `embedding_f32`). A copy: every bit of the chosen element is kept. The host keeps the index count below
/// 2²⁸ and `rows · row` below 2³⁰, so every byte offset fits 32 bits.
pub fn embedding() -> String {
    let mut out = Source::new(
        "graph_embedding_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph embedding lookup (Gather-11 on axis 0, profile version 7): int64 indices, a negative one counted once from the end, one outside the table a row of +0.0, one f32 element copied a thread.",
    );
    out.comment("s[4:5] dst, s[6:7] table, s[8:9] ids, s10 count, s11 row");
    out.comment("s12/s13 row's multiplier and shift, s14 rows");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 10, 16, 17);
    out.comment("v2 = k, the index; v3 = c, the column");
    divide_vector(&mut out, 1, 12, 13, 2);
    out.line("v_mul_lo_u32 v3, v2, s11");
    out.line("v_sub_nc_u32 v3, v1, v3");
    out.comment("v[4:5] = the int64 index");
    out.line("v_lshlrev_b32 v4, 3, v2");
    out.line("global_load_dwordx2 v[4:5], v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a negative index counts once from the end: id + rows, 64 bits");
    out.line("v_cmp_gt_i32_e64 s18, 0, v5");
    out.line("v_add_co_u32 v6, vcc_lo, v4, s14");
    out.line("v_add_co_ci_u32_e32 v7, vcc_lo, 0, v5, vcc_lo");
    out.line("v_cndmask_b32_e64 v4, v4, v6, s18");
    out.line("v_cndmask_b32_e64 v5, v5, v7, s18");
    out.comment("s18 = the lanes whose index is in [0, rows)");
    out.line("v_cmp_eq_u32_e64 s18, 0, v5");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s14, v4");
    out.line("s_and_b32 s18, s18, vcc_lo");
    out.comment(
        "the element id * row + c, read at offset zero outside the table and replaced by +0.0",
    );
    out.line("v_mul_lo_u32 v6, v4, s11");
    out.line("v_add_nc_u32 v6, v6, v3");
    out.line("v_cndmask_b32_e64 v6, 0, v6, s18");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("global_load_dword v7, v6, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_cndmask_b32_e64 v7, 0, v7, s18");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v7, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Operands a [`chain`] reads: the head operation's two, then one a later operation.
pub const CHAIN_OPERANDS: u32 = 8;
/// Axes a [`chain`]'s geometry holds (after coalescing).
pub const CHAIN_RANK: u32 = 4;
/// Bytes of one [`chain`] axis record: extent, its division multiplier and shift, a reserved word,
/// one element stride an operand, four reserved words.
pub const CHAIN_RECORD_BYTES: u32 = 64;
/// Bits 0 and 1 of a [`chain`] operation word: 0 Add-7, 1 Mul-7, 2 Sub-7, 3 Div-7.
pub const CHAIN_KIND_MASK: u32 = 3;
/// Bit 2 of a later operation's word: the stream (the previous result) is the operation's second
/// operand, its own operand the first.
pub const CHAIN_STREAM_RIGHT: u32 = 4;
/// Bits 3 and up of an operation word: a unary operation on the stream (or, for the head, on operand
/// 0) when nonzero, the binary kind bits then unread: `1 + s` for the transcendental program's
/// selector `s` (Erf to Softplus), then [`CHAIN_UNARY_RELU`] to [`CHAIN_UNARY_RECIPROCAL`], each
/// exactly the Transcend or Unary program's sequence for it.
pub const CHAIN_UNARY_SHIFT: u32 = 3;
/// The unary codes of the Unary program's operators a chain takes (Relu-6, Sigmoid-6, Sqrt-6, Pow-7
/// with the exponent 2, Reciprocal-13).
pub const CHAIN_UNARY_RELU: u32 = 7;
pub const CHAIN_UNARY_SIGMOID: u32 = 8;
pub const CHAIN_UNARY_SQRT: u32 = 9;
pub const CHAIN_UNARY_SQUARE: u32 = 10;
pub const CHAIN_UNARY_RECIPROCAL: u32 = 11;
/// **HardSwish on the stream** (TF-P02-080, the PP-OCR detector's PP-LCNet blocks): a HardSigmoid-6 of
/// the stream `t` with the block's `alpha` and `beta` (exactly the Unary program's sequence,
/// [`hardsigmoid`]), then the Mul-7 of `t` and that value, `v_mul_f32 t, h` (the Mul named `t` first).
pub const CHAIN_UNARY_HARDSWISH: u32 = 12;
/// The same with the Mul naming the HardSigmoid first: `v_mul_f32 h, t`.
pub const CHAIN_UNARY_HARDSWISH_SWAPPED: u32 = 13;
/// **HardSigmoid-6 on the stream** (TF-P02-080, the PP-OCR detector's squeeze-excitation gates): exactly the Unary program's
/// sequence ([`hardsigmoid`]) with the block's `alpha` and `beta`.
pub const CHAIN_UNARY_HARDSIGMOID: u32 = 14;
/// `alpha` and `beta` of the chain's HardSwish or HardSigmoid (f32 bits), loaded from the block's words at `0x80`.
const CHAIN_HARDSWISH_ALPHA: u32 = 104;
const CHAIN_HARDSWISH_BETA: u32 = 105;

/// The first SGPR of the chain's axis records (all four at the start, `s40` to `s103`).
const CHAIN_RECORDS_AT: u32 = 40;
/// Each operand's element offset accumulates in `v[10 + o]`, its value lands in `v[64 + o]`, above
/// every register the unary block ([`chain_unary`]) clobbers.
const CHAIN_OFFSETS: u32 = 10;
const CHAIN_VALUES: u32 = 64;
/// The running result.
const CHAIN_RESULT: u32 = 72;
/// The operation words, moved out of the unary block's masks once the operands are loaded.
const CHAIN_WORDS: u32 = 72;
/// The unary code of the operation being run, and the operation to return to after the unary block.
const CHAIN_UNARY_CODE: u32 = 37;
const CHAIN_RETURN: u32 = 39;

/// One operation of a [`chain`] on `v8` (first operand) and `v9` (second) into the result, by the
/// kind in `s{word}`: exactly the Add program's instruction for that kind (the add, multiply and
/// subtraction one rounding each, the quotient the same correctly rounded sequence), or a unary one on
/// `v8` through the block every operation shares ([`chain_unary`]).
fn chain_operation(out: &mut Source, word: u32, op: u32, label: &str) {
    out.line(&format!(
        "s_lshr_b32 s{CHAIN_UNARY_CODE}, s{word}, {CHAIN_UNARY_SHIFT}"
    ));
    out.line(&format!("s_cmp_eq_u32 s{CHAIN_UNARY_CODE}, 0"));
    out.line(&format!("s_cbranch_scc1 .Lbinary_{label}"));
    out.line(&format!("s_mov_b32 s{CHAIN_RETURN}, {op}"));
    out.line("s_branch .Lunary");
    out.label(&format!(".Lreturn_{op}"));
    out.line(&format!("s_branch .Ldone_{label}"));
    out.label(&format!(".Lbinary_{label}"));
    out.line(&format!("s_and_b32 s36, s{word}, {CHAIN_KIND_MASK}"));
    out.line("s_cmp_eq_u32 s36, 1");
    out.line(&format!("s_cbranch_scc1 .Lmultiply_{label}"));
    out.line("s_cmp_eq_u32 s36, 2");
    out.line(&format!("s_cbranch_scc1 .Lsubtract_{label}"));
    out.line("s_cmp_eq_u32 s36, 3");
    out.line(&format!("s_cbranch_scc1 .Ldivide_{label}"));
    out.line(&format!("v_add_f32 v{CHAIN_RESULT}, v8, v9"));
    out.line(&format!("s_branch .Ldone_{label}"));
    out.label(&format!(".Lmultiply_{label}"));
    out.line(&format!("v_mul_f32 v{CHAIN_RESULT}, v8, v9"));
    out.line(&format!("s_branch .Ldone_{label}"));
    out.label(&format!(".Lsubtract_{label}"));
    out.line(&format!("v_sub_f32 v{CHAIN_RESULT}, v8, v9"));
    out.line(&format!("s_branch .Ldone_{label}"));
    out.label(&format!(".Ldivide_{label}"));
    divide_f32(out, CHAIN_RESULT, 8, 9, [10, 11, 12, 13, 14]);
    out.label(&format!(".Ldone_{label}"));
}

/// **The unary block of a [`chain`]**, once after its end: `v8` into the result by the code in
/// `s37`, each operator exactly the Transcend or Unary program's sequence (the same instructions on the
/// same registers' values), then back to the operation numbered in `s39`.
fn chain_unary(out: &mut Source) {
    out.label(".Lunary");
    out.line("v_mov_b32 v3, v8");
    out.line(&format!(
        "s_cmp_ge_u32 s{CHAIN_UNARY_CODE}, {CHAIN_UNARY_RELU}"
    ));
    out.line("s_cbranch_scc1 .Lunary_lanes");
    out.comment("the transcendental program's operators: its selector is the code less one");
    out.line(&format!(
        "s_sub_u32 s{CHAIN_UNARY_CODE}, s{CHAIN_UNARY_CODE}, 1"
    ));
    super::graph_transcend::operators(out, CHAIN_UNARY_CODE, "transcend_");
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_lanes");
    out.comment("the Unary program's operators");
    for (code, name) in [
        (CHAIN_UNARY_SIGMOID, "sigmoid"),
        (CHAIN_UNARY_SQRT, "sqrt"),
        (CHAIN_UNARY_SQUARE, "square"),
        (CHAIN_UNARY_RECIPROCAL, "reciprocal"),
        (CHAIN_UNARY_HARDSWISH, "hardswish"),
        (CHAIN_UNARY_HARDSWISH_SWAPPED, "hardswish_swapped"),
        (CHAIN_UNARY_HARDSIGMOID, "hardsigmoid"),
    ] {
        out.line(&format!("s_cmp_eq_u32 s{CHAIN_UNARY_CODE}, {code}"));
        out.line(&format!("s_cbranch_scc1 .Lunary_{name}"));
    }
    relu(out, 3);
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_sigmoid");
    sigmoid(out, 3, 4);
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_sqrt");
    sqrt(out, 3, 4, 14);
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_square");
    out.line("v_mul_f32 v3, v3, v3");
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_reciprocal");
    out.line("v_mov_b32 v4, 1.0");
    divide_f32(out, 3, 4, 3, [5, 6, 7, 8, 9]);
    out.line("s_branch .Lunary_done");
    out.comment(
        "HardSwish: h = HardSigmoid(t) as the Unary program computes it, then the Mul in its order",
    );
    out.label(".Lunary_hardswish");
    out.line("v_mov_b32 v4, v3");
    hardsigmoid(out, 4, CHAIN_HARDSWISH_ALPHA, CHAIN_HARDSWISH_BETA);
    out.line("v_mul_f32 v3, v3, v4");
    out.line("s_branch .Lunary_done");
    out.label(".Lunary_hardswish_swapped");
    out.line("v_mov_b32 v4, v3");
    hardsigmoid(out, 4, CHAIN_HARDSWISH_ALPHA, CHAIN_HARDSWISH_BETA);
    out.line("v_mul_f32 v3, v4, v3");
    out.line("s_branch .Lunary_done");
    out.comment("HardSigmoid: the Unary program's sequence on the stream");
    out.label(".Lunary_hardsigmoid");
    hardsigmoid(out, 3, CHAIN_HARDSWISH_ALPHA, CHAIN_HARDSWISH_BETA);
    out.label(".Lunary_done");
    out.line(&format!("v_mov_b32 v{CHAIN_RESULT}, v3"));
    for op in 0..CHAIN_OPERANDS - 1 {
        out.line(&format!("s_cmp_eq_u32 s{CHAIN_RETURN}, {op}"));
        out.line(&format!("s_cbranch_scc1 .Lreturn_{op}"));
    }
    out.line("s_endpgm");
}

/// **An elementwise chain in one dispatch** (TF-P02-082 performance slice): up to seven Add-7, Mul-7,
/// Sub-7 and Div-7 nodes, each but the first taking the previous one's result (the stream) as one
/// operand and one value of its own as the other, all of one result shape, every operand broadcast
/// to it by strides. One thread an element: it reads its element of every operand, then runs the
/// operations in order, each exactly the Add program's instruction for its kind on the same two
/// operands in the same order, so the result is bit for bit the one the separate dispatches wrote;
/// the intermediate results are never stored. Since the second chain slice a node may also be unary
/// on the stream (the head on operand 0): the Transcend program's six operators and the Unary
/// program's Relu, Sigmoid, Sqrt, square and Reciprocal, run through one block after the program's
/// end ([`chain_unary`]) with the programs' own instructions; its operand slot holds a value it never
/// uses (the host repeats operand 0 there).
///
/// Kernarg block (136 bytes; the backend's `graph_program::ChainArguments`): `dst` (8), the geometry
/// (8), `count`, `rank` (1 to [`CHAIN_RANK`]), `ops` (2 to 7), a reserved word, eight operand
/// addresses (8 each; an operand past `ops + 1` is never read), eight operation words, then the
/// HardSwish's `alpha` and `beta` ([`CHAIN_UNARY_HARDSWISH`]; zero where the chain has none). The geometry
/// is `rank` records of [`CHAIN_RECORD_BYTES`], outermost axis first. Element offsets, extents and
/// strides are below 2²⁴ (the host refuses more), so one 24-bit multiply-add an axis and operand
/// forms every offset.
pub fn chain() -> String {
    let mut out = Source::new(
        "graph_chain_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph elementwise chain: up to seven Add-7, Mul-7, Sub-7 and Div-7 nodes and unary Erf-13, Tanh-13, Sin-7, Cos-7, Exp-13, Softplus-1, Relu-6, Sigmoid-6, Sqrt-6, Pow-7 (exponent 2) and Reciprocal-13 nodes in one dispatch, each after the first taking the previous result (and a binary one one operand of its own), every operand broadcast to the one result shape by per-axis strides; one destination element a thread, each operation exactly the Add, Transcend or Unary program's instructions on the same values in the same order, the intermediates never stored, single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] geometry, s8 count, s9 rank, s10 ops, s[12:27] operands, s[28:35] operation words");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx16 s[20:35], s[0:1], 0x40");
    out.comment("the HardSwish's alpha and beta (read only by that operation)");
    out.line(&format!(
        "s_load_dwordx2 s[{CHAIN_HARDSWISH_ALPHA}:{CHAIN_HARDSWISH_BETA}], s[0:1], 0x80"
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    // s37 and s38 are free (the operand addresses are s[12:27])
    flat_prologue(&mut out, 1, 8, 37, 38);
    out.comment("every axis record at once: four of 64 bytes into s[40:103]");
    for k in 0..4 {
        out.line(&format!(
            "s_load_dwordx16 s[{}:{}], s[6:7], 0x{:x}",
            CHAIN_RECORDS_AT + 16 * k,
            CHAIN_RECORDS_AT + 16 * k + 15,
            64 * k
        ));
    }
    out.line("v_mov_b32 v2, v1");
    for o in 0..CHAIN_OPERANDS {
        out.line(&format!("v_mov_b32 v{}, 0", CHAIN_OFFSETS + o));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the coordinates innermost axis first; axis a's record is s[40 + 16a ..]");
    for axis in (0..CHAIN_RANK).rev() {
        let record = CHAIN_RECORDS_AT + 16 * axis;
        out.line(&format!("s_cmp_le_u32 s9, {axis}"));
        out.line(&format!("s_cbranch_scc1 .Laxis_{axis}_done"));
        divide_vector(&mut out, 2, record + 1, record + 2, 5);
        out.line(&format!("v_mul_u32_u24 v6, v5, s{record}"));
        out.line("v_sub_u32 v6, v2, v6");
        out.line("v_mov_b32 v2, v5");
        for o in 0..CHAIN_OPERANDS {
            out.line(&format!(
                "v_mad_u32_u24 v{0}, v6, s{1}, v{0}",
                CHAIN_OFFSETS + o,
                record + 4 + o
            ));
        }
        out.label(&format!(".Laxis_{axis}_done"));
    }
    out.comment("every operand's element: the head's two, then one a later operation");
    for o in 0..CHAIN_OPERANDS {
        if o >= 2 {
            out.line(&format!("s_cmp_lt_u32 s10, {o}"));
            out.line("s_cbranch_scc1 .Lloaded");
        }
        out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", CHAIN_OFFSETS + o));
        out.line(&format!(
            "global_load_dword v{}, v{}, s[{}:{}]",
            CHAIN_VALUES + o,
            CHAIN_OFFSETS + o,
            12 + 2 * o,
            13 + 2 * o
        ));
    }
    out.label(".Lloaded");
    out.comment("the operation words, out of the unary block's way (the axis records are spent)");
    for op in 0..CHAIN_OPERANDS {
        out.line(&format!("s_mov_b32 s{}, s{}", CHAIN_WORDS + op, 28 + op));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the head: operand 0 with operand 1");
    out.line(&format!("v_mov_b32 v8, v{CHAIN_VALUES}"));
    out.line(&format!("v_mov_b32 v9, v{}", CHAIN_VALUES + 1));
    chain_operation(&mut out, CHAIN_WORDS, 0, "op0");
    for op in 1..CHAIN_OPERANDS - 1 {
        out.comment(&format!(
            "operation {op}: the stream with operand {}, in the node's order",
            op + 1
        ));
        out.line(&format!("s_cmp_le_u32 s10, {op}"));
        out.line("s_cbranch_scc1 .Lstore");
        let word = CHAIN_WORDS + op;
        out.line(&format!(
            "s_bitcmp1_b32 s{word}, {}",
            CHAIN_STREAM_RIGHT.trailing_zeros()
        ));
        out.line(&format!("s_cbranch_scc1 .Lright_{op}"));
        out.line(&format!("v_mov_b32 v8, v{CHAIN_RESULT}"));
        out.line(&format!("v_mov_b32 v9, v{}", CHAIN_VALUES + op + 1));
        out.line(&format!("s_branch .Lplaced_{op}"));
        out.label(&format!(".Lright_{op}"));
        out.line(&format!("v_mov_b32 v8, v{}", CHAIN_VALUES + op + 1));
        out.line(&format!("v_mov_b32 v9, v{CHAIN_RESULT}"));
        out.label(&format!(".Lplaced_{op}"));
        chain_operation(&mut out, word, op, &format!("op{op}"));
    }
    out.label(".Lstore");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line(&format!("global_store_dword v1, v{CHAIN_RESULT}, s[4:5]"));
    out.label(".Ldone");
    out.line("s_endpgm");
    chain_unary(&mut out);
    const { assert!(4 + SIGMOID_SCRATCH <= 16) };
    out.finish()
}

/// Side of a [`transpose_tile`] tile: 32 rows by 32 columns.
pub const TRANSPOSE_TILE: u32 = 32;
/// Local memory of a [`transpose_tile`] workgroup: the tile's 32 rows of 33 words (one of padding, so
/// the column reads of 32 lanes fall in 32 different banks).
pub const TRANSPOSE_GROUP_SEGMENT: u32 = TRANSPOSE_TILE * (TRANSPOSE_TILE + 1) * 4;

/// **The transpose of the last two axes as a tiled copy** (TF-P02-082 performance slice; the RTX 4090's
/// 32 x 33 shared-memory transpose): `[B, R, C]` into `[B, C, R]`, a workgroup of 256 lanes a 32 x 32
/// tile. The lanes read the tile's rows (32 consecutive elements a row, coalesced) into local memory,
/// wait at the barrier, and write the tile's columns as the result's rows (coalesced again); every
/// element is moved bit for bit, NaN payloads included. A lane past `R` or `C` neither reads nor
/// writes.
///
/// Kernarg block (48 bytes; the backend's `graph_program::TransposeTileArguments`): `dst` (8), `src`
/// (8), `R`, `C`, the column tiles `⌈C / 32⌉` with its division multiplier and shift, the row tiles
/// `⌈R / 32⌉` with its multiplier and shift. Workgroup `w` is `(b · row_tiles + tr) · column_tiles + tc`;
/// every element offset is below 2³⁰ (the host refuses more).
pub fn transpose_tile() -> String {
    let tile = TRANSPOSE_TILE;
    let row = (tile + 1) * 4;
    let mut out = Source::new(
        "graph_transpose_tile_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Transpose of the last two axes, [B, R, C] into [B, C, R], as a tiled copy: a 32 x 32 tile a workgroup of 256 lanes, rows read coalesced into local memory padded to 33 words a row, columns written coalesced as the result's rows; every element moved bit for bit.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 R, s9 C, s10 column tiles and s[11:12] its divisor, s13 row tiles and s[14:15] its divisor");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[8:15], s[0:1], 0x10");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the workgroup's column tile s27, row tile s19 and batch s18");
    divide_scalar(&mut out, "ttmp9", 11, 12, 26);
    out.line("s_mul_i32 s27, s26, s10");
    out.line("s_sub_u32 s27, ttmp9, s27");
    divide_scalar(&mut out, "s26", 14, 15, 18);
    out.line("s_mul_i32 s19, s18, s13");
    out.line("s_sub_u32 s19, s26, s19");
    out.comment("s20 = r0, s21 = c0, s23 = the batch's first element b * R * C");
    out.line(&format!("s_mul_i32 s20, s19, {tile}"));
    out.line(&format!("s_mul_i32 s21, s27, {tile}"));
    out.line("s_mul_i32 s22, s8, s9");
    out.line("s_mul_i32 s23, s18, s22");
    out.comment("v1 = tx (lane & 31), v2 = ty (lane >> 5)");
    out.line(&format!("v_and_b32 v1, {}, v0", tile - 1));
    out.line(&format!("v_lshrrev_b32 v2, {}, v0", tile.trailing_zeros()));
    let passes = tile / 8;
    out.comment("the tile's rows: row r0 + ty + 8k, column c0 + tx, read where inside");
    out.line("v_add_nc_u32 v3, s21, v1");
    out.line("v_cmp_gt_u32_e64 s24, s9, v3");
    for k in 0..passes {
        out.line(&format!("v_add_nc_u32 v4, {}, v2", 8 * k));
        out.line("v_add_nc_u32 v4, s20, v4");
        out.line("v_cmp_gt_u32_e64 vcc_lo, s8, v4");
        out.line("s_and_b32 vcc_lo, vcc_lo, s24");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        out.line("v_mul_lo_u32 v5, v4, s9");
        out.line("v_add3_u32 v5, v5, v3, s23");
        out.line("v_lshlrev_b32 v5, 2, v5");
        out.line(&format!("global_load_dword v{}, v5, s[6:7]", 10 + k));
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.comment(&format!(
        "into local memory: element (ty + 8k, tx) at ((ty + 8k) * {} + tx) * 4",
        tile + 1
    ));
    out.line(&format!("v_mul_u32_u24 v6, {}, v2", tile + 1));
    out.line("v_add_nc_u32 v6, v6, v1");
    out.line("v_lshlrev_b32 v6, 2, v6");
    out.line("s_waitcnt vmcnt(0)");
    for k in 0..passes {
        out.line(&format!(
            "ds_store_b32 v6, v{} offset:{}",
            10 + k,
            8 * k * row
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the tile's columns: input column c0 + ty + 8k is the result's row, its rows r0 + tx the columns");
    out.line(&format!("v_mul_u32_u24 v7, {}, v1", tile + 1));
    out.line("v_add_nc_u32 v7, v7, v2");
    out.line("v_lshlrev_b32 v7, 2, v7");
    for k in 0..passes {
        out.line(&format!("ds_load_b32 v{}, v7 offset:{}", 14 + k, 32 * k));
    }
    out.line("v_add_nc_u32 v3, s20, v1");
    out.line("v_cmp_gt_u32_e64 s24, s8, v3");
    out.line("s_wait_dscnt 0x0");
    for k in 0..passes {
        out.line(&format!("v_add_nc_u32 v4, {}, v2", 8 * k));
        out.line("v_add_nc_u32 v4, s21, v4");
        out.line("v_cmp_gt_u32_e64 vcc_lo, s9, v4");
        out.line("s_and_b32 vcc_lo, vcc_lo, s24");
        out.line("s_and_saveexec_b32 s25, vcc_lo");
        out.line("v_mul_lo_u32 v5, v4, s8");
        out.line("v_add3_u32 v5, v5, v3, s23");
        out.line("v_lshlrev_b32 v5, 2, v5");
        out.line(&format!("global_store_dword v5, v{}, s[4:5]", 14 + k));
        out.line("s_mov_b32 exec_lo, s25");
    }
    out.line("s_endpgm");
    out.finish()
}
