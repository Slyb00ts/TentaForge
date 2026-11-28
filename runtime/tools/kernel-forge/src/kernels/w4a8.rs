// =============================================================================
// File: w4a8.rs
// Description: The W4A8 int8 expert product (ADR-0050 amendment of 2026-11-12, definition version 1) on gfx1201: the Q8B32 activation quantizer, the expert's gate-and-up product fused with the gated SiLU and the Q8B32 of its result, the down product, the weighted combine of a row's experts, and a SiLU program the census holds the shared SiLU text to; every one bit-equal to `tenta-w4a8`'s definition.
// Example: kernel-forge w4a8-gate-up backends/amd/asm/w4a8_gate_up_gfx1201_v1.s
// =============================================================================

//! **The arithmetic is the definition's, not a convenient one** (TF-P02-138 slice F3a).
//!
//! - The weights stay in the `mxfp4-unit-r16` layout (`tenta_w4a8::layout`): a tile of sixteen rows
//!   and one block of thirty-two columns, four 64-byte chunks (dword `j` of chunk `c` holds row `j`'s
//!   codes of columns `8c..8c + 8`, the low nibbles first) and the sixteen E8M0 bytes. A lane reads
//!   its row's four dwords of a block and turns each nibble into the signed byte `±2·E2M1` by three
//!   byte permutations over two eight-entry tables (the magnitudes and their negations, chosen by the
//!   sign bit), so a block's integer `I = Σ w·q` is eight `v_dot4_i32_iu8` with both sources signed:
//!   **exact in `i32` in any order** (`|I| <= 32 · 12 · 128`).
//! - Everything after the integer is the definition's fixed order of correctly rounded binary32
//!   operations, nothing fused: `c = f32(d · s)` (`s = 2^(e − 128)` by `v_ldexp_f32`, exact with
//!   denormals kept), `p = f32(f32(I) · c)`, and each of the **eight canonical pieces** (blocks
//!   `floor(k·B/8) .. floor((k + 1)·B/8)`, an empty piece `+0.0`, which ADR-0050's §5.5 proves
//!   gives the shallower cut's bits for every `B`) adds its partials in ascending block order from
//!   `+0.0`. **A wave is a piece**: the eight waves of a workgroup sum one piece each for the same
//!   rows, write the sums to the group segment, and after the barrier a row's output is the balanced
//!   tree `((S0 + S1) + (S2 + S3)) + ((S4 + S5) + (S6 + S7))`. The integer sums may be cut any way;
//!   the floating-point order may not, and it is this one.
//! - `Q8B32` (`w4a8-quantize`, and the gate-and-up program's own quantization of `a`): the block
//!   maximum is the largest magnitude **bit pattern** as an unsigned integer (every NaN pattern is
//!   above `+inf`'s, so it propagates), `d = m / 127` and `127 / m` by the IEEE division idiom (never
//!   a bare `v_rcp_f32`), `rne` by `v_rndne_f32`, the clamp by `v_med3_num_f32`.
//! - The SiLU is the definition's five-FMA `2^f` polynomial, `2^n` by `v_ldexp_f32`, then the IEEE
//!   division `g / (1 + E)`; every NaN the definition outputs is the canonical `0x7fc0_0000`.
//! - Every program keeps single-precision denormals (`FLOAT_DENORM_MODE_32` three in the module's
//!   `compute_pgm_rsrc1`), so a subnormal scale or partial is IEEE's.
//!
//! **A row's bits are a function of the row alone.** A row's integer sums read only its own codes;
//! its partials, pieces and tree read only its own sums; a pass of sixteen rows is the same loop for
//! every row count, and rows past sixteen are further passes over the same weights. Nothing depends on
//! the batch, the expert slot, the residency of the weights or the entry point, so the decode and the
//! prefill shapes are one program, and the CPU kernels answer the same bits.
//!
//! **The expert table.** The gate-and-up and down programs run a list of experts in one dispatch: a
//! 16-byte entry a slot (`plane: u64`, `first: u32`, `count: u32`), the slot's rows being the pairs
//! `first .. first + count`. The gate-and-up program reads pair `p`'s activation row through a list of
//! row indices (`rows[p]`, the routed rows of a pass), writes pair `p`'s `Q8B32(a)` codes at
//! `p · I` and scales at `p · I/32`; the down program reads them and writes pair `p`'s `y` at `p · H`.
//! The combine reads each row's pairs in ascending expert order.

use super::sampling::divide_f32;
use crate::asm::Source;

/// Bytes of one `mxfp4-unit-r16` tile: sixteen rows' codes of one block, then their E8M0 bytes.
pub const TILE_BYTES: u32 = 272;
/// Where a tile's E8M0 bytes start.
const TILE_SCALES: u32 = 256;
/// Bytes of one of a tile's four code chunks.
const CHUNK_BYTES: u32 = 64;
/// Rows one pass of a product carries; a slot with more is cut into further passes.
pub const ROWS_PER_PASS: usize = 16;
/// The canonical pieces, one wave each.
pub const PIECES: usize = 8;
/// Threads of a product workgroup: one wave a piece.
pub const PRODUCT_THREADS: usize = PIECES * 32;
/// Threads of the quantizer, the SiLU program and the combine.
pub const ELEMENT_THREADS: usize = 256;
/// The expert outputs one combined row may name (its count word and fifteen pairs).
pub const COMBINE_SLOTS: usize = 15;
/// Bytes of one expert-table entry.
pub const SLOT_BYTES: u32 = 16;
/// Local memory of the gate-and-up program: every piece sum of a pass, `[row][piece][64 rows]`; a
/// dispatch whose slots hold fewer rows is given the first `4·ceil(rows/4)` rows' part of it.
pub const GATE_UP_GROUP_SEGMENT: usize = ROWS_PER_PASS * PIECES * 64 * 4;
/// Local memory of the down program: `[row][piece][32 rows]`, cut the same way.
pub const DOWN_GROUP_SEGMENT: usize = ROWS_PER_PASS * PIECES * 32 * 4;

/// `2 · M(m)` for the magnitude indices 0-3 and 4-7, one byte each (`v_perm_b32`'s two halves).
const POSITIVE_LOW: u32 = 0x0302_0100;
const POSITIVE_HIGH: u32 = 0x0c08_0604;
/// Their negations as two's-complement bytes.
const NEGATIVE_LOW: u32 = 0xfdfe_ff00;
const NEGATIVE_HIGH: u32 = 0xf4f8_fafc;

/// `-log2 e` rounded to binary32 (§6).
const SILU_L2E: u32 = 0xbfb8_aa3b;
/// `c1 .. c5` of the `2^f` polynomial (§6, `SAMPLED_WEIGHT_POLYNOMIAL`).
pub const SILU_POLYNOMIAL: [u32; 5] = [
    0x3f31_725d,
    0x3e75_edb4,
    0x3d64_8e33,
    0x3c13_bcbc,
    0x3af4_ba64,
];
/// The canonical quiet NaN (§2).
const CANONICAL_NAN: u32 = 0x7fc0_0000;
/// `127.0` and `-127.0`.
const ONE_TWENTY_SEVEN: u32 = 0x42fe_0000;
const MINUS_ONE_TWENTY_SEVEN: u32 = 0xc2fe_0000;
/// `+inf`'s pattern: a magnitude pattern at or above it is an infinity or a NaN.
const INFINITY_BITS: u32 = 0x7f80_0000;
/// `2^-100`, the zero-block threshold (§4.3).
const ZERO_BLOCK_BELOW: u32 = 0x0d80_0000;

// The product programs' scalar registers.
const S_TABLE: u32 = 4;
/// The gate-and-up program's row list; the down program's offset of its plane in the unit.
const S_SIXTH: u32 = 6;
const S_ACT_CODES: u32 = 8;
const S_ACT_SCALES: u32 = 10;
const S_OUT_FIRST: u32 = 12;
const S_OUT_SECOND: u32 = 14;
/// The gate-and-up program's `H`; the down program's `R` (its output rows).
const S_WIDTH0: u32 = 16;
/// The gate-and-up program's `I`; the down program's `K` (its contraction).
const S_WIDTH1: u32 = 17;
const S_GROUPS: u32 = 18;
const S_MAGIC: u32 = 19;
const S_WG: u32 = 20;
const S_SLOT: u32 = 21;
const S_SUB: u32 = 22;
const S_T: u32 = 23;
const S_PLANE: u32 = 24;
const S_FIRST: u32 = 26;
const S_COUNT: u32 = 27;
const S_BLOCKS: u32 = 28;
const S_B0: u32 = 29;
const S_B1: u32 = 30;
const S_PIECE: u32 = 31;
const S_N0: u32 = 32;
const S_NROWS: u32 = 33;
const S_BLOCK_BASE: u32 = 34;
const S_B: u32 = 36;
const S_BOFF: u32 = 37;
const S_POS_LO: u32 = 38;
const S_POS_HI: u32 = 39;
const S_NEG_LO: u32 = 40;
const S_NEG_HI: u32 = 41;
const S_MASK4: u32 = 42;
const S_T2: u32 = 43;
/// Sixteen rows' activation offsets (`index · K`).
const S_QOFF: u32 = 44;
/// Four rows' thirty-two activation code bytes, eight registers each.
const S_QBANK: u32 = 60;
/// Four rows' activation scales.
const S_DBANK: u32 = 92;
const S_QTMP: u32 = 96;
const S_DTMP: u32 = 100;
const S_NN: u32 = 104;
const S_T3: u32 = 105;

// The product programs' vector registers.
const V_LANE: u32 = 1;
const V_CODE_OFF: u32 = 2;
const V_SCALE_OFF: u32 = 4;
const V_SCALE: u32 = 16;
const V_WEIGHTS: u32 = 18;
const V_DECODE: u32 = 34;
const V_INTEGER: u32 = 40;
const V_C: u32 = 42;
const V_ACC: u32 = 44;
const V_LDS: u32 = 76;
const V_LDS_READ: u32 = 77;
/// The weight banks of the blocks in flight, five registers a weight row a block.
const V_BANK: u32 = 80;
/// Blocks a wave has in flight: the one it sums and the next two.
const PREFETCH: u32 = 3;
/// The next block whose weights a wave loads.
const S_ISSUE: u32 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    GateUp,
    Down,
}

impl Kind {
    /// Weight rows a lane carries: a gate row and its up row, or one down row.
    fn rows_per_lane(self) -> u32 {
        match self {
            Kind::GateUp => 2,
            Kind::Down => 1,
        }
    }

    /// Rows a workgroup answers, which is the stride of a piece in the group segment.
    fn group_rows(self) -> u32 {
        32 * self.rows_per_lane()
    }

    /// The contraction's width register.
    fn contraction(self) -> u32 {
        match self {
            Kind::GateUp => S_WIDTH0,
            Kind::Down => S_WIDTH1,
        }
    }

    fn label(self, name: &str) -> String {
        match self {
            Kind::GateUp => format!(".Lgu_{name}"),
            Kind::Down => format!(".Ldn_{name}"),
        }
    }
}

/// **One code dword of a row into its eight signed weights**: `lo` the bytes of columns `+0..+4`
/// (the low nibbles), `hi` those of `+4..+8`. A nibble's magnitude index picks its byte from the
/// magnitude table and from the negated one, and its sign bit picks between the two.
fn decode(out: &mut Source, raw: u32, lo: u32, hi: u32) {
    decode_with(out, raw, lo, hi, V_DECODE);
}

/// [`decode`] with its four temporaries at `v[temps .. temps + 4]`.
fn decode_with(out: &mut Source, raw: u32, lo: u32, hi: u32, temps: u32) {
    let (select, positive, negative, pick) = (temps, temps + 1, temps + 2, temps + 3);
    for (destination, shift) in [(lo, 0_u32), (hi, 4)] {
        if shift == 0 {
            out.line(&format!("v_and_b32 v{select}, 0x07070707, v{raw}"));
        } else {
            out.line(&format!("v_lshrrev_b32 v{pick}, 4, v{raw}"));
            out.line(&format!("v_and_b32 v{select}, 0x07070707, v{pick}"));
        }
        out.line(&format!(
            "v_perm_b32 v{positive}, s{S_POS_HI}, s{S_POS_LO}, v{select}"
        ));
        out.line(&format!(
            "v_perm_b32 v{negative}, s{S_NEG_HI}, s{S_NEG_LO}, v{select}"
        ));
        // the sign bit (bit 3 of the nibble) to bit 2 of its byte: byte i of the selector is i, or
        // i + 4 for a negative code, which reads the negated byte
        out.line(&format!("v_lshrrev_b32 v{pick}, {}, v{raw}", shift + 1));
        out.line(&format!(
            "v_and_or_b32 v{pick}, v{pick}, s{S_MASK4}, 0x03020100"
        ));
        out.line(&format!(
            "v_perm_b32 v{destination}, v{negative}, v{positive}, v{pick}"
        ));
    }
}

/// The polynomial's five coefficients into `s[base .. base + 5]`.
fn silu_constants(out: &mut Source, base: u32) {
    for (at, word) in SILU_POLYNOMIAL.iter().enumerate() {
        out.line(&format!("s_mov_b32 s{}, {word:#010x}", base + at as u32));
    }
}

/// **`result = silu(g)`** (§6), with the coefficients in `s[coefficients .. + 5]` and eleven scratch
/// registers from `scratch`: `t = f32(g · L2E)`, `n = floor(t)`, `f = f32(t − n)`, the five fused
/// steps, `E = Q · 2^n` (an exact scaling, so `v_ldexp_f32` is the definition's product), `+inf` for
/// `t >= 128` and `+0` for `t < −32`, then the IEEE quotient `g / (1 + E)`, a NaN made canonical.
fn silu(out: &mut Source, result: u32, g: u32, coefficients: u32, scratch: u32) {
    let (t, n, f, q, e, den) = (
        scratch,
        scratch + 1,
        scratch + 2,
        scratch + 3,
        scratch + 4,
        scratch + 5,
    );
    let c = |k: u32| coefficients + k;
    out.line(&format!("v_mul_f32 v{t}, {SILU_L2E:#010x}, v{g}"));
    out.line(&format!("v_floor_f32 v{n}, v{t}"));
    out.line(&format!("v_sub_f32 v{f}, v{t}, v{n}"));
    out.line(&format!("v_fma_f32 v{q}, s{}, v{f}, s{}", c(4), c(3)));
    out.line(&format!("v_fma_f32 v{q}, v{q}, v{f}, s{}", c(2)));
    out.line(&format!("v_fma_f32 v{q}, v{q}, v{f}, s{}", c(1)));
    out.line(&format!("v_fma_f32 v{q}, v{q}, v{f}, s{}", c(0)));
    out.line(&format!("v_fma_f32 v{q}, v{q}, v{f}, 1.0"));
    out.line(&format!("v_cvt_i32_f32 v{n}, v{n}"));
    out.line(&format!("v_ldexp_f32 v{e}, v{q}, v{n}"));
    out.line(&format!("v_cmp_le_f32 vcc_lo, 0x43000000, v{t}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{e}, v{e}, {INFINITY_BITS:#010x}, vcc_lo"
    ));
    out.line(&format!("v_cmp_gt_f32 vcc_lo, 0xc2000000, v{t}"));
    out.line(&format!("v_cndmask_b32_e64 v{e}, v{e}, 0, vcc_lo"));
    out.line(&format!("v_add_f32 v{den}, 1.0, v{e}"));
    divide_f32(
        out,
        result,
        g,
        den,
        [
            scratch + 6,
            scratch + 7,
            scratch + 8,
            scratch + 9,
            scratch + 10,
        ],
    );
    canonical(out, result);
}

/// A NaN in `v{register}` made the canonical quiet NaN.
fn canonical(out: &mut Source, register: u32) {
    out.line(&format!("v_cmp_u_f32 vcc_lo, v{register}, v{register}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{register}, v{register}, {CANONICAL_NAN:#010x}, vcc_lo"
    ));
}

/// The balanced tree of §5.5 over `v[pieces .. pieces + 8]` into `result`, `scratch` and
/// `scratch + 1` its two inner nodes.
fn tree(out: &mut Source, result: u32, pieces: u32, scratch: u32) {
    let s = |k: u32| pieces + k;
    let (a, b) = (scratch, scratch + 1);
    out.line(&format!("v_add_f32 v{a}, v{}, v{}", s(0), s(1)));
    out.line(&format!("v_add_f32 v{b}, v{}, v{}", s(2), s(3)));
    out.line(&format!("v_add_f32 v{a}, v{a}, v{b}"));
    out.line(&format!("v_add_f32 v{b}, v{}, v{}", s(4), s(5)));
    out.line(&format!("v_add_f32 v{result}, v{}, v{}", s(6), s(7)));
    out.line(&format!("v_add_f32 v{b}, v{b}, v{result}"));
    out.line(&format!("v_add_f32 v{result}, v{a}, v{b}"));
}

/// **`quotient = value / divisor`, `remainder = value % divisor`** for a workgroup identifier, with
/// `magic = floor((2^32 - 1) / divisor)` from the host: the high product is the quotient or one
/// short of it for every identifier below 2^20, and one step corrects it.
fn split_workgroup(
    out: &mut Source,
    label: &str,
    value: u32,
    quotient: u32,
    remainder: u32,
    divisor: u32,
    magic: u32,
) {
    out.line(&format!("s_mul_hi_u32 s{quotient}, s{value}, s{magic}"));
    out.line(&format!("s_mul_i32 s{remainder}, s{quotient}, s{divisor}"));
    out.line(&format!("s_sub_u32 s{remainder}, s{value}, s{remainder}"));
    out.line(&format!("s_cmp_ge_u32 s{remainder}, s{divisor}"));
    out.line(&format!("s_cbranch_scc0 {label}"));
    out.line(&format!("s_add_u32 s{quotient}, s{quotient}, 1"));
    out.line(&format!("s_sub_u32 s{remainder}, s{remainder}, s{divisor}"));
    out.label(label);
}

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
}

/// **The gate-and-up product, the gated SiLU and `Q8B32(a)`** (§7.1-§7.3). One workgroup a slot and
/// a block of thirty-two intermediate values: lane `j` carries gate row `32·sub + j` and up row
/// `I + 32·sub + j`, wave `k` piece `k` of the `H/32` blocks. Kernel arguments: the expert table,
/// the row list, the activations' codes and scales, `a`'s codes and scales, `H`, `I`, `I/32`, and
/// `floor((2^32 - 1) / (I/32))`.
pub fn gate_up() -> String {
    product(Kind::GateUp)
}

/// **The down product** (§7.4): `y = P(Down, q_a, d_a)` for every pair of every slot, one workgroup
/// a slot and thirty-two output rows; also the plain product `P(W, q, d)` of any plane (the golden
/// fixtures' product cases), with a zero plane offset. Kernel arguments: the expert table, the
/// plane's offset in the unit (`u64`), the activations' codes and scales, the output, `R`, `K`,
/// `ceil(R/32)` and its magic (`floor((2^32 - 1) / ceil(R/32))`).
pub fn down() -> String {
    product(Kind::Down)
}

fn product(kind: Kind) -> String {
    let (file, description) = match kind {
        Kind::GateUp => (
            "w4a8_gate_up_gfx1201_v1.s",
            "Project-owned gfx1201 W4A8 expert gate-and-up product (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations, each block's integer exact on v_dot4_i32_iu8, f32(f32(I) * f32(d * s)) added in eight canonical pieces in ascending block order, one wave a piece, the balanced tree of the pieces, a = f32(silu(g) * u) by the five-FMA polynomial and the IEEE division, and Q8B32(a); denormals kept, nothing fused.",
        ),
        Kind::Down => (
            "w4a8_down_gfx1201_v1.s",
            "Project-owned gfx1201 W4A8 expert down product (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations, each block's integer exact on v_dot4_i32_iu8, f32(f32(I) * f32(d * s)) added in eight canonical pieces in ascending block order, one wave a piece, and the balanced tree of the pieces; denormals kept, nothing fused, a NaN canonical.",
        ),
    };
    let mut out = Source::new(file, description);
    let label = |name: &str| kind.label(name);
    let rows_per_lane = kind.rows_per_lane();
    let group_rows = kind.group_rows();
    let width = kind.contraction();
    match kind {
        Kind::GateUp => {
            out.comment("s[4:5] slots, s[6:7] row list, s[8:9] x codes, s[10:11] x scales,");
            out.comment(
                "s[12:13] a codes, s[14:15] a scales, s16 H, s17 I, s18 I/32, s19 its magic",
            );
        }
        Kind::Down => {
            out.comment("s[4:5] slots, s[6:7] the plane's offset in a unit, s[8:9] a codes,");
            out.comment(
                "s[10:11] a scales, s[12:13] y, s16 R, s17 K, s18 ceil(R/32), s19 its magic",
            );
        }
    }
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.comment("the slot and the block of rows this workgroup answers");
    out.line(&format!("s_mov_b32 s{S_WG}, ttmp9"));
    split_workgroup(
        &mut out,
        &label("split"),
        S_WG,
        S_SLOT,
        S_SUB,
        S_GROUPS,
        S_MAGIC,
    );
    out.line(&format!(
        "s_lshl_b32 s{S_T}, s{S_SLOT}, {}",
        SLOT_BYTES.trailing_zeros()
    ));
    out.line(&format!(
        "s_load_dwordx4 s[{S_PLANE}:{}], s[{S_TABLE}:{}], s{S_T}",
        S_COUNT,
        S_TABLE + 1
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_cmp_eq_u32 s{S_COUNT}, 0"));
    out.line(&format!("s_cbranch_scc1 {}", label("end")));
    if kind == Kind::Down {
        out.line(&format!("s_add_u32 s{S_PLANE}, s{S_PLANE}, s{S_SIXTH}"));
        out.line(&format!(
            "s_addc_u32 s{}, s{}, s{}",
            S_PLANE + 1,
            S_PLANE + 1,
            S_SIXTH + 1
        ));
    }
    out.comment("B blocks; this wave's piece floor(k B / 8) .. floor((k + 1) B / 8)");
    out.line(&format!("s_lshr_b32 s{S_BLOCKS}, s{width}, 5"));
    out.line(&format!("v_lshrrev_b32 v{V_DECODE}, 5, v0"));
    out.line(&format!("v_readfirstlane_b32 s{S_PIECE}, v{V_DECODE}"));
    out.line(&format!("v_and_b32 v{V_LANE}, 31, v0"));
    out.line(&format!("s_mul_i32 s{S_B0}, s{S_PIECE}, s{S_BLOCKS}"));
    out.line(&format!("s_lshr_b32 s{S_B0}, s{S_B0}, 3"));
    out.line(&format!("s_add_u32 s{S_B1}, s{S_PIECE}, 1"));
    out.line(&format!("s_mul_i32 s{S_B1}, s{S_B1}, s{S_BLOCKS}"));
    out.line(&format!("s_lshr_b32 s{S_B1}, s{S_B1}, 3"));
    out.comment("the weight tables and the selector mask of the decode");
    out.line(&format!("s_mov_b32 s{S_POS_LO}, {POSITIVE_LOW:#010x}"));
    out.line(&format!("s_mov_b32 s{S_POS_HI}, {POSITIVE_HIGH:#010x}"));
    out.line(&format!("s_mov_b32 s{S_NEG_LO}, {NEGATIVE_LOW:#010x}"));
    out.line(&format!("s_mov_b32 s{S_NEG_HI}, {NEGATIVE_HIGH:#010x}"));
    out.line(&format!("s_mov_b32 s{S_MASK4}, 0x04040404"));
    out.comment("a lane's row: group 2 sub + lane / 16, row lane % 16 of it; a group is B tiles");
    out.line(&format!("s_mul_i32 s{S_T}, s{S_BLOCKS}, {TILE_BYTES}"));
    out.line(&format!("v_lshrrev_b32 v{V_DECODE}, 4, v{V_LANE}"));
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_SUB}, 1"));
    out.line(&format!("v_add_nc_u32 v{V_DECODE}, s{S_T2}, v{V_DECODE}"));
    out.line(&format!("v_mul_lo_u32 v{V_CODE_OFF}, v{V_DECODE}, s{S_T}"));
    out.line(&format!("v_and_b32 v{}, 15, v{V_LANE}", V_DECODE + 1));
    out.line(&format!(
        "v_add_nc_u32 v{V_SCALE_OFF}, v{V_CODE_OFF}, v{}",
        V_DECODE + 1
    ));
    out.line(&format!(
        "v_add_nc_u32 v{V_SCALE_OFF}, {TILE_SCALES}, v{V_SCALE_OFF}"
    ));
    out.line(&format!(
        "v_lshl_add_u32 v{V_CODE_OFF}, v{}, 2, v{V_CODE_OFF}",
        V_DECODE + 1
    ));
    if kind == Kind::GateUp {
        out.comment("the up row is I rows further: I/16 groups");
        out.line(&format!("s_lshr_b32 s{S_T2}, s{S_WIDTH1}, 4"));
        out.line(&format!("s_mul_i32 s{S_T2}, s{S_T2}, s{S_T}"));
        out.line(&format!(
            "v_add_nc_u32 v{}, s{S_T2}, v{V_CODE_OFF}",
            V_CODE_OFF + 1
        ));
        out.line(&format!(
            "v_add_nc_u32 v{}, s{S_T2}, v{V_SCALE_OFF}",
            V_SCALE_OFF + 1
        ));
    } else {
        out.comment("a lane past the plane's R rows reads nothing and writes nothing");
        out.line(&format!("s_lshl_b32 s{S_T2}, s{S_SUB}, 5"));
        out.line(&format!(
            "v_add_nc_u32 v{}, s{S_T2}, v{V_LANE}",
            V_DECODE + 2
        ));
        out.line(&format!(
            "v_cmp_gt_u32 vcc_lo, s{S_WIDTH0}, v{}",
            V_DECODE + 2
        ));
        out.line(&format!("s_and_saveexec_b32 s{S_T3}, vcc_lo"));
    }
    out.comment("this wave's piece sums go to [row][piece][group row] of the group segment");
    out.line(&format!("s_mul_i32 s{S_T}, s{S_PIECE}, {group_rows}"));
    out.line(&format!("v_add_nc_u32 v{V_LDS}, s{S_T}, v{V_LANE}"));
    out.line(&format!("v_lshlrev_b32 v{V_LDS}, 2, v{V_LDS}"));

    // ---- one pass of up to sixteen rows ----
    out.line(&format!("s_mov_b32 s{S_N0}, 0"));
    out.label(&label("pass"));
    out.line(&format!("s_sub_u32 s{S_NROWS}, s{S_COUNT}, s{S_N0}"));
    out.line(&format!(
        "s_min_u32 s{S_NROWS}, s{S_NROWS}, {ROWS_PER_PASS}"
    ));
    out.comment("the pass's rows' activation indices, a row past the pass reading the first");
    match kind {
        Kind::GateUp => {
            out.line(&format!("s_add_u32 s{S_QTMP}, s{S_FIRST}, s{S_N0}"));
            out.line(&format!("s_lshl_b32 s{S_QTMP}, s{S_QTMP}, 2"));
            out.line(&format!(
                "s_load_dwordx16 s[{S_QOFF}:{}], s[{S_SIXTH}:{}], s{S_QTMP}",
                S_QOFF + 15,
                S_SIXTH + 1
            ));
            out.line("s_wait_kmcnt 0x0");
        }
        Kind::Down => {
            out.line(&format!("s_add_u32 s{S_QOFF}, s{S_FIRST}, s{S_N0}"));
            for n in 1..ROWS_PER_PASS as u32 {
                out.line(&format!("s_add_u32 s{}, s{S_QOFF}, {n}", S_QOFF + n));
            }
        }
    }
    for n in 1..ROWS_PER_PASS as u32 {
        out.line(&format!("s_cmp_lt_u32 {n}, s{S_NROWS}"));
        out.line(&format!("s_cselect_b32 s{0}, s{0}, s{S_QOFF}", S_QOFF + n));
    }
    for n in 0..ROWS_PER_PASS as u32 {
        out.line(&format!("s_mul_i32 s{0}, s{0}, s{width}", S_QOFF + n));
    }
    for n in 0..ROWS_PER_PASS as u32 * rows_per_lane {
        out.line(&format!("v_mov_b32 v{}, 0", V_ACC + n));
    }
    out.comment(
        "the piece's blocks in ascending order, every sum from +0.0; the weights of the next",
    );
    out.comment(&format!(
        "{} blocks are in flight while a block is summed",
        PREFETCH - 1
    ));
    out.line(&format!("s_cmp_ge_u32 s{S_B0}, s{S_B1}"));
    out.line(&format!("s_cbranch_scc1 {}", label("piece_done")));
    out.line(&format!("s_mov_b32 s{S_B}, s{S_B0}"));
    out.line(&format!("s_mov_b32 s{S_ISSUE}, s{S_B0}"));
    out.line(&format!("s_mul_i32 s{S_T}, s{S_B0}, {TILE_BYTES}"));
    out.line(&format!("s_add_u32 s{S_BLOCK_BASE}, s{S_PLANE}, s{S_T}"));
    out.line(&format!(
        "s_addc_u32 s{}, s{}, 0",
        S_BLOCK_BASE + 1,
        S_PLANE + 1
    ));
    out.line(&format!("s_lshl_b32 s{S_BOFF}, s{S_B0}, 5"));
    let per_block = 5 * rows_per_lane;
    let bank = |j: u32| V_BANK + j * per_block;
    let issue = |out: &mut Source, j: u32, tag: &str| {
        let skip = label(&format!("issued{tag}"));
        out.line(&format!("s_cmp_ge_u32 s{S_ISSUE}, s{S_B1}"));
        out.line(&format!("s_cbranch_scc1 {skip}"));
        for t in 0..rows_per_lane {
            for chunk in 0..4 {
                out.line(&format!(
                    "global_load_dword v{}, v{}, s[{S_BLOCK_BASE}:{}] offset:{}",
                    bank(j) + 4 * t + chunk,
                    V_CODE_OFF + t,
                    S_BLOCK_BASE + 1,
                    CHUNK_BYTES * chunk
                ));
            }
        }
        for t in 0..rows_per_lane {
            out.line(&format!(
                "global_load_u8 v{}, v{}, s[{S_BLOCK_BASE}:{}]",
                bank(j) + 4 * rows_per_lane + t,
                V_SCALE_OFF + t,
                S_BLOCK_BASE + 1
            ));
        }
        out.line(&format!(
            "s_add_u32 s{S_BLOCK_BASE}, s{S_BLOCK_BASE}, {TILE_BYTES}"
        ));
        out.line(&format!("s_addc_u32 s{0}, s{0}, 0", S_BLOCK_BASE + 1));
        out.line(&format!("s_add_u32 s{S_ISSUE}, s{S_ISSUE}, 1"));
        out.label(&skip);
    };
    let row_loads = |out: &mut Source, chunk: u32, tag: &str| {
        let loaded = label(&format!("loaded{tag}_{chunk}"));
        for i in 0..4 {
            let n = 4 * chunk + i;
            if i > 0 {
                out.line(&format!("s_cmp_ge_u32 {n}, s{S_NROWS}"));
                out.line(&format!("s_cbranch_scc1 {loaded}"));
            }
            out.line(&format!(
                "s_add_u32 s{}, s{}, s{S_BOFF}",
                S_QTMP + i,
                S_QOFF + n
            ));
            out.line(&format!(
                "s_load_dwordx8 s[{}:{}], s[{S_ACT_CODES}:{}], s{}",
                S_QBANK + 8 * i,
                S_QBANK + 8 * i + 7,
                S_ACT_CODES + 1,
                S_QTMP + i
            ));
            out.line(&format!("s_lshr_b32 s{}, s{}, 3", S_DTMP + i, S_QTMP + i));
            out.line(&format!(
                "s_load_dword s{}, s[{S_ACT_SCALES}:{}], s{}",
                S_DBANK + i,
                S_ACT_SCALES + 1,
                S_DTMP + i
            ));
        }
        out.label(&loaded);
    };
    for j in 0..PREFETCH - 1 {
        issue(&mut out, j, &format!("p{j}"));
    }
    for j in 0..PREFETCH {
        out.label(&label(&format!("block{j}")));
        out.line(&format!("s_cmp_ge_u32 s{S_B}, s{S_B1}"));
        out.line(&format!("s_cbranch_scc1 {}", label("piece_done")));
        issue(&mut out, (j + PREFETCH - 1) % PREFETCH, &format!("b{j}"));
        out.comment("the first four rows' activations, while the weights arrive");
        row_loads(&mut out, 0, &format!("{j}"));
        out.comment("this block's weights: the blocks issued after it may still be in flight");
        out.line(&format!("s_sub_u32 s{S_T}, s{S_ISSUE}, s{S_B}"));
        let waited = label(&format!("waited{j}"));
        for ahead in (1..PREFETCH).rev() {
            let target = label(&format!("wait{j}_{ahead}"));
            out.line(&format!("s_cmp_eq_u32 s{S_T}, {}", ahead + 1));
            out.line(&format!("s_cbranch_scc1 {target}"));
        }
        out.line("s_wait_loadcnt 0x0");
        out.line(&format!("s_branch {waited}"));
        for ahead in (1..PREFETCH).rev() {
            out.label(&label(&format!("wait{j}_{ahead}")));
            out.line(&format!("s_wait_loadcnt {:#x}", ahead * per_block));
            out.line(&format!("s_branch {waited}"));
        }
        out.label(&waited);
        out.comment("s = 2^(e - 128), exact (e = 0 and 1 subnormal)");
        for t in 0..rows_per_lane {
            let raw = bank(j) + 4 * rows_per_lane + t;
            out.line(&format!("v_add_nc_u32 v{raw}, 0xffffff80, v{raw}"));
            out.line(&format!("v_ldexp_f32 v{}, 1.0, v{raw}", V_SCALE + t));
        }
        out.comment("each code dword into eight signed weights");
        for t in 0..rows_per_lane {
            for chunk in 0..4 {
                decode(
                    &mut out,
                    bank(j) + 4 * t + chunk,
                    V_WEIGHTS + 8 * t + 2 * chunk,
                    V_WEIGHTS + 8 * t + 2 * chunk + 1,
                );
            }
        }
        let rows_done = label(&format!("rows_done{j}"));
        for chunk in 0..(ROWS_PER_PASS as u32 / 4) {
            if chunk > 0 {
                out.line(&format!("s_cmp_ge_u32 {}, s{S_NROWS}", 4 * chunk));
                out.line(&format!("s_cbranch_scc1 {rows_done}"));
                row_loads(&mut out, chunk, &format!("{j}"));
            }
            out.line("s_wait_kmcnt 0x0");
            for i in 0..4 {
                let n = 4 * chunk + i;
                if i > 0 {
                    out.line(&format!("s_cmp_ge_u32 {n}, s{S_NROWS}"));
                    out.line(&format!("s_cbranch_scc1 {rows_done}"));
                }
                for t in 0..rows_per_lane {
                    let integer = V_INTEGER + t;
                    for jj in 0..8 {
                        let carry = if jj == 0 {
                            "0".to_string()
                        } else {
                            format!("v{integer}")
                        };
                        out.line(&format!(
                            "v_dot4_i32_iu8 v{integer}, v{}, s{}, {carry} neg_lo:[1,1,0]",
                            V_WEIGHTS + 8 * t + jj,
                            S_QBANK + 8 * i + jj
                        ));
                    }
                    out.line(&format!("v_cvt_f32_i32 v{integer}, v{integer}"));
                    out.line(&format!(
                        "v_mul_f32 v{}, s{}, v{}",
                        V_C + t,
                        S_DBANK + i,
                        V_SCALE + t
                    ));
                    out.line(&format!("v_mul_f32 v{integer}, v{integer}, v{}", V_C + t));
                    let acc = V_ACC + ROWS_PER_PASS as u32 * t + n;
                    out.line(&format!("v_add_f32 v{acc}, v{acc}, v{integer}"));
                }
            }
        }
        out.label(&rows_done);
        out.line(&format!("s_add_u32 s{S_BOFF}, s{S_BOFF}, 32"));
        out.line(&format!("s_add_u32 s{S_B}, s{S_B}, 1"));
        out.line(&format!(
            "s_branch {}",
            label(&format!("block{}", (j + 1) % PREFETCH))
        ));
    }
    out.label(&label("piece_done"));
    let row_stride = PIECES as u32 * group_rows * 4;
    out.comment("the pass's rows only: the group segment is cut for the most rows a slot holds");
    for n in 0..ROWS_PER_PASS as u32 {
        if n > 0 && n % 4 == 0 {
            out.line(&format!("s_cmp_ge_u32 {n}, s{S_NROWS}"));
            out.line(&format!("s_cbranch_scc1 {}", label("stored")));
        }
        for t in 0..rows_per_lane {
            out.line(&format!(
                "ds_store_b32 v{V_LDS}, v{} offset:{}",
                V_ACC + ROWS_PER_PASS as u32 * t + n,
                n * row_stride + t * 128
            ));
        }
    }
    out.label(&label("stored"));
    barrier(&mut out);

    // ---- the tree, and what each program makes of a row ----
    out.comment("wave k finishes rows k and k + 8 of the pass");
    out.line(&format!("v_lshlrev_b32 v{V_LDS_READ}, 2, v{V_LANE}"));
    for half in 0..2_u32 {
        let skip = label(&format!("half{half}_done"));
        out.line(&format!("s_add_u32 s{S_NN}, s{S_PIECE}, {}", 8 * half));
        out.line(&format!("s_cmp_ge_u32 s{S_NN}, s{S_NROWS}"));
        out.line(&format!("s_cbranch_scc1 {skip}"));
        out.line(&format!("s_mul_i32 s{S_T}, s{S_NN}, {row_stride}"));
        out.line(&format!(
            "v_add_nc_u32 v{}, s{S_T}, v{V_LDS_READ}",
            V_LDS_READ + 1
        ));
        for t in 0..rows_per_lane {
            for piece in 0..PIECES as u32 {
                out.line(&format!(
                    "ds_load_b32 v{}, v{} offset:{}",
                    6 + 8 * t + piece,
                    V_LDS_READ + 1,
                    piece * group_rows * 4 + t * 128
                ));
            }
        }
        out.line("s_wait_dscnt 0x0");
        for t in 0..rows_per_lane {
            tree(&mut out, 30 + t, 6 + 8 * t, 22 + 2 * t);
        }
        out.comment("the pair this row is");
        out.line(&format!("s_add_u32 s{S_T}, s{S_FIRST}, s{S_N0}"));
        out.line(&format!("s_add_u32 s{S_T}, s{S_T}, s{S_NN}"));
        match kind {
            Kind::GateUp => gate_up_finish(&mut out, half),
            Kind::Down => {
                canonical(&mut out, 30);
                out.line(&format!("s_mul_i32 s{S_T}, s{S_T}, s{S_WIDTH0}"));
                out.line(&format!("s_lshl_b32 s{S_T2}, s{S_SUB}, 5"));
                out.line(&format!("s_add_u32 s{S_T}, s{S_T}, s{S_T2}"));
                out.line(&format!("v_add_nc_u32 v32, s{S_T}, v{V_LANE}"));
                out.line("v_lshlrev_b32 v32, 2, v32");
                out.line(&format!(
                    "global_store_dword v32, v30, s[{S_OUT_FIRST}:{}]",
                    S_OUT_FIRST + 1
                ));
            }
        }
        out.label(&skip);
    }
    barrier(&mut out);
    out.line(&format!("s_add_u32 s{S_N0}, s{S_N0}, {ROWS_PER_PASS}"));
    out.line(&format!("s_cmp_lt_u32 s{S_N0}, s{S_COUNT}"));
    out.line(&format!("s_cbranch_scc1 {}", label("pass")));
    out.label(&label("end"));
    out.line("s_endpgm");
    out.finish()
}

/// The gate-and-up program's end of a row: `g` in `v30`, `u` in `v31`, the pair in `s23`. Writes
/// `a`'s thirty-two codes (one a lane) and its block's scale (lane zero).
fn gate_up_finish(out: &mut Source, half: u32) {
    let label = |name: &str| format!(".Lgu_{name}{half}");
    out.comment(
        "a = f32(silu(g) * u), a NaN canonical (the coefficients where the products' scale",
    );
    out.comment("offsets were)");
    silu_constants(out, S_DTMP);
    silu(out, 32, 30, S_DTMP, 33);
    out.line("v_mul_f32 v32, v32, v31");
    canonical(out, 32);
    out.comment("Q8B32 of the block: the largest magnitude pattern of the wave's 32 values");
    out.line("v_and_b32 v33, 0x7fffffff, v32");
    out.line("s_nop 3");
    for shift in [1, 2, 4, 8] {
        out.line(&format!(
            "v_max_u32 v33, v33, v33 row_shr:{shift} bound_ctrl:0"
        ));
    }
    out.line("s_nop 3");
    out.line(&format!("v_readlane_b32 s{S_QBANK}, v33, 15"));
    out.line(&format!("v_readlane_b32 s{}, v33, 31", S_QBANK + 1));
    out.line(&format!(
        "s_max_u32 s{S_QBANK}, s{S_QBANK}, s{}",
        S_QBANK + 1
    ));
    out.comment("where the codes and the scale go");
    let (codes, scale) = (S_QBANK + 2, S_QBANK + 3);
    out.line(&format!("s_mul_i32 s{codes}, s{S_T}, s{S_WIDTH1}"));
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_SUB}, 5"));
    out.line(&format!("s_add_u32 s{codes}, s{codes}, s{S_T2}"));
    out.line(&format!("s_mul_i32 s{scale}, s{S_T}, s{S_GROUPS}"));
    out.line(&format!("s_add_u32 s{scale}, s{scale}, s{S_SUB}"));
    out.line(&format!("s_lshl_b32 s{scale}, s{scale}, 2"));
    out.line(&format!("v_add_nc_u32 v34, s{codes}, v{V_LANE}"));
    out.line(&format!("s_cmp_ge_u32 s{S_QBANK}, {INFINITY_BITS:#010x}"));
    out.line(&format!("s_cbranch_scc1 {}", label("nan")));
    out.line(&format!(
        "s_cmp_lt_u32 s{S_QBANK}, {ZERO_BLOCK_BELOW:#010x}"
    ));
    out.line(&format!("s_cbranch_scc1 {}", label("zero")));
    out.line(&format!("v_mov_b32 v35, s{S_QBANK}"));
    out.line(&format!("v_mov_b32 v36, {ONE_TWENTY_SEVEN:#010x}"));
    divide_f32(out, 37, 35, 36, [38, 39, 40, 41, 42]);
    divide_f32(out, 43, 36, 35, [38, 39, 40, 41, 42]);
    out.line("v_mul_f32 v44, v32, v43");
    out.line("v_rndne_f32 v44, v44");
    out.line(&format!(
        "s_mov_b32 s{}, {MINUS_ONE_TWENTY_SEVEN:#010x}",
        S_QBANK + 4
    ));
    out.line(&format!(
        "v_med3_num_f32 v44, v44, s{}, {ONE_TWENTY_SEVEN:#010x}",
        S_QBANK + 4
    ));
    out.line("v_cvt_i32_f32 v44, v44");
    out.line(&format!("s_branch {}", label("store")));
    out.label(&label("nan"));
    out.line("v_mov_b32 v44, 0");
    out.line(&format!("v_mov_b32 v37, {CANONICAL_NAN:#010x}"));
    out.line(&format!("s_branch {}", label("store")));
    out.label(&label("zero"));
    out.line("v_mov_b32 v44, 0");
    out.line("v_mov_b32 v37, 0");
    out.label(&label("store"));
    out.line(&format!(
        "global_store_byte v34, v44, s[{S_OUT_FIRST}:{}]",
        S_OUT_FIRST + 1
    ));
    out.line(&format!("v_cmp_eq_u32 vcc_lo, 0, v{V_LANE}"));
    out.line(&format!("s_and_saveexec_b32 s{}, vcc_lo", S_QBANK + 5));
    out.line(&format!("v_mov_b32 v45, s{scale}"));
    out.line(&format!(
        "global_store_dword v45, v37, s[{S_OUT_SECOND}:{}]",
        S_OUT_SECOND + 1
    ));
    out.line(&format!("s_mov_b32 exec_lo, s{}", S_QBANK + 5));
}

/// **`Q8B32` of one block a lane** (§4): the 32 values in `v[values .. values + 32]` (overwritten),
/// scratch from `v{base}` (21 registers) and `s[sgprs .. sgprs + 4]`; the eight code dwords land in
/// `v[base + 13 .. base + 21]` and the scale in `v{base + 4}`. `m` is the largest magnitude pattern
/// as an unsigned integer, the quotients the IEEE division idiom, a NaN or infinite block a NaN
/// scale and zero codes, a block below `2^-100` a `+0` scale and zero codes.
fn lane_block(out: &mut Source, values: u32, base: u32, sgprs: u32) {
    let (m, t, c127, d) = (base, base + 1, base + 3, base + 4);
    let rcp = base + 10;
    let (p0, p1) = (base + 11, base + 12);
    let codes = base + 13;
    let (neg, nan, zero, special) = (sgprs, sgprs + 1, sgprs + 2, sgprs + 3);
    out.comment("m: the largest magnitude pattern; every NaN pattern is above +inf's");
    out.line(&format!("v_mov_b32 v{m}, 0"));
    for element in 0..32 {
        out.line(&format!(
            "v_and_b32 v{t}, 0x7fffffff, v{}",
            values + element
        ));
        out.line(&format!("v_max_u32 v{m}, v{m}, v{t}"));
    }
    out.line(&format!("v_mov_b32 v{c127}, {ONE_TWENTY_SEVEN:#010x}"));
    divide_f32(
        out,
        d,
        m,
        c127,
        [base + 5, base + 6, base + 7, base + 8, base + 9],
    );
    divide_f32(
        out,
        rcp,
        c127,
        m,
        [base + 5, base + 6, base + 7, base + 8, base + 9],
    );
    out.line(&format!("s_mov_b32 s{neg}, {MINUS_ONE_TWENTY_SEVEN:#010x}"));
    for element in 0..32 {
        let v = values + element;
        out.line(&format!("v_mul_f32 v{v}, v{v}, v{rcp}"));
        out.line(&format!("v_rndne_f32 v{v}, v{v}"));
        out.line(&format!(
            "v_med3_num_f32 v{v}, v{v}, s{neg}, {ONE_TWENTY_SEVEN:#010x}"
        ));
        out.line(&format!("v_cvt_i32_f32 v{v}, v{v}"));
    }
    for word in 0..8 {
        let first = values + 4 * word;
        out.line(&format!(
            "v_perm_b32 v{p0}, v{}, v{first}, 0x0c0c0400",
            first + 1
        ));
        out.line(&format!(
            "v_perm_b32 v{p1}, v{}, v{}, 0x04000c0c",
            first + 3,
            first + 2
        ));
        out.line(&format!("v_or_b32 v{}, v{p0}, v{p1}", codes + word));
    }
    out.comment("a NaN or infinite block, and a block below 2^-100");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {INFINITY_BITS:#010x}, v{m}"));
    out.line(&format!("s_mov_b32 s{nan}, vcc_lo"));
    out.line(&format!(
        "v_cmp_gt_u32 vcc_lo, {ZERO_BLOCK_BELOW:#010x}, v{m}"
    ));
    out.line(&format!("s_mov_b32 s{zero}, vcc_lo"));
    out.line(&format!("s_or_b32 s{special}, s{nan}, s{zero}"));
    for word in 0..8 {
        out.line(&format!(
            "v_cndmask_b32_e64 v{0}, v{0}, 0, s{special}",
            codes + word
        ));
    }
    out.line(&format!("v_cndmask_b32_e64 v{d}, v{d}, 0, s{zero}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{d}, v{d}, {CANONICAL_NAN:#010x}, s{nan}"
    ));
}

/// **`Q8B32` of rows** (§4), one lane a block of thirty-two: the block maximum by the magnitude
/// patterns, the two IEEE quotients, `rne`, the clamp, the codes packed four a dword. Kernel
/// arguments: the binary32 rows, the codes, the scales and the number of blocks (rows · K/32, the
/// rows contiguous).
pub fn quantize() -> String {
    let mut out = Source::new(
        "w4a8_quantize_gfx1201_v1.s",
        "Project-owned gfx1201 Q8B32 activation quantizer (ADR-0050 amendment of 2026-11-12 §4, definition version 1, TF-P02-138 F3a): one lane a block of 32 binary32 values, m the largest magnitude bit pattern (a NaN propagates), a NaN or infinite block scale NaN and codes 0, a block below 2^-100 scale +0 and codes 0, otherwise d = m / 127 and t = v * (127 / m) by the IEEE division, rne, clamped to -127..127; denormals kept.",
    );
    out.comment("s[4:5] values, s[6:7] codes, s[8:9] scales, s10 blocks");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s12, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v1");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_cbranch_execz .Lq_end");
    out.line("v_lshlrev_b32 v2, 7, v1");
    for quad in 0..8 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v2, s[4:5] offset:{}",
            8 + 4 * quad,
            11 + 4 * quad,
            16 * quad
        ));
    }
    out.line("s_wait_loadcnt 0x0");
    lane_block(&mut out, 8, 40, 14);
    out.line("v_lshlrev_b32 v3, 5, v1");
    out.line("global_store_dwordx4 v3, v[53:56], s[6:7]");
    out.line("global_store_dwordx4 v3, v[57:60], s[6:7] offset:16");
    out.line("v_lshlrev_b32 v4, 2, v1");
    out.line("global_store_dword v4, v44, s[8:9]");
    out.label(".Lq_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The SiLU of an array** (§6), the gate-and-up program's own SiLU text, one thread a value: the
/// census holds that text to the definition over every binary32 the card can be given. Kernel
/// arguments: the output, the input and the count.
pub fn silu_values() -> String {
    let mut out = Source::new(
        "w4a8_silu_gfx1201_v1.s",
        "Project-owned gfx1201 W4A8 SiLU (ADR-0050 amendment of 2026-11-12 §6, TF-P02-138 F3a): the gate-and-up program's SiLU over an array, one thread a value: t = g * -log2(e), the five-FMA 2^f polynomial, E = Q * 2^n, +inf at t >= 128 and +0 below -32, then the IEEE division g / (1 + E), a NaN canonical; denormals kept.",
    );
    out.comment("s[4:5] out, s[6:7] values, s8 count");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s8, s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s9, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s9, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s8, v1");
    out.line("s_and_saveexec_b32 s10, vcc_lo");
    out.line("s_cbranch_execz .Ls_end");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    silu_constants(&mut out, 16);
    silu(&mut out, 4, 3, 16, 5);
    out.line("global_store_dword v2, v4, s[4:5]");
    out.label(".Ls_end");
    out.line("s_endpgm");
    out.finish()
}

/// **The combine of a row's experts** (§8.1-§8.2 for one rank): `A = +0`, then for each named pair
/// in the order given (ascending expert, as the router writes them) `A = f32(A + f32(w · y))`, then
/// `P = f32(A + f32(G · h))` where a shared output is given; a NaN canonical. One thread an element.
/// Kernel arguments: `P`, the pairs' `y`, the routes (a row's count and fifteen pairs, sixteen
/// words), the weights (`G` and fifteen `w`), the shared expert's rows or zero, `H`, `ceil(H/256)`
/// and its magic.
pub fn combine() -> String {
    let mut out = Source::new(
        "w4a8_combine_gfx1201_v1.s",
        "Project-owned gfx1201 W4A8 expert combine (ADR-0050 amendment of 2026-11-12 §8.1-8.2, TF-P02-138 F3a): one thread an element, A = +0 then A = f32(A + f32(w * y)) over a row's expert outputs in the order given (ascending expert), then P = f32(A + f32(G * h)) when a shared expert's row is given, a NaN canonical; denormals kept, nothing fused.",
    );
    out.comment("s[4:5] P, s[6:7] y, s[8:9] routes, s[10:11] weights, s[12:13] shared rows,");
    out.comment("s14 H, s15 ceil(H / 256), s16 its magic");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_mov_b32 s17, ttmp9");
    split_workgroup(&mut out, ".Lc_split", 17, 18, 19, 15, 16);
    out.line("s_lshl_b32 s19, s19, 8");
    out.line("v_add_nc_u32 v1, s19, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s14, v1");
    out.line("s_and_saveexec_b32 s20, vcc_lo");
    out.line("s_cbranch_execz .Lc_end");
    out.line("s_lshl_b32 s21, s18, 6");
    out.line("s_load_dwordx16 s[24:39], s[8:9], s21");
    out.line("s_load_dwordx16 s[40:55], s[10:11], s21");
    out.line("s_wait_kmcnt 0x0");
    out.comment("every named output's element, then the sum in order");
    for slot in 0..COMBINE_SLOTS as u32 {
        out.line(&format!("s_cmp_ge_u32 {slot}, s24"));
        out.line("s_cbranch_scc1 .Lc_loaded");
        out.line(&format!("s_mul_i32 s22, s{}, s14", 25 + slot));
        out.line("v_add_nc_u32 v3, s22, v1");
        out.line("v_lshlrev_b32 v3, 2, v3");
        out.line(&format!("global_load_dword v{}, v3, s[6:7]", 4 + slot));
    }
    out.label(".Lc_loaded");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mov_b32 v2, 0");
    for slot in 0..COMBINE_SLOTS as u32 {
        out.line(&format!("s_cmp_ge_u32 {slot}, s24"));
        out.line("s_cbranch_scc1 .Lc_summed");
        out.line(&format!("v_mul_f32 v{0}, s{1}, v{0}", 4 + slot, 41 + slot));
        out.line(&format!("v_add_f32 v2, v2, v{}", 4 + slot));
    }
    out.label(".Lc_summed");
    out.line("s_cmp_eq_u64 s[12:13], 0");
    out.line("s_cbranch_scc1 .Lc_alone");
    out.line("s_mul_i32 s22, s18, s14");
    out.line("v_add_nc_u32 v3, s22, v1");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v20, v3, s[12:13]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_mul_f32 v20, s40, v20");
    out.line("v_add_f32 v2, v2, v20");
    out.label(".Lc_alone");
    canonical(&mut out, 2);
    out.line("s_mul_i32 s22, s18, s14");
    out.line("v_add_nc_u32 v3, s22, v1");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_store_dword v3, v2, s[4:5]");
    out.label(".Lc_end");
    out.line("s_endpgm");
    out.finish()
}

/// Tokens one pass of a matrix-unit product carries: four tiles of sixteen.
pub const WMMA_TOKENS: usize = 64;
/// Token tiles a wave of the prefill matrix-unit products carries; the decode ones carry one.
const TOKEN_TILES: u32 = 4;
/// Tokens one pass of the one-tile matrix-unit products carries.
pub const WMMA16_TOKENS: usize = 16;
/// The pass's token tile inside its tile of the operand layout (zero for four-tile passes).
const S_TT0: u32 = 57;
/// Threads of a matrix-unit gate-and-up workgroup: four waves, one a sixteen-row tile of the a-block
/// (the gate rows 0-15 and 16-31, then their up rows).
pub const GATE_UP_WMMA_THREADS: usize = 128;
/// Threads of a matrix-unit down workgroup: eight row tiles of sixteen.
pub const DOWN_WMMA_THREADS: usize = 256;
/// Local memory of the matrix-unit gate-and-up program: each wave's stashed tree node, and after the
/// walk (behind a barrier) the up rows' outputs and `a` of a pass, `[token][j]`, in the same bytes;
/// 16 KiB, so eight workgroups share a WGP's group segment.
pub const GATE_UP_WMMA_GROUP_SEGMENT: usize = 4 * STASH_BYTES as usize;
const _: () = assert!(GATE_UP_WMMA_GROUP_SEGMENT >= 2 * WMMA_TOKENS * 32 * 4);
/// Local memory of the matrix-unit down program: each wave's stashed tree node.
pub const DOWN_WMMA_GROUP_SEGMENT: usize = 8 * STASH_BYTES as usize;
/// Bytes of the matrix-unit programs' kernel arguments: the products' block and the pass split.
pub const WMMA_KERNARG_BYTES: usize = 80;
/// Pairs a tile of the matrix-unit operand layout holds (a slot's first pair is a multiple of it).
pub const TILE_PAIRS: usize = 64;
/// Bytes of one block of a tile's codes in the operand layout: 64 pairs of 32 codes.
pub const TILED_CODE_BYTES: u32 = 2_048;
/// Bytes of one block of a tile's scales: 64 pairs.
pub const TILED_SCALE_BYTES: u32 = 256;
/// Bytes of one wave's stashed tree node: four tiles of eight accumulators, 32 lanes.
const STASH_BYTES: u32 = 32 * 32 * 4;
/// The float `1.5 · 2^23`: the accumulator starts at its bit pattern, so an exact integer `I` comes
/// out as the float `1.5 · 2^23 + I`, and one exact subtraction gives `f32(I)`.
const INTEGER_MAGIC: u32 = 0x4b40_0000;

// The matrix-unit programs' registers.
const W_LANE: u32 = 1;
const W_HALF: u32 = 2;
const W_ROW: u32 = 3;
const W_A_OFF: u32 = 4;
const W_S_OFF: u32 = 5;
const W_X_OFF: u32 = 6;
const W_D_OFF: u32 = 7;
/// The two banks of a block's loads, 24 registers each: two A code dwords, the eight scale bytes,
/// four token tiles' operand bytes (16 each) and four activation scales.
const W_BANK: [u32; 2] = [8, 32];
const W_A: u32 = 56;
const W_S: u32 = 60;
/// A copy of the bank's activation scales in another register bank, so the dual-issued scale
/// products read their two `d` from different banks.
const W_D2: u32 = 69;
/// The lane's address in its wave's stash.
const W_STASH: u32 = 68;
const W_MAGIC: u32 = 73;
/// A token tile's accumulator bank: every tile of a block has its own, so the block's eight matrix
/// instructions issue back to back before the first epilogue reads one.
const W_C: [u32; 4] = [81, 89, 97, 105];
const W_DECODE: u32 = 113;
const W_TMP: u32 = 117;
const W_CS: u32 = 119;
const W_ACC: u32 = 127;
const S_GROUPS2: u32 = 2;
const S_MAGIC2: u32 = 3;
const S_PASS: u32 = 44;
const S_AB: u32 = 45;
const S_XQ_BLOCK: u32 = 46;
const S_XD_BLOCK: u32 = 48;
const S_DONE: u32 = 50;
const S_BOUND: u32 = 51;
const S_W: u32 = 52;
const S_NOW: u32 = 53;
const S_BANK: u32 = 54;
const S_FLOAT_MAGIC: u32 = 55;
const S_TILE: u32 = 56;

/// A bank's registers: the A code dwords, the scale dwords, the B operands, the activation scales.
fn bank_regs(bank: u32) -> (u32, u32, u32, u32) {
    let first = W_BANK[bank as usize];
    (first, first + 2, first + 4, first + 20)
}

/// Loads issued for one block of a matrix-unit product of `tt` token tiles.
fn wmma_loads(tt: u32) -> u32 {
    4 + tt
}

/// The three accumulator sets of a lane: the piece being summed and two of the tree's pending
/// nodes (the third is stashed in the group segment).
fn set(tt: u32, which: u32) -> u32 {
    W_ACC + 8 * tt * which
}

/// **The piece walk of the matrix-unit programs.** Blocks in ascending order into the current
/// piece's `f32` sums; when a block ends piece `k` (block `floor((k + 1) B / 8)`, an empty piece at
/// once), the piece is folded into the tree exactly as §5.5 nests it: `X = S0; X += S1; Y = S2;
/// Y += S3; X += Y` (the left half, stashed in the group segment), `Y = S4; Y += S5; X = S6;
/// X += S7; Y += X`, the stashed half back into `X`, `X += Y`. `block` emits one block's work from
/// a bank; the answer lands in `set(1)`.
fn piece_walk(out: &mut Source, prefix: &str, tt: u32, block: &dyn Fn(&mut Source, u32)) {
    let label = |name: &str| format!(".L{prefix}_{name}");
    let regs = 8 * tt;
    let (acc, x, y) = (set(tt, 0), set(tt, 1), set(tt, 2));
    for r in 0..regs {
        out.line(&format!("v_mov_b32 v{}, 0", acc + r));
    }
    out.comment("the wave's stash: 4 KiB of the group segment, a register every 128 bytes");
    out.line(&format!("s_mul_i32 s{S_T}, s{S_W}, {STASH_BYTES}"));
    out.line(&format!("v_lshlrev_b32 v{W_STASH}, 2, v{W_LANE}"));
    out.line(&format!("v_add_nc_u32 v{W_STASH}, s{S_T}, v{W_STASH}"));
    out.line(&format!("s_mov_b32 s{S_PIECE}, 0"));
    out.line(&format!("s_mov_b32 s{S_DONE}, 0"));
    out.label(&label("check"));
    out.line(&format!("s_cmp_ge_u32 s{S_PIECE}, {PIECES}"));
    out.line(&format!("s_cbranch_scc1 {}", label("walked")));
    out.line(&format!("s_add_u32 s{S_BOUND}, s{S_PIECE}, 1"));
    out.line(&format!("s_mul_i32 s{S_BOUND}, s{S_BOUND}, s{S_BLOCKS}"));
    out.line(&format!("s_lshr_b32 s{S_BOUND}, s{S_BOUND}, 3"));
    out.line(&format!("s_cmp_eq_u32 s{S_BOUND}, s{S_DONE}"));
    out.line(&format!("s_cbranch_scc0 {}", label("next")));
    for k in 0..PIECES as u32 {
        out.line(&format!("s_cmp_eq_u32 s{S_PIECE}, {k}"));
        out.line(&format!("s_cbranch_scc1 {}", label(&format!("fold{k}"))));
    }
    let mov = |out: &mut Source, to: u32, from: u32| {
        for r in (0..regs).step_by(2) {
            out.line(&format!(
                "v_dual_mov_b32 v{}, v{} :: v_dual_mov_b32 v{}, v{}",
                to + r,
                from + r,
                to + r + 1,
                from + r + 1
            ));
        }
    };
    let add = |out: &mut Source, to: u32, from: u32| {
        for r in (0..regs).step_by(2) {
            out.line(&format!(
                "v_dual_add_f32 v{0}, v{0}, v{1} :: v_dual_add_f32 v{2}, v{2}, v{3}",
                to + r,
                from + r,
                to + r + 1,
                from + r + 1
            ));
        }
    };
    let stash = |out: &mut Source, store: bool| {
        for r in 0..regs {
            if store {
                out.line(&format!(
                    "ds_store_b32 v{W_STASH}, v{} offset:{}",
                    x + r,
                    128 * r
                ));
            } else {
                out.line(&format!(
                    "ds_load_b32 v{}, v{W_STASH} offset:{}",
                    x + r,
                    128 * r
                ));
            }
        }
        out.line("s_wait_dscnt 0x0");
    };
    for k in 0..PIECES as u32 {
        out.label(&label(&format!("fold{k}")));
        match k {
            0 => mov(out, x, acc),
            1 => add(out, x, acc),
            2 | 4 => mov(out, y, acc),
            3 => {
                add(out, y, acc);
                add(out, x, y);
                stash(out, true);
            }
            5 => add(out, y, acc),
            6 => mov(out, x, acc),
            _ => {
                add(out, x, acc);
                add(out, y, x);
                stash(out, false);
                add(out, x, y);
            }
        }
        for r in (0..regs).step_by(2) {
            out.line(&format!(
                "v_dual_mov_b32 v{}, 0 :: v_dual_mov_b32 v{}, 0",
                acc + r,
                acc + r + 1
            ));
        }
        out.line(&format!("s_add_u32 s{S_PIECE}, s{S_PIECE}, 1"));
        out.line(&format!("s_branch {}", label("check")));
    }
    out.comment("the next block, from the bank its operands were loaded into");
    out.label(&label("next"));
    out.line(&format!("s_cmp_ge_u32 s{S_DONE}, s{S_BLOCKS}"));
    out.line(&format!("s_cbranch_scc1 {}", label("walked")));
    out.line(&format!("s_cmp_eq_u32 s{S_BANK}, 0"));
    out.line(&format!("s_cbranch_scc0 {}", label("block1")));
    for j in 0..2 {
        out.label(&label(&format!("block{j}")));
        block(out, j);
        out.line(&format!("s_add_u32 s{S_DONE}, s{S_DONE}, 1"));
        out.line(&format!("s_mov_b32 s{S_BANK}, {}", 1 - j));
        out.line(&format!("s_branch {}", label("check")));
    }
    out.label(&label("walked"));
}

/// One block's loads into `bank`: the row tile's two A code dwords and eight scale bytes, then
/// the tile of activations in the operand layout (a lane's sixteen bytes a token tile, both
/// depth steps) and its four tokens' scales.
fn wmma_issue(out: &mut Source, bank: u32, tt: u32) {
    let (a_raw, s_raw, b_regs, d_regs) = bank_regs(bank);
    for step in 0..2 {
        out.line(&format!(
            "global_load_dword v{}, v{W_A_OFF}, s[{S_BLOCK_BASE}:{}] offset:{}",
            a_raw + step,
            S_BLOCK_BASE + 1,
            128 * step
        ));
    }
    out.line(&format!(
        "global_load_dwordx2 v[{s_raw}:{}], v{W_S_OFF}, s[{S_BLOCK_BASE}:{}]",
        s_raw + 1,
        S_BLOCK_BASE + 1
    ));
    for q in 0..tt {
        let b = b_regs + 4 * q;
        out.line(&format!(
            "global_load_dwordx4 v[{b}:{}], v{W_X_OFF}, s[{S_XQ_BLOCK}:{}] offset:{}",
            b + 3,
            S_XQ_BLOCK + 1,
            16 * q
        ));
    }
    if tt == 4 {
        out.line(&format!(
            "global_load_dwordx4 v[{d_regs}:{}], v{W_D_OFF}, s[{S_XD_BLOCK}:{}]",
            d_regs + 3,
            S_XD_BLOCK + 1
        ));
    } else {
        out.line(&format!(
            "global_load_dword v{d_regs}, v{W_D_OFF}, s[{S_XD_BLOCK}:{}]",
            S_XD_BLOCK + 1
        ));
    }
    out.line(&format!(
        "s_add_u32 s{S_BLOCK_BASE}, s{S_BLOCK_BASE}, {TILE_BYTES}"
    ));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", S_BLOCK_BASE + 1));
    out.line(&format!(
        "s_add_u32 s{S_XQ_BLOCK}, s{S_XQ_BLOCK}, {TILED_CODE_BYTES}"
    ));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", S_XQ_BLOCK + 1));
    out.line(&format!(
        "s_add_u32 s{S_XD_BLOCK}, s{S_XD_BLOCK}, {TILED_SCALE_BYTES}"
    ));
    out.line(&format!("s_addc_u32 s{0}, s{0}, 0", S_XD_BLOCK + 1));
}

/// One block of a matrix-unit product: a row tile of sixteen weight rows against four token
/// tiles, its operands in bank `bank` (the next block's loads are issued into the other bank
/// first). The codes decoded into the matrix operand, the scales `2^(e − 128)` of the lane's eight
/// accumulator rows (`v_ldexp_f32` of the subnormal `2^-128`, exact), two
/// `v_wmma_i32_16x16x16_iu8` a tile from the accumulator `1.5 · 2^23` (so the integer `I` is read
/// as the float `1.5 · 2^23 + I`, exact), and the definition's epilogue dual-issued:
/// `f32(I)` by one exact subtraction, `c = f32(s · d)`, `p = f32(f32(I) · c)`, the piece sum.
fn wmma_block(out: &mut Source, prefix: &str, bank: u32, tt: u32) {
    let (a_raw, s_raw, b_regs, d_regs) = bank_regs(bank);
    let ahead = format!(".L{prefix}_ahead{bank}");
    let ready = format!(".L{prefix}_ready{bank}");
    out.line(&format!("s_add_u32 s{S_T}, s{S_DONE}, 1"));
    out.line(&format!("s_cmp_ge_u32 s{S_T}, s{S_BLOCKS}"));
    out.line(&format!("s_cbranch_scc1 {ahead}"));
    wmma_issue(out, 1 - bank, tt);
    out.line(&format!("s_wait_loadcnt {:#x}", wmma_loads(tt)));
    out.line(&format!("s_branch {ready}"));
    out.label(&ahead);
    out.line("s_wait_loadcnt 0x0");
    out.label(&ready);
    for step in 0..2 {
        let a = W_A + 2 * step;
        decode_with(out, a_raw + step, a, a + 1, W_DECODE);
    }
    for r in 0..8 {
        out.line(&format!(
            "v_bfe_u32 v{}, v{}, {}, 8",
            W_TMP + (r % 2),
            s_raw + r / 4,
            8 * (r % 4)
        ));
        out.line(&format!(
            "v_ldexp_f32 v{}, 0x00200000, v{}",
            W_S + r,
            W_TMP + (r % 2)
        ));
    }
    if tt == 1 {
        out.line(&format!("v_mov_b32 v{W_D2}, v{d_regs}"));
    }
    for q in (0..tt).step_by(2).filter(|_| tt > 1) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, v{} :: v_dual_mov_b32 v{}, v{}",
            W_D2 + q,
            d_regs + q,
            W_D2 + q + 1,
            d_regs + q + 1
        ));
    }
    let epilogue = |out: &mut Source, q: u32| {
        let c = W_C[q as usize];
        let (d, d2) = (d_regs + q, W_D2 + q);
        let acc = set(tt, 0) + 8 * q;
        for r in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_subrev_f32 v{0}, s{S_FLOAT_MAGIC}, v{0} :: v_dual_subrev_f32 v{1}, s{S_FLOAT_MAGIC}, v{1}",
                c + r,
                c + r + 1
            ));
        }
        for r in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_mul_f32 v{}, v{}, v{d} :: v_dual_mul_f32 v{}, v{}, v{d2}",
                W_CS + r,
                W_S + r,
                W_CS + r + 1,
                W_S + r + 1
            ));
        }
        for r in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_mul_f32 v{0}, v{0}, v{1} :: v_dual_mul_f32 v{2}, v{2}, v{3}",
                c + r,
                W_CS + r,
                c + r + 1,
                W_CS + r + 1
            ));
        }
        for r in (0..8).step_by(2) {
            out.line(&format!(
                "v_dual_add_f32 v{0}, v{0}, v{1} :: v_dual_add_f32 v{2}, v{2}, v{3}",
                acc + r,
                c + r,
                acc + r + 1,
                c + r + 1
            ));
        }
    };
    for q in 0..tt {
        let c = W_C[q as usize];
        let b = b_regs + 4 * q;
        out.line(&format!(
            "v_wmma_i32_16x16x16_iu8 v[{c}:{}], v[{W_A}:{}], v[{b}:{}], v[{W_MAGIC}:{}] neg_lo:[1,1,0]",
            c + 7,
            W_A + 1,
            b + 1,
            W_MAGIC + 7
        ));
    }
    for q in 0..tt {
        let c = W_C[q as usize];
        let b = b_regs + 4 * q;
        out.line(&format!(
            "v_wmma_i32_16x16x16_iu8 v[{c}:{}], v[{}:{}], v[{}:{}], v[{c}:{}] neg_lo:[1,1,0]",
            c + 7,
            W_A + 2,
            W_A + 3,
            b + 2,
            b + 3,
            c + 7
        ));
    }
    for q in 0..tt {
        epilogue(out, q);
    }
}

/// The matrix-unit programs' common start: the arguments, the slot, the pass of 64 tokens and the
/// sub-block of rows; a pass past the slot's rows ends.
fn wmma_prologue(out: &mut Source, prefix: &str, tt: u32) {
    let label = |name: &str| format!(".L{prefix}_{name}");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line(&format!(
        "s_load_dwordx2 s[{S_GROUPS2}:{}], s[0:1], 0x40",
        S_MAGIC2
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_mov_b32 s{S_WG}, ttmp9"));
    split_workgroup(
        out,
        &label("split"),
        S_WG,
        S_SLOT,
        S_SUB,
        S_GROUPS2,
        S_MAGIC2,
    );
    split_workgroup(
        out,
        &label("split2"),
        S_SUB,
        S_PASS,
        S_AB,
        S_GROUPS,
        S_MAGIC,
    );
    out.line(&format!(
        "s_lshl_b32 s{S_T}, s{S_SLOT}, {}",
        SLOT_BYTES.trailing_zeros()
    ));
    out.line(&format!(
        "s_load_dwordx4 s[{S_PLANE}:{}], s[{S_TABLE}:{}], s{S_T}",
        S_COUNT,
        S_TABLE + 1
    ));
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!(
        "s_lshl_b32 s{S_N0}, s{S_PASS}, {}",
        (16 * tt).trailing_zeros()
    ));
    out.line(&format!("s_cmp_ge_u32 s{S_N0}, s{S_COUNT}"));
    out.line(&format!("s_cbranch_scc1 {}", label("end")));
    out.comment("the pass's tile of the operand layout: (first + n0) / 64");
    out.line(&format!("s_add_u32 s{S_TILE}, s{S_FIRST}, s{S_N0}"));
    out.line(&format!("s_bfe_u32 s{S_TT0}, s{S_TILE}, 0x20004"));
    out.line(&format!(
        "s_lshr_b32 s{S_TILE}, s{S_TILE}, {}",
        TILE_PAIRS.trailing_zeros()
    ));
    out.line(&format!("v_and_b32 v{W_LANE}, 31, v0"));
    out.line(&format!("v_lshrrev_b32 v{W_HALF}, 4, v{W_LANE}"));
    out.line(&format!("v_and_b32 v{W_ROW}, 15, v{W_LANE}"));
    out.line(&format!("v_lshrrev_b32 v{W_TMP}, 5, v0"));
    out.line(&format!("v_readfirstlane_b32 s{S_W}, v{W_TMP}"));
    out.line(&format!("s_mov_b32 s{S_POS_LO}, {POSITIVE_LOW:#010x}"));
    out.line(&format!("s_mov_b32 s{S_POS_HI}, {POSITIVE_HIGH:#010x}"));
    out.line(&format!("s_mov_b32 s{S_NEG_LO}, {NEGATIVE_LOW:#010x}"));
    out.line(&format!("s_mov_b32 s{S_NEG_HI}, {NEGATIVE_HIGH:#010x}"));
    out.line(&format!("s_mov_b32 s{S_MASK4}, 0x04040404"));
    out.line(&format!(
        "s_mov_b32 s{S_FLOAT_MAGIC}, {INTEGER_MAGIC:#010x}"
    ));
    for r in (0..8).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{}, s{S_FLOAT_MAGIC} :: v_dual_mov_b32 v{}, s{S_FLOAT_MAGIC}",
            W_MAGIC + r,
            W_MAGIC + r + 1
        ));
    }
}

/// The wave's offsets: its row tile (group `group`, a scalar) of a plane of `S_BLOCKS` blocks, the
/// A codes at `64 h + 4 row`, the scales at `256 + 8 h`; and the operand layout's tile `S_TILE` of
/// `S_BLOCKS` blocks (`codes`/`scales` the layout's bases), a lane's sixteen bytes a token tile at
/// `64 lane + 16 tt`, its four tokens' scales at `16 row`.
fn wmma_offsets(out: &mut Source, group: u32, codes: u32, scales: u32) {
    out.line(&format!("s_mul_i32 s{S_T}, s{S_BLOCKS}, {TILE_BYTES}"));
    out.line(&format!("s_mul_i32 s{S_T}, s{S_T}, s{group}"));
    out.line(&format!("v_lshlrev_b32 v{W_TMP}, 6, v{W_HALF}"));
    out.line(&format!("v_lshl_add_u32 v{W_A_OFF}, v{W_ROW}, 2, v{W_TMP}"));
    out.line(&format!("v_add_nc_u32 v{W_A_OFF}, s{S_T}, v{W_A_OFF}"));
    out.line(&format!("v_lshlrev_b32 v{W_TMP}, 3, v{W_HALF}"));
    out.line(&format!("v_add_nc_u32 v{W_S_OFF}, {TILE_SCALES}, v{W_TMP}"));
    out.line(&format!("v_add_nc_u32 v{W_S_OFF}, s{S_T}, v{W_S_OFF}"));
    out.comment("a one-tile pass reads its token tile tt0 of the layout's four");
    out.line(&format!("s_lshl_b32 s{S_NOW}, s{S_TT0}, 4"));
    out.line(&format!(
        "v_lshl_add_u32 v{W_X_OFF}, v{W_LANE}, 6, s{S_NOW}"
    ));
    out.line(&format!("s_lshl_b32 s{S_NOW}, s{S_TT0}, 2"));
    out.line(&format!("v_lshl_add_u32 v{W_D_OFF}, v{W_ROW}, 4, s{S_NOW}"));
    out.line(&format!(
        "s_mov_b64 s[{S_BLOCK_BASE}:{}], s[{S_PLANE}:{}]",
        S_BLOCK_BASE + 1,
        S_PLANE + 1
    ));
    for (base, from, bytes) in [
        (S_XQ_BLOCK, codes, TILED_CODE_BYTES),
        (S_XD_BLOCK, scales, TILED_SCALE_BYTES),
    ] {
        out.line(&format!("s_mul_i32 s{S_T}, s{S_TILE}, s{S_BLOCKS}"));
        out.line(&format!("s_mul_i32 s{S_T}, s{S_T}, {bytes}"));
        out.line(&format!("s_add_u32 s{base}, s{from}, s{S_T}"));
        out.line(&format!("s_addc_u32 s{}, s{}, 0", base + 1, from + 1));
    }
}

/// **The gate-and-up product on the matrix unit** (prefill shapes): [`gate_up`]'s function, its
/// block integers on `v_wmma_i32_16x16x16_iu8` (exact), every `f32` step the definition's in the
/// definition's order. One workgroup a slot, a block of thirty-two intermediate values and a pass
/// of 64 pairs; wave `w` the sixteen-row tile `w` of (gate rows `32 sub ..`, up rows `I + 32 sub ..`)
/// against four token tiles, every block of the contraction, the pieces folded as they end. The
/// activations come in the operand layout ([`tile_x`]); `a` goes out in it too, for
/// [`down_wmma`]. A slot's first pair is a multiple of [`TILE_PAIRS`]. Kernel arguments:
/// [`gate_up`]'s with the layout's code and scale bases in place of the row list's and the row
/// codes', then `I/32 · passes` and its magic.
pub fn gate_up_wmma() -> String {
    gate_up_matrix(TOKEN_TILES)
}

/// [`gate_up_wmma`] over passes of one token tile (16 pairs, a slot's first a multiple of 16):
/// the decode shapes from a few rows up, the same bits.
pub fn gate_up_wmma16() -> String {
    gate_up_matrix(1)
}

fn gate_up_matrix(tt: u32) -> String {
    let file = if tt == 1 {
        "w4a8_gate_up_wmma16_gfx1201_v1.s"
    } else {
        "w4a8_gate_up_wmma_gfx1201_v1.s"
    };
    let prefix = if tt == 1 { "gum" } else { "guw" };
    let mut out = Source::new(
        file,
        "Project-owned gfx1201 W4A8 expert gate-and-up product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end, a = f32(silu(g) * u) and Q8B32(a) into the operand layout; a row's bits are the vector program's; denormals kept, nothing fused.",
    );
    out.comment("s[4:5] slots, s[6:7] (unused), s[8:9] x codes and s[10:11] x scales in the operand layout,");
    out.comment("s[12:13] a codes, s[14:15] a scales (operand layout), s16 H, s17 I, s18 I/32, s19 its magic,");
    out.comment("s2 I/32 passes, s3 its magic");
    wmma_prologue(&mut out, prefix, tt);
    out.line(&format!("s_lshr_b32 s{S_BLOCKS}, s{S_WIDTH0}, 5"));
    out.comment("the wave's row tile: gate groups 2 ab + w (w < 2), up groups I/16 + 2 ab + w - 2");
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_AB}, 1"));
    out.line(&format!("s_and_b32 s{S_T3}, s{S_W}, 1"));
    out.line(&format!("s_add_u32 s{S_T2}, s{S_T2}, s{S_T3}"));
    out.line(&format!("s_cmp_ge_u32 s{S_W}, 2"));
    out.line(&format!("s_cbranch_scc0 .L{prefix}_gate"));
    out.line(&format!("s_lshr_b32 s{S_T3}, s{S_WIDTH1}, 4"));
    out.line(&format!("s_add_u32 s{S_T2}, s{S_T2}, s{S_T3}"));
    out.label(&format!(".L{prefix}_gate"));
    wmma_offsets(&mut out, S_T2, S_ACT_CODES, S_ACT_SCALES);
    wmma_issue(&mut out, 0, tt);
    out.line(&format!("s_mov_b32 s{S_BANK}, 0"));
    piece_walk(&mut out, prefix, tt, &|out, bank| {
        wmma_block(out, prefix, bank, tt)
    });
    let o = set(tt, 1);
    out.comment("every wave has read its stash back before the stashes become the exchange");
    barrier(&mut out);
    let u_at = 0;
    let a_at = 16 * tt * 32 * 4;
    out.comment(
        "the lane's element (tile q, register r): token 16 q + row, j = 16 (w % 2) + 8 h + r",
    );
    out.line(&format!("v_lshlrev_b32 v{W_TMP}, 5, v{W_ROW}"));
    out.line(&format!("s_and_b32 s{S_T}, s{S_W}, 1"));
    out.line(&format!("s_lshl_b32 s{S_T}, s{S_T}, 4"));
    out.line(&format!("v_add_nc_u32 v{W_TMP}, s{S_T}, v{W_TMP}"));
    out.line(&format!("v_lshl_add_u32 v{W_TMP}, v{W_HALF}, 3, v{W_TMP}"));
    out.line(&format!("v_lshlrev_b32 v{W_TMP}, 2, v{W_TMP}"));
    out.comment("the up waves hand their outputs to the gate waves");
    out.line(&format!("s_cmp_lt_u32 s{S_W}, 2"));
    out.line(&format!("s_cbranch_scc1 .L{prefix}_handed"));
    for q in 0..tt {
        for r in 0..8 {
            out.line(&format!(
                "ds_store_b32 v{W_TMP}, v{} offset:{}",
                o + 8 * q + r,
                u_at + 4 * (16 * 32 * q + r)
            ));
        }
    }
    out.label(&format!(".L{prefix}_handed"));
    barrier(&mut out);
    out.line(&format!("s_cmp_lt_u32 s{S_W}, 2"));
    out.line(&format!("s_cbranch_scc0 .L{prefix}_gated"));
    out.comment("a = f32(silu(g) * u), a NaN canonical, into [token][j]");
    silu_constants(&mut out, S_DTMP);
    let u = set(tt, 0);
    for q in 0..tt {
        for r in 0..8 {
            out.line(&format!(
                "ds_load_b32 v{}, v{W_TMP} offset:{}",
                u + 8 * q + r,
                u_at + 4 * (16 * 32 * q + r)
            ));
        }
    }
    out.line("s_wait_dscnt 0x0");
    let scratch = set(tt, 2);
    for q in 0..tt {
        for r in 0..8 {
            let g = o + 8 * q + r;
            silu(&mut out, g, g, S_DTMP, scratch);
            out.line(&format!("v_mul_f32 v{g}, v{g}, v{}", u + 8 * q + r));
            canonical(&mut out, g);
            out.line(&format!(
                "ds_store_b32 v{W_TMP}, v{g} offset:{}",
                a_at + 4 * (16 * 32 * q + r)
            ));
        }
    }
    out.label(&format!(".L{prefix}_gated"));
    barrier(&mut out);
    out.comment("lane n of wave w quantizes the pass's token 32 w + n's 32 values of a");
    out.line(&format!("s_cmp_lt_u32 s{S_W}, {}", (16 * tt).div_ceil(32)));
    out.line(&format!("s_cbranch_scc0 .L{prefix}_end"));
    out.line(&format!("s_lshl_b32 s{S_T}, s{S_W}, 5"));
    out.line(&format!("v_add_nc_u32 v{W_TMP}, s{S_T}, v{W_LANE}"));
    out.line(&format!("s_sub_u32 s{S_T}, s{S_COUNT}, s{S_N0}"));
    out.line(&format!("s_min_u32 s{S_T}, s{S_T}, {}", 16 * tt));
    out.line(&format!("v_cmp_gt_u32 vcc_lo, s{S_T}, v{W_TMP}"));
    out.line(&format!("s_and_saveexec_b32 s{S_T3}, vcc_lo"));
    out.line(&format!("v_lshlrev_b32 v{}, 7, v{W_TMP}", W_TMP + 1));
    let values = W_ACC;
    for quad in 0..8_u32 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{} offset:{}",
            values + 4 * quad,
            values + 4 * quad + 3,
            W_TMP + 1,
            a_at + 16 * quad
        ));
    }
    out.line("s_wait_dscnt 0x0");
    let base = W_ACC + 32;
    lane_block(&mut out, values, base, S_QBANK);
    out.comment(
        "into the operand layout of tile S_TILE, block ab: token n = 16 tt + row of the tile",
    );
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_TT0}, 4"));
    out.line(&format!("v_add_nc_u32 v{W_TMP}, s{S_T2}, v{W_TMP}"));
    out.line(&format!("v_and_b32 v{}, 15, v{W_TMP}", W_TMP + 1));
    out.line(&format!("v_lshrrev_b32 v{W_TMP}, 4, v{W_TMP}"));
    out.line(&format!("s_mul_i32 s{S_T}, s{S_TILE}, s{S_GROUPS}"));
    out.line(&format!("s_add_u32 s{S_T}, s{S_T}, s{S_AB}"));
    out.comment("scale: ((tile AB + ab) 16 + row) 4 + tt, a word each");
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_T}, 4"));
    out.line(&format!(
        "v_add_nc_u32 v{}, s{S_T2}, v{}",
        W_TMP + 2,
        W_TMP + 1
    ));
    out.line(&format!(
        "v_lshl_add_u32 v{0}, v{0}, 2, v{W_TMP}",
        W_TMP + 2
    ));
    out.line(&format!("v_lshlrev_b32 v{0}, 2, v{0}", W_TMP + 2));
    out.line(&format!(
        "global_store_dword v{}, v{}, s[{S_OUT_SECOND}:{}]",
        W_TMP + 2,
        base + 4,
        S_OUT_SECOND + 1
    ));
    out.comment(
        "codes: ((tile AB + ab) 32 + 16 h + row) 64 + 16 tt + 8 s, eight bytes each (h, s)",
    );
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_T}, 5"));
    out.line(&format!(
        "v_add_nc_u32 v{}, s{S_T2}, v{}",
        W_TMP + 2,
        W_TMP + 1
    ));
    out.line(&format!("v_lshlrev_b32 v{0}, 6, v{0}", W_TMP + 2));
    out.line(&format!(
        "v_lshl_add_u32 v{0}, v{W_TMP}, 4, v{0}",
        W_TMP + 2
    ));
    for s in 0..2_u32 {
        for h in 0..2_u32 {
            let word = base + 13 + 4 * s + 2 * h;
            out.line(&format!(
                "global_store_dwordx2 v{}, v[{word}:{}], s[{S_OUT_FIRST}:{}] offset:{}",
                W_TMP + 2,
                word + 1,
                S_OUT_FIRST + 1,
                16 * 64 * h + 8 * s
            ));
        }
    }
    out.label(&format!(".L{prefix}_end"));
    out.line("s_endpgm");
    out.finish()
}

/// **The down product on the matrix unit** (prefill shapes): [`down`]'s function, its block
/// integers on `v_wmma_i32_16x16x16_iu8`. One workgroup a slot, 128 output rows (a wave a tile of
/// sixteen) and a pass of 64 pairs against four token tiles, every block of the contraction with the
/// pieces folded as they end; `a` in the operand layout [`gate_up_wmma`] writes. Kernel arguments:
/// [`down`]'s, then `ceil(R/128) · passes` and its magic, with `ceil(R/128)` and its magic in
/// [`down`]'s third pair.
pub fn down_wmma() -> String {
    down_matrix(TOKEN_TILES)
}

/// [`down_wmma`] over passes of one token tile (16 pairs): the decode shapes, the same bits.
pub fn down_wmma16() -> String {
    down_matrix(1)
}

fn down_matrix(tt: u32) -> String {
    let file = if tt == 1 {
        "w4a8_down_wmma16_gfx1201_v1.s"
    } else {
        "w4a8_down_wmma_gfx1201_v1.s"
    };
    let prefix = if tt == 1 { "dnm" } else { "dnw" };
    let mut out = Source::new(
        file,
        "Project-owned gfx1201 W4A8 expert down product on the matrix unit (ADR-0050 amendment of 2026-11-12, definition version 1, TF-P02-138 F3a): MXFP4 rows of the mxfp4-unit-r16 layout times Q8B32 int8 activations in the operand layout, each block's integer exact on v_wmma_i32_16x16x16_iu8 from an accumulator of 1.5 * 2^23, f32(f32(I) * f32(d * s)) dual-issued and added in eight canonical pieces in ascending block order, folded by the balanced tree as they end; a row's bits are the vector program's; denormals kept, nothing fused, a NaN canonical.",
    );
    out.comment("s[4:5] slots, s[6:7] the plane's offset, s[8:9] a codes and s[10:11] a scales in the operand");
    out.comment("layout, s[12:13] y, s16 R, s17 K, s18 ceil(R/128), s19 its magic, s2 ceil(R/128) passes, s3");
    out.comment("its magic");
    wmma_prologue(&mut out, prefix, tt);
    out.line(&format!("s_add_u32 s{S_PLANE}, s{S_PLANE}, s{S_SIXTH}"));
    out.line(&format!(
        "s_addc_u32 s{}, s{}, s{}",
        S_PLANE + 1,
        S_PLANE + 1,
        S_SIXTH + 1
    ));
    out.line(&format!("s_lshr_b32 s{S_BLOCKS}, s{S_WIDTH1}, 5"));
    out.comment("the wave's row tile: group 8 rb + w, none past the plane's groups");
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_AB}, 3"));
    out.line(&format!("s_add_u32 s{S_T2}, s{S_T2}, s{S_W}"));
    out.line(&format!("s_add_u32 s{S_T3}, s{S_WIDTH0}, 15"));
    out.line(&format!("s_lshr_b32 s{S_T3}, s{S_T3}, 4"));
    out.line(&format!("s_cmp_ge_u32 s{S_T2}, s{S_T3}"));
    out.line(&format!("s_cbranch_scc1 .L{prefix}_end"));
    wmma_offsets(&mut out, S_T2, S_ACT_CODES, S_ACT_SCALES);
    wmma_issue(&mut out, 0, tt);
    out.line(&format!("s_mov_b32 s{S_BANK}, 0"));
    piece_walk(&mut out, prefix, tt, &|out, bank| {
        wmma_block(out, prefix, bank, tt)
    });
    let o = set(tt, 1);
    out.comment("y[pair][row] for the lane's tokens and its eight rows 16 g + 8 h + r");
    out.line(&format!("s_lshl_b32 s{S_T2}, s{S_T2}, 4"));
    for q in 0..tt {
        out.line(&format!("v_add_nc_u32 v{W_TMP}, s{S_N0}, v{W_ROW}"));
        if q > 0 {
            out.line(&format!("v_add_nc_u32 v{W_TMP}, {}, v{W_TMP}", 16 * q));
        }
        out.comment("a token past the slot's rows writes nothing");
        out.line(&format!("v_cmp_gt_u32 s{S_NOW}, s{S_COUNT}, v{W_TMP}"));
        out.line(&format!("v_add_nc_u32 v{W_TMP}, s{S_FIRST}, v{W_TMP}"));
        out.line(&format!("v_mul_lo_u32 v{W_TMP}, v{W_TMP}, s{S_WIDTH0}"));
        out.line(&format!(
            "v_lshl_add_u32 v{}, v{W_HALF}, 3, s{S_T2}",
            W_TMP + 1
        ));
        for r in 0..8_u32 {
            let value = o + 8 * q + r;
            canonical(&mut out, value);
            out.line(&format!("v_add_nc_u32 v{}, {r}, v{}", W_DECODE, W_TMP + 1));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, s{S_WIDTH0}, v{W_DECODE}"));
            out.line(&format!("s_and_b32 vcc_lo, vcc_lo, s{S_NOW}"));
            out.line(&format!("s_and_saveexec_b32 s{S_T3}, vcc_lo"));
            out.line(&format!("v_add_nc_u32 v{W_DECODE}, v{W_TMP}, v{W_DECODE}"));
            out.line(&format!("v_lshlrev_b32 v{W_DECODE}, 2, v{W_DECODE}"));
            out.line(&format!(
                "global_store_dword v{W_DECODE}, v{value}, s[{S_OUT_FIRST}:{}]",
                S_OUT_FIRST + 1
            ));
            out.line(&format!("s_mov_b32 exec_lo, s{S_T3}"));
        }
    }
    out.label(&format!(".L{prefix}_end"));
    out.line("s_endpgm");
    out.finish()
}

/// **The operand layout of the matrix-unit products** (prefill): every pair's `Q8B32` codes and
/// scales gathered through the row list into tiles of [`TILE_PAIRS`] pairs, so a lane of
/// [`gate_up_wmma`] reads its sixteen bytes of a token tile in one load. Pair `p` (tile
/// `t = p / 64`, token `n = p % 64`, `tt = n / 16`, `row = n % 16`), block `b`: the codes'
/// eight bytes `16 s + 8 h ..` at `((t B + b) 32 + 16 h + row) 64 + 16 tt + 8 s`, the scale at
/// word `((t B + b) 16 + row) 4 + tt`. One thread a pair and block. Kernel arguments: the row list,
/// the row codes and scales, the layout's codes and scales, `K`, `B = K/32`, its magic and the
/// threads (`pairs · B`, the pairs a multiple of 64).
pub fn tile_x() -> String {
    let mut out = Source::new(
        "w4a8_tile_x_gfx1201_v1.s",
        "Project-owned gfx1201 W4A8 operand layout (ADR-0050 amendment of 2026-11-12, TF-P02-138 F3a): each pair's Q8B32 codes and scales, gathered through the row list, into tiles of 64 pairs in the matrix-unit operand order (a lane's sixteen bytes a token tile, both depth steps); a copy, no arithmetic.",
    );
    out.comment("s[4:5] row list, s[6:7] row codes, s[8:9] row scales, s[10:11] layout codes,");
    out.comment("s[12:13] layout scales, s14 K, s15 B, s16 its magic, s17 threads");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_lshl_b32 s20, ttmp9, 8");
    out.line("v_add_nc_u32 v1, s20, v0");
    out.line("v_cmp_gt_u32 vcc_lo, s17, v1");
    out.line("s_and_saveexec_b32 s21, vcc_lo");
    out.line("s_cbranch_execz .Ltx_end");
    out.comment("p = id / B, b = id % B");
    out.line("v_mul_hi_u32 v2, v1, s16");
    out.line("v_mul_lo_u32 v3, v2, s15");
    out.line("v_sub_nc_u32 v3, v1, v3");
    out.line("v_cmp_le_u32 vcc_lo, s15, v3");
    out.line("v_cndmask_b32_e64 v4, 0, 1, vcc_lo");
    out.line("v_add_nc_u32 v2, v2, v4");
    out.line("v_cndmask_b32_e64 v4, 0, s15, vcc_lo");
    out.line("v_sub_nc_u32 v3, v3, v4");
    out.line("v_lshlrev_b32 v4, 2, v2");
    out.line("global_load_dword v5, v4, s[4:5]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("the row's codes of block b and its scale");
    out.line("v_mul_lo_u32 v6, v5, s14");
    out.line("v_lshl_add_u32 v6, v3, 5, v6");
    out.line("global_load_dwordx4 v[8:11], v6, s[6:7]");
    out.line("global_load_dwordx4 v[12:15], v6, s[6:7] offset:16");
    out.line("v_mul_lo_u32 v7, v5, s15");
    out.line("v_add_nc_u32 v7, v7, v3");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.line("global_load_dword v16, v7, s[8:9]");
    out.comment("t B + b, row and tt of the pair");
    out.line("v_lshrrev_b32 v17, 6, v2");
    out.line("v_mul_lo_u32 v17, v17, s15");
    out.line("v_add_nc_u32 v17, v17, v3");
    out.line("v_and_b32 v18, 15, v2");
    out.line("v_bfe_u32 v19, v2, 4, 2");
    out.line("s_wait_loadcnt 0x0");
    out.comment("scale word ((t B + b) 16 + row) 4 + tt");
    out.line("v_lshl_add_u32 v20, v17, 4, v18");
    out.line("v_lshl_add_u32 v20, v20, 2, v19");
    out.line("v_lshlrev_b32 v20, 2, v20");
    out.line("global_store_dword v20, v16, s[12:13]");
    out.comment("codes ((t B + b) 32 + 16 h + row) 64 + 16 tt + 8 s");
    out.line("v_lshl_add_u32 v21, v17, 5, v18");
    out.line("v_lshlrev_b32 v21, 6, v21");
    out.line("v_lshl_add_u32 v21, v19, 4, v21");
    for (s, h, word) in [(0_u32, 0_u32, 8_u32), (0, 1, 10), (1, 0, 12), (1, 1, 14)] {
        out.line(&format!(
            "global_store_dwordx2 v21, v[{word}:{}], s[10:11] offset:{}",
            word + 1,
            16 * 64 * h + 8 * s
        ));
    }
    out.label(".Ltx_end");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests;
