// =============================================================================
// File: mlx_affine.rs
// Description: The MLX affine matrix products and embedding gather over the resident layout of the ADR-0016 amendment of 2026-10-07: codes at their stored width enter the half-precision matrix instruction as exact integers, each group's product is scaled and its activation sum biased in single precision, and the gather writes fma(s, q, b). One family: bits a generator parameter, the group an argument.
// Example: kernel-forge mlx-affine-q4 backends/amd/asm/mlx_affine_q4_gemm_f16_gfx1201_v1.s
// =============================================================================

//! **The arithmetic is split, not approximated.** A group's contribution to a product is
//!
//! ```text
//! Σ x · (s · q + b) = s · Σ x · q + b · Σ x
//! ```
//!
//! so the matrix instruction multiplies the activation by the **codes**, which are integers below
//! 256 and therefore exact half-precision numbers, into a single-precision accumulator `P`; and at
//! the end of every group the program adds `s · P + b · X` to the row's total, where `X` is the
//! activation's own sum over the group. The weights used are exactly the file's — `s` and `b` are
//! its numbers widened to `f32` — and the only rounding before the accumulation is the
//! activation's, as in every other product here.
//!
//! **The layout** (`decisions/ADR-0016-amendment-2026-10-07-mlx-affine-resident.md`). A row's step
//! is 128 columns: a header of `(s, b)` pairs, `32 >> group_shift` bytes, then `16 · bits` bytes of
//! codes, the even eight-column chunks before the odd ones. Rows sit in groups of 32. A lane of the
//! matrix instruction owns one row and one half of each sixteen-column contraction step, so its
//! codes for a whole step are one contiguous run of `8 · bits` bytes.
//!
//! **Where each number lives in the accumulator.** The result of a matrix instruction gives lane
//! `l` the token `l mod 16` and the rows `8 · (l / 16) + i` in register `i`. The activation sum is
//! the lane's own token's, so it needs nothing. The scale and bias of row `8 · half + i` are read
//! through `row_share:i`: every lane of a sixteen-lane row takes lane `i`'s value, so lane `i` of
//! the first row loads row `i`'s pair and lane `i` of the second row loads row `8 + i`'s — each lane
//! loads the pair of row `(lane + 8 · half) mod 16`, and one `v_fmac_f32` a register applies it.
//!
//! **The group is an argument**, which keeps the family at four programs a width rather than
//! twelve, inside the backend's fixed code buffer. A step is four sub-blocks of 32 columns, the
//! smallest group, and sub-block `j` reads the pair `j >> group_shift` of its step. Where a group
//! starts and where it ends are uniform branches on that shift: the partial product and the
//! activation sum restart at a group's first sub-block and are spent after its last, so the
//! epilogue runs four times a step at group 32, twice at 64 and once at 128.
//!
//! **The single-token and sixteen-token products load a step ahead.** Their activations for a
//! whole step are thirty-two registers, so a second set fits, and the next step's codes, pairs and
//! activations are in flight while this one is spent. The wide and thirty-two-token products have
//! no room for a second set and wait on each contraction step's activations as the other products
//! here do.

use crate::asm::Source;

/// The bit widths MLX's affine quantization has, each a program family of its own.
pub const BITS: [u32; 6] = [2, 3, 4, 5, 6, 8];

/// Waves a workgroup of the wide product holds, each answering sixteen rows.
pub const TILED_WAVES: usize = 8;
/// **Waves a workgroup of every narrower product holds**: thirty-two rows, one resident row group. The single-token and
/// column forms, and the micro and narrow tiles a decode batch runs (lever 3 of the MLX series, as `Q4_0`'s sixteen-token
/// tile: a 2,048-row plane is sixty-four workgroups over the card's units, not sixteen). A row's sums are its own
/// wave's, so the workgroup's rows change no bit.
pub const FLAT_WAVES: usize = 2;

/// Columns one step covers: the resident layout's step, held to the transcoder's own constant by
/// `kernel-forge --check`.
pub const STEP_COLUMNS: usize = 128;

/// Where the products read the group's shift among their arguments: `log2(group / 32)`.
pub const GROUP_SHIFT_ARGUMENT: usize = 124;

/// Threads a gather workgroup holds: one a column of a step.
pub const GATHER_THREADS: usize = 128;

/// Contraction steps of sixteen columns in one 128-column step.
const K_STEPS: usize = STEP_COLUMNS / 16;

/// **The shapes the engine dispatches a product at**: a prompt's wide tile, the narrow and micro
/// tiles a batch runs on, and the single token a continuation is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// 128 tokens: eight tiles of sixteen.
    Wide,
    /// 32 tokens.
    Narrow,
    /// 16 tokens.
    Micro,
    /// One token, read once rather than as a materialised tile of sixteen copies.
    Flat,
    /// **One token as column zero of the sixteen-token tile** (a one-row decode pass, lever 2 of the MLX series): the
    /// micro tile's whole program, its operand, its matrix steps and its group epilogues in their order, with every
    /// lane reading its half of a contraction step where token zero sits in the lane-major tile. A column of the
    /// matrix instruction depends on its own operand column alone, so the row is the bits the micro tile answers for
    /// token zero, in the flat form's thirty-two-row workgroups and without fifteen columns of activation loads.
    Column,
}

impl Shape {
    /// Token tiles of sixteen one wave carries.
    #[must_use]
    pub const fn token_tiles(self) -> usize {
        match self {
            Self::Wide => 8,
            Self::Narrow => 2,
            Self::Micro | Self::Flat | Self::Column => 1,
        }
    }

    #[must_use]
    pub const fn flat(self) -> bool {
        matches!(self, Self::Flat)
    }

    /// Whether the product answers one token, so only column zero of its tile is written.
    #[must_use]
    pub const fn one_token(self) -> bool {
        matches!(self, Self::Flat | Self::Column)
    }

    /// Waves a workgroup holds.
    #[must_use]
    pub const fn waves(self) -> usize {
        match self {
            Self::Wide => TILED_WAVES,
            Self::Narrow | Self::Micro | Self::Flat | Self::Column => FLAT_WAVES,
        }
    }

    /// Rows one workgroup answers: sixteen a wave.
    #[must_use]
    pub const fn rows_per_group(self) -> usize {
        16 * self.waves()
    }

    /// **Contraction steps whose activations are loaded together, before one wait.** As many as
    /// thirty-two registers hold: one at the wide tile, whose eight token tiles take thirty-two for
    /// a single step, four at two tiles, and the whole step at one.
    const fn activation_banks(self) -> usize {
        K_STEPS / self.token_tiles()
    }

    /// **Whether a step's loads are issued a step ahead**, into a second set of registers: at one
    /// token tile, where a whole step's activations are thirty-two registers and a second set
    /// fits. The single-token product is otherwise one round of loads and one wait a step, and at
    /// two to six bits that round, not the bytes, is what its time is made of.
    const fn pipelined(self) -> bool {
        self.token_tiles() == 1
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::Wide => "",
            Self::Narrow => "_t32",
            Self::Micro => "_t16",
            Self::Flat => "_t1",
            Self::Column => "_t1c",
        }
    }
}

/// **Every product this family writes**: the tool's kernel name, the width, the shape, the source
/// file and the emitter module that carries it. One row per program the backend builds: every width at the four
/// shapes, then the column form at the two widths the MLX releases of Gemma 4 carry.
pub const PRODUCTS: [(&str, u32, Shape, &str, &str); 26] = [
    (
        "mlx-affine-q2",
        2,
        Shape::Wide,
        "mlx_affine_q2_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q2_gemm_f16",
    ),
    (
        "mlx-affine-q2-t32",
        2,
        Shape::Narrow,
        "mlx_affine_q2_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q2_gemm_f16_t32",
    ),
    (
        "mlx-affine-q2-t16",
        2,
        Shape::Micro,
        "mlx_affine_q2_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q2_gemm_f16_t16",
    ),
    (
        "mlx-affine-q2-t1",
        2,
        Shape::Flat,
        "mlx_affine_q2_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q2_gemm_f16_t1",
    ),
    (
        "mlx-affine-q3",
        3,
        Shape::Wide,
        "mlx_affine_q3_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q3_gemm_f16",
    ),
    (
        "mlx-affine-q3-t32",
        3,
        Shape::Narrow,
        "mlx_affine_q3_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q3_gemm_f16_t32",
    ),
    (
        "mlx-affine-q3-t16",
        3,
        Shape::Micro,
        "mlx_affine_q3_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q3_gemm_f16_t16",
    ),
    (
        "mlx-affine-q3-t1",
        3,
        Shape::Flat,
        "mlx_affine_q3_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q3_gemm_f16_t1",
    ),
    (
        "mlx-affine-q4",
        4,
        Shape::Wide,
        "mlx_affine_q4_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q4_gemm_f16",
    ),
    (
        "mlx-affine-q4-t32",
        4,
        Shape::Narrow,
        "mlx_affine_q4_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q4_gemm_f16_t32",
    ),
    (
        "mlx-affine-q4-t16",
        4,
        Shape::Micro,
        "mlx_affine_q4_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q4_gemm_f16_t16",
    ),
    (
        "mlx-affine-q4-t1",
        4,
        Shape::Flat,
        "mlx_affine_q4_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q4_gemm_f16_t1",
    ),
    (
        "mlx-affine-q5",
        5,
        Shape::Wide,
        "mlx_affine_q5_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q5_gemm_f16",
    ),
    (
        "mlx-affine-q5-t32",
        5,
        Shape::Narrow,
        "mlx_affine_q5_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q5_gemm_f16_t32",
    ),
    (
        "mlx-affine-q5-t16",
        5,
        Shape::Micro,
        "mlx_affine_q5_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q5_gemm_f16_t16",
    ),
    (
        "mlx-affine-q5-t1",
        5,
        Shape::Flat,
        "mlx_affine_q5_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q5_gemm_f16_t1",
    ),
    (
        "mlx-affine-q6",
        6,
        Shape::Wide,
        "mlx_affine_q6_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q6_gemm_f16",
    ),
    (
        "mlx-affine-q6-t32",
        6,
        Shape::Narrow,
        "mlx_affine_q6_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q6_gemm_f16_t32",
    ),
    (
        "mlx-affine-q6-t16",
        6,
        Shape::Micro,
        "mlx_affine_q6_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q6_gemm_f16_t16",
    ),
    (
        "mlx-affine-q6-t1",
        6,
        Shape::Flat,
        "mlx_affine_q6_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q6_gemm_f16_t1",
    ),
    (
        "mlx-affine-q8",
        8,
        Shape::Wide,
        "mlx_affine_q8_gemm_f16_gfx1201_v1.s",
        "mlx_affine_q8_gemm_f16",
    ),
    (
        "mlx-affine-q8-t32",
        8,
        Shape::Narrow,
        "mlx_affine_q8_gemm_f16_t32_gfx1201_v1.s",
        "mlx_affine_q8_gemm_f16_t32",
    ),
    (
        "mlx-affine-q8-t16",
        8,
        Shape::Micro,
        "mlx_affine_q8_gemm_f16_t16_gfx1201_v1.s",
        "mlx_affine_q8_gemm_f16_t16",
    ),
    (
        "mlx-affine-q8-t1",
        8,
        Shape::Flat,
        "mlx_affine_q8_gemm_f16_t1_gfx1201_v1.s",
        "mlx_affine_q8_gemm_f16_t1",
    ),
    (
        "mlx-affine-q4-t1c",
        4,
        Shape::Column,
        "mlx_affine_q4_gemm_f16_t1c_gfx1201_v1.s",
        "mlx_affine_q4_gemm_f16_t1c",
    ),
    (
        "mlx-affine-q8-t1c",
        8,
        Shape::Column,
        "mlx_affine_q8_gemm_f16_t1c_gfx1201_v1.s",
        "mlx_affine_q8_gemm_f16_t1c",
    ),
];

/// The gather: the tool's kernel name, its source file and its emitter module.
pub const GATHER: (&str, &str, &str) = (
    "mlx-affine-gather",
    "mlx_affine_gather_gfx1201_v1.s",
    "mlx_affine_gather",
);

/// **The source of a kernel this family writes, by the tool's name for it**, and its file.
#[must_use]
pub fn source(kernel: &str) -> Option<(String, &'static str)> {
    if kernel == GATHER.0 {
        return Some((write_gather(), GATHER.1));
    }
    PRODUCTS
        .iter()
        .find(|(name, ..)| *name == kernel)
        .map(|(_, bits, shape, file, _)| (write(*bits, *shape), *file))
}

/// The pairs of a contraction step's eight codes each operand register holds, as `(low, high)`:
/// the order the shared activation tile is written in (`0, 2, 1, 3, 4, 6, 5, 7`).
const PAIRS: [(usize, usize); 4] = [(0, 2), (1, 3), (4, 6), (5, 7)];

/// **The product at `bits` and `shape`.**
#[must_use]
pub fn write(bits: u32, shape: Shape) -> String {
    assert!(
        BITS.contains(&bits),
        "{bits} bits is not an MLX affine width"
    );
    let tiles = shape.token_tiles();
    let flat = shape.flat();
    let pipelined = shape.pipelined();
    let waves = shape.waves();
    let width = bits as usize;
    // A lane's codes for one step: eight chunks of `bits` bytes.
    let code_bytes = 8 * width;
    let banks = shape.activation_banks();
    let buffers = if pipelined { 2 } else { 1 };

    // register file: one step's codes, pairs and activations a buffer, then the arithmetic
    let raw = 8;
    let pairs = raw + buffers * code_bytes / 4;
    let activations = pairs + buffers * 8;
    let operand = activations + buffers * 4 * tiles * banks;
    let unpack = operand + 4;
    let partial = unpack + 8;
    let total = partial + 8 * tiles;
    let sums = total + 8 * tiles;
    let exchange = sums + tiles;
    let seed = exchange + 1;
    let neg = seed + 1;
    let ones = neg + 1;
    let wq = ones + 1;
    let wp = wq + 1;
    let xq = wp + 1;
    let rowb = xq + tiles;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let map = Map {
        bits,
        tiles,
        flat,
        banks,
        raw,
        pairs,
        activations,
        operand,
        unpack,
        partial,
        total,
        sums,
        exchange,
        seed,
        neg,
        ones,
        wq,
        wp,
        xq,
    };

    let rows_per_group = shape.rows_per_group();
    let tokens_per_group = 16 * tiles;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    let file = format!("mlx_affine_q{bits}_gemm_f16{}_gfx1201_v1.s", shape.suffix());
    let mut out = Source::new(
        &file,
        &format!(
            "gfx1201 MLX affine {bits}-bit matrix product on half-precision WMMA over the resident affine layout (ADR-0016 amendment of 2026-10-07). The codes enter the matrix instruction as exact integers; at the end of every group the partial product is scaled and the activation sum biased in single precision, so the weights are exactly the file's. The group is an argument."
        ),
    );
    out.comment("s[4:5] out, s[6:7] weights, s[8:9] activations, s10 steps, s11 rows,");
    out.comment("s12/s13 the token groups' shift and mask, s24 the row interleave, s25 the group");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.comment("the row interleave just before the group's shift, so one load takes both");
    out.line(&format!(
        "s_load_dwordx2 s[24:25], s[0:1], {:#x}",
        GROUP_SHIFT_ARGUMENT - 4
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("The step: a header of 32 >> group-shift bytes of pairs, then the codes. A row");
    out.comment("group's steps sit together, so a row is its group's base and its place inside.");
    out.line("s_lshr_b32 s28, 32, s25");
    out.line(&format!("s_add_u32 s29, s28, {}", 16 * width));
    out.line("s_mul_i32 s23, s10, s29");
    out.line("s_lshl_b32 s23, s23, s24");
    out.line("s_lshl_b32 s26, s29, s24");
    out.line("s_lshl_b32 s27, 1, s24");
    out.line("s_add_i32 s27, s27, -1");
    out.comment(
        "sub-blocks of 32 columns a group, less one: a group ends where these bits are clear",
    );
    out.line("s_lshl_b32 s42, 1, s25");
    out.line("s_add_i32 s42, s42, -1");
    out.comment("one tile of sixteen tokens: steps * 128 columns * 16 tokens * 2 bytes");
    out.line("s_lshl_b32 s20, s10, 12");
    out.comment("the codes of every step begin past its header");
    out.line("s_add_u32 s30, s6, s28");
    out.line("s_addc_u32 s31, s7, 0");
    out.comment("the pair sub-block j reads: 8 * (j >> group-shift) into the step");
    for block in 0..4_u32 {
        out.line(&format!("s_lshr_b32 s22, {block}, s25"));
        out.line("s_lshl_b32 s22, s22, 3");
        out.line(&format!("s_add_u32 s{}, s6, s22", 32 + 2 * block));
        out.line(&format!("s_addc_u32 s{}, s7, 0", 33 + 2 * block));
    }
    match bits {
        8 => out.line("s_mov_b32 s22, 0x00ff00ff"),
        2 => out.line("s_mov_b32 s22, 0x00030003"),
        _ => {}
    }
    out.comment("the selectors that hand each lane its partner in the other half of the wave");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", waves - 1));
    out.line(&format!("v_lshlrev_b32 v{rowb}, 4, v{tmp}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (waves - 1).ilog2() + 1
    ));
    out.line(&format!(
        "v_mul_u32_u24 v{tbase}, {tokens_per_group}, v{tbase}"
    ));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.line(&format!("v_mov_b32 v{seed}, 0x64006400"));
    out.line(&format!("v_mov_b32 v{neg}, 0xe400e400"));
    out.line(&format!("v_mov_b32 v{ones}, 0x3c003c00"));
    // A row's step zero: its group of rows times the group's stride, and its place in the group.
    let row_offset = |out: &mut Source, row: usize, into: usize| {
        out.line(&format!("v_lshrrev_b32 v{}, s24, v{row}", tmp + 1));
        out.line(&format!("v_mul_lo_u32 v{into}, s23, v{}", tmp + 1));
        out.line(&format!("v_and_b32 v{}, s27, v{row}", tmp + 1));
        out.line(&format!("v_mul_lo_u32 v{0}, s29, v{0}", tmp + 1));
        out.line(&format!("v_add_u32 v{into}, v{into}, v{}", tmp + 1));
    };
    out.comment("this lane's row, and where its half of every contraction step begins");
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    row_offset(&mut out, tmp, wq);
    out.line(&format!("v_mul_u32_u24 v{}, {code_bytes}, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{wq}, v{wq}, v{}", tmp + 1));
    out.comment("the row whose pair this lane holds for the others: (lane + 8 * half) mod 16");
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v4"));
    out.line(&format!("v_add_u32 v{tmp}, v3, v{tmp}"));
    out.line(&format!("v_and_b32 v{tmp}, 15, v{tmp}"));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v{tmp}"));
    row_offset(&mut out, tmp, wp);
    if flat {
        out.comment("One token, held once: the lane term is the half of the contraction step it");
        out.comment("carries, and every column of the tile reads it.");
        out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
    } else {
        out.comment("The activation tile is lane-major: the sixteen bytes a lane reads for one");
        out.comment("contraction step sit at sixteen times the lane in a 512-byte tile.");
        if shape == Shape::Column {
            out.comment("Token zero's: every lane of a half reads lane 16 * half's bytes.");
            out.line(&format!("v_lshlrev_b32 v{}, 8, v4", tmp + 2));
        } else {
            out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        }
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..tiles {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{0}, v{1}", xq + tile, tmp + 2));
        }
    }
    for index in 0..8 * tiles {
        out.line(&format!("v_mov_b32 v{}, 0", total + index));
    }
    out.line("s_mov_b32 s21, 0");
    if pipelined {
        out.comment("**The step's loads are issued a step ahead.** A step is one round of loads");
        out.comment("and one wait; with the next step's loads in flight while this one is spent,");
        out.comment("the wait is for loads issued a whole step earlier.");
        let issued = map.issue_step(&mut out, 0);
        for phase in 0..2 {
            let (current, next) = (phase, 1 - phase);
            out.label(&format!(".Lphase{phase}"));
            out.line("s_add_u32 s44, s21, 1");
            out.line("s_cmp_lt_u32 s44, s10");
            out.line(&format!("s_cbranch_scc0 .Llast{phase}"));
            map.issue_step(&mut out, next);
            out.line(&format!("s_waitcnt vmcnt({issued})"));
            out.line(&format!("s_branch .Lready{phase}"));
            out.label(&format!(".Llast{phase}"));
            out.line("s_waitcnt vmcnt(0)");
            out.label(&format!(".Lready{phase}"));
            map.compute(&mut out, current, phase);
            out.line("s_add_u32 s21, s21, 1");
            out.line("s_cmp_lt_u32 s21, s10");
            out.line(&format!(
                "s_cbranch_scc{} {}",
                if phase == 0 { 0 } else { 1 },
                if phase == 0 { ".Ldone" } else { ".Lphase0" }
            ));
        }
        out.label(".Ldone");
    } else {
        out.label(".Lstep");
        map.issue_codes(&mut out, 0);
        map.compute(&mut out, 0, 0);
        map.advance(&mut out);
        out.line("s_add_u32 s21, s21, 1");
        out.line("s_cmp_lt_u32 s21, s10");
        out.line("s_cbranch_scc1 .Lstep");
    }
    out.comment("the result, token major");
    if shape.one_token() {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written.",
        );
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for tile in 0..tiles {
        let source = total + 8 * tile;
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
        out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
        out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
            source + 3
        ));
        out.line(&format!(
            "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
            source + 4,
            source + 7
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// Where a product keeps what: the registers the step's loads land in and the arithmetic's.
struct Map {
    bits: u32,
    tiles: usize,
    flat: bool,
    banks: usize,
    raw: usize,
    pairs: usize,
    activations: usize,
    operand: usize,
    unpack: usize,
    partial: usize,
    total: usize,
    sums: usize,
    exchange: usize,
    seed: usize,
    neg: usize,
    ones: usize,
    wq: usize,
    wp: usize,
    xq: usize,
}

impl Map {
    fn code_dwords(&self) -> usize {
        2 * self.bits as usize
    }

    fn activation(&self, buffer: usize, bank: usize, tile: usize) -> usize {
        self.activations + 4 * (buffer * self.tiles * self.banks + bank * self.tiles + tile)
    }

    /// The single token is read once: every activation offset is a sixteenth of the tiled one.
    fn act(&self, bytes: usize) -> usize {
        if self.flat { bytes / 16 } else { bytes }
    }

    /// This lane's codes for a whole step and the four pairs of its partner row, into `buffer`;
    /// answers the loads issued.
    fn issue_codes(&self, out: &mut Source, buffer: usize) -> usize {
        let code_bytes = 4 * self.code_dwords();
        let first = self.raw + buffer * self.code_dwords();
        let (mut at, mut issued) = (0, 0);
        while at < code_bytes {
            let registers = if code_bytes - at >= 16 { 4 } else { 2 };
            let form = if registers == 4 { "dwordx4" } else { "dwordx2" };
            out.line(&format!(
                "global_load_{form} v[{}:{}], v{}, s[30:31] offset:{at}",
                first + at / 4,
                first + at / 4 + registers - 1,
                self.wq
            ));
            at += 4 * registers;
            issued += 1;
        }
        for block in 0..4 {
            let pair = self.pairs + 8 * buffer + 2 * block;
            out.line(&format!(
                "global_load_dwordx2 v[{pair}:{}], v{}, s[{}:{}]",
                pair + 1,
                self.wp,
                32 + 2 * block,
                33 + 2 * block
            ));
            issued += 1;
        }
        issued
    }

    /// `count` contraction steps' activations from `first` on, into `buffer`; answers the loads.
    fn issue_activations(
        &self,
        out: &mut Source,
        buffer: usize,
        first: usize,
        count: usize,
    ) -> usize {
        for bank in 0..count {
            for tile in 0..self.tiles {
                let register = self.activation(buffer, bank, tile);
                out.line(&format!(
                    "global_load_dwordx4 v[{register}:{}], v{}, s[8:9] offset:{}",
                    register + 3,
                    self.xq + tile,
                    self.act((first + bank) * 512)
                ));
            }
        }
        count * self.tiles
    }

    /// Every pointer moved on by one step.
    fn advance(&self, out: &mut Source) {
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", self.wq));
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", self.wp));
        for tile in 0..self.tiles {
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                self.xq + tile,
                self.act(K_STEPS * 512)
            ));
        }
    }

    /// A whole step's loads into `buffer`, and the pointers moved past it; answers the loads.
    fn issue_step(&self, out: &mut Source, buffer: usize) -> usize {
        let issued =
            self.issue_codes(out, buffer) + self.issue_activations(out, buffer, 0, K_STEPS);
        self.advance(out);
        issued
    }

    /// **One step's eight contraction steps out of `buffer`.** The partial product and the
    /// activation sum restart where a group starts and are spent where it ends: at group 32 every
    /// sub-block, at 64 every second one, at 128 once a step. Both are uniform branches on the
    /// group's shift.
    fn compute(&self, out: &mut Source, buffer: usize, phase: usize) {
        for step in 0..K_STEPS {
            let (block, first) = (step / 2, step % 2 == 0);
            let bank = if self.banks == K_STEPS {
                step
            } else {
                if step % self.banks == 0 {
                    self.issue_activations(out, buffer, step, self.banks);
                    out.line("s_waitcnt vmcnt(0)");
                }
                step % self.banks
            };
            unpack_step(
                out,
                self.bits,
                step,
                self.raw + buffer * self.code_dwords(),
                self.unpack,
                self.operand,
                self.seed,
            );
            out.comment("the codes are exact halves once the seed's 1024 is taken away");
            for register in 0..4 {
                out.line(&format!(
                    "v_pk_add_f16 v{0}, v{0}, v{1}",
                    self.operand + register,
                    self.neg
                ));
            }
            if first && block > 0 {
                out.comment(&format!(
                    "does sub-block {block} start a group, or carry the one before it?"
                ));
                out.line(&format!("s_and_b32 s43, {block}, s42"));
                out.line("s_cmp_eq_u32 s43, 0");
                out.line(&format!("s_cbranch_scc0 .Lcarry{phase}_{block}"));
                self.products(out, buffer, bank, true);
                out.line(&format!("s_branch .Ljoin{phase}_{block}"));
                out.label(&format!(".Lcarry{phase}_{block}"));
                self.products(out, buffer, bank, false);
                out.label(&format!(".Ljoin{phase}_{block}"));
            } else {
                self.products(out, buffer, bank, first);
            }
            if !first {
                if block < 3 {
                    out.comment(&format!("does a group end with sub-block {block}?"));
                    out.line(&format!("s_and_b32 s43, {}, s42", block + 1));
                    out.line("s_cmp_eq_u32 s43, 0");
                    out.line(&format!("s_cbranch_scc0 .Lkeep{phase}_{block}"));
                }
                self.epilogue(out, buffer, block);
                if block < 3 {
                    out.label(&format!(".Lkeep{phase}_{block}"));
                }
            }
        }
    }

    /// The activation sums and the matrix instructions of one contraction step: from zero when
    /// a group starts, carried otherwise.
    fn products(&self, out: &mut Source, buffer: usize, bank: usize, restart: bool) {
        out.comment("this half of the token's activations, summed for the bias");
        for tile in 0..self.tiles {
            for register in 0..4 {
                let carried = if restart && register == 0 {
                    "0".to_owned()
                } else {
                    format!("v{}", self.sums + tile)
                };
                out.line(&format!(
                    "v_dot2_f32_f16 v{}, v{}, v{}, {carried}",
                    self.sums + tile,
                    self.activation(buffer, bank, tile) + register,
                    self.ones
                ));
            }
        }
        for tile in 0..self.tiles {
            let target = self.partial + 8 * tile;
            let carried = if restart {
                "0".to_owned()
            } else {
                format!("v[{target}:{}]", target + 7)
            };
            let activation = self.activation(buffer, bank, tile);
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{activation}:{}], {carried}",
                target + 7,
                self.operand,
                self.operand + 3,
                activation + 3
            ));
        }
    }

    /// The end of a group: the token's whole sum, then `s * P + b * X` for every row, the pair of
    /// row `8 * half + i` read from lane `i` of the sixteen-lane row.
    fn epilogue(&self, out: &mut Source, buffer: usize, block: usize) {
        out.comment(&format!(
            "the group's end at sub-block {block}: the token's sum, then s * P + b * X"
        ));
        let pair = self.pairs + 8 * buffer + 2 * block;
        for tile in 0..self.tiles {
            out.line(&format!(
                "v_permlanex16_b32 v{}, v{}, s40, s41",
                self.exchange,
                self.sums + tile
            ));
            out.line(&format!(
                "v_add_f32 v{0}, v{0}, v{1}",
                self.sums + tile,
                self.exchange
            ));
        }
        for tile in 0..self.tiles {
            for row in 0..8 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{pair}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    self.partial + 8 * tile + row
                ));
            }
            for row in 0..8 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    pair + 1,
                    self.sums + tile
                ));
            }
        }
    }
}

/// **One contraction step's eight codes into the four operand registers**, each half `1024 + q`:
/// the chunk is the lane's `step`-th run of `bits` bytes, and `raw` holds the lane's whole run for
/// the step. Eight and four bits are whole bytes and nibbles and two bits a sixteen-bit field, so
/// each has a masking form; three, five and six bits extract each code at its own bit, across a
/// word boundary where it straddles one.
fn unpack_step(
    out: &mut Source,
    bits: u32,
    step: usize,
    raw: usize,
    unpack: usize,
    operand: usize,
    seed: usize,
) {
    let width = bits as usize;
    match bits {
        8 => {
            out.comment("bytes zero and two of a word under one mask, then one and three");
            for (half, word) in [raw + 2 * step, raw + 2 * step + 1].into_iter().enumerate() {
                out.line(&format!(
                    "v_and_or_b32 v{}, v{word}, s22, v{seed}",
                    operand + 2 * half
                ));
                out.line(&format!("v_lshrrev_b32 v{}, 8, v{word}", unpack + half));
                out.line(&format!(
                    "v_and_or_b32 v{}, v{}, s22, v{seed}",
                    operand + 2 * half + 1,
                    unpack + half
                ));
            }
        }
        4 => {
            out.comment("the even codes are the low nibbles, the odd ones the high: each byte of");
            out.comment(
                "those two words is a code, placed under the seed's exponent by a byte select",
            );
            let word = raw + step;
            out.line(&format!("v_and_b32 v{unpack}, 0x0f0f0f0f, v{word}"));
            out.line(&format!("v_lshrrev_b32 v{}, 4, v{word}", unpack + 1));
            out.line(&format!("v_and_b32 v{0}, 0x0f0f0f0f, v{0}", unpack + 1));
            for (register, (source, selector)) in [
                (unpack, "0x05010500"),
                (unpack + 1, "0x05010500"),
                (unpack, "0x05030502"),
                (unpack + 1, "0x05030502"),
            ]
            .into_iter()
            .enumerate()
            {
                out.line(&format!(
                    "v_perm_b32 v{}, v{seed}, v{source}, {selector}",
                    operand + register
                ));
            }
        }
        2 => {
            out.comment(
                "the sixteen-bit chunk and its copy twelve bits up: codes k and k + 2 then",
            );
            out.comment("sit sixteen bits apart, under one mask at shifts 0, 2, 8 and 10");
            let word = raw + step / 2;
            if step.is_multiple_of(2) {
                out.line(&format!("v_and_b32 v{unpack}, 0xffff, v{word}"));
            } else {
                out.line(&format!("v_lshrrev_b32 v{unpack}, 16, v{word}"));
            }
            out.line(&format!("v_lshl_or_b32 v{0}, v{0}, 12, v{0}", unpack));
            for (register, shift) in [0, 2, 8, 10].into_iter().enumerate() {
                let source = if shift == 0 {
                    unpack
                } else {
                    out.line(&format!(
                        "v_lshrrev_b32 v{}, {shift}, v{unpack}",
                        unpack + register
                    ));
                    unpack + register
                };
                out.line(&format!(
                    "v_and_or_b32 v{}, v{source}, s22, v{seed}",
                    operand + register
                ));
            }
        }
        _ => {
            out.comment("each code at its own bit of the lane's run, across a word where it must");
            let mask = (1_u32 << bits) - 1;
            for code in 0..8 {
                let bit = 8 * step * width + code * width;
                let (word, shift) = (raw + bit / 32, bit % 32);
                if shift + width <= 32 {
                    out.line(&format!(
                        "v_bfe_u32 v{}, v{word}, {shift}, {bits}",
                        unpack + code
                    ));
                } else {
                    out.line(&format!(
                        "v_alignbit_b32 v{}, v{}, v{word}, {shift}",
                        unpack + code,
                        word + 1
                    ));
                    out.line(&format!("v_and_b32 v{0}, {mask}, v{0}", unpack + code));
                }
            }
            for (register, (low, high)) in PAIRS.into_iter().enumerate() {
                out.line(&format!(
                    "v_lshl_or_b32 v{}, v{}, 16, v{}",
                    operand + register,
                    unpack + high,
                    unpack + low
                ));
                out.line(&format!("v_or_b32 v{0}, v{seed}, v{0}", operand + register));
            }
        }
    }
}

/// **The embedding gather**: one workgroup a token, one thread a column of a step, each value
/// `fma(s, q, b)` in single precision — the transcoder's reading and the reference's value, with
/// one rounding. The width and the group are arguments, so one program reads every table.
#[must_use]
pub fn write_gather() -> String {
    let mut out = Source::new(
        GATHER.1,
        "gfx1201 embedding gather over an MLX affine resident table (ADR-0016 amendment of 2026-10-07): one workgroup a token, one thread a column of each 128-column step, each value fma(s, q, b) in single precision. The bits a code and the group are arguments.",
    );
    out.comment("s[4:5] hidden state out, s[6:7] table, s[8:9] token ids, s10 steps a row,");
    out.comment("s11 bits a code, s12 the group's shift");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this workgroup's token");
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_lshl_b32 s14, s13, 2");
    out.line("v_mov_b32 v1, s14");
    out.line("global_load_dword v2, v1, s[8:9]");
    out.comment("the step: a header of 32 >> group-shift bytes, then 16 * bits of codes");
    out.line("s_lshr_b32 s15, 32, s12");
    out.line("s_lshl_b32 s16, s11, 4");
    out.line("s_add_u32 s16, s15, s16");
    out.line("s_lshl_b32 s17, s16, 5");
    out.line("s_mul_i32 s24, s10, s17");
    out.comment("where the token's row of the hidden state begins: steps * 128 * 4 bytes in");
    out.line("s_lshl_b32 s19, s10, 9");
    out.line("s_mul_i32 s19, s13, s19");
    out.line("v_lshlrev_b32 v3, 2, v0");
    out.line("v_add_u32 v3, s19, v3");
    out.comment("this thread's column: chunk c = column / 8, stored at (c mod 2) * 8 + c / 2 runs");
    out.comment("of `bits` bytes into the codes, and code column mod 8 inside its run");
    out.line("v_lshrrev_b32 v4, 3, v0");
    out.line("v_and_b32 v5, 1, v4");
    out.line("v_lshrrev_b32 v6, 1, v4");
    out.line("v_and_b32 v7, 7, v0");
    out.line("v_lshlrev_b32 v8, 3, v5");
    out.line("v_add_u32 v8, v8, v6");
    out.line("v_lshlrev_b32 v8, 3, v8");
    out.line("v_add_u32 v8, v8, v7");
    out.line("v_mul_lo_u32 v8, s11, v8");
    out.line("s_lshl_b32 s20, s15, 3");
    out.line("v_add_u32 v8, s20, v8");
    out.comment("the word that holds the code's first bit, and the next one only when the code");
    out.comment("crosses into it, so nothing past the code's own bytes is read");
    out.line("v_lshrrev_b32 v9, 5, v8");
    out.line("v_lshlrev_b32 v9, 2, v9");
    out.line("v_and_b32 v10, 31, v8");
    out.line("v_add_u32 v11, s11, v10");
    out.line("v_cmp_lt_u32 vcc_lo, 32, v11");
    out.line("v_mov_b32 v12, 4");
    out.line("v_cndmask_b32 v12, 0, v12, vcc_lo");
    out.line("v_add_u32 v12, v9, v12");
    out.line("s_lshl_b32 s21, 1, s11");
    out.line("s_add_i32 s21, s21, -1");
    out.comment("the column's pair: 8 * (column >> (5 + group-shift)) into the step");
    out.line("s_add_u32 s22, s12, 5");
    out.line("v_lshrrev_b32 v13, s22, v0");
    out.line("v_lshlrev_b32 v13, 3, v13");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the token's row: its group of thirty-two, then its place in the group");
    out.line("v_lshrrev_b32 v14, 5, v2");
    out.line("v_mul_lo_u32 v14, s24, v14");
    out.line("v_and_b32 v15, 31, v2");
    out.line("v_mul_lo_u32 v15, s16, v15");
    out.line("v_add_u32 v14, v14, v15");
    out.line("v_add_u32 v16, v14, v9");
    out.line("v_add_u32 v17, v14, v12");
    out.line("v_add_u32 v18, v14, v13");
    out.line("s_mov_b32 s23, 0");
    out.label(".Lstep");
    out.line("global_load_dword v19, v16, s[6:7]");
    out.line("global_load_dword v20, v17, s[6:7]");
    out.line("global_load_dwordx2 v[21:22], v18, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_alignbit_b32 v23, v20, v19, v10");
    out.line("v_and_b32 v23, s21, v23");
    out.line("v_cvt_f32_u32 v23, v23");
    out.comment("s * q + b with one rounding, which is the reference's value");
    out.line("v_fma_f32 v23, v21, v23, v22");
    out.line("global_store_dword v3, v23, s[4:5]");
    out.line("v_add_u32 v16, s17, v16");
    out.line("v_add_u32 v17, s17, v17");
    out.line("v_add_u32 v18, s17, v18");
    out.line("v_add_u32 v3, 0x200, v3");
    out.line("s_add_u32 s23, s23, 1");
    out.line("s_cmp_lt_u32 s23, s10");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{GATHER_THREADS, PAIRS, PRODUCTS, Shape, write, write_gather};
    use crate::kernels::lane::{Lane, Mode, f64_to_f16};
    use crate::kernels::wave::Grid;
    use tenta_execution_artifact::{
        AffineResident, AffineScaleEncoding, AffineSource, write_affine_resident,
    };
    use tenta_reference::mlx::{Affine, dequantize, unpack_row};
    use tenta_reference::safetensors::{StoredType, widen};

    /// An MLX weight as a file holds it: its words, scales and biases, and the scales and biases
    /// as the reference widens them.
    struct Stored {
        words: Vec<u8>,
        scales: Vec<u8>,
        biases: Vec<u8>,
        encoding: AffineScaleEncoding,
    }

    impl Stored {
        fn stored_type(&self) -> StoredType {
            match self.encoding {
                AffineScaleEncoding::F16 => StoredType::F16,
                AffineScaleEncoding::Bf16 => StoredType::Bf16,
                AffineScaleEncoding::F32 => StoredType::F32,
            }
        }

        fn words(&self) -> Vec<u32> {
            self.words
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| u32::from_le_bytes([word[0], word[1], word[2], word[3]]))
                .collect()
        }
    }

    fn noise(length: usize, seed: u32) -> Vec<u8> {
        let mut state = seed.wrapping_mul(0x9e37_79b9) | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            })
            .collect()
    }

    /// Random codes — every value, the all-ones code among them — and finite random scales and
    /// biases of `encoding`.
    fn stored(
        bits: u32,
        group: usize,
        encoding: AffineScaleEncoding,
        rows: usize,
        columns: usize,
        seed: u32,
    ) -> Stored {
        let mut words = noise(rows * columns * bits as usize / 8, seed);
        words[..8].fill(0xff);
        let width = if encoding == AffineScaleEncoding::F32 {
            4
        } else {
            2
        };
        let stored_type = match encoding {
            AffineScaleEncoding::F16 => StoredType::F16,
            AffineScaleEncoding::Bf16 => StoredType::Bf16,
            AffineScaleEncoding::F32 => StoredType::F32,
        };
        let pairs = |seed: u32| {
            let mut bytes = noise(rows * columns / group * width, seed);
            for value in bytes.chunks_mut(width) {
                if !widen(stored_type, value)[0].is_finite() {
                    value[width - 1] &= 0xbf;
                }
            }
            bytes
        };
        Stored {
            words,
            scales: pairs(seed + 1),
            biases: pairs(seed + 2),
            encoding,
        }
    }

    fn resident(stored: &Stored, layout: AffineResident, rows: usize, columns: usize) -> Vec<u8> {
        let mut bytes = vec![0_u8; layout.tensor_bytes(rows, columns).expect("a layout")];
        write_affine_resident(
            &AffineSource {
                layout,
                rows,
                columns,
                words: &stored.words,
                scales: &stored.scales,
                biases: &stored.biases,
                encoding: stored.encoding,
            },
            &mut bytes,
        )
        .expect("an MLX weight");
        bytes
    }

    fn put(memory: &mut [u8], at: usize, value: u64, bytes: usize) {
        memory[at..at + bytes].copy_from_slice(&value.to_le_bytes()[..bytes]);
    }

    /// **Every product reads each code and each pair where the reference does** (TF-P02-079).
    ///
    /// Each of the twenty-four emitted programs is run on the CPU by the lane interpreter in its
    /// uniform mode — every instruction it can read, every branch on `scc` followed — at groups
    /// 32, 64 and 128 and in turn F16, BF16 and F32 scales, over a weight the transcoder made
    /// resident from random codes — every value of the width, the all-ones code among them — and
    /// random finite scales and biases: two steps of 128 columns, two row groups of the product.
    /// Its address arithmetic runs for real, from the argument block, through the step loop, so
    /// the row interleave, the step's header, the half-split chunks, the rotated row whose pair a
    /// lane holds, the pair a sub-block reads, the step a pipelined product loads ahead and the
    /// epilogues the group calls for are all in what is compared. For every lane of the second
    /// workgroup's last wave and two lanes of the first:
    ///
    /// - before each matrix instruction, the four operand registers must hold, as exact halves,
    ///   the codes `tenta_reference::mlx::unpack_row` reads for the lane's row at the columns the
    ///   lane carries — `128 · step + 16 c + 8 · half` plus `(0, 2), (1, 3), (4, 6), (5, 7)` —
    ///   for the eight contraction steps of each step in order, and every token tile alike;
    /// - the epilogues run exactly where groups end — four a step at group 32, two at 64, one at
    ///   128 — and before each `v_fmac_f32_dpp` its broadcast source is, in this lane, the scale
    ///   (eight a token tile) and then the bias (eight more) the reference widens for the row
    ///   `(lane + 8 · half) mod 16` of the tile at the group that ends; its `row_share` is the
    ///   accumulator register it adds into, so lane `i` of a sixteen-lane row is the one every
    ///   lane of that row reads for row `8 · half + i`.
    ///
    /// Mutation caught: the half-split order read as MLX's own, a code taken from its neighbour's
    /// bits or across the wrong word, the pair of the lane's own row instead of the rotated one,
    /// the pair of sub-block `j` where `j >> shift` belongs, a step header of the wrong size, a
    /// group ended a sub-block early, the next step prefetched from the wrong place, or a
    /// `row_share` off by one register.
    #[test]
    fn every_product_reads_each_code_and_pair_where_the_reference_does() {
        let encodings = [
            AffineScaleEncoding::F16,
            AffineScaleEncoding::Bf16,
            AffineScaleEncoding::F32,
        ];
        for (kernel, bits, shape, _, _) in PRODUCTS {
            let program = write(bits, shape);
            for (index, group) in [32_usize, 64, 128].into_iter().enumerate() {
                let encoding = encodings[(index + bits as usize) % 3];
                let layout = AffineResident::new(bits, group).expect("a setting");
                let (rows, columns, steps) = (2 * shape.rows_per_group(), 256_usize, 2_usize);
                let weight = stored(
                    bits,
                    group,
                    encoding,
                    rows,
                    columns,
                    bits * 7 + index as u32,
                );
                let plane = resident(&weight, layout, rows, columns);
                let words = weight.words();
                let scales = widen(weight.stored_type(), &weight.scales);
                let biases = widen(weight.stored_type(), &weight.biases);
                let row_words = columns * bits as usize / 32;
                let (kernarg, weights_at) = (0x100_usize, 0x1000_usize);
                let activations_at = (weights_at + plane.len()).next_multiple_of(0x1000);
                let mut memory =
                    vec![0_u8; activations_at + shape.token_tiles() * columns * 32 + 0x1000];
                memory[weights_at..weights_at + plane.len()].copy_from_slice(&plane);
                put(&mut memory, kernarg, 0x80, 8);
                put(&mut memory, kernarg + 8, weights_at as u64, 8);
                put(&mut memory, kernarg + 16, activations_at as u64, 8);
                put(&mut memory, kernarg + 24, steps as u64, 4);
                put(&mut memory, kernarg + 28, rows as u64, 4);
                put(&mut memory, kernarg + 120, 5, 4);
                put(
                    &mut memory,
                    kernarg + 124,
                    u64::from(layout.group_shift()),
                    4,
                );
                let waves = shape.waves();
                let mut lanes: Vec<(u32, usize, usize)> =
                    (0..32).map(|lane| (1, waves - 1, lane)).collect();
                lanes.extend([(0, 0, 0), (0, 0, 17)]);
                let tiles = shape.token_tiles();
                let per_step = 4 / (group / 32);
                for (workgroup, wave, lane) in lanes {
                    let half = lane / 16;
                    let base = workgroup as usize * shape.rows_per_group() + 16 * wave;
                    let row = base + lane % 16;
                    let rotated = base + (lane % 16 + 8 * half) % 16;
                    let mut runner = Lane::new(std::mem::take(&mut memory));
                    runner.s[0] = kernarg as u32;
                    runner.v[0] = (32 * wave + lane) as u32;
                    runner.ttmp9 = workgroup;
                    let mut operands: Vec<u32> = Vec::new();
                    let mut broadcasts: Vec<(u32, usize, usize)> = Vec::new();
                    runner.run(&program, Mode::Uniform, &mut |line, state| {
                        let words: Vec<&str> = line
                            .split([' ', ','])
                            .filter(|word| !word.is_empty())
                            .collect();
                        let first = |operand: &str| -> usize {
                            operand
                                .trim_start_matches("v[")
                                .trim_start_matches('v')
                                .split(':')
                                .next()
                                .and_then(|index| index.parse().ok())
                                .expect("a register")
                        };
                        match words.first() {
                            Some(&"v_wmma_f32_16x16x16_f16") => {
                                let at = first(words[2]);
                                operands.extend((at..at + 4).map(|register| state.v[register]));
                            }
                            Some(&"v_fmac_f32_dpp") => {
                                let share = words
                                    .iter()
                                    .find_map(|word| word.strip_prefix("row_share:"))
                                    .and_then(|index| index.parse().ok())
                                    .expect("a row share");
                                broadcasts.push((state.v[first(words[2])], share, first(words[1])));
                            }
                            _ => {}
                        }
                    });
                    memory = runner.memory;
                    assert_eq!(
                        operands.len(),
                        steps * 8 * 4 * tiles,
                        "{kernel}: eight contraction steps a step, every token tile"
                    );
                    let codes = unpack_row(
                        &words[row * row_words..(row + 1) * row_words],
                        bits,
                        columns,
                    );
                    for contraction in 0..steps * 8 {
                        // every token tile of a contraction step multiplies the same operand
                        let at = 4 * tiles * contraction;
                        let operand = &operands[at..at + 4];
                        for tile in 1..tiles {
                            assert_eq!(&operands[at + 4 * tile..at + 4 * tile + 4], operand);
                        }
                        for (register, (low, high)) in PAIRS.into_iter().enumerate() {
                            for (shift, slot) in [(0, low), (16, high)] {
                                let column = 16 * contraction + 8 * half + slot;
                                let expected = f64_to_f16(f64::from(codes[column]));
                                assert_eq!(
                                    (operand[register] >> shift) & 0xffff,
                                    u32::from(expected),
                                    "{kernel} group {group}: row {row}, contraction step \
                                     {contraction}, register {register}, column {column}"
                                );
                            }
                        }
                    }
                    assert_eq!(
                        broadcasts.len(),
                        steps * per_step * tiles * 16,
                        "{kernel} group {group}: an epilogue where each group ends"
                    );
                    let groups = columns / group;
                    let mut first_accumulator = usize::MAX;
                    for (at, (value, share, accumulator)) in broadcasts.iter().enumerate() {
                        let (ended, within) = (at / (16 * tiles), at % 16);
                        first_accumulator = first_accumulator.min(*accumulator);
                        let pair = rotated * groups + ended;
                        let expected = if within < 8 {
                            scales[pair]
                        } else {
                            biases[pair]
                        };
                        assert_eq!(
                            *value,
                            expected.to_bits(),
                            "{kernel} group {group}: lane {lane}, group {ended}, broadcast \
                             {within}"
                        );
                        assert_eq!(*share, within % 8, "{kernel}: the row a broadcast serves");
                        assert_eq!(
                            (*accumulator - first_accumulator) % 8,
                            *share,
                            "{kernel}: register i of a token tile is row 8 * half + i"
                        );
                    }
                }
            }
        }
    }

    /// **The gather answers every row the reference dequantizes, bit for bit** (TF-P02-079).
    ///
    /// The emitted gather is run whole by the wave interpreter, its four waves a workgroup and one
    /// workgroup a token, over tables the transcoder made resident from random codes and random
    /// finite scales and biases: every width, groups 32, 64 and 128, F16, BF16 and F32. A table
    /// has seventy rows of 384 columns — three steps, three groups of the interleave, the last
    /// short — and the tokens are the first rows of each group, a middle row and the last. Every
    /// output word must be `tenta_reference::mlx::dequantize`'s value for that row and column:
    /// `fma(s, q, b)`, one rounding, and the subnormal scales among the F16 ones included.
    ///
    /// Mutation caught: a code read from the word before the one it starts in, the second word
    /// read when the code does not cross into it (or not read when it does), the pair of the wrong
    /// group, the product rounded before the bias is added, or a step walked by one row's step
    /// instead of a group's.
    #[test]
    fn the_gather_answers_the_reference_bit_for_bit() {
        let program = write_gather();
        let (rows, columns) = (70_usize, 384_usize);
        let tokens = [0_u32, 1, 31, 32, 33, 50, 64, 69];
        for bits in [2_u32, 3, 4, 5, 6, 8] {
            for group in [32_usize, 64, 128] {
                for encoding in [
                    AffineScaleEncoding::F16,
                    AffineScaleEncoding::Bf16,
                    AffineScaleEncoding::F32,
                ] {
                    let layout = AffineResident::new(bits, group).expect("a setting");
                    let weight = stored(bits, group, encoding, rows, columns, bits * 31);
                    let table = resident(&weight, layout, rows, columns);
                    let expected = dequantize(
                        &weight.words(),
                        &widen(weight.stored_type(), &weight.scales),
                        &widen(weight.stored_type(), &weight.biases),
                        Affine::new(bits, group).expect("the reference's setting"),
                        rows,
                        columns,
                    )
                    .expect("the reference's values");
                    let (kernarg, out, ids, table_at) =
                        (0x100_usize, 0x1000_usize, 0x10_0000_usize, 0x11_0000_usize);
                    let mut memory = vec![0_u8; table_at + table.len() + 0x1000];
                    memory[table_at..table_at + table.len()].copy_from_slice(&table);
                    for (index, token) in tokens.iter().enumerate() {
                        put(&mut memory, ids + 4 * index, u64::from(*token), 4);
                    }
                    put(&mut memory, kernarg, out as u64, 8);
                    put(&mut memory, kernarg + 8, table_at as u64, 8);
                    put(&mut memory, kernarg + 16, ids as u64, 8);
                    put(&mut memory, kernarg + 24, (columns / 128) as u64, 4);
                    put(&mut memory, kernarg + 28, u64::from(bits), 4);
                    put(
                        &mut memory,
                        kernarg + 32,
                        u64::from(layout.group_shift()),
                        4,
                    );
                    let mut grid = Grid::new(memory);
                    grid.dispatch(
                        &program,
                        GATHER_THREADS,
                        tokens.len() as u32,
                        kernarg as u64,
                    );
                    for (index, token) in tokens.iter().enumerate() {
                        for column in 0..columns {
                            let at = out + 4 * (index * columns + column);
                            let got = u32::from_le_bytes(
                                grid.memory[at..at + 4].try_into().expect("a word"),
                            );
                            let want = expected[*token as usize * columns + column];
                            assert_eq!(
                                got,
                                want.to_bits(),
                                "{bits} bits, group {group}, {encoding:?}: token {token}, column \
                                 {column}: {} against {want}",
                                f32::from_bits(got)
                            );
                        }
                    }
                }
            }
        }
    }

    /// The family's own list names each width at each shape once, with the shape's geometry.
    #[test]
    fn the_family_is_every_width_at_every_shape() {
        for bits in super::BITS {
            for shape in [Shape::Wide, Shape::Narrow, Shape::Micro, Shape::Flat] {
                let listed = PRODUCTS
                    .iter()
                    .filter(|(_, width, form, ..)| *width == bits && *form == shape)
                    .count();
                assert_eq!(listed, 1, "{bits} bits at {shape:?}");
            }
            let columns = PRODUCTS
                .iter()
                .filter(|(_, width, form, ..)| *width == bits && *form == Shape::Column)
                .count();
            assert_eq!(
                columns,
                usize::from(matches!(bits, 4 | 8)),
                "{bits} bits' column"
            );
        }
        assert_eq!(Shape::Column.rows_per_group(), 32);
        assert_eq!(Shape::Wide.rows_per_group(), 128);
        assert_eq!(Shape::Micro.rows_per_group(), 32);
        assert_eq!(Shape::Narrow.rows_per_group(), 32);
        assert_eq!(Shape::Flat.rows_per_group(), 32);
        assert_eq!(16 * Shape::Wide.token_tiles(), 128);
    }
}
