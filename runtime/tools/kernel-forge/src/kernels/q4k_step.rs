// =============================================================================
// File: q4k_step.rs
// Description: The Q4_K step product on half-precision WMMA for VoxCPM2's Q4_K release: the nibble codes enter the matrix instruction as exact integers, a sub-block of thirty-two values at a time, and each sub-block's partial product is scaled by d * sc and its activation sum biased by -dmin * m in single precision, so the weights are exactly the registry's.
// Example: kernel-forge q4k-step-t16 backends/amd/asm/q4k_step_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

//! **Why not `gemm_q4`.** The `Q4_K` product the mixed engine runs folds `half(d · sc)` and `half(−dmin · m)` into
//! a half-precision operand, so a weight is rounded twice before it meets the activation. VoxCPM2's `Q4_K` release
//! misses its read-back bar under that rounding (the Apple GPU's measurement, ADR-0071 amendment of 2026-12-18), so
//! this product keeps the scale and the minimum in single precision, as the registry's `gguf-q4-k` decode and the
//! GB10's tiles do:
//!
//! ```text
//! Σ x · (s · q + b) = s · Σ x · q + b · Σ x        s = d · sc, b = −dmin · m, each exact in f32
//! ```
//!
//! A sub-block's contribution is `fma(b, X, fma(s, P, total))`: `P` its codes' product with the activation from zero,
//! `X` the activation's own sum over its thirty-two columns, the sub-blocks in ascending order. That is the MLX affine
//! family's arithmetic at a group of thirty-two (`mlx_affine`), over ggml's block as the file stores it.
//!
//! **The layout** is ADR-0016's code 7 at VoxCPM2's padding: rows in groups of thirty-two, each row's step ggml's
//! 144-byte block copied unchanged (`d`, `dmin`, twelve bytes of six-bit scales and minimums, then 128 nibble bytes;
//! byte `32c + i` holds value `i` of sub-block `2c` in its low nibble and of `2c + 1` in its high one).
//!
//! **A matrix instruction covers sixteen columns of one sub-block.** A lane of the instruction owns one row and eight
//! columns of a contraction step. Lane half `h` takes the sixteen bytes at `32c + 16h` of a chunk: its first eight are
//! its eight columns of the sub-block's first instruction (`A`), the next eight of its second (`B`), the low nibbles
//! for sub-block `2c`, the high ones for `2c + 1`. So an instruction's sixteen columns are `32j + 16h + 8·AB + 0..7`
//! over the two halves, and the lane reads its activations at the tile's contraction step `2j + h`, half `AB` (the
//! lane-major tile of `vox::tile_offset`), where the ordinary tile lane reads step `2j + AB`, half `h`. Both operands
//! name the same columns, so the product is the tile's; every tile shape runs the same instructions in the same order
//! on a row, so a row answers the same bits in every shape and alongside any other rows.
//!
//! **A step is two halves of 128 columns**, four sub-blocks each, as the affine layout's step is, and a half is cut
//! into units of thirty-two activation registers (a shape's token tiles times its contraction steps). **Every unit's
//! loads are issued one unit ahead** into a second set of registers: a half's codes with its first unit, the step's
//! header with the step's first, the next step's first unit while this step's last one is spent. The header is decoded
//! once a step, at its first unit, into eight scales and eight minimums of the partner row (`row_share` broadcasts row
//! `8 · half + i`'s from lane `i`).
//!
//! **The contraction is cut in two** (`SLICES`): a workgroup's thirty-two rows are answered by four waves, two a
//! slice, each slice summing its half of the steps from zero; the second slice's totals cross local memory and the
//! first adds them, `total = first + second`, before its store or epilogue. A round's products run few rows and so few
//! waves, and a wave's step is a long chain of dependent arithmetic, so the cut doubles the waves that hide it. Every
//! shape cuts at the same step, so a row's sum is the same in every shape.
//!
//! **VoxCPM2's epilogue** (`vox::product_epilogue`): every shape reads the word and, where it names a mode, writes what
//! the dispatch after it would have written in place of its rows, as the Q8 tiles do.

use crate::asm::Source;

/// **Waves a workgroup's rows take**: thirty-two rows, one resident row group.
pub const ROW_WAVES: usize = 2;
/// **Slices of the contraction a workgroup sums apart**, each over half of the steps, then added in one order.
pub const SLICES: usize = 2;
/// Waves a workgroup holds.
pub const WAVES: usize = ROW_WAVES * SLICES;

/// **Bytes of local memory a shape's product declares**: the second slice's totals, a lane's `8 · tiles` words.
#[must_use]
pub const fn group_segment(token_tiles: usize) -> usize {
    ROW_WAVES * 32 * 8 * token_tiles * 4
}

/// Bytes of one row's step: ggml's `block_q4_K`.
pub const STEP_BYTES: usize = super::embed_q4::Q4_STEP_BYTES;
/// Where a block's nibbles begin.
const CODES_AT: usize = 16;
/// Contraction steps of sixteen columns in one half of a step.
const K_STEPS: usize = 8;
/// Sub-blocks of thirty-two columns in a step.
const SUB_BLOCKS: usize = 8;
/// Bytes of the activation tile one half of a step covers (`vox::tile_offset`'s `(c / 128) · 4096`).
const HALF_TILE_BYTES: usize = 4096;
/// Activation registers one unit holds: a shape's token tiles times its contraction steps times four.
const UNIT_REGISTERS: usize = 32;

/// **The shapes the engine dispatches a product at**: sixty-four tokens a wave for a prompt, thirty-two and sixteen
/// for a round.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    /// 64 tokens: four tiles of sixteen.
    Wide,
    /// 32 tokens.
    Narrow,
    /// 16 tokens.
    Micro,
}

impl Shape {
    /// Token tiles of sixteen one wave carries.
    #[must_use]
    pub const fn token_tiles(self) -> usize {
        match self {
            Self::Wide => 4,
            Self::Narrow => 2,
            Self::Micro => 1,
        }
    }

    /// **Contraction steps a unit's activations cover**: as many as thirty-two registers hold.
    const fn unit_steps(self) -> usize {
        UNIT_REGISTERS / 4 / self.token_tiles()
    }

    /// Units a half of a step is cut into.
    const fn units_per_half(self) -> usize {
        K_STEPS / self.unit_steps()
    }

    const fn suffix(self) -> &'static str {
        match self {
            Self::Wide => "",
            Self::Narrow => "_t32",
            Self::Micro => "_t16",
        }
    }
}

/// **Every product this family writes**: the tool's kernel name, the shape, the source file and the emitter module.
pub const PRODUCTS: [(&str, Shape, &str, &str); 3] = [
    (
        "q4k-step",
        Shape::Wide,
        "q4k_step_gemm_f16_gfx1201_v1.s",
        "q4k_step_gemm_f16",
    ),
    (
        "q4k-step-t32",
        Shape::Narrow,
        "q4k_step_gemm_f16_t32_gfx1201_v1.s",
        "q4k_step_gemm_f16_t32",
    ),
    (
        "q4k-step-t16",
        Shape::Micro,
        "q4k_step_gemm_f16_t16_gfx1201_v1.s",
        "q4k_step_gemm_f16_t16",
    ),
];

/// **The source of a kernel this family writes, by the tool's name for it**, and its file.
#[must_use]
pub fn source(kernel: &str) -> Option<(String, &'static str)> {
    PRODUCTS
        .iter()
        .find(|(name, ..)| *name == kernel)
        .map(|(_, shape, file, _)| (write(*shape), *file))
}

/// **The selectors of a contraction step's eight codes into the four operand registers**, each half `1024 + q`: the
/// shared activation tile's order (`0, 2, 1, 3, 4, 6, 5, 7`), codes `0..4` in the first word's bytes and `4..8` in the
/// second's.
const SELECTORS: [(usize, &str); 4] = [
    (0, "0x05020500"),
    (0, "0x05030501"),
    (1, "0x05020500"),
    (1, "0x05030501"),
];

/// Where a product keeps what.
struct Map {
    shape: Shape,
    tiles: usize,
    /// The step's two halves' codes: two chunks of sixteen bytes, four registers each, a set a half.
    raw: usize,
    /// The step's header as loaded (four registers).
    header: usize,
    /// Two units' activations.
    activations: usize,
    operand: usize,
    unpack: usize,
    partial: usize,
    total: usize,
    sums: usize,
    exchange: usize,
    /// The eight scales `d · sc`, then the eight minimums `−dmin · m`, of the partner row.
    scales: usize,
    seed: usize,
    neg: usize,
    ones: usize,
    wq: usize,
    wp: usize,
    xq: usize,
    tmp: usize,
}

impl Map {
    /// Units a step is cut into.
    const fn units(&self) -> usize {
        2 * self.shape.units_per_half()
    }

    /// Unit `unit`'s half of the step and its first contraction step in the half.
    const fn unit(&self, unit: usize) -> (usize, usize) {
        let per_half = self.shape.units_per_half();
        (unit / per_half, (unit % per_half) * self.shape.unit_steps())
    }

    fn activation(&self, unit: usize, step: usize, tile: usize) -> usize {
        self.activations + UNIT_REGISTERS * (unit % 2) + 4 * (step * self.tiles + tile)
    }

    fn codes(&self, half: usize) -> usize {
        self.raw + 8 * half
    }

    /// **Unit `unit`'s loads**: at a half's first unit its codes (and at the step's first the partner row's header),
    /// then the unit's activations. Answers the loads issued. Contraction step `k` of a half is sub-block `k / 2`'s
    /// instruction `k mod 2`: the tile's step `2 · (k / 2) + h`, half `k mod 2` (the lane's own `h` is in its base).
    fn issue(&self, out: &mut Source, unit: usize) -> usize {
        let (half, first) = self.unit(unit);
        let mut issued = 0;
        if first == 0 {
            for chunk in 0..2 {
                let register = self.codes(half) + 4 * chunk;
                out.line(&format!(
                    "global_load_dwordx4 v[{register}:{}], v{}, s[6:7] offset:{}",
                    register + 3,
                    self.wq,
                    CODES_AT + 64 * half + 32 * chunk
                ));
            }
            issued += 2;
            if half == 0 {
                out.line(&format!(
                    "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
                    self.header,
                    self.header + 3,
                    self.wp
                ));
                issued += 1;
            }
        }
        for step in 0..self.shape.unit_steps() {
            let k = first + step;
            let offset = half * HALF_TILE_BYTES + (k / 2) * 1024 + (k % 2) * 256;
            for tile in 0..self.tiles {
                let register = self.activation(unit, step, tile);
                out.line(&format!(
                    "global_load_dwordx4 v[{register}:{}], v{}, s[8:9] offset:{offset}",
                    register + 3,
                    self.xq + tile,
                ));
            }
            issued += self.tiles;
        }
        issued
    }

    /// The row and activation pointers on by one step.
    fn advance(&self, out: &mut Source) {
        for tile in 0..self.tiles {
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                self.xq + tile,
                2 * HALF_TILE_BYTES
            ));
        }
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", self.wq));
        out.line(&format!("v_add_u32 v{0}, s26, v{0}", self.wp));
    }

    /// **The step's header decoded**, once its load has landed: `d · sc` and `−dmin · m` of the eight sub-blocks
    /// (ggml's `get_scale_min_k4`), each product of a half and a six-bit integer exact in `f32`.
    fn decode(&self, out: &mut Source) {
        let (h, t) = (self.header, self.tmp);
        out.comment(
            "the partner row's header: d and -dmin in f32, then each sub-block's six-bit pair",
        );
        out.line(&format!("v_cvt_f32_f16 v{t}, v{h}"));
        out.line(&format!("v_lshrrev_b32 v{}, 16, v{h}", t + 1));
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", t + 1));
        out.line(&format!("v_xor_b32 v{0}, 0x80000000, v{0}", t + 1));
        for block in 0..SUB_BLOCKS {
            let (sc, mn) = (self.scales + block, self.scales + SUB_BLOCKS + block);
            if block < 4 {
                out.line(&format!("v_bfe_u32 v{sc}, v{}, {}, 6", h + 1, block * 8));
                out.line(&format!("v_bfe_u32 v{mn}, v{}, {}, 6", h + 2, block * 8));
            } else {
                let index = block - 4;
                out.line(&format!("v_bfe_u32 v{sc}, v{}, {}, 4", h + 3, index * 8));
                out.line(&format!(
                    "v_bfe_u32 v{}, v{}, {}, 2",
                    t + 2,
                    h + 1,
                    index * 8 + 6
                ));
                out.line(&format!("v_lshl_or_b32 v{sc}, v{}, 4, v{sc}", t + 2));
                out.line(&format!(
                    "v_bfe_u32 v{mn}, v{}, {}, 4",
                    h + 3,
                    index * 8 + 4
                ));
                out.line(&format!(
                    "v_bfe_u32 v{}, v{}, {}, 2",
                    t + 2,
                    h + 2,
                    index * 8 + 6
                ));
                out.line(&format!("v_lshl_or_b32 v{mn}, v{}, 4, v{mn}", t + 2));
            }
            out.line(&format!("v_cvt_f32_u32 v{sc}, v{sc}"));
            out.line(&format!("v_cvt_f32_u32 v{mn}, v{mn}"));
            out.line(&format!("v_mul_f32 v{sc}, v{t}, v{sc}"));
            out.line(&format!("v_mul_f32 v{mn}, v{}, v{mn}", t + 1));
        }
    }

    /// **Unit `unit`'s contraction steps**: each step's eight codes into the operand, the activation sum and the matrix
    /// instruction, from zero at a sub-block's first step, and the sub-block's epilogue after its second.
    fn compute(&self, out: &mut Source, unit: usize) {
        let (half, first) = self.unit(unit);
        for step in 0..self.shape.unit_steps() {
            let k = first + step;
            let (block, restart) = (k / 2, k % 2 == 0);
            self.unpack(out, half, block, restart);
            self.products(out, unit, step, restart);
            if !restart {
                self.epilogue(out, 4 * half + block);
            }
        }
    }

    /// **Sub-block `block` (of the half) instruction `A` or `B`'s eight codes into the operand**: the lane's chunk
    /// `block / 2`, its first or second eight bytes, the low nibbles for an even sub-block and the high for an odd one.
    fn unpack(&self, out: &mut Source, half: usize, block: usize, first: bool) {
        let word = self.codes(half) + 4 * (block / 2) + if first { 0 } else { 2 };
        let high = block % 2 == 1;
        out.comment(&format!(
            "sub-block {block}'s {} nibbles of eight bytes, each byte a code under the seed's exponent",
            if high { "high" } else { "low" }
        ));
        for index in 0..2 {
            let (source, into) = (word + index, self.unpack + index);
            if high {
                out.line(&format!("v_lshrrev_b32 v{into}, 4, v{source}"));
                out.line(&format!("v_and_b32 v{into}, 0x0f0f0f0f, v{into}"));
            } else {
                out.line(&format!("v_and_b32 v{into}, 0x0f0f0f0f, v{source}"));
            }
        }
        for (register, (index, selector)) in SELECTORS.into_iter().enumerate() {
            out.line(&format!(
                "v_perm_b32 v{}, v{}, v{}, {selector}",
                self.operand + register,
                self.seed,
                self.unpack + index
            ));
        }
        out.comment("the codes are exact halves once the seed's 1024 is taken away");
        for register in 0..4 {
            out.line(&format!(
                "v_pk_add_f16 v{0}, v{0}, v{1}",
                self.operand + register,
                self.neg
            ));
        }
    }

    /// The activation sums and the matrix instructions of one contraction step: from zero at a sub-block's first.
    fn products(&self, out: &mut Source, unit: usize, step: usize, restart: bool) {
        out.comment("this lane's eight columns of the token's activations, summed for the minimum");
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
                    self.activation(unit, step, tile) + register,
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
            let activation = self.activation(unit, step, tile);
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{activation}:{}], {carried}",
                target + 7,
                self.operand,
                self.operand + 3,
                activation + 3
            ));
        }
    }

    /// **The end of sub-block `block` of the step**: the token's whole sum over the two halves of the wave, then
    /// `fma(s, P, total)` and `fma(b, X, total)` for every row, row `8 · half + i`'s scale and minimum read from lane
    /// `i` of the sixteen-lane row.
    fn epilogue(&self, out: &mut Source, block: usize) {
        out.comment(&format!(
            "sub-block {block}'s end: the token's sum, then s * P, then b * X"
        ));
        let (scale, minimum) = (self.scales + block, self.scales + SUB_BLOCKS + block);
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
                    "v_fmac_f32_dpp v{}, v{scale}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    self.partial + 8 * tile + row
                ));
            }
            for row in 0..8 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{minimum}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    self.sums + tile
                ));
            }
        }
    }
}

/// **Where a shape's product keeps what**, with the row base, the token base and the scratch.
fn registers(shape: Shape) -> (Map, usize, usize, usize) {
    let tiles = shape.token_tiles();
    // register file: the step's two halves' codes, the header, two units' activations, then the arithmetic
    let raw = 8;
    let header = raw + 16;
    let activations = header + 4;
    let operand = activations + 2 * UNIT_REGISTERS;
    let unpack = operand + 4;
    let partial = unpack + 2;
    let total = partial + 8 * tiles;
    let sums = total + 8 * tiles;
    let exchange = sums + tiles;
    let scales = exchange + 1;
    let seed = scales + 2 * SUB_BLOCKS;
    let neg = seed + 1;
    let ones = neg + 1;
    let wq = ones + 1;
    let wp = wq + 1;
    let xq = wp + 1;
    let rowb = xq + tiles;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    assert!(tmp + 3 < 256, "the product's registers fit a wave");
    // the epilogue's scratch is the spent codes' and activations' registers
    assert!(operand - raw >= 32, "the epilogue's scratch");
    let map = Map {
        shape,
        tiles,
        raw,
        header,
        activations,
        operand,
        unpack,
        partial,
        total,
        sums,
        exchange,
        scales,
        seed,
        neg,
        ones,
        wq,
        wp,
        xq,
        tmp,
    };
    (map, rowb, tbase, tmp)
}

/// **The product at `shape`.**
#[must_use]
pub fn write(shape: Shape) -> String {
    let tiles = shape.token_tiles();
    let (map, rowb, tbase, tmp) = registers(shape);
    let (raw, total, seed, neg, ones, wq, wp, xq) = (
        map.raw, map.total, map.seed, map.neg, map.ones, map.wq, map.wp, map.xq,
    );

    let rows_per_group = 16 * ROW_WAVES;
    let tokens_per_group = 16 * tiles;
    let token_shift = tokens_per_group.ilog2();

    let file = format!("q4k_step_gemm_f16{}_gfx1201_v1.s", shape.suffix());
    let mut out = Source::new(
        &file,
        "gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18). The nibble codes enter the matrix instruction as exact integers, a sub-block of thirty-two values at a time; each sub-block's partial product is scaled by d * sc and its activation sum biased by -dmin * m in single precision, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.",
    );
    out.comment("s[4:5] out, s[6:7] weights, s[8:9] activations, s10 steps (even: the slices cut it in two), s11 rows,");
    out.comment("s12/s13 the token groups' shift and mask, s24 the row interleave");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s24, s[0:1], 0x78");
    out.comment("VoxCPM2's epilogue (vox::PRODUCT_EPILOGUE_ARGUMENT, zero none)");
    super::vox::product_epilogue_words(&mut out);
    out.line("s_waitcnt lgkmcnt(0)");
    super::vox::product_epilogue_mode(&mut out);
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment(
        "A row group's steps sit together: a row is its group's base and its place inside.",
    );
    out.line(&format!("s_mul_i32 s23, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s23, s23, s24");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s24"));
    out.line("s_lshl_b32 s27, 1, s24");
    out.line("s_add_i32 s27, s27, -1");
    out.comment("one tile of sixteen tokens: steps * 256 columns * 16 tokens * 2 bytes");
    out.line("s_lshl_b32 s20, s10, 13");
    out.comment("the selectors that hand each lane its partner in the other half of the wave");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_WAVES - 1));
    out.line(&format!("v_lshlrev_b32 v{rowb}, 4, v{tmp}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!("v_mov_b32 v{tbase}, s19"));
    out.line(&format!("v_mov_b32 v{seed}, 0x64006400"));
    out.line(&format!("v_mov_b32 v{neg}, 0xe400e400"));
    out.line(&format!("v_mov_b32 v{ones}, 0x3c003c00"));
    // A row's step zero: its group of rows times the group's stride, and its place in the group.
    let row_offset = |out: &mut Source, row: usize, into: usize| {
        out.line(&format!("v_lshrrev_b32 v{}, s24, v{row}", tmp + 1));
        out.line(&format!("v_mul_lo_u32 v{into}, s23, v{}", tmp + 1));
        out.line(&format!("v_and_b32 v{}, s27, v{row}", tmp + 1));
        out.line(&format!("v_mul_u32_u24 v{0}, {STEP_BYTES}, v{0}", tmp + 1));
        out.line(&format!("v_add_u32 v{into}, v{into}, v{}", tmp + 1));
    };
    out.comment(
        "this lane's row, read through the epilogue's pairing, and its sixteen bytes of a chunk",
    );
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    super::vox::product_row(&mut out, tmp, tmp + 1, 0);
    row_offset(&mut out, tmp, wq);
    out.line(&format!("v_lshlrev_b32 v{}, 4, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{wq}, v{wq}, v{}", tmp + 1));
    out.comment("the row whose scales this lane holds for the others: (lane + 8 * half) mod 16");
    out.line(&format!("v_lshlrev_b32 v{tmp}, 3, v4"));
    out.line(&format!("v_add_u32 v{tmp}, v3, v{tmp}"));
    out.line(&format!("v_and_b32 v{tmp}, 15, v{tmp}"));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v{tmp}"));
    super::vox::product_row(&mut out, tmp, tmp + 1, 1);
    row_offset(&mut out, tmp, wp);
    out.comment("The activation tile is lane-major; this lane reads the tile's contraction step 2j + h, its half");
    out.comment("A or B: sixteen times its column lane, 512 times its half.");
    out.line(&format!("v_lshlrev_b32 v{}, 4, v3", tmp + 2));
    out.line(&format!("v_lshl_add_u32 v{0}, v4, 9, v{0}", tmp + 2));
    out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 1));
    for tile in 0..tiles {
        out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 1));
        out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
        out.line(&format!("v_add_u32 v{0}, v{0}, v{1}", xq + tile, tmp + 2));
    }
    for index in 0..8 * tiles {
        out.line(&format!("v_mov_b32 v{}, 0", total + index));
    }
    out.line("s_mov_b32 s21, 0");
    out.comment(&format!(
        "**The contraction cut in two**: {WAVES} waves, this wave's slice (its wave over {ROW_WAVES}) begins at its share \
         of the steps; the second slice's totals cross {} bytes of local memory",
        group_segment(tiles)
    ));
    out.line("v_readfirstlane_b32 s36, v2");
    out.line(&format!(
        "s_lshr_b32 s36, s36, {}",
        ROW_WAVES.trailing_zeros()
    ));
    out.line(&format!("s_lshr_b32 s22, s10, {}", SLICES.trailing_zeros()));
    out.line("s_mul_i32 s37, s36, s22");
    out.line("s_mul_i32 s38, s37, s26");
    out.line(&format!("v_add_u32 v{wq}, s38, v{wq}"));
    out.line(&format!("v_add_u32 v{wp}, s38, v{wp}"));
    out.line("s_lshl_b32 s39, s37, 13");
    for tile in 0..tiles {
        out.line(&format!("v_add_u32 v{0}, s39, v{0}", xq + tile));
    }
    out.comment("**Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the");
    out.comment("step's header with the step's first) while this one is spent, the next step's first with the last.");
    let units = map.units();
    let mut loads = vec![0; units];
    loads[0] = map.issue(&mut out, 0);
    out.label(".Lstep");
    for unit in 0..units - 1 {
        loads[unit + 1] = map.issue(&mut out, unit + 1);
        out.line(&format!("s_waitcnt vmcnt({})", loads[unit + 1]));
        if unit == 0 {
            map.decode(&mut out);
        }
        map.compute(&mut out, unit);
    }
    map.advance(&mut out);
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_cmp_lt_u32 s21, s22");
    out.line("s_cbranch_scc0 .Llast");
    map.issue(&mut out, 0);
    out.line(&format!("s_waitcnt vmcnt({})", loads[0]));
    map.compute(&mut out, units - 1);
    out.line("s_branch .Lstep");
    out.label(".Llast");
    out.line("s_waitcnt vmcnt(0)");
    map.compute(&mut out, units - 1);
    out.comment("the second slice's totals to local memory, then the first slice's sum of the two: first + second");
    out.line(&format!("v_and_b32 v{tmp}, 63, v0"));
    out.line(&format!("v_mul_u32_u24 v{tmp}, {}, v{tmp}", 32 * tiles));
    out.line("s_cmp_eq_u32 s36, 0");
    out.line("s_cbranch_scc1 .Lfirst_slice");
    for index in 0..2 * tiles {
        out.line(&format!(
            "ds_store_b128 v{tmp}, v[{}:{}] offset:{}",
            total + 4 * index,
            total + 4 * index + 3,
            16 * index
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.line("s_endpgm");
    out.label(".Lfirst_slice");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for index in 0..2 * tiles {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v{tmp} offset:{}",
            raw + 4 * index,
            raw + 4 * index + 3,
            16 * index
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    for index in 0..8 * tiles {
        out.line(&format!(
            "v_add_f32 v{0}, v{0}, v{1}",
            total + index,
            raw + index
        ));
    }
    out.line("s_cmp_eq_u32 s58, 0");
    out.line("s_cbranch_scc1 .Lrows_out");
    super::vox::product_epilogue(
        &mut out,
        &super::vox::ProductEpilogue {
            acc: total,
            row_tiles: 1,
            token_tiles: tiles,
            rowb,
            tbase,
            scratch: raw,
        },
    );
    out.line("s_branch .Lepilogue_end");
    out.label(".Lrows_out");
    out.comment("the result, token major");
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
    out.label(".Lepilogue_end");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
