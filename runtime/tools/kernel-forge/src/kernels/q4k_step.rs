// =============================================================================
// File: q4k_step.rs
// Description: The Q4_K step product on half-precision WMMA for VoxCPM2's Q4_K release: a sub-block's scale enters the operand exactly (sc * q, an integer under 1024), one matrix chain a step is scaled once by d, and the minimum's term is a bfloat16 matrix product of the six-bit minimums with the token's exact sub-block sums split in three, scaled once by -dmin, all in single precision, so the weights are exactly the registry's.
// Example: kernel-forge q4k-step-t16 backends/amd/asm/q4k_step_gemm_f16_t16_gfx1201_v1.s
// =============================================================================

//! **Why not `gemm_q4`.** The `Q4_K` product the mixed engine runs folds `half(d · sc)` and `half(−dmin · m)` into
//! a half-precision operand, so a weight is rounded twice before it meets the activation. VoxCPM2's `Q4_K` release
//! misses its read-back bar under that rounding (the Apple GPU's measurement, ADR-0071 amendment of 2026-12-18), so
//! this product keeps `d` and `dmin` in single precision and puts only exact integers into the matrix unit:
//!
//! ```text
//! Σ x · (d · sc_j · q − dmin · m_j) = d · Σ_j Σ (sc_j · q) · x  −  dmin · Σ_j m_j · X_j        X_j = Σ_{32} x
//! ```
//!
//! - **The scale's term.** A code is placed in a half as a subnormal, `q · 2^-24` (a selector byte of zero above it),
//!   and one packed multiply by `sc_j · 2^10` makes it `sc_j · q · 2^-14`, exact (at most 945 · 2^-14). A step's
//!   sixteen matrix instructions chain into one accumulator from zero, and the step ends with
//!   `total = fma(d · 2^14, acc, total)`.
//! - **The minimum's term.** `X_j`, a token's sum over sub-block `j`, is one `v_dot2_f32_f16` chain against ones and one
//!   exchange of the wave's halves, the same instructions wherever it is computed. It is split exactly into three
//!   bfloat16 parts (`b1 = X & 0xffff0000`, `b2` the same of `X − b1`, `b3` what is left, eight bits at most), and two
//!   bfloat16 matrix instructions take `Σ_j m_j (b1 + b2 + b3)_j` with the six-bit minimums as the other operand, every
//!   product exact. The step ends with `total = fma(−dmin, that, total)`.
//! - Both are the shared definition's terms (`tenta_voxcpm2::q4k_step`) in another exact grouping: the only roundings
//!   are the matrix unit's single-precision sums and the two `fma`s a step.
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
//! lane-major tile of `vox::tile_offset`).
//!
//! **A step is two halves of 128 columns**, four sub-blocks each, cut into units of thirty-two activation registers;
//! every unit's loads are issued one unit ahead into a second set of registers.
//!
//! **The sums are shared by a slice's row waves** in the wide and narrow shapes (`Shape::shares_sums`): row wave `w`
//! computes sub-blocks `2w` and `2w + 1` of every token tile, writes their parts to local memory, and after one barrier
//! a step every row wave reads the whole step's. The micro shape computes all eight itself. The instructions that make
//! a token's parts are the same in every shape, so the bits are.
//!
//! **The contraction is cut in two** (`SLICES`): each slice sums its half of the steps from zero; the second slice's
//! totals cross local memory and the first adds them, `total = first + second`, before its store or epilogue.
//!
//! **VoxCPM2's epilogue** (`vox::product_epilogue`): every shape reads the word and, where it names a mode, writes what
//! the dispatch after it would have written in place of its rows, as the Q8 tiles do.

use std::cell::Cell;

use crate::asm::Source;

/// **Slices of the contraction a workgroup sums apart**, each over half of the steps, then added in one order.
pub const SLICES: usize = 2;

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
/// Bytes of one token tile's sums parts in local memory: 32 lanes, eight words each (four pairs of the first two
/// parts, then four of the third).
const SUMS_TILE_BYTES: usize = 1024;
/// The mask that truncates a single-precision value to its bfloat16 head.
const BF16_HEAD: &str = "0xffff0000";
/// `v_perm_b32`'s selector of two words' high halves: the first source's in the high half, the second's in the low.
const HIGH_HALVES: &str = "0x07060302";
/// `d · 2^14`: the scale's term is `sc · q · 2^-14`.
const D_SCALE: &str = "0x46800000";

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

    /// **Waves a slice's rows take**, sixteen rows each.
    #[must_use]
    pub const fn row_waves(self) -> usize {
        match self {
            Self::Wide | Self::Narrow => 4,
            Self::Micro => 2,
        }
    }

    /// **Whether a slice's row waves share the tokens' sums** through local memory, one barrier a step.
    #[must_use]
    pub const fn shares_sums(self) -> bool {
        matches!(self, Self::Wide | Self::Narrow)
    }

    /// Rows one workgroup answers.
    #[must_use]
    pub const fn rows_per_group(self) -> usize {
        16 * self.row_waves()
    }

    /// Waves a workgroup holds.
    #[must_use]
    pub const fn waves(self) -> usize {
        self.row_waves() * SLICES
    }

    /// Bytes of local memory the shared sums take: each slice's two step parities.
    const fn sums_bytes(self) -> usize {
        if self.shares_sums() {
            SLICES * 2 * self.token_tiles() * SUMS_TILE_BYTES
        } else {
            0
        }
    }

    /// **Bytes of local memory a shape's product declares**: the shared sums, then the second slice's totals.
    #[must_use]
    pub const fn group_segment(self) -> usize {
        self.sums_bytes() + self.row_waves() * 32 * 8 * self.token_tiles() * 4
    }

    /// Sub-block pairs one row wave makes the parts of.
    const fn owned_pairs(self) -> usize {
        if self.shares_sums() {
            SUB_BLOCKS / 2 / self.row_waves()
        } else {
            SUB_BLOCKS / 2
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

/// **The selectors of a contraction step's eight codes into the four operand registers**, each half the subnormal
/// `q · 2^-24` (selector byte `0x0c` is zero): the shared activation tile's order (`0, 2, 1, 3, 4, 6, 5, 7`), codes
/// `0..4` in the first word's bytes and `4..8` in the second's.
const SELECTORS: [(usize, &str); 4] = [
    (0, "0x0c020c00"),
    (0, "0x0c030c01"),
    (1, "0x0c020c00"),
    (1, "0x0c030c01"),
];

/// Where a product keeps what.
struct Map {
    shape: Shape,
    tiles: usize,
    /// The step's two halves' codes: two chunks of sixteen bytes, four registers each, a set a half.
    raw: usize,
    /// This lane's own row's header (four registers: `d`, `dmin`, the twelve scale bytes).
    own: usize,
    /// The partner row's `d` and `dmin` (one register).
    partner: usize,
    /// Two units' activations.
    activations: usize,
    operand: usize,
    unpack: usize,
    /// A step's matrix chain a token tile.
    acc: usize,
    total: usize,
    /// The minimum's product of one token tile.
    minimum: usize,
    /// A token tile's sum being made.
    sums: usize,
    exchange: usize,
    /// Three temporaries for a sum's parts.
    parts: usize,
    /// `sc_j · 2^10` as a pair of halves, a sub-block each.
    scales: usize,
    /// The minimums `m_j` as bfloat16 pairs: the bfloat16 product's operand.
    minimums: usize,
    /// The partner row's `d · 2^14` and `−dmin` in single precision.
    d_scaled: usize,
    neg_dmin: usize,
    /// The sums' parts packed for the bfloat16 product: a non-sharing shape's whole operands (eight a token tile), a
    /// sharing shape's own pairs (two a pair a token tile).
    packs: usize,
    ones: usize,
    wq: usize,
    wp: usize,
    wo: usize,
    xq: usize,
    /// Local memory: this lane's read base, its write base, and both on this step's slice and parity.
    lds_read: usize,
    lds_write: usize,
    lds_read_at: usize,
    lds_write_at: usize,
    tmp: usize,
    /// Labels written so far.
    labels: Cell<usize>,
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

    /// **The register of a sum pair's pack**: a non-sharing shape's operand word (`part` 0 the first two parts, 1 the
    /// third), a sharing shape's own pair `pair` counted from its first.
    fn pack(&self, tile: usize, part: usize, pair: usize) -> usize {
        if self.shape.shares_sums() {
            let owned = self.shape.owned_pairs();
            self.packs + (tile * 2 + part) * owned + pair % owned
        } else {
            self.packs + 8 * tile + 4 * part + pair
        }
    }

    fn label(&self, stem: &str) -> String {
        let index = self.labels.get();
        self.labels.set(index + 1);
        format!(".L{stem}{index}")
    }

    /// **Unit `unit`'s loads**: at a half's first unit its codes (and at the step's first both rows' headers), then the
    /// unit's activations. Answers the loads issued. Contraction step `k` of a half is sub-block `k / 2`'s instruction
    /// `k mod 2`: the tile's step `2 · (k / 2) + h`, half `k mod 2` (the lane's own `h` is in its base).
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
                    self.own,
                    self.own + 3,
                    self.wo
                ));
                out.line(&format!(
                    "global_load_dword v{}, v{}, s[6:7]",
                    self.partner, self.wp
                ));
                issued += 2;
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
        for pointer in [self.wq, self.wp, self.wo] {
            out.line(&format!("v_add_u32 v{pointer}, s26, v{pointer}"));
        }
    }

    /// **The step's headers decoded**, once their loads have landed: the partner row's `d · 2^14` and `−dmin`, and this
    /// lane's own row's `sc_j · 2^10` as a pair of halves and `m_j` as bfloat16 pairs (ggml's `get_scale_min_k4`).
    fn decode(&self, out: &mut Source) {
        let (h, p, t) = (self.own, self.partner, self.tmp);
        out.comment("the partner row's d * 2^14 and -dmin in f32");
        out.line(&format!("v_cvt_f32_f16 v{}, v{p}", self.d_scaled));
        out.line(&format!("v_mul_f32 v{0}, {D_SCALE}, v{0}", self.d_scaled));
        out.line(&format!("v_lshrrev_b32 v{t}, 16, v{p}"));
        out.line(&format!("v_cvt_f32_f16 v{}, v{t}", self.neg_dmin));
        out.line(&format!("v_xor_b32 v{0}, 0x80000000, v{0}", self.neg_dmin));
        out.comment(
            "this lane's row's six-bit pairs: sc * 2^10 as two halves, m as bfloat16 pairs",
        );
        let (sc, mn, aux) = (t, t + 1, t + 2);
        for block in 0..SUB_BLOCKS {
            if block < 4 {
                out.line(&format!("v_bfe_u32 v{sc}, v{}, {}, 6", h + 1, block * 8));
                out.line(&format!("v_bfe_u32 v{mn}, v{}, {}, 6", h + 2, block * 8));
            } else {
                let index = block - 4;
                out.line(&format!("v_bfe_u32 v{sc}, v{}, {}, 4", h + 3, index * 8));
                out.line(&format!(
                    "v_bfe_u32 v{aux}, v{}, {}, 2",
                    h + 1,
                    index * 8 + 6
                ));
                out.line(&format!("v_lshl_or_b32 v{sc}, v{aux}, 4, v{sc}"));
                out.line(&format!(
                    "v_bfe_u32 v{mn}, v{}, {}, 4",
                    h + 3,
                    index * 8 + 4
                ));
                out.line(&format!(
                    "v_bfe_u32 v{aux}, v{}, {}, 2",
                    h + 2,
                    index * 8 + 6
                ));
                out.line(&format!("v_lshl_or_b32 v{mn}, v{aux}, 4, v{mn}"));
            }
            out.line(&format!("v_lshlrev_b32 v{sc}, 10, v{sc}"));
            out.line(&format!("v_cvt_f16_u16 v{sc}, v{sc}"));
            out.line(&format!(
                "v_perm_b32 v{}, v{sc}, v{sc}, 0x01000100",
                self.scales + block
            ));
            out.line(&format!("v_cvt_f32_u32 v{mn}, v{mn}"));
            let pair = self.minimums + block / 2;
            if block.is_multiple_of(2) {
                out.line(&format!("v_mov_b32 v{pair}, v{mn}"));
            } else {
                out.line(&format!(
                    "v_perm_b32 v{pair}, v{mn}, v{pair}, {HIGH_HALVES}"
                ));
            }
        }
    }

    /// **Unit `unit`'s contraction steps**: each step's eight codes into the operand and its matrix instructions into
    /// the step's chain, then the sums this wave makes of it.
    fn compute(&self, out: &mut Source, unit: usize) {
        let (half, first) = self.unit(unit);
        for step in 0..self.shape.unit_steps() {
            let k = first + step;
            let (block, second) = (k / 2, k % 2 == 1);
            let sub_block = 4 * half + block;
            self.unpack(out, half, block, second, sub_block);
            let restart = unit == 0 && step == 0;
            for tile in 0..self.tiles {
                let target = self.acc + 8 * tile;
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
            self.sums(out, unit, step, sub_block, second);
        }
    }

    /// **Sub-block `block` (of the half) instruction `A` or `B`'s eight codes into the operand**: the lane's chunk
    /// `block / 2`, its first or second eight bytes, the low nibbles for an even sub-block and the high for an odd one,
    /// each a subnormal `q · 2^-24`, then times `sc · 2^10`.
    fn unpack(&self, out: &mut Source, half: usize, block: usize, second: bool, sub_block: usize) {
        let word = self.codes(half) + 4 * (block / 2) + if second { 2 } else { 0 };
        let high = block % 2 == 1;
        out.comment(&format!(
            "sub-block {sub_block}'s {} nibbles of eight bytes, each a subnormal code, times sc * 2^10",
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
                "v_perm_b32 v{}, v{1}, v{1}, {selector}",
                self.operand + register,
                self.unpack + index
            ));
        }
        for register in 0..4 {
            out.line(&format!(
                "v_pk_mul_f16 v{0}, v{0}, v{1}",
                self.operand + register,
                self.scales + sub_block
            ));
        }
    }

    /// **This wave's sums of one contraction step**: a sharing shape's row wave only those of its own sub-blocks (a
    /// scalar branch), a token tile's eight columns of the lane through `v_dot2` against ones from zero at a sub-block's
    /// first instruction, and at its second the token's whole sum and its parts.
    fn sums(&self, out: &mut Source, unit: usize, step: usize, sub_block: usize, second: bool) {
        let skip = if self.shape.shares_sums() {
            let owner = sub_block / (2 * self.shape.owned_pairs());
            let skip = self.label("not_ours");
            out.line(&format!("s_cmp_eq_u32 s35, {owner}"));
            out.line(&format!("s_cbranch_scc0 {skip}"));
            Some(skip)
        } else {
            None
        };
        out.comment("this lane's eight columns of the token's activations, summed for the minimum");
        for tile in 0..self.tiles {
            for register in 0..4 {
                let carried = if !second && register == 0 {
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
        if second {
            for tile in 0..self.tiles {
                self.parts_of(out, tile, sub_block);
            }
        }
        if let Some(skip) = skip {
            out.label(&skip);
        }
    }

    /// **Sub-block `sub_block`'s sum of a token tile and its three exact bfloat16 parts**, packed by pairs of
    /// sub-blocks: the first two parts' word holds `b1` in lanes 0 to 15 and `b2` in lanes 16 to 31 (the bfloat16
    /// product's contraction rows 0 to 7 and 8 to 15), the third's `b3` and zero.
    fn parts_of(&self, out: &mut Source, tile: usize, sub_block: usize) {
        let x = self.sums + tile;
        let (b1, rest, b2) = (self.parts, self.parts + 1, self.parts + 2);
        out.comment(&format!(
            "token tile {tile}'s sum of sub-block {sub_block} and its three bfloat16 parts"
        ));
        out.line(&format!(
            "v_permlanex16_b32 v{}, v{x}, s40, s41",
            self.exchange
        ));
        out.line(&format!("v_add_f32 v{x}, v{x}, v{}", self.exchange));
        out.line(&format!("v_and_b32 v{b1}, {BF16_HEAD}, v{x}"));
        out.line(&format!("v_sub_f32 v{rest}, v{x}, v{b1}"));
        out.line(&format!("v_and_b32 v{b2}, {BF16_HEAD}, v{rest}"));
        out.line(&format!("v_sub_f32 v{rest}, v{rest}, v{b2}"));
        let pair = sub_block / 2;
        let (first, third) = (self.pack(tile, 0, pair), self.pack(tile, 1, pair));
        if sub_block.is_multiple_of(2) {
            out.line(&format!("v_cndmask_b32_e64 v{first}, v{b1}, v{b2}, s42"));
            out.line(&format!("v_cndmask_b32_e64 v{third}, v{rest}, 0, s42"));
        } else {
            out.line(&format!("v_cndmask_b32_e64 v{b1}, v{b1}, v{b2}, s42"));
            out.line(&format!("v_cndmask_b32_e64 v{rest}, v{rest}, 0, s42"));
            out.line(&format!(
                "v_perm_b32 v{first}, v{b1}, v{first}, {HIGH_HALVES}"
            ));
            out.line(&format!(
                "v_perm_b32 v{third}, v{rest}, v{third}, {HIGH_HALVES}"
            ));
        }
    }

    /// **A step's end**: a sharing shape's row waves trade their pairs' parts through local memory (one barrier); then
    /// for each token tile the minimum's product (two bfloat16 instructions) and the two `fma`s of every row,
    /// `total = fma(d · 2^14, acc, total)` then `total = fma(−dmin, minimum, total)`, row `8 · half + i`'s scalars read
    /// from lane `i` of the sixteen-lane row.
    fn step_end(&self, out: &mut Source) {
        let operands: Vec<(usize, usize)> = if self.shape.shares_sums() {
            out.comment(
                "the slice's sums parts: this wave's pairs out, the barrier, the whole step's in",
            );
            out.line("s_and_b32 s28, s21, 1");
            out.line("s_lshl_b32 s29, s36, 1");
            out.line("s_add_u32 s29, s29, s28");
            out.line(&format!(
                "s_mul_i32 s29, s29, {}",
                self.tiles * SUMS_TILE_BYTES
            ));
            out.line(&format!(
                "v_add_u32 v{}, s29, v{}",
                self.lds_write_at, self.lds_write
            ));
            out.line(&format!(
                "v_add_u32 v{}, s29, v{}",
                self.lds_read_at, self.lds_read
            ));
            for tile in 0..self.tiles {
                for part in 0..2 {
                    for pair in 0..self.shape.owned_pairs() {
                        out.line(&format!(
                            "ds_store_b32 v{}, v{} offset:{}",
                            self.lds_write_at,
                            self.pack(tile, part, pair),
                            tile * SUMS_TILE_BYTES + 16 * part + 4 * pair
                        ));
                    }
                }
            }
            out.line("s_waitcnt lgkmcnt(0)");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait -1");
            // the spent unit's activation registers hold the whole step's operands
            let base = self.activations + UNIT_REGISTERS * ((self.units() - 1) % 2);
            for tile in 0..self.tiles {
                for part in 0..2 {
                    let register = base + 8 * tile + 4 * part;
                    out.line(&format!(
                        "ds_load_b128 v[{register}:{}], v{} offset:{}",
                        register + 3,
                        self.lds_read_at,
                        tile * SUMS_TILE_BYTES + 16 * part
                    ));
                }
            }
            out.line("s_waitcnt lgkmcnt(0)");
            (0..self.tiles)
                .map(|tile| (base + 8 * tile, base + 8 * tile + 4))
                .collect()
        } else {
            (0..self.tiles)
                .map(|tile| (self.pack(tile, 0, 0), self.pack(tile, 1, 0)))
                .collect()
        };
        out.comment("the step's end: the minimum's product, then d * acc and -dmin * minimum");
        let (m, am) = (self.minimum, self.minimums);
        for (tile, (first, third)) in operands.into_iter().enumerate() {
            out.line(&format!(
                "v_wmma_f32_16x16x16_bf16 v[{m}:{}], v[{am}:{}], v[{first}:{}], 0",
                m + 7,
                am + 3,
                first + 3
            ));
            out.line(&format!(
                "v_wmma_f32_16x16x16_bf16 v[{m}:{}], v[{am}:{}], v[{third}:{}], v[{m}:{}]",
                m + 7,
                am + 3,
                third + 3,
                m + 7
            ));
            for row in 0..8 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    self.d_scaled,
                    self.acc + 8 * tile + row
                ));
            }
            for row in 0..8 {
                out.line(&format!(
                    "v_fmac_f32_dpp v{}, v{}, v{} row_share:{row} row_mask:0xf bank_mask:0xf",
                    self.total + 8 * tile + row,
                    self.neg_dmin,
                    m + row
                ));
            }
        }
    }
}

/// The next register at or past `at` on a multiple of `align`.
const fn aligned(at: usize, align: usize) -> usize {
    at.div_ceil(align) * align
}

/// **Where a shape's product keeps what**, with the row base, the token base and the scratch.
fn registers(shape: Shape) -> (Map, usize, usize, usize) {
    let tiles = shape.token_tiles();
    // register file: the step's two halves' codes, the headers, two units' activations, then the arithmetic
    let raw = 8;
    let own = raw + 16;
    let partner = own + 4;
    let activations = aligned(partner + 1, 8);
    let operand = activations + 2 * UNIT_REGISTERS;
    let unpack = operand + 4;
    let acc = aligned(unpack + 2, 8);
    let total = acc + 8 * tiles;
    let minimum = total + 8 * tiles;
    let scales = minimum + 8;
    let minimums = scales + SUB_BLOCKS;
    let packs = minimums + 4;
    let pack_count = if shape.shares_sums() {
        2 * tiles * shape.owned_pairs()
    } else {
        8 * tiles
    };
    let sums = packs + pack_count;
    let exchange = sums + tiles;
    let parts = exchange + 1;
    let d_scaled = parts + 3;
    let neg_dmin = d_scaled + 1;
    let ones = neg_dmin + 1;
    let wq = ones + 1;
    let wp = wq + 1;
    let wo = wp + 1;
    let xq = wo + 1;
    let lds_read = xq + tiles;
    let lds_write = lds_read + 1;
    let lds_read_at = lds_write + 1;
    let lds_write_at = lds_read_at + 1;
    let rowb = lds_write_at + 1;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    assert!(tmp + 3 < 256, "the product's registers fit a wave");
    // the epilogue's scratch is the spent codes' and activations' registers
    assert!(operand - raw >= 32, "the epilogue's scratch");
    let map = Map {
        shape,
        tiles,
        raw,
        own,
        partner,
        activations,
        operand,
        unpack,
        acc,
        total,
        minimum,
        sums,
        exchange,
        parts,
        scales,
        minimums,
        d_scaled,
        neg_dmin,
        packs,
        ones,
        wq,
        wp,
        wo,
        xq,
        lds_read,
        lds_write,
        lds_read_at,
        lds_write_at,
        tmp,
        labels: Cell::new(0),
    };
    (map, rowb, tbase, tmp)
}

/// **The product at `shape`.**
#[must_use]
pub fn write(shape: Shape) -> String {
    let tiles = shape.token_tiles();
    let row_waves = shape.row_waves();
    let (map, rowb, tbase, tmp) = registers(shape);
    let (raw, total, ones, wq, wp, wo, xq) =
        (map.raw, map.total, map.ones, map.wq, map.wp, map.wo, map.xq);

    let rows_per_group = shape.rows_per_group();
    let tokens_per_group = 16 * tiles;
    let token_shift = tokens_per_group.ilog2();

    let file = format!("q4k_step_gemm_f16{}_gfx1201_v1.s", shape.suffix());
    let mut out = Source::new(
        &file,
        "gfx1201 Q4_K step product on half-precision WMMA (VoxCPM2's Q4_K release, ADR-0071 amendment of 2026-12-18 and its note of 2026-12-19). A sub-block's scale enters the operand exactly (sc * q), one matrix chain a step is scaled once by d, and the minimum's term is a bfloat16 matrix product of the six-bit minimums with the token's exact sub-block sums split in three, scaled once by -dmin, so the weights are exactly the registry's. Every unit's loads are issued one unit ahead.",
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
    out.comment("the selectors that hand each lane its partner in the other half of the wave, and the upper half's lanes");
    out.line("s_mov_b32 s40, 0x76543210");
    out.line("s_mov_b32 s41, 0xfedcba98");
    out.line("s_mov_b32 s42, 0xffff0000");
    out.comment(&format!(
        "{} waves: the slice (the wave over {row_waves}) in s36, the row wave in s35",
        shape.waves()
    ));
    out.line("v_readfirstlane_b32 s36, v2");
    out.line(&format!("s_and_b32 s35, s36, {}", row_waves - 1));
    out.line(&format!(
        "s_lshr_b32 s36, s36, {}",
        row_waves.trailing_zeros()
    ));
    out.line(&format!("v_mov_b32 v{rowb}, s35"));
    out.line(&format!("v_lshlrev_b32 v{rowb}, 4, v{rowb}"));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!("v_mov_b32 v{tbase}, s19"));
    out.line(&format!("v_mov_b32 v{ones}, 0x3c003c00"));
    out.comment(
        "local memory: this lane's eight words a token tile, and its own pairs' place among them",
    );
    out.line(&format!("v_lshlrev_b32 v{}, 5, v1", map.lds_read));
    out.line(&format!(
        "s_lshl_b32 s30, s35, {}",
        (4 * shape.owned_pairs()).trailing_zeros()
    ));
    out.line(&format!(
        "v_add_u32 v{}, s30, v{}",
        map.lds_write, map.lds_read
    ));
    // A row's step zero: its group of rows times the group's stride, and its place in the group.
    let row_offset = |out: &mut Source, row: usize, into: usize| {
        out.line(&format!("v_lshrrev_b32 v{}, s24, v{row}", tmp + 1));
        out.line(&format!("v_mul_lo_u32 v{into}, s23, v{}", tmp + 1));
        out.line(&format!("v_and_b32 v{}, s27, v{row}", tmp + 1));
        out.line(&format!("v_mul_u32_u24 v{0}, {STEP_BYTES}, v{0}", tmp + 1));
        out.line(&format!("v_add_u32 v{into}, v{into}, v{}", tmp + 1));
    };
    out.comment(
        "this lane's row, read through the epilogue's pairing: its header, and its sixteen bytes of a chunk",
    );
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    super::vox::product_row(&mut out, tmp, tmp + 1, 0);
    row_offset(&mut out, tmp, wo);
    out.line(&format!("v_lshlrev_b32 v{}, 4, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{wq}, v{wo}, v{}", tmp + 1));
    out.comment(
        "the row whose d and dmin this lane holds for the others: (lane + 8 * half) mod 16",
    );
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
        "**The contraction cut in two**: this wave's slice begins at its share of the steps; the shared sums take \
         {} bytes of local memory and the second slice's totals {} more",
        shape.sums_bytes(),
        shape.group_segment() - shape.sums_bytes()
    ));
    out.line(&format!("s_lshr_b32 s22, s10, {}", SLICES.trailing_zeros()));
    out.line("s_mul_i32 s37, s36, s22");
    out.line("s_mul_i32 s38, s37, s26");
    for pointer in [wq, wp, wo] {
        out.line(&format!("v_add_u32 v{pointer}, s38, v{pointer}"));
    }
    out.line("s_lshl_b32 s39, s37, 13");
    for tile in 0..tiles {
        out.line(&format!("v_add_u32 v{0}, s39, v{0}", xq + tile));
    }
    out.comment("**Every unit's loads are issued one unit ahead**: the next unit's (a half's codes with its first, the");
    out.comment("step's headers with the step's first) while this one is spent, the next step's first with the last.");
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
    map.step_end(&mut out);
    out.line("s_branch .Lstep");
    out.label(".Llast");
    out.line("s_waitcnt vmcnt(0)");
    map.compute(&mut out, units - 1);
    map.step_end(&mut out);
    out.comment("the second slice's totals to local memory, then the first slice's sum of the two: first + second");
    out.line(&format!("v_and_b32 v{tmp}, {}, v0", 32 * row_waves - 1));
    out.line(&format!("v_mul_u32_u24 v{tmp}, {}, v{tmp}", 32 * tiles));
    let totals_at = shape.sums_bytes();
    out.line("s_cmp_eq_u32 s36, 0");
    out.line("s_cbranch_scc1 .Lfirst_slice");
    for index in 0..2 * tiles {
        out.line(&format!(
            "ds_store_b128 v{tmp}, v[{}:{}] offset:{}",
            total + 4 * index,
            total + 4 * index + 3,
            totals_at + 16 * index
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
            totals_at + 16 * index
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
