// =============================================================================
// File: paged_flash.rs
// Description: The causal attention of a prompt pass over the engine's paged half-precision key/value pool on the matrix
//              unit, with half-precision probabilities: a tile of 64 query rows of one seat a block, key tiles of 64
//              positions (32 for heads of 256) staged through the seat's block table, QK^T and P V as `mma.m16n8k16.f16` with an online
//              softmax in the base-2 domain; an opt-in precision of the compute-precision plan, with its own invariances.
// Example: paged_flash_prompt_f16(Target::Sm121a, 128)?
// =============================================================================

//! **Arithmetic.** Queries are the `f32` rows of the pass rounded to nearest-even `f16`; `S = Q K^T` accumulates in
//! `f32` over the head width in 16-element steps; the score is `S * scale * log2(e)` (`scale` multiplied once, then the
//! constant); a row's running maximum, running sum and output follow the usual online softmax over key tiles of 64
//! (32 for heads of 256) **positions counted from zero** (the tile grid is the pool's, not the pass's), the probabilities `ex2.approx` of the
//! shifted scores rounded to `f16` as they enter `P V` (`f32` accumulation), the output divided by the sum at the end.
//! **Invariances.** A row's bits are a function of its own query, its seat's keys and values up to its length, and
//! the head, nothing else: the tiles it meets are the same absolute tiles whatever chunk it sits in or rows sit beside
//! it; a tile or lane past the row's length contributes an exact zero while its sequence's values there are finite (its
//! score is `-inf` by a select, its probability `0`), and the matrix unit mixes no two rows. A key or value at or past
//! the length of the block's last row (at most the seat's: the engines refuse a chunk that is not one seat's consecutive
//! positions, and the host promises a chunk begins no later than what its seat holds) is never read:
//! its copy is zero-filled, a select, so what an earlier request left in a recycled block reaches no row. A non-finite
//! value of the sequence between a row's length and the block's last row's reaches the row through its zero weight.
//!
//! **Layout.** Pool `[block][kv_head][position_in_block (16)][head_dim]` `f16`, a seat's table row `table[seat_row *
//! max_blocks ..]` (the row of the seat's first pass row); row `r` attends to positions `0 .. lens[r]`. Rows are grouped
//! by seat, `per_seat` consecutive each. `q`, `out` `f32` `[row][q_heads * head_dim]`.
//!
//! **The tiles' layout** ([`paged_flash_prompt_tiles_f16`], a packed pass of seats of any row counts): a block's rows are
//! the descriptor `tiles[block] = (first row, rows)` ([`paged_flash_tiles`]: one seat's consecutive rows, at most 64),
//! their seat's table entries from `table[firsts[first row]]`; `q` `f32` rows of `q_stride` floats, the heads first;
//! `out` `f16` `[row][q_heads * head_dim]`. The arithmetic and the invariances are the same: a row's bits do not depend
//! on the tile it sits in.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Query rows a block covers.
pub const PAGED_FLASH_ROWS: u32 = 64;
/// Key positions a tile covers for heads of `head_dim`: four pool blocks, two for heads wider than 144 (whose key and
/// value tiles of 64 would not fit the static shared memory, and whose output fragments leave no registers for wider
/// scores). Part of the numerics of a row, and one rule for every kernel of the family.
pub(super) const fn key_tile(head_dim: u32) -> u32 {
    if head_dim > 256 {
        16
    } else if head_dim > 144 {
        32
    } else {
        64
    }
}

/// The head width past the paged kernels' 256 that the split attention (decode, prompt tile, plain combine) is built for:
/// Gemma 4's full layers. Its tile is one pool block of keys; each half of the head width forms its half of the scores,
/// and the two halves are summed in `f32` (`S_lo + S_hi`), one definition for the decode and the prompt tile.
pub const PAGED_FLASH_WIDE_HEAD: u32 = 512;

/// Whether the split attention is built for heads of `head_dim`: [`paged_flash_supports`]'s widths and
/// [`PAGED_FLASH_WIDE_HEAD`].
#[must_use]
pub const fn paged_flash_split_supports(head_dim: u32) -> bool {
    paged_flash_supports(head_dim) || head_dim == PAGED_FLASH_WIDE_HEAD
}

/// What the matrix unit accumulates `Q K^T` and `P V` in, in the split attention kernels (the decode kernel and the prompt
/// tile kernel always agree). `F16` keeps the accumulators in half precision (the scores are converted to `f32` before the
/// scale and the softmax, the running output is rescaled in `f16x2` and kept as halves in the record, [`RecordColumns`]);
/// `F32` accumulates in single precision. Part of the numerics of a row: the architecture's rule names the default
/// (`FlashSplitRule::accumulate`), a compute-precision plan may ask for the other.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionAccumulate {
    F32,
    F16,
}

impl AttentionAccumulate {
    /// The suffix a kernel name carries.
    pub(super) const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "",
            Self::F16 => "_acc16",
        }
    }
}

/// **How a split record stores its output columns** (`[max, sum, -, -, output]`, the maximum and the sum always `f32`):
/// one rule, the accumulation's ([`Self::of`]). Under half accumulators a split's unnormalised output is a half the
/// kernel would only widen, so the record keeps the half (2 bytes a column) and the combine widens it with the
/// instructions the split kernel would have used ([`half_output_saturates`]): the combine's inputs are the same `f32`s,
/// bit for bit, NaN payloads included. Single-precision accumulators store `f32` columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum RecordColumns {
    F32,
    Half,
}

impl RecordColumns {
    /// The columns of the records of kernels that accumulate in `accumulate`.
    #[must_use]
    pub(crate) const fn of(accumulate: AttentionAccumulate) -> Self {
        match accumulate {
            AttentionAccumulate::F32 => Self::F32,
            AttentionAccumulate::F16 => Self::Half,
        }
    }

    /// Bytes of one output column.
    #[must_use]
    pub(crate) const fn bytes(self) -> u32 {
        match self {
            Self::F32 => 4,
            Self::Half => 2,
        }
    }

    /// The suffix the name of a kernel that writes or reads records carries.
    pub(super) const fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "",
            Self::Half => "_hrec",
        }
    }
}

/// Whether a split kernel's half output accumulators are saturated to the half range when they are widened
/// ([`emit_half_to_f32`]), where they are not widened exactly ([`emit_half_widen`]): heads of
/// [`PAGED_FLASH_WIDE_HEAD`] and the windowed kernels widen exactly. One rule for the split kernels and the combines that
/// read their half records.
#[must_use]
pub(super) const fn half_output_saturates(head_dim: u32, windowed: bool) -> bool {
    !(windowed || head_dim == PAGED_FLASH_WIDE_HEAD)
}

/// Zeroes a pair of half accumulators.
pub(super) fn emit_half_zero(k: &mut KernelBuilder, acc: [Reg; 2]) {
    k.line(format!("mov.b32 {}, 0;", acc[0]));
    k.line(format!("mov.b32 {}, 0;", acc[1]));
}

/// `acc += a * b` on the matrix unit with half accumulators (`mma.m16n8k16`, f16 operands).
pub(super) fn emit_mma_half(k: &mut KernelBuilder, acc: [Reg; 2], a: [Reg; 4], b: [Reg; 2]) {
    k.line(format!(
        "mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {{{},{}}}, {{{},{},{},{}}}, {{{},{}}}, {{{},{}}};",
        acc[0], acc[1], a[0], a[1], a[2], a[3], b[0], b[1], acc[0], acc[1]
    ));
}

/// Converts a pair of half accumulators to the four `f32` values of the fragment (the same element order). A half
/// accumulator that overflowed to an infinity is saturated to the largest finite half; a value inside the half range is
/// unchanged, and a NaN stays a NaN (`min.NaN`, `max.NaN`), so a NaN propagates to the no-token pick. That includes the
/// NaN an overflowed accumulator makes when a rescale by zero meets it (an infinity times zero) or an overflow of the
/// other sign: its row's output had no meaning, and the row is NaN.
pub(super) fn emit_half_to_f32(k: &mut KernelBuilder, acc: [Reg; 2], out: [Reg; 4]) {
    let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    k.line(format!("mov.b32 {{{lo}, {hi}}}, {};", acc[0]));
    k.line(format!("cvt.f32.f16 {}, {lo};", out[0]));
    k.line(format!("cvt.f32.f16 {}, {hi};", out[1]));
    k.line(format!("mov.b32 {{{lo}, {hi}}}, {};", acc[1]));
    k.line(format!("cvt.f32.f16 {}, {lo};", out[2]));
    k.line(format!("cvt.f32.f16 {}, {hi};", out[3]));
    for value in out {
        emit_half_saturate(k, value);
    }
}

/// Saturates a widened half accumulator (`f32`) to the largest finite half of its sign; a NaN stays a NaN
/// ([`emit_half_to_f32`]'s rule).
pub(super) fn emit_half_saturate(k: &mut KernelBuilder, value: Reg) {
    k.line(format!("min.NaN.f32 {value}, {value}, 0f477FE000;"));
    k.line(format!("max.NaN.f32 {value}, {value}, 0fC77FE000;"));
}

/// Widens a pair of half accumulators to the four `f32` values of the fragment exactly (the same element order): an
/// infinity or a NaN stays one, so a non-finite input reaches the output.
pub(super) fn emit_half_widen(k: &mut KernelBuilder, acc: [Reg; 2], out: [Reg; 4]) {
    let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    for (pair, values) in [(acc[0], [out[0], out[1]]), (acc[1], [out[2], out[3]])] {
        k.line(format!("mov.b32 {{{lo}, {hi}}}, {pair};"));
        k.line(format!("cvt.f32.f16 {}, {lo};", values[0]));
        k.line(format!("cvt.f32.f16 {}, {hi};", values[1]));
    }
}

/// Rescales half accumulators by the online softmax's correction of the fragment's two rows (`alpha0`, `alpha1`, `f32`),
/// rounded to half once.
pub(super) fn emit_half_rescale(k: &mut KernelBuilder, acc: &[[Reg; 2]], alpha0: Reg, alpha1: Reg) {
    let (ah0, ah1) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
    k.line(format!("cvt.rn.f16x2.f32 {ah0}, {alpha0}, {alpha0};"));
    k.line(format!("cvt.rn.f16x2.f32 {ah1}, {alpha1}, {alpha1};"));
    for h in acc {
        k.line(format!("mul.rn.f16x2 {}, {}, {ah0};", h[0], h[0]));
        k.line(format!("mul.rn.f16x2 {}, {}, {ah1};", h[1], h[1]));
    }
}

/// Splits the number `piece` of a 16-byte piece of a key and value tile into its key row `key` and its part `part` of
/// the row (`parts` of them to a row): shifts where `parts` is a power of two, else a division.
/// **The plain E4M3 pool's codes** (Gemma 4's FP8 cache, ADR-0050 amendment of 2026-12-15, AMD's definition of
/// 2026-12-07): a byte an element and no scale, a key `k` stored as the code of `16 k` and a value as its own code. The
/// readers widen a piece of eight codes to the eight halves the half-precision copy would have staged, a key's divided
/// by 16 (exact: E4M3 widens exactly into half precision, and the least E4M3 magnitude over 16 is a normal half), so over
/// a cache holding those numbers a reader answers the half-precision kernel's bits. The NaN codes widen to NaN.
///
/// **The scaled pool's codes** ([`CodePiece::scaled`], the hybrid's and the dense engine's `--kv-cache fp8`, ADR-0050
/// amendment of 2026-12-16, decision A of 2026-12-17): an element is the code of `x / s` under its layer's static scale
/// `s`, and a piece widens to the halves `value(code) * 2^e`, exact, the power of two of [`ScaleFold`]; the rest of `s`
/// is folded out of the tile.
#[derive(Clone, Copy)]
pub(super) struct CodePiece {
    words: [Reg; 2],
    pair: [Reg; 2],
    halves: [Reg; 4],
    sixteenth: Option<Reg>,
    scaled: Option<ScaledWidening>,
    plain_portable: Option<PlainPortable>,
}

/// The portable profile's widening of the plain pool (sm_86 and sm_89 have no E4M3 conversion): a code is placed as its
/// value over 2^8 ([`emit_portable_code_halves`]) and multiplied by 16 (a key over 16) or by 2^8, both exact, so a
/// piece's halves are `sm_121a`'s bits but for a NaN's payload.
#[derive(Clone, Copy)]
struct PlainPortable {
    /// 16 in both halves: a placed key's value over 16.
    sixteen: Reg,
    /// 2^8 in both halves: a placed code's value.
    whole: Reg,
    magnitude: Reg,
}

/// What the scaled widening adds ([`CodePiece::scaled`]): the profile, each plane's power of two and the portable
/// placement's scratch.
#[derive(Clone, Copy)]
struct ScaledWidening {
    portable: bool,
    powers: [Reg; 2],
    magnitude: Reg,
}

impl CodePiece {
    /// The registers of a kernel's widening of the plain pool (`sm_121a`'s `cvt.rn.f16x2.e4m3x2`, the portable profile's
    /// placement elsewhere).
    pub(super) fn new(k: &mut KernelBuilder, target: Target) -> Self {
        let (words, pair, halves) = Self::piece_registers(k);
        let sixteenth = k.reg(RegClass::B32);
        // 1/16 in both halves
        k.line(format!("mov.b32 {sixteenth}, 0x2C002C00;"));
        let plain_portable = (target != Target::Sm121a).then(|| {
            let (sixteen, whole, magnitude) = (
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
            );
            k.line(format!("mov.b32 {sixteen}, 0x4C004C00;"));
            k.line(format!("mov.b32 {whole}, 0x5C005C00;"));
            PlainPortable {
                sixteen,
                whole,
                magnitude,
            }
        });
        Self {
            words,
            pair,
            halves,
            sixteenth: Some(sixteenth),
            scaled: None,
            plain_portable,
        }
    }

    /// The registers of the scaled pool's widening under the layer's `fold` (its powers of two).
    pub(super) fn scaled(k: &mut KernelBuilder, target: Target, fold: ScaleFold) -> Self {
        let (words, pair, halves) = Self::piece_registers(k);
        let scaled = ScaledWidening {
            portable: target != Target::Sm121a,
            powers: fold.powers,
            magnitude: k.reg(RegClass::B32),
        };
        Self {
            words,
            pair,
            halves,
            sixteenth: None,
            scaled: Some(scaled),
            plain_portable: None,
        }
    }

    fn piece_registers(k: &mut KernelBuilder) -> ([Reg; 2], [Reg; 2], [Reg; 4]) {
        let words = [k.reg(RegClass::B32), k.reg(RegClass::B32)];
        let pair = [k.reg(RegClass::B16), k.reg(RegClass::B16)];
        let halves = [
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
            k.reg(RegClass::B32),
        ];
        (words, pair, halves)
    }

    /// Stages the eight codes at global `src` (where `inside`, else zeros: the half copy's zero fill) as eight halves at
    /// shared `dst` (16 bytes), divided by 16 for `keys` (the plain pool; a scaled pool's keys take `k_scale`). `src` is
    /// 8-byte aligned.
    pub(super) fn emit(
        &self,
        k: &mut KernelBuilder,
        (dst, src, inside): (Reg, Reg, Reg),
        keys: bool,
    ) {
        let [w0, w1] = self.words;
        k.line(format!("mov.b32 {w0}, 0;"));
        k.line(format!("mov.b32 {w1}, 0;"));
        k.line(format!(
            "@{inside} ld.global.nc.v2.u32 {{{w0}, {w1}}}, [{src}];"
        ));
        self.widen_words(k, dst, (keys, !keys));
    }

    /// Copies the eight codes at global `src` (where `inside`, else zeros) into the 8-byte shared slot `slot`
    /// asynchronously (`cp.async`, a group of the caller's): the prompt tile's copies, widened by [`Self::widen_staged`]
    /// once they land, so a tile's loads overlap the arithmetic as the half-precision copies do.
    pub(super) fn stage(&self, k: &mut KernelBuilder, (slot, src, inside): (Reg, Reg, Reg)) {
        let size = self.words[0];
        k.line(format!("selp.b32 {size}, 8, 0, {inside};"));
        k.line(format!(
            "cp.async.ca.shared.global [{slot}], [{src}], 8, {size};"
        ));
    }

    /// Widens the eight codes a [`Self::stage`] landed at shared `slot` into the eight halves at shared `dst`, as
    /// [`Self::emit`] widens them (a zero-filled slot widens to zeros, the bits of its zero fill): the plain pool's
    /// divided by 16 where `over_16`, the scaled pool's under the scale of its plane (`values`).
    pub(super) fn widen_staged(
        &self,
        k: &mut KernelBuilder,
        (dst, slot): (Reg, Reg),
        (over_16, values): (bool, bool),
    ) {
        let [w0, w1] = self.words;
        k.line(format!("ld.shared.v2.u32 {{{w0}, {w1}}}, [{slot}];"));
        self.widen_words(k, dst, (over_16, values));
    }

    fn widen_words(&self, k: &mut KernelBuilder, dst: Reg, (over_16, values): (bool, bool)) {
        let [w0, w1] = self.words;
        let [lo, hi] = self.pair;
        for (i, word) in [w0, w1].into_iter().enumerate() {
            match self.scaled {
                None if self.plain_portable.is_some() => {
                    let Some(p) = self.plain_portable else {
                        continue;
                    };
                    for j in 0..2 {
                        let h = self.halves[2 * i + j];
                        emit_portable_code_halves(k, (word, j == 1), (h, p.magnitude));
                        let factor = if over_16 { p.sixteen } else { p.whole };
                        k.line(format!("mul.rn.f16x2 {h}, {h}, {factor};"));
                    }
                }
                None => {
                    k.line(format!("mov.b32 {{{lo}, {hi}}}, {word};"));
                    for (j, codes) in [lo, hi].into_iter().enumerate() {
                        let h = self.halves[2 * i + j];
                        k.line(format!("cvt.rn.f16x2.e4m3x2 {h}, {codes};"));
                        if let (true, Some(sixteenth)) = (over_16, self.sixteenth) {
                            k.line(format!("mul.rn.f16x2 {h}, {h}, {sixteenth};"));
                        }
                    }
                }
                Some(w) => {
                    let power = w.powers[usize::from(values)];
                    if !w.portable {
                        k.line(format!("mov.b32 {{{lo}, {hi}}}, {word};"));
                    }
                    for (j, codes) in [lo, hi].into_iter().enumerate() {
                        let h = self.halves[2 * i + j];
                        if w.portable {
                            emit_portable_code_halves(k, (word, j == 1), (h, w.magnitude));
                        } else {
                            k.line(format!("cvt.rn.f16x2.e4m3x2 {h}, {codes};"));
                        }
                        k.line(format!("mul.rn.f16x2 {h}, {h}, {power};"));
                    }
                }
            }
        }
        let [h0, h1, h2, h3] = self.halves;
        k.line(format!(
            "st.shared.v4.b32 [{dst}], {{{h0}, {h1}, {h2}, {h3}}};"
        ));
    }
}

/// **The portable profile's placement of two E4M3 codes** (sm_86 and sm_89 have no E4M3 conversion): the codes of the
/// pair `high` of `word` (its bytes 0 and 1, or 2 and 3) become the two halves of `placed`, each its code's value over
/// 2^8, exact. Each code's seven magnitude bits are placed under a half's exponent field and its sign on top (subnormals
/// included), and the magnitude 0x7f (E4M3's NaN, which that placement would read as 480) is given a half NaN's
/// exponent. `magnitude` is scratch.
pub(super) fn emit_portable_code_halves(
    k: &mut KernelBuilder,
    (word, high): (Reg, bool),
    (placed, magnitude): (Reg, Reg),
) {
    let selector = if high { "0x4342" } else { "0x4140" };
    k.line(format!("prmt.b32 {placed}, {word}, 0, {selector};"));
    k.line(format!("and.b32 {magnitude}, {placed}, 0x007f007f;"));
    k.line(format!("shl.b32 {magnitude}, {magnitude}, 7;"));
    k.line(format!("and.b32 {placed}, {placed}, 0x00800080;"));
    k.line(format!("shl.b32 {placed}, {placed}, 8;"));
    k.line(format!("or.b32 {placed}, {placed}, {magnitude};"));
    // the NaN magnitude (0x3f80 placed) alone reaches bit 14 once 0x80 is added: its lane takes the exponent 0x1f
    k.line(format!("add.u32 {magnitude}, {magnitude}, 0x00800080;"));
    k.line(format!("and.b32 {magnitude}, {magnitude}, 0x40004000;"));
    k.line(format!("shr.u32 {magnitude}, {magnitude}, 14;"));
    k.line(format!("mul.lo.u32 {magnitude}, {magnitude}, 0x7e00;"));
    k.line(format!("or.b32 {placed}, {placed}, {magnitude};"));
}

/// **The scaled pool's folded scales** (decision A of 2026-12-17, ADR-0050 amendment of 2026-12-16): each of a layer's
/// static scales `s` (the keys' `k_scale`, the values' `v_scale`, the launch's last words) is split into a power of two
/// `2^e`, `e` the exponent of `s` held to -14 ..= 7, and the fold `s / 2^e` (exact). A reader stages a code as
/// `value(code) * 2^e` in half precision, exact for every E4M3 value at those exponents (the least, 2^-9 * 2^-14, is a
/// whole number of half's least subnormal; the largest, 448 * 2^7, is under half's largest), so a staged element lies
/// within a factor of two of the number its code stands for and half accumulators meet the magnitudes a half cache gives
/// them. The keys' fold multiplies the score scale once and the values' each split's record columns once, in every
/// reader of the pool, so a row has one answer in every pass and batch.
#[derive(Clone, Copy)]
pub(super) struct ScaleFold {
    /// The keys' and the values' `2^e` in both halves of a word (the portable profile's `2^(e + 8)`: its placed halves are
    /// the values over 2^8).
    pub(super) powers: [Reg; 2],
    /// The keys' and the values' `s / 2^e`.
    pub(super) folds: [Reg; 2],
}

impl ScaleFold {
    /// Reads the launch's `k_scale` and `v_scale` and splits them.
    pub(super) fn load(k: &mut KernelBuilder, target: Target) -> Result<Self, EmitError> {
        let powers = [k.reg(RegClass::B32), k.reg(RegClass::B32)];
        let folds = [k.reg(RegClass::F32), k.reg(RegClass::F32)];
        let (biased, bits) = (k.reg(RegClass::B32), k.reg(RegClass::B32));
        // a half's exponent field of `2^e` is `e + 15`, the biased `f32` exponent less 112 (less 104 for `2^(e + 8)`)
        let half_bias = if target == Target::Sm121a { 112 } else { 104 };
        for ((power, fold), name) in powers.iter().zip(&folds).zip(["k_scale", "v_scale"]) {
            let scale = k.ld_param(name)?;
            k.line(format!("mov.b32 {bits}, {scale};"));
            k.line(format!("bfe.u32 {biased}, {bits}, 23, 8;"));
            // `e` held to -14 ..= 7
            k.line(format!("max.u32 {biased}, {biased}, 113;"));
            k.line(format!("min.u32 {biased}, {biased}, 134;"));
            // `2^-e` in `f32` (exponent field 254 less the biased `e`), times the scale: exact
            k.line(format!("mov.u32 {bits}, 254;"));
            k.line(format!("sub.u32 {bits}, {bits}, {biased};"));
            k.line(format!("shl.b32 {bits}, {bits}, 23;"));
            k.line(format!("mov.b32 {fold}, {bits};"));
            k.line(format!("mul.rn.f32 {fold}, {fold}, {scale};"));
            k.line(format!("sub.u32 {bits}, {biased}, {half_bias};"));
            k.line(format!("shl.b32 {bits}, {bits}, 10;"));
            k.line(format!("mul.lo.u32 {power}, {bits}, 0x00010001;"));
        }
        Ok(Self { powers, folds })
    }

    /// **The host's split of a positive normal scale `s`** as [`Self::load`] splits it on the card: `(2^e, s / 2^e)`,
    /// `e` the exponent of `s` held to -14 ..= 7, both exact.
    pub(super) fn split(scale: f32) -> (f32, f32) {
        let biased = ((scale.to_bits() >> 23) & 0xff).clamp(113, 134);
        (
            f32::from_bits(biased << 23),
            f32::from_bits((254 - biased) << 23) * scale,
        )
    }
}

pub(super) fn emit_piece_split(k: &mut KernelBuilder, key: Reg, part: Reg, piece: Reg, parts: u32) {
    if parts.is_power_of_two() {
        k.line(format!(
            "shr.u32 {key}, {piece}, {};",
            parts.trailing_zeros()
        ));
        k.line(format!("and.b32 {part}, {piece}, {};", parts - 1));
    } else {
        k.line(format!("div.u32 {key}, {piece}, {parts};"));
        k.line(format!("mul.lo.u32 {part}, {key}, {parts};"));
        k.line(format!("sub.u32 {part}, {piece}, {part};"));
    }
}
/// Positions in a pool block.
const FLASH_BLOCK_POSITIONS: u32 = 16;

/// Whether [`paged_flash_prompt_f16`] is built for heads of `head_dim`: a multiple of 16 from 64 to 256, and past 144 a
/// multiple of 32 (a key tile of 32 positions loads whole 16-byte pieces to 128 threads only then).
#[must_use]
pub const fn paged_flash_supports(head_dim: u32) -> bool {
    head_dim.is_multiple_of(16)
        && head_dim >= 64
        && head_dim <= 256
        && (head_dim <= 144 || head_dim.is_multiple_of(32))
}

/// The launch for `m` rows of `per_seat` a seat and `q_heads` heads: grid `(q_heads, seats * ceil(per_seat / 64))`,
/// block `(128, 1, 1)`.
#[must_use]
pub fn paged_flash_launch_config(m: u32, per_seat: u32, q_heads: u32) -> Option<LaunchConfig> {
    if m == 0 || per_seat == 0 || q_heads == 0 || !m.is_multiple_of(per_seat) {
        return None;
    }
    let tiles = u64::from(m / per_seat) * u64::from(per_seat.div_ceil(PAGED_FLASH_ROWS));
    (tiles <= 65_535).then_some(LaunchConfig {
        grid: [q_heads, u32::try_from(tiles).ok()?, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// **The tiles of a packed prompt pass** for [`paged_flash_prompt_tiles_f16`]: rows whose table's first entries are
/// `firsts` (one seat's rows consecutive and in ascending positions), cut where the seat changes and at 64 rows, each
/// `(first row, rows)`. `None` where a seat's rows are not consecutive (its first entry seen again after another's).
#[must_use]
pub fn paged_flash_tiles(firsts: &[u32]) -> Option<Vec<[u32; 2]>> {
    let mut tiles: Vec<[u32; 2]> = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (row, first) in firsts.iter().enumerate() {
        let row = u32::try_from(row).ok()?;
        match tiles.last_mut() {
            Some(tile) if firsts[tile[0] as usize] == *first && tile[1] < PAGED_FLASH_ROWS => {
                tile[1] += 1;
            }
            Some(tile) if firsts[tile[0] as usize] == *first => tiles.push([row, 1]),
            _ => {
                if !seen.insert(*first) {
                    return None;
                }
                tiles.push([row, 1]);
            }
        }
    }
    Some(tiles)
}

/// The launch of [`paged_flash_prompt_tiles_f16`] over `tiles` descriptors and `q_heads` heads: grid `(q_heads, tiles)`,
/// block `(128, 1, 1)`.
#[must_use]
pub fn paged_flash_tiles_launch_config(tiles: u32, q_heads: u32) -> Option<LaunchConfig> {
    (tiles > 0 && tiles <= 65_535 && q_heads > 0).then_some(LaunchConfig {
        grid: [q_heads, tiles, 1],
        block: [128, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// How a prompt kernel finds its rows.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PromptRows {
    /// `per_seat` consecutive rows a seat, `f32` queries and outputs packed by head, a table row a seat.
    Seats,
    /// The descriptors of [`paged_flash_tiles`], queries of `q_stride` floats a row, `f16` outputs.
    Tiles,
}

/// The registers the E4M3 staging of one piece (eight codes of one row) uses.
#[derive(Clone, Copy)]
pub(super) struct E4m3Stage {
    words: [Reg; 2],
    /// The layer's folded scales under `e4m3` ([`ScaleFold`]).
    pub(super) fold: Option<ScaleFold>,
    shifted: Reg,
    pair16: Reg,
    half2: Reg,
    out: [Reg; 4],
}

impl E4m3Stage {
    /// The staging's registers; under `e4m3` the layer's folded scales ([`ScaleFold`]).
    pub(super) fn new(
        k: &mut KernelBuilder,
        target: Target,
        e4m3: bool,
    ) -> Result<Self, EmitError> {
        let words = [k.reg(RegClass::B32), k.reg(RegClass::B32)];
        // a half pool's build declares the register it always declared, unread (its text and pins stand)
        let fold = if e4m3 {
            Some(ScaleFold::load(k, target)?)
        } else {
            let _ = k.reg(RegClass::F32);
            None
        };
        let (shifted, pair16, half2) = (
            k.reg(RegClass::B32),
            k.reg(RegClass::B16),
            k.reg(RegClass::B32),
        );
        // four registers a half pool's build always declared, unread
        for class in [RegClass::B16, RegClass::B16, RegClass::F32, RegClass::F32] {
            let _ = k.reg(class);
        }
        Ok(Self {
            words,
            fold,
            shifted,
            pair16,
            half2,
            out: [
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
            ],
        })
    }
}

/// The registers and constants the E4M3 staging of a key and value tile reads and writes.
#[derive(Clone, Copy)]
pub(super) struct E4m3TileStage {
    pub(super) target: Target,
    pub(super) d: u32,
    pub(super) tile_bytes: u32,
    pub(super) parts: u32,
    pub(super) per_thread: u32,
    pub(super) pitch: u32,
    pub(super) tid: Reg,
    pub(super) piece: Reg,
    pub(super) key: Reg,
    pub(super) part: Reg,
    pub(super) pos: Reg,
    pub(super) inside: Reg,
    pub(super) size: Reg,
    pub(super) tmp: Reg,
    pub(super) tmp2: Reg,
    pub(super) ta: Reg,
    pub(super) tbase: Reg,
    pub(super) blk: Reg,
    pub(super) kv_heads: Reg,
    pub(super) kvh: Reg,
    pub(super) wide: Reg,
    pub(super) src_k: Reg,
    pub(super) src_v: Reg,
    pub(super) dst: Reg,
    pub(super) sbase: Reg,
    pub(super) kp: Reg,
    pub(super) vp: Reg,
    pub(super) ts: Reg,
    pub(super) kmax: Reg,
    pub(super) e: E4m3Stage,
}

impl E4m3TileStage {
    /// Emits the keys and values of the tile at `ts` of the pool rows of the seat's table into shared memory as halves, a
    /// position past `kmax` zero-filled.
    pub(super) fn emit(&self, k: &mut KernelBuilder) {
        let Self {
            target,
            d,
            tile_bytes,
            parts,
            per_thread,
            pitch,
            tid,
            piece,
            key,
            part,
            pos,
            inside,
            size,
            tmp,
            tmp2,
            ta,
            tbase,
            blk,
            kv_heads,
            kvh,
            wide,
            src_k,
            src_v,
            dst,
            sbase,
            kp,
            vp,
            ts,
            kmax,
            e,
        } = *self;
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("add.u32 {pos}, {ts}, {key};"));
            k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            // the position the copy names stays inside what the seat holds
            k.line(format!("sub.u32 {tmp}, {kmax}, 1;"));
            k.line(format!("min.u32 {pos}, {pos}, {tmp};"));
            k.line(format!("shr.u32 {tmp2}, {pos}, 4;"));
            k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
            k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
            // ((blk * kv_heads + kvh) * 16 + pos % 16) row
            k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
            k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
            k.line(format!(
                "and.b32 {tmp2}, {pos}, {};",
                FLASH_BLOCK_POSITIONS - 1
            ));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            {
                // the row's byte offset (`head_dim` codes a row), then K and V in turn: two code words, eight halves
                k.line(format!("mul.wide.u32 {wide}, {tmp}, {d};"));
                let Some(fold) = e.fold else {
                    return;
                };
                for (pool, base_dst, power) in
                    [(kp, 0u32, fold.powers[0]), (vp, tile_bytes, fold.powers[1])]
                {
                    k.line(format!("add.u64 {src_k}, {wide}, {pool};"));
                    k.line(format!("mad.wide.u32 {src_v}, {part}, 8, {src_k};"));
                    k.line(format!("mov.b32 {}, 0;", e.words[0]));
                    k.line(format!("mov.b32 {}, 0;", e.words[1]));
                    k.line(format!(
                        "@{inside} ld.global.nc.u32 {}, [{src_v}];",
                        e.words[0]
                    ));
                    k.line(format!(
                        "@{inside} ld.global.nc.u32 {}, [{src_v}+4];",
                        e.words[1]
                    ));
                    for (i, word) in e.words.iter().enumerate() {
                        for half in 0..2usize {
                            if target == Target::Sm121a {
                                k.line(format!("shr.u32 {}, {word}, {};", e.shifted, 16 * half));
                                k.line(format!("cvt.u16.u32 {}, {};", e.pair16, e.shifted));
                                k.line(format!("cvt.rn.f16x2.e4m3x2 {}, {};", e.half2, e.pair16));
                            } else {
                                emit_portable_code_halves(
                                    k,
                                    (*word, half == 1),
                                    (e.half2, e.shifted),
                                );
                            }
                            k.line(format!(
                                "mul.rn.f16x2 {}, {}, {power};",
                                e.out[2 * i + half],
                                e.half2
                            ));
                        }
                    }
                    k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
                    k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
                    if base_dst != 0 {
                        k.line(format!("add.u32 {dst}, {dst}, {base_dst};"));
                    }
                    k.line(format!(
                        "st.shared.v4.b32 [{dst}], {{{},{},{},{}}};",
                        e.out[0], e.out[1], e.out[2], e.out[3]
                    ));
                }
            }
        }
    }
}

/// Builds `paged_flash_prompt_f16_d{head_dim}`. Parameters `q, k_pool, v_pool, table, lens, out`, `q_heads`, `kv_heads`,
/// `max_blocks`, `per_seat`, `scale` (`f32`). A visible `-inf` score is NaN, so an infinite key makes its head NaN.
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, 128 or 256, or a builder error.
pub fn paged_flash_prompt_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    paged_flash_prompt(target, head_dim, false, PromptRows::Seats)
}

/// Builds `paged_flash_prompt_tiles_f16_d{head_dim}`: the same kernel over the tiles of a packed pass (the module's
/// tiles' layout). Parameters `q, k_pool, v_pool, table, lens, out, firsts, tiles`, `q_heads`, `kv_heads`, `q_stride`,
/// `scale` (`f32`); launch [`paged_flash_tiles_launch_config`].
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width [`paged_flash_supports`] refuses, or a builder error.
pub fn paged_flash_prompt_tiles_f16(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    paged_flash_prompt(target, head_dim, false, PromptRows::Tiles)
}

/// Builds `paged_flash_prompt_e4m3_d{head_dim}`: the same kernel over an E4M3 pool. A pool row is `head_dim` code
/// bytes (no scale, ADR-0050 amendment of 2026-12-16); a staged element is the code's value times the power of two of
/// the layer's static `k_scale` or `v_scale`, exact, and the rest of each scale is folded into the score scale and the
/// rows' normalisation ([`ScaleFold`], decision A of 2026-12-17).
///
/// # Errors
/// [`EmitError::BadOperand`] for a head width other than 64, 128 or 256, or a builder error.
pub fn paged_flash_prompt_e4m3(target: Target, head_dim: u32) -> Result<PtxKernel, EmitError> {
    paged_flash_prompt(target, head_dim, true, PromptRows::Seats)
}

#[allow(clippy::too_many_lines)]
fn paged_flash_prompt(
    target: Target,
    head_dim: u32,
    e4m3: bool,
    rows: PromptRows,
) -> Result<PtxKernel, EmitError> {
    let tiled = rows == PromptRows::Tiles;
    if !paged_flash_supports(head_dim) {
        return Err(EmitError::BadOperand(
            "head_dim must be a multiple of 16 from 64 to 256, a multiple of 32 past 144",
        ));
    }
    let d = head_dim;
    let key_tile = key_tile(d);
    let ksteps = d / 16;
    let ntiles_d = d / 8;
    let pitch = d * 2 + 16;
    let tile_bytes = key_tile * pitch;
    let parts = if e4m3 { d / 8 } else { d * 2 / 16 }; // pieces a key: 16 bytes of f16, or 8 E4M3 codes
    let per_thread = key_tile * parts / 128;
    let mut k = KernelBuilder::new(
        target,
        &format!(
            "paged_flash_prompt_{}{}_d{d}",
            if tiled { "tiles_" } else { "" },
            if e4m3 { "e4m3" } else { "f16" }
        ),
    )?;
    k.exact_block([128, 1, 1])?;
    k.shared(2 * tile_bytes, 0);
    for name in ["q", "k_pool", "v_pool", "table", "lens", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    if tiled {
        k.param("firsts", ArgKind::Ptr)?;
        k.param("tiles", ArgKind::Ptr)?;
    }
    let words: &[&str] = if tiled {
        &["q_heads", "kv_heads", "q_stride"]
    } else {
        &["q_heads", "kv_heads", "max_blocks", "per_seat"]
    };
    for name in words {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    if e4m3 {
        k.param("k_scale", ArgKind::F32)?;
        k.param("v_scale", ArgKind::F32)?;
    }
    let (q, kp, vp, table, lens, out) = (
        k.ld_param("q")?,
        k.ld_param("k_pool")?,
        k.ld_param("v_pool")?,
        k.ld_param("table")?,
        k.ld_param("lens")?,
        k.ld_param("out")?,
    );
    let (q_heads, kv_heads) = (k.ld_param("q_heads")?, k.ld_param("kv_heads")?);
    // the seats' words, or the tiles' (`max_blocks` and `per_seat`, or `q_stride`, `firsts` and `tiles`)
    let layout = if tiled {
        [
            k.ld_param("q_stride")?,
            k.ld_param("firsts")?,
            k.ld_param("tiles")?,
        ]
    } else {
        let max_blocks = k.ld_param("max_blocks")?;
        [max_blocks, k.ld_param("per_seat")?, max_blocks]
    };
    let scale = k.ld_param("scale")?;
    let r = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let rd = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let p = |k: &mut KernelBuilder| k.reg(RegClass::Pred);
    let fr = |k: &mut KernelBuilder| k.reg(RegClass::F32);

    let (tid, lane, wid, g, t) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    let (head, tile, tps, seat, first, valid, seat_row, base_row) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (group, kvh, tmp, tmp2) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("shr.u32 {wid}, {tid}, 5;"));
    k.line(format!("and.b32 {lane}, {tid}, 31;"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("mov.u32 {head}, %ctaid.x;"));
    k.line(format!("mov.u32 {tile}, %ctaid.y;"));
    if tiled {
        // the block's descriptor: its first row and its rows
        let at = rd(&mut k);
        k.line(format!("mad.wide.u32 {at}, {tile}, 8, {};", layout[2]));
        k.line(format!(
            "ld.global.nc.v2.u32 {{{base_row},{valid}}}, [{at}];"
        ));
    } else {
        let per_seat = layout[1];
        k.line(format!(
            "add.u32 {tps}, {per_seat}, {};",
            PAGED_FLASH_ROWS - 1
        ));
        k.line(format!("shr.u32 {tps}, {tps}, 6;"));
        k.line(format!("div.u32 {seat}, {tile}, {tps};"));
        k.line(format!("mul.lo.u32 {tmp}, {seat}, {tps};"));
        k.line(format!("sub.u32 {first}, {tile}, {tmp};"));
        k.line(format!("shl.b32 {first}, {first}, 6;"));
        k.line(format!("sub.u32 {valid}, {per_seat}, {first};"));
        k.line(format!("min.u32 {valid}, {valid}, {PAGED_FLASH_ROWS};"));
        k.line(format!("mul.lo.u32 {seat_row}, {seat}, {per_seat};"));
        k.line(format!("add.u32 {base_row}, {seat_row}, {first};"));
    }
    k.line(format!("div.u32 {group}, {q_heads}, {kv_heads};"));
    k.line(format!("div.u32 {kvh}, {head}, {group};"));

    // this lane's two rows (clamped into the tile), their lengths and validity
    let (lr0, lr1, gr0, gr1, len0, len1, kmax) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (ok0, ok1) = (p(&mut k), p(&mut k));
    let (la, lb) = (rd(&mut k), rd(&mut k));
    k.line(format!("mad.lo.u32 {lr0}, {wid}, 16, {g};"));
    k.line(format!("add.u32 {lr1}, {lr0}, 8;"));
    k.line(format!("setp.lt.u32 {ok0}, {lr0}, {valid};"));
    k.line(format!("setp.lt.u32 {ok1}, {lr1}, {valid};"));
    k.line(format!("sub.u32 {tmp}, {valid}, 1;"));
    k.line(format!("min.u32 {gr0}, {lr0}, {tmp};"));
    k.line(format!("min.u32 {gr1}, {lr1}, {tmp};"));
    k.line(format!("add.u32 {gr0}, {gr0}, {base_row};"));
    k.line(format!("add.u32 {gr1}, {gr1}, {base_row};"));
    k.line(format!("mad.wide.u32 {la}, {gr0}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len0}, [{la}];"));
    k.line(format!("mad.wide.u32 {lb}, {gr1}, 4, {lens};"));
    k.line(format!("ld.global.u32 {len1}, [{lb}];"));
    // the block's longest row is its last valid one
    k.line(format!("add.u32 {tmp}, {base_row}, {valid};"));
    k.line(format!("sub.u32 {tmp}, {tmp}, 1;"));
    k.line(format!("mad.wide.u32 {la}, {tmp}, 4, {lens};"));
    k.line(format!("ld.global.u32 {kmax}, [{la}];"));
    // the tiles' shortest row is the block's first: every key before its length is every row's, and a key from it on
    // is masked for some row (the keys whose values meet a masked probability)
    let shortest = tiled.then(|| {
        let shortest = r(&mut k);
        k.line(format!("mad.wide.u32 {la}, {base_row}, 4, {lens};"));
        k.line(format!("ld.global.u32 {shortest}, [{la}];"));
        shortest
    });

    // Q fragments: the f32 rows rounded to half
    let afr: Vec<[Reg; 4]> = (0..ksteps)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    {
        let (a0, a1) = (rd(&mut k), rd(&mut k));
        let (lo, hi) = (fr(&mut k), fr(&mut k));
        for (gr, a) in [(gr0, a0), (gr1, a1)] {
            if tiled {
                k.line(format!("mul.lo.u32 {tmp}, {head}, {d};"));
                k.line(format!("mad.lo.u32 {tmp}, {gr}, {}, {tmp};", layout[0]));
            } else {
                k.line(format!("mad.lo.u32 {tmp}, {gr}, {q_heads}, {head};"));
                k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            }
            k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
            k.line(format!("mad.wide.u32 {a}, {tmp}, 4, {q};"));
        }
        for (ks, f) in afr.iter().enumerate() {
            let off = ks as u32 * 64;
            for (slot, (a, extra)) in [(a0, 0u32), (a1, 0), (a0, 32), (a1, 32)]
                .into_iter()
                .enumerate()
            {
                k.line(format!(
                    "ld.global.v2.f32 {{{lo},{hi}}}, [{a}+{}];",
                    off + extra
                ));
                k.line(format!("cvt.rn.f16x2.f32 {}, {hi}, {lo};", f[slot]));
            }
        }
    }
    // the table row of the seat
    let tbase = rd(&mut k);
    if tiled {
        k.line(format!("mad.wide.u32 {la}, {base_row}, 4, {};", layout[1]));
        k.line(format!("ld.global.nc.u32 {tmp}, [{la}];"));
    } else {
        k.line(format!("mul.lo.u32 {tmp}, {seat_row}, {};", layout[0]));
    }
    k.line(format!("mad.wide.u32 {tbase}, {tmp}, 4, {table};"));

    // state
    let o: Vec<[Reg; 4]> = (0..ntiles_d)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    for c in &o {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    let (m0, m1, l0, l1) = (fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k));
    k.line(format!("mov.b32 {m0}, 0fFF800000;"));
    k.line(format!("mov.b32 {m1}, 0fFF800000;"));
    k.line(format!("mov.b32 {l0}, 0f00000000;"));
    k.line(format!("mov.b32 {l1}, 0f00000000;"));
    let (sbase, vbase) = (r(&mut k), r(&mut k));
    k.line(format!("mov.u32 {sbase}, smem;"));
    k.line(format!("add.u32 {vbase}, {sbase}, {tile_bytes};"));
    let scale2 = fr(&mut k);
    k.line(format!("mul.rn.f32 {scale2}, {scale}, 0f3FB8AA3B;"));
    let s: Vec<[Reg; 4]> = (0..key_tile / 8)
        .map(|_| [fr(&mut k), fr(&mut k), fr(&mut k), fr(&mut k)])
        .collect();
    let pfr: Vec<[Reg; 4]> = (0..key_tile / 16)
        .map(|_| [r(&mut k), r(&mut k), r(&mut k), r(&mut k)])
        .collect();
    let more = p(&mut k);
    let bfr = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
    let (bits, other_bits, other) = (r(&mut k), r(&mut k), fr(&mut k));
    let ts = r(&mut k);
    k.line(format!("mov.u32 {ts}, 0;"));

    // the staging registers
    let (piece, key, part, pos, blk, dst, size) = (
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
        r(&mut k),
    );
    let (inside, wide) = (p(&mut k), rd(&mut k));
    let (src_k, src_v, ta) = (rd(&mut k), rd(&mut k), rd(&mut k));
    let e = E4m3Stage::new(&mut k, target, e4m3)?;
    // the keys' fold in the score scale ([`ScaleFold`])
    if let Some(fold) = e.fold {
        k.line(format!("mul.rn.f32 {scale2}, {scale2}, {};", fold.folds[0]));
    }
    // A half-precision tile's copies: the keys (`values` false) or the values of the positions `tile ..` through the
    // block table, a position past `kmax` zero-filled (its copy names a held position and reads nothing).
    let copy_f16 = |k: &mut KernelBuilder, tile: Reg, values: bool| {
        for j in 0..per_thread {
            k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
            emit_piece_split(k, key, part, piece, parts);
            k.line(format!("add.u32 {pos}, {tile}, {key};"));
            k.line(format!("setp.lt.u32 {inside}, {pos}, {kmax};"));
            k.line(format!("selp.b32 {size}, 16, 0, {inside};"));
            k.line(format!("sub.u32 {tmp}, {kmax}, 1;"));
            k.line(format!("min.u32 {pos}, {pos}, {tmp};"));
            k.line(format!("shr.u32 {tmp2}, {pos}, 4;"));
            k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
            k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
            k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
            k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
            k.line(format!(
                "and.b32 {tmp2}, {pos}, {};",
                FLASH_BLOCK_POSITIONS - 1
            ));
            k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            k.line(format!("mad.lo.u32 {tmp}, {part}, 8, {tmp};"));
            k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
            k.line(format!(
                "add.u64 {src_k}, {wide}, {};",
                if values { vp } else { kp }
            ));
            k.line(format!("mad.lo.u32 {dst}, {key}, {pitch}, {sbase};"));
            k.line(format!("mad.lo.u32 {dst}, {part}, 16, {dst};"));
            if values {
                k.line(format!("add.u32 {dst}, {dst}, {tile_bytes};"));
            }
            k.line(format!(
                "cp.async.cg.shared.global [{dst}], [{src_k}], 16, {size};"
            ));
        }
        k.line("cp.async.commit_group;");
    };
    // A half-precision cache overlaps the copies with the arithmetic: the first keys before the loop, a tile's values
    // while its scores are formed, the next tile's keys while its probabilities meet the values.
    if !e4m3 {
        copy_f16(&mut k, ts, false);
    }
    let next_ts = r(&mut k);

    k.label("TILES")?;
    k.line(format!("setp.ge.u32 {more}, {ts}, {kmax};"));
    k.line(format!("@{more} bra FINISH;"));
    // ---- the key and value tiles through the block table, positions past `kmax` zero-filled ----
    if e4m3 {
        E4m3TileStage {
            target,
            d,
            tile_bytes,
            parts,
            per_thread,
            pitch,
            tid,
            piece,
            key,
            part,
            pos,
            inside,
            size,
            tmp,
            tmp2,
            ta,
            tbase,
            blk,
            kv_heads,
            kvh,
            wide,
            src_k,
            src_v,
            dst,
            sbase,
            kp,
            vp,
            ts,
            kmax,
            e,
        }
        .emit(&mut k);
        k.line("bar.sync 0;");
    } else {
        copy_f16(&mut k, ts, true);
        // the tile's keys are in (its values may still be on their way)
        k.line("cp.async.wait_group 1;");
        k.line("bar.sync 0;");
    }
    // ---- S = Q K^T ----
    for c in &s {
        for reg in c {
            k.line(format!("mov.b32 {reg}, 0f00000000;"));
        }
    }
    {
        let kaddr = r(&mut k);
        k.line(format!("mad.lo.u32 {kaddr}, {g}, {pitch}, {sbase};"));
        k.line(format!("mad.lo.u32 {kaddr}, {t}, 4, {kaddr};"));
        for ks in 0..ksteps {
            for (nt, c) in s.iter().enumerate() {
                let off = nt as u32 * 8 * pitch + ks * 32;
                k.line(format!("ld.shared.b32 {}, [{kaddr}+{off}];", bfr[0]));
                k.line(format!("ld.shared.b32 {}, [{kaddr}+{}];", bfr[1], off + 16));
                k.mma_f16_m16n8k16_to(*c, afr[ks as usize], [bfr[0], bfr[1]], *c)?;
            }
        }
    }
    for c in &s {
        for reg in c {
            k.line(format!("mul.rn.f32 {reg}, {reg}, {scale2};"));
        }
    }
    if !e4m3 {
        // every warp has read the keys: the next tile's go in their place
        k.line("bar.sync 0;");
        k.line(format!("add.u32 {next_ts}, {ts}, {key_tile};"));
        copy_f16(&mut k, next_ts, false);
    }
    // ---- the mask: a visible -inf score is NaN first, so a non-finite input reaches the output and a masked key is
    // excluded; a key at or past the row's length scores -inf ----
    {
        let (key, bad) = (r(&mut k), p(&mut k));
        for (nt, c) in s.iter().enumerate() {
            for (i, reg) in c.iter().enumerate() {
                k.line(format!("setp.eq.f32 {bad}, {reg}, 0fFF800000;"));
                k.line(format!("@{bad} mov.b32 {reg}, 0f7FFFFFFF;"));
                k.line(format!("mad.lo.u32 {key}, {t}, 2, {ts};"));
                k.line(format!(
                    "add.u32 {key}, {key}, {};",
                    nt as u32 * 8 + (i as u32 & 1)
                ));
                k.line(format!(
                    "setp.ge.u32 {bad}, {key}, {};",
                    if i < 2 { len0 } else { len1 }
                ));
                k.line(format!("@{bad} mov.b32 {reg}, 0fFF800000;"));
            }
        }
    }
    // ---- online softmax ----
    let (tmax0, tmax1, mnew0, mnew1, alpha0, alpha1, msafe0, msafe1) = (
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
        fr(&mut k),
    );
    k.line(format!("mov.b32 {tmax0}, 0fFF800000;"));
    k.line(format!("mov.b32 {tmax1}, 0fFF800000;"));
    for c in &s {
        k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[0]));
        k.line(format!("max.f32 {tmax0}, {tmax0}, {};", c[1]));
        k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[2]));
        k.line(format!("max.f32 {tmax1}, {tmax1}, {};", c[3]));
    }
    for tm in [tmax0, tmax1] {
        for offset in [1u32, 2] {
            k.line(format!("mov.b32 {bits}, {tm};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("max.f32 {tm}, {tm}, {other};"));
        }
    }
    let neg_inf = p(&mut k);
    for (tmax, m, mnew, msafe, alpha) in [
        (tmax0, m0, mnew0, msafe0, alpha0),
        (tmax1, m1, mnew1, msafe1, alpha1),
    ] {
        k.line(format!("max.f32 {mnew}, {m}, {tmax};"));
        k.line(format!("setp.eq.f32 {neg_inf}, {mnew}, 0fFF800000;"));
        k.line(format!("selp.f32 {msafe}, 0f00000000, {mnew}, {neg_inf};"));
        k.line(format!("sub.rn.f32 {alpha}, {m}, {msafe};"));
        k.line(format!("ex2.approx.ftz.f32 {alpha}, {alpha};"));
        k.line(format!("mov.b32 {m}, {mnew};"));
    }
    for c in &s {
        for (i, reg) in c.iter().enumerate() {
            let msafe = if i < 2 { msafe0 } else { msafe1 };
            k.line(format!("sub.rn.f32 {reg}, {reg}, {msafe};"));
            k.line(format!("ex2.approx.ftz.f32 {reg}, {reg};"));
        }
    }
    k.line(format!("mul.rn.f32 {l0}, {l0}, {alpha0};"));
    k.line(format!("mul.rn.f32 {l1}, {l1}, {alpha1};"));
    for c in &s {
        k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[0]));
        k.line(format!("add.rn.f32 {l0}, {l0}, {};", c[1]));
        k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[2]));
        k.line(format!("add.rn.f32 {l1}, {l1}, {};", c[3]));
    }
    for c in &o {
        k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[0], c[0]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha0};", c[1], c[1]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[2], c[2]));
        k.line(format!("mul.rn.f32 {}, {}, {alpha1};", c[3], c[3]));
    }
    // ---- P as half A fragments ----
    for (kk, frag) in pfr.iter().enumerate() {
        let (lo, hi) = (&s[2 * kk], &s[2 * kk + 1]);
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[0], lo[1], lo[0]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[1], lo[3], lo[2]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[2], hi[1], hi[0]
        ));
        k.line(format!(
            "cvt.rn.f16x2.f32 {}, {}, {};",
            frag[3], hi[3], hi[2]
        ));
    }
    if !e4m3 {
        // the tile's values are in (the next keys may still be on their way)
        k.line("cp.async.wait_group 1;");
        k.line("bar.sync 0;");
    }
    // ---- the tiles' masked values by select, never by a product (the review of 963bbe2b8, its High 3): a value at a key
    // some row of the block masks is written zero where it is not finite, so a zero probability never meets a NaN or an
    // infinity; whether the tile held one is the block's, and the rows that see such a key take it below ----
    let unclean = match shortest {
        Some(shortest) => {
            let (region, bad, found, any) = (p(&mut k), p(&mut k), p(&mut k), p(&mut k));
            let words = [r(&mut k), r(&mut k), r(&mut k), r(&mut k)];
            let (exponent, at) = (r(&mut k), r(&mut k));
            k.line(format!("setp.ne.u32 {found}, 0, 0;"));
            for j in 0..per_thread {
                k.line(format!("add.u32 {piece}, {tid}, {};", 128 * j));
                emit_piece_split(&mut k, key, part, piece, parts);
                k.line(format!("add.u32 {pos}, {ts}, {key};"));
                k.line(format!("setp.ge.u32 {region}, {pos}, {shortest};"));
                k.line(format!("mad.lo.u32 {at}, {key}, {pitch}, {vbase};"));
                k.line(format!("mad.lo.u32 {at}, {part}, 16, {at};"));
                k.line(format!(
                    "@{region} ld.shared.v4.b32 {{{},{},{},{}}}, [{at}];",
                    words[0], words[1], words[2], words[3]
                ));
                for word in &words {
                    for (field, keep) in [(0x7C00_u32, 0xFFFF_0000_u32), (0x7C00_0000, 0x0000_FFFF)]
                    {
                        k.line(format!("and.b32 {exponent}, {word}, {field};"));
                        k.line(format!(
                            "setp.eq.and.u32 {bad}, {exponent}, {field}, {region};"
                        ));
                        k.line(format!("@{bad} and.b32 {word}, {word}, {keep};"));
                        k.line(format!("or.pred {found}, {found}, {bad};"));
                    }
                }
                k.line(format!(
                    "@{region} st.shared.v4.b32 [{at}], {{{},{},{},{}}};",
                    words[0], words[1], words[2], words[3]
                ));
            }
            // every thread's writes in, and whether any thread found one
            k.line(format!("bar.red.or.pred {any}, 0, {found};"));
            Some(any)
        }
        None => None,
    };
    // ---- O += P V ----
    {
        let (m, rr, vaddr, base) = (r(&mut k), r(&mut k), r(&mut k), r(&mut k));
        k.line(format!("shr.u32 {m}, {lane}, 3;"));
        k.line(format!("and.b32 {rr}, {lane}, 7;"));
        k.line(format!("and.b32 {tmp}, {m}, 1;"));
        k.line(format!("mad.lo.u32 {tmp}, {tmp}, 8, {rr};"));
        k.line(format!("mad.lo.u32 {base}, {tmp}, {pitch}, {vbase};"));
        k.line(format!("shr.u32 {tmp}, {m}, 1;"));
        k.line(format!("mad.lo.u32 {base}, {tmp}, 16, {base};"));
        for (kk, frag) in pfr.iter().enumerate() {
            for ndp in 0..d / 16 {
                let off = kk as u32 * 16 * pitch + ndp * 32;
                k.line(format!("add.u32 {vaddr}, {base}, {off};"));
                k.line(format!(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {{{},{},{},{}}}, [{vaddr}];",
                    bfr[0], bfr[1], bfr[2], bfr[3]
                ));
                k.mma_f16_m16n8k16_to(
                    o[2 * ndp as usize],
                    *frag,
                    [bfr[0], bfr[1]],
                    o[2 * ndp as usize],
                )?;
                k.mma_f16_m16n8k16_to(
                    o[2 * ndp as usize + 1],
                    *frag,
                    [bfr[2], bfr[3]],
                    o[2 * ndp as usize + 1],
                )?;
            }
        }
    }
    if let (Some(any), Some(shortest)) = (unclean, shortest) {
        // ---- a cleared value a row sees: the row's element is NaN, whatever its probability, as a product would
        // make it; a masked key's value reaches no row ----
        let (at, end, element) = (r(&mut k), r(&mut k), r(&mut k));
        let (done, sees0, sees1, lo, hi, both) = (
            p(&mut k),
            p(&mut k),
            p(&mut k),
            p(&mut k),
            p(&mut k),
            p(&mut k),
        );
        let source = rd(&mut k);
        k.line(format!("@!{any} bra UNCLEAN_DONE;"));
        k.line(format!("max.u32 {at}, {ts}, {shortest};"));
        k.line(format!("add.u32 {end}, {ts}, {key_tile};"));
        k.line(format!("min.u32 {end}, {end}, {kmax};"));
        k.label("UNCLEAN_KEY")?;
        k.line(format!("setp.ge.u32 {done}, {at}, {end};"));
        k.line(format!("@{done} bra UNCLEAN_DONE;"));
        k.line(format!("setp.lt.u32 {sees0}, {at}, {len0};"));
        k.line(format!("setp.lt.u32 {sees1}, {at}, {len1};"));
        // the key's value row through the block table, this lane's two columns of each eight
        k.line(format!("shr.u32 {tmp2}, {at}, 4;"));
        k.line(format!("mad.wide.u32 {ta}, {tmp2}, 4, {tbase};"));
        k.line(format!("ld.global.nc.u32 {blk}, [{ta}];"));
        k.line(format!("mad.lo.u32 {tmp}, {blk}, {kv_heads}, {kvh};"));
        k.line(format!("shl.b32 {tmp}, {tmp}, 4;"));
        k.line(format!(
            "and.b32 {tmp2}, {at}, {};",
            FLASH_BLOCK_POSITIONS - 1
        ));
        k.line(format!("add.u32 {tmp}, {tmp}, {tmp2};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
        k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
        k.line(format!("mul.wide.u32 {wide}, {tmp}, 2;"));
        k.line(format!("add.u64 {source}, {wide}, {vp};"));
        for (nd, c) in o.iter().enumerate() {
            k.line(format!(
                "ld.global.nc.b32 {element}, [{source}+{}];",
                nd as u32 * 16
            ));
            k.line(format!("and.b32 {tmp}, {element}, 0x7C00;"));
            k.line(format!("setp.eq.u32 {lo}, {tmp}, 0x7C00;"));
            k.line(format!("and.b32 {tmp}, {element}, 0x7C000000;"));
            k.line(format!("setp.eq.u32 {hi}, {tmp}, 0x7C000000;"));
            for (column, sees, reg) in [
                (lo, sees0, c[0]),
                (hi, sees0, c[1]),
                (lo, sees1, c[2]),
                (hi, sees1, c[3]),
            ] {
                k.line(format!("and.pred {both}, {column}, {sees};"));
                k.line(format!("@{both} mov.b32 {reg}, 0f7FFFFFFF;"));
            }
        }
        k.line(format!("add.u32 {at}, {at}, 1;"));
        k.line("bra UNCLEAN_KEY;");
        k.label("UNCLEAN_DONE")?;
    }
    k.line("bar.sync 0;");
    k.line(format!("add.u32 {ts}, {ts}, {key_tile};"));
    k.line("bra TILES;");

    // ---- the sums over the quad, the output divided, stored for the rows the tile holds ----
    k.label("FINISH")?;
    if !e4m3 {
        // the copy of the keys past the last tile, never read
        k.line("cp.async.wait_all;");
    }
    for l in [l0, l1] {
        for offset in [1u32, 2] {
            k.line(format!("mov.b32 {bits}, {l};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other_bits}, {bits}, {offset}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {other}, {other_bits};"));
            k.line(format!("add.rn.f32 {l}, {l}, {other};"));
        }
    }
    let (inv0, inv1) = (fr(&mut k), fr(&mut k));
    k.line(format!("rcp.rn.f32 {inv0}, {l0};"));
    k.line(format!("rcp.rn.f32 {inv1}, {l1};"));
    // the values' fold, once, in the rows' normalisation ([`ScaleFold`])
    if let Some(fold) = e.fold {
        k.line(format!("mul.rn.f32 {inv0}, {inv0}, {};", fold.folds[1]));
        k.line(format!("mul.rn.f32 {inv1}, {inv1}, {};", fold.folds[1]));
    }
    {
        let (a0, a1) = (rd(&mut k), rd(&mut k));
        for (gr, a) in [(gr0, a0), (gr1, a1)] {
            k.line(format!("mad.lo.u32 {tmp}, {gr}, {q_heads}, {head};"));
            k.line(format!("mul.lo.u32 {tmp}, {tmp}, {d};"));
            k.line(format!("mad.lo.u32 {tmp}, {t}, 2, {tmp};"));
            // an `f32` output, or the tiles' `f16` one
            k.line(format!(
                "mad.wide.u32 {a}, {tmp}, {}, {out};",
                if tiled { 2 } else { 4 }
            ));
        }
        let pair = tiled.then(|| r(&mut k));
        let finite = tiled.then(|| p(&mut k));
        for (nd, c) in o.iter().enumerate() {
            k.line(format!("mul.rn.f32 {}, {}, {inv0};", c[0], c[0]));
            k.line(format!("mul.rn.f32 {}, {}, {inv0};", c[1], c[1]));
            k.line(format!("mul.rn.f32 {}, {}, {inv1};", c[2], c[2]));
            k.line(format!("mul.rn.f32 {}, {}, {inv1};", c[3], c[3]));
            for (ok, a, lo, hi) in [(ok0, a0, c[0], c[1]), (ok1, a1, c[2], c[3])] {
                if let (Some(pair), Some(finite)) = (pair, finite) {
                    let off = nd as u32 * 16;
                    // an element that met a number that is not finite stores one NaN, whichever road made it (an
                    // infinity of a product, or the NaN above), so a seat's state does not depend on its pass's cut
                    for reg in [lo, hi] {
                        k.line(format!("testp.finite.f32 {finite}, {reg};"));
                        k.line(format!("@!{finite} mov.b32 {reg}, 0f7FFFFFFF;"));
                    }
                    k.line(format!("cvt.rn.f16x2.f32 {pair}, {hi}, {lo};"));
                    k.line(format!("@{ok} st.global.b32 [{a}+{off}], {pair};"));
                } else {
                    let off = nd as u32 * 32;
                    k.line(format!(
                        "@{ok} st.global.v2.f32 [{a}+{off}], {{{lo},{hi}}};"
                    ));
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_flash_kernels_build_for_every_served_head_width_and_refuse_the_others() {
        for d in [176, 208, 240] {
            assert!(!paged_flash_supports(d), "{d}");
            assert!(paged_flash_prompt_f16(Target::Sm86, d).is_err(), "{d}");
        }
        for d in (64..=256).step_by(16).filter(|d| paged_flash_supports(*d)) {
            for target in [Target::Sm86, Target::Sm121a] {
                for kernel in [
                    paged_flash_prompt_f16(target, d),
                    paged_flash_prompt_e4m3(target, d),
                    crate::emitter::kernels::paged_flash_split::paged_flash_prompt_split_f16(
                        target,
                        d,
                        AttentionAccumulate::F32,
                    ),
                    crate::emitter::kernels::paged_flash_split::paged_flash_prompt_split_e4m3(
                        target,
                        d,
                        AttentionAccumulate::F32,
                        crate::emitter::kernels::paged_flash_split::CodePowers::Scales,
                    ),
                    crate::emitter::kernels::paged_flash_split::paged_flash_prompt_split_e4m3(
                        target,
                        d,
                        AttentionAccumulate::F32,
                        crate::emitter::kernels::paged_flash_split::CodePowers::Halves,
                    ),
                    crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_f16(
                        target,
                        d,
                        AttentionAccumulate::F32,
                    ),
                    crate::emitter::kernels::paged_flash_decode::paged_flash_decode_split_e4m3(
                        target,
                        d,
                        AttentionAccumulate::F32,
                    ),
                ] {
                    kernel.expect("builds");
                }
            }
        }
        // pieces of a key tile: shifted where the count to a row is a power of two, else divided
        for (parts, shifted) in [(8, true), (10, false), (14, false), (16, true)] {
            let mut k = KernelBuilder::new(Target::Sm86, "piece_split").expect("a builder");
            let (key, part, piece) = (
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
                k.reg(RegClass::B32),
            );
            emit_piece_split(&mut k, key, part, piece, parts);
            k.line("ret;");
            let text = k.finish().expect("a kernel").image.text().to_owned();
            assert_eq!(text.contains("shr.u32"), shifted, "{parts}");
            assert_eq!(text.contains("div.u32"), !shifted, "{parts}");
        }
        for refused in [0, 16, 32, 48, 72, 100, 264, 320] {
            assert!(!paged_flash_supports(refused), "{refused}");
        }
        // the tile origin is one rule of the width: 64 positions up to 144, 32 above
        assert_eq!(
            (key_tile(128), key_tile(144), key_tile(160), key_tile(256)),
            (64, 64, 32, 32)
        );
    }

    #[test]
    fn the_paged_flash_kernel_builds_for_its_head_widths() {
        for d in [64, 128] {
            let kernel = paged_flash_prompt_f16(Target::Sm121a, d).expect("builds");
            assert_eq!(kernel.descriptor.bounds.exact_block, Some([128, 1, 1]));
            let e4m3 = paged_flash_prompt_e4m3(Target::Sm121a, d).expect("builds");
            assert!(e4m3.image.text().contains("cvt.rn.f16x2.e4m3x2"));
            let portable = paged_flash_prompt_e4m3(Target::Sm86, d).expect("builds");
            assert!(!portable.image.text().contains("e4m3x2"));
        }
        let wide = paged_flash_prompt_f16(Target::Sm121a, 256).expect("builds");
        assert!(wide.image.text().contains("paged_flash_prompt_f16_d256"));
        assert!(paged_flash_prompt_f16(Target::Sm121a, 72).is_err());
        assert!(!paged_flash_supports(72));
    }

    #[test]
    fn the_launch_covers_every_tile_of_every_seat() {
        assert_eq!(
            paged_flash_launch_config(256 * 3, 256, 32)
                .expect("a launch")
                .grid,
            [32, 12, 1]
        );
        assert_eq!(
            paged_flash_launch_config(130, 130, 8)
                .expect("a launch")
                .grid,
            [8, 3, 1]
        );
        assert!(paged_flash_launch_config(10, 4, 8).is_none());
    }

    #[test]
    fn a_packed_pass_is_cut_in_tiles_of_one_seat() {
        // three seats of 3, 130 and 1 rows: cut where the seat changes and at 64 rows
        let mut firsts = vec![0u32; 3];
        firsts.extend(std::iter::repeat_n(40, 130));
        firsts.push(80);
        assert_eq!(
            paged_flash_tiles(&firsts).expect("tiles"),
            vec![[0, 3], [3, 64], [67, 64], [131, 2], [133, 1]]
        );
        // a seat's rows seen again after another's are refused
        assert!(paged_flash_tiles(&[0, 0, 40, 0]).is_none());
        assert_eq!(
            paged_flash_tiles_launch_config(5, 16)
                .expect("a launch")
                .grid,
            [16, 5, 1]
        );
        assert!(paged_flash_tiles_launch_config(0, 16).is_none());
        for target in [Target::Sm86, Target::Sm121a] {
            let tiles = paged_flash_prompt_tiles_f16(target, 128).expect("builds");
            let text = tiles.image.text();
            assert!(text.contains("paged_flash_prompt_tiles_f16_d128"));
            assert!(text.contains("st.global.b32") && !text.contains("st.global.v2.f32"));
        }
    }
}
