// =============================================================================
// File: sampled_pick.rs
// Description: The sampled pick of each logits row (ABI 45, group 42): `SampledPickRepr::of_row` on the card, bit for
//              bit. One block of 256 threads a row; every step is an integer or a correctly rounded `f32`
//              operation, so the card and the host agree on every bit and the order of a block's sums is free.
// Example: sampled_pick_f32(Target::Sm121a)?
// =============================================================================

//! **The decomposition of the definition.** Thread `t` of the block is draw lane `t` (the definition's draw order is
//! `(index mod 256, index div 256)`, the order of 256 threads each walking its own strided elements), so the first
//! element at which the running weight passes the draw point is found by a scan of the lanes' sums and one walk
//! of the lane that holds the point.
//!
//! 1. **Peak**: the largest element, the lowest index holding it, and any `NaN` or positive infinity in the row
//!    (the no-token record); a row with nothing above negative infinity answers none too.
//! 2. **Weights**: `sampled_weight` per element, summed in `u64` (`total`) and counted (`candidates`).
//! 3. **Rounds** `0..32`: the draw `counter_draw(seed, round, position)`, the point `(bits * eligible) >> 64`, the
//!    eligible weight summed per lane, the lanes scanned, the element found by the lane that holds the point, the
//!    weight and count ranked before it summed over the block, and the nucleus test. A refused element
//!    narrows the eligible set to those ranked before it.
//! 4. After 32 refusals (or an eligible weight of zero) the answer is the peak with `draws = 33`.
//!
//! **The soft-cap** (ABI 71, `sampled-soft-cap`): a record that carries a model's cap has its row read through
//! `tenta_numerics::tenta_soft_cap` (`tenta-soft-cap` v2 over `tenta-tanh-f32` v1). [`sampled_soft_cap_f32`], launched
//! over the same records just before the pick, caps each such row in place, each element once, every step one `.rn`
//! binary32 operation of the definition in its order (never fused), with [`SOFT_CAP_BLOCKS_A_ROW`] blocks a row so the
//! pass spreads over the card; the pick then reads the capped row. A capped record's row is therefore its own: a
//! launch names each row once where any record carries a cap (`SampledPicker`'s check), and the row holds the capped
//! values afterwards. A record without a cap leaves its row as it is.
//!
//! Launch: block `(256, 1, 1)`, grid `(rows, 1, 1)`. Block `b` reads the 40-byte parameter record `params + 40 b`
//! ([`params_record`]) and the logits row that record names, and writes the 16-byte `SampledPickRepr` at
//! `out + 16 b`. The scale `log2(e) / temperature` and the nucleus mass in `2^-24` units arrive already computed
//! by the host, so the one division and the one rounding are the definition's own.

use crate::emitter::kernels::graph_program::{emit_horner_f32, f32_literal as literal};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_device::plugin::repr::{
    SAMPLED_DRAW_LANES, SAMPLED_DRAW_ROUNDS, SAMPLED_WEIGHT_POLYNOMIAL, SamplingParamsRepr,
};
use tenta_numerics::{
    TANH_F32_EXP_COEFFICIENTS, TANH_F32_INV_LN2_BITS, TANH_F32_LN2_HI_BITS, TANH_F32_LN2_LO_BITS,
    TANH_F32_NEAR_BITS, TANH_F32_NEAR_COEFFICIENTS, TANH_F32_SATURATION_BITS, TANH_F32_SMALL_BITS,
};

/// Threads a block: one per draw lane.
pub const BLOCK_THREADS: u32 = SAMPLED_DRAW_LANES as u32;

/// Bytes of one parameter record.
pub const PARAMS_BYTES: usize = 40;

/// Bytes of one answered record (`SampledPickRepr`).
pub const SAMPLED_RECORD_BYTES: usize = 16;

/// The 40-byte record block `b` of a launch reads: `[scale bits, mass, top_k, logits row, seed, position, soft-cap
/// bits, zero]`, the scale and the mass as [`SamplingParamsRepr::scale`] and [`SamplingParamsRepr::mass`] give them,
/// `row` the index of the logits row the pick is made over, the position the generator counter of that row, the
/// soft-cap the record's own (positive zero: none).
#[must_use]
pub fn params_record(params: &SamplingParamsRepr, row: u32) -> [u8; PARAMS_BYTES] {
    let mut record = [0u8; PARAMS_BYTES];
    record[0..4].copy_from_slice(&params.scale().to_bits().to_le_bytes());
    record[4..8].copy_from_slice(&params.mass().to_le_bytes());
    record[8..12].copy_from_slice(&params.top_k.to_le_bytes());
    record[12..16].copy_from_slice(&row.to_le_bytes());
    record[16..24].copy_from_slice(&params.seed.to_le_bytes());
    record[24..32].copy_from_slice(&params.position.to_le_bytes());
    record[32..36].copy_from_slice(&params.soft_cap.to_bits().to_le_bytes());
    record
}

/// Blocks of [`BLOCK_THREADS`] the soft-cap pass gives one row (fewer where the row is narrower): a 262,144-word
/// row is 16 words a thread.
pub const SOFT_CAP_BLOCKS_A_ROW: u32 = 64;

/// The launch of [`sampled_soft_cap_f32`] for `rows` records over rows of `width`.
#[must_use]
pub fn soft_cap_launch_config(rows: u32, width: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [
            width
                .div_ceil(BLOCK_THREADS)
                .clamp(1, SOFT_CAP_BLOCKS_A_ROW),
            rows,
            1,
        ],
        block: [BLOCK_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch for `rows` sampled rows.
#[must_use]
pub fn launch_config(rows: u32) -> Option<LaunchConfig> {
    (rows > 0).then_some(LaunchConfig {
        grid: [rows, 1, 1],
        block: [BLOCK_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

// Shared memory map (bytes).
const SMEM_PEAK: u32 = 0; // 8 warps x (value, index, bad, pad)
const SMEM_SUM: u32 = 128; // 8 x u64
const SMEM_COUNT: u32 = 192; // 8 x u32
const SMEM_SCAN: u32 = 224; // 8 x u64
const SMEM_BEFORE: u32 = 288; // 8 x u64
const SMEM_BEFORE_COUNT: u32 = 352; // 8 x u32
const SMEM_DRAWN: u32 = 384; // u32
const SMEM_BYTES: u32 = 512;

pub(super) const NONE: &str = "0xffffffff";

pub(super) struct Gen {
    k: KernelBuilder,
    labels: u32,
}

impl Gen {
    pub(super) fn new(k: KernelBuilder) -> Self {
        Self { k, labels: 0 }
    }
    pub(super) fn finish(self) -> Result<PtxKernel, EmitError> {
        self.k.finish()
    }
    pub(super) fn b32(&mut self) -> Reg {
        self.k.reg(RegClass::B32)
    }
    pub(super) fn b64(&mut self) -> Reg {
        self.k.reg(RegClass::B64)
    }
    pub(super) fn f32(&mut self) -> Reg {
        self.k.reg(RegClass::F32)
    }
    pub(super) fn pred(&mut self) -> Reg {
        self.k.reg(RegClass::Pred)
    }
    pub(super) fn line(&mut self, text: impl Into<String>) {
        self.k.line(text);
    }
    pub(super) fn label_name(&mut self, stem: &str) -> String {
        self.labels += 1;
        format!("{stem}_{}", self.labels)
    }
    pub(super) fn place(&mut self, name: &str) -> Result<(), EmitError> {
        self.k.label(name)?;
        Ok(())
    }

    /// Runs `body(index, value)` over a thread's own elements `thread, thread + 256, ...` of the row, in their order. The
    /// loads of [`AHEAD`] elements go out together, so a thread waits for memory once for all of them; the elements past the
    /// last whole group go one at a time.
    pub(super) fn strided(
        &mut self,
        stem: &str,
        row: &Elements,
        mut body: impl FnMut(&mut Self, Reg, Reg) -> Result<(), EmitError>,
    ) -> Result<(), EmitError> {
        let (index, last, past) = (self.b32(), self.b32(), self.pred());
        let (at, own) = (self.b64(), self.b32());
        let values: [Reg; AHEAD as usize] = std::array::from_fn(|_| self.f32());
        self.line(format!("mov.u32 {index}, {};", row.thread));
        for ahead in [AHEAD, 1] {
            let (turn, done) = (self.label_name(stem), self.label_name(stem));
            self.place(&turn)?;
            let reach = (ahead - 1) * BLOCK_THREADS;
            self.line(format!("add.u32 {last}, {index}, {reach};"));
            self.line(format!("setp.ge.u32 {past}, {last}, {};", row.width));
            self.line(format!("@{past} bra {done};"));
            self.line(format!("mad.wide.u32 {at}, {index}, 4, {};", row.at));
            for (step, value) in (0..ahead).zip(values) {
                let bytes = 4 * BLOCK_THREADS * step;
                self.line(format!("ld.global.f32 {value}, [{at}+{bytes}];"));
            }
            for (step, value) in (0..ahead).zip(values) {
                self.line(format!("add.u32 {own}, {index}, {};", BLOCK_THREADS * step));
                body(self, own, value)?;
            }
            self.line(format!(
                "add.u32 {index}, {index}, {};",
                BLOCK_THREADS * ahead
            ));
            self.line(format!("bra {turn};"));
            self.place(&done)?;
        }
        Ok(())
    }
}

/// The elements of a row a thread reads before it computes over them.
const AHEAD: u32 = 16;

/// A row of logits at an address, and the thread that reads its share of it.
pub(super) struct Elements {
    pub(super) thread: Reg,
    pub(super) at: Reg,
    pub(super) width: Reg,
}

/// The scratch registers one inlined weight computation uses, reused by every inlining.
pub(super) struct WeightRegs {
    d: Reg,
    pub(super) z: Reg,
    ok: Reg,
    n: Reg,
    f: Reg,
    q: Reg,
    ni: Reg,
    e: Reg,
    pw: Reg,
    pr: Reg,
    pub(super) w: Reg,
    coefficients: [Reg; 5],
    peak: Reg,
    scale: Reg,
}

impl WeightRegs {
    pub(super) fn new(g: &mut Gen, peak: Reg, scale: Reg) -> Self {
        let regs = Self {
            d: g.f32(),
            z: g.f32(),
            ok: g.pred(),
            n: g.f32(),
            f: g.f32(),
            q: g.f32(),
            ni: g.b32(),
            e: g.b32(),
            pw: g.f32(),
            pr: g.f32(),
            w: g.b32(),
            coefficients: [g.f32(), g.f32(), g.f32(), g.f32(), g.f32()],
            peak,
            scale,
        };
        for (reg, bits) in regs.coefficients.iter().zip(SAMPLED_WEIGHT_POLYNOMIAL) {
            g.line(format!("mov.b32 {reg}, 0f{bits:08X};"));
        }
        regs
    }

    /// Emits `sampled_weight(value, peak, scale)` into `self.w`.
    pub(super) fn emit(&self, g: &mut Gen, value: Reg) {
        let Self {
            d,
            z,
            ok,
            n,
            f,
            q,
            ni,
            e,
            pw,
            pr,
            w,
            coefficients: [c1, c2, c3, c4, c5],
            peak,
            scale,
        } = self;
        g.line(format!("sub.rn.f32 {d}, {value}, {peak};"));
        g.line(format!("mul.rn.f32 {z}, {d}, {scale};"));
        // zero below 2^-31 of the peak, and for a number that is not one
        g.line(format!("setp.ge.f32 {ok}, {z}, 0fC1F80000;"));
        g.line(format!("cvt.rmi.f32.f32 {n}, {z};"));
        g.line(format!("sub.rn.f32 {f}, {z}, {n};"));
        g.line(format!("fma.rn.f32 {q}, {c5}, {f}, {c4};"));
        g.line(format!("fma.rn.f32 {q}, {q}, {f}, {c3};"));
        g.line(format!("fma.rn.f32 {q}, {q}, {f}, {c2};"));
        g.line(format!("fma.rn.f32 {q}, {q}, {f}, {c1};"));
        g.line(format!("fma.rn.f32 {q}, {q}, {f}, 0f3F800000;"));
        g.line(format!("cvt.rzi.s32.f32 {ni}, {n};"));
        g.line(format!("add.s32 {e}, {ni}, 158;"));
        g.line(format!("shl.b32 {e}, {e}, 23;"));
        g.line(format!("mov.b32 {pw}, {e};"));
        g.line(format!("mul.rn.f32 {pr}, {q}, {pw};"));
        g.line(format!("cvt.rzi.u32.f32 {w}, {pr};"));
        g.line(format!("selp.b32 {w}, {w}, 0, {ok};"));
    }
}

/// `1.5 * 2^23`: `(h + it) - it` rounds a binary32 `h` below `2^22` to an integer, ties to even (`tenta-tanh-f32` v1).
const ROUNDING_SHIFT_BITS: u32 = 0x4B40_0000;

/// Emits `y = tenta_numerics::tenta_soft_cap(x, cap)` for a `cap` above zero (`tenta-soft-cap` v2): `x` itself where it
/// is not finite, otherwise `cap * tenta_tanh_f32(x / cap)`, each step of `tenta_tanh_f32` one `.rn` binary32 operation
/// in the definition's order, never fused (an `.rn` operation is never contracted into a fused multiply-add). The far
/// form is branched around where a lane does not take it, so a warp whose lanes all lie below 0.625 skips it.
fn emit_soft_cap(g: &mut Gen, x: Reg, cap: Reg, y: Reg) -> Result<(), EmitError> {
    let (t, a, z, p, w) = (g.f32(), g.f32(), g.f32(), g.f32(), g.f32());
    let (bits, magnitude, sign) = (g.b32(), g.b32(), g.b32());
    let (finite, small, far, below_saturation, saturated) =
        (g.pred(), g.pred(), g.pred(), g.pred(), g.pred());
    g.line(format!("testp.finite.f32 {finite}, {x};"));
    // t = x / cap, one IEEE quotient; a = |t|, its sign kept apart
    g.line(format!("div.rn.f32 {t}, {x}, {cap};"));
    g.line(format!("mov.b32 {bits}, {t};"));
    g.line(format!("and.b32 {magnitude}, {bits}, 0x7FFFFFFF;"));
    g.line(format!("and.b32 {sign}, {bits}, 0x80000000;"));
    g.line(format!("mov.b32 {a}, {magnitude};"));
    // the near form, a + (a z) P(z), z = a a
    g.line(format!("mul.rn.f32 {z}, {a}, {a};"));
    emit_horner_f32(&mut g.k, p, z, &TANH_F32_NEAR_COEFFICIENTS);
    g.line(format!("mul.rn.f32 {w}, {a}, {z};"));
    g.line(format!("mul.rn.f32 {w}, {w}, {p};"));
    g.line(format!("add.rn.f32 {y}, {a}, {w};"));
    // below 2^-12 the answer is a (the magnitudes are compared as the bits of non-negative numbers)
    g.line(format!(
        "setp.lt.u32 {small}, {magnitude}, {TANH_F32_SMALL_BITS};"
    ));
    g.line(format!("@{small} mov.f32 {y}, {a};"));
    // the far form, 1 - 2 / (exp(2a) + 1), from 0.625 to below the saturation
    g.line(format!(
        "setp.ge.u32 {far}, {magnitude}, {TANH_F32_NEAR_BITS};"
    ));
    g.line(format!(
        "setp.lt.u32 {below_saturation}, {magnitude}, {TANH_F32_SATURATION_BITS};"
    ));
    g.line(format!("and.pred {far}, {far}, {below_saturation};"));
    let near = g.label_name("soft_cap_near");
    g.line(format!("@!{far} bra {near};"));
    let (u, h, k, m, r, s, q, e) = (
        g.f32(),
        g.f32(),
        g.f32(),
        g.f32(),
        g.f32(),
        g.f32(),
        g.f32(),
        g.f32(),
    );
    let power = g.b32();
    let shift = literal(ROUNDING_SHIFT_BITS);
    g.line(format!("add.rn.f32 {u}, {a}, {a};"));
    g.line(format!(
        "mul.rn.f32 {h}, {u}, {};",
        literal(TANH_F32_INV_LN2_BITS)
    ));
    g.line(format!("add.rn.f32 {k}, {h}, {shift};"));
    g.line(format!("sub.rn.f32 {k}, {k}, {shift};"));
    g.line(format!(
        "mul.rn.f32 {m}, {k}, {};",
        literal(TANH_F32_LN2_HI_BITS)
    ));
    g.line(format!("sub.rn.f32 {r}, {u}, {m};"));
    g.line(format!(
        "mul.rn.f32 {m}, {k}, {};",
        literal(TANH_F32_LN2_LO_BITS)
    ));
    g.line(format!("sub.rn.f32 {r}, {r}, {m};"));
    g.line(format!("mul.rn.f32 {s}, {r}, {r};"));
    emit_horner_f32(&mut g.k, q, r, &TANH_F32_EXP_COEFFICIENTS);
    g.line(format!("mul.rn.f32 {q}, {s}, {q};"));
    g.line(format!("add.rn.f32 {q}, {r}, {q};"));
    g.line(format!("add.rn.f32 {q}, 0f3F800000, {q};"));
    // 2^k, k in 1..=28: an exact power of two, so the product only scales
    g.line(format!("cvt.rzi.s32.f32 {power}, {k};"));
    g.line(format!("add.s32 {power}, {power}, 127;"));
    g.line(format!("shl.b32 {power}, {power}, 23;"));
    g.line(format!("mov.b32 {e}, {power};"));
    g.line(format!("mul.rn.f32 {e}, {q}, {e};"));
    g.line(format!("add.rn.f32 {e}, {e}, 0f3F800000;"));
    g.line(format!("div.rn.f32 {e}, 0f40000000, {e};"));
    g.line(format!("sub.rn.f32 {y}, 0f3F800000, {e};"));
    g.place(&near)?;
    // from 9.5 (and an infinite quotient) the answer is 1
    g.line(format!(
        "setp.ge.u32 {saturated}, {magnitude}, {TANH_F32_SATURATION_BITS};"
    ));
    g.line(format!("@{saturated} mov.f32 {y}, 0f3F800000;"));
    // the sign of t put back, then the one product
    g.line(format!("mov.b32 {bits}, {y};"));
    g.line(format!("or.b32 {bits}, {bits}, {sign};"));
    g.line(format!("mov.b32 {y}, {bits};"));
    g.line(format!("mul.rn.f32 {y}, {cap}, {y};"));
    g.line(format!("selp.f32 {y}, {y}, {x}, {finite};"));
    Ok(())
}

/// Emits a butterfly sum of a `u64` over the warp: every lane ends with the warp's sum.
fn warp_sum_u64(g: &mut Gen, value: Reg, lo: Reg, hi: Reg, lo2: Reg, hi2: Reg, other: Reg) {
    for offset in [16, 8, 4, 2, 1] {
        g.line(format!("mov.b64 {{{lo}, {hi}}}, {value};"));
        g.line(format!(
            "shfl.sync.bfly.b32 {lo2}, {lo}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!(
            "shfl.sync.bfly.b32 {hi2}, {hi}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!("mov.b64 {other}, {{{lo2}, {hi2}}};"));
        g.line(format!("add.u64 {value}, {value}, {other};"));
    }
}

/// Emits a butterfly sum of a `u32` over the warp.
fn warp_sum_u32(g: &mut Gen, value: Reg, other: Reg) {
    for offset in [16, 8, 4, 2, 1] {
        g.line(format!(
            "shfl.sync.bfly.b32 {other}, {value}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!("add.u32 {value}, {value}, {other};"));
    }
}

/// `split_mix64` of `value` in place (`scratch` a free `b64`).
pub(super) fn split_mix(g: &mut Gen, value: Reg, scratch: Reg) {
    g.line(format!("shr.u64 {scratch}, {value}, 30;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
    g.line(format!("mul.lo.u64 {value}, {value}, 0xbf58476d1ce4e5b9;"));
    g.line(format!("shr.u64 {scratch}, {value}, 27;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
    g.line(format!("mul.lo.u64 {value}, {value}, 0x94d049bb133111eb;"));
    g.line(format!("shr.u64 {scratch}, {value}, 31;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
}

/// Builds `sampled_soft_cap_f32`: the soft-cap of each capped record's row, in place.
///
/// Launch ([`soft_cap_launch_config`]): block `(256, 1, 1)`, grid `(blocks a row, records, 1)`. The blocks of
/// `blockIdx.y = b` read the record `params + 40 b` ([`params_record`]); where its soft-cap is zero they return, else
/// thread `t` of block `x` replaces element `i` of the row the record names by `tenta_soft_cap(x_i, cap)` for every
/// `i = x * 256 + t + k * (blocks a row * 256)` below `width`.
///
/// # Errors
/// Only a builder error.
pub fn sampled_soft_cap_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "sampled_soft_cap_f32")?;
    k.exact_block([BLOCK_THREADS, 1, 1])?;
    k.param("logits", ArgKind::Ptr)?;
    k.param("params", ArgKind::Ptr)?;
    k.param("width", ArgKind::U32)?;
    let (logits, params, width) = (
        k.ld_param("logits")?,
        k.ld_param("params")?,
        k.ld_param("width")?,
    );
    let mut g = Gen { k, labels: 0 };
    let (tid, block, blocks, record_index) = (g.b32(), g.b32(), g.b32(), g.b32());
    g.line(format!("mov.u32 {tid}, %tid.x;"));
    g.line(format!("mov.u32 {block}, %ctaid.x;"));
    g.line(format!("mov.u32 {blocks}, %nctaid.x;"));
    g.line(format!("mov.u32 {record_index}, %ctaid.y;"));
    let (record, row, a) = (g.b64(), g.b64(), g.b64());
    g.line(format!(
        "mad.wide.u32 {record}, {record_index}, {PARAMS_BYTES}, {params};"
    ));
    let (cap, cap_bits, uncapped, row_index) = (g.f32(), g.b32(), g.pred(), g.b32());
    g.line(format!("ld.global.f32 {cap}, [{record}+32];"));
    g.line(format!("mov.b32 {cap_bits}, {cap};"));
    g.line(format!("setp.eq.u32 {uncapped}, {cap_bits}, 0;"));
    g.line(format!("@{uncapped} ret;"));
    g.line(format!("ld.global.u32 {row_index}, [{record}+12];"));
    g.line(format!("mul.wide.u32 {row}, {row_index}, {width};"));
    g.line(format!("shl.b64 {row}, {row}, 2;"));
    g.line(format!("add.u64 {row}, {row}, {logits};"));
    let (i, stride, more, v, capped) = (g.b32(), g.b32(), g.pred(), g.f32(), g.f32());
    g.line(format!("mad.lo.u32 {i}, {block}, {BLOCK_THREADS}, {tid};"));
    g.line(format!("mul.lo.u32 {stride}, {blocks}, {BLOCK_THREADS};"));
    let (scan, done) = (g.label_name("cap"), g.label_name("capped"));
    g.place(&scan)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {done};"));
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    emit_soft_cap(&mut g, v, cap, capped)?;
    g.line(format!("st.global.f32 [{a}], {capped};"));
    g.line(format!("add.u32 {i}, {i}, {stride};"));
    g.line(format!("bra {scan};"));
    g.place(&done)?;
    g.line("ret;");
    g.k.finish()
}

/// The peak of a row, the lowest index holding it, and whether the row has no token to answer.
pub(super) struct PeakRegs {
    pub(super) peak: Reg,
    pub(super) first: Reg,
    pub(super) none: Reg,
}

/// Emits the peak of `row`, its first index, and a `NaN` or positive infinity anywhere (or nothing above negative
/// infinity: `none`), every thread ending with the block's. Takes the first 128 bytes of shared memory.
pub(super) fn emit_peak(
    g: &mut Gen,
    smem: Reg,
    lane: Reg,
    wid: Reg,
    row: &Elements,
) -> Result<PeakRegs, EmitError> {
    let a = g.b64();
    let lanes = SAMPLED_DRAW_LANES;
    let (best, best_i, bad) = (g.f32(), g.b32(), g.b32());
    g.line(format!("mov.b32 {best}, 0fFF800000;"));
    g.line(format!("mov.b32 {best_i}, {NONE};"));
    g.line(format!("mov.u32 {bad}, 0;"));
    let (isnan, isinf, gt) = (g.pred(), g.pred(), g.pred());
    g.strided("peak", row, |g, i, v| {
        g.line(format!("setp.nan.f32 {isnan}, {v}, {v};"));
        g.line(format!("setp.eq.f32 {isinf}, {v}, 0f7F800000;"));
        g.line(format!("or.pred {isnan}, {isnan}, {isinf};"));
        g.line(format!("@{isnan} mov.u32 {bad}, 1;"));
        g.line(format!("setp.gt.f32 {gt}, {v}, {best};"));
        g.line(format!("@{gt} mov.b32 {best}, {v};"));
        g.line(format!("@{gt} mov.u32 {best_i}, {i};"));
        Ok(())
    })?;
    // Butterfly with the total order (larger value, then lower index); the bad flags fold by or.
    let (ob, oi, obad, other, take, eq, lower) = (
        g.b32(),
        g.b32(),
        g.b32(),
        g.f32(),
        g.pred(),
        g.pred(),
        g.pred(),
    );
    let fold = |g: &mut Gen, other_value: Reg, other_index: Reg, other_bad: Reg| {
        g.line(format!("setp.gt.f32 {take}, {other_value}, {best};"));
        g.line(format!("setp.eq.f32 {eq}, {other_value}, {best};"));
        g.line(format!("setp.lt.u32 {lower}, {other_index}, {best_i};"));
        g.line(format!("and.pred {eq}, {eq}, {lower};"));
        g.line(format!("or.pred {take}, {take}, {eq};"));
        g.line(format!("@{take} mov.b32 {best}, {other_value};"));
        g.line(format!("@{take} mov.b32 {best_i}, {other_index};"));
        g.line(format!("or.b32 {bad}, {bad}, {other_bad};"));
    };
    for offset in [16, 8, 4, 2, 1] {
        g.line(format!(
            "shfl.sync.bfly.b32 {ob}, {best}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!(
            "shfl.sync.bfly.b32 {oi}, {best_i}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!(
            "shfl.sync.bfly.b32 {obad}, {bad}, {offset}, 0x1f, 0xffffffff;"
        ));
        g.line(format!("mov.b32 {other}, {ob};"));
        fold(g, other, oi, obad);
    }
    let (leader, sa, off) = (g.pred(), g.b64(), g.b32());
    g.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    g.line(format!("shl.b32 {off}, {wid}, 4;"));
    g.line(format!("cvt.u64.u32 {a}, {off};"));
    g.line(format!("add.u64 {sa}, {smem}, {a};"));
    g.line(format!(
        "@{leader} st.shared.f32 [{sa}+{SMEM_PEAK}], {best};"
    ));
    g.line(format!(
        "@{leader} st.shared.u32 [{sa}+{}], {best_i};",
        SMEM_PEAK + 4
    ));
    g.line(format!(
        "@{leader} st.shared.u32 [{sa}+{}], {bad};",
        SMEM_PEAK + 8
    ));
    g.line("bar.sync 0;");
    g.line(format!("mov.b32 {best}, 0fFF800000;"));
    g.line(format!("mov.b32 {best_i}, {NONE};"));
    g.line(format!("mov.u32 {bad}, 0;"));
    for warp in 0..(lanes / 32) as u32 {
        let at = SMEM_PEAK + warp * 16;
        g.line(format!("ld.shared.f32 {other}, [{smem}+{at}];"));
        g.line(format!("ld.shared.u32 {oi}, [{smem}+{}];", at + 4));
        g.line(format!("ld.shared.u32 {obad}, [{smem}+{}];", at + 8));
        fold(g, other, oi, obad);
    }
    let peak = best;
    let first = best_i;
    let (none, no_first) = (g.pred(), g.pred());
    g.line(format!("setp.ne.u32 {none}, {bad}, 0;"));
    g.line(format!("setp.eq.u32 {no_first}, {first}, {NONE};"));
    g.line(format!("or.pred {none}, {none}, {no_first};"));
    Ok(PeakRegs { peak, first, none })
}

/// Emits `target = ceil(total * mass / 2^24)`, in sixty-four bit words.
pub(super) fn emit_target(g: &mut Gen, total: Reg, mass: Reg) -> Reg {
    let (target_weight, high, low, mass64, hm, lm) =
        (g.b64(), g.b64(), g.b64(), g.b64(), g.b64(), g.b64());
    g.line(format!("shr.u64 {high}, {total}, 24;"));
    g.line(format!("and.b64 {low}, {total}, 0xffffff;"));
    g.line(format!("cvt.u64.u32 {mass64}, {mass};"));
    g.line(format!("mul.lo.u64 {hm}, {high}, {mass64};"));
    g.line(format!("mul.lo.u64 {lm}, {low}, {mass64};"));
    g.line(format!("add.u64 {lm}, {lm}, 0xffffff;"));
    g.line(format!("shr.u64 {lm}, {lm}, 24;"));
    g.line(format!("add.u64 {target_weight}, {hm}, {lm};"));
    target_weight
}

/// Builds `sampled_pick_f32`.
///
/// # Errors
/// Only a builder error.
#[allow(clippy::too_many_lines)]
pub fn sampled_pick_f32(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "sampled_pick_f32")?;
    k.exact_block([BLOCK_THREADS, 1, 1])?;
    k.shared(SMEM_BYTES, 0);
    k.param("logits", ArgKind::Ptr)?;
    k.param("params", ArgKind::Ptr)?;
    k.param("out", ArgKind::Ptr)?;
    k.param("width", ArgKind::U32)?;
    let (logits, params, out, width) = (
        k.ld_param("logits")?,
        k.ld_param("params")?,
        k.ld_param("out")?,
        k.ld_param("width")?,
    );
    let mut g = Gen { k, labels: 0 };
    let smem = g.b64();
    g.line(format!("mov.u64 {smem}, smem;"));

    // Identity and the block's parameter record.
    let (tid, lane, wid, blk) = (g.b32(), g.b32(), g.b32(), g.b32());
    g.line(format!("mov.u32 {tid}, %tid.x;"));
    g.line(format!("and.b32 {lane}, {tid}, 31;"));
    g.line(format!("shr.u32 {wid}, {tid}, 5;"));
    g.line(format!("mov.u32 {blk}, %ctaid.x;"));
    let (record, out_at, t0) = (g.b64(), g.b64(), g.pred());
    g.line(format!(
        "mad.wide.u32 {record}, {blk}, {PARAMS_BYTES}, {params};"
    ));
    g.line(format!(
        "mad.wide.u32 {out_at}, {blk}, {SAMPLED_RECORD_BYTES}, {out};"
    ));
    g.line(format!("setp.eq.u32 {t0}, {tid}, 0;"));
    let (scale, mass, top_k, row_index) = (g.f32(), g.b32(), g.b32(), g.b32());
    let (seed, position) = (g.b64(), g.b64());
    g.line(format!("ld.global.f32 {scale}, [{record}];"));
    g.line(format!("ld.global.u32 {mass}, [{record}+4];"));
    g.line(format!("ld.global.u32 {top_k}, [{record}+8];"));
    g.line(format!("ld.global.u32 {row_index}, [{record}+12];"));
    g.line(format!("ld.global.u64 {seed}, [{record}+16];"));
    g.line(format!("ld.global.u64 {position}, [{record}+24];"));
    let (row, a) = (g.b64(), g.b64());
    g.line(format!("mul.wide.u32 {row}, {row_index}, {width};"));
    g.line(format!("shl.b64 {row}, {row}, 2;"));
    g.line(format!("add.u64 {row}, {row}, {logits};"));

    let lanes = SAMPLED_DRAW_LANES;
    let elements = Elements {
        thread: tid,
        at: row,
        width,
    };

    // ---- 1. Peak, its first index, and a NaN or positive infinity anywhere.
    let PeakRegs { peak, first, none } = emit_peak(&mut g, smem, lane, wid, &elements)?;
    let (write, z0, none_token) = (g.pred(), g.b32(), g.b32());
    g.line(format!("and.pred {write}, {none}, {t0};"));
    g.line(format!("mov.u32 {z0}, 0;"));
    g.line(format!("mov.u32 {none_token}, {NONE};"));
    g.line(format!(
        "@{write} st.global.v4.u32 [{out_at}], {{{none_token}, {z0}, {z0}, {z0}}};"
    ));
    g.line(format!("@{none} ret;"));

    // ---- 2. Total weight and candidates.
    let weight = WeightRegs::new(&mut g, peak, scale);
    let (sum, count, w64, positive) = (g.b64(), g.b32(), g.b64(), g.pred());
    g.line(format!("mov.u64 {sum}, 0;"));
    g.line(format!("mov.u32 {count}, 0;"));
    g.strided("total", &elements, |g, _, v| {
        weight.emit(g, v);
        g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
        g.line(format!("add.u64 {sum}, {sum}, {w64};"));
        g.line(format!("setp.gt.u32 {positive}, {}, 0;", weight.w));
        g.line(format!("@{positive} add.u32 {count}, {count}, 1;"));
        Ok(())
    })?;

    // A block sum of a u64 and a u32, every thread ending with the totals.
    let (lo, hi, lo2, hi2, o64, o32, t64, t32) = (
        g.b32(),
        g.b32(),
        g.b32(),
        g.b32(),
        g.b64(),
        g.b32(),
        g.b64(),
        g.b32(),
    );
    let (leader, sa, off) = (g.pred(), g.b64(), g.b32());
    g.line(format!("setp.eq.u32 {leader}, {lane}, 0;"));
    let block_sums = |g: &mut Gen, sum: Reg, count: Reg, sum_at: u32, count_at: u32| {
        warp_sum_u64(g, sum, lo, hi, lo2, hi2, o64);
        warp_sum_u32(g, count, o32);
        g.line(format!("shl.b32 {off}, {wid}, 3;"));
        g.line(format!("cvt.u64.u32 {a}, {off};"));
        g.line(format!("add.u64 {sa}, {smem}, {a};"));
        g.line(format!("@{leader} st.shared.u64 [{sa}+{sum_at}], {sum};"));
        g.line(format!("shl.b32 {off}, {wid}, 2;"));
        g.line(format!("cvt.u64.u32 {a}, {off};"));
        g.line(format!("add.u64 {sa}, {smem}, {a};"));
        g.line(format!(
            "@{leader} st.shared.u32 [{sa}+{count_at}], {count};"
        ));
        g.line("bar.sync 0;");
        g.line(format!("mov.u64 {sum}, 0;"));
        g.line(format!("mov.u32 {count}, 0;"));
        for warp in 0..(lanes / 32) as u32 {
            g.line(format!(
                "ld.shared.u64 {t64}, [{smem}+{}];",
                sum_at + warp * 8
            ));
            g.line(format!("add.u64 {sum}, {sum}, {t64};"));
            g.line(format!(
                "ld.shared.u32 {t32}, [{smem}+{}];",
                count_at + warp * 4
            ));
            g.line(format!("add.u32 {count}, {count}, {t32};"));
        }
    };
    block_sums(&mut g, sum, count, SMEM_SUM, SMEM_COUNT);
    let (total, candidates) = (sum, count);

    let target_weight = emit_target(&mut g, total, mass);

    // ---- 3. The rounds.
    let (round, refused, xr, eligible) = (g.b32(), g.b32(), g.f32(), g.b64());
    g.line(format!("mov.u32 {round}, 0;"));
    g.line(format!("mov.u32 {refused}, {NONE};"));
    g.line(format!("mov.b32 {xr}, 0f00000000;"));
    g.line(format!("mov.u64 {eligible}, {total};"));
    let (loop_head, answer_peak) = (g.label_name("round"), g.label_name("peak_answer"));
    g.place(&loop_head)?;
    let (enough, empty) = (g.pred(), g.pred());
    g.line(format!(
        "setp.ge.u32 {enough}, {round}, {SAMPLED_DRAW_ROUNDS};"
    ));
    g.line(format!("@{enough} bra {answer_peak};"));
    g.line(format!("setp.eq.u64 {empty}, {eligible}, 0;"));
    g.line(format!("@{empty} bra {answer_peak};"));
    // the draw: counter_draw(seed, round, position)
    let (stream, bits, mixed) = (g.b64(), g.b64(), g.b64());
    let gamma_position = g.b64();
    g.line(format!("cvt.u64.u32 {stream}, {round};"));
    g.line(format!(
        "mul.lo.u64 {gamma_position}, {position}, 0x9e3779b97f4a7c15;"
    ));
    g.line(format!("add.u64 {bits}, {seed}, {stream};"));
    g.line(format!("add.u64 {bits}, {bits}, {gamma_position};"));
    split_mix(&mut g, bits, mixed);
    g.line(format!("xor.b64 {bits}, {bits}, {stream};"));
    split_mix(&mut g, bits, mixed);
    let point = g.b64();
    g.line(format!("mul.hi.u64 {point}, {bits}, {eligible};"));
    // the refused element's value, and whether there is one
    let refused_none = g.pred();
    g.line(format!("setp.eq.u32 {refused_none}, {refused}, {NONE};"));
    g.line(format!("mad.wide.u32 {a}, {refused}, 4, {row};"));
    g.line(format!("@!{refused_none} ld.global.f32 {xr}, [{a}];"));
    // the sentinel the walk of the lane that holds the point replaces
    let sentinel = g.b32();
    g.line(format!("mov.u32 {sentinel}, {NONE};"));
    g.line(format!(
        "@{t0} st.shared.u32 [{smem}+{SMEM_DRAWN}], {sentinel};"
    ));

    // eligibility of the element `value` at index `index`: ranked before the refused one, or none refused
    let (elig, e1, e2) = (g.pred(), g.pred(), g.pred());
    let eligible_of = |g: &mut Gen, value: Reg, index: Reg| {
        g.line(format!("setp.gt.f32 {elig}, {value}, {xr};"));
        g.line(format!("setp.eq.f32 {e1}, {value}, {xr};"));
        g.line(format!("setp.lt.u32 {e2}, {index}, {refused};"));
        g.line(format!("and.pred {e1}, {e1}, {e2};"));
        g.line(format!("or.pred {elig}, {elig}, {e1};"));
        g.line(format!("or.pred {elig}, {elig}, {refused_none};"));
    };

    // pass A: each lane's eligible weight
    let lane_sum = g.b64();
    g.line(format!("mov.u64 {lane_sum}, 0;"));
    g.strided("lane", &elements, |g, i, v| {
        eligible_of(g, v, i);
        weight.emit(g, v);
        g.line(format!("selp.b32 {}, {}, 0, {elig};", weight.w, weight.w));
        g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
        g.line(format!("add.u64 {lane_sum}, {lane_sum}, {w64};"));
        Ok(())
    })?;

    // the lanes' inclusive scan: within the warp by shuffles, across the warps by their totals
    let (inclusive, up_lo, up_hi, up) = (g.b64(), g.b32(), g.b32(), g.b64());
    let (up_lo2, up_hi2, has) = (g.b32(), g.b32(), g.pred());
    g.line(format!("mov.u64 {inclusive}, {lane_sum};"));
    for offset in [1, 2, 4, 8, 16] {
        g.line(format!("mov.b64 {{{up_lo}, {up_hi}}}, {inclusive};"));
        g.line(format!(
            "shfl.sync.up.b32 {up_lo2}, {up_lo}, {offset}, 0, 0xffffffff;"
        ));
        g.line(format!(
            "shfl.sync.up.b32 {up_hi2}, {up_hi}, {offset}, 0, 0xffffffff;"
        ));
        g.line(format!("mov.b64 {up}, {{{up_lo2}, {up_hi2}}};"));
        g.line(format!("setp.ge.u32 {has}, {lane}, {offset};"));
        g.line(format!("@{has} add.u64 {inclusive}, {inclusive}, {up};"));
    }
    let last_lane = g.pred();
    g.line(format!("setp.eq.u32 {last_lane}, {lane}, 31;"));
    g.line(format!("shl.b32 {off}, {wid}, 3;"));
    g.line(format!("cvt.u64.u32 {a}, {off};"));
    g.line(format!("add.u64 {sa}, {smem}, {a};"));
    g.line(format!(
        "@{last_lane} st.shared.u64 [{sa}+{SMEM_SCAN}], {inclusive};"
    ));
    g.line("bar.sync 0;");
    let (warp_offset, below) = (g.b64(), g.pred());
    g.line(format!("mov.u64 {warp_offset}, 0;"));
    for warp in 0..(lanes / 32) as u32 {
        g.line(format!(
            "ld.shared.u64 {t64}, [{smem}+{}];",
            SMEM_SCAN + warp * 8
        ));
        g.line(format!("setp.lt.u32 {below}, {warp}, {wid};"));
        g.line(format!(
            "@{below} add.u64 {warp_offset}, {warp_offset}, {t64};"
        ));
    }
    // this lane's exclusive prefix, and whether the point falls in its span
    let (prefix, span_end, hit, hit2) = (g.b64(), g.b64(), g.pred(), g.pred());
    g.line(format!("add.u64 {prefix}, {warp_offset}, {inclusive};"));
    g.line(format!("sub.u64 {prefix}, {prefix}, {lane_sum};"));
    g.line(format!("add.u64 {span_end}, {prefix}, {lane_sum};"));
    g.line(format!("setp.le.u64 {hit}, {prefix}, {point};"));
    g.line(format!("setp.lt.u64 {hit2}, {point}, {span_end};"));
    g.line(format!("and.pred {hit}, {hit}, {hit2};"));
    // the lane that holds the point walks its elements
    let walked = g.label_name("walked");
    g.line(format!("@!{hit} bra {walked};"));
    let running = g.b64();
    let (past, walk_end) = (g.pred(), g.label_name("walk_end"));
    g.line(format!("mov.u64 {running}, {prefix};"));
    g.strided("walk", &elements, |g, i, v| {
        eligible_of(g, v, i);
        weight.emit(g, v);
        g.line(format!("selp.b32 {}, {}, 0, {elig};", weight.w, weight.w));
        g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
        g.line(format!("add.u64 {running}, {running}, {w64};"));
        g.line(format!("setp.gt.u64 {past}, {running}, {point};"));
        g.line(format!("@{past} st.shared.u32 [{smem}+{SMEM_DRAWN}], {i};"));
        g.line(format!("@{past} bra {walk_end};"));
        Ok(())
    })?;
    g.place(&walk_end)?;
    g.place(&walked)?;
    g.line("bar.sync 0;");
    let (drawn, no_draw) = (g.b32(), g.pred());
    g.line(format!("ld.shared.u32 {drawn}, [{smem}+{SMEM_DRAWN}];"));
    g.line(format!("setp.eq.u32 {no_draw}, {drawn}, {NONE};"));
    g.line(format!("@{no_draw} bra {answer_peak};"));

    // pass B: the weight and the number of elements ranked before the drawn one
    let (xd, before, before_count) = (g.f32(), g.b64(), g.b32());
    g.line(format!("mad.wide.u32 {a}, {drawn}, 4, {row};"));
    g.line(format!("ld.global.f32 {xd}, [{a}];"));
    g.line(format!("mov.u64 {before}, 0;"));
    g.line(format!("mov.u32 {before_count}, 0;"));
    let (ranked, r1, r2) = (g.pred(), g.pred(), g.pred());
    g.strided("before", &elements, |g, i, v| {
        g.line(format!("setp.gt.f32 {ranked}, {v}, {xd};"));
        g.line(format!("setp.eq.f32 {r1}, {v}, {xd};"));
        g.line(format!("setp.lt.u32 {r2}, {i}, {drawn};"));
        g.line(format!("and.pred {r1}, {r1}, {r2};"));
        g.line(format!("or.pred {ranked}, {ranked}, {r1};"));
        weight.emit(g, v);
        g.line(format!("selp.b32 {}, {}, 0, {ranked};", weight.w, weight.w));
        g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
        g.line(format!("add.u64 {before}, {before}, {w64};"));
        g.line(format!(
            "@{ranked} add.u32 {before_count}, {before_count}, 1;"
        ));
        Ok(())
    })?;
    block_sums(&mut g, before, before_count, SMEM_BEFORE, SMEM_BEFORE_COUNT);

    // the nucleus test: in the weight before `target`, and in the top-k bound
    let (inside, unbounded, under_k, accepted) = (g.pred(), g.pred(), g.pred(), g.pred());
    g.line(format!("setp.lt.u64 {inside}, {before}, {target_weight};"));
    g.line(format!("setp.eq.u32 {unbounded}, {top_k}, 0;"));
    g.line(format!("setp.lt.u32 {under_k}, {before_count}, {top_k};"));
    g.line(format!("or.pred {unbounded}, {unbounded}, {under_k};"));
    g.line(format!("and.pred {accepted}, {inside}, {unbounded};"));
    let (answered_draws, keep_write) = (g.b32(), g.pred());
    g.line(format!("add.u32 {answered_draws}, {round}, 1;"));
    g.line(format!("and.pred {keep_write}, {accepted}, {t0};"));
    g.line(format!(
        "@{keep_write} st.global.v4.u32 [{out_at}], {{{drawn}, {candidates}, {answered_draws}, {z0}}};"
    ));
    g.line(format!("@{accepted} ret;"));
    // refused: everything ranked from the drawn element on is out; the next round draws among those before it
    g.line(format!("mov.u32 {refused}, {drawn};"));
    g.line(format!("mov.b32 {xr}, {xd};"));
    g.line(format!("mov.u64 {eligible}, {before};"));
    g.line(format!("add.u32 {round}, {round}, 1;"));
    g.line(format!("bra {loop_head};"));

    // ---- 4. The peak, after every draw refused.
    g.place(&answer_peak)?;
    let (peak_draws, peak_write) = (g.b32(), g.pred());
    g.line(format!(
        "mov.u32 {peak_draws}, {};",
        SAMPLED_DRAW_ROUNDS + 1
    ));
    g.line(format!("setp.eq.u32 {peak_write}, {tid}, 0;"));
    g.line(format!(
        "@{peak_write} st.global.v4.u32 [{out_at}], {{{first}, {candidates}, {peak_draws}, {z0}}};"
    ));
    g.line("ret;");
    g.k.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_kernel_builds_for_every_target() {
        for target in [Target::Sm86, Target::Sm89, Target::Sm121a] {
            let kernel = sampled_pick_f32(target).unwrap();
            assert_eq!(kernel.descriptor.name, "sampled_pick_f32");
            let cap = sampled_soft_cap_f32(target).unwrap();
            assert_eq!(cap.descriptor.name, "sampled_soft_cap_f32");
        }
    }

    #[test]
    fn the_polynomial_in_the_text_is_the_definitions() {
        let text = sampled_pick_f32(Target::Sm86).unwrap();
        for bits in SAMPLED_WEIGHT_POLYNOMIAL {
            assert!(text.image.text().contains(&format!("0f{bits:08X}")));
        }
    }

    /// The soft-cap's constants are `tenta-tanh-f32`'s, and none of its steps is fused; the pick reads the row as it
    /// finds it (its only `fma`s are the sampled weight's five, in each copy of four scans); the cap's launch spreads a row over
    /// at most [`SOFT_CAP_BLOCKS_A_ROW`] blocks and none past the row.
    #[test]
    fn the_soft_cap_in_the_text_is_the_definitions_and_never_fused() {
        let pick = sampled_pick_f32(Target::Sm86).unwrap();
        let copies = AHEAD as usize + 1;
        assert_eq!(pick.image.text().matches("fma.").count(), 5 * 4 * copies);
        assert!(!pick.image.text().contains("div.rn.f32"));
        let kernel = sampled_soft_cap_f32(Target::Sm86).unwrap();
        let text = kernel.image.text();
        for bits in TANH_F32_NEAR_COEFFICIENTS
            .iter()
            .chain(&TANH_F32_EXP_COEFFICIENTS)
            .chain(&[
                TANH_F32_INV_LN2_BITS,
                TANH_F32_LN2_HI_BITS,
                TANH_F32_LN2_LO_BITS,
            ])
        {
            assert!(text.contains(&literal(*bits)), "{bits:08X}");
        }
        assert!(text.contains("div.rn.f32"));
        assert!(!text.contains("fma."), "a fused step");
        assert!(!text.contains(".ftz"));
        assert_eq!(soft_cap_launch_config(3, 262_144).unwrap().grid, [64, 3, 1]);
        assert_eq!(soft_cap_launch_config(1, 257).unwrap().grid, [2, 1, 1]);
        assert!(soft_cap_launch_config(0, 257).is_none());
    }

    #[test]
    fn a_parameter_record_carries_the_hosts_scale_and_mass() {
        let params = SamplingParamsRepr {
            temperature: 0.7,
            top_p: 0.95,
            top_k: 20,
            soft_cap: 0.0,
            seed: 0x0102_0304_0506_0708,
            position: 41,
        };
        let record = params_record(&params, 9);
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap());
        assert_eq!(word(0), params.scale().to_bits());
        assert_eq!(word(4), params.mass());
        assert_eq!(word(8), 20);
        assert_eq!(word(12), 9);
        assert_eq!(
            u64::from_le_bytes(record[16..24].try_into().unwrap()),
            params.seed
        );
        assert_eq!(u64::from_le_bytes(record[24..32].try_into().unwrap()), 41);
        assert_eq!(word(32), 0, "no cap");
        assert_eq!(word(36), 0);
        let capped = params_record(
            &SamplingParamsRepr {
                soft_cap: 30.0,
                ..params
            },
            9,
        );
        assert_eq!(&capped[..32], &record[..32], "the cap moves no other word");
        assert_eq!(
            u32::from_le_bytes(capped[32..36].try_into().unwrap()),
            30.0f32.to_bits()
        );
        assert!(launch_config(0).is_none());
    }
}
