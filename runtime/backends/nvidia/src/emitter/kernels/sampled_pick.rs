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
//! Launch: block `(256, 1, 1)`, grid `(rows, 1, 1)`. Block `b` reads the 32-byte parameter record `params + 32 b`
//! ([`params_record`]) and the logits row that record names, and writes the 16-byte `SampledPickRepr` at
//! `out + 16 b`. The scale `log2(e) / temperature` and the nucleus mass in `2^-24` units arrive already computed
//! by the host, so the one division and the one rounding are the definition's own.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_device::plugin::repr::{
    SAMPLED_DRAW_LANES, SAMPLED_DRAW_ROUNDS, SAMPLED_WEIGHT_POLYNOMIAL, SamplingParamsRepr,
};

/// Threads a block: one per draw lane.
pub const BLOCK_THREADS: u32 = SAMPLED_DRAW_LANES as u32;

/// Bytes of one parameter record.
pub const PARAMS_BYTES: usize = 32;

/// Bytes of one answered record (`SampledPickRepr`).
pub const SAMPLED_RECORD_BYTES: usize = 16;

/// The 32-byte record block `b` of a launch reads: `[scale bits, mass, top_k, logits row, seed, position]`, the
/// scale and the mass as [`SamplingParamsRepr::scale`] and [`SamplingParamsRepr::mass`] give them, `row` the index
/// of the logits row the pick is made over, the position the generator counter of that row.
#[must_use]
pub fn params_record(params: &SamplingParamsRepr, row: u32) -> [u8; PARAMS_BYTES] {
    let mut record = [0u8; PARAMS_BYTES];
    record[0..4].copy_from_slice(&params.scale().to_bits().to_le_bytes());
    record[4..8].copy_from_slice(&params.mass().to_le_bytes());
    record[8..12].copy_from_slice(&params.top_k.to_le_bytes());
    record[12..16].copy_from_slice(&row.to_le_bytes());
    record[16..24].copy_from_slice(&params.seed.to_le_bytes());
    record[24..32].copy_from_slice(&params.position.to_le_bytes());
    record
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

const NONE: &str = "0xffffffff";

struct Gen {
    k: KernelBuilder,
    labels: u32,
}

impl Gen {
    fn b32(&mut self) -> Reg {
        self.k.reg(RegClass::B32)
    }
    fn b64(&mut self) -> Reg {
        self.k.reg(RegClass::B64)
    }
    fn f32(&mut self) -> Reg {
        self.k.reg(RegClass::F32)
    }
    fn pred(&mut self) -> Reg {
        self.k.reg(RegClass::Pred)
    }
    fn line(&mut self, text: impl Into<String>) {
        self.k.line(text);
    }
    fn label_name(&mut self, stem: &str) -> String {
        self.labels += 1;
        format!("{stem}_{}", self.labels)
    }
    fn place(&mut self, name: &str) -> Result<(), EmitError> {
        self.k.label(name)?;
        Ok(())
    }
}

/// The scratch registers one inlined weight computation uses, reused by every inlining.
struct WeightRegs {
    d: Reg,
    z: Reg,
    ok: Reg,
    n: Reg,
    f: Reg,
    q: Reg,
    ni: Reg,
    e: Reg,
    pw: Reg,
    pr: Reg,
    w: Reg,
    coefficients: [Reg; 5],
    peak: Reg,
    scale: Reg,
}

impl WeightRegs {
    fn new(g: &mut Gen, peak: Reg, scale: Reg) -> Self {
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
    fn emit(&self, g: &mut Gen, value: Reg) {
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
fn split_mix(g: &mut Gen, value: Reg, scratch: Reg) {
    g.line(format!("shr.u64 {scratch}, {value}, 30;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
    g.line(format!("mul.lo.u64 {value}, {value}, 0xbf58476d1ce4e5b9;"));
    g.line(format!("shr.u64 {scratch}, {value}, 27;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
    g.line(format!("mul.lo.u64 {value}, {value}, 0x94d049bb133111eb;"));
    g.line(format!("shr.u64 {scratch}, {value}, 31;"));
    g.line(format!("xor.b64 {value}, {value}, {scratch};"));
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

    let (i, more, v) = (g.b32(), g.pred(), g.f32());
    let lanes = SAMPLED_DRAW_LANES;

    // ---- 1. Peak, its first index, and a NaN or positive infinity anywhere.
    let (best, best_i, bad) = (g.f32(), g.b32(), g.b32());
    g.line(format!("mov.b32 {best}, 0fFF800000;"));
    g.line(format!("mov.b32 {best_i}, {NONE};"));
    g.line(format!("mov.u32 {bad}, 0;"));
    g.line(format!("mov.u32 {i}, {tid};"));
    let (scan, scanned) = (g.label_name("peak"), g.label_name("peaked"));
    g.place(&scan)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {scanned};"));
    let (isnan, isinf, gt) = (g.pred(), g.pred(), g.pred());
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    g.line(format!("setp.nan.f32 {isnan}, {v}, {v};"));
    g.line(format!("setp.eq.f32 {isinf}, {v}, 0f7F800000;"));
    g.line(format!("or.pred {isnan}, {isnan}, {isinf};"));
    g.line(format!("@{isnan} mov.u32 {bad}, 1;"));
    g.line(format!("setp.gt.f32 {gt}, {v}, {best};"));
    g.line(format!("@{gt} mov.b32 {best}, {v};"));
    g.line(format!("@{gt} mov.u32 {best_i}, {i};"));
    g.line(format!("add.u32 {i}, {i}, {lanes};"));
    g.line(format!("bra {scan};"));
    g.place(&scanned)?;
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
        fold(&mut g, other, oi, obad);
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
        fold(&mut g, other, oi, obad);
    }
    let peak = best;
    let first = best_i;
    let (none, no_first) = (g.pred(), g.pred());
    g.line(format!("setp.ne.u32 {none}, {bad}, 0;"));
    g.line(format!("setp.eq.u32 {no_first}, {first}, {NONE};"));
    g.line(format!("or.pred {none}, {none}, {no_first};"));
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
    g.line(format!("mov.u32 {i}, {tid};"));
    let (scan, scanned) = (g.label_name("total"), g.label_name("totaled"));
    g.place(&scan)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {scanned};"));
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    weight.emit(&mut g, v);
    g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
    g.line(format!("add.u64 {sum}, {sum}, {w64};"));
    g.line(format!("setp.gt.u32 {positive}, {}, 0;", weight.w));
    g.line(format!("@{positive} add.u32 {count}, {count}, 1;"));
    g.line(format!("add.u32 {i}, {i}, {lanes};"));
    g.line(format!("bra {scan};"));
    g.place(&scanned)?;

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

    // target = ceil(total * mass / 2^24), in sixty-four bit words.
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
    g.line(format!("mov.u32 {i}, {tid};"));
    let (scan, scanned) = (g.label_name("lane"), g.label_name("laned"));
    g.place(&scan)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {scanned};"));
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    eligible_of(&mut g, v, i);
    weight.emit(&mut g, v);
    g.line(format!("selp.b32 {}, {}, 0, {elig};", weight.w, weight.w));
    g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
    g.line(format!("add.u64 {lane_sum}, {lane_sum}, {w64};"));
    g.line(format!("add.u32 {i}, {i}, {lanes};"));
    g.line(format!("bra {scan};"));
    g.place(&scanned)?;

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
    let (past, walk, walk_end) = (g.pred(), g.label_name("walk"), g.label_name("walk_end"));
    g.line(format!("mov.u64 {running}, {prefix};"));
    g.line(format!("mov.u32 {i}, {tid};"));
    g.place(&walk)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {walk_end};"));
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    eligible_of(&mut g, v, i);
    weight.emit(&mut g, v);
    g.line(format!("selp.b32 {}, {}, 0, {elig};", weight.w, weight.w));
    g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
    g.line(format!("add.u64 {running}, {running}, {w64};"));
    g.line(format!("setp.gt.u64 {past}, {running}, {point};"));
    g.line(format!("@{past} st.shared.u32 [{smem}+{SMEM_DRAWN}], {i};"));
    g.line(format!("@{past} bra {walk_end};"));
    g.line(format!("add.u32 {i}, {i}, {lanes};"));
    g.line(format!("bra {walk};"));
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
    g.line(format!("mov.u32 {i}, {tid};"));
    let (scan, scanned) = (g.label_name("before"), g.label_name("befored"));
    let (ranked, r1, r2) = (g.pred(), g.pred(), g.pred());
    g.place(&scan)?;
    g.line(format!("setp.ge.u32 {more}, {i}, {width};"));
    g.line(format!("@{more} bra {scanned};"));
    g.line(format!("mad.wide.u32 {a}, {i}, 4, {row};"));
    g.line(format!("ld.global.f32 {v}, [{a}];"));
    g.line(format!("setp.gt.f32 {ranked}, {v}, {xd};"));
    g.line(format!("setp.eq.f32 {r1}, {v}, {xd};"));
    g.line(format!("setp.lt.u32 {r2}, {i}, {drawn};"));
    g.line(format!("and.pred {r1}, {r1}, {r2};"));
    g.line(format!("or.pred {ranked}, {ranked}, {r1};"));
    weight.emit(&mut g, v);
    g.line(format!("selp.b32 {}, {}, 0, {ranked};", weight.w, weight.w));
    g.line(format!("cvt.u64.u32 {w64}, {};", weight.w));
    g.line(format!("add.u64 {before}, {before}, {w64};"));
    g.line(format!(
        "@{ranked} add.u32 {before_count}, {before_count}, 1;"
    ));
    g.line(format!("add.u32 {i}, {i}, {lanes};"));
    g.line(format!("bra {scan};"));
    g.place(&scanned)?;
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
        }
    }

    #[test]
    fn the_polynomial_in_the_text_is_the_definitions() {
        let text = sampled_pick_f32(Target::Sm86).unwrap();
        for bits in SAMPLED_WEIGHT_POLYNOMIAL {
            assert!(text.image.text().contains(&format!("0f{bits:08X}")));
        }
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
        assert!(launch_config(0).is_none());
    }
}
