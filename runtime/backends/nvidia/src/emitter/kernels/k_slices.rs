// =============================================================================
// File: k_slices.rs
// Description: The contraction split of a narrow matrix product, chosen by the matrix's shape and the target alone:
//              the rule (`k_slices`), read by the decode road (`q8_gemm_s8_sliced`, `bf16_gemm_sliced`, one slice a
//              block-plane, then `sum_slices`) and by the prompt road (`q8_gemm_s8_tiled_sliced`,
//              `bf16_gemm_tiled`, the slices' totals in the block), so a row's bits are one at every row count.
// Example: k_slices(Target::Sm121a, 8192, 272) == 16
// =============================================================================

//! **Why**: a decode product of few weight rows and a long contraction (the Stream engine's `down_inject`, 8,192 by
//! 272) is a few warps that each walk the whole `K`, so it runs on a handful of the card's multiprocessors far below
//! its memory rate. vLLM's BF16 `F.linear` goes to cuBLAS, which splits `K` for skinny shapes by a heuristic of the
//! batch; llama.cpp's `mul_mat_vec_q` gives a block a few rows and reduces its threads' partial sums over `K` in a
//! fixed tree. Ours differs by the bit rule across row counts: the split is the **matrix's**, never the batch's, and
//! the prompt kernels take the same slices.
//!
//! **Arithmetic**: slice `s` of `S` is the chunks of 64 `[s * C / S, (s + 1) * C / S)` (`C = K / 64`); each slice's
//! chain is the kernel's own order over its chunks from `+0`; an output is `((p_0 + p_1) + p_2) + ...` (`add.rn`, `f32`)
//! over the slices in ascending order. The decode road writes the slices' partial sums to planes and adds them in
//! [`sum_slices`]; the prompt road adds each slice's chain to a running total from `-0` (the addition's identity, so
//! `-0 + p_0` is `p_0` bit for bit, a `-0` included) as the slice ends. One slice is the unsplit product.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The fewest chunks of 64 a slice holds: a slice of 256 values still loads whole 512-byte runs of a row.
pub const MIN_SLICE_CHUNKS: u32 = 4;
/// The most slices of a product.
pub const MAX_SLICES: u32 = 32;
/// The most partial sums a row of the decode road's planes holds (`slices * n`): the planes' buffer is this many
/// `f32` a decode row.
pub const SLICE_PARTS_WIDTH: u32 = 8192;

/// **The 16-row tiles a product's slices aim to fill** on `target`: eight warps a multiprocessor (the 3090's 82, the
/// 4090's 128, the GB10's 48).
const fn tile_goal(target: Target) -> u32 {
    let multiprocessors = match target {
        Target::Sm86 => 82,
        Target::Sm89 => 128,
        Target::Sm121a => 48,
    };
    8 * multiprocessors
}

/// **The slices of the contraction of a `k x n` product on `target`**: the most, a power of two up to [`MAX_SLICES`],
/// that divides `k / 64`, leaves each slice [`MIN_SLICE_CHUNKS`] chunks, keeps the slices' tiles (`ceil(n / 16)` a
/// slice) within the target's goal and their partial sums within [`SLICE_PARTS_WIDTH`]; 1 for a `k` that is not a
/// multiple of 64 or a product wide enough to fill the card unsplit. A function of the matrix and the target, never of
/// the rows: every road of the product reads it.
#[must_use]
pub const fn k_slices(target: Target, k: u32, n: u32) -> u32 {
    if k == 0 || !k.is_multiple_of(64) || n == 0 {
        return 1;
    }
    let (chunks, tiles, goal) = (k / 64, n.div_ceil(16), tile_goal(target));
    let mut slices = 1;
    loop {
        let next = slices * 2;
        if next > MAX_SLICES
            || !chunks.is_multiple_of(next)
            || chunks / next < MIN_SLICE_CHUNKS
            || tiles * next > goal
            || n * next > SLICE_PARTS_WIDTH
        {
            return slices;
        }
        slices = next;
    }
}

/// The threads of a [`sum_slices`] block.
const SUM_THREADS: u32 = 256;

/// Builds `sum_slices(parts, out, count, slices)`: `out[i] = ((parts[i] + parts[count + i]) + ...)` over the `slices`
/// planes of `count` values in ascending order (`add.rn`), a thread an output. Launch [`sum_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn sum_slices(target: Target) -> Result<PtxKernel, EmitError> {
    build_sum_slices(target, false)
}

/// Builds `sum_slices_bf16(parts, out, count, slices)`: [`sum_slices`] storing the finished `f32` sum rounded to BF16
/// (`cvt.rn.bf16.f32`, 2 bytes an output) in `out`. Launch [`sum_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn sum_slices_bf16(target: Target) -> Result<PtxKernel, EmitError> {
    build_sum_slices(target, true)
}

fn build_sum_slices(target: Target, bf16_out: bool) -> Result<PtxKernel, EmitError> {
    let name = if bf16_out {
        "sum_slices_bf16"
    } else {
        "sum_slices"
    };
    let mut k = KernelBuilder::new(target, name)?;
    k.exact_block([SUM_THREADS, 1, 1])?;
    for name in ["parts", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["count", "slices"] {
        k.param(name, ArgKind::U32)?;
    }
    let (parts, out) = (k.ld_param("parts")?, k.ld_param("out")?);
    let (count, slices) = (k.ld_param("count")?, k.ld_param("slices")?);
    let (idx, tid, left) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (past, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (addr, step) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (acc, v) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {SUM_THREADS}, {tid};"));
    k.line(format!("setp.ge.u32 {past}, {idx}, {count};"));
    k.line(format!("@{past} ret;"));
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {parts};"));
    k.line(format!("mul.wide.u32 {step}, {count}, 4;"));
    k.line(format!("ld.global.f32 {acc}, [{addr}];"));
    k.line(format!("sub.u32 {left}, {slices}, 1;"));
    k.label("PLANE")?;
    k.line(format!("setp.eq.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra DONE;"));
    k.line(format!("add.u64 {addr}, {addr}, {step};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line("bra.uni PLANE;");
    k.label("DONE")?;
    if bf16_out {
        let half = k.reg(RegClass::B16);
        k.line(format!("mad.wide.u32 {addr}, {idx}, 2, {out};"));
        k.line(format!("cvt.rn.bf16.f32 {half}, {acc};"));
        k.line(format!("st.global.b16 [{addr}], {half};"));
    } else {
        k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
        k.line(format!("st.global.f32 [{addr}], {acc};"));
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`sum_slices`] for `count` outputs.
#[must_use]
pub fn sum_launch_config(count: u32) -> Option<LaunchConfig> {
    (count > 0).then_some(LaunchConfig {
        grid: [count.div_ceil(SUM_THREADS), 1, 1],
        block: [SUM_THREADS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The sets of planes one [`sum_slice_sets`] launch sums.
pub const SLICE_SETS: usize = 4;

/// Builds `sum_slice_sets(rows, parts0, out0, cols0, stride0, slices0, plane0, ...)`: **[`sum_slices`] of up to
/// [`SLICE_SETS`] decode products in one launch**, each set's output `out[r][c] = ((parts[r stride + c] + parts[plane +
/// r stride + c]) + ...)` over its `slices` planes in ascending order (`add.rn`), `rows` rows of `cols` outputs a set (a
/// set of no columns is skipped). `stride` is the parts' row width, so one product's planes cut in columns are several
/// sets (a merged product's parts, each at its own first column); `plane` a plane's values. A thread an output, the sets'
/// outputs one after another: each output is [`sum_slices`]' bits. Launch [`sum_sets_launch_config`].
///
/// # Errors
/// Only a builder error.
pub fn sum_slice_sets(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "sum_slice_sets")?;
    k.exact_block([SUM_THREADS, 1, 1])?;
    k.param("rows", ArgKind::U32)?;
    for set in 0..SLICE_SETS {
        k.param(&format!("parts{set}"), ArgKind::Ptr)?;
        k.param(&format!("out{set}"), ArgKind::Ptr)?;
        for name in ["cols", "stride", "slices", "plane"] {
            k.param(&format!("{name}{set}"), ArgKind::U32)?;
        }
    }
    let rows = k.ld_param("rows")?;
    let (idx, tid, total, row, col, left, at) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (parts, out) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (cols, stride, slices, plane) = (
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
        k.reg(RegClass::B32),
    );
    let (inside, more) = (k.reg(RegClass::Pred), k.reg(RegClass::Pred));
    let (addr, step) = (k.reg(RegClass::B64), k.reg(RegClass::B64));
    let (acc, v) = (k.reg(RegClass::F32), k.reg(RegClass::F32));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("mov.u32 {idx}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {idx}, {idx}, {SUM_THREADS}, {tid};"));
    // the set the output falls in: the sets' outputs one after another
    for set in 0..SLICE_SETS {
        let p = k.ld_param(&format!("parts{set}"))?;
        let o = k.ld_param(&format!("out{set}"))?;
        let c = k.ld_param(&format!("cols{set}"))?;
        let s = k.ld_param(&format!("stride{set}"))?;
        let n = k.ld_param(&format!("slices{set}"))?;
        let w = k.ld_param(&format!("plane{set}"))?;
        k.line(format!("mul.lo.u32 {total}, {rows}, {c};"));
        k.line(format!("setp.lt.u32 {inside}, {idx}, {total};"));
        k.line(format!("@!{inside} bra NEXT{set};"));
        k.line(format!("mov.u64 {parts}, {p};"));
        k.line(format!("mov.u64 {out}, {o};"));
        k.line(format!("mov.u32 {cols}, {c};"));
        k.line(format!("mov.u32 {stride}, {s};"));
        k.line(format!("mov.u32 {slices}, {n};"));
        k.line(format!("mov.u32 {plane}, {w};"));
        k.line("bra SUM;");
        k.label(&format!("NEXT{set}"))?;
        k.line(format!("sub.u32 {idx}, {idx}, {total};"));
    }
    k.line("ret;");
    k.label("SUM")?;
    k.line(format!("div.u32 {row}, {idx}, {cols};"));
    k.line(format!("rem.u32 {col}, {idx}, {cols};"));
    k.line(format!("mad.lo.u32 {at}, {row}, {stride}, {col};"));
    k.line(format!("mad.wide.u32 {addr}, {at}, 4, {parts};"));
    k.line(format!("mul.wide.u32 {step}, {plane}, 4;"));
    k.line(format!("ld.global.f32 {acc}, [{addr}];"));
    k.line(format!("sub.u32 {left}, {slices}, 1;"));
    k.label("PLANE")?;
    k.line(format!("setp.eq.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra DONE;"));
    k.line(format!("add.u64 {addr}, {addr}, {step};"));
    k.line(format!("ld.global.f32 {v}, [{addr}];"));
    k.line(format!("add.rn.f32 {acc}, {acc}, {v};"));
    k.line(format!("sub.u32 {left}, {left}, 1;"));
    k.line("bra PLANE;");
    k.label("DONE")?;
    k.line(format!("mad.wide.u32 {addr}, {idx}, 4, {out};"));
    k.line(format!("st.global.f32 [{addr}], {acc};"));
    k.line("ret;");
    k.finish()
}

/// The launch of [`sum_slice_sets`] for `outputs` outputs of all its sets together.
#[must_use]
pub fn sum_sets_launch_config(outputs: u32) -> Option<LaunchConfig> {
    sum_launch_config(outputs)
}

/// **[`sum_slice_sets`]' definition**: each set `(parts, cols, stride, slices, plane)`'s `rows x cols` outputs, the
/// sets' outputs one after another, each [`sum_slices`]' ascending sum of its planes.
#[must_use]
pub fn sum_sets_reference(rows: usize, sets: &[(&[f32], usize, usize, usize, usize)]) -> Vec<f32> {
    let mut out = Vec::new();
    for &(parts, cols, stride, slices, plane) in sets {
        for r in 0..rows {
            for c in 0..cols {
                let at = r * stride + c;
                out.push((1..slices).fold(parts[at], |acc, s| acc + parts[s * plane + at]));
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The sets' sum builds with its parameters and is the plain sum's arithmetic**: every set's six words, an
    /// ascending `add.rn` chain, nothing fused; and the definition of a set of one product is `sum_slices`'.
    #[test]
    fn the_sets_sum_builds_and_is_the_plain_sums_order() {
        for target in Target::ALL {
            let kernel = sum_slice_sets(target).unwrap();
            assert_eq!(kernel.descriptor.args.len(), 1 + 6 * SLICE_SETS);
            let text = kernel.image.text();
            assert!(text.contains("add.rn.f32") && !text.contains("fma"));
        }
        // two products of 3 rows: one of 4 slices of 5 columns, one merged product of 6 columns cut in two sets of 3
        let a: Vec<f32> = (0..4 * 3 * 5)
            .map(|i| (i as f32).mul_add(0.37, -7.1))
            .collect();
        let b: Vec<f32> = (0..2 * 3 * 6)
            .map(|i| (i as f32).mul_add(-1.3, 2.9))
            .collect();
        let got = sum_sets_reference(
            3,
            &[(&a, 5, 5, 4, 15), (&b, 3, 6, 2, 18), (&b[3..], 3, 6, 2, 18)],
        );
        let plain = |parts: &[f32], count: usize, slices: usize| -> Vec<f32> {
            (0..count)
                .map(|i| (1..slices).fold(parts[i], |acc, s| acc + parts[s * count + i]))
                .collect()
        };
        let whole_b = plain(&b, 18, 2);
        let mut want = plain(&a, 15, 4);
        for cut in [0, 3] {
            for r in 0..3 {
                want.extend_from_slice(&whole_b[r * 6 + cut..r * 6 + cut + 3]);
            }
        }
        assert_eq!(
            got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    /// The rule over the Stream engine's products: the narrow ones split, the wide ones and the short contractions
    /// not, every split dividing the chunks and holding its partial sums in a decode row's planes.
    #[test]
    fn the_rule_splits_the_narrow_products_alone() {
        let t = Target::Sm121a;
        assert_eq!(k_slices(t, 8192, 272), 16);
        assert_eq!(k_slices(t, 2048, 64), 8);
        assert_eq!(k_slices(t, 2048, 32), 8);
        assert_eq!(k_slices(t, 2048, 512), 8);
        assert_eq!(k_slices(t, 2048, 256), 8);
        assert_eq!(k_slices(t, 256, 8192), 1);
        assert_eq!(k_slices(t, 2048, 248_320), 1);
        assert_eq!(k_slices(t, 2048, 8192), 1);
        assert_eq!(k_slices(t, 100, 16), 1);
        assert_eq!(k_slices(Target::Sm86, 8192, 272), 16);
        for target in Target::ALL {
            for k in [64, 256, 512, 2048, 4096, 8192] {
                for n in [16, 32, 64, 128, 272, 512, 1024, 2048, 8192] {
                    let s = k_slices(target, k, n);
                    assert!(s.is_power_of_two() && s <= MAX_SLICES);
                    assert!((k / 64).is_multiple_of(s));
                    assert!(
                        s == 1 || (k / 64 / s >= MIN_SLICE_CHUNKS && n * s <= SLICE_PARTS_WIDTH)
                    );
                }
            }
        }
    }

    #[test]
    fn the_sum_builds_with_its_parameters() {
        for target in Target::ALL {
            let kernel = sum_slices(target).unwrap();
            let names: Vec<&str> = kernel
                .descriptor
                .args
                .iter()
                .map(|a| a.name.as_str())
                .collect();
            assert_eq!(names, ["parts", "out", "count", "slices"]);
            assert!(kernel.image.text().contains("add.rn.f32"));
        }
        assert_eq!(sum_launch_config(0), None);
        assert_eq!(sum_launch_config(257).unwrap().grid, [2, 1, 1]);
    }
}

/// **Card tests**: the Stream engine's roads of a sliced product (a pass of up to `WARP_PRODUCT_ROWS` rows: the warp
/// kernel's planes summed by [`sum_slices`]; a wider pass: the tiled kernel, the slices summed in the block) answer a
/// row's bits alone, in a decode group and in a tiled prompt pass, and hold the oracle: the `Q8_0` product the host's
/// restatement bit for bit, the `BF16` product an `f64` sum within the accumulation's rounding. Run: `cargo test
/// --release -p tenta-backend-nvidia --features nvidia --lib k_slices::card -- --ignored --nocapture --test-threads=1`.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
mod card {
    use super::*;
    use crate::driver::{Arg, Card, DeviceBuffer, Driver, Function, LoadedModule};
    use crate::emitter::kernels::{bf16_gemm, q8_gemm};
    use crate::engine::load_kernel;
    use crate::stream::{SLICED_GROUPS, WARP_PRODUCT_ROWS, warp_groups};
    use std::sync::Arc;

    /// The stages of the Stream engine's `Q8` ring on the GB10.
    const Q8_STAGES: u32 = 4;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self, scale: f32) -> f32 {
            ((self.next() >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0) * scale
        }
    }

    fn upload(card: &Arc<Card>, bytes: &[u8]) -> DeviceBuffer {
        let buffer = card.alloc(bytes.len().max(16)).expect("alloc");
        buffer.write(bytes).expect("write");
        buffer
    }

    fn floats(buffer: &DeviceBuffer, count: usize) -> Vec<f32> {
        let mut bytes = vec![0u8; count * 4];
        buffer.read(&mut bytes).expect("read");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    }

    fn bytes_f32(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    struct Kernels {
        q8: Vec<Function>,
        q8_tiled: [Function; 2],
        bf16: Function,
        bf16_tiled: Vec<(bf16_gemm::TiledBlock, Function)>,
        round: Function,
        sum: Function,
        sets: Function,
        q8_plain: Function,
        q8_decode: Function,
        bf16_plain: Function,
        _keep: Vec<Arc<LoadedModule>>,
    }

    fn kernels(card: &Arc<Card>) -> (Target, Kernels) {
        let t = crate::engine::target_of(card).expect("a served card");
        let mut keep = Vec::new();
        let mut load = |kernel| load_kernel(card, kernel, &mut keep).expect("load");
        let ks = Kernels {
            q8: SLICED_GROUPS
                .iter()
                .map(|g| load(q8_gemm::q8_gemm_s8_sliced_f16_scales(t, *g).unwrap()))
                .collect(),
            q8_tiled: [
                load(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales(t, Q8_STAGES).unwrap()),
                load(q8_gemm::q8_gemm_s8_tiled_sliced_f16_scales_r64(t, Q8_STAGES).unwrap()),
            ],
            bf16: load(bf16_gemm::bf16_gemm_sliced(t).unwrap()),
            bf16_tiled: bf16_gemm::TiledBlock::ALL
                .iter()
                .map(|&b| (b, load(bf16_gemm::bf16_gemm_tiled(t, b).unwrap())))
                .collect(),
            round: load(bf16_gemm::round_rows_bf16(t).unwrap()),
            sum: load(sum_slices(t).unwrap()),
            sets: load(sum_slice_sets(t).unwrap()),
            q8_plain: load(q8_gemm::q8_gemm_s8(t, 1).unwrap()),
            q8_decode: load(q8_gemm::q8_gemm_s8_decode_f16_scales(t).unwrap()),
            bf16_plain: load(bf16_gemm::bf16_gemm(t).unwrap()),
            _keep: keep,
        };
        (t, ks)
    }

    /// A `Q8_0` matrix and its activations on the card and on the host: the weights' scales a file's `f16`, on the
    /// card as the halves the Stream engine's kernels read and widened to `f32` (the plain product's), on the host
    /// widened.
    struct Q8Case {
        k: usize,
        n: usize,
        codes: Vec<i8>,
        scales: Vec<f32>,
        w_codes: DeviceBuffer,
        w_scales: DeviceBuffer,
        w_halves: DeviceBuffer,
        x_codes: Vec<i8>,
        x_scales: Vec<f32>,
    }

    /// A scale over several binades, some zero.
    fn scale(rng: &mut Rng) -> f32 {
        let r = rng.next();
        if r.is_multiple_of(19) {
            0.0
        } else {
            ((r >> 11) as f32 / (1u64 << 53) as f32 + 0.5) * 2f32.powi((r % 9) as i32 - 6)
        }
    }

    impl Q8Case {
        fn new(card: &Arc<Card>, rng: &mut Rng, (k, n): (usize, usize), tokens: usize) -> Self {
            let codes: Vec<i8> = (0..n * k).map(|_| rng.next() as i8).collect();
            let halves: Vec<u16> = (0..n * k / 32)
                .map(|_| crate::vision::f16_bits(scale(rng)).expect("a half"))
                .collect();
            let scales: Vec<f32> = halves
                .iter()
                .map(|h| crate::emitter::kernels::attention::f16_bits_to_f32(*h))
                .collect();
            let raw: Vec<u8> = codes.iter().map(|c| *c as u8).collect();
            let w_codes = upload(card, &q8_gemm::q8_tile_major_repack(&raw, n, k));
            let w_scales = upload(card, &bytes_f32(&scales));
            let w_halves = upload(
                card,
                &halves
                    .iter()
                    .flat_map(|h| h.to_le_bytes())
                    .collect::<Vec<u8>>(),
            );
            let x_codes: Vec<i8> = (0..tokens * k).map(|_| rng.next() as i8).collect();
            let x_scales: Vec<f32> = (0..tokens * k / 32).map(|_| scale(rng)).collect();
            Self {
                k,
                n,
                codes,
                scales,
                w_codes,
                w_scales,
                w_halves,
                x_codes,
                x_scales,
            }
        }

        /// The host's restatement: each slice's chain `fma(f32(dot), ws * xs, acc)` from `+0` over its blocks, the
        /// slices' sums added in order from `-0`.
        fn reference(&self, slices: usize, row: usize, token: usize) -> f32 {
            let blocks = self.k / 32;
            let per = blocks / slices;
            let mut total = -0.0f32;
            for s in 0..slices {
                let mut acc = 0.0f32;
                for b in s * per..(s + 1) * per {
                    let dot: i32 = (0..32)
                        .map(|i| {
                            i32::from(self.codes[row * self.k + 32 * b + i])
                                * i32::from(self.x_codes[token * self.k + 32 * b + i])
                        })
                        .sum();
                    let p = self.scales[row * blocks + b] * self.x_scales[token * blocks + b];
                    acc = (dot as f32).mul_add(p, acc);
                }
                total += acc;
            }
            total
        }
    }

    /// The Stream engine's road of a `Q8_0` product over tokens `first .. first + m`, in the warp up to `warp` rows
    /// ([`WARP_PRODUCT_ROWS`], for a residual read the target's
    /// `warp_read_rows`).
    fn q8_road(
        card: &Arc<Card>,
        ks: &Kernels,
        t: Target,
        case: &Q8Case,
        (first, m): (usize, usize),
        warp: u32,
    ) -> Vec<f32> {
        let (k, n) = (case.k as u32, case.n as u32);
        let slices = k_slices(t, k, n);
        let x_codes = upload(
            card,
            &case.x_codes[first * case.k..(first + m) * case.k]
                .iter()
                .map(|c| *c as u8)
                .collect::<Vec<u8>>(),
        );
        let blocks = case.k / 32;
        let x_scales = upload(
            card,
            &bytes_f32(&case.x_scales[first * blocks..(first + m) * blocks]),
        );
        let out = card.alloc(m * case.n * 4).expect("alloc");
        out.fill(0x5a).unwrap();
        let m32 = m as u32;
        let args = |out| q8_args(case, (&x_codes, &x_scales), out, (k, n, m32));
        if m32 > warp {
            let narrow = q8_gemm::takes_narrow_blocks(t, n, m32);
            let c = if narrow {
                q8_gemm::tiled_narrow_launch_config(k, n, m32, Q8_STAGES)
            } else {
                q8_gemm::tiled_stages_launch_config(k, n, m32, Q8_STAGES)
            }
            .unwrap();
            let mut a = args(&out);
            a.push(Arg::U32(k / 64 / slices));
            ks.q8_tiled[usize::from(narrow)]
                .launch(c.grid, c.block, c.dynamic_shared_bytes, &a, None)
                .unwrap();
        } else if slices == 1 && m32 <= q8_gemm::DECODE_MOST_TOKENS {
            // the engine's one-slice decode: the decode product, one output
            let c = q8_gemm::decode_launch_config(k, n, m32, n).unwrap();
            let mut a = args(&out);
            a.insert(5, Arg::Ptr(&out));
            a.push(Arg::U32(n));
            ks.q8_decode.launch(c.grid, c.block, 0, &a, None).unwrap();
        } else {
            let at = warp_groups(m32);
            let c = q8_gemm::sliced_launch_config(k, n, m32, SLICED_GROUPS[at], slices).unwrap();
            let parts = card.alloc(slices as usize * m * case.n * 4).expect("alloc");
            let target = if slices > 1 { &parts } else { &out };
            ks.q8[at]
                .launch(c.grid, c.block, 0, &args(target), None)
                .unwrap();
            if slices > 1 {
                sum(ks, &parts, &out, n * m32, slices);
            }
        }
        card.synchronize().unwrap();
        floats(&out, m * case.n)
    }

    /// A `Q8_0` product's arguments on the Stream engine's road (its weights' `f16` scales).
    fn q8_args<'a>(
        case: &'a Q8Case,
        (x_codes, x_scales): (&'a DeviceBuffer, &'a DeviceBuffer),
        out: &'a DeviceBuffer,
        (k, n, m): (u32, u32, u32),
    ) -> Vec<Arg<'a>> {
        vec![
            Arg::Ptr(&case.w_codes),
            Arg::Ptr(&case.w_halves),
            Arg::Ptr(x_codes),
            Arg::Ptr(x_scales),
            Arg::Ptr(out),
            Arg::U32(k),
            Arg::U32(n),
            Arg::U32(m),
        ]
    }

    /// A `BF16` decode product's arguments.
    fn bf16_args<'a>(
        w: &'a DeviceBuffer,
        x: &'a DeviceBuffer,
        out: &'a DeviceBuffer,
        (k, n, m): (u32, u32, u32),
    ) -> Vec<Arg<'a>> {
        vec![
            Arg::Ptr(w),
            Arg::Ptr(x),
            Arg::Ptr(out),
            Arg::U32(k),
            Arg::U32(n),
            Arg::U32(m),
        ]
    }

    fn sum(ks: &Kernels, parts: &DeviceBuffer, out: &DeviceBuffer, count: u32, slices: u32) {
        let c = sum_launch_config(count).unwrap();
        ks.sum
            .launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::Ptr(parts),
                    Arg::Ptr(out),
                    Arg::U32(count),
                    Arg::U32(slices),
                ],
                None,
            )
            .unwrap();
    }

    /// The Stream engine's road of a `BF16` product over `x`'s tokens `first .. first + m`.
    #[allow(clippy::too_many_arguments)]
    fn bf16_road(
        card: &Arc<Card>,
        ks: &Kernels,
        t: Target,
        w: &DeviceBuffer,
        (k, n): (usize, usize),
        x: &[f32],
        first: usize,
        m: usize,
    ) -> Vec<f32> {
        let (kk, nn, mm) = (k as u32, n as u32, m as u32);
        let slices = k_slices(t, kk, nn);
        let xb = upload(card, &bytes_f32(&x[first * k..(first + m) * k]));
        let out = card.alloc(m * n * 4).expect("alloc");
        out.fill(0x5a).unwrap();
        if mm > WARP_PRODUCT_ROWS {
            let xh = card.alloc(m * k * 2).expect("alloc");
            let pairs = mm * kk / 2;
            let c = bf16_gemm::round_rows_launch_config(pairs).unwrap();
            ks.round
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[Arg::Ptr(&xb), Arg::Ptr(&xh), Arg::U32(pairs)],
                    None,
                )
                .unwrap();
            let block = bf16_gemm::TiledBlock::of(t, nn, mm);
            let f = &ks.bf16_tiled.iter().find(|(b, _)| *b == block).unwrap().1;
            let c = bf16_gemm::launch_config_tiled(kk, nn, mm, block).unwrap();
            f.launch(
                c.grid,
                c.block,
                c.dynamic_shared_bytes,
                &[
                    Arg::Ptr(w),
                    Arg::Ptr(&xh),
                    Arg::Ptr(&out),
                    Arg::U32(kk),
                    Arg::U32(nn),
                    Arg::U32(mm),
                    Arg::U32(kk / 64 / slices),
                ],
                None,
            )
            .unwrap();
        } else {
            let c = bf16_gemm::launch_config_sliced(kk, nn, mm, slices).unwrap();
            let parts = card.alloc(slices as usize * m * n * 4).expect("alloc");
            let target = if slices > 1 { &parts } else { &out };
            ks.bf16
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &[
                        Arg::Ptr(w),
                        Arg::Ptr(&xb),
                        Arg::Ptr(target),
                        Arg::U32(kk),
                        Arg::U32(nn),
                        Arg::U32(mm),
                    ],
                    None,
                )
                .unwrap();
            if slices > 1 {
                sum(ks, &parts, &out, nn * mm, slices);
            }
        }
        card.synchronize().unwrap();
        floats(&out, m * n)
    }

    /// The windows of a pass of 70 tokens each road is run over: every row count from 1 to 33 (a lone row, a warp's one, two
    /// and four groups, the first tiled count), each at a place of its own, a lone row at a second place and a tiled pass of
    /// 64 rows.
    fn windows() -> impl Iterator<Item = (usize, usize)> {
        (1..=33)
            .map(|m| (m * 23 % (TOKENS + 1 - m), m))
            .chain([(33, 1), (6, 64)])
    }
    const TOKENS: usize = 70;

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|v| v.to_bits()).collect()
    }

    /// **The Stream engine's `Q8_0` products of every slice count, alone, in a decode group and in a prompt pass**:
    /// every window's rows are the 70-token prompt pass's bits, and every output is the host's restatement of the slices
    /// bit for bit (the tiled pass whole, a lone row's), over the weights' `f16` scales the Stream engine's kernels widen.
    #[test]
    #[ignore = "opens card 0"]
    fn a_sliced_q8_products_rows_are_one_on_every_road_and_the_hosts_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let (t, ks) = kernels(&card);
        let mut rng = Rng(0x51ce_d000_0000_0001);
        // the residual's `down_inject`, the indexer-wide and the mixers' products, one unsplit
        for shape in [
            (8192usize, 272usize),
            (2048, 1024),
            (2048, 512),
            (4096, 128),
            (2048, 4096),
        ] {
            let case = Q8Case::new(&card, &mut rng, shape, TOKENS);
            let slices = k_slices(t, shape.0 as u32, shape.1 as u32) as usize;
            let whole = q8_road(&card, &ks, t, &case, (0, TOKENS), WARP_PRODUCT_ROWS);
            for token in 0..TOKENS {
                for row in 0..shape.1 {
                    let want = case.reference(slices, row, token);
                    assert_eq!(
                        whole[token * shape.1 + row].to_bits(),
                        want.to_bits(),
                        "{shape:?} ({slices} slices) token {token} row {row}"
                    );
                }
            }
            // (the whole pass and its wide windows in the warp too, as a residual read takes them)
            let roads = windows().map(|window| (window, WARP_PRODUCT_ROWS));
            let reads = [(0, TOKENS), (9, 33), (6, 64)].map(|window| (window, TOKENS as u32));
            for ((first, m), warp) in roads.chain(reads) {
                let part = q8_road(&card, &ks, t, &case, (first, m), warp);
                assert_eq!(
                    bits(&part),
                    bits(&whole[first * shape.1..(first + m) * shape.1]),
                    "{shape:?} ({slices} slices) tokens {first}..{} warp {warp}",
                    first + m
                );
            }
            eprintln!("q8 {shape:?}: {slices} slices, every road the host's bits");
        }
    }

    /// **The Stream engine's `BF16` products of every slice count, alone, in a decode group and in a prompt pass**: every
    /// window's rows are the 70-token prompt pass's bits, and every output is within `1e-5` of the term magnitudes of an
    /// `f64` sum over the BF16-rounded inputs (the bound of `bf16_split`'s test).
    #[test]
    #[ignore = "opens card 0"]
    fn a_sliced_bf16_products_rows_are_one_on_every_road_and_near_the_exact_sum() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let (t, ks) = kernels(&card);
        let mut rng = Rng(0x51ce_d000_0000_0002);
        let value = |bits: u16| f64::from(f32::from_bits(u32::from(bits) << 16));
        for (k, n) in [
            (8192usize, 272usize),
            (2048, 64),
            (2048, 32),
            (2048, 512),
            (2048, 128),
            (256, 8192),
        ] {
            let weights: Vec<u16> = (0..n * k)
                .map(|_| bf16_gemm::f32_to_bf16_bits(rng.unit(0.2)))
                .collect();
            let w = upload(
                &card,
                &bf16_gemm::bf16_tile_major_repack(
                    &weights
                        .iter()
                        .flat_map(|b| b.to_le_bytes())
                        .collect::<Vec<u8>>(),
                    n,
                    k,
                ),
            );
            let x: Vec<f32> = (0..TOKENS * k).map(|_| rng.unit(3.0)).collect();
            let rounded: Vec<u16> = x.iter().map(|v| bf16_gemm::f32_to_bf16_bits(*v)).collect();
            let slices = k_slices(t, k as u32, n as u32);
            let whole = bf16_road(&card, &ks, t, &w, (k, n), &x, 0, TOKENS);
            for token in 0..TOKENS {
                for row in 0..n {
                    let (mut acc, mut mag) = (0.0f64, 0.0f64);
                    for c in 0..k {
                        let term = value(rounded[token * k + c]) * value(weights[row * k + c]);
                        acc += term;
                        mag += term.abs();
                    }
                    let got = f64::from(whole[token * n + row]);
                    assert!(
                        (got - acc).abs() <= 1e-5 * mag + 1e-30,
                        "({k}, {n}) token {token} row {row}: {got} against {acc}"
                    );
                }
            }
            for (first, m) in windows() {
                let part = bf16_road(&card, &ks, t, &w, (k, n), &x, first, m);
                assert_eq!(
                    bits(&part),
                    bits(&whole[first * n..(first + m) * n]),
                    "({k}, {n}) ({slices} slices) tokens {first}..{}",
                    first + m
                );
            }
            eprintln!(
                "bf16 ({k}, {n}): {slices} slices, every road one row's bits, within the bound"
            );
        }
    }

    /// **A wide pass's blocks, chosen by its tokens, answer the narrow pass's bits**
    /// ([`q8_gemm::takes_narrow_blocks`], [`bf16_gemm::TiledBlock::of`]): each window of a 2,048-token pass, computed alone,
    /// is that pass's own rows over the Stream engine's narrow matrices, the windows on both sides of each choice.
    ///
    /// **Mutation caught:** a block that sums a token's slices in another order, or whose last tile's rows run over.
    #[test]
    #[ignore = "opens card 0"]
    fn a_wide_passes_blocks_are_the_narrow_passes_bits() {
        const WIDE: usize = 2048;
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let (t, ks) = kernels(&card);
        let mut rng = Rng(0x51ce_d000_0000_0005);
        let windows = [
            (0, 70),
            (61, 128),
            (5, 256),
            (300, 513),
            (1000, 1024),
            (3, 2045),
        ];
        for (k, n) in [
            (8192_usize, 272_usize),
            (2048, 512),
            (2048, 128),
            (2048, 1024),
        ] {
            let mut blocks = std::collections::BTreeSet::new();
            let case = Q8Case::new(&card, &mut rng, (k, n), WIDE);
            let whole = q8_road(&card, &ks, t, &case, (0, WIDE), WARP_PRODUCT_ROWS);
            let weights: Vec<u8> = (0..n * k)
                .flat_map(|_| bf16_gemm::f32_to_bf16_bits(rng.unit(0.2)).to_le_bytes())
                .collect();
            let w = upload(&card, &bf16_gemm::bf16_tile_major_repack(&weights, n, k));
            let x: Vec<f32> = (0..WIDE * k).map(|_| rng.unit(3.0)).collect();
            let bf16_whole = bf16_road(&card, &ks, t, &w, (k, n), &x, 0, WIDE);
            for (first, m) in windows {
                let rows = first * n..(first + m) * n;
                let part = q8_road(&card, &ks, t, &case, (first, m), WARP_PRODUCT_ROWS);
                assert!(
                    bits(&part) == bits(&whole[rows.clone()]),
                    "q8 ({k}, {n}) tokens {first}..{}",
                    first + m
                );
                let part = bf16_road(&card, &ks, t, &w, (k, n), &x, first, m);
                assert!(
                    bits(&part) == bits(&bf16_whole[rows]),
                    "bf16 ({k}, {n}) tokens {first}..{}",
                    first + m
                );
                blocks.insert(format!(
                    "{:?}, q8 {}",
                    bf16_gemm::TiledBlock::of(t, n as u32, m as u32),
                    if q8_gemm::takes_narrow_blocks(t, n as u32, m as u32) {
                        64
                    } else {
                        128
                    }
                ));
            }
            eprintln!("({k}, {n}): one row's bits on {blocks:?}");
        }
    }

    /// **Diagnostic**: a decode row's product, the unsliced decode kernel (`q8_gemm_s8_g1`, `bf16_gemm`) against the
    /// sliced one and its sum, over the Stream engine's narrow shapes (weights past the L2 between launches are not
    /// forced: a figure of the kernels, not of a served step).
    #[test]
    #[ignore = "opens card 0"]
    fn the_sliced_decode_products_time() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let (t, ks) = kernels(&card);
        let mut rng = Rng(0x51ce_d000_0000_0003);
        let time = |f: &dyn Fn()| {
            for _ in 0..20 {
                f();
            }
            card.synchronize().unwrap();
            let start = std::time::Instant::now();
            for _ in 0..500 {
                f();
            }
            card.synchronize().unwrap();
            start.elapsed().as_secs_f64() * 1e6 / 500.0
        };
        for (k, n) in [
            (8192u32, 272u32),
            (2048, 64),
            (2048, 512),
            (256, 8192),
            (2048, 1024),
        ] {
            let slices = k_slices(t, k, n);
            let (ku, nu) = (k as usize, n as usize);
            let case = Q8Case::new(&card, &mut rng, (ku, nu), 1);
            let xc = upload(
                &card,
                &case.x_codes.iter().map(|c| *c as u8).collect::<Vec<u8>>(),
            );
            let xs = upload(&card, &bytes_f32(&case.x_scales));
            let out = card.alloc(nu * 4).unwrap();
            let parts = card.alloc(slices as usize * nu * 4).unwrap();
            let q8_args = |o| q8_args(&case, (&xc, &xs), o, (k, n, 1));
            let plain = time(&|| {
                let c = q8_gemm::gemm_launch_config(k, n, 1, 1).unwrap();
                // the plain product reads the widened scales
                let mut args = q8_args(&out);
                args[1] = Arg::Ptr(&case.w_scales);
                ks.q8_plain.launch(c.grid, c.block, 0, &args, None).unwrap();
            });
            let sliced = time(&|| {
                let c = q8_gemm::sliced_launch_config(k, n, 1, 1, slices).unwrap();
                let o = if slices > 1 { &parts } else { &out };
                ks.q8[0]
                    .launch(c.grid, c.block, 0, &q8_args(o), None)
                    .unwrap();
                if slices > 1 {
                    sum(&ks, &parts, &out, n, slices);
                }
            });
            let w = upload(&card, &vec![0x3fu8; ku * nu * 2]);
            let x = upload(&card, &bytes_f32(&vec![0.5f32; ku]));
            let bf16_args = |o| bf16_args(&w, &x, o, (k, n, 1));
            let bf16_plain = time(&|| {
                let c = bf16_gemm::launch_config(k, n, 1).unwrap();
                ks.bf16_plain
                    .launch(c.grid, c.block, 0, &bf16_args(&out), None)
                    .unwrap();
            });
            let bf16_sliced = time(&|| {
                let c = bf16_gemm::launch_config_sliced(k, n, 1, slices).unwrap();
                let o = if slices > 1 { &parts } else { &out };
                ks.bf16
                    .launch(c.grid, c.block, 0, &bf16_args(o), None)
                    .unwrap();
                if slices > 1 {
                    sum(&ks, &parts, &out, n, slices);
                }
            });
            eprintln!(
                "diagnostic: {k} x {n}, {slices} slices, one row: q8 {plain:.1} -> {sliced:.1} us, bf16 \
                 {bf16_plain:.1} -> {bf16_sliced:.1} us"
            );
        }
    }

    /// **A decode pass's merged `[beta | alpha]` and its sets' sum answer the two products' own bits, and so does one
    /// launch summing four products' slices** (the Stream engine's GDN and QSA decode roads): the `BF16` product of the
    /// 64 rows of both halves, its slices summed apart by `sum_slice_sets`, equals each half's own sliced product summed by
    /// `sum_slices`, at one, three and eight rows; and the key, value and indexer products' planes (`Q8_0` 2,048 x 512
    /// twice, `BF16` 2,048 x 512 and 2,048 x 128) summed in one `sum_slice_sets` launch equal each product's own sum.
    ///
    /// **Mutation caught:** a set's planes read at another set's stride or plane, a half's first column off, a set's
    /// sum in another order, a set skipped.
    #[test]
    #[ignore = "opens card 0"]
    fn merged_halves_and_set_sums_are_each_products_own_bits() {
        let card = Driver::load().expect("driver").open(0).expect("card 0");
        let (t, ks) = kernels(&card);
        let mut rng = Rng(0x51ce_d000_0000_0004);
        let (k, heads) = (2048usize, 32usize);
        let weights: Vec<u16> = (0..2 * heads * k)
            .map(|_| bf16_gemm::f32_to_bf16_bits(rng.unit(0.2)))
            .collect();
        let raw: Vec<u8> = weights.iter().flat_map(|b| b.to_le_bytes()).collect();
        let w = upload(
            &card,
            &bf16_gemm::bf16_tile_major_repack(&raw, 2 * heads, k),
        );
        let halves = [
            upload(
                &card,
                &bf16_gemm::bf16_tile_major_repack(&raw[..heads * k * 2], heads, k),
            ),
            upload(
                &card,
                &bf16_gemm::bf16_tile_major_repack(&raw[heads * k * 2..], heads, k),
            ),
        ];
        let slices = k_slices(t, k as u32, heads as u32);
        assert_eq!(
            slices,
            k_slices(t, k as u32, 2 * heads as u32),
            "the halves cut as the whole"
        );
        assert!(slices > 1);
        // the sets' launch: `sets` of (parts, out, cols, stride, slices, plane)
        let launch_sets =
            |m: u32, sets: &[(&DeviceBuffer, usize, &DeviceBuffer, u32, u32, u32, u32)]| {
                let views: Vec<_> = sets
                    .iter()
                    .map(|(parts, at, ..)| parts.view(*at, parts.len() - at).unwrap())
                    .collect();
                let mut args = vec![Arg::U32(m)];
                let mut outputs = 0;
                for (set, view) in sets.iter().zip(&views) {
                    outputs += m * set.3;
                    args.extend([
                        Arg::View(view),
                        Arg::Ptr(set.2),
                        Arg::U32(set.3),
                        Arg::U32(set.4),
                        Arg::U32(set.5),
                        Arg::U32(set.6),
                    ]);
                }
                for _ in sets.len()..SLICE_SETS {
                    args.extend([
                        Arg::View(&views[0]),
                        Arg::Ptr(sets[0].2),
                        Arg::U32(0),
                        Arg::U32(0),
                        Arg::U32(1),
                        Arg::U32(0),
                    ]);
                }
                let c = sum_sets_launch_config(outputs).unwrap();
                ks.sets.launch(c.grid, c.block, 0, &args, None).unwrap();
            };
        for m in [1usize, 3, 8] {
            let mm = m as u32;
            let x: Vec<f32> = (0..m * k).map(|_| rng.unit(3.0)).collect();
            let xb = upload(&card, &bytes_f32(&x));
            // each half's own road
            let mut own = Vec::new();
            for half in &halves {
                own.push(bf16_road_on(&card, &ks, half, (k, heads), &xb, mm, slices));
            }
            // the merged product, its halves summed apart in one launch
            let n2 = 2 * heads as u32;
            let parts = card
                .alloc(slices as usize * m * 2 * heads * 4)
                .expect("alloc");
            let c = bf16_gemm::launch_config_sliced(k as u32, n2, mm, slices).unwrap();
            ks.bf16
                .launch(
                    c.grid,
                    c.block,
                    0,
                    &bf16_args(&w, &xb, &parts, (k as u32, n2, mm)),
                    None,
                )
                .unwrap();
            let outs = [
                card.alloc(m * heads * 4).unwrap(),
                card.alloc(m * heads * 4).unwrap(),
            ];
            let h = heads as u32;
            launch_sets(
                mm,
                &[
                    (&parts, 0, &outs[0], h, n2, slices, n2 * mm),
                    (&parts, heads * 4, &outs[1], h, n2, slices, n2 * mm),
                ],
            );
            card.synchronize().unwrap();
            for (half, out) in outs.iter().enumerate() {
                assert_eq!(
                    bits(&floats(out, m * heads)),
                    bits(&own[half]),
                    "m={m}: half {half} of the merged product"
                );
            }
        }
        // four products' planes summed in one launch, each against its own sum
        let m = 5usize;
        let mm = m as u32;
        let shapes = [(2048usize, 512usize), (2048, 512), (2048, 512), (2048, 128)];
        let mut planes = Vec::new();
        let mut want = Vec::new();
        let mut outs = Vec::new();
        for &(kk, n) in &shapes {
            let s = k_slices(t, kk as u32, n as u32);
            let values: Vec<f32> = (0..s as usize * m * n).map(|_| rng.unit(9.0)).collect();
            let parts = upload(&card, &bytes_f32(&values));
            let out = card.alloc(m * n * 4).unwrap();
            sum(&ks, &parts, &out, (m * n) as u32, s);
            card.synchronize().unwrap();
            want.push(floats(&out, m * n));
            out.fill(0x5a).unwrap();
            planes.push((parts, s));
            outs.push(out);
        }
        let sets: Vec<_> = shapes
            .iter()
            .zip(&planes)
            .zip(&outs)
            .map(|((&(_, n), (parts, s)), out)| {
                let n = n as u32;
                (parts, 0, out, n, n, *s, n * mm)
            })
            .collect();
        launch_sets(mm, &sets);
        card.synchronize().unwrap();
        for (i, ((&(_, n), out), want)) in shapes.iter().zip(&outs).zip(&want).enumerate() {
            assert_eq!(bits(&floats(out, m * n)), bits(want), "set {i}");
        }
        eprintln!("{t:?}: merged [beta | alpha] and the sets' sums are each product's own bits");
    }

    /// The decode road of a `BF16` product over `m` rows of `x` already on the card: the sliced product and its sum.
    fn bf16_road_on(
        card: &Arc<Card>,
        ks: &Kernels,
        w: &DeviceBuffer,
        (k, n): (usize, usize),
        x: &DeviceBuffer,
        m: u32,
        slices: u32,
    ) -> Vec<f32> {
        let (kk, nn) = (k as u32, n as u32);
        let out = card.alloc(m as usize * n * 4).expect("alloc");
        let parts = card
            .alloc(slices as usize * m as usize * n * 4)
            .expect("alloc");
        let c = bf16_gemm::launch_config_sliced(kk, nn, m, slices).unwrap();
        ks.bf16
            .launch(
                c.grid,
                c.block,
                0,
                &bf16_args(w, x, &parts, (kk, nn, m)),
                None,
            )
            .unwrap();
        sum(ks, &parts, &out, nn * m, slices);
        card.synchronize().unwrap();
        floats(&out, m as usize * n)
    }
}
