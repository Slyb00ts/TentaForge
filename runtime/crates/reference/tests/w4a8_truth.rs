// =============================================================================
// File: w4a8_truth.rs
// Description: Bounds the reference W4A8 quantizer (Q8B32, ADR-0050 amendment 2026-11-12 §4) and SiLU (§6) against f64 truth, so a misreading shared by the reference and the definition crate cannot hide behind their bit equality.
// Example: cargo test -p tenta-reference --test w4a8_truth -- --nocapture
// =============================================================================

use tenta_reference::w4a8::{SILU_L2E, SILU_POLYNOMIAL, W4A8_BLOCK, W4A8_NAN, q8b32, silu};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }

    /// Uniform in `[-1, 1]`.
    fn signed_unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1_u64 << 52) as f64 - 1.0
    }
}

/// The value of a binary16 bit pattern, exact in binary32 (NaN and infinities included).
fn half_value(bits: u16) -> f32 {
    let sign = if bits & 0x8000 != 0 { -1.0_f64 } else { 1.0 };
    let exponent = i32::from((bits >> 10) & 31);
    let mantissa = f64::from(bits & 1023);
    let value = match exponent {
        0 => mantissa * 2.0_f64.powi(-24),
        31 if mantissa == 0.0 => f64::INFINITY,
        31 => f64::NAN,
        _ => (1024.0 + mantissa) * 2.0_f64.powi(exponent - 25),
    };
    (sign * value) as f32
}

/// What one block's check found: the largest reconstruction error, in steps.
struct BlockStats {
    worst_steps: f64,
}

/// Checks one block's codes and scale against the f64 truth of §4.
///
/// For a quantized block the stored step is `d = f32(m / 127)`. `t = f32(v * f32(127 / m))`
/// differs from the exact `v / d` by the three roundings of `d`, `rcp` and `t` (each at most
/// `2^-24` relative, `|v / d| <= 127 (1 + 2^-24)`): `|t - v / d| < 127 * 3.01 * 2^-24 < 2.3e-5`,
/// below `2^-15`. When `t` is subnormal its rounding is at most `2^-150` absolute, far inside the
/// same slack. `rne` moves `t` by at most a half, and `|t| < 127.5` so the clamp never engages.
/// So every element reconstructs within `(1/2 + 2^-15)` of a step: half a step, plus the
/// roundings of the three operations the text writes.
fn check_block(block: &[f32], codes: &[i8], d: f32) -> BlockStats {
    let zero_below = 2.0_f64.powi(-100);
    let special = block.iter().any(|x| !x.is_finite());
    if special {
        assert_eq!(d.to_bits(), W4A8_NAN, "a NaN or infinite block's scale");
        assert!(
            codes.iter().all(|&q| q == 0),
            "a NaN or infinite block's codes"
        );
        return BlockStats { worst_steps: 0.0 };
    }
    let m = block
        .iter()
        .map(|&x| f64::from(x).abs())
        .fold(0.0_f64, f64::max);
    if m < zero_below {
        assert_eq!(d.to_bits(), 0, "a zero block's scale is +0.0 (m = {m:e})");
        assert!(codes.iter().all(|&q| q == 0), "a zero block's codes");
        // Every element reconstructs to zero, within 2^-100 of its value.
        assert!(block.iter().all(|&x| f64::from(x).abs() < zero_below));
        return BlockStats { worst_steps: 0.0 };
    }
    let step = f64::from(d);
    let exact_step = m / 127.0;
    assert!(
        (step - exact_step).abs() <= exact_step * 2.0_f64.powi(-24),
        "d = {step:e} is not m / 127 = {exact_step:e} rounded"
    );
    let allowed = 0.5 + 2.0_f64.powi(-15);
    let mut worst = 0.0_f64;
    let mut reached_full_scale = false;
    for (&x, &q) in block.iter().zip(codes) {
        assert!((-127..=127).contains(&q), "code {q} outside -127..=127");
        let error = (f64::from(q) * step - f64::from(x)).abs() / step;
        assert!(
            error <= allowed,
            "{x:e} reconstructs as {q} * {step:e}, {error} steps away (m = {m:e})"
        );
        worst = worst.max(error);
        if f64::from(x).abs() == m {
            assert_eq!(
                q.unsigned_abs(),
                127,
                "the block's largest element is +-127"
            );
            reached_full_scale = true;
        }
    }
    assert!(reached_full_scale);
    BlockStats { worst_steps: worst }
}

fn check_blocks(values: &[f32]) -> f64 {
    let (codes, scales) = q8b32(values);
    assert_eq!(codes.len(), values.len());
    assert_eq!(scales.len(), values.len() / W4A8_BLOCK);
    let mut worst = 0.0_f64;
    let (blocks, _) = values.as_chunks::<W4A8_BLOCK>();
    let (block_codes, _) = codes.as_chunks::<W4A8_BLOCK>();
    for ((block, codes), &d) in blocks.iter().zip(block_codes).zip(&scales) {
        worst = worst.max(check_block(block, codes, d).worst_steps);
    }
    worst
}

/// Fills a block with random values of magnitude at most `top` and places `fixed` at their slots.
fn block_around(stream: &mut SplitMix64, top: f32, fixed: &[(usize, f32)]) -> [f32; W4A8_BLOCK] {
    let top = f64::from(top).min(f64::from(f32::MAX));
    let mut block: [f32; W4A8_BLOCK] = std::array::from_fn(|_| (stream.signed_unit() * top) as f32);
    for &(i, v) in fixed {
        block[i] = v;
    }
    block
}

#[test]
fn q8b32_reconstructs_every_value_within_half_a_step_of_the_f64_truth() {
    let mut stream = SplitMix64(0x0a49_2e5f_0001);
    let mut values = Vec::new();
    // Every binary16 value as an element, beside a maximum of itself, the next binary32 above
    // its magnitude, twice it, one, and a large fixed maximum.
    for bits in 0..=u16::MAX {
        let h = half_value(bits);
        let m = h.abs();
        for top in [m, f32::from_bits(m.to_bits() + 1), m * 2.0, 1.0, 3.0e38] {
            let slot = usize::from(bits) % W4A8_BLOCK;
            let other = (slot + 11) % W4A8_BLOCK;
            let top_value = if bits % 2 == 0 { top } else { -top };
            let block = block_around(&mut stream, m.min(top), &[(slot, h), (other, top_value)]);
            values.extend_from_slice(&block);
        }
    }
    // Blocks drawn across the whole binary32 range, subnormal elements included: a top
    // exponent field, then each element up to 40 binades below it.
    for _ in 0..40_000 {
        let top_field = stream.below(255);
        let block: [f32; W4A8_BLOCK] = std::array::from_fn(|_| {
            let field = top_field.saturating_sub(stream.below(41));
            let sign = stream.below(2) << 31;
            f32::from_bits(sign | (field << 23) | stream.below(1 << 23))
        });
        values.extend_from_slice(&block);
    }
    // The zero threshold 2^-100 and its neighbours as the maximum.
    for bits in 0x0d7f_fff0_u32..=0x0d80_0010 {
        for _ in 0..4 {
            let top = f32::from_bits(bits);
            let slot = stream.below(32) as usize;
            let block = block_around(&mut stream, top, &[(slot, top)]);
            values.extend_from_slice(&block);
        }
    }
    // Extreme blocks: the largest finite maxima, a lone subnormal, ties at every half step.
    values.extend_from_slice(&block_around(&mut stream, f32::MAX, &[(0, f32::MAX)]));
    values.extend_from_slice(&block_around(&mut stream, f32::MAX, &[(5, -f32::MAX)]));
    values.extend_from_slice(&block_around(&mut stream, 0.0, &[(3, f32::from_bits(1))]));
    let ties: [f32; W4A8_BLOCK] =
        std::array::from_fn(|i| if i == 0 { 127.0 } else { i as f32 - 0.5 });
    values.extend_from_slice(&ties);
    let worst = check_blocks(&values);
    println!(
        "q8b32: {} blocks, worst reconstruction {worst:.9} steps (bound {:.9})",
        values.len() / W4A8_BLOCK,
        0.5 + 2.0_f64.powi(-15)
    );
    // Ties at half a step round to even: 1.5 -> 2, 2.5 -> 2.
    let (codes, scales) = q8b32(&ties);
    assert_eq!(scales[0], 1.0);
    assert_eq!(&codes[1..5], &[0, 2, 2, 4]);
    // NaN and infinite blocks.
    for special in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let block = block_around(&mut stream, 1.0, &[(17, special)]);
        check_blocks(&block);
    }
}

/// The binary32 ulp of a real `y` (the spacing of the binade it lies in, `2^-149` below the
/// normal range).
fn ulp_f32(y: f64) -> f64 {
    if y == 0.0 {
        return 2.0_f64.powi(-149);
    }
    let binade = y.abs().log2().floor() as i32;
    2.0_f64.powi(binade.max(-126) - 23)
}

/// The ulp bound of §6 at `t = f32(g * L2E)` for `t` in `[-32, 128)`, derived term by term:
///
/// - `t` stands for the exact `-g log2 e` with an error of at most half its own ulp (its rounding)
///   plus `|t|` times the relative error of `L2E` itself (about `1.3e-8`), plus `2^-25` where
///   `f = f32(t - n)` rounds (`t` in `(-1/2, 0)`, where `t - n` is not exact);
/// - an error `dt` in the exponent is a relative error `ln 2 * dt` in `E = 2^t`;
/// - the polynomial is within `1.4e-7` of `2^f` (`SAMPLED_WEIGHT_POLYNOMIAL`'s documented bound),
///   and its five fused roundings and the exact `* 2^n` add at most `3 * 2^-24`;
/// - `D = 1 + E` and `g / D` round once each (`2 * 2^-24`), and `silu = g / (1 + E)` carries at
///   most the relative error of `E` (`E / (1 + E) <= 1`);
/// - a relative error `r` is at most `r * 2^24` ulps (every binary32 `y` has `ulp(y) >= |y| 2^-24`),
///   and one more ulp covers a subnormal result's absolute rounding.
///
/// At `t` near 128 this is about 73 ulps (the exponent's rounding dominates: `2^-18` absolute at
/// `|t| >= 64`); for `|t| < 1` it is about 7.
fn silu_ulp_bound(t: f32, l2e_relative_error: f64) -> f64 {
    let t64 = f64::from(t);
    let exponent_error = 0.5 * ulp_f32(t64) + t64.abs() * l2e_relative_error + 2.0_f64.powi(-25);
    let relative = std::f64::consts::LN_2 * exponent_error
        + 1.4e-7
        + 3.0 * 2.0_f64.powi(-24)
        + 2.0 * 2.0_f64.powi(-24);
    relative * 2.0_f64.powi(24) + 1.0
}

struct SiluCensus {
    count: u64,
    worst_ulps: f64,
    worst_at: f32,
    worst_ratio: f64,
}

fn silu_census(values: impl Iterator<Item = f32>) -> SiluCensus {
    let l2e = f32::from_bits(SILU_L2E);
    let l2e_relative_error =
        (f64::from(l2e) + std::f64::consts::LOG2_E).abs() / std::f64::consts::LOG2_E;
    assert!(l2e_relative_error < 2.0_f64.powi(-25));
    let mut census = SiluCensus {
        count: 0,
        worst_ulps: 0.0,
        worst_at: 0.0,
        worst_ratio: 0.0,
    };
    for g in values {
        census.count += 1;
        let r = silu(g);
        if g.is_nan() {
            assert_eq!(r.to_bits(), W4A8_NAN, "silu(NaN {:#x})", g.to_bits());
            continue;
        }
        if g == f32::NEG_INFINITY {
            assert_eq!(r.to_bits(), W4A8_NAN, "silu(-inf)");
            continue;
        }
        if g == f32::INFINITY {
            assert_eq!(r, f32::INFINITY, "silu(+inf)");
            continue;
        }
        let g64 = f64::from(g);
        let truth = g64 / (1.0 + (-g64).exp());
        let t = g * l2e;
        let error_ulps = (f64::from(r) - truth).abs() / ulp_f32(truth);
        if t >= 128.0 {
            // E saturates to +inf: the answer is -0.0, where the truth is below 2^-120.
            assert_eq!(r.to_bits(), (-0.0_f32).to_bits(), "silu({g:e}) at t >= 128");
            assert!(
                truth.abs() < 2.0_f64.powi(-120),
                "silu({g:e}) truth {truth:e}"
            );
            continue;
        }
        if t < -32.0 {
            // E is +0.0 and D is 1: the answer is g, within 2^-32 relative of the truth.
            assert_eq!(r.to_bits(), g.to_bits(), "silu({g:e}) at t < -32");
            assert!(error_ulps <= 1.0 / 128.0, "silu({g:e}) {error_ulps} ulps");
            continue;
        }
        let bound = silu_ulp_bound(t, l2e_relative_error);
        assert!(
            error_ulps <= bound,
            "silu({g:e} = {:#010x}) = {r:e}, truth {truth:e}: {error_ulps} ulps over {bound}",
            g.to_bits()
        );
        census.worst_ratio = census.worst_ratio.max(error_ulps / bound);
        if error_ulps > census.worst_ulps {
            census.worst_ulps = error_ulps;
            census.worst_at = g;
        }
    }
    census
}

fn report(what: &str, census: &SiluCensus) {
    println!(
        "silu {what}: {} values, worst {:.3} ulps at g = {:e} ({:#010x}), worst error / bound {:.3}",
        census.count,
        census.worst_ulps,
        census.worst_at,
        census.worst_at.to_bits(),
        census.worst_ratio
    );
}

#[test]
fn the_two_to_the_f_polynomial_meets_its_documented_bound() {
    // The bound `silu_ulp_bound` relies on: `1 + f (c1 + f (c2 + ... + f c5))` is within `1.4e-7`
    // relative of `2^f` on `[0, 1]` (evaluated exactly enough in f64; the f32 roundings are
    // counted separately). `f = 1` is included: `f32(t - n)` rounds to 1 for `t` just below zero.
    let c = SILU_POLYNOMIAL.map(|b| f64::from(f32::from_bits(b)));
    let mut worst = 0.0_f64;
    for k in 0..=(1_u32 << 20) {
        let f = f64::from(k) / f64::from(1_u32 << 20);
        let p = 1.0 + f * (c[0] + f * (c[1] + f * (c[2] + f * (c[3] + f * c[4]))));
        worst = worst.max((p / f.exp2() - 1.0).abs());
    }
    println!("2^f polynomial: worst relative error {worst:e} on [0, 1]");
    assert!(worst < 1.4e-7, "{worst:e}");
}

#[test]
fn silu_stays_within_its_derived_ulp_bound_of_the_f64_truth() {
    let l2e = f32::from_bits(SILU_L2E);
    // A strided census of every binary32, then 64 ulps either side of each region edge in `t`
    // and of the points where `n` steps.
    let mut values: Vec<f32> = (0..=u32::MAX / 4099)
        .map(|i| f32::from_bits(i * 4099))
        .collect();
    for edge in [
        -32.0_f32, -24.0, -1.0, -0.5, 0.0, 0.5, 1.0, 64.0, 127.0, 128.0,
    ] {
        let g0 = edge / l2e;
        for d in -64_i32..=64 {
            values.push(f32::from_bits(g0.to_bits().wrapping_add_signed(d)));
        }
    }
    values.extend([
        f32::NAN,
        f32::from_bits(0xffc0_0001),
        f32::INFINITY,
        f32::NEG_INFINITY,
        0.0,
        -0.0,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MIN_POSITIVE,
        f32::MAX,
        f32::MIN,
    ]);
    let census = silu_census(values.into_iter());
    report("strided census", &census);
    // The bound at its widest stays near the derivation's 73 ulps.
    assert!(silu_ulp_bound(127.99, 1.34e-8) < 74.0);
    // Signed zeros keep their sign.
    assert_eq!(silu(0.0).to_bits(), 0);
    assert_eq!(silu(-0.0).to_bits(), 0x8000_0000);
}

#[test]
#[ignore = "every binary32, about 4.3 billion values: run on demand with --release --ignored"]
fn silu_stays_within_its_derived_ulp_bound_over_every_binary32() {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()) as u64;
    let chunk = (1_u64 << 32).div_ceil(threads);
    let results: Vec<SiluCensus> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|k| {
                scope.spawn(move || {
                    let start = k * chunk;
                    let end = ((k + 1) * chunk).min(1 << 32);
                    silu_census((start..end).map(|b| f32::from_bits(b as u32)))
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut total = SiluCensus {
        count: 0,
        worst_ulps: 0.0,
        worst_at: 0.0,
        worst_ratio: 0.0,
    };
    for census in results {
        total.count += census.count;
        total.worst_ratio = total.worst_ratio.max(census.worst_ratio);
        if census.worst_ulps > total.worst_ulps {
            total.worst_ulps = census.worst_ulps;
            total.worst_at = census.worst_at;
        }
    }
    assert_eq!(total.count, 1 << 32);
    report("every binary32", &total);
}
