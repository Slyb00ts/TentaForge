// =============================================================================
// File: activate.rs
// Description: The activation of a prompt tile's sums and the scales of the codes that they become, each worked out once.
// Example: let factors = factors(k, matrix, columns, sums, own);
// =============================================================================

//! The block of an up projection has the sums of 128 rows, and a token's share one scale: the largest of its activated sums over
//! 127. The product of a matrix of 768 columns is over after six stages, so what follows it is worth as much care.
//!
//! **The activation** is the bounded squared ReLU of `nano_up`, `(16 tanh(x / 16))^2`, bit for bit. It leaves a 256th of it: the
//! powers of two of its first and last steps lie in its constants instead, and a power of two rounds nothing. The division
//! takes the card's own estimate of the reciprocal, whose last bit may be wrong, and mends the quotient by its rest. That this
//! has the bits of the long way for every FP32 number is what a card test holds.
//!
//! **The largest.** While a lane has several tokens, an exchange serves two of them: it keeps the half that its bit names and
//! gives its share of the other. So a warp leaves each token's largest with one lane and not with eight. Behind a barrier the
//! warps share the tokens out, and one lane works out a token's scale and what its values are multiplied by.

use super::{Int8Matrix, Lane, MMA_TOKENS, ROWS, SPAN, halves, larger};
use crate::emitter::{KernelBuilder, Reg, RegClass};

/// The bounded squared ReLU of `x` over 256, in its place.
pub(super) fn activated(k: &mut KernelBuilder, x: Reg) {
    let [a, b, z, below, r] = [0; 5].map(|_| k.reg(RegClass::F32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("max.NaN.f32 {x}, {x}, 0f00000000;"));
    k.line(format!("setp.lt.f32 {p}, {x}, 0f40800000;"));
    k.line(format!("mul.rn.f32 {z}, {x}, {x};"));
    // the series in (x / 16)^2: its numbers over 2^36, 2^28, 2^20, 2^12 and 2^4
    k.line(format!("fma.rn.f32 {a}, {z}, 0f2AB327A4, 0fAF5D0DD1;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f34088889;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0fB8AAAAAB;"));
    k.line(format!("fma.rn.f32 {a}, {a}, {z}, 0f3D800000;"));
    k.line(format!("mul.rn.f32 {a}, {a}, {x};"));
    k.line(format!("mul.rn.f32 {b}, {x}, 0fBE38AA3B;"));
    k.line(format!("ex2.approx.f32 {b}, {b};"));
    k.line(format!("sub.rn.f32 {z}, 0f3F800000, {b};"));
    k.line(format!("add.rn.f32 {b}, 0f3F800000, {b};"));
    k.line(format!("rcp.approx.ftz.f32 {r}, {b};"));
    let q = mended(k, z, b, [r, below]);
    k.line(format!("selp.f32 {x}, {a}, {q}, {p};"));
    k.line(format!("mul.rn.f32 {x}, {x}, {x};"));
}

/// `x / d` from the estimate `r` of `1 / d`.
fn mended(k: &mut KernelBuilder, x: Reg, d: Reg, [r, below]: [Reg; 2]) -> Reg {
    let [q, rest] = [0; 2].map(|_| k.reg(RegClass::F32));
    k.line(format!("mul.rn.f32 {q}, {x}, {r};"));
    k.line(format!("neg.f32 {below}, {q};"));
    k.line(format!("fma.rn.f32 {rest}, {below}, {d}, {x};"));
    k.line(format!("fma.rn.f32 {q}, {r}, {rest}, {q};"));
    q
}

/// The scale of the values whose largest is 256 times `most`, and what [`activated`] ones are multiplied by for their codes:
/// the bits of `block_scale`, for no activated sum is above 256.
pub(super) fn scale(k: &mut KernelBuilder, most: Reg) -> [Reg; 2] {
    let [scale, by, below, r, rest, largest, turn] = [0; 7].map(|_| k.reg(RegClass::F32));
    let p = k.reg(RegClass::Pred);
    k.line(format!("mov.b32 {largest}, 0f42FE0000;"));
    k.line(format!("mov.b32 {turn}, 0f3C010204;"));
    let whole = mended(k, most, largest, [turn, below]);
    k.line(format!("mul.rn.f32 {scale}, {whole}, 0f43800000;"));
    k.line(format!("rcp.approx.ftz.f32 {r}, {most};"));
    k.line(format!("neg.f32 {below}, {most};"));
    k.line(format!("fma.rn.f32 {rest}, {below}, {r}, 0f3F800000;"));
    k.line(format!("fma.rn.f32 {r}, {r}, {rest}, {r};"));
    let q = mended(k, largest, most, [r, below]);
    k.line(format!("mov.b32 {by}, {q};"));
    k.line(format!("setp.lt.f32 {p}, {most}, 0f09800000;"));
    for reg in [scale, by] {
        k.line(format!("@{p} mov.b32 {reg}, 0f00000000;"));
    }
    k.line(format!("setp.geu.f32 {p}, {most}, 0f7F800000;"));
    k.line(format!("@{p} mov.b32 {scale}, 0f7FC00000;"));
    [scale, by]
}

/// Leave each lane the largest of its values among the eight lanes 4, 8 and 16 apart, of as few values as they can share out.
/// The answer is the values that the lane ends with, each with its first place among them all and how far the bits of `g`
/// move it on from there.
fn shared_out(
    k: &mut KernelBuilder,
    mut values: Vec<Reg>,
    bits: [Reg; 3],
) -> Vec<(Reg, usize, [usize; 3])> {
    let mut kept: Vec<_> = (0..values.len()).map(|i| (i, [0; 3])).collect();
    let sent = k.reg(RegClass::B32);
    let theirs = k.reg(RegClass::F32);
    for (b, (step, upper)) in [4, 8, 16].into_iter().zip(bits).enumerate() {
        // an odd list is cut last alone: a place has to follow from the bits
        if values.len() % 2 == 1 && b < 2 {
            for &value in &values {
                larger(k, value, &[step]);
            }
            continue;
        }
        let half = values.len().div_ceil(2);
        let rest = values.split_off(half);
        kept.truncate(half);
        for (i, &value) in values.iter().enumerate() {
            let Some(&other) = rest.get(i) else {
                larger(k, value, &[step]);
                continue;
            };
            k.line(format!("selp.b32 {sent}, {value}, {other}, {upper};"));
            k.line(format!("selp.f32 {value}, {other}, {value}, {upper};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {sent}, {sent}, {step}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {theirs}, {sent};"));
            k.line(format!("max.NaN.f32 {value}, {value}, {theirs};"));
            kept[i].1[b] = half;
        }
    }
    let kept = values.into_iter().zip(kept);
    kept.map(|(value, (at, moves))| (value, at, moves))
        .collect()
}

/// `from` and so many bytes more as the lane's `bits` add.
fn moved(k: &mut KernelBuilder, from: Reg, bits: [Reg; 3], bytes: [usize; 3]) -> Reg {
    let mut at = from;
    for (bit, bytes) in bits.into_iter().zip(bytes) {
        if bytes > 0 {
            let [on, next] = [0; 2].map(|_| k.reg(RegClass::B32));
            k.line(format!("selp.b32 {on}, {bytes}, 0, {bit};"));
            k.line(format!("add.u32 {next}, {at}, {on};"));
            at = next;
        }
    }
    at
}

/// Where what the warp's part of a block has begins behind `base`, so many `bytes` for each part before it.
fn part_at(k: &mut KernelBuilder, (base, part): (Reg, Option<Reg>), bytes: u32) -> Reg {
    let Some(part) = part else {
        return base;
    };
    let at = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {at}, {part}, {bytes}, {base};"));
    at
}

/// Activate the sums of a block of whole parts of 128 rows in place, store the scales of its tokens' codes, four a token and
/// part from `scales_at` on, all places behind `base`, and
/// answer what the values of the lane's two tokens in each fragment are multiplied by. Two barriers are in it.
pub(super) fn factors(
    k: &mut KernelBuilder,
    (matrix, base): (Int8Matrix, Reg),
    sums: &[Vec<Reg>],
    own: &Lane,
    [most_at, factors_at, scales_at]: [u32; 3],
) -> Vec<[Reg; 2]> {
    // the warps of 128 rows share a token's scale
    let (wide, warps) = (sums.len(), SPAN / ROWS);
    let parts = matrix.warps() / warps;
    let tokens = MMA_TOKENS * wide as u32;
    let line = 4 * tokens;
    let [warp, tmp] = [0; 2].map(|_| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    let part = (parts > 1).then(|| {
        let part = k.reg(RegClass::B32);
        k.line(format!("shr.u32 {part}, {warp}, {};", warps.ilog2()));
        k.line(format!("and.b32 {warp}, {warp}, {};", warps - 1));
        part
    });
    let bits = [1, 2, 4].map(|bit| {
        let on = k.reg(RegClass::Pred);
        k.line(format!("and.b32 {tmp}, {}, {bit};", own.g));
        k.line(format!("setp.ne.u32 {on}, {tmp}, 0;"));
        on
    });
    // the first tokens of every fragment, then the second ones, so the first exchange is one of whole halves
    let mut most = vec![Vec::new(); 2];
    for sums in sums {
        for &sum in sums {
            activated(k, sum);
        }
        let [first, last] = halves(sums);
        for (most, (first, last)) in most.iter_mut().zip(first.iter().zip(last)) {
            let one = k.reg(RegClass::F32);
            k.line(format!("max.NaN.f32 {one}, {first}, {last};"));
            most.push(one);
        }
    }
    let ours = k.reg(RegClass::B32);
    let largest = part_at(k, (base, part), warps * line);
    k.line(format!("mad.lo.u32 {ours}, {warp}, {line}, {largest};"));
    k.line(format!("mad.lo.u32 {ours}, {}, 8, {ours};", own.t));
    for (value, at, [first, second, third]) in shared_out(k, most.concat(), bits) {
        // a place among the first tokens is a fragment, 32 bytes of the line
        assert!(at < wide && first == wide);
        let to = moved(k, ours, bits, [4, 32 * second, 32 * third]);
        let at = most_at as usize + 32 * at;
        k.line(format!("st.shared.f32 [{to}+{at}], {value};"));
    }
    k.line("bar.sync 0;");

    // a warp has as many tokens as there are fragments, four of them at a time
    let own_tokens = tokens.div_ceil(warps);
    let first = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {first}, {warp}, {own_tokens}, {};",
        own.t
    ));
    let theirs = k.reg(RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {theirs}, {}, {line}, {largest};",
        own.g
    ));
    let token = |k: &mut KernelBuilder, from: Reg, behind: usize| {
        let token = k.reg(RegClass::B32);
        k.line(format!("add.u32 {token}, {from}, {};", 4 * behind));
        k.line(format!("min.u32 {token}, {token}, {};", tokens - 1));
        token
    };
    let read = (0..own_tokens.div_ceil(4) as usize)
        .map(|i| {
            let (at, value) = (token(k, first, i), k.reg(RegClass::F32));
            k.line(format!("mad.lo.u32 {at}, {at}, 4, {theirs};"));
            k.line(format!("ld.shared.f32 {value}, [{at}+{most_at}];"));
            value
        })
        .collect();
    let own_factors = part_at(k, (base, part), line);
    let own_scales = part_at(k, (base, part), SPAN / 8);
    for (value, at, moves) in shared_out(k, read, bits) {
        let from = moved(k, first, bits, moves.map(|half| 4 * half));
        let at = token(k, from, at);
        let [scale, by] = scale(k, value);
        let to = k.reg(RegClass::B32);
        k.line(format!("mad.lo.u32 {to}, {at}, 4, {own_factors};"));
        k.line(format!("st.shared.f32 [{to}+{factors_at}], {by};"));
        let wide = parts * SPAN / 8;
        k.line(format!("mad.lo.u32 {to}, {at}, {wide}, {own_scales};"));
        k.line(format!(
            "st.shared.v4.f32 [{to}+{scales_at}], {{{scale}, {scale}, {scale}, {scale}}};"
        ));
    }
    k.line("bar.sync 0;");
    k.line(format!("mad.lo.u32 {ours}, {}, 8, {own_factors};", own.t));
    (0..wide)
        .map(|j| {
            let by = [0; 2].map(|_| k.reg(RegClass::F32));
            let [first, second] = by;
            let at = factors_at as usize + 32 * j;
            k.line(format!(
                "ld.shared.v2.f32 {{{first}, {second}}}, [{ours}+{at}];"
            ));
            by
        })
        .collect()
}
