// =============================================================================
// File: gemma4_projection.rs
// Description: Gemma 4's F16 per-layer projection, bit for bit the CPU Gemma 4 oracle's exact product: sixteen lanes
//              by column, each a multiply then an add in column order, summed by the fixed tree.
// Example: let (lanes, rows) = gemv_build(Target::Sm86, 1)?; gemma4_f16_gemv(Target::Sm86, 1, lanes, rows)?
// =============================================================================

//! **Arithmetic** (the CPU oracle's `tenta_backend_cpu::gemma4_oracle::f16_product`, the dense decoder's exact
//! product, ADR-0016 amendment of 2026-12-02):
//! - A weight is the file's `f16`, widened to `f32` exactly.
//! - Lane `l` of an output (row, token) starts at `+0` and takes `acc = acc + w * x` for the columns `l, l + 16, ...`
//!   in ascending order, the product rounded, then the sum.
//! - The sixteen lanes are added by the fixed tree: `l` with `l + 8`, then the eight with `+ 4`, the four with `+ 2`, the
//!   two together.
//!
//! Every operation is `.rn` and none is fused, so an output is a function of its weight row and its token alone.
//!
//! **Layouts.** Weights the file's, row-major `f16`, `K` a row; activations and outputs row-major `f32`.

use super::gemma4_kernels::regs;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// The most tokens [`gemma4_f16_gemv`] is built for.
pub const PROJECTION_MOST_TOKENS: u32 = 8;

/// Threads of a block of [`gemma4_f16_gemv`].
const GEMV_THREADS: u32 = 128;

/// Steps of sixteen columns a turn of [`gemma4_f16_gemv`] loads before it adds.
const GEMV_STEPS_A_TURN: u32 = 4;

/// The most rows a thread of [`gemma4_f16_gemv`] answers.
pub const GEMV_MOST_ROWS: u32 = 4;

/// The lanes a thread holds that [`gemma4_f16_gemv`] is built for.
pub const GEMV_LANES: [u32; 2] = [2, 4];

/// sm_86's build of [`gemma4_f16_gemv`] for each token count, `(lanes, rows)` a thread: the fastest of every build on
/// E2B's 8,960 rows of 1,536 columns (three runs within 3 %, `evidence/TF-P02-104/nvidia-gemma4-projection-20261202.md`).
/// Every build answers the same bits, so the choice moves no output.
const SM86_GEMV_BUILD_BY_TOKENS: [(u32, u32); PROJECTION_MOST_TOKENS as usize] = [
    (2, 1),
    (2, 2),
    (4, 3),
    (2, 4),
    (4, 3),
    (4, 2),
    (4, 2),
    (4, 2),
];

/// The build, `(lanes, rows)`, [`gemma4_f16_gemv`] runs on `target` for `tokens` tokens: the target's measured row.
/// `None` past [`PROJECTION_MOST_TOKENS`] and on a target no row was measured on (sm_86's alone so far).
#[must_use]
pub fn gemv_build(target: Target, tokens: u32) -> Option<(u32, u32)> {
    let table = match target {
        Target::Sm86 => &SM86_GEMV_BUILD_BY_TOKENS,
        Target::Sm89 | Target::Sm121a => return None,
    };
    table
        .get(usize::try_from(tokens.checked_sub(1)?).ok()?)
        .copied()
}

/// Builds `gemma4_f16_gemv_t{tokens}_l{lanes}_r{rows}(w, x, out, k, n, m)`: the product of `n` rows of `f16` weights by
/// `m <= tokens` tokens of `k` columns (a multiple of 64), `out[token][row]`, the module's arithmetic.
///
/// `16 / lanes` threads answer a row: thread `j` of them holds lanes `lanes * j ..`, the `lanes` consecutive columns it
/// loads as one word a step. A thread answers `rows` rows, `128 * lanes / 16` apart, and uses each token's activation
/// word for all of them; it keeps every (row, token)'s `lanes` sums. A turn of four steps loads the next turn's words
/// before it adds, so a warp keeps two turns of weights in flight. Each level `d` of the tree is a shuffle where `d`
/// reaches past a thread's lanes and an add inside the thread where it does not; the row's first thread stores. A token
/// past `m` reads the last one and stores nothing; a row past `n` reads the last row and stores nothing. Every build
/// answers the same bits. Block `(128, 1, 1)`, grid [`gemv_launch_config`]; `w` and `x` 16-byte aligned.
///
/// # Errors
/// A token count outside `1..=PROJECTION_MOST_TOKENS`, lanes outside [`GEMV_LANES`], rows outside
/// `1..=GEMV_MOST_ROWS`, or a builder error.
#[allow(clippy::too_many_lines)]
pub fn gemma4_f16_gemv(
    target: Target,
    tokens: u32,
    lanes: u32,
    rows: u32,
) -> Result<PtxKernel, EmitError> {
    if !(1..=PROJECTION_MOST_TOKENS).contains(&tokens) {
        return Err(EmitError::BadOperand(
            "an F16 matrix-vector product of 1 to 8 tokens",
        ));
    }
    if !GEMV_LANES.contains(&lanes) || !(1..=GEMV_MOST_ROWS).contains(&rows) {
        return Err(EmitError::BadOperand(
            "an F16 matrix-vector product of 2 or 4 lanes and 1 to 4 rows a thread",
        ));
    }
    let threads_a_row = 16 / lanes;
    let row_slots = GEMV_THREADS / threads_a_row;
    let width = lanes as usize;
    let mut k = KernelBuilder::new(
        target,
        &format!("gemma4_f16_gemv_t{tokens}_l{lanes}_r{rows}"),
    )?;
    k.exact_block([GEMV_THREADS, 1, 1])?;
    for name in ["w", "x", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["k", "n", "m"] {
        k.param(name, ArgKind::U32)?;
    }
    let (weights, x, out) = (k.ld_param("w")?, k.ld_param("x")?, k.ld_param("out")?);
    let (kk, n, m) = (k.ld_param("k")?, k.ld_param("n")?, k.ld_param("m")?);
    let r = regs(&mut k, RegClass::B32, 7);
    let (tid, side, slot, turns, c, tmp, last) = (r[0], r[1], r[2], r[3], r[4], r[5], r[6]);
    let p = regs(&mut k, RegClass::Pred, 4);
    let (done, again, first, ok) = (p[0], p[1], p[2], p[3]);
    let at = k.reg(RegClass::B64);
    k.line(format!("setp.eq.u32 {done}, {m}, 0;"));
    k.line(format!("@{done} ret;"));
    k.line(format!("mov.u32 {tid}, %tid.x;"));
    k.line(format!("and.b32 {side}, {tid}, {};", threads_a_row - 1));
    k.line(format!("setp.eq.u32 {first}, {side}, 0;"));
    // row `j` of this thread: `block * slots * rows + j * slots + tid / threads_a_row`
    k.line(format!("mov.u32 {slot}, %ctaid.x;"));
    k.line(format!(
        "shr.u32 {tmp}, {tid}, {};",
        threads_a_row.trailing_zeros()
    ));
    k.line(format!(
        "mad.lo.u32 {slot}, {slot}, {}, {tmp};",
        row_slots * rows
    ));
    let n_less = k.reg(RegClass::B32);
    k.line(format!("sub.u32 {n_less}, {n}, 1;"));
    // each row's first word: column `lanes * side` (a row past `n` reads the last row and stores nothing, so every
    // lane of a warp reaches the shuffles)
    let mut row_at = Vec::new();
    let mut row_index = Vec::new();
    for j in 0..rows {
        let (index, w_at) = (k.reg(RegClass::B32), k.reg(RegClass::B64));
        k.line(format!("add.u32 {index}, {slot}, {};", j * row_slots));
        k.line(format!("min.u32 {tmp}, {index}, {n_less};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {kk};"));
        k.line(format!("mad.lo.u32 {tmp}, {side}, {lanes}, {tmp};"));
        k.line(format!("mad.wide.u32 {w_at}, {tmp}, 2, {weights};"));
        row_at.push(w_at);
        row_index.push(index);
    }
    k.line(format!("shr.u32 {turns}, {kk}, 6;"));
    k.line(format!("sub.u32 {last}, {m}, 1;"));
    let mut token_rows = Vec::new();
    for t in 0..tokens {
        let xt = k.reg(RegClass::B64);
        k.line(format!("min.u32 {tmp}, {last}, {t};"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, {kk};"));
        k.line(format!("mad.lo.u32 {tmp}, {side}, {lanes}, {tmp};"));
        k.line(format!("mad.wide.u32 {xt}, {tmp}, 4, {x};"));
        token_rows.push(xt);
    }
    // the sums of (row j, token t), `lanes` each
    let acc: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..tokens)
                .map(|_| regs(&mut k, RegClass::F32, width))
                .collect()
        })
        .collect();
    for by_token in &acc {
        for sums in by_token {
            for lane in sums {
                k.line(format!("mov.b32 {lane}, 0f00000000;"));
            }
        }
    }
    // a step's word: `lanes` halves, one, two or four 32-bit words, a turn's of every row loaded before it adds
    let half_words = width / 2;
    let words: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..GEMV_STEPS_A_TURN)
                .map(|_| regs(&mut k, RegClass::B32, half_words))
                .collect()
        })
        .collect();
    // the next turn's words, loaded before this turn adds
    let ahead: Vec<Vec<Vec<Reg>>> = (0..rows)
        .map(|_| {
            (0..GEMV_STEPS_A_TURN)
                .map(|_| regs(&mut k, RegClass::B32, half_words))
                .collect()
        })
        .collect();
    let wf: Vec<Vec<Reg>> = (0..rows)
        .map(|_| regs(&mut k, RegClass::F32, width))
        .collect();
    let xv = regs(&mut k, RegClass::F32, width);
    let product = k.reg(RegClass::F32);
    let (lo, hi) = (k.reg(RegClass::B16), k.reg(RegClass::B16));
    let vector = |count: usize| match count {
        1 => String::new(),
        2 => ".v2".to_string(),
        _ => ".v4".to_string(),
    };
    let list = |items: &[Reg]| {
        if items.len() == 1 {
            items[0].to_string()
        } else {
            format!(
                "{{{}}}",
                items
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(",")
            )
        }
    };
    k.line(format!("mov.u32 {c}, 0;"));
    let load_turn =
        |k: &mut KernelBuilder, into: &[Vec<Vec<Reg>>], from: u32, guard: Option<Reg>| {
            let guard = guard.map_or_else(String::new, |p| format!("@{p} "));
            for (w_at, by_step) in row_at.iter().zip(into) {
                for (step, word) in by_step.iter().enumerate() {
                    k.line(format!(
                        "{guard}ld.global.nc{}.u32 {}, [{w_at}+{}];",
                        vector(half_words),
                        list(word),
                        from + 32 * step as u32
                    ));
                }
            }
        };
    load_turn(&mut k, &words, 0, None);
    k.label("TURN")?;
    // the next turn's words, where there is one
    k.line(format!("add.u32 {tmp}, {c}, 1;"));
    k.line(format!("setp.lt.u32 {again}, {tmp}, {turns};"));
    load_turn(&mut k, &ahead, 32 * GEMV_STEPS_A_TURN, Some(again));
    for step in 0..GEMV_STEPS_A_TURN as usize {
        for (j, by_step) in words.iter().enumerate() {
            for (i, half_pair) in by_step[step].iter().enumerate() {
                k.line(format!("mov.b32 {{{lo}, {hi}}}, {half_pair};"));
                k.line(format!("cvt.f32.f16 {}, {lo};", wf[j][2 * i]));
                k.line(format!("cvt.f32.f16 {}, {hi};", wf[j][2 * i + 1]));
            }
        }
        for (t, xt) in token_rows.iter().enumerate() {
            for (part, chunk) in xv.chunks(4).enumerate() {
                k.line(format!(
                    "ld.global.nc{}.f32 {}, [{xt}+{}];",
                    vector(chunk.len()),
                    list(chunk),
                    64 * step + 16 * part
                ));
            }
            for (j, weights_f) in wf.iter().enumerate() {
                for i in 0..width {
                    k.line(format!(
                        "mul.rn.f32 {product}, {}, {};",
                        weights_f[i], xv[i]
                    ));
                    k.line(format!("add.rn.f32 {0}, {0}, {product};", acc[j][t][i]));
                }
            }
        }
    }
    for w_at in &row_at {
        k.line(format!(
            "add.u64 {w_at}, {w_at}, {};",
            32 * GEMV_STEPS_A_TURN
        ));
    }
    for xt in &token_rows {
        k.line(format!("add.u64 {xt}, {xt}, {};", 64 * GEMV_STEPS_A_TURN));
    }
    for (now, next) in words.iter().flatten().zip(ahead.iter().flatten()) {
        for (a, b) in now.iter().zip(next) {
            k.line(format!("mov.b32 {a}, {b};"));
        }
    }
    k.line(format!("add.u32 {c}, {c}, 1;"));
    k.line(format!("@{again} bra TURN;"));
    // the tree: lane `i` with `i + d` for d = 8, 4, 2, 1; a partner past this thread's lanes is `d / lanes` threads away
    let peer = k.reg(RegClass::F32);
    for (j, by_token) in acc.iter().enumerate() {
        k.line(format!("setp.lt.u32 {ok}, {}, {n};", row_index[j]));
        k.line(format!("and.pred {ok}, {ok}, {first};"));
        for (t, sums) in by_token.iter().enumerate() {
            let mut live = width;
            for d in [8_usize, 4, 2, 1] {
                if d >= width {
                    for lane in &sums[..live] {
                        k.line(format!(
                            "shfl.sync.bfly.b32 {peer}, {lane}, {}, 0x1f, 0xffffffff;",
                            d / width
                        ));
                        k.line(format!("add.rn.f32 {lane}, {lane}, {peer};"));
                    }
                } else {
                    for i in 0..d {
                        k.line(format!("add.rn.f32 {0}, {0}, {1};", sums[i], sums[i + d]));
                    }
                    live = d;
                }
            }
            k.line(format!("setp.lt.and.u32 {done}, {t}, {m}, {ok};"));
            k.line(format!("mad.lo.u32 {tmp}, {t}, {n}, {};", row_index[j]));
            k.line(format!("mad.wide.u32 {at}, {tmp}, 4, {out};"));
            k.line(format!("@{done} st.global.f32 [{at}], {};", sums[0]));
        }
    }
    k.line("ret;");
    k.finish()
}

/// The launch of [`gemma4_f16_gemv`] built for `tokens`, `lanes` and `rows` for `n` rows of `k` columns and
/// `m <= tokens` tokens.
#[must_use]
pub fn gemv_launch_config(
    k: u32,
    n: u32,
    m: u32,
    tokens: u32,
    lanes: u32,
    rows: u32,
) -> Option<LaunchConfig> {
    (GEMV_LANES.contains(&lanes)
        && (1..=GEMV_MOST_ROWS).contains(&rows)
        && k > 0
        && k.is_multiple_of(16 * GEMV_STEPS_A_TURN)
        && n > 0
        && (1..=tokens).contains(&m)
        && tokens <= PROJECTION_MOST_TOKENS
        && u64::from(n) * u64::from(k) <= u64::from(u32::MAX)
        && u64::from(n) + u64::from(GEMV_THREADS * rows) <= u64::from(u32::MAX)
        && u64::from(m) * u64::from(k) <= u64::from(u32::MAX)
        && u64::from(m) * u64::from(n) <= u64::from(u32::MAX) / 4)
        .then(|| LaunchConfig {
            grid: [n.div_ceil(GEMV_THREADS * lanes / 16 * rows), 1, 1],
            block: [GEMV_THREADS, 1, 1],
            dynamic_shared_bytes: 0,
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_projection_builds_without_a_fused_step_and_refuses_what_it_has_no_build_for() {
        for tokens in 1..=PROJECTION_MOST_TOKENS {
            for lanes in GEMV_LANES {
                for rows in 1..=GEMV_MOST_ROWS {
                    let kernel =
                        gemma4_f16_gemv(Target::Sm86, tokens, lanes, rows).expect("projection");
                    assert!(!kernel.image.text().contains("fma."));
                }
            }
        }
        assert!(gemma4_f16_gemv(Target::Sm86, 9, 2, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 8, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 16, 1).is_err());
        assert!(gemma4_f16_gemv(Target::Sm86, 1, 2, 5).is_err());
        for (lanes, rows, blocks) in [(2, 1, 560), (4, 1, 280), (4, 3, 94), (2, 4, 140)] {
            assert_eq!(
                gemv_launch_config(1536, 8960, 1, 1, lanes, rows)
                    .expect("E2B")
                    .grid,
                [blocks, 1, 1]
            );
        }
        assert!(gemv_launch_config(1520, 8960, 1, 1, 4, 1).is_none());
        assert!(gemv_launch_config(1536, 8960, 2, 1, 4, 1).is_none());
        assert!(gemv_launch_config(1536, 8960, 1, 1, 8, 1).is_none());
        for tokens in 1..=PROJECTION_MOST_TOKENS {
            let (lanes, rows) = gemv_build(Target::Sm86, tokens).expect("a build");
            assert!(GEMV_LANES.contains(&lanes) && (1..=GEMV_MOST_ROWS).contains(&rows));
        }
        assert_eq!(gemv_build(Target::Sm86, 0), None);
        assert_eq!(gemv_build(Target::Sm86, 9), None);
        assert_eq!(gemv_build(Target::Sm121a, 1), None);
        assert!(gemv_launch_config(1536, 8960, 1, 1, 1, 1).is_none());
    }
}
