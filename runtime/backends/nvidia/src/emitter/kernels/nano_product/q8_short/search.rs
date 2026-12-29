// =============================================================================
// File: q8_short/search.rs
// Description: Screen eight output rows per warp and certify the final greedy records.
// Example: let kernel = refine(Target::Sm121a)?;
// =============================================================================

use super::prepare::centre;
use super::{
    B16, B32, B64, BLOCKS, BOUNDS, Best, COUNTS, EmitError, F32, FLAG, GROUPS, KernelBuilder,
    LEADERS, LENGTHS, MOST, NINF, PARTS, Place, Pred, PtxKernel, ROWS, Reg, SCALES, STRIDE,
    THREADS, TILE, TILES, Target, WARPS, WIDTH, at, program, regs, sum_warp,
};

/// Each warp owns one tile. All readouts use the same scales and codes.
/// The order in a lane is the order of the corresponding Q8_0 product.
pub(crate) fn screen(target: Target, rows: usize) -> Result<PtxKernel, EmitError> {
    if !(1..=MOST).contains(&rows) {
        return Err(EmitError::BadOperand("Nano output screen rows"));
    }
    let mut k = program(
        target,
        &format!("nano_screen_{rows}"),
        &["brief", "work", "hidden"],
    )?;
    let brief = k.ld_param("brief")?;
    let work = k.ld_param("work")?;
    let hidden = k.ld_param("hidden")?;
    let loc = Place::new(&mut k);
    let tile = loc.tile(&mut k);
    let Place { lane, first, .. } = loc;
    let base = at(&mut k, brief, 0, tile, 4 * WIDTH);
    let from = at(&mut k, base, 0, lane, 4);
    let x = at(&mut k, hidden, 0, lane, 4);
    let scales = at(&mut k, brief, SCALES, tile, 2 * BLOCKS * TILE);
    let sums: Vec<[Reg; TILE]> = (0..rows).map(|_| regs(&mut k, F32)).collect();
    for sum in sums.iter().flatten() {
        k.line(format!("mov.b32 {sum}, 0;"));
    }
    let left = k.reg(B32);
    let [more, pf] = regs(&mut k, Pred);
    k.line(format!("mov.u32 {left}, {BLOCKS};"));
    k.label("screen_quad")?;
    const GROUP: usize = 4;
    let words: [Reg; GROUP] = regs(&mut k, B32);
    let scale_words: [[Reg; 4]; GROUP] = std::array::from_fn(|_| regs(&mut k, B32));
    k.line(format!("setp.gt.u32 {pf}, {left}, {GROUP};"));
    for g in 0..GROUP {
        let word = words[g];
        k.line(format!("ld.global.b32 {word}, [{from}+{}];", 128 * g));
        let [s0, s1, s2, s3] = scale_words[g];
        k.line(format!(
            "ld.global.v4.b32 {{{s0}, {s1}, {s2}, {s3}}}, [{scales}+{}];",
            2 * TILE * g
        ));
        if matches!(target, Target::Sm121a) {
            k.line(format!(
                "@{pf} prefetch.global.L2 [{from}+{}];",
                128 * (GROUP + g)
            ));
        }
    }
    for g in 0..GROUP {
        let input: Vec<_> = (0..rows)
            .map(|i| {
                let v = k.reg(F32);
                k.line(format!(
                    "ld.global.f32 {v}, [{x}+{}];",
                    4 * i * WIDTH + 128 * g
                ));
                v
            })
            .collect();
        let halves: [Reg; TILE] = regs(&mut k, B16);
        for pair in 0..4 {
            let [h0, h1] = [halves[2 * pair], halves[2 * pair + 1]];
            let sw = scale_words[g][pair];
            k.line(format!("mov.b32 {{{h0}, {h1}}}, {sw};"));
        }
        let word = words[g];
        for (i, h) in halves.into_iter().enumerate() {
            let code = centre(&mut k, word, 4 * i);
            let weight = k.reg(F32);
            k.line(format!("cvt.f32.f16 {weight}, {h};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {code};"));
            for (acc, v) in sums.iter().zip(&input) {
                let s = acc[i];
                k.line(format!("fma.rn.f32 {s}, {weight}, {v}, {s};"));
            }
        }
    }
    for (ptr, step) in [
        (from, 128 * GROUP),
        (x, 128 * GROUP),
        (scales, 2 * TILE * GROUP),
    ] {
        k.line(format!("add.u64 {ptr}, {ptr}, {step};"));
    }
    k.line(format!("sub.u32 {left}, {left}, {GROUP};"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra screen_quad;"));
    let mask = at(&mut k, brief, BOUNDS, tile, 4 * TILE);
    for (t, acc) in sums.into_iter().enumerate() {
        let out = at(&mut k, work, t * ROWS * 4, tile, 4 * TILE);
        let best = Best::empty(&mut k);
        for (j, value) in acc.into_iter().enumerate() {
            sum_warp(&mut k, value, "rn.f32");
            let id = k.reg(B32);
            let bound = k.reg(F32);
            let hidden = k.reg(Pred);
            k.line(format!("ld.global.f32 {bound}, [{mask}+{}];", 4 * j));
            k.line(format!("mad.lo.u32 {id}, {tile}, {TILE}, {j};"));
            k.line(format!("setp.lt.f32 {hidden}, {bound}, 0f00000000;"));
            k.line(format!("@{hidden} mov.b32 {value}, {NINF};"));
            k.line(format!(
                "@{first} st.global.f32 [{out}+{}], {value};",
                4 * j
            ));
            best.consider(&mut k, Best { id, value });
        }
        let dst = at(&mut k, work, PARTS + 8 * TILES * t, tile, 8);
        best.store(&mut k, dst, first);
    }
    k.line("ret;");
    k.finish()
}

/// One warp recomputes an output in the target order. Each lane holds
/// its first activation. There are exactly 96 blocks of 32 columns.
fn exact(
    k: &mut KernelBuilder,
    matrix: Reg,
    input: Reg,
    lane: Reg,
    id: Reg,
) -> Result<Best, EmitError> {
    let weights = at(k, matrix, 0, id, STRIDE);
    let codes = at(k, weights, 2, lane, 1);
    let x = k.reg(B64);
    let left = k.reg(B32);
    let more = k.reg(Pred);
    let value = k.reg(F32);
    k.line(format!("mov.b64 {x}, {input};"));
    k.line(format!("mov.b32 {value}, 0;"));
    k.line(format!("mov.u32 {left}, {BLOCKS};"));
    k.label("exact_group")?;
    const AHEAD: usize = 8;
    let bytes: [Reg; AHEAD] = regs(k, B32);
    let scales: [Reg; AHEAD] = regs(k, B16);
    let inputs: [Reg; AHEAD] = regs(k, F32);
    for (i, ((b, h), v)) in bytes.iter().zip(&scales).zip(&inputs).enumerate() {
        k.line(format!("ld.global.s8 {b}, [{codes}+{}];", 34 * i));
        k.line(format!("ld.global.b16 {h}, [{weights}+{}];", 34 * i));
        k.line(format!("ld.global.f32 {v}, [{x}+{}];", 128 * i));
    }
    for ((b, h), v) in bytes.into_iter().zip(scales).zip(inputs) {
        let [w, scale] = regs(k, F32);
        k.line(format!("cvt.rn.f32.s32 {w}, {b};"));
        k.line(format!("cvt.f32.f16 {scale}, {h};"));
        k.line(format!("mul.rn.f32 {w}, {w}, {scale};"));
        k.line(format!("fma.rn.f32 {value}, {w}, {v}, {value};"));
    }
    for (ptr, step) in [(weights, 34 * AHEAD), (codes, 34 * AHEAD), (x, 128 * AHEAD)] {
        k.line(format!("add.u64 {ptr}, {ptr}, {step};"));
    }
    k.line(format!("sub.u32 {left}, {left}, {AHEAD};"));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra exact_group;"));
    sum_warp(k, value, "rn.f32");
    Ok(Best { id, value })
}

const PARTIALS: usize = WARPS * 8;
const REDUCTION: usize = PARTIALS + WARPS * 4;

/// Fold one FP32 sum (a squared norm rounded upward) or one count.
/// The next barrier, in Best::across_block, also publishes this sum.
fn publish_sum(k: &mut KernelBuilder, loc: Place, shared: Reg, sum: Reg, op: &str) {
    sum_warp(k, sum, op);
    let dst = at(k, shared, PARTIALS, loc.warp, 4);
    let first = loc.first;
    k.line(format!("@{first} st.shared.b32 [{dst}], {sum};"));
}

fn total(k: &mut KernelBuilder, loc: Place, shared: Reg, op: &str) -> Reg {
    let addr = at(k, shared, PARTIALS, loc.thread, 4);
    let use_it = k.reg(Pred);
    let thread = loc.thread;
    let sum = k.reg(B32);
    k.line(format!("mov.b32 {sum}, 0;"));
    k.line(format!("setp.lt.u32 {use_it}, {thread}, {WARPS};"));
    k.line(format!("@{use_it} ld.shared.b32 {sum}, [{addr}];"));
    sum_warp(k, sum, op);
    sum
}

const CHECK_ARGS: &[&str] = &["matrix", "brief", "work", "hidden"];

/// One block per readout. A nonfinite bound or readout, very large values
/// and very small norms request a full scan. An overflow in the upward
/// sum of squares is conservative. Rejection needs a finite upper bound.
pub(crate) fn score_first(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = program(target, "nano_score_leader", CHECK_ARGS)?;
    k.shared(REDUCTION as u32, 0);
    let matrix = k.ld_param("matrix")?;
    let brief = k.ld_param("brief")?;
    let work = k.ld_param("work")?;
    let hidden = k.ld_param("hidden")?;
    let loc = Place::new(&mut k);
    let Place {
        block,
        thread,
        lane,
        ..
    } = loc;
    let shared = k.reg(B64);
    k.line(format!("mov.u64 {shared}, smem;"));
    let x = at(&mut k, hidden, 0, block, WIDTH * 4);
    let xi = at(&mut k, x, 0, thread, 4);
    let squares = k.reg(F32);
    k.line(format!("mov.b32 {squares}, 0;"));
    for i in 0..WIDTH / THREADS {
        let v = k.reg(F32);
        k.line(format!("ld.global.f32 {v}, [{xi}+{}];", i * THREADS * 4));
        k.line(format!("fma.rp.f32 {squares}, {v}, {v}, {squares};"));
    }
    let base = at(&mut k, work, PARTS, block, TILES * 8);
    let from = at(&mut k, base, 0, thread, 8);
    let left = k.reg(B32);
    let more = k.reg(Pred);
    let best = Best::empty(&mut k);
    k.line(format!("mov.u32 {left}, {TILES};"));
    k.label("leader_part")?;
    for i in 0..4 {
        let other = Best::load(&mut k, from, i * THREADS * 8);
        best.consider(&mut k, other);
    }
    k.line(format!("add.u64 {from}, {from}, {};", 4 * THREADS * 8));
    k.line(format!("sub.u32 {left}, {left}, {};", 4 * THREADS));
    k.line(format!("setp.ne.u32 {more}, {left}, 0;"));
    k.line(format!("@{more} bra leader_part;"));
    publish_sum(&mut k, loc, shared, squares, "rp.f32");
    let best = best.across_block(&mut k, loc, shared);
    k.line(format!("setp.ge.u32 {more}, {thread}, 32;"));
    k.line(format!("@{more} ret;"));
    let len = total(&mut k, loc, shared, "rp.f32");
    k.line(format!("sqrt.rp.f32 {len}, {len};"));
    let flag = k.reg(B32);
    let safe = k.reg(Pred);
    k.line(format!("ld.global.u32 {flag}, [{brief}+{FLAG}];"));
    k.line(format!("setp.eq.u32 {safe}, {flag}, 0;"));
    // Reject a little beyond sqrt(1e-30) to allow for rounding up.
    k.line(format!(
        "setp.gt.and.f32 {safe}, {len}, 0f27000000, {safe};"
    ));
    k.line(format!(
        "setp.lt.and.f32 {safe}, {len}, 0f6C800000, {safe};"
    ));
    let Best { id, .. } = best;
    k.line(format!("setp.ne.and.u32 {safe}, {id}, 0xffffffff, {safe};"));
    let length = at(&mut k, work, LENGTHS, block, 4);
    let dst = at(&mut k, work, LEADERS, block, 8);
    let first = loc.first;
    k.line(format!("@!{safe} mov.b32 {len}, 0f7F800000;"));
    k.line(format!("@{first} st.global.f32 [{length}], {len};"));
    let leader = Best::empty(&mut k);
    k.line(format!("@!{safe} bra leader_done;"));
    let mask = at(&mut k, brief, BOUNDS, id, 4);
    let bound = k.reg(F32);
    k.line(format!("ld.global.f32 {bound}, [{mask}];"));
    k.line(format!("setp.lt.f32 {more}, {bound}, 0f00000000;"));
    k.line(format!("@{more} bra leader_done;"));
    let input = at(&mut k, x, 0, lane, 4);
    let score = exact(&mut k, matrix, input, lane, id)?;
    leader.consider(&mut k, score);
    k.label("leader_done")?;
    leader.store(&mut k, dst, first);
    k.line("ret;");
    k.finish()
}

/// One block owns THREADS consecutive tokens. Keep a separate array for
/// every block's count and winner. Only the exact leader is already scored.
/// The list cannot overflow, even if every upper endpoint is undecided.
pub(crate) fn refine(target: Target) -> Result<PtxKernel, EmitError> {
    const LIST: usize = REDUCTION;
    const SIZE: usize = LIST + 4 * THREADS;
    let mut k = program(target, "nano_refine_screen", CHECK_ARGS)?;
    k.shared((SIZE + 4) as u32, 0);
    let matrix = k.ld_param("matrix")?;
    let brief = k.ld_param("brief")?;
    let work = k.ld_param("work")?;
    let hidden = k.ld_param("hidden")?;
    let loc = Place::new(&mut k);
    let Place {
        block,
        thread,
        lane,
        warp,
        first,
    } = loc;
    let shared = k.reg(B64);
    let [t, row, n, slot] = regs(&mut k, B32);
    let [one, allow, safe, visit, again, live] = regs(&mut k, Pred);
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mov.u32 {t}, %ctaid.y;"));
    k.line(format!("mad.lo.u32 {row}, {block}, {THREADS}, {thread};"));
    k.line(format!("setp.eq.u32 {one}, {thread}, 0;"));
    k.line(format!("@{one} st.shared.u32 [{shared}+{SIZE}], 0;"));
    k.line("bar.sync 0;");
    let len = at(&mut k, work, LENGTHS, t, 4);
    let head = at(&mut k, work, LEADERS, t, 8);
    let error = at(&mut k, brief, BOUNDS, row, 4);
    let base = at(&mut k, work, 0, t, 4 * ROWS);
    let src = at(&mut k, base, 0, row, 4);
    let [reach, bound, score, upper] = regs(&mut k, F32);
    let best = Best::load(&mut k, head, 0);
    let Best {
        id: leader,
        value: floor,
    } = best;
    k.line(format!("ld.global.f32 {reach}, [{len}];"));
    k.line(format!("ld.global.f32 {bound}, [{error}];"));
    k.line(format!("ld.global.f32 {score}, [{src}];"));
    k.line(format!("setp.lt.f32 {safe}, {reach}, 0f6C800000;"));
    k.line(format!("setp.ge.f32 {allow}, {bound}, 0f00000000;"));
    k.line(format!("fma.rp.f32 {upper}, {bound}, {reach}, 0f0D800000;"));
    k.line(format!("add.rp.f32 {upper}, {score}, {upper};"));
    k.line(format!("setp.geu.f32 {visit}, {upper}, {floor};"));
    k.line(format!(
        "setp.ne.and.u32 {visit}, {row}, {leader}, {visit};"
    ));
    k.line(format!("and.pred {visit}, {visit}, {allow};"));
    k.line(format!("not.pred {again}, {safe};"));
    k.line(format!("or.pred {visit}, {visit}, {again};"));
    k.line(format!(
        "@{visit} atom.shared.add.u32 {slot}, [{shared}+{SIZE}], 1;"
    ));
    let dst = at(&mut k, shared, LIST, slot, 4);
    // Outside the finite domain even a masked row needs its native product.
    // The mask leaves a NaN alone. Store the mask bit beside the row index.
    let marked = k.reg(B32);
    k.line(format!("selp.b32 {marked}, 0, 0x80000000, {allow};"));
    k.line(format!("or.b32 {marked}, {row}, {marked};"));
    k.line(format!("@{visit} st.shared.u32 [{dst}], {marked};"));
    k.line(format!("bar.red.popc.u32 {n}, 0, {allow};"));
    // A finite masked score is known without reading the original row.
    k.line(format!("or.pred {again}, {again}, {allow};"));
    k.line(format!("selp.b32 {row}, 0xffffffff, {row}, {again};"));
    k.line(format!("mov.b32 {score}, {NINF};"));
    best.consider(
        &mut k,
        Best {
            id: row,
            value: score,
        },
    );
    let [count, i, number, id] = regs(&mut k, B32);
    k.line(format!("ld.shared.u32 {count}, [{shared}+{SIZE}];"));
    k.line(format!("mov.u32 {i}, {warp};"));
    k.line(format!("mov.u32 {number}, 0;"));
    let x = at(&mut k, hidden, 0, t, WIDTH * 4);
    let input = at(&mut k, x, 0, lane, 4);
    k.label("refine_next")?;
    k.line(format!("setp.ge.u32 {again}, {i}, {count};"));
    k.line(format!("@{again} bra refine_done;"));
    let entry = at(&mut k, shared, LIST, i, 4);
    k.line(format!("ld.shared.u32 {id}, [{entry}];"));
    let masked = k.reg(Pred);
    k.line(format!("setp.lt.s32 {masked}, {id}, 0;"));
    k.line(format!("and.b32 {id}, {id}, 0x7fffffff;"));
    let value = exact(&mut k, matrix, input, lane, id)?;
    let v = value.value;
    k.line(format!("setp.num.and.f32 {masked}, {v}, {v}, {masked};"));
    k.line(format!("@{masked} mov.b32 {v}, {NINF};"));
    k.line(format!("setp.gt.and.f32 {live}, {v}, {NINF}, {first};"));
    k.line(format!("@{live} add.u32 {number}, {number}, 1;"));
    best.consider(&mut k, value);
    k.line(format!("add.u32 {i}, {i}, {WARPS};"));
    k.line("bra refine_next;");
    k.label("refine_done")?;
    publish_sum(&mut k, loc, shared, number, "u32");
    let best = best.across_block(&mut k, loc, shared);
    let actual = total(&mut k, loc, shared, "u32");
    k.line(format!("selp.u32 {n}, {n}, {actual}, {safe};"));
    let group = k.reg(B32);
    k.line(format!("mad.lo.u32 {group}, {t}, {GROUPS}, {block};"));
    let partial = at(&mut k, work, PARTS, group, 8);
    let totals = at(&mut k, work, COUNTS, group, 4);
    best.store(&mut k, partial, one);
    k.line(format!("@{one} st.global.u32 [{totals}], {n};"));
    k.line("ret;");
    k.finish()
}

/// Leave the same four words as a greedy pick over the native scores.
pub(crate) fn finish(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = program(target, "nano_finish_screen", &["work", "records"])?;
    k.shared(REDUCTION as u32, 0);
    let work = k.ld_param("work")?;
    let records = k.ld_param("records")?;
    let loc = Place::new(&mut k);
    let Place { block, thread, .. } = loc;
    let shared = k.reg(B64);
    let [start, count, n] = regs(&mut k, B32);
    k.line(format!("mov.u64 {shared}, smem;"));
    k.line(format!("mad.lo.u32 {start}, {block}, {GROUPS}, {thread};"));
    let src = at(&mut k, work, PARTS, start, 8);
    let counts = at(&mut k, work, COUNTS, start, 4);
    let best = Best::empty(&mut k);
    k.line(format!("mov.u32 {count}, 0;"));
    for i in 0..GROUPS / THREADS {
        let other = Best::load(&mut k, src, i * THREADS * 8);
        k.line(format!(
            "ld.global.u32 {n}, [{counts}+{}];",
            i * THREADS * 4
        ));
        best.consider(&mut k, other);
        k.line(format!("add.u32 {count}, {count}, {n};"));
    }
    publish_sum(&mut k, loc, shared, count, "u32");
    let Best { id, value } = best.across_block(&mut k, loc, shared);
    let count = total(&mut k, loc, shared, "u32");
    let dst = at(&mut k, records, 0, block, 16);
    let one = k.reg(Pred);
    k.line(format!("setp.eq.u32 {one}, {thread}, 0;"));
    k.line(format!("mov.u32 {n}, 0;"));
    k.line(format!(
        "@{one} st.global.v4.b32 [{dst}], {{{id}, {count}, {value}, {n}}};"
    ));
    k.line("ret;");
    k.finish()
}
