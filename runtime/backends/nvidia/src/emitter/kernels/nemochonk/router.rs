// =============================================================================
// File: router.rs
// Description: The scores that the router gives every expert for the rows of a Nano prompt pass, on the FP16 matrix units.
// Example: let kernel = nano_router_rows(target)?; let grid = nano_router_rows_grid(tokens, bytes)?;
// =============================================================================

//! The router's product under the plan's coded prompt activations. A decode row and the exact plan keep the exact product.
//!
//! **Definition.** The BF16 weights and the row are rounded to FP16. The unit sums sixteen columns at a time in FP32, in the
//! order of the columns. A row's scores need no other row, so they are its own in every pass. A value that FP16 cannot hold
//! leaves scores that are no numbers: whoever rounds the rows raises such a row's word.
//!
//! **Work.** A block has [`EXPERTS_A_BLOCK`] experts and [`TOKENS`] tokens, and holds two stages of [`STAGE`] columns: one is multiplied
//! while the other fills. The weights are rounded on their way there.

use super::*;

/// Experts and tokens of a block, and columns that it holds of them at a time.
const EXPERTS_A_BLOCK: u32 = 64;
const TOKENS: u32 = ROUTER_TOKENS as u32;
/// Tokens that a block of the launch reads, whether the pass has as many or not.
pub const ROUTER_TOKENS: usize = 128;
const STAGE: u32 = 64;
const EXPERTS: u32 = tenta_execution_artifact::NEMOCHONK_EXPERTS as u32;
const COLUMNS: u32 = residual::HIDDEN;
/// Bytes of a row of a stage, and of the weights and the tokens of one.
const LINE: u32 = 2 * STAGE;
const WEIGHTS: u32 = EXPERTS_A_BLOCK * LINE;
const HELD: u32 = WEIGHTS + TOKENS * LINE;
const TURNS: u32 = COLUMNS / STAGE / 2;
const _: () = assert!(COLUMNS.is_multiple_of(2 * STAGE) && EXPERTS.is_multiple_of(EXPERTS_A_BLOCK));
/// Bytes of a row that is rounded to FP16.
pub const HALF_ROW: usize = residual::HALF_ROW;

/// The launch over so many tokens. Pass the byte lengths of the BF16 weights, the FP16 rows and the scores. The rows of the
/// last block are read to its end, so what lies behind the last of them must be readable.
#[must_use]
pub fn nano_router_rows_grid(tokens: usize, buffers: [usize; 3]) -> Option<LaunchConfig> {
    let count = u32::try_from(tokens).ok().filter(|&count| count > 0)?;
    let read = tokens.next_multiple_of(ROUTER_TOKENS) * HALF_ROW;
    let needs = [
        EXPERTS as usize * HALF_ROW,
        read,
        tokens * 4 * EXPERTS as usize,
    ];
    let fits = buffers
        .into_iter()
        .zip(needs)
        .all(|(has, needs)| has >= needs);
    fits.then_some(LaunchConfig {
        grid: [EXPERTS / EXPERTS_A_BLOCK, count.div_ceil(TOKENS), 1],
        block: [32, 4, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Score the experts for every row. Bind the BF16 weights `[experts,3072]`, the FP16 rows `[tokens,3072]` and the FP32 scores
/// `[tokens,experts]`, then the tokens.
/// # Errors
/// Invalid PTX program.
pub fn nano_router_rows(target: Target) -> Result<PtxKernel, EmitError> {
    let mut k = KernelBuilder::new(target, "nano_router_rows")?;
    k.exact_block([32, 4, 1])?;
    k.shared(2 * HELD, 0);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("tokens", ArgKind::U32)?;
    let [weights, input, out] = ["weights", "input", "out"].map(|name| k.ld_param(name));
    let [weights, input, out] = [weights?, input?, out?];
    let tokens = k.ld_param("tokens")?;
    let [lane, warp, thread, expert, token, tmp] = [(); 6].map(|()| k.reg(RegClass::B32));
    let [test, more] = [(); 2].map(|()| k.reg(RegClass::Pred));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {expert}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {expert}, {expert}, {EXPERTS_A_BLOCK};"));
    k.line(format!("mov.u32 {token}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {token}, {token}, {TOKENS};"));

    // A thread rounds one half of a stage's line of one expert, sixteen columns a load. The eights of a line lie at the
    // exclusive or of their place and the line, so that the loads of a product meet in no bank.
    let [line, half, own, held] = [(); 4].map(|()| k.reg(RegClass::B32));
    k.line(format!("mov.u32 {held}, smem;"));
    k.line(format!("shr.u32 {line}, {thread}, 1;"));
    k.line(format!("and.b32 {half}, {thread}, 1;"));
    k.line(format!("add.u32 {tmp}, {expert}, {line};"));
    k.line(format!(
        "mad.wide.u32 {weights}, {tmp}, {HALF_ROW}, {weights};"
    ));
    k.line(format!(
        "mad.wide.u32 {weights}, {half}, {}, {weights};",
        LINE / 2
    ));
    k.line(format!("mad.lo.u32 {own}, {line}, {LINE}, {held};"));
    k.line(format!("mul.lo.u32 {half}, {half}, 4;"));
    k.line(format!("xor.b32 {half}, {half}, {line};"));
    k.line(format!("and.b32 {half}, {half}, 7;"));
    let rounded: [Reg; 4] = std::array::from_fn(|i| mixed(&mut k, own, half, i as u32));
    // Another eight of the tokens' lines comes as it is.
    let [taken, eight] = [(); 2].map(|()| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {line}, {thread}, 3;"));
    k.line(format!("and.b32 {eight}, {thread}, 7;"));
    k.line(format!("mad.lo.u32 {taken}, {line}, {LINE}, {held};"));
    k.line(format!("add.u32 {tmp}, {token}, {line};"));
    k.line(format!("mad.wide.u32 {input}, {tmp}, {HALF_ROW}, {input};"));
    k.line(format!("mad.wide.u32 {input}, {eight}, 16, {input};"));
    k.line(format!("xor.b32 {eight}, {eight}, {line};"));
    k.line(format!("and.b32 {eight}, {eight}, 7;"));
    let taken = mixed(&mut k, taken, eight, 0);
    // Two warps share the experts and two the tokens. A lane loads line `row` of four eights.
    let [first, place, side] = [(); 3].map(|()| k.reg(RegClass::B32));
    k.line(format!("and.b32 {tmp}, {warp}, 1;"));
    k.line(format!("mad.lo.u32 {expert}, {tmp}, 32, {expert};"));
    k.line(format!("and.b32 {place}, {lane}, 7;"));
    k.line(format!("bfe.u32 {side}, {lane}, 3, 1;"));
    k.line(format!("mad.lo.u32 {first}, {tmp}, 32, {place};"));
    k.line(format!("mad.lo.u32 {first}, {side}, 8, {first};"));
    k.line(format!("mad.lo.u32 {first}, {first}, {LINE}, {held};"));
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("xor.b32 {tmp}, {tmp}, {place};"));
    let a_at: [Reg; 4] = std::array::from_fn(|i| mixed(&mut k, first, tmp, 2 * i as u32));
    let second = k.reg(RegClass::B32);
    k.line(format!("shr.u32 {warp}, {warp}, 1;"));
    k.line(format!("mad.lo.u32 {second}, {warp}, 64, {place};"));
    k.line(format!("shr.u32 {tmp}, {lane}, 4;"));
    k.line(format!("mad.lo.u32 {second}, {tmp}, 8, {second};"));
    k.line(format!("mad.lo.u32 {second}, {second}, {LINE}, {held};"));
    k.line(format!("xor.b32 {tmp}, {side}, {place};"));
    let b_at: [Reg; 4] = std::array::from_fn(|i| mixed(&mut k, second, tmp, 2 * i as u32));

    let sums: [[[Reg; 4]; 8]; 2] =
        std::array::from_fn(|_| std::array::from_fn(|_| regs(&mut k, RegClass::F32)));
    for sum in sums.as_flattened().as_flattened() {
        k.line(format!("mov.f32 {sum}, 0f00000000;"));
    }
    // What a stage holds of the pair of them that begins at the pointers, and `ahead` stages later.
    let bring = |k: &mut KernelBuilder, stage: u32, ahead: u32| {
        for i in 0..TOKENS / 16 {
            let to = stage * HELD + WEIGHTS + i * 16 * LINE;
            let from = i * 16 * HALF_ROW as u32 + ahead * LINE;
            k.line(format!(
                "cp.async.cg.shared.global [{taken}+{to}], [{input}+{from}], 16;"
            ));
        }
        k.line("cp.async.commit_group;");
    };
    let asked: [[Reg; 4]; 4] = std::array::from_fn(|_| regs(&mut k, RegClass::B32));
    let ask = |k: &mut KernelBuilder, ahead: u32| {
        for (i, words) in (0..).zip(asked) {
            let [a, b, c, d] = words;
            let at = ahead * LINE + 16 * i;
            k.line(format!(
                "ld.global.v4.b32 {{{a}, {b}, {c}, {d}}}, [{weights}+{at}];"
            ));
        }
    };
    let round = |k: &mut KernelBuilder, stage: u32| {
        for (words, to) in asked.iter().zip(rounded) {
            let [a, b, c, d] = words.map(|word| rounded_pair(k, word));
            k.line(format!(
                "st.shared.v4.b32 [{to}+{}], {{{a}, {b}, {c}, {d}}};",
                stage * HELD
            ));
        }
    };
    let turn = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {turn}, 1;"));
    bring(&mut k, 0, 0);
    ask(&mut k, 0);
    round(&mut k, 0);
    ask(&mut k, 1);
    k.line(".pragma \"nounroll\";");
    k.label("next_turn")?;
    k.line(format!("setp.lt.u32 {more}, {turn}, {TURNS};"));
    for stage in 0..2 {
        k.line("cp.async.wait_group 0;");
        k.line("bar.sync 0;");
        if stage == 0 {
            bring(&mut k, 1, 1);
            round(&mut k, 1);
            k.line(format!("@!{more} bra last_asked;"));
            ask(&mut k, 2);
            k.label("last_asked")?;
        } else {
            k.line(format!("@!{more} bra last_brought;"));
            bring(&mut k, 0, 2);
            round(&mut k, 0);
            ask(&mut k, 3);
            k.label("last_brought")?;
        }
        for (a_at, b_at) in a_at.into_iter().zip(b_at) {
            let a = [0, 1].map(|half| four(&mut k, a_at, stage * HELD + half * 16 * LINE));
            for (pair, two) in (0..4).zip([0, 2, 4, 6]) {
                let at = stage * HELD + WEIGHTS + pair * 16 * LINE;
                let [b, c, d, e] = four(&mut k, b_at, at);
                for (a, sums) in a.iter().zip(&sums) {
                    k.mma_f16_m16n8k16_to(sums[two], *a, [b, c], sums[two])?;
                    k.mma_f16_m16n8k16_to(sums[two + 1], *a, [d, e], sums[two + 1])?;
                }
            }
        }
    }
    k.line(format!("add.u64 {weights}, {weights}, {};", 2 * LINE));
    k.line(format!("add.u64 {input}, {input}, {};", 2 * LINE));
    k.line(format!("add.u32 {turn}, {turn}, 1;"));
    k.line(format!("@{more} bra next_turn;"));

    // The scores of a token lie side by side. A tile past the last token stores nothing for the rest.
    let [group, column] = [(); 2].map(|()| k.reg(RegClass::B32));
    k.line(format!("shr.u32 {group}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {token}, {warp}, 64, {token};"));
    k.line(format!("mad.lo.u32 {token}, {column}, 2, {token};"));
    k.line(format!("add.u32 {expert}, {expert}, {group};"));
    k.line(format!("mad.wide.u32 {out}, {expert}, 4, {out};"));
    k.line(format!(
        "mad.wide.u32 {out}, {token}, {}, {out};",
        4 * EXPERTS
    ));
    for eight in 0..8 {
        for side in 0..2 {
            let ahead = 8 * eight as u32 + side as u32;
            k.line(format!("add.u32 {tmp}, {token}, {ahead};"));
            k.line(format!("setp.lt.u32 {test}, {tmp}, {tokens};"));
            for (half, sums) in sums.iter().enumerate() {
                for low in 0..2 {
                    let sum = sums[eight][2 * low + side];
                    let at = ahead as usize * 4 * EXPERTS as usize + 4 * (16 * half + 8 * low);
                    k.line(format!("@{test} st.global.f32 [{out}+{at}], {sum};"));
                }
            }
        }
    }
    k.line("ret;");
    k.finish()
}

/// The shared address of an eight of a line at `line`: `eight` with the bits of `other`.
fn mixed(k: &mut KernelBuilder, line: Reg, eight: Reg, other: u32) -> Reg {
    let at = k.reg(RegClass::B32);
    k.line(format!("xor.b32 {at}, {eight}, {other};"));
    k.line(format!("mad.lo.u32 {at}, {at}, 16, {line};"));
    at
}

/// The two BF16 values of a word as FP16 ones.
fn rounded_pair(k: &mut KernelBuilder, word: Reg) -> Reg {
    let [low, high] = [(); 2].map(|()| k.reg(RegClass::B32));
    let [a, b] = [(); 2].map(|()| k.reg(RegClass::B16));
    let two = k.reg(RegClass::B32);
    k.line(format!("shl.b32 {low}, {word}, 16;"));
    k.line(format!("and.b32 {high}, {word}, 0xffff0000;"));
    k.line(format!("cvt.rn.f16.f32 {a}, {low};"));
    k.line(format!("cvt.rn.f16.f32 {b}, {high};"));
    k.line(format!("mov.b32 {two}, {{{a}, {b}}};"));
    two
}

/// What a lane needs of four eights for a product.
fn four(k: &mut KernelBuilder, at: Reg, bytes: u32) -> [Reg; 4] {
    let words: [Reg; 4] = regs(k, RegClass::B32);
    let [a, b, c, d] = words;
    k.line(format!(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{{a}, {b}, {c}, {d}}}, [{at}+{bytes}];"
    ));
    words
}

pub(in super::super) fn regs<const N: usize>(k: &mut KernelBuilder, class: RegClass) -> [Reg; N] {
    std::array::from_fn(|_| k.reg(class))
}

#[cfg(test)]
mod tests;
