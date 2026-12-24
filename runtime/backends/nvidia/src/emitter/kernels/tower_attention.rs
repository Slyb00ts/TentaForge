// =============================================================================
// File: tower_attention.rs
// Description: Attention of every patch of a window to every other on the matrix unit, heads of 128 in half precision: a
//              block holds many rows of queries beside one tile of keys and values and fetches the next tile meanwhile.
// Example: let kernel = tower_attention(Target::Sm86, AttentionTile::of(Target::Sm86))?;
// =============================================================================

//! **Arithmetic.** Queries, keys and values are FP16, `S = Q K^T` and `P V` FP32 sums of the matrix unit. A row walks the
//! keys in order, 32 at a time: `p = exp2(s * scale * log2(e) - m)`, rounded to FP16 as it enters `P V`, and the FP32 sum of
//! the rounded shares beside it. A row divided by the shares it was multiplied with keeps what all values have in common.
//! `m` is the largest score that the row has met, moved only when 32 keys hold one more than [`AHEAD`] above it: until then
//! a probability is at most `2^AHEAD`, which FP16 holds with the same relative rounding, and the row's sums need no
//! scaling. Whether `m` moves is the row's own matter, so a row's bits follow from the row and the window alone.
//!
//! **A tile of keys is fetched once for all the rows of a block**, and while a block multiplies one, the next is on its
//! way. The bytes a card moves for a window fall with the rows of a block.

use std::f32::consts::LOG2_E;

use super::nano_tower::TOWER_HEAD;
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Keys whose scores are taken together, and the keys of a tile.
const TURN: u32 = 32;
const KEYS: u32 = 64;
/// Bytes of a row of a head.
const ROW: u32 = 2 * TOWER_HEAD;
/// Keys and values of a tile.
const STAGE: u32 = 2 * KEYS * ROW;
/// How far above `m` a score may lie before it moves, in powers of two.
const AHEAD: f32 = 8.0;

/// What a block holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttentionTile {
    /// Each has sixteen rows of queries.
    pub warps: u32,
    /// Tiles of keys and values in shared memory.
    pub depth: u32,
}

impl AttentionTile {
    /// The tile measured fastest on `target`.
    #[must_use]
    pub const fn of(_: Target) -> Self {
        Self { warps: 8, depth: 2 }
    }

    /// Shared memory of a block: the queries pass through it first.
    #[must_use]
    pub const fn shared(self) -> u32 {
        let (tiles, queries) = (self.depth * STAGE, 16 * self.warps * ROW);
        if tiles > queries { tiles } else { queries }
    }
}

/// The launch over `patches` rows of `heads` heads.
#[must_use]
pub fn attention_grid(tile: AttentionTile, [patches, heads]: [u32; 2]) -> Option<LaunchConfig> {
    (patches > 0 && (1..=65_535).contains(&heads)).then_some(LaunchConfig {
        grid: [patches.div_ceil(16 * tile.warps), heads, 1],
        block: [32, tile.warps, 1],
        dynamic_shared_bytes: tile.shared(),
    })
}

/// The scores of 32 keys, eight a fragment: rows `g` and `g + 8` of a warp's sixteen, two keys each.
type Scores = [[Reg; 4]; 4];

/// The softmax of 32 keys.
struct Shares {
    lines: Vec<String>,
    /// Sixteen keys a fragment.
    shares: [[Reg; 4]; 2],
    need: [Reg; 2],
    by: [Reg; 2],
}

/// Lines handed out evenly between products.
struct Beside<'l> {
    lines: std::slice::Chunks<'l, String>,
}

impl<'l> Beside<'l> {
    fn of(lines: &'l [String], products: u32) -> Self {
        Self {
            lines: lines.chunks(lines.len().div_ceil(products as usize).max(1)),
        }
    }

    fn next(&mut self, k: &mut KernelBuilder) {
        for line in self.lines.next().unwrap_or_default() {
            k.line(line.clone());
        }
    }
}

/// The program. Launch [`attention_grid`] with `q`, `k`, `v` (FP16, `[patch][head][128]`), `out` (FP32, the same order),
/// `patches`, `heads` and `scale`.
/// # Errors
/// A tile of fewer than two stages or no warp, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn tower_attention(target: Target, tile: AttentionTile) -> Result<PtxKernel, EmitError> {
    let AttentionTile { warps, depth } = tile;
    let threads = 32 * warps;
    if depth < 2 || warps == 0 || !(KEYS * ROW / 16).is_multiple_of(threads) {
        return Err(EmitError::BadOperand("attention tile"));
    }
    let mut builder =
        KernelBuilder::new(target, &format!("tower_attention_{}_{depth}", 16 * warps))?;
    let k = &mut builder;
    k.exact_block([32, warps, 1])?;
    k.min_ctas(1);
    k.shared(0, tile.shared());
    for name in ["q", "k", "v", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["patches", "heads"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("scale", ArgKind::F32)?;
    let [queries, keys, values, out] = ["q", "k", "v", "out"].map(|name| k.ld_param(name));
    let (queries, keys, values, out) = (queries?, keys?, values?, out?);
    let (patches, heads, scale) = (
        k.ld_param("patches")?,
        k.ld_param("heads")?,
        k.ld_param("scale")?,
    );
    let word = |k: &mut KernelBuilder| k.reg(RegClass::B32);
    let wide = |k: &mut KernelBuilder| k.reg(RegClass::B64);
    let float = |k: &mut KernelBuilder| k.reg(RegClass::F32);
    let [lane, warp, thread, g, t, r, tmp, last, step] = [0; 9].map(|_| word(k));
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("shr.u32 {g}, {lane}, 2;"));
    k.line(format!("and.b32 {t}, {lane}, 3;"));
    k.line(format!("and.b32 {r}, {lane}, 7;"));
    k.line(format!("sub.u32 {last}, {patches}, 1;"));
    k.line(format!("mul.lo.u32 {step}, {heads}, {ROW};"));
    // the thread's sixteen bytes of a row, and its row of the threads' first turn
    let [own_row, own_piece] = [0; 2].map(|_| word(k));
    k.line(format!("shr.u32 {own_row}, {thread}, 4;"));
    k.line(format!("and.b32 {own_piece}, {thread}, 15;"));
    // in shared memory a row's pieces change places inside a line, so that the eight rows of an `ldmatrix` lie in banks of
    // their own and a line that arrives is still written as one
    let own_place = word(k);
    k.line(format!("and.b32 {own_place}, {own_row}, 7;"));
    k.line(format!("xor.b32 {own_place}, {own_place}, {own_piece};"));
    k.line(format!("shl.b32 {own_place}, {own_place}, 4;"));
    k.line(format!("shl.b32 {own_piece}, {own_piece}, 4;"));
    k.line(format!(
        "mad.lo.u32 {own_place}, {own_row}, {ROW}, {own_place};"
    ));
    // the head's own columns
    let own_head = word(k);
    k.line(format!("mov.u32 {own_head}, %ctaid.y;"));
    k.line(format!(
        "mad.lo.u32 {own_head}, {own_head}, {ROW}, {own_piece};"
    ));
    let [from_q, from_k, from_v] = [queries, keys, values].map(|base| {
        let own = wide(k);
        k.line(format!("cvt.u64.u32 {own}, {own_head};"));
        k.line(format!("add.u64 {own}, {own}, {base};"));
        own
    });
    // rows `first..` of every plane, one that a window lacks replaced by its last
    let rows_a_turn = threads / 16;
    let ask =
        |k: &mut KernelBuilder, first: Reg, rows: u32, planes: &[Reg], buffer: Reg, guard: &str| {
            let mut lines = Vec::new();
            for i in 0..rows / rows_a_turn {
                let [row, to] = [0; 2].map(|_| word(k));
                lines.push(format!("add.u32 {row}, {first}, {own_row};"));
                lines.push(format!("add.u32 {row}, {row}, {};", i * rows_a_turn));
                lines.push(format!("min.u32 {row}, {row}, {last};"));
                lines.push(format!("add.u32 {to}, {buffer}, {own_place};"));
                for (plane, base) in (0..).zip(planes) {
                    let at = wide(k);
                    lines.push(format!("mad.wide.u32 {at}, {row}, {step}, {base};"));
                    lines.push(format!(
                        "{guard}cp.async.cg.shared.global [{to}+{}], [{at}], 16;",
                        (plane * rows + i * rows_a_turn) * ROW
                    ));
                }
            }
            lines.push("cp.async.commit_group;".into());
            lines
        };
    let say = |k: &mut KernelBuilder, lines: Vec<String>| {
        for line in lines {
            k.line(line);
        }
    };
    let four = |k: &mut KernelBuilder, how: &str, at: Reg, behind: u32| {
        let own = [0; 4].map(|_| word(k));
        k.line(format!(
            "ldmatrix.sync.aligned.m8n8.x4{how}.shared.b16 {{{}, {}, {}, {}}}, [{at}+{behind}];",
            own[0], own[1], own[2], own[3]
        ));
        own
    };

    let base = word(k);
    k.line(format!("mov.u32 {base}, smem;"));
    let first_row = word(k);
    k.line(format!("mov.u32 {first_row}, %ctaid.x;"));
    k.line(format!(
        "mul.lo.u32 {first_row}, {first_row}, {};",
        16 * warps
    ));
    let lines = ask(k, first_row, 16 * warps, &[from_q], base, "");
    say(k, lines);
    k.line("cp.async.wait_group 0;");
    k.line("bar.sync 0;");
    // rows 0 to 7 and 8 to 15 of channels 0 to 7, then of channels 8 to 15
    let [low, high] = [0; 2].map(|_| word(k));
    k.line(format!("bfe.u32 {low}, {lane}, 3, 1;"));
    k.line(format!("shr.u32 {high}, {lane}, 4;"));
    // of sixteen channels each, the first four of a row
    let place = |k: &mut KernelBuilder, eight: Reg, half: Reg| {
        let row = word(k);
        k.line(format!("mad.lo.u32 {row}, {eight}, 8, {r};"));
        k.line(format!("mul.lo.u32 {row}, {row}, {ROW};"));
        [0, 1, 2, 3].map(|c| {
            let own = word(k);
            k.line(format!("add.u32 {own}, {half}, {};", 2 * c));
            k.line(format!("xor.b32 {own}, {own}, {r};"));
            k.line(format!("mad.lo.u32 {own}, {own}, 16, {row};"));
            own
        })
    };
    let rows_then_halves = place(k, low, high);
    let halves_then_rows = place(k, high, low);
    let own_queries = rows_then_halves.map(|at| {
        let own = word(k);
        k.line(format!("mad.lo.u32 {own}, {warp}, {}, {at};", 16 * ROW));
        k.line(format!("add.u32 {own}, {own}, {base};"));
        own
    });
    let q: Vec<[Reg; 4]> = (0..TOWER_HEAD as usize / 16)
        .map(|c| four(k, "", own_queries[c % 4], ROW / 2 * (c as u32 / 4)))
        .collect();
    k.line("bar.sync 0;");

    let sums: Vec<[Reg; 4]> = (0..TOWER_HEAD / 8)
        .map(|_| [0; 4].map(|_| float(k)))
        .collect();
    let totals = [0; 2].map(|_| float(k));
    let most = [0; 2].map(|_| float(k));
    let zero = float(k);
    k.line(format!("mov.b32 {zero}, 0f00000000;"));
    for own in sums.iter().flatten().chain(&totals) {
        k.line(format!("mov.b32 {own}, 0f00000000;"));
    }
    for own in most {
        k.line(format!("mov.b32 {own}, 0fff800000;"));
    }
    let scale2 = float(k);
    k.line(format!(
        "mul.rn.f32 {scale2}, {scale}, 0f{:08x};",
        LOG2_E.to_bits()
    ));

    let [first, now, next, end, behind] = [0; 5].map(|_| word(k));
    let [more, part, wrap] = [0; 3].map(|_| k.reg(RegClass::Pred));
    k.line(format!("add.u32 {end}, {base}, {};", depth * STAGE));
    k.line(format!("mov.u32 {first}, 0;"));
    k.line(format!("mov.u32 {now}, {base};"));
    for i in 0..depth - 1 {
        k.line(format!("mov.u32 {behind}, {};", i * KEYS));
        k.line(format!("add.u32 {next}, {base}, {};", i * STAGE));
        k.line(format!("setp.lt.u32 {more}, {behind}, {patches};"));
        let guard = format!("@{more} ");
        let lines = ask(k, behind, KEYS, &[from_k, from_v], next, &guard);
        say(k, lines);
    }
    k.line(format!("add.u32 {next}, {base}, {};", (depth - 1) * STAGE));
    k.label("turn")?;
    k.line(format!("cp.async.wait_group {};", depth - 2));
    // no warp reads the tile before any more, and every thread's part of this one is here
    k.line("bar.sync 0;");
    k.line(format!(
        "add.u32 {behind}, {first}, {};",
        (depth - 1) * KEYS
    ));
    k.line(format!("setp.lt.u32 {more}, {behind}, {patches};"));
    let guard = format!("@{more} ");
    let ahead = ask(k, behind, KEYS, &[from_k, from_v], next, &guard);
    let following = word(k);
    k.line(format!("add.u32 {following}, {first}, {KEYS};"));
    k.line(format!("setp.gt.u32 {part}, {following}, {patches};"));
    k.line(format!("@{part} bra.uni last;"));

    let [keys_now, values_now] = [0; 2].map(|_| [0; 4].map(|_| word(k)));
    // the scores of 32 keys, eight a fragment, and `beside` between their products
    let score =
        |k: &mut KernelBuilder, half: u32, beside: &[String]| -> Result<Scores, EmitError> {
            let own: Scores = [0; 4].map(|_| [0; 4].map(|_| float(k)));
            let mut lines = Beside::of(beside, TURN / 8 * TOWER_HEAD / 16);
            for (pair, own) in (0..).zip(own.as_chunks::<2>().0.iter()) {
                for (c, q) in q.iter().enumerate() {
                    let rows = (half * TURN + pair * 16) * ROW;
                    let two = four(k, "", keys_now[c % 4], rows + ROW / 2 * (c as u32 / 4));
                    for (i, own) in own.iter().enumerate() {
                        let before = if c == 0 { [zero; 4] } else { *own };
                        k.mma_f16_m16n8k16_to(*own, *q, [two[2 * i], two[2 * i + 1]], before)?;
                        lines.next(k);
                    }
                }
            }
            Ok(own)
        };
    // the shares of 32 keys times their values into the row's sums, and `beside` between the products
    let gather = |k: &mut KernelBuilder,
                  half: u32,
                  shares: &[[Reg; 4]; 2],
                  beside: &[String]|
     -> Result<(), EmitError> {
        let mut lines = Beside::of(beside, 2 * TOWER_HEAD / 8);
        for (pair, shares) in (0..).zip(shares) {
            for (c, sums) in sums.as_chunks::<2>().0.iter().enumerate() {
                let rows = (half * TURN + pair * 16) * ROW;
                let two = four(
                    k,
                    ".trans",
                    values_now[c % 4],
                    rows + ROW / 2 * (c as u32 / 4),
                );
                for (i, sums) in sums.iter().enumerate() {
                    let two = [two[2 * i], two[2 * i + 1]];
                    k.mma_f16_m16n8k16_to(*sums, *shares, two, *sums)?;
                    lines.next(k);
                }
            }
        }
        Ok(())
    };
    // scores into shares: the lines of it, the shares, and what each row's sums are scaled by where a row asks for it
    let share = |k: &mut KernelBuilder, half: u32, scores: &Scores, masked: bool| -> Shares {
        let mut lines = Vec::new();
        if masked {
            let [key, own] = [0; 2].map(|_| word(k));
            let absent = k.reg(RegClass::Pred);
            lines.push(format!("mad.lo.u32 {key}, {t}, 2, {first};"));
            for (eight, scores) in (0..).zip(scores) {
                for (i, score) in (0..).zip(scores) {
                    let column = half * TURN + 8 * eight + i % 2;
                    lines.push(format!("add.u32 {own}, {key}, {column};"));
                    lines.push(format!("setp.ge.u32 {absent}, {own}, {patches};"));
                    lines.push(format!("@{absent} mov.b32 {score}, 0fff800000;"));
                }
            }
        }
        // the largest score of either row, over the four lanes that share it
        let need = [0; 2].map(|_| k.reg(RegClass::Pred));
        let by = [0; 2].map(|_| float(k));
        let below = [0; 2].map(|_| float(k));
        for row in 0..2 {
            let two = scores.map(|scores| {
                let own = float(k);
                let [a, b] = [scores[2 * row], scores[2 * row + 1]];
                lines.push(format!("max.f32 {own}, {a}, {b};"));
                own
            });
            let own = two[0];
            lines.push(format!("max.f32 {own}, {own}, {};", two[1]));
            lines.push(format!("max.f32 {0}, {0}, {1};", two[2], two[3]));
            lines.push(format!("max.f32 {own}, {own}, {};", two[2]));
            lines.push(format!("mul.rn.f32 {own}, {own}, {scale2};"));
            for over in [1, 2] {
                let [bits, other] = [0; 2].map(|_| word(k));
                let theirs = float(k);
                lines.push(format!("mov.b32 {bits}, {own};"));
                lines.push(format!(
                    "shfl.sync.bfly.b32 {other}, {bits}, {over}, 0x1f, 0xffffffff;"
                ));
                lines.push(format!("mov.b32 {theirs}, {other};"));
                lines.push(format!("max.f32 {own}, {own}, {theirs};"));
            }
            let [limit, moved] = [0; 2].map(|_| float(k));
            let (most, need, by) = (most[row], need[row], by[row]);
            lines.push(format!(
                "add.rn.f32 {limit}, {most}, 0f{:08x};",
                AHEAD.to_bits()
            ));
            lines.push(format!("setp.gt.f32 {need}, {own}, {limit};"));
            lines.push(format!("selp.f32 {moved}, {own}, {most}, {need};"));
            lines.push(format!("sub.rn.f32 {by}, {most}, {moved};"));
            lines.push(format!("ex2.approx.ftz.f32 {by}, {by};"));
            lines.push(format!("selp.f32 {by}, {by}, 0f3f800000, {need};"));
            lines.push(format!("mov.b32 {most}, {moved};"));
            lines.push(format!("mul.rn.f32 {0}, {0}, {by};", totals[row]));
            lines.push(format!("neg.f32 {}, {moved};", below[row]));
        }
        let shares = [0, 2].map(|eight: usize| {
            [[0, 0], [0, 1], [1, 0], [1, 1]].map(|[beside, row]: [usize; 2]| {
                let scores = &scores[eight + beside][2 * row..2 * row + 2];
                let both = word(k);
                let own = [0, 1].map(|i: usize| {
                    let own = float(k);
                    lines.push(format!(
                        "fma.rn.f32 {own}, {}, {scale2}, {};",
                        scores[i], below[row]
                    ));
                    lines.push(format!("ex2.approx.ftz.f32 {own}, {own};"));
                    own
                });
                lines.push(format!("cvt.rn.f16x2.f32 {both}, {}, {};", own[1], own[0]));
                // what enters the products is what the row's sum counts
                let halves = [0; 2].map(|_| k.reg(RegClass::B16));
                lines.push(format!("mov.b32 {{{}, {}}}, {both};", halves[0], halves[1]));
                for (own, half) in own.iter().zip(halves) {
                    lines.push(format!("cvt.f32.f16 {own}, {half};"));
                    lines.push(format!("add.rn.f32 {0}, {0}, {own};", totals[row]));
                }
                both
            })
        });
        Shares {
            lines,
            shares,
            need,
            by,
        }
    };
    let rescale = |k: &mut KernelBuilder, name: &str, own: &Shares| -> Result<(), EmitError> {
        let any = k.reg(RegClass::Pred);
        k.line(format!("or.pred {any}, {}, {};", own.need[0], own.need[1]));
        k.line(format!("vote.sync.any.pred {any}, {any}, 0xffffffff;"));
        k.line(format!("@!{any} bra.uni kept_{name};"));
        for sums in &sums {
            for (i, sum) in sums.iter().enumerate() {
                k.line(format!("mul.rn.f32 {sum}, {sum}, {};", own.by[i / 2]));
            }
        }
        k.label(&format!("kept_{name}"))?;
        Ok(())
    };
    let turn = |k: &mut KernelBuilder,
                name: &str,
                masked: bool,
                ahead: &[String]|
     -> Result<(), EmitError> {
        for c in 0..4 {
            let [keys, values] = [keys_now[c], values_now[c]];
            k.line(format!("add.u32 {keys}, {now}, {};", halves_then_rows[c]));
            k.line(format!("add.u32 {values}, {now}, {};", rows_then_halves[c]));
            k.line(format!("add.u32 {values}, {values}, {};", KEYS * ROW));
        }
        // either half's softmax runs beside products that do not wait for it
        let scores = score(k, 0, ahead)?;
        let one = share(k, 0, &scores, masked);
        let scores = score(k, 1, &one.lines)?;
        rescale(k, &format!("{name}_0"), &one)?;
        let two = share(k, 1, &scores, masked);
        gather(k, 0, &one.shares, &two.lines)?;
        rescale(k, &format!("{name}_1"), &two)?;
        gather(k, 1, &two.shares, &[])
    };
    turn(k, "whole", false, &ahead)?;
    for at in [now, next] {
        k.line(format!("add.u32 {at}, {at}, {STAGE};"));
        k.line(format!("setp.ge.u32 {wrap}, {at}, {end};"));
        k.line(format!("selp.b32 {tmp}, {base}, {at}, {wrap};"));
        k.line(format!("mov.u32 {at}, {tmp};"));
    }
    k.line(format!("mov.u32 {first}, {following};"));
    k.line(format!("setp.lt.u32 {more}, {first}, {patches};"));
    k.line(format!("@{more} bra.uni turn;"));
    k.line("bra.uni done;");
    k.label("last")?;
    turn(k, "last", true, &[])?;
    k.label("done")?;

    for (row, total) in totals.iter().enumerate() {
        for over in [1, 2] {
            let [bits, other] = [0; 2].map(|_| word(k));
            let theirs = float(k);
            k.line(format!("mov.b32 {bits}, {total};"));
            k.line(format!(
                "shfl.sync.bfly.b32 {other}, {bits}, {over}, 0x1f, 0xffffffff;"
            ));
            k.line(format!("mov.b32 {theirs}, {other};"));
            k.line(format!("add.rn.f32 {total}, {total}, {theirs};"));
        }
        let by = float(k);
        k.line(format!("rcp.rn.f32 {by}, {total};"));
        let own = word(k);
        let has = k.reg(RegClass::Pred);
        let at = wide(k);
        k.line(format!("mad.lo.u32 {own}, {warp}, 16, {first_row};"));
        k.line(format!("add.u32 {own}, {own}, {g};"));
        k.line(format!("add.u32 {own}, {own}, {};", 8 * row));
        k.line(format!("setp.lt.u32 {has}, {own}, {patches};"));
        k.line(format!("mov.u32 {tmp}, %ctaid.y;"));
        k.line(format!("mad.lo.u32 {own}, {own}, {heads}, {tmp};"));
        k.line(format!("mul.lo.u32 {own}, {own}, {TOWER_HEAD};"));
        k.line(format!("mad.lo.u32 {own}, {t}, 2, {own};"));
        k.line(format!("mad.wide.u32 {at}, {own}, 4, {out};"));
        for (c, sums) in (0..).zip(&sums) {
            let [a, b] = [sums[2 * row], sums[2 * row + 1]];
            for own in [a, b] {
                k.line(format!("mul.rn.f32 {own}, {own}, {by};"));
            }
            k.line(format!(
                "@{has} st.global.v2.f32 [{at}+{}], {{{a}, {b}}};",
                32 * c
            ));
        }
    }
    k.line("ret;");
    builder.finish()
}

#[cfg(test)]
mod tests;
