// =============================================================================
// File: units.rs
// Description: The index scores of a prompt block's rows, on the FP16 matrix units.
// Example: let kernel = index_units(target)?; let grid = index_units_grid(rows, visible)?;
// =============================================================================

//! The scores of [`super::index_scan`] under the plan's coded prompt activations. A decode row and the exact plan keep the
//! exact ones, which one warp sums in FP32.
//!
//! **Definition.** An index code is an FP16 value as it is, and a query is rounded to FP16. The unit sums sixteen products at
//! a time in FP32, in the order of the columns. A dot below zero counts as zero. The first two weighed dots of a row are
//! added, then the last two, then both sums. A score needs no other row and no other position, so it is its own in every
//! pass. A dot that is not finite makes its score a NaN, and so does a query that FP16 cannot hold.
//!
//! **Work.** A block has [`rows_of`] rows, whose queries it rounds once, and walks [`WALK`] positions in stages. One
//! stage is multiplied while the next one fills. Every warp brings the positions that it multiplies.

use super::*;

/// Rows of a block: the queries that fit its shared memory beside two stages of positions ([`Target::most_shared`]).
const fn rows_of(target: Target) -> u32 {
    match target {
        Target::Sm86 | Target::Sm89 => 8,
        Target::Sm121a => 16,
    }
}
/// Sixteens of positions that a warp multiplies side by side. The sums of all rows of a block have to fit its registers.
const SIDE: u32 = 2;
/// Positions of a warp in one stage.
const OWN: u32 = 32;
/// Positions that a block walks, and its warps.
const WALK: u32 = 1024;
const WARPS: u32 = 4;
/// Columns of an index row, and those that the unit sums at a time.
const COLUMNS: u32 = 128;
const SUMMED: u32 = 16;
/// Shared bytes from a position to the next and from a query to the next. Eight of either stand side by side in a load, and
/// what they have past their columns keeps them out of each other's banks.
const POSITION: u32 = COLUMNS + 16;
const QUERY: u32 = 2 * COLUMNS + 32;

/// Bytes that a block shares: two stages of positions, and behind them its queries.
const fn shared_of(target: Target) -> u32 {
    2 * WARPS * OWN * POSITION + rows_of(target) * SCORED_QUERIES as u32 * QUERY
}

/// The launch of [`index_units`] for `rows` rows over the first `visible` positions.
/// The blocks over the same positions run side by side, so the codes of those come from memory once.
#[must_use]
pub fn index_units_grid(target: Target, rows: u32, visible: u32) -> Option<LaunchConfig> {
    ((1..=1 << 20).contains(&visible) && (1..=1 << 16).contains(&rows)).then_some(LaunchConfig {
        grid: [rows.div_ceil(rows_of(target)), visible.div_ceil(WALK), 1],
        block: [32, WARPS, 1],
        dynamic_shared_bytes: 0,
    })
}

/// Score the rows of one seat. The arguments are those of [`super::index_scan`].
/// # Errors
/// Invalid PTX program.
pub fn index_units(target: Target) -> Result<PtxKernel, EmitError> {
    let block_rows = rows_of(target);
    let block_queries = block_rows * SCORED_QUERIES as u32;
    let own = OWN;
    // The positions of a stage, their bytes, and where the queries lie behind two of them.
    let staged = WARPS * own;
    let stage_bytes = staged * POSITION;
    let queries_at = 2 * stage_bytes;
    let mut k = KernelBuilder::new(target, "nano_index_units")?;
    k.exact_block([32, WARPS, 1])?;
    k.shared(shared_of(target), 0);
    for name in ["index", "queries", "weights", "scores"] {
        k.param(name, ArgKind::Ptr)?;
    }
    for name in ["rows", "visible", "stride", "block"] {
        k.param(name, ArgKind::U32)?;
    }
    k.param("table", ArgKind::U64)?;
    let index = k.ld_param("index")?;
    let queries = k.ld_param("queries")?;
    let weights = k.ld_param("weights")?;
    let scores = k.ld_param("scores")?;
    let rows = k.ld_param("rows")?;
    let visible = k.ld_param("visible")?;
    let stride = k.ld_param("stride")?;
    let block = k.ld_param("block")?;
    let table = k.ld_param("table")?;
    let [lane, warp, first, position, held, tmp] = regs(&mut k, RegClass::B32);
    let [line, column] = regs(&mut k, RegClass::B32);
    let [test, named, more] = regs(&mut k, RegClass::Pred);
    let zero = k.reg(RegClass::F32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mov.u32 {held}, smem;"));
    k.line(format!("mov.u32 {first}, %ctaid.x;"));
    k.line(format!("mul.lo.u32 {first}, {first}, {block_rows};"));
    k.line(format!("mov.u32 {position}, %ctaid.y;"));
    k.line(format!("mul.lo.u32 {position}, {position}, {};", WALK));
    k.line(format!("mad.lo.u32 {position}, {warp}, {own}, {position};"));
    k.line(format!("mov.f32 {zero}, 0f00000000;"));
    k.line(format!("shr.u32 {line}, {lane}, 2;"));
    k.line(format!("and.b32 {column}, {lane}, 3;"));

    // A warp rounds a run of the queries, one a turn. Rows past the last one are zeros, and nothing stores what they score.
    let to = k.reg(RegClass::B32);
    let mine = block_queries / WARPS;
    k.line(format!("mad.wide.u32 {queries}, {first}, 2048, {queries};"));
    k.line(format!(
        "mad.wide.u32 {queries}, {warp}, {}, {queries};",
        512 * mine
    ));
    k.line(format!("mad.wide.u32 {queries}, {lane}, 16, {queries};"));
    if mine.is_multiple_of(16) {
        k.line(format!("mul.lo.u32 {to}, {warp}, {mine};"));
    } else {
        // Two warps bring four rows.
        k.line(format!("shr.u32 {to}, {warp}, 1;"));
        k.line(format!("and.b32 {tmp}, {warp}, 1;"));
        k.line(format!("mul.lo.u32 {tmp}, {tmp}, 4;"));
        k.line(format!("mad.lo.u32 {to}, {to}, 16, {tmp};"));
    }
    k.line(format!("mad.lo.u32 {to}, {to}, {QUERY}, {held};"));
    k.line(format!("mad.lo.u32 {to}, {lane}, 8, {to};"));
    let mut asked = Vec::new();
    for query in 0..mine {
        if query % SCORED_QUERIES as u32 == 0 {
            let ahead = query / SCORED_QUERIES as u32;
            k.line(format!(
                "mad.lo.u32 {tmp}, {warp}, {}, {first};",
                block_rows / WARPS
            ));
            k.line(format!("add.u32 {tmp}, {tmp}, {ahead};"));
            k.line(format!("setp.lt.u32 {test}, {tmp}, {rows};"));
        }
        let q: [Reg; 4] = regs(&mut k, RegClass::F32);
        for q in q {
            k.line(format!("mov.f32 {q}, {zero};"));
        }
        let [a, b, c, d] = q;
        k.line(format!(
            "@{test} ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{queries}+{}];",
            512 * query
        ));
        asked.push(q);
    }
    for (query, q) in (0..).zip(asked) {
        let [a, b, c, d]: [Reg; 4] = q.map(|q| {
            // A value past FP16 is a NaN here, so that no dot is an infinity.
            let [half, size, holds] =
                [RegClass::B16, RegClass::F32, RegClass::Pred].map(|c| k.reg(c));
            k.line(format!("abs.f32 {size}, {q};"));
            k.line(format!("setp.lt.f32 {holds}, {size}, 0f477ff000;"));
            k.line(format!("selp.f32 {q}, {q}, 0f7fc00000, {holds};"));
            k.line(format!("cvt.rn.f16.f32 {half}, {q};"));
            half
        });
        k.line(format!(
            "st.shared.v4.b16 [{to}+{}], {{{a}, {b}, {c}, {d}}};",
            queries_at + column_of(query) * QUERY
        ));
    }
    k.line("bar.sync 0;");

    // A lane finishes one row of every four: its weights, and where its scores lie. A code counts 2^-8 of its value ([`halves`]).
    let scale = (256. * 512f32.sqrt().recip()).to_bits();
    let own_row = k.reg(RegClass::B32);
    k.line(format!("add.u32 {own_row}, {column}, {first};"));
    k.line(format!("mad.wide.u32 {weights}, {own_row}, 16, {weights};"));
    let wide = k.reg(RegClass::B64);
    k.line(format!("mul.wide.u32 {wide}, {own_row}, {stride};"));
    k.line(format!("shl.b64 {wide}, {wide}, 2;"));
    k.line(format!("add.u64 {scores}, {scores}, {wide};"));
    let (tiled, tops) = tops::tops_of(&mut k, visible, scores);
    k.line(format!(
        "shr.u32 {tmp}, {position}, {};",
        tops::TILE.ilog2()
    ));
    k.line(format!("mad.wide.u32 {tops}, {tmp}, 4, {tops};"));
    // One lane of the eight that have the scores of a row's tile leaves its top.
    let leads = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {leads}, {lane}, 4;"));
    k.line(format!("add.u32 {tmp}, {position}, {line};"));
    k.line(format!("mad.wide.u32 {scores}, {tmp}, 4, {scores};"));
    let fours: Vec<([Reg; 4], Reg, Reg, Reg)> = (0..block_rows / 4)
        .map(|four| {
            let weighed: [Reg; 4] = regs(&mut k, RegClass::F32);
            let (at, stored) = (k.reg(RegClass::B64), k.reg(RegClass::Pred));
            k.line(format!("add.u32 {tmp}, {own_row}, {};", 4 * four));
            k.line(format!("setp.lt.u32 {stored}, {tmp}, {rows};"));
            for w in weighed {
                k.line(format!("mov.f32 {w}, {zero};"));
            }
            let [a, b, c, d] = weighed;
            k.line(format!(
                "@{stored} ld.global.v4.f32 {{{a}, {b}, {c}, {d}}}, [{weights}+{}];",
                64 * four
            ));
            for w in weighed {
                k.line(format!("mul.rn.f32 {w}, {w}, 0f{scale:08x};"));
            }
            k.line(format!("mul.wide.u32 {wide}, {stride}, {};", 16 * four));
            k.line(format!("add.u64 {at}, {scores}, {wide};"));
            let top = k.reg(RegClass::B64);
            k.line(format!("add.u64 {top}, {tops}, {wide};"));
            (weighed, at, stored, top)
        })
        .collect();

    // Where the lane brings its sixteen bytes, and where it loads.
    let [brought, a_at, b_at] = regs(&mut k, RegClass::B32);
    k.line(format!(
        "mad.lo.u32 {held}, {warp}, {}, {held};",
        own * POSITION
    ));
    k.line(format!("shr.u32 {tmp}, {lane}, 3;"));
    k.line(format!("mad.lo.u32 {brought}, {tmp}, {POSITION}, {held};"));
    k.line(format!("and.b32 {tmp}, {lane}, 7;"));
    k.line(format!("mad.lo.u32 {brought}, {tmp}, 16, {brought};"));
    k.line(format!("mad.lo.u32 {a_at}, {line}, {POSITION}, {held};"));
    k.line(format!("mad.lo.u32 {a_at}, {column}, 4, {a_at};"));
    k.line(format!("mov.u32 {b_at}, smem;"));
    k.line(format!("mad.lo.u32 {b_at}, {line}, {QUERY}, {b_at};"));
    k.line(format!("mad.lo.u32 {b_at}, {column}, 8, {b_at};"));
    k.line(format!("mad.wide.u32 {index}, {lane}, 16, {index};"));
    k.line(format!("setp.ne.u64 {named}, {table}, 0;"));
    // Ask for the warp's positions `ahead` of `position` as stage `stage`, where a row sees any of their block.
    let bring = |k: &mut KernelBuilder, stage: u32, ahead: u32, guard: Option<Reg>| {
        for part in 0..own / CACHE_BLOCK {
            let [at, id] = regs(k, RegClass::B32);
            let [from, entry] = regs(k, RegClass::B64);
            let [seen, listed] = regs(k, RegClass::Pred);
            k.line(format!(
                "add.u32 {at}, {position}, {};",
                ahead + part * CACHE_BLOCK
            ));
            k.line(format!("setp.lt.u32 {seen}, {at}, {visible};"));
            if let Some(guard) = guard {
                k.line(format!("and.pred {seen}, {seen}, {guard};"));
            }
            k.line(format!("shr.u32 {id}, {at}, {};", CACHE_BLOCK.ilog2()));
            k.line(format!("mad.wide.u32 {entry}, {id}, 4, {table};"));
            k.line(format!("and.pred {listed}, {seen}, {named};"));
            k.line(format!("@{listed} ld.global.u32 {id}, [{entry}];"));
            k.line(format!("mad.wide.u32 {from}, {id}, {block}, {index};"));
            for four in 0..CACHE_BLOCK / 4 {
                let to = stage * stage_bytes + (part * CACHE_BLOCK + 4 * four) * POSITION;
                k.line(format!(
                    "@{seen} cp.async.cg.shared.global [{brought}+{to}], [{from}+{}], 16;",
                    4 * four * COLUMNS
                ));
            }
        }
        k.line("cp.async.commit_group;");
    };
    let turn = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {turn}, 1;"));
    bring(&mut k, 0, 0, None);
    k.line(".pragma \"nounroll\";");
    k.label("next_turn")?;
    for stage in 0..2 {
        // The last stage of the walk brings none.
        k.line(format!("setp.lt.u32 {more}, {turn}, {};", WALK / staged));
        bring(&mut k, 1 - stage, staged, Some(more));
        k.line("cp.async.wait_group 1;");
        k.line("bar.warp.sync 0xffffffff;");
        for sixteens in (0..own / 16).step_by(SIDE as usize) {
            let sixteens = sixteens..sixteens + SIDE;
            let sums: Vec<Vec<[Reg; 4]>> = sixteens
                .clone()
                .map(|_| {
                    (0..block_queries / 8)
                        .map(|_| regs(&mut k, RegClass::F32))
                        .collect()
                })
                .collect();
            for step in 0..COLUMNS / SUMMED {
                let a: Vec<[Reg; 4]> = sixteens
                    .clone()
                    .map(|sixteen| {
                        let at = stage * stage_bytes + sixteen * 16 * POSITION + step * SUMMED;
                        let [low, high] =
                            [0, 8].map(|below| halves(&mut k, a_at, at + below * POSITION));
                        [low[0], high[0], low[1], high[1]]
                    })
                    .collect();
                for eight in 0..block_queries as usize / 8 {
                    let b: [Reg; 2] = regs(&mut k, RegClass::B32);
                    let at = queries_at + 8 * eight as u32 * QUERY + step * 2 * SUMMED;
                    k.line(format!(
                        "ld.shared.v2.b32 {{{}, {}}}, [{b_at}+{at}];",
                        b[0], b[1]
                    ));
                    for (a, sums) in a.iter().zip(&sums) {
                        let before = if step == 0 { [zero; 4] } else { sums[eight] };
                        k.mma_f16_m16n8k16_to(sums[eight], *a, b, before)?;
                    }
                }
            }
            for (sixteen, sums) in sixteens.zip(&sums) {
                // The lane finishes its position of the sixteen and the one eight behind it.
                let seen: [Reg; 2] = regs(&mut k, RegClass::Pred);
                for (half, seen) in (0..).zip(seen) {
                    k.line(format!("add.u32 {tmp}, {position}, {line};"));
                    k.line(format!(
                        "add.u32 {tmp}, {tmp}, {};",
                        16 * sixteen + 8 * half
                    ));
                    k.line(format!("setp.lt.u32 {seen}, {tmp}, {visible};"));
                }
                let mut finished = Vec::new();
                for (pair, (weighed, at, stored, top)) in sums.chunks(2).zip(&fours) {
                    let ends: [Reg; 2] = std::array::from_fn(|half| {
                        let [low, high] = [0, 1].map(|two| {
                            let part = k.reg(RegClass::F32);
                            for i in 0..2 {
                                let (dot, w) = (pair[two][2 * half + i], weighed[2 * two + i]);
                                let value = k.reg(RegClass::F32);
                                k.line(format!("max.NaN.f32 {value}, {dot}, {zero};"));
                                k.line(if i == 0 {
                                    format!("mul.rn.f32 {part}, {value}, {w};")
                                } else {
                                    format!("fma.rn.f32 {part}, {value}, {w}, {part};")
                                });
                            }
                            part
                        });
                        k.line(format!("add.rn.f32 {low}, {low}, {high};"));
                        low
                    });
                    for (half, (score, seen)) in ends.into_iter().zip(seen).enumerate() {
                        let ready = k.reg(RegClass::Pred);
                        k.line(format!("and.pred {ready}, {seen}, {stored};"));
                        k.line(format!(
                            "@{ready} st.global.f32 [{at}+{}], {score};",
                            4 * (16 * sixteen + 8 * half as u32)
                        ));
                    }
                    finished.push((ends, *stored, *top));
                }
                // The largest score of each row's tile, where the scan sees the whole tile.
                let (after, whole) = (format!("tops_{stage}_{sixteen}"), k.reg(RegClass::Pred));
                k.line(format!("@!{tiled} bra {after};"));
                k.line(format!(
                    "add.u32 {tmp}, {position}, {};",
                    16 * sixteen + tops::TILE - 1
                ));
                k.line(format!(
                    "setp.lt.and.u32 {whole}, {tmp}, {visible}, {leads};"
                ));
                for (ends, stored, at) in finished {
                    let [most, second] = ends.map(|score| tops::topped(&mut k, score));
                    k.line(format!("max.NaN.f32 {most}, {most}, {second};"));
                    for step in [4, 8, 16] {
                        let other = k.reg(RegClass::F32);
                        k.line(format!(
                            "shfl.sync.bfly.b32 {other}, {most}, {step}, 0x1f, 0xffffffff;"
                        ));
                        k.line(format!("max.NaN.f32 {most}, {most}, {other};"));
                    }
                    let ready = k.reg(RegClass::Pred);
                    k.line(format!("and.pred {ready}, {whole}, {stored};"));
                    k.line(format!(
                        "@{ready} st.global.f32 [{at}+{}], {most};",
                        4 * sixteen
                    ));
                }
                k.label(&after)?;
            }
        }
        for (_, at, _, top) in &fours {
            k.line(format!("add.u64 {at}, {at}, {};", 4 * staged));
            k.line(format!(
                "add.u64 {top}, {top}, {};",
                4 * staged / tops::TILE
            ));
        }
        k.line(format!("add.u32 {position}, {position}, {staged};"));
        k.line(format!("add.u32 {turn}, {turn}, 1;"));
        // The first position of the warp is behind the last one that a row sees, or the walk ends.
        k.line(format!("setp.ge.u32 {test}, {position}, {visible};"));
        k.line(format!("@{test} ret;"));
    }
    k.line(format!("setp.le.u32 {more}, {turn}, {};", WALK / staged));
    k.line(format!("@{more} bra next_turn;"));
    k.line("ret;");
    k.finish()
}

/// The column of the products that a block's query has. Eight of them are the first two queries of four rows or their last
/// two, so that a lane has all four dots of a row.
const fn column_of(query: u32) -> u32 {
    let (row, own) = (query / SCORED_QUERIES as u32, query % SCORED_QUERIES as u32);
    8 * (2 * (row / 4) + own / 2) + 2 * (row % 4) + own % 2
}

/// The four codes at a place as pairs of FP16 values, each 2^-8 of what the code means: its exponent stays as it is while
/// the bias grows by eight, for the subnormal codes too.
fn halves(k: &mut KernelBuilder, from: Reg, at: u32) -> [Reg; 2] {
    let codes = k.reg(RegClass::B32);
    k.line(format!("ld.shared.b32 {codes}, [{from}+{at}];"));
    [0x1404, 0x3424].map(|upper| {
        let [two, sign] = regs(k, RegClass::B32);
        k.line(format!("prmt.b32 {two}, {codes}, 0, {upper};"));
        k.line(format!("and.b32 {sign}, {two}, 0x80008000;"));
        k.line(format!("shr.u32 {two}, {two}, 1;"));
        k.line(format!("and.b32 {two}, {two}, 0x3f803f80;"));
        k.line(format!("or.b32 {two}, {two}, {sign};"));
        two
    })
}
