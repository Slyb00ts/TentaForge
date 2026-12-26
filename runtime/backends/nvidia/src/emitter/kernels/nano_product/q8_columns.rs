// =============================================================================
// File: q8_columns.rs
// Description: A few decode rows over a turned Q8_0 matrix: read the columns that one of them has a value for.
// Example: let kernel = q8_columns(target, 4096, 1)?; let grid = q8_columns_grid(4096, 3072)?;
// =============================================================================

//! The activation in front of a down projection leaves half of the shared branch's values zero and three quarters of a dense
//! layer's, and a zero adds nothing to a sum. A copy of the matrix keeps the codes of a column together, so this program asks
//! for the columns that are not zero in every token and leaves the others in memory.
//!
//! **The copy.** Tiles of [`TILE`] rows. A tile has a line of [`TILE`] codes for each column, and behind them for each 32
//! columns the scales of its rows as the file has them. It takes the bytes of the matrix. [`turn_q8`] writes it on the card.
//!
//! **Numerics.** The bits of `nano_product`: 32 column sums a row in ascending order, one FP32 FMA a product, then the
//! distances 16, 8, 4, 2 and 1. The sums start from a positive zero, and a product with a zero changes none but one that a
//! product below the least FP32 number has left a negative zero. An activation that is no number is not zero, so its column
//! is read.
//!
//! **Work.** A block sums 128 rows. Warp `j` owns the columns `j` modulo sixteen, a lane four rows of them. The lanes mark the
//! columns that are not zero, each warp lists its own, and then it reads and multiplies them, some at once.

use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};

/// Rows whose codes of a column lie together.
const TILE: u32 = 128;
/// Rows that a block sums, and those of a lane.
const ROWS: u32 = 128;
const OWN: usize = 4;
const _: () = assert!(TILE.is_multiple_of(ROWS) && ROWS == 32 * OWN as u32);
const WARPS: u32 = 16;
const THREADS: u32 = 32 * WARPS;
/// Column sums of a row.
const CHAINS: u32 = 32;
/// Columns that a warp reads before it multiplies the first of them.
const BATCH: u32 = 8;
/// Most tokens of a launch. The more there are, the fewer columns are zero in all of them.
pub(crate) const MOST_TOKENS: u32 = 4;
/// Most tokens that read a turned matrix of `columns` in less time than the file's rows, with the alive columns of a dense
/// layer and of the shared branch as they are on natural texts.
#[must_use]
pub(crate) const fn q8_columns_pay(columns: u32) -> u32 {
    if columns > 4096 { MOST_TOKENS } else { 3 }
}

/// Threads of a block of [`turn_q8`], each with 32 columns of a row.
const TURNERS: u32 = 256;

/// Whether the programs take a matrix of `columns` and `rows`: a list names a column in sixteen bits.
#[must_use]
pub(crate) const fn q8_turns(columns: u32, rows: u32) -> bool {
    columns > 0
        && columns <= 1 << 16
        && columns.is_multiple_of(8 * THREADS)
        && rows > 0
        && rows.is_multiple_of(TILE)
}

/// Bytes of a turned tile.
const fn tile_bytes(columns: u32) -> u32 {
    columns / 32 * 34 * TILE
}

/// The launch of [`q8_columns`].
#[must_use]
pub(crate) fn q8_columns_grid(columns: u32, rows: u32) -> Option<LaunchConfig> {
    q8_turns(columns, rows).then_some(LaunchConfig {
        grid: [rows / ROWS, 1, 1],
        block: [32, WARPS, 1],
        dynamic_shared_bytes: 0,
    })
}

/// The launch of [`turn_q8`].
#[must_use]
pub(crate) fn turn_q8_grid(columns: u32, rows: u32) -> Option<LaunchConfig> {
    let blocks = (columns / 32).checked_mul(rows)?;
    q8_turns(columns, rows).then_some(LaunchConfig {
        grid: [blocks / TURNERS, 1, 1],
        block: [TURNERS, 1, 1],
        dynamic_shared_bytes: 0,
    })
}

fn regs<const N: usize>(k: &mut KernelBuilder, class: RegClass) -> [Reg; N] {
    [0; N].map(|_| k.reg(class))
}

/// Write the turned copy of a `Q8_0` matrix. Arguments: the matrix, the copy, its columns.
/// # Errors
/// Invalid PTX.
pub(crate) fn turn_q8(target: Target) -> Result<PtxKernel, EmitError> {
    let mut builder = KernelBuilder::new(target, "nano_turn_q8")?;
    let k = &mut builder;
    k.exact_block([TURNERS, 1, 1])?;
    for name in ["weights", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("columns", ArgKind::U32)?;
    let [from, to] = [k.ld_param("weights")?, k.ld_param("out")?];
    let columns = k.ld_param("columns")?;
    let [index, blocks, row, block, tile, inside, tmp] = regs(k, RegClass::B32);
    k.line(format!("mov.u32 {tmp}, %tid.x;"));
    k.line(format!("mov.u32 {index}, %ctaid.x;"));
    k.line(format!("mad.lo.u32 {index}, {index}, {TURNERS}, {tmp};"));
    k.line(format!("shr.u32 {blocks}, {columns}, 5;"));
    k.line(format!("div.u32 {row}, {index}, {blocks};"));
    k.line(format!("rem.u32 {block}, {index}, {blocks};"));
    k.line(format!("mad.wide.u32 {from}, {index}, 34, {from};"));
    k.line(format!("shr.u32 {tile}, {row}, {};", TILE.ilog2()));
    k.line(format!("and.b32 {inside}, {row}, {};", TILE - 1));
    k.line(format!("mul.lo.u32 {tmp}, {blocks}, {};", 34 * TILE));
    k.line(format!("mad.wide.u32 {to}, {tile}, {tmp}, {to};"));
    k.line(format!("mad.wide.u32 {to}, {inside}, 1, {to};"));
    let [codes, scales] = regs(k, RegClass::B64);
    k.line(format!(
        "mad.wide.u32 {codes}, {block}, {}, {to};",
        32 * TILE
    ));
    // behind the lines of all columns, two bytes a row
    k.line(format!("mad.wide.u32 {scales}, {columns}, {TILE}, {to};"));
    k.line(format!("mad.wide.u32 {scales}, {inside}, 1, {scales};"));
    k.line(format!(
        "mad.wide.u32 {scales}, {block}, {}, {scales};",
        2 * TILE
    ));
    let half = k.reg(RegClass::B16);
    k.line(format!("ld.global.b16 {half}, [{from}];"));
    k.line(format!("st.global.b16 [{scales}], {half};"));
    for column in 0..32 {
        let code = k.reg(RegClass::B32);
        k.line(format!("ld.global.u8 {code}, [{from}+{}];", 2 + column));
        k.line(format!("st.global.b8 [{codes}+{}], {code};", column * TILE));
    }
    k.line("ret;");
    builder.finish()
}

/// The place of the block's parts in shared memory: the marks of the columns, then the warps' lists.
struct Room {
    lists: u32,
    /// Bytes of a warp's list of one chain: the count and the columns.
    list: u32,
    all: u32,
}

const fn room(columns: u32, tokens: u32) -> Room {
    let lists = columns / 8;
    let list = 2 * (columns / CHAINS + 1);
    let marked = lists + CHAINS * list;
    let sums = WARPS / 2 * 32 * passed(tokens);
    Room {
        lists,
        list,
        all: if marked > sums { marked } else { sums },
    }
}

/// Bytes that a lane passes on.
const fn passed(tokens: u32) -> u32 {
    4 * OWN as u32 * tokens
}

/// What a lane knows of its place while it sums.
struct Lane {
    /// Its word of the tile's column zero, its scales of the first block, and the activations of each token.
    codes: Reg,
    scales: Reg,
    xs: Vec<Reg>,
    lists: Reg,
}

type Sums = Vec<[Reg; OWN]>;

/// Sum the warp's columns of chain `step` warps behind its first from zero.
fn chain(k: &mut KernelBuilder, lane: &Lane, room: &Room, step: u32) -> Result<Sums, EmitError> {
    let sums: Sums = lane.xs.iter().map(|_| regs(k, RegClass::F32)).collect();
    for sum in sums.iter().flatten() {
        k.line(format!("mov.b32 {sum}, 0f00000000;"));
    }
    let [count, at, i] = regs(k, RegClass::B32);
    let p = k.reg(RegClass::Pred);
    k.line(format!(
        "add.u32 {at}, {}, {};",
        lane.lists,
        step * WARPS * room.list
    ));
    k.line(format!("ld.shared.u16 {count}, [{at}];"));
    k.line(format!("setp.eq.u32 {p}, {count}, 0;"));
    k.line(format!("@{p} bra.uni done_{step};"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label(&format!("sum_{step}"))?;
    k.line(".pragma \"nounroll\";");
    let batch: Vec<_> = (0..BATCH)
        .map(|u| {
            let own = k.reg(RegClass::Pred);
            let [column, word, tmp] = regs(k, RegClass::B32);
            let from = k.reg(RegClass::B64);
            let halves: [Reg; OWN] = regs(k, RegClass::B16);
            k.line(format!("add.u32 {tmp}, {i}, {u};"));
            k.line(format!("setp.lt.u32 {own}, {tmp}, {count};"));
            k.line(format!("mov.u32 {column}, 0;"));
            k.line(format!("mov.u32 {word}, 0;"));
            for half in halves {
                k.line(format!("mov.b16 {half}, 0;"));
            }
            k.line(format!(
                "@{own} ld.shared.u16 {column}, [{at}+{}];",
                2 * (u + 1)
            ));
            k.line(format!(
                "mad.wide.u32 {from}, {column}, {TILE}, {};",
                lane.codes
            ));
            k.line(format!("@{own} ld.global.b32 {word}, [{from}];"));
            k.line(format!("shr.u32 {tmp}, {column}, 5;"));
            k.line(format!(
                "mad.wide.u32 {from}, {tmp}, {}, {};",
                2 * TILE,
                lane.scales
            ));
            k.line(format!(
                "@{own} ld.global.v4.b16 {{{}, {}, {}, {}}}, [{from}];",
                halves[0], halves[1], halves[2], halves[3]
            ));
            let xs = lane.xs.iter().map(|x| {
                let value = k.reg(RegClass::F32);
                k.line(format!("mov.b32 {value}, 0f00000000;"));
                k.line(format!("mad.wide.u32 {from}, {column}, 4, {x};"));
                k.line(format!("@{own} ld.global.f32 {value}, [{from}];"));
                value
            });
            let xs: Vec<Reg> = xs.collect();
            (word, halves, xs)
        })
        .collect();
    for (word, halves, xs) in batch {
        for (row, half) in halves.into_iter().enumerate() {
            let code = k.reg(RegClass::B32);
            let [weight, scale] = regs(k, RegClass::F32);
            k.line(format!("bfe.s32 {code}, {word}, {}, 8;", 8 * row));
            k.line(format!("cvt.rn.f32.s32 {weight}, {code};"));
            k.line(format!("cvt.f32.f16 {scale}, {half};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            for (x, sums) in xs.iter().zip(&sums) {
                let sum = sums[row];
                k.line(format!("fma.rn.f32 {sum}, {x}, {weight}, {sum};"));
            }
        }
    }
    k.line(format!("add.u32 {i}, {i}, {BATCH};"));
    k.line(format!("add.u32 {at}, {at}, {};", 2 * BATCH));
    k.line(format!("setp.lt.u32 {p}, {i}, {count};"));
    k.line(format!("@{p} bra.uni sum_{step};"));
    k.label(&format!("done_{step}"))?;
    Ok(sums)
}

/// Mark the columns that are not zero in one of the tokens, a bit each, and list those of every warp and chain.
fn list(
    k: &mut KernelBuilder,
    (columns, room): (u32, &Room),
    xs: &[Reg],
    [lane, warp, thread, smem]: [Reg; 4],
) {
    for turn in 0..columns / (8 * THREADS) {
        let [marks, tmp] = regs(k, RegClass::B32);
        k.line(format!("mov.u32 {marks}, 0;"));
        let mut found: Vec<Vec<Reg>> = Vec::new();
        for x in xs {
            let at = k.reg(RegClass::B64);
            k.line(format!("mad.wide.u32 {at}, {thread}, 32, {x};"));
            let mut eight = Vec::new();
            for four in 0..2 {
                let words: [Reg; 4] = regs(k, RegClass::B32);
                k.line(format!(
                    "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{at}+{}];",
                    words[0],
                    words[1],
                    words[2],
                    words[3],
                    turn * 32 * THREADS + 16 * four
                ));
                eight.extend(words);
            }
            found.push(eight);
        }
        for i in 0..8 {
            let bit = k.reg(RegClass::B32);
            k.line(format!("mov.u32 {bit}, 0;"));
            for words in &found {
                k.line(format!("or.b32 {bit}, {bit}, {};", words[i]));
            }
            k.line(format!("and.b32 {bit}, {bit}, 0x7fffffff;"));
            k.line(format!("min.u32 {bit}, {bit}, 1;"));
            k.line(format!("mad.lo.u32 {marks}, {bit}, {}, {marks};", 1 << i));
        }
        k.line(format!("add.u32 {tmp}, {smem}, {thread};"));
        k.line(format!("st.shared.b8 [{tmp}+{}], {marks};", turn * THREADS));
    }
    k.line("bar.sync 0;");
    // The warp's columns are `warp + 16 (32 turn + lane)`, and every other lane's are of one chain.
    let chains = CHAINS / WARPS;
    let [list, below, byte, bit, own, mates, counted, first] = regs(k, RegClass::B32);
    k.line(format!("mov.u32 {below}, %lanemask_lt;"));
    k.line(format!("shr.u32 {byte}, {warp}, 3;"));
    k.line(format!("mad.lo.u32 {byte}, {lane}, {}, {byte};", WARPS / 8));
    k.line(format!("add.u32 {byte}, {byte}, {smem};"));
    k.line(format!("and.b32 {bit}, {warp}, 7;"));
    k.line(format!("and.b32 {own}, {lane}, {};", chains - 1));
    k.line(format!("mov.u32 {mates}, 0x55555555;"));
    k.line(format!("shl.b32 {mates}, {mates}, {own};"));
    k.line(format!("mad.lo.u32 {list}, {own}, {WARPS}, {warp};"));
    k.line(format!("mad.lo.u32 {list}, {list}, {}, {smem};", room.list));
    k.line(format!("add.u32 {list}, {list}, {};", room.lists));
    k.line(format!("mov.u32 {counted}, 0;"));
    k.line(format!("mad.lo.u32 {first}, {lane}, {WARPS}, {warp};"));
    for turn in 0..columns / THREADS {
        let live = k.reg(RegClass::Pred);
        let [mark, mask, place, column] = regs(k, RegClass::B32);
        k.line(format!(
            "ld.shared.u8 {mark}, [{byte}+{}];",
            turn * THREADS / 8
        ));
        k.line(format!("shr.u32 {mark}, {mark}, {bit};"));
        k.line(format!("and.b32 {mark}, {mark}, 1;"));
        k.line(format!("setp.ne.u32 {live}, {mark}, 0;"));
        k.line(format!("vote.sync.ballot.b32 {mask}, {live}, 0xffffffff;"));
        k.line(format!("and.b32 {mask}, {mask}, {mates};"));
        k.line(format!("and.b32 {place}, {mask}, {below};"));
        k.line(format!("popc.b32 {place}, {place};"));
        k.line(format!("add.u32 {place}, {place}, {counted};"));
        k.line(format!("mad.lo.u32 {place}, {place}, 2, {list};"));
        k.line(format!("add.u32 {column}, {first}, {};", turn * THREADS));
        k.line(format!("@{live} st.shared.b16 [{place}+2], {column};"));
        k.line(format!("popc.b32 {mask}, {mask};"));
        k.line(format!("add.u32 {counted}, {counted}, {mask};"));
    }
    let p = k.reg(RegClass::Pred);
    k.line(format!("setp.lt.u32 {p}, {lane}, {chains};"));
    k.line(format!("@{p} st.shared.b16 [{list}], {counted};"));
    k.line("bar.sync 0;");
}

/// Add the sums of the warps `distance` behind to those in front of them, half as many each time, until warp 0 has all.
fn meet(
    k: &mut KernelBuilder,
    total: &Sums,
    tokens: u32,
    [lane, warp, smem]: [Reg; 3],
) -> Result<(), EmitError> {
    let mut distance = WARPS / 2;
    let p = k.reg(RegClass::Pred);
    let tmp = k.reg(RegClass::B32);
    while distance > 0 {
        k.line("bar.sync 0;");
        for (sender, name) in [(true, "send"), (false, "take")] {
            let skip = format!("{name}_{distance}");
            let low = if sender { distance } else { 0 };
            k.line(format!("sub.u32 {tmp}, {warp}, {low};"));
            k.line(format!("setp.ge.u32 {p}, {tmp}, {distance};"));
            k.line(format!("@{p} bra.uni {skip};"));
            let at = k.reg(RegClass::B32);
            k.line(format!("mad.lo.u32 {at}, {tmp}, 32, {lane};"));
            k.line(format!(
                "mad.lo.u32 {at}, {at}, {}, {smem};",
                passed(tokens)
            ));
            for (four, i) in total.iter().zip(0..) {
                if sender {
                    let [a, b, c, d] = four;
                    k.line(format!(
                        "st.shared.v4.f32 [{at}+{}], {{{a}, {b}, {c}, {d}}};",
                        16 * i
                    ));
                } else {
                    let theirs: [Reg; OWN] = regs(k, RegClass::F32);
                    let [a, b, c, d] = theirs;
                    k.line(format!(
                        "ld.shared.v4.f32 {{{a}, {b}, {c}, {d}}}, [{at}+{}];",
                        16 * i
                    ));
                    for (sum, theirs) in four.iter().zip(theirs) {
                        k.line(format!("add.rn.f32 {sum}, {sum}, {theirs};"));
                    }
                }
            }
            k.label(&skip)?;
            if sender {
                k.line("bar.sync 0;");
            }
        }
        distance /= 2;
    }
    Ok(())
}

/// The program of so many tokens over a turned matrix of `columns`. Arguments: the copy, `[tokens, columns]` in FP32,
/// `[tokens, rows]` in FP32, both at multiples of 16 bytes, and the rows.
/// # Errors
/// A width or a number of tokens outside the contract, or invalid PTX.
pub(crate) fn q8_columns(
    target: Target,
    columns: u32,
    tokens: u32,
) -> Result<PtxKernel, EmitError> {
    if !q8_turns(columns, TILE) || !(1..=MOST_TOKENS).contains(&tokens) {
        return Err(EmitError::BadOperand("Nano turned Q8_0 product"));
    }
    let room = room(columns, tokens);
    let mut builder = KernelBuilder::new(target, &format!("nano_q8_columns_{columns}_{tokens}"))?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    k.shared(room.all.next_multiple_of(16), 0);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let bank = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let [lane, warp, thread, third, smem, tile, part, lists] = regs(k, RegClass::B32);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {third}, %ctaid.x;"));
    k.line(format!("mov.u32 {smem}, smem;"));
    k.line(format!("div.u32 {tile}, {third}, {};", TILE / ROWS));
    k.line(format!("rem.u32 {part}, {third}, {};", TILE / ROWS));
    k.line(format!(
        "mad.wide.u32 {bank}, {tile}, {}, {bank};",
        tile_bytes(columns)
    ));
    let [codes, scales] = regs(k, RegClass::B64);
    let of_lane = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {of_lane}, {part}, 32, {lane};"));
    k.line(format!("mad.wide.u32 {codes}, {of_lane}, {OWN}, {bank};"));
    k.line(format!("add.u64 {scales}, {bank}, {};", columns * TILE));
    k.line(format!(
        "mad.wide.u32 {scales}, {of_lane}, {}, {scales};",
        2 * OWN
    ));
    let xs = (0..tokens).map(|token| {
        let x = k.reg(RegClass::B64);
        k.line(format!("add.u64 {x}, {input}, {};", 4 * columns * token));
        x
    });
    let xs: Vec<Reg> = xs.collect();
    list(k, (columns, &room), &xs, [lane, warp, thread, smem]);
    k.line(format!(
        "mad.lo.u32 {lists}, {warp}, {}, {smem};",
        room.list
    ));
    k.line(format!("add.u32 {lists}, {lists}, {};", room.lists));
    let own = Lane {
        codes,
        scales,
        xs,
        lists,
    };
    let total = chain(k, &own, &room, 0)?;
    let other = chain(k, &own, &room, 1)?;
    for (to, from) in total.iter().flatten().zip(other.iter().flatten()) {
        k.line(format!("add.rn.f32 {to}, {to}, {from};"));
    }
    meet(k, &total, tokens, [lane, warp, smem])?;
    let p = k.reg(RegClass::Pred);
    k.line(format!("setp.ne.u32 {p}, {warp}, 0;"));
    k.line(format!("@{p} ret;"));
    let to = k.ld_param("out")?;
    let height = k.ld_param("rows")?;
    let row = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {row}, {third}, 32, {lane};"));
    k.line(format!("mul.lo.u32 {row}, {row}, {OWN};"));
    for four in &total {
        let [a, b, c, d] = four;
        let at = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {at}, {row}, 4, {to};"));
        k.line(format!("st.global.v4.f32 [{at}], {{{a}, {b}, {c}, {d}}};"));
        k.line(format!("add.u32 {row}, {row}, {height};"));
    }
    k.line("ret;");
    builder.finish()
}

#[cfg(test)]
#[path = "q8_columns/tests.rs"]
mod tests;
