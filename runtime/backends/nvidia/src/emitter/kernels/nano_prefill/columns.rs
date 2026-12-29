// =============================================================================
// File: columns.rs
// Description: The exact tile of a turned MXFP4 bank: read the columns that a token of the tile has a value for.
// Example: let kernel = column_tiles(target, 4096)?;
// =============================================================================

//! The activation behind the up projections leaves most values zero, and a zero adds nothing to a sum. A turned bank keeps
//! the codes of a column in lines of their own, so this program asks for the lines of the columns that are not zero in
//! every token of its tile and leaves the others in memory.
//!
//! **Numerics.** The bits of `experts`: 32 column sums a row and token in ascending order, one FP32 FMA a product, then the
//! distances 16, 8, 4, 2 and 1. A product with a zero is a zero, since a turned bank holds no scale that makes a weight
//! infinite or no number, and it changes no sum but the sign of a zero. A finished sum adds a positive zero, so that sign is
//! the same whatever rows share the tile. An activation that is no number is not zero, so its column is read.
//!
//! **Work.** A block sums a tile of 256 rows for up to four tokens. Warp `j` owns the columns `j` modulo sixteen, a lane eight
//! rows of them, and both chains of columns 32 apart among them. The lanes first mark the columns that are not zero in the
//! block's shared memory, then each warp lists its own, and only then it reads and multiplies them, four at once.

use super::experts::{MOST_TILES, Matrices, TILE, TILE_TOKENS};
use crate::emitter::{EmitError, KernelBuilder, PtxKernel, Reg, RegClass};
use crate::kernel::{ArgKind, LaunchConfig, Target};
use tenta_execution_artifact::{TURNED_LINE, TURNED_ROWS, turned_tile_bytes};

/// Rows that a block sums, and the blocks of a turned tile.
/// 128 rows per block gives 6 row blocks per expert (60..180 CTAs across 48 SMs),
/// halves shared scale memory to 16 KB, and halves per-lane accumulators to 4 rows.
const ROWS_A_BLOCK: u32 = 128;
const OWN_ROWS: usize = (ROWS_A_BLOCK / 32) as usize;
const PARTS: u32 = TURNED_ROWS as u32 / ROWS_A_BLOCK;
const _: () = assert!(PARTS * ROWS_A_BLOCK == TURNED_ROWS as u32 && OWN_ROWS == 4);
/// Bytes from a column of the bank to the next.
const LINE: u32 = TURNED_LINE as u32;
/// Warps of a block. Sixteen take a sixth less time than eight for a lone row, and less for any other pass.
const WARPS: u32 = 16;
const THREADS: u32 = 32 * WARPS;
/// Column sums of a row.
const CHAINS: u32 = 32;
/// Columns that a warp reads before it multiplies the first of them.
const BATCH: u32 = 4;
const TOKENS: u32 = TILE_TOKENS as u32;

/// The place of the block's parts in shared memory: the scales, the marks of the columns and the warps' lists.
struct Room {
    marks: u32,
    lists: u32,
    /// Bytes of a warp's list of one chain.
    list: u32,
    all: u32,
}

const fn room(columns: u32) -> Room {
    let marks = columns / 32 * ROWS_A_BLOCK;
    let lists = marks + columns / 8;
    // the count and the columns
    let list = 2 * (columns / CHAINS + 1);
    Room {
        marks,
        lists,
        list,
        all: lists + CHAINS * list,
    }
}

/// The launch of `tiles` tiles over a bank of `bytes` that holds turned matrices, and the bytes of one of them.
pub(super) fn column_grid(from: Matrices, tiles: usize) -> Option<(usize, LaunchConfig)> {
    let Matrices {
        ggml,
        columns,
        rows,
        bytes,
    } = from;
    let matrix = turned_tile_bytes(columns as usize) * (rows / (PARTS * ROWS_A_BLOCK)) as usize;
    (ggml == 39
        && widths(columns)
        && rows > 0
        && rows.is_multiple_of(PARTS * ROWS_A_BLOCK)
        && (1..=MOST_TILES).contains(&tiles)
        && u32::try_from(bytes).is_ok()
        && (bytes as usize).is_multiple_of(matrix))
    .then_some((
        matrix,
        LaunchConfig {
            grid: [rows / ROWS_A_BLOCK, tiles as u32, 1],
            block: [32, WARPS, 1],
            dynamic_shared_bytes: 0,
        },
    ))
}

/// Whether the program has matrices of `columns`: a list names a column in sixteen bits, and the lanes share the marks out.
const fn widths(columns: u32) -> bool {
    columns > 0 && columns <= 1 << 16 && columns.is_multiple_of(4096)
}

fn regs<const N: usize>(k: &mut KernelBuilder, class: RegClass) -> [Reg; N] {
    [0; N].map(|_| k.reg(class))
}

/// What a lane knows of its place while it sums.
struct Lane {
    /// The lane's word of the tile's column zero, and the activations of each token.
    codes: Reg,
    xs: Vec<Reg>,
    /// Its rows' first scale in shared memory, and the warp's lists.
    scales: Reg,
    lists: Reg,
}

/// The magnitudes of the low four E2M1 nibbles in `word` (two bytes = four rows) scaled by the
/// four E8M0 scale bytes packed in `scales`.
fn weights(k: &mut KernelBuilder, word: Reg, scales: Reg) -> Vec<Reg> {
    super::experts::top_halves(k, word)
        .into_iter()
        .take(OWN_ROWS)
        .zip(0_u32..)
        .map(|(top, i)| {
            let [bits] = regs(k, RegClass::B32);
            let [scale, weight] = regs(k, RegClass::F32);
            k.line(format!("bfe.u32 {bits}, {scales}, {}, 8;", 8 * i));
            k.line(format!("shl.b32 {bits}, {bits}, 23;"));
            // zero is the subnormal 2^-127
            k.line(format!("max.u32 {bits}, {bits}, 0x00400000;"));
            k.line(format!("mov.b32 {scale}, {bits};"));
            k.line(format!("mov.b32 {weight}, {top};"));
            k.line(format!("mul.rn.f32 {weight}, {weight}, {scale};"));
            weight
        })
        .collect()
}

/// Sum the warp's columns of chain `step` warps behind its first into sums from zero.
fn chain(
    k: &mut KernelBuilder,
    lane: &Lane,
    room: &Room,
    (step, name): (u32, &str),
) -> Result<Vec<Vec<Reg>>, EmitError> {
    let sums: Vec<Vec<Reg>> = lane
        .xs
        .iter()
        .map(|_| (0..OWN_ROWS).map(|_| k.reg(RegClass::F32)).collect())
        .collect();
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
    k.line(format!("@{p} bra.uni done_{name};"));
    k.line(format!("mov.u32 {i}, 0;"));
    k.label(&format!("sum_{name}"))?;
    k.line(".pragma \"nounroll\";");
    let batch: Vec<_> = (0..BATCH)
        .map(|u| {
            let own = k.reg(RegClass::Pred);
            let [column, word, scale_word, tmp] = regs(k, RegClass::B32);
            let from = k.reg(RegClass::B64);
            k.line(format!("add.u32 {tmp}, {i}, {u};"));
            k.line(format!("setp.lt.u32 {own}, {tmp}, {count};"));
            k.line(format!("mov.u32 {column}, 0;"));
            k.line(format!("mov.u32 {word}, 0;"));
            k.line(format!(
                "@{own} ld.shared.u16 {column}, [{at}+{}];",
                2 * (u + 1)
            ));
            k.line(format!(
                "mad.wide.u32 {from}, {column}, {LINE}, {};",
                lane.codes
            ));
            k.line(format!("@{own} ld.global.u16 {word}, [{from}];"));
            let xs: Vec<Reg> = lane
                .xs
                .iter()
                .map(|x| {
                    let value = k.reg(RegClass::F32);
                    k.line(format!("mov.b32 {value}, 0f00000000;"));
                    k.line(format!("mad.wide.u32 {from}, {column}, 4, {x};"));
                    k.line(format!("@{own} ld.global.f32 {value}, [{from}];"));
                    value
                })
                .collect();
            k.line(format!("shr.u32 {tmp}, {column}, 5;"));
            k.line(format!(
                "mad.lo.u32 {tmp}, {tmp}, {ROWS_A_BLOCK}, {};",
                lane.scales
            ));
            k.line(format!("ld.shared.b32 {scale_word}, [{tmp}];"));
            (word, scale_word, xs)
        })
        .collect();
    for (word, scales, xs) in batch {
        let weights = weights(k, word, scales);
        for (x, sums) in xs.iter().zip(&sums) {
            for (weight, sum) in weights.iter().zip(sums) {
                k.line(format!("fma.rn.f32 {sum}, {x}, {weight}, {sum};"));
            }
        }
    }
    k.line(format!("add.u32 {i}, {i}, {BATCH};"));
    k.line(format!("add.u32 {at}, {at}, {};", 2 * BATCH));
    k.line(format!("setp.lt.u32 {p}, {i}, {count};"));
    k.line(format!("@{p} bra.uni sum_{name};"));
    k.label(&format!("done_{name}"))?;
    Ok(sums)
}

fn add(k: &mut KernelBuilder, to: &[Vec<Reg>], from: &[Vec<Reg>]) {
    for (to, from) in to.iter().flatten().zip(from.iter().flatten()) {
        k.line(format!("add.rn.f32 {to}, {to}, {from};"));
    }
}

/// The program over a turned bank of matrices of `columns`, for the descriptors of `experts`.
/// # Errors
/// A width outside the contract, or invalid PTX.
#[allow(clippy::too_many_lines)]
pub fn column_tiles(target: Target, columns: u32) -> Result<PtxKernel, EmitError> {
    if !widths(columns) {
        return Err(EmitError::BadOperand("Nano column tile"));
    }
    let room = room(columns);
    let mut builder = KernelBuilder::new(target, &format!("nano_columns_{columns}"))?;
    let k = &mut builder;
    k.exact_block([32, WARPS, 1])?;
    k.shared(room.all.next_multiple_of(16), 0);
    for name in ["weights", "input", "out"] {
        k.param(name, ArgKind::Ptr)?;
    }
    k.param("rows", ArgKind::U32)?;
    let bank = k.ld_param("weights")?;
    let input = k.ld_param("input")?;
    let [lane, warp, thread, third, tile, tmp, smem] = regs(k, RegClass::B32);
    let [offset, tokens, line, zero] = regs(k, RegClass::B32);
    let p = k.reg(RegClass::Pred);
    let [descriptor, from] = regs(k, RegClass::B64);
    k.line(format!("mov.u32 {lane}, %tid.x;"));
    k.line(format!("mov.u32 {warp}, %tid.y;"));
    k.line(format!("mad.lo.u32 {thread}, {warp}, 32, {lane};"));
    k.line(format!("mov.u32 {third}, %ctaid.x;"));
    k.line(format!("mov.u32 {tile}, %ctaid.y;"));
    k.line(format!("mov.u32 {smem}, smem;"));
    k.line(format!(
        "mad.wide.u32 {descriptor}, {tile}, {TILE}, {input};"
    ));
    k.line(format!(
        "ld.global.v4.b32 {{{offset}, {tokens}, {line}, {zero}}}, [{descriptor}];"
    ));
    k.line(format!("setp.eq.u32 {p}, {tokens}, 0;"));
    k.line(format!("@{p} ret;"));
    let places: [Reg; 4] = regs(k, RegClass::B32);
    k.line(format!(
        "ld.global.v4.b32 {{{}, {}, {}, {}}}, [{descriptor}+16];",
        places[0], places[1], places[2], places[3]
    ));
    k.line(format!("mad.wide.u32 {bank}, {offset}, 1, {bank};"));
    let [run, part] = regs(k, RegClass::B32);
    k.line(format!("div.u32 {run}, {third}, {PARTS};"));
    k.line(format!("rem.u32 {part}, {third}, {PARTS};"));
    k.line(format!(
        "mad.wide.u32 {bank}, {run}, {}, {bank};",
        turned_tile_bytes(columns as usize)
    ));
    let xs: Vec<Reg> = places
        .iter()
        .map(|place| {
            let x = k.reg(RegClass::B64);
            k.line(format!("mad.wide.u32 {x}, {place}, 1, {input};"));
            x
        })
        .collect();
    // the scales of the block's rows, whole
    k.line(format!(
        "shr.u32 {tmp}, {thread}, {};",
        (ROWS_A_BLOCK / 16).ilog2()
    ));
    k.line(format!(
        "mad.wide.u32 {from}, {tmp}, {}, {bank};",
        PARTS * ROWS_A_BLOCK
    ));
    k.line(format!(
        "mad.wide.u32 {from}, {part}, {ROWS_A_BLOCK}, {from};"
    ));
    k.line(format!(
        "and.b32 {tmp}, {thread}, {};",
        ROWS_A_BLOCK / 16 - 1
    ));
    k.line(format!("mad.wide.u32 {from}, {tmp}, 16, {from};"));
    k.line(format!("mad.lo.u32 {tmp}, {thread}, 16, {smem};"));
    for piece in 0..(room.marks / 16).div_ceil(THREADS) {
        let there = columns * LINE + PARTS * piece * THREADS * 16;
        k.line(format!(
            "cp.async.cg.shared.global [{tmp}+{}], [{from}+{there}], 16;",
            piece * THREADS * 16
        ));
    }
    k.line(format!(
        "mad.wide.u32 {bank}, {part}, {}, {bank};",
        ROWS_A_BLOCK / 2
    ));
    // a mark a column that is not zero in one of the tile's tokens
    let marked = columns / THREADS;
    if marked != 8 {
        return Err(EmitError::BadOperand("Nano column tile marks"));
    }
    let marks = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {marks}, 0;"));
    let bits: Vec<Reg> = (0..marked).map(|_| k.reg(RegClass::B32)).collect();
    for bit in &bits {
        k.line(format!("mov.u32 {bit}, 0;"));
    }
    for (x, token) in xs.iter().zip(0..) {
        let at = k.reg(RegClass::B64);
        k.line(format!("mad.wide.u32 {at}, {thread}, {}, {x};", 4 * marked));
        let own = k.reg(RegClass::Pred);
        k.line(format!("setp.gt.u32 {own}, {tokens}, {token};"));
        for (four, bits) in bits.as_chunks::<4>().0.iter().enumerate() {
            let words: [Reg; 4] = regs(k, RegClass::B32);
            for word in words {
                k.line(format!("mov.u32 {word}, 0;"));
            }
            k.line(format!(
                "@{own} ld.global.v4.b32 {{{}, {}, {}, {}}}, [{at}+{}];",
                words[0],
                words[1],
                words[2],
                words[3],
                16 * four
            ));
            for (word, bit) in words.iter().zip(bits) {
                k.line(format!("or.b32 {bit}, {bit}, {word};"));
            }
        }
    }
    for (bit, i) in bits.iter().zip(0..) {
        k.line(format!("and.b32 {bit}, {bit}, 0x7fffffff;"));
        k.line(format!("min.u32 {bit}, {bit}, 1;"));
        k.line(format!("mad.lo.u32 {marks}, {bit}, {}, {marks};", 1 << i));
    }
    k.line(format!("add.u32 {tmp}, {smem}, {thread};"));
    k.line(format!("st.shared.b8 [{tmp}+{}], {marks};", room.marks));
    k.line("bar.sync 0;");
    // The warp's columns are `warp + 16 (32 turn + lane)`, and every other lane's are of one chain.
    let chains = CHAINS / WARPS;
    let [list, below, byte, bit, own_chain] = regs(k, RegClass::B32);
    k.line(format!("mov.u32 {below}, %lanemask_lt;"));
    k.line(format!("shr.u32 {byte}, {warp}, 3;"));
    k.line(format!("mad.lo.u32 {byte}, {lane}, {}, {byte};", WARPS / 8));
    k.line(format!("add.u32 {byte}, {byte}, {smem};"));
    k.line(format!("and.b32 {bit}, {warp}, 7;"));
    k.line(format!("and.b32 {own_chain}, {lane}, {};", chains - 1));
    // the lanes of the lane's chain, and of them those below it
    let mates = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {mates}, 0x55555555;"));
    k.line(format!("shl.b32 {mates}, {mates}, {own_chain};"));
    k.line(format!("mad.lo.u32 {list}, {own_chain}, {WARPS}, {warp};"));
    k.line(format!("mad.lo.u32 {list}, {list}, {}, {smem};", room.list));
    k.line(format!("add.u32 {list}, {list}, {};", room.lists));
    let counted = k.reg(RegClass::B32);
    k.line(format!("mov.u32 {counted}, 0;"));
    let first = k.reg(RegClass::B32);
    k.line(format!("mad.lo.u32 {first}, {lane}, {WARPS}, {warp};"));
    for turn in 0..columns / THREADS {
        let live = k.reg(RegClass::Pred);
        let [mark, mask, place, column] = regs(k, RegClass::B32);
        k.line(format!(
            "ld.shared.u8 {mark}, [{byte}+{}];",
            room.marks + turn * THREADS / 8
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
    k.line(format!("setp.lt.u32 {p}, {lane}, {chains};"));
    k.line(format!("@{p} st.shared.b16 [{list}], {counted};"));
    k.line("cp.async.wait_all;");
    k.line("bar.sync 0;");

    let [scales, lists, four] = regs(k, RegClass::B32);
    k.line(format!("shl.b32 {four}, {lane}, 2;"));
    k.line(format!("add.u32 {scales}, {smem}, {four};"));
    k.line(format!(
        "mad.lo.u32 {lists}, {warp}, {}, {smem};",
        room.list
    ));
    k.line(format!("add.u32 {lists}, {lists}, {};", room.lists));
    let codes = k.reg(RegClass::B64);
    k.line(format!("mad.wide.u32 {codes}, {lane}, 2, {bank};"));
    let mut own = Lane {
        codes,
        xs,
        scales,
        lists,
    };
    let to = k.ld_param("out")?;
    let height = k.ld_param("rows")?;
    for count in 1..=TOKENS {
        if count < TOKENS {
            k.line(format!("setp.gt.u32 {p}, {tokens}, {count};"));
            k.line(format!("@{p} bra.uni more_{count};"));
        }
        let all = own.xs.clone();
        own.xs.truncate(count as usize);
        let named = |step: u32| format!("{count}_{step}");
        let total = chain(k, &own, &room, (0, &named(0)))?;
        let other = chain(k, &own, &room, (1, &named(16)))?;
        add(k, &total, &other);
        // the warps meet in the scales' place, which no lane reads any more
        let mut distance = WARPS / 2;
        while distance > 0 {
            k.line("bar.sync 0;");
            let bytes = 32 * 4 * OWN_ROWS as u32 * count;
            for (sender, name) in [(true, "send"), (false, "take")] {
                let skip = format!("{name}_{count}_{distance}");
                let [low, high] = if sender {
                    [distance, 2 * distance]
                } else {
                    [0, distance]
                };
                k.line(format!("sub.u32 {tmp}, {warp}, {low};"));
                k.line(format!("setp.ge.u32 {p}, {tmp}, {};", high - low));
                k.line(format!("@{p} bra.uni {skip};"));
                let at = k.reg(RegClass::B32);
                k.line(format!("mad.lo.u32 {at}, {tmp}, {bytes}, {smem};"));
                k.line(format!(
                    "mad.lo.u32 {at}, {lane}, {}, {at};",
                    4 * OWN_ROWS as u32 * count
                ));
                for (four, i) in total
                    .iter()
                    .flat_map(|sums| sums.as_chunks::<4>().0)
                    .zip(0..)
                {
                    if sender {
                        k.line(format!(
                            "st.shared.v4.f32 [{at}+{}], {{{}, {}, {}, {}}};",
                            16 * i,
                            four[0],
                            four[1],
                            four[2],
                            four[3]
                        ));
                    } else {
                        let theirs: [Reg; 4] = regs(k, RegClass::F32);
                        k.line(format!(
                            "ld.shared.v4.f32 {{{}, {}, {}, {}}}, [{at}+{}];",
                            theirs[0],
                            theirs[1],
                            theirs[2],
                            theirs[3],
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
        k.line(format!("setp.ne.u32 {p}, {warp}, 0;"));
        k.line(format!("@{p} ret;"));
        for (token, sums) in (0..).zip(&total) {
            let [row] = regs(k, RegClass::B32);
            let at = k.reg(RegClass::B64);
            k.line(format!("add.u32 {row}, {line}, {token};"));
            k.line(format!("mul.lo.u32 {row}, {row}, {height};"));
            k.line(format!("mad.lo.u32 {row}, {third}, {ROWS_A_BLOCK}, {row};"));
            k.line(format!("add.u32 {row}, {row}, {four};"));
            k.line(format!("mad.wide.u32 {at}, {row}, 4, {to};"));
            for sum in sums {
                k.line(format!("add.rn.f32 {sum}, {sum}, 0f00000000;"));
            }
            for (four, i) in sums.as_chunks::<4>().0.iter().zip(0..) {
                k.line(format!(
                    "st.global.v4.f32 [{at}+{}], {{{}, {}, {}, {}}};",
                    16 * i,
                    four[0],
                    four[1],
                    four[2],
                    four[3]
                ));
            }
        }
        k.line("ret;");
        if count < TOKENS {
            k.label(&format!("more_{count}"))?;
        }
        own.xs = all;
    }
    builder.finish()
}

#[cfg(test)]
#[path = "columns/tests.rs"]
mod tests;
