// =============================================================================
// File: nano_picked.rs
// Description: The up product of a step's experts over NemoChonk Nano's MXFP4 matrices on gfx1201's integer matrix unit: 32 matrix rows by up to 32 token rows a wave, the matrix rows read as one piece, the token rows found by the numbers of their picks.
// Example: kernel-forge nano-int16-mxfp4-picked backends/amd/asm/nano_int16_mxfp4_picked_gfx1201_v1.s
// =============================================================================

//! The definition is [`super::nano_int8`]'s of an activated product over codes of two bytes, and so are the bits: a wave takes
//! the blocks of its rows in their order by the same operations. What differs is how both sides come to it.
//!
//! **The matrix.** The 32 rows of a wave lie together, 408 bytes each. It loads them as one piece of [`NANO_PICKED_SEGMENT`]
//! bytes, sixteen a lane and load, and puts it into local memory as it is. There a lane of the matrix unit takes its eight
//! bytes of a block of its row, which begin at any byte: a load of whole words around them, and a shift that is the same for all
//! rows. By rows each load of a wave would touch a line of the cache a row, for a block of codes and for its scale.
//!
//! **The tokens.** Every row of the step has its codes once, in the tile and at the place of its own number. The slots of a
//! record's token tiles name the rows, sixteen a tile, and a lane loads the codes of the row its slot names. A slot without a row
//! loads nothing: an expert has two or three rows of a step in the middle, and the activation takes no value of the others.

use super::nano_int8::{TileOrder, WIDE_STEP_BYTES, dot_step, store_tiles, sums};
use super::nano_int8_codes::NanoStored;
use super::nano_product::ops;
use crate::asm::{LoadQueue, Source};

/// Blocks of a matrix row, the bytes of a block and of a row, and the rows of a wave.
const BLOCKS: usize = 24;
const PICKED_BLOCK: usize = 17;
const ROW: usize = BLOCKS * PICKED_BLOCK;
const PICKED_WAVE_ROWS: usize = 32;
/// Local memory of a wave: its rows as they are stored.
pub const NANO_PICKED_SEGMENT: usize = PICKED_WAVE_ROWS * ROW;
/// The blocks of a turn: as many as it takes until a block begins at the same byte of a word again.
const TURN: usize = 4;

/// Registers: the lane, its place in a piece of sixteen bytes a lane, and in its row in local memory the place of its codes and
/// that of its scales. Of each token tile the places of its codes and of its token's scale.
const LANE: u32 = 0;
const PIECE: u32 = 1;
const AT_SCALES: u32 = 2;
const PLACES: [[u32; 2]; 2] = [[3, 4], [5, 6]];
const START: u32 = 8;
/// The dots of the upper and of the lower bytes, where the sums of a third and a fourth token tile would lie.
const DOTS: [u32; 2] = [32, 40];
/// Of the two blocks at hand and of both row tiles: the words around a lane's codes, and its scale.
const STORED: u32 = 64;
/// The codes of both row tiles, four words each, and as many spare ones.
const CODES: u32 = 80;
const SPARE: u32 = 88;
/// The piece while it is on its way to local memory, and the codes and scales of the tokens of a turn, nine words a block.
const LOADED: u32 = 96;
const PIECES: usize = NANO_PICKED_SEGMENT.div_ceil(512);
const TOKENS: u32 = LOADED + 4 * PIECES as u32;
const TOKEN_WORDS: u32 = 9;

/// The scalars of the lanes whose slots name rows, by their codes and by their scales, a pair a token tile, and the same
/// for what the turn asks for: nothing in the last one.
const LIVE: [[u32; 2]; 2] = [[70, 71], [72, 73]];
const ASKING: [[u32; 2]; 2] = [[74, 75], [76, 77]];

const _: () = assert!(TOKENS + TURN as u32 * TOKEN_WORDS <= 256);
/// The second token tile's lie where the piece did, which is in local memory by then.
const fn tokens(tile: usize, block: usize) -> u32 {
    [TOKENS, LOADED][tile] + (block % TURN) as u32 * TOKEN_WORDS
}
const fn stored(block: usize, rows: usize) -> u32 {
    STORED + 4 * (2 * (block % 2) + rows) as u32
}

/// Asks for the codes and the scales of a block's tokens.
fn ask_tokens(
    out: &mut Source,
    queue: &mut LoadQueue,
    (tile, block): (usize, usize),
    of: [[u32; 2]; 2],
) {
    let to = tokens(tile, block);
    let [codes, scale] = PLACES[tile];
    let at = block * WIDE_STEP_BYTES;
    out.line(&format!("s_mov_b32 exec_lo, s{}", of[tile][0]));
    for half in 0..2 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{codes}, s[6:7] offset:{}",
            to + 4 * half,
            to + 4 * half + 3,
            at + 64 + 512 * half as usize
        ));
    }
    out.line(&format!("s_mov_b32 exec_lo, s{}", of[tile][1]));
    out.line(&format!(
        "global_load_dword v{}, v{scale}, s[6:7] offset:{at}",
        to + 8
    ));
    out.line("s_mov_b32 exec_lo, -1");
    queue.issue(&format!("t{tile}b{}", block % TURN), 3);
}

/// Asks local memory for the words around a lane's codes of a block, and for the scale, of both row tiles.
fn ask_rows(out: &mut Source, block: usize) {
    for rows in 0..2 {
        let (to, at) = (stored(block, rows), 16 * ROW * rows + PICKED_BLOCK * block);
        // the codes lie behind the scale, and where they begin with a word two hold them
        let (first, words) = ((at + 1) / 4 * 4, if (at + 1) % 4 == 0 { 2 } else { 3 });
        out.line(&format!(
            "ds_load_b{} v[{to}:{}], v{PIECE} offset:{first}",
            32 * words,
            to + words - 1
        ));
        out.line(&format!("ds_load_u8 v{}, v{AT_SCALES} offset:{at}", to + 3));
    }
}

/// The doubled values of a block's codes of both row tiles, side by side, and their scales: what
/// [`super::nano_int8_codes`]'s decoder makes of them.
fn decode(out: &mut Source, block: usize) {
    let shift = (PICKED_BLOCK * block + 1) % 4;
    let mut stages = vec![Vec::new(); 8];
    for rows in 0..2 {
        let (w, d, t) = (
            stored(block, rows),
            CODES + 4 * rows as u32,
            SPARE + 4 * rows as u32,
        );
        if shift > 0 {
            for (word, stage) in stages.iter_mut().take(2).enumerate() {
                stage.push(format!(
                    "v_alignbyte_b32 v{0}, v{1}, v{0}, {shift}",
                    w + word as u32,
                    w + word as u32 + 1
                ));
            }
        }
        stages[1].push(format!("v_subrev_nc_u32 v{0}, 128, v{0}", w + 3));
        stages[3].push(format!("v_ldexp_f32 v{0}, 1.0, v{0}", w + 3));
        for half in 0..2 {
            let (from, to) = (w + half, d + half);
            stages[2].push(format!("v_and_b32 v{to}, s61, v{from}"));
            stages[2].push(format!("v_lshrrev_b32 v{from}, 4, v{from}"));
            stages[3].push(format!("v_and_b32 v{}, s61, v{from}", to + 2));
        }
        for i in 0..4 {
            let (n, t) = (d + i, t + i);
            stages[4].push(format!("v_perm_b32 v{t}, s63, s64, v{n}"));
            stages[5].push(format!("v_xor_b32 v{n}, s62, v{n}"));
            stages[6].push(format!("v_perm_b32 v{n}, s65, s66, v{n}"));
            stages[7].push(format!("v_xor_b32 v{n}, v{n}, v{t}"));
        }
    }
    for line in stages.iter().flatten() {
        out.line(line);
    }
}

/// The dots of a block with a token tile, and what they add to the sums of its first `rows` tokens of each half.
fn multiply(out: &mut Source, (tile, block): (usize, usize), rows: u32) {
    let token = tokens(tile, block);
    for of in 0..2 {
        let codes = CODES + 4 * of;
        for (half, dots) in (0..2).zip(DOTS) {
            out.line(&dot_step(dots, token + 4 * half, codes, START));
            out.line(&dot_step(dots, token + 4 * half + 2, codes + 2, dots));
        }
        let pairs = |out: &mut Source, line: &dyn Fn(u32) -> String| {
            for e in (0..rows).step_by(2) {
                out.line(&format!("{} :: {}", line(e), line(e + 1)));
            }
        };
        let [upper, lower] = DOTS;
        for dots in DOTS {
            pairs(out, &|e| {
                format!("v_dual_subrev_f32 v{0}, s60, v{0}", dots + e)
            });
        }
        pairs(out, &|e| {
            format!("v_dual_fmac_f32 v{}, s58, v{}", lower + e, upper + e)
        });
        // a lane has the scale of one token of its half, and here takes that of the token the register is of
        for e in 0..rows {
            out.line(&format!(
                "v_mul_f32_dpp v{0}, v{1}, v{0} row_share:{e} row_mask:0xf bank_mask:0xf",
                lower + e,
                token + 8
            ));
        }
        let (sum, scale) = (sums(of, tile as u32), stored(block, of as usize) + 3);
        pairs(out, &|e| {
            format!("v_dual_fmac_f32 v{}, v{}, v{scale}", sum + e, lower + e)
        });
    }
}

/// All blocks of the rows by `tiles` token tiles, of whose halves the first `rows` tokens are looked at. The tokens of the
/// first tile's first turn are asked for already.
fn walk(out: &mut Source, queue: &LoadQueue, (tiles, rows): (usize, u32)) {
    let mut queue = queue.clone();
    // The loop counts on the order of its own asks. Those of the first tile stand in front of all of the second's, so where there
    // are two, all but the first are asked for again in that order; they come from the cache.
    for (block, tile) in (0..TURN).flat_map(|block| (0..tiles).map(move |tile| (block, tile))) {
        if tiles > 1 && (block, tile) != (0, 0) {
            ask_tokens(out, &mut queue, (tile, block), LIVE);
        }
    }
    for (tile, of) in (0..tiles).flat_map(|tile| (0..2).map(move |of| (tile, of))) {
        for e in (0..rows).step_by(2) {
            let sum = sums(of, tile as u32) + e;
            out.line(&format!(
                "v_dual_mov_b32 v{sum}, 0 :: v_dual_mov_b32 v{}, 0",
                sum + 1
            ));
        }
    }
    ask_rows(out, 0);
    let name = format!(".Lturn{tiles}x{rows}");
    out.line(&format!("s_mov_b32 s40, {}", BLOCKS / TURN));
    out.label(&name);
    out.comment("the last turn asks for no tokens of a next one");
    out.line("s_cmp_eq_u32 s40, 1");
    for (to, from) in ASKING.iter().zip(LIVE).take(tiles) {
        for (to, from) in to.iter().zip(from) {
            out.line(&format!("s_cselect_b32 s{to}, 0, s{from}"));
        }
    }
    let mut held = LoadQueue::default();
    for (block, tile) in (0..TURN).flat_map(|block| (0..tiles).map(move |tile| (block, tile))) {
        held.issue(&format!("t{tile}b{block}"), 3);
    }
    // what is in flight behind the first ask must be what the loop takes it for: its waits are counts of loads
    let mut aside = Source::new("", "");
    let [mut asked, mut meant] = [queue, held.clone()];
    for queue in [&mut asked, &mut meant] {
        queue.wait(&mut aside, "t0b0");
    }
    assert!(
        meant.ends(&asked),
        "the first turn's loads are in another order than the loop's"
    );
    let mut queue = held.clone();
    for block in 0..TURN {
        // the row a lane reads next is that of the next turn where the block is its last
        if block + 1 < TURN {
            ask_rows(out, block + 1);
        } else {
            for v in [PIECE, AT_SCALES] {
                out.line(&format!("v_add_nc_u32 v{v}, {}, v{v}", TURN * PICKED_BLOCK));
            }
            ask_rows(out, 0);
            for v in PLACES.iter().take(tiles).flatten() {
                out.line(&format!(
                    "v_add_nc_u32 v{v}, {}, v{v}",
                    TURN * WIDE_STEP_BYTES
                ));
            }
        }
        out.line("s_wait_dscnt 4");
        decode(out, block);
        for tile in 0..tiles {
            queue.wait(out, &format!("t{tile}b{block}"));
            multiply(out, (tile, block), rows);
            // the places have moved on where the block is the turn's last
            let next = if block + 1 < TURN {
                block + TURN
            } else {
                block
            };
            ask_tokens(out, &mut queue, (tile, next), ASKING);
        }
    }
    assert!(
        queue.ends(&held),
        "a turn leaves other loads in flight than it found"
    );
    out.line("s_sub_u32 s40, s40, 1");
    out.line("s_cmp_eq_u32 s40, 0");
    out.line(&format!("s_cbranch_scc0 {name}"));
}

/// Where the tokens of the first `tiles` token tiles lie, by the slots of the record, whose tiles begin at `s[20:21]`. A slot
/// names the row whose codes the lane loads, the lane `16 h + t` those of slot `t`. The scale it loads is that of slot
/// `8 h + t % 8`, a token of the half its sums are of.
fn placed(out: &mut Source, tile: usize) {
    let [codes, scale] = PLACES[tile];
    let by_codes = "v_and_b32 v7, 15, v0".to_string();
    let by_scale = "v_and_b32 v7, 7, v0
v_lshrrev_b32 v16, 4, v0
v_lshl_add_u32 v7, v16, 3, v7"
        .to_string();
    for (to, slot, live) in [
        (codes, by_codes, LIVE[tile][0]),
        (scale, by_scale, LIVE[tile][1]),
    ] {
        ops(out, &slot);
        ops(
            out,
            &format!(
                "v_add_nc_u32 v16, {}, v7
v_cmp_gt_u32 s{live}, s49, v16
v_lshlrev_b32 v7, 2, v7
s_mov_b32 exec_lo, s{live}
global_load_dword v{to}, v7, s[20:21] offset:{}
s_mov_b32 exec_lo, -1",
                16 * tile,
                64 * tile
            ),
        );
    }
}

/// The rows the slots name as the places of their codes and scales behind the first token tile.
fn found(out: &mut Source, tile: usize) {
    let [codes, scale] = PLACES[tile];
    for v in [codes, scale] {
        ops(
            out,
            &format!(
                "v_lshrrev_b32 v7, 4, v{v}
v_and_b32 v{v}, 15, v{v}
v_mul_u32_u24 v7, {}, v7",
                BLOCKS * WIDE_STEP_BYTES
            ),
        );
        if v == codes {
            ops(
                out,
                &format!(
                    "v_and_b32 v16, 16, v0
v_or_b32 v{v}, v{v}, v16
v_lshl_add_u32 v{v}, v{v}, 4, v7"
                ),
            );
        } else {
            out.line(&format!("v_lshl_add_u32 v{v}, v{v}, 2, v7"));
        }
    }
}

/// The scales are in lanes 0 to 7 and 16 to 23. Only a group of four with no down record can be omitted. `s14`
/// is the row count with a list, or 32 for unlisted records, which still write complete tiles.
pub(super) fn scale_lanes(out: &mut Source, tile: u32) {
    let first = 16 * tile;
    ops(
        out,
        &format!(
            "s_cmp_gt_u32 s14, {}
s_cselect_b32 s40, 0xff, 15
s_cmp_gt_u32 s14, {}
s_cselect_b32 s40, 0xf00ff, s40
s_cmp_gt_u32 s14, {}
s_cselect_b32 exec_lo, 0x00ff00ff, s40",
            first + 4,
            first + 8,
            first + 12
        ),
    );
}

/// Behind [`super::nano_int8`]'s permutation of neurons, each half wave has eight tokens. Store their codes in
/// groups of four, including the padding through the last group the down product reads.
pub(super) fn store_codes(out: &mut Source) {
    for tile in 0..2 {
        if tile == 1 {
            ops(
                out,
                "s_cmp_le_u32 s49, 16
s_cbranch_scc1 .Lnext
s_add_u32 s32, s32, s17
s_addc_u32 s33, s33, 0",
            );
        }
        for half in 0..2 {
            let first = 16 * tile + 4 * half;
            if half == 1 {
                out.line(&format!("s_cmp_le_u32 s14, {first}"));
                out.line(&format!("s_cbranch_scc1 .Lshort{tile}"));
            }
            out.line(&format!("s_cmp_gt_u32 s14, {}", first + 8));
            out.line("s_cselect_b32 s46, -1, 0xffff");
            out.line("s_mov_b32 exec_lo, s46");
            for (rt, place) in (0..2).zip([5, 13]) {
                for e in 4 * half..4 * half + 4 {
                    let v = sums(rt, tile) + e;
                    let at = 64 + 16 * e;
                    out.line(&format!("v_lshrrev_b32 v92, 8, v{v}"));
                    out.line(&format!(
                        "global_store_byte v{place}, v92, s[32:33] offset:{at}"
                    ));
                    out.line(&format!(
                        "global_store_byte v{place}, v{v}, s[32:33] offset:{}",
                        at + 512
                    ));
                }
            }
            out.line("s_mov_b32 exec_lo, -1");
        }
        out.label(&format!(".Lshort{tile}"));
    }
}

/// **The product.** Its arguments and its records are those of [`super::nano_int8`]'s activated ones, with these changes.
/// `0x20` holds the record stride of the grid and the number of records including empty ones.
/// `0x08` are the token tiles of the step's rows, each once, and `0x40` the slots of the token tiles that the records count, four
/// bytes each: the number of a row, or one that is not looked at. A matrix row has 24 blocks and lies right behind the one
/// before it.
fn product() -> String {
    let mut out = Source::new(
        "nano_int16_mxfp4_picked_gfx1201_v1.s",
        "MXFP4 rows, a wave's in one piece, by the Q16B32 token rows of a step that the slots of a record name, activated and stored as Q16B32 token tiles.",
    );
    out.comment("s26 the record, s27 its group of 32 matrix rows. Empty records form a suffix.");
    out.line("s_lshr_b32 s26, ttmp9, 7");
    out.line("s_and_b32 s27, ttmp9, 127");
    out.label(".Lmore");
    ops(
        &mut out,
        &format!(
            "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
s_load_dwordx2 s[20:21], s[0:1], 0x40
s_mov_b32 s60, 0x4b400000
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_lshl_b32 s28, s26, 5
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[44:51], s[10:11], 0x0
s_mul_i32 s28, s27, {NANO_PICKED_SEGMENT}
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s49, 0
s_cbranch_scc1 .Ldone
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, s45
s_add_u32 s4, s4, s28
s_addc_u32 s5, s5, 0
s_add_u32 s8, s8, s46
s_addc_u32 s9, s9, s47
s_lshl_b32 s28, s48, 6
s_add_u32 s20, s20, s28
s_addc_u32 s21, s21, 0
s_mov_b32 s58, 0x43800000
s_mov_b32 s59, 0x4b400080"
        ),
    );
    NanoStored::Mxfp4.constants(&mut out);
    for e in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s60", START + e));
    }
    placed(&mut out, 0);
    placed(&mut out, 1);
    out.comment("the wave's rows, whose last piece is half a one");
    out.line(&format!("v_lshlrev_b32 v{PIECE}, 4, v{LANE}"));
    let pieces = (0..PIECES).map(|i| (LOADED + 4 * i as u32, 512 * i));
    let half = NANO_PICKED_SEGMENT % 512 / 16;
    for (i, (v, at)) in pieces.clone().enumerate() {
        if i + 1 == PIECES {
            out.line(&format!("s_mov_b32 exec_lo, {:#x}", (1_u32 << half) - 1));
        }
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v{PIECE}, s[4:5] offset:{at}",
            v + 3
        ));
    }
    out.line("s_mov_b32 exec_lo, -1");
    let mut queue = LoadQueue::default();
    queue.issue("slots", 4);
    queue.issue("rows", PIECES);
    queue.wait(&mut out, "slots");
    found(&mut out, 0);
    found(&mut out, 1);
    for block in 0..TURN {
        ask_tokens(&mut out, &mut queue, (0, block), LIVE);
    }
    queue.wait(&mut out, "rows");
    for (i, (v, at)) in pieces.enumerate() {
        if i + 1 == PIECES {
            out.line(&format!("s_mov_b32 exec_lo, {:#x}", (1_u32 << half) - 1));
        }
        out.line(&format!(
            "ds_store_b128 v{PIECE}, v[{v}:{}] offset:{at}",
            v + 3
        ));
    }
    ops(
        &mut out,
        &format!(
            "s_mov_b32 exec_lo, -1
v_and_b32 v7, 15, v0
v_mul_u32_u24 v{AT_SCALES}, {ROW}, v7
v_lshrrev_b32 v7, 4, v0
v_lshl_add_u32 v{PIECE}, v7, 3, v{AT_SCALES}
s_wait_dscnt 0
s_cmp_le_u32 s49, 2
s_cbranch_scc1 .Lfew
s_cmp_le_u32 s49, 16
s_cbranch_scc1 .Lone"
        ),
    );
    walk(&mut out, &queue, (2, 8));
    out.line("s_branch .Lstore");
    out.label(".Lone");
    walk(&mut out, &queue, (1, 8));
    out.line("s_branch .Lstore");
    out.label(".Lfew");
    walk(&mut out, &queue, (1, 2));
    out.label(".Lstore");
    out.comment("the last turn's words land in registers the stores use");
    out.line("s_wait_dscnt 0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_cmp_eq_u64 s[18:19], 0");
    out.line("s_cselect_b32 s14, 32, s49");
    store_tiles(&mut out, 2, true, None, TileOrder::Picked);
    out.label(".Lnext");
    out.line("s_add_u32 s26, s26, s12");
    out.line("s_cmp_lt_u32 s26, s13");
    out.line("s_cbranch_scc1 .Lmore");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// The source of the product by its name, and its file.
pub fn source(name: &str) -> Option<(String, &'static str)> {
    (name == "nano-int16-mxfp4-picked").then(|| (product(), "nano_int16_mxfp4_picked_gfx1201_v1.s"))
}
