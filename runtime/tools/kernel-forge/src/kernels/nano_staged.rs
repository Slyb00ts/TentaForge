// =============================================================================
// File: nano_staged.rs
// Description: NemoChonk Nano's prompt products over `Q8_0` and MXFP4 matrices on gfx1201's integer matrix unit: 128 matrix rows by up to 64 token rows a workgroup, whose four waves share the token codes in local memory.
// Example: kernel-forge nano-int8-q8 backends/amd/asm/nano_int8_q8_gfx1201_v1.s
// =============================================================================

//! **The definition.** A row of activations has one scale `D` for every [`SCALE_COLUMNS`] columns, `m / 127`, and the codes
//! `rne(x · (127 / m))`. A product of a matrix row and a token row starts at `+0.0` and takes the spans in ascending
//! order. **`Q8_0`.** Of a span's four blocks of 32 columns, whose scales in the matrix row are `w0 .. w3` and whose integer dots are
//! `I0 .. I3`, with `M = 1.5 · 2^23`:
//!
//! `s = (M + I0) · w0`, then `s = fma(M + Ib, wb, s)` for the three behind it, `c = ((w0 + w1) + w2) + w3`,
//! `s = fma(c, -M, s)` and `acc = fma(s, D, acc)`.
//!
//! `M + I` is what the matrix unit leaves when it starts from the bits of `M` and the words are read as floats
//! (`|I| < 2^22`), so a block costs one operation an answer and no conversion. What the roundings of `s` lose is a few times
//! `w`, where the codes of a span lose about a hundred times that.
//!
//! **MXFP4.** The scales of a span's blocks are the powers of two `2^(e0 - 127) .. 2^(e3 - 127)`, and twice a value is one of
//! `0, 1, 2, 3, 4, 6, 8, 12` or its negative. With `E = max(e0 .. e3) - 3` block `b` has the codes `c · 2^(eb - E)`, at most
//! 96 in size, so the span is **one** integer sum `I` of all its columns, and `acc = fma(f32(I) · D, 2^(E - 128), acc)`. A
//! block more than eight times finer than its span's coarsest one has a shift `k = E - eb` the other way: its codes are
//! `sign(c) · ((|c| + 2^(k-1)) >> k)`. That loses at most a sixteenth of the coarsest block's own step. Mistral's release has
//! no such block in 2.7 million sampled spans of its up matrices and six in as many of the down ones.
//!
//! No value reads another row or token, so a result's bits do
//! not depend on the tile or the wave it was computed in.
//!
//! **By columns.** The experts' down matrices lie by their columns ([`super::nano_live`]), and a prompt reads all of them: of a
//! record of 64 tokens nearly every neuron is live in one or another. A wave's two row tiles are the two digits of one byte of
//! a column, so it loads eight bytes a lane and step where a row's codes are one load, and the rest is the same.
//!
//! **The sharing.** By itself a wave of 32 matrix rows would read every token code from the cache for itself. Here each of
//! the four waves loads one of the token tiles of the next span and puts it into local memory, where the others read it.
//! There are two spans in it: one is read while the next one is written, and a barrier lies between two spans. Radiance
//! shares its token codes the same way (`libr4d/r4d_gemm_8a8_prefill.h` at 45bdf760b); its layout, its scales and its order
//! of sums are others.

use super::nano_int8::{STEP_BYTES, TileOrder, store_rows, store_tiles, sums};
use super::nano_int8_codes::{NanoStored, nibbles, shifted_books};
use super::nano_live::{BLOCK, COLUMN, NANO_LIVE_SCALES, ROWS};
use super::nano_product::ops;
use crate::asm::Source;

/// Columns under one scale of the activations, and the blocks of the matrix's scales in it.
pub const SCALE_COLUMNS: usize = 128;
const BLOCKS: usize = SCALE_COLUMNS / 32;
/// Token tiles and matrix row tiles of a wave, and the waves of a workgroup.
const TOKEN_TILES: usize = 4;
const ROW_TILES: usize = 2;
pub(super) const WAVES: usize = 4;
pub const NANO_STAGED_THREADS: usize = 32 * WAVES;
/// Bytes of a token tile's codes of a block in local memory.
const CODES: usize = 512;
/// Local memory: of two spans the codes and the scales of each token tile.
const TILE_BYTES: usize = BLOCKS * CODES + 64;
const SET: usize = TOKEN_TILES * TILE_BYTES;
pub const NANO_STAGED_SEGMENT: usize = 2 * SET;
/// Local memory of an activated product of another type: the largest value of each token in each wave. Of a type that is
/// looked up it lies behind the table.
pub const NANO_LARGEST_SEGMENT: usize = TOKEN_TILES * WAVES * 128;

/// Registers: the lane, its places in the matrix, in a token tile and in local memory.
const AT_CODES: usize = 1;
const AT_SCALES: usize = 2;
const AT_TOKENS: usize = 3;
const AT_FACTOR: usize = 4;
const TO: usize = 5;
const HALF: usize = 6;
const START: usize = 8;
/// The answers lie at 16 to 79, where the stores look for them.
const DOTS: usize = 80;
const PARTS: usize = 96;
const TOKENS: usize = 112;
const FACTORS: usize = 144;
const WEIGHTS: usize = 152;
const RAW: usize = 216;
const SCALES: usize = 220;
const TOTALS: usize = 228;
const OWN: usize = 232;
const OWN_FACTOR: usize = 248;
/// The place of the lane's half of the scales in local memory.
const FACTORS_AT: usize = 249;

const MAGIC: &str = "0x4b400000";
const BACK: &str = "0xcb400000";

/// Of MXFP4: the codes of the span at hand lie where `Q8_0`'s first set does, and behind them two sets of what is loaded,
/// of each block two words and its scale. The scales of the span's rows, a lane's books, and the codes they are looked up by.
const LOADED: usize = WEIGHTS + 32;
const UNITS: usize = PARTS;
const BOOKS: usize = PARTS + 2;
const PLACES: usize = PARTS + 6;
/// The scalars of the books: of each word what the shift multiplies, and what is added.
const BOOKED: usize = 64;
const fn loaded(set: usize, rows: usize, block: usize) -> usize {
    LOADED + 3 * (BLOCKS * (ROW_TILES * set + rows) + block)
}
/// Of a matrix by its columns there is one set: eight words a block, each with a byte of two columns, then the scales.
const fn columns(block: usize) -> usize {
    LOADED + 8 * block
}
const COLUMN_SCALES: usize = LOADED + 8 * BLOCKS;
/// The scalar that says which bytes of two such words four columns are.
const FOUR: &str = "s72";
/// The loads that the counter of them holds.
const MOST_LOADS: usize = 63;

/// How a matrix lies.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum StoredLines {
    Rows,
    /// MXFP4 alone.
    Columns,
}

const fn weights(set: usize, rows: usize, block: usize) -> usize {
    WEIGHTS + 4 * (BLOCKS * (ROW_TILES * set + rows) + block)
}
const fn scale(rows: usize, block: usize) -> usize {
    SCALES + BLOCKS * rows + block
}
const fn tokens(tile: usize, block: usize) -> usize {
    TOKENS + 4 * (BLOCKS * (tile % 2) + block)
}
const fn local(set: usize, tile: usize) -> usize {
    set * SET + tile * TILE_BYTES
}

/// An instruction for eight registers, two at a time.
fn pairs(out: &mut Source, line: &dyn Fn(usize) -> String) {
    for at in (0..8).step_by(2) {
        out.line(&format!("{} :: {}", line(at), line(at + 1)));
    }
}

/// Asks for what the wave loads of a span: its token tile, and its rows' codes and scales into the set `set`. The span
/// lies `ahead` spans behind the registers' places.
fn ask(out: &mut Source, (stored, lines): (NanoStored, StoredLines), set: usize, ahead: usize) {
    let bytes = stored.stored().0;
    for block in 0..BLOCKS {
        let v = OWN + 4 * block;
        out.line(&format!(
            "global_load_dwordx4 v[{v}:{}], v{AT_TOKENS}, s[32:33] offset:{}",
            v + 3,
            (ahead * BLOCKS + block) * STEP_BYTES + 64
        ));
    }
    out.line(&format!(
        "global_load_dword v{OWN_FACTOR}, v{AT_FACTOR}, s[32:33] offset:{}",
        ahead * BLOCKS * STEP_BYTES
    ));
    if lines == StoredLines::Columns {
        for block in 0..BLOCKS {
            out.line(&format!(
                "global_load_u16 v{}, v{AT_SCALES}, s[28:29] offset:{}",
                COLUMN_SCALES + block,
                (ahead * BLOCKS + block) * ROWS
            ));
        }
        for (block, half, j) in
            (0..BLOCKS).flat_map(|b| (0..2).flat_map(move |h| (0..8).map(move |j| (b, h, j))))
        {
            out.line(&format!(
                "global_load_d16_{}u8 v{}, v{AT_CODES}, s[4:5] offset:{}",
                ["", "hi_"][j % 2],
                columns(block) + 4 * half + j / 2,
                (ahead * BLOCKS + block) * BLOCK + (16 * half + j) * COLUMN
            ));
        }
        return;
    }
    for rows in 0..ROW_TILES {
        let base = 4 + 24 * rows;
        for block in 0..BLOCKS {
            let at = (ahead * BLOCKS + block) * bytes;
            if stored == NanoStored::Mxfp4 {
                let v = loaded(set, rows, block);
                let from = format!("s[{base}:{}] offset", base + 1);
                out.line(&format!(
                    "global_load_dwordx2 v[{v}:{}], v{AT_CODES}, {from}:{}",
                    v + 1,
                    at + 1
                ));
                out.line(&format!(
                    "global_load_u8 v{}, v{AT_SCALES}, {from}:{at}",
                    v + 2
                ));
                continue;
            }
            let v = weights(set, rows, block);
            out.line(&format!(
                "global_load_dwordx4 v[{v}:{}], v{AT_CODES}, s[{base}:{}] offset:{}",
                v + 3,
                base + 1,
                at + 2
            ));
            out.line(&format!(
                "global_load_d16_{}b16 v{}, v{AT_SCALES}, s[{base}:{}] offset:{at}",
                ["", "hi_"][block % 2],
                RAW + 2 * rows + block / 2,
                base + 1
            ));
        }
    }
}

/// Loads in flight behind the wave's token tile when a span was asked for. By columns they are more than the counter holds,
/// and then the token tile has landed when the last of them was asked for.
const fn behind(lines: StoredLines) -> usize {
    match lines {
        StoredLines::Rows => 2 * ROW_TILES * BLOCKS,
        StoredLines::Columns => MOST_LOADS,
    }
}
const _: () = assert!(17 * BLOCKS > MOST_LOADS);

/// Puts the wave's token tile of the next span into the set `set` of local memory, and waits for the other waves. A tile's
/// lane has the columns `8 h ..` and `16 + 8 h ..` of a block, as its row of an MXFP4 matrix does. Of a `Q8_0` row it has
/// sixteen that lie together, and then they lie so in local memory.
fn shared(out: &mut Source, (stored, lines): (NanoStored, StoredLines), set: usize) {
    out.line(&format!("s_wait_loadcnt {}", behind(lines)));
    for block in 0..BLOCKS {
        if stored == NanoStored::Mxfp4 {
            let v = OWN + 4 * block;
            out.line(&format!(
                "ds_store_b128 v{TO}, v[{v}:{}] offset:{}",
                v + 3,
                set * SET + block * CODES
            ));
            continue;
        }
        for part in 0..2 {
            let v = OWN + 4 * block + 2 * part;
            out.line(&format!(
                "ds_store_b64 v{TO}, v[{v}:{}] offset:{}",
                v + 1,
                set * SET + block * CODES + 256 * part
            ));
        }
    }
    ops(
        out,
        &format!(
            "ds_store_b32 v7, v{OWN_FACTOR} offset:{}
s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1",
            set * SET + BLOCKS * CODES
        ),
    );
}

/// Asks for a token tile's codes, and for the scales of its half of the tokens.
fn ask_codes(out: &mut Source, set: usize, tile: usize) {
    for block in 0..BLOCKS {
        let v = tokens(tile, block);
        out.line(&format!(
            "ds_load_b128 v[{v}:{}], v{HALF} offset:{}",
            v + 3,
            local(set, tile) + block * CODES
        ));
    }
}
fn ask_factors(out: &mut Source, set: usize, tile: usize) {
    for quad in 0..2 {
        let v = FACTORS + 4 * quad;
        out.line(&format!(
            "ds_load_b128 v[{v}:{}], v{} offset:{}",
            v + 3,
            FACTORS_AT,
            local(set, tile) + BLOCKS * CODES + 16 * quad
        ));
    }
}

/// MXFP4: the codes of the span at hand under one scale for each row, out of the set `set` of what was loaded. A lane's shift
/// of a block goes into the books its codes are looked up in. What a block needs that is shifted the other way is put
/// into `aside`, to stand behind the program: `s_cbranch_scc1` goes there.
fn decoded(out: &mut Source, aside: &mut Vec<Source>, lines: StoredLines, set: usize) {
    let back = shifted_books().1;
    let scale = |rows: usize, block: usize| match lines {
        StoredLines::Rows => loaded(set, rows, block) + 2,
        StoredLines::Columns => COLUMN_SCALES + BLOCKS * rows + block,
    };
    if lines == StoredLines::Columns {
        for block in 0..BLOCKS {
            let [first, second] = [0, 1].map(|rows| scale(rows, block));
            out.line(&format!("v_lshrrev_b32 v{second}, 8, v{first}"));
            out.line(&format!("v_and_b32 v{first}, 0xff, v{first}"));
        }
        for block in 0..BLOCKS {
            columned(out, block);
        }
    }
    for rows in 0..ROW_TILES {
        let (unit, e) = (UNITS + rows, |block| scale(rows, block));
        ops(
            out,
            &format!(
                "v_max3_u32 v{unit}, v{}, v{}, v{}
v_max_u32 v{unit}, v{unit}, v{}
v_subrev_nc_u32 v{unit}, 3, v{unit}",
                e(0),
                e(1),
                e(2),
                e(3)
            ),
        );
        for block in 0..BLOCKS {
            out.line(&format!("v_sub_nc_u32 v{0}, v{0}, v{unit}", e(block)));
        }
        out.line(&format!("v_subrev_nc_u32 v{unit}, 128, v{unit}"));
        out.line(&format!("v_ldexp_f32 v{unit}, 1.0, v{unit}"));
    }
    let e: Vec<usize> = (0..ROW_TILES)
        .flat_map(|rows| (0..BLOCKS).map(move |block| scale(rows, block)))
        .collect();
    ops(
        out,
        &format!(
            "v_or3_b32 v{PLACES}, v{}, v{}, v{}
v_or3_b32 v{PLACES}, v{PLACES}, v{}, v{}
v_or3_b32 v{PLACES}, v{PLACES}, v{}, v{}
v_or_b32 v{PLACES}, v{PLACES}, v{}
v_cmp_gt_i32 vcc_lo, 0, v{PLACES}
s_cmp_lg_u32 vcc_lo, 0",
            e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7]
        ),
    );
    for rows in 0..ROW_TILES {
        for block in 0..BLOCKS {
            let (shift, codes) = (scale(rows, block), weights(0, rows, block));
            for word in 0..4 {
                out.line(&format!(
                    "v_lshl_add_u32 v{}, s{}, v{}, s{}",
                    BOOKS + word,
                    BOOKED + 2 * word,
                    shift,
                    BOOKED + 2 * word + 1
                ));
            }
            let name = format!("{set}x{rows}x{block}");
            out.line(&format!("s_cbranch_scc1 .Lfine{name}"));
            out.label(&format!(".Lback{name}"));
            let mut fine = Source::deferred();
            fine.label(&format!(".Lfine{name}"));
            for (k, words) in back.iter().enumerate() {
                // the last books are those of every shift from there on
                let test = if k + 1 < back.len() { "ne" } else { "lt" };
                fine.line(&format!(
                    "v_cmp_{test}_i32 vcc_lo, {}, v{}",
                    -1 - k as i32,
                    shift
                ));
                for (word, value) in words.iter().enumerate() {
                    fine.line(&format!(
                        "v_cndmask_b32 v{0}, {value:#x}, v{0}, vcc_lo",
                        BOOKS + word
                    ));
                }
            }
            fine.line(&format!("s_branch .Lback{name}"));
            aside.push(fine);
            if lines == StoredLines::Rows {
                nibbles(out, loaded(set, rows, block) as u32, codes as u32, true);
            }
            let [first, second] = [BOOKS, BOOKS + 2];
            for word in 0..4 {
                out.line(&format!(
                    "v_perm_b32 v{}, v{}, v{first}, v{}",
                    PLACES + word,
                    first + 1,
                    codes + word
                ));
            }
            for word in 0..4 {
                out.line(&format!("v_xor_b32 v{0}, s62, v{0}", codes + word));
            }
            for word in 0..4 {
                out.line(&format!(
                    "v_perm_b32 v{0}, v{1}, v{second}, v{0}",
                    codes + word,
                    second + 1
                ));
            }
            for word in 0..4 {
                out.line(&format!(
                    "v_xor_b32 v{0}, v{0}, v{1}",
                    codes + word,
                    PLACES + word
                ));
            }
        }
    }
}

/// The digits of a block of columns, four columns a word, as a row's codes come out of [`nibbles`]: the lower ones are the
/// first row tile's.
fn columned(out: &mut Source, block: usize) {
    let from = columns(block);
    let words = |out: &mut Source, line: &dyn Fn(usize) -> String| {
        (0..4).for_each(|word| out.line(&line(word)));
    };
    words(out, &|word| {
        let [to, low] = [from + word, from + 2 * word];
        format!("v_perm_b32 v{to}, v{}, v{low}, {FOUR}", low + 1)
    });
    for rows in 0..ROW_TILES {
        if rows > 0 {
            words(out, &|word| {
                format!("v_lshrrev_b32 v{0}, 4, v{0}", from + word)
            });
        }
        let to = weights(0, rows, block);
        words(out, &|word| {
            format!("v_and_b32 v{}, s61, v{}", to + word, from + word)
        });
    }
}

/// A token tile's part of a span: its sixteen tokens by the wave's 32 rows. The two row tiles go side by side.
fn multiplied(out: &mut Source, stored: NanoStored, set: usize, tile: usize) {
    let one = stored == NanoStored::Mxfp4;
    for block in 0..BLOCKS {
        for step in 0..2 {
            for rows in 0..ROW_TILES {
                let (dots, token) = (DOTS + 8 * rows, tokens(tile, block) + 2 * step);
                let set = if one { 0 } else { set };
                let codes = weights(set, rows, block) + 2 * step;
                let first = step == 0 && (block == 0 || !one);
                let start = if first { START } else { dots };
                out.line(&format!(
                    "v_wmma_i32_16x16x16_iu8 v[{dots}:{}], v[{token}:{}], v[{codes}:{}], v[{start}:{}] neg_lo:[1,1,0]",
                    dots + 7,
                    token + 1,
                    codes + 1,
                    start + 7
                ));
            }
        }
        if one {
            continue;
        }
        for rows in 0..ROW_TILES {
            let (dots, part, own) = (DOTS + 8 * rows, PARTS + 8 * rows, scale(rows, block));
            let op = if block == 0 { "mul" } else { "fmac" };
            pairs(out, &|at| {
                format!("v_dual_{op}_f32 v{}, v{}, v{own}", part + at, dots + at)
            });
        }
    }
    for rows in 0..ROW_TILES {
        if one {
            pairs(out, &|at| {
                format!("v_dual_subrev_f32 v{0}, s60, v{0}", DOTS + 8 * rows + at)
            });
            continue;
        }
        let part = PARTS + 8 * rows;
        pairs(out, &|at| {
            format!(
                "v_dual_fmamk_f32 v{0}, v{1}, {BACK}, v{0}",
                part + at,
                TOTALS + 2 * rows + at % 2
            )
        });
    }
}

/// The product. Its arguments and records are those of the other types' ([`super::nano_int8`]), and a group of rows has 128.
pub(super) fn product(
    file: &str,
    form @ (stored, lines): (NanoStored, StoredLines),
    activated: bool,
) -> String {
    let leaves = if activated {
        "activated and stored as token tiles"
    } else {
        "stored as FP32 rows"
    };
    let one = stored == NanoStored::Mxfp4;
    let mut aside = Vec::new();
    let mut out = Source::new(
        file,
        &format!(
            "{} rows{} by token tiles of eight-bit codes on the integer matrix unit, 128 rows a workgroup, {leaves}.",
            stored.name(),
            match lines {
                StoredLines::Rows => "",
                StoredLines::Columns => " that lie by their columns",
            }
        ),
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx8 s[12:19], s[0:1], 0x20
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s46, v1
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s24, ttmp9, s13
s_cmp_eq_u32 s12, 1
s_cselect_b32 s24, ttmp9, s24
s_mul_i32 s25, s24, s12
s_sub_u32 s25, ttmp9, s25",
    );
    out.comment("s26 the record, s27 the wave's 32 rows, s50 its number in the group");
    ops(
        &mut out,
        &format!(
            "s_mov_b32 s60, {MAGIC}
s_cmp_eq_u32 s14, 0
s_cselect_b32 s26, s24, s25
s_cselect_b32 s27, s25, s24
s_mov_b32 s43, s46
s_lshl_b32 s27, s27, 2
s_add_u32 s27, s27, s43
s_lshl_b32 s28, s26, 5
s_add_u32 s10, s10, s28
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[44:51], s[10:11], 0x0
s_mul_i32 s28, s27, s16
s_lshl_b32 s28, s28, 5
s_waitcnt lgkmcnt(0)
s_mov_b32 s50, s43
s_cmp_eq_u32 s49, 0
s_cbranch_scc1 .Ldone
s_add_u32 s4, s4, s44
s_addc_u32 s5, s5, s45
s_add_u32 s4, s4, s28
s_addc_u32 s5, s5, 0
s_lshl_b32 s29, s16, 4
s_add_u32 s28, s4, s29
s_addc_u32 s29, s5, 0
s_add_u32 s8, s8, s46
s_addc_u32 s9, s9, s47"
        ),
    );
    if lines == StoredLines::Columns {
        out.comment("a byte of a column is two rows sixteen apart, so of a wave's rows it has one a lane and tile");
        ops(
            &mut out,
            &format!(
                "s_lshr_b32 s30, s27, 1
s_and_b32 s31, s27, 1
s_lshl_b32 s33, s30, 6
s_lshl_b32 s28, s31, 1
s_add_u32 s28, s28, s33
s_add_u32 s28, s28, {NANO_LIVE_SCALES}
s_add_u32 s28, s4, s28
s_addc_u32 s29, s5, 0
s_lshl_b32 s30, s30, 5
s_add_u32 s30, s30, s31
s_add_u32 s4, s4, s30
s_addc_u32 s5, s5, 0
s_mov_b32 {FOUR}, 0x06040200"
            ),
        );
    }
    out.comment("s[32:33] the wave's token tile, the last one where the record has fewer");
    ops(
        &mut out,
        &format!(
            "s_add_u32 s30, s49, 15
s_lshr_b32 s30, s30, 4
s_sub_u32 s30, s30, 1
s_min_u32 s30, s30, s50
s_add_u32 s30, s30, s48
s_mul_i32 s31, s15, {STEP_BYTES}
s_mul_hi_u32 s33, s30, s31
s_mul_i32 s32, s30, s31
s_add_u32 s32, s32, s6
s_addc_u32 s33, s33, s7"
        ),
    );
    out.comment("a lane is one of sixteen rows, or tokens, and one half of a block's columns");
    ops(
        &mut out,
        &format!(
            "v_and_b32 v{TO}, 15, v0
v_lshrrev_b32 v{HALF}, 4, v0
{}
v_lshlrev_b32 v{AT_TOKENS}, 4, v0
v_lshlrev_b32 v{AT_FACTOR}, 2, v{TO}
s_mul_i32 s30, s50, {TILE_BYTES}
v_add_nc_u32 v7, s30, v{AT_FACTOR}
v_lshlrev_b32 v{TO}, 4, v{TO}
v_lshl_add_u32 v{TO}, v{HALF}, {}, v{TO}
v_add_nc_u32 v{TO}, s30, v{TO}
v_lshlrev_b32 v{FACTORS_AT}, 5, v{HALF}
v_lshlrev_b32 v{HALF}, 4, v0",
            match lines {
                StoredLines::Rows => format!(
                    "v_mul_u32_u24 v{AT_SCALES}, s16, v{TO}
v_lshl_add_u32 v{AT_CODES}, v{HALF}, {}, v{AT_SCALES}",
                    if one { 3 } else { 4 }
                ),
                StoredLines::Columns => format!(
                    "v_lshlrev_b32 v{AT_SCALES}, 2, v{TO}
v_mul_u32_u24 v{AT_CODES}, {}, v{HALF}
v_lshl_add_u32 v{AT_CODES}, v{TO}, 1, v{AT_CODES}",
                    8 * COLUMN
                ),
            },
            if one { 8 } else { 3 }
        ),
    );
    if one {
        ops(
            &mut out,
            "s_mov_b32 s61, 0x0f0f0f0f
s_mov_b32 s62, 0x08080808",
        );
        for (register, word) in (BOOKED..).zip(shifted_books().0.as_flattened()) {
            out.line(&format!("s_mov_b32 s{register}, {word:#x}"));
        }
    }
    for at in 0..8 {
        out.line(&format!("v_mov_b32 v{}, s60", START + at));
    }
    for tile in 0..TOKEN_TILES as u32 {
        for rows in 0..ROW_TILES as u32 {
            let first = sums(rows, tile) as usize;
            pairs(&mut out, &|at| format!("v_dual_mov_b32 v{}, 0", first + at));
        }
    }
    ask(&mut out, form, 0, 0);
    shared(&mut out, form, 0);
    let bytes = match lines {
        StoredLines::Rows => stored.stored().0,
        StoredLines::Columns => BLOCK,
    };
    out.comment("s40 the turns of two spans, s44 the bytes of the columns walked, s43 those of a token tile");
    ops(
        &mut out,
        &format!(
            "s_lshr_b32 s40, s15, {}
s_mul_i32 s44, s15, {bytes}
s_mov_b32 s43, s31",
            (2 * BLOCKS).trailing_zeros()
        ),
    );
    if lines == StoredLines::Columns {
        out.line(&format!("s_mul_i32 s46, s15, {ROWS}"));
    }
    out.label(".Lturn");
    for set in 0..2 {
        out.line("s_wait_loadcnt 0");
        for rows in 0..if one { 0 } else { ROW_TILES } {
            for block in 0..BLOCKS {
                out.line(&format!(
                    "v_cvt_f32_f16 v{}, v{}.{}",
                    scale(rows, block),
                    RAW + 2 * rows + block / 2,
                    ["l", "h"][block % 2]
                ));
            }
            let total = TOTALS + 2 * rows;
            out.line(&format!(
                "v_add_f32 v{total}, v{}, v{}",
                scale(rows, 0),
                scale(rows, 1)
            ));
            for block in 2..BLOCKS {
                out.line(&format!(
                    "v_add_f32 v{total}, v{total}, v{}",
                    scale(rows, block)
                ));
            }
            out.line(&format!("v_mov_b32 v{}, v{total}", total + 1));
        }
        if set == 1 {
            out.comment(
                "what is ahead of the last turn is the row's start again, read and not used",
            );
            let walked: &[(usize, &str, &[usize])] = &match lines {
                StoredLines::Rows => vec![(bytes, "s44", &[AT_CODES, AT_SCALES][..])],
                StoredLines::Columns => {
                    vec![(bytes, "s44", &[AT_CODES][..]), (ROWS, "s46", &[AT_SCALES])]
                }
            };
            for (bytes, row, registers) in
                walked
                    .iter()
                    .chain([&(STEP_BYTES, "s43", &[AT_TOKENS, AT_FACTOR][..])])
            {
                let bytes = 2 * BLOCKS * bytes;
                ops(
                    &mut out,
                    &format!(
                        "s_sub_u32 s42, {bytes}, {row}
s_cmp_eq_u32 s40, 1
s_cselect_b32 s42, s42, {bytes}"
                    ),
                );
                for register in *registers {
                    out.line(&format!("v_add_nc_u32 v{register}, s42, v{register}"));
                }
            }
        }
        // the one set of columns is free once its codes are decoded
        if lines == StoredLines::Columns {
            decoded(&mut out, &mut aside, lines, set);
        }
        ask(&mut out, form, 1 - set, 1 - set);
        if one && lines == StoredLines::Rows {
            decoded(&mut out, &mut aside, lines, set);
        }
        ask_codes(&mut out, set, 0);
        ask_factors(&mut out, set, 0);
        // loads of local memory in flight behind a tile's codes, and behind its scales
        for tile in 0..TOKEN_TILES {
            if tile > 0 {
                out.line(&format!("s_cmp_le_u32 s49, {}", 16 * tile));
                out.line(&format!("s_cbranch_scc1 .Lspan{set}"));
            }
            if tile + 1 < TOKEN_TILES {
                ask_codes(&mut out, set, tile + 1);
                out.line(&format!("s_wait_dscnt {}", 2 + BLOCKS));
            } else {
                out.line("s_wait_dscnt 2");
            }
            multiplied(&mut out, stored, set, tile);
            out.line(&format!(
                "s_wait_dscnt {}",
                if tile + 1 < TOKEN_TILES { BLOCKS } else { 0 }
            ));
            for rows in 0..if one { ROW_TILES } else { 0 } {
                pairs(&mut out, &|at| {
                    let dot = DOTS + 8 * rows + at;
                    format!("v_dual_mul_f32 v{dot}, v{}, v{dot}", FACTORS + at)
                });
            }
            for rows in 0..ROW_TILES {
                let to = sums(rows as u32, tile as u32) as usize;
                if one {
                    let (dots, unit) = (DOTS + 8 * rows, UNITS + rows);
                    pairs(&mut out, &|at| {
                        format!("v_dual_fmac_f32 v{}, v{}, v{unit}", to + at, dots + at)
                    });
                    continue;
                }
                let part = PARTS + 8 * rows;
                pairs(&mut out, &|at| {
                    format!(
                        "v_dual_fmac_f32 v{}, v{}, v{}",
                        to + at,
                        part + at,
                        FACTORS + at
                    )
                });
            }
            if tile + 1 < TOKEN_TILES {
                ask_factors(&mut out, set, tile + 1);
            }
        }
        out.label(&format!(".Lspan{set}"));
        out.line("s_wait_dscnt 0");
        shared(&mut out, form, 1 - set);
    }
    ops(
        &mut out,
        "s_sub_u32 s40, s40, 1
s_cmp_eq_u32 s40, 0
s_cbranch_scc0 .Lturn",
    );
    out.comment("the last turn's loads land in registers the stores use");
    out.line("s_wait_loadcnt 0");
    if activated {
        store_tiles(
            &mut out,
            TOKEN_TILES as u32,
            false,
            Some(0),
            TileOrder::Plain,
        );
    } else {
        store_rows(&mut out, TOKEN_TILES as u32);
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    for part in aside {
        out.append(part);
    }
    out.finish()
}
