// =============================================================================
// File: nano_tower.rs
// Description: The programs of NemoChonk Nano's vision tower on gfx1201 between its products: the norm of the stream, the
//              turn of the heads, the attention, the gates, the merge of four patches and the image rows.
// Example: kernel-forge nano-tower-attend backends/amd/asm/nano_tower_attend_gfx1201_v1.s
// =============================================================================

//! **The rows of a product** are the `Q16B32` token tiles of [`super::nano_int8`]: tiles of sixteen rows, a scale for
//! each 32 columns and two bytes a code. Every program here that makes such rows makes them in the registers its values
//! are in, bit for bit what the quantizer makes of the FP32 row ([`coded`]).
//!
//! **A head's panel.** The attention reads query, key and value as FP16 panels, `[head][tile][step][lane]`: a tile is
//! sixteen rows, a step sixteen channels of them, and lane `16 h + t` has the channels `8 h .. 8 h + 8` of row `t`, sixteen
//! bytes. So the 512 bytes that one instruction of a wave loads lie together.
//!
//! **No row's bits depend on the window's length or on a cut.** The norm, the turn and the gates read one row alone. A
//! query sums its keys in tiles of sixteen, ascending, whatever else its wave holds.

use super::nano_product::ops;
use super::sampling::divide_f32;
use crate::asm::Source;

/// Rows of a token tile.
const TILE: usize = 16;
/// The channels of the stream and of a head, and the heads.
pub const TOWER_STREAM: usize = 2048;
pub const TOWER_CHANNELS: usize = 128;
pub const HEADS: usize = TOWER_STREAM / TOWER_CHANNELS;
/// Steps of sixteen channels of a head.
const STEPS: usize = TOWER_CHANNELS / TILE;
/// Bytes of a tile of one head's panel.
pub const PANEL_TILE_BYTES: usize = TILE * TOWER_CHANNELS * 2;
/// Bytes of a block of 32 columns of a token tile.
const BLOCK_BYTES: usize = super::nano_int8::WIDE_STEP_BYTES;
/// Pairs of channels a half of a head turns by one table row, and the bytes of that row.
const TURNS: usize = TOWER_CHANNELS / 4;
const TURN_ROW_BYTES: usize = TURNS * 8;
/// Patches of a merged cell.
const CELL: usize = 4;
/// The columns of an image row.
pub const TOWER_OUTPUT: usize = 3072;
/// Waves of the norm's group.
pub const NORM_WAVES: usize = 8;

/// The scalars [`swap`] exchanges lanes by.
fn lanes(out: &mut Source) {
    ops(out, "s_mov_b32 s76, 0x76543210\ns_mov_b32 s77, 0xfedcba98");
}

/// What [`coded`] rounds by: `s60`, `v60` and `v61` are its own from here on.
fn rounding(out: &mut Source) {
    ops(
        out,
        "s_mov_b32 s60, 0x4b400080
v_mov_b32 v60, 0x46fefe00
v_mov_b32 v61, 0",
    );
}

/// `v[to]` of a lane is `v[from]` of the lane sixteen away.
fn swap(out: &mut Source, to: usize, from: usize) {
    out.line(&format!("v_permlanex16_b32 v{to}, v{from}, s76, s77"));
}

/// `v[to]` is the FP16 value of `v[low]` with that of `v[high]` above it. `to` may be `low`.
fn halves(out: &mut Source, to: usize, low: usize, high: usize) {
    // a conversion alone reaches only half of the registers
    out.line(&format!("v_fma_mixlo_f16 v{to}, v{low}, 1.0, 0"));
    out.line(&format!("v_fma_mixhi_f16 v{to}, v{high}, 1.0, 0"));
}

/// `v[x..x + count]` from consecutive words behind `v[lane]` and `base`, `at` bytes on.
fn words(out: &mut Source, x: usize, count: usize, lane: usize, base: &str, at: usize) {
    for quad in 0..count / 4 {
        let first = x + 4 * quad;
        out.line(&format!(
            "global_load_dwordx4 v[{first}:{}], v{lane}, {base} offset:{}",
            first + 3,
            at + 16 * quad
        ));
    }
}

/// **A block of 32 columns of sixteen rows as `Q16B32` codes.** Lane `16 h + t` holds sixteen values of row `t` in
/// `v[x..]`: the columns `8 h .. 8 h + 8`, then `16 + 8 h .. 24 + 8 h`. They are used up, and `v8` to `v29` are scratch.
/// `v6` and `v7` are the lane's offsets among the codes and the scales, `s20` the lanes whose row is live. The block goes
/// `at` bytes behind `base`.
fn coded(out: &mut Source, x: usize, base: &str, at: usize) {
    out.line(&format!(
        "v_maximum3_f32 v8, |v{x}|, |v{}|, |v{}|",
        x + 1,
        x + 2
    ));
    for pair in 0..6 {
        out.line(&format!(
            "v_maximum3_f32 v8, v8, |v{}|, |v{}|",
            x + 3 + 2 * pair,
            x + 4 + 2 * pair
        ));
    }
    out.line(&format!("v_maximum_f32 v8, v8, |v{}|", x + 15));
    swap(out, 9, 8);
    ops(
        out,
        "v_maximum_f32 v8, v8, v9
v_cndmask_b32_e64 v8, 0, v8, s20",
    );
    divide_f32(out, 10, 8, 60, [11, 12, 13, 14, 15]);
    divide_f32(out, 16, 60, 8, [11, 12, 13, 14, 15]);
    ops(
        out,
        "v_cmp_class_f32 s21, v8, 0x203
v_cmp_gt_f32 s22, 0x0d800000, v8
s_or_b32 vcc_lo, s21, s22
v_cndmask_b32_e64 v10, v10, 0, s22
v_cndmask_b32_e64 v10, v10, 0x7fc00000, s21
v_mov_b32 v17, v16",
    );
    for i in (x..x + 16).step_by(2) {
        // the two sources of a pair must lie in different banks, so one reads a copy of the reciprocal
        out.line(&format!(
            "v_dual_mul_f32 v{i}, v{i}, v16 :: v_dual_mul_f32 v{0}, v{0}, v17",
            i + 1
        ));
    }
    for i in (x..x + 16).step_by(2) {
        out.line(&format!(
            "v_dual_add_f32 v{i}, s60, v{i} :: v_dual_add_f32 v{0}, s60, v{0}",
            i + 1
        ));
    }
    // rounded 128 higher: the second byte is the upper one, and the first the lower one plus 128
    for (to, low, high, bias) in [
        (24, "0x0c0c0501", "0x05010c0c", false),
        (20, "0x0c0c0400", "0x04000c0c", true),
    ] {
        for quad in 0..4 {
            let (q, to) = (x + 4 * quad, to + quad);
            out.line(&format!("v_perm_b32 v28, v{}, v{q}, {low}", q + 1));
            out.line(&format!("v_perm_b32 v29, v{}, v{}, {high}", q + 3, q + 2));
            out.line(&format!("v_or_b32 v{to}, v28, v29"));
            if bias {
                out.line(&format!("v_xor_b32 v{to}, 0x80808080, v{to}"));
            }
            out.line(&format!("v_cndmask_b32 v{to}, v{to}, v61, vcc_lo"));
        }
    }
    ops(
        out,
        &format!(
            "global_store_dwordx4 v6, v[24:27], {base} offset:{}
global_store_dwordx4 v6, v[20:23], {base} offset:{}
s_mov_b32 exec_lo, 0xffff
global_store_dword v7, v10, {base} offset:{at}
s_mov_b32 exec_lo, -1",
            at + 64,
            at + 64 + 512
        ),
    );
}

/// `s[group]` in units of `count`: the quotient in `s[quotient]`, the rest in `s[rest]`. `count` is a scalar.
fn split(out: &mut Source, count: &str, quotient: usize, rest: usize) {
    out.line("s_mov_b32 s28, ttmp9");
    out.divide("s28", count, 2, 3, 4);
    out.line(&format!("v_readfirstlane_b32 s{quotient}, v2"));
    out.line(&format!("v_readfirstlane_b32 s{rest}, v3"));
}

/// What a norm leaves.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Normed {
    /// Token tiles.
    Coded,
    /// FP32 rows.
    Rows,
}

/// **The norm of the stream**: `x / sqrt(mean(x²) + epsilon) · gain`, an update of the row added first, the sum left in the
/// stream. Arguments: `0x00` the stream, `0x08` the update or zero, `0x10` the gain, `0x18` what it leaves, `0x20` rows,
/// `0x24` the bits of epsilon. Group `i` is token tile `i`, and wave `w` of it the columns `256 w .. 256 w + 256`.
///
/// A lane adds the squares of its 128 columns in their order, then the other lane of its row its own, then the eight waves in
/// theirs.
fn norm(leaves: Normed) -> String {
    let (file, what) = match leaves {
        Normed::Coded => ("nano_tower_norm_gfx1201_v1.s", "as Q16B32 token tiles"),
        Normed::Rows => ("nano_tower_norm_rows_gfx1201_v1.s", "as FP32 rows"),
    };
    let mut out = Source::new(
        file,
        &format!(
            "NemoChonk Nano's vision tower: the RMS norm of sixteen rows of the stream behind an update, {what}."
        ),
    );
    let share = TOWER_STREAM / NORM_WAVES;
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx2 s[12:13], s[0:1], 0x20
v_lshrrev_b32 v1, 5, v0
v_and_b32 v0, 31, v0
v_readfirstlane_b32 s16, v1",
    );
    lanes(&mut out);
    rounding(&mut out);
    out.comment("v1 the row, v2 the lane's half, v3 its columns, v4 its place in the stream; a row past the last reads row 0");
    ops(
        &mut out,
        &format!(
            "v_and_b32 v1, 15, v0
v_lshrrev_b32 v2, 4, v0
s_lshl_b32 s17, ttmp9, 4
v_or_b32 v1, s17, v1
s_lshl_b32 s18, s16, {}
v_lshlrev_b32 v3, 5, v2
v_add_nc_u32 v3, s18, v3
s_waitcnt lgkmcnt(0)
v_cmp_gt_u32 vcc_lo, s12, v1
s_mov_b32 s20, vcc_lo
v_cndmask_b32 v5, 0, v1, vcc_lo
v_lshlrev_b32 v4, {}, v5
v_add_nc_u32 v4, v4, v3",
            (4 * share).ilog2(),
            (4 * TOWER_STREAM).ilog2()
        ),
    );
    let blocks = share / 32;
    let x = 64;
    for block in 0..blocks {
        for run in 0..2 {
            words(
                &mut out,
                x + 16 * block + 8 * run,
                8,
                4,
                "s[4:5]",
                128 * block + 64 * run,
            );
        }
    }
    ops(&mut out, "s_cmp_eq_u64 s[6:7], 0\ns_cbranch_scc1 .Lalone");
    let half = blocks / 2;
    for part in 0..2 {
        for block in 0..half {
            for run in 0..2 {
                let at = 128 * (part * half + block) + 64 * run;
                words(&mut out, 192 + 16 * block + 8 * run, 8, 4, "s[6:7]", at);
            }
        }
        out.line("s_waitcnt vmcnt(0)");
        for i in 0..16 * half {
            let own = x + 16 * half * part + i;
            out.line(&format!("v_add_f32 v{own}, v{own}, v{}", 192 + i));
        }
    }
    out.line("s_mov_b32 exec_lo, s20");
    for block in 0..blocks {
        for quad in 0..4 {
            let first = x + 16 * block + 4 * quad;
            out.line(&format!(
                "global_store_dwordx4 v4, v[{first}:{}], s[4:5] offset:{}",
                first + 3,
                128 * block + 64 * (quad / 2) + 16 * (quad % 2)
            ));
        }
    }
    out.line("s_mov_b32 exec_lo, -1");
    out.label(".Lalone");
    out.line("s_waitcnt vmcnt(0)");
    out.line(&format!("v_mul_f32 v5, v{x}, v{x}"));
    for i in x + 1..x + 16 * blocks {
        out.line(&format!("v_fmac_f32 v5, v{i}, v{i}"));
    }
    swap(&mut out, 8, 5);
    out.line("v_add_f32 v5, v5, v8");
    out.comment("the rows' sums of the group's waves, each at its wave and its row");
    ops(
        &mut out,
        "v_and_b32 v9, 15, v0
v_lshlrev_b32 v9, 2, v9
s_lshl_b32 s19, s16, 6
v_add_nc_u32 v10, s19, v9
s_mov_b32 exec_lo, 0xffff
ds_store_b32 v10, v5
s_mov_b32 exec_lo, -1
s_wait_dscnt 0x0
s_barrier_signal -1
s_barrier_wait -1",
    );
    for wave in 0..NORM_WAVES {
        out.line(&format!(
            "ds_load_b32 v{}, v9 offset:{}",
            11 + wave,
            64 * wave
        ));
    }
    out.line("s_wait_dscnt 0x0");
    for wave in 1..NORM_WAVES {
        out.line(&format!("v_add_f32 v11, v11, v{}", 11 + wave));
    }
    ops(
        &mut out,
        &format!(
            "v_mov_b32 v12, s13
v_fmac_f32 v12, {:#x}, v11
v_rsq_f32 v5, v12",
            (1.0 / TOWER_STREAM as f32).to_bits()
        ),
    );
    match leaves {
        Normed::Coded => {
            out.comment("the wave's first block in its tile, then the lane's codes and its scale in a block");
            ops(
                &mut out,
                &format!(
                    "s_mul_i32 s18, ttmp9, {tile}
s_mul_hi_u32 s19, ttmp9, {tile}
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, s19
s_mul_i32 s18, s16, {}
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_lshlrev_b32 v6, 4, v0
v_lshlrev_b32 v7, 2, v0",
                    blocks * BLOCK_BYTES,
                    tile = TOWER_STREAM / 32 * BLOCK_BYTES,
                ),
            );
        }
        Normed::Rows => out.line("s_mov_b32 exec_lo, s20"),
    }
    for part in 0..2 {
        for block in 0..half {
            for run in 0..2 {
                let at = 128 * (part * half + block) + 64 * run;
                words(&mut out, 192 + 16 * block + 8 * run, 8, 3, "s[8:9]", at);
            }
        }
        for i in 0..16 * half {
            let own = x + 16 * half * part + i;
            out.line(&format!("v_mul_f32 v{own}, v{own}, v5"));
        }
        out.line("s_waitcnt vmcnt(0)");
        for i in 0..16 * half {
            let own = x + 16 * half * part + i;
            out.line(&format!("v_mul_f32 v{own}, v{own}, v{}", 192 + i));
        }
        for block in part * half..(part + 1) * half {
            let own = x + 16 * block;
            if leaves == Normed::Coded {
                coded(&mut out, own, "s[10:11]", block * BLOCK_BYTES);
                continue;
            }
            for quad in 0..4 {
                let first = own + 4 * quad;
                out.line(&format!(
                    "global_store_dwordx4 v4, v[{first}:{}], s[10:11] offset:{}",
                    first + 3,
                    128 * block + 64 * (quad / 2) + 16 * (quad % 2)
                ));
            }
        }
    }
    out.line("s_endpgm");
    out.finish()
}

/// **The heads of query, key and value as panels**, query and key turned by the patch's place. Arguments: `0x00` the sums,
/// rows of `3 · 2048` FP32 (query, key, value), `0x08`, `0x10` and `0x18` the panels, `0x20` the turns, `0x28` the window's
/// patches, `0x2c` its first row among them (a multiple of sixteen), `0x30` patches across, `0x34` the turns' rows of a half,
/// `0x38` tiles of the window. Group `g` is head `g % 16` of the token tile `g / 16`.
///
/// The turns are `[half][place][pair]` of a cosine and a sine: a head's first 32 pairs turn by the patch's row, the
/// others by its column, and a pair is two channels that lie together. A row past the last holds zeros, its sums read all
/// the same: they have room for whole tiles.
pub fn turn() -> String {
    let mut out = Source::new(
        "nano_tower_turn_gfx1201_v1.s",
        "NemoChonk Nano's vision tower: sixteen rows of one head of query, key and value from FP32 sums to FP16 panels, query and key turned by the patch's row and column.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_load_dwordx4 s[16:19], s[0:1], 0x30
v_and_b32 v1, 15, v0
v_lshrrev_b32 v2, 4, v0",
    );
    out.line(&format!("s_and_b32 s24, ttmp9, {}", HEADS - 1));
    out.line(&format!("s_lshr_b32 s25, ttmp9, {}", HEADS.ilog2()));
    out.comment(
        "s24 the head, s25 the tile of the slice; v5 the patch, v6 the lane's place in the sums",
    );
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s26, s25, 4
v_or_b32 v5, s26, v1
v_mul_lo_u32 v6, {}, v5
s_waitcnt lgkmcnt(0)
v_add_nc_u32 v5, s15, v5
s_lshl_b32 s27, s24, {}
v_add_nc_u32 v6, s27, v6
v_lshlrev_b32 v7, 5, v2
v_add_nc_u32 v6, v6, v7
v_cmp_gt_u32 s20, s14, v5",
            3 * 4 * TOWER_STREAM,
            (4 * TOWER_CHANNELS).ilog2()
        ),
    );
    out.comment(
        "v8 the patch's row, v9 its column, then the lane's places in the two halves of the turns",
    );
    out.divide("v5", "s16", 8, 9, 10);
    ops(
        &mut out,
        &format!(
            "v_add_nc_u32 v9, s17, v9
v_lshlrev_b32 v8, {row}, v8
v_lshlrev_b32 v9, {row}, v9
v_add_nc_u32 v8, v8, v7
v_add_nc_u32 v9, v9, v7",
            row = TURN_ROW_BYTES.ilog2()
        ),
    );
    let (turns, own) = (64, [128, 192]);
    for step in 0..STEPS {
        let place = 8 + 2 * step / STEPS;
        let at = 64 * (step % (STEPS / 2));
        words(&mut out, turns + 8 * step, 8, place, "s[12:13]", at);
    }
    let sums = |out: &mut Source, part: usize, x: usize| {
        for step in 0..STEPS {
            words(
                out,
                x + 8 * step,
                8,
                6,
                "s[4:5]",
                part * 4 * TOWER_STREAM + 64 * step,
            );
        }
    };
    sums(&mut out, 0, own[0]);
    sums(&mut out, 1, own[1]);
    out.comment("the lane's place in the tile of the head's panel");
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s27, s24, s18
s_lshr_b32 s28, s15, 4
s_add_u32 s27, s27, s28
s_add_u32 s27, s27, s25
v_lshlrev_b32 v7, 4, v0
s_mul_hi_u32 s29, s27, {PANEL_TILE_BYTES}
s_mul_i32 s28, s27, {PANEL_TILE_BYTES}
v_mov_b32 v61, 0"
        ),
    );
    for base in [6, 8, 10] {
        out.line(&format!("s_add_u32 s{base}, s{base}, s28"));
        out.line(&format!("s_addc_u32 s{0}, s{0}, s29", base + 1));
    }
    let store = |out: &mut Source, x: usize, base: usize| {
        for step in 0..STEPS {
            let at = x + 8 * step;
            for pair in 0..4 {
                halves(out, at + pair, at + 2 * pair, at + 2 * pair + 1);
                out.line(&format!(
                    "v_cndmask_b32_e64 v{0}, v61, v{0}, s20",
                    at + pair
                ));
            }
            out.line(&format!(
                "global_store_dwordx4 v7, v[{at}:{}], s[{base}:{}] offset:{}",
                at + 3,
                base + 1,
                512 * step
            ));
        }
    };
    for (part, x) in own.into_iter().enumerate() {
        out.line(&format!(
            "s_waitcnt vmcnt({})",
            if part == 0 { 2 * STEPS } else { 0 }
        ));
        for pair in 0..4 * STEPS {
            let (a, b) = (x + 2 * pair, x + 2 * pair + 1);
            let (cos, sin) = (turns + 2 * pair, turns + 2 * pair + 1);
            ops(
                &mut out,
                &format!(
                    "v_mul_f32 v12, v{b}, v{sin}
v_mul_f32 v13, v{b}, v{cos}
v_fma_f32 v13, v{a}, v{sin}, v13
v_fma_f32 v{a}, v{a}, v{cos}, -v12
v_mov_b32 v{b}, v13"
                ),
            );
        }
        store(&mut out, x, 6 + 2 * part);
        if part == 0 {
            out.line("s_waitcnt vmcnt(0)");
        }
    }
    sums(&mut out, 2, own[0]);
    out.line("s_waitcnt vmcnt(0)");
    store(&mut out, own[0], 10);
    out.line("s_endpgm");
    out.finish()
}

/// Registers of the attention: the queries, two sets of keys and of values, the scores, the sums of values, the shares, the
/// largest score, the sum of the shares, scratch.
const QUERIES: usize = 8;
const KEYS: [usize; 2] = [40, 72];
const VALUES: [usize; 2] = [104, 136];
const SCORES: usize = 168;
const ANSWERS: usize = 176;
const SHARES: usize = 240;
const LARGEST: usize = 244;
const WEIGHT: usize = 245;
const FREE: usize = 246;

/// **The attention of sixteen queries of one head over every patch of the window**, each over all, as `Q16B32` token tiles
/// of the rows of all heads. Arguments: `0x00`, `0x08`, `0x10` the panels of query, key and value, `0x18` the token tiles,
/// `0x20` patches, `0x24` tiles of the window, `0x28` the bits of `log2(e) / sqrt(128)`. Group `g` is tile `g % tiles` of
/// head `g / tiles`, so waves that run together read one head's keys.
///
/// A wave walks the keys in tiles, ascending: the scores on the matrix unit, the largest score so far, the shares
/// `2^(score - largest)`, and the sums of values, scaled where the largest rose. A share is rounded to FP16 as it enters the
/// product with the values, and the row is divided by the sum of the rounded shares.
pub fn attend() -> String {
    let mut out = Source::new(
        "nano_tower_attend_gfx1201_v1.s",
        "NemoChonk Nano's vision tower: the attention of sixteen queries of one head over every patch on v_wmma_f32_16x16x16_f16, answered as Q16B32 token tiles.",
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_load_dwordx4 s[12:15], s[0:1], 0x20
s_waitcnt lgkmcnt(0)",
    );
    out.comment("s12 patches, s13 tiles, s14 the scale; s16 the head, s17 the tile of the queries");
    split(&mut out, "s13", 16, 17);
    lanes(&mut out);
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s18, s16, s13
s_mul_hi_u32 s19, s18, {PANEL_TILE_BYTES}
s_mul_i32 s18, s18, {PANEL_TILE_BYTES}
s_add_u32 s4, s4, s18
s_addc_u32 s5, s5, s19
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, s19
s_add_u32 s8, s8, s18
s_addc_u32 s9, s9, s19
s_lshl_b32 s18, s17, {}
s_add_u32 s4, s4, s18
s_addc_u32 s5, s5, 0
v_lshlrev_b32 v1, 4, v0",
            PANEL_TILE_BYTES.ilog2()
        ),
    );
    out.comment(
        "a transposing load takes from lane d the row 8 (d / 16) + d % 8 and the half (d / 8) % 2",
    );
    ops(
        &mut out,
        "v_and_b32 v2, 7, v0
v_lshrrev_b32 v3, 4, v0
v_lshl_add_u32 v2, v3, 3, v2
v_bfe_u32 v3, v0, 3, 1
v_lshl_add_u32 v2, v3, 4, v2
v_lshlrev_b32 v2, 4, v2",
    );
    let quad = |first: usize| format!("v[{first}:{}]", first + 3);
    let eight = |first: usize| format!("v[{first}:{}]", first + 7);
    for step in 0..STEPS {
        out.line(&format!(
            "global_load_dwordx4 {}, v1, s[4:5] offset:{}",
            quad(QUERIES + 4 * step),
            512 * step
        ));
    }
    out.line(&format!("v_mov_b32 v{LARGEST}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{WEIGHT}, 0"));
    for i in ANSWERS..ANSWERS + 8 * STEPS {
        out.line(&format!("v_mov_b32 v{i}, 0"));
    }
    out.comment("s25 the key tiles left, s29 the first key of the tile at hand");
    ops(&mut out, "s_mov_b32 s25, s13\ns_mov_b32 s29, 0");
    let load = |out: &mut Source, set: usize| {
        for step in 0..STEPS {
            out.line(&format!(
                "global_load_dwordx4 {}, v1, s[6:7] offset:{}",
                quad(KEYS[set] + 4 * step),
                512 * step
            ));
        }
        for step in 0..STEPS {
            out.line(&format!(
                "global_load_tr_b128 {}, v2, s[8:9] offset:{}",
                quad(VALUES[set] + 4 * step),
                512 * step
            ));
        }
        for base in [6, 8] {
            out.line(&format!("s_add_u32 s{base}, s{base}, {PANEL_TILE_BYTES}"));
            out.line(&format!("s_addc_u32 s{0}, s{0}, 0", base + 1));
        }
    };
    let answer = |out: &mut Source, set: usize, label: &str| {
        for i in 0..8 {
            out.line(&format!("v_mov_b32 v{}, 0", SCORES + i));
        }
        for step in 0..STEPS {
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 {0}, {1}, {2}, {0}",
                eight(SCORES),
                quad(KEYS[set] + 4 * step),
                quad(QUERIES + 4 * step)
            ));
        }
        for i in 0..8 {
            out.line(&format!("v_mul_f32 v{0}, s14, v{0}", SCORES + i));
        }
        out.comment("a key past the last patch has no share, and only the last tile has any");
        ops(
            out,
            &format!(
                "s_add_u32 s30, s29, 16
s_cmp_le_u32 s30, s12
s_cbranch_scc1 .Lall_{label}
v_lshrrev_b32 v3, 4, v0
v_lshl_add_u32 v3, v3, 3, s29"
            ),
        );
        for i in 0..8 {
            out.line(&format!("v_add_nc_u32 v4, {i}, v3"));
            out.line("v_cmp_gt_u32 vcc_lo, s12, v4");
            out.line(&format!(
                "v_cndmask_b32 v{0}, 0xff800000, v{0}, vcc_lo",
                SCORES + i
            ));
        }
        out.label(&format!(".Lall_{label}"));
        let [top, scaled, sum, other] = [FREE, FREE + 1, FREE + 2, FREE + 3];
        out.line(&format!("v_max_num_f32 v{top}, v{SCORES}, v{}", SCORES + 1));
        for i in 2..8 {
            out.line(&format!("v_max_num_f32 v{top}, v{top}, v{}", SCORES + i));
        }
        swap(out, other, top);
        ops(
            out,
            &format!(
                "v_max_num_f32 v{top}, v{top}, v{other}
v_max_num_f32 v{top}, v{LARGEST}, v{top}
v_sub_f32 v{scaled}, v{LARGEST}, v{top}
v_exp_f32 v{scaled}, v{scaled}
v_cmp_lt_f32 vcc_lo, v{LARGEST}, v{top}
v_mov_b32 v{LARGEST}, v{top}"
            ),
        );
        for i in 0..8 {
            out.line(&format!("v_sub_f32 v{0}, v{0}, v{LARGEST}", SCORES + i));
        }
        for i in 0..8 {
            out.line(&format!("v_exp_f32 v{0}, v{0}", SCORES + i));
        }
        for pair in 0..4 {
            let score = SCORES + 2 * pair;
            halves(out, SHARES + pair, score, score + 1);
        }
        out.comment("the sum of the shares as they were rounded");
        for i in 0..8 {
            let so_far = if i == 0 { "0" } else { &format!("v{sum}") };
            out.line(&format!(
                "v_fma_mix_f32 v{sum}, v{}, 1.0, {so_far} op_sel:[{},0,0] op_sel_hi:[1,0,0]",
                SHARES + i / 2,
                i % 2
            ));
        }
        swap(out, other, sum);
        out.line(&format!("v_add_f32 v{sum}, v{sum}, v{other}"));
        out.comment("where no query of the wave has a larger score, no sum is scaled");
        out.line(&format!("s_cbranch_vccz .Lkept_{label}"));
        out.line(&format!("v_mul_f32 v{WEIGHT}, v{WEIGHT}, v{scaled}"));
        for i in ANSWERS..ANSWERS + 8 * STEPS {
            out.line(&format!("v_mul_f32 v{i}, v{i}, v{scaled}"));
        }
        out.label(&format!(".Lkept_{label}"));
        out.line(&format!("v_add_f32 v{WEIGHT}, v{WEIGHT}, v{sum}"));
        for step in 0..STEPS {
            out.line(&format!(
                "v_wmma_f32_16x16x16_f16 {0}, {1}, {2}, {0}",
                eight(ANSWERS + 8 * step),
                quad(VALUES[set] + 4 * step),
                quad(SHARES)
            ));
        }
        out.line("s_add_u32 s29, s29, 16");
    };
    load(&mut out, 0);
    out.label(".Ltile");
    for set in 0..2 {
        out.line("s_sub_u32 s25, s25, 1");
        out.line("s_cmp_eq_u32 s25, 0");
        out.line(&format!("s_cbranch_scc1 .Llast{set}"));
        load(&mut out, 1 - set);
        out.line(&format!("s_waitcnt vmcnt({})", 2 * STEPS));
        answer(&mut out, set, &format!("more{set}"));
    }
    out.line("s_branch .Ltile");
    for set in 0..2 {
        out.label(&format!(".Llast{set}"));
        out.line("s_waitcnt vmcnt(0)");
        answer(&mut out, set, &format!("last{set}"));
        if set == 0 {
            out.line("s_branch .Lstore");
        }
    }
    out.label(".Lstore");
    out.comment("s20 the live queries; the head's first block in the queries' tile");
    ops(
        &mut out,
        &format!(
            "v_rcp_f32 v{WEIGHT}, v{WEIGHT}
v_and_b32 v3, 15, v0
s_lshl_b32 s18, s17, 4
v_or_b32 v3, s18, v3
v_cmp_gt_u32 s20, s12, v3
s_mul_i32 s18, s17, {}
s_mul_hi_u32 s19, s17, {0}
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, s19
s_mul_i32 s18, s16, {}
s_add_u32 s10, s10, s18
s_addc_u32 s11, s11, 0
v_mov_b32 v6, v1
v_lshlrev_b32 v7, 2, v0",
            TOWER_STREAM / 32 * BLOCK_BYTES,
            TOWER_CHANNELS / 32 * BLOCK_BYTES
        ),
    );
    for i in ANSWERS..ANSWERS + 8 * STEPS {
        out.line(&format!("v_mul_f32 v{i}, v{i}, v{WEIGHT}"));
    }
    rounding(&mut out);
    for block in 0..TOWER_CHANNELS / 32 {
        coded(
            &mut out,
            ANSWERS + 16 * block,
            "s[10:11]",
            block * BLOCK_BYTES,
        );
    }
    out.line("s_endpgm");
    out.finish()
}

/// What a wave of [`gate`] multiplies a value by: `1 / (1 + exp(-z))`, `z` another row's value or its own.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Gate {
    /// `z` is the row behind it: `x · silu(z)`.
    Branch,
    /// `z = 2 sqrt(2 / pi) (x + 0.044715 x³)`: the tanh form of GELU.
    Own,
}

/// Columns of one wave of a gate.
pub const GATE_COLUMNS: usize = 128;

/// **Sums to the rows of the next product.** Arguments: `0x00` FP32 rows, `0x08` token tiles, `0x10` rows, `0x14` runs of
/// [`GATE_COLUMNS`] columns, `0x18` bytes from one row to the next, `0x1c` bytes from a row to the one that gates it. Group
/// `g` is run `g % runs` of the token tile `g / runs`.
fn gate(of: Gate) -> String {
    let (file, what) = match of {
        Gate::Branch => (
            "nano_tower_gate_gfx1201_v1.s",
            "the feed-forward branch, up · silu(gate)",
        ),
        Gate::Own => (
            "nano_tower_gelu_gfx1201_v1.s",
            "the tanh GELU of the merged rows",
        ),
    };
    let mut out = Source::new(
        file,
        &format!("NemoChonk Nano's vision tower: {what}, from FP32 sums to Q16B32 token tiles."),
    );
    ops(
        &mut out,
        "s_load_dwordx8 s[4:11], s[0:1], 0x0
s_waitcnt lgkmcnt(0)",
    );
    out.comment(
        "s8 rows, s9 runs, s10 bytes of a row, s11 bytes to the gate; s16 the tile, s17 the run",
    );
    split(&mut out, "s9", 16, 17);
    lanes(&mut out);
    rounding(&mut out);
    let blocks = GATE_COLUMNS / 32;
    ops(
        &mut out,
        &format!(
            "v_and_b32 v1, 15, v0
v_lshrrev_b32 v2, 4, v0
s_lshl_b32 s18, s16, 4
v_or_b32 v1, s18, v1
v_cmp_gt_u32 vcc_lo, s8, v1
s_mov_b32 s20, vcc_lo
v_cndmask_b32 v1, 0, v1, vcc_lo
v_mul_lo_u32 v4, v1, s10
s_lshl_b32 s18, s17, {}
v_add_nc_u32 v4, s18, v4
v_lshl_add_u32 v4, v2, 5, v4
s_mul_i32 s18, s16, s9
s_add_u32 s18, s18, s17
s_mul_hi_u32 s19, s18, {run}
s_mul_i32 s18, s18, {run}
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, s19
v_lshlrev_b32 v6, 4, v0
v_lshlrev_b32 v7, 2, v0",
            (4 * GATE_COLUMNS).ilog2(),
            run = blocks * BLOCK_BYTES
        ),
    );
    let (x, z) = (64, 128);
    let loads = |out: &mut Source, first: usize, lane: usize| {
        for block in 0..blocks {
            for run in 0..2 {
                let at = 128 * block + 64 * run;
                words(out, first + 16 * block + 8 * run, 8, lane, "s[4:5]", at);
            }
        }
    };
    loads(&mut out, x, 4);
    if of == Gate::Branch {
        out.line("v_add_nc_u32 v5, s11, v4");
        loads(&mut out, z, 5);
    }
    out.line("s_waitcnt vmcnt(0)");
    for i in 0..16 * blocks {
        let (x, z) = (x + i, z + i);
        match of {
            Gate::Branch => {
                out.line(&format!("v_mul_f32 v{x}, v{x}, v{z}"));
                out.line(&format!("v_mul_f32 v{z}, 0xbfb8aa3b, v{z}"));
            }
            Gate::Own => {
                // -2 sqrt(2 / pi) log2(e) of the argument
                let factor = -2.0 * std::f64::consts::LOG2_E * (2.0 / std::f64::consts::PI).sqrt();
                out.line(&format!("v_mul_f32 v{z}, v{x}, v{x}"));
                out.line(&format!(
                    "v_fma_f32 v{z}, v{z}, {:#x}, 1.0",
                    0.044_715_f32.to_bits()
                ));
                out.line(&format!("v_mul_f32 v{z}, v{z}, v{x}"));
                out.line(&format!(
                    "v_mul_f32 v{z}, {:#x}, v{z}",
                    (factor as f32).to_bits()
                ));
            }
        }
        out.line(&format!("v_exp_f32 v{z}, v{z}"));
        out.line(&format!("v_add_f32 v{z}, 1.0, v{z}"));
        out.line(&format!("v_rcp_f32 v{z}, v{z}"));
        out.line(&format!("v_mul_f32 v{x}, v{x}, v{z}"));
    }
    for block in 0..blocks {
        coded(&mut out, x + 16 * block, "s[6:7]", block * BLOCK_BYTES);
    }
    out.line("s_endpgm");
    out.finish()
}

/// Waves a merged cell is made by.
pub const MERGE_WAVES: usize = 4;

/// **The four patches of a cell as one row**, inside each channel: `row[4 c + lane] = patch[lane][c]`. Arguments: `0x00` the
/// patches' FP32 rows, `0x08` the cells' rows, `0x10` cells, `0x14` cells across. Group `g` has the channels
/// `512 (g % 4) ..` of cell `g / 4`.
pub fn merge() -> String {
    let mut out = Source::new(
        "nano_tower_merge_gfx1201_v1.s",
        "NemoChonk Nano's vision tower: the four patches of a merged cell as one FP32 row, side by side inside each channel.",
    );
    ops(
        &mut out,
        "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dwordx2 s[8:9], s[0:1], 0x10
s_waitcnt lgkmcnt(0)",
    );
    let share = TOWER_STREAM / MERGE_WAVES;
    out.comment("s16 the cell's line, s17 its place in it, s18 its share of the channels, s19 its first patch");
    ops(
        &mut out,
        &format!(
            "s_lshr_b32 s29, ttmp9, {}
s_mov_b32 s28, s29",
            MERGE_WAVES.ilog2()
        ),
    );
    out.divide("s28", "s9", 2, 3, 4);
    ops(
        &mut out,
        &format!(
            "v_readfirstlane_b32 s16, v2
v_readfirstlane_b32 s17, v3
s_and_b32 s18, ttmp9, {}
s_lshl_b32 s20, s9, 1
s_mul_i32 s19, s16, s20
s_add_u32 s19, s19, s17
s_lshl_b32 s19, s19, 1
s_lshl_b32 s18, s18, {}
v_lshlrev_b32 v1, 6, v0
v_add_nc_u32 v1, s18, v1
v_lshlrev_b32 v2, 2, v1
s_mul_hi_u32 s23, s29, {row}
s_mul_i32 s22, s29, {row}
s_add_u32 s6, s6, s22
s_addc_u32 s7, s7, s23",
            MERGE_WAVES - 1,
            (4 * share).ilog2(),
            row = 4 * CELL * TOWER_STREAM
        ),
    );
    let each = share / 32;
    let (read, laid) = (64, 128);
    for patch in 0..CELL {
        // the patches of a cell: two that lie together, and the two a line below
        let place = match patch {
            0 => "s_mov_b32 s24, s19",
            1 => "s_add_u32 s24, s19, 1",
            2 => "s_add_u32 s24, s19, s20",
            _ => "s_add_u32 s24, s24, 1",
        };
        ops(
            &mut out,
            &format!(
                "{place}
s_mul_i32 s25, s24, {}
v_add_nc_u32 v3, s25, v1",
                4 * TOWER_STREAM
            ),
        );
        words(&mut out, read + each * patch, each, 3, "s[4:5]", 0);
    }
    out.line("s_waitcnt vmcnt(0)");
    for channel in 0..each {
        for patch in 0..CELL {
            out.line(&format!(
                "v_mov_b32 v{}, v{}",
                laid + CELL * channel + patch,
                read + each * patch + channel
            ));
        }
    }
    for channel in 0..each {
        let first = laid + CELL * channel;
        out.line(&format!(
            "global_store_dwordx4 v2, v[{first}:{}], s[6:7] offset:{}",
            first + 3,
            16 * channel
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// **The image rows**: FP32 sums to FP16 rows, a row's place left between two lines of them. Arguments: `0x00` the sums,
/// `0x08` the rows, `0x10` cells across. Group `g` is row `g`.
pub fn lines() -> String {
    let mut out = Source::new(
        "nano_tower_lines_gfx1201_v1.s",
        "NemoChonk Nano's vision tower: the merged rows in FP16, a place for the break left behind each line of them.",
    );
    ops(
        &mut out,
        "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_load_dword s8, s[0:1], 0x10
s_waitcnt lgkmcnt(0)",
    );
    split(&mut out, "s8", 16, 17);
    let each = TOWER_OUTPUT / 32;
    out.comment("s16 the line, a row of the answer more for each one before it");
    ops(
        &mut out,
        &format!(
            "s_mul_hi_u32 s19, ttmp9, {wide}
s_mul_i32 s18, ttmp9, {wide}
s_add_u32 s4, s4, s18
s_addc_u32 s5, s5, s19
s_add_u32 s16, s16, ttmp9
s_mul_hi_u32 s19, s16, {narrow}
s_mul_i32 s18, s16, {narrow}
s_add_u32 s6, s6, s18
s_addc_u32 s7, s7, s19
v_mul_u32_u24 v1, {}, v0
v_mul_u32_u24 v2, {}, v0",
            4 * each,
            2 * each,
            wide = 4 * TOWER_OUTPUT,
            narrow = 2 * TOWER_OUTPUT,
        ),
    );
    let x = 64;
    words(&mut out, x, each, 1, "s[4:5]", 0);
    out.line("s_waitcnt vmcnt(0)");
    for pair in 0..each / 2 {
        halves(&mut out, x + pair, x + 2 * pair, x + 2 * pair + 1);
    }
    for quad in 0..each / 8 {
        let first = x + 4 * quad;
        out.line(&format!(
            "global_store_dwordx4 v2, v[{first}:{}], s[6:7] offset:{}",
            first + 3,
            16 * quad
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// Words a lane of [`probe`] reads and answers.
pub const PROBE_GIVEN: usize = 20;
pub const PROBE_ANSWER: usize = 24;

/// **The instructions the wave interpreter learnt for the tower, one wave a group**, over whatever operands it is given, so
/// that the interpreter is held to what a card answered (`instructions`). A lane is given `a` and `b`, eight halves each,
/// eight sums `c`, three FP32 words `x`, `y` and `z` and the two halves `h`. It answers the matrix product `a b + c`, its
/// half of the wave's transposed `a`, and a word for each of the others.
fn probe() -> String {
    let mut out = Source::new(
        "nano_tower_probe_gfx1201_v1.s",
        "NemoChonk Nano's vision tower: the instructions the interpreter is held to the card by.",
    );
    ops(
        &mut out,
        &format!(
            "s_load_dwordx4 s[4:7], s[0:1], 0x0
s_lshl_b32 s8, ttmp9, 5
v_add_u32 v1, s8, v0
v_mul_u32_u24 v2, {}, v1
v_mul_u32_u24 v3, {}, v1
s_waitcnt lgkmcnt(0)
global_load_dwordx4 v[8:11], v2, s[4:5]
global_load_dwordx4 v[12:15], v2, s[4:5] offset:16
global_load_dwordx4 v[16:19], v2, s[4:5] offset:32
global_load_dwordx4 v[20:23], v2, s[4:5] offset:48
global_load_dwordx4 v[24:27], v2, s[4:5] offset:64
global_load_tr_b128 v[28:31], v2, s[4:5]
s_waitcnt vmcnt(0)
v_wmma_f32_16x16x16_f16 v[16:23], v[8:11], v[12:15], v[16:23]
v_fma_mix_f32 v32, v27, 1.0, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]
v_fma_mix_f32 v33, v27, 1.0, v26 op_sel:[0,0,0] op_sel_hi:[1,0,0]
v_fma_mix_f32 v34, v27, 1.0, v26 op_sel:[1,0,0] op_sel_hi:[1,0,0]
v_mov_b32 v35, v26
v_fma_mixlo_f16 v35, v24, 1.0, 0
v_mov_b32 v36, v26
v_fma_mixhi_f16 v36, v25, 1.0, 0
v_maximum3_f32 v37, |v24|, |v25|, |v26|
v_maximum3_f32 v38, v24, |v25|, |v26|
v_rsq_f32 v39, v24
v_and_b32 v40, 0x7fffffff, v26
v_rsq_f32 v40, v40
v_cmp_class_f32 s21, v24, 0x203
v_cndmask_b32_e64 v41, 0, 1, s21
v_cmp_class_f32 s21, v25, 0x203
v_cndmask_b32_e64 v42, 0, 1, s21
v_mov_b32 v43, 1
v_cmp_eq_u32 vcc_lo, 0, v27
s_cbranch_vccz .Lno_lane
v_mov_b32 v43, 2",
            4 * PROBE_GIVEN,
            4 * PROBE_ANSWER,
        ),
    );
    out.label(".Lno_lane");
    for quad in 0..PROBE_ANSWER / 4 {
        // the sums, the transposed halves and the words lie behind each other, but for a gap that `v24` to `v27` make
        let first = if quad < 2 {
            16 + 4 * quad
        } else {
            20 + 4 * quad
        };
        out.line(&format!(
            "global_store_dwordx4 v3, v[{first}:{}], s[6:7] offset:{}",
            first + 3,
            16 * quad
        ));
    }
    out.line("s_endpgm");
    out.finish()
}

/// The program of that name, and its file.
pub fn source(name: &str) -> Option<(String, &'static str)> {
    Some(match name {
        "nano-tower-norm" => (norm(Normed::Coded), "nano_tower_norm_gfx1201_v1.s"),
        "nano-tower-norm-rows" => (norm(Normed::Rows), "nano_tower_norm_rows_gfx1201_v1.s"),
        "nano-tower-turn" => (turn(), "nano_tower_turn_gfx1201_v1.s"),
        "nano-tower-attend" => (attend(), "nano_tower_attend_gfx1201_v1.s"),
        "nano-tower-gate" => (gate(Gate::Branch), "nano_tower_gate_gfx1201_v1.s"),
        "nano-tower-gelu" => (gate(Gate::Own), "nano_tower_gelu_gfx1201_v1.s"),
        "nano-tower-merge" => (merge(), "nano_tower_merge_gfx1201_v1.s"),
        "nano-tower-lines" => (lines(), "nano_tower_lines_gfx1201_v1.s"),
        "nano-tower-probe" => (probe(), "nano_tower_probe_gfx1201_v1.s"),
        _ => return None,
    })
}

#[cfg(test)]
mod instructions;
#[cfg(test)]
mod tests;
