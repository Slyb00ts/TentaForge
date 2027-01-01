// =============================================================================
// File: nano_bf16_experts.rs
// Description: The products of NemoChonk Nano's MXFP4 experts on gfx1201's BF16 matrix unit: 256 matrix rows by up to sixty-four token rows a workgroup, for the up matrix with the activation behind it and for the down matrix.
// Example: kernel-forge nano-bf16-expert-up backends/amd/asm/nano_bf16_expert_up_gfx1201_v1.s
// =============================================================================

//! **The definition.** An activation becomes the nearest BF16 value, of two as near the one with an even last bit. A stored digit
//! is one of `0, 1/2, 1, 3/2, 2, 3, 4, 6` with a sign and a stored scale `2^(e - 127)`, and neither is rounded. A sum starts
//! from `+0` and takes the blocks of 32 columns in ascending order. Of a block
//!
//! ```text
//! a = unit(+0, columns  0 .. 16)      FP32 sums of sixteen products of an activation and a digit
//! s = unit( a, columns 16 .. 32)
//! sum = fma(s, 2^(e - 127), sum)      rounded once, subnormal numbers kept
//! ```
//!
//! So the scale comes behind the 32 columns it belongs to. How the unit rounds within its sixteen columns is not documented. No step
//! reads another row, so the bits of a sum depend on its two rows alone.
//!
//! **Scales.** The codes 0 to 254 are all taken: `2^-127` lies below FP32's normal numbers and is made as it is. 255 stands for no
//! number. It becomes an infinity, which leaves no sum finite.
//!
//! **Faults.** The word of a source row gets a one where the row has a value BF16 does not hold or a sum that is not finite, looked for
//! before the activation. `s` may pass FP32's largest number where the scaled sum would not. That takes an activation of
//! `2^128 / 192` at least, and the row is noted as well: nothing is clipped.
//!
//! **The workgroup.** Eight waves have 32 matrix rows each. Of a span of 128 columns a wave reads sixteen columns of every token tile
//! and leaves them rounded in local memory for all. The next span is on its way while one is multiplied.

use super::nano_bf16_product::{PAST_BF16, evened};
use super::nano_product::{activation, ops};
use crate::asm::Source;

const WAVES: usize = 8;
/// Tiles of sixteen matrix rows a wave has, and the most token tiles of a record.
const ROW_TILES: usize = 2;
const TOKEN_TILES: usize = 4;
pub const NANO_BF16_EXPERT_ROWS: usize = 16 * ROW_TILES * WAVES;
pub const NANO_BF16_EXPERT_THREADS: usize = 32 * WAVES;
/// Blocks of 32 columns in a span, and the bytes of a stored one.
const SPAN_BLOCKS: usize = 4;
const STORED: usize = 17;
/// Local memory: of two spans the sixteen columns each wave has rounded, for every token tile 32 lanes of eight BF16 values.
const LANES: usize = 32 * 16;
const SPAN_BYTES: usize = WAVES * TOKEN_TILES * LANES;
pub const NANO_BF16_EXPERT_SEGMENT: usize = 2 * SPAN_BYTES;

/// Registers: where the lane reads digits, scales and token rows, its places in local memory, the largest magnitude of each token
/// tile's row, and two copies of a matrix tile's scale that one instruction can read together.
const AT_DIGITS: usize = 1;
const AT_SCALES: usize = 2;
const AT_OWN: usize = 3;
const AT_STORE: usize = 7;
const AT_SHARED: usize = 8;
const PEAK: usize = 9;
const SCALES: [[usize; 2]; ROW_TILES] = [[0, 13], [14, 15]];
const TOTALS: usize = 16;
const SUMS: usize = TOTALS + 8 * TOKEN_TILES * ROW_TILES;
const WEIGHTS: usize = SUMS + 8 * 2 * ROW_TILES;
const STORED_AT: usize = WEIGHTS + 8 * ROW_TILES;
const TOKENS: usize = STORED_AT + 3 * ROW_TILES * SPAN_BLOCKS;
const OWN: usize = TOKENS + 8 * TOKEN_TILES;
const ALL: usize = OWN + 8 * TOKEN_TILES;
const _: () = assert!(ALL == 216);

const fn total(tile: usize, rows: usize) -> usize {
    TOTALS + 8 * (ROW_TILES * tile + rows)
}
/// Of one block: two token tiles at a time.
const fn sum(tile: usize, rows: usize) -> usize {
    SUMS + 8 * (ROW_TILES * (tile % 2) + rows)
}
const fn weight(rows: usize, step: usize) -> usize {
    WEIGHTS + 8 * rows + 4 * step
}
/// Two registers of digits, then the scale.
const fn stored(rows: usize, block: usize) -> usize {
    STORED_AT + 3 * (ROW_TILES * block + rows)
}
const fn token(tile: usize, step: usize) -> usize {
    TOKENS + 8 * tile + 4 * step
}
const fn own(tile: usize) -> usize {
    OWN + 8 * tile
}

/// Loads on their way, the oldest first. They arrive in this order.
struct Coming {
    wait: &'static str,
    asked: Vec<(String, usize)>,
}

impl Coming {
    fn ask(&mut self, name: String, count: usize) {
        self.asked.push((name, count));
    }
    /// Waits for `name` and all in front of it.
    fn land(&mut self, out: &mut Source, name: &str) {
        let at = self.asked.iter().position(|(own, _)| own == name);
        let behind = self
            .asked
            .split_off(at.expect("a load nobody asked for") + 1);
        self.asked = behind;
        let left = self.asked.iter().map(|(_, count)| count).sum::<usize>();
        out.line(&format!("{} {left}", self.wait));
    }
}

/// What one of the two programs reads and leaves.
#[derive(Clone, Copy)]
struct Shape {
    /// The up product: FP32 token rows by a list, activated sums as BF16 rows. The down product: BF16 token rows in their order, FP32 sums.
    up: bool,
}

impl Shape {
    /// Bytes of a value of a token row.
    const fn value(self) -> usize {
        if self.up { 4 } else { 2 }
    }
    fn ask_own(self, out: &mut Source, loads: &mut Coming, tiles: usize) {
        for tile in 0..tiles {
            for half in 0..self.value() / 2 {
                let v = own(tile) + 4 * half;
                out.line(&format!(
                    "global_load_dwordx4 v[{v}:{}], v{}, s[6:7] offset:{}",
                    v + 3,
                    AT_OWN + tile,
                    16 * half
                ));
            }
        }
        loads.ask("own".into(), tiles * self.value() / 2);
    }
    /// Rounds what the wave has read of a span and leaves it in local memory.
    fn share(self, out: &mut Source, tiles: usize) {
        for tile in 0..tiles {
            let v = own(tile);
            if self.up {
                evened(out, v, SUMS, PEAK + tile);
            }
            out.line(&format!(
                "ds_store_b128 v{AT_STORE}, v[{v}:{}] offset:{}",
                v + 3,
                tile * LANES
            ));
        }
    }
    /// Moves on to the next span's own columns.
    fn step_own(self, out: &mut Source, tiles: usize) {
        for tile in 0..tiles {
            let v = AT_OWN + tile;
            out.line(&format!(
                "v_add_nc_u32 v{v}, {}, v{v}",
                32 * SPAN_BLOCKS * self.value()
            ));
        }
    }
}

fn ask_stored(out: &mut Source, loads: &mut Coming, block: usize) {
    for rows in 0..ROW_TILES {
        let (v, base) = (stored(rows, block), 32 + 2 * rows);
        out.line(&format!(
            "global_load_dwordx2 v[{v}:{}], v{AT_DIGITS}, s[{base}:{}] offset:{}",
            v + 1,
            base + 1,
            STORED * block
        ));
        out.line(&format!(
            "global_load_ubyte v{}, v{AT_SCALES}, s[{base}:{}] offset:{}",
            v + 2,
            base + 1,
            STORED * block
        ));
    }
    loads.ask(format!("stored {block}"), 2 * ROW_TILES);
}

/// Asks local memory for a block of some token tiles.
fn ask_shared(out: &mut Source, shared: &mut Coming, block: usize, tiles: std::ops::Range<usize>) {
    for tile in tiles.clone() {
        for step in 0..2 {
            let v = token(tile, step);
            out.line(&format!(
                "ds_load_b128 v[{v}:{}], v{AT_SHARED} offset:{}",
                v + 3,
                ((2 * block + step) * TOKEN_TILES + tile) * LANES
            ));
        }
    }
    shared.ask(format!("{block} of {}", tiles.start), 2 * tiles.len());
}

/// The digits of a block as BF16 values, and its scales.
fn decoded(out: &mut Source, block: usize) {
    let [which, low, high, sign] = [SUMS, SUMS + 1, SUMS + 2, SUMS + 3];
    for (rows, [one, other]) in SCALES.into_iter().enumerate() {
        let from = stored(rows, block);
        for (step, half) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
            let (digits, to) = (from + half, weight(rows, step) + 2 * half);
            // the lower digits of the bytes are the first sixteen columns
            let signed = if step == 0 {
                ops(
                    out,
                    &format!(
                        "v_and_b32 v{which}, s50, v{digits}
v_lshlrev_b32 v{sign}, 4, v{digits}"
                    ),
                );
                sign
            } else {
                ops(
                    out,
                    &format!(
                        "v_lshrrev_b32 v{which}, 4, v{digits}
v_and_b32 v{which}, s50, v{which}"
                    ),
                );
                digits
            };
            ops(
                out,
                &format!(
                    "v_perm_b32 v{high}, s55, s54, v{which}
v_perm_b32 v{low}, s53, s52, v{which}
v_and_or_b32 v{high}, v{signed}, s51, v{high}
v_perm_b32 v{to}, v{high}, v{low}, s56
v_perm_b32 v{}, v{high}, v{low}, s57",
                    to + 1
                ),
            );
        }
        ops(
            out,
            &format!(
                "v_lshlrev_b32 v{one}, 23, v{}
v_max_u32 v{one}, 0x400000, v{one}
v_mov_b32 v{other}, v{one}",
                from + 2
            ),
        );
    }
}

/// A block's products of some token tiles, then its scales.
fn multiplied(out: &mut Source, tiles: std::ops::Range<usize>) {
    for step in 0..2 {
        for (tile, rows) in tiles
            .clone()
            .flat_map(|tile| (0..ROW_TILES).map(move |rows| (tile, rows)))
        {
            let (to, a, b) = (sum(tile, rows), token(tile, step), weight(rows, step));
            let start = match step {
                0 => "0".to_owned(),
                _ => format!("v[{to}:{}]", to + 7),
            };
            out.line(&format!(
                "v_wmma_f32_16x16x16_bf16 v[{to}:{}], v[{a}:{}], v[{b}:{}], {start}",
                to + 7,
                a + 3,
                b + 3
            ));
        }
    }
    for tile in tiles {
        for (rows, [one, other]) in SCALES.into_iter().enumerate() {
            let (to, from) = (total(tile, rows), sum(tile, rows));
            for at in (0..8).step_by(2) {
                out.line(&format!(
                    "v_dual_fmac_f32 v{}, v{}, v{one} :: v_dual_fmac_f32 v{}, v{}, v{other}",
                    to + at,
                    from + at,
                    to + at + 1,
                    from + at + 1
                ));
            }
        }
    }
}

/// Every column of a record of so many token tiles. Behind the last span lies the start of the rows again, read and not used.
fn walked(out: &mut Source, shape: Shape, tiles: usize) {
    let mut loads = Coming {
        wait: "s_wait_loadcnt",
        asked: Vec::new(),
    };
    let mut shared = Coming {
        wait: "s_wait_dscnt",
        asked: Vec::new(),
    };
    let pairs = (0..tiles)
        .step_by(2)
        .map(|first| first..tiles.min(first + 2))
        .collect::<Vec<_>>();
    shape.ask_own(out, &mut loads, tiles);
    loads.land(out, "own");
    shape.share(out, tiles);
    shape.step_own(out, tiles);
    shape.ask_own(out, &mut loads, tiles);
    for block in 0..SPAN_BLOCKS {
        ask_stored(out, &mut loads, block);
    }
    ops(
        out,
        "s_wait_dscnt 0
s_barrier_signal -1
s_barrier_wait -1",
    );
    let found = loads.asked.clone();
    out.label(&format!(".Lturn{tiles}"));
    for pair in &pairs {
        ask_shared(out, &mut shared, 0, pair.clone());
    }
    loads.land(out, "own");
    ops(
        out,
        &format!(
            "v_xor_b32 v{AT_STORE}, {SPAN_BYTES}, v{AT_STORE}
v_add_nc_u32 v{AT_DIGITS}, {row}, v{AT_DIGITS}
v_add_nc_u32 v{AT_SCALES}, {row}, v{AT_SCALES}
s_cmp_eq_u32 s24, 1
s_cbranch_scc0 .Lmore{tiles}
v_sub_nc_u32 v{AT_DIGITS}, v{AT_DIGITS}, s15
v_sub_nc_u32 v{AT_SCALES}, v{AT_SCALES}, s15",
            row = STORED * SPAN_BLOCKS
        ),
    );
    out.label(&format!(".Lmore{tiles}"));
    shape.share(out, tiles);
    shared.ask("stores".into(), tiles);
    shape.step_own(out, tiles);
    out.line("s_cmp_eq_u32 s24, 2");
    out.line(&format!("s_cbranch_scc0 .Lahead{tiles}"));
    for tile in 0..tiles {
        let v = AT_OWN + tile;
        out.line(&format!("v_sub_nc_u32 v{v}, v{v}, s25"));
    }
    out.label(&format!(".Lahead{tiles}"));
    shape.ask_own(out, &mut loads, tiles);
    for block in 0..SPAN_BLOCKS {
        loads.land(out, &format!("stored {block}"));
        decoded(out, block);
        ask_stored(out, &mut loads, block);
        for pair in &pairs {
            shared.land(out, &format!("{block} of {}", pair.start));
            multiplied(out, pair.clone());
            if block + 1 < SPAN_BLOCKS {
                ask_shared(out, &mut shared, block + 1, pair.clone());
            }
        }
    }
    assert!(shared.asked.is_empty() && loads.asked == found);
    ops(
        out,
        &format!(
            "v_xor_b32 v{AT_SHARED}, {SPAN_BYTES}, v{AT_SHARED}
s_barrier_signal -1
s_barrier_wait -1
s_sub_u32 s24, s24, 1
s_cmp_eq_u32 s24, 0
s_cbranch_scc0 .Lturn{tiles}
s_branch .Lsums"
        ),
    );
}

/// A one in the fault word of the source row of each slot in `v{slot}` whose lane is in `vcc`. `v{spare}` is overwritten.
fn noted(out: &mut Source, slot: usize, spare: usize) {
    ops(
        out,
        &format!(
            "s_and_b32 exec_lo, exec_lo, vcc_lo
v_cmpx_gt_u32 s29, v{slot}
v_lshlrev_b32 v{spare}, 2, v{slot}
global_load_dword v{spare}, v{spare}, s[18:19]
s_wait_loadcnt 0
v_lshlrev_b32 v{spare}, 2, v{spare}
v_mov_b32 v{}, 1
global_store_dword v{spare}, v{}, s[20:21]
s_mov_b32 exec_lo, -1",
            spare + 1,
            spare + 1
        ),
    );
}

pub fn write(up: bool) -> String {
    let shape = Shape { up };
    let (file, what) = if up {
        (
            "nano_bf16_expert_up_gfx1201_v1.s",
            "Nano's MXFP4 expert rows by listed FP32 token rows on the BF16 matrix unit, activated, stored as BF16 rows.",
        )
    } else {
        (
            "nano_bf16_expert_gfx1201_v1.s",
            "Nano's MXFP4 expert rows by BF16 token rows on the BF16 matrix unit, stored as FP32 rows.",
        )
    };
    let mut out = Source::new(file, what);
    out.comment("weights, token rows, output, records of eight words");
    out.comment("workgroups of a record, 2^32 over them rounded up, columns (two spans of 128 or more), bytes of a stored row");
    out.comment("bytes between token rows, bytes between output rows, the source row of every slot, a fault word a source row");
    out.comment("a record: weight bytes, output bytes, first token tile, token rows, 0, 0");
    out.line(&format!("s_mov_b32 s62, {PAST_BF16:#x}"));
    ops(
        &mut out,
        "s_load_dwordx16 s[4:19], s[0:1], 0x0
s_load_dwordx2 s[20:21], s[0:1], 0x40
s_mov_b32 s60, 0x07060302
s_mov_b32 s61, 0x7fff
s_mov_b32 s50, 0x07070707
s_mov_b32 s51, 0x80808080
s_mov_b32 s52, 0xc0800000
s_mov_b32 s53, 0xc0804000
s_mov_b32 s54, 0x3f3f3f00
s_mov_b32 s55, 0x40404040
s_mov_b32 s56, 0x05010400
s_mov_b32 s57, 0x07030602
v_and_b32 v0, 0x3ff, v0
v_lshrrev_b32 v1, 5, v0
v_readfirstlane_b32 s46, v1
v_and_b32 v0, 31, v0
s_waitcnt lgkmcnt(0)
s_mul_hi_u32 s40, ttmp9, s13
s_cmp_eq_u32 s12, 1
s_cselect_b32 s40, ttmp9, s40
s_mul_i32 s41, s40, s12
s_sub_u32 s41, ttmp9, s41
s_lshl_b32 s40, s40, 5
s_add_u32 s10, s10, s40
s_addc_u32 s11, s11, 0
s_load_dwordx8 s[24:31], s[10:11], 0x0
s_waitcnt lgkmcnt(0)
s_cmp_eq_u32 s29, 0
s_cbranch_scc1 .Lempty
s_lshl_b32 s41, s41, 3
s_add_u32 s41, s41, s46
s_lshl_b32 s41, s41, 5
s_add_u32 s4, s4, s24
s_addc_u32 s5, s5, s25
s_add_u32 s8, s8, s26
s_addc_u32 s9, s9, s27
s_lshl_b32 s28, s28, 4",
    );
    out.comment(
        "s41 the wave's first matrix row, s28 the record's first slot and s29 how many follow",
    );
    ops(
        &mut out,
        &format!(
            "s_lshl_b32 s42, s28, 2
s_add_u32 s18, s18, s42
s_addc_u32 s19, s19, 0
s_mul_i32 s42, s41, s15
s_mul_hi_u32 s43, s41, s15
s_add_u32 s32, s4, s42
s_addc_u32 s33, s5, s43
s_lshl_b32 s42, s15, 4
s_add_u32 s34, s32, s42
s_addc_u32 s35, s33, 0
s_lshl_b32 s42, s41, {output}
s_add_u32 s8, s8, s42
s_addc_u32 s9, s9, 0
s_lshl_b32 s25, s14, {input}
s_lshr_b32 s24, s14, 7
s_sub_u32 s44, s29, 1
v_and_b32 v13, 15, v0
v_lshrrev_b32 v14, 4, v0
v_mul_u32_u24 v{AT_SCALES}, s15, v13
v_lshl_add_u32 v{AT_DIGITS}, v14, 3, v{AT_SCALES}
v_add_nc_u32 v{AT_DIGITS}, 1, v{AT_DIGITS}",
            output = if up { 1 } else { 2 },
            input = shape.value().trailing_zeros(),
        ),
    );
    out.comment("the source rows of the lanes, a place behind the last one repeats that one");
    for tile in 0..TOKEN_TILES {
        let v = AT_OWN + tile;
        ops(
            &mut out,
            &format!(
                "v_add_nc_u32 v{v}, {}, v13
v_min_u32 v{v}, s44, v{v}",
                16 * tile
            ),
        );
        if up {
            out.line(&format!("v_lshlrev_b32 v{v}, 2, v{v}"));
            out.line(&format!("global_load_dword v{v}, v{v}, s[18:19]"));
        } else {
            out.line(&format!("v_add_nc_u32 v{v}, s28, v{v}"));
        }
    }
    out.line("s_wait_loadcnt 0");
    ops(
        &mut out,
        &format!(
            "s_mul_i32 s45, s46, {}
v_mul_u32_u24 v15, {}, v14
v_add_nc_u32 v15, s45, v15",
            16 * shape.value(),
            8 * shape.value()
        ),
    );
    for tile in 0..TOKEN_TILES {
        let v = AT_OWN + tile;
        out.line(&format!("v_mul_lo_u32 v{v}, s16, v{v}"));
        out.line(&format!("v_add_nc_u32 v{v}, v{v}, v15"));
        if up {
            out.line(&format!("v_mov_b32 v{}, 0", PEAK + tile));
        }
    }
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v{AT_SHARED}, 4, v0
s_mul_i32 s45, s46, {}
v_add_nc_u32 v{AT_STORE}, s45, v{AT_SHARED}",
            TOKEN_TILES * LANES
        ),
    );
    for v in (TOTALS..SUMS).step_by(2) {
        out.line(&format!(
            "v_dual_mov_b32 v{v}, 0 :: v_dual_mov_b32 v{}, 0",
            v + 1
        ));
    }
    for tiles in 1..TOKEN_TILES {
        out.line(&format!("s_cmp_le_u32 s29, {}", 16 * tiles));
        out.line(&format!("s_cbranch_scc1 .Lrecord{tiles}"));
    }
    for tiles in (1..=TOKEN_TILES).rev() {
        out.label(&format!(".Lrecord{tiles}"));
        walked(&mut out, shape, tiles);
    }
    out.label(".Lsums");
    // behind the loop every register but the sums and the largest magnitudes is free
    let (lane, half, slot, place, free) = (OWN, OWN + 1, OWN + 2, OWN + 3, OWN + 8);
    ops(
        &mut out,
        &format!(
            "s_wait_loadcnt 0
v_mbcnt_lo_u32_b32 v{lane}, -1, 0
v_lshrrev_b32 v{half}, 4, v{lane}
v_and_b32 v{lane}, 15, v{lane}"
        ),
    );
    if up {
        out.comment("a one in the fault word of a source row with a value that BF16 does not hold");
        for tile in 0..TOKEN_TILES {
            ops(
                &mut out,
                &format!(
                    "v_cmp_ngt_f32 vcc_lo, s62, v{}
s_cbranch_vccz .Lheld{tile}
v_add_nc_u32 v{slot}, {}, v{lane}",
                    PEAK + tile,
                    16 * tile
                ),
            );
            noted(&mut out, slot, free);
            out.label(&format!(".Lheld{tile}"));
        }
    }
    out.comment("the lane's first slot in a token tile, and its place in that slot's row");
    ops(
        &mut out,
        &format!(
            "v_lshlrev_b32 v{slot}, 3, v{half}
v_mul_u32_u24 v{place}, s17, v{slot}
v_lshl_add_u32 v{place}, v{lane}, {}, v{place}
s_mul_i32 s47, s17, 9",
            if up { 1 } else { 2 }
        ),
    );
    for tile in 0..TOKEN_TILES {
        if tile > 0 {
            ops(
                &mut out,
                &format!(
                    "s_cmp_le_u32 s29, {}
s_cbranch_scc1 .Ldone
v_add_nc_u32 v{slot}, 9, v{slot}
v_add_nc_u32 v{place}, s47, v{place}",
                    16 * tile
                ),
            );
        }
        let sums = total(tile, 0);
        for part in 0..5 {
            let v = sums + 3 * part;
            out.line(&format!(
                "v_maximum3_f32 v{}, |v{v}|, |v{}|, |v{}|",
                free + part,
                v + 1,
                v + 2
            ));
        }
        ops(
            &mut out,
            &format!(
                "v_maximum3_f32 v{0}, v{0}, v{1}, v{2}
v_maximum3_f32 v{3}, v{3}, v{4}, |v{5}|
v_maximum_f32 v{0}, v{0}, v{3}
v_cmp_ngt_f32 vcc_lo, 0x7f800000, v{0}
s_cbranch_vccz .Lfinite{tile}",
                free,
                free + 1,
                free + 2,
                free + 3,
                free + 4,
                sums + 15
            ),
        );
        for e in 0..8 {
            ops(
                &mut out,
                &format!(
                    "v_add_nc_u32 v{free}, {e}, v{slot}
v_maximum_f32 v{}, |v{}|, |v{}|
v_cmp_ngt_f32 vcc_lo, 0x7f800000, v{}",
                    free + 1,
                    sums + e,
                    sums + 8 + e,
                    free + 1
                ),
            );
            noted(&mut out, free, free + 1);
        }
        out.label(&format!(".Lfinite{tile}"));
        if up {
            for at in 0..8 * ROW_TILES {
                let v = sums + at;
                activation(&mut out, v, free);
                out.line(&format!("v_bfe_u32 v{free}, v{v}, 16, 1"));
                out.line(&format!("v_add3_u32 v{v}, v{v}, v{free}, s61"));
            }
        }
        for e in 0..8 {
            if e > 0 {
                out.line(&format!("v_add_nc_u32 v{slot}, 1, v{slot}"));
                out.line(&format!("v_add_nc_u32 v{place}, s17, v{place}"));
            }
            out.line(&format!("v_cmpx_gt_u32 s29, v{slot}"));
            for rows in 0..ROW_TILES {
                let (store, bytes) = if up {
                    ("global_store_d16_hi_b16", 2)
                } else {
                    ("global_store_dword", 4)
                };
                out.line(&format!(
                    "{store} v{place}, v{}, s[8:9] offset:{}",
                    total(tile, rows) + e,
                    16 * bytes * rows
                ));
            }
            out.line("s_mov_b32 exec_lo, -1");
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.label(".Lempty");
    out.line("s_endpgm");
    out.finish()
}
