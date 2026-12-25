// =============================================================================
// File: moe.rs
// Description: The routed feed-forward's own programs (ADR-0066, the AMD design note's K6-K8 and K13): the router with its top-eight selection and weights, the counting sort of a pass's (row, slot) pairs by expert into sixteen-row tiles, the gather of those rows into the half-precision tile the matrix products read, and the weighted combine of a row's eight expert outputs into its residual.
// Example: kernel-forge moe-route backends/amd/asm/moe_route_gfx1201_v1.s
// =============================================================================

//! **What these programs compute, and the rule each one keeps** (ADR-0066 §1, the design note's
//! §4.2):
//!
//! - [`route`]: one workgroup a row. The router's logit of expert `i` is ADR-0066's product
//!   `dot(Wr[i], h)` — every term a separate `f32` multiply, partial `l` adding term `j` for
//!   `j mod 16 = l` in ascending `j` from `+0.0`, the sixteen partials folded by the halving tree.
//!   The selection orders numbers by descending value, equal values by ascending index, and every
//!   NaN after every number (ascending index); the chosen eight are written in ascending expert
//!   index with `p = f32(e / Z)`, `e = f32(tenta-exp(f64(f32(logit - m))))`, `m` the first-ranked
//!   logit, `Z` the ascending sum of every expert's `e` (or of the chosen ones' when the flag asks
//!   for the top-k normalisation), then `w = f32(p * scale)`. Denormals are kept, nothing is fused:
//!   the oracle's (`tenta_reference::olmoe::route`) values bit for bit.
//! - [`group`]: a workgroup every thirty-two rows of a pass. A stable counting sort: expert `e`'s
//!   pairs `t * 8 + s` in ascending `(t, s)`, cut into tiles of sixteen sorted rows, each expert's
//!   tiles in ascending expert order, the rest of the table empty. Integers only (the counts are
//!   integer sums in local memory, the same in any order), so the layout is a function of the
//!   routes alone. A row's bits do not depend on the layout anyway: the products
//!   answer a row from its own operand column.
//! - [`gather_half`]: `PrefillHalf`'s conversion with the row each tile slot names, so the tile it
//!   writes is the tile `PrefillHalf` writes for a matrix holding those rows, and an empty slot a
//!   zero row.
//! - [`combine`]: one thread an element. `ffn = ((+0 + f32(w0 * y0)) + f32(w1 * y1)) + ...` over the
//!   row's eight slots in ascending expert order, then `x + ffn`, each step rounded apart.

use super::gemm_q4::NARROW_WAVES;
use super::graph_math::{load_constants, tenta_exp};
use super::sampling::divide_f32;
use crate::asm::Source;

/// Experts the router scores (OLMoE's sixty-four).
pub const ROUTE_EXPERTS: usize = 64;
/// Experts a row is routed to (OLMoE's eight).
pub const ROUTE_TOP_K: usize = 8;
/// Threads of a [`route`] workgroup: thirty-two experts' sixteen partials at a time.
pub const ROUTE_THREADS: usize = 512;
/// The interleaved partial sums of ADR-0066's product.
const PARTIALS: usize = 16;
/// Terms a lane loads before it waits: sixteen strided terms, two hundred and fifty-six elements of
/// the row a step, so the hidden width is a multiple of 256.
const UNROLL: usize = 16;
/// Rows of routes [`group`] loads before one wait (eight scalar loads of a row's eight experts).
const WALK_ROWS: usize = 8;
/// Threads of a [`group`] workgroup: one expert a lane.
pub const GROUP_THREADS: usize = ROUTE_EXPERTS;
/// Local memory one [`group`] workgroup takes: every expert's tile count.
pub const GROUP_SEGMENT: usize = ROUTE_EXPERTS * 4;
/// Rows of the pass one [`group_e256`] workgroup places.
pub const SORT_ROWS: usize = 32;
/// Pairs a [`group_e256`] lane loads before one wait while it counts.
const COUNT_LOADS: usize = 8;
/// Threads of a [`gather_half`] workgroup, `PrefillHalf`'s.
pub const GATHER_HALF_THREADS: usize = 256;
/// Threads of a [`combine`] workgroup: two hundred and fifty-six columns of one row.
pub const COMBINE_THREADS: usize = 256;
/// Rows of one expert tile: the sixteen-token product's tile.
pub const EXPERT_TILE_ROWS: usize = 16;

/// **The route program's local memory for `scored` logits**, in bytes: every scored row's sixteen partials, the logits,
/// the selection keys, the ranks, the peak and the exponentials.
#[derive(Clone, Copy)]
struct RouteLds {
    partials: usize,
    logits: usize,
    keys: usize,
    ranks: usize,
    peak: usize,
    exponentials: usize,
    bytes: usize,
}

impl RouteLds {
    const fn of(scored: usize) -> Self {
        let partials = 0;
        let logits = partials + scored * PARTIALS * 4;
        let keys = (logits + scored * 4).next_multiple_of(16);
        let ranks = (keys + scored * 8).next_multiple_of(16);
        let peak = (ranks + scored * 4).next_multiple_of(16);
        let exponentials = peak + 64;
        Self {
            partials,
            logits,
            keys,
            ranks,
            peak,
            exponentials,
            bytes: exponentials + scored * 4,
        }
    }
}

/// Local memory one [`route`] workgroup takes.
pub const ROUTE_GROUP_SEGMENT: usize = RouteLds::of(ROUTE_EXPERTS).bytes;
/// The qwen4exp router's experts (ADR-0068): 256, top eight renormalised, its shared expert's gate scored beside them.
pub const QWEN4_ROUTE_EXPERTS: usize = 256;
/// Local memory one [`route_for`] workgroup of the qwen4exp router takes.
pub const QWEN4_ROUTE_GROUP_SEGMENT: usize = RouteLds::of(QWEN4_ROUTE_EXPERTS + 1).bytes;
/// Threads and local memory of the qwen4exp counting sort: one lane an expert; every expert's pairs, its pairs
/// before the workgroup's rows and its tiles.
pub const QWEN4_GROUP_THREADS: usize = QWEN4_ROUTE_EXPERTS;
pub const QWEN4_GROUP_SEGMENT: usize = 3 * QWEN4_ROUTE_EXPERTS * 4;

const _: () = assert!(ROUTE_THREADS / PARTIALS * 2 == ROUTE_EXPERTS);
const _: () = {
    let lds = RouteLds::of(ROUTE_EXPERTS);
    assert!(
        lds.keys == 4352 && lds.ranks.is_multiple_of(16) && lds.exponentials.is_multiple_of(16)
    );
    let lds = RouteLds::of(QWEN4_ROUTE_EXPERTS + 1);
    assert!(lds.ranks.is_multiple_of(16) && lds.exponentials.is_multiple_of(16));
    assert!(QWEN4_ROUTE_EXPERTS < ROUTE_THREADS && QWEN4_ROUTE_GROUP_SEGMENT <= 65_536);
};
const _: () = assert!(EXPERT_TILE_ROWS == 16 && NARROW_WAVES == 2);
/// The scalar registers the ranking of a group of eight keys lays its masks in, nothing else of a route's living in them
/// there: one guard stands between a group's compares and its sums.
const RANK_MASKS: [u32; 8] = [2, 3, 24, 25, 32, 33, 34, 35];

/// Only the first [`ROUTE_EXPERTS`] lanes of the workgroup, the rest skipping to `label` (where
/// the caller restores `exec` from `s30`).
fn expert_lanes(out: &mut Source, experts: usize, label: &str) {
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {experts}, v0"));
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line(&format!("s_cbranch_execz {label}"));
}

fn barrier(out: &mut Source) {
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait 0xffff");
}

/// **The router's sixteen interleaved partials of every expert in `passes`** (thirty-two experts a pass, the shared
/// gate's row past them alone in its lanes): lane `(i, l)` sums `t_j = Wr[i][j] * h[j]` for `j = l, l + 16, ...` from
/// `+0`, each term rounded apart; `store` then writes `v6` at the partial's index `v7` (bytes, expert-major). Reads
/// `s[8:9]` the router, `s10` `n`, `s[18:19]` the row's hidden values.
fn score_passes(
    out: &mut Source,
    experts: usize,
    passes: std::ops::Range<usize>,
    store: impl Fn(&mut Source),
) {
    let half = ROUTE_THREADS / PARTIALS;
    out.comment("v1 = the partial l, v2 = the expert of the first half");
    out.line(&format!("v_and_b32 v1, {}, v0", PARTIALS - 1));
    out.line(&format!(
        "v_lshrrev_b32 v2, {}, v0",
        PARTIALS.trailing_zeros()
    ));
    for pass in passes {
        // the shared gate's row is the one past the experts: its sixteen partials are lanes 0..16's alone
        let shared_pass = pass * half >= experts;
        if shared_pass {
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {PARTIALS}, v0"));
            out.line("s_and_saveexec_b32 s30, vcc_lo");
        }
        out.comment(&format!(
            "experts {}..{}: lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ...",
            pass * half,
            (pass + 1) * half
        ));
        out.line(&format!("v_add_nc_u32 v3, {}, v2", pass * half));
        out.line("v_mul_lo_u32 v4, v3, s10");
        out.line("v_add_nc_u32 v4, v4, v1");
        out.line("v_lshlrev_b32 v4, 2, v4");
        out.line("v_lshlrev_b32 v5, 2, v1");
        out.line("v_mov_b32 v6, 0");
        out.line("s_mov_b32 s20, 0");
        let label = format!(".Lterms{pass}");
        out.label(&label);
        for step in 0..UNROLL {
            out.line(&format!(
                "global_load_dword v{}, v4, s[8:9] offset:{}",
                24 + step,
                4 * PARTIALS * step
            ));
        }
        for step in 0..UNROLL {
            out.line(&format!(
                "global_load_dword v{}, v5, s[18:19] offset:{}",
                40 + step,
                4 * PARTIALS * step
            ));
        }
        out.line("s_wait_loadcnt 0x0");
        out.comment("each term rounded on its own, then added: never fused");
        for step in 0..UNROLL {
            out.line(&format!("v_mul_f32 v{0}, v{0}, v{1}", 24 + step, 40 + step));
            out.line(&format!("v_add_f32 v6, v6, v{}", 24 + step));
        }
        let advance = 4 * PARTIALS * UNROLL;
        out.line(&format!("v_add_nc_u32 v4, 0x{advance:x}, v4"));
        out.line(&format!("v_add_nc_u32 v5, 0x{advance:x}, v5"));
        out.line(&format!("s_add_u32 s20, s20, {}", PARTIALS * UNROLL));
        out.line("s_cmp_lt_u32 s20, s10");
        out.line(&format!("s_cbranch_scc1 {label}"));
        out.line(&format!(
            "v_lshlrev_b32 v7, {}, v3",
            PARTIALS.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v7, v7, v1");
        out.line("v_lshlrev_b32 v7, 2, v7");
        store(out);
        if shared_pass {
            out.line("s_mov_b32 exec_lo, s30");
        }
    }
}

/// Experts one workgroup of [`route_partials`] scores: four, sixteen partial lanes each, so a row's 257 scored rows are
/// 65 workgroups over the card (they were nine passes of thirty-two, nine workgroups at one row reading the 2 MB router:
/// 12.5 us cold at eight rows, 8.3 now; one row is the 2 MB router's read at the card's rate, 6.0 either way).
pub const QWEN4_ROUTE_PARTIAL_EXPERTS: usize = 4;
/// Threads of a [`route_partials`] workgroup.
pub const QWEN4_ROUTE_PARTIAL_THREADS: usize = QWEN4_ROUTE_PARTIAL_EXPERTS * PARTIALS;
/// The workgroups (passes) the qwen4exp router's 257 scored rows take every [`QWEN4_ROUTE_PARTIAL_ROWS`] rows.
pub const QWEN4_ROUTE_PASSES: usize =
    (QWEN4_ROUTE_EXPERTS + 1).div_ceil(QWEN4_ROUTE_PARTIAL_EXPERTS);
/// Bytes of one row's partials in the buffer [`route_partials`] writes and [`route_for`] reads.
pub const QWEN4_ROUTE_PARTIAL_BYTES: usize = (QWEN4_ROUTE_EXPERTS + 1) * PARTIALS * 4;

/// Rows a workgroup of [`route_partials`] scores: each lane's router terms are read once for all of them.
pub const QWEN4_ROUTE_PARTIAL_ROWS: usize = 8;

/// **The qwen4exp router's partials, one workgroup eight rows and four experts** (the decode's router was one
/// workgroup a row, nine dependent passes over a 2 MB router, 38 us a layer; then nine workgroups of thirty-two experts,
/// 6.05 us cold at one row): workgroup `w` scores experts `4 (w mod 65) ..` of rows `8 (w / 65) ..` and stores each
/// row's lanes' sixteen interleaved partials at the row's place, `(i * 16 + l) * 4` bytes in. A lane reads a router
/// term once and multiplies it with each row's own value, and every row's sum runs from `+0` over the same terms in the
/// same order as one row alone: the partials [`route_for`]'s pass loop kept in local memory, bit for bit, whatever rows
/// share the workgroup and however the experts are cut into workgroups. A row at or past the count, and a lane past the
/// shared gate's row, is neither read nor summed nor stored. Kernarg block: `0x00` the partials out, `0x08` the hidden
/// rows (`f32`, `n` a row), `0x10` the router (`f32`, expert-major, `n` a row), `0x18` `n`, `0x1c` the rows.
#[must_use]
pub fn route_partials() -> String {
    let scored = QWEN4_ROUTE_EXPERTS + 1;
    let passes = QWEN4_ROUTE_PASSES;
    let rows = QWEN4_ROUTE_PARTIAL_ROWS;
    // registers: router terms v24.., the rows' values from v40, sums from v168, row offsets from v176
    let values = 40;
    let sums = values + rows * UNROLL;
    let offsets = sums + rows;
    assert!(offsets + rows <= 256);
    // `group = mulhi(w, magic) >> shift` for every workgroup index a dispatch can have
    let (magic, shift) = (0..32_u32)
        .find_map(|shift| {
            let magic = (1_u64 << (32 + shift)).div_ceil(passes as u64);
            (magic < (1 << 32)
                && (0..1_u64 << 22)
                    .step_by(7)
                    .all(|w| (w * magic) >> (32 + shift) == w / passes as u64))
            .then_some((magic, shift))
        })
        .expect("a magic for the passes");
    let mut out = Source::new(
        "moe_route_partials_e256_gfx1201_v1.s",
        "Project-owned gfx1201 partials of the qwen4exp router (ADR-0068), one workgroup eight rows and four experts: each lane's sixteen interleaved terms of ADR-0066's product from +0 in ascending order, each term a separate f32 multiply, a router term read once for the eight rows, stored for the router to fold.",
    );
    out.comment("s[4:5] partials out, s[6:7] hidden rows, s[8:9] router, s10 n, s11 rows");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s16 = the first row, s24 = the pass, s17 = the last row");
    out.line(&format!("s_mul_hi_u32 s16, ttmp9, 0x{magic:x}"));
    out.line(&format!("s_lshr_b32 s16, s16, {shift}"));
    out.line(&format!("s_mul_i32 s24, s16, {passes}"));
    out.line("s_sub_u32 s24, ttmp9, s24");
    out.line(&format!("s_lshl_b32 s16, s16, {}", rows.trailing_zeros()));
    out.line("s_sub_u32 s17, s11, 1");
    out.comment("s25 = the rows of this workgroup within the count: a row past them is neither read nor summed");
    out.line("s_sub_u32 s25, s11, s16");
    out.line(&format!("s_min_u32 s25, s25, {rows}"));
    out.comment(
        "v1 = the partial l, v3 = the scored row i (the shared gate's row past the experts)",
    );
    out.line(&format!("v_and_b32 v1, {}, v0", PARTIALS - 1));
    out.line(&format!(
        "v_lshrrev_b32 v2, {}, v0",
        PARTIALS.trailing_zeros()
    ));
    out.line(&format!(
        "s_mul_i32 s26, s24, {QWEN4_ROUTE_PARTIAL_EXPERTS}"
    ));
    out.line("v_add_nc_u32 v3, s26, v2");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {scored}, v3"));
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("s_cbranch_execz .Ldone");
    out.comment("each row's values at its own offset (clamped to the last row)");
    for row in 0..rows {
        out.line(&format!("s_add_u32 s22, s16, {row}"));
        out.line("s_min_u32 s22, s22, s17");
        out.line("s_mul_i32 s22, s22, s10");
        out.line("s_lshl_b32 s22, s22, 2");
        out.line(&format!("v_lshlrev_b32 v{}, 2, v1", offsets + row));
        out.line(&format!("v_add_nc_u32 v{0}, s22, v{0}", offsets + row));
    }
    out.comment("lane (i, l) sums t_j = Wr[i][j] * h[j] for j = l, l + 16, ..., a sum a row");
    out.line("v_mul_lo_u32 v4, v3, s10");
    out.line("v_add_nc_u32 v4, v4, v1");
    out.line("v_lshlrev_b32 v4, 2, v4");
    for row in 0..rows {
        out.line(&format!("v_mov_b32 v{}, 0", sums + row));
    }
    out.line("s_mov_b32 s20, 0");
    out.label(".Lterms");
    for step in 0..UNROLL {
        out.line(&format!(
            "global_load_dword v{}, v4, s[8:9] offset:{}",
            24 + step,
            4 * PARTIALS * step
        ));
    }
    for row in 0..rows {
        if row > 0 {
            out.line(&format!("s_cmp_le_u32 s25, {row}"));
            out.line("s_cbranch_scc1 .Lread");
        }
        for step in 0..UNROLL {
            out.line(&format!(
                "global_load_dword v{}, v{}, s[6:7] offset:{}",
                values + row * UNROLL + step,
                offsets + row,
                4 * PARTIALS * step
            ));
        }
    }
    out.label(".Lread");
    out.line("s_wait_loadcnt 0x0");
    out.comment("each term rounded on its own, then added: never fused");
    for row in 0..rows {
        if row > 0 {
            out.line(&format!("s_cmp_le_u32 s25, {row}"));
            out.line("s_cbranch_scc1 .Lsummed");
        }
        for step in 0..UNROLL {
            let value = values + row * UNROLL + step;
            out.line(&format!("v_mul_f32 v{value}, v{}, v{value}", 24 + step));
            out.line(&format!("v_add_f32 v{0}, v{0}, v{value}", sums + row));
        }
    }
    out.label(".Lsummed");
    let advance = 4 * PARTIALS * UNROLL;
    out.line(&format!("v_add_nc_u32 v4, 0x{advance:x}, v4"));
    for row in 0..rows {
        out.line(&format!(
            "v_add_nc_u32 v{0}, 0x{advance:x}, v{0}",
            offsets + row
        ));
    }
    out.line(&format!("s_add_u32 s20, s20, {}", PARTIALS * UNROLL));
    out.line("s_cmp_lt_u32 s20, s10");
    out.line("s_cbranch_scc1 .Lterms");
    out.line(&format!(
        "v_lshlrev_b32 v7, {}, v3",
        PARTIALS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v7, v7, v1");
    out.line("v_lshlrev_b32 v7, 2, v7");
    out.comment("each row's partials at its place, a row past the count storing none");
    for row in 0..rows {
        out.line(&format!("s_add_u32 s22, s16, {row}"));
        out.line("s_cmp_lt_u32 s22, s11");
        out.line("s_cbranch_scc0 .Ldone");
        out.line(&format!("s_mul_i32 s22, s22, {QWEN4_ROUTE_PARTIAL_BYTES}"));
        out.line("v_add_nc_u32 v8, s22, v7");
        out.line(&format!("global_store_dword v8, v{}, s[4:5]", sums + row));
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Rows one workgroup of [`route_partials_rows`] scores: each lane holds every one of them.
pub const QWEN4_ROUTE_ROWS_ROWS: usize = 8;
/// Experts one lane of [`route_partials_rows`] scores.
const ROUTE_ROWS_EXPERTS: usize = 4;
/// Partials one wave of [`route_partials_rows`] holds of a scored row: four consecutive ones, a quad, the same for
/// every lane of the wave, so the rows' values a step reads are the wave's alone and come through the scalar cache.
const ROUTE_ROWS_QUAD: usize = 4;
/// Waves of a [`route_partials_rows`] workgroup that share a quad: two, each 128 experts.
const ROUTE_ROWS_GROUPS: usize = QWEN4_ROUTE_EXPERTS / (32 * ROUTE_ROWS_EXPERTS);
/// Threads of a [`route_partials_rows`] workgroup: four quads by two groups of 128 experts, a wave each.
pub const QWEN4_ROUTE_ROWS_THREADS: usize = 32 * (PARTIALS / ROUTE_ROWS_QUAD) * ROUTE_ROWS_GROUPS;
const _: () = assert!(
    QWEN4_ROUTE_ROWS_THREADS == 256 && QWEN4_ROUTE_ROWS_ROWS.is_multiple_of(ROUTE_ROWS_GROUPS)
);

/// The products [`route_rows_products`] keeps in flight: a product is added this many pairs after it is made, so no
/// pair waits on the one before it.
const ROUTE_ROWS_DISTANCE: usize = 4;

/// **The products of one step as dual-issue pairs**, in the order of their accumulators: `(acc, a, b)` is
/// `acc += f32(a · b)` (`a` a scalar register, `b` a vector one), the product rounded on its own and then added, never
/// fused. A product is made into a ring of eight registers from `v0` and added [`ROUTE_ROWS_DISTANCE`] pairs later,
/// beside the product made then, so no pair reads what the pair just before it wrote. Ring slot `j` is `v(j xor 1)`:
/// of the other parity than the product's place in the list, whose accumulator (of the list's parity) the same pair
/// writes, and in another bank than slot `j`'s product's `b` (bank `j mod 4`, a partial's quad lane), which the same
/// pair reads. `before[m]` and `after[m]` are lines written before and after the instruction that makes product `m`.
fn route_rows_products(
    out: &mut Source,
    products: &[(usize, usize, usize)],
    before: &[Vec<String>],
    after: &[Vec<String>],
) {
    const RING: usize = 8;
    let slot = |m: usize| (m % RING) ^ 1;
    let distance = ROUTE_ROWS_DISTANCE;
    assert!(products.len() > distance && distance < RING);
    for (m, &(_, a, b)) in products.iter().enumerate() {
        for line in &before[m] {
            out.line(line);
        }
        if m < distance {
            out.line(&format!("v_mul_f32 v{}, s{a}, v{b}", slot(m)));
        } else {
            let (earlier, _, _) = products[m - distance];
            out.line(&format!(
                "v_dual_mul_f32 v{}, s{a}, v{b} :: v_dual_add_f32 v{earlier}, v{earlier}, v{}",
                slot(m),
                slot(m - distance)
            ));
        }
        for line in &after[m] {
            out.line(line);
        }
    }
    let tail = products.len() - distance;
    for (m, &(acc, _, _)) in products.iter().enumerate().skip(tail) {
        out.line(&format!("v_add_f32 v{acc}, v{acc}, v{}", slot(m)));
    }
}

/// **The qwen4exp router's partials for a pass of many rows (a prompt's, or a decode step's of 128 rows or more): one
/// workgroup eight rows and every scored row** (the
/// decode's [`route_partials`] is a workgroup of four experts, so every row was read by all 65 workgroups of its eight
/// rows, a dword a term, and a pass of 1,024 rows took 305 us a layer of the prompt). Wave `w` holds partials
/// `4 (w mod 4) ..+4` (its quad) and its lane `t` experts `128 (w / 4) + 4 t ..+4`, for each of the workgroup's eight
/// rows: a step reads one `b128` of the router an expert into the lane and the quad of each row through the scalar
/// cache, every term a separate `f32` multiply then an add from `+0` in ascending term order, so each partial is
/// [`route_partials`]'s bit for bit (the two programs' words are held equal at every row count by
/// `qwen4_route_device_tests`). The shared gate's row (scored row 256) is summed by every lane of a wave alike, the
/// first group's waves for rows 0 to 3, the second's for 4 to 7, and stored by the first lane. A row at or past the
/// count reads the last row and stores nothing. Kernarg block: [`route_partials`]'s; the grid is a workgroup every
/// eight rows.
#[must_use]
pub fn route_partials_rows() -> String {
    let rows = QWEN4_ROUTE_ROWS_ROWS;
    let experts = ROUTE_ROWS_EXPERTS;
    let quad = ROUTE_ROWS_QUAD;
    let shared_rows = rows / ROUTE_ROWS_GROUPS;
    // scalar registers: a row's quad at `s[36 + 32 set + 4r]` (two sets taken in turn, a step ahead), each row's
    // address `s[20 + 2r]`, the step's offset s12
    let row_quad = |set: usize, row: usize| 36 + 32 * set + quad * row;
    // vector registers: the router's quads from v16 (bank c), the shared gate's quad v32 (bank c), its sums from v36
    // and every other sum from v52, the sum of (row r, expert i, partial c) at `52 + 16 r + 4 i + c`, so a product
    // list in register order alternates even and odd; the router's addresses past the sums
    let (router, shared_router, shared_sums, sums) = (16, 32, 36, 52);
    let addresses = sums + rows * experts * quad;
    assert!(addresses + experts <= 256 && row_quad(1, rows) <= 100);
    let acc = |row: usize, expert: usize, c: usize| sums + quad * (experts * row + expert) + c;
    let mut out = Source::new(
        "moe_route_partials_e256_rows_gfx1201_v1.s",
        "Project-owned gfx1201 partials of the qwen4exp router (ADR-0068) for a pass of 128 rows or more (a prompt's or a decode step's), one workgroup eight rows and every scored row: a wave one quad of partials, a lane four experts, the rows' quads through the scalar cache, each term a separate f32 multiply then an add from +0 in ascending order, dual-issued four products apart, the loads a step ahead, the decode program's partials bit for bit.",
    );
    out.comment("s[4:5] partials out, s[6:7] hidden rows, s[8:9] router, s10 n, s11 rows");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_wait_kmcnt 0x0");
    out.comment("s14 = the first row, s15 = the last row, s16 = a row's bytes");
    out.line(&format!("s_lshl_b32 s14, ttmp9, {}", rows.trailing_zeros()));
    out.line("s_sub_u32 s15, s11, 1");
    out.line("s_lshl_b32 s16, s10, 2");
    out.comment("s[20 + 2r] = row r of the workgroup (clamped to the last row)");
    for row in 0..rows {
        out.line(&format!("s_add_u32 s19, s14, {row}"));
        out.line("s_min_u32 s19, s19, s15");
        out.line("s_mul_i32 s19, s19, s16");
        out.line(&format!("s_add_u32 s{}, s6, s19", 20 + 2 * row));
        out.line(&format!("s_addc_u32 s{}, s7, 0", 21 + 2 * row));
    }
    out.comment(
        "s17 = the wave's quad q, s18 = its group g; s12 = 16 q, the step's offset into a row",
    );
    out.line("v_lshrrev_b32 v7, 5, v0");
    out.line("v_readfirstlane_b32 s19, v7");
    out.line(&format!("s_and_b32 s17, s19, {}", PARTIALS / quad - 1));
    out.line(&format!(
        "s_lshr_b32 s18, s19, {}",
        (PARTIALS / quad).trailing_zeros()
    ));
    out.line("s_lshl_b32 s12, s17, 4");
    out.comment("v6 = the lane's first expert e = 128 g + 4 t; v[180 + i] = the router's address of expert e + i at the step");
    out.line("v_and_b32 v5, 31, v0");
    out.line(&format!(
        "v_lshlrev_b32 v6, {}, v5",
        experts.trailing_zeros()
    ));
    out.line("s_lshl_b32 s19, s18, 7");
    out.line("v_add_nc_u32 v6, s19, v6");
    for expert in 0..experts {
        let at = addresses + expert;
        out.line(&format!("v_add_nc_u32 v{at}, {expert}, v6"));
        out.line(&format!("v_mul_lo_u32 v{at}, v{at}, s16"));
        out.line(&format!("v_add_nc_u32 v{at}, s12, v{at}"));
    }
    out.comment("v11 = the shared gate's address at the step (row 256), v8 = where the lane's quads land, 64 e + 16 q");
    out.line(&format!("s_mul_i32 s19, s16, {QWEN4_ROUTE_EXPERTS}"));
    out.line("s_add_u32 s19, s19, s12");
    out.line("v_mov_b32 v11, s19");
    out.line(&format!(
        "v_lshlrev_b32 v8, {}, v6",
        (PARTIALS * 4).trailing_zeros()
    ));
    out.line("v_add_nc_u32 v8, s12, v8");
    for register in
        (sums..sums + rows * experts * quad).chain(shared_sums..shared_sums + shared_rows * quad)
    {
        out.line(&format!("v_mov_b32 v{register}, 0"));
    }
    let step = 4 * PARTIALS;
    let router_load = |expert: usize| {
        let at = router + quad * expert;
        vec![
            format!(
                "global_load_dwordx4 v[{at}:{}], v{}, s[8:9]",
                at + 3,
                addresses + expert
            ),
            format!("v_add_nc_u32 v{0}, {step}, v{0}", addresses + expert),
        ]
    };
    let shared_load = || {
        vec![
            format!(
                "global_load_dwordx4 v[{shared_router}:{}], v11, s[8:9]",
                shared_router + 3
            ),
            format!("v_add_nc_u32 v11, {step}, v11"),
        ]
    };
    let row_loads = |out: &mut Source, set: usize| {
        for row in 0..rows {
            out.line(&format!(
                "s_load_dwordx4 s[{}:{}], s[{}:{}], s12",
                row_quad(set, row),
                row_quad(set, row) + 3,
                20 + 2 * row,
                21 + 2 * row
            ));
        }
        out.line(&format!("s_add_u32 s12, s12, {step}"));
    };
    out.comment("the first step's loads: the router's quads in order (five in flight from here on), the rows' quads");
    for expert in 0..experts {
        for line in router_load(expert) {
            out.line(&line);
        }
    }
    for line in shared_load() {
        out.line(&line);
    }
    row_loads(&mut out, 0);
    out.comment("s13 = the steps (an even count)");
    out.line(&format!(
        "s_lshr_b32 s13, s10, {}",
        PARTIALS.trailing_zeros()
    ));
    let in_flight = experts + 1;
    for group in 0..ROUTE_ROWS_GROUPS {
        let label = format!(".Lgroup{group}");
        out.label(&label);
        if group + 1 < ROUTE_ROWS_GROUPS {
            out.line(&format!("s_cmp_eq_u32 s18, {group}"));
            out.line(&format!("s_cbranch_scc0 .Lgroup{}", group + 1));
        }
        // a step over scalar set `set`: products expert by expert, each expert's next quad asked for once its last
        // product has read it; `last` asks for nothing past the rows' end
        let body = |out: &mut Source, set: usize, last: bool| {
            let mut list = Vec::new();
            for expert in 0..experts {
                for row in 0..rows {
                    for c in 0..quad {
                        list.push((
                            acc(row, expert, c),
                            row_quad(set, row) + c,
                            router + quad * expert + c,
                        ));
                    }
                }
            }
            for j in 0..shared_rows {
                for c in 0..quad {
                    list.push((
                        shared_sums + quad * j + c,
                        row_quad(set, group * shared_rows + j) + c,
                        shared_router + c,
                    ));
                }
            }
            let per_expert = rows * quad;
            let mut before = vec![Vec::new(); list.len()];
            let mut after = vec![Vec::new(); list.len()];
            for part in 0..=experts {
                let first = part * per_expert;
                // the oldest quad in flight is this part's: wait for it alone, the rest may still be on their way
                let left = if last {
                    in_flight - 1 - part
                } else {
                    in_flight - 1
                };
                before[first].push(format!("s_wait_loadcnt 0x{left:x}"));
                if !last {
                    let end = if part < experts {
                        first + per_expert
                    } else {
                        list.len()
                    } - 1;
                    after[end] = if part < experts {
                        router_load(part)
                    } else {
                        shared_load()
                    };
                }
            }
            out.comment("this step's rows' quads (asked a step ago), then the next step's into the other set");
            out.line("s_wait_kmcnt 0x0");
            if !last {
                row_loads(out, 1 - set);
            }
            out.comment("each term rounded on its own, then added: never fused");
            route_rows_products(out, &list, &before, &after);
        };
        out.label(&format!("{label}_turn"));
        out.line("s_cmp_le_u32 s13, 2");
        out.line(&format!("s_cbranch_scc1 {label}_tail"));
        body(&mut out, 0, false);
        body(&mut out, 1, false);
        out.line("s_sub_u32 s13, s13, 2");
        out.line(&format!("s_branch {label}_turn"));
        out.label(&format!("{label}_tail"));
        out.comment("the last two steps, the last asking for nothing");
        body(&mut out, 0, false);
        body(&mut out, 1, true);
        out.comment("the first lane: the shared gate's quads of the group's rows, a row past the count storing none");
        out.line("s_mov_b32 s30, exec_lo");
        out.line("s_mov_b32 exec_lo, 1");
        out.line("s_lshl_b32 s19, s17, 4");
        out.line("v_mov_b32 v9, s19");
        for j in 0..shared_rows {
            let row = group * shared_rows + j;
            out.line(&format!("s_add_u32 s19, s14, {row}"));
            out.line("s_cmp_lt_u32 s19, s11");
            out.line(&format!("s_cbranch_scc0 {label}_shared_done"));
            out.line(&format!("s_mul_i32 s19, s19, {QWEN4_ROUTE_PARTIAL_BYTES}"));
            out.line(&format!(
                "s_add_u32 s19, s19, 0x{:x}",
                QWEN4_ROUTE_EXPERTS * PARTIALS * 4
            ));
            out.line("s_add_u32 s24, s4, s19");
            out.line("s_addc_u32 s25, s5, 0");
            let at = shared_sums + quad * j;
            out.line(&format!(
                "global_store_dwordx4 v9, v[{at}:{}], s[24:25]",
                at + 3
            ));
        }
        out.label(&format!("{label}_shared_done"));
        out.line("s_mov_b32 exec_lo, s30");
        out.line("s_branch .Lstore");
    }
    out.label(".Lstore");
    out.comment("each row's quads at its place, a row past the count storing none");
    for row in 0..rows {
        out.line(&format!("s_add_u32 s19, s14, {row}"));
        out.line("s_cmp_lt_u32 s19, s11");
        out.line("s_cbranch_scc0 .Ldone");
        out.line(&format!("s_mul_i32 s19, s19, {QWEN4_ROUTE_PARTIAL_BYTES}"));
        out.line("s_add_u32 s24, s4, s19");
        out.line("s_addc_u32 s25, s5, 0");
        for expert in 0..experts {
            let at = acc(row, expert, 0);
            out.line(&format!(
                "global_store_dwordx4 v8, v[{at}:{}], s[24:25] offset:{}",
                at + 3,
                expert * PARTIALS * 4
            ));
        }
    }
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The router, the top-eight selection and the weights of one row a workgroup.**
///
/// Kernarg block: `0x00` the routes out (a row's sixteen words: its eight experts in ascending
/// index, then their eight `f32` weights), `0x08` the hidden rows (`f32`, `n` a row), `0x10` the
/// router (`f32`, expert-major, `n` a row), `0x18` `n` (a multiple of 256), `0x1c` the flags (bit 0:
/// normalise the chosen weights by their own sum), `0x20` the routed scale's `f32` bits, `0x28` the
/// logits out (sixty-four `f32` a row) or zero for none. The grid is one workgroup a row.
#[must_use]
pub fn route() -> String {
    route_for(ROUTE_EXPERTS, false)
}

/// [`route`] over `experts` experts (a power of two of at most [`ROUTE_THREADS`]); with `shared_logit`, the row of
/// the router past the last expert is scored too and its raw logit written to `0x30`'s address (one `f32` a row),
/// the qwen4exp shared expert's gate (ADR-0068), which the selection never reads.
#[must_use]
pub fn route_for(experts: usize, shared_logit: bool) -> String {
    let lds = RouteLds::of(experts + usize::from(shared_logit));
    let scored = experts + usize::from(shared_logit);
    let (file, description) = if experts == ROUTE_EXPERTS && !shared_logit {
        ("moe_route_gfx1201_v1.s", "sixty-four logits")
    } else {
        (
            "moe_route_e256_shared_gfx1201_v1.s",
            "the qwen4exp router (ADR-0068): two hundred and fifty-six logits and the shared expert's gate logit beside them, each",
        )
    };
    let mut out = Source::new(
        file,
        &format!(
            "Project-owned gfx1201 router of the routed feed-forward (ADR-0066), one workgroup a row: {description} as ADR-0066's product (each term a separate f32 multiply, sixteen interleaved partials from +0 in ascending order, the halving tree), the top eight by descending value with equal values by ascending index and NaN below every number, the chosen written in ascending expert index with p = f32(e / Z), e = f32(tenta-exp v1 (f64(logit - m))) in binary64 without fused multiply-add, Z the ascending sum of every expert's e or of the chosen ones' under the normalisation flag, then w = f32(p * scale); denormals kept."
        ),
    );
    out.comment("s[4:5] routes, s[6:7] hidden rows, s[8:9] router, s10 n, s11 flags, s12 scale,");
    out.comment("s[14:15] logits or zero");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[8:11], s[0:1], 0x10");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_load_dwordx2 s[14:15], s[0:1], 0x28");
    if shared_logit {
        out.comment("s[26:27] the shared expert's gate logits (one f32 a row)");
        out.line("s_load_dwordx2 s[26:27], s[0:1], 0x30");
    }
    out.line("s_waitcnt lgkmcnt(0)");
    load_constants(&mut out);
    out.comment("s16 = the row; s[18:19] = its hidden values");
    out.line("s_mov_b32 s16, ttmp9");
    out.line("s_mul_i32 s22, s16, s10");
    out.line("s_lshl_b32 s22, s22, 2");
    out.line("s_add_u32 s18, s6, s22");
    out.line("s_addc_u32 s19, s7, 0");
    let half = ROUTE_THREADS / PARTIALS;
    let passes = scored.div_ceil(half);
    if shared_logit {
        out.comment("the sixteen partials of every scored row from `route_partials`, the row's in pass order, into the");
        out.comment("local partials: s[28:29] = this row's");
        out.line("s_load_dwordx2 s[28:29], s[0:1], 0x38");
        out.line("s_wait_kmcnt 0x0");
        out.line(&format!("s_mul_i32 s22, s16, {}", scored * PARTIALS * 4));
        out.line("s_add_u32 s28, s28, s22");
        out.line("s_addc_u32 s29, s29, 0");
        let words = scored * PARTIALS;
        let whole = words / ROUTE_THREADS;
        out.comment(
            "every whole chunk of the workgroup's width loaded before one wait, then stored",
        );
        out.line("v_lshlrev_b32 v3, 2, v0");
        for chunk in 0..whole {
            out.line(&format!(
                "global_load_dword v{}, v3, s[28:29] offset:{}",
                24 + chunk,
                chunk * ROUTE_THREADS * 4
            ));
        }
        out.line("s_wait_loadcnt 0x0");
        for chunk in 0..whole {
            out.line(&format!(
                "ds_store_b32 v3, v{} offset:{}",
                24 + chunk,
                lds.partials + chunk * ROUTE_THREADS * 4
            ));
        }
        if !words.is_multiple_of(ROUTE_THREADS) {
            out.line(&format!(
                "v_cmp_gt_u32 vcc_lo, {}, v0",
                words % ROUTE_THREADS
            ));
            out.line("s_and_saveexec_b32 s30, vcc_lo");
            out.line(&format!(
                "global_load_dword v4, v3, s[28:29] offset:{}",
                whole * ROUTE_THREADS * 4
            ));
            out.line("s_wait_loadcnt 0x0");
            out.line(&format!(
                "ds_store_b32 v3, v4 offset:{}",
                lds.partials + whole * ROUTE_THREADS * 4
            ));
            out.line("s_mov_b32 exec_lo, s30");
        }
    } else {
        score_passes(&mut out, experts, 0..passes, |out| {
            out.line(&format!("ds_store_b32 v7, v6 offset:{}", lds.partials));
        });
    }
    barrier(&mut out);

    out.comment("one lane an expert: the halving tree, the logit and its selection key");
    expert_lanes(&mut out, experts, ".Lkeys_done");
    out.line(&format!(
        "v_lshlrev_b32 v7, {}, v0",
        (PARTIALS * 4).trailing_zeros()
    ));
    for quad in 0..4 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v7 offset:{}",
            24 + 4 * quad,
            27 + 4 * quad,
            lds.partials + 16 * quad
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.comment("eight[k] = a[k] + a[k + 8], four[k] = eight[k] + eight[k + 4],");
    out.comment("two = (four[0] + four[2], four[1] + four[3]), logit = two[0] + two[1]");
    for k in 0..8 {
        out.line(&format!("v_add_f32 v{}, v{}, v{}", 40 + k, 24 + k, 32 + k));
    }
    for k in 0..4 {
        out.line(&format!("v_add_f32 v{}, v{}, v{}", 48 + k, 40 + k, 44 + k));
    }
    out.line("v_add_f32 v52, v48, v50");
    out.line("v_add_f32 v53, v49, v51");
    out.line("v_add_f32 v5, v52, v53");
    out.line("v_lshlrev_b32 v7, 2, v0");
    out.line(&format!("ds_store_b32 v7, v5 offset:{}", lds.logits));
    out.line("s_cmp_eq_u64 s[14:15], 0");
    out.line("s_cbranch_scc1 .Lno_logits");
    out.line(&format!(
        "s_lshl_b32 s21, s16, {}",
        (experts * 4).trailing_zeros()
    ));
    out.line("v_add_nc_u32 v8, s21, v7");
    out.line("global_store_dword v8, v5, s[14:15]");
    out.label(".Lno_logits");
    out.comment(
        "The key orders numbers by value with -0 equal to +0 and every NaN below them: the",
    );
    out.comment(
        "value plus +0, its bits flipped to an unsigned order, NaN zero. Below it the index",
    );
    out.comment("reversed, so a larger key64 is an earlier rank and equal values rank by index.");
    out.line("v_cmp_u_f32_e64 s31, v5, v5");
    out.line("v_add_f32 v6, 0, v5");
    out.line("v_ashrrev_i32 v8, 31, v6");
    out.line("v_or_b32 v8, 0x80000000, v8");
    out.line("v_xor_b32 v6, v6, v8");
    out.line("v_cndmask_b32_e64 v6, v6, 0, s31");
    out.line(&format!(
        "v_lshrrev_b32 v9, {}, v6",
        32 - experts.trailing_zeros()
    ));
    out.line(&format!(
        "v_lshlrev_b32 v8, {}, v6",
        experts.trailing_zeros()
    ));
    out.line(&format!("v_sub_nc_u32 v10, {}, v0", experts - 1));
    out.line("v_or_b32 v8, v8, v10");
    out.line("v_lshlrev_b32 v10, 3, v0");
    out.line(&format!("ds_store_b64 v10, v[8:9] offset:{}", lds.keys));
    out.label(".Lkeys_done");
    out.line("s_mov_b32 exec_lo, s30");
    if shared_logit {
        out.comment("the lane past the experts folds the shared gate's partials by the same tree, raw logit out");
        out.line(&format!("v_cmp_eq_u32 vcc_lo, {experts}, v0"));
        out.line("s_and_saveexec_b32 s30, vcc_lo");
        out.line("s_cbranch_execz .Lshared_done");
        out.line(&format!(
            "v_lshlrev_b32 v7, {}, v0",
            (PARTIALS * 4).trailing_zeros()
        ));
        for quad in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v7 offset:{}",
                24 + 4 * quad,
                27 + 4 * quad,
                lds.partials + 16 * quad
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for k in 0..8 {
            out.line(&format!("v_add_f32 v{}, v{}, v{}", 40 + k, 24 + k, 32 + k));
        }
        for k in 0..4 {
            out.line(&format!("v_add_f32 v{}, v{}, v{}", 48 + k, 40 + k, 44 + k));
        }
        out.line("v_add_f32 v52, v48, v50");
        out.line("v_add_f32 v53, v49, v51");
        out.line("v_add_f32 v5, v52, v53");
        out.line("s_lshl_b32 s21, s16, 2");
        out.line("v_mov_b32 v8, s21");
        out.line("global_store_dword v8, v5, s[26:27]");
        out.label(".Lshared_done");
        out.line("s_mov_b32 exec_lo, s30");
    }
    barrier(&mut out);

    out.comment("rank = how many keys are larger; the first-ranked expert's logit is m");
    out.comment("eight compares a mask each, then eight sums that take a mask as their carry: one wait a group");
    expert_lanes(&mut out, experts, ".Lrank_done");
    out.line("v_mov_b32 v12, 0");
    out.line("v_mov_b32 v11, 0");
    for group in 0..experts / 8 {
        for quad in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v12 offset:{}",
                24 + 4 * quad,
                27 + 4 * quad,
                lds.keys + 64 * group + 16 * quad
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for (k, mask) in RANK_MASKS.iter().enumerate() {
            out.line(&format!(
                "v_cmp_gt_u64_e64 s{mask}, v[{}:{}], v[8:9]",
                24 + 2 * k,
                25 + 2 * k
            ));
        }
        for mask in RANK_MASKS {
            out.line(&format!("v_add_co_ci_u32_e64 v11, null, 0, v11, s{mask}"));
        }
    }
    out.line(&format!("ds_store_b32 v7, v11 offset:{}", lds.ranks));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v11");
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line(&format!("ds_store_b32 v12, v5 offset:{}", lds.peak));
    out.line("s_mov_b32 exec_lo, s31");
    out.label(".Lrank_done");
    out.line("s_mov_b32 exec_lo, s30");
    barrier(&mut out);

    if shared_logit {
        chosen_tail(&mut out, experts, lds, shared_logit);
    }
    out.comment("e = f32(tenta-exp(f64(f32(logit - m)))) of every expert");
    expert_lanes(&mut out, experts, ".Lexp_done");
    out.line("v_mov_b32 v23, v11");
    out.line("v_mov_b32 v12, 0");
    out.line(&format!("ds_load_b32 v13, v12 offset:{}", lds.peak));
    out.line("s_wait_dscnt 0x0");
    out.line("v_sub_f32 v5, v5, v13");
    out.line("v_cvt_f64_f32 v[6:7], v5");
    tenta_exp(&mut out);
    out.line("v_cvt_f32_f64 v24, v[14:15]");
    out.line("v_lshlrev_b32 v7, 2, v0");
    out.line(&format!("ds_store_b32 v7, v24 offset:{}", lds.exponentials));
    out.label(".Lexp_done");
    out.line("s_mov_b32 exec_lo, s30");
    barrier(&mut out);

    out.comment("Every lane folds the same sums from +0 in ascending expert index: Z over every");
    out.comment(
        "expert (v25) and over the chosen (v26, a skipped term adds +0, exact on a sum that",
    );
    out.comment("is never -0); v27 = the chosen experts below this lane's, its slot.");
    expert_lanes(&mut out, experts, ".Lweights_done");
    out.line("v_mov_b32 v12, 0");
    out.line("v_mov_b32 v25, 0");
    out.line("v_mov_b32 v26, 0");
    out.line("v_mov_b32 v27, 0");
    for group in 0..experts / 16 {
        for quad in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v12 offset:{}",
                28 + 4 * quad,
                31 + 4 * quad,
                lds.ranks + 64 * group + 16 * quad
            ));
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v12 offset:{}",
                44 + 4 * quad,
                47 + 4 * quad,
                lds.exponentials + 64 * group + 16 * quad
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for k in 0..16 {
            let expert = 16 * group + k;
            out.line(&format!("v_add_f32 v25, v25, v{}", 44 + k));
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v{}", 28 + k));
            out.line(&format!("v_cndmask_b32_e64 v60, 0, v{}, vcc_lo", 44 + k));
            out.line("v_add_f32 v26, v26, v60");
            out.line(&format!("v_cmp_lt_u32_e64 s32, {expert}, v0"));
            out.line("s_and_b32 s32, s32, vcc_lo");
            out.line("v_cndmask_b32_e64 v60, 0, 1, s32");
            out.line("v_add_nc_u32 v27, v27, v60");
        }
    }
    out.comment("Z: the chosen ones' sum under the flag, every expert's otherwise");
    out.line("s_bitcmp1_b32 s11, 0");
    out.line("s_cselect_b32 s33, -1, 0");
    out.line("v_cndmask_b32_e64 v61, v25, v26, s33");
    out.comment("the chosen lanes: p = e / Z correctly rounded, w = p * scale, at the lane's slot");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v23"));
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    divide_f32(&mut out, 62, 24, 61, [63, 64, 65, 66, 67]);
    out.line("v_mul_f32 v62, s12, v62");
    out.line(&format!(
        "s_lshl_b32 s21, s16, {}",
        (2 * ROUTE_TOP_K * 4).trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v63, 2, v27");
    out.line("v_add_nc_u32 v63, s21, v63");
    out.line("global_store_dword v63, v0, s[4:5]");
    out.line(&format!(
        "global_store_dword v63, v62, s[4:5] offset:{}",
        4 * ROUTE_TOP_K
    ));
    out.line("s_mov_b32 exec_lo, s31");
    out.label(".Lweights_done");
    out.line("s_mov_b32 exec_lo, s30");
    out.line("s_endpgm");
    out.finish()
}

/// **The renormalised route's tail over its chosen experts alone** (the qwen4exp router, whose weights are always
/// normalised by the chosen ones' sum): under the flag, only the eight chosen lanes take their exponential, the chosen
/// experts' indices are laid out by rank and each chosen lane finds its slot (the chosen below its index) and lays its
/// exponential there, so `Z` is the chosen ones' sum in ascending expert index from `+0` — the full fold's `Z`, whose
/// every skipped term added `+0` to a sum that is never `-0` — and each weight the full tail's, bit for bit. Without the
/// flag the program falls through to the full tail. Reads `v5` the lane's logit, `v11` its rank; ends the program.
fn chosen_tail(out: &mut Source, experts: usize, lds: RouteLds, sort: bool) {
    let (indices, sorted) = (lds.logits, lds.logits + 4 * ROUTE_TOP_K);
    out.comment("the flag's tail over the chosen experts alone; without it the full tail below");
    out.line("s_bitcmp1_b32 s11, 0");
    out.line("s_cbranch_scc0 .Lchosen_skipped");
    out.comment("each chosen lane: its exponential, its index at its rank");
    expert_lanes(out, experts, ".Lchosen_exp_done");
    out.comment("every expert lane's rank in v23: the exponential takes v11");
    out.line("v_mov_b32 v23, v11");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v23"));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lchosen_exp_done");
    out.line("v_mov_b32 v12, 0");
    out.line(&format!("ds_load_b32 v13, v12 offset:{}", lds.peak));
    out.line("s_wait_dscnt 0x0");
    out.line("v_sub_f32 v5, v5, v13");
    out.line("v_cvt_f64_f32 v[6:7], v5");
    tenta_exp(out);
    out.line("v_cvt_f32_f64 v24, v[14:15]");
    out.line("v_lshlrev_b32 v7, 2, v23");
    out.line(&format!("ds_store_b32 v7, v0 offset:{indices}"));
    out.label(".Lchosen_exp_done");
    out.line("s_mov_b32 exec_lo, s30");
    barrier(out);
    out.comment(
        "each chosen lane: its slot, the chosen indices below its own, and its exponential there",
    );
    expert_lanes(out, experts, ".Lchosen_slot_done");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v23"));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lchosen_slot_done");
    out.line("v_mov_b32 v12, 0");
    out.line(&format!("ds_load_b128 v[28:31], v12 offset:{indices}"));
    out.line(&format!(
        "ds_load_b128 v[32:35], v12 offset:{}",
        indices + 16
    ));
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v27, 0");
    for k in 0..ROUTE_TOP_K {
        out.line(&format!("v_cmp_lt_u32 vcc_lo, v{}, v0", 28 + k));
        out.line("v_cndmask_b32_e64 v60, 0, 1, vcc_lo");
        out.line("v_add_nc_u32 v27, v27, v60");
    }
    out.line("v_lshlrev_b32 v7, 2, v27");
    out.line(&format!("ds_store_b32 v7, v24 offset:{sorted}"));
    out.label(".Lchosen_slot_done");
    out.line("s_mov_b32 exec_lo, s30");
    barrier(out);
    out.comment("each chosen lane: Z the chosen ones' sum in ascending index from +0, p = e / Z, w = p * scale");
    expert_lanes(out, experts, ".Lchosen_done");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v23"));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lchosen_done");
    out.line("v_mov_b32 v12, 0");
    out.line(&format!("ds_load_b128 v[28:31], v12 offset:{sorted}"));
    out.line(&format!(
        "ds_load_b128 v[32:35], v12 offset:{}",
        sorted + 16
    ));
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v61, 0");
    for k in 0..ROUTE_TOP_K {
        out.line(&format!("v_add_f32 v61, v61, v{}", 28 + k));
    }
    divide_f32(out, 62, 24, 61, [63, 64, 65, 66, 67]);
    out.line("v_mul_f32 v62, s12, v62");
    out.line(&format!(
        "s_lshl_b32 s21, s16, {}",
        (2 * ROUTE_TOP_K * 4).trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v63, 2, v27");
    out.line("v_add_nc_u32 v63, s21, v63");
    out.line("global_store_dword v63, v0, s[4:5]");
    out.line(&format!(
        "global_store_dword v63, v62, s[4:5] offset:{}",
        4 * ROUTE_TOP_K
    ));
    if sort {
        one_row_sort_chosen(out);
    }
    out.label(".Lchosen_done");
    if sort {
        one_row_sort_rest(out, experts);
    }
    out.line("s_endpgm");
    out.label(".Lchosen_skipped");
}

/// **The sort of a one-row pass, written by its route** (the decode fusion series; `0x40` nonzero, the host's word
/// that the pass is one row): a row's slots are its chosen experts in ascending index, so slot `s` is tile `s`, the
/// pair `s` lands on sorted row `16 s` and every other word is [`group_e256`]'s at one row: the tile table's `s`-th
/// word the expert and the rest empty up to its length, each tile's fifteen rows past its pair and every row past the
/// eighth tile padding, an expert's count one where chosen and zero elsewhere. `MoeGroupE256`'s words, so its dispatch
/// is gone. Kernarg: `0x40` the tile table, `0x48` the slots, `0x50` the places, `0x58` the counts, `0x60` the table's
/// length. Each chosen lane (`v27` its slot, `v0` its expert) writes its own words here.
fn one_row_sort_chosen(out: &mut Source) {
    out.comment(
        "a one-row pass's sort: this slot's tile, its pair's sorted row and the row's pair",
    );
    out.line("s_load_dwordx8 s[80:87], s[0:1], 0x40");
    out.line("s_load_dword s88, s[0:1], 0x60");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u64 s[80:81], 0");
    out.line("s_cbranch_scc1 .Lchosen_done");
    out.comment("the pair p = row * 8 + slot is tile p (a pair a tile, row-major)");
    out.line(&format!(
        "s_lshl_b32 s89, s16, {}",
        ROUTE_TOP_K.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v66, s89, v27");
    out.line("v_lshlrev_b32 v63, 2, v66");
    out.line("global_store_dword v63, v0, s[80:81]");
    out.line(&format!(
        "v_lshlrev_b32 v64, {}, v66",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("global_store_dword v63, v64, s[84:85]");
    out.line("v_lshlrev_b32 v65, 2, v64");
    out.line("global_store_dword v65, v66, s[82:83]");
}

/// [`one_row_sort_chosen`]'s other words, by every lane: the counts, the table past the chosen and the padding rows.
fn one_row_sort_rest(out: &mut Source, experts: usize) {
    out.line("s_mov_b32 exec_lo, s30");
    out.line("s_load_dwordx8 s[80:87], s[0:1], 0x40");
    out.line("s_load_dword s88, s[0:1], 0x60");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u64 s[80:81], 0");
    out.line("s_cbranch_scc1 .Lsorted");
    out.comment("an expert's count: one where chosen (its rank below eight), zero elsewhere; no counts at zero (a pass");
    out.comment(
        "of several rows, each row's workgroup laying out its own pairs, writes only those)",
    );
    out.line("v_lshlrev_b32 v61, 2, v0");
    out.line("s_cmp_eq_u64 s[86:87], 0");
    out.line("s_cbranch_scc1 .Lcounted");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {experts}, v0"));
    out.line("s_and_saveexec_b32 s31, vcc_lo");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {ROUTE_TOP_K}, v23"));
    out.line("v_cndmask_b32_e64 v60, 0, 1, vcc_lo");
    out.line("global_store_dword v61, v60, s[86:87]");
    out.line("s_mov_b32 exec_lo, s31");
    out.label(".Lcounted");
    out.comment("the table past the eight chosen tiles empty, to its length");
    out.line("v_mov_b32 v62, -1");
    out.line(&format!("v_cmp_le_u32 vcc_lo, {ROUTE_TOP_K}, v0"));
    out.line("v_cmp_gt_u32_e64 s32, s88, v0");
    out.line("s_and_b32 s32, s32, vcc_lo");
    out.line("s_and_saveexec_b32 s31, s32");
    out.line("global_store_dword v61, v62, s[80:81]");
    out.line("s_mov_b32 exec_lo, s31");
    out.comment("every sorted row but the chosen tiles' first a padding row, to the table's rows");
    out.line(&format!(
        "s_lshl_b32 s33, s88, {}",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_cmp_gt_u32_e64 s32, s33, v0");
    out.line(&format!("v_and_b32 v60, {}, v0", EXPERT_TILE_ROWS - 1));
    out.line("v_cmp_ne_u32 vcc_lo, 0, v60");
    out.line("s_mov_b32 s34, vcc_lo");
    out.line(&format!(
        "v_cmp_le_u32 vcc_lo, {}, v0",
        ROUTE_TOP_K * EXPERT_TILE_ROWS
    ));
    out.line("s_or_b32 s34, s34, vcc_lo");
    out.line("s_and_b32 s32, s32, s34");
    out.line("s_and_saveexec_b32 s31, s32");
    out.line("global_store_dword v61, v62, s[82:83]");
    out.line("s_mov_b32 exec_lo, s31");
    out.label(".Lsorted");
}

/// **The counting sort of a pass's pairs by expert, one workgroup a pass.**
///
/// Kernarg block: `0x00` the routes (as [`route`] writes them), `0x08` the tile table (one expert
/// a tile, `u32::MAX` past the last), `0x10` the slots (sixteen a tile: the pair `t * 8 + s` a
/// sorted row holds, `u32::MAX` for a padding row), `0x18` where each pair landed (`8 T` words: its
/// sorted row), `0x20` the rows `T`, `0x24` the tile table's length `C` (a power of two of at least
/// `ceil(8 T / 16) + 64`), `0x28` the per-expert counts out. The grid is one workgroup.
///
/// Expert `e`'s pairs are its tiles' rows in ascending `(t, s)`; its first tile is the sum of the
/// tiles of the experts below it. Each lane walks the pass twice, counting then placing, so no two
/// lanes ever write one word and no order depends on timing.
#[must_use]
pub fn group() -> String {
    let experts = ROUTE_EXPERTS;
    let mut out = Source::new(
        "moe_group_gfx1201_v1.s",
        "Project-owned gfx1201 counting sort of a pass's (row, slot) pairs by expert (ADR-0066): one workgroup, one lane an expert, each lane counting its pairs, the tiles of sixteen rows laid out by an ascending prefix over the experts, then each lane placing its pairs in ascending (row, slot) order, so the tile table, the sorted rows and every pair's place are a function of the routes alone; integers only, no atomics.",
    );
    out.comment("s[4:5] routes, s[6:7] tiles, s[8:9] slots, s[10:11] places, s12 rows, s13 tiles,");
    out.comment("s[14:15] counts");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("every tile empty and every slot a padding row");
    out.line("v_mov_b32 v1, -1");
    out.line("v_mov_b32 v2, -1");
    out.line("v_mov_b32 v3, -1");
    out.line("v_mov_b32 v4, -1");
    out.line("v_lshlrev_b32 v5, 2, v0");
    out.line("s_mov_b32 s16, 0");
    out.label(".Lfill_tiles");
    out.line("global_store_dword v5, v1, s[6:7]");
    out.line(&format!("v_add_nc_u32 v5, 0x{:x}, v5", 4 * experts));
    out.line(&format!("s_add_u32 s16, s16, {experts}"));
    out.line("s_cmp_lt_u32 s16, s13");
    out.line("s_cbranch_scc1 .Lfill_tiles");
    out.line("v_lshlrev_b32 v5, 4, v0");
    out.line(&format!(
        "s_lshl_b32 s17, s13, {}",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("s_mov_b32 s16, 0");
    out.label(".Lfill_slots");
    out.line("global_store_dwordx4 v5, v[1:4], s[8:9]");
    out.line(&format!("v_add_nc_u32 v5, 0x{:x}, v5", 16 * experts));
    out.line(&format!("s_add_u32 s16, s16, {}", 4 * experts));
    out.line("s_cmp_lt_u32 s16, s17");
    out.line("s_cbranch_scc1 .Lfill_slots");
    out.line("s_wait_storecnt 0x0");
    barrier(&mut out);

    // **The routes are walked eight rows a load**: a row's eight experts are a scalar load each, and
    // walking them one row at a time waited out every load in turn (a 256-row sub-pass waited 512
    // loads, two walks of 256). Eight rows' loads are issued before one wait, each row's body then
    // reads its own eight registers in row order, and a remainder of fewer than eight rows is
    // walked one at a time as before: every lane visits the rows in ascending order either way, so
    // the counts, the tiles, the sorted rows and the places are the same words.
    let walk = |out: &mut Source, label: &str, body: &dyn Fn(&mut Source, usize, usize, &str)| {
        out.line("s_mov_b32 s16, 0");
        out.line("s_mov_b64 s[18:19], s[4:5]");
        out.line(&format!(
            "s_lshr_b32 s23, s12, {}",
            WALK_ROWS.trailing_zeros()
        ));
        out.line("s_cmp_eq_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 {label}_tail"));
        out.label(&format!("{label}_block"));
        for row in 0..WALK_ROWS {
            out.line(&format!(
                "s_load_dwordx8 s[{}:{}], s[18:19], 0x{:x}",
                40 + 8 * row,
                47 + 8 * row,
                row * 2 * ROUTE_TOP_K * 4
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        for row in 0..WALK_ROWS {
            body(out, 40 + 8 * row, row, &format!("{label}_b{row}"));
        }
        out.line(&format!(
            "s_add_u32 s18, s18, {}",
            WALK_ROWS * 2 * ROUTE_TOP_K * 4
        ));
        out.line("s_addc_u32 s19, s19, 0");
        out.line(&format!("s_add_u32 s16, s16, {WALK_ROWS}"));
        out.line("s_sub_u32 s23, s23, 1");
        out.line("s_cmp_lg_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 {label}_block"));
        out.label(&format!("{label}_tail"));
        out.line("s_cmp_lt_u32 s16, s12");
        out.line(&format!("s_cbranch_scc0 {label}_done"));
        out.label(label);
        out.line("s_load_dwordx8 s[40:47], s[18:19], 0x0");
        out.line("s_waitcnt lgkmcnt(0)");
        body(out, 40, 0, &format!("{label}_t"));
        out.line(&format!("s_add_u32 s18, s18, {}", 2 * ROUTE_TOP_K * 4));
        out.line("s_addc_u32 s19, s19, 0");
        out.line("s_add_u32 s16, s16, 1");
        out.line("s_cmp_lt_u32 s16, s12");
        out.line(&format!("s_cbranch_scc1 {label}"));
        out.label(&format!("{label}_done"));
    };
    out.comment("v5 = this expert's pairs");
    out.line("v_mov_b32 v5, 0");
    walk(&mut out, ".Lcount", &|out, base, _, _| {
        for slot in 0..ROUTE_TOP_K {
            out.line(&format!("v_cmp_eq_u32 vcc_lo, s{}, v0", base + slot));
            out.line("v_cndmask_b32_e64 v6, 0, 1, vcc_lo");
            out.line("v_add_nc_u32 v5, v5, v6");
        }
    });
    out.comment("v6 = its tiles, kept in local memory and its count written out");
    out.line(&format!("v_add_nc_u32 v6, {}, v5", EXPERT_TILE_ROWS - 1));
    out.line(&format!(
        "v_lshrrev_b32 v6, {}, v6",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v7, 2, v0");
    out.line("ds_store_b32 v7, v6");
    out.line("global_store_dword v7, v5, s[14:15]");
    barrier(&mut out);
    out.comment("v8 = its first tile: the tiles of every expert below it, in ascending order");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v12, 0");
    for group in 0..experts / 16 {
        for quad in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v12 offset:{}",
                24 + 4 * quad,
                27 + 4 * quad,
                64 * group + 16 * quad
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for k in 0..16 {
            out.line(&format!("v_cmp_lt_u32_e64 s20, {}, v0", 16 * group + k));
            out.line(&format!("v_cndmask_b32_e64 v9, 0, v{}, s20", 24 + k));
            out.line("v_add_nc_u32 v8, v8, v9");
        }
    }
    out.comment("its tiles named in the table");
    out.line("v_mov_b32 v10, 0");
    out.line("s_mov_b32 s21, exec_lo");
    out.label(".Ltiles");
    out.line("v_cmp_lt_u32 vcc_lo, v10, v6");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ltiles_done");
    out.line("v_add_nc_u32 v11, v8, v10");
    out.line("v_lshlrev_b32 v11, 2, v11");
    out.line("global_store_dword v11, v0, s[6:7]");
    out.line("v_add_nc_u32 v10, 1, v10");
    out.line("s_branch .Ltiles");
    out.label(".Ltiles_done");
    out.line("s_mov_b32 exec_lo, s21");
    out.comment("v10 = its first sorted row, v11 = the pairs placed so far");
    out.line(&format!(
        "v_lshlrev_b32 v10, {}, v8",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_mov_b32 v11, 0");
    walk(&mut out, ".Lplace", &|out, base, row, tag| {
        out.comment("at most one of a row's slots names this expert: v12 = which");
        out.line("s_mov_b32 s20, 0");
        out.line("v_mov_b32 v12, 0");
        for slot in 0..ROUTE_TOP_K {
            out.line(&format!("v_cmp_eq_u32 vcc_lo, s{}, v0", base + slot));
            out.line("s_or_b32 s20, s20, vcc_lo");
            out.line(&format!("v_cndmask_b32_e64 v12, v12, {slot}, vcc_lo"));
        }
        out.line("s_and_saveexec_b32 s21, s20");
        out.line(&format!("s_cbranch_execz {tag}_next"));
        out.comment("the pair: the row (the walk's first row and this one's place) times eight, plus the slot");
        out.line(&format!("s_add_u32 s22, s16, {row}"));
        out.line(&format!(
            "s_lshl_b32 s22, s22, {}",
            ROUTE_TOP_K.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v13, s22, v12");
        out.line("v_add_nc_u32 v14, v10, v11");
        out.line("v_lshlrev_b32 v15, 2, v14");
        out.line("global_store_dword v15, v13, s[8:9]");
        out.line("v_lshlrev_b32 v15, 2, v13");
        out.line("global_store_dword v15, v14, s[10:11]");
        out.line("v_add_nc_u32 v11, 1, v11");
        out.label(&format!("{tag}_next"));
        out.line("s_mov_b32 exec_lo, s21");
    });
    out.line("s_endpgm");
    out.finish()
}

/// **The qwen4exp counting sort of a pass's pairs over 256 experts, a workgroup every [`SORT_ROWS`] rows.**
///
/// [`group`]'s kernarg block and words: `0x00` the routes (as [`route`] writes them), `0x08` the tile table (one expert
/// a tile, `u32::MAX` past the last), `0x10` the slots (sixteen a tile: the pair `t * 8 + s` a
/// sorted row holds, `u32::MAX` for a padding row), `0x18` where each pair landed (`8 T` words: its
/// sorted row), `0x20` the rows `T`, `0x24` the tile table's length `C` (a power of two of at least
/// `ceil(8 T / 16) + 64`), `0x28` the per-expert counts out. The grid is `ceil(T / SORT_ROWS)`
/// workgroups.
///
/// Expert `e`'s pairs are its tiles' rows in ascending `(t, s)`; its first tile is the sum of the
/// tiles of the experts below it. Every workgroup counts every pair of the pass (an integer sum in
/// local memory, the same whatever order its adds land in) and, apart, the pairs of the rows before
/// its own range; lane `e` then places its expert's pairs of the workgroup's rows in ascending
/// `(t, s)` from the count of the rows before them. So every pair lands where one walk of the whole
/// pass puts it, no two lanes of any workgroup write one word, and no word depends on timing. The
/// first workgroup alone writes the counts, the tile table and the padding rows: every slot no pair
/// takes, which no other workgroup writes.
#[must_use]
pub fn group_e256() -> String {
    let experts = QWEN4_ROUTE_EXPERTS;
    let mut out = Source::new(
        "moe_group_e256_gfx1201_v1.s",
        "Project-owned gfx1201 counting sort of a pass's (row, slot) pairs by expert (ADR-0066): a workgroup a range of rows, one lane an expert; each workgroup counts every pair and the pairs before its range in local memory (integer sums), the tiles of sixteen rows laid out by an ascending prefix over the experts, then each lane placing its pairs of the range in ascending (row, slot) order from the count before it, so the tile table, the sorted rows and every pair's place are a function of the routes alone.",
    );
    let totals = 0;
    let before = 4 * experts;
    let tiles_at = 8 * experts;
    out.comment("s[4:5] routes, s[6:7] tiles, s[8:9] slots, s[10:11] places, s12 rows, s13 tiles,");
    out.comment(
        "s[14:15] counts, s17 this workgroup, s24 its first row, s25 the row past its last",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_mov_b32 s17, ttmp9");
    out.comment(
        "v[1:4] the empty word, v7 this expert's word in local memory, its two counts zero",
    );
    out.line("v_mov_b32 v1, -1");
    out.line("v_mov_b32 v2, -1");
    out.line("v_mov_b32 v3, -1");
    out.line("v_mov_b32 v4, -1");
    out.line("v_lshlrev_b32 v7, 2, v0");
    out.line("v_mov_b32 v19, 0");
    out.line(&format!("ds_store_b32 v7, v19 offset:{totals}"));
    out.line(&format!("ds_store_b32 v7, v19 offset:{before}"));
    out.line("v_mov_b32 v19, 1");
    out.line("s_wait_kmcnt 0x0");
    out.line(&format!("s_mul_i32 s24, s17, {SORT_ROWS}"));
    out.line(&format!("s_add_u32 s25, s24, {SORT_ROWS}"));
    out.line("s_min_u32 s25, s25, s12");
    barrier(&mut out);

    // **Every pair counted, a lane a pair**: pair `p` is the route word `(p / 8) * 16 + p mod 8`;
    // `COUNT_LOADS` pairs a lane are loaded before one wait, an expert outside the table (a lane past
    // the pass) counted nowhere.
    out.comment(
        "s26 the pairs, s27 the pairs before this workgroup's rows, s28 the walk's first pair",
    );
    out.line(&format!(
        "s_lshl_b32 s26, s12, {}",
        ROUTE_TOP_K.trailing_zeros()
    ));
    out.line(&format!(
        "s_lshl_b32 s27, s24, {}",
        ROUTE_TOP_K.trailing_zeros()
    ));
    out.line("s_mov_b32 s28, 0");
    out.label(".Lcount");
    out.line("v_add_nc_u32 v30, s28, v0");
    for k in 0..COUNT_LOADS {
        let pair = 30 + k;
        let word = 20 + k;
        if k > 0 {
            out.line(&format!("v_add_nc_u32 v{pair}, 0x{:x}, v30", k * experts));
        }
        out.line(&format!("v_mov_b32 v{word}, -1"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, s26, v{pair}"));
        out.line("s_and_saveexec_b32 s29, vcc_lo");
        out.line(&format!(
            "v_lshrrev_b32 v28, {}, v{pair}",
            ROUTE_TOP_K.trailing_zeros()
        ));
        out.line(&format!("v_and_b32 v29, {}, v{pair}", ROUTE_TOP_K - 1));
        out.line("v_lshlrev_b32 v29, 2, v29");
        out.line(&format!(
            "v_lshl_or_b32 v28, v28, {}, v29",
            (2 * ROUTE_TOP_K * 4).trailing_zeros()
        ));
        out.line(&format!("global_load_dword v{word}, v28, s[4:5]"));
        out.line("s_mov_b32 exec_lo, s29");
    }
    out.line("s_wait_loadcnt 0x0");
    for k in 0..COUNT_LOADS {
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {experts}, v{}", 20 + k));
        out.line("s_and_saveexec_b32 s29, vcc_lo");
        out.line(&format!("v_lshlrev_b32 v28, 2, v{}", 20 + k));
        out.line(&format!("ds_add_u32 v28, v19 offset:{totals}"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, s27, v{}", 30 + k));
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
        out.line(&format!("ds_add_u32 v28, v19 offset:{before}"));
        out.line("s_mov_b32 exec_lo, s29");
    }
    out.line(&format!(
        "s_add_u32 s28, s28, 0x{:x}",
        COUNT_LOADS * experts
    ));
    out.line("s_cmp_lt_u32 s28, s26");
    out.line("s_cbranch_scc1 .Lcount");
    barrier(&mut out);

    out.comment(
        "v5 = this expert's pairs, v11 = its pairs before this workgroup's rows, v6 = its tiles",
    );
    out.line(&format!("ds_load_b32 v5, v7 offset:{totals}"));
    out.line(&format!("ds_load_b32 v11, v7 offset:{before}"));
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("v_add_nc_u32 v6, {}, v5", EXPERT_TILE_ROWS - 1));
    out.line(&format!(
        "v_lshrrev_b32 v6, {}, v6",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line(&format!("ds_store_b32 v7, v6 offset:{tiles_at}"));
    barrier(&mut out);
    out.comment("v8 = its first tile: the tiles of every expert below it, in ascending order; v16 = every tile");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v16, 0");
    out.line("v_mov_b32 v12, 0");
    for group in 0..experts / 16 {
        for quad in 0..4 {
            out.line(&format!(
                "ds_load_b128 v[{}:{}], v12 offset:{}",
                24 + 4 * quad,
                27 + 4 * quad,
                tiles_at + 64 * group + 16 * quad
            ));
        }
        out.line("s_wait_dscnt 0x0");
        for k in 0..16 {
            out.line(&format!("v_cmp_lt_u32_e64 s20, {}, v0", 16 * group + k));
            out.line(&format!("v_cndmask_b32_e64 v9, 0, v{}, s20", 24 + k));
            out.line("v_add_nc_u32 v8, v8, v9");
            out.line(&format!("v_add_nc_u32 v16, v16, v{}", 24 + k));
        }
    }

    out.comment("the first workgroup alone: the counts, the tile table and every padding row");
    out.line("s_cmp_lg_u32 s17, 0");
    out.line("s_cbranch_scc1 .Lplace_begin");
    out.line("global_store_dword v7, v5, s[14:15]");
    out.comment("its tiles named in the table");
    out.line("v_mov_b32 v10, 0");
    out.line("s_mov_b32 s21, exec_lo");
    out.label(".Ltiles");
    out.line("v_cmp_lt_u32 vcc_lo, v10, v6");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Ltiles_done");
    out.line("v_add_nc_u32 v13, v8, v10");
    out.line("v_lshlrev_b32 v13, 2, v13");
    out.line("global_store_dword v13, v0, s[6:7]");
    out.line("v_add_nc_u32 v10, 1, v10");
    out.line("s_branch .Ltiles");
    out.label(".Ltiles_done");
    out.line("s_mov_b32 exec_lo, s21");
    out.comment("the table past the last tile empty");
    out.line("v_add_nc_u32 v13, v16, v0");
    out.label(".Lpast_tiles");
    out.line("v_cmp_gt_u32 vcc_lo, s13, v13");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lpast_tiles_done");
    out.line("v_lshlrev_b32 v14, 2, v13");
    out.line("global_store_dword v14, v1, s[6:7]");
    out.line(&format!("v_add_nc_u32 v13, 0x{experts:x}, v13"));
    out.line("s_branch .Lpast_tiles");
    out.label(".Lpast_tiles_done");
    out.line("s_mov_b32 exec_lo, s21");
    out.comment("its tiles' rows past its pairs: padding rows");
    out.line(&format!(
        "v_lshlrev_b32 v12, {}, v8",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v13, v12, v5");
    out.line(&format!(
        "v_lshlrev_b32 v14, {}, v6",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v14, v12, v14");
    out.label(".Lpadding");
    out.line("v_cmp_lt_u32 vcc_lo, v13, v14");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lpadding_done");
    out.line("v_lshlrev_b32 v15, 2, v13");
    out.line("global_store_dword v15, v1, s[8:9]");
    out.line("v_add_nc_u32 v13, 1, v13");
    out.line("s_branch .Lpadding");
    out.label(".Lpadding_done");
    out.line("s_mov_b32 exec_lo, s21");
    out.comment("the rows past the last tile: padding, four a lane a store");
    out.line(&format!(
        "s_lshl_b32 s22, s13, {}",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line(&format!(
        "v_lshlrev_b32 v13, {}, v16",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    out.line("v_lshl_add_u32 v13, v0, 2, v13");
    out.label(".Lpast_rows");
    out.line("v_cmp_gt_u32 vcc_lo, s22, v13");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("s_cbranch_execz .Lpast_rows_done");
    out.line("v_lshlrev_b32 v15, 2, v13");
    out.line("global_store_dwordx4 v15, v[1:4], s[8:9]");
    out.line(&format!("v_add_nc_u32 v13, 0x{:x}, v13", 4 * experts));
    out.line("s_branch .Lpast_rows");
    out.label(".Lpast_rows_done");
    out.line("s_mov_b32 exec_lo, s21");
    out.label(".Lplace_begin");

    // **This workgroup's rows are walked eight a load**: a row's eight experts are a scalar load each;
    // eight rows' loads are issued before one wait, each row's body then reads its own eight
    // registers in row order, and a remainder of fewer than eight rows is walked one at a time: every
    // lane visits the rows in ascending order either way.
    let walk = |out: &mut Source, label: &str, body: &dyn Fn(&mut Source, usize, usize, &str)| {
        out.line("s_mov_b32 s16, s24");
        out.line(&format!(
            "s_lshl_b32 s29, s24, {}",
            (2 * ROUTE_TOP_K * 4).trailing_zeros()
        ));
        out.line("s_add_u32 s18, s4, s29");
        out.line("s_addc_u32 s19, s5, 0");
        out.line("s_sub_u32 s23, s25, s24");
        out.line(&format!(
            "s_lshr_b32 s23, s23, {}",
            WALK_ROWS.trailing_zeros()
        ));
        out.line("s_cmp_eq_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 {label}_tail"));
        out.label(&format!("{label}_block"));
        for row in 0..WALK_ROWS {
            out.line(&format!(
                "s_load_dwordx8 s[{}:{}], s[18:19], 0x{:x}",
                40 + 8 * row,
                47 + 8 * row,
                row * 2 * ROUTE_TOP_K * 4
            ));
        }
        out.line("s_waitcnt lgkmcnt(0)");
        for row in 0..WALK_ROWS {
            body(out, 40 + 8 * row, row, &format!("{label}_b{row}"));
        }
        out.line(&format!(
            "s_add_u32 s18, s18, {}",
            WALK_ROWS * 2 * ROUTE_TOP_K * 4
        ));
        out.line("s_addc_u32 s19, s19, 0");
        out.line(&format!("s_add_u32 s16, s16, {WALK_ROWS}"));
        out.line("s_sub_u32 s23, s23, 1");
        out.line("s_cmp_lg_u32 s23, 0");
        out.line(&format!("s_cbranch_scc1 {label}_block"));
        out.label(&format!("{label}_tail"));
        out.line("s_cmp_lt_u32 s16, s25");
        out.line(&format!("s_cbranch_scc0 {label}_done"));
        out.label(label);
        out.line("s_load_dwordx8 s[40:47], s[18:19], 0x0");
        out.line("s_waitcnt lgkmcnt(0)");
        body(out, 40, 0, &format!("{label}_t"));
        out.line(&format!("s_add_u32 s18, s18, {}", 2 * ROUTE_TOP_K * 4));
        out.line("s_addc_u32 s19, s19, 0");
        out.line("s_add_u32 s16, s16, 1");
        out.line("s_cmp_lt_u32 s16, s25");
        out.line(&format!("s_cbranch_scc1 {label}"));
        out.label(&format!("{label}_done"));
    };
    out.comment("v10 = its first sorted row, v11 = its pairs placed before this workgroup's rows");
    out.line(&format!(
        "v_lshlrev_b32 v10, {}, v8",
        EXPERT_TILE_ROWS.trailing_zeros()
    ));
    walk(&mut out, ".Lplace", &|out, base, row, tag| {
        out.comment("at most one of a row's slots names this expert: v12 = which");
        out.line("s_mov_b32 s20, 0");
        out.line("v_mov_b32 v12, 0");
        for slot in 0..ROUTE_TOP_K {
            out.line(&format!("v_cmp_eq_u32 vcc_lo, s{}, v0", base + slot));
            out.line("s_or_b32 s20, s20, vcc_lo");
            out.line(&format!("v_cndmask_b32_e64 v12, v12, {slot}, vcc_lo"));
        }
        out.line("s_and_saveexec_b32 s21, s20");
        out.line(&format!("s_cbranch_execz {tag}_next"));
        out.comment("the pair: the row (the walk's first row and this one's place) times eight, plus the slot");
        out.line(&format!("s_add_u32 s22, s16, {row}"));
        out.line(&format!(
            "s_lshl_b32 s22, s22, {}",
            ROUTE_TOP_K.trailing_zeros()
        ));
        out.line("v_add_nc_u32 v13, s22, v12");
        out.line("v_add_nc_u32 v14, v10, v11");
        out.line("v_lshlrev_b32 v15, 2, v14");
        out.line("global_store_dword v15, v13, s[8:9]");
        out.line("v_lshlrev_b32 v15, 2, v13");
        out.line("global_store_dword v15, v14, s[10:11]");
        out.line("v_add_nc_u32 v11, 1, v11");
        out.label(&format!("{tag}_next"));
        out.line("s_mov_b32 exec_lo, s21");
    });
    out.line("s_endpgm");
    out.finish()
}

/// **`PrefillHalf` over the rows a pass's expert tiles name.**
///
/// Kernarg block: `PrefillHalf`'s six words (`0x00` the tile out, `0x08` the source rows, `0x10`
/// the columns, `0x14` the steps a slice walks, `0x18` the bytes of a sixteen-row tile, `0x1c` the
/// slice shift), then `0x20` the slots ([`group`]'s) and `0x28` the shift from a slot's pair to its
/// source row (three for the hidden rows, one a row; zero for rows kept one a pair). The grid is
/// `PrefillHalf`'s over the tile table's whole length: tile `k` is token group `k`.
#[must_use]
pub fn gather_half() -> String {
    let mut out = Source::new(
        "moe_gather_half_gfx1201_v1.s",
        "Project-owned gfx1201 conversion of the rows a pass's expert tiles name into the lane-major half-precision tile the matrix products read (ADR-0066): PrefillHalf's program, each thread's token row read from the tile's slot (the pair shifted to its source row), a padding slot written as a zero row; every half is the round-to-nearest-even conversion PrefillHalf writes.",
    );
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dword s8, s[0:1], 0x10");
    out.line("s_load_dword s9, s[0:1], 0x14");
    out.line("s_load_dword s10, s[0:1], 0x18");
    out.line("s_load_dword s12, s[0:1], 0x1c");
    out.line("s_load_dwordx2 s[14:15], s[0:1], 0x20");
    out.line("s_load_dword s16, s[0:1], 0x28");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_lshl_b32 s13, 1, s12");
    out.line("s_add_u32 s13, s13, -1");
    out.line("v_mov_b32 v40, ttmp9");
    out.line("v_lshrrev_b32 v41, s12, v40");
    out.line("v_and_b32 v42, s13, v40");
    out.line("v_mul_lo_u32 v43, s9, v42");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.comment(
        "this thread's row: the tile's slot, shifted to the source row; s17 = the lanes whose",
    );
    out.comment("slot holds a pair");
    out.line("v_lshl_add_u32 v5, v41, 4, v3");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("global_load_dword v9, v5, s[14:15]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_cmp_ne_u32_e64 s17, -1, v9");
    out.line("v_lshrrev_b32 v9, s16, v9");
    out.line("v_cndmask_b32_e64 v9, 0, v9, s17");
    out.line("v_mul_lo_u32 v5, s8, v9");
    out.line("v_lshlrev_b32 v6, 4, v2");
    out.line("v_add_u32 v5, v6, v5");
    out.line("v_lshlrev_b32 v6, 3, v4");
    out.line("v_add_u32 v5, v6, v5");
    out.line("v_lshlrev_b32 v5, 2, v5");
    out.line("v_lshlrev_b32 v6, 9, v43");
    out.line("v_add_u32 v5, v6, v5");
    out.line("v_mul_lo_u32 v7, s10, v41");
    out.line("v_lshlrev_b32 v8, 9, v2");
    out.line("v_add_u32 v7, v8, v7");
    out.line("v_lshlrev_b32 v8, 4, v1");
    out.line("v_add_u32 v7, v8, v7");
    out.line("v_lshlrev_b32 v8, 12, v43");
    out.line("v_add_u32 v7, v8, v7");
    out.line("s_mov_b32 s11, 0");
    out.label(".Lstep");
    out.line("global_load_dwordx4 v[10:13], v5, s[6:7]");
    out.line("global_load_dwordx4 v[14:17], v5, s[6:7] offset:16");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("PrefillHalf's order within a lane: 0, 2, 1, 3, 4, 6, 5, 7");
    out.line("v_cvt_f16_f32 v18, v10");
    out.line("v_cvt_f16_f32 v19, v12");
    out.line("v_cvt_f16_f32 v20, v11");
    out.line("v_cvt_f16_f32 v21, v13");
    out.line("v_cvt_f16_f32 v22, v14");
    out.line("v_cvt_f16_f32 v23, v16");
    out.line("v_cvt_f16_f32 v24, v15");
    out.line("v_cvt_f16_f32 v25, v17");
    out.line("v_pack_b32_f16 v26, v18, v19");
    out.line("v_pack_b32_f16 v27, v20, v21");
    out.line("v_pack_b32_f16 v28, v22, v23");
    out.line("v_pack_b32_f16 v29, v24, v25");
    out.comment("a padding row is zero");
    for register in 26..30 {
        out.line(&format!(
            "v_cndmask_b32_e64 v{register}, 0, v{register}, s17"
        ));
    }
    out.line("global_store_dwordx4 v7, v[26:29], s[4:5]");
    out.line("v_add_u32 v5, 0x200, v5");
    out.line("v_add_u32 v7, 0x1000, v7");
    out.line("s_add_u32 s11, s11, 1");
    out.line("s_cmp_lt_u32 s11, s9");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The weighted combine of a row's experts, added into its residual.**
///
/// Kernarg block: `0x00` the rows out, `0x08` the residual rows (`f32`, `n` a row; the same buffer
/// as the output is allowed, every element read before it is written by the same thread), `0x10`
/// the experts' outputs in sorted-row order (`f32`, `n` a sorted row), `0x18` the routes
/// ([`route`]'s), `0x20` the places ([`group`]'s), `0x28` `n`, `0x2c` the shift of `n / 256`. The
/// grid is `rows << shift` workgroups of [`COMBINE_THREADS`] columns.
#[must_use]
pub fn combine() -> String {
    let mut out = Source::new(
        "moe_combine_gfx1201_v1.s",
        "Project-owned gfx1201 combine of the routed feed-forward (ADR-0066): one thread an element, ffn = ((+0 + f32(w0 * y0)) + f32(w1 * y1)) + ... over the row's eight slots in ascending expert order, each product and each sum rounded apart, then x + ffn; denormals kept.",
    );
    out.comment(
        "s[4:5] out, s[6:7] residual, s[8:9] expert outputs, s[10:11] routes, s[12:13] places,",
    );
    out.comment("s14 n, s15 the shift of n / 256");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s17 = the row, s19 = the first column");
    out.line("s_mov_b32 s16, ttmp9");
    out.line("s_lshr_b32 s17, s16, s15");
    out.line("s_lshl_b32 s18, 1, s15");
    out.line("s_add_u32 s18, s18, -1");
    out.line("s_and_b32 s19, s16, s18");
    out.line(&format!(
        "s_lshl_b32 s19, s19, {}",
        COMBINE_THREADS.trailing_zeros()
    ));
    out.line("v_add_nc_u32 v1, s19, v0");
    out.comment("the row's eight weights and the eight sorted rows its pairs landed on");
    out.line(&format!(
        "s_lshl_b32 s20, s17, {}",
        (2 * ROUTE_TOP_K * 4).trailing_zeros()
    ));
    out.line(&format!("s_add_u32 s20, s20, {}", 4 * ROUTE_TOP_K));
    out.line("s_add_u32 s22, s10, s20");
    out.line("s_addc_u32 s23, s11, 0");
    out.line("s_load_dwordx8 s[40:47], s[22:23], 0x0");
    out.line(&format!(
        "s_lshl_b32 s20, s17, {}",
        (ROUTE_TOP_K * 4).trailing_zeros()
    ));
    out.line("s_add_u32 s24, s12, s20");
    out.line("s_addc_u32 s25, s13, 0");
    out.line("s_load_dwordx8 s[48:55], s[24:25], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    for slot in 0..ROUTE_TOP_K {
        out.line(&format!("s_mul_i32 s26, s{}, s14", 48 + slot));
        out.line("v_add_nc_u32 v3, s26, v1");
        out.line("v_lshlrev_b32 v3, 2, v3");
        out.line(&format!("global_load_dword v{}, v3, s[8:9]", 10 + slot));
    }
    out.line("s_mul_i32 s26, s17, s14");
    out.line("v_add_nc_u32 v3, s26, v1");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v4, v3, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("from +0, the slots in ascending expert order, each product rounded then added");
    out.line("v_mov_b32 v2, 0");
    for slot in 0..ROUTE_TOP_K {
        out.line(&format!("v_mul_f32 v{0}, s{1}, v{0}", 10 + slot, 40 + slot));
        out.line(&format!("v_add_f32 v2, v2, v{}", 10 + slot));
    }
    out.line("v_add_f32 v4, v4, v2");
    out.line("global_store_dword v3, v4, s[4:5]");
    out.line("s_endpgm");
    out.finish()
}
