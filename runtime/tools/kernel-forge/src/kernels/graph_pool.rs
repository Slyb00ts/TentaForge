// =============================================================================
// File: graph_pool.rs
// Description: MaxPool-11 of a tensor graph (TF-P02-080 S6), NCHW f32: one output element a thread, the window scanned row-major with padding skipped, and the maximum kept by compare-and-select so a NaN is sticky and the first of equal values (and its sign of zero) wins; never a hardware max. The same program runs AveragePool-11 (profile version 4) when its last word holds the divisor: the window summed row-major from +0, then one correctly rounded division. And GlobalAveragePool-1 (profile version 3), which also runs ReduceMean-11 over the last axis (version 4): one plane (row) a thread, summed in order, then one correctly rounded division.
// Example: kernel-forge graph-maxpool backends/amd/asm/graph_maxpool_gfx1201_v1.s
// =============================================================================

use super::graph_common::{divide_vector, flat_prologue};
use super::sampling::divide_f32;
use crate::asm::Source;

/// Kernarg block (80 bytes): `dst` (8), `src` (8), then 32-bit words `count`, `H`, `W`, `Ho`,
/// `Wo`, `Wo`'s multiplier and shift, `Ho`'s multiplier and shift, `kh`, `kw`, `sh`, `sw`,
/// `pt`, `pl`, and the average's divisor: zero for MaxPool; for AveragePool-11 (profile version 4,
/// no padding) the f32 bits of `f32(kh · kw)`, never zero.
///
/// **AveragePool** (`averagepool-11-s11-v1`) is the oracle's order: the window's elements summed
/// row-major into an `f32` accumulator from `+0`, each addition rounded, then one correctly
/// rounded division by `f32(kh · kw)`.
///
/// **Why compare-and-select.** `v_max_f32` is IEEE `maxNum`, which drops a NaN (the packet's M1),
/// and an IEEE 754-2019 `maximum` orders `+0` above `−0`, where the reference keeps the first of
/// the two (M2). The reference's rule is `m = isnan(v) ∨ v > m ? v : m` from `m = −∞`; it is
/// written here as two selects, `v > m` first and then `isnan(v)`, so a NaN `m` is never replaced
/// (`v > NaN` is false and a non-NaN `v` is not unordered with itself).
pub fn maxpool() -> String {
    let mut out = Source::new(
        "graph_maxpool_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph MaxPool-11, NCHW f32: one output a thread, the window scanned row-major with padding skipped, the maximum kept by compare-and-select (NaN sticky, first of equal values wins), single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 count, s9 H, s10 W, s11 Ho, s12 Wo");
    out.comment("s13/s14 Wo's divisor, s15/s16 Ho's divisor, s17 kh, s18 kw, s19 sh");
    out.comment("s20 sw, s21 pt, s22 pl, s23 the average's divisor (zero: MaxPool)");
    out.line("s_load_dwordx16 s[4:19], s[0:1], 0x0");
    out.line("s_load_dwordx4 s[20:23], s[0:1], 0x40");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 8, 24, 25);
    out.comment("v2 = i / Wo, v3 = ow; v4 = plane, v5 = oh");
    divide_vector(&mut out, 1, 13, 14, 2);
    out.line("v_mul_lo_u32 v3, v2, s12");
    out.line("v_sub_u32 v3, v1, v3");
    divide_vector(&mut out, 2, 15, 16, 4);
    out.line("v_mul_lo_u32 v5, v4, s11");
    out.line("v_sub_u32 v5, v2, v5");
    out.comment("the window's first row and column, signed: o * stride - pad");
    out.line("v_mul_lo_u32 v6, v5, s19");
    out.line("v_subrev_nc_u32 v6, s21, v6");
    out.line("v_mul_lo_u32 v7, v3, s20");
    out.line("v_subrev_nc_u32 v7, s22, v7");
    out.comment("v8 = the plane's first element");
    out.line("s_mul_i32 s26, s9, s10");
    out.line("v_mul_lo_u32 v8, v4, s26");
    out.comment("m = -inf (MaxPool) or the sum = +0 (AveragePool)");
    out.line("v_mov_b32 v9, 0xff800000");
    out.line("s_cmp_lg_u32 s23, 0");
    out.line("s_cbranch_scc0 .Lstart");
    out.line("v_mov_b32 v9, 0");
    out.label(".Lstart");
    out.line("s_mov_b32 s27, 0");
    out.label(".Lrow");
    out.comment(
        "a row in the padding is skipped: the unsigned compare also catches a negative row",
    );
    out.line("v_add_nc_u32 v10, s27, v6");
    out.line("v_cmp_gt_u32 vcc_lo, s9, v10");
    out.line("s_and_saveexec_b32 s28, vcc_lo");
    out.line("s_cbranch_execz .Lrow_next");
    out.line("v_mul_lo_u32 v11, v10, s10");
    out.line("v_add_nc_u32 v11, v11, v8");
    out.line("s_mov_b32 s29, 0");
    out.label(".Lcolumn");
    out.line("v_add_nc_u32 v12, s29, v7");
    out.line("v_cmp_gt_u32 vcc_lo, s10, v12");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("s_cbranch_execz .Lcolumn_next");
    out.line("v_add_nc_u32 v13, v11, v12");
    out.line("v_lshlrev_b32 v13, 2, v13");
    out.line("global_load_dword v14, v13, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_cmp_lg_u32 s23, 0");
    out.line("s_cbranch_scc1 .Laverage");
    out.comment("m = v > m ? v : m; then m = isnan(v) ? v : m");
    out.line("v_cmp_gt_f32 vcc_lo, v14, v9");
    out.line("v_cndmask_b32 v9, v9, v14, vcc_lo");
    out.line("v_cmp_u_f32 vcc_lo, v14, v14");
    out.line("v_cndmask_b32 v9, v9, v14, vcc_lo");
    out.line("s_branch .Lcolumn_next");
    out.label(".Laverage");
    out.comment("AveragePool: sum = sum + v, rounded");
    out.line("v_add_f32 v9, v9, v14");
    out.label(".Lcolumn_next");
    out.line("s_mov_b32 exec_lo, s30");
    out.line("s_add_co_u32 s29, s29, 1");
    out.line("s_cmp_lt_u32 s29, s18");
    out.line("s_cbranch_scc1 .Lcolumn");
    out.label(".Lrow_next");
    out.line("s_mov_b32 exec_lo, s28");
    out.line("s_add_co_u32 s27, s27, 1");
    out.line("s_cmp_lt_u32 s27, s17");
    out.line("s_cbranch_scc1 .Lrow");
    out.comment("AveragePool: the mean, one correctly rounded division by f32(kh * kw)");
    out.line("s_cmp_lg_u32 s23, 0");
    out.line("s_cbranch_scc0 .Lstore");
    out.line("v_mov_b32 v15, s23");
    divide_f32(&mut out, 9, 9, 15, [16, 17, 18, 19, 20]);
    out.label(".Lstore");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v9, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Elements of a plane one pass of [`global_average_pool`]'s loop loads before it adds them.
const AVERAGE_BATCH: u32 = 8;

/// **Planes a workgroup sums on the wave road** (the flag word set): one plane a wave of the
/// workgroup's 256 lanes; bound to the backend's `GRAPH_POOL_PLANES_PER_GROUP`.
pub const POOL_PLANES_PER_GROUP: u32 = 8;

/// Elements of a plane the wave road loads in one pass: sixteen a lane, each load one element of
/// 32 consecutive ones (coalesced), staged in the wave's 2 KiB of local memory.
pub const POOL_WAVE_CHUNK: u32 = 512;

/// Local memory the wave road declares: one chunk a wave.
pub const POOL_GROUP_SEGMENT: u32 = POOL_PLANES_PER_GROUP * POOL_WAVE_CHUNK * 4;

/// Elements lane 0 reads from local memory in one batch (eight 16-byte reads), two batches in flight.
const POOL_READ_BATCH: u32 = 32;

/// Partials of the fixed tree ([`POOL_TREE`]): one a lane of the plane's 256-lane workgroup, never a
/// function of the plane's size, the batch, the seats or the entry; bound to the backend's
/// `GRAPH_POOL_TREE_PARTIALS`.
pub const POOL_TREE_PARTIALS: u32 = 256;

/// The road word of the fixed tree.
pub const POOL_TREE: u32 = 2;

/// **GlobalAveragePool-1, ReduceMean-11 and ReduceSum-13 over the last axis**, NCHW f32.
///
/// Kernarg block (32 bytes; the backend's `graph_program::GlobalPoolArguments`): `dst` (8), `src`
/// (8), `planes`, `plane` (its `H · W`), the divisor `f32(H · W)` as bits, and the road: zero for
/// the lane road, one for the wave road, [`POOL_TREE`] for the fixed tree.
///
/// - **The fixed tree** (GlobalAveragePool: the reduction definition every backend shares,
///   `evidence/TF-P02-104/graph-globalavgpool-fixed-order-sm86-20261105.md`): one 256-lane workgroup
///   (eight waves of 32) a plane. Lane `t` sums elements `t, t + 256, ...` ascending from `+0`; the
///   256 partials go to local memory; lane `w` of the first wave folds the 32 partials of wave `w` by
///   the butterfly `q[l] + q[l ^ d]` for `d` = 16, 8, 4, 2, 1 (lane 0's value, the pairs nested as the
///   steps build them); lane 0 adds the eight sums left to right and divides once by `f32(H · W)`.
///
/// The serial roads (ReduceMean and ReduceSum: the oracle's row-major order): an `f32` accumulator
/// from `+0.0` takes every element of the row in order, each addition rounded (`v_add_f32 sum, sum,
/// element`), then one correctly rounded division (by `1.0` for ReduceSum).
///
/// - **The lane road**: one `(n, c)` plane a thread, the loads issued [`AVERAGE_BATCH`] at a time,
///   the additions one after another.
/// - **The wave road** (a plane of at least [`POOL_WAVE_CHUNK`] elements): one plane a wave,
///   [`POOL_PLANES_PER_GROUP`] a workgroup. The wave's 32 lanes load a chunk of
///   [`POOL_WAVE_CHUNK`] elements with coalesced loads and stage it in the wave's local memory;
///   the next chunk's loads are in flight while lane 0 alone reads the chunk back in order and adds
///   it into its one accumulator. The plane's last elements (fewer than a chunk) are lane 0's on
///   the lane road's own loop. Only where the elements come from changes, never the additions.
pub fn global_average_pool() -> String {
    let mut out = Source::new(
        "graph_global_average_pool_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph GlobalAveragePool-1 as the shared fixed tree (256 strided partials of a plane's 256-lane workgroup, a 32-lane butterfly a wave, the eight wave sums left to right, one correctly rounded division by f32(H * W)), and ReduceMean-11 and ReduceSum-13 over the last axis in row-major order (one row a thread, or a wave staging chunks in local memory for one lane's in-order additions); single-precision denormals kept.",
    );
    out.comment("s[4:5] dst, s[6:7] src, s8 planes, s9 plane (H * W), s10 f32(H * W)");
    out.comment("s11 the road: zero the lane road, one the wave road, two the fixed tree");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line(&format!("s_cmp_eq_u32 s11, {POOL_TREE}"));
    out.line("s_cbranch_scc0 .Lserial");
    tree_road(&mut out);
    out.label(".Lserial");
    out.line("s_cmp_lg_u32 s11, 0");
    out.line("s_cbranch_scc0 .Llane");
    wave_road(&mut out);
    out.label(".Llane");
    flat_prologue(&mut out, 1, 8, 12, 13);
    out.comment("v2 = the plane's first byte; v3 = the sum, from +0");
    out.line("v_mul_lo_u32 v2, v1, s9");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("v_mov_b32 v3, 0");
    out.line("s_mov_b32 s14, s9");
    out.label(".Lbatch");
    out.line(&format!("s_cmp_lt_u32 s14, {AVERAGE_BATCH}"));
    out.line("s_cbranch_scc1 .Ltail");
    for k in 0..AVERAGE_BATCH {
        out.line(&format!(
            "global_load_dword v{}, v2, s[6:7] offset:{}",
            4 + k,
            4 * k
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    for k in 0..AVERAGE_BATCH {
        out.line(&format!("v_add_f32 v3, v3, v{}", 4 + k));
    }
    out.line(&format!("v_add_nc_u32 v2, {}, v2", 4 * AVERAGE_BATCH));
    out.line(&format!("s_sub_u32 s14, s14, {AVERAGE_BATCH}"));
    out.line("s_branch .Lbatch");
    out.label(".Ltail");
    out.line("s_cmp_eq_u32 s14, 0");
    out.line("s_cbranch_scc1 .Lmean");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_f32 v3, v3, v4");
    out.line("v_add_nc_u32 v2, 4, v2");
    out.line("s_sub_u32 s14, s14, 1");
    out.line("s_branch .Ltail");
    out.label(".Lmean");
    out.comment("the mean: one correctly rounded division by f32(H * W)");
    out.line("v_mov_b32 v12, s10");
    divide_f32(&mut out, 3, 3, 12, [13, 14, 15, 16, 17]);
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v3, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// Elements a lane of the fixed tree loads before it adds them, in its partial's order.
const POOL_TREE_BATCH: u32 = 8;

/// The value of lane `lane` after the butterfly's first `steps` steps (`q[l] = q[l] + q[l ^ d]`, `d` =
/// 16, 8, 4, 2, 1), its 32 partials in `v16..v47`: each pair one `v_add_f32` into the next free
/// register from `*next`, the lane's own value first. Answers the register.
fn butterfly(out: &mut Source, steps: usize, lane: u32, next: &mut u32) -> u32 {
    if steps == 0 {
        return 16 + lane;
    }
    let d = [16_u32, 8, 4, 2, 1][steps - 1];
    let own = butterfly(out, steps - 1, lane, next);
    let other = butterfly(out, steps - 1, lane ^ d, next);
    let sum = *next;
    *next += 1;
    out.line(&format!("v_add_f32 v{sum}, v{own}, v{other}"));
    sum
}

/// The fixed tree of [`global_average_pool`] (the road word [`POOL_TREE`]): one plane a workgroup of
/// 256 lanes, ending on its own `s_endpgm`.
fn tree_road(out: &mut Source) {
    let threads = POOL_TREE_PARTIALS;
    out.comment("the plane is the workgroup; v2 = the byte of lane t's first element t");
    out.line("s_mul_i32 s12, ttmp9, s9");
    out.line("s_lshl_b32 s12, s12, 2");
    out.line("v_lshlrev_b32 v2, 2, v0");
    out.line("v_add_nc_u32 v2, s12, v2");
    out.line("v_mov_b32 v3, 0");
    out.comment(
        "s13 = the elements every lane has (N / 256), s14 = the lanes with one more (N mod 256)",
    );
    out.line(&format!("s_lshr_b32 s13, s9, {}", threads.trailing_zeros()));
    out.line(&format!("s_and_b32 s14, s9, {}", threads - 1));
    out.label(".Ltree_batch");
    out.line(&format!("s_cmp_lt_u32 s13, {POOL_TREE_BATCH}"));
    out.line("s_cbranch_scc1 .Ltree_single");
    for k in 0..POOL_TREE_BATCH {
        out.line(&format!("global_load_dword v{}, v2, s[6:7]", 4 + k));
        out.line(&format!("v_add_nc_u32 v2, {}, v2", 4 * threads));
    }
    out.line("s_wait_loadcnt 0x0");
    for k in 0..POOL_TREE_BATCH {
        out.line(&format!("v_add_f32 v3, v3, v{}", 4 + k));
    }
    out.line(&format!("s_sub_co_u32 s13, s13, {POOL_TREE_BATCH}"));
    out.line("s_branch .Ltree_batch");
    out.label(".Ltree_single");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc1 .Ltree_extra");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line(&format!("v_add_nc_u32 v2, {}, v2", 4 * threads));
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.line("s_sub_co_u32 s13, s13, 1");
    out.line("s_branch .Ltree_single");
    out.label(".Ltree_extra");
    out.comment("the lanes below N mod 256 take one element more");
    out.line("v_cmp_gt_u32 vcc_lo, s14, v0");
    out.line("s_and_saveexec_b32 s15, vcc_lo");
    out.line("s_cbranch_execz .Ltree_partials");
    out.line("global_load_dword v4, v2, s[6:7]");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_add_f32 v3, v3, v4");
    out.label(".Ltree_partials");
    out.line("s_mov_b32 exec_lo, s15");
    out.comment("the 256 partials into local memory, partial t at 4t");
    out.line("v_lshlrev_b32 v5, 2, v0");
    out.line("ds_store_b32 v5, v3");
    out.line("s_wait_dscnt 0x0");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment("the first wave alone goes on: lane w folds wave w's 32 partials");
    out.line("v_lshrrev_b32 v6, 5, v0");
    out.line("v_readfirstlane_b32 s16, v6");
    out.line("s_cmp_lg_u32 s16, 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.line(&format!(
        "s_mov_b32 exec_lo, {}",
        (1_u32 << (threads / 32)) - 1
    ));
    out.line("v_lshlrev_b32 v7, 7, v0");
    for j in 0..8 {
        out.line(&format!(
            "ds_load_b128 v[{}:{}], v7 offset:{}",
            16 + 4 * j,
            19 + 4 * j,
            16 * j
        ));
    }
    out.line("s_wait_dscnt 0x0");
    out.comment(
        "the butterfly's lane 0: the pairs nested as the steps d = 16, 8, 4, 2, 1 build them",
    );
    let mut next = 48;
    let wave_sum = butterfly(out, 5, 0, &mut next);
    out.comment(
        "the eight wave sums into local memory after the partials, then lane 0 adds them in order",
    );
    out.line("v_lshlrev_b32 v8, 2, v0");
    out.line(&format!(
        "ds_store_b32 v8, v{wave_sum} offset:{}",
        4 * threads
    ));
    out.line("s_wait_dscnt 0x0");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("v_mov_b32 v9, 0");
    out.line(&format!("ds_load_b128 v[24:27], v9 offset:{}", 4 * threads));
    out.line(&format!(
        "ds_load_b128 v[28:31], v9 offset:{}",
        4 * threads + 16
    ));
    out.line("s_wait_dscnt 0x0");
    out.line("v_mov_b32 v40, v24");
    for w in 1..8 {
        out.line(&format!("v_add_f32 v40, v40, v{}", 24 + w));
    }
    out.comment("the mean: one correctly rounded division by f32(H * W)");
    out.line("v_mov_b32 v41, s10");
    divide_f32(out, 40, 40, 41, [42, 43, 44, 45, 46]);
    out.line("s_lshl_b32 s17, ttmp9, 2");
    out.line("v_mov_b32 v1, s17");
    out.line("global_store_dword v1, v40, s[4:5]");
    out.line("s_endpgm");
}

/// The wave road of [`global_average_pool`], ahead of the lane road (so the program ends on its
/// `s_endpgm`): it ends on the lane road's `.Lbatch` with lane 0 alone live, `v1` its plane, `v2` the byte of the plane's next element, `v3` the sum and `s14` the
/// elements left.
fn wave_road(out: &mut Source) {
    let loads = POOL_WAVE_CHUNK / 32;
    let batches = POOL_WAVE_CHUNK / POOL_READ_BATCH;
    let reads = POOL_READ_BATCH / 4;
    let buffer = |batch: u32| 24 + (batch % 2) * POOL_READ_BATCH;
    out.comment(
        "s15 = the plane: the workgroup's first, then the wave; a wave past the planes ends",
    );
    out.line("v_lshrrev_b32 v1, 5, v0");
    out.line("v_readfirstlane_b32 s16, v1");
    out.line(&format!("s_mul_i32 s15, ttmp9, {POOL_PLANES_PER_GROUP}"));
    out.line("s_add_co_u32 s15, s15, s16");
    out.line("s_cmp_ge_u32 s15, s8");
    out.line("s_cbranch_scc1 .Ldone");
    out.comment("v2 = the byte of this lane's first element, v20 = its local-memory slot, v21 = the wave's chunk");
    out.line("s_mul_i32 s17, s15, s9");
    out.line("s_lshl_b32 s17, s17, 2");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("v_add_nc_u32 v2, s17, v1");
    out.line(&format!("s_mul_i32 s18, s16, {}", POOL_WAVE_CHUNK * 4));
    out.line("v_add_nc_u32 v20, s18, v1");
    out.line("v_mov_b32 v21, s18");
    out.line("v_mov_b32 v3, 0");
    out.line("s_mov_b32 s14, s9");
    out.line("s_mov_b32 s19, exec_lo");
    out.line(&format!("s_cmp_lt_u32 s14, {POOL_WAVE_CHUNK}"));
    out.line("s_cbranch_scc1 .Lwave_rest");
    let issue = |out: &mut Source| {
        for k in 0..loads {
            out.line(&format!(
                "global_load_b32 v{}, v2, s[6:7] offset:{}",
                4 + k,
                128 * k
            ));
        }
    };
    issue(out);
    out.label(".Lwave_chunk");
    out.comment("the chunk into the wave's local memory, element e at 4 * e");
    out.line("s_wait_loadcnt 0x0");
    for k in 0..loads {
        out.line(&format!("ds_store_b32 v20, v{} offset:{}", 4 + k, 128 * k));
    }
    out.line("s_wait_dscnt 0x0");
    out.line(&format!("s_sub_co_u32 s14, s14, {POOL_WAVE_CHUNK}"));
    out.line(&format!("v_add_nc_u32 v2, {}, v2", POOL_WAVE_CHUNK * 4));
    out.comment("s20 = whether another whole chunk follows; its loads go out before the additions");
    out.line("s_mov_b32 s20, 0");
    out.line(&format!("s_cmp_lt_u32 s14, {POOL_WAVE_CHUNK}"));
    out.line("s_cbranch_scc1 .Lwave_add");
    out.line("s_mov_b32 s20, 1");
    issue(out);
    out.label(".Lwave_add");
    out.comment("lane 0 adds the chunk in order, two batches of reads in flight");
    out.line("s_mov_b32 exec_lo, 1");
    let read = |out: &mut Source, batch: u32| {
        for r in 0..reads {
            let to = buffer(batch) + 4 * r;
            out.line(&format!(
                "ds_load_b128 v[{to}:{}], v21 offset:{}",
                to + 3,
                batch * POOL_READ_BATCH * 4 + r * 16
            ));
        }
    };
    read(out, 0);
    read(out, 1);
    for batch in 0..batches {
        let later = if batch + 1 < batches { reads } else { 0 };
        out.line(&format!("s_wait_dscnt 0x{later:x}"));
        for e in 0..POOL_READ_BATCH {
            out.line(&format!("v_add_f32 v3, v3, v{}", buffer(batch) + e));
        }
        if batch + 2 < batches {
            read(out, batch + 2);
        }
    }
    out.line("s_mov_b32 exec_lo, s19");
    out.line("s_cmp_lg_u32 s20, 0");
    out.line("s_cbranch_scc1 .Lwave_chunk");
    out.label(".Lwave_rest");
    out.comment("the plane's last elements: lane 0 on the lane road's loop, v1 its plane");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("v_mov_b32 v1, s15");
    out.line("s_branch .Lbatch");
}
