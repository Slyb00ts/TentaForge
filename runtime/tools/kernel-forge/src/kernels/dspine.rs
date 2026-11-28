// =============================================================================
// File: dspine.rs
// Description: The DSpine drafter's code-bridge stages on gfx1201 (TF-P02-104 S3): a row's scaled normalization with its norm kept, the gated predecessor message of a draft block, and the write that adds the bridge's update back into the residual; one workgroup a row, f32 in and out.
// Example: kernel-forge dspine-row-scale backends/amd/asm/dspine_row_scale_gfx1201_v1.s
// =============================================================================

//! **What the three programs compute** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`,
//! section 3.4; the CPU reference is `tenta-reference::dspine`). Between them the drafter's existing
//! products run: the read (`hidden -> code`), the packed gates (`code -> 3 rank`) and the write
//! (`rank -> hidden`), each over the half-precision tile `PrefillHalf` makes of these programs'
//! `f32` rows.
//!
//! - [`write_row_scale`]: `norm = sqrt(max(sum(x^2) * inverse, FLT_MIN))`, `out = x * (scale *
//!   rcp(norm + eps))`, and `norm` kept a row. With `inverse = 1 / width` and `scale = 1` it is the
//!   bridge's read (`n = u / (rms + eps)`, `rms` kept for the write); with `inverse = 1` and
//!   `scale = sqrt(code)` it is the code (`z = sqrt(C) p / (|p| + eps)`).
//! - [`write_message`]: row `t` of a block of `T` (a power of two) takes `m = sigmoid((q_t + s_{t-1})
//!   + b) * v_{t-1}` from the packed rows `[q; s; v]`, and a block's first row takes zero.
//! - [`write_finish`]: `u_t = fma(rms_t, delta_t, u_t)` in place, a block's first row untouched.
//!
//! **The order every sum takes**, which the on-card check and the CPU model below both spell out:
//! a thread owns four consecutive elements of every 1,024 (`width` is a multiple of 1,024), adds
//! their squares into one accumulator by fused multiply-add in element order, and the 256
//! accumulators are folded in the workgroup segment by halving strides 128, 64, ..., 1, each step
//! `a[t] + a[t + stride]`. No sum depends on another row, a batch or a seat.

use crate::asm::Source;

/// Threads of a workgroup; one workgroup a row.
pub const THREADS: usize = 256;
/// Elements one pass of the workgroup covers: four a thread.
pub const ROW_STEP: usize = THREADS * 4;
/// `FLT_MIN`, the floor of a row's mean square (the publisher's `tl.maximum(.., 1.17549435e-38)`).
const FLOOR: &str = "0x00800000";
/// The negation of `log2(e)`, which turns `exp(-x)` into the base-two exponent the hardware has.
const LOG2E_NEGATED: &str = "0xbfb8aa3b";

/// The workgroup's 256 accumulators in `v{value}`, folded to one in the workgroup segment and read
/// back into `v{value}` on every lane (`v{lane_address}` this thread's byte offset, `s{saved}` the
/// exec mask's scratch, `v{scratch}` one register).
fn fold_workgroup(out: &mut Source, value: u32, lane_address: u32, scratch: u32, saved: u32) {
    out.line(&format!("v_lshlrev_b32 v{lane_address}, 2, v0"));
    out.line(&format!("ds_store_b32 v{lane_address}, v{value}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    let mut stride = THREADS / 2;
    while stride >= 1 {
        out.comment(&format!("a[t] + a[t + {stride}] for t below {stride}"));
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {stride}, v0"));
        out.line(&format!("s_and_saveexec_b32 s{saved}, vcc_lo"));
        out.line(&format!("ds_load_b32 v{value}, v{lane_address}"));
        out.line(&format!(
            "ds_load_b32 v{scratch}, v{lane_address} offset:{}",
            stride * 4
        ));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!("v_add_f32 v{value}, v{value}, v{scratch}"));
        out.line(&format!("ds_store_b32 v{lane_address}, v{value}"));
        out.line("s_waitcnt lgkmcnt(0)");
        out.line(&format!("s_mov_b32 exec_lo, s{saved}"));
        out.line("s_barrier_signal -1");
        out.line("s_barrier_wait -1");
        stride /= 2;
    }
    out.line(&format!("v_mov_b32 v{scratch}, 0"));
    out.line(&format!("ds_load_b32 v{value}, v{scratch}"));
    out.line("s_waitcnt lgkmcnt(0)");
}

/// **`DspineRowScale`**: the scaled normalization of one row a workgroup, its norm kept.
///
/// Arguments: `0x00` out (`f32 [rows, width]`, may be the input), `0x08` in (`f32 [rows, width]`),
/// `0x10` norms (`f32 [rows]`, zero for none), `0x18` width (a multiple of [`ROW_STEP`]), `0x1c`
/// the inverse divisor of the sum of squares (`f32`), `0x20` epsilon (`f32`), `0x24` the scale
/// (`f32`).
pub fn write_row_scale() -> String {
    let mut out = Source::new(
        "dspine_row_scale_gfx1201_v1.s",
        "Project-owned gfx1201 DSpine bridge normalization: one row a workgroup of 256 threads, norm = sqrt(max(sum of squares times the inverse divisor, FLT_MIN)) in a fixed order, the row times scale over (norm + epsilon) written out and the norm kept a row; f32 in and out.",
    );
    out.comment("s[4:5] out, s[6:7] in, s[8:9] norms, s10 width, s11 inverse divisor");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.comment("s12 epsilon, s13 scale");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("s14 the row, s15 its first byte");
    out.line("s_mov_b32 s14, ttmp9");
    out.line("s_mul_i32 s15, s14, s10");
    out.line("s_lshl_b32 s15, s15, 2");
    out.comment("v1 this thread's sixteen bytes of every pass, v2 its sum of squares");
    out.line("v_lshlrev_b32 v1, 4, v0");
    out.line("v_add_u32 v1, s15, v1");
    out.line("v_mov_b32 v2, 0");
    out.line("s_mov_b32 s16, 0");
    out.label(".Lsum");
    out.line("s_lshl_b32 s17, s16, 2");
    out.line("v_add_u32 v3, s17, v1");
    out.line("global_load_dwordx4 v[4:7], v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for element in 4..8 {
        out.line(&format!("v_fmac_f32 v2, v{element}, v{element}"));
    }
    out.line(&format!("s_add_u32 s16, s16, {ROW_STEP}"));
    out.line("s_cmp_lt_u32 s16, s10");
    out.line("s_cbranch_scc1 .Lsum");
    fold_workgroup(&mut out, 2, 8, 9, 18);
    out.comment("the norm, floored, and the factor every element takes");
    out.line("v_mul_f32 v2, s11, v2");
    out.line(&format!("v_max_f32 v2, {FLOOR}, v2"));
    out.line("v_sqrt_f32 v2, v2");
    out.line("v_add_f32 v10, s12, v2");
    out.line("v_rcp_f32 v10, v10");
    out.line("v_mul_f32 v10, s13, v10");
    out.comment("thread 0 keeps the norm where the caller asked for it");
    out.line("s_cmp_eq_u64 s[8:9], 0");
    out.line("s_cbranch_scc1 .Lnonorm");
    out.line("v_cmp_eq_u32 vcc_lo, 0, v0");
    out.line("s_and_saveexec_b32 s18, vcc_lo");
    out.line("s_lshl_b32 s19, s14, 2");
    out.line("v_mov_b32 v11, s19");
    out.line("global_store_dword v11, v2, s[8:9]");
    out.line("s_mov_b32 exec_lo, s18");
    out.label(".Lnonorm");
    out.line("s_mov_b32 s16, 0");
    out.label(".Lscale");
    out.line("s_lshl_b32 s17, s16, 2");
    out.line("v_add_u32 v3, s17, v1");
    out.line("global_load_dwordx4 v[4:7], v3, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for element in 4..8 {
        out.line(&format!("v_mul_f32 v{element}, v10, v{element}"));
    }
    out.line("global_store_dwordx4 v3, v[4:7], s[4:5]");
    out.line(&format!("s_add_u32 s16, s16, {ROW_STEP}"));
    out.line("s_cmp_lt_u32 s16, s10");
    out.line("s_cbranch_scc1 .Lscale");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **`DspineMessage`**: the gated predecessor message of one row a workgroup.
///
/// Arguments: `0x00` out (`f32 [rows, rank]`), `0x08` the packed rows (`f32 [rows, 3 rank]`: the
/// receiver query, the sender gate, the value), `0x10` the gate's bias (`f32 [rank]`), `0x18` rank
/// (a multiple of [`THREADS`]), `0x1c` the block's rows less one (a power of two less one).
pub fn write_message() -> String {
    let mut out = Source::new(
        "dspine_message_gfx1201_v1.s",
        "Project-owned gfx1201 DSpine bridge message: one row a workgroup of 256 threads, m = sigmoid((q + s_prev) + b) * v_prev from the packed rows [q; s; v] of this row and the one before it in its draft block, zero on a block's first row; f32 in and out.",
    );
    out.comment("s[4:5] out, s[6:7] packed, s[8:9] bias, s10 rank, s11 block mask");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "s12 the row; s13 its message's first byte; s14 its packed row's, s15 the previous",
    );
    out.line("s_mov_b32 s12, ttmp9");
    out.line("s_mul_i32 s13, s12, s10");
    out.line("s_lshl_b32 s13, s13, 2");
    out.line("s_mul_i32 s14, s13, 3");
    out.line("s_mul_i32 s20, s10, 12");
    out.line("s_sub_u32 s15, s14, s20");
    out.comment("s16 the rank in bytes: the sender is one rank past the query, the value two");
    out.line("s_lshl_b32 s16, s10, 2");
    out.line("s_lshl_b32 s17, s10, 3");
    out.line("s_and_b32 s18, s12, s11");
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("s_mov_b32 s19, 0");
    out.label(".Lelement");
    out.line("s_lshl_b32 s21, s19, 2");
    out.line("v_add_u32 v2, s21, v1");
    out.line("v_add_u32 v3, s13, v2");
    out.line("v_mov_b32 v4, 0");
    out.line("s_cmp_eq_u32 s18, 0");
    out.line("s_cbranch_scc1 .Lfirst");
    out.line("v_add_u32 v5, s14, v2");
    out.line("global_load_dword v6, v5, s[6:7]");
    out.line("v_add_u32 v7, s15, v2");
    out.line("v_add_u32 v7, s16, v7");
    out.line("global_load_dword v8, v7, s[6:7]");
    out.line("v_add_u32 v9, s15, v2");
    out.line("v_add_u32 v9, s17, v9");
    out.line("global_load_dword v10, v9, s[6:7]");
    out.line("global_load_dword v11, v2, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("x = (q + s) + b; sigmoid(x) = rcp(1 + 2^(-x log2 e))");
    out.line("v_add_f32 v6, v6, v8");
    out.line("v_add_f32 v6, v6, v11");
    out.line(&format!("v_mul_f32 v6, {LOG2E_NEGATED}, v6"));
    out.line("v_exp_f32 v6, v6");
    out.line("v_add_f32 v6, 1.0, v6");
    out.line("v_rcp_f32 v6, v6");
    out.line("v_mul_f32 v4, v6, v10");
    out.label(".Lfirst");
    out.line("global_store_dword v3, v4, s[4:5]");
    out.line(&format!("s_add_u32 s19, s19, {THREADS}"));
    out.line("s_cmp_lt_u32 s19, s10");
    out.line("s_cbranch_scc1 .Lelement");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **`DspineFinish`**: the bridge's update added into one row a workgroup, in place.
///
/// Arguments: `0x00` the residual (`f32 [rows, width]`, updated in place), `0x08` the write's
/// product (`f32 [rows, width]`), `0x10` the rows' norms from [`write_row_scale`] (`f32 [rows]`),
/// `0x18` width (a multiple of [`ROW_STEP`]), `0x1c` the block's rows less one.
pub fn write_finish() -> String {
    let mut out = Source::new(
        "dspine_finish_gfx1201_v1.s",
        "Project-owned gfx1201 DSpine bridge write: one row a workgroup of 256 threads, u = fma(rms, delta, u) in place over the row, a draft block's first row left as it is; f32 in and out.",
    );
    out.comment("s[4:5] residual, s[6:7] delta, s[8:9] norms, s10 width, s11 block mask");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s12, ttmp9");
    out.comment("a block's first row takes no message, so the write leaves it alone");
    out.line("s_and_b32 s13, s12, s11");
    out.line("s_cmp_eq_u32 s13, 0");
    out.line("s_cbranch_scc1 .Ldone");
    out.line("s_lshl_b32 s14, s12, 2");
    out.line("s_load_dword s15, s[8:9], s14");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mul_i32 s16, s12, s10");
    out.line("s_lshl_b32 s16, s16, 2");
    out.line("v_lshlrev_b32 v1, 4, v0");
    out.line("v_add_u32 v1, s16, v1");
    out.line("s_mov_b32 s17, 0");
    out.label(".Lpass");
    out.line("s_lshl_b32 s18, s17, 2");
    out.line("v_add_u32 v2, s18, v1");
    out.line("global_load_dwordx4 v[4:7], v2, s[4:5]");
    out.line("global_load_dwordx4 v[8:11], v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    for element in 0..4 {
        out.line(&format!(
            "v_fmac_f32 v{}, s15, v{}",
            4 + element,
            8 + element
        ));
    }
    out.line("global_store_dwordx4 v2, v[4:7], s[4:5]");
    out.line(&format!("s_add_u32 s17, s17, {ROW_STEP}"));
    out.line("s_cmp_lt_u32 s17, s10");
    out.line("s_cbranch_scc1 .Lpass");
    out.line("s_waitcnt vmcnt(0)");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

/// **The widest group whose rank tree `DspineRankSum` walks**: one unrolled tree a group size keeps
/// the program under its 32 KiB bound up to sixteen ranks (a DSpine drafter splits by its key heads,
/// eight on the drafters served); the host refuses a wider split by name, and a larger `ranks`
/// argument writes nothing. The host's `kernels::dspine::RANK_SUM_MAX_RANKS`.
pub const RANK_SUM_MAX_RANKS: u32 = 16;

/// **`DspineRankSum`**: the group's sum of a split drafter's partials by the rank tree (TF-P02-104,
/// one exchange road; ADR-0049 rule 2: the balanced tree over the ranks split at the upper middle,
/// `(p0 + p1)`, `((p0 + p1) + p2)`, `((p0 + p1) + (p2 + p3))`), elementwise: four consecutive elements a
/// thread, a workgroup 1,024.
///
/// The partials stand in `ranks` slots of `stride` bytes from `slots`, rank zero's first; each holds
/// `count` values, BF16 (two bytes a value, value `2k` in the low half of word `k`, as `PackBf16`
/// writes them) where the exchange is BF16 and `f32` where it is exact. Each BF16 value is widened
/// exactly, a single rank's value is taken as it is (never added to a zero, which would turn `-0.0`
/// into `+0.0`), and every add is the `f32` addition of its two subtrees: the host's
/// `partition::rank_tree_sum`. One unrolled tree a group size, chosen by `ranks`; the tree is walked
/// depth first, so a subtree's value waits in four registers a level.
///
/// Arguments: `0x00` out (`f32 [count]`), `0x08` slots, `0x10` count (a multiple of [`ROW_STEP`]),
/// `0x14` stride (bytes), `0x18` ranks (1 to [`RANK_SUM_MAX_RANKS`]), `0x1c` one for BF16 slots, zero
/// for `f32`.
pub fn write_rank_sum() -> String {
    let mut out = Source::new(
        "dspine_rank_sum_gfx1201_v1.s",
        "Project-owned gfx1201 DSpine split drafter's exchange sum: four elements a thread of 256, the partials of every rank of the group summed by the rank tree in f32, each BF16 partial widened exactly or each f32 partial read as it is.",
    );
    out.comment("s[4:5] out, s[6:7] slots, s8 count, s9 stride, s10 ranks, s11 bf16");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("v1 this thread's group of four; v2 its f32 bytes, v3 its BF16 bytes");
    out.line("s_lshl_b32 s12, ttmp9, 8");
    out.line("v_add_u32 v1, s12, v0");
    out.line("v_lshlrev_b32 v2, 4, v1");
    out.line("v_lshlrev_b32 v3, 3, v1");
    for ranks in 1..=RANK_SUM_MAX_RANKS {
        out.line(&format!("s_cmp_eq_u32 s10, {ranks}"));
        out.line(&format!("s_cbranch_scc1 .Lranks{ranks}"));
    }
    out.line("s_branch .Ldone");
    for ranks in 1..=RANK_SUM_MAX_RANKS {
        out.label(&format!(".Lranks{ranks}"));
        rank_tree(&mut out, 0..ranks, 0, ranks);
        out.line("global_store_dwordx4 v2, v[10:13], s[4:5]");
        out.line("s_branch .Ldone");
    }
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **The subtree over `leaves` into the four registers of `level`** (`v[10 + 4 level..]`): a leaf
/// read into them, or the left subtree into them, the right one a level down, and their sum.
fn rank_tree(out: &mut Source, leaves: std::ops::Range<u32>, level: u32, ranks: u32) {
    let into = 10 + 4 * level;
    if leaves.len() == 1 {
        let rank = leaves.start;
        out.comment(&format!(
            "rank {rank} of {ranks}: its slot at slots + {rank} stride"
        ));
        out.line(&format!("s_mul_i32 s14, s9, {rank}"));
        out.line("s_add_u32 s14, s6, s14");
        out.line("s_addc_u32 s15, s7, 0");
        out.line("s_cmp_eq_u32 s11, 0");
        out.line(&format!("s_cbranch_scc1 .Lexact{ranks}_{rank}"));
        out.line("global_load_dwordx2 v[8:9], v3, s[14:15]");
        out.line("s_waitcnt vmcnt(0)");
        out.line(&format!("v_lshlrev_b32 v{into}, 16, v8"));
        out.line(&format!("v_and_b32 v{}, 0xffff0000, v8", into + 1));
        out.line(&format!("v_lshlrev_b32 v{}, 16, v9", into + 2));
        out.line(&format!("v_and_b32 v{}, 0xffff0000, v9", into + 3));
        out.line(&format!("s_branch .Lread{ranks}_{rank}"));
        out.label(&format!(".Lexact{ranks}_{rank}"));
        out.line(&format!(
            "global_load_dwordx4 v[{into}:{}], v2, s[14:15]",
            into + 3
        ));
        out.line("s_waitcnt vmcnt(0)");
        out.label(&format!(".Lread{ranks}_{rank}"));
        return;
    }
    let middle = leaves.start + leaves.len().div_ceil(2) as u32;
    rank_tree(out, leaves.start..middle, level, ranks);
    rank_tree(out, middle..leaves.end, level + 1, ranks);
    for element in 0..4 {
        out.line(&format!(
            "v_add_f32 v{0}, v{0}, v{1}",
            into + element,
            into + 4 + element
        ));
    }
}

/// **`DspineResolve`**: a row's sixteen candidates chosen among its slices' candidates, as vocabulary
/// rows of the head: one wave a row, a lane a candidate.
///
/// Arguments: `0x00` the rows out (`u32 [rows, 16]`), `0x08` each row's sixteen positions among its
/// slices' candidates (`u32 [rows, 16]`, a second `F32Top16` over the slices' logits), `0x10` the
/// slices' candidates as each slice's own rows (`u32 [rows, per_row]`, the first `F32Top16`), `0x18`
/// `per_row` (sixteen a slice), `0x1c` a slice's rows. A position `p` is candidate `p mod 16` of slice
/// `p / 16`, so its row of the head is `(p / 16) * slice + local[p]`.
pub fn write_resolve() -> String {
    let mut out = Source::new(
        "dspine_resolve_gfx1201_v1.s",
        "Project-owned gfx1201 DSpine candidate resolve: one wave a row, a lane each of the row's sixteen chosen positions among its slices' candidates, written as the head's row (slice * slice length + the slice's own row).",
    );
    out.comment(
        "s[4:5] rows out, s[6:7] positions, s[8:9] slice-local rows, s10 per row, s11 slice length",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_mov_b32 s12, ttmp9");
    out.comment("lanes 0..15, a candidate each");
    out.line("v_cmp_gt_u32 vcc_lo, 16, v0");
    out.line("s_and_saveexec_b32 s13, vcc_lo");
    out.line("s_lshl_b32 s14, s12, 4");
    out.line("v_add_u32 v1, s14, v0");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_load_dword v2, v1, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the slice-local row at row * per_row + p");
    out.line("s_mul_i32 s15, s12, s10");
    out.line("v_add_u32 v3, s15, v2");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v4, v3, s[8:9]");
    out.comment("its slice's first row: (p / 16) * slice length");
    out.line("v_lshrrev_b32 v5, 4, v2");
    out.line("v_mul_lo_u32 v5, v5, s11");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_add_u32 v4, v5, v4");
    out.line("global_store_dword v1, v4, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod dspine_bridge_tests {
    //! **Each program against a CPU model of its own arithmetic**, on the wave interpreter: the same
    //! operations in the same order (its transcendental instructions are the host's correctly
    //! rounded functions there, which the CPU model uses too), so the two agree bit for bit. On the
    //! card `v_sqrt_f32`, `v_rcp_f32` and `v_exp_f32` are within an ulp of these, which the on-card
    //! check measures against the same model.
    use super::super::wave::Grid;

    const DATA: usize = 4096;

    fn value(seed: usize) -> f32 {
        ((seed.wrapping_mul(2_654_435_761) >> 7) % 2001) as f32 / 400.0 - 2.5
    }

    fn put(memory: &mut [u8], at: usize, bytes: &[u8]) {
        memory[at..at + bytes.len()].copy_from_slice(bytes);
    }

    fn floats(memory: &[u8], at: usize, count: usize) -> Vec<f32> {
        (0..count)
            .map(|index| {
                let at = at + 4 * index;
                f32::from_le_bytes(memory[at..at + 4].try_into().expect("four bytes"))
            })
            .collect()
    }

    fn write_floats(memory: &mut [u8], at: usize, values: &[f32]) {
        for (index, value) in values.iter().enumerate() {
            put(memory, at + 4 * index, &value.to_le_bytes());
        }
    }

    /// The order the program sums a row's squares in.
    fn sum_of_squares(row: &[f32]) -> f32 {
        let mut partial = vec![0.0_f32; super::THREADS];
        for chunk in row.chunks(super::ROW_STEP) {
            for (thread, slot) in partial.iter_mut().enumerate() {
                for element in 0..4 {
                    let x = chunk[thread * 4 + element];
                    *slot = x.mul_add(x, *slot);
                }
            }
        }
        let mut stride = super::THREADS / 2;
        while stride >= 1 {
            for thread in 0..stride {
                partial[thread] += partial[thread + stride];
            }
            stride /= 2;
        }
        partial[0]
    }

    /// The row scale's model: the norm and the scaled row.
    fn row_scale_model(row: &[f32], inverse: f32, epsilon: f32, scale: f32) -> (f32, Vec<f32>) {
        let mean = (sum_of_squares(row) * inverse).max(f32::MIN_POSITIVE);
        let norm = mean.sqrt();
        let factor = scale * (1.0 / (norm + epsilon));
        (norm, row.iter().map(|x| factor * x).collect())
    }

    #[test]
    fn the_row_scale_is_its_model_bit_for_bit() {
        let (rows, width) = (3, 2 * super::ROW_STEP);
        for (inverse, epsilon, scale) in
            [(1.0 / width as f32, 1e-6_f32, 1.0_f32), (1.0, 1e-6, 32.0)]
        {
            let input: Vec<f32> = (0..rows * width).map(|at| value(at + 11)).collect();
            let (out, norms, kernarg) = (DATA, DATA + rows * width * 4, 0);
            let mut memory = vec![0_u8; norms + rows * 4 + 64];
            let inputs = DATA + rows * width * 4 + rows * 4 + 64;
            memory.resize(inputs + rows * width * 4, 0);
            write_floats(&mut memory, inputs, &input);
            put(&mut memory, kernarg, &(out as u64).to_le_bytes());
            put(&mut memory, kernarg + 8, &(inputs as u64).to_le_bytes());
            put(&mut memory, kernarg + 16, &(norms as u64).to_le_bytes());
            put(&mut memory, kernarg + 24, &(width as u32).to_le_bytes());
            put(&mut memory, kernarg + 28, &inverse.to_le_bytes());
            put(&mut memory, kernarg + 32, &epsilon.to_le_bytes());
            put(&mut memory, kernarg + 36, &scale.to_le_bytes());
            let mut grid = Grid::new(memory);
            grid.dispatch(&super::write_row_scale(), super::THREADS, rows as u32, 0);
            for row in 0..rows {
                let (norm, scaled) = row_scale_model(
                    &input[row * width..(row + 1) * width],
                    inverse,
                    epsilon,
                    scale,
                );
                let got_norm = floats(&grid.memory, norms + 4 * row, 1)[0];
                assert_eq!(got_norm.to_bits(), norm.to_bits(), "row {row}");
                let got = floats(&grid.memory, out + row * width * 4, width);
                assert!(
                    got.iter()
                        .zip(&scaled)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
                    "row {row}"
                );
            }
        }
    }

    #[test]
    fn the_message_is_its_model_bit_for_bit_and_zero_on_a_blocks_first_row() {
        let (rows, rank, block) = (8, 2 * super::THREADS, 4);
        let packed: Vec<f32> = (0..rows * 3 * rank).map(|at| value(at + 3)).collect();
        let bias: Vec<f32> = (0..rank).map(|at| value(at + 977) / 4.0).collect();
        let (out, packed_at) = (DATA, DATA + rows * rank * 4);
        let bias_at = packed_at + rows * 3 * rank * 4;
        let mut memory = vec![0_u8; bias_at + rank * 4];
        write_floats(&mut memory, packed_at, &packed);
        write_floats(&mut memory, bias_at, &bias);
        put(&mut memory, 0, &(out as u64).to_le_bytes());
        put(&mut memory, 8, &(packed_at as u64).to_le_bytes());
        put(&mut memory, 16, &(bias_at as u64).to_le_bytes());
        put(&mut memory, 24, &(rank as u32).to_le_bytes());
        put(&mut memory, 28, &((block - 1) as u32).to_le_bytes());
        // The first row's message slots hold a marker the program must overwrite with zeros.
        write_floats(&mut memory, out, &vec![7.0; rows * rank]);
        let mut grid = Grid::new(memory);
        grid.dispatch(&super::write_message(), super::THREADS, rows as u32, 0);
        let got = floats(&grid.memory, out, rows * rank);
        let negated = f32::from_bits(0xbfb8_aa3b);
        for row in 0..rows {
            for j in 0..rank {
                let expected = if row % block == 0 {
                    0.0
                } else {
                    let q = packed[row * 3 * rank + j];
                    let s = packed[(row - 1) * 3 * rank + rank + j];
                    let v = packed[(row - 1) * 3 * rank + 2 * rank + j];
                    let x = (q + s) + bias[j];
                    let e = (f64::from(negated * x).exp2()) as f32;
                    let gate = (1.0 / f64::from(1.0 + e)) as f32;
                    gate * v
                };
                assert_eq!(
                    got[row * rank + j].to_bits(),
                    expected.to_bits(),
                    "row {row} element {j}"
                );
            }
        }
    }

    /// The host's rank-order rule: BF16 nearest, ties to even, every NaN `0x7fc0`.
    fn bf16_bits(value: f32) -> u16 {
        if value.is_nan() {
            return 0x7fc0;
        }
        let bits = value.to_bits();
        ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16
    }

    /// **The rank sum is the host's rank-tree sum bit for bit** (TF-P02-104, one exchange road), over
    /// 1 to 6, 8, 11 and 16 ranks and both exchanges: the balanced tree split at the upper middle
    /// (`((p0 + p1) + (p2 + p3))` for four), a single rank's value taken as it is (a `-0.0` partial
    /// everywhere stays `-0.0`), a BF16 partial widened exactly.
    ///
    /// **Mutation caught:** the ranks summed in rank order (from four ranks on) or split at the lower
    /// middle, a rank added to a zero, the halves of a BF16 word swapped, the slot stride ignored.
    #[test]
    fn the_rank_sum_is_the_rank_tree_sum_bit_for_bit() {
        fn tree(values: &[f32]) -> f32 {
            match values {
                [only] => *only,
                _ => {
                    let (low, high) = values.split_at(values.len().div_ceil(2));
                    tree(low) + tree(high)
                }
            }
        }
        let count = 2 * super::ROW_STEP;
        for ranks in [1_usize, 2, 3, 4, 5, 6, 8, 11, 16] {
            for bf16 in [true, false] {
                let partials: Vec<Vec<f32>> = (0..ranks)
                    .map(|rank| {
                        (0..count)
                            .map(|at| match at % 97 {
                                0 => -0.0,
                                1 => 1.0e8 * (rank as f32 + 1.0),
                                _ => value(at * 7 + rank * 13_331) * (1.0 + 1.0 / 3.0),
                            })
                            .collect()
                    })
                    .collect();
                let value_bytes = if bf16 { 2 } else { 4 };
                let stride = count * value_bytes + 256;
                let (out, slots) = (DATA, DATA + count * 4);
                let mut memory = vec![0_u8; slots + ranks * stride];
                for (rank, partial) in partials.iter().enumerate() {
                    for (index, value) in partial.iter().enumerate() {
                        let at = slots + rank * stride + index * value_bytes;
                        if bf16 {
                            put(&mut memory, at, &bf16_bits(*value).to_le_bytes());
                        } else {
                            put(&mut memory, at, &value.to_le_bytes());
                        }
                    }
                }
                put(&mut memory, 0, &(out as u64).to_le_bytes());
                put(&mut memory, 8, &(slots as u64).to_le_bytes());
                put(&mut memory, 16, &(count as u32).to_le_bytes());
                put(&mut memory, 20, &(stride as u32).to_le_bytes());
                put(&mut memory, 24, &(ranks as u32).to_le_bytes());
                put(&mut memory, 28, &u32::from(bf16).to_le_bytes());
                let mut grid = Grid::new(memory);
                grid.dispatch(
                    &super::write_rank_sum(),
                    super::THREADS,
                    (count / super::ROW_STEP) as u32,
                    0,
                );
                let got = floats(&grid.memory, out, count);
                for at in 0..count {
                    let leaves: Vec<f32> = partials
                        .iter()
                        .map(|partial| {
                            if bf16 {
                                f32::from_bits(u32::from(bf16_bits(partial[at])) << 16)
                            } else {
                                partial[at]
                            }
                        })
                        .collect();
                    let sum = tree(&leaves);
                    assert_eq!(
                        got[at].to_bits(),
                        sum.to_bits(),
                        "ranks {ranks} bf16 {bf16} element {at}"
                    );
                }
            }
        }
    }

    #[test]
    fn the_finish_is_its_model_bit_for_bit_and_leaves_a_blocks_first_row() {
        let (rows, width, block) = (8, super::ROW_STEP, 4);
        let residual: Vec<f32> = (0..rows * width).map(|at| value(at + 5)).collect();
        let delta: Vec<f32> = (0..rows * width).map(|at| value(at + 7_001)).collect();
        let norms: Vec<f32> = (0..rows).map(|row| 0.5 + row as f32 / 8.0).collect();
        let (residual_at, delta_at) = (DATA, DATA + rows * width * 4);
        let norms_at = delta_at + rows * width * 4;
        let mut memory = vec![0_u8; norms_at + rows * 4];
        write_floats(&mut memory, residual_at, &residual);
        write_floats(&mut memory, delta_at, &delta);
        write_floats(&mut memory, norms_at, &norms);
        put(&mut memory, 0, &(residual_at as u64).to_le_bytes());
        put(&mut memory, 8, &(delta_at as u64).to_le_bytes());
        put(&mut memory, 16, &(norms_at as u64).to_le_bytes());
        put(&mut memory, 24, &(width as u32).to_le_bytes());
        put(&mut memory, 28, &((block - 1) as u32).to_le_bytes());
        let mut grid = Grid::new(memory);
        grid.dispatch(&super::write_finish(), super::THREADS, rows as u32, 0);
        let got = floats(&grid.memory, residual_at, rows * width);
        for (row, norm) in norms.iter().enumerate() {
            for column in 0..width {
                let at = row * width + column;
                let expected = if row % block == 0 {
                    residual[at]
                } else {
                    norm.mul_add(delta[at], residual[at])
                };
                assert_eq!(
                    got[at].to_bits(),
                    expected.to_bits(),
                    "row {row} column {column}"
                );
            }
        }
    }
    #[test]
    fn the_resolve_names_each_chosen_candidates_row_of_the_head() {
        let (rows, slices, slice) = (3_usize, 32_usize, 7_760_u32);
        let per_row = slices * 16;
        let positions_at = DATA;
        let local_at = positions_at + rows * 16 * 4;
        let out_at = local_at + rows * per_row * 4;
        let mut memory = vec![0_u8; out_at + rows * 16 * 4];
        let mut expected = Vec::new();
        for row in 0..rows {
            for position in 0..per_row {
                let local = ((row * 7 + position * 13) % slice as usize) as u32;
                put(
                    &mut memory,
                    local_at + (row * per_row + position) * 4,
                    &local.to_le_bytes(),
                );
            }
            for lane in 0..16 {
                let position = ((row * 97 + lane * 31) % per_row) as u32;
                put(
                    &mut memory,
                    positions_at + (row * 16 + lane) * 4,
                    &position.to_le_bytes(),
                );
                let local = ((row * 7 + position as usize * 13) % slice as usize) as u32;
                expected.push((position / 16) * slice + local);
            }
        }
        put(&mut memory, 0, &(out_at as u64).to_le_bytes());
        put(&mut memory, 8, &(positions_at as u64).to_le_bytes());
        put(&mut memory, 16, &(local_at as u64).to_le_bytes());
        put(&mut memory, 24, &(per_row as u32).to_le_bytes());
        put(&mut memory, 28, &slice.to_le_bytes());
        let mut grid = Grid::new(memory);
        grid.dispatch(&super::write_resolve(), 32, rows as u32, 0);
        let got: Vec<u32> = (0..rows * 16)
            .map(|at| {
                let at = out_at + 4 * at;
                u32::from_le_bytes(grid.memory[at..at + 4].try_into().expect("four bytes"))
            })
            .collect();
        assert_eq!(got, expected);
    }
}
