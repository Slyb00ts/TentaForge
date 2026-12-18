// =============================================================================
// File: gemm_q8.rs
// Description: The Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.
// Example: kernel-forge gemm-q8 backends/amd/asm/q8_gemm_f16_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

const KERNEL: &str = "q8_gemm_f16";

// Token tiles per wave: sixteen tokens each. Unpacking a weight costs the same whatever the token
// count while the matrix instructions it feeds grow with it, so the wave is deep in tokens.

/// Waves a workgroup holds, and how they divide between rows and token groups. A prompt is wide
/// enough that a hundred and twenty-eight rows to a workgroup fills every compute unit; a
/// continuation's narrowest product has five thousand one hundred and twenty rows, which is forty
/// such workgroups against sixty-four units, so the single-token form takes two waves instead of
/// eight and spreads over all of them.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// **Waves of a workgroup of the wide tile (128 tokens, a prompt's), which is also hoisted now.**
/// Four, 64 rows a workgroup. Priced over the shapes a Qwen 3.8 prompt chunk of 256 tokens runs, with
/// the hoist the wide tile had been refused (`write_hoisted`'s doc): the query/key rows went from 122
/// to 93 us, a card's value rows from 106 to 75 us, the output projection from 89 to 70 us and the
/// 12288-row attention query from 254 to 230 us, every shape answering the same bits.
pub const WIDE_WAVES: usize = 4;
/// Token tiles the widest form carries: eight of sixteen, a hundred and twenty-eight tokens.
pub const WIDE_TOKEN_TILES: usize = 8;
/// Thirty-two-element blocks in one two-hundred-and-fifty-six-element step.
const SUB_BLOCKS: usize = 8;
/// One step of the resident layout: eight scales, then the bytes they scale.
const STEP_BYTES: usize = 16 + 256;
const ACTIVATION_STEP_BYTES: usize = 256 * 2;

/// **Where a product reads the slices of its contraction** (`0x80`, one word): the slices' count as a shift in its low
/// half and the bytes between two slices' outputs in its high half; zero for a product whose contraction is one piece.
pub const SLICE_ARGUMENT: usize = 0x80;

/// **Where a one-row product reads the stream read's fold** (`0x88`): the counters (zero: no fold), the fold's output,
/// its half form (`half_flat`'s order, zero: none) and the normed rows the mean reads; at `0xa8` the fold
/// ([`STREAM_FOLD_SILU`] or [`STREAM_FOLD_MIX`]) and the waves a key's counter waits for; at `0xb0` the fold's width
/// and the row groups a key stands for.
pub const STREAM_FOLD_ARGUMENT: usize = 0x88;
/// `low = silu(Σ slices)` of the `down`-and-inject product's rank columns, as `OP_SILU` sums and rounds them.
pub const STREAM_FOLD_SILU: u32 = 1;
/// `x = (Σ_b sigmoid(a_b) · c_b) · 1/4` of the `up` product's four branches, as `OP_MIX` rounds it.
pub const STREAM_FOLD_MIX: u32 = 2;
/// `half(silu(Σ gate slices) · Σ up slices)` of the shared expert's gate and up products (two dispatches meeting on one
/// key), as `OP_SILU_MUL` rounds it into the down product's flat half.
pub const STREAM_FOLD_SILU_MUL: u32 = 3;
/// `y · sigmoid(logit)` of the shared expert's down product in place, the logit folded from the router's sixteen
/// partials of the shared gate's row by `route_for`'s halving tree, as `OP_SIGMOID_GATE` rounds it.
pub const STREAM_FOLD_GATE: u32 = 4;

/// **The stream read's elementwise step, by the last wave to store a key's rows** (one row): a key is the product's row
/// group modulo the groups it stands for (the `down` product's slices of a group meet on one key, the `up` product's
/// four branches of 32 columns on another), its counter is back at zero for the next product, and the last wave runs
/// the operation over the key's 32 columns with `StreamOps`' single-precision denormals, the slices and branches in
/// its order. A product of more than one row, or without the word, skips it.
pub(crate) fn stream_fold(out: &mut Source, group_rows: usize) {
    assert_eq!(group_rows, 32, "a key's columns are one wave's lanes");
    out.comment("the stream read's fold: s[48:49] counters, s[50:51] out, s[52:53] its half form, s[54:55] c,");
    out.comment("s56 the fold, s57 the waves a key waits for, s58 the width, s59 the groups a key stands for");
    out.line(&format!(
        "s_load_dwordx8 s[48:55], s[0:1], {STREAM_FOLD_ARGUMENT:#x}"
    ));
    out.line(&format!(
        "s_load_dwordx4 s[56:59], s[0:1], {:#x}",
        STREAM_FOLD_ARGUMENT + 0x20
    ));
    out.comment("the product's output, its first slice's plane");
    out.line("s_load_dwordx2 s[60:61], s[0:1], 0x0");
    out.line("s_wait_kmcnt 0x0");
    out.line("s_cmp_eq_u64 s[48:49], 0");
    out.line("s_cbranch_scc1 .Lfolded");
    out.line("s_mov_b32 s62, s16");
    out.label(".Lfold_key");
    out.line("s_cmp_ge_u32 s62, s59");
    out.line("s_cbranch_scc0 .Lfold_keyed");
    out.line("s_sub_u32 s62, s62, s59");
    out.line("s_branch .Lfold_key");
    out.label(".Lfold_keyed");
    out.line(&format!("s_mul_i32 s63, s62, {group_rows}"));
    out.line("s_cmp_ge_u32 s63, s58");
    out.line("s_cbranch_scc1 .Lfolded");
    out.comment("this wave's rows are in the level-two cache before it announces itself");
    out.line("s_wait_storecnt 0x0");
    out.line("s_mov_b32 exec_lo, 1");
    out.line("s_lshl_b32 s64, s62, 2");
    out.line("v_mov_b32 v5, s64");
    out.line("v_mov_b32 v6, 1");
    out.line("global_atomic_add_u32 v7, v5, v6, s[48:49] th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    out.line("v_readfirstlane_b32 s64, v7");
    out.line("s_add_u32 s64, s64, 1");
    out.line("s_cmp_lg_u32 s64, s57");
    out.line("s_cbranch_scc1 .Lfolded");
    out.comment(
        "the last: the counter back to zero for the next product, every other wave is past it",
    );
    out.line("v_mov_b32 v6, 0");
    out.line("global_store_dword v5, v6, s[48:49] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, -1");
    out.line("v_and_b32 v8, 31, v0");
    out.line("v_add_u32 v8, s63, v8");
    out.line("v_cmp_gt_u32 vcc_lo, s58, v8");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v9, 2, v8");
    out.comment("StreamOps keeps single-precision denormals; this product flushes them");
    out.line("s_denorm_mode 0xf");
    out.line(&format!("s_cmp_eq_u32 s56, {STREAM_FOLD_MIX}"));
    out.line("s_cbranch_scc1 .Lfold_mix");
    out.line(&format!("s_cmp_eq_u32 s56, {STREAM_FOLD_SILU_MUL}"));
    out.line("s_cbranch_scc1 .Lfold_silu_mul");
    out.line(&format!("s_cmp_eq_u32 s56, {STREAM_FOLD_GATE}"));
    out.line("s_cbranch_scc1 .Lfold_gate");
    out.comment("SiLU: the slices' planes (s38 their count as a shift, s39 the bytes between two), all issued, then");
    out.comment("added in ascending order");
    out.line("s_lshl_b32 s65, 1, s38");
    out.line("v_mov_b32 v6, v9");
    for slice in 0..16 {
        if slice > 0 {
            out.line(&format!("s_cmp_gt_u32 s65, {slice}"));
            out.line("s_cbranch_scc0 .Lfold_loaded");
            out.line("v_add_u32 v6, s39, v6");
        }
        out.line(&format!(
            "global_load_dword v{}, v6, s[60:61] scope:SCOPE_DEV",
            10 + slice
        ));
    }
    out.label(".Lfold_loaded");
    out.line("s_wait_loadcnt 0x0");
    for slice in 1..16 {
        out.line(&format!("s_cmp_gt_u32 s65, {slice}"));
        out.line("s_cbranch_scc0 .Lfold_summed");
        out.line(&format!("v_add_f32 v10, v10, v{}", 10 + slice));
    }
    out.label(".Lfold_summed");
    super::stream::silu(out, 4, 10, 5);
    out.line("global_store_dword v9, v4, s[50:51]");
    super::stream::store_half_flat(out, 4, 8, 52, ".Lfold_silu_half");
    out.line("s_branch .Lfolded");
    out.label(".Lfold_mix");
    out.comment("the mean: each branch's sigmoid gate times its normed branch, from the first, then a quarter");
    for branch in 0..4 {
        out.line(&format!("s_mul_i32 s66, s58, {branch}"));
        out.line("v_add_u32 v6, s66, v8");
        out.line("v_lshlrev_b32 v6, 2, v6");
        out.line("global_load_dword v3, v6, s[60:61] scope:SCOPE_DEV");
        out.line("global_load_dword v4, v6, s[54:55] scope:SCOPE_DEV");
        out.line("s_wait_loadcnt 0x0");
        super::stream::sigmoid(out, 5, 3, 6);
        if branch == 0 {
            out.line("v_mul_f32 v7, v5, v4");
        } else {
            out.line("v_mul_f32 v5, v5, v4");
            out.line("v_add_f32 v7, v7, v5");
        }
    }
    out.line("v_mul_f32 v7, 0x3e800000, v7");
    out.line("global_store_dword v9, v7, s[50:51]");
    super::stream::store_half_flat(out, 7, 8, 52, ".Lfold_mix_half");
    out.line("s_branch .Lfolded");
    out.label(".Lfold_silu_mul");
    out.comment("the gate's slices from s[50:51] and the up's from s[54:55] (s38 their count as a shift, s39 the bytes");
    out.comment(
        "between two), all issued, each added in ascending order; then silu(gate) * up as its half",
    );
    out.line("s_lshl_b32 s65, 1, s38");
    out.line("v_mov_b32 v6, v9");
    for slice in 0..16 {
        if slice > 0 {
            out.line(&format!("s_cmp_gt_u32 s65, {slice}"));
            out.line("s_cbranch_scc0 .Lfold_silu_mul_loaded");
            out.line("v_add_u32 v6, s39, v6");
        }
        out.line(&format!(
            "global_load_dword v{}, v6, s[50:51] scope:SCOPE_DEV",
            10 + slice
        ));
        out.line(&format!(
            "global_load_dword v{}, v6, s[54:55] scope:SCOPE_DEV",
            28 + slice
        ));
    }
    out.label(".Lfold_silu_mul_loaded");
    out.line("s_wait_loadcnt 0x0");
    for slice in 1..16 {
        out.line(&format!("s_cmp_gt_u32 s65, {slice}"));
        out.line("s_cbranch_scc0 .Lfold_silu_mul_summed");
        out.line(&format!("v_add_f32 v10, v10, v{}", 10 + slice));
        out.line(&format!("v_add_f32 v28, v28, v{}", 28 + slice));
    }
    out.label(".Lfold_silu_mul_summed");
    super::stream::silu(out, 4, 10, 5);
    out.line("v_mul_f32 v4, v4, v28");
    super::stream::store_half_flat(out, 4, 8, 52, ".Lfold_silu_mul_half");
    out.line("s_branch .Lfolded");
    out.label(".Lfold_gate");
    out.comment("the shared gate's logit from its sixteen partials at s[54:55]: eight[k] = a[k] + a[k + 8],");
    out.comment("four[k] = eight[k] + eight[k + 4], two = (four[0] + four[2], four[1] + four[3]), two[0] + two[1]");
    out.line("v_mov_b32 v6, 0");
    for quad in 0..4 {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v6, s[54:55] offset:{} scope:SCOPE_DEV",
            28 + 4 * quad,
            31 + 4 * quad,
            16 * quad
        ));
    }
    out.line("global_load_dword v4, v9, s[60:61] scope:SCOPE_DEV");
    out.line("s_wait_loadcnt 0x0");
    for k in 0..8 {
        out.line(&format!("v_add_f32 v{}, v{}, v{}", 10 + k, 28 + k, 36 + k));
    }
    for k in 0..4 {
        out.line(&format!("v_add_f32 v{}, v{}, v{}", 18 + k, 10 + k, 14 + k));
    }
    out.line("v_add_f32 v22, v18, v20");
    out.line("v_add_f32 v23, v19, v21");
    out.line("v_add_f32 v3, v22, v23");
    super::stream::sigmoid(out, 5, 3, 6);
    out.line("v_mul_f32 v4, v4, v5");
    out.line("global_store_dword v9, v4, s[50:51]");
    out.label(".Lfolded");
}

/// **Reads the slices word and takes the slice from the workgroup's identifier** (`SLICE_ARGUMENT`): the low `shift`
/// bits of the identifier name the slice (`s41`) and the rest is the identifier the program read before (`s14`).
/// `s[38:39]` hold the word, `s40` is free after. A product of one slice reads a zero word and runs as it always did.
pub(crate) fn slice_prologue(out: &mut Source) {
    out.comment("the contraction's slices: the low bits of the identifier name the slice");
    out.line("s_lshl_b32 s40, 1, s38");
    out.line("s_add_i32 s40, s40, -1");
    out.line("s_and_b32 s41, ttmp9, s40");
    out.line("s_lshr_b32 s14, ttmp9, s38");
}

/// **Moves a sliced product to its slice's steps** (after every figure that reads the whole contraction): the weights
/// by the slice's first step at `s26` bytes a step, the activation by `activation_step` bytes a step, the output by the
/// slice times the word's stride, and the loop's steps (`s10`) cut to a slice's. Each slice sums its own steps from zero
/// in the order the whole product sums them; a consumer adds the slices in ascending order.
pub(crate) fn slice_bases(out: &mut Source, activation_step: usize) {
    out.line("s_lshr_b32 s42, s10, s38");
    out.line("s_mul_i32 s43, s41, s42");
    out.line("s_mul_i32 s40, s43, s26");
    out.line("s_add_u32 s6, s6, s40");
    out.line("s_addc_u32 s7, s7, 0");
    out.line(&format!("s_mul_i32 s40, s43, {activation_step}"));
    out.line("s_add_u32 s8, s8, s40");
    out.line("s_addc_u32 s9, s9, 0");
    out.line("s_mul_i32 s40, s41, s39");
    out.line("s_add_u32 s4, s4, s40");
    out.line("s_addc_u32 s5, s5, 0");
    out.line("s_mov_b32 s10, s42");
}

/// **`hoist` issues a whole super-block's weights, and as many of its activation steps as the
/// registers hold, before anything is waited on.**
///
/// The loop used to load one block's sixteen bytes a lane, load one step's activation tile, stop on
/// both, spend them, and go round: sixteen stops a super-block, each on about three quarters of a
/// kibibyte a wave. `TF-P02-062` priced what that is against the `Q4_K` tile, which `TF-P02-053`
/// had already taught to hold its super-block: on the same board in the same step the `Q4_K` tile
/// read `606 GB/s` and this one `407`, and the difference is bytes in flight, not the grid — the
/// narrowest continuation product is forty workgroups of eight waves against sixty-four units
/// either way.
///
/// Hoisted, a super-block is sixteen weight loads issued together and `banks` sub-blocks of
/// activations behind them, so a super-block is `8 / banks` stops instead of sixteen. It costs
/// `28 * ROW_TILES` registers for the weights and `8 * TOKEN_TILES * (banks - 1)` for the
/// activations, which is why it is a parameter and not the shape. On the sixteen-token tile it is
/// `407 → 564 GB/s` by the skip pricing, and `4.6` to `4.9 ms` off a batched step.
///
/// **The single token is hoisted too** (Qwen4-35B-A3B's decode, 2026-12-09): one row's product is a few super-blocks a
/// wave over few workgroups, so the bytes a wave keeps in flight set its rate. Cold weights, the R9700, one row: the
/// stream read's 260-row plane of 8,192 7.85 -> 7.18 us, its 8,192-row plane of 256 7.31 -> 6.52, the 12,288-row
/// projection of 2,048 49.1 -> 46.2, 2,048 of 4,096 19.2 -> 17.8, the shared expert's 512 of 2,048 6.25 -> 4.95, the
/// same sums in the same order.
///
/// The wide prompt tile stays unhoisted. At 184 registers it is already past a hundred and fifty,
/// and hoisting takes it to 208, which LLVM's gfx1201 model puts at seven waves a SIMD instead of
/// eight: three resident eight-wave workgroups a WGP instead of four. `TF-P02-088` measured the
/// hoisted wide tile through the serving path (an old-base `+1.65%` Qwen 3.8 prefill screen, then
/// a partial final matrix) and adopted nothing: the PM cancelled the matrix with the early cells
/// within noise. Revisit only with new evidence.
pub fn write_hoisted(token_tiles: usize, row_tiles: usize, flat: bool, hoist: bool) -> String {
    write_hoisted_grouped(token_tiles, row_tiles, flat, hoist, TILED_WAVES)
}

/// See [`write_hoisted`], with the waves of a tiled workgroup chosen: they share nothing, so this
/// changes only how many rows a workgroup answers and how many compute units the grid reaches.
pub fn write_hoisted_grouped(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    hoist: bool,
    row_groups: usize,
) -> String {
    write_form(token_tiles, row_tiles, flat, hoist, row_groups, false)
}

/// **The one-token form with the next stage's loads in flight** (`q8_gemm_f16_t1_ahead`, 2026-12-18): the flat hoisted
/// form of [`write_hoisted`]`(1, 1, true, true)` that prefetches as the narrow tiles do, the same steps in the same order,
/// so the same bits. A second program, not a second body of the first, because the prefetch's registers raise the
/// granule: the backend chooses it by the plane (`Q8_T1_AHEAD` in its product selection), never by the pass.
pub fn write_flat_ahead() -> String {
    write_form(1, 1, true, true, TILED_WAVES, true)
}

fn write_form(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    hoist: bool,
    row_groups: usize,
    ahead: bool,
) -> String {
    assert!(
        !ahead || (flat && hoist),
        "only the hoisted one-token form has an ahead twin"
    );
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    let token_tiles = token_tiles.max(1);
    let row_tiles = row_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    #[allow(non_snake_case)]
    let ROW_TILES = row_tiles;
    // register file
    let araw = 8;
    // The raw bank holds one block of every row tile, or the whole super-block of them.
    let raw = |block: usize, tile: usize| {
        if hoist {
            araw + 4 * (block * ROW_TILES + tile)
        } else {
            araw + 4 * tile
        }
    };
    let af = araw
        + if hoist {
            4 * SUB_BLOCKS * ROW_TILES
        } else {
            4 * ROW_TILES
        };
    // **Sub-blocks of activations held at once: thirty-two registers' worth beside the hoisted
    // weights**, so four at one token tile and two at two. A sub-block is two matrix steps of four
    // registers a token tile. `TF-P02-062` swept this at one token tile on the one-row batched
    // step: eight banks (`v137`) `37.98 ms`, four (`v105`) `37.59`, two (`v89`) `37.81` — the
    // stops a super-block pays and the waves a unit holds trade against each other, and four is
    // where the trade is best.
    let banks = if hoist {
        (32 / (8 * TOKEN_TILES)).clamp(1, SUB_BLOCKS)
    } else {
        1
    };
    let b = af + 8 * ROW_TILES;
    // The activation operand of one matrix step: a bank's slot for the block, and the step's half
    // of it. The unhoisted loop refills one slot's first half every step.
    // **The next stage's loads go out before this stage's are spent** (`prefetch`, 2026-12-18): a narrow tile's
    // super-block is cut into stages of a bank each, and the loads a stage spends were issued two stages (its
    // activations) and a whole super-block (its weights) before it, so a wave keeps the next super-block's bytes in
    // flight while it computes this one's. Two sets of activation slots, by the stage's parity, and a second set of
    // scales. The matrix steps, their operands and their order are the same, so every answer is the same bits.
    //
    // **The tiles always, the single token only in its ahead program** ([`write_flat_ahead`]). The one-token form
    // prefetched everywhere served Qwen3.5 0.8B's decode 3.6 % faster on one R9700 and 4.5 % on the pair, but
    // Qwen4-35B-A3B's 1.1 % slower on one card, half of it in the launched form and half in the persistent program's
    // body (evidence/TF-P02-082/amd-q8-prefetch-and-vox-epilogue-20261218.md). So `q8_gemm_f16_t1` and its phase body
    // keep the hoisted loop, and the backend launches the ahead program for the planes its table names
    // (evidence/TF-P02-082/amd-q8-t1-ahead-table-20261218.md).
    let prefetch = hoist && ((!flat && TOKEN_TILES <= 2) || ahead);
    // **VoxCPM2's epilogue** (`vox::product_epilogue`, 2026-12-18): a tiled hoisted product reads the word and, where
    // it names a mode, writes what the dispatch after it would have written in place of its rows.
    let epilogue = hoist && !flat;
    let parities = if prefetch { 2 } else { 1 };
    let operand_in = |parity: usize, block: usize, tile: usize, step: usize| {
        if hoist {
            b + 8 * ((parity * banks + block % banks) * TOKEN_TILES + tile) + 4 * step
        } else {
            b + 8 * tile
        }
    };
    let acc = b + 8 * TOKEN_TILES * banks * parities;
    let sc = acc + 8 * ROW_TILES * TOKEN_TILES;
    let bias = sc + 4 * ROW_TILES;
    let neg = bias + 1;
    let wh = neg + 1;
    let wq = wh + ROW_TILES;
    let xq = wq + ROW_TILES;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let pt = tmp + 4;
    // the next super-block's scales, moved into `sc` when its first stage is spent (`prefetch` only)
    let scn = pt + 2;

    // A continuation has one token, and a tile has sixteen columns. Reading a materialised tile
    // means reading the same token sixteen times, which is why this shape ran at half the board's
    // bandwidth; the single-token form reads the token itself and every column reads the same
    // sixteen bytes, so every activation offset is a sixteenth of the tiled one.
    let act = |bytes: usize| if flat { bytes / 16 } else { bytes };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat { FLAT_WAVES } else { row_groups };
    #[allow(non_snake_case)]
    let TOKEN_GROUPS = 1;
    let rows_per_group = 16 * ROW_TILES * ROW_GROUPS;
    let tokens_per_group = 16 * TOKEN_TILES * TOKEN_GROUPS;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    // **The name says the shape, because two shapes can share one token tile.** A single token tile
    // is `_t1` when it carries the flat single token and `_t16` when it carries a tile of sixteen;
    // those are different programs and one name for both is how a header comes to claim to be a
    // program it is not.
    let suffix = if flat && ahead {
        "_t1_ahead".to_string()
    } else if flat {
        "_t1".to_string()
    } else if TOKEN_TILES == WIDE_TOKEN_TILES {
        String::new()
    } else {
        format!("_t{}", 16 * TOKEN_TILES)
    };
    let file = format!("{KERNEL}{suffix}_gfx1201_v1.s");
    let mut out = Source::new(
        &file,
        "gfx1201 Q8_0 matrix product on half-precision WMMA. The resident layout is ours: a stored Q8_0 block is thirty-four bytes and has no alignment a vector load can use, so a step is rewritten as eight scales followed by the two hundred and fifty-six bytes they scale, which keeps a row a single stream. A biased byte placed in the mantissa of a half reads back as 1152 + q exactly, so the whole dequantization is one mask, one subtraction and one scale.",
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    out.line(&format!(
        "s_load_dwordx2 s[38:39], s[0:1], {SLICE_ARGUMENT:#x}"
    ));
    out.comment("s[34:35] the mirror (zero none), s33 its tokens and the BF16 exchange's bit");
    out.line(&format!(
        "s_load_dwordx2 s[34:35], s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ARGUMENT
    ));
    out.line(&format!(
        "s_load_dword s33, s[0:1], {:#x}",
        super::gemm_mxfp4::MIRROR_ROWS_ARGUMENT
    ));
    if epilogue {
        out.comment("VoxCPM2's epilogue (vox::PRODUCT_EPILOGUE_ARGUMENT, zero none)");
        super::vox::product_epilogue_words(&mut out);
    }
    out.line("s_waitcnt lgkmcnt(0)");
    if epilogue {
        super::vox::product_epilogue_mode(&mut out);
    }
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    slice_prologue(&mut out);
    out.line("s_and_b32 s15, s14, s13");
    out.line("s_lshr_b32 s16, s14, s12");
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    out.comment("A row is one stream: eight scales then the bytes they scale, per step.");
    out.comment("How many rows of a group hold their steps together is the caller's layout, not");
    out.comment("this program's: a shift of zero is row-major and anything else is a group stride");
    out.comment("with an offset inside it. Both callers of this program store differently.");
    out.line(&format!("s_mul_i32 s23, s10, {STEP_BYTES}"));
    out.line("s_lshl_b32 s23, s23, s25");
    out.line(&format!("s_lshl_b32 s26, {STEP_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!(
        "s_mul_i32 s20, s10, {}",
        16 * ACTIVATION_STEP_BYTES
    ));
    out.line("s_mov_b32 s22, 0x00ff00ff");
    out.line(&format!("v_and_b32 v{tmp}, {}, v2", ROW_GROUPS - 1));
    out.line(&format!(
        "v_mul_u32_u24 v{rowb}, {}, v{tmp}",
        16 * ROW_TILES
    ));
    out.line(&format!("v_add_u32 v{rowb}, s17, v{rowb}"));
    out.line(&format!(
        "v_lshrrev_b32 v{tbase}, {}, v2",
        (ROW_GROUPS - 1).ilog2() + 1
    ));
    out.line(&format!(
        "v_mul_u32_u24 v{tbase}, {}, v{tbase}",
        16 * TOKEN_TILES
    ));
    out.line(&format!("v_add_u32 v{tbase}, s19, v{tbase}"));
    out.line(&format!("v_mov_b32 v{bias}, 0x64006400"));
    out.line(&format!("v_mov_b32 v{neg}, 0xe480e480"));
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 1));
    for tile in 0..ROW_TILES {
        out.line(&format!("v_add_u32 v{tmp}, {}, v3", 16 * tile));
        out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v{tmp}"));
        if epilogue {
            super::vox::product_row(&mut out, tmp, pt, tile);
        }
        out.line(&format!("v_lshrrev_b32 v{pt}, s25, v{tmp}"));
        out.line(&format!("v_mul_lo_u32 v{}, s23, v{pt}", wh + tile));
        out.line(&format!("v_and_b32 v{pt}, s27, v{tmp}"));
        out.line(&format!("v_mul_u32_u24 v{pt}, {STEP_BYTES}, v{pt}"));
        out.line(&format!("v_add_u32 v{0}, v{pt}, v{0}", wh + tile));
        out.line(&format!(
            "v_add_u32 v{0}, v{1}, v{2}",
            wq + tile,
            tmp + 1,
            wh + tile
        ));
        out.line(&format!("v_add_u32 v{0}, 16, v{0}", wq + tile));
    }
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        out.line(&format!("v_add_u32 v{xq2}, {}, v{xq}", act(0x1000)));
    } else {
        out.comment(
            "The activation tile is stored lane-major: the sixteen bytes one lane reads for one",
        );
        out.comment(
            "matrix step sit at sixteen times the lane inside a five-hundred-and-twelve-byte",
        );
        out.comment("tile, so one instruction fetches that whole tile rather than sixteen rows.");
        out.line(&format!("v_lshlrev_b32 v{}, 4, v1", tmp + 2));
        out.line(&format!("v_lshrrev_b32 v{}, 4, v{tbase}", tmp + 3));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{tmp}, {tile}, v{}", tmp + 3));
            out.line(&format!("v_mul_lo_u32 v{}, s20, v{tmp}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{1}, v{0}", xq + tile, tmp + 2));
            out.line(&format!(
                "v_add_u32 v{}, 0x1000, v{}",
                xq2 + tile,
                xq + tile
            ));
        }
    }
    for index in 0..8 * ROW_TILES * TOKEN_TILES {
        out.line(&format!("v_mov_b32 v{}, 0", acc + index));
    }
    slice_bases(&mut out, act(8 * 1024));
    let weights_of = |out: &mut Source, block: usize| {
        for tile in 0..ROW_TILES {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:{}",
                raw(block, tile),
                raw(block, tile) + 1,
                wq + tile,
                block * 32
            ));
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{}, s[6:7] offset:{}",
                raw(block, tile) + 2,
                raw(block, tile) + 3,
                wq + tile,
                block * 32 + 16
            ));
        }
    };
    let activations_into = |out: &mut Source, parity: usize, block: usize, step: usize| {
        for tile in 0..TOKEN_TILES {
            let base = if block < 4 { xq } else { xq2 } + tile;
            let offset = act((block % 4) * 1024 + step * 512);
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{offset}",
                operand_in(parity, block, tile, step),
                operand_in(parity, block, tile, step) + 3
            ));
        }
    };
    let activations_of =
        |out: &mut Source, block: usize, step: usize| activations_into(out, 0, block, step);
    // one matrix step of a block: its weights unpacked and scaled, then every tile's product
    let spend = |out: &mut Source, block: usize, step: usize, parity: usize| {
        for tile in 0..ROW_TILES {
            out.comment("One mask reaches bytes zero and two of a word, so a register of the");
            out.comment("operand holds contraction values zero and two rather than zero and one.");
            out.comment("The activation tile is written in that same order, which is why no byte");
            out.comment("shuffle appears here.");
            for half in 0..2 {
                let source = raw(block, tile) + 2 * step + half;
                out.line(&format!(
                    "v_and_or_b32 v{}, v{source}, s22, v{bias}",
                    af + 8 * tile + 2 * half
                ));
                out.line(&format!("v_lshrrev_b32 v{}, 8, v{source}", pt + half));
            }
            for half in 0..2 {
                out.line(&format!(
                    "v_and_or_b32 v{}, v{}, s22, v{bias}",
                    af + 8 * tile + 2 * half + 1,
                    pt + half
                ));
            }
            out.comment("The seed's own value is removed before the scale is applied. Both");
            out.comment("`1152 + q` and `q` are exact in half precision, so this subtraction is");
            out.comment("exact, whereas scaling first cancels away most of a small weight.");
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_add_f16 v{0}, v{0}, v{neg}",
                    af + 8 * tile + index
                ));
            }
            for index in 0..4 {
                out.line(&format!(
                    "v_pk_mul_f16 v{0}, v{0}, v{1} op_sel:[0,{2}] op_sel_hi:[1,{2}]",
                    af + 8 * tile + index,
                    sc + 4 * tile + block / 2,
                    block % 2
                ));
            }
        }
        for tile in 0..ROW_TILES {
            for token in 0..TOKEN_TILES {
                let target = acc + 8 * (tile * TOKEN_TILES + token);
                out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    af + 8 * tile,
                    af + 8 * tile + 3,
                    operand_in(parity, block, token, step),
                    operand_in(parity, block, token, step) + 3,
                    target + 7
                ));
            }
        }
    };
    if prefetch {
        prefetched_superblocks(
            &mut out,
            &Stages {
                banks,
                row_tiles: ROW_TILES,
                sc,
                scn,
                wh,
                wq,
                xq,
                xq2,
                token_tiles: TOKEN_TILES,
                advance: act(8 * 1024),
                weights: &weights_of,
                activations: &activations_into,
                spend: &spend,
            },
        );
    } else {
        out.line("s_mov_b32 s21, 0");
        out.label(".Lsuperblock");
        out.comment("the eight scales of this lane's row, one load for the whole step");
        for tile in 0..ROW_TILES {
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
                sc + 4 * tile,
                sc + 4 * tile + 3,
                wh + tile
            ));
        }
        if hoist {
            out.comment("the whole super-block's weights, issued before any of them is waited on");
            for block in 0..SUB_BLOCKS {
                weights_of(&mut out, block);
            }
        }
        out.comment("eight blocks of thirty-two, two matrix steps each");
        for block in 0..SUB_BLOCKS {
            if !hoist {
                weights_of(&mut out, block);
            } else if block % banks == 0 {
                out.comment("this bank's sub-blocks, and the only stop they will need");
                for offset in 0..banks {
                    for step in 0..2 {
                        activations_of(&mut out, block + offset, step);
                    }
                }
                out.line("s_waitcnt vmcnt(0)");
            }
            for step in 0..2 {
                if !hoist {
                    activations_of(&mut out, block, step);
                    out.comment(
                        "Issuing both steps' tiles before either waits was measured and is slower",
                    );
                    out.comment("here, the same way the deeper pipelines of the Q4_K kernel were.");
                    out.line("s_waitcnt vmcnt(0)");
                }
                spend(&mut out, block, step, 0);
            }
        }
        for tile in 0..ROW_TILES {
            out.line(&format!("v_add_u32 v{0}, s26, v{0}", wh + tile));
            out.line(&format!("v_add_u32 v{0}, s26, v{0}", wq + tile));
        }
        for tile in 0..TOKEN_TILES {
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                xq + tile,
                act(8 * 1024)
            ));
            out.line(&format!(
                "v_add_u32 v{0}, {1}, v{0}",
                xq2 + tile,
                act(8 * 1024)
            ));
        }
        out.line("s_add_u32 s21, s21, 1");
        out.line("s_cmp_lt_u32 s21, s10");
        out.line("s_cbranch_scc1 .Lsuperblock");
    }
    if epilogue {
        out.line("s_cmp_eq_u32 s58, 0");
        out.line("s_cbranch_scc1 .Lrows_out");
        assert!(
            acc - araw >= 32,
            "the epilogue's scratch is the spent weights' and operands' registers"
        );
        super::vox::product_epilogue(
            &mut out,
            &super::vox::ProductEpilogue {
                acc,
                row_tiles: ROW_TILES,
                token_tiles: TOKEN_TILES,
                rowb,
                tbase,
                scratch: araw,
            },
        );
        out.line("s_branch .Lepilogue_end");
        out.label(".Lrows_out");
    }
    out.comment("the result, token major");
    if flat {
        out.comment(
            "Every column of the tile answered the same token, so only the first is written",
        );
        out.comment("and the buffer downstream holds one token rather than sixteen copies of it.");
        out.line("v_cmp_eq_u32 vcc_lo, 0, v3");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    }
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 2));
    for tile in 0..ROW_TILES {
        for token in 0..TOKEN_TILES {
            let source = acc + 8 * (tile * TOKEN_TILES + token);
            out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
            if token > 0 {
                out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * token));
            }
            out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
            out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
            if tile > 0 {
                out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * tile));
            }
            out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
            out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{source}:{}], s[4:5]",
                source + 3
            ));
            out.line(&format!(
                "global_store_dwordx4 v{tmp}, v[{}:{}], s[4:5] offset:16",
                source + 4,
                source + 7
            ));
        }
    }
    out.comment("**the same rows into the mirror** (the pair scaling series of 2026-12-12), the tile's tokens below the");
    out.comment("mirror's (the pass's real rows), as f32 rows or, under the BF16 exchange, two bytes a value at half the offset");
    out.line("s_mov_b32 s36, exec_lo");
    super::gemm_mxfp4::mirror_block(&mut out, (sc, sc + 1), |out, bf16| {
        for tile in 0..ROW_TILES {
            for token in 0..TOKEN_TILES {
                let source = acc + 8 * (tile * TOKEN_TILES + token);
                // (every lane back before its token is computed: the last tile's mask may have left none)
                out.line("s_mov_b32 exec_lo, s36");
                out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
                if token > 0 {
                    out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * token));
                }
                out.line(&format!("v_cmp_gt_u32 vcc_lo, s33, v{tmp}"));
                out.line("s_and_b32 exec_lo, s36, vcc_lo");
                out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
                out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
                if tile > 0 {
                    out.line(&format!("v_add_u32 v{0}, {1}, v{0}", tmp + 1, 16 * tile));
                }
                out.line(&format!("v_add_u32 v{tmp}, v{}, v{tmp}", tmp + 1));
                out.line(&format!("v_lshlrev_b32 v{tmp}, 2, v{tmp}"));
                super::gemm_mxfp4::mirror_store(out, source, tmp, bf16);
            }
        }
    });
    out.label(".Lnomirror");
    out.line("s_mov_b32 exec_lo, s36");
    if flat {
        stream_fold(&mut out, rows_per_group);
    }
    if epilogue {
        out.label(".Lepilogue_end");
    }
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

/// **A load of a prefetched super-block** (`prefetch`), by what it fills: the super-block's scales, a stage's weights or
/// a stage's activations, the super-block counted from the one the loop stands at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Load {
    Scales(usize),
    Weights(usize, usize),
    Activations(usize, usize),
}

/// **The loads in the order they were issued**, one entry an instruction: a load is waited on by how many were issued
/// after it, since a wave's loads land in the order it issued them.
#[derive(Clone, Default)]
struct Issued(Vec<Load>);

impl Issued {
    fn push(&mut self, load: Load, instructions: usize) {
        self.0.extend(std::iter::repeat_n(load, instructions));
    }

    /// The loads issued after the last of `needed`: the count a wait for all of them stops at.
    fn behind(&self, needed: &[Load]) -> usize {
        let last = self
            .0
            .iter()
            .rposition(|load| needed.contains(load))
            .expect("a stage waits only for loads issued before it");
        self.0.len() - 1 - last
    }
}

/// What [`prefetched_superblocks`] reads of the program it writes into: the registers and the three writers.
struct Stages<'a> {
    banks: usize,
    row_tiles: usize,
    token_tiles: usize,
    sc: usize,
    scn: usize,
    wh: usize,
    wq: usize,
    xq: usize,
    xq2: usize,
    /// The activation bytes of a super-block.
    advance: usize,
    weights: &'a dyn Fn(&mut Source, usize),
    activations: &'a dyn Fn(&mut Source, usize, usize, usize),
    spend: &'a dyn Fn(&mut Source, usize, usize, usize),
}

/// **The super-blocks of a narrow tile with the next one's loads in flight** (`prefetch`, 2026-12-18).
///
/// A super-block is cut into stages of a bank's sub-blocks. When a stage is spent, its registers take what is next
/// for them: its activation slots (one set a parity) the activations of the stage two on, its weights those of the
/// same stage of the next super-block, and the first stage's moved scales the next super-block's. The prologue issues
/// what the stages before the first would have, in their order, so every pass of the loop finds the loads it waits
/// for as many instructions back; each wait stops at the loads issued after the ones it needs, counted by [`Issued`]
/// over the first pass and a later one, the lesser. The last super-block is written apart and loads nothing past
/// itself. Each stage spends its blocks and steps as the unprefetched loop does, in the same order.
fn prefetched_superblocks(out: &mut Source, stages: &Stages) {
    let mut issued = Issued::default();
    let count = SUB_BLOCKS / stages.banks;
    assert!(
        count.is_multiple_of(2),
        "the activation slots alternate between two stages"
    );
    out.comment("the first super-block's loads, in the order a super-block before it would have issued them");
    for stage in 0..count {
        if stage == 0 {
            scales(out, &mut issued, stages, 0);
        }
        if stage + 2 >= count {
            activations(out, &mut issued, stages, 0, stage + 2 - count);
        }
        weights(out, &mut issued, stages, 0, stage);
    }
    let lesser = |a: Vec<usize>, b: Vec<usize>| -> Vec<usize> {
        a.into_iter().zip(b).map(|(a, b)| a.min(b)).collect()
    };
    let counted = |passes: &[bool]| -> Vec<usize> {
        let mut seen = issued.clone();
        let mut waits = Vec::new();
        for (at, &next) in passes.iter().enumerate() {
            waits = superblock(&mut Source::deferred(), &mut seen, stages, at, next, None);
        }
        waits
    };
    let looped = lesser(counted(&[true]), counted(&[true, true]));
    let last = lesser(counted(&[false]), counted(&[true, false]));
    out.line("s_mov_b32 s21, 0");
    out.line("s_cmp_le_u32 s10, 1");
    out.line("s_cbranch_scc1 .Llastblock");
    out.label(".Lsuperblock");
    superblock(out, &mut issued.clone(), stages, 0, true, Some(&looped));
    out.line("s_add_u32 s21, s21, 1");
    out.line("s_add_u32 s24, s21, 1");
    out.line("s_cmp_lt_u32 s24, s10");
    out.line("s_cbranch_scc1 .Lsuperblock");
    out.label(".Llastblock");
    out.comment("the last super-block, which loads nothing past itself");
    superblock(out, &mut issued, stages, 0, false, Some(&last));
}

/// One super-block's stages (`at`), loading the next one's where `next`; answers the wait counts it found, and writes
/// `waits` where given.
fn superblock(
    out: &mut Source,
    issued: &mut Issued,
    stages: &Stages,
    at: usize,
    next: bool,
    waits: Option<&[usize]>,
) -> Vec<usize> {
    let count = SUB_BLOCKS / stages.banks;
    let mut found = Vec::with_capacity(count);
    let mut activations_at = at;
    for stage in 0..count {
        let mut needed = vec![Load::Weights(at, stage), Load::Activations(at, stage)];
        if stage == 0 {
            needed.push(Load::Scales(at));
        }
        found.push(issued.behind(&needed));
        let wait = waits.map_or(found[stage], |waits| waits[stage]);
        assert!(
            wait <= 63,
            "a stage waits behind more loads than the counter holds"
        );
        out.line(&format!("s_waitcnt vmcnt({wait})"));
        if stage == 0 {
            out.comment("this super-block's scales, the next one's landing behind them");
            for index in 0..4 * stages.row_tiles {
                out.line(&format!(
                    "v_mov_b32 v{}, v{}",
                    stages.sc + index,
                    stages.scn + index
                ));
            }
        }
        for block in stage * stages.banks..(stage + 1) * stages.banks {
            for step in 0..2 {
                (stages.spend)(out, block, step, stage % 2);
            }
        }
        if next && stage == 0 {
            for tile in 0..stages.row_tiles {
                out.line(&format!("v_add_u32 v{0}, s26, v{0}", stages.wh + tile));
                out.line(&format!("v_add_u32 v{0}, s26, v{0}", stages.wq + tile));
            }
            scales(out, issued, stages, at + 1);
        }
        let (target, of) = if stage + 2 < count {
            (at, stage + 2)
        } else {
            (at + 1, stage + 2 - count)
        };
        if target == at || next {
            if target != activations_at {
                for tile in 0..stages.token_tiles {
                    for base in [stages.xq, stages.xq2] {
                        out.line(&format!(
                            "v_add_u32 v{0}, {1}, v{0}",
                            base + tile,
                            stages.advance
                        ));
                    }
                }
                activations_at = target;
            }
            activations(out, issued, stages, target, of);
        }
        if next {
            weights(out, issued, stages, at + 1, stage);
        }
    }
    found
}

fn scales(out: &mut Source, issued: &mut Issued, stages: &Stages, at: usize) {
    for tile in 0..stages.row_tiles {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[6:7]",
            stages.scn + 4 * tile,
            stages.scn + 4 * tile + 3,
            stages.wh + tile
        ));
    }
    issued.push(Load::Scales(at), stages.row_tiles);
}

fn weights(out: &mut Source, issued: &mut Issued, stages: &Stages, at: usize, stage: usize) {
    for block in stage * stages.banks..(stage + 1) * stages.banks {
        (stages.weights)(out, block);
    }
    issued.push(
        Load::Weights(at, stage),
        2 * stages.banks * stages.row_tiles,
    );
}

fn activations(out: &mut Source, issued: &mut Issued, stages: &Stages, at: usize, stage: usize) {
    for block in stage * stages.banks..(stage + 1) * stages.banks {
        for step in 0..2 {
            (stages.activations)(out, stage % 2, block, step);
        }
    }
    issued.push(
        Load::Activations(at, stage),
        2 * stages.banks * stages.token_tiles,
    );
}

#[cfg(test)]
mod tests {
    use crate::kernels::lane::{Lane, Mode, f64_to_f16};
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    /// **Every `Q8_0` product the engine dispatches reads each weight and its block scale where the
    /// registry decode reads them, and forms `half(d · q)`** (TF-P02-088 review, LOW C2-2).
    ///
    /// Eight stored `Q8_0` blocks with random scales and codes — every code from `-128` to `127`
    /// is possible — are decoded by the registry. The same blocks are rewritten in the resident
    /// step the kernel reads: the eight scales, then the 256 codes biased by `0x80`. The emitted
    /// program is run on the CPU by the lane interpreter in its partial mode, for one lane of each
    /// half-wave: its scale load is pinned to the step and its weight loads to that lane's byte
    /// position (zero or eight), so each load's own offset decides which bytes it reads. Before
    /// each group of matrix instructions the four operand registers are captured, and each of their
    /// halves must be the one half rounding of the registry's value for the element that the block,
    /// the matrix step, the register and the byte name.
    ///
    /// **Mutation.** Load a block's second half from `block * 32 + 8` instead of `+ 16`, take
    /// the scale of the neighbouring block, mask the other byte pair, or drop the seed subtraction:
    /// a half differs and this fails. The shapes are every `Q8_0` product `kernel-forge` writes,
    /// with the wide tile both unhoisted (the shipped form) and hoisted (the generator's other form).
    /// The narrow tiles and the one-token ahead form prefetch: the partial run passes through the loop's super-block and
    /// the last one, and both are held.
    #[test]
    fn every_q8_product_dequantizes_its_operands_as_the_registry_decodes_them() {
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q8-0").expect("the Q8_0 alias"))
                .expect("the Q8_0 body"),
        )
        .expect("the Q8_0 reference");
        let mut seed = 0x2545_f491_u32;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed
        };
        let mut stored = [0_u8; 8 * 34];
        for block in 0..8 {
            // a normal half between about 0.004 and 0.06, either sign
            let scale = 0x1c00_u16 | (next() as u16 & 0x8fff);
            stored[34 * block..34 * block + 2].copy_from_slice(&scale.to_le_bytes());
            for byte in &mut stored[34 * block + 2..34 * (block + 1)] {
                *byte = next() as u8;
            }
        }
        stored[2] = 0x80; // the most negative code, -128
        stored[3] = 0x7f;
        let mut decoded = [0_u32; 256];
        for (block, out) in decoded.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
                blocks: 1,
                input_bytes: 34,
                output_elements: 32,
            });
            decode_block(
                &registry,
                &storage,
                BlockInput {
                    bytes: &stored[34 * block..34 * (block + 1)],
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                out,
                &mut budget,
            )
            .expect("a Q8_0 block");
        }
        let mut step = [0_u8; super::STEP_BYTES];
        for block in 0..8 {
            step[2 * block..2 * block + 2].copy_from_slice(&stored[34 * block..34 * block + 2]);
            for (at, code) in stored[34 * block + 2..34 * (block + 1)].iter().enumerate() {
                step[16 + 32 * block + at] = code ^ 0x80;
            }
        }
        for (token_tiles, flat, hoist, ahead) in [
            (8, false, true, false),
            (8, false, false, false),
            (1, false, true, false),
            (2, false, false, false),
            (1, true, true, false),
            (1, true, true, true),
        ] {
            let program = if ahead {
                super::write_flat_ahead()
            } else {
                super::write_hoisted(token_tiles, 1, flat, hoist)
            };
            for lane_byte in [0_usize, 8] {
                let base = 0x1000_usize;
                let mut memory = vec![0_u8; 0x2000];
                memory[base..base + super::STEP_BYTES].copy_from_slice(&step);
                let mut lane = Lane::new(memory);
                lane.pinned_headers = Some(base as u64);
                lane.pinned_weights = Some((base + 16 + lane_byte) as u64);
                let mut after_scaling = false;
                let mut captured: Vec<u32> = Vec::new();
                lane.run(&program, Mode::Partial, &mut |line, lane| {
                    if line.starts_with("v_wmma_f32_16x16x16_f16 ") && after_scaling {
                        let operand = line.split(", ").nth(1).expect("the weight operand");
                        let first: usize = operand
                            .trim_start_matches("v[")
                            .split(':')
                            .next()
                            .and_then(|index| index.parse().ok())
                            .expect("a register range");
                        captured.extend((first..first + 4).map(|register| lane.v[register]));
                    }
                    after_scaling = line.starts_with("v_pk_mul_f16 ");
                });
                // a prefetching form writes its loop's super-block and its last one apart, and the partial run
                // passes through both
                let passes = if hoist && ((!flat && token_tiles <= 2) || ahead) {
                    2
                } else {
                    1
                };
                assert_eq!(
                    captured.len(),
                    64 * passes,
                    "four operands for each of two steps of eight blocks, a pass"
                );
                for (at, word) in captured.iter().enumerate() {
                    let at = at % 64;
                    let (block, step, register) = (at / 8, (at / 4) % 2, at % 4);
                    let (half, odd) = (register / 2, register % 2);
                    for word_half in 0..2 {
                        let byte = odd + 2 * word_half;
                        let element = 32 * block + 16 * step + lane_byte + 4 * half + byte;
                        let expected = f64_to_f16(f64::from(f32::from_bits(decoded[element])));
                        assert_eq!(
                            (word >> (16 * word_half)) & 0xffff,
                            u32::from(expected),
                            "shape {token_tiles}/{flat}/{hoist}/{ahead} lane byte {lane_byte} block \
                             {block} step {step} register {register} half {word_half}: element \
                             {element}"
                        );
                    }
                }
            }
        }
    }
}
