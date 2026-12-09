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

/// `token_tiles` of one is the shape a continuation uses: a single token padded to the sixteen a
/// matrix instruction covers. `row_tiles` above one is what pays for that, because the activation
/// tile is then read once for that many row tiles rather than once for each.
pub fn write(token_tiles: usize, row_tiles: usize) -> String {
    write_shaped(token_tiles, row_tiles, token_tiles == 1)
}

/// **One token tile with `flat` false is the tiled sixteen-token shape a small batch wants.**
///
/// The two used to be one decision here — `let flat = TOKEN_TILES == 1` — exactly as they were in
/// the `Q6_K` generator before `TF-P02-052` separated them, and for the same reason: when the only
/// caller of a single tile was a continuation, the flat form was the only thing a single tile could
/// mean. It is not any more. `TF-P02-057` made a batched pass as wide as its batch, and `Q8_0` was
/// then the one encoding with nothing between a single token and a hundred and twenty-eight of
/// them: a batch of eight was dispatched over a hundred and twenty-eight rows and threw away a
/// hundred and twenty, which measured about `14 ms` of a `67.8 ms` step.
pub fn write_shaped(token_tiles: usize, row_tiles: usize, flat: bool) -> String {
    write_hoisted(token_tiles, row_tiles, flat, false)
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
    let operand = |block: usize, tile: usize, step: usize| {
        if hoist {
            b + 8 * ((block % banks) * TOKEN_TILES + tile) + 4 * step
        } else {
            b + 8 * tile
        }
    };
    let acc = b + 8 * TOKEN_TILES * banks;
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
    let suffix = if flat {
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
    out.line("s_waitcnt lgkmcnt(0)");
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
    let activations_of = |out: &mut Source, block: usize, step: usize| {
        for tile in 0..TOKEN_TILES {
            let base = if block < 4 { xq } else { xq2 } + tile;
            let offset = act((block % 4) * 1024 + step * 512);
            out.line(&format!(
                "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{offset}",
                operand(block, tile, step),
                operand(block, tile, step) + 3
            ));
        }
    };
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
            for tile in 0..ROW_TILES {
                out.comment("One mask reaches bytes zero and two of a word, so a register of the");
                out.comment(
                    "operand holds contraction values zero and two rather than zero and one.",
                );
                out.comment(
                    "The activation tile is written in that same order, which is why no byte",
                );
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
                out.comment(
                    "`1152 + q` and `q` are exact in half precision, so this subtraction is",
                );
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
                        operand(block, token, step),
                        operand(block, token, step) + 3,
                        target + 7
                    ));
                }
            }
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
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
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
        for (token_tiles, flat, hoist) in [
            (8, false, true),
            (8, false, false),
            (1, false, true),
            (2, false, false),
            (1, true, false),
        ] {
            let program = super::write_hoisted(token_tiles, 1, flat, hoist);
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
                assert_eq!(
                    captured.len(),
                    64,
                    "four operands for each of two steps of eight blocks"
                );
                for (at, word) in captured.iter().enumerate() {
                    let (block, step, register) = (at / 8, (at / 4) % 2, at % 4);
                    let (half, odd) = (register / 2, register % 2);
                    for word_half in 0..2 {
                        let byte = odd + 2 * word_half;
                        let element = 32 * block + 16 * step + lane_byte + 4 * half + byte;
                        let expected = f64_to_f16(f64::from(f32::from_bits(decoded[element])));
                        assert_eq!(
                            (word >> (16 * word_half)) & 0xffff,
                            u32::from(expected),
                            "shape {token_tiles}/{flat}/{hoist} lane byte {lane_byte} block \
                             {block} step {step} register {register} half {word_half}: element \
                             {element}"
                        );
                    }
                }
            }
        }
    }
}
