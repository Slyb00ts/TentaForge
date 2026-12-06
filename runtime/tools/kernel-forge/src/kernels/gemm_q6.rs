// =============================================================================
// File: gemm_q6.rs
// Description: The Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the format's bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply.
// Example: kernel-forge gemm-q6 backends/amd/asm/q6_gemm_f16_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

const KERNEL: &str = "q6_gemm_f16";

/// Row tiles a wave covers, sixteen rows each. Same shape as the Q4_K kernel, at this format's
/// block width: unpacking a weight costs the same whatever the token count, so the wave is deep in
/// tokens rather than wide in rows.
///
/// The argument exists on `write` for symmetry with the other two products and this generator is
/// written for exactly this number, so `write` asserts on anything else rather than quietly
/// emitting a narrower program than the caller asked for. The comment here described the state
/// before that assertion and was left behind by the change that added it.
const ROW_TILES: usize = 1;

/// Waves a workgroup holds, and how they divide between rows and token groups. A prompt is wide
/// enough that a hundred and twenty-eight rows to a workgroup fills every compute unit; a
/// continuation's narrowest product has five thousand one hundred and twenty rows, which is forty
/// such workgroups against sixty-four units, so the single-token form takes two waves instead of
/// eight and spreads over all of them.
pub const TILED_WAVES: usize = 8;
pub const FLAT_WAVES: usize = 2;
/// **Waves of a workgroup of the narrow tiles**, as for the `Q4_K` product
/// ([`super::gemm_q4::NARROW_WAVES`]): two, thirty-two rows a workgroup. The 5120 x 8704 down
/// projection at thirty-two tokens went from 80.1 to 70.2 us, bit for bit the same answers.
pub const NARROW_WAVES: usize = 2;
/// Token tiles the wide product carries, which is the shape that keeps the bare name.
const WIDE_TOKEN_TILES: usize = 4;
const BLOCK_BYTES: usize = 210;

/// `token_tiles` of one is the shape a continuation uses: a single token padded to the sixteen a
/// matrix instruction covers, which is waste the weight stream hides.
pub fn write(token_tiles: usize, row_tiles: usize) -> String {
    write_shaped(token_tiles, row_tiles, token_tiles == 1)
}

/// **One token tile with `flat` false is the tiled sixteen-token shape a small batch wants.**
///
/// The two used to be the same decision: one tile meant the flat single-token form, because a
/// sixteen-token tiled variant was generated on 2026-08-28, assembled, dispatched, agreed across its
/// own streams — and answered wrongly from the fourth token. `TF-P02-052` found the cause on the
/// Q4_K side: the load barrier before the unpack was counted from the row tile rather than from the
/// activation loads issued after the weights, so a second row tile was unpacked in flight whenever
/// the token tile was the narrower of the two. This product has one row tile and counts its barriers
/// from the token tile already, so it was never wrong for that reason — but it was withdrawn
/// together with its pair and is generated again here so the pair can be dispatched again.
pub fn write_shaped(token_tiles: usize, row_tiles: usize, flat: bool) -> String {
    write_grouped(token_tiles, row_tiles, flat, TILED_WAVES)
}

/// See [`super::gemm_q4::write_grouped`]: the waves of a workgroup share nothing, so this changes
/// only how many compute units the grid reaches.
pub fn write_grouped(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
) -> String {
    write_split(token_tiles, row_tiles, flat, row_groups, false)
}

/// See [`super::gemm_q4::write_split`]: the same trade, on the product the feed-forward contraction
/// runs through. `blk.*.ffn_down` is the single most expensive projection of a batched step —
/// `TF-P02-053` priced it at `2.50 ms` of an `8.79 ms` matrix budget — and it is four thousand rows,
/// which is thirty-two workgroups on a sixty-four compute-unit board when the rows are what a wave
/// takes.
pub fn write_split(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    split: bool,
) -> String {
    write_split_columned(
        token_tiles,
        row_tiles,
        flat,
        row_groups,
        split,
        false,
        false,
    )
}

/// **The single-token form reading token zero of a sixteen-token tile** (speculation phase 2): see
/// `super::gemm_q4::write_tile_column`, whose reason is this program's too.
#[must_use]
pub fn write_tile_column() -> String {
    write_split_columned(1, ROW_TILES, true, FLAT_WAVES, false, true, false)
}

/// **The routed experts' product** (ADR-0066): `gemm-q6-t16`'s whole program over one tile of a
/// pass's expert-sorted rows, reading the plane of the tile's own expert. See
/// [`super::gemm_q4::write_experts`], whose two argument words and whose prologue this shares.
#[must_use]
pub fn write_experts() -> String {
    write_split_columned(1, ROW_TILES, false, NARROW_WAVES, false, false, true)
}

fn write_split_columned(
    token_tiles: usize,
    row_tiles: usize,
    flat: bool,
    row_groups: usize,
    split: bool,
    tile_column: bool,
    experts: bool,
) -> String {
    assert!(
        !experts || (!flat && !split && token_tiles == 1),
        "the routed experts' product is the sixteen-token tile"
    );
    assert!(
        !split || (!flat && row_groups.is_power_of_two() && row_groups > 1),
        "a split contraction needs a tiled form and a power-of-two group of at least two waves"
    );
    // The argument exists for symmetry with the other two products and this one is written for a
    // single row tile. It used to be bound to `_row_tiles` and dropped, so a caller asking for a
    // wider tile got a program that covers a narrower one and answered a subset of its rows in
    // silence — which is how the frozen token moved from `29` to `317`. Asking for something this
    // program is not is now a stop rather than a shrug.
    assert!(
        row_tiles == ROW_TILES,
        "the Q6_K matrix product is generated for {ROW_TILES} row tile(s) and was asked for {row_tiles}"
    );
    assert!(
        !flat || token_tiles == 1,
        "the flat form carries one token and was asked for {token_tiles} tiles"
    );
    let token_tiles = token_tiles.max(1);
    #[allow(non_snake_case)]
    let TOKEN_TILES = token_tiles;
    let ql = 8;
    let qh = ql + 8;
    let af = qh + 4;
    // **How many of the half-block's eight groups hold their activations at once.**
    //
    // Two, which is what the pair below issues, means four stops per half-block and eight per
    // super-block, each one a wave sitting on a load. `TF-P02-053` measured the same shape of stall
    // on the `Q4_K` product and what removing it is worth: `250 GB/s` to `338` on a four-thousand-row
    // projection. Sixty-four registers is the budget, so the count falls as the token tile widens.
    // The walk a step ahead (every flat form, tile column included) holds its activations in a bank of
    // its own, so the pair's two slots are all it keeps here.
    let groups_held = if flat {
        2
    } else {
        (64 / (4 * TOKEN_TILES)).clamp(2, 8)
    };
    let b = af + 4;
    let acc = b + 4 * TOKEN_TILES * groups_held;
    let dsc = acc + 8 * ROW_TILES * TOKEN_TILES;
    let seed = dsc + 16;
    let neg = seed + 1;
    let wh = neg + 1;
    let wq = wh + 1;
    let xq = wq + 1;
    let xq2 = xq + TOKEN_TILES;
    let rowb = xq2 + TOKEN_TILES;
    let tbase = rowb + 1;
    let tmp = tbase + 1;
    let group = tmp + 4;

    // A continuation has one token, and a tile has sixteen columns. Reading a materialised tile
    // means reading the same token sixteen times, which is why this shape ran at half the board's
    // bandwidth; the single-token form reads the token itself and every column reads the same
    // sixteen bytes, so every activation offset is a sixteenth of the tiled one.
    let act = |bytes: usize| {
        if flat && !tile_column {
            bytes / 16
        } else {
            bytes
        }
    };

    #[allow(non_snake_case)]
    let ROW_GROUPS = if flat && !tile_column {
        FLAT_WAVES
    } else {
        row_groups
    };
    #[allow(non_snake_case)]
    let TOKEN_GROUPS = 1;
    // With the contraction split, every wave of the group answers the same rows.
    let rows_per_group = 16 * ROW_TILES * if split { 1 } else { ROW_GROUPS };
    let tokens_per_group = 16 * TOKEN_TILES * TOKEN_GROUPS;
    let token_shift = (tokens_per_group - 1).ilog2() + 1;

    // **The name says the shape, because two shapes used to share one name.** A single token tile
    // is `_t1` when it carries the flat single token and `_t16` when it carries a tile of sixteen;
    // those are different programs and the header of the second used to claim to be the first.
    let suffix = if experts {
        "_experts".to_string()
    } else if tile_column {
        "_t1c".to_string()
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
        if experts {
            "gfx1201 Q6_K matrix product of the routed experts on half-precision WMMA (ADR-0066): the sixteen-token tile's program over one tile of a pass's expert-sorted rows, reading the plane of the tile's own expert from a per-tile table; every matrix step is the sixteen-token product's, so a row answers the bits that product answers for it over that plane."
        } else {
            "gfx1201 Q6_K matrix product on half-precision WMMA. The six-bit weight is assembled in the mantissa field of a half-precision number, the exponent seed and the Q6_K bias of thirty-two are removed in one exact packed add, and the group scale is applied by one packed multiply, so a single accumulator carries the whole contraction with no rescale epilogue."
        },
    );
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s25, s[0:1], 0x78");
    if experts {
        super::gemm_q4::expert_arguments(&mut out);
    }
    // Carrying a residual add in this product was written and reverted, and the way it failed is
    // the part worth keeping. It read its flag into `s21`, which this kernel already uses as its
    // contraction counter, so by the epilogue the comparison was against the step count and the add
    // fired on every dispatch — wrong answers on both models at once. It also grew an argument that
    // only one of the two callers of this image sets, and the other never wrote it. It was worth
    // sixteen ordered packets a token, below what the instrument resolves.
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_and_b32 v3, 15, v1");
    out.line("v_lshrrev_b32 v4, 4, v1");
    out.line("s_mov_b32 s14, ttmp9");
    super::gemm_q4::workgroup_tile(&mut out, experts);
    out.line(&format!("s_mul_i32 s17, s16, {rows_per_group}"));
    out.line(&format!("s_lshl_b32 s19, s15, {token_shift}"));
    if experts {
        super::gemm_q4::expert_plane(&mut out);
    }
    out.comment("How many rows of a group hold their steps together is the caller's layout, not");
    out.comment("this program's: a shift of zero is row-major and anything else is a group stride");
    out.comment("with an offset inside it. Both callers of this program store differently.");
    out.line(&format!("s_mul_i32 s18, s10, {BLOCK_BYTES}"));
    out.line("s_lshl_b32 s18, s18, s25");
    out.line(&format!("s_lshl_b32 s26, {BLOCK_BYTES}, s25"));
    out.line("s_lshl_b32 s27, 1, s25");
    out.line("s_add_i32 s27, s27, -1");
    out.line(&format!("s_mul_i32 s20, s10, {}", 16 * 512));
    out.line("s_mov_b32 s22, 0x000f000f");
    out.line("s_mov_b32 s23, 0x00300030");
    if split {
        out.line(&format!("v_mov_b32 v{rowb}, s17"));
        out.line(&format!("v_mov_b32 v{tbase}, s19"));
    } else {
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
    }
    out.line(&format!("v_mov_b32 v{seed}, 0x64006400"));
    out.line(&format!("v_mov_b32 v{neg}, 0xe420e420"));
    out.line(&format!("v_lshlrev_b32 v{}, 3, v4", tmp + 1));
    out.line(&format!("v_add_u32 v{tmp}, v{rowb}, v3"));
    out.line(&format!("v_lshrrev_b32 v{group}, s25, v{tmp}"));
    out.line(&format!("v_mul_lo_u32 v{wh}, s18, v{group}"));
    out.line(&format!("v_and_b32 v{group}, s27, v{tmp}"));
    out.line(&format!("v_mul_u32_u24 v{group}, {BLOCK_BYTES}, v{group}"));
    out.line(&format!("v_add_u32 v{wh}, v{group}, v{wh}"));
    out.line(&format!("v_add_u32 v{wq}, v{}, v{wh}", tmp + 1));
    if split {
        out.comment("This wave's share of the contraction, a super-block per wave in and a group");
        out.comment("of them per step, so the group reads a contiguous run at every iteration.");
        out.line(&format!("v_mul_lo_u32 v{group}, s26, v2"));
        out.line(&format!("v_add_u32 v{wh}, v{group}, v{wh}"));
        out.line(&format!("v_add_u32 v{wq}, v{group}, v{wq}"));
    }
    if flat {
        out.comment(
            "One token, held once: the lane term is which half of the contraction step this",
        );
        out.comment("lane carries, and every column of the tile reads it.");
        if tile_column {
            out.comment("Token zero of a lane-major tile: the half sits a sixteenth of a step on.");
            out.line(&format!("v_lshlrev_b32 v{xq}, 8, v4"));
        } else {
            out.line(&format!("v_lshlrev_b32 v{xq}, 4, v4"));
        }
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
    if split {
        out.line(&format!("v_mul_u32_u24 v{group}, {}, v2", act(16 * 512)));
        for tile in 0..TOKEN_TILES {
            out.line(&format!("v_add_u32 v{0}, v{group}, v{0}", xq + tile));
            out.line(&format!("v_add_u32 v{0}, v{group}, v{0}", xq2 + tile));
        }
    }
    out.line("s_mov_b32 s21, 0");
    if split {
        out.line(&format!(
            "s_lshr_b32 s28, s10, {}",
            (ROW_GROUPS - 1).ilog2() + 1
        ));
        out.line(&format!(
            "s_lshl_b32 s29, s26, {}",
            (ROW_GROUPS - 1).ilog2() + 1
        ));
    }
    // **The single-token forms walk a step ahead** (a lone decode row's products, and the tile-column
    // form that reads a tile's token zero, the tied `Q6_K` head): the next step's header and weights are
    // issued into the other register set and a whole step's activations are held at once, so a wave
    // stops on memory once a step; the unpack and the matrix steps, and so every bit, are the walk's
    // below. The tile column reads its activations at the tile's offsets (`act` is the identity there).
    let pipelined = flat;
    let sets_at = tmp + 12;
    let set_base = |set: usize| sets_at + 29 * set;
    let activations_at = sets_at + 58;
    let header = |set: Option<usize>| set.map_or(tmp, |set| set_base(set) + 24);
    let low = |set: Option<usize>, half: usize, chunk: usize| {
        set.map_or(ql + 2 * chunk, |set| set_base(set) + 8 * half + 2 * chunk)
    };
    let high = |set: Option<usize>, half: usize, chunk: usize| {
        set.map_or(qh + 2 * chunk, |set| {
            set_base(set) + 16 + 4 * half + 2 * chunk
        })
    };
    let header_loads = |out: &mut Source, set: Option<usize>| {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{wh}, s[6:7] offset:192",
            header(set),
            header(set) + 3
        ));
        out.line(&format!(
            "global_load_u16 v{}, v{wh}, s[6:7] offset:208",
            header(set) + 4
        ));
    };
    let weight_loads = |out: &mut Source, set: Option<usize>, half: usize| {
        for chunk in 0..4 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{wq}, s[6:7] offset:{}",
                low(set, half, chunk),
                low(set, half, chunk) + 1,
                64 * half + 16 * chunk
            ));
        }
        for chunk in 0..2 {
            out.line(&format!(
                "global_load_dwordx2 v[{}:{}], v{wq}, s[6:7] offset:{}",
                high(set, half, chunk),
                high(set, half, chunk) + 1,
                128 + 32 * half + 16 * chunk
            ));
        }
    };
    let slot = |group_local: usize, tile: usize| {
        b + 4 * (TOKEN_TILES * (group_local % groups_held) + tile)
    };
    let held = |set: Option<usize>, group: usize, local: usize, tile: usize| {
        set.map_or(slot(local, tile), |_| {
            activations_at + 4 * (TOKEN_TILES * group + tile)
        })
    };
    // **One step's decode, unpack and matrix steps**, over register set `set` (the walk a step ahead)
    // or issuing and waiting on its own loads (`None`).
    let step = |out: &mut Source, set: Option<usize>| {
        let h = header(set);
        out.comment("sixteen signed group scales and the super-block scale of this lane's row");
        if set.is_none() {
            header_loads(out, None);
            out.line("s_waitcnt vmcnt(0)");
        }
        out.line(&format!("v_cvt_f32_f16 v{0}, v{0}", h + 4));
        for group in 0..16 {
            out.line(&format!(
                "v_bfe_i32 v{}, v{}, {}, 8",
                dsc + group,
                h + group / 4,
                (group % 4) * 8
            ));
        }
        for group in 0..16 {
            out.line(&format!("v_cvt_f32_i32 v{0}, v{0}", dsc + group));
        }
        for group in 0..16 {
            out.line(&format!("v_mul_f32 v{0}, v{1}, v{0}", dsc + group, h + 4));
        }
        out.comment("two half blocks of a hundred and twenty-eight elements");
        for half in 0..2 {
            if set.is_none() {
                weight_loads(out, None, half);
            }
            for local in 0..8 {
                let group = 8 * half + local;
                let pair = local / 2;
                let index = local % 2;
                let chunk = 2 * (pair % 2) + index;
                if set.is_none() && local % groups_held == 0 {
                    out.comment(
                        "Every group this bank holds is issued before any of them is waited",
                    );
                    out.comment(
                        "on, so the half-block stops on memory 8 / groups_held times rather",
                    );
                    out.comment(
                        "than once per pair. The load counter cannot skip an earlier request,",
                    );
                    out.comment("so the wait that follows covers all of them at once.");
                    for step in 0..groups_held {
                        for tile in 0..TOKEN_TILES {
                            let target = group + step;
                            let base = if target < 8 { xq } else { xq2 } + tile;
                            out.line(&format!(
                                "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                                slot(local + step, tile),
                                slot(local + step, tile) + 3,
                                act((target % 8) * 512)
                            ));
                        }
                    }
                    out.line("s_waitcnt vmcnt(0)");
                }
                out.comment(
                    "Six bits are assembled in place: the low nibble against the exponent seed,",
                );
                out.comment(
                    "then the upper pair merged into bits four and five of the same mantissa.",
                );
                out.comment(
                    "Both source words keep their own temporary, because sharing one would",
                );
                out.comment("chain what are two independent groups of work.");
                let mut lows = [low(set, half, chunk), low(set, half, chunk) + 1];
                let mut highs = [high(set, half, index), high(set, half, index) + 1];
                if pair >= 2 {
                    for (half_index, low) in lows.iter().enumerate() {
                        out.line(&format!("v_lshrrev_b32 v{}, 4, v{}", tmp + half_index, low));
                    }
                    lows = [tmp, tmp + 1];
                }
                if pair > 0 {
                    for (half_index, high) in highs.iter().enumerate() {
                        out.line(&format!(
                            "v_lshrrev_b32 v{}, {}, v{}",
                            tmp + 2 + half_index,
                            2 * pair,
                            high
                        ));
                    }
                    highs = [tmp + 2, tmp + 3];
                }
                for (half_index, low) in lows.iter().enumerate() {
                    out.line(&format!(
                        "v_and_or_b32 v{}, v{}, s22, v{seed}",
                        af + 2 * half_index,
                        low
                    ));
                }
                for (half_index, low) in lows.iter().enumerate() {
                    out.line(&format!(
                        "v_lshrrev_b32 v{}, 8, v{}",
                        tmp + 4 + half_index,
                        low
                    ));
                }
                for half_index in 0..2 {
                    out.line(&format!(
                        "v_and_or_b32 v{}, v{}, s22, v{seed}",
                        af + 2 * half_index + 1,
                        tmp + 4 + half_index
                    ));
                }
                for (half_index, high) in highs.iter().enumerate() {
                    out.line(&format!(
                        "v_lshlrev_b32 v{}, 4, v{}",
                        tmp + 6 + half_index,
                        high
                    ));
                }
                for half_index in 0..2 {
                    out.line(&format!(
                        "v_and_or_b32 v{0}, v{1}, s23, v{0}",
                        af + 2 * half_index,
                        tmp + 6 + half_index
                    ));
                }
                for (half_index, high) in highs.iter().enumerate() {
                    out.line(&format!(
                        "v_lshrrev_b32 v{}, 4, v{}",
                        tmp + 8 + half_index,
                        high
                    ));
                }
                for half_index in 0..2 {
                    out.line(&format!(
                        "v_and_or_b32 v{0}, v{1}, s23, v{0}",
                        af + 2 * half_index + 1,
                        tmp + 8 + half_index
                    ));
                }
                out.line(&format!("v_cvt_f16_f32 v{}, v{}", tmp + 10, dsc + group));
                for index in 0..4 {
                    out.line(&format!("v_pk_add_f16 v{0}, v{0}, v{neg}", af + index));
                }
                for index in 0..4 {
                    out.line(&format!(
                        "v_pk_mul_f16 v{0}, v{0}, v{1} op_sel_hi:[1,0]",
                        af + index,
                        tmp + 10
                    ));
                }
                for tile in 0..TOKEN_TILES {
                    let target = acc + 8 * tile;
                    out.line(&format!(
                    "v_wmma_f32_16x16x16_f16 v[{target}:{}], v[{af}:{}], v[{}:{}], v[{target}:{}]",
                    target + 7,
                    af + 3,
                    held(set, group, local, tile),
                    held(set, group, local, tile) + 3,
                    target + 7
                ));
                }
            }
        }
    };
    if pipelined {
        let step_weights = |out: &mut Source| {
            out.line(&format!("v_add_u32 v{wh}, s26, v{wh}"));
            out.line(&format!("v_add_u32 v{wq}, s26, v{wq}"));
        };
        // a step's header and both halves' weights
        let next_loads = 2 + 2 * 6;
        out.comment(
            "the first step's header and weights; the weight pointers then name the next step",
        );
        header_loads(&mut out, Some(0));
        for half in 0..2 {
            weight_loads(&mut out, Some(0), half);
        }
        step_weights(&mut out);
        out.label(".Lsuperblock");
        for set in 0..2 {
            out.comment(&format!(
                "a step over register set {set}: its activations, then the next step's weights"
            ));
            for group in 0..16 {
                for tile in 0..TOKEN_TILES {
                    let base = if group < 8 { xq } else { xq2 } + tile;
                    out.line(&format!(
                        "global_load_dwordx4 v[{}:{}], v{base}, s[8:9] offset:{}",
                        held(Some(set), group, 0, tile),
                        held(Some(set), group, 0, tile) + 3,
                        act((group % 8) * 512)
                    ));
                }
            }
            out.line("s_add_u32 s21, s21, 1");
            out.line("s_cmp_lt_u32 s21, s10");
            out.line(&format!("s_cbranch_scc1 .Lahead_{set}"));
            out.line("s_waitcnt vmcnt(0)");
            out.line(&format!("s_branch .Lheld_{set}"));
            out.label(&format!(".Lahead_{set}"));
            header_loads(&mut out, Some(1 - set));
            for half in 0..2 {
                weight_loads(&mut out, Some(1 - set), half);
            }
            step_weights(&mut out);
            out.comment("everything but the next step's loads has landed");
            out.line(&format!("s_waitcnt vmcnt({next_loads})"));
            out.label(&format!(".Lheld_{set}"));
            step(&mut out, Some(set));
            for tile in 0..TOKEN_TILES {
                out.line(&format!(
                    "v_add_u32 v{0}, {1}, v{0}",
                    xq + tile,
                    act(16 * 512)
                ));
                out.line(&format!(
                    "v_add_u32 v{0}, {1}, v{0}",
                    xq2 + tile,
                    act(16 * 512)
                ));
            }
            out.line("s_cmp_lt_u32 s21, s10");
            if set == 0 {
                out.line("s_cbranch_scc0 .Lwalked");
            } else {
                out.line("s_cbranch_scc1 .Lsuperblock");
            }
        }
        out.label(".Lwalked");
    } else {
        out.label(".Lsuperblock");
        step(&mut out, None);
        let weight_step = if split { "s29" } else { "s26" };
        out.line(&format!("v_add_u32 v{wh}, {weight_step}, v{wh}"));
        out.line(&format!("v_add_u32 v{wq}, {weight_step}, v{wq}"));
        let activation_step = act(16 * 512) * if split { ROW_GROUPS } else { 1 };
        for tile in 0..TOKEN_TILES {
            out.line(&format!(
                "v_add_u32 v{0}, {activation_step}, v{0}",
                xq + tile
            ));
            out.line(&format!(
                "v_add_u32 v{0}, {activation_step}, v{0}",
                xq2 + tile
            ));
        }
        out.line("s_add_u32 s21, s21, 1");
        out.line(&format!(
            "s_cmp_lt_u32 s21, {}",
            if split { "s28" } else { "s10" }
        ));
        out.line("s_cbranch_scc1 .Lsuperblock");
    }
    if split {
        // The tree of `super::gemm_q4::write_split`, on this product's accumulators.
        let registers = 8 * ROW_TILES * TOKEN_TILES;
        let quads = registers / 4;
        let region = quads * 512;
        out.line(&format!("v_lshlrev_b32 v{group}, 4, v1"));
        out.line(&format!("v_mul_u32_u24 v{}, {region}, v2", group + 1));
        out.line(&format!("v_add_u32 v{0}, v{group}, v{0}", group + 1));
        let mut half = ROW_GROUPS / 2;
        while half >= 1 {
            out.comment(&format!(
                "round of {half}: waves {half} to {} write, waves 0 to {} read and add",
                2 * half - 1,
                half - 1
            ));
            out.line(&format!(
                "v_add_u32 v{}, {}, v{}",
                group + 2,
                -(half as isize) * region as isize,
                group + 1
            ));
            out.line("s_mov_b32 s30, exec_lo");
            out.line(&format!("v_cmp_le_u32 vcc_lo, {half}, v2"));
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            if 2 * half < ROW_GROUPS {
                out.line(&format!("v_cmp_gt_u32 vcc_lo, {}, v2", 2 * half));
                out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            }
            for quad in 0..quads {
                out.line(&format!(
                    "ds_store_b128 v{}, v[{}:{}] offset:{}",
                    group + 2,
                    acc + 4 * quad,
                    acc + 4 * quad + 3,
                    quad * 512
                ));
            }
            out.line("s_wait_dscnt 0x0");
            out.line("s_mov_b32 exec_lo, s30");
            out.line("s_barrier_signal -1");
            out.line("s_barrier_wait 0xffff");
            out.line(&format!("v_mov_b32 v{}, v{}", group + 2, group + 1));
            out.line("s_mov_b32 s30, exec_lo");
            out.line(&format!("v_cmp_gt_u32 vcc_lo, {half}, v2"));
            out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
            for quad in 0..quads {
                out.line(&format!(
                    "ds_load_b128 v[{}:{}], v{} offset:{}",
                    b + 4 * quad,
                    b + 4 * quad + 3,
                    group + 2,
                    quad * 512
                ));
            }
            out.line("s_wait_dscnt 0x0");
            for register in 0..registers {
                out.line(&format!(
                    "v_add_f32 v{0}, v{1}, v{0}",
                    acc + register,
                    b + register
                ));
            }
            out.line("s_mov_b32 exec_lo, s30");
            half /= 2;
            if half >= 1 {
                out.comment("nobody writes the region again until everybody has read it");
                out.line("s_barrier_signal -1");
                out.line("s_barrier_wait 0xffff");
            }
        }
        out.comment("and only the wave that holds the whole sum writes it");
        out.line("v_cmp_gt_u32 vcc_lo, 1, v2");
        out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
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
    for tile in 0..TOKEN_TILES {
        let source = acc + 8 * tile;
        out.line(&format!("v_add_u32 v{tmp}, v{tbase}, v3"));
        if tile > 0 {
            out.line(&format!("v_add_u32 v{tmp}, {}, v{tmp}", 16 * tile));
        }
        out.line(&format!("v_mul_lo_u32 v{tmp}, s11, v{tmp}"));
        out.line(&format!("v_add_u32 v{}, v{rowb}, v{}", tmp + 1, tmp + 2));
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
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
