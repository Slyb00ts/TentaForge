// =============================================================================
// File: attention_decode_fused.rs
// Description: The decode attention with the rotation and the cache append folded in. It is written as a transformation of the accepted decode attention rather than a copy of it, because the two differ only where a workgroup already owns the elements the folded stages touch.
// Example: kernel-forge attention-decode-fused backends/amd/asm/attention_decode_fused_gfx1201_v1.s
// =============================================================================

use super::attention_decode::{
    Cache, DecodeGeometry, FP8_KEY_ADDRESS, FP8_SCALE_ADDRESS, HEADS_PER_WAVE, POSITIONS_PER_WAVE,
    WHOLE, WHOLE_FP8,
};
use crate::asm::native_waits;
use std::io;
use std::path::Path;

const BASE: &str = "attention_decode_gfx1201_v3.s";

/// One interleaved rotary pair, in the reference's operation order.
fn rotate(low: u32, high: u32, cosine: u32, sine: u32, a: u32, b: u32) -> Vec<String> {
    vec![
        format!("        v_mul_f32 v{a}, v{low}, v{cosine}"),
        format!("        v_mul_f32 v{b}, v{high}, v{sine}"),
        format!("        v_sub_f32 v{a}, v{a}, v{b}"),
        format!("        v_mul_f32 v{b}, v{low}, v{sine}"),
        format!("        v_mul_f32 v{high}, v{high}, v{cosine}"),
        format!("        v_add_f32 v{high}, v{b}, v{high}"),
        format!("        v_mov_b32 v{low}, v{a}"),
    ]
}

pub fn write(directory: &Path) -> io::Result<String> {
    transform(&std::fs::read_to_string(directory.join(BASE))?, WHOLE)
}

/// **The fused program over the dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27): the
/// same transformation of the decode attention emitted over that cache
/// (`attention_decode::WHOLE_FP8`). It rotates what the half-precision program rotates, appends the
/// step's key and value by the batched append's rule (`dense_fp8`) and reads each stream through
/// the block table in blocks of that stream's own size. **The word at `0x34` is not read**, so the
/// pointers at `0x10` and `0x18` are the layer's own pools: a dispatch that counted a layer's base
/// there would read and append layer zero's blocks.
pub fn write_fp8() -> io::Result<String> {
    transform(&super::attention_decode::write_at(WHOLE_FP8), WHOLE_FP8)
}

/// The file [`write_fp8`] is written to.
pub const FP8_FILE: &str = "attention_decode_fused_fp8_gfx1201_v1.s";

/// **The fused FP8 program over one card's share of the dense engine's heads** (the group's
/// slice of the same amendment): the transformation emitted at the share's geometry over the
/// share's own FP8 cache row.
pub fn write_fp8_share(key_heads: u32) -> io::Result<String> {
    let geometry = super::attention_decode::share_fp8(key_heads);
    transform(&super::attention_decode::write_at(geometry), geometry)
}

/// The file a share's fused FP8 program is written to.
pub fn fp8_share_file(key_heads: u32) -> &'static str {
    match key_heads {
        1 => "attention_decode_fused_fp8_h4_gfx1201_v1.s",
        2 => "attention_decode_fused_fp8_h8_gfx1201_v1.s",
        3 => "attention_decode_fused_fp8_h12_gfx1201_v1.s",
        _ => "attention_decode_fused_fp8_h16_gfx1201_v1.s",
    }
}

/// The scalars the FP8 program keeps a position's key block and its scales in, beside the value
/// block's `s53`: free in the source this derives from, as are the two the append's exchange of
/// the wave's halves selects by.
const FP8_KEY_BLOCK: &str = "s23";
const FP8_SCALES: &str = "s51";
const FP8_SELECT: [&str; 2] = ["s35", "s42"];

/// **A logical position, turned into its place in each stream of the FP8 cache**: the value codes'
/// byte offset in `s53`, the key codes' in `s23` and the position's scales (head zero's) in `s51`.
fn block_of_fp8(position: &str, kv_row: usize) -> Vec<String> {
    let row = kv_row as u32;
    vec![
        format!("        s_lshr_b32 s52, {position}, LOGKVBLOCK"),
        "        s_lshl_b32 s52, s52, 2".into(),
        "        s_load_dword s53, s[2:3], s52".into(),
        format!("        s_and_b32 s54, {position}, KVBLOCK-1"),
        "        s_wait_kmcnt 0x0".into(),
        format!(
            "        s_mul_i32 {FP8_KEY_BLOCK}, s53, {}",
            super::dense_fp8::key_block_bytes(row)
        ),
        scalar_times(
            "s53",
            "s53",
            super::dense_fp8::value_block_bytes(row) as usize,
        ),
        scalar_times("s52", "s54", kv_row),
        "        s_lshl_b32 s54, s54, 2".into(),
        format!("        s_add_u32 {FP8_SCALES}, {FP8_KEY_BLOCK}, s54"),
        format!(
            "        s_add_u32 {FP8_SCALES}, {FP8_SCALES}, {}",
            super::dense_fp8::scale_plane(row)
        ),
        format!("        s_add_u32 {FP8_KEY_BLOCK}, {FP8_KEY_BLOCK}, s52"),
        "        s_add_u32 s53, s53, s52".into(),
    ]
}

/// **The folded append over the FP8 cache**: the batched append's rule (`dense_fp8::write_append`)
/// over the wave's hundred and twenty-eight elements, the rotated key in `v[50:53]` and the value
/// in `v[54:57]`, four a lane. `v48` is the head's and the lane's place in a row. Every wave that
/// shares the key head writes the same bytes.
fn append_fp8(kv_row: usize) -> Vec<String> {
    let mut lines = block_of_fp8("s19", kv_row);
    let mut push = |line: String| lines.push(format!("        {line}"));
    push("v_mov_b32 v62, 0x43e00000".into());
    push("v_mov_b32 v63, 0xc3e00000".into());
    push(format!("s_mov_b32 {}, 0x76543210", FP8_SELECT[0]));
    push(format!("s_mov_b32 {}, 0xfedcba98", FP8_SELECT[1]));
    // an element that is no finite number becomes a NaN: x + 0 * x
    for register in 50..54 {
        push(format!("v_mul_f32 v58, 0, v{register}"));
        push(format!("v_add_f32 v{register}, v58, v{register}"));
    }
    // a value past the format's range is its largest magnitude
    for register in 54..58 {
        push(format!("v_mul_f32 v58, 0, v{register}"));
        push(format!("v_med3_num_f32 v{register}, v{register}, v63, v62"));
        push(format!("v_add_f32 v{register}, v58, v{register}"));
    }
    // the head's largest finite magnitude, over the wave
    push("v_mov_b32 v59, 0".into());
    for register in 50..54 {
        push(format!("v_max_num_f32 v59, |v{register}|, v59"));
    }
    for mask in [1, 2, 4, 8] {
        push(format!(
            "v_max_num_f32_dpp v59, v59, v59 row_xmask:{mask} row_mask:0xf bank_mask:0xf"
        ));
    }
    push("s_nop 1".into());
    push(format!(
        "v_permlanex16_b32 v58, v59, {}, {}",
        FP8_SELECT[0], FP8_SELECT[1]
    ));
    push("v_max_num_f32 v59, v58, v59".into());
    push(format!(
        "v_max_num_f32 v59, {}, v59",
        super::dense_fp8::LEAST_MAXIMUM
    ));
    // the scale, seven binades under the maximum's own, and its exact reciprocal
    push("v_and_b32 v59, 0x7f800000, v59".into());
    push(format!(
        "v_subrev_u32 v59, {:#010x}, v59",
        super::dense_fp8::SCALE_BINADES << 23
    ));
    push("v_sub_u32 v60, 0x7f000000, v59".into());
    for register in 50..54 {
        push(format!("v_mul_f32 v{register}, v60, v{register}"));
    }
    for (first, codes) in [(50u32, 61u32), (54, 64)] {
        push(format!(
            "v_cvt_pk_fp8_f32 v{codes}, v{first}, v{}",
            first + 1
        ));
        push(format!(
            "v_cvt_pk_fp8_f32 v{codes}, v{}, v{} op_sel:[0,0,1]",
            first + 2,
            first + 3
        ));
    }
    push(format!("v_add_u32 v65, {FP8_KEY_BLOCK}, v48"));
    push("v_add_u32 v66, s53, v48".into());
    push("global_store_dword v65, v61, s[8:9]".into());
    push("global_store_dword v66, v64, s[10:11]".into());
    // the scale, from lane zero: the position's scales + head * 64
    push("v_lshrrev_b32 v68, 2, v3".into());
    push(format!(
        "v_lshlrev_b32 v68, {}, v68",
        (4 * super::BLOCK_POSITIONS).trailing_zeros()
    ));
    push(format!("v_add_u32 v68, {FP8_SCALES}, v68"));
    push("v_cmp_eq_u32_e32 vcc_lo, 0, v1".into());
    push("s_and_saveexec_b32 s21, vcc_lo".into());
    push("global_store_dword v68, v59, s[8:9]".into());
    push("s_mov_b32 exec_lo, s21".into());
    push("s_waitcnt vmcnt(0)".into());
    lines
}

/// **The fused program over one card's share of the dense engine's heads on a tensor-parallel
/// group** (ADR-0049 slice S24-7b): the same transformation of the decode attention emitted at the
/// share's geometry (`attention_decode::share`), so every head answers what the thirty-two-head
/// program answers for it, from a query row of the card's heads and a cache row of its key heads.
pub fn write_share(key_heads: u32) -> io::Result<String> {
    let geometry = super::attention_decode::share(key_heads);
    transform(&super::attention_decode::write_at(geometry), geometry)
}

/// **The routed engine's decode reader** (OLMoE, ADR-0066 amendment of 2026-11-05): the same
/// transformation of the decode attention emitted at sixteen query heads over sixteen key heads of a
/// hundred and twenty-eight (`attention_decode::MHA128`), with nothing folded in — no rotary and no
/// append, which the routed engine runs in dispatches of their own after its whole-vector norm — so
/// it reads the cache through the block table, per stream and per slice, exactly as the fused
/// program does.
pub fn write_mha128() -> io::Result<String> {
    let geometry = super::attention_decode::MHA128;
    transform(&super::attention_decode::write_at(geometry), geometry)
}

/// The routed engine's decode reader's file.
pub const MHA128_FILE: &str = "attention_decode_mha128_gfx1201_v1.s";

/// **The routed engine's decode reader over one card's share of `key_heads` key heads**
/// (`attention_decode::mha128_share`): every head answers what [`write_mha128`] answers for it, from a query row of the
/// card's heads and a cache row of its key heads.
pub fn write_mha128_share(key_heads: u32) -> io::Result<String> {
    let geometry = super::attention_decode::mha128_share(key_heads);
    transform(&super::attention_decode::write_at(geometry), geometry)
}

/// The file [`write_mha128_share`] is written to.
pub const fn mha128_share_file(key_heads: u32) -> &'static str {
    match key_heads {
        4 => "attention_decode_mha128_h4_gfx1201_v1.s",
        _ => "attention_decode_mha128_h8_gfx1201_v1.s",
    }
}

/// The file a share's fused program is written to.
pub fn share_file(key_heads: u32) -> &'static str {
    match key_heads {
        1 => "attention_decode_fused_h4_gfx1201_v1.s",
        2 => "attention_decode_fused_h8_gfx1201_v1.s",
        3 => "attention_decode_fused_h12_gfx1201_v1.s",
        _ => "attention_decode_fused_h16_gfx1201_v1.s",
    }
}

#[allow(clippy::too_many_lines)]
fn transform(base: &str, geometry: DecodeGeometry) -> io::Result<String> {
    let whole = geometry.whole();
    let codes = geometry.cache == Cache::Fp8;
    if codes && !geometry.folds {
        return Err(io::Error::other(
            "the FP8 cache is the dense engine's: no unfolded reader reads it",
        ));
    }
    let (query_row, kv_row) = (geometry.query_row as usize, geometry.kv_row as usize);

    // The rotation, the cache append and the attention of one decode step are three dispatches over
    // the same hundred and twenty-eight elements of one head, and a dispatch on this queue costs
    // about five microseconds whatever it does. Every workgroup of the attention already owns
    // exactly the elements the other two touch: its own query head, and the key head four query
    // heads share. The append is therefore redundant across those four workgroups, which is safe
    // because they write identical values, and it removes two dispatches per layer.
    let header = [
        "        s_load_dwordx4 s[24:27], s[0:1], 0x40",
        "        s_load_dwordx4 s[28:31], s[0:1], 0x50",
        "        s_load_dword s33, s[0:1], 0x64",
    ];
    // **The history length and the new token's position come from a pointer, one entry per stream.**
    //
    // The base kernel takes both as scalars, which is correct for a dispatch whose streams all sit
    // at the same position. Concurrent requests do not, and a scalar position is the one thing that
    // stood in the way of one dispatch over streams at different ones.
    //
    // **And a region beside it, which is what makes the batch a set rather than a range.** A
    // server's busy seats are not a range: slots one and three may be running while two is idle, so
    // the stream states which region it owns and the workgroup index is only a place in the batch.
    const POSITIONS_POINTER: &str = "        s_load_dwordx2 s[2:3], s[0:1], 0x28";
    const PER_STREAM_POSITION: [&str; 7] = [
        // `s34` is the place in the batch, and it is ready by here and not before. Four dwords a
        // stream since `TF-P02-054`: where it stands, which region holds its cache, and where that
        // region's row of the block table begins.
        "        s_lshl_b32 s15, s34, 4",
        "        s_load_dword s19, s[2:3], s15",
        "        s_load_dword s32, s[2:3], s15 offset:0x4",
        "        s_load_dwordx2 s[52:53], s[2:3], s15 offset:0x8",
        "        s_wait_kmcnt 0x0",
        // **From here `s[2:3]` is this stream's row of the block table and nothing else.** The
        // pointer it held has been read and is not needed again, and every cache address below is
        // an entry of this row plus an offset inside the block it names.
        "        s_mov_b64 s[2:3], s[52:53]",
        "        s_add_u32 s14, s19, 1",
    ];

    /// **Each sequence of a dispatch folds its slices in a scratch block of its own** (TF-P02-021
    /// phase 2): the three scratch pointers move by the stride at `0x30` times the sequence's place,
    /// so sliced rows of one slice count share a dispatch. A stride of zero is the one-row
    /// dispatch, unchanged. `s62` is free in the source this derives from.
    const PER_SEQUENCE_SCRATCH: [&str; 13] = [
        "        // **Each sequence of the dispatch folds its slices in a scratch block of its own**, the",
        "        // stride between blocks read at 0x30: a dispatch of several sliced rows then runs them at",
        "        // once, each over the same block layout one row alone uses. A stride of zero is the",
        "        // one-row dispatch, unchanged.",
        "        s_load_dword s62, s[0:1], 0x30",
        "        s_wait_kmcnt 0x0",
        "        s_mul_i32 s62, s62, s34",
        "        s_add_u32 s12, s12, s62",
        "        s_addc_u32 s13, s13, 0",
        "        s_add_u32 s44, s44, s62",
        "        s_addc_u32 s45, s45, 0",
        "        s_add_u32 s46, s46, s62",
        "        s_addc_u32 s47, s47, 0",
    ];

    /// **The append alone**: a nonzero word at `0x60` ends the workgroup after the key and value
    /// are stored. `s63` is free in the source this derives from.
    const APPEND_ONLY_EXIT: [&str; 6] = [
        "        // **A nonzero word at 0x60 asks for the append alone.** A verify pass appends every row of",
        "        // a run before any row attends, and that first pass needs nothing past this point.",
        "        s_load_dword s63, s[0:1], 0x60",
        "        s_wait_kmcnt 0x0",
        "        s_cmp_lg_u32 s63, 0",
        "        s_cbranch_scc1 .Ldone",
    ];

    /// **A logical position of this stream, turned into an element offset of the layer's pool.**
    ///
    /// One entry of the block table, shifted to the block it names, plus how far into the block the
    /// position sits. This is the whole of the indirection `TF-P02-054` buys: two regions whose
    /// rows name the same block read the same bytes, and nothing above the table has to know.
    ///
    /// `s52`, `s53` and `s54` are free here — the source this derives from does not touch them
    /// until after the position loop has ended — and the answer is left in `s53`.
    fn block_of(position: &str, kv_row: usize) -> Vec<String> {
        vec![
            format!("        s_lshr_b32 s52, {position}, LOGKVBLOCK"),
            "        s_lshl_b32 s52, s52, 2".into(),
            "        s_load_dword s53, s[2:3], s52".into(),
            format!("        s_and_b32 s54, {position}, KVBLOCK-1"),
            scalar_times("s54", "s54", kv_row),
            "        s_wait_kmcnt 0x0".into(),
            if kv_row == 1024 {
                "        s_lshl_b32 s53, s53, LOGKVBLOCK+10".into()
            } else {
                scalar_times("s53", "s53", super::BLOCK_POSITIONS as usize * kv_row)
            },
            "        s_add_u32 s53, s53, s54".into(),
        ]
    }

    /// The address this wave's run of positions reads from, rebuilt before each bank.
    ///
    /// `v28` holds everything about the address that does not move — the key head, which of the
    /// wave's positions a lane group answers, and the sixteen elements a lane holds — so a bank
    /// pays for the block lookup and three instructions, not for the whole computation.
    ///
    /// **Once a bank and not once a turn.** A turn answers two banks a wave-count apart, and at a
    /// block of sixteen positions they are never in the same block, so the second cannot reach its
    /// address by adding a stride to the first.
    fn address_at(position: &str, kv_row: usize, codes: bool) -> Vec<String> {
        if codes {
            // three addresses, each stream's block its own size; `v26` is the part of a scale's
            // address that does not move
            let mut lines = block_of_fp8(position, kv_row);
            for line in [
                "        v_mov_b32 v29, s53".to_owned(),
                "        v_add_u32 v29, v28, v29".to_owned(),
                format!("        v_add_u32 v{FP8_KEY_ADDRESS}, {FP8_KEY_BLOCK}, v28"),
                format!("        v_add_u32 v{FP8_SCALE_ADDRESS}, {FP8_SCALES}, v26"),
            ] {
                lines.push(line);
            }
            return lines;
        }
        let mut lines = block_of(position, kv_row);
        for line in [
            "        v_mov_b32 v29, s53",
            "        v_add_u32 v29, v28, v29",
            "        v_lshlrev_b32 v29, 1, v29",
        ] {
            lines.push(line.into());
        }
        lines
    }

    let mut prologue: Vec<String> = if !geometry.folds {
        // **Nothing is folded in**: the routed engine rotates and appends before this reads.
        Vec::new()
    } else {
        vec![
            "        v_lshlrev_b32 v40, 3, v1".into(),
            "        s_mul_i32 s22, s19, 256".into(),
            "        v_add_u32 v40, s22, v40".into(),
            "        global_load_dwordx2 v[41:42], v40, s[24:25]".into(),
            "        global_load_dwordx2 v[43:44], v40, s[26:27]".into(),
            "        v_lshrrev_b32 v48, 2, v3".into(),
            "        v_lshlrev_b32 v48, 7, v48".into(),
            "        v_add_u32 v48, v38, v48".into(),
            "        v_add_u32 v49, s37, v48".into(),
            "        v_lshlrev_b32 v49, 2, v49".into(),
            "        global_load_dwordx4 v[50:53], v49, s[28:29]".into(),
            "        global_load_dwordx4 v[54:57], v49, s[30:31]".into(),
            "        s_waitcnt vmcnt(0)".into(),
        ]
    };
    if geometry.folds {
        // Every head this workgroup answers is rotated; they share the pair of coefficients because
        // they share the position.
        for head in 0..HEADS_PER_WAVE {
            prologue.extend(rotate(4 + head * 4, 5 + head * 4, 41, 43, 45, 46));
            prologue.extend(rotate(6 + head * 4, 7 + head * 4, 42, 44, 45, 46));
        }
        prologue.extend(rotate(50, 51, 41, 43, 45, 46));
        prologue.extend(rotate(52, 53, 42, 44, 45, 46));
        // **Where the new key and value land.** The position is the stream's own, so it goes through
        // the same block table the reads go through — a cache written linearly and read through a table
        // would agree only for as long as the table stayed the identity.
        if codes {
            prologue.extend(append_fp8(kv_row));
        } else {
            prologue.extend(block_of("s19", kv_row));
        }
        for line in if codes {
            &[][..]
        } else {
            &[
                "        v_mov_b32 v58, s18",
                "        v_mov_b32 v59, s53",
                "        v_add_u32 v58, v59, v58",
                "        v_add_u32 v58, v48, v58",
                "        v_lshlrev_b32 v58, 1, v58",
                "        v_cvt_f16_f32 v50, v50",
                "        v_cvt_f16_f32 v51, v51",
                "        v_cvt_f16_f32 v52, v52",
                "        v_cvt_f16_f32 v53, v53",
                "        v_cvt_f16_f32 v54, v54",
                "        v_cvt_f16_f32 v55, v55",
                "        v_cvt_f16_f32 v56, v56",
                "        v_cvt_f16_f32 v57, v57",
                "        v_pack_b32_f16 v50, v50, v51",
                "        v_pack_b32_f16 v51, v52, v53",
                "        v_pack_b32_f16 v54, v54, v55",
                "        v_pack_b32_f16 v55, v56, v57",
                "        global_store_dwordx2 v58, v[50:51], s[8:9]",
                "        global_store_dwordx2 v58, v[54:55], s[10:11]",
                "        s_waitcnt vmcnt(0)",
            ][..]
        } {
            prologue.push((*line).into());
        }
        // **The append alone, when the word at 0x60 asks for it** (TF-P02-021 phase 2): a verify pass
        // appends every row of a run before any row attends.
        for line in APPEND_ONLY_EXIT {
            prologue.push(line.into());
        }
    }

    // **Every anchor is counted, and a miss is an error.** This transformation finds its insertion
    // points by matching lines of the source it derives from, so a source that changes shape leaves
    // it quietly producing a kernel with the insertion missing. That is not hypothetical: moving the
    // wait counters to the ones this target actually has renamed the line the argument loads were
    // anchored on, and the derived kernel then read four uninitialised scalars as pointers and
    // faulted on its fourth dispatch, every run.
    let mut hits = [0usize; 14];
    let mut out: Vec<String> = Vec::new();
    let mut header_pending = true;
    // The position term of the cache address is dropped in two pieces, each a shift followed by the
    // add that folds it in. The add is written four times in the block, so the line alone does not
    // identify it and this counts the one that follows a shift this variant removed.
    let mut drop_next_fold = false;
    let mut turn_pending = true;
    // Three of them in the source: two in the whole-turn path and one in the tail. The first
    // carried the address from the turn's first bank to its second; the other two carried it into
    // an iteration that now rebuilds it. Only the first has anything left to do.
    let mut advances = 0usize;
    // **A walk's next slice** moves the base's address on by its runs; here the address is rebuilt
    // from the position before every bank, so what a walk has to give back is only the part of it
    // that does not move, which the merge took for its own slot.
    let walk_stride = format!(
        "        s_lshl_b32 s51, s81, LOGWAVES+{}",
        10 + POSITIONS_PER_WAVE.trailing_zeros()
    );
    let mut walk_lines = 0usize;
    // **What does not move of a lane's addresses**, kept out of `v33` rather than shifted into a
    // byte offset a turn is about to overwrite. The merge takes these registers for its own rows,
    // so a walk builds them again before its next slice, from the same lines.
    let mut fixed_address = vec!["        v_mov_b32 v28, v33".to_owned()];
    if codes {
        // of a scale's address: the key head's sixteen scales and the lane group's place in the
        // wave's run
        fixed_address.extend([
            "        v_lshrrev_b32 v26, 2, v3".to_owned(),
            format!(
                "        v_lshlrev_b32 v26, {}, v26",
                (4 * super::BLOCK_POSITIONS).trailing_zeros()
            ),
            "        v_lshlrev_b32 v24, 2, v31".to_owned(),
            "        v_add_u32 v26, v26, v24".to_owned(),
        ]);
    }
    for line in base.lines() {
        if walk_lines > 0 {
            let wanted = if walk_lines == 2 {
                "        v_add_u32 v33, s51, v33"
            } else {
                "        v_lshlrev_b32 v29, 1, v33"
            };
            if line != wanted {
                return Err(io::Error::other(format!(
                    "a walk's next slice is not the three lines {BASE} moved its address by"
                )));
            }
            walk_lines -= 1;
            continue;
        }
        if line == walk_stride {
            hits[13] += 1;
            walk_lines = 2;
            out.extend(fixed_address.iter().cloned());
            continue;
        }
        if drop_next_fold {
            drop_next_fold = false;
            if line == "        v_add_u32 v33, v33, v34"
                || line == "        v_add_u32 v33, s51, v33"
            {
                hits[6] += 1;
                continue;
            }
            return Err(io::Error::other(format!(
                "the position term of the cache address is not folded in where {BASE} used to fold \
                 it, so dropping the shift would leave the fold reading a stale register"
            )));
        }
        // **The wave's own run of positions leaves the address.** Both terms below are a position
        // times the row, and a position is no longer an offset — it is a block the table names and
        // a place inside it, rebuilt before every bank by `address_at`.
        if line == "        v_lshlrev_b32 v34, 11, v2"
            || line == "        s_lshl_b32 s51, s39, LOGWAVES+11"
        {
            hits[7] += 1;
            drop_next_fold = true;
            continue;
        }
        // **The stride between banks is gone.** At a block of sixteen positions the turn's two
        // banks are never in the same block, so the second reads its own entry of the table rather
        // than adding a stride to the first — and the other two increments prepared an address the
        // top of the loop now rebuilds.
        if line == "        v_add_u32 v29, s21, v29" {
            hits[12] += 1;
            advances += 1;
            if advances == 1 {
                out.push("        s_add_u32 s55, s22, s48".to_owned());
                out.extend(address_at("s55", kv_row, codes));
            }
            continue;
        }
        if line == "        v_lshlrev_b32 v29, 1, v33" {
            hits[8] += 1;
            out.extend(fixed_address.iter().cloned());
            continue;
        }
        let file = if codes && whole {
            FP8_FILE
        } else if codes {
            fp8_share_file(geometry.heads() / 4)
        } else if whole {
            "attention_decode_fused_gfx1201_v1.s"
        } else if !geometry.folds {
            MHA128_FILE
        } else {
            share_file(geometry.heads() / 4)
        };
        if line.starts_with("// File:") {
            out.push(format!("// File: {file}"));
            continue;
        }
        if line.starts_with("// Description:") {
            if codes && !whole {
                out.push(format!("// Description: Project-owned gfx1201 fused decode attention over the dense engine's FP8 cache of one card's share of a tensor-parallel group's heads (ADR-0050 amendment of 2026-11-27): {} heads of one hundred and twenty-eight over {} key heads, a query row of {query_row} and a cache row of {kv_row} elements. The whole model's FP8 program's transformation emitted at this geometry, so every head answers what it answers.", geometry.heads(), geometry.heads() / 4));
            } else if codes {
                out.push("// Description: Project-owned gfx1201 fused decode attention over the dense engine's FP8 cache (ADR-0050 amendment of 2026-11-27, lossy, the operator's word only): it rotates its own query head, rotates the key head its four query heads share and appends it as E4M3 codes under the head's power-of-two scale, appends the value as plain E4M3 codes, and reads both streams through the block table, each in blocks of its own size, the score taking its key's scale after the sum.".to_owned());
            } else if !geometry.folds {
                out.push(format!("// Description: Project-owned gfx1201 decode attention of the routed engine (OLMoE, ADR-0066): {} heads of one hundred and twenty-eight over as many key heads, one query head to a key head, a query row of {query_row} and a cache row of {kv_row} elements. The fused program's transformation of the accepted decode attention with nothing folded in: the query arrives normed and rotated and the cache already holds the step's row, so a workgroup reads the cache through the block table, per stream and per slice, and attends.", geometry.heads()));
            } else if whole {
                out.push("// Description: Project-owned gfx1201 decode attention that also rotates its own query head, rotates and appends the key head its four query heads share, and appends the value. Those three stages touch exactly the elements one workgroup already owns, so folding them in removes two dispatches per layer, and a dispatch on this queue costs about five microseconds whatever it does.".into());
            } else {
                out.push(format!("// Description: Project-owned gfx1201 fused decode attention over one card's share of a tensor-parallel group's heads (ADR-0049 S24-7b): {} heads of one hundred and twenty-eight over {} key heads, a query row of {query_row} and a cache row of {kv_row} elements. The thirty-two-head program's transformation emitted at this geometry: each workgroup rotates its own query heads, rotates and appends the key head they share, appends the value and attends, and every head answers what the whole program answers for it.", geometry.heads(), geometry.heads() / 4));
            }
            continue;
        }
        if line.starts_with("// Example:") {
            out.push(format!(
                "// Example: llvm-mc -triple=amdgcn-amd-amdhsa -mcpu=gfx1201 -filetype=obj {file}"
            ));
            continue;
        }
        // the FP8 cache's streams have no common unit a base could be counted in
        if codes && line == "        v_mov_b32 v34, s18" {
            out.push("        v_mov_b32 v34, 0".to_owned());
            continue;
        }
        // the cache base arrives as a full element offset, so the layer shift is dropped
        if line == "        v_lshlrev_b32 v34, 24, v34" {
            hits[4] += 1;
            continue;
        }
        // **The scalar history becomes a pointer.** See `POSITIONS_POINTER`. It is a replacement and
        // not an addition, so the kernarg the base reads a length from is not also read here — a
        // dispatch that filled one of the two and not the other would fold a history nobody chose.
        if line == "        s_load_dword s14, s[0:1], 0x30" {
            hits[5] += 1;
            out.push(POSITIONS_POINTER.to_string());
            continue;
        }
        out.push(line.to_string());
        // The block size, and the one property the two banks of a turn rely on: that they are in
        // the same block, so the second derives its address from the first by the increment the
        // linear version used. It holds with one position to spare at the widest split this build
        // dispatches, and an `.error` is the only thing that keeps a change to the wave shape from
        // making the second bank read another region's cache.
        if line == "        .set SUMOFF, MAXOFF+WAVES*8" {
            hits[9] += 1;
            for extra in [
                format!("        .set KVBLOCK, {}", super::BLOCK_POSITIONS),
                format!(
                    "        .set LOGKVBLOCK, {}",
                    super::BLOCK_POSITIONS.ilog2()
                ),
                format!("        .set POSITIONS, {POSITIONS_PER_WAVE}"),
                "        .if (POSITIONS > KVBLOCK) || (KVBLOCK % POSITIONS) != 0".to_owned(),
                "        .error \"a wave answers positions that do not lie in one cache block, so \
one entry of the block table cannot address its run\""
                    .to_owned(),
                "        .endif".to_owned(),
            ] {
                out.push(extra);
            }
        }
        // The top of a turn, after the bound check that would have sent it to the tail path.
        if line == "        s_cbranch_scc1 .Lgroup" && turn_pending {
            hits[10] += 1;
            turn_pending = false;
            out.extend(address_at("s22", kv_row, codes));
        }
        // And the tail path, which answers one bank at a time and is re-entered with the exec mask
        // restored — so the address is rebuilt before the mask narrows, not under it.
        if line == ".Lgroup:" {
            hits[11] += 1;
            out.extend(address_at("s22", kv_row, codes));
        }
        if line == "        s_wait_kmcnt 0x0" && header_pending {
            hits[0] += 1;
            let at = out.len() - 1;
            for (offset, extra) in header.iter().enumerate() {
                out.insert(at + offset, extra.to_string());
            }
            header_pending = false;
        }
        // The slice of the cache comes out of the low bits of the workgroup identifier and the
        // sequence out of what is left above the head, so this has to come after the shift that
        // removes the slice — not after the identifier is read.
        if line == format!("        v_and_b32 v3, {}, v3", geometry.groups - 1) {
            hits[1] += 1;
            // The identifier carries the sequence above the slice, which carries the head below it,
            // and the source this derives from has already separated all three — so a dispatch of
            // batch times heads serves a whole batch against one weight stream.
            out.push("        v_readfirstlane_b32 s34, v67".into());
            // The batch place shifts the **activation** rows, which are packed in batch order: a
            // row of the query (the card's heads) and a row of the staged key and value.
            out.push(scalar_times("s36", "s34", query_row));
            out.push(scalar_times("s37", "s34", kv_row));
            // Then the stream's own position and region, which is the first point at which `s34`
            // exists — and the region, not the place, is what shifts the cache.
            for extra in PER_STREAM_POSITION {
                out.push(extra.into());
            }
            // Then the sequence's own slice scratch (TF-P02-021 phase 2), once `s34` exists.
            for extra in PER_SEQUENCE_SCRATCH {
                out.push(extra.into());
            }
            // The region used to shift the cache pointer by a stride here. It does not any more:
            // a region's positions are wherever its row of the block table says they are, and a
            // stride that also moved them would move them twice. `s32` is read for the refusal
            // above it and for nothing else now.
        }
        // **The head index is built twice now** — once for the query the loop reads and once for
        // the row the merge publishes — and the sequence offset belongs to both.
        if line == "        v_lshlrev_b32 v37, 7, v3" {
            hits[2] += 1;
            out.push("        v_add_u32 v37, s36, v37".into());
        }
        // The folded stages go after the **last** of the query loads, so every head this workgroup
        // answers is already in registers when they rotate it.
        let last_query = if HEADS_PER_WAVE == 1 {
            "        global_load_dwordx4 v[4:7], v39, s[6:7]".to_string()
        } else {
            format!(
                "        global_load_dwordx4 v[{}:{}], v39, s[6:7] offset:{}",
                4 + (HEADS_PER_WAVE - 1) * 4,
                7 + (HEADS_PER_WAVE - 1) * 4,
                (HEADS_PER_WAVE - 1) * 512
            )
        };
        if line == last_query {
            hits[3] += 1;
            out.extend(prologue.iter().cloned());
        }
    }
    for (index, name) in [
        "the argument loads",
        "the batching shift",
        "the sequence offset",
        "the rotary and cache append",
        "the layer shift this variant drops",
        "the scalar history this variant replaces with a pointer",
        "the folds of the position term",
        "the shifts of the position term",
        "the byte shift this variant defers to the turn",
        "the block constants",
        "the address of a whole turn",
        "the address of the tail path",
        "the stride between banks",
        "a walk's next slice",
    ]
    .iter()
    .enumerate()
    {
        let wanted = match *name {
            "the sequence offset" => 2,
            "the folds of the position term" | "the shifts of the position term" => 2,
            "the stride between banks" => 3,
            _ => 1,
        };
        if hits[index] != wanted {
            return Err(io::Error::other(format!(
                "{name} matched {} lines of {BASE}, not {wanted}",
                hits[index]
            )));
        }
    }
    // The lines this transformation inserts are written the same way the sources are, so they go
    // through the same rewrite of the previous architecture's wait counters.
    let mut text = native_waits(out).join("\n");
    text.push('\n');
    Ok(text)
}

/// **`destination = source × factor`** as an instruction line of this transformation: a shift
/// where the factor is a power of two (every line the whole program had), a multiply where it is
/// not (a share of three key heads, ADR-0049 S24-7b).
fn scalar_times(destination: &str, source: &str, factor: usize) -> String {
    if factor.is_power_of_two() {
        format!(
            "        s_lshl_b32 {destination}, {source}, {}",
            factor.trailing_zeros()
        )
    } else {
        format!("        s_mul_i32 {destination}, {source}, {factor}")
    }
}
