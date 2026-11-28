// =============================================================================
// File: attention_decode_int4.rs
// Description: The decode attention that reads its key cache in four-bit integers. Everything a position costs once its score exists is the accepted kernel's own code; what this file writes is the part that differs — a paged planar INT4 row, a query quantized to eight bits on the card, and an append that packs what it wrote.
// Example: kernel-forge attention-decode-int4 backends/amd/asm/attention_decode_int4k_gfx1201_v1.s
// =============================================================================

use super::attention_decode::{
    ACC, BANK, GROUPS, HEADS_PER_WAVE, MAX, POSITIONS_PER_WAVE, QUERY, SCORE, SUM, UNROLL, Values,
    WAVES, merge_and_publish, softmax_fold,
};
use crate::asm::Source;

/// Bytes one position of the key cache occupies: five hundred and twelve of nibbles, then the
/// thirty-two half-precision scales those nibbles stand under.
///
/// The same row the hardware packer writes — `kv_pack_int4_gfx1201_v1.s`, held to
/// `tenta_state::encoding::codec::encode_int4_row` byte for byte — because a cache written by one
/// program and read by another agrees only where both are written against the same number.
const ROW_BYTES: u32 = 576;
/// Where a row's scales begin, which is also how many bytes of nibbles precede them.
const SCALE_PLANE: u32 = 512;
/// Elements one position of one layer holds across every key head, which is the row the
/// half-precision value cache still keeps.
const ROW_ELEMENTS: u32 = 1_024;
/// Elements of the head a lane answers.
const ELEMENTS_PER_LANE: u32 = 16;
/// Elements one block holds under one scale.
const BLOCK_ELEMENTS: u32 = 32;

/// Registers the loop carries, named because the whole of this file is which register holds what.
mod reg {
    /// The four dwords of the query, eight bits an element, in the order the widening produces the
    /// keys: evens of a nibble dword, then its odds.
    pub const QUERY_CODES: u32 = 4;
    /// The seed of every dot product: minus eight times the query's own sum over this lane's
    /// elements, which is the bias an unsigned widening leaves. It is a constant of the lane.
    pub const BIAS: u32 = 8;
    /// The query's scale times the inverse square root of the head, which is the one multiply the
    /// summed score needs and costs nothing beyond the constant the half-precision path already
    /// multiplied by.
    pub const SCORE_SCALE: u32 = 9;
    /// Where a dword of nibbles is widened into bytes: evens, odds, evens, odds.
    pub const WIDE: u32 = 16;
    /// The part of a key address that does not move — the key head, the lane's elements, and which
    /// of the wave's positions this lane group answers — for the nibbles and for the scales.
    pub const KEY_LANE: u32 = 24;
    pub const SCALE_LANE: u32 = 25;
    /// The addresses themselves, rebuilt before every bank because a bank's positions live wherever
    /// this stream's row of the block table says they do.
    pub const SCALE_ADDRESS: u32 = 26;
    pub const KEY_ADDRESS: u32 = 27;
    pub const VALUE_ADDRESS: u32 = 29;
    /// Which of the eight lanes of a group this is, and which position of the wave's run the group
    /// answers.
    pub const LANE_IN_GROUP: u32 = 30;
    pub const POSITION_IN_RUN: u32 = 31;
    /// The key head this workgroup's query heads share.
    pub const KEY_HEAD: u32 = 32;
    /// The same immovable part for the value cache, which is still half precision and still
    /// addressed in elements.
    pub const VALUE_LANE: u32 = 33;
    /// One scratch register the prologue and the address rebuild share.
    pub const SCRATCH: u32 = 34;
}

/// Registers one turn of the loop holds: two dwords of nibbles, the block scale under them, and the
/// value row — eight dwords of halves, or four of eight-bit floats.
fn turn_registers(values: Values) -> u32 {
    3 + value_registers(values)
}

/// Dwords one turn's value row occupies.
fn value_registers(values: Values) -> u32 {
    match values {
        Values::Half => 8,
        Values::Fp8 => 4,
    }
}

fn key_bank(turn: u32, values: Values) -> u32 {
    BANK + turn * turn_registers(values)
}

fn scale_bank(turn: u32, values: Values) -> u32 {
    key_bank(turn, values) + 2
}

fn value_bank(turn: u32, values: Values) -> u32 {
    key_bank(turn, values) + 3
}

/// One interleaved rotary pair, in the reference's operation order.
fn rotate(low: u32, high: u32, cosine: u32, sine: u32, a: u32, b: u32) -> Vec<String> {
    vec![
        format!("v_mul_f32 v{a}, v{low}, v{cosine}"),
        format!("v_mul_f32 v{b}, v{high}, v{sine}"),
        format!("v_sub_f32 v{a}, v{a}, v{b}"),
        format!("v_mul_f32 v{b}, v{low}, v{sine}"),
        format!("v_mul_f32 v{high}, v{high}, v{cosine}"),
        format!("v_add_f32 v{high}, v{b}, v{high}"),
        format!("v_mov_b32 v{low}, v{a}"),
    ]
}

/// **A logical position of this stream, turned into the two row bases a turn reads from.**
///
/// One entry of the block table, shifted to the page it names, plus how far into the page the
/// position sits. The key row is counted in bytes because four bits an element is not a unit any
/// shift of an element index produces; the value row is still counted in elements, because it is
/// still half precision.
///
/// `s52`, `s53` and `s54` are scratch, `s56` is left holding the key row and `s57` the value row.
fn row_bases(position: &str) -> Vec<String> {
    vec![
        format!("s_lshr_b32 s52, {position}, LOGKVBLOCK"),
        "s_lshl_b32 s52, s52, 2".into(),
        "s_load_dword s53, s[2:3], s52".into(),
        format!("s_and_b32 s54, {position}, KVBLOCK-1"),
        "s_wait_kmcnt 0x0".into(),
        "s_lshl_b32 s53, s53, LOGKVBLOCK".into(),
        "s_add_u32 s53, s53, s54".into(),
        "s_mul_i32 s56, s53, ROWBYTES".into(),
        "s_lshl_b32 s57, s53, LOGROWELEMENTS".into(),
    ]
}

/// The three addresses this wave's run of positions reads from, rebuilt before each bank.
fn address_at(position: &str, values: Values) -> Vec<String> {
    let mut lines = row_bases(position);
    for line in [
        format!("v_add_u32 v{}, s56, v{}", reg::KEY_ADDRESS, reg::KEY_LANE),
        format!(
            "v_add_u32 v{}, s56, v{}",
            reg::SCALE_ADDRESS,
            reg::SCALE_LANE
        ),
        format!(
            "v_add_u32 v{}, s57, v{}",
            reg::VALUE_ADDRESS,
            reg::VALUE_LANE
        ),
    ] {
        lines.push(line);
    }
    // A row of halves is addressed in elements and doubled; a row of eight-bit floats is a byte an
    // element, so the same arithmetic is already the byte offset.
    if values == Values::Half {
        lines.push(format!("v_lshlrev_b32 v{0}, 1, v{0}", reg::VALUE_ADDRESS));
    }
    lines
}

/// **The four loads of one turn.** Eight bytes of nibbles and one scale where the half-precision
/// cache read thirty-two bytes, and the value row unchanged beside them: forty-two bytes a lane a
/// position against sixty-four, in the same four requests.
fn loads(out: &mut Source, turn: u32, values: Values) {
    let key = key_bank(turn, values);
    let value = value_bank(turn, values);
    out.line(&format!(
        "global_load_dwordx2 v[{key}:{}], v{}, s[8:9]",
        key + 1,
        reg::KEY_ADDRESS
    ));
    out.line(&format!(
        "global_load_ushort v{}, v{}, s[8:9]",
        scale_bank(turn, values),
        reg::SCALE_ADDRESS
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{value}:{}], v{}, s[10:11]",
        value + 3,
        reg::VALUE_ADDRESS
    ));
    if values == Values::Half {
        out.line(&format!(
            "global_load_dwordx4 v[{}:{}], v{}, s[10:11] offset:16",
            value + 4,
            value + 7,
            reg::VALUE_ADDRESS
        ));
    }
}

/// **One position's score, in integers.**
///
/// The arithmetic the probe proved — `int4_dot_probe_gfx1201_v1.s`, `0` disagreements bit for bit
/// against an exact integer reference. Eight instructions widen two dwords of nibbles into four
/// dwords of bytes, four take the whole sixteen-element product, and two put the two scales back:
/// **fifteen against the sixteen `v_fma_mix_f32`** the half-precision path pays, at three and a half
/// times fewer bytes.
///
/// The widening is unsigned and the sign comes back as a bias, because `(n ^ 8) - 8` is the signed
/// value of a nibble for every code and `n - 8` is not — the offset is sixteen above seven and
/// nothing below it, which depends on the data. `0x88888888` flips the top bit of every nibble of a
/// dword at once, so the correction costs one instruction a dword rather than one a byte, and the
/// `- 8` per element is folded into the seed [`reg::BIAS`] once for the whole lane.
fn score(out: &mut Source, turn: u32, values: Values) {
    let key = key_bank(turn, values);
    let wide = reg::WIDE;
    for (offset, half) in [0u32, 1].into_iter().enumerate() {
        let offset = offset as u32;
        out.line(&format!(
            "v_xor_b32 v{}, 0x88888888, v{}",
            wide + offset * 2,
            key + half
        ));
    }
    for half in 0..2 {
        let biased = wide + half * 2;
        out.line(&format!(
            "v_and_b32 v{}, 0x0f0f0f0f, v{biased}",
            wide + half * 2 + 1
        ));
        out.line(&format!("v_lshrrev_b32 v{biased}, 4, v{biased}"));
        out.line(&format!("v_and_b32 v{biased}, 0x0f0f0f0f, v{biased}"));
    }
    // Evens of the first dword, its odds, evens of the second, its odds — the order the query was
    // laid out in when it was quantized, so a byte of the product meets the element it belongs to.
    for (step, operand) in [wide + 1, wide, wide + 3, wide + 2].into_iter().enumerate() {
        let carry = if step == 0 {
            format!("v{}", reg::BIAS)
        } else {
            format!("v{SCORE}")
        };
        out.line(&format!(
            "v_dot4_i32_iu8 v{SCORE}, v{}, v{operand}, {carry} neg_lo:[1,0,0]",
            reg::QUERY_CODES + step as u32
        ));
    }
    out.line(&format!("v_cvt_f32_i32 v{SCORE}, v{SCORE}"));
    out.line(&format!(
        "v_cvt_f32_f16 v{}, v{}",
        reg::SCRATCH,
        scale_bank(turn, values)
    ));
    out.line(&format!("v_mul_f32 v{SCORE}, v{SCORE}, v{}", reg::SCRATCH));
}

/// **The whole of what a narrower key cache costs at the top of the kernel**: the query, quantized
/// to eight bits under one scale for the head, laid out to match the widening, and its sum taken
/// once so the inner loop pays nothing for the bias.
///
/// The peak is over the head and not over the lane, so every lane of a group stands under the same
/// scale and that scale folds into the constant the summed score is multiplied by. Sixteen maxima
/// in the lane and three across the group buy one instruction a position, for as many positions as
/// the context holds.
///
/// The scale, its reciprocal and the rounding are the same three steps this kernel already takes
/// where it quantizes its own output to `Q8_1` — a correctly rounded division by a hundred and
/// twenty-seven, a correctly rounded reciprocal of it, and `v_rndne_f32` — so a reference can
/// reproduce every code exactly rather than within a tolerance.
fn quantize_query(out: &mut Source) {
    out.comment("the head's own extreme, sixteen elements in the lane and then eight lanes of it");
    out.line(&format!("v_max_f32 v{SCORE}, |v{QUERY}|, |v{}|", QUERY + 1));
    for element in 2..ELEMENTS_PER_LANE {
        out.line(&format!(
            "v_max_f32 v{SCORE}, v{SCORE}, |v{}|",
            QUERY + element
        ));
    }
    out.line("s_nop 1");
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
    ] {
        out.line(&format!(
            "v_max_f32 v{SCORE}, v{SCORE}, v{SCORE} {step} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.comment("the scale and its reciprocal, the way this kernel already quantizes to Q8_1");
    out.line("v_mov_b32 v21, 0x42fe0000");
    out.line("div_f32 v22, v20, v21, v24, v25, v26, v27, v28");
    out.line("v_mov_b32 v21, 0x3f800000");
    out.line("div_f32 v23, v21, v22, v24, v25, v26, v27, v28");
    out.line("v_cmp_neq_f32_e32 vcc_lo, 0, v22");
    out.line("v_cndmask_b32_e32 v23, 0, v23, vcc_lo");
    out.comment(
        "**Evens then odds, because that is the order a dword of nibbles widens into.** A dword",
    );
    out.comment(
        "of eight nibbles gives elements 0,2,4,6 in one register and 1,3,5,7 in the other, so the",
    );
    out.comment("query is packed to meet them and the loop pays nothing for the order.");
    let scratch = BANK;
    for dword in 0..4 {
        out.line(&format!("v_mov_b32 v{}, 0", scratch + dword));
    }
    for dword in 0..4u32 {
        for step in 0..4u32 {
            let element = (dword / 2) * 8 + step * 2 + (dword % 2);
            out.line(&format!(
                "v_mul_f32 v{}, v{}, v23",
                reg::SCRATCH,
                QUERY + element
            ));
            out.line(&format!("v_rndne_f32 v{0}, v{0}", reg::SCRATCH));
            out.line(&format!("v_cvt_i32_f32 v{0}, v{0}", reg::SCRATCH));
            out.line(&format!("v_and_b32 v{0}, 0xff, v{0}", reg::SCRATCH));
            out.line(&format!(
                "v_lshl_or_b32 v{}, v{}, {}, v{}",
                scratch + dword,
                reg::SCRATCH,
                step * 8,
                scratch + dword
            ));
        }
    }
    for dword in 0..4 {
        out.line(&format!(
            "v_mov_b32 v{}, v{}",
            reg::QUERY_CODES + dword,
            scratch + dword
        ));
    }
    out.comment("the bias of the unsigned widening: eight times the query's sum over this lane");
    out.line(&format!("v_mov_b32 v{}, 0x01010101", reg::SCRATCH));
    out.line(&format!("v_mov_b32 v{}, 0", reg::BIAS));
    for dword in 0..4 {
        out.line(&format!(
            "v_dot4_i32_iu8 v{0}, v{1}, v{2}, v{0} neg_lo:[1,0,0]",
            reg::BIAS,
            reg::QUERY_CODES + dword,
            reg::SCRATCH
        ));
    }
    out.line(&format!("v_lshlrev_b32 v{0}, 3, v{0}", reg::BIAS));
    out.line(&format!("v_sub_u32 v{0}, 0, v{0}", reg::BIAS));
    out.comment("what the summed score is multiplied by: the query's scale and the head's own");
    out.line(&format!("v_mov_b32 v{}, 0x3db504f3", reg::SCORE_SCALE));
    out.line(&format!("v_mul_f32 v{0}, v22, v{0}", reg::SCORE_SCALE));
}

/// **The append, in the format the loop below reads.**
///
/// A lane holds four elements of the key head, so a block of thirty-two spans eight lanes and the
/// peak that chooses its scale is a butterfly rather than a chain in registers — the one place this
/// differs from `kv_pack_int4_gfx1201_v1.s`, which gives a whole block to a lane because it packs a
/// row at a time and this packs the row it has just rotated.
///
/// Everything else is that packer's arithmetic, including the two decisions the differential over
/// forty binads of scale forced: a code is chosen by comparing the magnitude against midpoints
/// **multiplied** by the block's own scale, never by dividing by it, and the scale saturates where
/// half precision ends rather than becoming an infinity that would decode the whole block to
/// infinities and the whole head to a `NaN`.
fn append_key(out: &mut Source) {
    out.comment("where this position's row begins, through the same table the loop reads");
    for line in row_bases("s19") {
        out.line(&line);
    }
    out.line(&format!("v_lshlrev_b32 v58, 6, v{}", reg::KEY_HEAD));
    out.line("v_lshlrev_b32 v59, 1, v1");
    out.line("v_add_u32 v58, v58, v59");
    out.line("v_add_u32 v58, s56, v58");
    out.line(&format!("v_lshlrev_b32 v59, 3, v{}", reg::KEY_HEAD));
    out.line("v_lshrrev_b32 v71, 3, v1");
    out.line("v_lshlrev_b32 v71, 1, v71");
    out.line("v_add_u32 v59, v59, v71");
    out.line("v_add_u32 v59, SCALEPLANE, v59");
    out.line("v_add_u32 v59, s56, v59");
    out.comment("the block's extreme, over the eight lanes that hold it");
    out.line("v_max_f32 v60, |v50|, |v51|");
    out.line("v_max_f32 v60, v60, |v52|");
    out.line("v_max_f32 v60, v60, |v53|");
    out.line("s_nop 1");
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
    ] {
        out.line(&format!(
            "v_max_f32 v60, v60, v60 {step} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.comment(
        "seven is the largest code this grid names, and the scale saturates in half precision",
    );
    out.line("v_mul_f32 v60, 0x3e124925, v60");
    out.line("v_min_f32 v60, 0x477fe000, v60");
    out.line("v_cvt_f16_f32 v61, v60");
    out.line("v_and_b32 v61, 0xffff, v61");
    out.line("v_cvt_f32_f16 v62, v61");
    for (index, half) in [
        "0x3f000000",
        "0x3fc00000",
        "0x40200000",
        "0x40600000",
        "0x40900000",
        "0x40b00000",
        "0x40d00000",
    ]
    .into_iter()
    .enumerate()
    {
        out.line(&format!("v_mul_f32 v{}, {half}, v62", 63 + index));
    }
    out.line("v_mov_b32 v70, 0");
    for element in 0..4 {
        out.line(&format!("TF_INT4 v{}, {}, v70", 50 + element, element * 4));
    }
    out.comment("a block whose scale is zero holds nothing, so it stores nothing");
    out.line("v_cmp_lt_f32 vcc_lo, 0, v62");
    out.line("v_cndmask_b32 v70, 0, v70, vcc_lo");
    out.line("global_store_short v58, v70, s[8:9]");
    out.line("v_and_b32 v71, 7, v1");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v71");
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_short v59, v61, s[8:9]");
    out.line("s_mov_b32 exec_lo, s24");
}

pub fn write() -> String {
    emit(Values::Half)
}

pub fn write_fp8_values() -> String {
    emit(Values::Fp8)
}

fn emit(values: Values) -> String {
    let narrow_values = values == Values::Fp8;
    let mut out = if narrow_values {
        Source::new(
            "attention_decode_int4k_fp8v_gfx1201_v1.s",
            "Project-owned gfx1201 decode attention over a four-bit integer key cache and an eight-bit float value cache, paged. The same program as the half-precision-value variant beside it in one place only: a value row is a byte an element and is widened two at a time by v_cvt_pk_f32_fp8, which costs eight instructions a position and halves what the position loop reads of it.",
        )
    } else {
        Source::new(
            "attention_decode_int4k_gfx1201_v1.s",
            "Project-owned gfx1201 decode attention over a four-bit integer key cache and a half-precision value cache, paged. It rotates its own query head, rotates and appends the key head its four query heads share — packing it into the format it will read — and appends the value, so the same three dispatches the half-precision variant folds in are folded in here. The key row is planar and paged: five hundred and twelve bytes of nibbles, thirty-two half-precision scales, sixteen positions to a page.",
        )
    };
    out.comment(
        "**This is the variant beside, not the variant instead.** The half-precision decode",
    );
    out.comment(
        "attention is unchanged and the frozen tokens still run through it. What differs here is",
    );
    out.comment("three things and nothing else:");
    out.line("//");
    out.comment(
        "1. **The key cache is four bits an element.** A lane reads eight bytes of nibbles and one",
    );
    out.comment(
        "   half-precision scale where it read thirty-two bytes of halves, and takes the product in",
    );
    out.comment(
        "   integers: fifteen instructions for sixteen elements against sixteen `v_fma_mix_f32`.",
    );
    out.comment(
        "   `evidence/TF-P02-067/int4-dot-differential.txt` is that arithmetic proved bit for bit.",
    );
    out.comment(
        "2. **The query is quantized once per dispatch**, to eight bits under one scale for the",
    );
    out.comment("   head, and laid out evens-then-odds to meet the order the nibbles widen in.");
    out.comment(
        "3. **The append packs what the loop reads.** A cache written in one layout and read in",
    );
    out.comment("   another agrees only by accident, so the two are written in one program.");
    out.line("//");
    out.comment(
        "**Why the keys and not the values.** `evidence/TF-P02-067/what-reading-the-cache-costs.md`",
    );
    out.comment(
        "measured the position loop at `472 GB/s` at four thousand and `605 GB/s` at thirty-two",
    );
    out.comment(
        "thousand: bound by memory, but without the room to pay for many instructions. The key",
    );
    out.comment(
        "product needs no element to become a number — the block's scale comes out before the sum —",
    );
    out.comment(
        "so integers cost *fewer* instructions there. A value does become a number, because its",
    );
    out.comment(
        "weight changes with the position, so narrowing it is a separate step with its own price.",
    );
    out.line(&format!(".set WAVES, {WAVES}"));
    out.line(&format!(".set LOGWAVES, {}", WAVES.trailing_zeros()));
    out.line(".if WAVES != (1 << LOGWAVES)");
    out.line(".error \"the wave count and its logarithm disagree\"");
    out.line(".endif");
    out.comment("groups of four positions in flight before any of them is folded");
    out.line(&format!(".set UNROLL, {UNROLL}"));
    out.comment("where the per-wave maxima and totals sit, above the accumulators");
    out.line(&format!(".set MAXOFF, WAVES*{}", 512 * HEADS_PER_WAVE));
    out.line(&format!(".set SUMOFF, MAXOFF+WAVES*{}", 4 * HEADS_PER_WAVE));
    out.comment("the packed row, and the page one entry of the block table names");
    out.line(&format!(".set ROWBYTES, {ROW_BYTES}"));
    out.line(&format!(".set SCALEPLANE, {SCALE_PLANE}"));
    out.line(&format!(
        ".set LOGROWELEMENTS, {}",
        ROW_ELEMENTS.trailing_zeros()
    ));
    out.line(&format!(".set KVBLOCK, {}", super::BLOCK_POSITIONS));
    out.line(&format!(
        ".set LOGKVBLOCK, {}",
        super::BLOCK_POSITIONS.ilog2()
    ));
    out.line(&format!(".set POSITIONS, {POSITIONS_PER_WAVE}"));
    out.line(".if (POSITIONS > KVBLOCK) || (KVBLOCK % POSITIONS) != 0");
    out.line(
        ".error \"a wave answers positions that do not lie in one cache block, so one entry of the \
         block table cannot address its run\"",
    );
    out.line(".endif");
    out.line(&format!(
        ".if ROWBYTES != {}",
        ROW_ELEMENTS / 2 + ROW_ELEMENTS / BLOCK_ELEMENTS * 2
    ));
    out.line(".error \"the packed row and the elements it holds disagree\"");
    out.line(".endif");
    out.line(".macro div_f32 output, numerator, denominator, temporary0, temporary1, temporary2, temporary3, temporary4");
    out.line("v_div_scale_f32 \\temporary0, null, \\denominator, \\denominator, \\numerator");
    out.line("v_rcp_f32 \\temporary1, \\temporary0");
    out.line("v_xor_b32 \\temporary0, 0x80000000, \\temporary0");
    out.line("v_fma_f32 \\temporary2, \\temporary0, \\temporary1, 1.0");
    out.line("v_fmac_f32 \\temporary1, \\temporary2, \\temporary1");
    out.line("v_div_scale_f32 \\temporary2, vcc_lo, \\numerator, \\denominator, \\numerator");
    out.line("v_mul_f32 \\temporary3, \\temporary2, \\temporary1");
    out.line("v_fma_f32 \\temporary4, \\temporary0, \\temporary3, \\temporary2");
    out.line("v_fmac_f32 \\temporary3, \\temporary4, \\temporary1");
    out.line("v_fmac_f32 \\temporary2, \\temporary0, \\temporary3");
    out.line("v_div_fmas_f32 \\temporary0, \\temporary2, \\temporary1, \\temporary3");
    out.line("v_div_fixup_f32 \\output, \\temporary0, \\denominator, \\numerator");
    out.line(".endm");
    out.comment(
        "**A code is chosen by comparing against the midpoints under this block's own scale, never",
    );
    out.comment(
        "by dividing.** A midpoint of a uniform grid is `k + 0.5`, which carries at most four",
    );
    out.comment(
        "significand bits here, and a half-precision scale carries eleven, so every product is exact",
    );
    out.comment(
        "in single precision and the comparison **is** nearest-with-ties-to-even. The midpoints",
    );
    out.comment("alternate strict and non-strict because the even code alternates side.");
    out.line(".macro TF_INT4 val, shift, dst");
    out.line("v_and_b32 v71, 0x7fffffff, \\val");
    out.line("v_mov_b32 v72, 0");
    for (index, strict) in (0..7).map(|index| (index, index % 2 == 0)) {
        let comparison = if strict {
            "v_cmp_lt_f32"
        } else {
            "v_cmp_le_f32"
        };
        out.line(&format!("{comparison} vcc_lo, v{}, v71", 63 + index));
        out.line("v_add_co_ci_u32 v72, vcc_lo, v72, 0, vcc_lo");
    }
    out.comment(
        "a negative value takes the two's complement of its magnitude; the grid has one zero",
    );
    out.line("v_sub_u32 v73, 0, v72");
    out.line("v_cmp_gt_f32 vcc_lo, 0, \\val");
    out.line("v_cndmask_b32 v72, v72, v73, vcc_lo");
    out.line("v_and_b32 v72, 15, v72");
    out.line("v_lshl_or_b32 \\dst, v72, \\shift, \\dst");
    out.line(".endm");
    out.raw("");

    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.comment("**The history length and this stream's position come from a pointer, one entry a");
    out.comment("stream**, and beside it the region's own row of the block table. A server's busy");
    out.comment("seats are not a range, so the workgroup index is only a place in the batch.");
    out.line("s_load_dwordx2 s[2:3], s[0:1], 0x28");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x38");
    out.comment(
        "the slices one head is cut into, as a shift and a mask, then where the slices leave their",
    );
    out.comment("maxima and totals and where they announce themselves");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x68");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x70");
    out.line("s_load_dwordx4 s[24:27], s[0:1], 0x40");
    out.line("s_load_dwordx4 s[28:31], s[0:1], 0x50");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_mov_b32 v3, ttmp9");
    out.comment(
        "The identifier carries the group of heads in its low bits, then the slice, then the",
    );
    out.comment("sequence. A group is the heads one workgroup answers, and they share a key head.");
    out.line(&format!(
        "v_lshrrev_b32 v{}, {}, v3",
        reg::SCRATCH,
        GROUPS.trailing_zeros()
    ));
    out.line(&format!("v_and_b32 v33, s41, v{}", reg::SCRATCH));
    out.line("v_readfirstlane_b32 s39, v33");
    out.line(&format!("v_lshrrev_b32 v35, s40, v{}", reg::SCRATCH));
    out.line(&format!("v_and_b32 v3, {}, v3", GROUPS - 1));
    out.line("v_readfirstlane_b32 s34, v35");
    out.comment("the batch place shifts the activation rows, which are packed in batch order");
    out.line("s_lshl_b32 s36, s34, 12");
    out.line("s_lshl_b32 s37, s34, 10");
    out.line("s_lshl_b32 s15, s34, 4");
    out.line("s_load_dword s19, s[2:3], s15");
    out.line("s_load_dwordx2 s[52:53], s[2:3], s15 offset:0x8");
    out.line("s_wait_kmcnt 0x0");
    out.comment("**From here `s[2:3]` is this stream's row of the block table and nothing else.**");
    out.line("s_mov_b64 s[2:3], s[52:53]");
    out.line("s_add_u32 s14, s19, 1");
    out.line(&format!(
        "v_lshlrev_b32 v3, {}, v3",
        HEADS_PER_WAVE.trailing_zeros()
    ));
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s20, v2");
    out.line(&format!("v_lshrrev_b32 v{}, 2, v3", reg::KEY_HEAD));
    out.line("v_lshlrev_b32 v37, 7, v3");
    out.line("v_add_u32 v37, s36, v37");
    out.line("v_lshlrev_b32 v38, 2, v1");
    out.line("v_add_u32 v37, v37, v38");
    out.line("v_lshlrev_b32 v39, 2, v37");
    out.comment(
        "the group's heads sit one after another in the query, so the second is the same address",
    );
    out.comment("half a kilobyte on");
    for head in 0..HEADS_PER_WAVE {
        let register = QUERY + head * 4;
        let suffix = if head == 0 {
            String::new()
        } else {
            format!(" offset:{}", head * 512)
        };
        out.line(&format!(
            "global_load_dwordx4 v[{register}:{}], v39, s[6:7]{suffix}",
            register + 3
        ));
    }
    out.comment("this position's rotary coefficients, and the key and value this step projected");
    out.line("v_lshlrev_b32 v40, 3, v1");
    out.line("s_mul_i32 s22, s19, 256");
    out.line("v_add_u32 v40, s22, v40");
    out.line("global_load_dwordx2 v[41:42], v40, s[24:25]");
    out.line("global_load_dwordx2 v[43:44], v40, s[26:27]");
    out.line(&format!("v_lshlrev_b32 v48, 7, v{}", reg::KEY_HEAD));
    out.line("v_add_u32 v48, v38, v48");
    out.line("v_add_u32 v49, s37, v48");
    out.line("v_lshlrev_b32 v49, 2, v49");
    out.line("global_load_dwordx4 v[50:53], v49, s[28:29]");
    out.line("global_load_dwordx4 v[54:57], v49, s[30:31]");
    out.line("s_waitcnt vmcnt(0)");
    for head in 0..HEADS_PER_WAVE {
        for line in rotate(QUERY + head * 4, QUERY + head * 4 + 1, 41, 43, 45, 46) {
            out.line(&line);
        }
        for line in rotate(QUERY + head * 4 + 2, QUERY + head * 4 + 3, 42, 44, 45, 46) {
            out.line(&line);
        }
    }
    for line in rotate(50, 51, 41, 43, 45, 46) {
        out.line(&line);
    }
    for line in rotate(52, 53, 42, 44, 45, 46) {
        out.line(&line);
    }
    append_key(&mut out);
    if narrow_values {
        out.comment(
            "**The value is appended in the format it will be read in**, four elements a lane into",
        );
        out.comment(
            "one dword. A row is a byte an element, so the element offset is already the byte",
        );
        out.comment("offset and nothing doubles it.");
        out.line("v_add_u32 v74, s57, v48");
        out.line("v_cvt_pk_fp8_f32 v54, v54, v55");
        out.line("v_cvt_pk_fp8_f32 v54, v56, v57 op_sel:[0,0,1]");
        out.line("global_store_dword v74, v54, s[10:11]");
    } else {
        out.comment("the value stays half precision, and is appended where it always was");
        out.line("v_add_u32 v74, s57, v48");
        out.line("v_lshlrev_b32 v74, 1, v74");
        for element in 0..4 {
            out.line(&format!("v_cvt_f16_f32 v{0}, v{0}", 54 + element));
        }
        out.line("v_pack_b32_f16 v54, v54, v55");
        out.line("v_pack_b32_f16 v55, v56, v57");
        out.line("global_store_dwordx2 v74, v[54:55], s[10:11]");
    }
    out.line("s_waitcnt vmcnt(0)");

    out.comment(
        "**Where this wave reads the cache.** A lane holds sixteen elements of the head, so the",
    );
    out.comment(
        "eight lanes of a group cover it, and the key head comes from the group rather than from",
    );
    out.comment("one of its heads — so the two halves of the wave issue the same addresses.");
    out.line(&format!("v_and_b32 v{}, 7, v1", reg::LANE_IN_GROUP));
    out.line(&format!("v_lshrrev_b32 v{}, 3, v1", reg::POSITION_IN_RUN));
    out.line(&format!(
        "v_and_b32 v{}, {}, v{}",
        reg::POSITION_IN_RUN,
        POSITIONS_PER_WAVE - 1,
        reg::POSITION_IN_RUN
    ));
    out.comment(
        "**The query arrives four elements a lane and the loop wants sixteen.** It goes through",
    );
    out.comment(
        "local memory once, inside the wave, so a wait is enough and no barrier is needed — and",
    );
    out.comment(
        "it is the wave's own block of the accumulator area, which nothing has written yet.",
    );
    out.line(&format!(
        "v_lshlrev_b32 v20, {}, v2",
        (512 * HEADS_PER_WAVE).trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v21, 4, v1");
    out.line("v_add_u32 v21, v20, v21");
    for head in 0..HEADS_PER_WAVE {
        let register = QUERY + head * 4;
        let suffix = if head == 0 {
            String::new()
        } else {
            format!(" offset:{}", head * 512)
        };
        out.line(&format!(
            "ds_store_b128 v21, v[{register}:{}]{suffix}",
            register + 3
        ));
    }
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("each half of the wave reads back the head it answers");
    out.line(&format!(
        "v_lshrrev_b32 v23, {}, v1",
        (32 / HEADS_PER_WAVE).trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v22, 9, v23");
    out.line("v_add_u32 v22, v20, v22");
    out.line(&format!("v_lshlrev_b32 v23, 6, v{}", reg::LANE_IN_GROUP));
    out.line("v_add_u32 v22, v22, v23");
    out.line("ds_load_b128 v[4:7], v22");
    out.line("ds_load_b128 v[8:11], v22 offset:16");
    out.line("ds_load_b128 v[12:15], v22 offset:32");
    out.line("ds_load_b128 v[16:19], v22 offset:48");
    out.line("s_waitcnt lgkmcnt(0)");
    quantize_query(&mut out);

    out.comment("the value cache, in elements, because it is still half precision");
    out.line(&format!(
        "v_lshlrev_b32 v{}, LOGROWELEMENTS, v{}",
        reg::VALUE_LANE,
        reg::POSITION_IN_RUN
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{}, 7, v{}",
        reg::SCRATCH,
        reg::KEY_HEAD
    ));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::VALUE_LANE,
        reg::SCRATCH
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{}, 4, v{}",
        reg::SCRATCH,
        reg::LANE_IN_GROUP
    ));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::VALUE_LANE,
        reg::SCRATCH
    ));
    out.comment("the key cache, in bytes, because four bits an element is not a shift of an index");
    out.line(&format!(
        "v_mul_u32_u24 v{}, ROWBYTES, v{}",
        reg::KEY_LANE,
        reg::POSITION_IN_RUN
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{}, 6, v{}",
        reg::SCRATCH,
        reg::KEY_HEAD
    ));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::KEY_LANE,
        reg::SCRATCH
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{}, 3, v{}",
        reg::SCRATCH,
        reg::LANE_IN_GROUP
    ));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::KEY_LANE,
        reg::SCRATCH
    ));
    out.comment("and the scale of the block those elements sit in, two lanes to a block");
    out.line(&format!(
        "v_mul_u32_u24 v{}, ROWBYTES, v{}",
        reg::SCALE_LANE,
        reg::POSITION_IN_RUN
    ));
    out.line(&format!(
        "v_add_u32 v{0}, SCALEPLANE, v{0}",
        reg::SCALE_LANE
    ));
    out.line(&format!(
        "v_lshlrev_b32 v{}, 3, v{}",
        reg::SCRATCH,
        reg::KEY_HEAD
    ));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::SCALE_LANE,
        reg::SCRATCH
    ));
    out.line(&format!(
        "v_lshrrev_b32 v{}, 1, v{}",
        reg::SCRATCH,
        reg::LANE_IN_GROUP
    ));
    out.line(&format!("v_lshlrev_b32 v{0}, 1, v{0}", reg::SCRATCH));
    out.line(&format!(
        "v_add_u32 v{0}, v{0}, v{1}",
        reg::SCALE_LANE,
        reg::SCRATCH
    ));

    out.line(&format!("v_mov_b32 v{MAX}, 0xff800000"));
    out.line(&format!("v_mov_b32 v{SUM}, 0"));
    for element in 0..16 {
        out.line(&format!("v_mov_b32 v{}, 0", ACC + element));
    }
    out.line(&format!("s_mov_b32 s48, WAVES*{POSITIONS_PER_WAVE}"));
    out.line("s_lshl_b32 s48, s48, s40");
    out.line("s_mul_i32 s49, s48, UNROLL");
    out.line("s_mul_i32 s50, s48, UNROLL-1");
    out.line(&format!("s_add_u32 s50, s50, {POSITIONS_PER_WAVE}"));
    out.line(&format!(
        "s_lshl_b32 s43, s39, LOGWAVES+{}",
        POSITIONS_PER_WAVE.trailing_zeros()
    ));
    out.comment("where this wave's run of positions starts, which is its own count of them");
    out.line(&format!(
        "s_lshl_b32 s22, s20, {}",
        POSITIONS_PER_WAVE.trailing_zeros()
    ));
    out.line("s_add_u32 s22, s43, s22");
    out.line("s_cmp_ge_u32 s22, s14");
    out.line("s_cbranch_scc1 .Lmerge");
    out.label(".Lwide");
    out.line("s_add_u32 s38, s22, s50");
    out.line("s_cmp_gt_u32 s38, s14");
    out.line("s_cbranch_scc1 .Lgroup");
    for turn in 0..UNROLL {
        if turn == 0 {
            for line in address_at("s22", values) {
                out.line(&line);
            }
        } else {
            if turn == 1 {
                out.line("s_add_u32 s58, s22, s48");
            } else {
                out.line(&format!("s_mul_i32 s58, s48, {turn}"));
                out.line("s_add_u32 s58, s22, s58");
            }
            for line in address_at("s58", values) {
                out.line(&line);
            }
        }
        loads(&mut out, turn, values);
    }
    // **A turn waits for its own loads and not for the turn behind it.** Both turns are issued
    // before either is waited on, which is what the unroll is for.
    let per_turn = 3 + u32::from(values == Values::Half);
    for turn in 0..UNROLL {
        out.line(&format!(
            "s_waitcnt vmcnt({})",
            (UNROLL - 1 - turn) * per_turn
        ));
        score(&mut out, turn, values);
        softmax_fold(
            &mut out,
            value_bank(turn, values),
            &format!("v{}", reg::SCORE_SCALE),
            values,
        );
    }
    out.line("s_add_u32 s22, s22, s49");
    out.line("s_branch .Lwide");
    out.comment(
        "What the cache has left over when it is not a whole turn. A group whose position is past",
    );
    out.comment(
        "the end is masked off entirely — its eight lanes share the predicate, so the reduction",
    );
    out.comment("inside the group never reads a lane the mask has turned off.");
    out.label(".Lgroup");
    for line in address_at("s22", values) {
        out.line(&line);
    }
    out.line(&format!("v_mov_b32 v{}, s22", reg::SCRATCH));
    out.line(&format!(
        "v_add_u32 v{0}, v{1}, v{0}",
        reg::SCRATCH,
        reg::POSITION_IN_RUN
    ));
    out.line(&format!("v_cmp_lt_u32 vcc_lo, v{}, s14", reg::SCRATCH));
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    loads(&mut out, 0, values);
    out.line("s_waitcnt vmcnt(0)");
    score(&mut out, 0, values);
    softmax_fold(
        &mut out,
        value_bank(0, values),
        &format!("v{}", reg::SCORE_SCALE),
        values,
    );
    out.line("s_mov_b32 exec_lo, s24");
    out.line("s_add_u32 s22, s22, s48");
    out.line("s_cmp_lt_u32 s22, s14");
    out.line("s_cbranch_scc1 .Lgroup");
    merge_and_publish(&mut out, Some("s36"), None);
    out.finish()
}
