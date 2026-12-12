// =============================================================================
// File: attention_decode.rs
// Description: The accepted gfx1201 decode attention: a wave answers four positions at once, eight of its lanes to a position and sixteen elements of the head to a lane. Nearly every line of its loop is one of two shapes repeated sixteen times, which is what this tool is for.
// Example: kernel-forge attention-decode backends/amd/asm/attention_decode_gfx1201_v3.s
// =============================================================================

use crate::asm::Source;

/// Waves in the workgroup. This is how much of one compute unit the kernel occupies, and the
/// runner declares its thread count and local memory from the same arithmetic.
///
/// **Thirty-two until 2026-08-28, and sixteen is faster at every context the gate measures.** A wave
/// folds one position at a time, so the count is the depth of the chain of dependent loads *and* the
/// local memory one workgroup holds; halving it halves the segment, which is what lets more of them
/// sit on a compute unit at once. Swept on `bielik-7b-Q4_K_M`, 128 tokens of continuation, two runs
/// of five repeats each and the runs within half a millisecond of each other:
///
/// | prompt | 32 waves | 16 waves | |
/// |---:|---:|---:|---:|
/// | 512 | 1 167.98 ms | 1 161.68 ms | **+0.54%** |
/// | 4 096 | 1 297.82 ms | 1 290.20 ms | **+0.59%** |
/// | 15 000 | 1 667.10 ms | 1 653.32 ms | **+0.83%** |
///
/// It grows with depth, which is the opposite of what a shorter dependent chain alone would predict
/// and is why the segment size is the likelier cause. Eight was not swept.
pub(crate) const WAVES: u32 = 16;
/// Groups of four positions in flight before any of them is folded. Two was measured against
/// three, which is `72.67 -> 72.37 t/s` over a response of four thousand and therefore not worth
/// the sixteen registers.
pub(super) const UNROLL: u32 = 2;
/// Where the key and value words of a turn land. They sit above everything the fold carries, and
/// in the fused variant they are also where the folded rotary and cache append keep their scratch,
/// which is dead by the time the loop starts.
pub(super) const BANK: u32 = 58;
/// The query, sixteen elements of the head a lane.
pub(super) const QUERY: u32 = 4;
/// **Query heads a wave answers at once, and positions it takes for each of them.** The wave's
/// thirty-two lanes are four groups of eight either way; what changes is what a group *is*.
///
/// With one head to a wave the four groups were four positions, and the four query heads that share
/// a key head were four workgroups asking for the same bytes. With two, the groups are two heads by
/// two positions: groups zero and two hold the same position of the two heads, so they issue the
/// same addresses and the coalescer merges them. **Half the requests over the same bytes**, and
/// measured on this stage the time follows the requests and not the bytes — a quarter of the
/// requests was worth a factor of `3.24` where an eighth of the bytes was worth `1.71`.
///
/// Nothing else moves: the same registers, the same arithmetic, the same wave count, the same slice
/// rule. The fold below does not know which of the two a group is.
pub(crate) const HEADS_PER_WAVE: u32 = 2;
pub const POSITIONS_PER_WAVE: u32 = 4 / HEADS_PER_WAVE;

/// Query heads of this model, which is also how the workgroup identifier is cut.
///
/// **The four query heads that share a key head are consecutive identifiers, deliberately.** They
/// read exactly the same lines of the cache, and whether that costs one read or four is decided by
/// whether they run at the same time — which is decided by how far apart their identifiers are. With
/// the head in the high bits they stood a slice apart and mostly missed each other: at a depth of
/// thirty-two thousand, where a layer's cache is a hundred and thirty megabytes and nothing holds it,
/// putting them side by side is `36.19 -> 41.40 t/s`, and at sixteen thousand `49.17 -> 53.61`. The
/// same reordering is worth nothing at short context, where the cache is small enough that the
/// redundancy is free — which is why measuring it there said it was not worth doing.
pub(crate) const HEADS: u32 = 32;
/// Workgroups the heads are cut into, one to each group of `HEADS_PER_WAVE`.
pub(super) const GROUPS: u32 = HEADS / HEADS_PER_WAVE;
/// **The heads one decode attention program answers and the rows it addresses them by**
/// (ADR-0049 slice S24-7b): the dense engine's whole model ([`WHOLE`]), or one card's share of its
/// heads on a tensor-parallel group ([`share`]). The workgroup identifier carries `groups` groups of
/// [`HEADS_PER_WAVE`] heads in its low bits, a power of two so the group is a mask and the rest a
/// shift; a share of three key heads answers six groups and its two padding groups retire at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DecodeGeometry {
    /// Groups the identifier is cut into: the heads' groups, padded to a power of two.
    pub groups: u32,
    /// Groups that answer a head; the rest retire before they touch anything.
    pub real_groups: u32,
    /// Elements one row of the query and of the answer spans: the heads side by side.
    pub query_row: u32,
    /// Elements one cache position (and one staged key or value row) spans: the key heads.
    pub kv_row: u32,
    /// **Query heads that read one key head**: four for the dense engine's model and its shares,
    /// one for the routed engine (OLMoE, ADR-0066 amendment of 2026-11-05). At four the two heads a
    /// wave answers share a key head, so both halves of the wave read the same bytes; at one each
    /// half reads its own head's key head, the lane's head added to the group's first.
    pub ratio: u32,
    /// **Whether the program folds the rotary and the cache append in**: the dense engine's fused
    /// program rotates its query and key by adjacent pairs and appends; the routed engine's reader
    /// does neither, because its query and key are normed over the whole vector and rotated by
    /// halves in dispatches of their own before the append (ADR-0066 §1), so it reads a cache that
    /// already holds its row and a query already rotated.
    pub folds: bool,
    /// What the cache the program reads holds.
    pub cache: Cache,
}

/// **What the cache holds**, which decides how a turn's words are loaded and folded, where the
/// folded append writes, and nothing else.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Cache {
    /// Half precision, both streams in one unit: a pair of halves a dword.
    Half,
    /// The dense engine's FP8 cache (`dense_fp8`, ADR-0050 amendment of 2026-11-27): E4M3 keys
    /// under a power-of-two scale a position and key head, plain E4M3 values, each stream in blocks
    /// of its own size.
    Fp8,
}

impl DecodeGeometry {
    /// The query heads the program answers.
    pub const fn heads(self) -> u32 {
        self.real_groups * HEADS_PER_WAVE
    }

    /// Whether this is the whole model's geometry, which every program before S24-7b was.
    pub const fn whole(self) -> bool {
        self.groups == WHOLE.groups && self.query_row == WHOLE.query_row
    }
}

/// The dense engine's whole model: thirty-two heads of a hundred and twenty-eight over eight key
/// heads, a query row of 4,096 and a cache row of 1,024.
pub(crate) const WHOLE: DecodeGeometry = DecodeGeometry {
    groups: GROUPS,
    real_groups: GROUPS,
    query_row: HEADS * 128,
    kv_row: 1024,
    ratio: 4,
    folds: true,
    cache: Cache::Half,
};

/// **The whole model's geometry over the FP8 cache**: the source the fused FP8 program is derived
/// from, never a program of its own (its cache addresses are the fused transformation's).
pub(crate) const WHOLE_FP8: DecodeGeometry = DecodeGeometry {
    cache: Cache::Fp8,
    ..WHOLE
};

/// **The routed engine's heads** (OLMoE, ADR-0066 amendment of 2026-11-05): sixteen query heads of a
/// hundred and twenty-eight over sixteen key heads, one query head a key head, a query and a cache
/// row of 2,048, no folded rotary or append.
pub(crate) const MHA128: DecodeGeometry = DecodeGeometry {
    groups: 8,
    real_groups: 8,
    query_row: 2048,
    kv_row: 2048,
    ratio: 1,
    folds: false,
    cache: Cache::Half,
};

/// **One card's share of the routed engine's heads on a tensor-parallel group** (OLMoE, the group's split cache):
/// [`MHA128`] at `key_heads` key heads, one query head each, compact. A wave answers two heads, so a share is an even
/// count of key heads.
pub(crate) const fn mha128_share(key_heads: u32) -> DecodeGeometry {
    let real_groups = key_heads / HEADS_PER_WAVE;
    DecodeGeometry {
        groups: real_groups.next_power_of_two(),
        real_groups,
        query_row: key_heads * 128,
        kv_row: key_heads * 128,
        ..MHA128
    }
}

/// **One card's share on a tensor-parallel group** (ADR-0049 slice S24-7b): `key_heads` key heads
/// of a hundred and twenty-eight and their four query heads each, compact.
pub(crate) const fn share(key_heads: u32) -> DecodeGeometry {
    let real_groups = key_heads * 4 / HEADS_PER_WAVE;
    DecodeGeometry {
        groups: real_groups.next_power_of_two(),
        real_groups,
        query_row: key_heads * 4 * 128,
        kv_row: key_heads * 128,
        ratio: 4,
        folds: true,
        cache: Cache::Half,
    }
}

/// **One card's share over the dense engine's FP8 cache** (ADR-0050 amendment of 2026-11-27, the
/// group's slice): [`share`]'s geometry, its cache row the share's own FP8 row.
pub(crate) const fn share_fp8(key_heads: u32) -> DecodeGeometry {
    DecodeGeometry {
        cache: Cache::Fp8,
        ..share(key_heads)
    }
}

/// **Where a program reads how many of a head's slices one workgroup walks**, as a shift: zero is
/// one slice a workgroup, which is what a dispatch that writes nothing there asks.
pub const WALK_WORD: u32 = 0x80;
/// The scalar a walk keeps a wave's lanes in while the merge narrows them.
pub(super) const WALK_EXEC: &str = "s82";
/// The registers the merging waves take that a walk reads again: the head and the query's
/// elements the merge folds rows through.
pub(super) const WALK_KEPT: [u32; 9] = [3, 8, 9, 10, 11, 16, 17, 18, 19];
/// Where they are kept meanwhile: a turn's words, dead once the positions are folded and not
/// among the ones the merge takes.
pub(super) const WALK_KEEP: u32 = 70;

/// The accumulator this lane carries for its group, the same sixteen elements.
pub(super) const ACC: u32 = 40;
pub(super) const MAX: u32 = 56;
pub(super) const SUM: u32 = 57;
/// The score, then the new maximum, the rescaling weight and this position's weight.
pub(super) const SCORE: u32 = 20;
/// Where a pair of eight-bit values is widened before it is accumulated. Free during the loop: the
/// query is four packed dwords and its scale one, and nothing else between them is live.
pub(super) const WIDENED: u32 = 10;
pub(super) const NEWMAX: u32 = 21;
pub(super) const ALPHA: u32 = 22;
pub(super) const WEIGHT: u32 = 23;

/// One turn of four positions folded into the running softmax, one position to each group of
/// eight lanes.
///
/// **What the value stream holds, which decides how a position is accumulated and nothing else.**
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Values {
    /// A pair of halves a dword, taken straight out of the register by the mixed-width multiply-add.
    Half,
    /// Four eight-bit floats a dword, widened two at a time by `v_cvt_pk_f32_fp8`. Half the bytes
    /// and eight instructions more a position: the widening has no mixed-width form to hide in.
    Fp8,
}

/// **The cache is read where it lies.** A key or value word is a pair of halves, and widening
/// each of the four to single precision before multiplying cost twelve instructions a position.
/// The mixed-width multiply-add takes a half straight out of the register, low or high, and does
/// the arithmetic in single precision — which is exactly what the conversion produced, because
/// every half has an exact single-precision value.
fn fold(out: &mut Source, bank: u32, cache: Cache) {
    if cache == Cache::Fp8 {
        return fold_fp8(out, bank);
    }
    let key = bank;
    let value = bank + 8;
    for element in 0..16 {
        let carry = if element == 0 {
            "0".to_string()
        } else {
            format!("v{SCORE}")
        };
        out.line(&format!(
            "v_fma_mix_f32 v{SCORE}, v{}, v{}, {carry} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
            QUERY + element,
            key + element / 2,
            element % 2
        ));
    }
    softmax_fold(out, value, "0x3db504f3", Values::Half);
}

/// **Everything a position costs once its score is in `v{SCORE}`**: the sum across the eight
/// lanes of a group, the scale the score carries, the running maximum and total, and the
/// weighted accumulation of the value row.
///
/// It is written once because it is the same for every key encoding: what a narrower cache
/// changes is how a lane arrives at its partial product, not what the softmax does with it.
/// `scale` is the constant the summed score is multiplied by — the inverse square root of the
/// head for a half-precision cache, and that same constant times the query's own scale where the
/// product was taken in integers.
pub(super) fn softmax_fold(out: &mut Source, value: u32, scale: &str, values: Values) {
    softmax_weight(out, scale, None);
    accumulate(out, value, values, WIDENED);
}

/// The first half of [`softmax_fold`]: the score summed over its group and scaled, the running
/// maximum and total, and the two weights the accumulation takes. `key_scale` is a register the
/// scaled score is multiplied by, where the keys were codes under a scale of their position's.
pub(super) fn softmax_weight(out: &mut Source, scale: &str, key_scale: Option<u32>) {
    // The score over the whole head, summed across the eight lanes of the group. A butterfly
    // leaves it in every lane, so nothing has to be broadcast: three instructions where a
    // thirty-two-lane reduction took six and carried each half-sum out through a scalar register.
    out.line("s_nop 1");
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
    ] {
        out.line(&format!(
            "v_add_f32 v{SCORE}, v{SCORE}, v{SCORE} {step} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.line(&format!("v_mul_f32 v{SCORE}, {scale}, v{SCORE}"));
    if let Some(key_scale) = key_scale {
        // a power of two, so the product is exact
        out.line(&format!("v_mul_f32 v{SCORE}, v{SCORE}, v{key_scale}"));
    }
    // the running maximum and total, which every lane of the group carries alike
    for line in [
        format!("v_max_f32 v{NEWMAX}, v{MAX}, v{SCORE}"),
        format!("v_sub_f32 v{ALPHA}, v{MAX}, v{NEWMAX}"),
        format!("v_mul_f32 v{ALPHA}, 0x3fb8aa3b, v{ALPHA}"),
        format!("v_exp_f32 v{ALPHA}, v{ALPHA}"),
        format!("v_sub_f32 v{WEIGHT}, v{SCORE}, v{NEWMAX}"),
        format!("v_mul_f32 v{WEIGHT}, 0x3fb8aa3b, v{WEIGHT}"),
        format!("v_exp_f32 v{WEIGHT}, v{WEIGHT}"),
        format!("v_mov_b32 v{MAX}, v{NEWMAX}"),
        format!("v_mul_f32 v{SUM}, v{SUM}, v{ALPHA}"),
        format!("v_add_f32 v{SUM}, v{SUM}, v{WEIGHT}"),
    ] {
        out.line(&line);
    }
}

/// The second half of [`softmax_fold`]: the value row into the accumulators under the two weights.
/// `widened` is the pair of registers a pair of eight-bit values is widened in.
pub(super) fn accumulate(out: &mut Source, value: u32, values: Values, widened: u32) {
    match values {
        Values::Half => {
            for element in 0..16 {
                let slot = ACC + element;
                out.line(&format!("v_mul_f32 v{slot}, v{slot}, v{ALPHA}"));
                out.line(&format!(
                    "v_fma_mix_f32 v{slot}, v{WEIGHT}, v{}, v{slot} op_sel:[0,{},0] op_sel_hi:[0,1,0]",
                    value + element / 2,
                    element % 2
                ));
            }
        }
        Values::Fp8 => {
            // Two elements at a time, because that is what one convert answers. Which two bytes of
            // the register each `op_sel` takes is `evidence/TF-P02-067/fp8-decode-differential.txt`,
            // exhaustive over every code the format names — a kernel that had the halves the wrong
            // way round would still produce a number for every element, in the wrong place.
            for pair in 0..8 {
                out.line(&format!(
                    "v_cvt_pk_f32_fp8 v[{widened}:{}], v{} op_sel:[{},0]",
                    widened + 1,
                    value + pair / 2,
                    pair % 2
                ));
                for half in 0..2 {
                    let slot = ACC + pair * 2 + half;
                    out.line(&format!("v_mul_f32 v{slot}, v{slot}, v{ALPHA}"));
                    out.line(&format!(
                        "v_fmac_f32 v{slot}, v{WEIGHT}, v{}",
                        widened + half
                    ));
                }
            }
        }
    }
}

/// **Where an FP8 turn keeps what is not its sixteen key and value dwords**: the key scale of the
/// lane's position, and the pair a pair of codes is widened in. A turn of the FP8 cache is four
/// dwords of key codes at the bank's foot and four of value codes at its middle, so half the bank
/// is free.
const FP8_KEY_SCALE: u32 = 4;
const FP8_WIDENED: u32 = 5;
/// The registers the fused transformation leaves an FP8 turn's key and scale addresses in; the
/// value address is the half-precision program's `v29`.
pub(super) const FP8_KEY_ADDRESS: u32 = 27;
pub(super) const FP8_SCALE_ADDRESS: u32 = 25;
/// Loads a turn of the FP8 cache issues, which is what a turn waits for.
const FP8_LOADS: u32 = 3;

/// **A turn over the FP8 cache.** The score is the half-precision fold's chain of fused
/// multiply-adds over the codes, widened a pair at a time, and the key's scale is taken once after
/// the sum: it is a power of two, so the result is the chain over the scaled keys bit for bit. The
/// values are widened the same way under the weights.
fn fold_fp8(out: &mut Source, bank: u32) {
    let widened = bank + FP8_WIDENED;
    for pair in 0..8 {
        out.line(&format!(
            "v_cvt_pk_f32_fp8 v[{widened}:{}], v{} op_sel:[{},0]",
            widened + 1,
            bank + pair / 2,
            pair % 2
        ));
        for half in 0..2 {
            let query = QUERY + pair * 2 + half;
            if pair == 0 && half == 0 {
                out.line(&format!("v_fma_f32 v{SCORE}, v{query}, v{widened}, 0"));
            } else {
                out.line(&format!(
                    "v_fmac_f32 v{SCORE}, v{query}, v{}",
                    widened + half
                ));
            }
        }
    }
    softmax_weight(out, "0x3db504f3", Some(bank + FP8_KEY_SCALE));
    accumulate(out, bank + 8, Values::Fp8, widened);
}

/// A turn's sixteen key codes, their scale and its sixteen value codes a lane, from the three
/// addresses the fused transformation rebuilds before every bank.
fn loads_fp8(out: &mut Source, bank: u32) {
    out.line(&format!(
        "global_load_dwordx4 v[{bank}:{}], v{FP8_KEY_ADDRESS}, s[8:9]",
        bank + 3
    ));
    out.line(&format!(
        "global_load_dword v{}, v{FP8_SCALE_ADDRESS}, s[8:9]",
        bank + FP8_KEY_SCALE
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v29, s[10:11]",
        bank + 8,
        bank + 11
    ));
    // the stride the fused transformation replaces with the next bank's own addresses
    out.line("v_add_u32 v29, s21, v29");
}

/// The four keys and four values of a turn, sixteen halves a lane in two loads each.
fn loads(out: &mut Source, bank: u32, cache: Cache) {
    if cache == Cache::Fp8 {
        return loads_fp8(out, bank);
    }
    out.line(&format!(
        "global_load_dwordx4 v[{bank}:{}], v29, s[8:9]",
        bank + 3
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v29, s[8:9] offset:16",
        bank + 4,
        bank + 7
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v29, s[10:11]",
        bank + 8,
        bank + 11
    ));
    out.line(&format!(
        "global_load_dwordx4 v[{}:{}], v29, s[10:11] offset:16",
        bank + 12,
        bank + 15
    ));
    out.line("v_add_u32 v29, s21, v29");
}

/// One step of the fold across the four groups of a wave, against the group `distance` lanes
/// away. The rule is the one the waves fold by and the slices fold by: a maximum, then a weighted
/// sum, which is associative, so which pairs meet first changes only the order of the roundings.
fn across_groups(out: &mut Source, distance: u32) {
    let exchange = |out: &mut Source, into: u32, from: u32| {
        if distance == 8 {
            out.line(&format!(
                "v_mov_b32 v{into}, v{from} row_ror:8 row_mask:0xf bank_mask:0xf"
            ));
        } else {
            // **The selectors are the whole instruction here.** This exchange has to be the
            // identity across the two halves of the wave, lane `i` reading lane `i^16`, which
            // holds the same sixteen elements for the group sixteen lanes away. Zero selectors —
            // which is what every other use of this instruction in the tree passes, and what is
            // harmless there because a full butterfly has already made all sixteen lanes agree —
            // make every lane read lane zero of the other half instead.
            out.line("s_nop 1");
            out.line(&format!("v_permlanex16_b32 v{into}, v{from}, s60, s61"));
        }
    };
    exchange(out, 24, MAX);
    out.line(&format!("v_max_f32 v25, v{MAX}, v24"));
    // **A group can be empty**, and then it holds the maximum this fold starts from; subtracting
    // that from itself is a NaN rather than a very small number, and one NaN poisons the head.
    // Clamping leaves every real maximum untouched and turns an empty group's weight into zero.
    out.line("v_max_f32 v25, v25, 0xff7fffff");
    for line in [
        format!("v_sub_f32 v{ALPHA}, v{MAX}, v25"),
        format!("v_mul_f32 v{ALPHA}, 0x3fb8aa3b, v{ALPHA}"),
        format!("v_exp_f32 v{ALPHA}, v{ALPHA}"),
        format!("v_sub_f32 v{WEIGHT}, v24, v25"),
        format!("v_mul_f32 v{WEIGHT}, 0x3fb8aa3b, v{WEIGHT}"),
        format!("v_exp_f32 v{WEIGHT}, v{WEIGHT}"),
        format!("v_mov_b32 v{MAX}, v25"),
    ] {
        out.line(&line);
    }
    exchange(out, 26, SUM);
    out.line(&format!("v_mul_f32 v{SUM}, v{SUM}, v{ALPHA}"));
    out.line(&format!("v_fmac_f32 v{SUM}, v26, v{WEIGHT}"));
    for element in 0..16 {
        let slot = ACC + element;
        exchange(out, 27, slot);
        out.line(&format!("v_mul_f32 v{slot}, v{slot}, v{ALPHA}"));
        out.line(&format!("v_fmac_f32 v{slot}, v27, v{WEIGHT}"));
    }
}

pub fn write() -> String {
    write_at(WHOLE)
}

/// **The same program at a share's geometry** (ADR-0049 slice S24-7b): the source the fused share
/// program is derived from. It is not a program of its own: the fused transformation drops the
/// position terms this one still carries at the whole model's row.
pub(crate) fn write_at(geometry: DecodeGeometry) -> String {
    let DecodeGeometry {
        groups,
        real_groups,
        kv_row,
        ratio,
        ..
    } = geometry;
    assert!(
        ratio == 4 || ratio == 1,
        "a wave's two heads share a key head or read one each"
    );
    let mut out = Source::new(
        "attention_decode_gfx1201_v3.s",
        "Accepted gfx1201 grouped-query decode attention. A wave answers four positions at once, eight of its lanes to a position, and quantizes its own output to Q8_1 so the projection that consumes it needs no separate dispatch.",
    );
    out.comment(
        "**The shape of the workgroup, in one place.** Thirty-two waves, and a wave takes four",
    );
    out.comment(
        "positions of the cache at a time rather than one: its lanes are four groups of eight,",
    );
    out.comment(
        "each group answering its own position and holding sixteen elements of the head a lane.",
    );
    out.line("//");
    out.comment("**This is what the stage costs, and the cost is instruction count.** Measured by");
    out.comment(
        "removal, one instruction in the position fold is worth about `37 us` a token over a",
    );
    out.comment(
        "response of four thousand. One position to a wave paid two things per position that this",
    );
    out.comment(
        "shape pays once per four: a reduction across all thirty-two lanes, and the softmax",
    );
    out.comment(
        "bookkeeping, which every lane computes redundantly because the whole wave shares one",
    );
    out.comment(
        "position. Eight lanes to a position makes the reduction three instructions instead of",
    );
    out.comment("six, and divides the bookkeeping by four.");
    out.line("//");
    out.comment(
        "**It is not the same arithmetic to the last bit.** The dot product is summed over a",
    );
    out.comment(
        "different tree — sixteen elements in a lane and then eight lanes, where it was four and",
    );
    out.comment(
        "then thirty-two — so the roundings differ. Nothing else about the answer changes.",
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
    out.raw("");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[12:13], s[0:1], 0x20");
    out.line("s_load_dword s14, s[0:1], 0x30");
    out.line("s_load_dword s18, s[0:1], 0x34");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x38");
    out.comment(
        "the slices one head is cut into, as a shift and a mask, then where the slices leave their",
    );
    out.comment("maxima and totals and where they announce themselves");
    out.line("s_load_dwordx2 s[40:41], s[0:1], 0x68");
    out.line("s_load_dwordx4 s[44:47], s[0:1], 0x70");
    out.comment(
        "**How many of a head's slices one workgroup walks, as a shift** (the word at 0x80; zero is",
    );
    out.comment(
        "one slice a workgroup). A slice is folded the same way whichever workgroup walks it, so the",
    );
    out.comment(
        "answer's bits follow the slices alone and the grid is free to follow the pass: `s79` and",
    );
    out.comment(
        "`s80` cut the identifier by the workgroups, `s81` is the stride between one workgroup's",
    );
    out.comment("slices.");
    out.line(&format!("s_load_dword s78, s[0:1], {WALK_WORD:#x}"));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_sub_u32 s79, s40, s78");
    out.line("s_lshr_b32 s80, s41, s78");
    out.line("s_add_u32 s81, s80, 1");
    out.line("v_mov_b32 v3, ttmp9");
    out.comment(
        "The identifier carries the group of heads in its low bits, then the slice, then the",
    );
    out.comment(
        "sequence. A group is the heads one workgroup answers, and they share a key head, so its",
    );
    out.comment("cache is read once for all of them rather than once for each.");
    out.line(&format!(
        "v_lshrrev_b32 v34, {}, v3",
        groups.trailing_zeros()
    ));
    out.line("v_and_b32 v33, s80, v34");
    out.line("v_readfirstlane_b32 s39, v33");
    out.line("v_lshrrev_b32 v67, s79, v34");
    out.comment(
        "`v3` carries the group's **first** head from here on, not the group: everything below it —",
    );
    out.comment(
        "the key head, the query address, the row a slice publishes — is written against a head, and",
    );
    out.comment("the group's other heads are that one plus the wave's half.");
    out.line(&format!("v_and_b32 v3, {}, v3", groups - 1));
    if real_groups < groups {
        out.comment("a padding group of a share whose groups are no power of two answers nothing");
        out.line(&format!("v_cmp_gt_u32 vcc_lo, {real_groups}, v3"));
        out.line("s_cbranch_vccz .Lidle");
    }
    out.line(&format!(
        "v_lshlrev_b32 v3, {}, v3",
        HEADS_PER_WAVE.trailing_zeros()
    ));
    out.line("v_and_b32 v1, 31, v0");
    out.line("v_lshrrev_b32 v2, 5, v0");
    out.line("v_readfirstlane_b32 s20, v2");
    out.line("v_lshlrev_b32 v37, 7, v3");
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
    out.comment(
        "Where this wave reads the cache. A lane holds sixteen elements of the head, so the",
    );
    out.comment(
        "eight lanes of a group cover it — and the key head comes from the group of heads rather",
    );
    out.comment(
        "than from one of them, so the two halves of the wave read the same bytes at the same",
    );
    out.comment("address and the coalescer merges them into one request.");
    if ratio == 1 {
        out.comment(
            "one query head a key head: each half of the wave reads its own head's key head",
        );
        out.line("v_lshrrev_b32 v33, 4, v1");
        out.line("v_add_u32 v33, v3, v33");
    } else {
        out.line("v_lshrrev_b32 v33, 2, v3");
    }
    out.line("v_lshlrev_b32 v33, 7, v33");
    out.line("v_mov_b32 v34, s18");
    out.line("v_lshlrev_b32 v34, 24, v34");
    out.line("v_add_u32 v33, v33, v34");
    out.line(&format!(
        "v_lshlrev_b32 v34, {}, v2",
        10 + POSITIONS_PER_WAVE.trailing_zeros()
    ));
    out.line("v_add_u32 v33, v33, v34");
    out.line(&format!(
        "s_lshl_b32 s51, s39, LOGWAVES+{}",
        10 + POSITIONS_PER_WAVE.trailing_zeros()
    ));
    out.line("v_add_u32 v33, s51, v33");
    out.comment("which position of this wave's run the lane's group answers");
    out.line("v_lshrrev_b32 v31, 3, v1");
    out.line(&format!("v_and_b32 v31, {}, v31", POSITIONS_PER_WAVE - 1));
    out.vector_times("v34", "v31", kv_row as usize);
    out.line("v_add_u32 v33, v33, v34");
    out.line("v_and_b32 v30, 7, v1");
    out.line("v_lshlrev_b32 v34, 4, v30");
    out.line("v_add_u32 v33, v33, v34");
    out.line("v_lshlrev_b32 v29, 1, v33");
    out.line("s_waitcnt vmcnt(0)");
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
    out.line("v_lshlrev_b32 v23, 6, v30");
    out.line("v_add_u32 v22, v22, v23");
    out.line("ds_load_b128 v[4:7], v22");
    out.line("ds_load_b128 v[8:11], v22 offset:16");
    out.line("ds_load_b128 v[12:15], v22 offset:32");
    out.line("ds_load_b128 v[16:19], v22 offset:48");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "one slice of the head from here to its publication; a walk comes back for the next",
    );
    out.label(".Lslice");
    out.line("v_mov_b32 v56, 0xff800000");
    out.line("v_mov_b32 v57, 0");
    for element in 0..16 {
        out.line(&format!("v_mov_b32 v{}, 0", ACC + element));
    }
    out.line(&format!(
        "s_mov_b32 s21, WAVES*{}",
        2048 * POSITIONS_PER_WAVE
    ));
    out.line("s_lshl_b32 s21, s21, s40");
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
    let per_turn = if geometry.cache == Cache::Fp8 {
        FP8_LOADS
    } else {
        4
    };
    for turn in 0..UNROLL {
        loads(&mut out, BANK + turn * 16, geometry.cache);
    }
    // **A turn waits for its own loads and not for the turn behind it.** Both turns are issued
    // before either is waited on, which is what the unroll is for, and then the first fold starts
    // as soon as its four loads have landed rather than when all eight have. The last turn still
    // drains everything, so the loop repeats against a clean count.
    for turn in 0..UNROLL {
        out.line(&format!(
            "s_waitcnt vmcnt({})",
            (UNROLL - 1 - turn) * per_turn
        ));
        fold(&mut out, BANK + turn * 16, geometry.cache);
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
    out.line("v_mov_b32 v24, s22");
    out.line("v_add_u32 v24, v31, v24");
    out.line("v_cmp_lt_u32 vcc_lo, v24, s14");
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    loads(&mut out, BANK, geometry.cache);
    out.line("s_waitcnt vmcnt(0)");
    fold(&mut out, BANK, geometry.cache);
    out.line("s_mov_b32 exec_lo, s24");
    out.line("s_add_u32 s22, s22, s48");
    out.line("s_cmp_lt_u32 s22, s14");
    out.line("s_cbranch_scc1 .Lgroup");
    // the next slice of a walk reads `s81` slices further on: the address moves by that many runs
    let next_slice = [
        format!(
            "s_lshl_b32 s51, s81, LOGWAVES+{}",
            10 + POSITIONS_PER_WAVE.trailing_zeros()
        ),
        "v_add_u32 v33, s51, v33".to_owned(),
        "v_lshlrev_b32 v29, 1, v33".to_owned(),
    ];
    merge_and_publish(&mut out, None, Some(&next_slice));
    if real_groups < groups {
        out.label(".Lidle");
        out.line("s_endpgm");
    }
    out.finish()
}

/// **What every wave does once its own run of positions is folded**: the four groups of a wave
/// merged in registers, the waves merged through local memory, and the slices of a head merged
/// across workgroups by the one that finds itself last.
///
/// None of it touches the cache, so it is the same program whatever the cache holds, and a
/// variant that reads a narrower one shares this rather than copying it.
///
/// **`walk`** is the program's side of a walk (the word at [`WALK_WORD`]): the lines that move its
/// cache address on to the workgroup's next slice. A program that passes them is re-entered at
/// its own `.Lslice` for every further slice the workgroup walks, each slice folded, published
/// and announced exactly as a workgroup of its own folds it; `None` is the program that answers
/// one slice a workgroup and is written as it always was.
pub(super) fn merge_and_publish(
    out: &mut Source,
    batch_rows: Option<&str>,
    walk: Option<&[String]>,
) {
    let (stands_aside, announced) = if walk.is_some() {
        (".Lnext", ".Lheld")
    } else {
        (".Ldone", ".Ldone")
    };
    out.label(".Lmerge");
    out.comment(
        "**The four groups of a wave are folded in registers before local memory sees them.**",
    );
    out.comment(
        "Each holds its own maximum, total and row over the positions it answered. Doing it here",
    );
    out.comment(
        "rather than through local memory keeps the slot count at one a wave, which is what the",
    );
    out.comment("merge below and the size the host declares are both written for.");
    out.line("s_mov_b32 s60, 0x76543210");
    out.line("s_mov_b32 s61, 0xfedcba98");
    // The wave folds only as far as its own head reaches: with two heads to a wave the halves are
    // two different answers and folding across them would add one head into the other.
    for distance in [8, 16]
        .into_iter()
        .take(POSITIONS_PER_WAVE.trailing_zeros() as usize)
    {
        across_groups(out, distance);
    }
    out.comment(
        "the first eight lanes of each half now hold that half's whole row, sixteen elements each,",
    );
    out.comment("and write it in the element order the merge below reads");
    out.line(&format!(
        "v_lshrrev_b32 v36, {}, v1",
        (32 / HEADS_PER_WAVE).trailing_zeros()
    ));
    out.line(&format!(
        "v_lshlrev_b32 v35, {}, v2",
        (512 * HEADS_PER_WAVE).trailing_zeros()
    ));
    out.line("v_lshlrev_b32 v27, 9, v36");
    out.line("v_add_u32 v35, v35, v27");
    out.line("v_lshlrev_b32 v27, 6, v30");
    out.line("v_add_u32 v35, v35, v27");
    out.line(&format!("v_and_b32 v27, {}, v1", 32 / HEADS_PER_WAVE - 1));
    out.line("v_cmp_gt_u32 vcc_lo, 8, v27");
    out.line("s_mov_b32 s24, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    for quarter in 0..4 {
        let slot = ACC + quarter * 4;
        let suffix = if quarter == 0 {
            String::new()
        } else {
            format!(" offset:{}", quarter * 16)
        };
        out.line(&format!(
            "ds_store_b128 v35, v[{slot}:{}]{suffix}",
            slot + 3
        ));
    }
    out.line("s_mov_b32 exec_lo, s24");
    out.comment("a slot a head a wave, so the merge below can read one head's rows with a stride");
    out.line(&format!(
        "v_lshlrev_b32 v28, {}, v2",
        HEADS_PER_WAVE.trailing_zeros()
    ));
    out.line("v_add_u32 v28, v28, v36");
    out.line("v_lshlrev_b32 v28, 2, v28");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v27");
    out.line("s_and_saveexec_b32 s24, vcc_lo");
    out.line(&format!("ds_store_b32 v28, v{MAX} offset:MAXOFF"));
    out.line(&format!("ds_store_b32 v28, v{SUM} offset:SUMOFF"));
    out.line("s_mov_b32 exec_lo, s24");
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    out.comment(
        "**One wave a head from here on.** The merge below is the same work for every wave that",
    );
    out.comment(
        "runs it, so having thirty-two waves compute it and one publish was a redundancy the single",
    );
    out.comment(
        "head could afford. With a head to each of the first waves it is not a redundancy any more:",
    );
    out.comment("wave zero answers the group's first head and wave one its second.");
    out.line(&format!("v_cmp_gt_u32 vcc_lo, {HEADS_PER_WAVE}, v2"));
    if walk.is_some() {
        out.line(&format!("s_mov_b32 {WALK_EXEC}, exec_lo"));
    }
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line(&format!("s_cbranch_execz {stands_aside}"));
    if walk.is_some() {
        out.comment(
            "the merge below takes the head and half the query's registers: a walk needs them again",
        );
        for (kept, register) in WALK_KEPT.iter().enumerate() {
            out.line(&format!(
                "v_mov_b32 v{}, v{register}",
                WALK_KEEP + kept as u32
            ));
        }
    }
    out.comment("this wave's head of the group, and where its own row and totals sit");
    out.line("v_add_u32 v3, v2, v3");
    out.line("v_lshlrev_b32 v37, 7, v3");
    // **The head index is built twice, and a batched dispatch shifts both.** This is the row the
    // merge publishes; the other is the query the loop reads.
    if let Some(rows) = batch_rows {
        out.line(&format!("v_add_u32 v37, {rows}, v37"));
    }
    out.line("v_lshlrev_b32 v34, 2, v1");
    out.line("v_add_u32 v37, v37, v34");
    out.line("v_lshlrev_b32 v28, 2, v2");
    out.comment(
        "**The waves fold one after another rather than through a tree.** A tree needs a register",
    );
    out.comment(
        "per wave, which compiles the wave count into the register allocation — and raising that",
    );
    out.comment("count is the whole point of naming it. This costs twelve registers at any width.");
    out.line("v_mov_b32 v56, 0xff800000");
    out.line(".set i, 0");
    out.line(".rept WAVES");
    out.line(&format!(
        "ds_load_b32 v40, v28 offset:MAXOFF+{}*i",
        4 * HEADS_PER_WAVE
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_max_f32 v56, v56, v40");
    out.line(".set i, i+1");
    out.line(".endr");
    out.comment(
        "**A slice of the cache can be empty**, and then every wave of it holds the maximum this",
    );
    out.comment("fold starts from. Subtracting that from itself is not a very small number, it is a NaN, and");
    out.comment(
        "one NaN reaching a total poisons the whole head. Clamping to the largest finite magnitude",
    );
    out.comment("leaves any real maximum untouched and turns an empty slice's weight into zero.");
    out.line("v_max_f32 v56, v56, 0xff7fffff");
    out.line("v_mov_b32 v60, 0");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v9, 0");
    out.line("v_mov_b32 v10, 0");
    out.line("v_mov_b32 v11, 0");
    out.line("v_lshlrev_b32 v35, 4, v1");
    out.line("v_lshlrev_b32 v34, 9, v2");
    out.line("v_add_u32 v35, v35, v34");
    out.line(".set i, 0");
    out.line(".rept WAVES");
    out.line(&format!(
        "ds_load_b32 v40, v28 offset:MAXOFF+{}*i",
        4 * HEADS_PER_WAVE
    ));
    out.line(&format!(
        "ds_load_b32 v48, v28 offset:SUMOFF+{}*i",
        4 * HEADS_PER_WAVE
    ));
    out.line(&format!(
        "ds_load_b128 v[16:19], v35 offset:{}*i",
        512 * HEADS_PER_WAVE
    ));
    out.line("s_waitcnt lgkmcnt(0)");
    out.line("v_sub_f32 v41, v40, v56");
    out.line("v_mul_f32 v41, 0x3fb8aa3b, v41");
    out.line("v_exp_f32 v41, v41");
    out.line("s_nop 1");
    out.line("v_fmac_f32 v60, v48, v41");
    out.line("v_fmac_f32 v8, v16, v41");
    out.line("v_fmac_f32 v9, v17, v41");
    out.line("v_fmac_f32 v10, v18, v41");
    out.line("v_fmac_f32 v11, v19, v41");
    out.line(".set i, i+1");
    out.line(".endr");
    out.comment(
        "**The slices of one head are folded across workgroups, not only across waves.** A",
    );
    out.comment(
        "workgroup lives on one compute unit and this model has thirty-two heads on a board of",
    );
    out.comment("sixty-four, so cutting a head into slices is the only way the second half of the card sees");
    out.comment("this work at all. Each slice publishes the row it accumulated together with its maximum and");
    out.comment("its total; the slice that finds itself last folds them and writes the answer. Nobody waits");
    out.comment(
        "on anybody, so a head with more slices than the board holds at once cannot deadlock.",
    );
    out.line("//");
    out.comment("The fold is the same rule as the one across waves above — a maximum, then a weighted sum —");
    out.comment(
        "and it is associative, so cutting a head differently changes only the order of the",
    );
    out.comment("roundings.");
    out.line("s_cmp_eq_u32 s41, 0");
    out.line("s_cbranch_scc1 .Lwhole");
    out.line("v_readfirstlane_b32 s52, v3");
    out.line("s_lshl_b32 s53, s52, s40");
    out.line("s_add_u32 s54, s53, s39");
    out.line("s_add_u32 s58, s41, 1");
    out.line("v_lshlrev_b32 v68, 4, v1");
    out.comment("this slice's maximum and total");
    out.line("s_lshl_b32 s55, s54, 4");
    out.line("v_mov_b32 v63, s55");
    out.line("v_mov_b32 v57, v60");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dwordx2 v63, v[56:57], s[44:45] scope:SCOPE_DEV");
    out.line("s_mov_b32 exec_lo, s56");
    out.comment("and the row it accumulated, four elements a lane");
    out.line("s_lshl_b32 s55, s54, 9");
    out.line("v_mov_b32 v67, s55");
    out.line("v_add_u32 v67, v68, v67");
    out.line("global_store_dwordx4 v67, v[8:11], s[12:13] scope:SCOPE_DEV");
    // **The store has to be visible before the announcement, and on this target that is a different
    // counter.** `vmcnt` covered loads and stores together on the previous architecture; here it is
    // split into a load counter and a store counter, and the legacy encoding this tree writes is
    // documented as undefined on `gfx12`. Waiting on the store counter is what actually orders the
    // row this slice published ahead of the atomic that tells another workgroup to read it.
    out.line("s_wait_storecnt 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("announce the slice");
    out.line("v_mov_b32 v64, s52");
    out.line("v_lshlrev_b32 v64, 2, v64");
    out.line("v_mov_b32 v65, 1");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_atomic_add_u32 v66, v64, v65, s[46:47] th:TH_ATOMIC_RETURN scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s56");
    out.line("v_readfirstlane_b32 s57, v66");
    out.line("s_add_u32 s57, s57, 1");
    out.line("s_cmp_lg_u32 s57, s58");
    out.line(&format!("s_cbranch_scc1 {announced}"));
    out.comment("the last slice folds every slice of this head");
    out.line("s_lshl_b32 s59, s53, 4");
    out.line("s_lshl_b32 s61, s53, 9");
    out.line("v_mov_b32 v56, 0xff800000");
    out.line("v_mov_b32 v63, s59");
    out.line("s_mov_b32 s60, 0");
    out.label(".Lslicemax");
    out.line("global_load_dwordx2 v[58:59], v63, s[44:45] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_max_f32 v56, v56, v58");
    out.line("v_add_u32 v63, 16, v63");
    out.line("s_add_u32 s60, s60, 1");
    out.line("s_cmp_lt_u32 s60, s58");
    out.line("s_cbranch_scc1 .Lslicemax");
    out.line("v_max_f32 v56, v56, 0xff7fffff");
    out.line("v_mov_b32 v60, 0");
    out.line("v_mov_b32 v8, 0");
    out.line("v_mov_b32 v9, 0");
    out.line("v_mov_b32 v10, 0");
    out.line("v_mov_b32 v11, 0");
    out.line("v_mov_b32 v63, s59");
    out.line("v_mov_b32 v67, s61");
    out.line("v_add_u32 v67, v68, v67");
    out.line("s_mov_b32 s60, 0");
    out.label(".Lslicefold");
    out.line("global_load_dwordx2 v[58:59], v63, s[44:45] scope:SCOPE_DEV");
    out.line("global_load_dwordx4 v[16:19], v67, s[12:13] scope:SCOPE_DEV");
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_sub_f32 v41, v58, v56");
    out.line("v_mul_f32 v41, 0x3fb8aa3b, v41");
    out.line("v_exp_f32 v41, v41");
    out.line("s_nop 1");
    out.line("v_fmac_f32 v60, v59, v41");
    out.line("v_fmac_f32 v8, v16, v41");
    out.line("v_fmac_f32 v9, v17, v41");
    out.line("v_fmac_f32 v10, v18, v41");
    out.line("v_fmac_f32 v11, v19, v41");
    out.line("v_add_u32 v63, 16, v63");
    out.line("v_add_u32 v67, 512, v67");
    out.line("s_add_u32 s60, s60, 1");
    out.line("s_cmp_lt_u32 s60, s58");
    out.line("s_cbranch_scc1 .Lslicefold");
    out.comment(
        "the counter goes back to zero for the next step: every other slice of this head has",
    );
    out.comment("already passed it, so there is nobody left to race with");
    out.line("v_mov_b32 v65, 0");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v1");
    out.line("s_mov_b32 s56, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_dword v64, v65, s[46:47] scope:SCOPE_DEV");
    // **The store has to be visible before the announcement, and on this target that is a different
    // counter.** `vmcnt` covered loads and stores together on the previous architecture; here it is
    // split into a load counter and a store counter, and the legacy encoding this tree writes is
    // documented as undefined on `gfx12`. Waiting on the store counter is what actually orders the
    // row this slice published ahead of the atomic that tells another workgroup to read it.
    out.line("s_wait_storecnt 0x0");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s56");
    out.label(".Lwhole");
    out.line("v_rcp_f32 v60, v60");
    out.line("v_mov_b32 v61, 0");
    out.line("v_mov_b32 v62, 0");
    out.line("v_mul_f32 v8, v8, v60");
    out.line("v_mul_f32 v9, v9, v60");
    out.line("v_mul_f32 v10, v10, v60");
    out.line("v_mul_f32 v11, v11, v60");
    out.line("v_lshlrev_b32 v39, 2, v37");
    out.comment(
        "every wave that got this far owns a head of its own, so none of them stands aside",
    );
    out.line("s_mov_b32 s25, exec_lo");
    out.line("global_store_dwordx4 v39, v[8:11], s[4:5]");
    out.line("s_cmp_lg_u64 s[16:17], 0");
    out.line("s_cbranch_scc0 .Ldone");
    out.line("v_and_b32 v20, 0x7fffffff, v8");
    out.line("v_and_b32 v21, 0x7fffffff, v9");
    out.line("v_and_b32 v22, 0x7fffffff, v10");
    out.line("v_and_b32 v23, 0x7fffffff, v11");
    out.line("v_max_f32 v20, v20, v21");
    out.line("v_max_f32 v22, v22, v23");
    out.line("v_max_f32 v20, v20, v22");
    out.line("s_nop 3");
    out.line("v_max_f32 v20, v20, v20 row_shr:1 bound_ctrl:0");
    out.line("v_max_f32 v20, v20, v20 row_shr:2 bound_ctrl:0");
    out.line("v_max_f32 v20, v20, v20 row_shr:4 bound_ctrl:0");
    out.line("s_nop 3");
    out.line("v_readlane_b32 s26, v20, 7");
    out.line("v_readlane_b32 s27, v20, 15");
    out.line("v_readlane_b32 s28, v20, 23");
    out.line("v_readlane_b32 s29, v20, 31");
    out.line("v_lshrrev_b32 v35, 3, v1");
    out.line("v_mov_b32 v20, s26");
    out.line("v_mov_b32 v21, s27");
    out.line("v_cmp_le_u32_e32 vcc_lo, 1, v35");
    out.line("v_cndmask_b32_e32 v20, v20, v21, vcc_lo");
    out.line("v_mov_b32 v21, s28");
    out.line("v_cmp_le_u32_e32 vcc_lo, 2, v35");
    out.line("v_cndmask_b32_e32 v20, v20, v21, vcc_lo");
    out.line("v_mov_b32 v21, s29");
    out.line("v_cmp_le_u32_e32 vcc_lo, 3, v35");
    out.line("v_cndmask_b32_e32 v20, v20, v21, vcc_lo");
    out.line("v_mov_b32 v21, 0x42fe0000");
    out.line("div_f32 v24, v20, v21, v30, v31, v32, v33, v34");
    out.line("v_mov_b32 v21, 0x3f800000");
    out.line("div_f32 v25, v21, v24, v30, v31, v32, v33, v34");
    out.line("v_cmp_neq_f32_e32 vcc_lo, 0, v24");
    out.line("v_cndmask_b32_e32 v25, 0, v25, vcc_lo");
    out.line("v_mul_f32 v26, v8, v25");
    out.line("v_mul_f32 v27, v9, v25");
    out.line("v_mul_f32 v28, v10, v25");
    out.line("v_mul_f32 v29, v11, v25");
    out.line("v_rndne_f32 v26, v26");
    out.line("v_rndne_f32 v27, v27");
    out.line("v_rndne_f32 v28, v28");
    out.line("v_rndne_f32 v29, v29");
    out.line("v_cvt_i32_f32 v26, v26");
    out.line("v_cvt_i32_f32 v27, v27");
    out.line("v_cvt_i32_f32 v28, v28");
    out.line("v_cvt_i32_f32 v29, v29");
    out.line("v_and_b32 v26, 0xff, v26");
    out.line("v_and_b32 v27, 0xff, v27");
    out.line("v_and_b32 v28, 0xff, v28");
    out.line("v_and_b32 v29, 0xff, v29");
    out.line("v_lshl_or_b32 v26, v27, 8, v26");
    out.line("v_lshl_or_b32 v26, v28, 16, v26");
    out.line("v_lshl_or_b32 v26, v29, 24, v26");
    out.line("v_lshlrev_b32 v30, 2, v3");
    out.line("v_add_u32 v30, v30, v35");
    out.line("v_mul_u32_u24 v31, 36, v30");
    out.line("v_and_b32 v32, 7, v1");
    out.line("v_lshlrev_b32 v32, 2, v32");
    out.line("v_add_u32 v33, v31, v32");
    out.line("global_store_dword v33, v26, s[16:17] offset:4");
    out.line("v_cmp_eq_u32_e32 vcc_lo, 0, v32");
    out.line("s_and_saveexec_b32 s30, vcc_lo");
    out.line("global_store_dword v31, v24, s[16:17]");
    out.line("s_mov_b32 exec_lo, s30");
    out.label(".Ldone");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_mov_b32 exec_lo, s25");
    out.line("s_endpgm");
    let Some(next_slice) = walk else {
        return;
    };
    out.comment(
        "**A walk.** A wave that merged gets its registers back; every wave then takes the",
    );
    out.comment(
        "workgroup's next slice, or ends where there is none. The second barrier keeps a wave from",
    );
    out.comment(
        "writing the next slice's rows into local memory while the merging waves still read this",
    );
    out.comment(
        "slice's (held before the next slice's rows instead, so the others work through the",
    );
    out.comment(
        "publication, it measured the same). The slice that announces last is some workgroup's",
    );
    out.comment("last, so the fold above never comes back here.");
    out.label(".Lheld");
    for (kept, register) in WALK_KEPT.iter().enumerate() {
        out.line(&format!(
            "v_mov_b32 v{register}, v{}",
            WALK_KEEP + kept as u32
        ));
    }
    out.label(".Lnext");
    out.line(&format!("s_mov_b32 exec_lo, {WALK_EXEC}"));
    out.line("s_add_u32 s39, s39, s81");
    out.line("s_cmp_gt_u32 s39, s41");
    out.line("s_cbranch_scc1 .Lwalked");
    out.line("s_barrier_signal -1");
    out.line("s_barrier_wait -1");
    for line in next_slice {
        out.line(line);
    }
    out.line("s_branch .Lslice");
    out.label(".Lwalked");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
}
