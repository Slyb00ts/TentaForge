// =============================================================================
// File: rotary_half.rs
// Description: The rotation a stored key/value span needs to move to another position: the same interleaved rotary as the prefill's, but over the half-precision cache the card actually holds rather than over the single-precision projection output.
// Example: kernel-forge rotary-half backends/amd/asm/rotary_half_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Threads of a workgroup. One thread owns one pair, so a workgroup turns 256 pairs.
pub const THREADS: usize = 256;

/// Coefficient pairs one head holds, which is the width of one table row.
///
/// The kernel forms the coefficient index as `(lane >> shift) << 6 | lane & 63`, so this is a
/// literal `6` and a literal `63` below and a change here is a change to both.
pub const PAIRS_PER_HEAD: usize = 64;

/// **In-place interleaved rotary over a half-precision key cache.**
///
/// **Why this exists beside `rotary_batched`, which already rotates.** That kernel runs in the
/// prefill, between the projection and the cache append, and its operand is single precision: it
/// reads a `dwordx2` per pair, which is two `f32`. The cache the append leaves behind is `f16`, at
/// half the stride. Pointing the single-precision kernel at it reads two pairs' worth of bytes as
/// one pair and writes twice the span — measured as `outside_moved=1949754` in `span-graft`, on a
/// graft that had already been proved to place its bytes exactly. So a span that moves position is
/// rotated by this kernel and not by that one.
///
/// The rotation itself is the same arithmetic in the same order, and deliberately not a fused
/// multiply-add: the frozen contract compares against that exact rounding.
///
/// The angle comes from the table the caller points at, and `shift` decides whether the table is
/// walked or read once. A shift wide enough to leave a zero token index makes every token read the
/// same row, which is what moving a whole span by one distance is. `NativePrefillEngine`'s `Angles`
/// is that choice.
pub fn write() -> String {
    let mut out = Source::new(
        "rotary_half_gfx1201_v1.s",
        "Project-owned gfx1201 in-place interleaved rotary over a half-precision key cache. One thread owns one pair; the head-relative coefficient index falls out of the flat identifier, and the token index the shift leaves decides whether the table is walked or read once.",
    );
    out.comment("s[4:5] destination, s[6:7] source, s[8:9] cosine, s[10:11] sine, s12 token shift");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the pair this thread owns, flat across the whole span");
    out.line(&format!(
        "v_lshl_add_u32 v1, ttmp9, {}, v0",
        THREADS.trailing_zeros()
    ));
    out.comment("a pair is two halves, so four bytes");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.comment("coefficient index: the token the shift leaves, then the pair inside its head");
    out.line("v_lshrrev_b32 v3, s12, v1");
    out.line(&format!(
        "v_lshlrev_b32 v3, {}, v3",
        PAIRS_PER_HEAD.trailing_zeros()
    ));
    out.line(&format!("v_and_b32 v4, {}, v1", PAIRS_PER_HEAD - 1));
    out.line("v_add_u32 v3, v4, v3");
    out.line("v_lshlrev_b32 v3, 2, v3");
    out.line("global_load_dword v5, v2, s[6:7]");
    out.line("global_load_dword v6, v3, s[8:9]");
    out.line("global_load_dword v7, v3, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the pair widened, rotated in single precision, and narrowed back");
    out.line("v_cvt_f32_f16 v8, v5");
    out.line("v_lshrrev_b32 v9, 16, v5");
    out.line("v_cvt_f32_f16 v9, v9");
    out.line("v_mul_f32 v10, v8, v6");
    out.line("v_mul_f32 v11, v9, v7");
    out.line("v_sub_f32 v10, v10, v11");
    out.line("v_mul_f32 v12, v8, v7");
    out.line("v_mul_f32 v13, v9, v6");
    out.line("v_add_f32 v12, v12, v13");
    out.line("v_cvt_f16_f32 v10, v10");
    out.line("v_cvt_f16_f32 v12, v12");
    out.line("v_and_b32 v10, 0xffff, v10");
    out.line("v_lshlrev_b32 v12, 16, v12");
    out.line("v_or_b32 v10, v10, v12");
    out.line("global_store_dword v2, v10, s[4:5]");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
