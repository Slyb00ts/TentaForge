// =============================================================================
// File: rotary_int4.rs
// Description: The rotation a stored key span needs to move to another position, over a four-bit key row rather than a half-precision one: the pair is decoded under its block's scale, turned, and the block is quantized again against a scale chosen from what the turn produced.
// Example: kernel-forge rotary-int4 backends/amd/asm/rotary_int4_gfx1201_v1.s
// =============================================================================

use super::small::{int4_code, int4_midpoints};
use crate::asm::Source;

/// Threads of a workgroup. One thread owns one pair, so a workgroup turns two hundred and fifty-six
/// pairs — sixteen whole blocks, which is why a block never spans two workgroups.
const THREADS: usize = 256;
/// Coefficient pairs one head holds, which is the width of one table row.
const PAIRS_PER_HEAD: usize = 64;
/// Bytes one position of the packed key row occupies, and where its scales begin.
const ROW_BYTES: usize = 576;
const SCALE_PLANE: usize = 512;
/// Elements one block holds under one scale, and therefore pairs.
const BLOCK_ELEMENTS: usize = 32;
const PAIRS_PER_BLOCK: usize = BLOCK_ELEMENTS / 2;
/// Elements one position of one layer holds across every key head.
const ROW_ELEMENTS: usize = 1_024;
const PAIRS_PER_ROW: usize = ROW_ELEMENTS / 2;

/// **In-place interleaved rotary over a four-bit key cache, with the block quantized again.**
///
/// **Why this is not `rotary_half` with a narrower load.** That kernel widens a pair, turns it and
/// narrows it back, and the format it narrows into is the format it came from — one rounding, and
/// the value's own exponent carries whatever the turn produced. A four-bit code carries no exponent
/// of its own: it stands under a scale chosen for the block, and the turn changes what that block's
/// largest magnitude is. Writing the turned values back under the **old** scale would clip
/// everything the rotation made larger and waste the grid on everything it made smaller, so the
/// block is quantized again against a scale chosen from the numbers the turn produced.
///
/// **That is a second lossy step and it is the reason this kernel is the one thing a narrow cache
/// could not do.** A span that moves is quantized twice; a span that moves twice, three times. The
/// error contract in `crates/state/src/encoding/resident.rs` carries an accumulated budget for
/// exactly this shape of thing.
///
/// A pair is one byte — element `2p` in the low nibble and `2p + 1` in the high one — so a thread
/// reads one byte, writes one byte, and no two threads touch the same one. The block's scale is read
/// by all sixteen threads of the block before any of them writes, which is lockstep within a wave,
/// and one lane writes the new one.
pub fn write() -> String {
    let mut out = Source::new(
        "rotary_int4_gfx1201_v1.s",
        "Project-owned gfx1201 in-place interleaved rotary over a four-bit key cache. One thread owns one pair and one byte; the block's sixteen threads reduce the magnitude the turn produced, choose a scale from it the way the packer does, and quantize the block again — because a four-bit code carries no exponent and the old scale no longer describes the turned values.",
    );
    out.line(&format!(".set ROWBYTES, {ROW_BYTES}"));
    out.line(&format!(".set SCALEPLANE, {SCALE_PLANE}"));
    out.line(&format!(
        ".if ROWBYTES != {}",
        ROW_ELEMENTS / 2 + ROW_ELEMENTS / BLOCK_ELEMENTS * 2
    ));
    out.line(".error \"the packed row and the elements it holds disagree\"");
    out.line(".endif");
    out.comment("s[4:5] destination, s[6:7] source, s[8:9] cosine, s[10:11] sine, s12 token shift");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("the pair this thread owns, flat across the whole span");
    out.line(&format!(
        "v_lshl_add_u32 v1, ttmp9, {}, v0",
        THREADS.trailing_zeros()
    ));
    out.comment("**Two addresses, both counted in bytes.** A pair is one byte of nibbles, and the");
    out.comment("scale it stands under is two bytes in the row's own scale plane.");
    out.line(&format!("v_lshrrev_b32 v2, {}, v1", PAIRS_PER_ROW.ilog2()));
    out.line("v_mul_u32_u24 v2, ROWBYTES, v2");
    out.line(&format!("v_and_b32 v4, {}, v1", PAIRS_PER_ROW - 1));
    out.line("v_add_u32 v3, v4, v2");
    out.line(&format!(
        "v_lshrrev_b32 v13, {}, v4",
        PAIRS_PER_BLOCK.ilog2()
    ));
    out.line("v_lshlrev_b32 v13, 1, v13");
    out.line("v_add_u32 v13, SCALEPLANE, v13");
    out.line("v_add_u32 v13, v2, v13");
    out.comment("coefficient index: the token the shift leaves, then the pair inside its head");
    out.line("v_lshrrev_b32 v2, s12, v1");
    out.line(&format!(
        "v_lshlrev_b32 v2, {}, v2",
        PAIRS_PER_HEAD.trailing_zeros()
    ));
    out.line(&format!("v_and_b32 v4, {}, v1", PAIRS_PER_HEAD - 1));
    out.line("v_add_u32 v2, v4, v2");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("global_load_ubyte v5, v3, s[6:7]");
    out.line("global_load_ushort v12, v13, s[6:7]");
    out.line("global_load_dword v6, v2, s[8:9]");
    out.line("global_load_dword v7, v2, s[10:11]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the pair decoded: `(n ^ 8) - 8` is the signed code, then the block's own scale");
    out.line("v_cvt_f32_f16 v12, v12");
    for (element, register) in [(0u32, 8u32), (1, 9)] {
        if element == 0 {
            out.line(&format!("v_and_b32 v{register}, 15, v5"));
        } else {
            out.line(&format!("v_lshrrev_b32 v{register}, 4, v5"));
        }
        out.line(&format!("v_xor_b32 v{register}, 8, v{register}"));
        out.line(&format!("v_sub_u32 v{register}, v{register}, 8"));
        out.line(&format!("v_cvt_f32_i32 v{register}, v{register}"));
        out.line(&format!("v_mul_f32 v{register}, v{register}, v12"));
    }
    out.comment("the turn itself, in the same order and with the same rounding as `rotary_half`");
    out.line("v_mul_f32 v10, v8, v6");
    out.line("v_mul_f32 v11, v9, v7");
    out.line("v_sub_f32 v10, v10, v11");
    out.line("v_mul_f32 v11, v8, v7");
    out.line("v_mul_f32 v4, v9, v6");
    out.line("v_add_f32 v11, v11, v4");
    out.comment("**The block's new extreme, over the sixteen threads that hold it.** A block is");
    out.comment("sixteen pairs and a row of the wave is sixteen lanes, so the four row patterns");
    out.comment("reach all of it and nothing has to cross the halves of the wave.");
    out.line("v_and_b32 v14, 0x7fffffff, v10");
    out.line("v_and_b32 v4, 0x7fffffff, v11");
    out.line("v_max_f32 v14, v14, v4");
    out.line("s_nop 1");
    for step in [
        "quad_perm:[1,0,3,2]",
        "quad_perm:[2,3,0,1]",
        "row_half_mirror",
        "row_mirror",
    ] {
        out.line(&format!(
            "v_max_f32 v14, v14, v14 {step} row_mask:0xf bank_mask:0xf"
        ));
    }
    out.comment(
        "seven is the largest code this grid names, and the scale saturates where half precision",
    );
    out.comment(
        "ends rather than becoming an infinity that would decode the whole block to infinities",
    );
    out.line("v_mul_f32 v14, 0x3e124925, v14");
    out.line("v_min_f32 v14, 0x477fe000, v14");
    out.line("v_cvt_f16_f32 v16, v14");
    out.line("v_and_b32 v16, 0xffff, v16");
    out.comment("the scale that quantizes is the scale that is stored");
    out.line("v_cvt_f32_f16 v15, v16");
    int4_midpoints(&mut out, 17, 15);
    int4_code(&mut out, 10, 17, 24, 26);
    int4_code(&mut out, 11, 17, 25, 26);
    out.comment("a block whose scale is zero holds nothing, so it stores nothing");
    out.line("v_cmp_lt_f32 vcc_lo, 0, v15");
    out.line("v_cndmask_b32 v24, 0, v24, vcc_lo");
    out.line("v_cndmask_b32 v25, 0, v25, vcc_lo");
    out.line("v_lshl_or_b32 v24, v25, 4, v24");
    out.line("global_store_byte v3, v24, s[4:5]");
    out.comment("and one scale a block, written by the thread the block begins at");
    out.line(&format!("v_and_b32 v4, {}, v1", PAIRS_PER_BLOCK - 1));
    out.line("v_cmp_eq_u32 vcc_lo, 0, v4");
    out.line("s_mov_b32 s13, exec_lo");
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("global_store_short v13, v16, s[4:5]");
    out.line("s_mov_b32 exec_lo, s13");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
