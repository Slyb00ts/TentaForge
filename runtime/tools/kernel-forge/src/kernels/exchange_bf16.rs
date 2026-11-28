// =============================================================================
// File: exchange_bf16.rs
// Description: The BF16 tensor-parallel exchange's one rounding (TF-P02-104, owner decision of
//              2026-11-08): an f32 value to the BF16 nearest it, ties to even, every NaN the one
//              quiet NaN 0x7fc0. The mirrored products, the copy road's packing, the elementwise
//              sum and the normalization that folds it all emit these instructions.
// Example: exchange_bf16::pack_eight(&mut out, 12, 70, 71)
// =============================================================================

//! **The rule, as integers** (the host's `exchange_bf16` restatement is the same three steps):
//! `bits + 0x7fff + ((bits >> 16) & 1)`, whose high half is the BF16 nearest the value with ties to
//! even (a value that rounds past the largest finite one becomes the infinity of its sign, as the
//! rounding defines), and `0x7fc0` for any NaN, whatever its sign or payload. A partial is summed
//! as `f32` of these values; the low half of a rounded word is never read.

use crate::asm::Source;

/// The rounded word's NaN: the quiet NaN's high half, which every NaN becomes.
pub const QUIET_NAN: u32 = 0x7fc0_0000;

/// **`t` = the value in `x` rounded to BF16, in its high half** (the low half is not the value's):
/// four instructions, `vcc_lo` clobbered.
pub fn round(out: &mut Source, x: usize, t: usize) {
    out.line(&format!("v_bfe_u32 v{t}, v{x}, 16, 1"));
    out.line(&format!("v_add3_u32 v{t}, v{x}, v{t}, 0x7fff"));
    out.line(&format!("v_cmp_u_f32 vcc_lo, v{x}, v{x}"));
    out.line(&format!(
        "v_cndmask_b32_e64 v{t}, v{t}, {QUIET_NAN:#010x}, vcc_lo"
    ));
}

/// **`x` rounded to BF16, as the `f32` it is** (the low half cleared), in place: `t` is scratch.
pub fn round_in_place(out: &mut Source, x: usize, t: usize) {
    round(out, x, t);
    out.line(&format!("v_and_b32 v{x}, 0xffff0000, v{t}"));
}

/// **A lane's eight consecutive values `acc..acc + 8` as eight BF16 values in `acc..acc + 4`**, in
/// order, value `2k` in the low half of word `k`: sixteen bytes a lane stores where the `f32` form
/// took thirty-two. `t0` and `t1` are scratch; `vcc_lo` is clobbered.
pub fn pack_eight(out: &mut Source, acc: usize, t0: usize, t1: usize) {
    for pair in 0..4 {
        round(out, acc + 2 * pair, t0);
        round(out, acc + 2 * pair + 1, t1);
        out.line(&format!(
            "v_perm_b32 v{}, v{t1}, v{t0}, 0x7060302",
            acc + pair
        ));
    }
}
