// =============================================================================
// File: dflash_conv.rs
// Description: The DFlash drafter's two-tap causal convolution whose taps move with the token:
//              each channel's two static weights plus a per-token, per-channel-group delta the
//              layer projects from its own input, over the previous and the current row of one
//              draft block.
// Example: kernel-forge dflash-conv backends/amd/asm/dflash_conv_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// Threads of a workgroup; one workgroup walks one row.
pub const THREADS: usize = 256;

/// **`out[r, c] = (w[c, 0] + d0[r, g]) · x[r - 1, c] + (w[c, 1] + d1[r, g]) · x[r, c]`**, where
/// `g = c >> group_shift`, `x[r - 1]` is zero on the first row of a block, `d1` is the
/// coefficient row's entry `g` and `d0` its entry `groups + g` (the publisher stores the taps
/// reversed).
///
/// Arguments: `0x00` out, `0x08` x (`f32 [rows, width]`), `0x10` the static weights
/// (`f32 [width, 2]`), `0x18` the coefficient rows (`f32`, already offset to this side),
/// `0x20` width, `0x24` coefficient row stride in elements, `0x28` groups, `0x2c` rows a block
/// less one (a power of two less one), `0x30` the group shift, `0x34` width / 256.
///
/// `out` must not be `x`: a row reads the row before it, which another workgroup owns.
pub fn write() -> String {
    let mut out = Source::new(
        "dflash_conv_gfx1201_v1.s",
        "Project-owned gfx1201 DFlash drafter convolution: two taps a channel, each a static weight plus a per-token delta of the channel's group, over the previous and the current row of a draft block, the previous row zero at the block's start.",
    );
    out.comment("s[4:5] out, s[6:7] x, s[8:9] weights, s[10:11] coefficients");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.comment("s12 width, s13 coefficient stride, s14 groups, s15 block mask");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.comment("s16 group shift, s17 iterations of 256 channels");
    out.line("s_load_dwordx2 s[16:17], s[0:1], 0x30");
    out.line("s_wait_kmcnt 0x0");
    out.comment("the row this workgroup walks");
    out.line("s_mov_b32 s28, ttmp9");
    out.line("s_mul_i32 s18, s28, s12");
    out.line("s_lshl_b32 s18, s18, 2");
    out.comment("the previous row's byte offset; read only when this row is not a block's first");
    out.line("s_lshl_b32 s20, s12, 2");
    out.line("s_sub_u32 s19, s18, s20");
    out.line("s_and_b32 s21, s28, s15");
    out.comment("this row's coefficients, and the distance from the current tap's to the previous");
    out.line("s_mul_i32 s22, s28, s13");
    out.line("s_lshl_b32 s22, s22, 2");
    out.line("s_lshl_b32 s23, s14, 2");
    out.line("s_mov_b32 s26, 0");
    out.line("v_mov_b32 v1, v0");
    out.label(".Lchannel");
    out.line("v_lshlrev_b32 v2, 2, v1");
    out.line("v_add_u32 v3, s18, v2");
    out.line("global_load_dword v4, v3, s[6:7]");
    out.line("v_mov_b32 v5, 0");
    out.line("s_cmp_eq_u32 s21, 0");
    out.line("s_cbranch_scc1 .Lfirst");
    out.line("v_add_u32 v6, s19, v2");
    out.line("global_load_dword v5, v6, s[6:7]");
    out.label(".Lfirst");
    out.line("v_lshlrev_b32 v7, 3, v1");
    out.line("global_load_dwordx2 v[8:9], v7, s[8:9]");
    out.line("v_lshrrev_b32 v10, s16, v1");
    out.line("v_lshlrev_b32 v10, 2, v10");
    out.line("v_add_u32 v10, s22, v10");
    out.line("global_load_dword v11, v10, s[10:11]");
    out.line("v_add_u32 v12, s23, v10");
    out.line("global_load_dword v13, v12, s[10:11]");
    out.line("s_wait_loadcnt 0x0");
    out.comment("w0 + d0 multiplies the previous row, w1 + d1 the current one");
    out.line("v_add_f32 v8, v8, v13");
    out.line("v_add_f32 v9, v9, v11");
    out.line("v_mul_f32 v14, v9, v4");
    out.line("v_fmac_f32 v14, v8, v5");
    out.line("global_store_dword v3, v14, s[4:5]");
    out.line(&format!("v_add_u32 v1, {THREADS}, v1"));
    out.line("s_add_u32 s26, s26, 1");
    out.line("s_cmp_lt_u32 s26, s17");
    out.line("s_cbranch_scc1 .Lchannel");
    out.line("s_wait_storecnt 0x0");
    out.line("s_endpgm");
    out.finish()
}
