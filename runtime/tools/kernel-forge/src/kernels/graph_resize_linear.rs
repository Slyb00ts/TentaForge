// =============================================================================
// File: graph_resize_linear.rs
// Description: The linear Resize of a tensor graph on gfx1201 (profile version 8; ADR-0045 amendment of 2026-12-01): one thread a result element, its four taps read through the host's two tap tables, the two rows summed first, every product and sum a binary32 operation of its own.
// Example: kernel-forge graph-resize-linear backends/amd/asm/graph_resize_linear_gfx1201_v1.s
// =============================================================================

use super::graph_common::{divide_vector, flat_prologue};
use crate::asm::Source;

/// Bytes of one tap entry of the table: the first tap's element offset, the second's, and their two weights as f32 bits.
pub const TAP_ENTRY_BYTES: u32 = 16;

/// Kernarg block (64 bytes): `dst` (8), `src` (8), `taps` (8: the rows' entries, then the columns'), `count` (4: result
/// elements), `width` (4: the result's row), the divisor of `width` (4 + 4: magic, shift), `height` (4), its divisor
/// (4 + 4), `plane` (4: elements of one input plane), `columns` (4: the byte offset of the columns' entries in the
/// table) and four bytes that are not read.
///
/// A row entry's offsets are in input elements (`first * input width`), a column entry's in elements of a row, so an
/// operand's element is `plane index * plane + row offset + column offset`. The sums are the definition's:
/// `(a00 * wx0 + a01 * wx1) * wy0 + (a10 * wx0 + a11 * wx1) * wy1`, the first tap's term the first operand of each sum.
pub fn write() -> String {
    let mut out = Source::new(
        "graph_resize_linear_gfx1201_v1.s",
        "Project-owned gfx1201 tensor-graph Resize-11 (linear, half_pixel): four taps a result element through the host's row and column tap tables, the two rows summed first, each product and each sum one binary32 operation (no fused multiply-add).",
    );
    out.comment("s[4:5] dst, s[6:7] src, s[8:9] taps, s10 count, s11 width");
    out.comment("s12 width magic, s13 width shift, s14 height, s15 height magic, s16 height shift, s17 plane, s18 columns");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.line("s_load_dwordx8 s[12:19], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    flat_prologue(&mut out, 1, 10, 20, 21);
    out.comment("v2 = the element's row of all rows, v3 = its column");
    divide_vector(&mut out, 1, 12, 13, 2);
    out.line("v_mul_lo_u32 v3, v2, s11");
    out.line("v_sub_u32 v3, v1, v3");
    out.comment("v4 = its plane, v5 = its row of the plane");
    divide_vector(&mut out, 2, 15, 16, 4);
    out.line("v_mul_lo_u32 v5, v4, s14");
    out.line("v_sub_u32 v5, v2, v5");
    out.comment("v4 = the plane's first input element");
    out.line("v_mul_lo_u32 v4, v4, s17");
    out.comment("the row's entry and the column's: two offsets and two weights each");
    out.line(&format!(
        "v_lshlrev_b32 v5, {}, v5",
        TAP_ENTRY_BYTES.trailing_zeros()
    ));
    out.line(&format!(
        "v_lshlrev_b32 v3, {}, v3",
        TAP_ENTRY_BYTES.trailing_zeros()
    ));
    out.line("v_add_u32 v3, s18, v3");
    for (word, register) in [(0, 6), (1, 7), (2, 8), (3, 9)] {
        out.line(&format!(
            "global_load_dword v{register}, v5, s[8:9]{}",
            offset(4 * word)
        ));
    }
    for (word, register) in [(0, 10), (1, 11), (2, 12), (3, 13)] {
        out.line(&format!(
            "global_load_dword v{register}, v3, s[8:9]{}",
            offset(4 * word)
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("v6 and v7 the two rows' first elements; v14 a00, v15 a01, v16 a10, v17 a11");
    out.line("v_add_u32 v6, v6, v4");
    out.line("v_add_u32 v7, v7, v4");
    for (register, row, column) in [(14, 6, 10), (15, 6, 11), (16, 7, 10), (17, 7, 11)] {
        out.line(&format!("v_add_u32 v{register}, v{row}, v{column}"));
        out.line(&format!("v_lshlrev_b32 v{register}, 2, v{register}"));
        out.line(&format!(
            "global_load_dword v{register}, v{register}, s[6:7]"
        ));
    }
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the upper row, the lower row, then theirs: v8 wy0, v9 wy1, v12 wx0, v13 wx1");
    out.line("v_mul_f32 v14, v14, v12");
    out.line("v_mul_f32 v15, v15, v13");
    out.line("v_add_f32 v14, v14, v15");
    out.line("v_mul_f32 v16, v16, v12");
    out.line("v_mul_f32 v17, v17, v13");
    out.line("v_add_f32 v16, v16, v17");
    out.line("v_mul_f32 v14, v14, v8");
    out.line("v_mul_f32 v16, v16, v9");
    out.line("v_add_f32 v14, v14, v16");
    out.line("v_lshlrev_b32 v1, 2, v1");
    out.line("global_store_dword v1, v14, s[4:5]");
    out.label(".Ldone");
    out.line("s_endpgm");
    out.finish()
}

fn offset(bytes: u32) -> String {
    if bytes == 0 {
        String::new()
    } else {
        format!(" offset:{bytes}")
    }
}
