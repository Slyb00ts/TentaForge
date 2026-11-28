// =============================================================================
// File: chain_ids.rs
// Description: The first dispatch of a chained greedy step (ABI 44 group 41): each row's token id is the previous pass's pick word of the seat the row continues, resolved by seat through a source table, and the pass's own selection page is armed on the card.
// Example: kernel-forge chain-ids backends/amd/asm/chain_ids_gfx1201_v1.s
// =============================================================================

use crate::asm::Source;

/// **Threads of the one workgroup**: a thread a row and a stream. A chained pass answers every
/// row as a pick, so it is at most the selection page's 128 pick records wide, and its padded
/// width never exceeds them either (`schedule::CHAIN_ROWS` on the host).
pub const THREADS: usize = 128;

/// The source word of a row whose token the host wrote (`GIVEN`): no stream of the previous pass.
pub const SOURCE_NONE: u32 = u32::MAX;

/// Where the pick records start in a selection page, past its 512 selection words
/// (`selection::PICK_RECORDS_OFFSET` on the host).
pub const PICK_RECORDS_OFFSET: u32 = 2_048;

/// **`ChainIds`**: for every row `r` below `width` of the pass (padding rows included) the
/// source `s = src[min(r, rows - 1)]`; where `s` is not [`SOURCE_NONE`] the row's id becomes the
/// previous page's word of stream `s`, or zero when that word is outside the vocabulary (a pick
/// that is no token feeds token zero, so the embedding gather stays in range). A `GIVEN` row keeps
/// the id the host wrote. Then every stream below `streams` of this pass's own page is armed: its
/// word and its record's reserved word set to `u32::MAX`, which no scan leaves behind, so a record
/// a dispatch never wrote is refused at its admission.
///
/// Arguments: `0x00` the ids, `0x08` the sources, `0x10` the previous page, `0x18` this pass's
/// page, `0x20` rows, `0x24` width, `0x28` streams, `0x2c` the vocabulary.
pub fn write() -> String {
    let mut out = Source::new(
        "chain_ids_gfx1201_v1.s",
        "Project-owned gfx1201 chained greedy step prologue: each row's token id from the previous pass's pick word of its seat (a pick outside the vocabulary feeds token zero), padding rows from the last real row, and this pass's selection page armed on the card (ABI 44 group 41).",
    );
    out.comment("s[4:5] ids, s[6:7] sources, s[8:9] the previous page, s[10:11] this pass's page");
    out.line("s_load_dwordx8 s[4:11], s[0:1], 0x0");
    out.comment("s12 rows, s13 width, s14 streams, s15 the vocabulary");
    out.line("s_load_dwordx4 s[12:15], s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment(
        "this thread's row, as a word offset; a padding row reads the last real row's source",
    );
    out.line("v_lshlrev_b32 v1, 2, v0");
    out.line("s_sub_u32 s16, s12, 1");
    out.line("v_min_u32 v2, s16, v0");
    out.line("v_lshlrev_b32 v2, 2, v2");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s13, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("global_load_dword v3, v2, s[6:7]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a GIVEN row keeps the host's id");
    out.line(&format!("v_cmp_ne_u32_e32 vcc_lo, {:#x}, v3", SOURCE_NONE));
    out.line("s_and_b32 exec_lo, exec_lo, vcc_lo");
    out.line("v_lshlrev_b32 v4, 2, v3");
    out.line("global_load_dword v5, v4, s[8:9]");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("a word outside the vocabulary (the no-token pick) feeds token zero");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s15, v5");
    out.line("v_cndmask_b32_e64 v5, 0, v5, vcc_lo");
    out.line("global_store_dword v1, v5, s[4:5]");
    out.line("s_mov_b32 exec_lo, s17");
    out.comment("arm this pass's page: a stream's word, and its record's reserved word");
    out.line("v_cmp_gt_u32_e32 vcc_lo, s14, v0");
    out.line("s_and_saveexec_b32 s17, vcc_lo");
    out.line("v_mov_b32 v6, -1");
    out.line("global_store_dword v1, v6, s[10:11]");
    out.line("v_lshlrev_b32 v7, 4, v0");
    out.line(&format!(
        "v_add_u32 v7, {:#x}, v7",
        PICK_RECORDS_OFFSET + 12
    ));
    out.line("global_store_dword v7, v6, s[10:11]");
    out.line("s_mov_b32 exec_lo, s17");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}
