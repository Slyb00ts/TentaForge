// =============================================================================
// File: embed_q6.rs
// Description: The embedding lookup over a resident Q6_K table: one workgroup per token expands that token's row of the interleaved Q6_K step layout straight into the single-precision hidden state.
// Example: kernel-forge embed-gather-q6 backends/amd/asm/embed_gather_q6_gfx1201_v1.s
// =============================================================================

//! **Why a third gather** (TF-P02-079). Dense `qwen3` stores its embedding as `Q6_K`, and because
//! its head is tied to the embedding, the table is kept in the resident `Q6_K` layout the head's
//! product reads (ADR-0016 code 8): rows interleaved in groups of thirty-two, each 256-element step
//! the whole 210-byte `Q6_K` block. A row's step `s` therefore sits at
//! `(row / 32) · steps · 32 · 210 + s · 32 · 210 + (row % 32) · 210`.
//!
//! **One thread an element, ggml's arithmetic.** Element `e` of a block is `n = e / 128` of two
//! halves, `quarter = (e % 128) / 32` and `l = e % 32` inside it. Its low four bits are nibble
//! `quarter / 2` of `ql[64 n + l + 32 (quarter % 2)]`, its high two are bits `2 quarter` of
//! `qh[32 n + l]`, its scale is the signed byte `scales[8 n + l / 16 + 2 quarter]`, and its value
//! is `(d · scale) · (q - 32)` in single precision, in that order — `dequantize_row_q6_K`'s.

use crate::asm::Source;

/// Bytes one `Q6_K` block occupies: 128 low nibbles, 64 bytes of high bits, 16 scales, `d`.
pub const BLOCK_BYTES: usize = 210;
/// Where the high bits, the scales and the block scale begin inside a block.
const HIGH_BITS: usize = 128;
const SCALES: usize = 192;
const BLOCK_SCALE: usize = 208;

/// Rows an interleaved group holds: ADR-0016's thirty-two.
pub const INTERLEAVE: usize = 32;

pub fn write() -> String {
    let mut out = Source::new(
        "embed_gather_q6_gfx1201_v1.s",
        "Project-owned gfx1201 embedding lookup over a resident Q6_K table: one workgroup per token expands that token's row of the interleaved Q6_K step layout into the single-precision hidden state, one thread an element, in ggml's arithmetic order. The hidden width is the step count the host passes.",
    );
    let group_step = INTERLEAVE * BLOCK_BYTES;
    out.comment("s[4:5] hidden state out, s[6:7] table, s[8:9] token ids, s12 steps a row");
    out.line("s_load_dwordx4 s[4:7], s[0:1], 0x0");
    out.line("s_load_dwordx2 s[8:9], s[0:1], 0x10");
    out.line("s_load_dword s12, s[0:1], 0x20");
    out.line("s_waitcnt lgkmcnt(0)");
    out.comment("this workgroup's token, and where its row of the hidden state begins");
    out.line("s_mov_b32 s13, ttmp9");
    out.line("s_lshl_b32 s14, s13, 2");
    out.line("v_mov_b32 v1, s14");
    out.line("global_load_dword v2, v1, s[8:9]");
    out.line(&format!("s_mul_i32 s15, s12, {group_step}"));
    out.line("s_lshl_b32 s16, s12, 10");
    out.line("s_mul_i32 s17, s13, s16");
    out.line("v_lshlrev_b32 v3, 2, v0");
    out.line("v_add_u32 v3, s17, v3");
    out.comment("this thread's element: its half n, its quarter and its place l in the quarter");
    out.line("v_lshrrev_b32 v4, 7, v0");
    out.line("v_and_b32 v5, 0x7f, v0");
    out.line("v_lshrrev_b32 v6, 5, v5");
    out.line("v_and_b32 v7, 31, v5");
    out.comment("its low nibble's byte, 64 n + l + 32 (quarter % 2), and the nibble's shift");
    out.line("v_lshlrev_b32 v8, 6, v4");
    out.line("v_add_u32 v8, v8, v7");
    out.line("v_and_b32 v9, 1, v6");
    out.line("v_lshlrev_b32 v9, 5, v9");
    out.line("v_add_u32 v8, v8, v9");
    out.line("v_lshrrev_b32 v10, 1, v6");
    out.line("v_lshlrev_b32 v10, 2, v10");
    out.comment("its high bits' byte, 128 + 32 n + l, and their shift, 2 quarter");
    out.line("v_lshlrev_b32 v11, 5, v4");
    out.line("v_add_u32 v11, v11, v7");
    out.line(&format!("v_add_u32 v11, {HIGH_BITS}, v11"));
    out.line("v_lshlrev_b32 v12, 1, v6");
    out.comment("its scale, 192 + 8 n + l / 16 + 2 quarter");
    out.line("v_lshlrev_b32 v13, 3, v4");
    out.line("v_lshrrev_b32 v14, 4, v7");
    out.line("v_add_u32 v13, v13, v14");
    out.line("v_add_u32 v13, v13, v12");
    out.line(&format!("v_add_u32 v13, {SCALES}, v13"));
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the token's row: its group of thirty-two, then its place in the group");
    out.line("v_lshrrev_b32 v14, 5, v2");
    out.line("v_mul_lo_u32 v14, s15, v14");
    out.line("v_and_b32 v15, 31, v2");
    out.line(&format!("v_mul_u32_u24 v15, {BLOCK_BYTES}, v15"));
    out.line("v_add_u32 v14, v14, v15");
    out.line("s_mov_b32 s18, 0");
    out.label(".Lstep");
    out.line("v_add_u32 v16, v14, v8");
    out.line("global_load_ubyte v17, v16, s[6:7]");
    out.line("v_add_u32 v16, v14, v11");
    out.line("global_load_ubyte v18, v16, s[6:7]");
    out.line("v_add_u32 v16, v14, v13");
    out.line("global_load_sbyte v19, v16, s[6:7]");
    out.line(&format!(
        "global_load_u16 v20, v14, s[6:7] offset:{BLOCK_SCALE}"
    ));
    out.line("s_waitcnt vmcnt(0)");
    out.line("v_lshrrev_b32 v17, v10, v17");
    out.line("v_and_b32 v17, 15, v17");
    out.line("v_lshrrev_b32 v18, v12, v18");
    out.line("v_and_b32 v18, 3, v18");
    out.line("v_lshl_or_b32 v17, v18, 4, v17");
    out.comment("the stored value is biased by thirty-two");
    out.line("v_add_u32 v17, 0xffffffe0, v17");
    out.line("v_cvt_f32_i32 v17, v17");
    out.line("v_cvt_f32_i32 v19, v19");
    out.line("v_cvt_f32_f16 v20, v20");
    out.line("v_mul_f32 v20, v20, v19");
    out.line("v_mul_f32 v20, v20, v17");
    out.line("global_store_dword v3, v20, s[4:5]");
    out.line(&format!("v_add_u32 v14, {group_step}, v14"));
    out.line("v_add_u32 v3, 0x400, v3");
    out.line("s_add_u32 s18, s18, 1");
    out.line("s_cmp_lt_u32 s18, s12");
    out.line("s_cbranch_scc1 .Lstep");
    out.line("s_waitcnt vmcnt(0)");
    out.line("s_endpgm");
    out.finish()
}

#[cfg(test)]
mod tests {
    use super::{BLOCK_BYTES, INTERLEAVE};
    use crate::kernels::lane::{Lane, Mode};
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    /// **The emitted gather, run on the CPU, expands each token's row exactly as the registry
    /// decodes it** (TF-P02-079 review, coverage).
    ///
    /// The program text this tool writes is executed one work-item at a time by the lane
    /// interpreter, over an interleaved table of forty `Q6_K` rows of two steps — two groups of
    /// thirty-two, the second short — and three tokens, one in each group and one past the first
    /// row of its group. Every output word must equal, bit for bit, the registry's decode of that
    /// row's block: the low nibble's byte and shift, the high bits' byte and shift, the signed
    /// scale's byte, `d` and the arithmetic order are all in what is compared.
    ///
    /// **Mutation.** Shift the high bits by `quarter` instead of `2 quarter`, read the scale
    /// unsigned, take the nibble of the wrong half, or step by a block instead of a group: a word
    /// differs and this fails.
    #[test]
    fn the_emitted_gather_expands_rows_as_the_registry_decodes_them() {
        let steps = 2usize;
        let rows = 40usize;
        let groups = rows.div_ceil(INTERLEAVE);
        let table_bytes = groups * steps * INTERLEAVE * BLOCK_BYTES;
        let tokens = [0_u32, 33, 7];
        let hidden = steps * 256;
        let (kernarg, out, table, ids) = (0x100_usize, 0x1000_usize, 0x10_0000_usize, 0x80_0000);
        let mut memory = vec![0_u8; ids + 64];
        let mut seed = 0x2545_f491_u32;
        for byte in &mut memory[table..table + table_bytes] {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            *byte = seed as u8;
        }
        // every block's `d` a finite half: 2^-6 plus a little, never an infinity or a NaN
        for block in 0..table_bytes / BLOCK_BYTES {
            let at = table + block * BLOCK_BYTES + 208;
            let d = 0x2400_u16 | u16::from(memory[at] & 0x3f);
            memory[at..at + 2].copy_from_slice(&d.to_le_bytes());
        }
        for (index, token) in tokens.iter().enumerate() {
            memory[ids + 4 * index..ids + 4 * index + 4].copy_from_slice(&token.to_le_bytes());
        }
        for (offset, value) in [(0, out as u64), (8, table as u64), (16, ids as u64)] {
            memory[kernarg + offset..kernarg + offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        memory[kernarg + 32..kernarg + 36].copy_from_slice(&(steps as u32).to_le_bytes());
        memory[kernarg + 36..kernarg + 40].copy_from_slice(&(BLOCK_BYTES as u32).to_le_bytes());

        let program = super::write();
        for workgroup in 0..tokens.len() {
            for thread in 0..256_u32 {
                let mut lane = Lane::new(std::mem::take(&mut memory));
                lane.s[0] = kernarg as u32;
                lane.v[0] = thread;
                lane.ttmp9 = workgroup as u32;
                lane.run(&program, Mode::Strict, &mut |_, _| {});
                memory = lane.memory;
            }
        }

        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let storage = RegisteredSemanticRef::of(
            registry
                .resolve(&standard_alias(&registry, "gguf-q6-k").expect("the Q6_K alias"))
                .expect("the Q6_K body"),
        )
        .expect("the Q6_K reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 64,
            input_bytes: 64 * BLOCK_BYTES as u64,
            output_elements: 64 * 256,
        });
        for (index, token) in tokens.iter().enumerate() {
            let row = *token as usize;
            for step in 0..steps {
                let at = table
                    + (row / INTERLEAVE) * steps * INTERLEAVE * BLOCK_BYTES
                    + step * INTERLEAVE * BLOCK_BYTES
                    + (row % INTERLEAVE) * BLOCK_BYTES;
                let mut expected = [0_u32; 256];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &memory[at..at + BLOCK_BYTES],
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut expected,
                    &mut budget,
                )
                .expect("a Q6_K block");
                for (element, word) in expected.iter().enumerate() {
                    let at = out + 4 * (index * hidden + step * 256 + element);
                    let got = u32::from_le_bytes(memory[at..at + 4].try_into().unwrap());
                    assert_eq!(
                        got,
                        *word,
                        "token {token} step {step} element {element}: {} against {}",
                        f32::from_bits(got),
                        f32::from_bits(*word)
                    );
                }
            }
        }
    }
}
