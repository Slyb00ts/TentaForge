// =============================================================================
// File: embed_q4.rs
// Description: The embedding lookup over an interleaved resident Q4_K table: one workgroup per token expands that token's row of the interleaved Q4_K step layout straight into the single-precision hidden state.
// Example: kernel-forge embed-gather-q4 backends/amd/asm/embed_gather_q4_gfx1201_v1.s
// =============================================================================

//! **Why a second `Q4_K` gather.** `EmbedGather` (hand-written, `embed_gather_gfx1201_v1.s`) reads
//! the row-major `Q4_K` table of ADR-0016's code 3: a token's row at `id · row_bytes`, its blocks
//! one after another. The stock Qwen 3.8 27B `Q4_K_M` file stores its embedding under the
//! `qwen35-hybrid` profile at code 7, the mixed engine's interleaved step layout: each 256-element
//! step is the whole 144-byte ggml block, copied unchanged, rows held together in groups of
//! thirty-two, so a row's step `s` sits at
//! `(row / 32) · steps · 32 · 144 + s · 32 · 144 + (row % 32) · 144`
//! (`tenta_execution_artifact::transcode::interleaved`). Read row-major, every token's row comes out
//! of other rows' bytes.
//!
//! **One thread an element, the registry's arithmetic.** The block is ggml's `block_q4_K`: `d` and
//! `dmin` (two halves), 12 packed scale bytes at 4, then 128 nibble bytes at 16. Element `e`
//! belongs to sub-block `j = e / 32` at lane `l = e % 32`; its code is nibble `j % 2` of
//! `qs[32 (j / 2) + l]`, its scale `sc` and minimum `m` are sub-block `j`'s 6-bit pair out of the
//! packed bytes (`get_scale_min_k4`), and its value is `(d · sc) · q - (dmin · m)` in single
//! precision, each product and the difference rounded once — `tenta_quant`'s decode of
//! `gguf-q4-k`, which is this kernel's golden. This is [`super::embed_q5`] without the high bit.

use crate::asm::Source;

/// Bytes one `Q4_K` block occupies: `d`, `dmin`, 12 packed scales, 128 nibble bytes.
pub const Q4_STEP_BYTES: usize = 144;
/// Where the packed scales and the nibbles begin inside a block.
const SCALES: usize = 4;
const NIBBLES: usize = 16;

/// Rows an interleaved group holds: ADR-0016's thirty-two.
pub const INTERLEAVE: usize = 32;

pub fn write() -> String {
    let mut out = Source::new(
        "embed_gather_q4_gfx1201_v1.s",
        "Project-owned gfx1201 embedding lookup over an interleaved resident Q4_K table: one workgroup per token expands that token's row of the interleaved Q4_K step layout into the single-precision hidden state, one thread an element, in the registry's arithmetic order. The hidden width is the step count the host passes.",
    );
    let group_step = INTERLEAVE * Q4_STEP_BYTES;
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
    out.comment("this thread's element: its sub-block j (v4), its lane in it (v7), and j / 4 (v5)");
    out.line("v_lshrrev_b32 v4, 5, v0");
    out.line("v_and_b32 v7, 31, v0");
    out.line("v_lshrrev_b32 v5, 2, v4");
    out.comment("its nibble's byte, 16 + 32 (j / 2) + l, and the nibble's shift, 4 (j % 2)");
    out.line("v_lshrrev_b32 v6, 1, v4");
    out.line("v_lshlrev_b32 v6, 5, v6");
    out.line("v_add_u32 v6, v6, v7");
    out.line(&format!("v_add_u32 v6, {NIBBLES}, v6"));
    out.line("v_and_b32 v8, 1, v4");
    out.line("v_lshlrev_b32 v8, 2, v8");
    out.comment("the packed scale bytes it reads: 4 + j, 4 + j + 4 and 4 + j % 4");
    out.line(&format!("v_add_u32 v10, {SCALES}, v4"));
    out.line(&format!("v_add_u32 v11, {}, v4", SCALES + 4));
    out.line("v_and_b32 v12, 3, v4");
    out.line(&format!("v_add_u32 v12, {SCALES}, v12"));
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the token's row: its group of thirty-two, then its place in the group");
    out.line("v_lshrrev_b32 v14, 5, v2");
    out.line("v_mul_lo_u32 v14, s15, v14");
    out.line("v_and_b32 v15, 31, v2");
    out.line(&format!("v_mul_u32_u24 v15, {Q4_STEP_BYTES}, v15"));
    out.line("v_add_u32 v14, v14, v15");
    out.line("s_mov_b32 s18, 0");
    out.label(".Lstep");
    for (destination, offset) in [(16, "v6"), (18, "v10"), (19, "v11"), (20, "v12")] {
        out.line(&format!("v_add_u32 v13, v14, {offset}"));
        out.line(&format!("global_load_ubyte v{destination}, v13, s[6:7]"));
    }
    out.line("global_load_u16 v21, v14, s[6:7]");
    out.line("global_load_u16 v22, v14, s[6:7] offset:2");
    out.line("s_waitcnt vmcnt(0)");
    out.comment("the code: the nibble");
    out.line("v_lshrrev_b32 v16, v8, v16");
    out.line("v_and_b32 v16, 15, v16");
    out.comment(
        "the scale and minimum of sub-block j below four: bytes j and j + 4, six bits each",
    );
    out.line("v_and_b32 v23, 63, v18");
    out.line("v_and_b32 v24, 63, v19");
    out.comment(
        "and from four on: the low nibble of byte j + 4 with the top two bits of byte j - 4,",
    );
    out.comment("and the high nibble of byte j + 4 with the top two bits of byte j");
    out.line("v_lshrrev_b32 v25, 6, v20");
    out.line("v_lshlrev_b32 v25, 4, v25");
    out.line("v_and_b32 v26, 15, v19");
    out.line("v_or_b32 v25, v25, v26");
    out.line("v_lshrrev_b32 v26, 4, v19");
    out.line("v_lshrrev_b32 v27, 6, v18");
    out.line("v_lshlrev_b32 v27, 4, v27");
    out.line("v_or_b32 v26, v26, v27");
    out.comment("one or the other: low + (j / 4) * (high - low), in wrapping integers");
    out.line("v_sub_u32 v25, v25, v23");
    out.line("v_mul_lo_u32 v25, v5, v25");
    out.line("v_add_u32 v23, v23, v25");
    out.line("v_sub_u32 v26, v26, v24");
    out.line("v_mul_lo_u32 v26, v5, v26");
    out.line("v_add_u32 v24, v24, v26");
    out.line("v_cvt_f32_u32 v23, v23");
    out.line("v_cvt_f32_u32 v24, v24");
    out.line("v_cvt_f32_u32 v16, v16");
    out.line("v_cvt_f32_f16 v21, v21");
    out.line("v_cvt_f32_f16 v22, v22");
    out.comment("(d * sc) * q - (dmin * m), each product rounded once");
    out.line("v_mul_f32 v21, v21, v23");
    out.line("v_mul_f32 v21, v21, v16");
    out.line("v_mul_f32 v22, v22, v24");
    out.line("v_sub_f32 v21, v21, v22");
    out.line("global_store_dword v3, v21, s[4:5]");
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
    use super::{INTERLEAVE, Q4_STEP_BYTES};
    use crate::kernels::lane::{Lane, Mode};
    use tenta_quant::{
        BlockDecodeBudget, BlockDecodeLimits, BlockInput, NumericRegistry, RegisteredSemanticRef,
        ScalarByteOrder, decode_block, standard_alias,
    };

    /// **The emitted gather, run on the CPU, expands each token's row exactly as the registry
    /// decodes it** (the `Q5_K` gather's control, for the interleaved `Q4_K` table).
    ///
    /// The program text this tool writes is executed one work-item at a time by the lane
    /// interpreter, over an interleaved table of forty real `Q4_K` rows of two steps — two groups of
    /// thirty-two, the second short of real rows and filled with the transcoder's zero padding — and
    /// four tokens: the first row, the last real row, one in the middle of the first group and one
    /// past the first row of the second. Every output word must equal, bit for bit, the registry's
    /// decode of that row's block: the nibble's byte and shift, both packed forms of the scale and
    /// minimum, `d`, `dmin`, the group stride and the arithmetic order are all in what is compared.
    ///
    /// **Mutation.** Read the nibbles at the `Q5_K` offset (48), or step by a block instead of a
    /// group: a word differs (both run). Blending the two scale forms the wrong way round or dropping
    /// the minimum changes every affected word the same way.
    #[test]
    fn the_emitted_gather_expands_rows_as_the_registry_decodes_them() {
        let steps = 2usize;
        let rows = 40usize;
        let tokens = [0_u32, 39, 7, 33];
        let hidden = steps * 256;
        let (kernarg, out, table, ids) = (0x100_usize, 0x1000_usize, 0x10_0000_usize, 0x80_0000);
        let mut memory = vec![0_u8; ids + 64];
        let mut seed = 0x2545_f491_u32;
        for row in 0..rows {
            for step in 0..steps {
                let at = table
                    + (row / INTERLEAVE) * steps * INTERLEAVE * Q4_STEP_BYTES
                    + step * INTERLEAVE * Q4_STEP_BYTES
                    + (row % INTERLEAVE) * Q4_STEP_BYTES;
                for byte in &mut memory[at..at + Q4_STEP_BYTES] {
                    seed ^= seed << 13;
                    seed ^= seed >> 17;
                    seed ^= seed << 5;
                    *byte = seed as u8;
                }
                // `d` and `dmin` finite halves: 2^-6 plus a little, never an infinity or a NaN
                for field in [0, 2] {
                    let d = 0x2400_u16 | u16::from(memory[at + field] & 0x3f);
                    memory[at + field..at + field + 2].copy_from_slice(&d.to_le_bytes());
                }
            }
        }
        for (index, token) in tokens.iter().enumerate() {
            memory[ids + 4 * index..ids + 4 * index + 4].copy_from_slice(&token.to_le_bytes());
        }
        for (offset, value) in [(0, out as u64), (8, table as u64), (16, ids as u64)] {
            memory[kernarg + offset..kernarg + offset + 8].copy_from_slice(&value.to_le_bytes());
        }
        memory[kernarg + 32..kernarg + 36].copy_from_slice(&(steps as u32).to_le_bytes());
        memory[kernarg + 36..kernarg + 40]
            .copy_from_slice(&((steps * Q4_STEP_BYTES) as u32).to_le_bytes());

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
                .resolve(&standard_alias(&registry, "gguf-q4-k").expect("the Q4_K alias"))
                .expect("the Q4_K body"),
        )
        .expect("the Q4_K reference");
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks: 64,
            input_bytes: 64 * Q4_STEP_BYTES as u64,
            output_elements: 64 * 256,
        });
        for (index, token) in tokens.iter().enumerate() {
            let row = *token as usize;
            for step in 0..steps {
                let at = table
                    + (row / INTERLEAVE) * steps * INTERLEAVE * Q4_STEP_BYTES
                    + step * INTERLEAVE * Q4_STEP_BYTES
                    + (row % INTERLEAVE) * Q4_STEP_BYTES;
                let mut expected = [0_u32; 256];
                decode_block(
                    &registry,
                    &storage,
                    BlockInput {
                        bytes: &memory[at..at + Q4_STEP_BYTES],
                        offset: 0,
                        order: ScalarByteOrder::Little,
                    },
                    &mut expected,
                    &mut budget,
                )
                .expect("a Q4_K block");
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
