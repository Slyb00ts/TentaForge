// =============================================================================
// File: mod.rs
// Description: The gfx1201 kernels this tool writes. Each module holds the tile shape, the wave count and the register allocation of its kernel, which is the tuning of this target and belongs with the target rather than with any model.
// Example: kernels::norm_row::write(kernels::norm_row::Shape::Length)
// =============================================================================

pub mod activation;
pub mod affine_w4a8;
pub mod argmax;
pub mod attention_decode;
pub mod attention_decode_fused;
pub mod attention_decode_int4;
pub mod attention_decode_rows;
pub mod attention_flash;
pub mod attention_flash_fp8;
pub mod attention_flash_fp8_cache;
pub mod attention_flash_wide;
pub mod attention_fp8;
pub mod attention_grid_merge;
pub mod attention_wide_rows;
pub mod chain_ids;
pub mod copy_flat;
pub mod delta_chunked;
pub mod delta_split;
pub mod delta_wmma;
pub mod dense_fp8;
pub mod dflash_conv;
pub mod dspine;
pub mod embed_bf16;
pub mod embed_q4;
pub mod embed_q5;
pub mod embed_q6;
pub mod embed_q8;
pub mod exchange_bf16;
pub mod exchange_flags;
pub mod fp8_channel;
pub mod gemm_bf16;
pub mod gemm_f16_blocked;
pub mod gemm_mxfp4;
pub mod gemm_mxfp4_streamed;
pub mod gemm_nvfp4;
pub mod gemm_q4;
pub mod gemm_q4_0_blocked;
pub mod gemm_q6;
pub mod gemm_q8;
pub mod gemma4;
pub mod gemv;
pub mod graph_common;
pub mod graph_conv;
pub mod graph_gather;
pub mod graph_math;
pub mod graph_pool;
pub mod graph_resize_linear;
pub mod graph_transcend;
pub mod graph_unary;
#[cfg(test)]
pub mod lane;
pub mod lone_row_q4k;
pub mod mask_words;
pub mod mlx_affine;
pub mod moe;
pub mod muse_glimmer;
pub mod mx_quantize;
pub mod mxfp4_w4a8;
pub mod nano_bf16_experts;
pub mod nano_bf16_product;
pub mod nano_book_product;
pub mod nano_coarse;
pub mod nano_expert_tiles;
pub mod nano_grid_product;
pub mod nano_head;
pub mod nano_int8;
pub mod nano_int8_codes;
pub mod nano_live;
pub mod nano_pick;
pub mod nano_picked;
pub mod nano_product;
pub mod nano_product_tiles;
pub mod nano_recurrent;
pub mod nano_rows;
pub mod nano_sample;
pub mod nano_sparse;
pub mod nano_staged;
pub mod nano_step;
pub mod nano_tower;
pub mod nano_unsure;
pub mod norm_row;
pub mod phases;
pub mod post_norm;
pub mod q4_0_w4a8;
pub mod q4k_int8;
pub mod q4k_step;
pub mod qsa;
pub mod recurrence;
pub mod rerank;
pub mod rotary_half;
pub mod rotary_int4;
pub mod sampled_pick;
pub mod sampling;
pub mod small;
pub mod speculative_pick;
pub mod stream;
pub mod sync_probe;
pub mod top_k;
pub mod vits;
pub mod vox;
pub mod w4a8;
#[cfg(test)]
pub mod wave;
pub mod whisper;

/// **How many positions one block of the key and value cache holds.**
///
/// The one number the host's pool, its block table and every kernel that reads the cache are cut
/// by, bound to `chunk.rs`'s `BLOCK_POSITIONS` by the constant table so the two cannot drift.
///
/// Sixteen is a floor the instruction set sets, not a compromise. `attention_flash` reads a tile of
/// sixteen positions a wave through `global_load_tr_b128`, and a block smaller than the tile would
/// break one coalesced read into sixteen, which is the read that kernel exists to have. Larger
/// blocks cost memory that nobody uses: a block spans every layer, so at two hundred and fifty-six
/// positions one block of `bielik-7b` is thirty-two megabytes and a short request burns all of it.
pub const BLOCK_POSITIONS: u32 = 16;

/// **A block of a power-of-two positions, because two kernels index it by shifting.**
///
/// `attention_wide` and `attention_wide_tiled` turn a position into `entry * BLOCK_POSITIONS +
/// (position & (BLOCK_POSITIONS - 1))` using `trailing_zeros()` as the shift and `- 1` as the mask.
/// Both are correct for a power of two and silently wrong for anything else — the mask would keep
/// bits the shift already consumed, and reads would land in the wrong block with no refusal
/// anywhere. A critic pointed out the derivation had no such guard.
const _: () = assert!(
    BLOCK_POSITIONS.is_power_of_two(),
    "the block-table kernels index a block by shifting, which needs a power of two"
);
