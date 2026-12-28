// =============================================================================
// File: mod.rs
// Description: The kernels the NVIDIA emitter writes. Each function returns the finished kernel
//              (image and descriptor); a kernel is registered only after its comparison with the CPU
//              reference (ADR-0059, decision 6).
// Example: mxfp4_gemm::mxfp4_w4a4_gemm(Target::Sm121a)
// =============================================================================

/// **How many entries past a row's last mapped block NVIDIA's attention reads in a block table** (the bound
/// `tenta_cache::BlockTable::SLACK_ENTRIES` holds every backend to): none. Every kernel that walks a row clamps the
/// position to the row's last before it loads the entry: `paged_flash_prompt` (paged_flash.rs, `min(pos, kmax - 1)` before
/// the entry), `paged_flash_decode` (paged_flash_decode.rs, the same) and `paged_flash_split` (paged_flash_split.rs, the
/// hoisted entries `min(block, (kmax - 1) >> 4)`); the drafter reads its own ring, never the table.
pub const TABLE_ENTRIES_READ_PAST: usize = 0;

// **Held to the shared table's bound in every build** (ADR-0069's one table): a kernel that reads further past a row
// than the table's slack fails to compile here, not on a card.
const _: () = assert!(
    tenta_cache::capacity::BlockTable::SLACK_ENTRIES
        .checked_sub(TABLE_ENTRIES_READ_PAST)
        .is_some(),
    "NVIDIA's attention reads past a row further than the block table's slack"
);

pub mod argmax;
pub mod asr_kernels;
pub mod attention;
pub mod attention_prep;
pub mod bf16_gemm;
pub mod delta_group;
pub mod dflash;
pub mod elementwise;
pub mod embedding_gather;
pub mod encoder_attention;
pub mod encoder_elementwise;
pub mod encoder_flash;
pub mod f16_gemm;
pub mod gemma4_head;
pub mod gemma4_kernels;
pub mod gemma4_projection;
pub mod graph_conv_mma;
pub mod graph_program;
pub mod greedy_pick;
pub mod imrope;
#[cfg(test)]
mod interpreter;
pub mod k_slices;
pub mod kquant_gemm;
pub mod kv_e4m3;
pub mod muse_glimmer_kernels;
pub mod mxfp4_gemm;
pub mod mxfp4_gemm_s8;
pub mod mxfp4_quantize;
pub mod nano_chain;
pub mod nano_prefill;
pub mod nano_product;
// the engine that runs it is Linux and Windows only
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) mod nano_tower;
pub mod nemochonk;
pub mod paged_flash;
pub mod paged_flash_decode;
pub mod paged_flash_split;
// the engine that runs it is Linux and Windows only
#[cfg_attr(
    not(any(target_os = "linux", target_os = "windows")),
    allow(dead_code, unused_imports)
)]
pub(crate) mod pair_product;
pub mod post_norm_kernels;
pub mod q4_0_gemm;
pub mod q4k_token_gemm;
pub mod q8_gemm;
pub mod q8_gemm_f16;
pub mod recurrence;
pub mod recurrence_runs;
pub mod rms_norm;
pub mod rotary;
pub mod sampled_pick;
pub mod speculative_pick;
pub mod stream_ngram;
pub mod stream_qsa;
pub mod stream_residual;
pub mod stream_routed;
pub mod top_candidates;
// the engine that runs it is Linux and Windows only
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) mod tower_attention;
pub mod vision_kernels;
pub mod vits_kernels;
// the engine that runs it is Linux and Windows only
#[cfg_attr(not(any(target_os = "linux", target_os = "windows")), allow(dead_code))]
pub(crate) mod voxcpm2;
pub mod whisper_kernels;
