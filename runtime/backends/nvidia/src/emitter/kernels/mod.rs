// =============================================================================
// File: mod.rs
// Description: The kernels the NVIDIA emitter writes. Each function returns the finished kernel
//              (image and descriptor); a kernel is registered only after its comparison with the CPU
//              reference (ADR-0059, decision 6).
// Example: mxfp4_gemm::mxfp4_w4a4_gemm(Target::Sm121a)
// =============================================================================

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
pub mod kquant_gemm;
pub mod kv_e4m3;
pub mod mxfp4_gemm;
pub mod mxfp4_gemm_s8;
pub mod mxfp4_quantize;
pub mod paged_flash;
pub mod paged_flash_decode;
pub mod paged_flash_split;
pub mod post_norm_kernels;
pub mod q4_0_gemm;
pub mod q8_gemm;
pub mod q8_gemm_f16;
pub mod recurrence;
pub mod recurrence_runs;
pub mod rms_norm;
pub mod rotary;
pub mod sampled_pick;
pub mod top_candidates;
pub mod vision_kernels;
pub mod vits_kernels;
pub mod whisper_kernels;
