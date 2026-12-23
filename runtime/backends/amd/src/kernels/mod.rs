// =============================================================================
// File: mod.rs
// Description: Exact native kernel families implemented by the AMD backend.
// Example: chunk::NativePrefillEngine::new(weights, layers, epsilon, feed_forward, shape)
// =============================================================================

pub(crate) mod access_table;
pub mod affine;
#[cfg(test)]
mod affine_product_device_tests;
pub mod append_room;
#[cfg(test)]
mod append_room_device_tests;
pub mod catalogue;
pub mod chunk;
/// The dense engine's share programs against the whole model's on the card (ADR-0049 S24-7b): a
/// harness `examples/qwen38-ops.rs` runs under the `conformance` feature and the FP8 cache's card
/// test runs over that cache.
#[cfg(any(test, feature = "conformance"))]
pub mod dense_shares;
pub mod dflash;
pub mod draft_head;
pub mod drafter;
pub mod dspine;
pub mod fp8_channel;
#[cfg(test)]
mod fp8_channel_device_tests;
pub(crate) mod fresh_reads;
#[cfg(test)]
mod fresh_reads_device_tests;
// which packets of a chain acquire: the dispatches' stated ranges (2026-12-08)
pub(crate) mod fences;
pub mod gemm;
// the engine core of Gemma 4 (ADR-0016 amendment of 2026-12-02, slice 5); the Plugin ABI's road to it is the next step
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) mod gemma4;
#[cfg(test)]
mod gemma4_device_tests;
#[cfg(test)]
pub(crate) mod gemma4_engine_device_tests;
#[cfg(test)]
mod gemma4_fp8_prompt_device_tests;
#[cfg(test)]
mod gemma4_gelu_device_tests;
#[cfg(test)]
mod gemma4_head_norm_device_tests;
#[cfg(test)]
mod gemma4_norm_fold_device_tests;
pub mod group;
pub mod int4_attention;
pub mod kv_ring;
#[cfg(test)]
mod muse_glimmer_formats_device_tests;
#[cfg(test)]
mod muse_glimmer_kernels_device_tests;
pub(crate) mod nemochonk;
/// The longest seat of the NemoChonk Nano pair: a host holds an unwritten window to it.
pub use nemochonk::SEAT_POSITIONS as NEMOCHONK_SEAT_POSITIONS;
pub mod pass_hist;
pub(crate) mod phases;
pub(crate) mod piper;
#[cfg(test)]
mod piper_device_tests;
#[cfg(test)]
pub(crate) mod piper_reference;
pub mod plan;
pub mod post_norm;
#[cfg(test)]
pub(crate) mod post_norm_device_tests;
pub mod precision;
pub mod prefill;
pub mod product;
pub mod program;
#[cfg(test)]
mod q4_0_product_device_tests;
#[cfg(test)]
mod q4_residual_device_tests;
pub(crate) mod q4k_int8;
#[cfg(test)]
mod q4k_int8_device_tests;
#[cfg(test)]
mod q4k_step_device_tests;
pub mod qwen;
pub(crate) mod remote;
pub mod rerank;
pub mod resident;
pub mod ring_cache;
pub mod ring_copy;
pub mod ring_queue;
#[cfg(test)]
mod ring_records_device_tests;
pub(crate) mod round_clock;
pub mod sampling;
pub mod schedule;
pub mod selection;
pub(crate) mod slot_copies;
pub mod split;
pub mod stage;
pub(crate) mod stamp;
pub mod stream;
pub(crate) mod suppressed;
/// The W4A8 int8 expert product's programs on their own runner (TF-P02-138 F3a; not serving yet).
pub mod w4a8;
/// The diagnostic stamps' restart (TF-P02-127): see [`stamp::restart`].
pub use stamp::restart as restart_gpu_stamps;
#[cfg(test)]
mod argmax_pick_device_tests;
#[cfg(test)]
mod attention_spread_device_tests;
pub(crate) mod deep_store;
#[cfg(all(test, feature = "amd"))]
mod delta_split_device_tests;
#[cfg(test)]
mod delta_state_f16_device_tests;
#[cfg(test)]
mod dense_fp8_device_tests;
#[cfg(test)]
mod dense_interleave_device_tests;
#[cfg(test)]
mod dense_lone_row_device_tests;
#[cfg(test)]
mod dspine_device_tests;
#[cfg(test)]
mod dspine_draft_device_tests;
#[cfg(test)]
mod embed_gather_q4_device_tests;
#[cfg(test)]
mod exchange_bf16_device_tests;
#[cfg(test)]
mod fp8_quantize_device_tests;
#[cfg(test)]
mod lone_row_device_tests;
#[cfg(test)]
mod muse_dflash_device_tests;
#[cfg(all(test, feature = "amd"))]
mod qwen4_attention_device_tests;
#[cfg(all(test, feature = "amd"))]
mod qwen4_gate_device_tests;
#[cfg(all(test, feature = "amd"))]
mod qwen4_qsa_device_tests;
#[cfg(all(test, feature = "amd"))]
mod qwen4_route_device_tests;
#[cfg(test)]
mod rotary_imrope_device_tests;
#[cfg(test)]
mod routed_attention_device_tests;
#[cfg(test)]
mod routed_decode_device_tests;
#[cfg(test)]
mod routed_experts_device_tests;
#[cfg(test)]
mod sampled_pick_device_tests;
#[cfg(test)]
mod slot_arena_device_tests;
#[cfg(test)]
mod speculative_pick_device_tests;
#[cfg(test)]
mod split_arena_device_tests;
#[cfg(test)]
mod sync_probe_device_tests;
pub mod tiers;
pub(crate) mod transfer;
pub mod verify_attention;
pub mod vision_model;
pub(crate) mod vision_tower;
#[cfg(test)]
mod vision_tower_device_tests;
pub(crate) mod voxcpm2;
#[cfg(test)]
mod voxcpm2_device_tests;
#[cfg(test)]
mod voxcpm2_engine_tests;
#[cfg(test)]
mod w4a8_decode_device_tests;
#[cfg(test)]
mod w4a8_device_tests;
pub mod whisper;
#[cfg(test)]
mod whisper_device_tests;
pub(crate) mod whisper_runner;
pub mod wmma;
pub mod working;
