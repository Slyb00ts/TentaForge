// =============================================================================
// File: mod.rs
// Description: The NVIDIA backend's side of the Plugin ABI: what it declares, the C surface that
//              declares it, the state behind that surface, and the two ways it is hosted.
// Example: let tables = plugin::tables::tables();
// =============================================================================

//! The skeleton offers exactly the groups [`capability`] admits: core, telemetry/health, memory,
//! queues/events and the opened device identity (group 14). Every other group is absent. Memory
//! is real device memory on one CUDA card per device entry, through `crate::driver`; every
//! operation completes inside its own call, so the events it hands out are already complete.
//! Nothing here compiles or runs a kernel, so no `CoreInference` scope is confirmed.
//!
//! ## Where the `unsafe` is
//!
//! [`ffi`] dereferences the caller's pointers after checking them; `crate::driver::ffi` is the
//! CUDA driver boundary. Everything else in this module is safe Rust.

mod async_step;
pub mod capability;
mod card;
#[cfg(test)]
pub(crate) use card::test_cards_or_skip;
mod chained_greedy;
mod composition;
mod encode;
pub(crate) mod error;
mod executor;
mod ffi;
mod graph;
mod image_runs;
pub use graph::serial_fallbacks;
pub mod hosting;
mod identity;
mod model_load;

pub(crate) mod model_tables;
mod models;
pub(crate) mod nano;
pub use crate::nano_arena::{nano_head_bytes, nano_head_ends_drafts};
pub use crate::nano_group::nano_group_head_bytes;
pub(crate) use models::kernel_block_indices;
pub use models::workspace_pool_blocks;
pub use nano::{NANO_BLOCK_ROWS, NANO_RUN_WORDS, nano_prompt_call, nano_verify_rows};
mod pass_cost;
mod pinned_pool;
pub use pass_cost::{
    MUSE_GLIMMER_DFLASH_VERIFY, muse_glimmer_30b_shape, muse_glimmer_dflash_verify, pass_cost_of,
};
mod placement;
// the load series (ii) places through it; until then only its tests read it
#[allow(dead_code)]
mod placing;
pub(crate) mod runtime_overhead;
pub(crate) use placement::gemma4_engine_of;
pub(crate) use placement::muse_glimmer_engine_of;
#[cfg(test)]
pub(crate) use placement::planned_streamed_cut;
pub use placement::{
    GEMMA4_RIDER_ROWS, HYBRID_WIDE_MIN_CARD, NVIDIA_LONGEST_PROMPT_PASS,
    SEAT_RECORD_STATE_VALUE_BYTES, dense_mixed_pass, encoder_step_allocations, engine_pass_rows,
    one_budget_seat_records, packed_pass_ceiling, packed_pass_rows, packs_rewinding_prompts,
    pool_extent_blocks, prefill_call_rows, prefill_call_rule, prompt_cut_grid, rider_rows,
    seat_record_bytes, wide_pass_ceiling,
};
#[cfg(test)]
pub(crate) use placement::{StreamedCut, shape_repr_of, working_set_in_mode};
#[cfg(test)]
pub(crate) use precision::{PromptPassAnswer, effective};
pub use runtime_overhead::runtime_overhead_bytes;
#[cfg(test)]
pub(crate) use seats::{MapSpilled, NvidiaSeatPool, SpillRule};
pub(crate) use serving::q8_projections_only;
#[cfg(test)]
pub(crate) use span::{NvidiaResidentEngine, NvidiaTensorGroup, rank_order, stream_past_the_pool};
mod precision;
mod reason;
#[cfg(test)]
mod refusal_golden_tests;
pub(crate) mod resident_weights;
mod seats;
pub(crate) mod serving;
mod sharing;
mod span;
mod speech;
mod speech_patches;
pub mod tables;
mod voice;

/// A sealed arena's record by name, which a tensor group's rank reads its pieces by.
pub(crate) use model_load::{NVIDIA_DENSE_PROFILE_NAME, source_named};
/// The step logic's engine calls, which `crate::dense_step` answers for the dense llama engine.
pub(crate) use serving::speech_patches::SpeechSeat;
pub(crate) use serving::{
    NvidiaSpeechRegion, ServedPoolDevice, StepEngine, WidePass, empty_page_window, engine_failed,
};

#[cfg(test)]
mod hybrid_cut_card_tests;
/// The conformance matrix, behind the `matrix` feature: `tenta-conformance` is unshipped by design.
#[cfg(all(test, feature = "matrix"))]
mod matrix;
#[cfg(test)]
mod memory_parts_tests;
#[cfg(test)]
mod release_golden_tests;
#[cfg(test)]
mod speech_tests;
#[cfg(test)]
mod stream_chain_card_tests;
#[cfg(test)]
mod stream_chunk_run_card_tests;
#[cfg(test)]
mod stream_cut_card_tests;
#[cfg(test)]
mod stream_dflash_card_tests;
#[cfg(test)]
mod stream_group_card_tests;
#[cfg(test)]
mod stream_snapshot_card_tests;
#[cfg(test)]
mod stream_span_card_tests;
#[cfg(test)]
mod stream_store_card_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod vision_tests;
#[cfg(test)]
mod voice_tests;
#[cfg(test)]
mod voxcpm2_tests;
#[cfg(test)]
mod working_set_tests;

/// **Whether a model of resident profile `profile` runs on the hybrid engine** (one card's `engine::Engine`): the
/// mixed Qwen 3.x profiles.
#[must_use]
pub fn hybrid_card_profile(profile: &str) -> bool {
    model_load::PROFILE_NAMES[..4].contains(&profile)
}

/// **Whether a model of resident profile `profile` runs on the dense decoder** (`dense::DenseEngine`).
#[must_use]
pub(crate) fn dense_card_profile(profile: &str) -> bool {
    profile == model_load::NVIDIA_DENSE_PROFILE_NAME
}

/// **Whether a model of resident profile `profile` runs on the whole-input encoder** (`encoder::NvidiaEncoderEngine`).
#[must_use]
pub fn encoder_profile(profile: &str) -> bool {
    model_load::ENCODER_PROFILE_NAMES.contains(&profile)
}

/// **Whether a model of resident profile `profile` runs on the post-norm cross-encoder** (`post_norm::NvidiaPostNormEngine`).
#[must_use]
pub(crate) fn post_norm_profile(profile: &str) -> bool {
    profile == model_load::NVIDIA_POST_NORM_PROFILE
}
