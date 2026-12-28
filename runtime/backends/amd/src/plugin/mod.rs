// =============================================================================
// File: mod.rs
// Description: This backend's side of the Plugin ABI: what it declares, the C surface that declares
//              it, the state behind that surface, and the two ways it is hosted.
// Example: let mut original = HostedBackendConstruction::prepare();
//          plugin::hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================

//! `TF-P02-011` built the boundary and `TF-P02-028` tested it with a second backend. This module is
//! the first half of `TF-P02-029`: the AMD KFD/AQL path reached through that boundary rather than
//! through a crate dependency.
//!
//! ## What this module is, and what it is not yet
//!
//! It offers exactly the groups [`capability`] honestly admits, and no others: core, memory,
//! telemetry/health, queues/events, executable, the opened device identity of ADR-0031 and — since
//! ADR-0034 Stage 1 — the ABI 9 model artifact load group, implemented in [`resident`] over
//! `kernels::plan` and the two engines. The presence of each follows `predicates_of` reading the
//! declaration, and `the_declaration_admits_exactly_the_groups_the_tables_offer` is what keeps the
//! two from drifting. `evidence/TF-P02-029/capability-list.md` records the reasons the two absent
//! groups were absent, and the earliest of them no longer applies.
//!
//! Nothing in `runtime/tools/tenta` calls this module yet. The direct path stays alive and measured
//! until the ABI path has passed conformance and a frozen-token verification, which is the order the
//! card's own risk section requires and the reason a migration of twenty-four thousand lines is not
//! one change; ADR-0034 Stage 3 is where the switch is made.
//!
//! ## Where the `unsafe` is
//!
//! Four places, and all of them say why. [`ffi`] dereferences the caller's pointers after checking
//! them; [`executor`] carries one `Send` claim about a KFD mapping; [`resident`] restates that
//! same claim for the engine and for a load's cut arena, which are mappings of the same kind; and
//! `graph` restates it once more for a tensor-graph load's buffers and queue (TF-P02-080 S6-AMD-2).
//! Everything else in this module is safe Rust over values those three produced.

pub(crate) mod async_step;
pub mod capability;
pub(crate) mod drafter_holdings;
pub mod error;
pub mod executor;
mod ffi;
pub(crate) mod graph;
pub(crate) mod graph_queue;
pub mod hosting;
pub mod identity;
pub(crate) mod image_rows;
pub(crate) mod import_miss;
pub(crate) mod nano;
pub mod pipeline;
pub(crate) mod placement;
pub(crate) mod precision;
pub(crate) mod reason;
pub mod resident;
pub(crate) mod seat_cards;
pub(crate) mod seat_images;
pub(crate) mod snapshot_cards;
pub(crate) mod speech_patches;
pub(crate) mod store_cards;
pub mod tables;
mod tensor;
pub(crate) mod transfer_async;
pub(crate) mod transfer_image;
pub(crate) mod unit_tiers;
pub(crate) mod voice;

#[cfg(test)]
pub mod matrix;

#[cfg(test)]
mod graph_card_tests;

#[cfg(test)]
mod graph_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod async_card_tests;
#[cfg(test)]
mod chained_card_tests;
#[cfg(test)]
mod decode_activation_card_tests;
#[cfg(test)]
mod dense_disk_tier_card_tests;
#[cfg(test)]
mod dense_fp8_cache_card_tests;
#[cfg(test)]
mod dense_oracle_card_tests;
#[cfg(test)]
mod dense_store_card_tests;
#[cfg(test)]
mod device_ledger_card_tests;
#[cfg(test)]
mod disk_tier_card_tests;
#[cfg(test)]
mod encoder_one_budget_card_tests;
#[cfg(test)]
mod encoder_pricing_card_tests;
#[cfg(test)]
mod exchange_bf16_card_tests;
#[cfg(test)]
mod fp8_prompt_card_tests;
#[cfg(test)]
mod gemma4_chunk_run_card_tests;
#[cfg(test)]
mod gemma4_verify_card_tests;
#[cfg(test)]
mod greedy_card_tests;
#[cfg(test)]
mod head_skip_card_tests;
#[cfg(test)]
mod host_tier_card_tests;
#[cfg(test)]
mod hybrid_cut_card_tests;
#[cfg(test)]
mod kv_budget_card_tests;
#[cfg(test)]
mod nano_card_tests;
#[cfg(test)]
mod nano_picture_card_tests;
#[cfg(test)]
mod nano_tier_card_tests;
#[cfg(test)]
mod one_budget_records_card_tests;
#[cfg(test)]
mod ordinary_busy_card_tests;
#[cfg(test)]
mod post_norm_card_tests;
#[cfg(test)]
mod prompt_tail_card_tests;
#[cfg(test)]
mod prompt_width_card_tests;
#[cfg(test)]
mod qwen4_card_tests;
#[cfg(test)]
mod refusal_golden_tests;
#[cfg(test)]
mod refusal_routing_tests;
#[cfg(test)]
mod rewinding_store_card_tests;
#[cfg(test)]
mod routed_card_tests;
#[cfg(test)]
mod seat_image_card_tests;
#[cfg(test)]
mod seat_lifecycle_card_tests;
#[cfg(test)]
mod split_drafter_card_tests;
#[cfg(test)]
mod trap_handler_card_tests;
#[cfg(test)]
mod vision_card_tests;
#[cfg(test)]
mod voice_card_tests;
#[cfg(test)]
mod working_parts_card_tests;

pub use error::{AmdHandleKind, AmdPluginRefusal, AmdPluginResult};
pub use hosting::AMD_BACKEND_NAME;
#[cfg(test)]
pub use matrix::AmdWorld;
pub use nano::{NANO_BLOCK_ROWS, NANO_CUT_RUNS, NANO_LONE_ROWS};
