// =============================================================================
// File: lib.rs
// Description: The backend-neutral half of a model engine's schedule: what a seat has folded and
//              which step may continue it, and what the rows of a pass are. Moved out of the AMD
//              engine slice by slice (TF-P02-077, B1) so every backend reads the same rules.
// Example: admit_step_base(false, seat, base, folded[seat])?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! **The rules, not the device.** Nothing here names a buffer, a queue or a program. An engine
//! keeps its seats' figures in a slice of `usize`, asks [`admit_step_base`] before it dispatches a
//! step, and records what the pass folded with [`settle_folds`] at the submission — the order the
//! AMD engine's tests pin.

/// **Tokens in one group of the chunked delta rule**, for every backend with a recurrence (AMD's mixed engine, and the
/// FLA-chunked prompt rule of Spark's design of 2026-11-21): its groups start at multiples of this in absolute position,
/// so a prompt dispatch of a recurrent model starts at one, and a row's bits depend on its position in the group (a cut
/// at a position that is not a multiple of this changes about half of the rows and the whole state).
pub const DELTA_GROUP_TOKENS: usize = 16;

pub mod byte_input;
pub mod dense;
pub mod fold;
pub mod geometry;
pub mod graph;
pub mod image_rows;
pub mod imrope;
pub mod layer_prices;
pub mod manifest;
pub mod mixed;
pub mod nano_tower;
pub mod nemochonk;
pub mod pass;
pub mod pipeline;
pub mod plane;
pub mod planner;
pub mod pool_turns;
pub mod qsa;
pub mod rotary;
pub mod routed;
pub mod seat;
pub mod shared_kv;
pub mod stream;
pub mod tower_walk;

pub use fold::{FOLDED_UNKNOWN, admit_step_base, settle_folds};
