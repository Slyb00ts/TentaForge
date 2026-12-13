// =============================================================================
// File: lib.rs
// Description: The disk tier a backend streams weights from (ADR-0040), backend-neutral: the
//              unnamed spill file, the page-aligned buffer it is read into, the per-leaf check
//              against the manifest before a device may read a staged layer, and the two-slot
//              handoff ledger, and the order of the two card slots a layer kept in host memory is
//              copied through while the device computes. Moved out of the AMD backend so the Metal engine streams with the
//              same code (TF-P02-077, Q9 step 2).
// Example: let mut spill = SpillFile::create(directory, bytes)?;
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

//! **No device here.** A backend places the slots in its own memory and calls [`stage_into`] with
//! a slot's bytes (or [`stage_in_place`] where the unit was read straight into the slot); this crate reads the file, checks the leaves and keeps the handoff rule. What
//! the rule protects — that no device reads a slot while it is rewritten — the backend keeps by
//! calling [`SlotLedger::submitting`] and [`SlotLedger::completed`] around its own submissions.

mod card_slots;
mod file;
mod ledger;
mod stage;

pub use card_slots::{CARD_SLOTS, CardSlots, PassFailure, SlotTurn};
pub use file::{AlignedBytes, CachedSpillFile, SPILL_PAGE, SpillFile};
pub use ledger::{STAGING_SLOTS, SlotLedger};
pub use stage::{
    DiskUnit, MAX_VERIFY_THREADS, Poison, READ_THREADS, StagedLeafMismatch, StagedTensor,
    StreamingRefused, refused, stage_in_place, stage_into,
};

#[cfg(test)]
mod tests;
