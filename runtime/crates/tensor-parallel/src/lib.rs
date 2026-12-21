// =============================================================================
// File: lib.rs
// Description: Universal tensor parallelism (ADR-0049) for any number of devices: the partition
//              core, the planner's contract over a topology description, and the device-agnostic
//              tensor-group runtime on the collectives crate, with an in-process emulation
//              transport for bug finding on the CPU.
// Example: let shares = tenta_tensor_parallel::partition::floor_partition(68, 3)?;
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

//! `tenta-tensor-parallel` holds what ADR-0049 fixes before any kernel is written for more than
//! two cards (slices S24-1 and S24-2):
//!
//! - [`partition`]: the floor partition of indivisible units, the balanced rank-tree sum, the
//!   canonical-depth reference, the unit partitions of feed-forward rows, recurrent value heads,
//!   attention query heads and vocabulary tiles, the key-head × sequence-slice grid, and the
//!   E4M3 exchange codes. Pure arithmetic, groups of 1 to [`partition::MAX_TENSOR_RANKS`] cards.
//! - [`description`]: the operator's topology description as text (devices, machines, links with
//!   or without a measurement, measured passes) and, for a dry run, the model and context target.
//! - [`planner`]: the planner's contract — a topology description in; islands, a tensor degree
//!   and attention layout per island, pipeline stages only when the model fits no island, and
//!   data-parallel replicas otherwise, out. Mixed GPU targets are refused; mixed memory follows the
//!   smallest card. Fit first, then measured pass times; never a predicted speed.
//! - [`group`]: a tensor group as a `tenta_collectives::Communicator` over a rank-tree topology —
//!   membership, rank, epoch, fencing — whose all-reduce is the collectives crate's canonical
//!   schedule executed by its own `execute_schedule`, one-shot or two-shot, in the exchange
//!   precision the ABI 22 plan's `tensor-parallel-exchange` row names.
//! - [`exchange`]: which all-reduce algorithm a group runs for a pass (slice S24-9) — the two-shot
//!   slices, the pass classes a startup measurement times, the choice from those measured times,
//!   and the link figures a measured pair gives the planner's description.
//! - [`drafter`]: where a speculative drafter runs in a group of any size (slice S24-10) — its
//!   body on the last rank, its head over every card, its feed-forwards over rank zero and the
//!   drafter's card, and which card raises and which waits on each handoff of a split draft.
//! - [`emulation`]: an in-process transport that runs `N` ranks as `N` threads, so the group's
//!   logic for `N > 2` is exercised on the CPU.
//! - [`residency`]: sharded residency (slice S24-4) — which bytes of a model's weight arena each
//!   rank holds, read off the manifest by the host's span ledger and the planner and off the
//!   engine's planes by the AMD backend, which refuses a load whose two disagree.
//!
//! **The measurement rule (ADR-0049 decision 1).** Nothing here is a speed or correctness claim
//! for a group of more than two devices: the emulation finds bugs and proves nothing about speed,
//! and every `N > 2` composition is *unverified on hardware* until it has run on real cards.
//!
//! **What does not change.** The serving composition calls the planner for a span since S24-11:
//! `--devices` (with `--span tensor`, a tensor group; without, one card a stage) is planned as a
//! declared composition over the probed cards and the operator's [`description`], and the plan is
//! printed; the load begins on the plan's first device and the rest are its peers, which for the
//! pair is exactly the order it always was. The pair's partitions, exchange, speed and bits (the
//! exact-path identity answers) are what they were. The AMD backend's own pair road is untouched;
//! slices S24-4 to S24-10 move it onto these rules (S24-4, sharded residency, has).

pub mod description;
pub mod drafter;
pub mod emulation;
pub mod error;
pub mod exchange;
pub mod flags;
pub mod group;
pub mod nemochonk;
pub mod partition;
pub mod planner;
pub mod residency;

pub use error::{TensorParallelError, TensorParallelResult};
