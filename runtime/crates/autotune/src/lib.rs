// =============================================================================
// File: lib.rs
// Description: The autotuning cache: chapter 13's eleven-component key, entries that exist only
//              under `ADR-0003`, and a choice made only among candidates the kernel registry
//              produced.
// Example: cache.choose(&key, &LegalCandidates::of(&registry, &kernel_key)?)?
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

//! Autotuning produces numbers, and in this project a number is a claim with a shape.
//!
//! **Every number here goes through `tenta-telemetry`.** There is no statistics code in this crate:
//! no mean, no deviation, no Student table, no threshold literal. `MeanStatistics::over` computes
//! the mean and the `n - 1` deviation and reads `t` from the one table in the workspace;
//! `MeasurementProtocol::PARITY_GATE_SHORT` is the only profile and its fields are private, so a
//! looser one is not a configuration option. What this crate owns is *when* a number becomes an
//! entry, and that is [`AutotuneEntry::admit`].
//!
//! **An autotuning number cannot be quoted as a gate number.** An entry holds a
//! `DiagnosticObservation`, and `tenta-telemetry` has no conversion from one of those to a
//! `GateResult` — see the compile-failing doctest on [`AutotuneEntry`].
//!
//! **A single run is not a result.** Ten counted trials are required, and fewer than two cannot
//! even produce statistics: the deviation divides by `n - 1`. There is no constructor here taking a
//! mean and a spread as bare numbers, so an entry cannot carry a number no trial produced.
//!
//! **A number measured on one configuration is not used for another.** All eleven components of
//! chapter 13's key are in [`AutotuneKey`], the five validity conditions are read back off that one
//! list, and a stale entry is refused with the condition that changed.
//!
//! **A candidate is chosen only from the legal set.** [`LegalCandidates`] is built from
//! `tenta_kernels::KernelRegistry` and from nowhere else.
//!
//! ## Dependency direction
//!
//! `autotune -> {kernels, telemetry, device} -> quant -> core-types`. No edge to any backend, none
//! to `serving`, and none to `tenta-compiler`; a test reads the manifest and compares the whole
//! dependency set against an exact list.
//!
//! ## What this crate does not do
//!
//! It does not run anything on a device. The workload handed to [`AutotuneHarness::collect`] is the
//! caller's, and on this card there is no execution path to give it — `TF-P02-009` owns submission
//! and `TF-P02-029` owns the AMD backend. The protocol, the admission and the cache are complete
//! and tested; what has been measured through them so far is host-side work, and the evidence says
//! so rather than implying a kernel was timed.

pub mod cache;
mod canonical;
pub mod entry;
pub mod error;
pub mod harness;
pub mod key;

#[cfg(test)]
mod tests;

pub use cache::{AutotuneCache, LegalCandidates};
pub use entry::AutotuneEntry;
pub use error::{AutotuneRefusal, AutotuneResult, ValidityCondition};
pub use harness::{AutotuneHarness, TrialOutcome, TrialRole};
pub use key::{
    AutotuneKey, BackendVersion, DeviceFingerprint, KeyComponent, PowerMode, StateEncodingContext,
    ValidityConditions,
};
