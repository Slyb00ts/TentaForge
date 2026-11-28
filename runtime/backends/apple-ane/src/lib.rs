// =============================================================================
// File: lib.rs
// Description: Apple Neural Engine through public Core ML: a model writer and a compile/load/predict path.
// Example: let compiled = CoreMlCompiledModel::compile(path)?; let model = CoreMlModel::load(&compiled, units)?
// =============================================================================
//! The Neural Engine has no public ISA or queue; Core ML is the only public way to it, and it
//! decides per operation where a model runs (`ARCHITECTURE.md` §11.3, `ManagedGraphAccelerator`).
//! This crate is the smallest tested path from Rust to a Core ML prediction (`TF-P02-075`); it is
//! not registered behind the Plugin ABI and declares no capabilities.
//!
//! The model writer, the strided-layout checks and the half conversion compile everywhere, so the
//! workspace gate tests them on Linux. The Core ML modules exist only on an `aarch64` Apple target
//! with the `apple-ane` feature.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod error;
#[cfg_attr(
    not(all(
        feature = "apple-ane",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
mod layout;
pub mod program;

#[cfg(all(
    feature = "apple-ane",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod ffi;

#[cfg(all(
    feature = "apple-ane",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub mod model;

#[cfg(all(
    feature = "apple-ane",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "apple-ane",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
pub const BACKEND_AVAILABLE: bool = false;

/// `false` until the backend is registered behind the Plugin ABI as a `ManagedGraphAccelerator`.
pub const CAPABILITIES_IMPLEMENTED: bool = false;

#[cfg(test)]
mod tests;

#[cfg(all(
    test,
    feature = "apple-ane",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod device_tests;
