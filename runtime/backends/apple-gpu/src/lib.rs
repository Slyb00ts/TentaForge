// =============================================================================
// File: lib.rs
// Description: Apple GPU backend: Metal device, allocation ledger, run-time kernels, and the plugin
//              registered behind the Plugin ABI (memory, queues/events, placement, model load).
// Example: hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================
//! The device-facing modules exist only where Metal does: on an `aarch64` Apple target with the
//! `apple-gpu` feature. Shapes, refusals and the plugin layer compile everywhere, so the workspace
//! gate tests them on Linux too; off Apple the plugin has no device (`platform`), declares
//! nothing, and the registry refuses its tables.
//!
//! **Behind the Plugin ABI (`TF-P02-077`).** [`plugin::tables`] offers core, telemetry, memory,
//! queues/events, placement capabilities (group 18) and the model artifact load group (13);
//! [`capability`] declares them from the opened Metal device's own facts. A sealed model's arena
//! is loaded into one Metal buffer and verified against its manifest (`model_load`), but no model
//! execution group is offered: no engine is cut and nothing is stepped through the ABI yet, and
//! the kernels in `kernels` are reached on the device side only.
#![deny(unsafe_code)]
#![deny(unsafe_op_in_unsafe_fn)]

pub mod attest;
pub mod capability;
pub mod diagnostics;
pub mod dspine;
mod encoder_layout;
pub mod error;
pub mod executor;
// The `dump-features` recorder is host code (its tests run everywhere); only the hybrid engine,
// built where Metal is, records into it.
#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
mod feature_dump;
mod graph_host;
pub mod host_alloc;
pub mod hosting;
mod load_check;
mod model_load;
mod placement;
mod platform;
pub mod plugin;
mod precision;
mod reason;
pub mod refusal;
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod selftest;
// VoxCPM2's buffers and their price: the price is asked on every build, the Metal engine allocates them on Apple's
pub mod shape;
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod voxcpm2_price;
// NemoChonk Nano's, by the same rule
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod nano_order;
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod nano_price;
// the Stream program's host half is read by the Metal platform's cut, which a non-Apple build does not compile
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod stream_program;
// the Stream program's kernel shapes, the shapes of its indexer, its attention over the selected blocks and its n-gram
// layer, and the host's decode of the staged side rows: host code read by its Metal dispatches (`stream_kernels`) and its
// engine (`hybrid::stream`), which a non-Apple build does not compile
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod stream_pass_shape;
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod stream_shape;
#[cfg_attr(not(all(feature = "apple-gpu", target_os = "macos")), allow(dead_code))]
mod stream_side_rows;
mod tiers;
mod transfer_image;

pub use host_alloc::HostAllocator;
pub use hosting::{
    APPLE_GPU_BACKEND_NAME, default_physical_device, hosted, in_process_adapter, register,
    serve_worker,
};
pub use platform::default_device_facts;

mod ffi;
mod keep_warm;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub mod device;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub mod kernels;

/// **Encodes a dispatch of a group of independent ones** (the dense and the hybrid pass, `kv_stream`): the first of the
/// group behind a barrier, the rest unordered, so the group's dispatches (one a run) may run side by side.
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
macro_rules! encode_grouped {
    ($batch:expr, $first:expr, |$set:ident| $body:expr) => {
        if std::mem::take(&mut $first) {
            $batch.encode(move |$set| $body)?;
        } else {
            $batch.encode_unordered(move |$set| $body)?;
        }
    };
}

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod engine;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod kv_stream;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod hybrid;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod pass_scratch;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_engine;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_ops_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_softmax_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_conv_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_operand_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_gap_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_chain_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_resize_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_byte_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod graph_pad_tests;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod encoder;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod seats;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod pool_view;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod pool_spill;

#[cfg_attr(
    not(all(
        feature = "apple-gpu",
        any(target_os = "macos", target_os = "ios"),
        target_arch = "aarch64"
    )),
    allow(dead_code)
)]
mod pool_copies;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod vits;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub use vits::PiperVoice;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod nano;
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod voxcpm2;
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod whisper;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod vision;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod post_norm;

// the Stream program's own kernels (TF-P02-140 phase 3, slice 3): read by its device tests until the engine of slice 5
#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
#[allow(dead_code)]
mod stream_kernels;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod vision_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod post_norm_tests;
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod voxcpm2_tests;
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod whisper_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod vits_tests;

#[cfg(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
)))]
pub const BACKEND_AVAILABLE: bool = false;

/// `false` until the backend serves a token through the Plugin ABI. It is registered and serves
/// memory, queues, placement and model loads, which is not a complete backend.
pub const CAPABILITIES_IMPLEMENTED: bool = false;

#[cfg(test)]
mod refusal_golden_tests;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod plugin_tests;

#[cfg(test)]
mod seats_tests;

#[cfg(test)]
mod precision_tests;

#[cfg(test)]
mod load_check_tests;

#[cfg(test)]
mod model_load_tests;

#[cfg(test)]
mod tiers_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod dispatch_floor_device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod test_support;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod plugin_device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod model_device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod real_model_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod token_int8_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod encoder_device_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod dspine_device_tests;
#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod judged_pick_tests;

#[cfg(all(
    test,
    feature = "apple-gpu",
    any(target_os = "macos", target_os = "ios"),
    target_arch = "aarch64"
))]
mod host_backings;
