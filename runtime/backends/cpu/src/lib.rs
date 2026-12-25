// =============================================================================
// File: lib.rs
// Description: The CPU backend: a second adapter behind the same versioned C ABI as the first, and
//              the instrument that says whether that ABI is a boundary or a shape.
// Example: let mut original = HostedBackendConstruction::prepare();
//          hosting::hosted(&mut registry, policy, &mut original);
// =============================================================================
#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)
)]

//! This backend exists to be a *test of the abstraction*. It executes real arithmetic on real
//! inputs, it is reached only through `TF-P02-011`'s versioned C ABI, and it declares exactly the
//! capabilities its function tables cover. Where it could not be expressed through that ABI, the
//! gap is written down in [`host`] and in `evidence/TF-P02-028/abi-gaps.md` rather than worked
//! around here.
//!
//! ## What it declares
//!
//! [`capability::cpu_capabilities`] states what this device is, and
//! [`capability::declared_predicates`] hands that to the ABI's own presence rule,
//! [`tenta_device::plugin::registry::predicates_of`]. What comes back is memory and copy, memory
//! caps, core inference and state binding — and nothing else. No event caps, because every
//! operation of this backend finishes inside its own call; no durable attempt query or dedupe, no
//! state encoding, no tiering, no persistent tier, no batch mutation, no managed graph, nothing
//! distributed.
//!
//! The declaration is read off the *device*, never off the function tables. A declaration derived
//! from the tables agrees with them by construction, which would make the registry's
//! "is this group admitted?" check unfailable; deriving it from the capabilities is what leaves
//! that check something to catch. [`plugin::queues_table`] was for a long time the group this
//! backend implemented, could not declare, and therefore did not offer; ABI version 5 corrected the
//! condition that made that true, and it is offered.
//!
//! ## What it is not
//!
//! It is not the numerical reference. `tenta-reference` is, and `ADR-0002` says the reference stops
//! being a reference the moment a backend shares code with it. So the kernels in [`kernels`] are
//! this backend's own, written the way a kernel is written — blocked reductions, reciprocals,
//! products associated the way the loop reaches them — and the differential test measures the
//! difference between them and the definition. There is no dependency on `tenta-reference` in this
//! crate's `[dependencies]`, only in its `[dev-dependencies]`, and
//! [`tests::the_backend_does_not_depend_on_the_reference`] reads the manifest to say so.
//!
//! ## Where the `unsafe` is
//!
//! One module, [`ffi`], sixty lines, two blocks, each with a `SAFETY:` comment.
//! [`tests::unsafe_lives_in_exactly_one_module`] reads every file of this crate and fails if that
//! stops being true.

pub mod capability;
pub mod diagnostics;
pub mod error;
pub mod executor;
mod ffi;
/// The CPU oracle's Gemma 4 products, for the GPU backends' card checks (ADR-0016 amendment of 2026-12-02).
pub mod gemma4_oracle;
/// The oracle's rows with the drift a device's rows are held to, the drift kept for the next run.
#[cfg(feature = "drift-control")]
pub mod oracle_rows;
/// Gemma 4's residual stream layer by layer against another run's (`--diagnostics gemma4-layers`): the switch a host
/// turns on here reaches the Apple GPU's engine too, which writes through the same module.
pub use tenta_execution_artifact::gemma4_layers;
pub mod graph;
pub mod graph_kernels;
mod graph_simd;
pub mod host;
pub mod hosting;
pub mod kernels;
/// The conformance matrix, behind the `matrix` feature: `tenta-conformance` is unshipped by design,
/// and a binary links this backend (`tenta placement --backend cpu`).
#[cfg(feature = "matrix")]
pub mod matrix;
mod placement;
pub mod plugin;
pub mod region;

pub use capability::{
    CPU_COMPLIANCE_SCOPE, CPU_INTEROP, CPU_OPERATOR_PROFILE, cpu_capabilities, declared_predicates,
};
pub use error::{CpuRefusal, CpuResult, HandleKind, IdentityDefect, ShapeDefect};
pub use hosting::{CPU_BACKEND_NAME, hosted, in_process_adapter, register, serve_worker};
#[cfg(feature = "matrix")]
pub use matrix::CpuWorld;
pub use region::{CpuOperation, CpuRegion, CpuRegionOutput, CpuRowInputs, InputDistribution};

/// Whether this backend is available on this build.
///
/// It always is: the device is the machine the process is running on. The feature gate is kept
/// because the workspace's other backends carry one and a build that wants to leave this one out
/// should be able to say so, but nothing here is conditional on a target.
#[cfg(feature = "cpu")]
pub const BACKEND_AVAILABLE: bool = true;

/// Whether this backend is available on this build.
#[cfg(not(feature = "cpu"))]
pub const BACKEND_AVAILABLE: bool = false;

/// **The most seat ids a CPU workspace is cut with** (`begin_model_load` refuses a policy of more): the host's id bound on this backend never exceeds it.
pub const MAX_WORKSPACE_SEATS: u32 = 32;

#[cfg(test)]
mod tests;

// The dense decoder of TF-P02-094 stage 1: not yet reached from the plugin's words, so nothing
// outside its own tests names it.
mod async_step;
#[allow(dead_code)]
mod dense_engine;
#[allow(dead_code)]
mod dense_kernels;
mod dense_resident;
mod dense_words;
#[cfg(target_arch = "x86_64")]
mod encoder_gemm;
mod encoder_int;
mod encoder_kernels;
mod encoder_weights;
mod greedy_rows;
mod piper_voice;
mod piper_words;
mod precision;
mod seat_lifecycle;
// The Whisper encoder-decoder of TF-P02-118 and its resident words (ABI 31 group 32, the step
// word over profile kind 8).
mod whisper_engine;
mod whisper_resident;
// The Qwen3-VL vision tower of ADR-0065 (profile kind 10) and its group 32 words with image windows.
mod post_norm_engine;
// The post-norm cross-encoder's resident load and encode answers (profile kind 15, ADR-0043 amendment of 2026-12-01).
mod post_norm_resident;
mod vision_engine;
mod vision_resident;
// The Qwen3.5 hybrid of TF-P02-104 (profile kind 5): its program and seats (slice 1), its step
// (slice 2), the words that run it (slice 3) and its image side (slice 4: IMROPE, image rows,
// `attach_tower`).
#[cfg(test)]
mod dense_load_tests;
/// EmbeddingGemma 2's CPU encoder held to its bits.
#[cfg(test)]
mod encoder_gemma_tests;
/// Every CPU encoder family answers one set of bits at every kernel set the machine runs.
#[cfg(test)]
mod encoder_kernel_set_tests;
/// The text encoder's real seal on a real file (`#[ignore]`d: it reads the file).
#[cfg(test)]
mod encoder_seal_tests;
mod hybrid_engine;
mod hybrid_images;
#[cfg(test)]
mod hybrid_images_tests;
#[cfg(test)]
mod hybrid_load_tests;
mod hybrid_resident;
mod hybrid_step;
#[cfg(test)]
mod hybrid_step_tests;
mod hybrid_words;
#[cfg(test)]
mod hybrid_words_tests;
/// The status and group 39 record of every refusal, pinned (ADR-0069 step 1).
#[cfg(test)]
mod refusal_golden_tests;
#[cfg(test)]
mod vision_tiny_mmproj;
/// The memory contract's C6 on the CPU (ABI 51): the rule the families' tests hold their working-set parts to.
#[cfg(test)]
mod working_set_parts_tests;

mod encoder;

mod memory_budget;
// The CPU's view of the shared pool manager's device traits (ADR-0069 step 2b), with no caller yet.
mod pool_device;
// The seats' key/value caches as blocked arenas of the shared seat pool (ADR-0069 B3).
mod kv_arena;
mod kv_stream;
mod kv_tier;

mod encoder_load;

mod encoder_runtime;

mod encoder_sizing;

pub mod attest;
