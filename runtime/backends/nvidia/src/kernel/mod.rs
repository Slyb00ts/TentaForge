// =============================================================================
// File: mod.rs
// Description: The types shared by `emitter/` (produces) and `driver/` (loads and launches): the
//              target profile, kernel descriptor, kernarg layout, module image and launch
//              configuration. Types only: no PTX building, no driver calls (ADR-0059). A change
//              here is reviewed by both module owners.
// Example: PtxKernelDescriptor::new(name, Target::Sm121a, args, 0, 0, 128, &image)
// =============================================================================

mod descriptor;
mod target;

pub use descriptor::{
    ArgKind, JIT_OPTIONS_VERSION, KernArg, KernelBounds, LaunchConfig, LaunchRefusal, ModuleImage,
    PtxKernelDescriptor,
};
pub use target::Target;

/// Positions in a pool block (the host's block length for this engine); outside the engine's gate, since the
/// emitter's kernels, built on every host, are cut by it.
pub const CUDA_POOL_BLOCK_POSITIONS: u32 = 16;
