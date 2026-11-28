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
