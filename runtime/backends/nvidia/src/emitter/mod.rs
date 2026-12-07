// =============================================================================
// File: mod.rs
// Description: The project-owned PTX emitter (ADR-0059): a typed builder that writes the text of one
//              kernel, checks it, and returns it with its kernel descriptor.
// Example: KernelBuilder::new(Target::Sm121a, "add_f32")
// =============================================================================

mod builder;
pub mod kernels;
mod mma;
mod validate;

pub use builder::{EmitError, KernelBuilder, KernelPrelude, PtxKernel, Reg, RegClass};
pub use validate::{RoundingViolation, check_rounding};

#[cfg(test)]
mod tests;
