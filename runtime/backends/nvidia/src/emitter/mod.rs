// =============================================================================
// File: mod.rs
// Description: The project-owned PTX emitter (ADR-0059): a typed builder that writes the text of one
//              kernel, checks it, and returns it with its kernel descriptor.
// Example: KernelBuilder::new(Target::Sm121a, "add_f32")
// =============================================================================

//! **A new or changed kernel goes through `ptxas` before its first turn on a card.** The driver compiles a kernel's text only when a
//! server or a card test loads it, and the host's interpreters know no more than they were taught: a program that they run to the
//! right bits can still be refused by every card. `ptxas` comes with the CUDA toolkit and needs no card. Write
//! `PtxKernel::image.text()` of every shape and [`crate::kernel::Target`] to a file (`examples/product_ptx_hash.rs` does so for
//! its products) and assemble each with `ptxas -arch=<target> <file> -o /dev/null`: some 650 programs take ten seconds.

mod builder;
pub mod kernels;
mod mma;
mod validate;

pub use builder::{EmitError, KernelBuilder, KernelPrelude, PtxKernel, Reg, RegClass};
pub use validate::{RoundingViolation, check_rounding};

#[cfg(test)]
mod tests;
