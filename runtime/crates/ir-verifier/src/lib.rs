// =============================================================================
// File: lib.rs
// Description: The gate between an IR module and a backend, and the rejection corpus that says
//              what it refuses.
// Example: let verified = verify(&module, &context)?;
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

//! Invariant 16 says unverified IR does not reach a backend. This crate is that sentence made into
//! a type.
//!
//! [`VerifiedModule`] has private fields and no public constructor. The only two functions that can
//! produce one are [`verify`] and [`verify_lowering`], both here. A backend takes a
//! `&VerifiedModule`; there is no path from a `Module` to one that skips the checks, and the proof
//! is a compilation that must fail rather than a convention.
//!
//! Three further rules shape this crate:
//!
//! - the verifier reports every defect it finds, not the first — with one deliberate exception,
//!   documented on [`verify`], where a broken structure stops the type analysis because there is
//!   nothing trustworthy for it to read;
//! - the verifier does not modify the graph. It takes a shared reference; legalization is somebody
//!   else's operation and its result comes back here;
//! - the classes of check and the index of the rejection corpus come from one list,
//!   [`tenta_ir::CheckClass::ALL`], so a class with no case is a failing test rather than a silent
//!   gap.
//!
//! **Dependency direction.** `ir-verifier -> ir -> tensor -> quant -> core-types`. No edge to any
//! backend and none to `serving`; a test reads the manifests and fails if one appears.

pub mod checks;
pub mod corpus;
pub mod verify;

pub use corpus::{
    AcceptanceOutcome, AcceptedReference, CORPUS_VERSION, CaseOutcome, RejectionCase,
    RejectionCorpus, accepted_references, corpus, uncovered_classes,
};
pub use verify::{VerificationContext, VerifiedModule, verify, verify_lowering};

#[cfg(test)]
mod tests;

/// Invariant 16 as a type rule, with three compilations that must fail.
///
/// A backend takes a [`VerifiedModule`]. An unverified [`tenta_ir::Module`] is not one, and there
/// is no conversion, no `Deref` and no `From` that would make it stand in.
///
/// ```compile_fail
/// use tenta_ir::{Dialect, Module};
/// use tenta_ir_verifier::VerifiedModule;
///
/// fn backend_executes(_module: &VerifiedModule) {}
///
/// fn main() {
///     let module = Module::empty(Dialect::Core);
///     backend_executes(&module);
/// }
/// ```
///
/// Nor can one be assembled by hand. The fields are private, so the struct literal does not compile
/// even for a caller that can name the type — which is what makes [`verify`] the only producer.
///
/// ```compile_fail
/// use tenta_ir::{CheckClass, Dialect, Module};
/// use tenta_ir_verifier::VerifiedModule;
///
/// fn main() {
///     let _forged = VerifiedModule {
///         module: Module::empty(Dialect::Core),
///         verified_for: tenta_quant::BackendId::new("reference").unwrap(),
///         classes: CheckClass::ALL,
///     };
/// }
/// ```
///
/// And there is no accessor that hands the module out without naming the backend. `take` is the
/// only way in, and it *is* the comparison: a caller cannot forget a check it has to pass an
/// argument to.
///
/// ```compile_fail
/// use tenta_ir::{Dialect, Module};
/// use tenta_ir_verifier::VerifiedModule;
///
/// fn inspect(verified: &VerifiedModule) -> &Module {
///     verified.module()
/// }
/// ```
///
/// And a lowering cannot start from something that was never verified: chapter 9.6 re-validates the
/// result of every pass, which only means anything if the input to the pass was validated too.
///
/// ```compile_fail
/// use tenta_ir::{Dialect, LoweringWitness, Module};
/// use tenta_ir_verifier::{VerificationContext, verify_lowering};
///
/// fn main() {
///     let source = Module::empty(Dialect::Core);
///     let lowered = Module::empty(Dialect::Core);
///     let witness = LoweringWitness::new(Vec::new());
///     let context: VerificationContext<'_> = unimplemented!();
///     let _ = verify_lowering(&source, &lowered, &witness, &context);
/// }
/// ```
pub mod unverified_ir_does_not_reach_a_backend {}
