// =============================================================================
// File: lib.rs
// Description: Public AMD DriverDirect backend boundary and gfx1201 ABI contracts.
// Example: tenta_backend_amd::discovery::probe_primary()
// =============================================================================
#![deny(unsafe_op_in_unsafe_fn)]

pub mod aql;
pub mod attest;
pub mod code_object;
pub mod descriptor;
pub mod diagnostics;
pub mod discovery;
pub mod emitter;
pub mod kernels;
pub mod memory;
pub mod misses;
pub(crate) mod os_compat;
pub mod plugin;
pub mod proof;
pub mod queue;
pub mod submit;
pub mod uapi;

#[cfg(all(
    feature = "amd",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "amd",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub const BACKEND_AVAILABLE: bool = false;

/// P013 proves native dispatch but does not yet publish a complete model backend.
pub const CAPABILITIES_IMPLEMENTED: bool = false;

#[cfg(test)]
mod tests {
    use super::{BACKEND_AVAILABLE, CAPABILITIES_IMPLEMENTED};

    #[test]
    fn availability_matches_the_target_configuration() {
        assert_eq!(
            BACKEND_AVAILABLE,
            cfg!(all(
                feature = "amd",
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))
        );
    }

    #[test]
    fn proof_does_not_declare_a_complete_model_backend() {
        assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
    }
}
