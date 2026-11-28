// =============================================================================
// File: lib.rs
// Description: Minimal amd-xdna-native backend boundary; availability is explicitly gated by feature and target.
// =============================================================================
#![forbid(unsafe_code)]

#[cfg(all(
    feature = "amd-xdna-native",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "amd-xdna-native",
    target_os = "linux",
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub const BACKEND_AVAILABLE: bool = false;

pub const CAPABILITIES_IMPLEMENTED: bool = false;

#[cfg(test)]
mod tests {
    use super::{BACKEND_AVAILABLE, CAPABILITIES_IMPLEMENTED};

    #[test]
    fn availability_matches_the_target_configuration() {
        assert_eq!(
            BACKEND_AVAILABLE,
            cfg!(all(
                feature = "amd-xdna-native",
                target_os = "linux",
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))
        );
    }

    #[test]
    fn placeholder_does_not_declare_capabilities() {
        assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
    }
}
