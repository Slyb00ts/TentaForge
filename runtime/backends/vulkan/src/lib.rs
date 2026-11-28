// =============================================================================
// File: lib.rs
// Description: Minimal vulkan backend boundary; availability is explicitly gated by feature and target.
// =============================================================================
#![forbid(unsafe_code)]

#[cfg(all(
    feature = "vulkan",
    any(
        target_os = "linux",
        target_os = "windows",
        target_os = "macos",
        target_os = "android",
        target_os = "ios"
    ),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "vulkan",
    any(
        target_os = "linux",
        target_os = "windows",
        target_os = "macos",
        target_os = "android",
        target_os = "ios"
    ),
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
                feature = "vulkan",
                any(
                    target_os = "linux",
                    target_os = "windows",
                    target_os = "macos",
                    target_os = "android",
                    target_os = "ios"
                ),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))
        );
    }

    #[test]
    fn placeholder_does_not_declare_capabilities() {
        assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
    }
}
