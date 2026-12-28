// =============================================================================
// File: lib.rs
// Description: The NVIDIA backend: PTX emitter, kernel descriptors, the CUDA driver layer and the
//              Plugin ABI skeleton over it; availability is gated by feature and target.
// =============================================================================
#![deny(unsafe_code)]

/// **Says a card test skipped, by name, where a plain test run shows it**: `SKIPPED: <test>: <what it lacks>`, the test
/// named by its thread (libtest names each test's thread after it). libtest captures what the print macros write for a
/// passing test, but not what is written to the standard error handle itself, so `cargo test -- --ignored` without
/// `--nocapture` still prints every such line. Compiled where its card tests are.
#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
macro_rules! skipped {
    ($($argument:tt)*) => {{
        use std::io::Write as _;
        let _ = writeln!(
            std::io::stderr(),
            "SKIPPED: {}: {}",
            std::thread::current().name().unwrap_or("a card test"),
            format_args!($($argument)*)
        );
    }};
}

pub mod emitter;
pub mod kernel;
pub mod loader;

#[cfg(all(
    feature = "nvidia",
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
))]
pub const BACKEND_AVAILABLE: bool = true;

#[cfg(not(all(
    feature = "nvidia",
    any(target_os = "linux", target_os = "windows"),
    any(target_arch = "x86_64", target_arch = "aarch64")
)))]
pub const BACKEND_AVAILABLE: bool = false;

/// `false` until the backend serves a token through the Plugin ABI. The `plugin` module registers
/// memory, queues/events and the opened device identity on real cards, which is not a complete
/// backend.
pub const CAPABILITIES_IMPLEMENTED: bool = false;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod attest;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod dense;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod dense_step;

/// The diagnostic instruments a host turns on by name (`--diagnostics`), on every target.
pub mod diagnostics;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod driver;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod encoder;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod encoder_kquant;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod asr_tower;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod nano_vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vision;
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod vision_region;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod post_norm;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod whisper;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod piper;

// VoxCPM2 (ADR-0071): the release on the card, both LMs, the fused patch and the VAE chunk.
#[cfg(any(target_os = "linux", target_os = "windows"))]
pub(crate) mod voxcpm2;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod encoder_step;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod vision_step;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod post_norm_step;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod whisper_step;

// the `qwen4-exp` stream engine (TF-P02-140 F2a)
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod stream;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod engine;

// the hand-offs and the wave of a span by layers, for every engine that has one
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod span_queue;
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod span_wave;

// the sparse attention of a Nano stage over the rows of its seats, and what each seat holds on the card
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod nano_attention;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod nano_cards;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod nano_group;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod nano_seats;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod nano_arena;

// the placement and the slot directory of a cached Nano target: no driver, so its tests run on every host
#[cfg(any(target_os = "linux", target_os = "windows", test))]
mod nano_cache;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod row_staging;

// the drafters' one road for a Q8_0 product at every row count
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod half_products;

// the engines' cut at a load's first weights write fills its destinations through it (the load series' step ii)
#[cfg(any(target_os = "linux", target_os = "windows"))]
#[allow(dead_code)]
mod weight_fill;

#[cfg(any(target_os = "linux", target_os = "windows"))]
mod sampled_picker;

// a model's suppressed tokens on the card (ABI 85)
#[cfg(any(target_os = "linux", target_os = "windows"))]
mod suppressed;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod plugin;

#[cfg(any(target_os = "linux", target_os = "windows"))]
pub mod tp;

#[cfg(all(test, any(target_os = "linux", target_os = "windows")))]
#[path = "../tests/support/muse_image.rs"]
mod muse_image;

#[cfg(test)]
mod tests {
    use super::BACKEND_AVAILABLE;

    #[test]
    fn availability_matches_the_target_configuration() {
        assert_eq!(
            BACKEND_AVAILABLE,
            cfg!(all(
                feature = "nvidia",
                any(target_os = "linux", target_os = "windows"),
                any(target_arch = "x86_64", target_arch = "aarch64")
            ))
        );
    }

    /// The plugin declares memory and copy and the opened device identity, and no core inference:
    /// nothing here runs a model, so the backend is not complete.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_plugin_declares_inference_and_the_backend_is_not_complete_until_it_serves() {
        use super::CAPABILITIES_IMPLEMENTED;
        use tenta_device::plugin::groups::CapabilityPredicate;
        let declared = crate::plugin::capability::declared_predicates();
        assert!(declared.holds(CapabilityPredicate::MemoryAndCopy));
        assert!(declared.holds(CapabilityPredicate::OpenedDeviceIdentity));
        assert!(declared.holds(CapabilityPredicate::AnyCoreInference));
        assert!(!std::hint::black_box(CAPABILITIES_IMPLEMENTED));
    }

    /// The Linux-only layers (`dense`, `driver`, `engine`, `plugin`, `tp`, `attest`) are not compiled elsewhere, so an
    /// example or an integration test that imports one of them must say `target_os = "linux"` (a `cfg` on its
    /// whole body, with a stub `main` for an example); otherwise the crate stops linting on macOS.
    #[test]
    fn every_example_and_test_that_imports_a_linux_layer_is_gated_to_linux() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let mut offenders = Vec::new();
        for dir in ["examples", "tests"] {
            let Ok(entries) = std::fs::read_dir(root.join(dir)) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().is_none_or(|e| e != "rs") {
                    continue;
                }
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                let imports_a_linux_layer = text
                    .split("use tenta_backend_nvidia::")
                    .skip(1)
                    .map(|rest| rest.split(';').next().unwrap_or(""))
                    .any(|statement| {
                        statement
                            .split(|c: char| !c.is_alphanumeric() && c != '_')
                            .any(|word| {
                                matches!(
                                    word,
                                    "dense" | "driver" | "engine" | "plugin" | "tp" | "attest"
                                )
                            })
                    });
                if imports_a_linux_layer && !text.contains("target_os = \"linux\"") {
                    offenders.push(path.display().to_string());
                }
            }
        }
        assert!(offenders.is_empty(), "not gated to Linux: {offenders:?}");
    }
}
