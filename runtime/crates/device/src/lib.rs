// =============================================================================
// File: lib.rs
// Description: The device abstraction: what hardware is, what it declares, what the runtime is
//              allowed to believe about it, and which card a run was actually taken on.
// Example: let device = resolve_written(&registry, Some("second"))?;
// =============================================================================
#![deny(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

//! `device` is the boundary between the runtime and hardware, pointing inward. Backends implement
//! what is defined here; nothing here names a backend, and this crate depends on none of them —
//! a device abstraction that depended on a backend would be the inversion it exists to prevent.
//!
//! Four rules shape it, and each is a test rather than a paragraph:
//!
//! - **a declaration is not an execution path.** A capability nobody confirmed answers "no", never
//!   "probably", and [`verifier::verify`] is the only way to obtain the
//!   [`verifier::VerifiedCapabilities`] a device hands to a planner;
//! - **an inconsistent declaration is refused, not repaired.** Every dependency rule reports a
//!   [`verifier::CapabilityDefect`], and a profile layer contradicting what the adapter reported is
//!   a refusal rather than an override;
//! - **compliance is a set of confirmed scopes, not a ladder.** [`compliance::ComplianceScope`] has
//!   no ordering, so "at least `FullGraphServing`" cannot be written — that is a property of the
//!   type rather than something a test can witness, and the `compile_fail` doctest on
//!   [`compliance::ConfirmedScopes`] is what holds the compiler to it;
//! - **choosing a device is a contract that refuses.** An unrecognised selector opens nothing, and
//!   the choice that was made is recorded in the descriptor and in the telemetry of every run.
//!
//! Identity has three levels for one reason: two adapter paths can reach one piece of hardware, and
//! a budget that counted them separately would describe a machine with twice the memory. Resources,
//! limits and telemetry are accounted per `PhysicalDeviceId`; [`identity::AdapterPathKind`] is what
//! a portable artifact may require; [`identity::AdapterPathId`] is ephemeral and may not be
//! persisted.

// The authenticated launch's static entry exists for Linux/x86_64 alone. On any other target the
// entry cell would answer `Unsupported`, which the unenforced local profile takes for "no launch
// profile" — so a build that asked for the authenticated launch would run unenforced. Refused at
// compile time instead (accepted ADR-0035 amendment of 2026-10-05, Darwin entry profile).
#[cfg(all(
    feature = "original-static-entry",
    not(all(target_os = "linux", target_arch = "x86_64"))
))]
compile_error!(
    "the original-static-entry deployment profile exists for Linux/x86_64 only; a build that asks \
     for the authenticated launch elsewhere would run unenforced"
);

pub mod capabilities;
pub mod compliance;
pub mod concurrency;
pub mod descriptor;
pub mod device;
pub mod error;
pub mod hot_gap;
pub mod hot_trace;
pub mod identity;
pub mod interop;
pub mod isolation;
pub mod memory;
mod naming;
pub mod plugin;
pub mod profile;
pub mod registry;
pub mod selection;
pub mod startup_output;
pub mod state;
mod toml;
pub mod topology;
pub mod verifier;

pub use capabilities::{
    DeviceCapabilities, DeviceLimits, MatrixIsa, PeerAccessCapabilities, RdmaCapabilities,
    ShapeCapabilities, VectorIsa,
};
pub use compliance::{ComplianceScope, ConfirmedScopes, OperatorProfileRef, ScopeDependency};
pub use concurrency::{
    BatchMutationCapabilities, ExecutionConcurrencyCapabilities, PreemptionCapabilities,
};
pub use descriptor::{
    AdapterClass, DeviceDescriptor, DeviceKind, DeviceTelemetry, HardwareAccessClass,
    HardwareIdentity, ManagedGraphContract,
};
pub use device::{Device, DeviceQueue, QueueKind};
pub use error::{DeviceError, DeviceResult, SelectorRefusal};
pub use identity::{
    AdapterInstanceId, AdapterPathId, AdapterPathKind, ArtifactCompatibilityRequirement,
};
pub use interop::InteropCapability;
pub use isolation::{ExecutionIsolationCapabilities, ExecutionIsolationMode};
pub use memory::{CoherenceKind, SharedMemoryCapabilities};
pub use profile::{
    FactValue, ProfileLayer, ProfileLayerKind, ProfileSelector, ProfileStack, ResolvedProfile,
};
pub use registry::{AdapterRegistration, DeviceRegistry};
pub use selection::{DeviceSelector, ResolvedDeviceSelection, SelectionSource, resolve_written};
pub use topology::{BandwidthDomain, ResourceFootprintEnvelope};
pub use verifier::{
    CapabilityDeclaration, CapabilityDefect, CapabilityDefects, VerifiedCapabilities, verify,
};

#[cfg(test)]
mod tests {
    use std::fs;

    #[test]
    fn device_has_no_backend_or_serving_dependency() {
        // The rule this crate exists for, read out of the manifest rather than remembered at
        // review: a device abstraction that depends on a backend has inverted the boundary it is
        // supposed to define, and every backend after the first would then be a special case.
        let manifest = fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("the crate can read its own manifest");

        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            if section.contains("dependencies")
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, value)) = line.split_once('=')
            {
                dependencies.push((name.trim().to_owned(), value.trim().to_owned()));
            }
        }

        let forbidden = [
            "backend", "serving", "amd", "nvidia", "intel", "vulkan", "apple", "xdna", "qualcomm",
            "webgpu", "cuda", "hip", "metal", "http", "axum", "hyper", "tokio",
        ];
        for (name, value) in &dependencies {
            for pattern in forbidden {
                assert!(
                    !name.contains(pattern),
                    "device must not depend on `{name}`: backends implement this crate, not the \
                     other way round"
                );
            }
            assert!(
                !value.contains("backends/"),
                "device must not path-depend on anything under runtime/backends/: `{name}`"
            );
        }
        // SHA-256 entered the production library with ABI 16: the original startup construction
        // hashes the running executable image it observes (ADR-0035 entry channel). It is the
        // workspace's one pinned digest crate, never optional and never behind a feature.
        //
        // The `onnx-graph` head codec entered with TF-P02-080 S3 (decision S3-7), for the fixture
        // only: optional, turned on by the `fixture` feature and by nothing else, so the shipped
        // library's dependency set is unchanged.
        //
        // `tenta-rng` entered with ABI 45 (group 42): `SampledPickRepr::of_row`, the one definition
        // of the device-side draw, takes its bits from the same counter generator the host sampler
        // draws with, so the two cannot drift.
        //
        // `tenta-numerics` entered with ABI 71: a capped row is read through `tenta_soft_cap`, the one definition of
        // the soft-cap the host sampler and every card that draws compute. It has no dependency of its own.
        let names = dependencies
            .iter()
            .map(|(name, _)| name.as_str())
            .filter(|name| *name != "tenta-device")
            .collect::<Vec<_>>();
        assert_eq!(
            names,
            vec![
                "tenta-core-types",
                "tenta-rng",
                "tenta-numerics",
                "sha2",
                "tenta-execution-artifact"
            ],
            "the crate grew a dependency nobody in this card asked for"
        );
        let codec = dependencies
            .iter()
            .find(|(name, _)| name == "tenta-execution-artifact")
            .map(|(_, value)| value.as_str())
            .expect("the fixture's codec dependency is declared");
        assert!(
            codec.contains("optional = true"),
            "the codec is the fixture's, never the shipped library's: `{codec}`"
        );
        let enabling = manifest
            .lines()
            .filter(|line| line.contains("dep:tenta-execution-artifact"))
            .map(str::trim)
            .collect::<Vec<_>>();
        assert_eq!(
            enabling,
            vec![r#"fixture = ["dep:tenta-execution-artifact"]"#],
            "only the fixture feature turns the codec on"
        );
        let sha2_value = dependencies
            .iter()
            .find(|(name, _)| name == "sha2")
            .map(|(_, value)| value.as_str())
            .expect("the fixture hash dependency is declared");
        assert_eq!(sha2_value.trim(), "{ workspace = true }");
        assert!(!manifest.lines().any(|line| line.contains("dep:sha2")));
    }
}
