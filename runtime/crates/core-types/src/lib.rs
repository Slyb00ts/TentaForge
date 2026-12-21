// =============================================================================
// File: lib.rs
// Description: The bottom of the workspace: nominal identities, checked versions, the core
//              refusal type, capability answers and domain-separated content hashes.
// Example: let request = RequestId::new(17)?; let next = StateVersion::initial().successor()?;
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

//! `core-types` sits under every other crate of the runtime and depends on none of them. It holds
//! what more than one crate has to agree about and nothing else: who a request belongs to, which
//! version of a state is published, whether a capability was declared, and what a refusal looks
//! like.
//!
//! Three rules shape everything here, and each of them is a test rather than a paragraph:
//!
//! - an identity is a type, not a number, so one identity cannot stand in for another;
//! - an unknown value is a refusal, never a default, and a counter refuses rather than wraps;
//! - lack of support is a value carrying its reason as data, not a panic and not a silent
//!   fallback.

mod canonical;

pub mod address;
pub mod attestation;
pub mod capability;
pub mod download;
pub mod encoding_code;
pub mod error;
pub mod hash;
pub mod identity;
pub mod marker;
pub mod model_family;
pub mod release_pin;
pub mod seat;
pub mod shape;
pub mod trust;
pub mod utf8;
pub mod version;

pub use address::{AddressedBody, ContentAddress};
pub use attestation::{ATTESTING_CRATE_PREFIX, DeviceAttestation};
pub use capability::{CapabilityId, CapabilitySet};
pub use error::{
    CoreError, CoreResult, Supported, Unsupported, UnsupportedReason, UnsupportedSubject,
};
pub use hash::{AuthorityDomainId, ContentHash, SchemaId};
pub use identity::{
    DeviceId, IdentityKind, MemorySpaceId, PhysicalDeviceId, RequestId, SecurityContextId,
    StepCommitAnchor, StepCommitId, StepId, TenantId, TensorId,
};
pub use marker::{first_marker_match, held_suffix_offset};
pub use model_family::ModelFamily;
pub use release_pin::{
    ActivationFormat, ConversionRecipe, GEMMA4_31B_PROMPT_PRECISION, GemmaGguf, PinnedSourceFile,
    PrecisionLineage, PrecisionQualityProfile, PublishedRebuild, ReleasePin, WeightLineage,
    WeightQualityProfile, WeightTransformation, releases,
};
// `TF-P02-055`: one shape for both model families, in the crate every engine can reach.
pub use shape::{
    AttentionWidths, GdpSchedule, KV_LAYOUT_MAX_LAYERS, KvLayout, LayerKind, LayerKv, ModelShape,
    MoeShape, RecurrenceShape, StreamShape, truncation_is_exact,
};
pub use trust::{NoSecureClock, ProvisionedClock, RevocationEpoch, SecureClock, SecureTimestamp};
pub use utf8::{Utf8Boundary, utf8_boundary};
pub use version::{
    BindingGeneration, CounterKind, PlanEpoch, StateVersion, StepDurabilityClass, TensorVersion,
    WriterEpoch,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identities_refuse_zero_because_zero_is_the_vacant_slot() {
        assert_eq!(
            RequestId::new(0),
            Err(CoreError::ZeroIdentity {
                kind: IdentityKind::Request
            })
        );
        assert_eq!(
            TenantId::from_be_bytes([0; 8]),
            Err(CoreError::ZeroIdentity {
                kind: IdentityKind::Tenant
            })
        );
        assert_eq!(RequestId::new(1).map(RequestId::get), Ok(1));
    }

    #[test]
    fn identity_text_round_trips_and_refuses_the_wrong_kind() {
        let context = SecurityContextId::new(4_096).expect("four thousand is not zero");
        assert_eq!(context.to_string(), "security-context:4096");
        assert_eq!(
            SecurityContextId::parse("security-context:4096"),
            Ok(context)
        );

        // The same number, spelled as a tenant, is not this identity.
        assert_eq!(
            SecurityContextId::parse("tenant:4096"),
            Err(CoreError::IdentityKindMismatch {
                expected: IdentityKind::SecurityContext,
                found: IdentityKind::Tenant,
            })
        );
        assert_eq!(
            RequestId::parse("request:"),
            Err(CoreError::MalformedIdentity {
                kind: IdentityKind::Request
            })
        );
        assert_eq!(
            RequestId::parse("17"),
            Err(CoreError::MalformedIdentity {
                kind: IdentityKind::Request
            })
        );

        // One identity, one spelling. `u64` would take all three of these; the canonical body is
        // the one `Display` emits, and a consumer keying on the text must not hold one request
        // under several keys.
        for spelling in ["request:+17", "request:0017", "request:17 ", "request: 17"] {
            assert_eq!(
                RequestId::parse(spelling),
                Err(CoreError::MalformedIdentity {
                    kind: IdentityKind::Request
                }),
                "{spelling} is not the canonical spelling of request:17"
            );
        }
        assert_eq!(
            RequestId::parse("request:0"),
            Err(CoreError::ZeroIdentity {
                kind: IdentityKind::Request
            })
        );
    }

    #[test]
    fn identity_kind_text_round_trips_every_kind() {
        // `as_str` and `parse` used to be two hand-written tables of the same nine names, and one
        // character of divergence would have made an identity `Display` emits unparseable. Reading
        // now walks `ALL` and compares against `as_str`, and this is the test that says so for
        // every kind rather than for the one the earlier test happened to use.
        let mut names = std::collections::BTreeSet::new();
        for kind in IdentityKind::ALL {
            assert_eq!(IdentityKind::parse(kind.as_str()), Ok(kind));
            assert_eq!(kind.to_string(), kind.as_str());
            assert!(names.insert(kind.as_str()), "two kinds share a name");
        }
        assert_eq!(names.len(), IdentityKind::ALL.len());

        // And each identity type round-trips its own full text, kind included.
        assert_eq!(
            RequestId::parse(&RequestId::new(17).expect("nonzero").to_string()),
            RequestId::new(17)
        );
        assert_eq!(
            TenantId::parse(&TenantId::new(1).expect("nonzero").to_string()),
            TenantId::new(1)
        );
        assert_eq!(
            StepId::parse(&StepId::new(2).expect("nonzero").to_string()),
            StepId::new(2)
        );
        assert_eq!(
            StepCommitId::parse(&StepCommitId::new(3).expect("nonzero").to_string()),
            StepCommitId::new(3)
        );
        assert_eq!(
            DeviceId::parse(&DeviceId::new(4).expect("nonzero").to_string()),
            DeviceId::new(4)
        );
        assert_eq!(
            PhysicalDeviceId::parse(&PhysicalDeviceId::new(5).expect("nonzero").to_string()),
            PhysicalDeviceId::new(5)
        );
        assert_eq!(
            MemorySpaceId::parse(&MemorySpaceId::new(6).expect("nonzero").to_string()),
            MemorySpaceId::new(6)
        );
        assert_eq!(
            TensorId::parse(&TensorId::new(u64::MAX).expect("nonzero").to_string()),
            TensorId::new(u64::MAX)
        );
    }

    #[test]
    fn unknown_variant_is_refused() {
        // Not a default, not a nearest match, not a lossy "some identity": an error.
        assert_eq!(
            IdentityKind::parse("workload"),
            Err(CoreError::UnknownIdentityKind)
        );
        assert_eq!(IdentityKind::parse(""), Err(CoreError::UnknownIdentityKind));
        assert_eq!(
            RequestId::parse("workload:17"),
            Err(CoreError::UnknownIdentityKind)
        );
        // And nothing in the crate hands back a value when the kind is unknown.
        assert_eq!(
            SchemaId::new("Not Canonical", 1),
            Err(CoreError::MalformedSchemaName)
        );
        assert_eq!(
            CapabilityId::new("memory", "Peer To Peer", 1),
            Err(CoreError::MalformedCapabilitySegment)
        );
        // The one wire code this crate decodes: a record written by a build that knew a class this
        // one does not is a record to stop on, never a silent downgrade to the weakest class.
        assert_eq!(
            StepDurabilityClass::from_code(StepDurabilityClass::ALL.len() as u32),
            None
        );
        assert_eq!(StepDurabilityClass::from_code(u32::MAX), None);
    }

    #[test]
    fn step_durability_class_round_trips_its_wire_code() {
        // `ALL`, `code()` and `from_code()` are three statements of one 0/1/2 mapping, and the code
        // is written into a durable step-commit record. A divergence would reinterpret a published
        // durability guarantee, so it fails here rather than being remembered.
        for (index, class) in StepDurabilityClass::ALL.into_iter().enumerate() {
            assert_eq!(
                class.code() as usize,
                index,
                "the wire code of {class} is its index in ALL"
            );
            assert_eq!(StepDurabilityClass::from_code(class.code()), Some(class));
        }
        // The order `Ord` gives is the order the classes are declared in, weakest first.
        assert!(StepDurabilityClass::Ephemeral < StepDurabilityClass::DurableLocal);
        assert!(StepDurabilityClass::DurableLocal < StepDurabilityClass::DurableReplicated);
        assert!(!StepDurabilityClass::Ephemeral.survives_process_loss());
        assert!(StepDurabilityClass::DurableLocal.survives_process_loss());
        assert!(StepDurabilityClass::DurableReplicated.survives_process_loss());
    }

    #[test]
    fn version_successor_rejects_overflow() {
        let cases: [(u64, CounterKind); 6] = [
            (
                StateVersion::from_raw(u64::MAX).get(),
                CounterKind::StateVersion,
            ),
            (
                RevocationEpoch::new(u64::MAX).get(),
                CounterKind::RevocationEpoch,
            ),
            (
                WriterEpoch::from_raw(u64::MAX).get(),
                CounterKind::WriterEpoch,
            ),
            (PlanEpoch::from_raw(u64::MAX).get(), CounterKind::PlanEpoch),
            (
                BindingGeneration::from_raw(u64::MAX).get(),
                CounterKind::BindingGeneration,
            ),
            (
                TensorVersion::from_raw(u64::MAX).get(),
                CounterKind::TensorVersion,
            ),
        ];
        assert!(cases.iter().all(|(at, _)| *at == u64::MAX));

        assert_eq!(
            StateVersion::from_raw(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::StateVersion,
                at: u64::MAX
            })
        );
        assert_eq!(
            WriterEpoch::from_raw(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::WriterEpoch,
                at: u64::MAX
            })
        );
        assert_eq!(
            PlanEpoch::from_raw(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::PlanEpoch,
                at: u64::MAX
            })
        );
        assert_eq!(
            BindingGeneration::from_raw(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::BindingGeneration,
                at: u64::MAX
            })
        );
        assert_eq!(
            TensorVersion::from_raw(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::TensorVersion,
                at: u64::MAX
            })
        );
        // The sixth counter is not written by the `counter!` macro and was the one nothing
        // exercised. A wrapped revocation epoch would make a revoked context look current.
        assert_eq!(
            RevocationEpoch::new(u64::MAX).successor(),
            Err(CoreError::CounterExhausted {
                counter: CounterKind::RevocationEpoch,
                at: u64::MAX
            })
        );
        assert_eq!(
            RevocationEpoch::new(6)
                .successor()
                .map(RevocationEpoch::get),
            Ok(7)
        );

        // And the ordinary successor is monotonic, which is what the refusal is protecting.
        let first = StateVersion::initial();
        let second = first.successor().expect("zero is not the maximum");
        assert!(second > first);
    }

    #[test]
    fn unsupported_is_structured_value() {
        let required = CapabilityId::new("memory", "peer-to-peer", 2).expect("canonical");
        let mut declared = CapabilitySet::new();
        declared.declare(required.at_version(1));

        let refusal = declared
            .require(&required)
            .expect_err("version 2 is absent");
        // The reason is data a planner can branch on, not a sentence it would have to parse.
        assert_eq!(
            refusal.reason(),
            &UnsupportedReason::VersionMismatch {
                required: 2,
                declared: 1
            }
        );
        assert_eq!(
            refusal.subject(),
            &UnsupportedSubject::Capability(required.clone())
        );
        // It composes into the core refusal without losing either half.
        let error = CoreError::from(refusal);
        assert!(matches!(error, CoreError::Unsupported(_)));
    }

    #[test]
    fn capability_set_denies_undeclared() {
        let mut declared = CapabilitySet::new();
        assert!(declared.declare(CapabilityId::new("state", "block-abi", 1).expect("canonical")));

        let undeclared = CapabilityId::new("state", "full-graph-serving", 1).expect("canonical");
        assert!(!declared.contains(&undeclared));
        assert_eq!(
            declared
                .require(&undeclared)
                .expect_err("never declared")
                .reason(),
            &UnsupportedReason::NotDeclared
        );
        // An empty set denies everything, which is what a device that declared nothing means.
        assert_eq!(
            CapabilitySet::new()
                .require(&undeclared)
                .expect_err("nothing is declared")
                .reason(),
            &UnsupportedReason::NotDeclared
        );
    }

    #[test]
    fn content_hash_is_domain_separated() {
        let digest = [7_u8; 32];
        let manifest = SchemaId::new("state-block-manifest", 1).expect("canonical");
        let profile = SchemaId::new("state-encoding-profile", 1).expect("canonical");
        let manifest_v2 = SchemaId::new("state-block-manifest", 2).expect("canonical");

        let under_manifest = ContentHash::new(manifest.clone(), digest);
        let under_profile = ContentHash::new(profile, digest);
        let under_manifest_v2 = ContentHash::new(manifest_v2, digest);

        // Identical bytes, different domains: not equal, and a schema bump is a domain change.
        assert_ne!(under_manifest, under_profile);
        assert_ne!(under_manifest, under_manifest_v2);
        assert_eq!(under_manifest, ContentHash::new(manifest, digest));

        // And the comparison across domains is itself refused where the answer would be acted on.
        assert!(matches!(
            under_manifest.try_equals(&under_profile),
            Err(CoreError::HashDomainMismatch { .. })
        ));
        assert_eq!(under_manifest.try_equals(&under_manifest.clone()), Ok(true));

        // The separation is in the bytes a producer hashes, not only in the type carrying them.
        assert_ne!(
            under_manifest.domain().canonical_prefix(),
            under_manifest_v2.domain().canonical_prefix()
        );
    }

    #[test]
    fn the_streamed_prefix_is_the_spelled_prefix() {
        // TF-P02-123 streams the prefix into the hasher instead of building it with `to_string`.
        // The bytes must be the ones every hash was taken over before: pinned against the old
        // spelling, at every digit count of a `u32`.
        for version in [0_u32, 1, 9, 10, 99, 100, 12_345, 1_000_000_000, u32::MAX] {
            let schema = SchemaId::new("request-flow", version).expect("canonical");
            let mut old = b"tentaforge/request-flow/".to_vec();
            old.extend_from_slice(version.to_string().as_bytes());
            old.push(0);
            let mut streamed = Vec::new();
            schema.feed_canonical_prefix(|part| streamed.extend_from_slice(part));
            assert_eq!(streamed, old, "version {version}");
            assert_eq!(schema.canonical_prefix(), old, "version {version}");
        }
    }

    #[test]
    fn content_address_refuses_a_hash_from_another_domain() {
        // Two bodies whose only difference is the domain they are addressed in. Without the
        // phantom parameter the compiler would take one where the other was meant, and without the
        // domain check the wrapper would take a licence's digest as a manifest's.
        struct Manifest;
        struct Licence;

        impl AddressedBody for Manifest {
            const DOMAIN: &'static str = "state-block-manifest";
            const DOMAIN_VERSION: u32 = 1;
        }
        impl AddressedBody for Licence {
            const DOMAIN: &'static str = "artifact-licence";
            const DOMAIN_VERSION: u32 = 1;
        }

        let digest = [9_u8; 32];
        let manifest_domain = Manifest::domain().expect("canonical");
        let licence_domain = Licence::domain().expect("canonical");
        let in_manifest = ContentHash::new(manifest_domain.clone(), digest);
        let in_licence = ContentHash::new(licence_domain.clone(), digest);

        let address = ContentAddress::<Manifest>::in_domain(in_manifest.clone())
            .expect("the hash is in the manifest domain");
        assert_eq!(address.hash(), &in_manifest);

        // The same thirty-two bytes, taken in the licence domain, are not an address of a manifest.
        match ContentAddress::<Manifest>::in_domain(in_licence.clone()) {
            Err(CoreError::HashDomainMismatch { expected, found }) => {
                assert_eq!(expected, manifest_domain);
                assert_eq!(found, licence_domain);
            }
            other => panic!("a licence digest was accepted as a manifest address: {other:?}"),
        }
        // And a schema bump is a domain change, not a compatible one.
        let manifest_v2 =
            SchemaId::new(Manifest::DOMAIN, Manifest::DOMAIN_VERSION + 1).expect("canonical");
        assert!(matches!(
            ContentAddress::<Manifest>::in_domain(ContentHash::new(manifest_v2, digest)),
            Err(CoreError::HashDomainMismatch { .. })
        ));

        // The post-lookup comparison: equal bytes in the domain, unequal bytes in the domain, and
        // a refusal rather than "false" for bytes from another domain — inequality across domains
        // is not evidence about content.
        assert_eq!(address.addresses(&in_manifest), Ok(true));
        assert_eq!(
            address.addresses(&ContentHash::new(manifest_domain, [8_u8; 32])),
            Ok(false)
        );
        assert!(matches!(
            address.addresses(&in_licence),
            Err(CoreError::HashDomainMismatch { .. })
        ));
    }

    #[test]
    fn step_commit_anchor_carries_both_halves() {
        // Whichever variant it is, an anchor carries a hash: an identifier alone would let a commit
        // anchor to a head whose content had been replaced.
        let request = RequestId::new(17).expect("nonzero");
        let commit = StepCommitId::new(4).expect("nonzero");
        let domain = SchemaId::new("step-commit", 1).expect("canonical");
        let genesis_hash = ContentHash::new(domain.clone(), [1_u8; 32]);
        let commit_hash = ContentHash::new(domain, [2_u8; 32]);

        let genesis = StepCommitAnchor::Genesis {
            request,
            genesis_hash: genesis_hash.clone(),
        };
        let previous = StepCommitAnchor::Previous {
            commit,
            commit_hash: commit_hash.clone(),
        };

        assert!(genesis.is_genesis());
        assert_eq!(genesis.commit(), None);
        assert_eq!(genesis.hash(), &genesis_hash);

        assert!(!previous.is_genesis());
        assert_eq!(previous.commit(), Some(commit));
        assert_eq!(previous.hash(), &commit_hash);

        // The two are not the same anchor even when everything else about them agrees.
        assert_ne!(genesis, previous);
        assert_eq!(genesis.to_string(), "genesis of request 17");
        assert_eq!(previous.to_string(), "after step commit 4");
    }

    /// Every `.rs` file under `root`, including the ones inside nested module directories.
    ///
    /// The scan below states something about the crate's sources, not about the first level of
    /// `src/`. A plain `read_dir` stops at that first level, so a module moved into its own
    /// directory would leave the rule enforced by review again — the exact failure the scan exists
    /// to remove. `source_scan_descends_into_nested_directories` holds this recursion.
    fn rust_sources_under(root: &std::path::Path) -> Vec<std::path::PathBuf> {
        let mut found = Vec::new();
        let mut pending = vec![root.to_path_buf()];
        while let Some(directory) = pending.pop() {
            let entries = std::fs::read_dir(&directory).expect("a readable source directory");
            for entry in entries {
                let path = entry.expect("a readable directory entry").path();
                if path.is_dir() {
                    pending.push(path);
                } else if path.extension().and_then(std::ffi::OsStr::to_str) == Some("rs") {
                    found.push(path);
                }
            }
        }
        found.sort();
        found
    }

    #[test]
    fn source_scan_descends_into_nested_directories() {
        // `physical_location_is_never_stored_in_this_crate` claims that no source of this crate
        // carries a physical location. Today every module is a flat file under `src/`, so a scan
        // of the first level happens to read all of them — which is precisely the kind of thing
        // that stops being true without anyone noticing. The recursion is therefore asserted on a
        // fixture tree instead of inferred from the current layout.
        let unique = format!(
            "tenta-core-types-source-scan-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("a clock set after the epoch")
                .as_nanos()
        );
        let root = std::env::temp_dir().join(unique);
        let nested = root.join("nested").join("deeper");
        std::fs::create_dir_all(&nested).expect("a writable fixture directory");
        std::fs::write(root.join("top.rs"), "// a module at the first level\n")
            .expect("a writable fixture file");
        std::fs::write(nested.join("deep.rs"), "// a module two directories down\n")
            .expect("a writable fixture file");
        std::fs::write(nested.join("notes.txt"), "not a source file\n")
            .expect("a writable fixture file");

        let found = rust_sources_under(&root);
        std::fs::remove_dir_all(&root).expect("the fixture directory can be removed");

        assert!(
            found.contains(&root.join("top.rs")),
            "the scan missed a source at the first level: {found:?}"
        );
        assert!(
            found.contains(&nested.join("deep.rs")),
            "the scan stopped at the first level, so a module in its own directory would never be \
             read: {found:?}"
        );
        assert_eq!(
            found.len(),
            2,
            "the scan reads Rust sources and nothing else: {found:?}"
        );
    }

    #[test]
    fn physical_location_is_never_stored_in_this_crate() {
        // The sibling rule to the dependency one, and it was the half kept by review: no type here
        // stores a raw pointer or a device address, because physical location is not semantics.
        // `#![forbid(unsafe_code)]` does not stop a raw-pointer field or a `u64` GPU address, so
        // the crate reads its own sources instead of trusting the next reviewer to notice.
        //
        // The needles are assembled from halves so that this test does not match itself.
        fn needle(head: &str, tail: &str) -> String {
            format!("{head}{tail}")
        }
        let forbidden = [
            needle("*", "const "),
            needle("*", "mut "),
            needle("Non", "Null"),
            needle("device_", "address"),
            needle("gpu_", "address"),
            needle("physical_", "address"),
            needle("virtual_", "address"),
        ];

        let source = std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src"));
        let scanned_files = rust_sources_under(source);
        let scanned = scanned_files.len();
        for path in &scanned_files {
            let text = std::fs::read_to_string(path).expect("a readable source file");
            for pattern in &forbidden {
                assert!(
                    !text.contains(pattern.as_str()),
                    "{} names `{pattern}`: physical location is not semantics, and no type in \
                     this crate may carry one",
                    path.display()
                );
            }
        }
        assert!(scanned >= 8, "only {scanned} source files were scanned");
    }

    #[test]
    fn core_types_has_no_backend_or_serving_dependency() {
        // The rule is that this crate sits under everything and depends on nothing in the tree.
        // Remembering it at review is how the pairs this phase spent its time on got out of step,
        // so it is read out of the manifest instead.
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("the crate can read its own manifest");

        let mut section = String::new();
        let mut dependencies = Vec::new();
        for line in manifest.lines() {
            let line = line.trim();
            if line.starts_with('[') {
                section = line.to_owned();
                continue;
            }
            let is_dependency_section = section.contains("dependencies");
            if is_dependency_section
                && !line.is_empty()
                && !line.starts_with('#')
                && let Some((name, _)) = line.split_once('=')
            {
                dependencies.push(name.trim().to_owned());
            }
        }

        let forbidden = [
            "backend", "serving", "amd", "nvidia", "intel", "vulkan", "cpu", "apple", "xdna",
            "qualcomm", "webgpu", "http", "axum", "hyper", "tokio",
        ];
        for dependency in &dependencies {
            for pattern in forbidden {
                assert!(
                    !dependency.contains(pattern),
                    "core-types must not depend on `{dependency}`: it is under every crate that \
                     could legally name a backend or the serving layer"
                );
            }
        }
        // Today the honest statement is stronger than the pattern list, so assert that too.
        assert!(
            dependencies.is_empty(),
            "core-types declares dependencies it did not have: {dependencies:?}"
        );
    }
}
