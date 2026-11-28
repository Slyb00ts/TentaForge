// =============================================================================
// File: b1_fixture_manifest.rs
// Description: Keeps this crate's copy of the B1 graph fixtures byte-identical to the shared
//              manifest the graph and compiler harnesses pin as well (TF-P02-023, decision D3).
// Example: cargo test -p tenta-architectures --test b1_fixture_manifest
// =============================================================================

//! The corpus tests that read these fixtures are inline in `src/lib.rs` (`b1_corpus_tests`),
//! because the synthetic architecture's `NumericalParameters` fields are private.

use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::path::PathBuf;

/// SHA-256 of `tests/fixtures/b1/MANIFEST.sha256`; the same constant is pinned in the graph and
/// compiler harnesses.
const FIXTURE_MANIFEST_SHA256: &str =
    "6eac5afb3cd9172423eca97e2548da9b1b87bc55600a9cdd598a3604e0cfe695";

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/b1")
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
}

#[test]
fn the_fixture_copy_is_byte_identical_to_the_shared_manifest() {
    let manifest = std::fs::read(fixture_dir().join("MANIFEST.sha256")).expect("manifest");
    assert_eq!(sha256_hex(&manifest), FIXTURE_MANIFEST_SHA256);
    let manifest = String::from_utf8(manifest).expect("utf-8 manifest");
    let mut listed = BTreeSet::new();
    for line in manifest.lines() {
        let (digest, name) = line.split_once("  ").expect("`<sha256>  <name>`");
        let bytes = std::fs::read(fixture_dir().join(name)).expect("listed fixture");
        assert_eq!(
            sha256_hex(&bytes),
            digest,
            "{name} differs from the manifest"
        );
        listed.insert(name.to_owned());
    }
    let present: BTreeSet<_> = std::fs::read_dir(fixture_dir())
        .expect("fixture directory")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .into_string()
                .expect("name")
        })
        .filter(|name| name != "MANIFEST.sha256")
        .collect();
    assert_eq!(present, listed);
    assert_eq!(listed.len(), 24);
}
