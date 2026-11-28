// =============================================================================
// File: b1_support/mod.rs
// Description: What both ONNX B1 model-runtime harnesses read: the byte-identity check of their
//              fixture copies and the parsed charge goldens of the accepted readiness packet.
// Example: let goldens = Goldens::load(); assert_eq!(usage, goldens.registry("s01-…"));
// =============================================================================

//! The fixture copies under `tests/fixtures/b1-sources/` and `tests/fixtures/b1-onnx/` are byte
//! copies of `evidence/TF-P02-023/onnx-b1-charge-corpus-readiness-20261003/` (corpus `sources/`,
//! `onnx/`, `expected-measures.txt` and `tools/charge-goldens.txt`). Each directory carries a
//! `MANIFEST.sha256` written from the packet files at copy time, and each harness pins the digest of
//! its manifest, so a drifted copy fails here. No test reads `evidence/`.

#![allow(dead_code)]

use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use tenta_graph::ConstructionCharge;

/// The directory of one fixture copy.
pub(crate) fn fixture_dir(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

fn sha256_hex(bytes: &[u8]) -> String {
    Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
}

/// Every file of the fixture copy matches its manifest line, the manifest matches its pinned
/// digest, and no file is present that the manifest does not list.
pub(crate) fn verify_manifest(name: &str, manifest_sha256: &str, files: usize) {
    let dir = fixture_dir(name);
    let manifest = std::fs::read(dir.join("MANIFEST.sha256")).expect("manifest");
    assert_eq!(
        sha256_hex(&manifest),
        manifest_sha256,
        "{name}/MANIFEST.sha256"
    );
    let manifest = String::from_utf8(manifest).expect("utf-8 manifest");
    let mut listed = BTreeSet::new();
    for line in manifest.lines() {
        let (digest, file) = line.split_once("  ").expect("`<sha256>  <name>`");
        let bytes = std::fs::read(dir.join(file)).expect("listed fixture");
        assert_eq!(
            sha256_hex(&bytes),
            digest,
            "{file} differs from the manifest"
        );
        listed.insert(file.to_owned());
    }
    let mut present = BTreeSet::new();
    let mut stack = vec![dir.clone()];
    while let Some(directory) = stack.pop() {
        for entry in std::fs::read_dir(&directory).expect("fixture directory") {
            let path = entry.expect("entry").path();
            if path.is_dir() {
                stack.push(path);
            } else {
                let relative = path
                    .strip_prefix(&dir)
                    .expect("inside the fixture directory")
                    .to_string_lossy()
                    .replace(std::path::MAIN_SEPARATOR, "/");
                if relative != "MANIFEST.sha256" {
                    present.insert(relative);
                }
            }
        }
    }
    assert_eq!(present, listed);
    assert_eq!(listed.len(), files);
}

/// `(objects, text, work, shape)` as the goldens write it.
pub(crate) const fn charge(objects: u64, text: u64, work: u64, shape: u64) -> ConstructionCharge {
    ConstructionCharge::new(objects, text, work, shape)
}

/// The sum of two usages.
pub(crate) fn sum(left: ConstructionCharge, right: ConstructionCharge) -> ConstructionCharge {
    charge(
        left.objects + right.objects,
        left.text_bytes + right.text_bytes,
        left.work + right.work,
        left.shape_slots + right.shape_slots,
    )
}

/// The difference of two usages (`after - before`).
pub(crate) fn delta(after: ConstructionCharge, before: ConstructionCharge) -> ConstructionCharge {
    charge(
        after.objects - before.objects,
        after.text_bytes - before.text_bytes,
        after.work - before.work,
        after.shape_slots - before.shape_slots,
    )
}

/// `(1,12,13,0)`
fn tuple(text: &str) -> ConstructionCharge {
    let inner = text
        .trim()
        .strip_prefix('(')
        .and_then(|rest| rest.strip_suffix(')'))
        .expect("(o,t,w,s)");
    let values: Vec<u64> = inner
        .split(',')
        .map(|value| value.parse().expect("number"))
        .collect();
    let [objects, text, work, shape] = values[..] else {
        panic!("four numbers in {text}");
    };
    charge(objects, text, work, shape)
}

/// `objects=… text=… work=… shape=…` of a golden line.
fn totals(line: &str) -> ConstructionCharge {
    let mut fields = BTreeMap::new();
    for word in line.split_whitespace() {
        if let Some((key, value)) = word.split_once('=')
            && let Ok(value) = value.parse::<u64>()
        {
            fields.insert(key, value);
        }
    }
    charge(
        fields["objects"],
        fields["text"],
        fields["work"],
        fields["shape"],
    )
}

/// The parsed `tools/charge-goldens.txt` of the accepted packet.
pub(crate) struct Goldens {
    registry: BTreeMap<String, ConstructionCharge>,
    mapping: BTreeMap<String, ConstructionCharge>,
    load_total: BTreeMap<String, ConstructionCharge>,
    load_phases: BTreeMap<String, BTreeMap<String, ConstructionCharge>>,
    load_stop: BTreeMap<String, String>,
}

impl Goldens {
    pub(crate) fn load() -> Self {
        let text = std::fs::read_to_string(fixture_dir("b1-sources").join("charge-goldens.txt"))
            .expect("charge goldens");
        let mut goldens = Self {
            registry: BTreeMap::new(),
            mapping: BTreeMap::new(),
            load_total: BTreeMap::new(),
            load_phases: BTreeMap::new(),
            load_stop: BTreeMap::new(),
        };
        let mut current_load: Option<String> = None;
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("registry ") {
                let (case, tail) = rest.split_once(": ").expect("case: totals");
                goldens.registry.insert(case.to_owned(), totals(tail));
                current_load = None;
            } else if let Some(rest) = line.strip_prefix("mapping ") {
                let (case, tail) = rest.split_once(": ").expect("case: totals");
                goldens.mapping.insert(case.to_owned(), totals(tail));
                current_load = None;
            } else if let Some(rest) = line.strip_prefix("load ") {
                let (case, tail) = rest.split_once(": ").expect("case: totals");
                goldens.load_total.insert(case.to_owned(), totals(tail));
                current_load = Some(case.to_owned());
            } else if let (Some(case), Some(rest)) =
                (current_load.as_ref(), line.strip_prefix("  phases "))
            {
                let mut phases = BTreeMap::new();
                for word in rest.split_whitespace() {
                    let (phase, value) = word.split_once('=').expect("Phase=(…)");
                    phases.insert(phase.to_owned(), tuple(value));
                }
                goldens.load_phases.insert(case.clone(), phases);
            } else if let (Some(case), Some(rest)) =
                (current_load.as_ref(), line.strip_prefix("  stop="))
            {
                goldens.load_stop.insert(case.clone(), rest.to_owned());
            } else if !line.starts_with("  ") {
                current_load = None;
            }
        }
        goldens
    }

    /// The `RegistryOnly` usage of a case (at its stop, for a refused case).
    pub(crate) fn registry(&self, case: &str) -> ConstructionCharge {
        *self
            .registry
            .get(case)
            .unwrap_or_else(|| panic!("registry golden for {case}"))
    }

    pub(crate) fn has_registry(&self, case: &str) -> bool {
        self.registry.contains_key(case)
    }

    /// The mapping-phase usage of a `MappingOnly` case.
    pub(crate) fn mapping(&self, case: &str) -> Option<ConstructionCharge> {
        self.mapping.get(case).copied()
    }

    /// The whole-load Graph-purpose golden of an ONNX case.
    pub(crate) fn load_total(&self, case: &str) -> ConstructionCharge {
        *self
            .load_total
            .get(case)
            .unwrap_or_else(|| panic!("load golden for {case}"))
    }

    /// One phase of the whole-load Graph-purpose golden of an ONNX case.
    pub(crate) fn load_phase(&self, case: &str, phase: &str) -> Option<ConstructionCharge> {
        self.load_phases.get(case)?.get(phase).copied()
    }

    /// The recorded stop of a whole Graph-purpose load.
    pub(crate) fn load_stop(&self, case: &str) -> Option<&str> {
        self.load_stop.get(case).map(String::as_str)
    }

    /// Every case with a whole-load golden.
    pub(crate) fn load_cases(&self) -> impl Iterator<Item = &String> {
        self.load_total.keys()
    }
}
