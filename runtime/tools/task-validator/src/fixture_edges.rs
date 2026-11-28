// =============================================================================
// File: fixture_edges.rs
// Description: The mechanical guard of ONNX B1 decision D5: `tenta-model-runtime`'s `fixture`
//              feature (which carries the test-only panic-injection lender) is enabled only from
//              development dependency tables. Every manifest under `runtime/` is read as TOML.
// Example: validate_fixture_feature_edges(Path::new("."), &mut errors)
// =============================================================================

//! Decision D5 accepted the test-only panic-injection constructor of the model-load budget behind
//! the public `fixture` feature "on the condition of a mechanical check that `fixture` is never
//! enabled outside `[dev-dependencies]`" (TF-P02-023 ONNX B1 readiness packet, charge contract
//! section 3.4). This check is that condition. `E149` is reported when:
//!
//! - a dependency on `tenta-model-runtime` (by name, or renamed through `package`) enables
//!   `fixture` in any table other than `[dev-dependencies]` or `[target.'…'.dev-dependencies]` —
//!   `[dependencies]`, `[build-dependencies]`, their target forms and `[workspace.dependencies]`
//!   included;
//! - a `[features]` entry of another crate forwards `tenta-model-runtime/fixture` (a forwarding
//!   entry can only name a normal dependency);
//! - `tenta-model-runtime`'s own `default` feature, or any other of its own features, lists
//!   `fixture`;
//! - a manifest cannot be read as the TOML subset Cargo manifests here use. Unreadable is a
//!   refusal, never a pass.
//!
//! The reader is a small TOML parser (tables, array tables, dotted and quoted keys, basic and
//! literal strings, arrays, inline tables, integers and booleans), not a line pattern: a feature
//! list split over several lines, an inline table, a dotted key and a `[dependencies.name]` table
//! are all the same value to it.

use crate::{ValidationError, ValidatorError, validation_error};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

/// The crate whose `fixture` feature the guard protects.
const GUARDED_PACKAGE: &str = "tenta-model-runtime";
/// The protected feature.
const GUARDED_FEATURE: &str = "fixture";

/// One TOML value, as far as Cargo manifests need.
#[derive(Clone, Debug, PartialEq)]
enum CargoManifestValue {
    Text(String),
    Scalar(String),
    List(Vec<CargoManifestValue>),
    Table(BTreeMap<String, CargoManifestValue>, usize),
}

impl CargoManifestValue {
    fn table(&self) -> Option<&BTreeMap<String, CargoManifestValue>> {
        match self {
            Self::Table(entries, _) => Some(entries),
            _ => None,
        }
    }

    fn text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }

    fn line(&self) -> usize {
        match self {
            Self::Table(_, line) => *line,
            _ => 0,
        }
    }

    /// Whether this is an array of strings containing `wanted`.
    fn lists(&self, wanted: &str) -> bool {
        matches!(self, Self::List(items) if items.iter().any(|item| item.text() == Some(wanted)))
    }
}

/// A manifest that is not the TOML subset this reader accepts.
#[derive(Debug)]
struct CargoManifestError {
    line: usize,
    reason: String,
}

/// A small TOML reader over one manifest's text.
struct CargoManifestReader<'a> {
    bytes: &'a [u8],
    position: usize,
    line: usize,
}

type ManifestResult<T> = Result<T, CargoManifestError>;

impl<'a> CargoManifestReader<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            position: 0,
            line: 1,
        }
    }

    fn fail<T>(&self, reason: impl Into<String>) -> ManifestResult<T> {
        Err(CargoManifestError {
            line: self.line,
            reason: reason.into(),
        })
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.position).copied()
    }

    fn bump(&mut self) -> Option<u8> {
        let byte = self.peek()?;
        self.position += 1;
        if byte == b'\n' {
            self.line += 1;
        }
        Some(byte)
    }

    /// Skips spaces and tabs only.
    fn skip_blank(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t')) {
            self.bump();
        }
    }

    /// Skips whitespace, newlines and comments (inside arrays and between statements).
    fn skip_space(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => {
                    self.bump();
                }
                Some(b'#') => {
                    while !matches!(self.peek(), None | Some(b'\n')) {
                        self.bump();
                    }
                }
                _ => return,
            }
        }
    }

    /// After a statement: only blanks and an optional comment may remain on the line.
    fn end_of_statement(&mut self) -> ManifestResult<()> {
        self.skip_blank();
        if self.peek() == Some(b'#') {
            while !matches!(self.peek(), None | Some(b'\n')) {
                self.bump();
            }
        }
        match self.peek() {
            None => Ok(()),
            Some(b'\n') => {
                self.bump();
                Ok(())
            }
            Some(b'\r') => {
                self.bump();
                if self.peek() == Some(b'\n') {
                    self.bump();
                }
                Ok(())
            }
            Some(other) => self.fail(format!(
                "unexpected `{}` after a statement",
                char::from(other)
            )),
        }
    }

    fn parse(mut self) -> ManifestResult<CargoManifestValue> {
        let mut root = CargoManifestValue::Table(BTreeMap::new(), 1);
        let mut current: Vec<String> = Vec::new();
        loop {
            self.skip_space();
            let Some(byte) = self.peek() else {
                return Ok(root);
            };
            if byte == b'[' {
                let line = self.line;
                self.bump();
                let array = self.peek() == Some(b'[');
                if array {
                    self.bump();
                }
                self.skip_blank();
                let path = self.key_path()?;
                self.skip_blank();
                if self.bump() != Some(b']') || (array && self.bump() != Some(b']')) {
                    return self.fail("unterminated table header");
                }
                self.end_of_statement()?;
                if array {
                    let parent =
                        descend(&mut root, path.split_last().map_or(&[][..], |s| s.1), line)
                            .map_err(|reason| CargoManifestError { line, reason })?;
                    let Some(last) = path.last() else {
                        return self.fail("empty array-table header");
                    };
                    let CargoManifestValue::Table(entries, _) = parent else {
                        return self.fail("array table under a value");
                    };
                    let slot = entries
                        .entry(last.clone())
                        .or_insert_with(|| CargoManifestValue::List(Vec::new()));
                    let CargoManifestValue::List(items) = slot else {
                        return self.fail("array table redefines a value");
                    };
                    items.push(CargoManifestValue::Table(BTreeMap::new(), line));
                    // Keys of an array-table element are not read by this guard; give the element
                    // a unique path so its keys stay inside it.
                    let mut element = path.clone();
                    element.push(format!("#{}", items.len() - 1));
                    current = element;
                } else {
                    descend(&mut root, &path, line)
                        .map_err(|reason| CargoManifestError { line, reason })?;
                    current = path;
                }
                continue;
            }
            let line = self.line;
            let key = self.key_path()?;
            self.skip_blank();
            if self.bump() != Some(b'=') {
                return self.fail("expected `=` after a key");
            }
            self.skip_blank();
            let value = self.value()?;
            self.end_of_statement()?;
            // Keys of an array-table element (`[[example]]`, `[[bin]]`) are not read by this guard.
            if current.iter().any(|segment| segment.starts_with('#')) {
                continue;
            }
            let mut target = current.clone();
            target.extend(key);
            insert(&mut root, &target, value, line)
                .map_err(|reason| CargoManifestError { line, reason })?;
        }
    }

    /// `a.b."c d".'e'`
    fn key_path(&mut self) -> ManifestResult<Vec<String>> {
        let mut path = Vec::new();
        loop {
            self.skip_blank();
            let segment = match self.peek() {
                Some(b'"') => self.basic_string()?,
                Some(b'\'') => self.literal_string()?,
                Some(byte) if is_bare(byte) => {
                    let start = self.position;
                    while self.peek().is_some_and(is_bare) {
                        self.bump();
                    }
                    String::from_utf8_lossy(
                        self.bytes.get(start..self.position).unwrap_or_default(),
                    )
                    .into_owned()
                }
                _ => return self.fail("expected a key"),
            };
            path.push(segment);
            self.skip_blank();
            if self.peek() == Some(b'.') {
                self.bump();
                continue;
            }
            return Ok(path);
        }
    }

    fn basic_string(&mut self) -> ManifestResult<String> {
        self.bump();
        if self.peek() == Some(b'"') && self.bytes.get(self.position + 1) == Some(&b'"') {
            return self.fail("multi-line strings are not used in manifests here");
        }
        let mut out = Vec::new();
        loop {
            match self.bump() {
                None | Some(b'\n') => return self.fail("unterminated string"),
                Some(b'"') => break,
                Some(b'\\') => match self.bump() {
                    Some(b'"') => out.push(b'"'),
                    Some(b'\\') => out.push(b'\\'),
                    Some(b'n') => out.push(b'\n'),
                    Some(b't') => out.push(b'\t'),
                    Some(b'r') => out.push(b'\r'),
                    _ => return self.fail("unsupported string escape"),
                },
                Some(byte) => out.push(byte),
            }
        }
        Ok(String::from_utf8_lossy(&out).into_owned())
    }

    fn literal_string(&mut self) -> ManifestResult<String> {
        self.bump();
        let start = self.position;
        loop {
            match self.bump() {
                None | Some(b'\n') => return self.fail("unterminated literal string"),
                Some(b'\'') => break,
                Some(_) => {}
            }
        }
        Ok(
            String::from_utf8_lossy(self.bytes.get(start..self.position - 1).unwrap_or_default())
                .into_owned(),
        )
    }

    fn value(&mut self) -> ManifestResult<CargoManifestValue> {
        match self.peek() {
            Some(b'"') => Ok(CargoManifestValue::Text(self.basic_string()?)),
            Some(b'\'') => Ok(CargoManifestValue::Text(self.literal_string()?)),
            Some(b'[') => {
                self.bump();
                let mut items = Vec::new();
                loop {
                    self.skip_space();
                    if self.peek() == Some(b']') {
                        self.bump();
                        return Ok(CargoManifestValue::List(items));
                    }
                    items.push(self.value()?);
                    self.skip_space();
                    match self.bump() {
                        Some(b',') => {}
                        Some(b']') => return Ok(CargoManifestValue::List(items)),
                        _ => return self.fail("expected `,` or `]` in an array"),
                    }
                }
            }
            Some(b'{') => {
                let line = self.line;
                self.bump();
                let mut table = CargoManifestValue::Table(BTreeMap::new(), line);
                self.skip_blank();
                if self.peek() == Some(b'}') {
                    self.bump();
                    return Ok(table);
                }
                loop {
                    self.skip_blank();
                    let key = self.key_path()?;
                    self.skip_blank();
                    if self.bump() != Some(b'=') {
                        return self.fail("expected `=` in an inline table");
                    }
                    self.skip_blank();
                    let value = self.value()?;
                    insert(&mut table, &key, value, line)
                        .map_err(|reason| CargoManifestError { line, reason })?;
                    self.skip_blank();
                    match self.bump() {
                        Some(b',') => {}
                        Some(b'}') => return Ok(table),
                        _ => return self.fail("expected `,` or `}` in an inline table"),
                    }
                }
            }
            Some(byte) if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'+' | b'_') => {
                let start = self.position;
                while self.peek().is_some_and(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'-' | b'+' | b'_' | b'.')
                }) {
                    self.bump();
                }
                let raw = String::from_utf8_lossy(
                    self.bytes.get(start..self.position).unwrap_or_default(),
                )
                .into_owned();
                let numeric = raw
                    .bytes()
                    .all(|b| b.is_ascii_digit() || matches!(b, b'_' | b'.' | b'-' | b'+'));
                if raw == "true" || raw == "false" || numeric {
                    Ok(CargoManifestValue::Scalar(raw))
                } else {
                    self.fail(format!("unsupported value `{raw}`"))
                }
            }
            _ => self.fail("expected a value"),
        }
    }
}

const fn is_bare(byte: u8) -> bool {
    byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-'
}

/// Walks to (creating) the table at `path`.
fn descend<'v>(
    root: &'v mut CargoManifestValue,
    path: &[String],
    line: usize,
) -> Result<&'v mut CargoManifestValue, String> {
    let mut node = root;
    for segment in path {
        let CargoManifestValue::Table(entries, _) = node else {
            return Err(format!("`{segment}` is under a value, not a table"));
        };
        node = entries
            .entry(segment.clone())
            .or_insert_with(|| CargoManifestValue::Table(BTreeMap::new(), line));
        if let CargoManifestValue::List(items) = node {
            node = items
                .last_mut()
                .ok_or_else(|| format!("`{segment}` is an empty array"))?;
        }
    }
    Ok(node)
}

fn insert(
    root: &mut CargoManifestValue,
    path: &[String],
    value: CargoManifestValue,
    line: usize,
) -> Result<(), String> {
    let Some((last, parents)) = path.split_last() else {
        return Err(String::from("empty key"));
    };
    let CargoManifestValue::Table(entries, _) = descend(root, parents, line)? else {
        return Err(format!("`{last}` is under a value, not a table"));
    };
    if entries.contains_key(last) {
        return Err(format!("`{last}` is defined twice"));
    }
    entries.insert(last.clone(), value);
    Ok(())
}

/// Every `Cargo.toml` under `runtime/`, skipping build output and hidden directories.
fn manifests(directory: &Path, found: &mut Vec<PathBuf>) -> Result<(), ValidatorError> {
    let mut entries = fs::read_dir(directory)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort();
    for path in entries {
        let name = path
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .unwrap_or_default();
        if path.is_dir() {
            if name == "target" || name.starts_with('.') {
                continue;
            }
            manifests(&path, found)?;
        } else if name == "Cargo.toml" {
            found.push(path);
        }
    }
    Ok(())
}

/// Whether a dependency table's key/value pair is a dependency on the guarded package.
fn names_guarded_package(key: &str, value: &CargoManifestValue) -> bool {
    match value.table().and_then(|table| table.get("package")) {
        Some(package) => package.text() == Some(GUARDED_PACKAGE),
        None => key == GUARDED_PACKAGE,
    }
}

/// The dependency tables of one manifest, with whether each is a development table.
fn dependency_tables(
    manifest: &CargoManifestValue,
) -> Vec<(String, bool, &BTreeMap<String, CargoManifestValue>)> {
    let mut tables = Vec::new();
    let Some(root) = manifest.table() else {
        return tables;
    };
    for (name, development) in [
        ("dependencies", false),
        ("build-dependencies", false),
        ("dev-dependencies", true),
    ] {
        if let Some(table) = root.get(name).and_then(CargoManifestValue::table) {
            tables.push((format!("[{name}]"), development, table));
        }
    }
    if let Some(targets) = root.get("target").and_then(CargoManifestValue::table) {
        for (platform, target) in targets {
            let Some(target) = target.table() else {
                continue;
            };
            for (name, development) in [
                ("dependencies", false),
                ("build-dependencies", false),
                ("dev-dependencies", true),
            ] {
                if let Some(table) = target.get(name).and_then(CargoManifestValue::table) {
                    tables.push((format!("[target.'{platform}'.{name}]"), development, table));
                }
            }
        }
    }
    if let Some(table) = root
        .get("workspace")
        .and_then(CargoManifestValue::table)
        .and_then(|workspace| workspace.get("dependencies"))
        .and_then(CargoManifestValue::table)
    {
        tables.push((String::from("[workspace.dependencies]"), false, table));
    }
    tables
}

/// The findings of one manifest's text, as `(line, message)`.
fn manifest_findings(text: &str) -> Vec<(usize, String)> {
    let manifest = match CargoManifestReader::new(text).parse() {
        Ok(manifest) => manifest,
        Err(error) => {
            return vec![(
                error.line,
                format!(
                    "the manifest cannot be read as TOML ({}), so nothing shows that \
                     `{GUARDED_PACKAGE}/{GUARDED_FEATURE}` stays a development-only edge (D5)",
                    error.reason
                ),
            )];
        }
    };
    let mut findings = Vec::new();
    let package = manifest
        .table()
        .and_then(|root| root.get("package"))
        .and_then(CargoManifestValue::table)
        .and_then(|package| package.get("name"))
        .and_then(CargoManifestValue::text)
        .unwrap_or_default()
        .to_owned();
    let mut aliases = Vec::new();
    for (table_name, development, table) in dependency_tables(&manifest) {
        for (key, value) in table {
            if !names_guarded_package(key, value) {
                continue;
            }
            if !development {
                aliases.push(key.clone());
            }
            let enables = value
                .table()
                .and_then(|entry| entry.get("features"))
                .is_some_and(|features| features.lists(GUARDED_FEATURE));
            if enables && !development {
                findings.push((
                    value.line(),
                    format!(
                        "`{key}` enables `{GUARDED_PACKAGE}`'s `{GUARDED_FEATURE}` feature in \
                         {table_name}; the test-only panic-injection lender may be enabled only \
                         from `[dev-dependencies]` (TF-P02-023 decision D5)"
                    ),
                ));
            }
        }
    }
    let features = manifest
        .table()
        .and_then(|root| root.get("features"))
        .and_then(CargoManifestValue::table);
    if let Some(features) = features {
        for (feature, members) in features {
            let CargoManifestValue::List(members) = members else {
                continue;
            };
            for member in members.iter().filter_map(CargoManifestValue::text) {
                if package == GUARDED_PACKAGE {
                    if member == GUARDED_FEATURE {
                        findings.push((
                            0,
                            format!(
                                "`{GUARDED_PACKAGE}`'s own feature `{feature}` lists \
                                 `{GUARDED_FEATURE}`, so a normal dependency could enable the \
                                 test-only lender (TF-P02-023 decision D5)"
                            ),
                        ));
                    }
                    continue;
                }
                let Some((dependency, enabled)) = member.split_once('/') else {
                    continue;
                };
                let dependency = dependency.trim_end_matches('?');
                let forwards_guarded = dependency == GUARDED_PACKAGE
                    || aliases.iter().any(|alias| alias == dependency);
                if forwards_guarded && enabled == GUARDED_FEATURE {
                    findings.push((
                        0,
                        format!(
                            "feature `{feature}` forwards `{member}`; a forwarding entry can only \
                             name a normal dependency, so it would ship the test-only lender \
                             (TF-P02-023 decision D5)"
                        ),
                    ));
                }
            }
        }
    }
    findings
}

/// `E149`: `tenta-model-runtime`'s `fixture` feature is enabled only from development tables.
pub(crate) fn validate_fixture_feature_edges(
    root: &Path,
    errors: &mut Vec<ValidationError>,
) -> Result<(), ValidatorError> {
    let runtime = root.join("runtime");
    if !runtime.is_dir() {
        return Ok(());
    }
    let mut found = Vec::new();
    manifests(&runtime, &mut found)?;
    for path in found {
        let text = fs::read_to_string(&path)?;
        let relative = path.strip_prefix(root).unwrap_or(&path).to_path_buf();
        for (line, message) in manifest_findings(&text) {
            errors.push(validation_error(&relative, line.max(1), "E149", message));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{manifest_findings, validate_fixture_feature_edges};
    use std::fs;

    fn clean(text: &str) {
        let findings = manifest_findings(text);
        assert!(
            findings.is_empty(),
            "unexpected findings {findings:?} in\n{text}"
        );
    }

    fn refused(text: &str) {
        assert!(
            !manifest_findings(text).is_empty(),
            "expected an E149 finding in\n{text}"
        );
    }

    #[test]
    fn development_edges_are_clean() {
        clean(
            r#"
[package]
name = "tenta-adapters"
[dependencies]
tenta-model-runtime = { path = "../model-runtime" }
[dev-dependencies]
tenta-model-runtime = { path = "../model-runtime", features = ["fixture"] }
"#,
        );
        clean(
            r#"
[package]
name = "a"
[target.'cfg(unix)'.dev-dependencies]
tenta-model-runtime = { path = "../model-runtime", features = [
    "fixture", # the lender
] }
[features]
fixture = ["tenta-kernels/fixture"]
"#,
        );
        clean(
            r#"
[package]
name = "tenta-model-runtime"
[features]
fixture = ["tenta-kernels/fixture"]
[[example]]
name = "flow"
required-features = ["fixture"]
"#,
        );
    }

    #[test]
    fn normal_build_and_workspace_edges_are_refused() {
        refused(
            r#"
[package]
name = "a"
[dependencies]
tenta-model-runtime = { path = "../model-runtime", features = ["fixture"] }
"#,
        );
        refused(
            r#"
[package]
name = "a"
[dependencies]
tenta-model-runtime = { path = "../model-runtime", features = [
    "other",
    "fixture",
] }
"#,
        );
        refused(
            r#"
[package]
name = "a"
[dependencies.tenta-model-runtime]
path = "../model-runtime"
features = ["fixture"]
"#,
        );
        refused(
            r#"
[package]
name = "a"
[dependencies]
tenta-model-runtime.path = "../model-runtime"
tenta-model-runtime.features = ["fixture"]
"#,
        );
        refused(
            r#"
[package]
name = "a"
[build-dependencies]
tenta-model-runtime = { path = "../model-runtime", features = ["fixture"] }
"#,
        );
        refused(
            r#"
[package]
name = "a"
[target.'cfg(unix)'.dependencies]
tenta-model-runtime = { path = "../model-runtime", features = ["fixture"] }
"#,
        );
        refused(
            r#"
[package]
name = "a"
[dependencies]
runtime = { package = "tenta-model-runtime", path = "../model-runtime", features = ["fixture"] }
"#,
        );
        refused(
            r#"
[workspace.dependencies]
tenta-model-runtime = { path = "crates/model-runtime", features = ["fixture"] }
"#,
        );
    }

    #[test]
    fn forwarding_and_default_enabling_are_refused() {
        refused(
            r#"
[package]
name = "a"
[dependencies]
tenta-model-runtime = { path = "../model-runtime" }
[features]
testing = ["tenta-model-runtime/fixture"]
"#,
        );
        refused(
            r#"
[package]
name = "a"
[dependencies]
runtime = { package = "tenta-model-runtime", path = "../model-runtime", optional = true }
[features]
testing = ["runtime?/fixture"]
"#,
        );
        refused(
            r#"
[package]
name = "tenta-model-runtime"
[features]
default = ["fixture"]
fixture = []
"#,
        );
    }

    #[test]
    fn an_unreadable_manifest_is_refused_not_passed() {
        refused("[package\nname = \"a\"\n");
        refused("[package]\nname = \"a\" trailing\n");
    }

    /// The negative control of D5 on a real tree: a temporary manifest that enables the feature
    /// under `[dependencies]` fails the repository check, and the same tree without it passes.
    #[test]
    fn a_temporary_normal_edge_fails_the_repository_check() {
        let root = std::env::temp_dir().join(format!(
            "task-validator-fixture-edges-{}",
            std::process::id()
        ));
        let crate_dir = root.join("runtime").join("crates").join("probe");
        fs::create_dir_all(&crate_dir).expect("temporary crate directory");
        let manifest = crate_dir.join("Cargo.toml");
        fs::write(
            &manifest,
            "[package]\nname = \"probe\"\n[dev-dependencies]\ntenta-model-runtime = { path = \"../model-runtime\", features = [\"fixture\"] }\n",
        )
        .expect("temporary manifest");
        let mut errors = Vec::new();
        validate_fixture_feature_edges(&root, &mut errors).expect("reads the tree");
        assert!(errors.is_empty(), "a development edge passes: {errors:?}");

        fs::write(
            &manifest,
            "[package]\nname = \"probe\"\n[dependencies]\ntenta-model-runtime = { path = \"../model-runtime\", features = [\"fixture\"] }\n",
        )
        .expect("temporary manifest");
        let mut errors = Vec::new();
        validate_fixture_feature_edges(&root, &mut errors).expect("reads the tree");
        let _ = fs::remove_dir_all(&root);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(errors.first().map(|error| error.code), Some("E149"));
        assert_eq!(errors.first().map(|error| error.line), Some(4));
    }
}
