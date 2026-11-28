// =============================================================================
// File: profile.rs
// Description: Layered hardware profiles: universal, type, vendor, family, device, discovery,
//              measurement — with the source of every capability kept, and contradictions refused.
// Example: stack.for_device(&selector).resolve()?
// =============================================================================

use crate::descriptor::{DeviceFamilyId, DeviceKind, VendorId};
use crate::error::{DeviceError, DeviceResult, ProfileConflict, ProfileDefect, VariantSubject};
use crate::toml::{TomlDocument, TomlTable, TomlValue};
use std::collections::BTreeMap;
use std::fmt;
use std::fs;
use std::path::Path;
use tenta_core_types::CapabilityId;

/// The schema version of a profile file this build understands.
///
/// An unknown version is refused rather than read as this one: a file whose meaning changed
/// silently is the way a profile starts describing hardware that is not there.
pub const PROFILE_SCHEMA_VERSION: u64 = 1;

/// The only keys a profile file may carry, at each level.
///
/// Everything outside these lists is a refusal. A key a reader ignores is a declaration its author
/// believes they made, and combined with "an undeclared capability answers no" it is a silent
/// downgrade — the outcome this crate ranks worst.
const ROOT_KEYS: [&str; 1] = ["schema_version"];
const ROOT_TABLES: [&str; 1] = ["layer"];
const ROOT_ARRAYS: [&str; 1] = ["capability"];
const LAYER_KEYS: [&str; 2] = ["kind", "selector"];
const CAPABILITY_KEYS: [&str; 6] = ["namespace", "name", "version", "boolean", "integer", "text"];

/// A value a profile layer declares about hardware.
///
/// Three shapes, matching what a hardware fact can be: a flag, a count, a name. The parser behind
/// the profile files is crate-private; this is the type the rest of the runtime sees.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum FactValue {
    Boolean(bool),
    Integer(u64),
    Text(String),
}

impl FactValue {
    #[must_use]
    pub const fn as_boolean(&self) -> Option<bool> {
        match self {
            Self::Boolean(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub const fn as_integer(&self) -> Option<u64> {
        match self {
            Self::Integer(value) => Some(*value),
            _ => None,
        }
    }

    #[must_use]
    pub fn as_text(&self) -> Option<&str> {
        match self {
            Self::Text(text) => Some(text),
            _ => None,
        }
    }
}

impl fmt::Display for FactValue {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Boolean(value) => write!(formatter, "{value}"),
            Self::Integer(value) => write!(formatter, "{value}"),
            Self::Text(value) => write!(formatter, "{value}"),
        }
    }
}

impl From<&TomlValue> for FactValue {
    fn from(value: &TomlValue) -> Self {
        match value {
            TomlValue::Boolean(value) => Self::Boolean(*value),
            TomlValue::Integer(value) => Self::Integer(*value),
            TomlValue::Text(value) => Self::Text(value.clone()),
        }
    }
}

/// One layer of the stack, in the order it is applied.
///
/// The order is a real order — later layers are more specific — and it is the only order in this
/// crate. It is not a compliance ladder and it says nothing about authority: a later layer may add
/// what an earlier one did not say, and may not contradict it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ProfileLayerKind {
    Universal,
    DeviceType,
    Vendor,
    Family,
    Device,
    /// What the adapter itself reported. Not a file.
    Discovery,
    /// What measurement and autotuning established. Not a file either.
    Measurement,
}

impl ProfileLayerKind {
    /// Position in the layering order.
    #[must_use]
    pub const fn rank(self) -> u8 {
        match self {
            Self::Universal => 0,
            Self::DeviceType => 1,
            Self::Vendor => 2,
            Self::Family => 3,
            Self::Device => 4,
            Self::Discovery => 5,
            Self::Measurement => 6,
        }
    }

    /// Whether this layer is a static file rather than something observed.
    #[must_use]
    pub const fn is_static(self) -> bool {
        matches!(
            self,
            Self::Universal | Self::DeviceType | Self::Vendor | Self::Family | Self::Device
        )
    }

    /// Whether this layer selects the devices it applies to. The universal layer applies to all of
    /// them and therefore may not carry a selector.
    #[must_use]
    pub const fn takes_selector(self) -> bool {
        matches!(
            self,
            Self::DeviceType | Self::Vendor | Self::Family | Self::Device
        )
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Universal => "universal",
            Self::DeviceType => "device-type",
            Self::Vendor => "vendor",
            Self::Family => "family",
            Self::Device => "device",
            Self::Discovery => "discovery",
            Self::Measurement => "measurement",
        }
    }

    /// Reads a layer kind out of a profile file. Unknown is a refusal.
    pub fn parse(text: &str) -> DeviceResult<Self> {
        match text {
            "universal" => Ok(Self::Universal),
            "device-type" => Ok(Self::DeviceType),
            "vendor" => Ok(Self::Vendor),
            "family" => Ok(Self::Family),
            "device" => Ok(Self::Device),
            // Discovery and measurement layers are produced in this process, never loaded from a
            // file: a file claiming to be discovery would be a static value wearing its authority.
            _ => Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ProfileLayerKind,
            }),
        }
    }
}

impl fmt::Display for ProfileLayerKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Where one capability value came from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapabilitySource {
    pub layer: ProfileLayerKind,
    /// Which vendor, family or device the layer applied to. `None` for the universal layer and for
    /// the observed layers.
    pub selector: Option<String>,
    /// Set when this value replaced what an adapter reported, because the adapter is known to
    /// report it wrongly.
    ///
    /// The record is part of the source rather than a side table: a correction that did not show up
    /// in the resolved profile would be indistinguishable from a profile that was simply wrong,
    /// which is the objection that kept corrections out of this crate in the first place.
    pub correction: Option<DriverBugCorrection>,
}

/// A static layer correcting a value an adapter reports wrongly.
///
/// Chapter 11 allows a static profile to *correct known driver defects* as well as supplement, and
/// this is the whole of that permission: the layer has to name the exact value it replaces and why,
/// the replaced value has to actually be the one the adapter reported, and the correction stays
/// visible in the resolved profile. A layer that named a different value than the one discovery
/// produced is refused rather than applied — that is a profile written against other hardware, not
/// a correction.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverBugCorrection {
    /// What the adapter reported, and what this correction replaces. Not optional: a correction
    /// that did not say what it corrects is an override.
    pub replaced: FactValue,
    /// Why. A defect identifier, a driver version, a bug number — text, because this crate is in no
    /// position to type the world's driver bugs, and it is carried into diagnostics unmodified.
    pub reason: String,
}

impl fmt::Display for CapabilitySource {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match (&self.selector, &self.correction) {
            (Some(selector), None) => write!(formatter, "{}({selector})", self.layer),
            (None, None) => write!(formatter, "{}", self.layer),
            (Some(selector), Some(correction)) => write!(
                formatter,
                "{}({selector}) correcting {} ({})",
                self.layer, correction.replaced, correction.reason
            ),
            (None, Some(correction)) => write!(
                formatter,
                "{} correcting {} ({})",
                self.layer, correction.replaced, correction.reason
            ),
        }
    }
}

/// A value together with the layer that put it there.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttributedFact {
    pub value: FactValue,
    pub source: CapabilitySource,
}

/// One layer: which layer it is, what it applies to, and what it says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileLayer {
    kind: ProfileLayerKind,
    selector: Option<String>,
    facts: BTreeMap<CapabilityId, FactValue>,
    corrections: BTreeMap<CapabilityId, (FactValue, DriverBugCorrection)>,
}

impl ProfileLayer {
    #[must_use]
    pub const fn new(kind: ProfileLayerKind, selector: Option<String>) -> Self {
        Self {
            kind,
            selector,
            facts: BTreeMap::new(),
            corrections: BTreeMap::new(),
        }
    }

    /// Declares one fact. Returns the previous value, if the layer already said something.
    pub fn declare(&mut self, capability: CapabilityId, value: FactValue) -> Option<FactValue> {
        self.facts.insert(capability, value)
    }

    #[must_use]
    pub const fn kind(&self) -> ProfileLayerKind {
        self.kind
    }

    #[must_use]
    pub fn selector(&self) -> Option<&str> {
        self.selector.as_deref()
    }

    /// Declares a correction of a value the adapter is known to report wrongly.
    ///
    /// Only a static layer may correct: a measurement that silently replaced discovery would be the
    /// override this crate refuses, and there would be nothing left to compare the two against.
    pub fn correct(
        &mut self,
        capability: CapabilityId,
        replaced: FactValue,
        value: FactValue,
        reason: &str,
    ) -> DeviceResult<()> {
        if !self.kind.is_static() {
            return Err(DeviceError::ProfileCorrectionFromObservedLayer { layer: self.kind });
        }
        self.corrections.insert(
            capability,
            (
                value,
                DriverBugCorrection {
                    replaced,
                    reason: reason.to_owned(),
                },
            ),
        );
        Ok(())
    }

    #[must_use]
    pub const fn corrections(&self) -> &BTreeMap<CapabilityId, (FactValue, DriverBugCorrection)> {
        &self.corrections
    }

    #[must_use]
    pub fn source(&self) -> CapabilitySource {
        CapabilitySource {
            layer: self.kind,
            selector: self.selector.clone(),
            correction: None,
        }
    }

    #[must_use]
    pub const fn facts(&self) -> &BTreeMap<CapabilityId, FactValue> {
        &self.facts
    }

    /// Whether this layer applies to a given device.
    #[must_use]
    pub fn applies_to(&self, device: &ProfileSelector) -> bool {
        match self.kind {
            ProfileLayerKind::Universal => true,
            ProfileLayerKind::DeviceType => self.selector.as_deref() == Some(device.kind.as_str()),
            ProfileLayerKind::Vendor => self.selector.as_deref() == Some(device.vendor.as_str()),
            ProfileLayerKind::Family => self.selector.as_deref() == Some(device.family.as_str()),
            ProfileLayerKind::Device => {
                self.selector.is_some() && self.selector.as_deref() == device.device.as_deref()
            }
            // Observed layers are built for one device and are never filtered by selector.
            ProfileLayerKind::Discovery | ProfileLayerKind::Measurement => true,
        }
    }

    /// Reads a layer out of a profile file.
    ///
    /// Profile files are untrusted input. An unknown schema version, a missing field, a key nobody
    /// understands, a capability entry with two values or a universal layer carrying a selector are
    /// all refusals carrying the line they were written on, and none of them has a default.
    pub fn from_toml(text: &str) -> DeviceResult<Self> {
        let document = TomlDocument::parse(text)?;
        allowlist(document.root(), &ROOT_KEYS)?;
        for name in document.table_names() {
            if !ROOT_TABLES.contains(&name.as_str()) {
                return Err(DeviceError::ProfileMalformed {
                    line: document.table(name).map_or(1, TomlTable::line),
                    defect: ProfileDefect::UnknownField,
                });
            }
        }
        for name in document.array_names() {
            if !ROOT_ARRAYS.contains(&name.as_str()) {
                return Err(DeviceError::ProfileMalformed {
                    line: document.array(name).first().map_or(1, TomlTable::line),
                    defect: ProfileDefect::UnknownField,
                });
            }
        }

        let schema =
            document
                .root()
                .get("schema_version")
                .ok_or(DeviceError::ProfileMalformed {
                    line: 1,
                    defect: ProfileDefect::MissingField,
                })?;
        let version = schema
            .value
            .as_integer()
            .ok_or(DeviceError::ProfileMalformed {
                line: schema.line,
                defect: ProfileDefect::UnsupportedValue,
            })?;
        if version != PROFILE_SCHEMA_VERSION {
            return Err(DeviceError::ProfileMalformed {
                line: schema.line,
                defect: ProfileDefect::UnknownSchemaVersion,
            });
        }

        let layer = document
            .table("layer")
            .ok_or(DeviceError::ProfileMalformed {
                line: 1,
                defect: ProfileDefect::MissingField,
            })?;
        allowlist(layer, &LAYER_KEYS)?;
        let kind_entry = layer.get("kind").ok_or(DeviceError::ProfileMalformed {
            line: layer.line(),
            defect: ProfileDefect::MissingField,
        })?;
        let kind = ProfileLayerKind::parse(kind_entry.value.as_text().ok_or(
            DeviceError::ProfileMalformed {
                line: kind_entry.line,
                defect: ProfileDefect::UnsupportedValue,
            },
        )?)?;

        let selector_entry = layer.get("selector");
        if kind.takes_selector() && selector_entry.is_none() {
            return Err(DeviceError::ProfileMalformed {
                line: layer.line(),
                defect: ProfileDefect::MissingField,
            });
        }
        if let (false, Some(entry)) = (kind.takes_selector(), selector_entry) {
            // A universal layer applies to everything, so a selector on it selects nothing and
            // would be silently ignored — which is how an author ends up believing a file is
            // scoped when it is not.
            return Err(DeviceError::ProfileMalformed {
                line: entry.line,
                defect: ProfileDefect::UnexpectedField,
            });
        }
        let selector = match selector_entry {
            None => None,
            Some(entry) => Some(
                entry
                    .value
                    .as_text()
                    .ok_or(DeviceError::ProfileMalformed {
                        line: entry.line,
                        defect: ProfileDefect::UnsupportedValue,
                    })?
                    .to_owned(),
            ),
        };

        let mut profile = Self::new(kind, selector);
        for entry in document.array("capability") {
            allowlist(entry, &CAPABILITY_KEYS)?;
            let line = entry.line();
            let namespace = text_field(entry, "namespace")?;
            let name = text_field(entry, "name")?;
            let version_entry = entry.get("version").ok_or(DeviceError::ProfileMalformed {
                line,
                defect: ProfileDefect::MissingField,
            })?;
            let version = version_entry
                .value
                .as_integer()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or(DeviceError::ProfileMalformed {
                    line: version_entry.line,
                    defect: ProfileDefect::UnsupportedValue,
                })?;

            let declared: Vec<&crate::toml::TomlEntry> = ["boolean", "integer", "text"]
                .into_iter()
                .filter_map(|field| entry.get(field))
                .collect();
            let [value] = declared.as_slice() else {
                return Err(DeviceError::ProfileMalformed {
                    line,
                    defect: ProfileDefect::AmbiguousFact,
                });
            };
            let capability = CapabilityId::new(namespace, name, version)?;
            if profile
                .declare(capability, FactValue::from(&value.value))
                .is_some()
            {
                return Err(DeviceError::ProfileMalformed {
                    line,
                    defect: ProfileDefect::DuplicateKey,
                });
            }
        }
        Ok(profile)
    }
}

fn allowlist(table: &TomlTable, allowed: &[&str]) -> DeviceResult<()> {
    for key in table.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(DeviceError::ProfileMalformed {
                line: table
                    .get(key)
                    .map_or_else(|| table.line(), |entry| entry.line),
                defect: ProfileDefect::UnknownField,
            });
        }
    }
    Ok(())
}

fn text_field<'a>(table: &'a TomlTable, key: &str) -> DeviceResult<&'a str> {
    let entry = table.get(key).ok_or(DeviceError::ProfileMalformed {
        line: table.line(),
        defect: ProfileDefect::MissingField,
    })?;
    entry.value.as_text().ok_or(DeviceError::ProfileMalformed {
        line: entry.line,
        defect: ProfileDefect::UnsupportedValue,
    })
}

/// Which device a stack is being resolved for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileSelector {
    pub kind: DeviceKind,
    pub vendor: VendorId,
    pub family: DeviceFamilyId,
    /// The specific device, when a profile exists for one.
    pub device: Option<String>,
}

/// The layers, in whatever order they were collected.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ProfileStack {
    layers: Vec<ProfileLayer>,
}

impl ProfileStack {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, layer: ProfileLayer) {
        self.layers.push(layer);
    }

    #[must_use]
    pub fn layers(&self) -> &[ProfileLayer] {
        &self.layers
    }

    /// The layers that apply to one device, in layering order.
    #[must_use]
    pub fn for_device(&self, device: &ProfileSelector) -> Self {
        let mut layers: Vec<ProfileLayer> = self
            .layers
            .iter()
            .filter(|layer| layer.applies_to(device))
            .cloned()
            .collect();
        layers.sort_by_key(|layer| layer.kind.rank());
        Self { layers }
    }

    /// Loads every static profile file under a directory.
    ///
    /// The runtime points this at `runtime/config/profiles/`. This crate loads profile data and
    /// does not define it: a hardware fact compiled into the device abstraction would be a fact
    /// nobody can correct without a release.
    pub fn load_from_directory(root: &Path) -> DeviceResult<Self> {
        let mut stack = Self::new();
        let mut files = Vec::new();
        collect_profiles(root, 0, &mut files)?;
        files.sort();
        for path in files {
            let text = fs::read_to_string(&path)
                .map_err(|error| DeviceError::ProfileUnreadable { kind: error.kind() })?;
            stack.push(ProfileLayer::from_toml(&text)?);
        }
        Ok(stack)
    }

    /// Applies the layers in order and records where every value came from.
    ///
    /// A later layer may say something no earlier layer said. It may not say something *else*: a
    /// static profile that contradicts what the adapter reported is refused rather than applied,
    /// and so is a measurement that contradicts discovery. The two places that have to agree are
    /// checked here instead of being remembered.
    pub fn resolve(&self) -> DeviceResult<ResolvedProfile> {
        let mut ordered: Vec<&ProfileLayer> = self.layers.iter().collect();
        ordered.sort_by_key(|layer| layer.kind.rank());

        let mut resolved: BTreeMap<CapabilityId, AttributedFact> = BTreeMap::new();
        for layer in ordered {
            for (capability, value) in layer.facts() {
                let source = layer.source();
                match resolved.get_mut(capability) {
                    None => {
                        resolved.insert(
                            capability.clone(),
                            AttributedFact {
                                value: value.clone(),
                                source,
                            },
                        );
                    }
                    Some(existing) if &existing.value == value => {
                        // Agreement. The more specific layer becomes the recorded source, because
                        // "discovery confirmed it" is the useful half of the diagnostic.
                        existing.source = source;
                    }
                    Some(existing) => {
                        return Err(DeviceError::ProfileConflict(Box::new(ProfileConflict {
                            capability: capability.clone(),
                            earlier: existing.clone(),
                            later: AttributedFact {
                                value: value.clone(),
                                source,
                            },
                        })));
                    }
                }
            }
        }

        // Second pass: the corrections. They are applied after every layer has been laid down,
        // because the value a static layer corrects is one an *observed* layer reports, and the
        // observed layers come last. A correction has to match what is actually there — the exact
        // value, present — or it is refused: a profile correcting a value this hardware never
        // reported was written against different hardware, and applying it would be the silent
        // override this crate exists to prevent.
        let mut corrected: Vec<&ProfileLayer> = self
            .layers
            .iter()
            .filter(|layer| !layer.corrections().is_empty())
            .collect();
        corrected.sort_by_key(|layer| layer.kind.rank());
        for layer in corrected {
            for (capability, (value, correction)) in layer.corrections() {
                let Some(existing) = resolved.get_mut(capability) else {
                    return Err(DeviceError::ProfileCorrectionUnmatched {
                        capability: capability.clone(),
                        expected: correction.replaced.clone(),
                        found: None,
                    });
                };
                if existing.value != correction.replaced {
                    return Err(DeviceError::ProfileCorrectionUnmatched {
                        capability: capability.clone(),
                        expected: correction.replaced.clone(),
                        found: Some(existing.value.clone()),
                    });
                }
                existing.value = value.clone();
                existing.source = CapabilitySource {
                    layer: layer.kind(),
                    selector: layer.selector().map(str::to_owned),
                    correction: Some(correction.clone()),
                };
            }
        }
        Ok(ResolvedProfile { facts: resolved })
    }
}

fn collect_profiles(
    directory: &Path,
    depth: usize,
    files: &mut Vec<std::path::PathBuf>,
) -> DeviceResult<()> {
    // A bound rather than a recursion that follows whatever it finds: a configuration tree is
    // input, and a deep or looping one must not become a stack overflow.
    if depth > 3 {
        return Ok(());
    }
    let entries = fs::read_dir(directory)
        .map_err(|error| DeviceError::ProfileUnreadable { kind: error.kind() })?;
    for entry in entries {
        let entry = entry.map_err(|error| DeviceError::ProfileUnreadable { kind: error.kind() })?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path)
            .map_err(|error| DeviceError::ProfileUnreadable { kind: error.kind() })?;
        if metadata.file_type().is_symlink() {
            // A symlink in a configuration tree can point anywhere, including outside it.
            continue;
        }
        if metadata.is_dir() {
            collect_profiles(&path, depth + 1, files)?;
        } else if path
            .extension()
            .is_some_and(|extension| extension == "toml")
        {
            files.push(path);
        }
    }
    Ok(())
}

/// Every capability the stack established, and where each came from.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ResolvedProfile {
    facts: BTreeMap<CapabilityId, AttributedFact>,
}

impl ResolvedProfile {
    /// A device with no profile at all. Not a device with default values: a device about which the
    /// profile layer says nothing, which is different and is what every query here reports.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn value_of(&self, capability: &CapabilityId) -> Option<&FactValue> {
        self.facts.get(capability).map(|fact| &fact.value)
    }

    /// Where a capability's value came from. Kept for diagnostics, which is the only reason a
    /// layered profile is auditable at all.
    #[must_use]
    pub fn source_of(&self, capability: &CapabilityId) -> Option<&CapabilitySource> {
        self.facts.get(capability).map(|fact| &fact.source)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&CapabilityId, &AttributedFact)> {
        self.facts.iter()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.facts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.facts.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn capability(namespace: &str, name: &str) -> CapabilityId {
        CapabilityId::new(namespace, name, 1).expect("canonical")
    }

    fn selector() -> ProfileSelector {
        ProfileSelector {
            kind: DeviceKind::Gpu,
            vendor: VendorId::new("amd").expect("canonical"),
            family: DeviceFamilyId::new("gfx1201").expect("canonical"),
            device: None,
        }
    }

    fn layer(kind: ProfileLayerKind, selector: Option<&str>) -> ProfileLayer {
        ProfileLayer::new(kind, selector.map(str::to_owned))
    }

    const FILE: &str = r#"
schema_version = 1

[layer]
kind = "family"
selector = "gfx1201"

[[capability]]
namespace = "execution"
name = "async-copy"
version = 1
boolean = true
"#;

    #[test]
    fn static_profile_cannot_contradict_discovery() {
        let async_copy = capability("execution", "async-copy");
        let mut vendor = layer(ProfileLayerKind::Vendor, Some("amd"));
        vendor.declare(async_copy.clone(), FactValue::Boolean(true));
        let mut discovery = layer(ProfileLayerKind::Discovery, None);
        discovery.declare(async_copy.clone(), FactValue::Boolean(false));

        let mut stack = ProfileStack::new();
        stack.push(vendor);
        stack.push(discovery);

        let conflict = stack
            .for_device(&selector())
            .resolve()
            .expect_err("the file says yes and the adapter says no");
        match conflict {
            DeviceError::ProfileConflict(conflict) => {
                assert_eq!(conflict.capability, async_copy);
                assert_eq!(conflict.earlier.source.layer, ProfileLayerKind::Vendor);
                assert_eq!(conflict.later.source.layer, ProfileLayerKind::Discovery);
                assert_eq!(conflict.earlier.value, FactValue::Boolean(true));
                assert_eq!(conflict.later.value, FactValue::Boolean(false));
            }
            other => panic!("expected a profile conflict, got {other:?}"),
        }
    }

    #[test]
    fn the_repository_profile_directory_is_refused_by_the_loader_it_was_written_for() {
        // The card names `runtime/config/profiles/` as the data source this crate loads, and the
        // loader had never been pointed at it: every test built its own tempdir. It is pointed at
        // it here, and the honest result is a refusal — the three files there are placeholders with
        // no `schema_version`, no `[layer]` table and two root keys the allowlist does not know.
        //
        // The test pins that fact rather than hiding it. When the files are rewritten to the
        // shipped schema (routed out of this card — see `evidence/TF-P02-004/routed-out.md`), this
        // assertion fails and whoever rewrites them updates it to assert the load instead.
        let directory = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("config")
            .join("profiles");
        assert!(
            directory.is_dir(),
            "the directory the card names has to exist: {}",
            directory.display()
        );
        match ProfileStack::load_from_directory(&directory) {
            Err(DeviceError::ProfileMalformed { defect, .. }) => {
                assert_eq!(defect, ProfileDefect::UnknownField);
            }
            other => {
                panic!("the placeholder profiles are still placeholders; loader answered {other:?}")
            }
        }
    }

    #[test]
    fn a_static_layer_may_correct_a_known_driver_defect_and_the_override_stays_visible() {
        // The other half of the normative sentence: a static profile may *correct* a known driver
        // defect, not only supplement. Until this existed, a correction was indistinguishable from
        // a contradiction and the whole layer was refused, so the permission had no realisation.
        let async_copy = capability("execution", "async-copy");
        let mut discovery = layer(ProfileLayerKind::Discovery, None);
        discovery.declare(async_copy.clone(), FactValue::Boolean(true));
        let mut vendor = layer(ProfileLayerKind::Vendor, Some("amd"));
        vendor
            .correct(
                async_copy.clone(),
                FactValue::Boolean(true),
                FactValue::Boolean(false),
                "driver reports async copy on a queue that stalls: vendor defect 4711",
            )
            .expect("a static layer may correct");

        let mut stack = ProfileStack::new();
        stack.push(discovery);
        stack.push(vendor);
        let resolved = stack
            .for_device(&selector())
            .resolve()
            .expect("a declared correction is applied");

        assert_eq!(
            resolved.value_of(&async_copy),
            Some(&FactValue::Boolean(false))
        );
        let source = resolved.source_of(&async_copy).expect("recorded");
        assert_eq!(source.layer, ProfileLayerKind::Vendor);
        let correction = source.correction.as_ref().expect("the override is visible");
        assert_eq!(correction.replaced, FactValue::Boolean(true));
        assert!(correction.reason.contains("4711"));
        assert!(source.to_string().contains("correcting"));

        // A correction that names a value this hardware never reported is refused, not applied:
        // that is a profile written against different hardware.
        let mut wrong = layer(ProfileLayerKind::Vendor, Some("amd"));
        wrong
            .correct(
                async_copy.clone(),
                FactValue::Boolean(false),
                FactValue::Boolean(true),
                "vendor defect 4711",
            )
            .expect("a static layer may correct");
        let mut discovered_true = layer(ProfileLayerKind::Discovery, None);
        discovered_true.declare(async_copy.clone(), FactValue::Boolean(true));
        let mut mismatched = ProfileStack::new();
        mismatched.push(discovered_true);
        mismatched.push(wrong);
        assert_eq!(
            mismatched.for_device(&selector()).resolve(),
            Err(DeviceError::ProfileCorrectionUnmatched {
                capability: async_copy.clone(),
                expected: FactValue::Boolean(false),
                found: Some(FactValue::Boolean(true)),
            })
        );

        // A correction of something nobody declared is not a correction either.
        let mut orphan_layer = layer(ProfileLayerKind::Vendor, Some("amd"));
        orphan_layer
            .correct(
                async_copy.clone(),
                FactValue::Boolean(true),
                FactValue::Boolean(false),
                "vendor defect 4711",
            )
            .expect("a static layer may correct");
        let mut orphan = ProfileStack::new();
        orphan.push(orphan_layer);
        assert_eq!(
            orphan.for_device(&selector()).resolve(),
            Err(DeviceError::ProfileCorrectionUnmatched {
                capability: async_copy.clone(),
                expected: FactValue::Boolean(true),
                found: None,
            })
        );

        // And an observed layer may not correct at all: a measurement replacing discovery leaves
        // nothing to compare the two against.
        let mut measurement = layer(ProfileLayerKind::Measurement, None);
        assert_eq!(
            measurement.correct(
                async_copy,
                FactValue::Boolean(true),
                FactValue::Boolean(false),
                "measured otherwise",
            ),
            Err(DeviceError::ProfileCorrectionFromObservedLayer {
                layer: ProfileLayerKind::Measurement
            })
        );
    }

    #[test]
    fn a_layer_may_supplement_and_the_source_of_every_capability_is_recorded() {
        let async_copy = capability("execution", "async-copy");
        let queue_depth = capability("limits", "max-queue-depth");
        let subgroup = capability("execution", "subgroup-size");

        let mut universal = layer(ProfileLayerKind::Universal, None);
        universal.declare(queue_depth.clone(), FactValue::Integer(1));
        let mut vendor = layer(ProfileLayerKind::Vendor, Some("amd"));
        vendor.declare(subgroup.clone(), FactValue::Integer(32));
        let mut discovery = layer(ProfileLayerKind::Discovery, None);
        discovery.declare(async_copy.clone(), FactValue::Boolean(true));
        // Discovery agreeing with the file is not a conflict; it becomes the recorded source.
        discovery.declare(subgroup.clone(), FactValue::Integer(32));

        let mut stack = ProfileStack::new();
        stack.push(discovery);
        stack.push(universal);
        stack.push(vendor);
        let resolved = stack.for_device(&selector()).resolve().expect("consistent");

        assert_eq!(resolved.len(), 3);
        assert_eq!(
            resolved.source_of(&queue_depth).map(|source| source.layer),
            Some(ProfileLayerKind::Universal)
        );
        assert_eq!(
            resolved.source_of(&async_copy).map(|source| source.layer),
            Some(ProfileLayerKind::Discovery)
        );
        assert_eq!(
            resolved.source_of(&subgroup).map(|source| source.layer),
            Some(ProfileLayerKind::Discovery),
            "a value the adapter confirmed is recorded as confirmed"
        );
        assert_eq!(
            resolved.source_of(&subgroup).map(ToString::to_string),
            Some("discovery".to_owned())
        );
        // A capability nobody declared has no value and no source, rather than a default of either.
        assert!(
            resolved
                .value_of(&capability("execution", "graph"))
                .is_none()
        );
        assert!(
            resolved
                .source_of(&capability("execution", "graph"))
                .is_none()
        );
    }

    #[test]
    fn layers_apply_only_to_the_device_they_name() {
        let mut nvidia = layer(ProfileLayerKind::Vendor, Some("nvidia"));
        nvidia.declare(
            capability("execution", "async-copy"),
            FactValue::Boolean(true),
        );
        let mut stack = ProfileStack::new();
        stack.push(nvidia);
        stack.push(layer(ProfileLayerKind::DeviceType, Some("cpu")));

        let applicable = stack.for_device(&selector());
        assert!(
            applicable.layers().is_empty(),
            "an AMD GPU takes neither the NVIDIA vendor layer nor the CPU type layer"
        );
    }

    #[test]
    fn a_profile_file_loads_and_an_unknown_schema_is_refused() {
        let layer = ProfileLayer::from_toml(FILE).expect("the subset");
        assert_eq!(layer.kind(), ProfileLayerKind::Family);
        assert_eq!(layer.selector(), Some("gfx1201"));
        assert_eq!(
            layer.facts().get(&capability("execution", "async-copy")),
            Some(&FactValue::Boolean(true))
        );

        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("schema_version = 1", "schema_version = 2")),
            Err(DeviceError::ProfileMalformed {
                line: 2,
                defect: ProfileDefect::UnknownSchemaVersion
            })
        );
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("kind = \"family\"", "kind = \"discovery\"")),
            Err(DeviceError::UnknownVariant {
                subject: VariantSubject::ProfileLayerKind
            }),
            "a file cannot claim to be what the adapter reported"
        );
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("boolean = true", "boolean = true\ninteger = 3")),
            Err(DeviceError::ProfileMalformed {
                line: 8,
                defect: ProfileDefect::AmbiguousFact
            })
        );
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("selector = \"gfx1201\"\n", "")),
            Err(DeviceError::ProfileMalformed {
                line: 4,
                defect: ProfileDefect::MissingField
            })
        );
    }

    #[test]
    fn a_profile_key_nobody_understands_is_refused_with_its_line() {
        // The typo that silently emptied a whole file before: a table where an array of tables was
        // meant. It is refused by the reader, and the refusal points at the header.
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("[[capability]]", "[capability]")),
            Err(DeviceError::ProfileMalformed {
                line: 8,
                defect: ProfileDefect::UnknownField
            })
        );
        // A key at the root nobody understands.
        assert_eq!(
            ProfileLayer::from_toml(
                &FILE.replace("schema_version = 1", "schema_version = 1\nvendor = \"amd\"")
            ),
            Err(DeviceError::ProfileMalformed {
                line: 3,
                defect: ProfileDefect::UnknownField
            })
        );
        // A key inside `[layer]` nobody understands — here, the plural somebody would reach for.
        assert_eq!(
            ProfileLayer::from_toml(
                &FILE.replace("selector = \"gfx1201\"", "selectors = \"gfx1201\"")
            ),
            Err(DeviceError::ProfileMalformed {
                line: 6,
                defect: ProfileDefect::UnknownField
            })
        );
        // A key inside a capability entry nobody understands.
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("boolean = true", "bool = true")),
            Err(DeviceError::ProfileMalformed {
                line: 12,
                defect: ProfileDefect::UnknownField
            })
        );
        // A table nobody understands.
        assert_eq!(
            ProfileLayer::from_toml(&format!("{FILE}\n[limits]\nmax_queue_depth = 4\n")),
            Err(DeviceError::ProfileMalformed {
                line: 14,
                defect: ProfileDefect::UnknownField
            })
        );
        // And a universal layer carrying a selector that would select nothing.
        assert_eq!(
            ProfileLayer::from_toml(&FILE.replace("kind = \"family\"", "kind = \"universal\"")),
            Err(DeviceError::ProfileMalformed {
                line: 6,
                defect: ProfileDefect::UnexpectedField
            })
        );
    }

    #[test]
    fn a_directory_of_profiles_loads_in_layering_order() {
        let directory = std::env::temp_dir().join(format!(
            "tenta-device-profiles-{}-{}",
            std::process::id(),
            "layering"
        ));
        let nested = directory.join("gpu");
        fs::create_dir_all(&nested).expect("the temporary directory is writable");
        fs::write(
            directory.join("universal.toml"),
            "schema_version = 1\n\n[layer]\nkind = \"universal\"\n\n[[capability]]\nnamespace = \"limits\"\nname = \"max-queue-depth\"\nversion = 1\ninteger = 1\n",
        )
        .expect("writable");
        fs::write(
            nested.join("amd.toml"),
            "schema_version = 1\n\n[layer]\nkind = \"vendor\"\nselector = \"amd\"\n\n[[capability]]\nnamespace = \"execution\"\nname = \"subgroup-size\"\nversion = 1\ninteger = 32\n",
        )
        .expect("writable");

        let stack = ProfileStack::load_from_directory(&directory).expect("both files parse");
        assert_eq!(stack.layers().len(), 2);
        let resolved = stack.for_device(&selector()).resolve().expect("consistent");
        assert_eq!(
            resolved
                .source_of(&capability("execution", "subgroup-size"))
                .map(|source| source.layer),
            Some(ProfileLayerKind::Vendor)
        );
        assert_eq!(
            resolved.value_of(&capability("limits", "max-queue-depth")),
            Some(&FactValue::Integer(1))
        );

        fs::remove_dir_all(&directory).expect("cleanup");
    }
}
