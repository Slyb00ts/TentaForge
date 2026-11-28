// =============================================================================
// File: module_cache.rs
// Description: The cache of driver-compiled final modules, keyed by chapter 13's six components.
// Example: cache.store(key, module)?
// =============================================================================

//! Chapter 13 is specific about what this cache holds: the *result* of the driver's compilation —
//! a cubin, a linked image, a native module a platform lets you read back — and not the
//! intermediate instruction stream that was fed to it. The distinction is the whole reason the key
//! has a driver version in it: the same PTX compiled by two drivers is two final modules, and a
//! cache that keyed only on the PTX would hand one driver the other's image.
//!
//! A platform that does not let a native module be read back has nothing to put here. That is a
//! missing entry, not a placeholder: [`FinalModuleCache::lookup`] answers `None` and the caller
//! compiles again.

use crate::canonical::CanonicalWriter;
use crate::codegen::EmitterVersion;
use crate::error::KernelResult;
use crate::target::{ModuleFormat, TargetDescriptor};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_quant::SemanticName;

/// The driver a final module was produced by.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriverVersion {
    name: SemanticName,
    version: u32,
}

impl DriverVersion {
    #[must_use]
    pub const fn new(name: SemanticName, version: u32) -> Self {
        Self { name, version }
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }
}

impl fmt::Display for DriverVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// The JIT and link options a driver was invoked with.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct JitLinkOptions {
    options: Vec<(SemanticName, SemanticName)>,
}

impl JitLinkOptions {
    #[must_use]
    pub const fn none() -> Self {
        Self {
            options: Vec::new(),
        }
    }

    /// Adds an option, keeping the list sorted so two invocations that set the same options in two
    /// orders produce one key.
    #[must_use]
    pub fn set(mut self, name: SemanticName, value: SemanticName) -> Self {
        self.options.retain(|(existing, _)| existing != &name);
        self.options.push((name, value));
        self.options.sort();
        self
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.options.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.options.is_empty()
    }
}

/// Chapter 13's six-component key for a driver-compiled module.
///
/// Not `Ord`: the exact target carries a capability set, which is not ordered, and inventing an
/// order for it so a map could sort by it would put two targets in a sequence that means nothing.
/// The cache files entries under [`FinalModuleKey::identity`] and compares the whole key after the
/// hit — the same discipline the kernel registry uses, for the same reason.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalModuleKey {
    intermediate_format: ModuleFormat,
    target: TargetDescriptor,
    driver: DriverVersion,
    options: JitLinkOptions,
    emitter_version: EmitterVersion,
    source_ir_hash: ContentHash,
}

impl FinalModuleKey {
    #[must_use]
    pub const fn new(
        intermediate_format: ModuleFormat,
        target: TargetDescriptor,
        driver: DriverVersion,
        options: JitLinkOptions,
        emitter_version: EmitterVersion,
        source_ir_hash: ContentHash,
    ) -> Self {
        Self {
            intermediate_format,
            target,
            driver,
            options,
            emitter_version,
            source_ir_hash,
        }
    }

    /// The digest, over all six components.
    pub fn identity(&self) -> KernelResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.tag(1).text(self.intermediate_format.as_str());
        writer.tag(2);
        self.target.encode(&mut writer);
        writer
            .tag(3)
            .text(self.driver.name().as_str())
            .u32(self.driver.version());
        writer.tag(4).count(self.options.options.len());
        for (name, value) in &self.options.options {
            writer.text(name.as_str()).text(value.as_str());
        }
        writer
            .tag(5)
            .text(self.emitter_version.name().as_str())
            .u32(self.emitter_version.version());
        writer.tag(6).digest(&self.source_ir_hash);
        Ok(writer.hash(crate::canonical::schema("final-module-key", 1)?))
    }
}

/// A module as the driver returned it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FinalModule {
    bytes: Vec<u8>,
}

impl FinalModule {
    #[must_use]
    pub const fn of(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }

    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }
}

/// Final modules, by key.
#[derive(Clone, Debug, Default)]
pub struct FinalModuleCache {
    entries: BTreeMap<ContentHash, (FinalModuleKey, FinalModule)>,
}

impl FinalModuleCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Stores a module. Refuses to replace one: two compilations under one key that disagree are a
    /// finding, and the second must not win silently.
    pub fn store(&mut self, key: FinalModuleKey, module: FinalModule) -> KernelResult<()> {
        let digest = key.identity()?;
        if self.entries.contains_key(&digest) {
            return Err(crate::error::KernelRefusal::ArtifactAlreadyPublished);
        }
        self.entries.insert(digest, (key, module));
        Ok(())
    }

    /// The module under this key, or `None`.
    ///
    /// A digest hit whose stored key is a different key answers `None` rather than handing back the
    /// bucket's occupant: a cache that trusted the digest would give one driver another's image.
    pub fn lookup(&self, key: &FinalModuleKey) -> KernelResult<Option<&FinalModule>> {
        let digest = key.identity()?;
        Ok(self
            .entries
            .get(&digest)
            .filter(|(stored, _)| stored == key)
            .map(|(_, module)| module))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
