// =============================================================================
// File: target.rs
// Description: The class of target a kernel is keyed by, the exact target an artifact is emitted
//              for, and the module formats an emitter can produce.
// Example: TargetClass::new(TargetDialect::GpuSimt, AdapterPathKind::new("native-kfd", 1)?)
// =============================================================================

//! Nothing in the workspace owned a "target class" before this crate, and there were two candidates
//! to build it from: `tenta_ir::TargetDialect`, which says what kind of machine the graph was
//! lowered for, and `tenta_device::AdapterPathKind`, which says which durable contract reaches the
//! hardware. Neither alone is enough — a `GpuSimt` kernel for `native-kfd` is not a `GpuSimt` kernel
//! for `external-vulkan`, and an `external-xrt` artifact is not a `native-amdxdna` one even though
//! both reach an NPU. So the class is the pair, and the durable half is the *kind*, never the
//! ephemeral `AdapterPathId` (invariant 31).

use crate::canonical::CanonicalWriter;
use crate::error::{KernelRefusal, KernelResult, VariantSubject};
use std::fmt;
use tenta_core_types::CapabilitySet;
use tenta_device::identity::AdapterPathKind;
use tenta_ir::TargetDialect;

/// Reads a target dialect out of text, refusing a spelling this build does not know.
///
/// `tenta-ir` has `TargetDialect::as_str` and no parse, so this is the only direction that needed
/// writing. The spelling is not echoed into the refusal: an error that repeats untrusted bytes
/// back into a log is a way of moving them somewhere they are trusted.
pub fn parse_target_dialect(text: &str) -> KernelResult<TargetDialect> {
    match text {
        "cpu-vector" => Ok(TargetDialect::CpuVector),
        "gpu-simt" => Ok(TargetDialect::GpuSimt),
        "npu-graph" => Ok(TargetDialect::NpuGraph),
        "transport" => Ok(TargetDialect::Transport),
        "collective" => Ok(TargetDialect::Collective),
        _ => Err(KernelRefusal::UnknownVariant {
            subject: VariantSubject::Target,
        }),
    }
}

/// The class of target a kernel is registered for: which dialect, reached through which durable
/// kind of adapter path.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TargetClass {
    dialect: TargetDialect,
    path_kind: AdapterPathKind,
}

impl TargetClass {
    #[must_use]
    pub const fn new(dialect: TargetDialect, path_kind: AdapterPathKind) -> Self {
        Self { dialect, path_kind }
    }

    /// Builds a class from two spellings, refusing either if this build does not know it.
    pub fn parse(dialect: &str, path_kind: &str, path_kind_version: u32) -> KernelResult<Self> {
        Ok(Self {
            dialect: parse_target_dialect(dialect)?,
            path_kind: AdapterPathKind::new(path_kind, path_kind_version)?,
        })
    }

    #[must_use]
    pub const fn dialect(&self) -> TargetDialect {
        self.dialect
    }

    #[must_use]
    pub const fn path_kind(&self) -> &AdapterPathKind {
        &self.path_kind
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.dialect.as_str());
        writer.text(self.path_kind.name());
        writer.u32(self.path_kind.version());
    }
}

impl fmt::Display for TargetClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}@{}", self.dialect, self.path_kind)
    }
}

/// The exact target a module was emitted for: `gfx1201`, `sm_90a`, a CPU feature set.
///
/// The class is a lookup key; this is a compilation fact. They are separate because two kernels of
/// the same class emitted for two exact targets are two artifacts and one registry entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TargetDescriptor {
    class: TargetClass,
    exact: String,
    features: CapabilitySet,
}

impl TargetDescriptor {
    /// Builds the descriptor, refusing an exact name outside the canonical charset.
    ///
    /// The charset is the workspace's: lower-case, digits and `-`, plus `_` because vendor target
    /// names carry it (`sm_90a`). A name nobody can reproduce is not an identity.
    pub fn new(class: TargetClass, exact: &str, features: CapabilitySet) -> KernelResult<Self> {
        let canonical = !exact.is_empty()
            && exact.len() <= 64
            && exact.bytes().all(|byte| {
                byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-' || byte == b'_'
            });
        if !canonical {
            return Err(KernelRefusal::UnknownVariant {
                subject: VariantSubject::Target,
            });
        }
        Ok(Self {
            class,
            exact: exact.to_owned(),
            features,
        })
    }

    #[must_use]
    pub const fn class(&self) -> &TargetClass {
        &self.class
    }

    #[must_use]
    pub fn exact(&self) -> &str {
        &self.exact
    }

    /// The features the emitter compiled against — CPU feature bits, matrix ISA versions.
    #[must_use]
    pub const fn features(&self) -> &CapabilitySet {
        &self.features
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.class.encode(writer);
        writer.text(&self.exact);
        writer.count(self.features.len());
        for capability in self.features.iter() {
            writer.text(capability.namespace());
            writer.text(capability.name());
            writer.u32(capability.version());
        }
    }
}

impl fmt::Display for TargetDescriptor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{}", self.class, self.exact)
    }
}

/// The format of an emitted module.
///
/// Closed rather than generative, and the reason is narrow: this is not a *name of an algorithm* —
/// the thing chapter 42 forbids closing — but the set of container shapes this runtime's loaders
/// can read. Adding one is adding a loader. `parse` refuses an unknown spelling rather than
/// defaulting, so a manifest from outside cannot name a sixth.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ModuleFormat {
    Ptx,
    SpirV,
    AmdCodeObject,
    CpuNative,
    Cubin,
}

impl ModuleFormat {
    pub const ALL: [Self; 5] = [
        Self::Ptx,
        Self::SpirV,
        Self::AmdCodeObject,
        Self::CpuNative,
        Self::Cubin,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Ptx => "ptx",
            Self::SpirV => "spir-v",
            Self::AmdCodeObject => "amd-code-object",
            Self::CpuNative => "cpu-native",
            Self::Cubin => "cubin",
        }
    }

    /// Reads a format, refusing an unknown spelling.
    pub fn parse(text: &str) -> KernelResult<Self> {
        match text {
            "ptx" => Ok(Self::Ptx),
            "spir-v" => Ok(Self::SpirV),
            "amd-code-object" => Ok(Self::AmdCodeObject),
            "cpu-native" => Ok(Self::CpuNative),
            "cubin" => Ok(Self::Cubin),
            _ => Err(KernelRefusal::UnknownVariant {
                subject: VariantSubject::ModuleFormat,
            }),
        }
    }

    /// Whether this is an intermediate form the driver still has to compile.
    ///
    /// The relocation table of an intermediate format is empty — chapter 13 says so — and the
    /// descriptor's constructor enforces it rather than documenting it.
    #[must_use]
    pub const fn is_intermediate(self) -> bool {
        match self {
            Self::Ptx | Self::SpirV => true,
            Self::AmdCodeObject | Self::CpuNative | Self::Cubin => false,
        }
    }
}

impl fmt::Display for ModuleFormat {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The version of the instruction set a module was emitted against.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstructionSetVersion {
    major: u32,
    minor: u32,
    stepping: u32,
}

impl InstructionSetVersion {
    #[must_use]
    pub const fn new(major: u32, minor: u32, stepping: u32) -> Self {
        Self {
            major,
            minor,
            stepping,
        }
    }

    #[must_use]
    pub const fn major(self) -> u32 {
        self.major
    }

    #[must_use]
    pub const fn minor(self) -> u32 {
        self.minor
    }

    #[must_use]
    pub const fn stepping(self) -> u32 {
        self.stepping
    }

    pub(crate) fn encode(self, writer: &mut CanonicalWriter) {
        writer.u32(self.major).u32(self.minor).u32(self.stepping);
    }
}

impl fmt::Display for InstructionSetVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}.{}.{}", self.major, self.minor, self.stepping)
    }
}
