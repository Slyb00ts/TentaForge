// =============================================================================
// File: codegen.rs
// Description: The emitted module's formal description, which is at the same time its cache key and
//              the input to the artifact trust policy.
// Example: descriptor.cache_key()?
// =============================================================================

//! Chapter 13 says the descriptor *is* the cache key. This tree has paid five times for two lists
//! that "were supposed to agree", so there is one list here and it is a macro invocation: the
//! struct, the draft, the field-name constant and the canonical encoder are generated from it
//! together. A field added to the struct is a field added to the encoder, which is a field added to
//! the cache key, because there is nowhere else to add it.

use crate::abi::KernelAbiVersion;
use crate::canonical::CanonicalWriter;
use crate::error::{ArtifactRefusal, KernelRefusal, KernelResult};
use crate::target::{InstructionSetVersion, ModuleFormat, TargetDescriptor};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{CapabilitySet, ContentHash};
use tenta_quant::SemanticName;

/// Which emitter produced a module, and at which version.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EmitterVersion {
    name: SemanticName,
    version: u32,
}

impl EmitterVersion {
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

impl fmt::Display for EmitterVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// What a relocation patches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum RelocationKind {
    /// A signed 64-bit displacement from the patch site to the target.
    RelativeSigned64,
    /// An absolute 64-bit address of the target.
    Absolute64,
}

impl RelocationKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RelativeSigned64 => "relative-signed-64",
            Self::Absolute64 => "absolute-64",
        }
    }

    #[must_use]
    pub const fn width_bytes(self) -> u64 {
        match self {
            Self::RelativeSigned64 | Self::Absolute64 => 8,
        }
    }
}

/// One relocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RelocationRecord {
    pub kind: RelocationKind,
    pub patch_offset: u64,
    pub target_offset: u64,
}

/// Every relocation of a module.
///
/// Empty for an intermediate format — chapter 13 says so, and [`CodegenArtifactDescriptor::new`]
/// enforces it rather than documenting it, because a PTX module carrying a relocation table is a
/// module whose producer thought it was emitting something else.
#[derive(Clone, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RelocationTable {
    records: Vec<RelocationRecord>,
}

impl RelocationTable {
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            records: Vec::new(),
        }
    }

    #[must_use]
    pub const fn of(records: Vec<RelocationRecord>) -> Self {
        Self { records }
    }

    #[must_use]
    pub fn records(&self) -> &[RelocationRecord] {
        &self.records
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.records.len()
    }

    /// Checks every offset and every patched width against the payload it will be applied to.
    ///
    /// Relocation tables arrive from outside the process. Every offset and every length is bounded
    /// here, before anything is read: an entry whose patch site or target runs past the end is the
    /// refusal, not a read past the end that a later bounds check would have caught.
    pub fn validate(&self, payload_bytes: u64) -> KernelResult<()> {
        for (at, record) in self.records.iter().enumerate() {
            let end = record
                .patch_offset
                .checked_add(record.kind.width_bytes())
                .ok_or(KernelRefusal::UnsupportedArtifact(Box::new(
                    ArtifactRefusal::RelocationOutOfBounds { at },
                )))?;
            let within = end <= payload_bytes && record.target_offset <= payload_bytes;
            if !within {
                return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                    ArtifactRefusal::RelocationOutOfBounds { at },
                )));
            }
        }
        Ok(())
    }
}

/// What a module costs the device to hold: registers, shared memory, stack.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ResourceUsage {
    pub vector_registers: u32,
    pub scalar_registers: u32,
    pub shared_memory_bytes: u32,
    pub stack_bytes: u32,
}

/// The options a module was compiled with.
///
/// A sorted map rather than a list, so two descriptors that set the same options in two orders hash
/// alike; and canonical names, so two spellings of one option are not two options.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CompileOptions {
    options: BTreeMap<SemanticName, SemanticName>,
}

impl CompileOptions {
    #[must_use]
    pub fn none() -> Self {
        Self {
            options: BTreeMap::new(),
        }
    }

    #[must_use]
    pub fn set(mut self, name: SemanticName, value: SemanticName) -> Self {
        self.options.insert(name, value);
        self
    }

    #[must_use]
    pub fn get(&self, name: &SemanticName) -> Option<&SemanticName> {
        self.options.get(name)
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

/// Who checked the emitted module, and what verdict they reached.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VerificationRecord {
    verifier: SemanticName,
    verifier_version: u32,
    verdict: ContentHash,
}

impl VerificationRecord {
    #[must_use]
    pub const fn new(verifier: SemanticName, verifier_version: u32, verdict: ContentHash) -> Self {
        Self {
            verifier,
            verifier_version,
            verdict,
        }
    }

    #[must_use]
    pub const fn verifier(&self) -> &SemanticName {
        &self.verifier
    }

    #[must_use]
    pub const fn verifier_version(&self) -> u32 {
        self.verifier_version
    }

    #[must_use]
    pub const fn verdict(&self) -> &ContentHash {
        &self.verdict
    }
}

/// The cache key of an emitted module.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct CodegenCacheKey(ContentHash);

impl CodegenCacheKey {
    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.0
    }
}

impl fmt::Display for CodegenCacheKey {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

/// Generates the descriptor, its draft, its field-name list and its canonical encoder from one
/// field list.
///
/// There is nowhere in this file to keep a second list, which is the whole point: a field the
/// struct has is a field the encoder writes, and the encoder is what the cache key is taken over.
macro_rules! codegen_fields {
    ($($field:ident : $type:ty => $encode:expr),+ $(,)?) => {
        /// The unchecked form: what a producer declares before anything has checked it.
        #[derive(Clone, Debug, PartialEq)]
        pub struct CodegenArtifactDescriptorDraft {
            $(pub $field: $type,)+
        }

        /// Chapter 13's formal description of one emitted module.
        #[derive(Clone, Debug, PartialEq)]
        pub struct CodegenArtifactDescriptor {
            $($field: $type,)+
        }

        impl CodegenArtifactDescriptor {
            /// Every field, in the order chapter 13 lists them.
            pub const FIELD_NAMES: &'static [&'static str] = &[$(stringify!($field),)+];

            $(
                #[must_use]
                pub const fn $field(&self) -> &$type {
                    &self.$field
                }
            )+

            fn encode(&self, writer: &mut CanonicalWriter) {
                $({
                    let value = &self.$field;
                    let encode: fn(&mut CanonicalWriter, &$type) = $encode;
                    encode(writer, value);
                })+
            }
        }
    };
}

codegen_fields! {
    emitter_version: EmitterVersion => |writer, value: &EmitterVersion| {
        writer.text(value.name().as_str()).u32(value.version());
    },
    source_ir_hash: ContentHash => |writer, value: &ContentHash| {
        writer.digest(value);
    },
    target: TargetDescriptor => |writer, value: &TargetDescriptor| {
        value.encode(writer);
    },
    module_format: ModuleFormat => |writer, value: &ModuleFormat| {
        writer.text(value.as_str());
    },
    instruction_set_version: InstructionSetVersion => |writer, value: &InstructionSetVersion| {
        value.encode(writer);
    },
    kernel_abi: KernelAbiVersion => |writer, value: &KernelAbiVersion| {
        writer.u32(value.get());
    },
    relocations: RelocationTable => |writer, value: &RelocationTable| {
        writer.count(value.len());
        for record in value.records() {
            writer.text(record.kind.as_str());
            writer.u64(record.patch_offset);
            writer.u64(record.target_offset);
        }
    },
    required_capabilities: CapabilitySet => |writer, value: &CapabilitySet| {
        writer.count(value.len());
        for capability in value.iter() {
            writer.text(capability.namespace());
            writer.text(capability.name());
            writer.u32(capability.version());
        }
    },
    resource_usage: ResourceUsage => |writer, value: &ResourceUsage| {
        writer
            .u32(value.vector_registers)
            .u32(value.scalar_registers)
            .u32(value.shared_memory_bytes)
            .u32(value.stack_bytes);
    },
    compile_options: CompileOptions => |writer, value: &CompileOptions| {
        writer.count(value.len());
        for (name, option) in &value.options {
            writer.text(name.as_str()).text(option.as_str());
        }
    },
    verification: VerificationRecord => |writer, value: &VerificationRecord| {
        writer
            .text(value.verifier().as_str())
            .u32(value.verifier_version())
            .digest(value.verdict());
    },
}

impl CodegenArtifactDescriptor {
    /// Validates a draft into a descriptor.
    ///
    /// One rule beyond well-formedness: an intermediate module format carries no relocations. The
    /// driver has not linked it yet, so a table of patch sites describes something that does not
    /// exist, and a loader that trusted it would patch bytes that mean something else.
    pub fn new(draft: CodegenArtifactDescriptorDraft) -> KernelResult<Self> {
        if draft.module_format.is_intermediate() && !draft.relocations.is_empty() {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::IntermediateModuleDeclaresRelocations {
                    declared: draft.relocations.records().len(),
                },
            )));
        }
        Ok(Self {
            emitter_version: draft.emitter_version,
            source_ir_hash: draft.source_ir_hash,
            target: draft.target,
            module_format: draft.module_format,
            instruction_set_version: draft.instruction_set_version,
            kernel_abi: draft.kernel_abi,
            relocations: draft.relocations,
            required_capabilities: draft.required_capabilities,
            resource_usage: draft.resource_usage,
            compile_options: draft.compile_options,
            verification: draft.verification,
        })
    }

    /// The cache key: the hash of every field, taken by the one encoder above.
    pub fn cache_key(&self) -> KernelResult<CodegenCacheKey> {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        Ok(CodegenCacheKey(writer.hash(crate::canonical::schema(
            "codegen-artifact-descriptor",
            1,
        )?)))
    }

    /// Whether two descriptors are the same in every field.
    ///
    /// Used by the cluster sharing rule, which is not allowed to conclude "identical" from a hash.
    #[must_use]
    pub fn is_identical_to(&self, other: &Self) -> bool {
        self == other
    }
}

impl fmt::Display for CodegenArtifactDescriptor {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} {} isa={} abi={} relocs={}",
            self.emitter_version,
            self.target,
            self.module_format,
            self.instruction_set_version,
            self.kernel_abi,
            self.relocations.len()
        )
    }
}
