// =============================================================================
// File: processor.rs
// Description: The versioned text, image, audio and video processor contracts, and the digest by
//              which a processor version reaches a cache key.
// Example: let key = processors.preprocessing_cache_key(runtime_schema)?;
// =============================================================================

//! Chapter 20: *"Text, image, audio and video processors are separated from the tensor graph and
//! the backends. The processor version enters the cache fingerprint."*
//!
//! Both halves are structural here.
//!
//! **Separate from the graph.** A [`ProcessorContract`] names a modality, an identity, a version
//! and the digest of its configuration. It holds no tensor, no device and no kernel, and this
//! module depends on no backend.
//!
//! **The version reaches the cache key.** [`ProcessorSet::preprocessor_config_digest`] hashes the
//! version of every processor in the set, and that digest is what enters a key as
//! [`KeyDependency::PreprocessorConfig`]. So a processor whose version moved produces a different
//! key, and the entry computed by the old one is not found rather than quietly reused. The
//! dependency *list* of each class is `tenta-cache`'s one table — [`CacheClass::dependencies`] —
//! and this module names no dependency the builder would not have demanded anyway, because
//! [`CacheKeyBuilder::finish`] refuses a key that is missing one or carries a foreign one.
//!
//! ## Why the set is canonically ordered
//!
//! A manifest that lists the same processors in a different order describes the same set. If the
//! digest were order-sensitive, reordering two lines of a manifest would throw away every cached
//! preprocessing result for no reason. [`ProcessorSet::new`] sorts by modality and name, which is
//! the same rule [`CacheKeyBuilder::finish`] applies to its own dependencies and the same rule the
//! canonical-body encoding applies to sets everywhere in this tree.
//!
//! ## Signature coverage
//!
//! [`ProcessorSet::require_signed`] goes through [`AssertedBundleCoverage::require`], the one door
//! in [`crate::coverage`]. A processor outside the bundle signature is rejected there; there is no
//! second check here that could be relaxed independently.

use crate::coverage::{AssertedBundleCoverage, SignedComponentRole};
use crate::error::{ProcessorRefusal, ProcessorResult};
use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::fmt;
use tenta_cache::{CacheClass, CacheKey, CacheKeyBuilder, KeyDependency};
use tenta_core_types::{ContentHash, CoreError, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the processor contract encoding.
///
/// Part of every digest below, so a change to how a contract is encoded is a change to every cache
/// key it feeds rather than a silent reinterpretation of entries written by an older build.
pub const PROCESSOR_CONTRACT_SCHEMA_VERSION: u32 = 1;

/// Which modality a processor is for.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum ProcessorKind {
    Text,
    Image,
    Audio,
    Video,
}

impl ProcessorKind {
    /// Every modality, in declaration order. The order is the wire code.
    pub const ALL: &'static [Self] = &[Self::Text, Self::Image, Self::Audio, Self::Video];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Text => "text",
            Self::Image => "image",
            Self::Audio => "audio",
            Self::Video => "video",
        }
    }

    /// The wire code: the index in [`Self::ALL`].
    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::Text => 0,
            Self::Image => 1,
            Self::Audio => 2,
            Self::Video => 3,
        }
    }

    /// The modality a wire code names, or nothing.
    ///
    /// Nothing, never a default: a contract written by a build that knew a modality this one does
    /// not is not a contract to guess about.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// The modality a spelling names, refusing one this build does not know.
    pub fn parse(spelling: &str) -> ProcessorResult<Self> {
        Self::ALL
            .iter()
            .copied()
            .find(|kind| kind.as_str() == spelling)
            .ok_or_else(|| ProcessorRefusal::UnknownProcessorKind {
                spelling: spelling.to_owned(),
            })
    }
}

impl fmt::Display for ProcessorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The version of one processor.
///
/// Not an ordering hint for compatibility: a different version is a different processor
/// configuration, and [`Self::supersedes`] answers only which of two versions of *the same*
/// processor is the later one. Whether the later one may be substituted for the earlier is a
/// bundle compatibility question and is not decided here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProcessorVersion(u32);

impl ProcessorVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }

    /// Whether this version is later than another.
    #[must_use]
    pub const fn supersedes(self, other: Self) -> bool {
        self.0 > other.0
    }
}

impl fmt::Display for ProcessorVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// The longest processor name a contract may carry.
///
/// A name is untrusted text out of a manifest that reaches a refusal message and a coverage lookup
/// key. Sixty-four bytes is the same bound the tool names in `tenta-structured-output` carry.
const MAX_PROCESSOR_NAME: usize = 64;

/// One processor: its modality, its identity, its version and the digest of its configuration.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ProcessorContract {
    kind: ProcessorKind,
    name: String,
    version: ProcessorVersion,
    configuration: ContentHash,
}

impl ProcessorContract {
    /// Declares a processor, refusing a name outside the canonical charset or past the bound.
    ///
    /// The charset is the one every canonical name in this tree uses — lowercase ASCII, digits and
    /// `-` — and the refusal is [`CoreError::MalformedSchemaName`], which is the tree's existing
    /// name for "this text is not in the canonical charset". Writing a second charset rule here
    /// would be a second place to keep in agreement with the first.
    pub fn new(
        kind: ProcessorKind,
        name: &str,
        version: ProcessorVersion,
        configuration: ContentHash,
    ) -> ProcessorResult<Self> {
        if name.is_empty() || name.len() > MAX_PROCESSOR_NAME {
            return Err(ProcessorRefusal::Core(CoreError::MalformedSchemaName));
        }
        let legal = name
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-');
        if !legal {
            return Err(ProcessorRefusal::Core(CoreError::MalformedSchemaName));
        }
        Ok(Self {
            kind,
            name: name.to_owned(),
            version,
            configuration,
        })
    }

    #[must_use]
    pub const fn kind(&self) -> ProcessorKind {
        self.kind
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> ProcessorVersion {
        self.version
    }

    /// The digest of the processor's configuration, as the bundle recorded it.
    #[must_use]
    pub const fn configuration(&self) -> &ContentHash {
        &self.configuration
    }

    /// How this contract's version compares with another contract's.
    ///
    /// Refuses the comparison when the two are not the same processor. "Version 3 is later than
    /// version 2" is a statement about one processor; asking it about two different ones is a
    /// question with no answer, and answering it anyway is how a newer image processor comes to
    /// look like an upgrade of an older audio one.
    pub fn version_relative_to(&self, other: &Self) -> ProcessorResult<Ordering> {
        if self.kind != other.kind || self.name != other.name {
            return Err(ProcessorRefusal::ProcessorIdentityMismatch {
                expected: format!("{}:{}", other.kind, other.name),
                found: format!("{}:{}", self.kind, self.name),
            });
        }
        Ok(self.version.cmp(&other.version))
    }

    /// The canonical digest of this one processor.
    ///
    /// The version is inside it, which is the whole point: this digest is what
    /// [`ProcessorSet::preprocessor_config_digest`] folds together, and that one is what a cache
    /// key depends on.
    pub fn digest(&self) -> ProcessorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.write_canonical(&mut writer);
        let domain = SchemaId::new("processor-contract", PROCESSOR_CONTRACT_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    fn write_canonical(&self, writer: &mut CanonicalWriter) {
        writer.u32(PROCESSOR_CONTRACT_SCHEMA_VERSION);
        writer.u32(self.kind.code());
        writer.text(&self.name);
        writer.u32(self.version.get());
        writer.digest(&self.configuration);
    }

    /// The key this processor is filed under in a set and in a coverage lookup.
    fn identity(&self) -> (u32, &str) {
        (self.kind.code(), self.name.as_str())
    }
}

impl fmt::Display for ProcessorContract {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:{} {}", self.kind, self.name, self.version)
    }
}

/// The processors one model bundle declares.
///
/// Canonically ordered by modality and name, and deduplicated: a bundle naming one processor twice
/// is a bundle whose preprocessing is ambiguous, and it is refused rather than resolved by taking
/// the last one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessorSet {
    contracts: Vec<ProcessorContract>,
}

impl ProcessorSet {
    /// Builds the set, refusing a modality and name declared twice.
    pub fn new(mut contracts: Vec<ProcessorContract>) -> ProcessorResult<Self> {
        contracts.sort_by(|left, right| left.identity().cmp(&right.identity()));
        let mut seen: BTreeSet<(u32, &str)> = BTreeSet::new();
        for contract in &contracts {
            if !seen.insert(contract.identity()) {
                return Err(ProcessorRefusal::DuplicateProcessor {
                    name: format!("{}:{}", contract.kind, contract.name),
                });
            }
        }
        Ok(Self { contracts })
    }

    /// The contracts, in canonical order.
    #[must_use]
    pub fn contracts(&self) -> &[ProcessorContract] {
        &self.contracts
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.contracts.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.contracts.is_empty()
    }

    /// The digest that enters a cache key as [`KeyDependency::PreprocessorConfig`].
    ///
    /// Every processor's modality, name, **version** and configuration digest is hashed. Change any
    /// one of them and the digest moves, so every key that names this dependency moves with it.
    pub fn preprocessor_config_digest(&self) -> ProcessorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(PROCESSOR_CONTRACT_SCHEMA_VERSION);
        writer.list(self.contracts.len());
        for contract in &self.contracts {
            contract.write_canonical(&mut writer);
        }
        let domain = SchemaId::new("processor-set", PROCESSOR_CONTRACT_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }

    /// The preprocessing cache key.
    ///
    /// Built through [`CacheKeyBuilder`], so the dependency list is [`CacheClass::dependencies`]'
    /// and a dependency added to that class later is a refusal here rather than a key that silently
    /// stops covering it. That is not a hypothetical: `KeyDependency::InputHash` was added to this
    /// class while this card was being written, and the refusal is what found the missing argument.
    ///
    /// `input` is the digest of the thing being preprocessed. It is an argument rather than
    /// something this type derives, because a processor set does not know what it is about to be
    /// run over — and a key without it would give two different inputs one entry.
    pub fn preprocessing_cache_key(
        &self,
        input: ContentHash,
        runtime_schema: ContentHash,
    ) -> ProcessorResult<CacheKey> {
        Ok(CacheKeyBuilder::for_class(CacheClass::Preprocessing)
            .with(
                KeyDependency::PreprocessorConfig,
                self.preprocessor_config_digest()?,
            )?
            .with(KeyDependency::InputHash, input)?
            .with(KeyDependency::RuntimeSchemaVersion, runtime_schema)?
            .finish()?)
    }

    /// The token-prefix cache key.
    ///
    /// Chapter 18 makes a prefix of tokens depend on what turned text into them: the tokenizer, the
    /// chat template and the processor configuration — and on the prompt content itself, because
    /// the namespace indexes by the key digest alone and two different prompts under one tokenizer
    /// would otherwise be one slot.
    pub fn token_prefix_cache_key(
        &self,
        tokenizer: ContentHash,
        chat_template: ContentHash,
        prompt: ContentHash,
    ) -> ProcessorResult<CacheKey> {
        Ok(CacheKeyBuilder::for_class(CacheClass::TokenPrefix)
            .with(KeyDependency::Tokenizer, tokenizer)?
            .with(KeyDependency::ChatTemplate, chat_template)?
            .with(KeyDependency::PromptContent, prompt)?
            .with(
                KeyDependency::PreprocessorConfig,
                self.preprocessor_config_digest()?,
            )?
            .finish()?)
    }

    /// Refuses every processor the verified bundle signature does not cover.
    ///
    /// Checked for all of them rather than stopping at the first, so the refusal names a processor
    /// that is genuinely outside the signature — and checked *before* any of them is applied.
    pub fn require_signed(&self, coverage: &AssertedBundleCoverage) -> ProcessorResult<()> {
        for contract in &self.contracts {
            coverage.require(
                SignedComponentRole::Processor,
                contract.name(),
                &contract.digest()?,
            )?;
        }
        Ok(())
    }
}
