// =============================================================================
// File: component.rs
// Description: The nodes and edges of the signed component DAG, and the resolved artifacts a
//              loader is offered for them.
// Example: ModelComponentRef::new(id, ComponentKind::Target, artifact_hash, 3, format)
// =============================================================================

use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use crate::weights::WeightArtifactFormat;
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_quant::SemanticName;
use tenta_security::CanonicalWriter;
use tenta_tokenizer::TokenizerContract;

/// The identity of one component inside a bundle.
///
/// Name and version together. A component whose weights changed is a different component, and the
/// DAG is allowed to name both at once during a migration, so the version cannot be dropped from
/// the identity.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentId {
    name: SemanticName,
    version: u32,
}

impl ComponentId {
    #[must_use]
    pub const fn new(name: SemanticName, version: u32) -> Self {
        Self { name, version }
    }

    /// Builds an identity from text, refusing anything outside the canonical charset.
    pub fn parse(name: &str, version: u32) -> ModelRuntimeResult<Self> {
        Ok(Self::new(
            SemanticName::new(name).map_err(|_| ModelRuntimeRefusal::UndeclaredComponent {
                component: String::from("<malformed component name>"),
            })?,
            version,
        ))
    }

    #[must_use]
    pub fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.name.as_str());
        writer.u32(self.version);
    }
}

impl fmt::Display for ComponentId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// What a component is, structurally, inside the bundle.
///
/// The kind is not the role: a component's *role* says what it does for the target, its *kind* says
/// which field of the manifest declares it. The loader needs both, because a tokenizer declared in
/// the `auxiliaries` list and one declared in the `tokenizer` field are not interchangeable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentKind {
    Target,
    Auxiliary,
    Tokenizer,
    Processor,
}

impl ComponentKind {
    pub const ALL: &'static [Self] = &[
        Self::Target,
        Self::Auxiliary,
        Self::Tokenizer,
        Self::Processor,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Target => "target",
            Self::Auxiliary => "auxiliary",
            Self::Tokenizer => "tokenizer",
            Self::Processor => "processor",
        }
    }

    #[must_use]
    const fn tag(self) -> u32 {
        match self {
            Self::Target => 1,
            Self::Auxiliary => 2,
            Self::Tokenizer => 3,
            Self::Processor => 4,
        }
    }
}

impl fmt::Display for ComponentKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// A component of the bundle, as the signed body names it.
///
/// The artifact hash and the physical format are here rather than in the compatibility contract
/// because the signature has to cover them: swapping the bytes under a bundle is exactly the thing
/// a signature exists to catch. What the *semantic identity* of the bundle does not include is
/// those same two fields — see [`crate::compatibility`], where the split lives.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelComponentRef {
    id: ComponentId,
    kind: ComponentKind,
    artifact_hash: ContentHash,
    artifact_version: u64,
    format: WeightArtifactFormat,
}

impl ModelComponentRef {
    #[must_use]
    pub const fn new(
        id: ComponentId,
        kind: ComponentKind,
        artifact_hash: ContentHash,
        artifact_version: u64,
        format: WeightArtifactFormat,
    ) -> Self {
        Self {
            id,
            kind,
            artifact_hash,
            artifact_version,
            format,
        }
    }

    #[must_use]
    pub const fn id(&self) -> &ComponentId {
        &self.id
    }

    #[must_use]
    pub const fn kind(&self) -> ComponentKind {
        self.kind
    }

    /// The content hash of the artifact's bytes. A field whose name ends in `hash` and which is
    /// hashed like every other field.
    #[must_use]
    pub const fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    #[must_use]
    pub const fn artifact_version(&self) -> u64 {
        self.artifact_version
    }

    #[must_use]
    pub const fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }

    /// The same component carried by a different physical artifact.
    ///
    /// This is the format swap of chapter 19: new bytes, new format, same identity and same
    /// canonical tensor mapping. It changes the body — and therefore the signature — and leaves the
    /// bundle's semantic fingerprint alone.
    #[must_use]
    pub fn re_carried(
        &self,
        artifact_hash: ContentHash,
        artifact_version: u64,
        format: WeightArtifactFormat,
    ) -> Self {
        Self {
            id: self.id.clone(),
            kind: self.kind,
            artifact_hash,
            artifact_version,
            format,
        }
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.id.encode(writer);
        writer.u32(self.kind.tag());
        writer.digest(&self.artifact_hash);
        writer.u64(self.artifact_version);
        self.format.encode(writer);
    }

    /// The part of the component that is its semantic identity: who it is, not which bytes carry
    /// it. Used by the bundle fingerprint, which must survive a format swap.
    pub(crate) fn encode_semantic(&self, writer: &mut CanonicalWriter) {
        self.id.encode(writer);
        writer.u32(self.kind.tag());
    }
}

/// What one component is to another.
///
/// The edge points from the component that requires to the component that is required, so the
/// target is the root and reachability is a walk outwards from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ComponentRelation {
    /// Plain dependency: the source cannot run without the sink.
    DependsOn,
    /// The source reads the sink's hidden states.
    TapsHiddenState,
    /// The source splices the sink's embeddings into its sequence.
    FeedsSequenceAssembly,
    /// The source transforms the sink's output.
    TransformsOutput,
    /// The source modifies the sink's weights in place at execution time.
    AdaptsWeights,
}

impl ComponentRelation {
    pub const ALL: &'static [Self] = &[
        Self::DependsOn,
        Self::TapsHiddenState,
        Self::FeedsSequenceAssembly,
        Self::TransformsOutput,
        Self::AdaptsWeights,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DependsOn => "depends-on",
            Self::TapsHiddenState => "taps-hidden-state",
            Self::FeedsSequenceAssembly => "feeds-sequence-assembly",
            Self::TransformsOutput => "transforms-output",
            Self::AdaptsWeights => "adapts-weights",
        }
    }

    #[must_use]
    const fn tag(self) -> u32 {
        match self {
            Self::DependsOn => 1,
            Self::TapsHiddenState => 2,
            Self::FeedsSequenceAssembly => 3,
            Self::TransformsOutput => 4,
            Self::AdaptsWeights => 5,
        }
    }
}

impl fmt::Display for ComponentRelation {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One edge of the signed component DAG.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ModelBundleComponentEdge {
    from: ComponentId,
    to: ComponentId,
    relation: ComponentRelation,
}

impl ModelBundleComponentEdge {
    #[must_use]
    pub const fn new(from: ComponentId, to: ComponentId, relation: ComponentRelation) -> Self {
        Self { from, to, relation }
    }

    #[must_use]
    pub const fn from(&self) -> &ComponentId {
        &self.from
    }

    #[must_use]
    pub const fn to(&self) -> &ComponentId {
        &self.to
    }

    #[must_use]
    pub const fn relation(&self) -> ComponentRelation {
        self.relation
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        self.from.encode(writer);
        self.to.encode(writer);
        writer.u32(self.relation.tag());
    }
}

/// One artifact a store resolved for a component.
///
/// For a tokenizer component it also carries `tokenizer`: the facts the tokenizer crate read *out
/// of that artifact*. Chapter 19 makes the loader "verify ... vocab and special tokens, tokenizer
/// normalization", and that comparison needs both halves — what the signature claims and what the
/// file says. The claim lives in the manifest and the file's answer arrives here, because this is
/// the type that stands for "what a store actually resolved". A tokenizer artifact offered without
/// it is refused rather than admitted unchecked; see [`ResolvedComponentArtifact::for_tokenizer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResolvedComponentArtifact {
    component: ComponentId,
    artifact_hash: ContentHash,
    artifact_version: u64,
    format: WeightArtifactFormat,
    tokenizer: Option<TokenizerContract>,
}

impl ResolvedComponentArtifact {
    #[must_use]
    pub const fn new(
        component: ComponentId,
        artifact_hash: ContentHash,
        artifact_version: u64,
        format: WeightArtifactFormat,
    ) -> Self {
        Self {
            component,
            artifact_hash,
            artifact_version,
            format,
            tokenizer: None,
        }
    }

    /// A resolved tokenizer artifact, carrying the contract read out of it.
    ///
    /// The contract is the tokenizer crate's own reading of the file — `TokenizerContract::from_gguf`
    /// and friends — not a second transcription of the manifest. Handing the manifest's own numbers
    /// back to the loader here would make the comparison compare a value with itself.
    #[must_use]
    pub const fn for_tokenizer(
        component: ComponentId,
        artifact_hash: ContentHash,
        artifact_version: u64,
        format: WeightArtifactFormat,
        tokenizer: TokenizerContract,
    ) -> Self {
        Self {
            component,
            artifact_hash,
            artifact_version,
            format,
            tokenizer: Some(tokenizer),
        }
    }

    /// The tokenizer facts read out of this artifact, if it is a tokenizer artifact.
    #[must_use]
    pub const fn tokenizer(&self) -> Option<&TokenizerContract> {
        self.tokenizer.as_ref()
    }

    #[must_use]
    pub const fn component(&self) -> &ComponentId {
        &self.component
    }

    #[must_use]
    pub const fn artifact_hash(&self) -> &ContentHash {
        &self.artifact_hash
    }

    #[must_use]
    pub const fn artifact_version(&self) -> u64 {
        self.artifact_version
    }

    #[must_use]
    pub const fn format(&self) -> &WeightArtifactFormat {
        &self.format
    }
}

/// Everything a store resolved for one activation attempt.
///
/// This is where "a component outside the signature" becomes expressible: the set is assembled from
/// whatever is on disk or in a cache, and the loader compares it against the signed body. An
/// artifact for a component the body does not name is refused rather than ignored, because ignoring
/// it is how an adapter ends up loaded beside a model instead of inside it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComponentArtifactSet {
    entries: BTreeMap<ComponentId, ResolvedComponentArtifact>,
}

impl ComponentArtifactSet {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds a resolved artifact, refusing a second one under the same identity.
    pub fn offer(&mut self, artifact: ResolvedComponentArtifact) -> ModelRuntimeResult<()> {
        let id = artifact.component().clone();
        if self.entries.contains_key(&id) {
            return Err(ModelRuntimeRefusal::DuplicateComponent {
                component: id.to_string(),
            });
        }
        self.entries.insert(id, artifact);
        Ok(())
    }

    #[must_use]
    pub fn get(&self, component: &ComponentId) -> Option<&ResolvedComponentArtifact> {
        self.entries.get(component)
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn identities(&self) -> impl Iterator<Item = &ComponentId> {
        self.entries.keys()
    }
}
