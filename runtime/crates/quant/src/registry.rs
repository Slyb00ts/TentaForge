// =============================================================================
// File: registry.rs
// Description: The versioned, content-addressed registry of numeric semantics: format aliases,
//              algorithmic profiles and registered `Custom` semantics.
// Example: registry.resolve_format(registry.resolve_alias("numeric", "nvfp4", 1)?)?
// =============================================================================

use crate::canonical::{CanonicalWriter, schema};
use crate::descriptor::{
    BlockShape, ExponentDescriptor, NumericCodeDescriptor, NumericRole, NumericRoleSet,
    NumericSignedness, NumericStorageDescriptor, NumericStorageDescriptorDraft, RoundingMode,
    SaturationMode, ScaleDescriptor, ScaleLayout, ZeroPointMode,
};
use crate::error::{MissingSemanticElement, NumericError, NumericResult};
use crate::quant_spec::{QuantSpec, QuantSpecId};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::ContentHash;

/// The namespace of a registered semantic. `numeric` for storage formats, another for a vendor's
/// or a paper's algorithmic profile.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticNamespace {
    text: String,
}

/// The name of a registered semantic — `fp32`, `nvfp4`, `kivi`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticName {
    text: String,
}

macro_rules! canonical_text {
    ($name:ident, $doc:literal) => {
        impl $name {
            #[doc = $doc]
            pub fn new(text: &str) -> NumericResult<Self> {
                let legal = !text.is_empty()
                    && text.bytes().all(|byte| {
                        byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-'
                    });
                if legal {
                    Ok(Self {
                        text: text.to_owned(),
                    })
                } else {
                    Err(NumericError::MalformedSemanticSegment)
                }
            }

            #[must_use]
            pub fn as_str(&self) -> &str {
                &self.text
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(&self.text)
            }
        }
    };
}

canonical_text!(
    SemanticNamespace,
    "Builds a namespace, refusing anything outside the canonical charset. Two spellings of one \
     namespace would let the same entry be registered twice and resolved inconsistently."
);
canonical_text!(
    SemanticName,
    "Builds a name, refusing anything outside the canonical charset."
);

/// The version of a registered semantic. Not an ordering hint: a different version is a different
/// entry, and resolving one version never yields another.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SemanticVersion(u32);

impl SemanticVersion {
    #[must_use]
    pub const fn new(version: u32) -> Self {
        Self(version)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for SemanticVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// The full identity of a registered semantic: namespace, name, version and schema hash.
///
/// All four are the identity. A reference by name alone, or by name and version without the schema
/// hash, is the pattern the invariants forbid: it lets a body change under a stable name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct RegisteredSemanticId {
    namespace: SemanticNamespace,
    name: SemanticName,
    version: SemanticVersion,
    schema_hash: ContentHash,
}

impl RegisteredSemanticId {
    #[must_use]
    pub const fn new(
        namespace: SemanticNamespace,
        name: SemanticName,
        version: SemanticVersion,
        schema_hash: ContentHash,
    ) -> Self {
        Self {
            namespace,
            name,
            version,
            schema_hash,
        }
    }

    #[must_use]
    pub const fn namespace(&self) -> &SemanticNamespace {
        &self.namespace
    }

    #[must_use]
    pub const fn name(&self) -> &SemanticName {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> SemanticVersion {
        self.version
    }

    #[must_use]
    pub const fn schema_hash(&self) -> &ContentHash {
        &self.schema_hash
    }

    fn key(&self) -> (SemanticNamespace, SemanticName, SemanticVersion) {
        (self.namespace.clone(), self.name.clone(), self.version)
    }

    pub(crate) fn encode(&self, writer: &mut CanonicalWriter) {
        writer.text(self.namespace.as_str());
        writer.text(self.name.as_str());
        writer.u32(self.version.get());
        writer.digest(&self.schema_hash);
    }

    /// The short index key this identity is filed under.
    ///
    /// Deliberately narrow. The index is a hint that says which entries are worth comparing; the
    /// answer comes from comparing the full fields. Making the hint wide enough that collisions
    /// never happen in practice would make the compare-after-hit path untested, and that path is
    /// the one the invariant is about.
    pub(crate) fn digest(&self) -> SemanticDigest {
        let mut writer = CanonicalWriter::new();
        self.encode(&mut writer);
        let mut hasher = Sha256::new();
        hasher.update(b"tentaforge/semantic-index/1\0");
        hasher.update(writer.body());
        let digest: [u8; 32] = hasher.finalize().into();
        SemanticDigest([
            digest.first().copied().unwrap_or_default(),
            digest.get(1).copied().unwrap_or_default(),
        ])
    }
}

impl fmt::Display for RegisteredSemanticId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{}/{}/{}@{}",
            self.namespace, self.name, self.version, self.schema_hash
        )
    }
}

/// The bucket key of the registry index. Internal: which bucket an identity falls into is not an
/// answer about anything, and nothing outside this crate should be able to act on it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct SemanticDigest([u8; 2]);

/// What kind of thing an entry is, for the refusal a caller gets when it asked for another kind.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SemanticKind {
    NumericFormat,
    BlockStorage,
    LiteralCodebook,
    Algorithmic,
    Custom,
    /// A parameterized affine family (ADR-0012 amendment of 2026-10-07).
    AffineFamily,
}

/// The effects a registered `Custom` semantic declares.
///
/// This is the declaration a registry entry carries, not the IR's `EffectSet`: the resource-level
/// reads and writes are expressed against IR values and belong to the verifier card that owns
/// them. What is needed here is the part a numeric registry can check on its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct EffectDeclaration {
    pub mutates_state: bool,
    pub communicates: bool,
    pub consumes_rng: bool,
    pub may_fail: bool,
}

impl EffectDeclaration {
    fn encode(self, writer: &mut CanonicalWriter) {
        writer
            .bool(self.mutates_state)
            .bool(self.communicates)
            .bool(self.consumes_rng)
            .bool(self.may_fail);
    }
}

/// One rule that lowers a registered semantic into a dialect that can execute it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoweringRule {
    dialect: SemanticName,
    rule_hash: ContentHash,
}

impl LoweringRule {
    #[must_use]
    pub const fn new(dialect: SemanticName, rule_hash: ContentHash) -> Self {
        Self { dialect, rule_hash }
    }
}

/// A `Custom` semantic as it is declared before anything has been checked.
///
/// Every element the architecture requires is an `Option` here precisely so that leaving one out
/// is expressible — and refused. An opaque identifier arrives looking exactly like this, with the
/// fields it forgot set to `None`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomSemanticsDeclaration {
    pub namespace: SemanticNamespace,
    pub name: SemanticName,
    pub version: SemanticVersion,
    pub schema_hash: Option<ContentHash>,
    pub verifier: Option<ContentHash>,
    pub reference: Option<ContentHash>,
    pub effects: Option<EffectDeclaration>,
    pub serialization: Option<ContentHash>,
    pub lowering: Vec<LoweringRule>,
}

/// A `Custom` semantic that carries everything the architecture demands of one.
///
/// The lowering rules are a map from dialect to rule, not a list. A list has an order that the
/// producer chose and the canonical hash would then depend on it: the same two rules written the
/// other way round would be a different body and would be refused against the first as a conflict.
/// The map fixes the order and makes two rules for one dialect unrepresentable in the same move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CustomSemantics {
    verifier: ContentHash,
    reference: ContentHash,
    effects: EffectDeclaration,
    serialization: ContentHash,
    lowering: BTreeMap<SemanticName, ContentHash>,
}

impl CustomSemantics {
    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.verifier);
        writer.digest(&self.reference);
        self.effects.encode(writer);
        writer.digest(&self.serialization);
        writer.u64(self.lowering.len() as u64);
        for (dialect, rule) in &self.lowering {
            writer.text(dialect.as_str());
            writer.digest(rule);
        }
    }
}

/// An algorithmic profile — `KIVI`, `KVQuant`, `TurboQuant` and whatever comes next.
///
/// These are entries, not variants. Nothing in this crate names any of them; a card that needs one
/// registers it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AlgorithmicSemantics {
    parameter_schema: ContentHash,
    reference: ContentHash,
}

impl AlgorithmicSemantics {
    #[must_use]
    pub const fn new(parameter_schema: ContentHash, reference: ContentHash) -> Self {
        Self {
            parameter_schema,
            reference,
        }
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.digest(&self.parameter_schema);
        writer.digest(&self.reference);
    }
}

/// A storage format together with the roles it may be used in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumericFormat {
    descriptor: NumericStorageDescriptor,
    roles: NumericRoleSet,
}

impl NumericFormat {
    #[must_use]
    pub const fn new(descriptor: NumericStorageDescriptor, roles: NumericRoleSet) -> Self {
        Self { descriptor, roles }
    }

    #[must_use]
    pub const fn descriptor(&self) -> &NumericStorageDescriptor {
        &self.descriptor
    }

    #[must_use]
    pub const fn roles(&self) -> &NumericRoleSet {
        &self.roles
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        self.descriptor.encode(writer);
        self.roles.encode(writer);
    }
}

/// The body of a registry entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SemanticBody {
    NumericFormat(NumericFormat),
    BlockStorage(crate::block::BlockStorageSemantics),
    LiteralCodebook(crate::codebook::LiteralCodebookSemantics),
    Algorithmic(AlgorithmicSemantics),
    Custom(CustomSemantics),
    AffineFamily(crate::affine::AffineFamilySemantics),
}

impl SemanticBody {
    #[must_use]
    pub const fn kind(&self) -> SemanticKind {
        match self {
            Self::NumericFormat(_) => SemanticKind::NumericFormat,
            Self::BlockStorage(_) => SemanticKind::BlockStorage,
            Self::LiteralCodebook(_) => SemanticKind::LiteralCodebook,
            Self::Algorithmic(_) => SemanticKind::Algorithmic,
            Self::Custom(_) => SemanticKind::Custom,
            Self::AffineFamily(_) => SemanticKind::AffineFamily,
        }
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        match self {
            Self::NumericFormat(format) => {
                writer.tag(1);
                format.encode(writer);
            }
            Self::BlockStorage(block) => {
                writer.tag(4);
                block.encode(writer);
            }
            Self::LiteralCodebook(book) => {
                writer.tag(5);
                book.encode(writer);
            }
            Self::Algorithmic(algorithm) => {
                writer.tag(2);
                algorithm.encode(writer);
            }
            Self::Custom(custom) => {
                writer.tag(3);
                custom.encode(writer);
            }
            Self::AffineFamily(family) => {
                writer.tag(6);
                family.encode(writer);
            }
        }
    }
}

/// One immutable registry entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredSemantic {
    id: RegisteredSemanticId,
    body: SemanticBody,
}

impl RegisteredSemantic {
    #[must_use]
    pub const fn new(id: RegisteredSemanticId, body: SemanticBody) -> Self {
        Self { id, body }
    }

    /// Builds a `Custom` entry from a declaration, refusing one that is missing any element the
    /// architecture requires.
    ///
    /// The refusal names the missing element as data. An opaque identifier — a namespace, a name
    /// and nothing else — fails on the first of them and never reaches a plan.
    pub fn custom(declaration: CustomSemanticsDeclaration) -> NumericResult<Self> {
        let missing = |element: MissingSemanticElement| NumericError::IncompleteCustomSemantics {
            missing: element,
        };
        let schema_hash = declaration
            .schema_hash
            .ok_or_else(|| missing(MissingSemanticElement::SchemaHash))?;
        let verifier = declaration
            .verifier
            .ok_or_else(|| missing(MissingSemanticElement::Verifier))?;
        let reference = declaration
            .reference
            .ok_or_else(|| missing(MissingSemanticElement::ReferenceImplementation))?;
        let effects = declaration
            .effects
            .ok_or_else(|| missing(MissingSemanticElement::Effects))?;
        let serialization = declaration
            .serialization
            .ok_or_else(|| missing(MissingSemanticElement::Serialization))?;
        if declaration.lowering.is_empty() {
            return Err(missing(MissingSemanticElement::LoweringRule));
        }
        let mut lowering: BTreeMap<SemanticName, ContentHash> = BTreeMap::new();
        for rule in declaration.lowering {
            if lowering
                .insert(rule.dialect.clone(), rule.rule_hash)
                .is_some()
            {
                return Err(NumericError::DuplicateLoweringRule {
                    dialect: rule.dialect,
                });
            }
        }
        Ok(Self {
            id: RegisteredSemanticId::new(
                declaration.namespace,
                declaration.name,
                declaration.version,
                schema_hash,
            ),
            body: SemanticBody::Custom(CustomSemantics {
                verifier,
                reference,
                effects,
                serialization,
                lowering,
            }),
        })
    }

    #[must_use]
    pub const fn id(&self) -> &RegisteredSemanticId {
        &self.id
    }

    #[must_use]
    pub const fn body(&self) -> &SemanticBody {
        &self.body
    }

    /// The domain-separated hash of the whole entry.
    ///
    /// A reference to a registry entry that a manifest, a capability allowlist or a signed bundle
    /// carries is the identity *and* this hash: the identity says which entry, the hash says that
    /// the body behind it has not been rewritten. Producing it here is what lets those references
    /// be compared without shipping the body with them.
    pub fn body_hash(&self) -> NumericResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        self.id.encode(&mut writer);
        self.body.encode(&mut writer);
        Ok(writer.hash(schema("registered-semantic", 1)?))
    }
}

/// The immutable, content-addressed registry of numeric semantics and quantization specs.
///
/// Two rules make it a registry rather than a map of names:
///
/// - a lookup compares the full identity after the index hit, so a short-digest coincidence never
///   answers with somebody else's entry;
/// - a name and version already registered under a different schema hash is a conflict, not an
///   update. There is no way to replace a body in place, which is what makes a reference to an
///   entry mean the same thing tomorrow.
#[derive(Clone, Debug, Default)]
pub struct NumericRegistry {
    entries: Vec<RegisteredSemantic>,
    digest_index: BTreeMap<SemanticDigest, Vec<usize>>,
    name_index: BTreeMap<(SemanticNamespace, SemanticName, SemanticVersion), usize>,
    quant_specs: BTreeMap<QuantSpecId, QuantSpec>,
}

impl NumericRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Registers an entry. Returns whether it was not already present.
    ///
    /// Registering the identical entry twice is idempotent, because two producers naming the same
    /// content are not in conflict. Registering a different body under a name and version that
    /// already exists is a conflict and stays refused.
    pub fn register(&mut self, entry: RegisteredSemantic) -> NumericResult<bool> {
        self.resolve_nested(entry.body())?;
        if let SemanticBody::BlockStorage(block) = entry.body() {
            let expected = crate::block::block_schema_hash(block.reconstruction())?;
            if entry.id().schema_hash() != &expected {
                return Err(NumericError::SemanticHashConflict {
                    id: Box::new(entry.id().clone()),
                    registered: Box::new(expected),
                });
            }
        }
        if matches!(entry.body(), SemanticBody::AffineFamily(_)) {
            let expected = crate::affine::affine_family_schema_hash()?;
            if entry.id().schema_hash() != &expected {
                return Err(NumericError::SemanticHashConflict {
                    id: Box::new(entry.id().clone()),
                    registered: Box::new(expected),
                });
            }
        }
        if matches!(entry.body(), SemanticBody::LiteralCodebook(_)) {
            let expected = crate::codebook::literal_codebook_schema_hash()?;
            if entry.id().schema_hash() != &expected {
                return Err(NumericError::SemanticHashConflict {
                    id: Box::new(entry.id().clone()),
                    registered: Box::new(expected),
                });
            }
        }
        let key = entry.id().key();
        if let Some(index) = self.name_index.get(&key) {
            let existing = self
                .entries
                .get(*index)
                .ok_or(NumericError::CorruptRegistryIndex)?;
            if existing.id().schema_hash() != entry.id().schema_hash() {
                return Err(NumericError::SemanticHashConflict {
                    id: Box::new(entry.id().clone()),
                    registered: Box::new(existing.id().schema_hash().clone()),
                });
            }
            if existing.body() != entry.body() {
                return Err(NumericError::SemanticBodyConflict {
                    id: Box::new(entry.id().clone()),
                });
            }
            return Ok(false);
        }
        let index = self.entries.len();
        self.digest_index
            .entry(entry.id().digest())
            .or_default()
            .push(index);
        self.name_index.insert(key, index);
        self.entries.push(entry);
        Ok(true)
    }

    /// Checks that every identity a body names is already in this registry.
    ///
    /// A microscaled format is defined in terms of its element code, and a registered code defers
    /// to another entry outright. Admitting one whose nested identity resolves to nothing would
    /// mean the composition is advertised and unchecked, and the defect would surface in a kernel
    /// that had already been selected. The check happens once, here, before insertion — which also
    /// makes the graph of entries acyclic by construction, since an entry can only name what was
    /// registered before it.
    fn resolve_nested(&self, body: &SemanticBody) -> NumericResult<()> {
        let format = match body {
            SemanticBody::BlockStorage(block) => return block.validate_references(self),
            SemanticBody::LiteralCodebook(book) => return book.validate_references(self),
            SemanticBody::AffineFamily(family) => return family.validate_references(self),
            SemanticBody::NumericFormat(format) => format,
            SemanticBody::Algorithmic(_) | SemanticBody::Custom(_) => return Ok(()),
        };
        let nested = match format.descriptor().code() {
            NumericCodeDescriptor::Microscaled { element_code } => element_code,
            NumericCodeDescriptor::Registered(id) => id,
            NumericCodeDescriptor::IeeeFloat { .. }
            | NumericCodeDescriptor::Integer
            | NumericCodeDescriptor::LookupTable { .. } => return Ok(()),
        };
        match self.resolve(nested) {
            Ok(entry) if matches!(entry.body(), SemanticBody::NumericFormat(_)) => Ok(()),
            Ok(entry) => Err(NumericError::SemanticKindMismatch {
                id: Box::new(nested.clone()),
                expected: SemanticKind::NumericFormat,
                found: entry.body().kind(),
            }),
            Err(_) => Err(NumericError::UnresolvedNestedSemantic {
                id: Box::new(nested.clone()),
            }),
        }
    }

    pub fn resolve_block_storage(
        &self,
        reference: &RegisteredSemanticRef,
    ) -> NumericResult<&crate::block::BlockStorageSemantics> {
        let entry = self.resolve_ref(reference)?;
        match entry.body() {
            SemanticBody::BlockStorage(block) => {
                block.validate_references(self)?;
                Ok(block)
            }
            body => Err(NumericError::SemanticKindMismatch {
                id: Box::new(reference.id().clone()),
                expected: SemanticKind::BlockStorage,
                found: body.kind(),
            }),
        }
    }

    /// Requires the full body of a standard block profile from the original producer.
    pub fn require_standard_block_storage(
        &self,
        reference: &RegisteredSemanticRef,
        name: &str,
    ) -> NumericResult<&crate::block::BlockStorageSemantics> {
        let body = self.resolve_block_storage(reference)?;
        let expected = crate::block::initial_block_entry(self, name)?;
        if reference.id() != expected.id() {
            return Err(NumericError::BlockDecode(
                crate::BlockDecodeDefect::InvalidReferenceAssociation,
            ));
        }
        if reference.body_hash() != &expected.body_hash()? {
            return Err(NumericError::SemanticBodyConflict {
                id: Box::new(reference.id().clone()),
            });
        }
        Ok(body)
    }

    /// Resolves a full identity to its entry.
    ///
    /// The index hit is where the lookup starts, not where it ends: the candidates in the bucket
    /// are compared field by field, and a bucket neighbour is not an answer.
    pub fn resolve(&self, id: &RegisteredSemanticId) -> NumericResult<&RegisteredSemantic> {
        if let Some(bucket) = self.digest_index.get(&id.digest()) {
            for index in bucket {
                let candidate = self
                    .entries
                    .get(*index)
                    .ok_or(NumericError::CorruptRegistryIndex)?;
                if candidate.id() == id {
                    return Ok(candidate);
                }
            }
        }
        // No full match. Saying "unknown" when a neighbouring version or another body under the
        // same name is registered would hide the interesting half of the answer, so the conflict
        // is reported as a conflict.
        if let Some(index) = self.name_index.get(&id.key()) {
            let existing = self
                .entries
                .get(*index)
                .ok_or(NumericError::CorruptRegistryIndex)?;
            return Err(NumericError::SemanticHashConflict {
                id: Box::new(id.clone()),
                registered: Box::new(existing.id().schema_hash().clone()),
            });
        }
        for key in self.name_index.keys() {
            if key.0 == *id.namespace() && key.1 == *id.name() {
                return Err(NumericError::SemanticVersionConflict {
                    id: Box::new(id.clone()),
                    registered: key.2,
                });
            }
        }
        Err(NumericError::UnknownSemantic {
            id: Box::new(id.clone()),
        })
    }

    /// Resolves a reference that carries the hash of the body it expects.
    ///
    /// The identity alone is `(namespace, name, version, schema hash)`, and a schema hash is shared
    /// by every entry written against that schema: it says how the body is shaped, not what is in
    /// it. Two registries can therefore hold the same identity over different bodies, and an
    /// identity-only lookup cannot tell. A reference carries the body hash as well, and this is the
    /// lookup that compares it.
    pub fn resolve_ref(
        &self,
        reference: &RegisteredSemanticRef,
    ) -> NumericResult<&RegisteredSemantic> {
        let entry = self.resolve(reference.id())?;
        if entry.body_hash()? != *reference.body_hash() {
            return Err(NumericError::SemanticBodyConflict {
                id: Box::new(reference.id().clone()),
            });
        }
        Ok(entry)
    }

    /// Resolves an alias — namespace, name and version — to the full identity it names.
    ///
    /// This is the only place a bare name is legal, and what it produces is the full reference.
    /// Everything downstream carries the quadruple, so a body cannot change under a stable name.
    pub fn resolve_alias(
        &self,
        namespace: &SemanticNamespace,
        name: &SemanticName,
        version: SemanticVersion,
    ) -> NumericResult<&RegisteredSemanticId> {
        let key = (namespace.clone(), name.clone(), version);
        let index = self
            .name_index
            .get(&key)
            .ok_or_else(|| NumericError::UnknownAlias {
                namespace: namespace.clone(),
                name: name.clone(),
                version,
            })?;
        Ok(self
            .entries
            .get(*index)
            .ok_or(NumericError::CorruptRegistryIndex)?
            .id())
    }

    /// Resolves an identity that must name a storage format.
    pub fn resolve_format(&self, id: &RegisteredSemanticId) -> NumericResult<&NumericFormat> {
        match self.resolve(id)?.body() {
            SemanticBody::NumericFormat(format) => Ok(format),
            other => Err(NumericError::SemanticKindMismatch {
                id: Box::new(id.clone()),
                expected: SemanticKind::NumericFormat,
                found: other.kind(),
            }),
        }
    }

    /// Resolves an identity that must name a registered `Custom` semantic.
    pub fn resolve_custom(&self, id: &RegisteredSemanticId) -> NumericResult<&CustomSemantics> {
        match self.resolve(id)?.body() {
            SemanticBody::Custom(custom) => Ok(custom),
            other => Err(NumericError::SemanticKindMismatch {
                id: Box::new(id.clone()),
                expected: SemanticKind::Custom,
                found: other.kind(),
            }),
        }
    }

    /// Files a quantization spec under its content hash and returns that identity.
    ///
    /// Content-addressed, so registering the same spec twice is the same entry. A digest that is
    /// already present with a different body is refused rather than overwritten.
    pub fn register_quant_spec(&mut self, spec: QuantSpec) -> NumericResult<QuantSpecId> {
        let id = spec.id()?;
        match self.quant_specs.get(&id) {
            Some(existing) if *existing != spec => {
                Err(NumericError::QuantSpecDigestCollision { id: Box::new(id) })
            }
            Some(_) => Ok(id),
            None => {
                self.quant_specs.insert(id.clone(), spec);
                Ok(id)
            }
        }
    }

    /// Resolves a quantization spec identity, refusing one nobody registered.
    pub fn resolve_quant_spec(&self, id: &QuantSpecId) -> NumericResult<&QuantSpec> {
        self.quant_specs
            .get(id)
            .ok_or_else(|| NumericError::UnknownQuantSpec {
                id: Box::new(id.clone()),
            })
    }

    /// A registry preloaded with the format aliases the workspace already uses.
    ///
    /// Every one of them is data assembled here, not a variant of a public enum: `standard_alias`
    /// below builds the same entries a configuration file would, and a format nobody has thought
    /// of yet is registered the same way with no change to any type.
    pub fn with_standard_formats() -> NumericResult<Self> {
        let mut registry = Self::new();
        let namespace = SemanticNamespace::new(STANDARD_NAMESPACE)?;
        let schema_hash = format_schema_hash()?;
        let mut entries = standard_plain_entries()?;
        let later = entries.split_off(13);
        let storage_only = NumericRoleSet::new(&[NumericRole::Storage])?;
        entries.push((
            "nf4",
            NumericStorageDescriptorDraft {
                storage_bits: 4,
                signedness: NumericSignedness::Unsigned,
                code: NumericCodeDescriptor::LookupTable {
                    codebook_schema: codebook_schema_hash()?,
                },
                scale: Some(ScaleDescriptor::new(16, ScaleLayout::PerBlock)?),
                zero_point: ZeroPointMode::Absent,
                block: Some(BlockShape::new(vec![64])?),
                exponent: None,
                rounding: RoundingMode::NearestTiesToEven,
                saturation: SaturationMode::Saturate,
            },
            storage_only.clone(),
        ));
        let mut registered: Vec<&str> = Vec::new();
        for (name, draft, roles) in entries {
            registry.register(RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    namespace.clone(),
                    SemanticName::new(name)?,
                    SemanticVersion::new(1),
                    schema_hash.clone(),
                ),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(draft)?,
                    roles,
                )),
            ))?;
            registered.push(name);
        }

        // The two microscaled formats point at the element code they are built from, which is
        // itself a registry entry. That is the whole shape of the generative descriptor: a format
        // composed of other registered formats, not a name the code knows.
        let element_code = registry
            .resolve_alias(
                &namespace,
                &SemanticName::new("fp4-e2m1")?,
                SemanticVersion::new(1),
            )?
            .clone();
        for (name, block, scale_bits, exponent_bits) in
            [("nvfp4", 16_u64, 8_u16, 4_u8), ("mxfp4", 32, 8, 8)]
        {
            registry.register(RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    namespace.clone(),
                    SemanticName::new(name)?,
                    SemanticVersion::new(1),
                    schema_hash.clone(),
                ),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                        storage_bits: 4,
                        signedness: NumericSignedness::Signed,
                        code: NumericCodeDescriptor::Microscaled {
                            element_code: element_code.clone(),
                        },
                        scale: Some(ScaleDescriptor::new(scale_bits, ScaleLayout::PerBlock)?),
                        zero_point: ZeroPointMode::Absent,
                        block: Some(BlockShape::new(vec![block])?),
                        exponent: Some(ExponentDescriptor::new(exponent_bits, 0)?),
                        rounding: RoundingMode::NearestTiesToEven,
                        saturation: SaturationMode::Saturate,
                    })?,
                    storage_only.clone(),
                )),
            ))?;
            registered.push(name);
        }

        for (name, draft, roles) in later {
            registry.register(RegisteredSemantic::new(
                RegisteredSemanticId::new(
                    namespace.clone(),
                    SemanticName::new(name)?,
                    SemanticVersion::new(1),
                    schema_hash.clone(),
                ),
                SemanticBody::NumericFormat(NumericFormat::new(
                    NumericStorageDescriptor::validate(draft)?,
                    roles,
                )),
            ))?;
            registered.push(name);
        }

        for name in [
            "gguf-q4-0",
            "gguf-q5-0",
            "gguf-q8-0",
            "gguf-q4-1",
            "gguf-q5-1",
            "gguf-q4-k",
            "gguf-q5-k",
            "gguf-q6-k",
            "gguf-q2-k",
            "gguf-q3-k",
        ] {
            registry.register(crate::block::initial_block_entry(&registry, name)?)?;
            registered.push(name);
        }

        registry.register(crate::codebook::initial_literal_codebook(
            &registry,
            "ggml-iq4-literal-codebook",
        )?)?;
        registered.push("ggml-iq4-literal-codebook");
        for name in ["gguf-iq4-nl", "gguf-iq4-xs"] {
            registry.register(crate::block::initial_block_entry(&registry, name)?)?;
            registered.push(name);
        }

        // Two places that must agree, bound structurally rather than remembered: the entries above
        // and the published list of standard aliases. A format added to one and not the other never
        // reaches a caller, because the registry refuses to be built.
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq2-xxs-grid",
        )?)?;
        registered.push("ggml-iq2-xxs-grid");
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq2-xs-grid",
        )?)?;
        registered.push("ggml-iq2-xs-grid");
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq2-s-grid",
        )?)?;
        registered.push("ggml-iq2-s-grid");
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq3-xxs-grid",
        )?)?;
        registered.push("ggml-iq3-xxs-grid");
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq3-s-grid",
        )?)?;
        registered.push("ggml-iq3-s-grid");
        registry.register(crate::grid_facts::table_entry(&registry, "ggml-iq1-grid")?)?;
        registered.push("ggml-iq1-grid");
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-iq-sign-mask",
        )?)?;
        registered.push("ggml-iq-sign-mask");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq2-xxs")?)?;
        registered.push("gguf-iq2-xxs");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq2-xs")?)?;
        registered.push("gguf-iq2-xs");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq2-s")?)?;
        registered.push("gguf-iq2-s");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq3-xxs")?)?;
        registered.push("gguf-iq3-xxs");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq3-s")?)?;
        registered.push("gguf-iq3-s");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq1-s")?)?;
        registered.push("gguf-iq1-s");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-iq1-m")?)?;
        registered.push("gguf-iq1-m");
        registry.register(crate::codebook::initial_literal_codebook(
            &registry,
            "ggml-q1-literal-codebook",
        )?)?;
        registered.push("ggml-q1-literal-codebook");
        for name in ["gguf-q1-0", "gguf-q2-0", "gguf-tq2-0"] {
            registry.register(crate::block::initial_block_entry(&registry, name)?)?;
            registered.push(name);
        }
        registry.register(crate::grid_facts::table_entry(
            &registry,
            "ggml-tq1-literal-grid",
        )?)?;
        registered.push("ggml-tq1-literal-grid");
        registry.register(crate::grid_facts::block_entry(&registry, "gguf-tq1-0")?)?;
        registered.push("gguf-tq1-0");
        for name in [
            "ggml-fp4-literal-codebook",
            "ggml-mxfp4-scale-codebook",
            "ggml-nvfp4-scale-codebook",
        ] {
            registry.register(crate::codebook::initial_literal_codebook(&registry, name)?)?;
            registered.push(name);
        }
        for name in ["gguf-mxfp4", "gguf-nvfp4"] {
            registry.register(crate::block::initial_block_entry(&registry, name)?)?;
            registered.push(name);
        }

        // MLX (ADR-0012 amendment of 2026-10-07, PM decision D2): one parameterized affine
        // family; MLX's mxfp4 and nvfp4 as separated physical profiles of the existing FP4 value
        // tables; and MXFP8, a microscaled descriptor beside `mxfp4` and its MLX profile over the
        // OCP E4M3 and E8M0 tables.
        registry.register(crate::affine::initial_affine_family(&registry, "mlx-affine")?)?;
        registered.push("mlx-affine");
        for name in ["mlx-mxfp4", "mlx-nvfp4"] {
            registry.register(crate::block::initial_block_entry(&registry, name)?)?;
            registered.push(name);
        }
        let e4m3 = registry
            .resolve_alias(
                &namespace,
                &SemanticName::new("fp8-e4m3")?,
                SemanticVersion::new(1),
            )?
            .clone();
        registry.register(RegisteredSemantic::new(
            RegisteredSemanticId::new(
                namespace.clone(),
                SemanticName::new("mxfp8")?,
                SemanticVersion::new(1),
                schema_hash.clone(),
            ),
            SemanticBody::NumericFormat(NumericFormat::new(
                NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                    storage_bits: 8,
                    signedness: NumericSignedness::Signed,
                    code: NumericCodeDescriptor::Microscaled { element_code: e4m3 },
                    scale: Some(ScaleDescriptor::new(8, ScaleLayout::PerBlock)?),
                    zero_point: ZeroPointMode::Absent,
                    block: Some(BlockShape::new(vec![32])?),
                    exponent: Some(ExponentDescriptor::new(8, 0)?),
                    rounding: RoundingMode::NearestTiesToEven,
                    saturation: SaturationMode::Saturate,
                })?,
                storage_only.clone(),
            )),
        ))?;
        registered.push("mxfp8");
        for name in ["ocp-e4m3-literal-codebook", "ocp-e8m0-scale-codebook"] {
            registry.register(crate::codebook::initial_literal_codebook(&registry, name)?)?;
            registered.push(name);
        }
        registry.register(crate::block::initial_block_entry(&registry, "mlx-mxfp8")?)?;
        registered.push("mlx-mxfp8");

        // **The compressed-tensors `float-quantized` channel form** (ADR-0016 amendment of
        // 2026-11-12, owner decision of 2026-11-13): one OCP E4M3 code a weight under one 16-bit
        // scale an output row (axis 0 of `[rows, columns]`), no block, no zero point. The element is
        // `fp8-e4m3` itself, so a weight is `e4m3(code) * scale[row]`; the scale is BF16, which the
        // identity's name and the amendment fix (a scale descriptor carries its width, not its
        // format, as `mlx-affine` carries neither).
        let e4m3_element = registry
            .resolve_alias(
                &namespace,
                &SemanticName::new("fp8-e4m3")?,
                SemanticVersion::new(1),
            )?
            .clone();
        registry.register(RegisteredSemantic::new(
            RegisteredSemanticId::new(
                namespace.clone(),
                SemanticName::new("fp8-e4m3-channel")?,
                SemanticVersion::new(1),
                schema_hash.clone(),
            ),
            SemanticBody::NumericFormat(NumericFormat::new(
                NumericStorageDescriptor::validate(NumericStorageDescriptorDraft {
                    storage_bits: 8,
                    signedness: NumericSignedness::Signed,
                    code: NumericCodeDescriptor::Registered(e4m3_element),
                    scale: Some(ScaleDescriptor::new(16, ScaleLayout::PerAxis { axis: 0 })?),
                    zero_point: ZeroPointMode::Absent,
                    block: None,
                    exponent: None,
                    rounding: RoundingMode::NearestTiesToEven,
                    saturation: SaturationMode::Saturate,
                })?,
                storage_only.clone(),
            )),
        ))?;
        registered.push("fp8-e4m3-channel");
        if registered.as_slice() != STANDARD_FORMAT_ALIASES {
            return Err(NumericError::StandardFormatListDivergence);
        }
        Ok(registry)
    }
}

fn standard_plain_entries()
-> NumericResult<Vec<(&'static str, NumericStorageDescriptorDraft, NumericRoleSet)>> {
    let integer = |bits: u16| NumericStorageDescriptorDraft {
        storage_bits: bits,
        signedness: NumericSignedness::Signed,
        code: NumericCodeDescriptor::Integer,
        scale: None,
        zero_point: ZeroPointMode::Absent,
        block: None,
        exponent: None,
        rounding: RoundingMode::NearestTiesToEven,
        saturation: SaturationMode::Saturate,
    };
    let storage_only = NumericRoleSet::new(&[NumericRole::Storage])?;
    let storage_compute = NumericRoleSet::new(&[NumericRole::Storage, NumericRole::Compute])?;
    let every_role = NumericRoleSet::new(&[
        NumericRole::Storage,
        NumericRole::Compute,
        NumericRole::Accumulator,
    ])?;
    let compute_only = NumericRoleSet::new(&[NumericRole::Compute])?;

    let mut entries: Vec<(&str, NumericStorageDescriptorDraft, NumericRoleSet)> = vec![
        // The first storage class the architecture names. It is here because the architecture
        // names it, not because anything in this workspace stores an FP64 weight today.
        ("fp64", ieee_float_draft(64, 11, 52), every_role.clone()),
        ("fp32", ieee_float_draft(32, 8, 23), every_role.clone()),
        ("fp16", ieee_float_draft(16, 5, 10), storage_compute.clone()),
        ("bf16", ieee_float_draft(16, 8, 7), storage_compute.clone()),
        (
            "fp8-e4m3",
            ieee_float_draft(8, 4, 3),
            storage_compute.clone(),
        ),
        (
            "fp8-e5m2",
            ieee_float_draft(8, 5, 2),
            storage_compute.clone(),
        ),
        ("fp4-e2m1", ieee_float_draft(4, 2, 1), storage_only.clone()),
        // TF32 is nineteen bits wide as a multiply-accumulate mode and is not a way to store
        // anything. Declaring only the compute role is what makes that true in the type system
        // rather than in a comment.
        ("tf32", ieee_float_draft(19, 8, 10), compute_only),
        ("int32", integer(32), every_role),
        ("int8", integer(8), storage_compute),
        ("int4", integer(4), storage_only.clone()),
        ("int3", integer(3), storage_only.clone()),
        ("int2", integer(2), storage_only.clone()),
    ];
    for (name, bits, signedness) in [
        ("int16", 16, NumericSignedness::Signed),
        ("int64", 64, NumericSignedness::Signed),
        ("uint8", 8, NumericSignedness::Unsigned),
        ("uint16", 16, NumericSignedness::Unsigned),
        ("uint32", 32, NumericSignedness::Unsigned),
        ("uint64", 64, NumericSignedness::Unsigned),
    ] {
        let mut draft = integer(bits);
        draft.signedness = signedness;
        entries.push((name, draft, storage_only.clone()));
    }
    Ok(entries)
}

pub(crate) fn require_standard_scalar(
    registry: &NumericRegistry,
    reference: &RegisteredSemanticRef,
) -> NumericResult<()> {
    let entry = registry.resolve_ref(reference)?;
    let format = match entry.body() {
        SemanticBody::NumericFormat(format) => format,
        body => {
            return Err(NumericError::SemanticKindMismatch {
                id: Box::new(reference.id().clone()),
                expected: SemanticKind::NumericFormat,
                found: body.kind(),
            });
        }
    };
    for (name, draft, roles) in standard_plain_entries()? {
        if name == reference.id().name().as_str() {
            let expected_id = RegisteredSemanticId::new(
                SemanticNamespace::new(STANDARD_NAMESPACE)?,
                SemanticName::new(name)?,
                SemanticVersion::new(1),
                format_schema_hash()?,
            );
            let expected = NumericFormat::new(NumericStorageDescriptor::validate(draft)?, roles);
            if reference.id() == &expected_id && format == &expected {
                return Ok(());
            }
            return Err(NumericError::ScalarDecode(
                crate::ScalarDecodeDefect::InvalidReferenceAssociation,
            ));
        }
    }
    Err(NumericError::ScalarDecode(
        crate::ScalarDecodeDefect::UnsupportedRepresentation,
    ))
}

/// A reference to a registry entry: which entry, and which body it had.
///
/// This is the form every manifest, allowlist and capability declaration should carry. It is built
/// from an entry that exists, so a reference cannot be written for a body nobody has.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegisteredSemanticRef {
    id: RegisteredSemanticId,
    body_hash: ContentHash,
}

impl RegisteredSemanticRef {
    /// Takes the reference of an entry, hashing the body it currently has.
    pub fn of(entry: &RegisteredSemantic) -> NumericResult<Self> {
        Ok(Self {
            id: entry.id().clone(),
            body_hash: entry.body_hash()?,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &RegisteredSemanticId {
        &self.id
    }

    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }
}

pub(crate) fn ieee_float_draft(
    bits: u16,
    exponent: u8,
    mantissa: u8,
) -> NumericStorageDescriptorDraft {
    NumericStorageDescriptorDraft {
        storage_bits: bits,
        signedness: NumericSignedness::Signed,
        code: NumericCodeDescriptor::IeeeFloat {
            exponent_bits: exponent,
            mantissa_bits: mantissa,
        },
        scale: None,
        zero_point: ZeroPointMode::Absent,
        block: None,
        exponent: None,
        rounding: RoundingMode::NearestTiesToEven,
        saturation: SaturationMode::Saturate,
    }
}

/// The namespace the standard format aliases live in.
pub const STANDARD_NAMESPACE: &str = "numeric";

/// Every format alias `NumericRegistry::with_standard_formats` registers, in registration order.
///
/// This is the one list. `with_standard_formats` compares what it actually registered against it
/// and refuses to hand back a registry that diverged, and every sweep over the standard formats
/// iterates it instead of repeating the names or a count. A format added to the registry therefore
/// cannot be missing from a test that claims to cover them all — the alternative is a number
/// written from memory in three files, which this workspace has already paid for.
pub const STANDARD_FORMAT_ALIASES: &[&str] = &[
    "fp64",
    "fp32",
    "fp16",
    "bf16",
    "fp8-e4m3",
    "fp8-e5m2",
    "fp4-e2m1",
    "tf32",
    "int32",
    "int8",
    "int4",
    "int3",
    "int2",
    "nf4",
    "nvfp4",
    "mxfp4",
    "int16",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "gguf-q4-0",
    "gguf-q5-0",
    "gguf-q8-0",
    "gguf-q4-1",
    "gguf-q5-1",
    "gguf-q4-k",
    "gguf-q5-k",
    "gguf-q6-k",
    "gguf-q2-k",
    "gguf-q3-k",
    "ggml-iq4-literal-codebook",
    "gguf-iq4-nl",
    "gguf-iq4-xs",
    "ggml-iq2-xxs-grid",
    "ggml-iq2-xs-grid",
    "ggml-iq2-s-grid",
    "ggml-iq3-xxs-grid",
    "ggml-iq3-s-grid",
    "ggml-iq1-grid",
    "ggml-iq-sign-mask",
    "gguf-iq2-xxs",
    "gguf-iq2-xs",
    "gguf-iq2-s",
    "gguf-iq3-xxs",
    "gguf-iq3-s",
    "gguf-iq1-s",
    "gguf-iq1-m",
    "ggml-q1-literal-codebook",
    "gguf-q1-0",
    "gguf-q2-0",
    "gguf-tq2-0",
    "ggml-tq1-literal-grid",
    "gguf-tq1-0",
    "ggml-fp4-literal-codebook",
    "ggml-mxfp4-scale-codebook",
    "ggml-nvfp4-scale-codebook",
    "gguf-mxfp4",
    "gguf-nvfp4",
    "mlx-affine",
    "mlx-mxfp4",
    "mlx-nvfp4",
    "mxfp8",
    "ocp-e4m3-literal-codebook",
    "ocp-e8m0-scale-codebook",
    "mlx-mxfp8",
    "fp8-e4m3-channel",
];

/// **The model encoding code of a standard identity in `layout`** (ADR-0012 amendment of
/// 2026-10-04): `64 + 2 * position + layout`, where the position is the alias's place in
/// [`STANDARD_FORMAT_ALIASES`]. `None` for an alias this registry does not register.
///
/// The arithmetic is `tenta_core_types::encoding_code`'s; this function is where an alias meets it,
/// because this crate holds the one list.
#[must_use]
pub fn standard_encoding_code(
    alias: &str,
    layout: tenta_core_types::encoding_code::EncodingLayout,
) -> Option<u32> {
    let ordinal = STANDARD_FORMAT_ALIASES
        .iter()
        .position(|candidate| *candidate == alias)?;
    tenta_core_types::encoding_code::registry_encoding_code(u32::try_from(ordinal).ok()?, layout)
}

/// The full identity of a standard alias, for callers that do not want to spell the quadruple.
pub fn standard_alias(
    registry: &NumericRegistry,
    name: &str,
) -> NumericResult<RegisteredSemanticId> {
    Ok(registry
        .resolve_alias(
            &SemanticNamespace::new(STANDARD_NAMESPACE)?,
            &SemanticName::new(name)?,
            SemanticVersion::new(1),
        )?
        .clone())
}

/// The schema every plain format entry is written against.
pub fn format_schema_hash() -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("numeric-storage-descriptor").u32(1);
    Ok(writer.hash(schema("numeric-format-schema", 1)?))
}

fn codebook_schema_hash() -> NumericResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.text("nf4-codebook").u32(1);
    Ok(writer.hash(schema("numeric-codebook-schema", 1)?))
}

/// A declaration of custom semantics is not custom semantics.
///
/// `RegisteredSemantic::custom` is the only way from one to the other, and it refuses a declaration
/// missing any element the architecture requires. Nothing converts the two, so an opaque identifier
/// with `None` in five fields cannot be assigned into the place a verifier reads.
///
/// ```compile_fail
/// use tenta_quant::{CustomSemantics, CustomSemanticsDeclaration};
///
/// fn verifies(_semantics: CustomSemantics) {}
///
/// # fn main() {
/// let declaration: CustomSemanticsDeclaration = unimplemented!();
/// verifies(declaration);
/// # }
/// ```
pub mod a_declaration_is_not_registered_semantics {}

#[cfg(test)]
mod encoding_code_tests {
    use super::{STANDARD_FORMAT_ALIASES, standard_encoding_code};
    use tenta_core_types::encoding_code::{
        BF16_RESIDENT, EncodingLayout, MLX_AFFINE_RESIDENT, MLX_AFFINE_SOURCE, MXFP4_RESIDENT,
        MXFP4_SOURCE, Q4_0_SOURCE, Q5_K_RESIDENT, Q5_K_SOURCE, REGISTRY_ENCODING_CAPACITY,
        is_weight_encoding_code, registry_encoding_of,
    };

    /// **The codes a manifest carries are the registry's.** `Q5_K` is the first: the constants the
    /// codec and the backend name are the ones this list assigns, and every identity has two
    /// distinct codes that read back to its own position.
    #[test]
    fn every_standard_identity_has_its_two_codes_and_q5_k_is_120_and_121() {
        assert_eq!(
            standard_encoding_code("gguf-q5-k", EncodingLayout::RowMajor),
            Some(Q5_K_SOURCE)
        );
        assert_eq!(
            standard_encoding_code("gguf-q5-k", EncodingLayout::ResidentInterleaved),
            Some(Q5_K_RESIDENT)
        );
        // The MLX affine family's two codes (ADR-0016 amendment of 2026-10-07, MLX serving).
        assert_eq!(
            standard_encoding_code("mlx-affine", EncodingLayout::RowMajor),
            Some(MLX_AFFINE_SOURCE)
        );
        assert_eq!(
            standard_encoding_code("mlx-affine", EncodingLayout::ResidentInterleaved),
            Some(MLX_AFFINE_RESIDENT)
        );
        // The Quark MXFP4 profile's three (ADR-0016 amendment of 2026-10-16, TF-P02-095): ggml's
        // MXFP4 block as the source, `mxfp4` and `bf16` resident, each a weight encoding.
        assert_eq!(
            standard_encoding_code("gguf-mxfp4", EncodingLayout::RowMajor),
            Some(MXFP4_SOURCE)
        );
        assert_eq!(
            standard_encoding_code("mxfp4", EncodingLayout::ResidentInterleaved),
            Some(MXFP4_RESIDENT)
        );
        assert_eq!(
            standard_encoding_code("bf16", EncodingLayout::ResidentInterleaved),
            Some(BF16_RESIDENT)
        );
        for code in [MXFP4_SOURCE, MXFP4_RESIDENT, BF16_RESIDENT] {
            assert!(is_weight_encoding_code(code), "{code}");
        }
        // Gemma 4's QAT matrices kept as stored (ADR-0016 amendment of 2026-12-02): `gguf-q4-0` row-major.
        assert_eq!(
            standard_encoding_code("gguf-q4-0", EncodingLayout::RowMajor),
            Some(Q4_0_SOURCE)
        );
        assert!(is_weight_encoding_code(Q4_0_SOURCE));
        assert!(STANDARD_FORMAT_ALIASES.len() as u32 <= REGISTRY_ENCODING_CAPACITY);
        for (position, alias) in STANDARD_FORMAT_ALIASES.iter().enumerate() {
            for layout in [EncodingLayout::RowMajor, EncodingLayout::ResidentInterleaved] {
                let code = standard_encoding_code(alias, layout).expect("a registered alias");
                assert_eq!(
                    registry_encoding_of(code),
                    Some((position as u32, layout)),
                    "{alias}"
                );
            }
        }
        assert_eq!(standard_encoding_code("gguf-q7-k", EncodingLayout::RowMajor), None);
    }

    /// **`fp8-e4m3-channel` is the sixty-eighth identity** (ADR-0016 amendment of 2026-11-12, owner
    /// decision of 2026-11-13): appended after `mlx-mxfp8`, so no earlier code moves; its two codes
    /// are core-types' `FP8_CHANNEL_SOURCE` and `FP8_CHANNEL_RESIDENT`, both weight encodings; its
    /// element is the registry's own `fp8-e4m3` and its scale sixteen bits an output row (axis 0),
    /// with no block, zero point or exponent. Its schema and body hashes are pinned as this
    /// implementation first produced them: a change to either is a new identity, not an edit.
    ///
    /// **Mutation caught:** the entry registered before `mlx-mxfp8` (every later code moves), its scale
    /// per tensor or 8 bits wide, or its element `fp8-e5m2`.
    #[test]
    fn the_fp8_channel_identity_is_appended_with_its_two_codes() {
        use super::{NumericRegistry, standard_alias};
        use crate::descriptor::{NumericCodeDescriptor, ScaleDescriptor, ScaleLayout};
        use tenta_core_types::encoding_code::{FP8_CHANNEL_RESIDENT, FP8_CHANNEL_SOURCE};
        assert_eq!(STANDARD_FORMAT_ALIASES.get(67), Some(&"fp8-e4m3-channel"));
        assert_eq!(STANDARD_FORMAT_ALIASES.len(), 68);
        assert_eq!(
            standard_encoding_code("fp8-e4m3-channel", EncodingLayout::RowMajor),
            Some(FP8_CHANNEL_SOURCE)
        );
        assert_eq!(
            standard_encoding_code("fp8-e4m3-channel", EncodingLayout::ResidentInterleaved),
            Some(FP8_CHANNEL_RESIDENT)
        );
        for code in [FP8_CHANNEL_SOURCE, FP8_CHANNEL_RESIDENT] {
            assert!(is_weight_encoding_code(code), "{code}");
        }
        let registry = NumericRegistry::with_standard_formats().expect("registry");
        let id = standard_alias(&registry, "fp8-e4m3-channel").expect("an alias");
        let format = registry.resolve_format(&id).expect("a format");
        let descriptor = format.descriptor();
        assert_eq!(descriptor.storage_bits(), 8);
        assert_eq!(
            descriptor.code(),
            &NumericCodeDescriptor::Registered(
                standard_alias(&registry, "fp8-e4m3").expect("an alias")
            )
        );
        assert_eq!(
            descriptor.scale(),
            Some(&ScaleDescriptor::new(16, ScaleLayout::PerAxis { axis: 0 }).expect("a scale"))
        );
        assert!(descriptor.block().is_none() && descriptor.exponent().is_none());
        let entry = registry.resolve(&id).expect("an entry");
        let hex = |digest: &[u8]| digest.iter().map(|b| format!("{b:02x}")).collect::<String>();
        assert_eq!(
            hex(entry.id().schema_hash().digest()),
            "e9bebae21b8a91ccd5045b6ab89adab92886a8a7a1d3fa84e5ba9117624c0269",
            "schema"
        );
        assert_eq!(
            hex(entry.body_hash().expect("a body hash").digest()),
            "f4f52f662998910b555b1fb959e7172f493c16282d3ea80025c6e0abfba39092",
            "body"
        );
    }

    /// **The precision-plan formats that are registry codes are the registry's** (ADR-0012 amendment of 2026-10-19): each
    /// named plan constant is its alias's row-major code and a plan encoding.
    ///
    /// **Mutation caught:** a plan constant moved off its alias (`int8` spelled as `int4`'s 84, or the resident layout).
    #[test]
    fn the_plan_codes_are_their_aliases_row_major_codes() {
        use tenta_core_types::encoding_code::{
            PLAN_FP8_E4M3, PLAN_INT8, PLAN_INT16, PLAN_MXFP4, is_precision_encoding_code,
        };
        for (alias, code) in [
            ("fp8-e4m3", PLAN_FP8_E4M3),
            ("mxfp4", PLAN_MXFP4),
            ("int8", PLAN_INT8),
            ("int16", PLAN_INT16),
        ] {
            assert_eq!(
                standard_encoding_code(alias, EncodingLayout::RowMajor),
                Some(code),
                "{alias}"
            );
            assert!(is_precision_encoding_code(code), "{alias}");
        }
    }

    /// **The code space's facts in core-types are the registry's** (ADR-0012 amendment; ABI 18
    /// review MEDIUM-4): the count of registered identities, which of them are not storage formats
    /// — read from each entry's kind and roles, not from its name — and which registry codes the
    /// fixed codes already spell. core-types cannot see this list, so this crate pins it.
    #[test]
    fn the_core_types_code_facts_are_the_registrys() {
        use super::{NumericRegistry, SemanticBody, standard_alias};
        use crate::NumericRole;
        use tenta_core_types::encoding_code::{
            FIXED_CODE_OVERLAPS, NON_STORAGE_ORDINALS, REGISTERED_IDENTITIES,
        };
        assert_eq!(STANDARD_FORMAT_ALIASES.len() as u32, REGISTERED_IDENTITIES);
        let registry = NumericRegistry::with_standard_formats().expect("the standard registry");
        let non_storage: Vec<u32> = STANDARD_FORMAT_ALIASES
            .iter()
            .enumerate()
            .filter(|(_, alias)| {
                let entry = registry
                    .resolve(&standard_alias(&registry, alias).expect("an alias"))
                    .expect("an entry");
                match entry.body() {
                    SemanticBody::NumericFormat(format) => {
                        !format.roles().contains(NumericRole::Storage)
                    }
                    SemanticBody::BlockStorage(_) | SemanticBody::AffineFamily(_) => false,
                    SemanticBody::LiteralCodebook(_)
                    | SemanticBody::Algorithmic(_)
                    | SemanticBody::Custom(_) => true,
                }
            })
            .map(|(ordinal, _)| ordinal as u32)
            .collect();
        assert_eq!(non_storage, NON_STORAGE_ORDINALS.to_vec());
        let spelled = |alias: &str, layout| standard_encoding_code(alias, layout).expect(alias);
        assert_eq!(
            FIXED_CODE_OVERLAPS,
            [
                (0, spelled("fp32", EncodingLayout::RowMajor)),
                (1, spelled("bf16", EncodingLayout::RowMajor)),
                (2, spelled("fp16", EncodingLayout::RowMajor)),
                (3, spelled("gguf-q4-k", EncodingLayout::RowMajor)),
                (4, spelled("gguf-q6-k", EncodingLayout::RowMajor)),
                (5, spelled("nvfp4", EncodingLayout::ResidentInterleaved)),
                (6, spelled("gguf-q8-0", EncodingLayout::ResidentInterleaved)),
                (7, spelled("gguf-q4-k", EncodingLayout::ResidentInterleaved)),
                (8, spelled("gguf-q6-k", EncodingLayout::ResidentInterleaved)),
                (9, spelled("gguf-q8-0", EncodingLayout::RowMajor)),
            ]
        );
    }
}
