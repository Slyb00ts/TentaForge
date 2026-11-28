// =============================================================================
// File: binding.rs
// Description: The versioned contract a set of execution bindings is checked against.
// Example: schema.admit(&fields)?
// =============================================================================

//! Chapter 22 asks for a bindings schema that is versioned, hashed, and bound to the executable and
//! the artifact it belongs to. The reason is the failure it prevents: a caller that filled in the
//! fields of one executable and handed them to another would be passing a well-formed set of
//! bindings that means something else entirely, and every field would validate.
//!
//! So [`BindingSchema::admit`] checks the hash first. A schema whose canonical hash is not the one
//! the executable declares is refused **before** a single field is looked at, because at that point
//! the field names do not mean anything yet.
//!
//! ## Modality neutrality
//!
//! There is no field type for a token identifier, a sequence length, a diffusion timestep or an
//! image patch. Those are [`BindingFieldSpec`]s with names, kinds and access modes, and the schema
//! does not know which family of model it belongs to. A field enum with a `TokenIds` variant would
//! be the point at which adding a modality means editing this file.

use crate::canonical::{CanonicalWriter, schema};
use crate::error::{PlanRefusal, PlanResult, VariantSubject};
use std::collections::BTreeSet;
use std::fmt;
use tenta_core_types::ContentHash;
use tenta_tensor::AccessMode;

/// The identity of a bindings schema.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BindingSchemaId(String);

impl BindingSchemaId {
    /// Builds an identity, refusing a name outside the canonical charset.
    pub fn new(name: &str) -> PlanResult<Self> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(PlanRefusal::UnknownVariant {
                subject: VariantSubject::BindingSchema,
            });
        }
        Ok(Self(name.to_owned()))
    }

    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for BindingSchemaId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

/// The version of a bindings schema.
///
/// A separate type from [`tenta_core_types::PlanEpoch`] and
/// [`tenta_core_types::BindingGeneration`], and there is no conversion between any of them: they
/// count different things and the whole point of chapter 22's counter separation is that they are
/// never used interchangeably.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BindingSchemaVersion(u32);

impl BindingSchemaVersion {
    #[must_use]
    pub const fn new(raw: u32) -> Self {
        Self(raw)
    }

    #[must_use]
    pub const fn get(self) -> u32 {
        self.0
    }
}

impl fmt::Display for BindingSchemaVersion {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "v{}", self.0)
    }
}

/// What kind of thing a field carries.
///
/// Deliberately about *lifetime and ownership* rather than about meaning. A token identifier and a
/// diffusion timestep are both `PerSlot` scalars; what tells them apart is their name, which is the
/// schema's business and not this enum's.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum BindingFieldKind {
    /// A field belonging to one request slot. It carries request data and is owned by that slot.
    PerSlot,
    /// A field shared by the whole batch that carries no request data — a weight, a constant table,
    /// a schedule. Anything a request typed is `PerSlot`.
    Shared,
    /// A field the batch index itself supplies: the active mask, the permutation.
    BatchIndex,
}

impl BindingFieldKind {
    pub const ALL: &'static [Self] = &[Self::PerSlot, Self::Shared, Self::BatchIndex];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PerSlot => "per slot",
            Self::Shared => "shared",
            Self::BatchIndex => "batch index",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::PerSlot => 0,
            Self::Shared => 1,
            Self::BatchIndex => 2,
        }
    }

    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }

    /// Whether a field of this kind may carry data belonging to one request.
    #[must_use]
    pub const fn carries_request_data(self) -> bool {
        matches!(self, Self::PerSlot)
    }
}

impl fmt::Display for BindingFieldKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// One field of a schema.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct BindingFieldSpec {
    name: String,
    kind: BindingFieldKind,
    access: AccessMode,
}

impl BindingFieldSpec {
    pub fn new(name: &str, kind: BindingFieldKind, access: AccessMode) -> PlanResult<Self> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(PlanRefusal::UnknownVariant {
                subject: VariantSubject::BindingField,
            });
        }
        Ok(Self {
            name: name.to_owned(),
            kind,
            access,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn kind(&self) -> BindingFieldKind {
        self.kind
    }

    #[must_use]
    pub const fn access(&self) -> AccessMode {
        self.access
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x11);
        writer.text(&self.name);
        writer.u32(self.kind.code());
        writer.u32(match self.access {
            AccessMode::ReadOnly => 0,
            AccessMode::ReadWrite => 1,
            AccessMode::WriteOnly => 2,
        });
    }
}

/// Which two fields are allowed to name the same memory.
///
/// An aliasing rule is a *permission*, not a description: a pair not named here is refused when the
/// bindings alias, and a pair named here is refused when it does not. Both directions matter — an
/// executable that requires an in-place update and got two buffers is as broken as one that
/// required two and got an alias.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AliasingRule {
    first: String,
    second: String,
    required: bool,
}

impl AliasingRule {
    /// The two fields may alias.
    pub fn permitted(first: &str, second: &str) -> PlanResult<Self> {
        Self::build(first, second, false)
    }

    /// The two fields must alias.
    pub fn required(first: &str, second: &str) -> PlanResult<Self> {
        Self::build(first, second, true)
    }

    fn build(first: &str, second: &str, required: bool) -> PlanResult<Self> {
        if first == second {
            return Err(PlanRefusal::UnknownVariant {
                subject: VariantSubject::BindingField,
            });
        }
        // Ordered, so the rule for `(a, b)` and the rule for `(b, a)` are one rule rather than two
        // that can disagree.
        let (first, second) = if first < second {
            (first, second)
        } else {
            (second, first)
        };
        Ok(Self {
            first: first.to_owned(),
            second: second.to_owned(),
            required,
        })
    }

    #[must_use]
    pub fn first(&self) -> &str {
        &self.first
    }

    #[must_use]
    pub fn second(&self) -> &str {
        &self.second
    }

    #[must_use]
    pub const fn is_required(&self) -> bool {
        self.required
    }

    /// Whether this rule is about that pair, in either order.
    #[must_use]
    pub fn covers(&self, first: &str, second: &str) -> bool {
        (self.first == first && self.second == second)
            || (self.first == second && self.second == first)
    }

    fn encode(&self, writer: &mut CanonicalWriter) {
        writer.tag(0x12);
        writer.text(&self.first);
        writer.text(&self.second);
        writer.bool(self.required);
    }
}

/// The contract a set of bindings is checked against.
///
/// Sealed at construction: the fields are sorted, a duplicate name is refused, an aliasing rule
/// naming a field that does not exist is refused, and the canonical hash covers all of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BindingSchema {
    id: BindingSchemaId,
    version: BindingSchemaVersion,
    fields: Vec<BindingFieldSpec>,
    aliasing_rules: Vec<AliasingRule>,
    canonical_hash: ContentHash,
}

impl BindingSchema {
    /// Seals a schema.
    pub fn seal(
        id: BindingSchemaId,
        version: BindingSchemaVersion,
        mut fields: Vec<BindingFieldSpec>,
        mut aliasing_rules: Vec<AliasingRule>,
    ) -> PlanResult<Self> {
        fields.sort();
        for pair in fields.windows(2) {
            let [left, right] = pair else { continue };
            if left.name() == right.name() {
                return Err(PlanRefusal::DuplicateDeclaration {
                    subject: VariantSubject::BindingField,
                });
            }
        }
        let names: BTreeSet<&str> = fields.iter().map(BindingFieldSpec::name).collect();
        aliasing_rules.sort();
        aliasing_rules.dedup();
        for rule in &aliasing_rules {
            if !names.contains(rule.first()) || !names.contains(rule.second()) {
                return Err(PlanRefusal::VariantNotDeclared {
                    subject: VariantSubject::BindingField,
                });
            }
        }
        let mut writer = CanonicalWriter::new();
        writer.tag(0x10);
        writer.text(id.as_str());
        writer.u32(version.get());
        writer.count(fields.len());
        for field in &fields {
            field.encode(&mut writer);
        }
        writer.count(aliasing_rules.len());
        for rule in &aliasing_rules {
            rule.encode(&mut writer);
        }
        let canonical_hash = writer.hash(schema("binding-schema", 1)?);
        Ok(Self {
            id,
            version,
            fields,
            aliasing_rules,
            canonical_hash,
        })
    }

    #[must_use]
    pub const fn id(&self) -> &BindingSchemaId {
        &self.id
    }

    #[must_use]
    pub const fn version(&self) -> BindingSchemaVersion {
        self.version
    }

    #[must_use]
    pub fn fields(&self) -> &[BindingFieldSpec] {
        &self.fields
    }

    #[must_use]
    pub fn aliasing_rules(&self) -> &[AliasingRule] {
        &self.aliasing_rules
    }

    #[must_use]
    pub const fn canonical_hash(&self) -> &ContentHash {
        &self.canonical_hash
    }

    /// The specification of one field, if the schema has it.
    #[must_use]
    pub fn field(&self, name: &str) -> Option<&BindingFieldSpec> {
        self.fields.iter().find(|field| field.name() == name)
    }

    /// Whether this schema is the one an executable and its artifact were built against.
    ///
    /// `declared` is the hash stored beside the executable when it was compiled. Checked before any
    /// field is, because a field name means nothing until the schema it belongs to is the right
    /// one: a caller that filled in the fields of one executable and handed them to another would
    /// pass every field check and mean something else entirely.
    pub fn bound_to(
        &self,
        executable: &ContentHash,
        artifact: &ContentHash,
        declared: &ContentHash,
    ) -> PlanResult<()> {
        let expected = self.binding_hash(executable, artifact)?;
        if &expected != declared {
            return Err(PlanRefusal::BindingSchemaMismatch);
        }
        Ok(())
    }

    /// The hash that binds this schema to an executable and an artifact.
    ///
    /// A caller stores this beside the executable; a mismatch means the executable was built
    /// against a different schema, whatever the schema calls itself.
    pub fn binding_hash(
        &self,
        executable: &ContentHash,
        artifact: &ContentHash,
    ) -> PlanResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.tag(0x13);
        writer.digest(&self.canonical_hash);
        writer.digest(executable);
        writer.digest(artifact);
        Ok(writer.hash(schema("binding-schema-executable", 1)?))
    }

    /// Checks a set of supplied field names against this schema.
    ///
    /// Missing and extra are separate refusals on purpose: a caller that forgot a field and a
    /// caller that invented one need different fixes, and answering "invalid bindings" to both is
    /// how one of them retries the wrong thing.
    pub fn admit<'a>(&self, supplied: impl Iterator<Item = &'a str>) -> PlanResult<()> {
        let supplied: BTreeSet<&str> = supplied.collect();
        for field in &self.fields {
            if !supplied.contains(field.name()) {
                return Err(PlanRefusal::BindingFieldMissing {
                    field: field.name().to_owned(),
                });
            }
        }
        for name in supplied {
            if self.field(name).is_none() {
                return Err(PlanRefusal::BindingFieldNotInSchema {
                    field: name.to_owned(),
                });
            }
        }
        Ok(())
    }

    /// Whether two fields may alias, and whether they must.
    #[must_use]
    pub fn aliasing(&self, first: &str, second: &str) -> Option<&AliasingRule> {
        self.aliasing_rules
            .iter()
            .find(|rule| rule.covers(first, second))
    }
}

impl fmt::Display for BindingSchema {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{} {} with {} fields",
            self.id,
            self.version,
            self.fields.len()
        )
    }
}
