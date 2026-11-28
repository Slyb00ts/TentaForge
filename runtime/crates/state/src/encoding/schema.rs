// =============================================================================
// File: schema.rs
// Description: The grammar a profile is written against: which numeric codes it may use, which
//              selectors a policy over it may name, and what its parameter blob has to be.
// Example: schema.admits_selector(SelectorKind::Age)
// =============================================================================

use crate::error::{StateRefusal, StateResult};
use std::fmt;
use tenta_core_types::ContentHash;

/// The identity of one encoding schema: a name, a version and the hash of its body.
///
/// All three, always. A reference by name and version would let a body change underneath it, which
/// is the defect this tree keeps paying for; the hash is what makes "the same schema" checkable.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StateEncodingSchemaRef {
    name: String,
    version: u32,
    hash: ContentHash,
}

impl StateEncodingSchemaRef {
    /// Builds a reference, refusing a name outside the canonical charset.
    pub fn new(name: &str, version: u32, hash: ContentHash) -> StateResult<Self> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit() || byte == b'-')
        {
            return Err(StateRefusal::MalformedSemanticName);
        }
        Ok(Self {
            name: name.to_owned(),
            version,
            hash,
        })
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    #[must_use]
    pub const fn hash(&self) -> &ContentHash {
        &self.hash
    }
}

impl fmt::Display for StateEncodingSchemaRef {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// Which kind of numeric code a schema admits.
///
/// A schema is a grammar, so it says what a profile written against it may *be*. A profile using a
/// code its schema does not admit is refused at construction rather than at use, which is the
/// difference between a malformed profile and a plan that fails halfway.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum CodeKind {
    IeeeFloat,
    Integer,
    LookupTable,
    Microscaled,
    Registered,
}

impl CodeKind {
    /// The five kinds chapter 8 names.
    pub const ALL: [Self; 5] = [
        Self::IeeeFloat,
        Self::Integer,
        Self::LookupTable,
        Self::Microscaled,
        Self::Registered,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::IeeeFloat => "ieee-float",
            Self::Integer => "integer",
            Self::LookupTable => "lookup-table",
            Self::Microscaled => "microscaled",
            Self::Registered => "registered",
        }
    }

    /// The kind of a descriptor's code, read off the descriptor rather than declared beside it.
    #[must_use]
    pub fn of(code: &tenta_quant::NumericCodeDescriptor) -> Self {
        match code {
            tenta_quant::NumericCodeDescriptor::IeeeFloat { .. } => Self::IeeeFloat,
            tenta_quant::NumericCodeDescriptor::Integer => Self::Integer,
            tenta_quant::NumericCodeDescriptor::LookupTable { .. } => Self::LookupTable,
            tenta_quant::NumericCodeDescriptor::Microscaled { .. } => Self::Microscaled,
            // Exhaustive on purpose. `NumericCodeDescriptor` is a closed enum in this same tree —
            // it carries no `#[non_exhaustive]` — so a wildcard here would silently give a sixth
            // variant the `Registered` kind, and a schema that admits `Registered` (which the
            // algorithmic profiles do) would then admit an unrelated new storage code as if it were
            // a registered algorithmic semantic. Without the wildcard the day tenta-quant grows a
            // variant is the day this stops compiling until someone decides its kind, which is what
            // "an unknown numeric code is an error, not a default" means when it is structural.
            tenta_quant::NumericCodeDescriptor::Registered(_) => Self::Registered,
        }
    }
}

impl fmt::Display for CodeKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What a policy written against this schema may select on.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SelectorKind {
    Component,
    Layer,
    Head,
    TokenRange,
    Block,
    Age,
}

impl SelectorKind {
    /// The six selectors chapter 17.3 names, in that order.
    pub const ALL: [Self; 6] = [
        Self::Component,
        Self::Layer,
        Self::Head,
        Self::TokenRange,
        Self::Block,
        Self::Age,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Component => "component",
            Self::Layer => "layer",
            Self::Head => "head",
            Self::TokenRange => "token-range",
            Self::Block => "block",
            Self::Age => "age",
        }
    }
}

impl fmt::Display for SelectorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// The static grammar one family of encoding profiles is written against.
///
/// Chapter 17.3's first sentence about schemas: it is the grammar of the descriptor, the
/// parameters, the instance manifest and the legal selectors. Nothing in it is a format — a schema
/// says what a profile *may say*, and the profile says it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StateEncodingSchema {
    reference: StateEncodingSchemaRef,
    admitted_codes: Vec<CodeKind>,
    admitted_selectors: Vec<SelectorKind>,
    parameter_schema: ContentHash,
    instance_manifest_schema: ContentHash,
}

impl StateEncodingSchema {
    /// Builds a schema, refusing one that admits no code or no selector.
    ///
    /// Both refusals are the same rule: a grammar that admits nothing describes nothing, and a
    /// profile written against it could never be legal — which is a defect better found here than
    /// in a planner that cannot explain why every profile is refused.
    pub fn new(
        reference: StateEncodingSchemaRef,
        admitted_codes: Vec<CodeKind>,
        admitted_selectors: Vec<SelectorKind>,
        parameter_schema: ContentHash,
        instance_manifest_schema: ContentHash,
    ) -> StateResult<Self> {
        if admitted_codes.is_empty() || admitted_selectors.is_empty() {
            return Err(StateRefusal::EmptySchemaGrammar);
        }
        let mut codes = admitted_codes;
        codes.sort_unstable();
        codes.dedup();
        let mut selectors = admitted_selectors;
        selectors.sort_unstable();
        selectors.dedup();
        Ok(Self {
            reference,
            admitted_codes: codes,
            admitted_selectors: selectors,
            parameter_schema,
            instance_manifest_schema,
        })
    }

    #[must_use]
    pub const fn reference(&self) -> &StateEncodingSchemaRef {
        &self.reference
    }

    #[must_use]
    pub fn admits_code(&self, kind: CodeKind) -> bool {
        self.admitted_codes.contains(&kind)
    }

    #[must_use]
    pub fn admits_selector(&self, kind: SelectorKind) -> bool {
        self.admitted_selectors.contains(&kind)
    }

    #[must_use]
    pub fn admitted_codes(&self) -> &[CodeKind] {
        &self.admitted_codes
    }

    #[must_use]
    pub fn admitted_selectors(&self) -> &[SelectorKind] {
        &self.admitted_selectors
    }

    /// The hash of the schema the parameter blob of a profile must satisfy.
    #[must_use]
    pub const fn parameter_schema(&self) -> &ContentHash {
        &self.parameter_schema
    }

    /// The hash of the schema an instance manifest under this schema must satisfy.
    #[must_use]
    pub const fn instance_manifest_schema(&self) -> &ContentHash {
        &self.instance_manifest_schema
    }
}
