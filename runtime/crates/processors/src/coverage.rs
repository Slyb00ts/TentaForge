// =============================================================================
// File: coverage.rs
// Description: What a verified bundle signature covers, as this side of the boundary consumes it —
//              and the refusal for a template or processor that is outside it.
// Example: coverage.require(SignedComponentRole::ChatTemplate, name, &hash)?;
// =============================================================================

//! Chapter 19: *"The signature covers the hash of the whole canonical body: the complete acyclic DAG
//! of components, roles, artifact and configuration hashes, input/output ABI, tokenizer,
//! processors, sequence assembly, output transforms, compatibility and provenance."* and
//! *"Activation of a production bundle accepts only a verified `SignedModelBundleEnvelope`."*
//!
//! Building and verifying that envelope is `TF-P02-023`'s. This card **consumes the result of
//! verification** and refuses when a component is not in it, which is why what lives here is not a
//! signature but the answer to one question: *which components did the signature cover?*
//!
//! ## Why the type is called *asserted* and not *verified*
//!
//! It checks no signature and it re-derives nothing. [`AssertedBundleCoverage::asserted`] takes a
//! body hash and a component list and stores them; it cannot tell whether the hash is the hash of a
//! body those components came from, because the canonical body of chapter 19 holds far more than
//! the components — provenance, ABI, compatibility, the whole DAG — and none of it reaches this
//! side. Recomputing that relation is `TF-P02-023`'s, along with the signature and the certificate
//! chain.
//!
//! It was called `VerifiedBundleCoverage::verified`, which named a property it did not have: an
//! arbitrary body hash and an arbitrary component list went in and a value claiming verification
//! came out. A name like that is eventually believed by somebody deciding whether a check is
//! needed. The name now says what the value is — an **assertion**, made by whoever built it, about
//! what a signature covered.
//!
//! What the type is responsible for is unchanged and is the whole reason it exists: a component
//! absent from the asserted set is refused before any evaluation. What it does not promise is that
//! the set is honest. That promise belongs to its producer, and until `TF-P02-023` exists its only
//! producers are this crate's and `tenta-templates`' tests.
//!
//! ## What the refusal is not
//!
//! It is not a warning. [`ProcessorRefusal::ComponentNotCoveredBySignature`] is returned *before*
//! any evaluation, and `tenta-templates` has no path that evaluates a template it did not first
//! pass through [`AssertedBundleCoverage::require`].

use crate::error::{ProcessorRefusal, ProcessorResult};
use std::collections::BTreeMap;
use std::fmt;
use tenta_core_types::{ContentHash, SchemaId};
use tenta_request_runtime::canonical::CanonicalWriter;

/// The schema version of the coverage encoding.
pub const BUNDLE_COVERAGE_SCHEMA_VERSION: u32 = 1;

/// Which role a covered component plays in the bundle.
///
/// A closed set of the roles *this card* consumes. Chapter 19's `AuxiliaryModelRole` is the full
/// list and belongs to the bundle card; naming the two roles this crate refuses on is not a second
/// copy of that list, and [`Self::as_str`] spells them the way chapter 19 does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[non_exhaustive]
pub enum SignedComponentRole {
    /// A conversation template. Chapter 20 makes it part of the model configuration.
    ChatTemplate,
    /// A text, image, audio or video processor.
    Processor,
    /// The tokenizer.
    Tokenizer,
    /// The ordered output transform pipeline.
    OutputTransforms,
}

impl SignedComponentRole {
    pub const ALL: &'static [Self] = &[
        Self::ChatTemplate,
        Self::Processor,
        Self::Tokenizer,
        Self::OutputTransforms,
    ];

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ChatTemplate => "chat template",
            Self::Processor => "processor",
            Self::Tokenizer => "tokenizer",
            Self::OutputTransforms => "output transform pipeline",
        }
    }

    #[must_use]
    pub const fn code(self) -> u32 {
        match self {
            Self::ChatTemplate => 0,
            Self::Processor => 1,
            Self::Tokenizer => 2,
            Self::OutputTransforms => 3,
        }
    }

    /// The role a wire code names, or nothing. Never a default.
    #[must_use]
    pub fn from_code(code: u32) -> Option<Self> {
        Self::ALL.get(code as usize).copied()
    }
}

impl fmt::Display for SignedComponentRole {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// What somebody asserted a bundle signature covers.
///
/// Built only by [`Self::asserted`], which is the boundary `TF-P02-023` will call once it can
/// verify an envelope. Nothing here verifies — see the module comment for why the relation between
/// the body hash and the components cannot be checked from this side, and for what is guaranteed
/// regardless: a component absent from the set is refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AssertedBundleCoverage {
    body_hash: ContentHash,
    components: BTreeMap<(u32, String), ContentHash>,
}

impl AssertedBundleCoverage {
    /// Takes what a caller asserts a bundle verification produced.
    ///
    /// `body_hash` is the hash a verifier is said to have recomputed over the canonical body;
    /// `components` are the `(role, name, hash)` triples said to be reachable from that body.
    ///
    /// **Neither claim is checked here, and that is why this constructor is no longer called
    /// `verified`.** What it does check is the two things it can see: the set is not empty — a
    /// coverage set that covers nothing while claiming to cover a body leaves every caller deciding
    /// what to do about it — and no `(role, name)` appears twice, because a duplicate makes
    /// [`Self::covers`] answer about whichever of the two hashes survived the insert.
    pub fn asserted(
        body_hash: ContentHash,
        components: Vec<(SignedComponentRole, String, ContentHash)>,
    ) -> ProcessorResult<Self> {
        if components.is_empty() {
            return Err(ProcessorRefusal::CoverageBodyMismatch);
        }
        let mut map = BTreeMap::new();
        for (role, name, hash) in components {
            if map.insert((role.code(), name.clone()), hash).is_some() {
                return Err(ProcessorRefusal::DuplicateProcessor { name });
            }
        }
        Ok(Self {
            body_hash,
            components: map,
        })
    }

    /// The body hash the verification recomputed.
    #[must_use]
    pub const fn body_hash(&self) -> &ContentHash {
        &self.body_hash
    }

    /// Whether one component is covered, by role, name and exact content hash.
    ///
    /// The hash is compared, not only the name. A template that kept its name and changed its text
    /// is a different template, and the signature covered the one it was taken over.
    pub fn covers(
        &self,
        role: SignedComponentRole,
        name: &str,
        hash: &ContentHash,
    ) -> ProcessorResult<bool> {
        match self.components.get(&(role.code(), name.to_owned())) {
            Some(covered) => Ok(covered.try_equals(hash)?),
            None => Ok(false),
        }
    }

    /// Refuses a component the signature does not cover.
    ///
    /// This is the one door. Nothing in `tenta-templates` or in [`crate::processor`] evaluates a
    /// component that has not been through it.
    pub fn require(
        &self,
        role: SignedComponentRole,
        name: &str,
        hash: &ContentHash,
    ) -> ProcessorResult<()> {
        if self.covers(role, name, hash)? {
            return Ok(());
        }
        Err(ProcessorRefusal::ComponentNotCoveredBySignature {
            role: role.as_str(),
            name: name.to_owned(),
        })
    }

    /// The canonical digest of the coverage, so a pinned request can tell that the bundle moved.
    pub fn digest(&self) -> ProcessorResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.u32(BUNDLE_COVERAGE_SCHEMA_VERSION);
        writer.digest(&self.body_hash);
        writer.list(self.components.len());
        for ((role, name), hash) in &self.components {
            writer.u32(*role);
            writer.text(name);
            writer.digest(hash);
        }
        let domain = SchemaId::new("bundle-signature-coverage", BUNDLE_COVERAGE_SCHEMA_VERSION)?;
        Ok(writer.hash(domain)?)
    }
}
