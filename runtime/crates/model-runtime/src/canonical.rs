// =============================================================================
// File: canonical.rs
// Description: The one canonical-body rule of chapter 19: a domain separator, a deterministic
//              encoding, and a self-hash that cannot be in the body because the type has no field
//              for it.
// Example: let hash = CanonicalBody::of(manifest).hash()?;
// =============================================================================

//! Chapter 19 asks for one rule, used everywhere content is addressed:
//!
//! > the hash input starts with the domain separator `(CanonicalTypeId, CanonicalSchemaVersion)`,
//! > followed by a deterministic serialization of the body, canonical sorting of sets and maps, and
//! > an explicit representation of optional values. Only the own self-hash field and the
//! > signature/proof/certificate belonging to the external envelope are excluded.
//!
//! The interesting half is the exclusion, because a *list* of excluded field names is exactly the
//! shape this tree keeps getting bitten by: two places that have to agree, kept in agreement by
//! whoever last edited one of them. So there is no list here. [`CanonicalBody`] holds a `T` and
//! nothing else, and the envelope's `body_hash`, signatures and certificates are fields of the
//! *envelope*, not of `T`. A field cannot be forgotten out of the encoding by editing a list,
//! because there is no list; and a field ending in `hash` is encoded like any other, because
//! nothing looks at names.
//!
//! What still has to be written by hand is [`Canonical::encode`] — one function per body, next to
//! the fields it encodes. `canonical_body_hashes_all_semantic_fields` reads the struct declaration
//! out of the source and fails when a declared field is not named in its own `encode`, so adding a
//! field without hashing it is a failing test rather than a silent hole.
//!
//! The byte encoder itself is `tenta_security::CanonicalWriter`. It is length-prefixed and tagged,
//! so no two distinct sequences of values encode to one byte string. This crate does not carry a
//! second one.

use crate::error::{ModelRuntimeRefusal, ModelRuntimeResult};
use std::marker::PhantomData;
use tenta_core_types::{AddressedBody, ContentAddress, ContentHash};
use tenta_security::CanonicalWriter;

/// A body that has one canonical encoding, in one domain.
///
/// The domain comes from [`AddressedBody`] — `core-types` owns that pair and four crates already
/// share it — so this trait only adds the encoding.
pub trait Canonical: AddressedBody {
    /// Writes every semantic field of this body, in a fixed order.
    ///
    /// Every field of the struct goes in. There is no exception for a field whose name ends in
    /// `hash`: a nested component hash, a profile reference and a lineage root are part of what the
    /// body says, and leaving one out would let two different bodies share a digest.
    ///
    /// It may refuse, because some of the specification types this crate borrows from `tenta-ir`
    /// are `#[non_exhaustive]` and a build linked against a newer one can meet a variant with no
    /// canonical encoding here. Refusing is the only safe answer, and the partially written
    /// encoder is dropped on the way out.
    fn encode(&self, writer: &mut CanonicalWriter) -> ModelRuntimeResult<()>;
}

/// Explicit encodings for the value shapes chapter 19 names.
///
/// `CanonicalWriter` has `u32`, `u64`, `text`, `digest` and `list`. The three shapes the chapter
/// calls out — optionals, booleans and floats — are written in terms of those, once, here. A second
/// spelling of "how a `None` is represented" is the same defect as a second exclusion list.
pub trait CanonicalWrite {
    /// A boolean, as a tagged number rather than as a presence.
    fn flag(&mut self, value: bool);
    /// A float by its bits: two numbers that print alike and are not alike must not hash alike.
    fn float(&mut self, value: f32);
    /// An optional, present or absent explicitly, so `None` and a zero-valued `Some` differ.
    fn optional<T>(&mut self, value: Option<&T>, encode: impl FnOnce(&mut Self, &T));
    /// A sequence, length first, elements in the order given. Order is part of the value.
    fn sequence<T>(&mut self, values: &[T], encode: impl Fn(&mut Self, &T));
    /// A set of texts, sorted and deduplicated, so a caller's ordering cannot change the digest.
    fn sorted_texts(&mut self, values: &[String]);
}

impl CanonicalWrite for CanonicalWriter {
    fn flag(&mut self, value: bool) {
        self.u32(u32::from(value));
    }

    fn float(&mut self, value: f32) {
        self.u32(value.to_bits());
    }

    fn optional<T>(&mut self, value: Option<&T>, encode: impl FnOnce(&mut Self, &T)) {
        match value {
            None => self.u32(0),
            Some(inner) => {
                self.u32(1);
                encode(self, inner);
            }
        }
    }

    fn sequence<T>(&mut self, values: &[T], encode: impl Fn(&mut Self, &T)) {
        self.list(values.len());
        for value in values {
            encode(self, value);
        }
    }

    fn sorted_texts(&mut self, values: &[String]) {
        let mut sorted: Vec<&str> = values.iter().map(String::as_str).collect();
        sorted.sort_unstable();
        sorted.dedup();
        self.list(sorted.len());
        for value in sorted {
            self.text(value);
        }
    }
}

/// A body in its canonical form.
///
/// It holds the body and nothing else. That is the whole trick: there is no `body_hash` field to
/// remember to exclude, and no signature field either, because both belong to the envelope that was
/// created *after* the body and are not part of what the body says.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CanonicalBody<T: Canonical> {
    body: T,
    // A body is canonical for exactly one type, and the parameter is that type. It is held, so this
    // is not phantom in the usual sense; the marker exists only to keep the struct's variance tied
    // to `T` when `T` is later boxed behind a trait object in a store.
    kind: PhantomData<fn() -> T>,
}

impl<T: Canonical> CanonicalBody<T> {
    /// Puts a body into its canonical form. Nothing is computed yet.
    #[must_use]
    pub const fn of(body: T) -> Self {
        Self {
            body,
            kind: PhantomData,
        }
    }

    #[must_use]
    pub const fn body(&self) -> &T {
        &self.body
    }

    #[must_use]
    pub fn into_body(self) -> T {
        self.body
    }

    /// The domain-separated hash of this body.
    ///
    /// Recomputed on every call rather than cached. A cached digest beside a mutable body is the
    /// oldest way to end up trusting a hash that no longer describes what it addresses.
    pub fn hash(&self) -> ModelRuntimeResult<ContentHash> {
        canonical_hash(&self.body)
    }

    /// The typed address of this body.
    pub fn address(&self) -> ModelRuntimeResult<ContentAddress<T>> {
        ContentAddress::in_domain(self.hash()?).map_err(ModelRuntimeRefusal::Core)
    }

    /// Whether a hash taken elsewhere is the hash of this body.
    ///
    /// Refuses across domains rather than answering `false`: a digest taken over another kind of
    /// body is not evidence about this one, and the mismatch is the finding.
    pub fn is_addressed_by(&self, hash: &ContentHash) -> ModelRuntimeResult<bool> {
        self.hash()?
            .try_equals(hash)
            .map_err(ModelRuntimeRefusal::Core)
    }
}

/// The domain-separated hash of a body, without wrapping it first.
///
/// [`CanonicalBody::hash`] is this function; there is one implementation of the rule and both entry
/// points reach it.
pub fn canonical_hash<T: Canonical>(body: &T) -> ModelRuntimeResult<ContentHash> {
    let domain = T::domain().map_err(ModelRuntimeRefusal::Core)?;
    let mut writer = CanonicalWriter::new();
    body.encode(&mut writer)?;
    writer.hash(domain).map_err(ModelRuntimeRefusal::Security)
}
