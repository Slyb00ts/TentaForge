// =============================================================================
// File: canonical.rs
// Description: The length-prefixed, tag-separated encoder every hash in this crate is taken over.
// Example: CanonicalWriter::new().tag(1).text("gfx1201").hash(schema("kernel-key", 1)?)
// =============================================================================

//! A third copy of the encoder `tenta-quant` and `tenta-plan` each carry, for the same reason they
//! carry two: the encoder is nine lines of framing and sharing it would make one crate depend on
//! another's private module. What must not be duplicated is a *field list*, and no field list lives
//! here — every one of them is written once, at the type it belongs to.

use crate::error::{KernelRefusal, KernelResult};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// Builds a schema identity for a hash domain of this crate.
pub(crate) fn schema(name: &str, version: u32) -> KernelResult<SchemaId> {
    SchemaId::new(name, version).map_err(KernelRefusal::Core)
}

/// A canonical byte encoder: every scalar is big-endian and fixed-width, every string and every
/// sequence is length-prefixed, and every variant is preceded by a tag.
///
/// The framing is what makes the encoding injective: without a length prefix, `("ab", "c")` and
/// `("a", "bc")` would produce the same bytes and therefore the same hash.
#[derive(Clone, Debug, Default)]
pub(crate) struct CanonicalWriter {
    body: Vec<u8>,
}

impl CanonicalWriter {
    pub(crate) fn new() -> Self {
        Self { body: Vec::new() }
    }

    pub(crate) fn tag(&mut self, tag: u8) -> &mut Self {
        self.body.push(tag);
        self
    }

    pub(crate) fn u8(&mut self, value: u8) -> &mut Self {
        self.body.push(value);
        self
    }

    pub(crate) fn u32(&mut self, value: u32) -> &mut Self {
        self.body.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn u64(&mut self, value: u64) -> &mut Self {
        self.body.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn bool(&mut self, value: bool) -> &mut Self {
        self.body.push(u8::from(value));
        self
    }

    pub(crate) fn text(&mut self, value: &str) -> &mut Self {
        self.count(value.len());
        self.body.extend_from_slice(value.as_bytes());
        self
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) -> &mut Self {
        self.count(value.len());
        self.body.extend_from_slice(value);
        self
    }

    pub(crate) fn count(&mut self, len: usize) -> &mut Self {
        self.u64(len as u64)
    }

    /// A nested hash, domain and all. The domain is part of the bytes so a digest taken in one
    /// domain cannot be substituted for the same thirty-two bytes taken in another.
    pub(crate) fn digest(&mut self, hash: &ContentHash) -> &mut Self {
        self.text(hash.domain().name());
        self.u32(hash.domain().version());
        self.body.extend_from_slice(hash.digest());
        self
    }

    pub(crate) fn hash(&self, domain: SchemaId) -> ContentHash {
        let mut hasher = Sha256::new();
        hasher.update(domain.canonical_prefix());
        hasher.update(&self.body);
        ContentHash::new(domain, hasher.finalize().into())
    }
}
