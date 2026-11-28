// =============================================================================
// File: canonical.rs
// Description: The one canonical byte encoding this crate hashes, and the domain-separated digest
//              built on it.
// Example: CanonicalWriter::new().tag(1).u64(9).finish(schema("executor-attempt-start-record", 1)?)
// =============================================================================

use crate::error::ExecutorResult;
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// Builds a schema identity for a name this crate writes down itself.
///
/// The name is a literal and always canonical, so the refusal never fires in practice. It is still
/// propagated rather than unwrapped: a crate that unwraps "because it cannot happen" is one edit
/// away from a panic on a path that reads external data.
pub(crate) fn schema(name: &str, version: u32) -> ExecutorResult<SchemaId> {
    Ok(SchemaId::new(name, version)?)
}

/// A length-prefixed, tag-separated encoder.
///
/// Everything this crate hashes goes through it, so two bodies that differ in any clause differ in
/// their bytes. Variable-length parts carry their length and every variant carries its tag, so no
/// pair of distinct bodies can encode to the same run of bytes by re-reading one field as another.
#[derive(Clone, Debug, Default)]
pub(crate) struct CanonicalWriter {
    bytes: Vec<u8>,
}

impl CanonicalWriter {
    pub(crate) fn new() -> Self {
        // Most bodies hashed on a decode step fit, so they are written without growing the
        // buffer (TF-P02-123).
        Self {
            bytes: Vec::with_capacity(256),
        }
    }

    pub(crate) fn tag(&mut self, tag: u8) -> &mut Self {
        self.bytes.push(tag);
        self
    }

    pub(crate) fn u32(&mut self, value: u32) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn u64(&mut self, value: u64) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn u128(&mut self, value: u128) -> &mut Self {
        self.bytes.extend_from_slice(&value.to_be_bytes());
        self
    }

    pub(crate) fn text(&mut self, value: &str) -> &mut Self {
        self.u64(value.len() as u64);
        self.bytes.extend_from_slice(value.as_bytes());
        self
    }

    pub(crate) fn digest(&mut self, hash: &ContentHash) -> &mut Self {
        self.text(hash.domain().name());
        self.u32(hash.domain().version());
        self.bytes.extend_from_slice(hash.digest());
        self
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) -> &mut Self {
        self.u64(value.len() as u64);
        self.bytes.extend_from_slice(value);
        self
    }

    pub(crate) fn count(&mut self, value: usize) -> &mut Self {
        self.u64(value as u64)
    }

    /// Closes the body and takes the digest in a named domain.
    pub(crate) fn finish(&self, domain: SchemaId) -> ContentHash {
        let mut hasher = Sha256::new();
        domain.feed_canonical_prefix(|part| hasher.update(part));
        hasher.update(&self.bytes);
        ContentHash::new(domain, hasher.finalize().into())
    }
}

/// The digest of a run of bytes in a named domain.
///
/// For the witnesses that are about *content* rather than about a structure: what a slot's buffer
/// holds after it was overwritten, and nothing else.
pub(crate) fn hash_bytes(domain: &str, value: &[u8]) -> ExecutorResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.tag(0x20);
    writer.bytes(value);
    Ok(writer.finish(schema(domain, 1)?))
}
