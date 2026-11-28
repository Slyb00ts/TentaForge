// =============================================================================
// File: canonical.rs
// Description: One canonical encoder for everything this crate hashes, with a domain per schema.
// Example: writer.hash(schema("cache-key-state-kv", 1)?)
// =============================================================================

use crate::error::CacheResult;
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// A schema domain for a digest this crate produces.
pub(crate) fn schema(name: &str, version: u32) -> CacheResult<SchemaId> {
    SchemaId::new(name, version).map_err(Into::into)
}

/// Writes values into a canonical byte string.
///
/// Length-prefixed and typed, so two different sequences of values cannot produce one byte string.
/// That is the property a key needs and the one a concatenation does not have.
#[derive(Debug, Default)]
pub(crate) struct CanonicalWriter {
    bytes: Vec<u8>,
}

impl CanonicalWriter {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn u32(&mut self, value: u32) {
        self.bytes.push(b'i');
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn u64(&mut self, value: u64) {
        self.bytes.push(b'l');
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub(crate) fn text(&mut self, value: &str) {
        self.bytes.push(b's');
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
    }

    pub(crate) fn bytes(&mut self, value: &[u8]) {
        self.bytes.push(b'b');
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value);
    }

    pub(crate) fn digest(&mut self, value: &ContentHash) {
        self.bytes.push(b'h');
        let name = value.domain().name();
        self.bytes
            .extend_from_slice(&(name.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes
            .extend_from_slice(&value.domain().version().to_be_bytes());
        self.bytes.extend_from_slice(value.digest());
    }

    /// Finishes the encoding into a hash in its own domain.
    pub(crate) fn hash(self, domain: SchemaId) -> CacheResult<ContentHash> {
        let mut hasher = Sha256::new();
        hasher.update(domain.canonical_prefix());
        hasher.update(&self.bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(ContentHash::new(domain, digest))
    }
}
