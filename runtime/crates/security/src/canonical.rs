// =============================================================================
// File: canonical.rs
// Description: One canonical encoder for everything this crate hashes, with a domain per schema.
// Example: writer.hash(schema("admission-payload", 1)?)
// =============================================================================

use crate::error::SecurityResult;
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

pub(crate) fn schema(name: &str, version: u32) -> SecurityResult<SchemaId> {
    SchemaId::new(name, version).map_err(Into::into)
}

/// A length-prefixed, typed encoder. Two different sequences of values cannot produce one byte
/// string, which is what a payload hash needs and what a concatenation does not have.
#[derive(Debug, Default)]
pub struct CanonicalWriter {
    bytes: Vec<u8>,
}

impl CanonicalWriter {
    #[must_use]
    pub fn new() -> Self {
        // Most bodies hashed on a decode step fit, so they are written without growing the
        // buffer (TF-P02-123).
        Self {
            bytes: Vec::with_capacity(256),
        }
    }

    pub fn u32(&mut self, value: u32) {
        self.bytes.push(b'i');
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub fn u64(&mut self, value: u64) {
        self.bytes.push(b'l');
        self.bytes.extend_from_slice(&value.to_be_bytes());
    }

    pub fn text(&mut self, value: &str) {
        self.bytes.push(b's');
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
    }

    pub fn digest(&mut self, value: &ContentHash) {
        self.bytes.push(b'h');
        let name = value.domain().name();
        self.bytes
            .extend_from_slice(&(name.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(name.as_bytes());
        self.bytes
            .extend_from_slice(&value.domain().version().to_be_bytes());
        self.bytes.extend_from_slice(value.digest());
    }

    pub fn list(&mut self, count: usize) {
        self.bytes.push(b'n');
        self.bytes.extend_from_slice(&(count as u64).to_be_bytes());
    }

    /// Finishes the encoding into a hash in its own domain.
    pub fn hash(self, domain: SchemaId) -> SecurityResult<ContentHash> {
        let mut hasher = Sha256::new();
        domain.feed_canonical_prefix(|part| hasher.update(part));
        hasher.update(&self.bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(ContentHash::new(domain, digest))
    }
}
