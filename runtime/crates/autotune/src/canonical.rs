// =============================================================================
// File: canonical.rs
// Description: The length-prefixed encoder this crate's one hash is taken over.
// Example: CanonicalWriter::new().text("gfx1201").hash(schema("autotune-key", 1)?)
// =============================================================================

//! The workspace's established framing, for the reason `tenta-plan` gives for carrying a copy of
//! `tenta-quant`'s: sharing it would make one crate depend on another's private module, and what
//! must not be duplicated is a *field list*, not nine lines of framing. The one field list in this
//! crate is [`crate::key::AutotuneKey`]'s, and it is written once.

use crate::error::{AutotuneRefusal, AutotuneResult};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

pub(crate) fn schema(name: &str, version: u32) -> AutotuneResult<SchemaId> {
    SchemaId::new(name, version).map_err(AutotuneRefusal::Core)
}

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

    pub(crate) fn text(&mut self, value: &str) -> &mut Self {
        self.count(value.len());
        self.body.extend_from_slice(value.as_bytes());
        self
    }

    pub(crate) fn count(&mut self, len: usize) -> &mut Self {
        self.u64(len as u64)
    }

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
