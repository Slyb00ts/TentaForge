// =============================================================================
// File: canonical.rs
// Description: One canonical encoder for everything this crate hashes, with a domain per schema so
//              two digests of different things cannot compare equal.
// Example: writer.hash(schema("state-window-fingerprint", 1)?)
// =============================================================================

use crate::error::{StateRefusal, StateResult};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// A schema domain for a digest this crate produces.
pub(crate) fn schema(name: &str, version: u32) -> StateResult<SchemaId> {
    SchemaId::new(name, version).map_err(Into::into)
}

/// Writes values into a canonical byte string.
///
/// Length-prefixed and typed: every value is written with a tag and, for the variable-length ones,
/// a length. Two different sequences of values cannot produce one byte string, which is the
/// property a fingerprint needs and the one a naive concatenation does not have.
#[derive(Debug, Default)]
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
        self.text_inline(value.domain().name());
        self.bytes
            .extend_from_slice(&value.domain().version().to_be_bytes());
        self.bytes.extend_from_slice(value.digest());
    }

    fn text_inline(&mut self, value: &str) {
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value.as_bytes());
    }

    /// Finishes the encoding into a hash in its own domain.
    pub(crate) fn hash(self, domain: SchemaId) -> StateResult<ContentHash> {
        let mut hasher = Sha256::new();
        domain.feed_canonical_prefix(|part| hasher.update(part));
        hasher.update(&self.bytes);
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(ContentHash::new(domain, digest))
    }
}

/// The pairwise Merkle fold this crate uses for every root it computes.
///
/// Three places compute a root over an ordered list of leaves — the numerical lineage, the encoding
/// map, and a representation's block replica set — and all three were the same loop written out
/// three times, down to the unreachable arm and the error it returned. One rule, one definition:
/// the caller supplies its own node and empty schemas so the three roots stay in different domains
/// and cannot compare equal, and the fold itself exists once.
///
/// An odd node is carried up paired with itself, which is the standard fold and is stated here
/// rather than left to the reader of a `chunks(2)`.
pub(crate) fn merkle_fold(
    leaves: Vec<ContentHash>,
    node_label: &str,
    node_schema: SchemaId,
    empty_label: &str,
    empty_schema: SchemaId,
) -> StateResult<ContentHash> {
    if leaves.is_empty() {
        let mut writer = CanonicalWriter::new();
        writer.text(empty_label);
        return writer.hash(empty_schema);
    }
    let mut level = leaves;
    while level.len() > 1 {
        let mut next = Vec::with_capacity(level.len().div_ceil(2));
        for pair in level.chunks(2) {
            let mut writer = CanonicalWriter::new();
            writer.text(node_label);
            match pair {
                [left, right] => {
                    writer.digest(left);
                    writer.digest(right);
                }
                [only] => {
                    writer.digest(only);
                    writer.digest(only);
                }
                // `chunks(2)` over a non-empty slice yields one or two elements and nothing else,
                // so this is unreachable. It is a refusal rather than a panic because this crate
                // does not panic, and it names the fold rather than borrowing the lineage's name.
                _ => {
                    return Err(StateRefusal::MerkleFoldDefect {
                        fold: node_label.to_owned(),
                    });
                }
            }
            next.push(writer.hash(node_schema.clone())?);
        }
        level = next;
    }
    level
        .first()
        .cloned()
        .ok_or(StateRefusal::MerkleFoldDefect {
            fold: node_label.to_owned(),
        })
}
