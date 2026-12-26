// =============================================================================
// File: hash.rs
// Description: Content-addressed identity with domain separation by type and schema version.
// Example: ContentHash::new(SchemaId::new("state-block-manifest", 3)?, digest)
// =============================================================================

use crate::canonical::is_canonical_segment;
use crate::error::{CoreError, CoreResult};
use std::fmt;

/// The type and schema version a hash was taken under.
///
/// The pair is what separates the domains. Bumping the schema version of a body changes every
/// hash of it, which is the point: a hash taken under an older canonicalization must not compare
/// equal to one taken under a newer one just because the bytes happened to agree.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SchemaId {
    name: String,
    version: u32,
}

impl SchemaId {
    /// Builds a schema identity, refusing a name outside the canonical charset.
    ///
    /// The charset is [`is_canonical_segment`]'s, shared with a capability segment: one rule about
    /// what a reproducible name looks like, one place to widen it if it ever has to be widened.
    pub fn new(name: &str, version: u32) -> CoreResult<Self> {
        if is_canonical_segment(name) {
            Ok(Self {
                name: name.to_owned(),
                version,
            })
        } else {
            Err(CoreError::MalformedSchemaName)
        }
    }

    /// The version of the digests a model file is admitted with, all over the same leaves (ADR-0035 amendment of 2026-12-25).
    pub const SOURCE_DIGEST_VERSION: u32 = 2;

    /// The schema `name` of what a source is admitted with: a GGUF file's, a pair's and a source tensor's digest in their one
    /// version, any other in its first.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn of_source(name: &str) -> CoreResult<Self> {
        let over_leaves = matches!(
            name,
            "gguf-artifact" | "gguf-set" | "tentaforge-model-source"
        );
        Self::new(
            name,
            if over_leaves {
                Self::SOURCE_DIGEST_VERSION
            } else {
                1
            },
        )
    }

    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    #[must_use]
    pub const fn version(&self) -> u32 {
        self.version
    }

    /// The bytes a producer feeds its hasher before the body.
    ///
    /// Domain separation has to happen inside the digest, not only in the type that carries it:
    /// two bodies of different schemas must not produce the same thirty-two bytes in the first
    /// place. The prefix is length-terminated by a byte that cannot occur in a canonical name, so
    /// no name and version can be re-read as another pair.
    #[must_use]
    pub fn canonical_prefix(&self) -> Vec<u8> {
        let mut prefix = Vec::with_capacity(self.name.len() + 23);
        self.feed_canonical_prefix(|part| prefix.extend_from_slice(part));
        prefix
    }

    /// The bytes of [`Self::canonical_prefix`], handed to `feed` in order and allocating nothing.
    ///
    /// For a producer that streams the prefix straight into its hasher (TF-P02-123: a decode step
    /// takes several dozen digests, and the prefix's two allocations were a measurable share of
    /// each). One rule: [`Self::canonical_prefix`] is written over this.
    pub fn feed_canonical_prefix(&self, mut feed: impl FnMut(&[u8])) {
        feed(b"tentaforge/");
        feed(self.name.as_bytes());
        feed(b"/");
        // The version in decimal without leading zeros, as `u32::to_string` spells it.
        // A `u32` has at most ten digits; they are written last digit first, from the end.
        let mut digits = [0_u8; 10];
        let mut written = 0_usize;
        let mut rest = self.version;
        for slot in digits.iter_mut().rev() {
            *slot = b'0' + (rest % 10) as u8;
            written += 1;
            rest /= 10;
            if rest == 0 {
                break;
            }
        }
        feed(digits.get(digits.len() - written..).unwrap_or_default());
        feed(&[0]);
    }
}

impl fmt::Display for SchemaId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}/v{}", self.name, self.version)
    }
}

/// A content hash together with the domain it was taken in.
///
/// This crate fixes the width and the separation, not the algorithm: what a signature or an AEAD
/// envelope needs on top of thirty-two bytes is decided where those live, and nothing here
/// forecloses it.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ContentHash {
    domain: SchemaId,
    digest: [u8; 32],
}

/// The stable identity of one authorization installation and its journal namespace.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct AuthorityDomainId(ContentHash);

impl AuthorityDomainId {
    pub const SCHEMA_NAME: &'static str = "authority-domain";
    pub const SCHEMA_VERSION: u32 = 1;

    pub fn new(hash: ContentHash) -> CoreResult<Self> {
        let expected = SchemaId::new(Self::SCHEMA_NAME, Self::SCHEMA_VERSION)?;
        if hash.domain() != &expected || hash.digest().iter().all(|byte| *byte == 0) {
            return Err(CoreError::HashDomainMismatch {
                expected,
                found: hash.domain().clone(),
            });
        }
        Ok(Self(hash))
    }

    #[must_use]
    pub const fn as_content_hash(&self) -> &ContentHash {
        &self.0
    }
}

impl ContentHash {
    #[must_use]
    pub const fn new(domain: SchemaId, digest: [u8; 32]) -> Self {
        Self { domain, digest }
    }

    #[must_use]
    pub const fn domain(&self) -> &SchemaId {
        &self.domain
    }

    #[must_use]
    pub const fn digest(&self) -> &[u8; 32] {
        &self.digest
    }

    /// Compares two hashes, refusing the comparison across domains.
    ///
    /// `PartialEq` answers `false` for two domains, which is correct and is what a map key needs.
    /// It is also the wrong answer to the question a caller is usually asking, because inequality
    /// across domains is not evidence about the content. Where the answer is going to be acted
    /// on, this is the comparison to use: the mismatch is the finding.
    pub fn try_equals(&self, other: &Self) -> CoreResult<bool> {
        if self.domain != other.domain {
            return Err(CoreError::HashDomainMismatch {
                expected: self.domain.clone(),
                found: other.domain.clone(),
            });
        }
        Ok(self.digest == other.digest)
    }
}

impl fmt::Display for ContentHash {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}:", self.domain)?;
        for byte in &self.digest {
            write!(formatter, "{byte:02x}")?;
        }
        Ok(())
    }
}
