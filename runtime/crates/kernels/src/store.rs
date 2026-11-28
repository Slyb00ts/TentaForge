// =============================================================================
// File: store.rs
// Description: Staged, checksummed, atomically published artifacts, and the refusal a corrupt one
//              gets before anything reads it.
// Example: store.publish(staged.seal(expected)?)?
// =============================================================================

//! An artifact becomes visible in one step or not at all. Writing goes into a [`StagedArtifact`]
//! that nothing can look up; sealing computes the checksum and compares it with what the manifest
//! declared; publishing installs an immutable value under the descriptor's cache key. A staging
//! that is dropped — a process that died mid-write, a compilation that failed — was never visible,
//! because there was no name under which to find it.
//!
//! The publication itself is the workspace's existing shape: a lock around an immutable map,
//! published by replacement, exactly as `tenta_memory::RepresentationSlot` publishes a
//! representation. What this is **not** is a durable store: nothing here survives the process, and
//! the crash-safe WAL, the fsync barriers and the on-disk manifest belong to `TF-P02-027`. The
//! atomicity proved here is atomicity against a concurrent reader, not against power loss.

use crate::canonical::CanonicalWriter;
use crate::codegen::{CodegenArtifactDescriptor, CodegenCacheKey};
use crate::error::{ArtifactRefusal, KernelRefusal, KernelResult};
use crate::trust::AdmittedArtifact;
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};
use tenta_core_types::ContentHash;

/// The checksum of an artifact payload, in its own hash domain.
pub fn payload_checksum(bytes: &[u8]) -> KernelResult<ContentHash> {
    let mut writer = CanonicalWriter::new();
    writer.bytes(bytes);
    Ok(writer.hash(crate::canonical::schema("kernel-artifact-payload", 1)?))
}

/// An artifact being written. Nothing can look this up.
#[derive(Clone, Debug)]
pub struct StagedArtifact {
    key: CodegenCacheKey,
    bytes: Vec<u8>,
}

impl StagedArtifact {
    #[must_use]
    pub const fn key(&self) -> &CodegenCacheKey {
        &self.key
    }

    /// Appends bytes. A partial write is a staging with fewer bytes, not a shorter artifact.
    pub fn write(&mut self, chunk: &[u8]) {
        self.bytes.extend_from_slice(chunk);
    }

    #[must_use]
    pub fn written(&self) -> usize {
        self.bytes.len()
    }

    /// Seals the staging against what the manifest declared.
    ///
    /// Both the length and the checksum are compared, and the length first: a truncated payload
    /// whose checksum happens to be checked against the wrong number of bytes is the case that
    /// motivates having two comparisons rather than one.
    pub fn seal(
        self,
        expected_bytes: u64,
        expected_checksum: &ContentHash,
    ) -> KernelResult<SealedArtifact> {
        let found = self.bytes.len() as u64;
        if found != expected_bytes {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::PayloadTruncated {
                    declared: expected_bytes,
                    found,
                },
            )));
        }
        let checksum = payload_checksum(&self.bytes)?;
        let equal = checksum
            .try_equals(expected_checksum)
            .map_err(KernelRefusal::Core)?;
        if !equal {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::PayloadChecksumMismatch,
            )));
        }
        Ok(SealedArtifact {
            key: self.key,
            bytes: self.bytes,
            checksum,
        })
    }
}

/// A staging that has been checked. The only thing a store will publish.
#[derive(Clone, Debug)]
pub struct SealedArtifact {
    key: CodegenCacheKey,
    bytes: Vec<u8>,
    checksum: ContentHash,
}

impl SealedArtifact {
    #[must_use]
    pub const fn key(&self) -> &CodegenCacheKey {
        &self.key
    }

    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }
}

/// A published artifact: immutable, complete, and named by its descriptor's cache key.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedArtifact {
    checksum: ContentHash,
    bytes: Vec<u8>,
}

impl PublishedArtifact {
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[must_use]
    pub const fn checksum(&self) -> &ContentHash {
        &self.checksum
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Every artifact this process has published.
#[derive(Debug, Default)]
pub struct ArtifactStore {
    published: RwLock<BTreeMap<CodegenCacheKey, Arc<PublishedArtifact>>>,
}

impl ArtifactStore {
    #[must_use]
    pub fn new() -> Self {
        Self {
            published: RwLock::new(BTreeMap::new()),
        }
    }

    /// Opens a staging for a descriptor.
    pub fn stage(&self, descriptor: &CodegenArtifactDescriptor) -> KernelResult<StagedArtifact> {
        Ok(StagedArtifact {
            key: descriptor.cache_key()?,
            bytes: Vec::new(),
        })
    }

    /// Publishes a sealed artifact.
    ///
    /// Refuses if something is already published under the key. A store that overwrote would let
    /// two compilations of the same descriptor disagree, and the second would win silently.
    pub fn publish(&self, sealed: SealedArtifact) -> KernelResult<()> {
        let Ok(mut published) = self.published.write() else {
            return Err(KernelRefusal::ArtifactNotPublished);
        };
        if published.contains_key(&sealed.key) {
            return Err(KernelRefusal::ArtifactAlreadyPublished);
        }
        published.insert(
            sealed.key,
            Arc::new(PublishedArtifact {
                checksum: sealed.checksum,
                bytes: sealed.bytes,
            }),
        );
        Ok(())
    }

    /// Reads a published artifact and re-checks it against the manifest that admitted it.
    ///
    /// The checksum is compared again here rather than trusted from publication time, because this
    /// is also the path a *received* artifact takes: chapter 13 says the receiver always verifies,
    /// and a receiver that verified only on the way in is a receiver that verified once.
    pub fn load(
        &self,
        key: &CodegenCacheKey,
        admitted: &AdmittedArtifact,
    ) -> KernelResult<Arc<PublishedArtifact>> {
        let Ok(published) = self.published.read() else {
            return Err(KernelRefusal::ArtifactNotPublished);
        };
        let artifact = published
            .get(key)
            .cloned()
            .ok_or(KernelRefusal::ArtifactNotPublished)?;
        let body = admitted.manifest().body();
        if artifact.bytes.len() as u64 != body.artifact_byte_length {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::PayloadTruncated {
                    declared: body.artifact_byte_length,
                    found: artifact.bytes.len() as u64,
                },
            )));
        }
        let recomputed = payload_checksum(&artifact.bytes)?;
        let equal = recomputed
            .try_equals(&body.artifact_content_hash)
            .map_err(KernelRefusal::Core)?;
        if !equal {
            return Err(KernelRefusal::UnsupportedArtifact(Box::new(
                ArtifactRefusal::PayloadChecksumMismatch,
            )));
        }
        Ok(artifact)
    }

    /// Whether anything is published under this key. Never true for a staging.
    #[must_use]
    pub fn contains(&self, key: &CodegenCacheKey) -> bool {
        self.published
            .read()
            .is_ok_and(|published| published.contains_key(key))
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.published.read().map(|map| map.len()).unwrap_or(0)
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
