// =============================================================================
// File: canonical.rs
// Description: One canonical encoder and its mirror decoder for everything this crate hashes.
// Example: writer.hash(schema("step-commit", 1)?)
// =============================================================================

use crate::error::{StepCommitRefusal, StepCommitResult, VariantSubject};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// A schema domain for a digest this crate produces.
pub(crate) fn schema(name: &str, version: u32) -> StepCommitResult<SchemaId> {
    SchemaId::new(name, version).map_err(Into::into)
}

/// Writes values into a canonical byte string.
///
/// Length-prefixed and typed: two different sequences of values cannot produce one byte string.
/// Every hash in this crate goes through it, and every hash covers the whole canonical body
/// including nested hashes, excluding only the body's own self-hash field.
///
/// It is public because [`crate::address::ContentAddressed`] is: a body that can be addressed has
/// to be able to describe itself, and the description is written here.
#[derive(Debug, Default)]
pub struct CanonicalWriter {
    bytes: Vec<u8>,
}

/// What a writer reserves when it opens: most bodies a step hashes (a label and a few words, a
/// key, a precondition) fit, so they are written without growing the buffer (TF-P02-123).
const OPENING_CAPACITY: usize = 256;

impl CanonicalWriter {
    pub fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(OPENING_CAPACITY),
        }
    }

    /// A writer that reserves `capacity` bytes, for a body whose size the caller knows.
    pub(crate) fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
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

    pub fn bytes(&mut self, value: &[u8]) {
        self.bytes.push(b'b');
        self.bytes
            .extend_from_slice(&(value.len() as u64).to_be_bytes());
        self.bytes.extend_from_slice(value);
    }

    /// The tag and length [`Self::bytes`] writes before a byte string of `length` bytes, for a
    /// caller that hands the bytes themselves to [`Self::hash_followed_by`].
    pub(crate) fn bytes_header(&mut self, length: usize) {
        self.bytes.push(b'b');
        self.bytes.extend_from_slice(&(length as u64).to_be_bytes());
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

    /// Opens a list of a declared length, so a shorter and a longer list cannot encode alike.
    pub fn list(&mut self, count: usize) {
        self.bytes.push(b'n');
        self.bytes.extend_from_slice(&(count as u64).to_be_bytes());
    }

    /// Finishes the encoding into a hash in its own domain.
    pub fn hash(self, domain: SchemaId) -> StepCommitResult<ContentHash> {
        self.hash_followed_by(domain, &[])
    }

    /// The hash of this encoding with `tail` appended, without copying `tail` into the buffer:
    /// the digest is exactly the one of writing `tail`'s bytes and then calling [`Self::hash`].
    /// For a body that is already encoded elsewhere (a journal record's checksum covers its body).
    pub(crate) fn hash_followed_by(
        self,
        domain: SchemaId,
        tail: &[u8],
    ) -> StepCommitResult<ContentHash> {
        let mut hasher = Sha256::new();
        domain.feed_canonical_prefix(|part| hasher.update(part));
        hasher.update(&self.bytes);
        hasher.update(tail);
        let digest: [u8; 32] = hasher.finalize().into();
        Ok(ContentHash::new(domain, digest))
    }

    /// The bytes, for the record encoder that writes them to a medium.
    pub fn into_bytes(self) -> Vec<u8> {
        self.bytes
    }
}

pub(crate) struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    pub(crate) fn take(&mut self, count: usize) -> StepCommitResult<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(StepCommitRefusal::RecordTruncated {
                needed: count,
                present: self.bytes.len(),
            })?;
        let slice =
            self.bytes
                .get(self.position..end)
                .ok_or(StepCommitRefusal::RecordTruncated {
                    needed: end,
                    present: self.bytes.len(),
                })?;
        self.position = end;
        Ok(slice)
    }

    pub(crate) fn u32(&mut self) -> StepCommitResult<u32> {
        let mut raw = [0_u8; 4];
        raw.copy_from_slice(self.take(4)?);
        Ok(u32::from_be_bytes(raw))
    }

    pub(crate) fn u64(&mut self) -> StepCommitResult<u64> {
        let mut raw = [0_u8; 8];
        raw.copy_from_slice(self.take(8)?);
        Ok(u64::from_be_bytes(raw))
    }
}

/// A reader over the canonical encoding, checking every tag.
///
/// The mirror of [`CanonicalWriter`], in the same module for the same reason: a decoder living
/// somewhere else is a second description of the encoding, and the two would drift silently.
pub(crate) struct CanonicalReader<'a> {
    inner: Reader<'a>,
}

impl<'a> CanonicalReader<'a> {
    pub(crate) const fn new(bytes: &'a [u8]) -> Self {
        Self {
            inner: Reader::new(bytes),
        }
    }

    pub(crate) fn tag(&mut self, expected: u8) -> StepCommitResult<()> {
        let found = self.inner.take(1)?;
        if found != [expected] {
            return Err(StepCommitRefusal::UnknownVariant {
                subject: VariantSubject::RecordKind,
                code: u32::from(found.first().copied().unwrap_or(0)),
            });
        }
        Ok(())
    }

    pub(crate) fn u32(&mut self) -> StepCommitResult<u32> {
        self.tag(b'i')?;
        self.inner.u32()
    }

    pub(crate) fn u64(&mut self) -> StepCommitResult<u64> {
        self.tag(b'l')?;
        self.inner.u64()
    }

    pub(crate) fn text(&mut self) -> StepCommitResult<String> {
        self.tag(b's')?;
        let length =
            usize::try_from(self.inner.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
                needed: usize::MAX,
                present: 0,
            })?;
        Ok(std::str::from_utf8(self.inner.take(length)?)
            .map_err(|_| StepCommitRefusal::ChecksumMismatch)?
            .to_owned())
    }

    /// A length-prefixed byte string, the mirror of [`CanonicalWriter::bytes`].
    pub(crate) fn bytes(&mut self) -> StepCommitResult<Vec<u8>> {
        self.tag(b'b')?;
        let length =
            usize::try_from(self.inner.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
                needed: usize::MAX,
                present: 0,
            })?;
        Ok(self.inner.take(length)?.to_vec())
    }

    pub(crate) fn list(&mut self) -> StepCommitResult<usize> {
        self.tag(b'n')?;
        usize::try_from(self.inner.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
            needed: usize::MAX,
            present: 0,
        })
    }

    pub(crate) fn digest(&mut self) -> StepCommitResult<ContentHash> {
        self.tag(b'h')?;
        let name_len =
            usize::try_from(self.inner.u64()?).map_err(|_| StepCommitRefusal::RecordTruncated {
                needed: usize::MAX,
                present: 0,
            })?;
        let name = std::str::from_utf8(self.inner.take(name_len)?)
            .map_err(|_| StepCommitRefusal::ChecksumMismatch)?
            .to_owned();
        let version = self.inner.u32()?;
        let mut digest = [0_u8; 32];
        digest.copy_from_slice(self.inner.take(32)?);
        Ok(ContentHash::new(
            tenta_core_types::SchemaId::new(&name, version)?,
            digest,
        ))
    }
}
