// =============================================================================
// File: entry.rs
// Description: A cache entry on a medium: schema version, class, key, body, checksum, published
//              atomically.
// Example: EntryStore::default().publish(&mut store, "prefix/1", &entry)?
// =============================================================================

//! An entry that is half written is worse than an entry that is missing, because the missing one is
//! recomputed and the half one is used. Two things stop that here.
//!
//! **The name is installed atomically.** The body goes to a temporary name, a barrier says it
//! reached the medium, and only then does the entry's own name become the new body. A restart at
//! any point sees the previous entry or the new one, whole. The store this goes through is
//! `tenta-state`'s [`BlockStore`], the same boundary the persistent tier uses, so this crate did not
//! invent a second idea of what durable means.
//!
//! **A body that does not check out is refused, not used.** Decoding checks the magic, the schema
//! version, the class, every length against what is actually there, and finally the checksum over
//! the whole record. Nothing is read out of a buffer before its length has been proved to be there,
//! and there is no `unwrap` on anything that came off the medium.

use crate::canonical::{CanonicalWriter, schema};
use crate::class::CacheClass;
use crate::error::{CacheRefusal, CacheResult};
use crate::key::CacheKey;
use tenta_core_types::ContentHash;
use tenta_state::tiering::persistent::BlockStore;

/// The version of the entry format. An entry written under another one is refused.
pub const CACHE_ENTRY_SCHEMA_VERSION: u32 = 1;

/// The first bytes of every entry, so a file that is not one is refused as one rather than decoded
/// as a very strange one.
const ENTRY_MAGIC: &[u8; 8] = b"TFCACHE\x01";

/// One entry: which class, under which key, holding which bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheEntry {
    class: CacheClass,
    key: ContentHash,
    body: Vec<u8>,
}

impl CacheEntry {
    /// Builds an entry for a key. The class comes from the key, so the two cannot disagree.
    #[must_use]
    pub fn new(key: &CacheKey, body: Vec<u8>) -> Self {
        Self {
            class: key.class(),
            key: key.digest().clone(),
            body,
        }
    }

    #[must_use]
    pub const fn class(&self) -> CacheClass {
        self.class
    }

    #[must_use]
    pub const fn key(&self) -> &ContentHash {
        &self.key
    }

    #[must_use]
    pub fn body(&self) -> &[u8] {
        &self.body
    }

    /// Whether this entry is the one that key names.
    ///
    /// The digest is a bucket and never a proof, so a caller that found an entry compares what it
    /// found against what it asked for before using it.
    pub fn answers(&self, key: &CacheKey) -> CacheResult<bool> {
        if self.class != key.class() {
            return Ok(false);
        }
        self.key
            .try_equals(key.digest())
            .map_err(CacheRefusal::from)
    }

    fn checksum(&self, schema_version: u32) -> CacheResult<ContentHash> {
        let mut writer = CanonicalWriter::new();
        writer.text("cache-entry");
        writer.u32(schema_version);
        writer.u32(self.class.code());
        writer.digest(&self.key);
        writer.bytes(&self.body);
        writer.hash(schema("cache-entry-checksum", 1)?)
    }
}

/// Reads and writes entries on a [`BlockStore`].
#[derive(Clone, Copy, Debug)]
pub struct EntryStore {
    schema_version: u32,
}

impl Default for EntryStore {
    fn default() -> Self {
        Self {
            schema_version: CACHE_ENTRY_SCHEMA_VERSION,
        }
    }
}

impl EntryStore {
    /// A store that reads and writes a particular schema version. For the test that proves an entry
    /// of another version is refused rather than reinterpreted.
    #[must_use]
    pub const fn with_schema(schema_version: u32) -> Self {
        Self { schema_version }
    }

    #[must_use]
    pub const fn schema_version(self) -> u32 {
        self.schema_version
    }

    /// Writes an entry so that a restart sees all of it or none of it.
    ///
    /// Four operations and the order is the contract: body under a temporary name, barrier, atomic
    /// install, barrier. The temporary name is removed last, because removing it earlier would
    /// leave a window where neither name holds the body.
    pub fn publish<S: BlockStore>(
        self,
        store: &mut S,
        name: &str,
        entry: &CacheEntry,
    ) -> CacheResult<()> {
        let bytes = self.encode(entry)?;
        let staging = format!("{name}.next");
        store.write(&staging, &bytes).map_err(CacheRefusal::from)?;
        store.barrier().map_err(CacheRefusal::from)?;
        store.publish(name, &bytes).map_err(CacheRefusal::from)?;
        store.barrier().map_err(CacheRefusal::from)?;
        store.remove(&staging).map_err(CacheRefusal::from)?;
        Ok(())
    }

    /// Reads an entry back.
    ///
    /// `None` means nothing is there, which after an interrupted first publication is the correct
    /// answer. A body that is there and does not check out is an error and never a `None`: silently
    /// treating a corrupt entry as a miss hides the corruption and recomputes forever.
    pub fn load<S: BlockStore>(self, store: &S, name: &str) -> CacheResult<Option<CacheEntry>> {
        let Some(bytes) = store.read(name).map_err(CacheRefusal::from)? else {
            return Ok(None);
        };
        self.decode(&bytes).map(Some)
    }

    /// The wire form: magic, schema version, class, key, body, checksum.
    pub fn encode(self, entry: &CacheEntry) -> CacheResult<Vec<u8>> {
        let checksum = entry.checksum(self.schema_version)?;
        let domain = entry.key.domain().name();
        let mut bytes = Vec::new();
        bytes.extend_from_slice(ENTRY_MAGIC);
        bytes.extend_from_slice(&self.schema_version.to_be_bytes());
        bytes.extend_from_slice(&entry.class.code().to_be_bytes());
        bytes.extend_from_slice(&(domain.len() as u32).to_be_bytes());
        bytes.extend_from_slice(domain.as_bytes());
        bytes.extend_from_slice(&entry.key.domain().version().to_be_bytes());
        bytes.extend_from_slice(entry.key.digest());
        bytes.extend_from_slice(&(entry.body.len() as u64).to_be_bytes());
        bytes.extend_from_slice(&entry.body);
        bytes.extend_from_slice(checksum.digest());
        Ok(bytes)
    }

    /// Decodes an entry, checking every length before it is used.
    pub fn decode(self, bytes: &[u8]) -> CacheResult<CacheEntry> {
        let mut reader = Reader::new(bytes);
        let magic = reader.take(ENTRY_MAGIC.len())?;
        if magic != ENTRY_MAGIC {
            return Err(CacheRefusal::EntryChecksumMismatch);
        }
        let schema_version = reader.u32()?;
        if schema_version != self.schema_version {
            return Err(CacheRefusal::EntrySchemaMismatch {
                expected: self.schema_version,
                observed: schema_version,
            });
        }
        let class_code = reader.u32()?;
        let class = CacheClass::from_code(class_code)
            .ok_or(CacheRefusal::UnknownEntryClass { code: class_code })?;
        let domain_len = reader.u32()? as usize;
        let domain_bytes = reader.take(domain_len)?;
        let domain = std::str::from_utf8(domain_bytes)
            .map_err(|_| CacheRefusal::EntryChecksumMismatch)?
            .to_owned();
        let domain_version = reader.u32()?;
        let digest_bytes = reader.take(32)?;
        let mut digest = [0u8; 32];
        digest.copy_from_slice(digest_bytes);
        let key = ContentHash::new(
            tenta_core_types::SchemaId::new(&domain, domain_version).map_err(CacheRefusal::from)?,
            digest,
        );
        let body_len =
            usize::try_from(reader.u64()?).map_err(|_| CacheRefusal::EntryTruncated {
                needed: usize::MAX,
                present: bytes.len(),
            })?;
        let body = reader.take(body_len)?.to_vec();
        let stored = reader.take(32)?;
        if !reader.is_finished() {
            return Err(CacheRefusal::EntryTruncated {
                needed: reader.position,
                present: bytes.len(),
            });
        }
        let entry = CacheEntry { class, key, body };
        // The checksum is checked last, over everything that was decoded. A record that survives
        // every length check and fails here is a record whose bytes changed on the medium.
        if entry.checksum(self.schema_version)?.digest() != stored {
            return Err(CacheRefusal::EntryChecksumMismatch);
        }
        Ok(entry)
    }
}

/// A bounds-checked reader. Every `take` proves the bytes are there before handing them over.
struct Reader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    fn take(&mut self, count: usize) -> CacheResult<&'a [u8]> {
        let end = self
            .position
            .checked_add(count)
            .ok_or(CacheRefusal::EntryTruncated {
                needed: count,
                present: self.bytes.len(),
            })?;
        let slice = self
            .bytes
            .get(self.position..end)
            .ok_or(CacheRefusal::EntryTruncated {
                needed: end,
                present: self.bytes.len(),
            })?;
        self.position = end;
        Ok(slice)
    }

    fn u32(&mut self) -> CacheResult<u32> {
        let bytes = self.take(4)?;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(bytes);
        Ok(u32::from_be_bytes(raw))
    }

    fn u64(&mut self) -> CacheResult<u64> {
        let bytes = self.take(8)?;
        let mut raw = [0u8; 8];
        raw.copy_from_slice(bytes);
        Ok(u64::from_be_bytes(raw))
    }

    const fn is_finished(&self) -> bool {
        self.position == self.bytes.len()
    }
}
