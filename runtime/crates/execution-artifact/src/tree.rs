// =============================================================================
// File: tree.rs
// Description: ADR-0035 chunk-tree hashes: fixed 1 MiB leaves under the chunk schema, and the
//              tensor, span and write nodes built over them.
// Example: let leaves = chunk_leaves_parallel(bytes, 8); let node = tensor_tree_hash(len, &leaves)?;
// =============================================================================

//! **Why a tree.** A manifest used to carry one sequential SHA-256 over every destination byte of a
//! span. That digest cannot be computed in parallel, cannot be checked before the last byte of the
//! span has arrived, and a mismatch names nothing smaller than the whole span. ADR-0035 replaces it
//! with a one-level list: every tensor's destination bytes are cut every [`TREE_CHUNK_BYTES`] from
//! the tensor's own first byte, each piece is hashed on its own (a *leaf*, the plain SHA-256 of the
//! exact bytes, which is the existing `tentaforge-model-chunk`/1 digest), and the tensor's hash is a
//! domain-separated SHA-256 over the ordered leaves. The manifest carries the leaves, so a receiver
//! checks each write against them as it arrives and refuses one by name.
//!
//! **The transcripts, byte for byte** (all integers little-endian, as in the manifest body):
//!
//! ```text
//! leaf(i)          = SHA-256(bytes[i*L .. min((i+1)*L, len)])                 L = 1 MiB
//! tensor/2 digest  = SHA-256("tentaforge-model-tensor/2\0" || len:u64 || L:u64 || n:u64 || leaf*)
//! chunk/2 digest   = SHA-256("tentaforge-model-chunk/2\0"  || len:u64 || L:u64 || n:u64 || leaf*)
//! span/2 digest    = SHA-256("tentaforge-model-span/2\0" || ordinal:u32 || length:u64 || n:u64 ||
//!                            (offset:u64 || length:u64 || HashRepr)* in offset order)
//! ```
//!
//! `n` is always `ceil(len / L)`. A span's extents are its tensors and its sections; bytes of the
//! span that no extent covers are zero by ADR-0012's gap rule, so the span node binds them without a
//! pass over them.

use crate::{ExecutionArtifactResult, refusal};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// The fixed leaf width. Part of manifest version 2; a different width is a different version.
pub const TREE_CHUNK_BYTES: u64 = 1024 * 1024;

/// The most leaves one tensor may carry: the 64 GiB arena ceiling cut into leaves.
pub const MAX_TENSOR_CHUNKS: usize = (crate::MAX_ARENA_BYTES / TREE_CHUNK_BYTES) as usize;

/// One leaf digest.
pub type ChunkDigest = [u8; 32];

pub(crate) const TENSOR_TREE_DOMAIN: &[u8] = b"tentaforge-model-tensor/2\0";
pub(crate) const SPAN_TREE_DOMAIN: &[u8] = b"tentaforge-model-span/2\0";
const WRITE_TREE_DOMAIN: &[u8] = b"tentaforge-model-chunk/2\0";

/// How many leaves `length` bytes are cut into.
///
/// # Errors
/// Refuses a length whose leaf count does not fit this host.
pub fn chunk_count(length: u64) -> ExecutionArtifactResult<usize> {
    usize::try_from(length.div_ceil(TREE_CHUNK_BYTES))
        .map_err(|_| refusal("chunk count does not fit this host"))
}

/// The leaves of `bytes`, cut from its first byte, hashed on this thread.
#[must_use]
pub fn chunk_leaves(bytes: &[u8]) -> Vec<ChunkDigest> {
    bytes
        .chunks(TREE_CHUNK_BYTES as usize)
        .map(|leaf| Sha256::digest(leaf).into())
        .collect()
}

/// The most threads that hash leaves at once: a 16 MiB write is 16 leaves.
const MAX_LEAF_THREADS: usize = 16;

/// How many threads of this host hash leaves at once.
#[must_use]
pub fn leaf_threads() -> usize {
    std::thread::available_parallelism()
        .map_or(4, std::num::NonZeroUsize::get)
        .min(MAX_LEAF_THREADS)
}

/// The leaves of `bytes`, hashed on up to `threads` scoped threads. The answer is the same as
/// [`chunk_leaves`]; only the wall time differs.
#[must_use]
pub fn chunk_leaves_parallel(bytes: &[u8], threads: usize) -> Vec<ChunkDigest> {
    let leaf = TREE_CHUNK_BYTES as usize;
    let count = bytes.len().div_ceil(leaf);
    let threads = threads.clamp(1, count.max(1));
    if threads == 1 {
        return chunk_leaves(bytes);
    }
    let mut digests = vec![[0_u8; 32]; count];
    let per_thread = count.div_ceil(threads);
    std::thread::scope(|scope| {
        for (group, targets) in digests.chunks_mut(per_thread).enumerate() {
            let start = group * per_thread * leaf;
            let end = (start + targets.len() * leaf).min(bytes.len());
            let source = bytes.get(start..end).unwrap_or_default();
            scope.spawn(move || {
                for (target, piece) in targets.iter_mut().zip(source.chunks(leaf)) {
                    *target = Sha256::digest(piece).into();
                }
            });
        }
    });
    digests
}

fn node(domain: &[u8], length: u64, leaves: &[ChunkDigest]) -> ExecutionArtifactResult<[u8; 32]> {
    if chunk_count(length)? != leaves.len() {
        return Err(refusal("chunk count does not match the length"));
    }
    let mut hasher = Sha256::new();
    hasher.update(domain);
    hasher.update(length.to_le_bytes());
    hasher.update(TREE_CHUNK_BYTES.to_le_bytes());
    hasher.update((leaves.len() as u64).to_le_bytes());
    for leaf in leaves {
        hasher.update(leaf);
    }
    Ok(hasher.finalize().into())
}

/// The `tentaforge-model-tensor`/2 hash of a tensor whose destination bytes have these leaves.
///
/// # Errors
/// Refuses a leaf list whose count is not `ceil(length / TREE_CHUNK_BYTES)`.
pub fn tensor_tree_hash(
    length: u64,
    leaves: &[ChunkDigest],
) -> ExecutionArtifactResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new("tentaforge-model-tensor", 2).map_err(|_| refusal("tensor schema"))?,
        node(TENSOR_TREE_DOMAIN, length, leaves)?,
    ))
}

/// The `tentaforge-model-chunk`/2 hash a weights write carries: the node over the leaves of the
/// write's own bytes, cut from the write's first byte.
///
/// # Errors
/// Refuses a leaf list whose count is not `ceil(length / TREE_CHUNK_BYTES)`.
pub fn write_tree_hash(
    length: u64,
    leaves: &[ChunkDigest],
) -> ExecutionArtifactResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new("tentaforge-model-chunk", 2).map_err(|_| refusal("chunk schema"))?,
        node(WRITE_TREE_DOMAIN, length, leaves)?,
    ))
}

/// Why a weights write was refused by a [`LeafLedger`] (TF-P02-080 S3 contract 6.3). A refused
/// write changes nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeafRefusal {
    /// The range is empty or does not lie inside the span.
    OutsideSpan,
    /// The range does not start on a tensor's leaf boundary, or does not end on a leaf boundary
    /// or at that tensor's end (including a range that runs into a second tensor or padding).
    NotOnLeaves,
    /// A leaf in the range is already verified: a leaf is written once.
    AlreadyWritten,
    /// The write's `tentaforge-model-chunk`/2 hash is not the node over its own bytes.
    ChunkHash,
    /// A leaf of the bytes differs from the manifest's leaf at that position.
    LeafMismatch,
}

/// Where a located write lands: the tensor, its first leaf and the number of leaves.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LeafRange {
    pub tensor: usize,
    pub first_leaf: usize,
    pub leaves: usize,
    /// The write's offset from the tensor's first byte.
    pub tensor_offset: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct LedgerTensor {
    offset: u64,
    length: u64,
    leaves: Vec<ChunkDigest>,
    verified: Vec<bool>,
}

/// **The shared weight-write verifier** (TF-P02-080 S3, decision S3-2): which manifest leaves of
/// one weights span have been written and verified.
///
/// It lives beside the leaf and node rules it checks against: the crate that defines what a leaf
/// is also defines how a written leaf is recognised. It is a plain data structure with no I/O, so
/// the codec crate stays a codec (ADR-0017). Every backend that loads a span checks writes the
/// same way through it: a write starts on a tensor's leaf boundary, ends on a leaf boundary or at
/// the tensor's end, carries the node over its own bytes, and its leaves equal the manifest's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LeafLedger {
    span_length: u64,
    tensors: Vec<LedgerTensor>,
}

impl LeafLedger {
    /// A ledger over the tensors of span `span` in a decoded manifest, every leaf unverified.
    ///
    /// # Errors
    /// Refuses a tensor whose leaf count does not match its length, or that does not lie inside
    /// the span, or tensors that overlap or are out of order.
    pub fn of_span(
        manifest: &crate::ExecutionManifest,
        span: u32,
    ) -> ExecutionArtifactResult<Self> {
        let span_length = manifest
            .spans
            .iter()
            .find(|s| s.ordinal == span)
            .map_or(0, |s| s.length);
        let tensors: Vec<(u64, u64, Vec<ChunkDigest>)> = manifest
            .tensors
            .iter()
            .filter(|t| t.span == span)
            .map(|t| (t.offset, t.length, t.chunks.clone()))
            .collect();
        Self::from_tensors(span_length, &tensors)
    }

    /// A ledger over `(offset, length, leaves)` tensors of a span of `span_length` bytes.
    ///
    /// # Errors
    /// As [`Self::of_span`].
    pub fn from_tensors(
        span_length: u64,
        tensors: &[(u64, u64, Vec<ChunkDigest>)],
    ) -> ExecutionArtifactResult<Self> {
        let mut out = Vec::with_capacity(tensors.len());
        let mut end = 0_u64;
        for (offset, length, leaves) in tensors {
            let tensor_end = offset
                .checked_add(*length)
                .ok_or_else(|| refusal("tensor end overflows"))?;
            if *offset < end || tensor_end > span_length || *length == 0 {
                return Err(refusal("tensor outside its span, empty or out of order"));
            }
            if chunk_count(*length)? != leaves.len() {
                return Err(refusal("chunk count does not match the length"));
            }
            end = tensor_end;
            out.push(LedgerTensor {
                offset: *offset,
                length: *length,
                leaves: leaves.clone(),
                verified: vec![false; leaves.len()],
            });
        }
        Ok(Self {
            span_length,
            tensors: out,
        })
    }

    /// The span's length in bytes.
    #[must_use]
    pub const fn span_length(&self) -> u64 {
        self.span_length
    }

    /// Where a write of `length` bytes at `span_offset` lands.
    ///
    /// # Errors
    /// [`LeafRefusal::OutsideSpan`] or [`LeafRefusal::NotOnLeaves`].
    pub fn locate(&self, span_offset: u64, length: u64) -> Result<LeafRange, LeafRefusal> {
        let end = span_offset
            .checked_add(length)
            .ok_or(LeafRefusal::OutsideSpan)?;
        if length == 0 || end > self.span_length {
            return Err(LeafRefusal::OutsideSpan);
        }
        let (index, tensor) = self
            .tensors
            .iter()
            .enumerate()
            .find(|(_, t)| t.offset <= span_offset && span_offset < t.offset + t.length)
            .ok_or(LeafRefusal::NotOnLeaves)?;
        let tensor_offset = span_offset - tensor.offset;
        if !tensor_offset.is_multiple_of(TREE_CHUNK_BYTES) {
            return Err(LeafRefusal::NotOnLeaves);
        }
        let tensor_end = tensor_offset + length;
        if tensor_end > tensor.length
            || (tensor_end != tensor.length && !tensor_end.is_multiple_of(TREE_CHUNK_BYTES))
        {
            return Err(LeafRefusal::NotOnLeaves);
        }
        let first_leaf = usize::try_from(tensor_offset / TREE_CHUNK_BYTES)
            .map_err(|_| LeafRefusal::OutsideSpan)?;
        let leaves = usize::try_from(length.div_ceil(TREE_CHUNK_BYTES))
            .map_err(|_| LeafRefusal::OutsideSpan)?;
        Ok(LeafRange {
            tensor: index,
            first_leaf,
            leaves,
            tensor_offset,
        })
    }

    /// Checks a located write's bytes and hash without recording anything.
    ///
    /// # Errors
    /// [`LeafRefusal::AlreadyWritten`], [`LeafRefusal::ChunkHash`] or [`LeafRefusal::LeafMismatch`],
    /// in that order.
    pub fn verify(
        &self,
        range: LeafRange,
        bytes: &[u8],
        chunk_hash: &ContentHash,
    ) -> Result<(), LeafRefusal> {
        self.verify_payload(range, bytes, chunk_hash, false)
    }

    /// Check an ABI constants write against its flat chunk hash and the
    /// tensor leaves. The range must come from this ledger's locate call.
    ///
    /// # Errors
    /// Refuses duplicate writes, malformed ranges and either hash mismatch.
    pub fn verify_flat(
        &self,
        range: LeafRange,
        bytes: &[u8],
        hash: &ContentHash,
    ) -> Result<(), LeafRefusal> {
        self.verify_payload(range, bytes, hash, true)
    }

    fn verify_payload(
        &self,
        range: LeafRange,
        bytes: &[u8],
        chunk_hash: &ContentHash,
        flat: bool,
    ) -> Result<(), LeafRefusal> {
        let tensor = self
            .tensors
            .get(range.tensor)
            .ok_or(LeafRefusal::OutsideSpan)?;
        let last = range
            .first_leaf
            .checked_add(range.leaves)
            .ok_or(LeafRefusal::OutsideSpan)?;
        if range.leaves == 0
            || range.tensor_offset / TREE_CHUNK_BYTES != range.first_leaf as u64
            || !range.tensor_offset.is_multiple_of(TREE_CHUNK_BYTES)
            || tensor
                .length
                .checked_sub(range.tensor_offset)
                .map(|remaining| {
                    remaining.min((range.leaves as u64).saturating_mul(TREE_CHUNK_BYTES))
                })
                != Some(bytes.len() as u64)
        {
            return Err(LeafRefusal::OutsideSpan);
        }
        let marks = tensor
            .verified
            .get(range.first_leaf..last)
            .ok_or(LeafRefusal::OutsideSpan)?;
        if marks.iter().any(|done| *done) {
            return Err(LeafRefusal::AlreadyWritten);
        }
        let leaves = chunk_leaves_parallel(bytes, leaf_threads());
        if leaves.len() != range.leaves {
            return Err(LeafRefusal::OutsideSpan);
        }
        let node = if flat {
            crate::chunk_hash(bytes)
        } else {
            write_tree_hash(bytes.len() as u64, &leaves)
        }
        .map_err(|_| LeafRefusal::ChunkHash)?;
        if node != *chunk_hash {
            return Err(LeafRefusal::ChunkHash);
        }
        let expected = tensor
            .leaves
            .get(range.first_leaf..last)
            .ok_or(LeafRefusal::OutsideSpan)?;
        if expected != leaves.as_slice() {
            return Err(LeafRefusal::LeafMismatch);
        }
        Ok(())
    }

    /// Records a verified write's leaves.
    pub fn mark(&mut self, range: LeafRange) {
        if let Some(tensor) = self.tensors.get_mut(range.tensor) {
            for mark in tensor
                .verified
                .iter_mut()
                .skip(range.first_leaf)
                .take(range.leaves)
            {
                *mark = true;
            }
        }
    }

    /// The first unverified leaf, as `(tensor, leaf)`, or `None` when the span is complete.
    #[must_use]
    pub fn first_unverified(&self) -> Option<(usize, usize)> {
        self.tensors.iter().enumerate().find_map(|(index, tensor)| {
            tensor
                .verified
                .iter()
                .position(|done| !done)
                .map(|leaf| (index, leaf))
        })
    }

    /// Whether every leaf of the span has been verified.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.first_unverified().is_none()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ledger_case() -> (LeafLedger, Vec<u8>, Vec<u8>) {
        let a = pattern(3 * TREE_CHUNK_BYTES as usize / 2);
        let b = pattern(100);
        let offset_b = (a.len() as u64).div_ceil(64) * 64;
        let span = (offset_b + b.len() as u64).div_ceil(64) * 64;
        let ledger = LeafLedger::from_tensors(
            span,
            &[
                (0, a.len() as u64, chunk_leaves(&a)),
                (offset_b, b.len() as u64, chunk_leaves(&b)),
            ],
        )
        .expect("ledger");
        (ledger, a, b)
    }

    #[test]
    fn constants_check_both_the_flat_transport_and_all_destination_leaves() {
        let (mut ledger, a, _) = ledger_case();
        let range = ledger.locate(0, a.len() as u64).unwrap();
        let hash = crate::chunk_hash(&a).unwrap();
        assert_eq!(
            ledger.verify_flat(range, &a, &node_of(&a)),
            Err(LeafRefusal::ChunkHash)
        );
        let mut bad = a.clone();
        bad[TREE_CHUNK_BYTES as usize] ^= 1;
        assert_eq!(
            ledger.verify_flat(range, &bad, &crate::chunk_hash(&bad).unwrap()),
            Err(LeafRefusal::LeafMismatch)
        );
        assert_eq!(
            ledger.verify_flat(
                LeafRange {
                    first_leaf: usize::MAX,
                    ..range
                },
                &a,
                &hash
            ),
            Err(LeafRefusal::OutsideSpan)
        );
        assert_eq!(
            ledger.verify_flat(range, &a[1..], &hash),
            Err(LeafRefusal::OutsideSpan)
        );
        assert!(ledger.verify_flat(range, &a, &hash).is_ok());
        ledger.mark(range);
        assert_eq!(
            ledger.verify_flat(range, &a, &hash),
            Err(LeafRefusal::AlreadyWritten)
        );
    }

    fn node_of(bytes: &[u8]) -> ContentHash {
        write_tree_hash(bytes.len() as u64, &chunk_leaves(bytes)).expect("node")
    }

    #[test]
    fn the_leaf_ledger_accepts_whole_and_leaf_aligned_writes_once() {
        let (mut ledger, a, b) = ledger_case();
        let leaf = TREE_CHUNK_BYTES as usize;
        let first = ledger.locate(0, leaf as u64).expect("first leaf");
        ledger
            .verify(first, &a[..leaf], &node_of(&a[..leaf]))
            .expect("verifies");
        ledger.mark(first);
        assert_eq!(ledger.first_unverified(), Some((0, 1)));
        let rest = ledger
            .locate(leaf as u64, (a.len() - leaf) as u64)
            .expect("tail");
        assert_eq!(
            ledger.verify(rest, &a[leaf..], &node_of(&a[..leaf])),
            Err(LeafRefusal::ChunkHash)
        );
        ledger
            .verify(rest, &a[leaf..], &node_of(&a[leaf..]))
            .expect("tail verifies");
        ledger.mark(rest);
        assert_eq!(
            ledger.verify(rest, &a[leaf..], &node_of(&a[leaf..])),
            Err(LeafRefusal::AlreadyWritten)
        );
        let offset_b = (a.len() as u64).div_ceil(64) * 64;
        let whole_b = ledger.locate(offset_b, b.len() as u64).expect("b");
        let mut wrong = b.clone();
        wrong[0] ^= 1;
        assert_eq!(
            ledger.verify(whole_b, &wrong, &node_of(&wrong)),
            Err(LeafRefusal::LeafMismatch)
        );
        assert!(!ledger.is_complete());
        ledger
            .verify(whole_b, &b, &node_of(&b))
            .expect("b verifies");
        ledger.mark(whole_b);
        assert!(ledger.is_complete());
    }

    #[test]
    fn the_leaf_ledger_refuses_ranges_off_the_leaves() {
        let (ledger, a, _) = ledger_case();
        let leaf = TREE_CHUNK_BYTES;
        assert_eq!(ledger.locate(0, 0), Err(LeafRefusal::OutsideSpan));
        assert_eq!(
            ledger.locate(ledger.span_length(), 1),
            Err(LeafRefusal::OutsideSpan)
        );
        assert_eq!(ledger.locate(u64::MAX, 2), Err(LeafRefusal::OutsideSpan));
        assert_eq!(ledger.locate(1, leaf - 1), Err(LeafRefusal::NotOnLeaves));
        assert_eq!(ledger.locate(0, leaf - 1), Err(LeafRefusal::NotOnLeaves));
        // A range from the first tensor into the padding and the second tensor.
        assert_eq!(
            ledger.locate(leaf, ledger.span_length() - leaf),
            Err(LeafRefusal::NotOnLeaves)
        );
        // A range starting in the padding between the tensors.
        assert_eq!(
            ledger.locate(a.len() as u64, 1),
            Err(LeafRefusal::NotOnLeaves)
        );
    }

    fn pattern(length: usize) -> Vec<u8> {
        (0..length).map(|index| (index * 7 % 251) as u8).collect()
    }

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// Known answers computed by `evidence/TF-P02-029/raw/manifest-chunk-tree-2026-09-22/kat.py`
    /// with Python's `hashlib`, independently of this module.
    #[test]
    fn tree_hashes_match_the_independent_known_answers() {
        let bytes = pattern(2 * 1024 * 1024 + 512 * 1024);
        let leaves = chunk_leaves(&bytes);
        assert_eq!(leaves.len(), 3);
        assert_eq!(
            hex(&leaves[2]),
            "e58f232f4498c1473a028f7384ec79da65c6a377581a2de4fa65b7dbbf25bd95"
        );
        let tensor = tensor_tree_hash(bytes.len() as u64, &leaves).expect("tensor node");
        assert_eq!(tensor.domain().name(), "tentaforge-model-tensor");
        assert_eq!(tensor.domain().version(), 2);
        assert_eq!(
            hex(tensor.digest()),
            "ada191f11355394e0a65b4e4d8d80b7bf56e48e248e04445c3ae185d5f084817"
        );
        let write = write_tree_hash(bytes.len() as u64, &leaves).expect("write node");
        assert_eq!(
            hex(write.digest()),
            "3a622ac6a6bb46e0a088efbd53edcccfc6b33cf27c7303de014575c7343d0f54"
        );
    }

    #[test]
    fn parallel_leaves_equal_sequential_leaves() {
        for length in [1, 1024 * 1024, 1024 * 1024 + 1, 5 * 1024 * 1024 + 3] {
            let bytes = pattern(length);
            for threads in [1, 2, 3, 16] {
                assert_eq!(chunk_leaves_parallel(&bytes, threads), chunk_leaves(&bytes));
            }
        }
        assert!(chunk_leaves_parallel(&[], 4).is_empty());
    }

    #[test]
    fn a_leaf_count_that_disagrees_with_the_length_is_refused() {
        let leaves = chunk_leaves(&pattern(1024 * 1024 + 1));
        assert!(tensor_tree_hash(1024 * 1024, &leaves).is_err());
        assert!(tensor_tree_hash(3 * 1024 * 1024, &leaves).is_err());
        assert!(write_tree_hash(1024 * 1024 + 1, &leaves).is_ok());
    }

    #[test]
    fn tensor_and_write_nodes_are_domain_separated() {
        let leaves = chunk_leaves(&pattern(10));
        assert_ne!(
            tensor_tree_hash(10, &leaves).expect("tensor").digest(),
            write_tree_hash(10, &leaves).expect("write").digest()
        );
    }
}
