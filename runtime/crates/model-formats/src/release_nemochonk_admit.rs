// =============================================================================
// File: release_nemochonk_admit.rs
// Description: The admission of NemoChonk Nano's original release: every tensor of every shard read once, hashed as it is stored, and the target's bytes hashed as they are derived from that same read (ADR-0016 amendment of 2026-12-31).
// Example: let (document, files) = parts.admit()?;
// =============================================================================

//! **One read, bound twice.** A job reads whole source tensors into memory and hashes them there. It then derives the
//! target's bytes from that memory with the code a later read of the stream uses, and hashes those. A file that changes
//! between admission and upload no longer gives the target's leaves, and the upload refuses it.

use std::sync::atomic::{AtomicUsize, Ordering};

use sha2::{Digest, Sha256};
use tenta_execution_artifact::{
    ChunkDigest, NanoRelease, NanoReleaseFile, NanoSourceSpan, SourceExtent,
    nemochonk_release_directory, nemochonk_release_file_digest,
};

use super::{AdmittedNano, NanoFileRole, NanoMtpHead, Parts, Prediction, Source};
use crate::gguf::GgufDocument;
use crate::nemochonk::LEAF_BYTES;
use crate::release::{
    Backing, ReleaseError, ReleaseFiles, Segment, ShardBytes, backing_read, refused,
};
use crate::safetensors::SafetensorsDtype as Dtype;
use std::io;
use tenta_execution_artifact::{chunk_leaves, leaf_threads, source_tree_digest};

/// The bytes one read of a tensor stored as it is served takes: whole leaves.
const PIECE: u64 = 8 << 20;

/// What a target tensor's bytes, or a tensor set aside, are hashed from.
enum Job<'a> {
    Target(&'a [Segment]),
    Aside(usize),
}

/// A job's result: the target's leaves, if it had one, and the digest of every source it read.
type Done = (Vec<ChunkDigest>, Vec<(usize, [u8; 32])>);
/// Each target tensor's leaves, and each source's digest.
type Hashed = (Vec<Vec<ChunkDigest>>, Vec<[u8; 32]>);

impl Parts {
    /// **Reads every byte of the release once** and answers the document with the identity they give.
    pub(super) fn admit(self) -> Result<(GgufDocument, ReleaseFiles), ReleaseError> {
        let Self {
            metadata,
            tensors,
            mut files,
            mut prediction,
            headers,
            sources,
            beside,
        } = self;
        let spans = tensors
            .iter()
            .map(|tensor| (tensor.relative_offset, tensor.byte_len))
            .collect::<Vec<_>>();
        let (mut leaves, digests) = hash(&files, &spans, &prediction, &sources)?;
        for (tensor, own) in prediction.iter_mut().zip(leaves.drain(spans.len()..)) {
            tensor.leaves = own;
        }

        let mut admitted = Vec::with_capacity(headers.len() + beside.len());
        for (shard, header) in headers.iter().enumerate() {
            let length = files.shards.get(shard).map_or(0, |shard| shard.length);
            let own = sources.iter().zip(&digests);
            let extents = own
                .filter(|(source, _)| source.shard == shard)
                .map(|(source, digest)| SourceExtent {
                    offset: source.offset,
                    length: source.length,
                    digest: *digest,
                })
                .collect::<Vec<_>>();
            admitted.push(file(NanoFileRole::Shard, shard, length, header, &extents)?);
        }
        for (role, bytes) in &beside {
            admitted.push(file(*role, 0, bytes.len() as u64, bytes, &[])?);
        }
        let mut tensor_digests = Vec::with_capacity(tensors.len());
        let mut spans = Vec::with_capacity(tensors.len());
        for (tensor, leaves) in tensors.iter().zip(&leaves) {
            let digest = source_tree_digest(tensor.byte_len, leaves).map_err(why)?;
            tensor_digests.push(digest);
            spans.push(NanoSourceSpan {
                name: tensor.name.clone(),
                dimensions: tensor.dimensions.clone(),
                offset: tensor.relative_offset,
                length: tensor.byte_len,
                ggml_type: tensor.quantization as u32,
                digest,
            });
        }
        let directory = nemochonk_release_directory(&spans);
        let release = NanoRelease::of(files.total, admitted, directory).map_err(why)?;
        let identity = release.identity().map_err(why)?;
        files.nano = Some(AdmittedNano {
            release,
            prediction: prediction.into(),
        });
        let document = GgufDocument::of_release(
            identity.length,
            *identity.identity.digest(),
            (tensor_digests, leaves),
            metadata.entries,
            metadata.arrays,
            tensors,
        );
        Ok((document, files))
    }
}

impl Prediction {
    /// Read directly into a private image. Check the same leaves that admission derived from the source bytes.
    pub(super) fn read_into(
        &self,
        files: &ReleaseFiles,
        start: u64,
        out: &mut [u8],
    ) -> io::Result<()> {
        let invalid = || io::Error::other("a Nano prediction tensor has a different extent");
        if self.length != out.len() as u64 {
            return Err(invalid());
        }
        let mut next = 0_usize;
        for piece in &self.segments {
            if Some(piece.start) != start.checked_add(next as u64) {
                return Err(invalid());
            }
            let length = usize::try_from(piece.length).map_err(|_| invalid())?;
            let end = next.checked_add(length).ok_or_else(invalid)?;
            let bytes = out.get_mut(next..end).ok_or_else(invalid)?;
            backing_read(files, &piece.backing, bytes, 0)?;
            next = end;
        }
        if next != out.len() || chunk_leaves(out) != self.leaves {
            return Err(io::Error::other(
                "a Nano prediction tensor changed since admission",
            ));
        }
        Ok(())
    }
}

impl ReleaseFiles {
    /// A complete image from the retained files. No directory lookup, and no bytes returned until every check passes.
    pub(crate) fn nano_prediction(&self) -> io::Result<Vec<u8>> {
        let invalid = || {
            io::Error::other("an admitted Nano release with a complete prediction head is required")
        };
        let prediction = &self.nano.as_ref().ok_or_else(invalid)?.prediction;
        let head = NanoMtpHead::from_release().map_err(|e| io::Error::other(e.to_string()))?;
        let rows = head.tensors();
        if prediction.len() != rows.len() || rows.len() != super::NANO_MTP_TENSORS.len() {
            return Err(invalid());
        }
        self.check_lengths()?;
        let size = usize::try_from(head.image_bytes()).map_err(|_| invalid())?;
        let mut image = Vec::new();
        image.try_reserve_exact(size).map_err(io::Error::other)?;
        image.resize(size, 0);
        for (own, (_, start, geometry)) in prediction.iter().zip(rows) {
            let at = usize::try_from(start).map_err(|_| invalid())?;
            let end = usize::try_from(start + geometry.bytes()).map_err(|_| invalid())?;
            own.read_into(self, start, image.get_mut(at..end).ok_or_else(invalid)?)?;
        }
        self.check_lengths()?;
        Ok(image)
    }
}

fn why(error: impl std::fmt::Display) -> ReleaseError {
    refused(error.to_string())
}

/// One file's record: the leaves of its bytes `beside` its tensors, and those tensors.
fn file(
    role: NanoFileRole,
    ordinal: usize,
    length: u64,
    beside: &[u8],
    tensors: &[SourceExtent],
) -> Result<NanoReleaseFile, ReleaseError> {
    Ok(NanoReleaseFile {
        role,
        ordinal: ordinal as u32,
        length,
        digest: nemochonk_release_file_digest(length, &chunk_leaves(beside), tensors)
            .map_err(why)?,
    })
}

/// **The leaves of both streams and the digest of every source**, each source read once. `sources` are in the
/// order of their shards and offsets.
pub(super) fn hash(
    files: &ReleaseFiles,
    spans: &[(u64, u64)],
    prediction: &[Prediction],
    sources: &[Source],
) -> Result<Hashed, ReleaseError> {
    let tensors = spans.len() + prediction.len();
    let mut jobs = Vec::with_capacity(tensors);
    let mut aside = vec![true; sources.len()];
    let target_spans = spans.iter().map(|&(start, length)| {
        let first = files
            .segments
            .partition_point(|segment| segment.start < start);
        let last = files
            .segments
            .partition_point(|segment| segment.start < start + length);
        (length, &files.segments[first..last])
    });
    let head_spans = prediction
        .iter()
        .map(|own| (own.length, own.segments.as_slice()));
    for (length, segments) in target_spans.chain(head_spans) {
        for segment in segments {
            for own in read_by(&segment.backing, sources)? {
                // a second reader would be a second read of a file that may have changed since the first
                if !std::mem::take(&mut aside[own]) {
                    return Err(refused(format!("{:?} is placed twice", sources[own].name)));
                }
            }
        }
        jobs.push((length, Job::Target(segments)));
    }
    let set_aside = aside.iter().enumerate().filter(|(_, aside)| **aside);
    jobs.extend(set_aside.map(|(own, _)| (sources[own].length, Job::Aside(own))));
    // the longest first, so that none is left over at the end
    let mut order = (0..jobs.len()).collect::<Vec<_>>();
    order.sort_by_key(|at| std::cmp::Reverse(jobs[*at].0));

    let next = AtomicUsize::new(0);
    let work = || {
        let mut done: Vec<(usize, Done)> = Vec::new();
        while let Some(&at) = order.get(next.fetch_add(1, Ordering::Relaxed)) {
            let result = match jobs[at].1 {
                Job::Target(segments) => target(files, segments, sources),
                Job::Aside(own) => {
                    let leaves = as_stored(files, &sources[own])?;
                    digest_of(&sources[own], &leaves)
                        .map(|digest| (Vec::new(), vec![(own, digest)]))
                }
            };
            match result {
                Ok(result) => done.push((at, result)),
                Err(error) => {
                    // the other workers take no further job
                    next.store(order.len(), Ordering::Relaxed);
                    return Err(error);
                }
            }
        }
        Ok(done)
    };
    let workers = leaf_threads().min(jobs.len().max(1));
    let replies = std::thread::scope(|scope| {
        let workers = (0..workers).map(|_| scope.spawn(work)).collect::<Vec<_>>();
        workers
            .into_iter()
            .map(|worker| {
                let lost = |_| Err(refused("a worker that hashes the release panicked"));
                worker.join().unwrap_or_else(lost)
            })
            .collect::<Result<Vec<_>, _>>()
    })?;
    files.check_lengths().map_err(why)?;

    let mut leaves = vec![Vec::new(); tensors];
    let mut digests = vec![[0; 32]; sources.len()];
    for (at, (own, hashed)) in replies.into_iter().flatten() {
        if let Some(slot) = leaves.get_mut(at) {
            *slot = own;
        }
        for (source, digest) in hashed {
            digests[source] = digest;
        }
    }
    Ok((leaves, digests))
}

/// The sources a backing reads, each once.
fn read_by(backing: &Backing, sources: &[Source]) -> Result<Vec<usize>, ReleaseError> {
    let ranges = match backing {
        Backing::Shard { shard, offset } => vec![(*shard, *offset)],
        Backing::FourBit { codes, scales, .. } => vec![*codes, *scales],
        Backing::Joined(pieces) | Backing::Values { pieces, .. } => {
            pieces.iter().map(|piece| (piece.0, piece.1)).collect()
        }
        Backing::Bytes(_) => Vec::new(),
    };
    let mut found = Vec::with_capacity(2);
    for range in ranges {
        let after = sources.partition_point(|source| (source.shard, source.offset) <= range);
        let own = after
            .checked_sub(1)
            .filter(|own| {
                let source = &sources[*own];
                source.shard == range.0 && range.1 < source.offset + source.length
            })
            .ok_or_else(|| refused("a target tensor reads bytes no tensor holds"))?;
        if !found.contains(&own) {
            found.push(own);
        }
    }
    Ok(found)
}

/// One target tensor's leaves, derived from its sources in memory.
fn target(
    files: &ReleaseFiles,
    segments: &[Segment],
    sources: &[Source],
) -> Result<Done, ReleaseError> {
    if let [segment] = segments
        && matches!(segment.backing, Backing::Shard { .. })
        && let [own] = read_by(&segment.backing, sources)?[..]
        && sources[own].length == segment.length
    {
        let leaves = as_stored(files, &sources[own])?;
        let digest = digest_of(&sources[own], &leaves)?;
        return Ok((leaves, vec![(own, digest)]));
    }
    let mut leaves = Leaves::default();
    let mut digests = Vec::new();
    let mut derived = Vec::new();
    for segment in segments {
        let mut held = Held(Vec::new());
        for own in read_by(&segment.backing, sources)? {
            let source = &sources[own];
            let mut bytes = vec![0; usize::try_from(source.length).map_err(why)?];
            let read = files.shard_read(source.shard, &mut bytes, source.offset);
            read.map_err(|error| ReleaseError::Io(source.name.clone().into(), error))?;
            check_numbers(source, &bytes)?;
            digests.push((own, digest_of(source, &chunk_leaves(&bytes))?));
            held.0.push((source, bytes));
        }
        derived.resize(usize::try_from(segment.length).map_err(why)?, 0);
        backing_read(&held, &segment.backing, &mut derived, 0).map_err(why)?;
        leaves.push(&derived);
    }
    Ok((leaves.finish(), digests))
}

/// A source's leaves, read a piece at a time.
fn as_stored(files: &ReleaseFiles, source: &Source) -> Result<Vec<ChunkDigest>, ReleaseError> {
    let mut leaves = Vec::new();
    let mut buffer = vec![0; source.length.min(PIECE) as usize];
    for from in (0..source.length).step_by(PIECE as usize) {
        let piece = &mut buffer[..(source.length - from).min(PIECE) as usize];
        let read = files.shard_read(source.shard, piece, source.offset + from);
        read.map_err(|error| ReleaseError::Io(source.name.clone().into(), error))?;
        check_numbers(source, piece)?;
        leaves.extend(chunk_leaves(piece));
    }
    Ok(leaves)
}

fn digest_of(source: &Source, leaves: &[ChunkDigest]) -> Result<[u8; 32], ReleaseError> {
    source_tree_digest(source.length, leaves).map_err(why)
}

/// The largest E8M0 scale, 2^125, whose product with every MXFP4 code (up to 6) is a finite binary32 number.
const LARGEST_SCALE: u8 = 0xfc;

/// Refuses a number that is not finite: a BF16 or F32 infinity or NaN, an E8M0 scale's NaN or one above
/// [`LARGEST_SCALE`]. An MXFP4 code has neither.
pub(super) fn check_numbers(source: &Source, bytes: &[u8]) -> Result<(), ReleaseError> {
    let finite = match source.dtype {
        Dtype::Bf16 => {
            let special = |bytes: &[u8; 2]| u16::from_le_bytes(*bytes) & 0x7f80 == 0x7f80;
            !bytes
                .as_chunks()
                .0
                .iter()
                .fold(false, |any, number| any | special(number))
        }
        Dtype::F32 => {
            let special = |bytes: &[u8; 4]| u32::from_le_bytes(*bytes) & 0x7f80_0000 == 0x7f80_0000;
            !bytes
                .as_chunks()
                .0
                .iter()
                .fold(false, |any, number| any | special(number))
        }
        _ => {
            !source.name.ends_with(".weight_scale")
                || bytes.iter().all(|scale| *scale <= LARGEST_SCALE)
        }
    };
    if finite {
        Ok(())
    } else {
        Err(refused(format!(
            "{:?} holds a number that is not finite",
            source.name
        )))
    }
}

/// Source tensors in memory, read in place of their files.
struct Held<'a>(Vec<(&'a Source, Vec<u8>)>);

impl ShardBytes for Held<'_> {
    fn shard_read(&self, shard: usize, destination: &mut [u8], offset: u64) -> io::Result<()> {
        let bytes = self.0.iter().find_map(|(source, bytes)| {
            let from = offset.checked_sub(source.offset)?;
            let rest = bytes.get(usize::try_from(from).ok()?..)?;
            (source.shard == shard)
                .then_some(rest)?
                .get(..destination.len())
        });
        let bytes =
            bytes.ok_or_else(|| io::Error::other("a read outside the tensors in memory"))?;
        destination.copy_from_slice(bytes);
        Ok(())
    }
}

/// The leaves of bytes that come in runs of any length.
#[derive(Default)]
struct Leaves {
    open: Sha256,
    filled: usize,
    done: Vec<ChunkDigest>,
}

impl Leaves {
    fn push(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            let (now, rest) = bytes.split_at(bytes.len().min(LEAF_BYTES - self.filled));
            self.open.update(now);
            self.filled += now.len();
            if self.filled == LEAF_BYTES {
                self.done.push(self.open.finalize_reset().into());
                self.filled = 0;
            }
            bytes = rest;
        }
    }

    fn finish(mut self) -> Vec<ChunkDigest> {
        if self.filled > 0 {
            self.done.push(self.open.finalize().into());
        }
        self.done
    }
}
