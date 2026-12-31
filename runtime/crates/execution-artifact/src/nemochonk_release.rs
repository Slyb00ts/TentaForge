// =============================================================================
// File: nemochonk_release.rs
// Description: The identity of NemoChonk Nano's original safetensors release and its block of metadata version 16 (ADR-0016 amendment of 2026-12-31).
// Example: let identity = NanoRelease::of(stream_length, files, directory)?.identity()?;
// =============================================================================

//! **What this module is.** The original release is several shards, an index, `params.json` and
//! `tekken.json`. [`NanoRelease`] holds each file's length and digest, the version of the map from the
//! release's tensors to the profile's, the rule their values are kept under and the digest of the
//! resulting directory. The reader makes it at admission, metadata 16 carries it, and a receiver
//! computes the same identity from it. The transcripts, integers little-endian:
//!
//! ```text
//! release/1   = SHA-256("nemochonk-release/1\0" || map:u32 || rule:u32 || n:u32 ||
//!                       (role:u32 || ordinal:u32 || length:u64 || digest)* || directory/1)
//! directory/1 = SHA-256("nemochonk-release-directory/1\0" || t:u32 ||
//!                       (name:u32 || name bytes || type:u32 || rank:u32 || dimension:u64* ||
//!                        length:u64 || source/2 digest)* in name order)
//! ```
//!
//! A file's digest is [`crate::nemochonk_release_file_digest`].

use super::{AdmittedSourceDescriptor, NanoSourceSpan};
use crate::{ExecutionArtifactResult, Reader, Writer, refusal};
use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

/// Metadata version 16: version 14 with a release in place of GGUF members. Version 15 is the vision tower's.
pub const NEMOCHONK_RELEASE_METADATA_VERSION: u32 = 16;
pub const NEMOCHONK_RELEASE_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/16";
/// The domain of a release's source identity, and the provenance its tensors carry in a manifest.
pub const NEMOCHONK_RELEASE_SOURCE: &str = "nemochonk-release";
/// The map from the release's tensors to the profile's that this build computes.
pub const NEMOCHONK_RELEASE_MAP: u32 = 1;
/// Weight rule 1: BF16 values and MXFP4 codes and scales as stored, small tensors widened exactly to F32. The FP8 E4M3
/// recipe the producer declares for some matrices is not applied.
pub const NEMOCHONK_STORED_VALUES: u32 = 1;
/// The boundary every tensor of the release's stream begins on.
pub const NEMOCHONK_RELEASE_ALIGNMENT: u64 = 32;
/// The most shards a release may have.
pub const NEMOCHONK_RELEASE_SHARDS: usize = 64;

/// The files beside the shards, in the order they follow them.
const BESIDE: [NanoFileRole; 3] = [
    NanoFileRole::Index,
    NanoFileRole::Parameters,
    NanoFileRole::Tokenizer,
];

/// What a file of the release is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum NanoFileRole {
    Shard = 1,
    Index = 2,
    Parameters = 3,
    Tokenizer = 4,
}

/// One file of the release as it was admitted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NanoReleaseFile {
    pub role: NanoFileRole,
    /// The shard's place among the shards, by its name in the index; zero for the others.
    pub ordinal: u32,
    pub length: u64,
    pub digest: [u8; 32],
}

/// **An admitted release**: its files, the length of the stream its tensors are read from and their directory's digest.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NanoRelease {
    stream_length: u64,
    directory: [u8; 32],
    files: Vec<NanoReleaseFile>,
}

impl NanoRelease {
    /// # Errors
    /// Files that are not one to [`NEMOCHONK_RELEASE_SHARDS`] shards in order, then the index, the parameters and the
    /// tokenizer; an empty file, stream or digest; one shard twice.
    pub fn of(
        stream_length: u64,
        files: Vec<NanoReleaseFile>,
        directory: [u8; 32],
    ) -> ExecutionArtifactResult<Self> {
        let shards = files.len().saturating_sub(BESIDE.len());
        if !(1..=NEMOCHONK_RELEASE_SHARDS).contains(&shards) {
            return Err(refusal("invalid Nano release file count"));
        }
        let shard = |at: usize| (NanoFileRole::Shard, at as u32);
        let expected = (0..shards).map(shard).chain(BESIDE.map(|role| (role, 0)));
        if files.iter().map(|f| (f.role, f.ordinal)).ne(expected) {
            return Err(refusal("invalid Nano release file order"));
        }
        if stream_length == 0
            || directory == [0; 32]
            || files.iter().any(|f| f.length == 0 || f.digest == [0; 32])
        {
            return Err(refusal("empty Nano release file or directory"));
        }
        let own = files.get(..shards).unwrap_or_default();
        if own
            .iter()
            .enumerate()
            .any(|(at, f)| own.iter().take(at).any(|other| other.digest == f.digest))
        {
            return Err(refusal("duplicate Nano release shard"));
        }
        Ok(Self {
            stream_length,
            directory,
            files,
        })
    }

    #[must_use]
    pub fn files(&self) -> &[NanoReleaseFile] {
        &self.files
    }

    #[must_use]
    pub const fn directory(&self) -> &[u8; 32] {
        &self.directory
    }

    /// The release's source identity and the length of its stream.
    ///
    /// # Errors
    /// None for a release [`Self::of`] made.
    pub fn identity(&self) -> ExecutionArtifactResult<AdmittedSourceDescriptor> {
        let mut digest = Sha256::new();
        digest.update(b"nemochonk-release/1\0");
        for word in [
            NEMOCHONK_RELEASE_MAP,
            NEMOCHONK_STORED_VALUES,
            self.files.len() as u32,
        ] {
            digest.update(word.to_le_bytes());
        }
        for file in &self.files {
            digest.update((file.role as u32).to_le_bytes());
            digest.update(file.ordinal.to_le_bytes());
            digest.update(file.length.to_le_bytes());
            digest.update(file.digest);
        }
        digest.update(self.directory);
        Ok(AdmittedSourceDescriptor {
            identity: ContentHash::new(
                SchemaId::of_source(NEMOCHONK_RELEASE_SOURCE)
                    .map_err(|_| refusal("bad Nano release domain"))?,
                digest.finalize().into(),
            ),
            length: self.stream_length,
        })
    }

    pub(super) fn encoded_len(&self) -> usize {
        4 + 4 + 8 + 32 + 4 + self.files.len() * 48
    }

    pub(super) fn encode(&self, w: &mut Writer) {
        w.u32(NEMOCHONK_RELEASE_MAP);
        w.u32(NEMOCHONK_STORED_VALUES);
        w.u64(self.stream_length);
        w.bytes(&self.directory);
        w.u32(self.files.len() as u32);
        for file in &self.files {
            w.u32(file.role as u32);
            w.u32(file.ordinal);
            w.u64(file.length);
            w.bytes(&file.digest);
        }
    }

    pub(super) fn decode(r: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        if r.u32()? != NEMOCHONK_RELEASE_MAP {
            return Err(refusal("unknown Nano release map"));
        }
        if r.u32()? != NEMOCHONK_STORED_VALUES {
            return Err(refusal("unknown Nano weight rule"));
        }
        let stream_length = r.u64()?;
        let mut directory = [0; 32];
        directory.copy_from_slice(r.take(32)?);
        let count = r.u32()? as usize;
        if count > NEMOCHONK_RELEASE_SHARDS + BESIDE.len() {
            return Err(refusal("invalid Nano release file count"));
        }
        let mut files = Vec::with_capacity(count);
        for _ in 0..count {
            let role = match r.u32()? {
                1 => NanoFileRole::Shard,
                2 => NanoFileRole::Index,
                3 => NanoFileRole::Parameters,
                4 => NanoFileRole::Tokenizer,
                _ => return Err(refusal("unknown Nano release file role")),
            };
            let (ordinal, length) = (r.u32()?, r.u64()?);
            let mut digest = [0; 32];
            digest.copy_from_slice(r.take(32)?);
            files.push(NanoReleaseFile {
                role,
                ordinal,
                length,
                digest,
            });
        }
        Self::of(stream_length, files, directory)
    }

    /// Holds the spans, in name order, to this release: the one storage the map gives each tensor, their places in the
    /// stream, its length and the directory's digest.
    pub(super) fn admit(&self, spans: &[NanoSourceSpan]) -> ExecutionArtifactResult<()> {
        let mut end = 0_u64;
        for span in spans {
            let columns = span.dimensions.first().copied().unwrap_or(0);
            if span.ggml_type != release_storage(&span.name, span.dimensions.len(), columns) {
                return Err(refusal("invalid Nano release tensor encoding"));
            }
            if span.offset != super::align_up(end, NEMOCHONK_RELEASE_ALIGNMENT)? {
                return Err(refusal("noncanonical Nano release stream"));
            }
            end = span
                .offset
                .checked_add(span.length)
                .ok_or_else(|| refusal("Nano release stream overflow"))?;
        }
        if end != self.stream_length || nemochonk_release_directory(spans) != self.directory {
            return Err(refusal("the Nano directory is not the release's"));
        }
        Ok(())
    }
}

/// **The GGML type the map gives a tensor of the target** from its name, its rank and its columns: F32 for vectors,
/// router gates, recurrence convolutions and residual mixes, MXFP4 for experts, BF16 for every other matrix.
#[must_use]
pub fn release_storage(name: &str, rank: usize, columns: u64) -> u32 {
    if rank == 1
        || columns == 3
        || name.ends_with(".ssm_conv1d.weight")
        || name.ends_with(".ffn_gate_inp.weight")
    {
        0
    } else if name.ends_with("_exps.weight") {
        39
    } else {
        30
    }
}

/// The digest of the target's directory, `spans` in name order. Their offsets follow from their lengths.
#[must_use]
pub fn nemochonk_release_directory(spans: &[NanoSourceSpan]) -> [u8; 32] {
    let mut digest = Sha256::new();
    digest.update(b"nemochonk-release-directory/1\0");
    digest.update((spans.len() as u32).to_le_bytes());
    for span in spans {
        digest.update((span.name.len() as u32).to_le_bytes());
        digest.update(span.name.as_bytes());
        digest.update(span.ggml_type.to_le_bytes());
        digest.update((span.dimensions.len() as u32).to_le_bytes());
        for dimension in &span.dimensions {
            digest.update(dimension.to_le_bytes());
        }
        digest.update(span.length.to_le_bytes());
        digest.update(span.digest);
    }
    digest.finalize().into()
}
