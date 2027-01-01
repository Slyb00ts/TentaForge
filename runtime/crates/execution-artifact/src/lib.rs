// =============================================================================
// File: lib.rs
// Description: Portable execution-artifact descriptors, canonical manifest codec, and fixed AMD resident profiles.
// Example: let bytes = manifest.encode()?;
// =============================================================================
#![forbid(unsafe_code)]
#![cfg_attr(
    not(test),
    deny(
        clippy::unwrap_used,
        clippy::expect_used,
        clippy::panic,
        clippy::indexing_slicing
    )
)]

use sha2::{Digest, Sha256};
use tenta_core_types::{ContentHash, SchemaId};

mod metadata;
pub use metadata::*;
mod transcode;
pub use transcode::*;
mod mxfp4_columns;
pub use mxfp4_columns::{
    LineOrder, MOST_TURNED_SCALE, TURNED_LINE, TURNED_ROWS, turn_mxfp4_tiles, turned_tile_bytes,
};
mod affine;
pub use affine::*;
mod dflash;
pub use dflash::*;
mod dspine;
pub use dspine::*;
pub mod dspine_walk;
/// Gemma 4's residual stream layer by layer against another run's (`--diagnostics gemma4-layers`).
pub mod gemma4_layers;
mod mtp;
mod nano_mixer;
pub mod pass_cost;
pub use mtp::*;
pub use nano_mixer::NanoMixer;
mod onnx_graph;
mod tree;
pub use onnx_graph::*;
pub use tree::*;

/// A portable artifact parsing or validation refusal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExecutionArtifactRefusal {
    Invalid { message: String },
}

pub type ExecutionArtifactResult<T> = Result<T, ExecutionArtifactRefusal>;

impl std::fmt::Display for ExecutionArtifactRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid { message } => write!(formatter, "invalid execution artifact: {message}"),
        }
    }
}

impl std::error::Error for ExecutionArtifactRefusal {}

pub const MAX_BODY_BYTES: usize = 64 * 1024 * 1024;
pub const MAX_RECORDS: usize = 4096;
/// **The largest arena a manifest may describe**: 128 GiB since the routed-stream profile (ADR-0016
/// amendment of 2026-11-12), whose Qwen3.8-Flash-Next arena is 71.3 GB of expert units and dense
/// weights; 64 GiB before.
pub const MAX_ARENA_BYTES: u64 = 128 * 1024 * 1024 * 1024;
pub const MAX_CHUNK_BYTES: usize = 16 * 1024 * 1024;
/// The destination-component codes ADR-0012 reserves for `write_model_chunk`: the weights span,
/// the constants span and the resident metadata. One definition, read by the producer that cuts
/// the writes and by the backend that receives them.
pub const COMPONENT_WEIGHTS: u32 = 0;
pub const COMPONENT_CONSTANTS: u32 = 1;
pub const COMPONENT_METADATA: u32 = 2;
/// The manifest format this codec reads and writes. ADR-0035 moved it to 2; a version-1 body is
/// refused by its header, and no table maps one version onto the other.
pub const MANIFEST_FORMAT_VERSION: u32 = 2;
/// The schedule classes a manifest may name: 0 the dense engine, 1 the mixed engine, 2 the
/// encoder-decoder speech schedule (ADR-0016 amendment of 2026-10-27), 3 the voice schedule (ADR-0016 amendment of
/// 2026-11-01), 4 the routed-experts schedule (ADR-0016 amendment of 2026-11-05), 5 the routed-stream
/// schedule (ADR-0016 amendment of 2026-11-12), 6 the speech-patch schedule (ADR-0016 amendment of 2026-12-18, VoxCPM2).
/// Class 7 is the Nano Preview hybrid (ADR-0013 amendment of 2026-12-21).
pub const MAX_SCHEDULE_CLASS: u32 = 7;
/// The state roles a region may name: up to 3 as before, and 4 the cross region of an
/// encoder-decoder (ADR-0016 amendment of 2026-10-27).
pub const MAX_STATE_ROLE: u32 = 4;
const MAGIC: &[u8; 8] = b"TFA-MAN2";
const DOMAIN: &[u8; 31] = b"tentaforge-execution-manifest/2";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProfileDescriptor {
    pub name: String,
    pub version: u32,
    pub body_hash: ContentHash,
    pub schema_ref: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SpanDescriptor {
    pub ordinal: u32,
    pub kind: u32,
    pub arena_offset: u64,
    pub length: u64,
    pub alignment: u64,
    pub hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ManifestTensorDescriptor {
    pub role: u32,
    pub name: String,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub span: u32,
    pub offset: u64,
    pub length: u64,
    pub alignment: u64,
    /// ADR-0035: the leaves of this tensor's destination bytes, cut every [`TREE_CHUNK_BYTES`] from
    /// its first byte. Their count is `ceil(length / TREE_CHUNK_BYTES)`.
    pub chunks: Vec<ChunkDigest>,
    /// The `tentaforge-model-tensor`/2 node over [`Self::chunks`]; derived, and checked.
    pub hash: ContentHash,
    pub provenance: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SectionDescriptor {
    pub kind: u32,
    pub span: u32,
    pub offset: u64,
    pub length: u64,
    pub alignment: u64,
    pub hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RegionDescriptor {
    pub ordinal: u32,
    pub kind: u32,
    pub section_start: u32,
    pub section_count: u32,
    pub state_role: u32,
    pub hash: ContentHash,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExecutionManifest {
    pub profile: ProfileDescriptor,
    pub model_snapshot_hash: ContentHash,
    pub binding_schema_id: String,
    pub binding_schema_version: u32,
    pub binding_schema_hash: ContentHash,
    pub schedule_class: u32,
    pub schedule_hash: ContentHash,
    pub spans: Vec<SpanDescriptor>,
    pub tensors: Vec<ManifestTensorDescriptor>,
    pub sections: Vec<SectionDescriptor>,
    pub regions: Vec<RegionDescriptor>,
}

impl ExecutionManifest {
    pub fn with_derived_hashes(mut self) -> ExecutionArtifactResult<Self> {
        for tensor in &mut self.tensors {
            tensor.hash = tensor_tree_hash(tensor.length, &tensor.chunks)?;
        }
        for index in 0..self.spans.len() {
            let hash = self.derived_span_hash(index)?;
            if let Some(target) = self.spans.get_mut(index) {
                target.hash = hash;
            }
        }
        for index in 0..self.regions.len() {
            let hash = self.derived_region_hash(index)?;
            if let Some(target) = self.regions.get_mut(index) {
                target.hash = hash;
            }
        }
        self.schedule_hash = self.derived_schedule_hash()?;
        Ok(self)
    }

    /// The `tentaforge-model-span`/2 node: the span's ordinal and length, then every tensor and
    /// section inside it in offset order, each as its offset, its length and its complete hash.
    fn derived_span_hash(&self, index: usize) -> ExecutionArtifactResult<ContentHash> {
        let span = self.spans.get(index).ok_or_else(|| refusal("span index"))?;
        let mut extents: Vec<(u64, u64, &ContentHash)> = self
            .tensors
            .iter()
            .filter(|tensor| tensor.span == span.ordinal)
            .map(|tensor| (tensor.offset, tensor.length, &tensor.hash))
            .chain(
                self.sections
                    .iter()
                    .filter(|section| section.span == span.ordinal)
                    .map(|section| (section.offset, section.length, &section.hash)),
            )
            .collect();
        extents.sort_by_key(|extent| extent.0);
        let capacity = extents
            .len()
            .checked_mul(88)
            .and_then(|length| length.checked_add(SPAN_TREE_DOMAIN.len() + 20))
            .ok_or_else(|| refusal("span hash length overflow"))?;
        let mut writer = Writer::with_capacity(capacity)?;
        writer.bytes(SPAN_TREE_DOMAIN);
        writer.u32(span.ordinal);
        writer.u64(span.length);
        writer.u64(extents.len() as u64);
        for (offset, length, hash) in extents {
            writer.u64(offset);
            writer.u64(length);
            writer.hash(hash)?;
        }
        Ok(ContentHash::new(
            SchemaId::new("tentaforge-model-span", 2).map_err(|_| refusal("span schema"))?,
            Sha256::digest(writer.bytes).into(),
        ))
    }

    fn derived_region_hash(&self, index: usize) -> ExecutionArtifactResult<ContentHash> {
        let region = self
            .regions
            .get(index)
            .ok_or_else(|| refusal("region index"))?;
        let section_count = usize::try_from(region.section_count)
            .map_err(|_| refusal("region section count does not fit target"))?;
        let capacity = 29_usize
            .checked_add(20)
            .and_then(|length| length.checked_add(section_count.checked_mul(72)?))
            .ok_or_else(|| refusal("region hash length overflow"))?;
        let mut writer = Writer::with_capacity(capacity)?;
        writer.bytes(b"tentaforge-execution-region/1");
        writer.u32(region.ordinal);
        writer.u32(region.kind);
        writer.u32(region.section_start);
        writer.u32(region.section_count);
        writer.u32(region.state_role);
        let start = usize::try_from(region.section_start)
            .map_err(|_| refusal("region section start does not fit target"))?;
        let end = start
            .checked_add(section_count)
            .ok_or_else(|| refusal("region section range overflow"))?;
        for section in self
            .sections
            .get(start..end)
            .ok_or_else(|| refusal("region section range"))?
        {
            writer.hash(&section.hash)?;
        }
        Ok(ContentHash::new(
            SchemaId::new("tentaforge-execution-region", 1)
                .map_err(|_| refusal("region schema"))?,
            Sha256::digest(writer.bytes).into(),
        ))
    }

    fn derived_schedule_hash(&self) -> ExecutionArtifactResult<ContentHash> {
        let capacity = 31_usize
            .checked_add(4)
            .and_then(|length| length.checked_add(self.regions.len().checked_mul(72)?))
            .ok_or_else(|| refusal("schedule hash length overflow"))?;
        let mut writer = Writer::with_capacity(capacity)?;
        writer.bytes(b"tentaforge-execution-schedule/1");
        writer.u32(self.schedule_class);
        for region in &self.regions {
            writer.hash(&region.hash)?;
        }
        Ok(ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1)
                .map_err(|_| refusal("schedule schema"))?,
            Sha256::digest(writer.bytes).into(),
        ))
    }

    pub fn content_address(&self) -> ExecutionArtifactResult<ContentHash> {
        let bytes = self.encode()?;
        let id = SchemaId::new("tentaforge-execution-manifest", MANIFEST_FORMAT_VERSION)
            .map_err(|_| refusal("manifest schema is invalid"))?;
        Ok(ContentHash::new(id, Sha256::digest(bytes).into()))
    }

    pub fn encode(&self) -> ExecutionArtifactResult<Vec<u8>> {
        self.validate()?;
        let encoded_len = self.encoded_len()?;
        if encoded_len > MAX_BODY_BYTES {
            return Err(refusal("manifest body exceeds limit"));
        }
        let mut w = Writer::with_capacity(encoded_len)?;
        w.bytes(DOMAIN);
        w.bytes(MAGIC);
        w.u32(MANIFEST_FORMAT_VERSION);
        w.fixed_name(&self.profile.name, 32)?;
        w.u32(self.profile.name.len() as u32);
        w.u32(self.profile.version);
        w.hash(&self.profile.body_hash)?;
        w.hash(&self.profile.schema_ref)?;
        w.hash(&self.model_snapshot_hash)?;
        w.string_u16(&self.binding_schema_id)?;
        w.u32(self.binding_schema_version);
        w.hash(&self.binding_schema_hash)?;
        w.u32(self.schedule_class);
        w.hash(&self.schedule_hash)?;
        w.u32(self.spans.len() as u32);
        w.u32(self.tensors.len() as u32);
        w.u32(self.sections.len() as u32);
        w.u32(self.regions.len() as u32);
        for s in &self.spans {
            w.u32(s.ordinal);
            w.u32(s.kind);
            w.u64(s.arena_offset);
            w.u64(s.length);
            w.u64(s.alignment);
            w.hash(&s.hash)?;
        }
        for t in &self.tensors {
            w.u32(t.role);
            w.string_u16(&t.name)?;
            w.u16(t.dimensions.len() as u16);
            for d in &t.dimensions {
                w.u64(*d);
            }
            w.u32(t.encoding);
            w.u32(t.span);
            w.u64(t.offset);
            w.u64(t.length);
            w.u64(t.alignment);
            w.u32(u32::try_from(t.chunks.len()).map_err(|_| refusal("tensor chunk count"))?);
            for chunk in &t.chunks {
                w.bytes(chunk);
            }
            w.hash(&t.hash)?;
            w.string_u16(&t.provenance)?;
        }
        for s in &self.sections {
            w.u32(s.kind);
            w.u32(s.span);
            w.u64(s.offset);
            w.u64(s.length);
            w.u64(s.alignment);
            w.hash(&s.hash)?;
        }
        for r in &self.regions {
            w.u32(r.ordinal);
            w.u32(r.kind);
            w.u32(r.section_start);
            w.u32(r.section_count);
            w.u32(r.state_role);
            w.hash(&r.hash)?;
        }
        if w.bytes.len() != encoded_len {
            return Err(refusal("manifest encoded length is inconsistent"));
        }
        if w.bytes.len() > MAX_BODY_BYTES {
            return Err(refusal("manifest body exceeds limit"));
        }
        Ok(w.bytes)
    }

    pub(crate) fn encoded_len(&self) -> ExecutionArtifactResult<usize> {
        let mut length = 0_usize;
        checked_add(&mut length, DOMAIN.len())?;
        checked_add(&mut length, MAGIC.len())?;
        checked_add(&mut length, 4)?;
        checked_add(&mut length, 32 + 4 + 4 + 72 + 72 + 72)?;
        checked_string_len(&mut length, &self.binding_schema_id)?;
        checked_add(&mut length, 4 + 72 + 4 + 72)?;
        checked_add(&mut length, 16)?;
        for _ in &self.spans {
            checked_add(&mut length, 104)?;
        }
        for tensor in &self.tensors {
            checked_add(&mut length, 4)?;
            checked_string_len(&mut length, &tensor.name)?;
            checked_add(&mut length, 2)?;
            checked_add(
                &mut length,
                tensor
                    .dimensions
                    .len()
                    .checked_mul(8)
                    .ok_or_else(|| refusal("manifest encoded length overflow"))?,
            )?;
            checked_add(&mut length, 4 + 4 + 8 + 8 + 8 + 4 + 72)?;
            checked_add(
                &mut length,
                tensor
                    .chunks
                    .len()
                    .checked_mul(32)
                    .ok_or_else(|| refusal("manifest encoded length overflow"))?,
            )?;
            checked_string_len(&mut length, &tensor.provenance)?;
        }
        for _ in &self.sections {
            checked_add(&mut length, 104)?;
        }
        for _ in &self.regions {
            checked_add(&mut length, 92)?;
        }
        Ok(length)
    }

    pub(crate) fn encoded_len_bounded(&self, maximum: usize) -> ExecutionArtifactResult<usize> {
        let length = self.encoded_len()?;
        if length > maximum {
            return Err(refusal("manifest body exceeds selected limit"));
        }
        Ok(length)
    }

    pub fn decode(bytes: &[u8]) -> ExecutionArtifactResult<Self> {
        if bytes.len() > MAX_BODY_BYTES {
            return Err(refusal("manifest body exceeds limit"));
        }
        let mut r = Reader { bytes, pos: 0 };
        if r.take(31)? != DOMAIN || r.take(8)? != MAGIC || r.u32()? != MANIFEST_FORMAT_VERSION {
            return Err(refusal("manifest header is invalid"));
        }
        let profile = ProfileDescriptor {
            name: r.name32()?,
            version: r.u32()?,
            body_hash: r.hash()?,
            schema_ref: r.hash()?,
        };
        let model_snapshot_hash = r.hash()?;
        let binding_schema_id = r.string_u16()?;
        let binding_schema_version = r.u32()?;
        let binding_schema_hash = r.hash()?;
        let schedule_class = r.u32()?;
        let schedule_hash = r.hash()?;
        let counts = [r.u32()?, r.u32()?, r.u32()?, r.u32()?];
        if counts.iter().any(|n| *n as usize > MAX_RECORDS) {
            return Err(refusal("record count exceeds limit"));
        }
        let minimum = (counts[0] as usize)
            .checked_mul(104)
            .and_then(|v| v.checked_add((counts[1] as usize).checked_mul(118)?))
            .and_then(|v| v.checked_add((counts[2] as usize).checked_mul(104)?))
            .and_then(|v| v.checked_add((counts[3] as usize).checked_mul(92)?))
            .ok_or_else(|| refusal("manifest size overflow"))?;
        if r.remaining() < minimum {
            return Err(refusal("manifest body is shorter than declared records"));
        }
        let mut spans = try_vec_with_capacity(counts[0] as usize, "span allocation failed")?;
        for expected in 0..counts[0] {
            let s = SpanDescriptor {
                ordinal: r.u32()?,
                kind: r.u32()?,
                arena_offset: r.u64()?,
                length: r.u64()?,
                alignment: r.u64()?,
                hash: r.hash()?,
            };
            if s.ordinal != expected || !valid_kind(s.kind, 2) || !valid_alignment(s.alignment) {
                return Err(refusal("span is not canonical"));
            }
            spans.push(s);
        }
        let mut tensors = try_vec_with_capacity(counts[1] as usize, "tensor allocation failed")?;
        for _ in 0..counts[1] {
            let role = r.u32()?;
            let name = r.string_u16()?;
            let rank = r.u16()?;
            if rank > 64 || role > 1 {
                return Err(refusal("tensor code or rank is invalid"));
            }
            let required = (rank as usize)
                .checked_mul(8)
                .and_then(|n| n.checked_add(110))
                .ok_or_else(|| refusal("tensor size overflow"))?;
            if r.remaining() < required {
                return Err(refusal("tensor dimensions are truncated"));
            }
            let mut dimensions =
                try_vec_with_capacity(rank as usize, "dimension allocation failed")?;
            for _ in 0..rank {
                dimensions.push(r.u64()?);
            }
            let encoding = r.u32()?;
            let span = r.u32()?;
            let offset = r.u64()?;
            let length = r.u64()?;
            let alignment = r.u64()?;
            let chunk_total = r.u32()? as usize;
            if chunk_total > MAX_TENSOR_CHUNKS || chunk_count(length)? != chunk_total {
                return Err(refusal("tensor chunk count is invalid"));
            }
            let chunk_bytes = chunk_total
                .checked_mul(32)
                .and_then(|n| n.checked_add(74))
                .ok_or_else(|| refusal("tensor size overflow"))?;
            if r.remaining() < chunk_bytes {
                return Err(refusal("tensor chunks are truncated"));
            }
            let mut chunks = try_vec_with_capacity(chunk_total, "chunk allocation failed")?;
            for _ in 0..chunk_total {
                chunks.push(
                    r.take(32)?
                        .try_into()
                        .map_err(|_| refusal("tensor chunk width"))?,
                );
            }
            let t = ManifestTensorDescriptor {
                role,
                name,
                dimensions,
                encoding,
                span,
                offset,
                length,
                alignment,
                chunks,
                hash: r.hash()?,
                provenance: r.string_u16()?,
            };
            if !valid_destination_encoding(t.encoding)
                || !valid_alignment(t.alignment)
                || (t.span as usize) >= spans.len()
            {
                return Err(refusal("tensor is invalid"));
            }
            tensors.push(t);
        }
        let mut sections = try_vec_with_capacity(counts[2] as usize, "section allocation failed")?;
        for _ in 0..counts[2] {
            let s = SectionDescriptor {
                kind: r.u32()?,
                span: r.u32()?,
                offset: r.u64()?,
                length: r.u64()?,
                alignment: r.u64()?,
                hash: r.hash()?,
            };
            if s.kind > 1 || !valid_alignment(s.alignment) || (s.span as usize) >= spans.len() {
                return Err(refusal("section is invalid"));
            }
            sections.push(s);
        }
        let mut regions = try_vec_with_capacity(counts[3] as usize, "region allocation failed")?;
        for expected in 0..counts[3] {
            let x = RegionDescriptor {
                ordinal: r.u32()?,
                kind: r.u32()?,
                section_start: r.u32()?,
                section_count: r.u32()?,
                state_role: r.u32()?,
                hash: r.hash()?,
            };
            if x.ordinal != expected
                || x.kind > 1
                || x.state_role > MAX_STATE_ROLE
                || (x.section_start as usize).saturating_add(x.section_count as usize)
                    > sections.len()
            {
                return Err(refusal("region is invalid"));
            }
            regions.push(x);
        }
        if r.pos != bytes.len() {
            return Err(refusal("manifest has trailing bytes"));
        }
        let m = Self {
            profile,
            model_snapshot_hash,
            binding_schema_id,
            binding_schema_version,
            binding_schema_hash,
            schedule_class,
            schedule_hash,
            spans,
            tensors,
            sections,
            regions,
        };
        m.validate()?;
        Ok(m)
    }

    fn validate(&self) -> ExecutionArtifactResult<()> {
        if self.profile.name.is_empty()
            || self.profile.name.len() > 32
            || self.binding_schema_id.len() > 256
            || self.spans.len() > MAX_RECORDS
            || self.tensors.len() > MAX_RECORDS
            || self.sections.len() > MAX_RECORDS
            || self.regions.len() > MAX_RECORDS
        {
            return Err(refusal("manifest field exceeds limit"));
        }
        if self.schedule_class > MAX_SCHEDULE_CLASS {
            return Err(refusal("unknown schedule class"));
        }
        if self.schedule_class == 7 || self.profile.name == NEMOCHONK_PROFILE_NAME {
            if self.schedule_class != 7 || self.profile.name != NEMOCHONK_PROFILE_NAME {
                return Err(refusal("Nano schedule requires the Nano profile"));
            }
            lookup_resident_profile(&self.profile)?;
            check_schema_version(&self.model_snapshot_hash, "model-snapshot", 2)?;
        }
        for (i, s) in self.spans.iter().enumerate() {
            if s.ordinal as usize != i
                || !valid_kind(s.kind, 2)
                || !valid_alignment(s.alignment)
                || s.arena_offset % s.alignment != 0
                || s.arena_offset
                    .checked_add(s.length)
                    .filter(|n| *n <= MAX_ARENA_BYTES)
                    .is_none()
            {
                return Err(refusal("span bounds or order are invalid"));
            }
            check_schema_version(&s.hash, "tentaforge-model-span", 2)?;
        }
        for (index, left) in self.spans.iter().enumerate() {
            let left_end = left
                .arena_offset
                .checked_add(left.length)
                .ok_or_else(|| refusal("span overflow"))?;
            for right in self.spans.iter().skip(index + 1) {
                if right.arena_offset < left_end
                    && left.arena_offset
                        < right
                            .arena_offset
                            .checked_add(right.length)
                            .ok_or_else(|| refusal("span overflow"))?
                {
                    return Err(refusal("spans overlap"));
                }
            }
        }
        for pair in self.tensors.windows(2) {
            let [left, right] = pair else { continue };
            if (left.name.as_str(), left.role) >= (right.name.as_str(), right.role) {
                return Err(refusal("tensor order or duplicate"));
            }
        }
        for t in &self.tensors {
            if t.role > 1
                || !valid_destination_encoding(t.encoding)
                || t.name.len() > 256
                || t.provenance.len() > 256
                || (t.span as usize) >= self.spans.len()
                || !valid_alignment(t.alignment)
                || t.offset % t.alignment != 0
                || t.offset
                    .checked_add(t.length)
                    .filter(|end| {
                        self.spans
                            .get(t.span as usize)
                            .is_some_and(|s| *end <= s.length)
                    })
                    .is_none()
                || t.dimensions
                    .iter()
                    .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
                    .is_none()
                || t.dimensions.len() > 64
            {
                return Err(refusal("tensor is invalid"));
            }
            check_schema_version(&t.hash, "tentaforge-model-tensor", 2)?;
            if t.chunks.len() > MAX_TENSOR_CHUNKS
                || chunk_count(t.length)? != t.chunks.len()
                || tensor_tree_hash(t.length, &t.chunks)? != t.hash
            {
                return Err(refusal("tensor chunk tree does not match its hash"));
            }
        }
        for s in &self.sections {
            if s.kind > 1
                || (s.span as usize) >= self.spans.len()
                || !valid_alignment(s.alignment)
                || s.offset % s.alignment != 0
                || s.offset
                    .checked_add(s.length)
                    .filter(|end| {
                        self.spans
                            .get(s.span as usize)
                            .is_some_and(|s| *end <= s.length)
                    })
                    .is_none()
            {
                return Err(refusal("section is invalid"));
            }
            check_schema(&s.hash, "tentaforge-model-section")?;
        }
        for pair in self.sections.windows(2) {
            let [left, right] = pair else { continue };
            if (left.span, left.offset, left.kind) >= (right.span, right.offset, right.kind) {
                return Err(refusal("section order or duplicate"));
            }
        }
        for (index, left) in self.tensors.iter().enumerate() {
            for right in self.tensors.iter().skip(index + 1) {
                if left.span == right.span
                    && ranges_overlap(left.offset, left.length, right.offset, right.length)
                {
                    return Err(refusal("tensor ranges overlap"));
                }
            }
        }
        for (index, left) in self.sections.iter().enumerate() {
            for right in self.sections.iter().skip(index + 1) {
                if left.span == right.span
                    && ranges_overlap(left.offset, left.length, right.offset, right.length)
                {
                    return Err(refusal("section ranges overlap"));
                }
            }
        }
        for tensor in &self.tensors {
            for section in &self.sections {
                if tensor.span == section.span
                    && ranges_overlap(tensor.offset, tensor.length, section.offset, section.length)
                {
                    return Err(refusal("tensor and section ranges overlap"));
                }
            }
        }
        for (i, r) in self.regions.iter().enumerate() {
            if r.ordinal as usize != i
                || r.kind > 1
                || r.state_role > MAX_STATE_ROLE
                || (r.section_start as usize).saturating_add(r.section_count as usize)
                    > self.sections.len()
            {
                return Err(refusal("region is invalid"));
            }
        }
        for index in 0..self.spans.len() {
            let expected = self.derived_span_hash(index)?;
            if self
                .spans
                .get(index)
                .is_none_or(|span| span.hash != expected)
            {
                return Err(refusal("derived span hash mismatch"));
            }
        }
        check_schema(&self.schedule_hash, "tentaforge-execution-schedule")?;
        for region in &self.regions {
            check_schema(&region.hash, "tentaforge-execution-region")?;
        }
        for index in 0..self.regions.len() {
            let expected = self.derived_region_hash(index)?;
            if self
                .regions
                .get(index)
                .is_none_or(|region| region.hash != expected)
            {
                return Err(refusal("derived region hash mismatch"));
            }
        }
        if self.derived_schedule_hash()? != self.schedule_hash {
            return Err(refusal("derived schedule hash mismatch"));
        }
        Ok(())
    }
}

pub fn chunk_hash(bytes: &[u8]) -> ExecutionArtifactResult<ContentHash> {
    if bytes.is_empty() || bytes.len() > MAX_CHUNK_BYTES {
        return Err(refusal("chunk size is invalid"));
    }
    let id = SchemaId::new("tentaforge-model-chunk", 1)
        .map_err(|_| refusal("hash schema is invalid"))?;
    Ok(ContentHash::new(id, Sha256::digest(bytes).into()))
}

fn valid_kind(value: u32, max: u32) -> bool {
    value < max
}
fn valid_alignment(value: u64) -> bool {
    value.is_power_of_two() && value != 0
}
/// **A destination code the manifest grammar can carry** (ADR-0012 amendment): a fixed destination
/// code 0–8 (9 is raw `Q8_0`, a source encoding only), or a registry code that is a weight
/// encoding — a registered storage identity no fixed code already spells. A codebook, grid or
/// mask, an unregistered ordinal, and the registry spelling of a fixed pair are refused here,
/// before any profile is consulted. Which of the admitted codes a manifest may actually name is
/// the selected profile's decision.
/// A fixed code 0-9 or a registry weight encoding. Fixed code 9 (raw `Q8_0`, ggml's 34-byte block, row-major) is a
/// destination only where a profile keeps a GGUF file's `Q8_0` as stored: `qwen4-exp` version 3 (ADR-0068 amendments of
/// 2026-12-08, decision 2, and of 2026-12-09); every other profile's rows still re-lay it into code 6 or widen it.
fn valid_destination_encoding(value: u32) -> bool {
    value < tenta_core_types::encoding_code::FIXED_ENCODING_CODES
        || (value >= tenta_core_types::encoding_code::REGISTRY_ENCODING_BASE
            && tenta_core_types::encoding_code::is_weight_encoding_code(value))
}
fn ranges_overlap(left: u64, left_len: u64, right: u64, right_len: u64) -> bool {
    left.checked_add(left_len).is_some_and(|end| right < end)
        && right.checked_add(right_len).is_some_and(|end| left < end)
}

fn check_schema(hash: &ContentHash, expected: &str) -> ExecutionArtifactResult<()> {
    check_schema_version(hash, expected, 1)
}

fn check_schema_version(
    hash: &ContentHash,
    expected: &str,
    version: u32,
) -> ExecutionArtifactResult<()> {
    if hash.domain().name() != expected || hash.domain().version() != version {
        return Err(refusal("manifest hash schema is invalid"));
    }
    Ok(())
}
fn refusal(message: &str) -> ExecutionArtifactRefusal {
    ExecutionArtifactRefusal::Invalid {
        message: message.to_owned(),
    }
}

pub(crate) fn try_vec_with_capacity<T>(
    capacity: usize,
    message: &'static str,
) -> ExecutionArtifactResult<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(capacity)
        .map_err(|_| refusal(message))?;
    Ok(values)
}

struct Writer {
    bytes: Vec<u8>,
}
impl Writer {
    fn with_capacity(capacity: usize) -> ExecutionArtifactResult<Self> {
        let bytes = try_vec_with_capacity(capacity, "writer allocation failed")?;
        Ok(Self { bytes })
    }
    fn bytes(&mut self, v: &[u8]) {
        self.bytes.extend_from_slice(v);
    }
    fn u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }
    fn fixed_name(&mut self, s: &str, n: usize) -> ExecutionArtifactResult<()> {
        let mut a = try_vec_with_capacity(n, "writer name allocation failed")?;
        a.resize(n, 0);
        a.get_mut(..s.len())
            .ok_or_else(|| refusal("name too long"))?
            .copy_from_slice(s.as_bytes());
        self.bytes(&a);
        Ok(())
    }
    fn string_u16(&mut self, s: &str) -> ExecutionArtifactResult<()> {
        self.u16(s.len().try_into().map_err(|_| refusal("string too long"))?);
        self.bytes(s.as_bytes());
        Ok(())
    }
    fn hash(&mut self, h: &ContentHash) -> ExecutionArtifactResult<()> {
        if h.domain().name().len() > 32 {
            return Err(refusal("hash schema name is too long"));
        }
        self.bytes(h.digest());
        self.bytes(h.domain().name().as_bytes());
        for _ in 0..32 - h.domain().name().len() {
            self.bytes.push(0);
        }
        self.u32(h.domain().version());
        self.u32(h.domain().name().len() as u32);
        Ok(())
    }
}

pub(crate) fn checked_add(value: &mut usize, amount: usize) -> ExecutionArtifactResult<()> {
    *value = value
        .checked_add(amount)
        .ok_or_else(|| refusal("encoded length overflow"))?;
    Ok(())
}

pub(crate) fn checked_string_len(value: &mut usize, string: &str) -> ExecutionArtifactResult<()> {
    if string.len() > usize::from(u16::MAX) {
        return Err(refusal("string too long"));
    }
    checked_add(value, 2 + string.len())
}
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Reader<'a> {
    fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }
    fn take(&mut self, n: usize) -> ExecutionArtifactResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| refusal("manifest offset overflow"))?;
        let out = self
            .bytes
            .get(self.pos..end)
            .ok_or_else(|| refusal("manifest truncated"))?;
        self.pos = end;
        Ok(out)
    }
    fn u16(&mut self) -> ExecutionArtifactResult<u16> {
        Ok(u16::from_le_bytes(
            self.take(2)?
                .try_into()
                .map_err(|_| refusal("manifest integer width"))?,
        ))
    }
    fn u32(&mut self) -> ExecutionArtifactResult<u32> {
        Ok(u32::from_le_bytes(
            self.take(4)?
                .try_into()
                .map_err(|_| refusal("manifest integer width"))?,
        ))
    }
    fn u64(&mut self) -> ExecutionArtifactResult<u64> {
        Ok(u64::from_le_bytes(
            self.take(8)?
                .try_into()
                .map_err(|_| refusal("manifest integer width"))?,
        ))
    }
    fn string_u16(&mut self) -> ExecutionArtifactResult<String> {
        let n = self.u16()? as usize;
        if n > 256 {
            return Err(refusal("string too long"));
        }
        let bytes = self.take(n)?;
        let mut value = try_vec_with_capacity(n, "reader string allocation failed")?;
        value.extend_from_slice(bytes);
        String::from_utf8(value).map_err(|_| refusal("string is not utf8"))
    }
    fn name32(&mut self) -> ExecutionArtifactResult<String> {
        let bytes = self.take(32)?;
        let mut b = try_vec_with_capacity(32, "reader name allocation failed")?;
        b.extend_from_slice(bytes);
        let n = self.u32()?;
        if n > 32 {
            return Err(refusal("profile name too long"));
        }
        if b.get(n as usize..)
            .is_none_or(|tail| tail.iter().any(|x| *x != 0))
        {
            return Err(refusal("profile name padding"));
        }
        let prefix = b
            .get(..n as usize)
            .ok_or_else(|| refusal("profile name bounds"))?;
        let mut value = try_vec_with_capacity(n as usize, "reader name allocation failed")?;
        value.extend_from_slice(prefix);
        String::from_utf8(value).map_err(|_| refusal("profile name is not utf8"))
    }
    fn hash(&mut self) -> ExecutionArtifactResult<ContentHash> {
        let d = self
            .take(32)?
            .try_into()
            .map_err(|_| refusal("manifest hash width"))?;
        let name = self.take(32)?;
        let v = self.u32()?;
        let n = self.u32()? as usize;
        if n > 32
            || name
                .get(n..)
                .is_none_or(|tail| tail.iter().any(|x| *x != 0))
        {
            return Err(refusal("hash schema is invalid"));
        }
        let s = std::str::from_utf8(name.get(..n).ok_or_else(|| refusal("hash schema bounds"))?)
            .map_err(|_| refusal("hash schema is not utf8"))?;
        Ok(ContentHash::new(
            SchemaId::new(s, v).map_err(|_| refusal("hash schema is invalid"))?,
            d,
        ))
    }
}

pub const MAX_RESIDENT_PROFILE_BODY_BYTES: usize = 64 * 1024;
/// **The most format rows one recipe may carry**: `gemma4-text` version 4's twenty-six — its five
/// kept rows, one per MLX affine (bits, group) setting (ADR-0016 amendment of 2026-10-07, MLX
/// serving), the Quark MXFP4 profile's two resident rows (ADR-0012 amendment of 2026-12-07) and the
/// NVFP4 resident row (ADR-0012 amendment of 2026-12-11). A decoder reads no more before it has
/// compared them.
const MAX_RESIDENT_FORMAT_ROWS: u32 = 26;
pub const MAX_RESIDENT_PROFILE_METADATA_BYTES: usize = 4 * 1024 * 1024;
pub const RESIDENT_PROFILE_SCHEMA: &str = "tentaforge-amd-resident-profile";
pub const RESIDENT_PROFILE_SCHEMA_VERSION: u32 = 1;
const RESIDENT_PROFILE_DOMAIN: &[u8; 33] = b"tentaforge-amd-resident-profile/1";
const RESIDENT_PROFILE_SCHEMA_REF: &str = "tentaforge-profile-schema";
const DENSE_PROFILE_NAME: &str = "amd-dense-native";
const MIXED_PROFILE_NAME: &str = "amd-qwen38-mixed";
const NVFP4_PROFILE_NAME: &str = "amd-qwen36-nvfp4";
const QWEN3_DENSE_PROFILE_NAME: &str = "amd-qwen3-dense";
const LLAMA_BIDIRECTIONAL_PROFILE_NAME: &str = "amd-llama-bidirectional";
const QWEN35_HYBRID_PROFILE_NAME: &str = "qwen35-hybrid";
const GEMMA_EMBEDDING2_PROFILE_NAME: &str = "amd-gemma-embedding2";
const QWEN38_MXFP4_PROFILE_NAME: &str = "amd-qwen38-mxfp4";
const WHISPER_PROFILE_NAME: &str = "whisper-encoder-decoder";
const PIPER_PROFILE_NAME: &str = "piper-vits";
const VISION_PROFILE_NAME: &str = "qwen3vl-vision-tower";
const ROUTED_EXPERTS_PROFILE_NAME: &str = "routed-experts";
const QWEN3_ASR_PROFILE_NAME: &str = "qwen3-asr";
/// The routed-stream profile (ADR-0016 amendment of 2026-11-12, ADR-0068 §13.4): the device crate's
/// `stream_profile::NAME`, which `tenta-serving`'s test compares with this one.
pub const ROUTED_STREAM_PROFILE_NAME: &str = "qwen4-exp";
/// The post-norm cross-encoder's profile (ADR-0043 amendment of 2026-12-01): kind 15, every tensor `F32` as released.
pub const POST_NORM_PROFILE_NAME: &str = "post-norm-encoder";
/// Gemma 4's text decoder's profile (ADR-0016 amendment of 2026-12-02): kind 16, every tensor in its file's encoding.
pub const GEMMA4_TEXT_PROFILE_NAME: &str = "gemma4-text";
/// VoxCPM2's profile (ADR-0016 amendment of 2026-12-18, ADR-0071): kind 17, every 256-wide `Q8_0` matrix in the Q8 step,
/// every other tensor kept as stored.
pub const VOXCPM2_PROFILE_NAME: &str = "voxcpm2";
/// Muse Glimmer's text decoder's profile (ADR-0016 amendment of 2026-12-19): kind 18, every tensor in its file's encoding.
pub const MUSE_GLIMMER_TEXT_PROFILE_NAME: &str = "muse-glimmer-text";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResidentProfileKind {
    DenseNative,
    Qwen38Mixed,
    /// The mixed recurrence-and-attention model whose matrices are NVFP4: `qwen36-27b-NVFP4`. The
    /// same schedule, shape and interleaved layout as [`Self::Qwen38Mixed`]; a different encoding
    /// per tensor and a per-tensor scale record beside each scaled NVFP4 matrix.
    Qwen36Nvfp4Mixed,
    /// The dense `qwen3` model with `Q5_K` and `Q6_K` matrices and a head tied to its embedding:
    /// Jina embeddings v5 small and Qwen3-Reranker 0.6B (ADR-0016 amendment of 2026-10-04,
    /// TF-P02-079). The mixed engine's schedule with no recurrent layer: every layer full
    /// attention with Q/K norms, interleaved resident planes aligned to 256 bytes.
    Qwen3Dense,
    /// The Llama block run **bidirectionally**, every query over every key of its input: NVIDIA's
    /// llama-nemotron-embed-1b-v2 and llama-nemotron-rerank-1b-v2 converted to `Q8_0` (ADR-0016
    /// amendment of 2026-10-07, PM decision D, TF-P02-079). The mixed engine's schedule with no
    /// recurrent layer: every layer kind 2, no Q/K norms, a head tied to its `Q8_0` embedding,
    /// the Llama-3 rotary divisors as one F32 constant, interleaved resident planes aligned to
    /// 256 bytes.
    LlamaBidirectional,
    /// The small Qwen3.5 hybrids (`Qwen3.5-0.8B`, `-4B`; ADR-0016 amendment of 2026-10-06): the
    /// mixed schedule and layout of [`Self::Qwen38Mixed`] with its attention and recurrence geometry
    /// read from the file, `Q5_K` matrices resident as code 121, and the head tied to the embedding
    /// (resident once, interleaved `Q6_K`).
    Qwen35Hybrid,
    /// The EmbeddingGemma 2 text encoder with explicit full/sliding geometry, per-layer inputs
    /// and sandwich norms. The mean hidden state is projected on the serving host.
    GemmaEmbedding2,
    /// **Qwen 3.8 27B from AMD's Quark W4A4 export** (ADR-0016 amendment of 2026-10-16,
    /// TF-P02-095): the mixed schedule and shape of [`Self::Qwen38Mixed`], every matrix MXFP4
    /// resident as code 95 (136-byte steps: eight E8M0 scales then 128 bytes of E2M1 codes), the
    /// embedding and the head BF16 resident as code 71 (the bits as stored).
    Qwen38Mxfp4,
    /// **Whisper speech recognition** (ADR-0016 amendment of 2026-10-27, TF-P02-118): an encoder
    /// over a log-mel window and a decoder with cross-attention to it, the GGML file's
    /// half-precision matrices kept row-major as stored (code 2) and its `F32` tensors as
    /// constants; metadata version 3 carries the two stacks' geometry and the byte vocabulary.
    /// Schedule class 2.
    WhisperEncoderDecoder,
    /// **A Piper text-to-speech voice** (ADR-0016 amendment of 2026-11-01, TF-P02-082): a VITS
    /// graph's `F32` initializers kept as constants as the ONNX file stores them; metadata version
    /// 4 carries the voice block (rates, scales, the phoneme map and the convolution table). No
    /// layers, no regions, no seat. Schedule class 3.
    PiperVits,
    /// **The Qwen3-VL vision tower** (ADR-0016 amendment of 2026-11-01, ADR-0065): a
    /// `qwen3vl_merger` mmproj's `BF16` matrices kept row-major as stored (code 1) and its `F32`
    /// tensors as constants; metadata version 5 carries the vision block. No layer records and no
    /// regions; a seat holds the image rows of group 32. Schedule class 2, the Whisper encoder's.
    QwenVisionTower,
    /// **A mixture-of-experts text decoder** (ADR-0016 amendment of 2026-11-05, ADR-0066): full
    /// causal attention and a routed feed-forward a layer, every matrix interleaved as the mixed
    /// profile's rows keep it, a three-dimensional expert tensor resident as its experts' planes
    /// end to end; metadata version 6 carries the router record. Schedule class 4, a class of its
    /// own (owner decision of 2026-11-05), and the `decode-routed` binding schema.
    RoutedExperts,
    /// **Qwen3-ASR speech recognition** (ADR-0016 amendment of 2026-11-05, TF-P02-104): one model,
    /// the Qwen3 decoder's `Q8_0` layers beside an audio tower whose `BF16` matrices are kept
    /// row-major as stored (code 1) and whose other tensors are constants; metadata version 7
    /// carries the audio block. A seat holds the audio rows of group 32 (ABI 37). Schedule class 2.
    Qwen3Asr,
    /// **Qwen3.8-Flash-Next** (`qwen4-exp`, ADR-0016 amendment of 2026-11-12, ADR-0068): Gated
    /// DeltaNet and sparse attention over a four-branch residual stream, a routed feed-forward of
    /// 512 experts a layer whose experts are units in the `mxfp4-unit-r16` tile, dense MXFP4
    /// projections in the same tile, every other tensor BF16 as stored, an n-gram table read in
    /// place from its files; metadata version 8 carries the stream block. Kind 14 (13 is the
    /// transducer draft's), schedule class 5 and the `decode-routed-stream` binding schema.
    RoutedStream,
    /// **A post-norm cross-encoder** (ADR-0043 amendment of 2026-12-01, TF-P02-104): RoBERTa's block, LayerNorm with
    /// bias after each residual sum, biased products, a GELU feed-forward and learned absolute positions, every
    /// tensor `F32` as released (the Polish reranker). Its answer is the first position's final hidden state; the
    /// classifier stays on the host. Kind 15.
    PostNormEncoder,
    /// **Gemma 4's text decoder** (ADR-0016 amendment of 2026-12-02): causal attention over sliding layers of 512
    /// positions and full layers with a proportional rotary, the last layers reading an earlier layer's keys and values,
    /// per-layer embeddings, a gated GELU feed-forward whose width is the layer's, and a head tied to the word table
    /// under a soft-cap; every tensor kept in its file's encoding as stored (`Q4_0`, `Q6_K`, `F16`, `F32`). Metadata
    /// version 10 carries the per-layer table and the model's constants. The mixed engine's schedule (class 1) with no
    /// recurrence. Kind 16.
    Gemma4Text,
    /// **VoxCPM2** (ADR-0016 amendment of 2026-12-18, ADR-0071): a seated speech model of two MiniCPM-4 language
    /// models, a local encoder and a local DiT, an FSQ and an AudioVAE, stepped a patch at a time through group 51.
    /// Every `Q8_0` matrix whose rows are whole 256-value steps is resident in ADR-0016's Q8 step, rows interleaved by
    /// 32 and padded to 32; every other tensor (`Q8_0`, `F16`, `F32`) is kept as stored; all of them lie in the weights
    /// span, each on a 256-byte boundary. Metadata version 11 carries the VoxCPM2 block. Schedule class 6, a class of
    /// its own. Kind 17.
    VoxCpm2,
    /// **Muse Glimmer's text decoder** (ADR-0016 amendment of 2026-12-19): causal attention of one head width over
    /// sliding layers that rotate and full layers that rotate nothing, a normed embedding, weightless query and key norms
    /// stored as gains, a sigmoid-gated attention output, centred sandwich norms, a SiLU feed-forward and an untied head
    /// scaled inside its soft cap; every tensor kept in its file's encoding as stored (`Q4_K`, `F32`). Metadata version
    /// 13 carries the model's constants and the per-layer table. Gemma 4's text schedule (class 1) with no recurrence.
    /// Kind 18.
    MuseGlimmerText,
    /// Nano Preview target, GDP and sparse attention in explicit layer order.
    NemoChonkNano,
    /// **NemoChonk Nano's vision tower** (ADR-0016 amendment of 2026-12-23): a `pixtral` mmproj's thirty blocks of
    /// full attention under a two-axis rotary, a gated feed-forward, RMS norms, a merger that keeps the channel first
    /// and a break row between the merged rows; every tensor kept in its file's encoding as stored. Metadata version 15
    /// carries the vision block. No layer records and no regions. Schedule class 2, the other tower's. Kind 20.
    NemoChonkVision,
}

impl ResidentProfileKind {
    fn code(self) -> u32 {
        match self {
            Self::DenseNative => 0,
            Self::Qwen38Mixed => 1,
            Self::Qwen36Nvfp4Mixed => 2,
            Self::Qwen3Dense => 3,
            Self::LlamaBidirectional => 4,
            Self::Qwen35Hybrid => 5,
            Self::GemmaEmbedding2 => 6,
            Self::Qwen38Mxfp4 => 7,
            Self::WhisperEncoderDecoder => 8,
            Self::PiperVits => 9,
            Self::QwenVisionTower => 10,
            Self::RoutedExperts => 11,
            Self::Qwen3Asr => 12,
            Self::RoutedStream => 14,
            Self::PostNormEncoder => 15,
            Self::Gemma4Text => 16,
            Self::VoxCpm2 => 17,
            Self::MuseGlimmerText => 18,
            Self::NemoChonkNano => 19,
            Self::NemoChonkVision => 20,
        }
    }

    fn from_code(value: u32) -> ExecutionArtifactResult<Self> {
        match value {
            0 => Ok(Self::DenseNative),
            1 => Ok(Self::Qwen38Mixed),
            2 => Ok(Self::Qwen36Nvfp4Mixed),
            3 => Ok(Self::Qwen3Dense),
            4 => Ok(Self::LlamaBidirectional),
            5 => Ok(Self::Qwen35Hybrid),
            6 => Ok(Self::GemmaEmbedding2),
            7 => Ok(Self::Qwen38Mxfp4),
            8 => Ok(Self::WhisperEncoderDecoder),
            9 => Ok(Self::PiperVits),
            10 => Ok(Self::QwenVisionTower),
            11 => Ok(Self::RoutedExperts),
            12 => Ok(Self::Qwen3Asr),
            14 => Ok(Self::RoutedStream),
            15 => Ok(Self::PostNormEncoder),
            16 => Ok(Self::Gemma4Text),
            17 => Ok(Self::VoxCpm2),
            18 => Ok(Self::MuseGlimmerText),
            19 => Ok(Self::NemoChonkNano),
            20 => Ok(Self::NemoChonkVision),
            _ => Err(refusal("resident profile kind is unknown")),
        }
    }

    /// Whether the profile describes the mixed recurrence-and-attention schedule: every fourth layer
    /// full attention, the rest recurrent, interleaved resident planes aligned to 256 bytes.
    #[must_use]
    pub const fn is_mixed(self) -> bool {
        match self {
            Self::DenseNative
            | Self::Qwen3Dense
            | Self::LlamaBidirectional
            | Self::GemmaEmbedding2
            | Self::WhisperEncoderDecoder
            | Self::PiperVits
            | Self::QwenVisionTower
            | Self::RoutedExperts
            | Self::Qwen3Asr
            | Self::RoutedStream
            | Self::PostNormEncoder
            | Self::Gemma4Text
            | Self::VoxCpm2
            | Self::MuseGlimmerText
            | Self::NemoChonkNano
            | Self::NemoChonkVision => false,
            Self::Qwen38Mixed | Self::Qwen36Nvfp4Mixed | Self::Qwen35Hybrid | Self::Qwen38Mxfp4 => {
                true
            }
        }
    }

    /// Whether resident planes are interleaved in groups of 32 rows and every weight in the
    /// arena starts on a 256-byte boundary: the mixed profiles' layout, which the dense `qwen3`
    /// and the Llama bidirectional profiles share. `amd-dense-native` stores its planes
    /// row-major and packed, and `whisper-encoder-decoder` row-major as its file stores them.
    #[must_use]
    pub const fn interleaves(self) -> bool {
        !matches!(
            self,
            Self::DenseNative
                | Self::WhisperEncoderDecoder
                | Self::PiperVits
                | Self::QwenVisionTower
                | Self::RoutedStream
                | Self::PostNormEncoder
                | Self::Gemma4Text
                | Self::VoxCpm2
                | Self::MuseGlimmerText
                | Self::NemoChonkNano
                | Self::NemoChonkVision
        )
    }

    /// Whether the mixed engine runs the profile (schedule class 1). Everything but
    /// `amd-dense-native`, which Bielik's dense engine runs.
    #[must_use]
    pub const fn schedule_class(self) -> u32 {
        match self {
            Self::DenseNative => 0,
            Self::Qwen38Mixed
            | Self::Qwen36Nvfp4Mixed
            | Self::Qwen3Dense
            | Self::LlamaBidirectional
            | Self::Qwen35Hybrid
            | Self::GemmaEmbedding2
            | Self::Qwen38Mxfp4
            // the text encoders' schedule: one bidirectional pass an input, answered by the encode word
            | Self::PostNormEncoder
            // Gemma 4's causal decoder: the mixed engine with no recurrent layer
            | Self::Gemma4Text
            // Muse Glimmer's causal decoder: Gemma 4's text schedule (ADR-0016 amendment of 2026-12-19)
            | Self::MuseGlimmerText => 1,
            Self::NemoChonkNano => 7,
            // The encoder-decoder speech schedule (ADR-0060), which the vision towers share
            // (ADR-0065 §1).
            Self::WhisperEncoderDecoder
            | Self::QwenVisionTower
            | Self::Qwen3Asr
            | Self::NemoChonkVision => 2,
            // The voice schedule (ADR-0016 amendment of 2026-11-01).
            Self::PiperVits => 3,
            // The routed-experts schedule (ADR-0016 amendment of 2026-11-05).
            Self::RoutedExperts => 4,
            // The routed-stream schedule (ADR-0016 amendment of 2026-11-12).
            Self::RoutedStream => 5,
            // The speech-patch schedule (ADR-0016 amendment of 2026-12-18).
            Self::VoxCpm2 => 6,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentFormatRecipe {
    pub source_encoding: u32,
    pub destination_encoding: u32,
    pub block_elements: u32,
    pub block_bytes: u32,
    pub interleave_rows: u32,
    pub row_padding_multiple: u32,
    pub scale_prefix_bytes: u32,
    pub value_bytes: u32,
    pub padding_byte: u8,
    pub group_shift: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentRecipe {
    pub recipe_kind: u32,
    pub formats: Vec<ResidentFormatRecipe>,
    pub recipe_flags: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentProfileBody {
    pub body_version: u32,
    pub profile_kind: ResidentProfileKind,
    pub schema_name: String,
    pub schema_version: u32,
    pub recipes: Vec<ResidentRecipe>,
}

impl ResidentProfileBody {
    pub fn encode(&self) -> ExecutionArtifactResult<Vec<u8>> {
        self.validate()?;
        let encoded_len = resident_profile_encoded_len(self)?;
        let mut writer = Writer::with_capacity(encoded_len)?;
        writer.bytes(RESIDENT_PROFILE_DOMAIN);
        writer.u32(self.body_version);
        writer.u32(self.profile_kind.code());
        writer.u16(
            self.schema_name
                .len()
                .try_into()
                .map_err(|_| refusal("resident schema name is too long"))?,
        );
        writer.bytes(self.schema_name.as_bytes());
        writer.u32(self.schema_version);
        writer.u32(self.recipes.len() as u32);
        for recipe in &self.recipes {
            writer.u32(recipe.recipe_kind);
            writer.u32(recipe.formats.len() as u32);
            for format in &recipe.formats {
                writer.u32(format.source_encoding);
                writer.u32(format.destination_encoding);
                writer.u32(format.block_elements);
                writer.u32(format.block_bytes);
                writer.u32(format.interleave_rows);
                writer.u32(format.row_padding_multiple);
                writer.u32(format.scale_prefix_bytes);
                writer.u32(format.value_bytes);
                writer.bytes(&[format.padding_byte]);
                writer.u32(format.group_shift);
            }
            writer.u32(recipe.recipe_flags);
        }
        if writer.bytes.len() != encoded_len {
            return Err(refusal("resident profile encoded length is inconsistent"));
        }
        Ok(writer.bytes)
    }

    fn validate(&self) -> ExecutionArtifactResult<()> {
        if self.body_version != 1
            || self.schema_name != RESIDENT_PROFILE_SCHEMA
            || self.schema_version != RESIDENT_PROFILE_SCHEMA_VERSION
            || self.recipes.len() != 1
        {
            return Err(refusal("resident profile header is not canonical"));
        }
        let recipe = self
            .recipes
            .first()
            .ok_or_else(|| refusal("resident recipe is missing"))?;
        let (recipe_kind, expected) = profile_recipe(self.profile_kind);
        // two kinds have two registered rows lists: the vision tower's version 1 (BF16) and version 2 (BF16, F16, raw
        // Q8_0), and the routed stream's version 1 (the converted Flash-Next artifact) and version 3 (a stored member's
        // encodings kept as stored, a GGUF's or an MLX release's)
        let widened = (self.profile_kind == ResidentProfileKind::QwenVisionTower
            && recipe.formats.as_slice() == vision_quantized_format_recipes().as_slice())
            || (self.profile_kind == ResidentProfileKind::RoutedStream
                && recipe.formats.as_slice() == stream_stored_format_recipes().as_slice());
        if recipe.recipe_kind != recipe_kind
            || recipe.recipe_flags != 0
            || (recipe.formats.as_slice() != expected.as_slice() && !widened)
        {
            return Err(refusal("resident recipe is not canonical"));
        }
        Ok(())
    }
}

fn resident_profile_encoded_len(body: &ResidentProfileBody) -> ExecutionArtifactResult<usize> {
    let mut length = 33 + 4 + 4 + 2 + body.schema_name.len() + 4 + 4;
    for recipe in &body.recipes {
        checked_add(&mut length, 8)?;
        checked_add(
            &mut length,
            recipe
                .formats
                .len()
                .checked_mul(37)
                .ok_or_else(|| refusal("resident profile encoded length overflow"))?,
        )?;
        checked_add(&mut length, 4)?;
    }
    if length > MAX_RESIDENT_PROFILE_BODY_BYTES {
        return Err(refusal("resident profile body exceeds limit"));
    }
    Ok(length)
}

pub fn decode_resident_profile_body(bytes: &[u8]) -> ExecutionArtifactResult<ResidentProfileBody> {
    if bytes.len() > MAX_RESIDENT_PROFILE_BODY_BYTES {
        return Err(refusal("resident profile body exceeds limit"));
    }
    let mut reader = Reader { bytes, pos: 0 };
    if reader.take(RESIDENT_PROFILE_DOMAIN.len())? != RESIDENT_PROFILE_DOMAIN {
        return Err(refusal("resident profile domain is invalid"));
    }
    let body_version = reader.u32()?;
    let profile_kind = ResidentProfileKind::from_code(reader.u32()?)?;
    let schema_name_len = reader.u16()? as usize;
    if schema_name_len > 64 {
        return Err(refusal("resident schema name exceeds limit"));
    }
    let schema_name_bytes = reader.take(schema_name_len)?;
    let mut schema_name_value =
        try_vec_with_capacity(schema_name_len, "resident schema name allocation failed")?;
    schema_name_value.extend_from_slice(schema_name_bytes);
    let schema_name = String::from_utf8(schema_name_value)
        .map_err(|_| refusal("resident schema name is not utf8"))?;
    let schema_version = reader.u32()?;
    let recipe_count = reader.u32()?;
    if recipe_count != 1 {
        return Err(refusal("resident recipe count is not one"));
    }
    let mut recipes = try_vec_with_capacity(recipe_count as usize, "recipe allocation failed")?;
    for _ in 0..recipe_count {
        let recipe_kind = reader.u32()?;
        let format_count = reader.u32()?;
        if format_count > MAX_RESIDENT_FORMAT_ROWS {
            return Err(refusal("resident format count exceeds limit"));
        }
        let mut formats = try_vec_with_capacity(format_count as usize, "format allocation failed")?;
        for _ in 0..format_count {
            let format = ResidentFormatRecipe {
                source_encoding: reader.u32()?,
                destination_encoding: reader.u32()?,
                block_elements: reader.u32()?,
                block_bytes: reader.u32()?,
                interleave_rows: reader.u32()?,
                row_padding_multiple: reader.u32()?,
                scale_prefix_bytes: reader.u32()?,
                value_bytes: reader.u32()?,
                padding_byte: reader
                    .take(1)?
                    .first()
                    .copied()
                    .ok_or_else(|| refusal("resident padding byte is truncated"))?,
                group_shift: reader.u32()?,
            };
            formats.push(format);
        }
        recipes.push(ResidentRecipe {
            recipe_kind,
            formats,
            recipe_flags: reader.u32()?,
        });
    }
    if reader.pos != bytes.len() {
        return Err(refusal("resident profile has trailing bytes"));
    }
    let body = ResidentProfileBody {
        body_version,
        profile_kind,
        schema_name,
        schema_version,
        recipes,
    };
    body.validate()?;
    Ok(body)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentProfile {
    pub name: &'static str,
    pub version: u32,
    pub body: &'static [u8],
    pub body_hash: ContentHash,
    pub schema_ref: ContentHash,
}

impl ResidentProfile {
    pub fn descriptor(&self) -> ProfileDescriptor {
        ProfileDescriptor {
            name: self.name.to_owned(),
            version: self.version,
            body_hash: self.body_hash.clone(),
            schema_ref: self.schema_ref.clone(),
        }
    }

    pub fn decode_body(&self) -> ExecutionArtifactResult<ResidentProfileBody> {
        let expected = ContentHash::new(
            SchemaId::new(RESIDENT_PROFILE_SCHEMA, RESIDENT_PROFILE_SCHEMA_VERSION)
                .map_err(|_| refusal("resident profile schema is invalid"))?,
            Sha256::digest(self.body).into(),
        );
        if expected != self.body_hash {
            return Err(refusal("resident profile body hash does not match"));
        }
        decode_resident_profile_body(self.body)
    }
}

pub const NEMOCHONK_PROFILE_NAME: &str = "nemochonk-nano";
const NEMOCHONK_PROFILE_HASH: &str =
    "b733dd4f8816e0454c803b478709a1676249bffef5b1aa0ea624e2734f3e8aa4";
/// GGML type, resident encoding, elements and bytes per block in ADR-0013 order.
const NEMOCHONK_FORMATS: [(u32, u32, u32, u32); 14] = [
    (0, 0, 1, 4),
    (8, 9, 32, 34),
    (12, 3, 256, 144),
    (13, 120, 256, 176),
    (14, 4, 256, 210),
    (16, 148, 256, 66),
    (17, 150, 256, 74),
    (18, 154, 256, 98),
    (19, 158, 256, 50),
    (21, 156, 256, 110),
    (22, 152, 256, 82),
    (23, 132, 256, 136),
    (30, 1, 1, 2),
    (39, 180, 32, 17),
];

/// NemoChonk Nano's vision tower's profile (ADR-0016 amendment of 2026-12-23): kind 20, every tensor in its file's encoding.
pub const NEMOCHONK_VISION_PROFILE_NAME: &str = "nemochonk-vision-tower";
/// The SHA-256 of its body (`goldens/nemochonk-vision-tower-v1.bin`).
const NEMOCHONK_VISION_PROFILE_HASH: &str =
    "82f955b60a5a1f6cb6d1790e94b944d5677a055c51d567a7bbf3fe4182a720e9";
/// The storage a Nano tower's tensors may have, as [`NEMOCHONK_FORMATS`] states a row: `F32`, `Q8_0`, `Q4_K`, `Q5_K`,
/// `Q6_K`, `IQ4_XS`, `BF16`, and `F16`, which the text model's files never hold.
const NEMOCHONK_VISION_FORMATS: [(u32, u32, u32, u32); 8] = [
    (0, 0, 1, 4),
    (1, 2, 1, 2),
    (8, 9, 32, 34),
    (12, 3, 256, 144),
    (13, 120, 256, 176),
    (14, 4, 256, 210),
    (23, 132, 256, 136),
    (30, 1, 1, 2),
];

pub fn resident_profiles() -> ExecutionArtifactResult<&'static [ResidentProfile; 22]> {
    static PROFILES: std::sync::OnceLock<ExecutionArtifactResult<[ResidentProfile; 22]>> =
        std::sync::OnceLock::new();
    PROFILES
        .get_or_init(|| {
            let dense_body = fixed_profile_body(ResidentProfileKind::DenseNative)?;
            let mixed_body = fixed_profile_body(ResidentProfileKind::Qwen38Mixed)?;
            let nvfp4_body = fixed_profile_body(ResidentProfileKind::Qwen36Nvfp4Mixed)?;
            let qwen3_body = fixed_profile_body(ResidentProfileKind::Qwen3Dense)?;
            let llama_bidirectional_body =
                fixed_profile_body(ResidentProfileKind::LlamaBidirectional)?;
            let qwen35_body = fixed_profile_body(ResidentProfileKind::Qwen35Hybrid)?;
            let gemma_body = fixed_profile_body(ResidentProfileKind::GemmaEmbedding2)?;
            let mxfp4_body = fixed_profile_body(ResidentProfileKind::Qwen38Mxfp4)?;
            let whisper_body = fixed_profile_body(ResidentProfileKind::WhisperEncoderDecoder)?;
            let piper_body = fixed_profile_body(ResidentProfileKind::PiperVits)?;
            let vision_body = fixed_profile_body(ResidentProfileKind::QwenVisionTower)?;
            let vision_quantized_body = fixed_vision_quantized_body()?;
            let routed_body = fixed_profile_body(ResidentProfileKind::RoutedExperts)?;
            let asr_body = fixed_profile_body(ResidentProfileKind::Qwen3Asr)?;
            let stream_body = fixed_profile_body(ResidentProfileKind::RoutedStream)?;
            let stream_stored_body = fixed_stream_stored_body()?;
            let post_norm_body = fixed_profile_body(ResidentProfileKind::PostNormEncoder)?;
            let gemma4_body = fixed_profile_body(ResidentProfileKind::Gemma4Text)?;
            Ok([
                ResidentProfile {
                    name: DENSE_PROFILE_NAME,
                    version: 1,
                    body: dense_body,
                    body_hash: profile_hash(
                        "33d6105860bd6bd45d7abd495661181ce08e901dd6d6d9261fa7a7c018eb32b0",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                ResidentProfile {
                    name: MIXED_PROFILE_NAME,
                    version: 1,
                    body: mixed_body,
                    body_hash: profile_hash(
                        "42a8782e9ee13102139ca9f82e6d144a02178e24e6646d5c6e6dd75c423cff59",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                ResidentProfile {
                    name: NVFP4_PROFILE_NAME,
                    version: 1,
                    body: nvfp4_body,
                    body_hash: profile_hash(
                        "70f98ee65a503944a20d1f494a90d09cc60bf5060d9ba5de833f31be89715fa1",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // Version 2 (ADR-0016 amendment of 2026-10-06): the `Q8_0` row joins the `Q6_K`
                // and `Q5_K` rows, for the files converted from pinned safetensors releases.
                // Version 3 (amendment of 2026-10-07, MLX serving): one row per MLX affine
                // setting, for the files converted exactly from pinned MLX releases.
                ResidentProfile {
                    name: QWEN3_DENSE_PROFILE_NAME,
                    version: 3,
                    body: qwen3_body,
                    body_hash: profile_hash(
                        "ee85847cc6cea99b4091dcd09af914679aee10408e1d2a1db26690e0f48e05f7",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-10-07 (PM decision D): the Llama bidirectional
                // encoders, one `Q8_0` row.
                ResidentProfile {
                    name: LLAMA_BIDIRECTIONAL_PROFILE_NAME,
                    version: 1,
                    body: llama_bidirectional_body,
                    body_hash: profile_hash(
                        "00189f82228c2f1a6d434a5e6cbf06dfc57adcc16998560db491788483d52665",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-10-06: the small Qwen3.5 hybrids (TF-P02-077).
                ResidentProfile {
                    name: QWEN35_HYBRID_PROFILE_NAME,
                    version: 1,
                    body: qwen35_body,
                    body_hash: profile_hash(
                        "1587e91908677e8f8614316032037ba944b49a26849a962d461a12eda0844aa1",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // Version 1 (ADR-0016 amendment of 2026-10-07): the `Q8_0` row alone. Version 2
                // (implemented 2026-10-15, TF-P02-089): the `Q8_0` row and the three K-quant rows
                // of the `unsloth` `UD-Q*_K_XL` files, `Q4_K`, `Q6_K` and `Q5_K`. Version 3
                // (2026-10-15): the four MLX affine rows of the `mlx-community` repositories.
                ResidentProfile {
                    name: GEMMA_EMBEDDING2_PROFILE_NAME,
                    version: 3,
                    body: gemma_body,
                    body_hash: profile_hash(
                        "6b7e9c2c3e4f5e3129c13950abfa5b348ff3e8c9e52fbe75d43022c0eab051ab",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-10-16 (TF-P02-095): the Quark W4A4 MXFP4 export.
                ResidentProfile {
                    name: QWEN38_MXFP4_PROFILE_NAME,
                    version: 1,
                    body: mxfp4_body,
                    body_hash: profile_hash(
                        "778b84439d9420aed61ad03a161e6ee1a3f26610acd4502d7fe3661bf7728b4a",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-10-27 (TF-P02-118): Whisper, one `fp16` row-major row.
                ResidentProfile {
                    name: WHISPER_PROFILE_NAME,
                    version: 1,
                    body: whisper_body,
                    body_hash: profile_hash(
                        "870234427df5a6198fc4886f4d5cfb5513ee5d6f6b4d1ab8e962e2e63c84963a",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-11-01 (TF-P02-082): Piper voices, one `F32` row.
                ResidentProfile {
                    name: PIPER_PROFILE_NAME,
                    version: 1,
                    body: piper_body,
                    body_hash: profile_hash(
                        "71fd565602ba62f02c5a7652cc9b38a8de4f7a3f0b2c2c9128a8e84ac9f67e17",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-11-01 (ADR-0065): the Qwen3-VL vision tower, one
                // `BF16` row-major row.
                ResidentProfile {
                    name: VISION_PROFILE_NAME,
                    version: 1,
                    body: vision_body,
                    body_hash: profile_hash(
                        "5e5a825801100febf9f415a6e9a2b42cdaeb5295797fedb096f14dda8f588a2b",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // Version 2 of the same profile: the mmproj files in circulation keep most matrices
                // as raw `Q8_0` and the ones whose rows are not a multiple of 32 as `F16`.
                ResidentProfile {
                    name: VISION_PROFILE_NAME,
                    version: 2,
                    body: vision_quantized_body,
                    body_hash: profile_hash(
                        "fdace6ff28e5e7d161c05bc3b5a22335c24cfd7b8a0f366aac79dfac95b59039",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-11-05 (ADR-0066): the routed-experts decoders, the
                // mixed profile's `Q4_K` and `Q6_K` rows.
                ResidentProfile {
                    name: ROUTED_EXPERTS_PROFILE_NAME,
                    version: 1,
                    body: routed_body,
                    body_hash: profile_hash(
                        "6c47534da14acfd87c7ebb09653389099ff25ae1dee1e7845af6102a17d32bfe",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-11-05 (TF-P02-104): Qwen3-ASR, the dense decoder's
                // `Q8_0` row and the audio tower's `BF16` row.
                ResidentProfile {
                    name: QWEN3_ASR_PROFILE_NAME,
                    version: 1,
                    body: asr_body,
                    body_hash: profile_hash(
                        "ce8cfb5f50a453bdbf7304dcad1862a5206396c83194c1cd3a1af965e7a0b050",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-11-12 (ADR-0068): Qwen3.8-Flash-Next, BF16 as stored,
                // the expert units and the dense MXFP4 matrices in the `mxfp4-unit-r16` tile.
                ResidentProfile {
                    name: ROUTED_STREAM_PROFILE_NAME,
                    version: 1,
                    body: stream_body,
                    body_hash: profile_hash(
                        "69e5c66060f66dc6757bb175adde2d28ed2eea696e6e6724a8d2eebd0dcdee75",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // Version 3 of the same profile (ADR-0068 amendment of 2026-12-09, profile version 3; version 2 of
                // 2026-12-08 is replaced): a member kept as stored, a llama.cpp `qwen4exp` GGUF or an MLX release, every
                // tensor in its file's encoding (`F32`, `BF16`, `F16`, `Q4_K`, `Q6_K`, `Q8_0`, MLX affine code words), the
                // source's form in the stream block. Version 1 stays beside it for the converted Flash-Next artifact, as
                // the vision tower's two versions do.
                ResidentProfile {
                    name: ROUTED_STREAM_PROFILE_NAME,
                    version: 3,
                    body: stream_stored_body,
                    body_hash: profile_hash(STREAM_STORED_PROFILE_HASH)?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0043 amendment of 2026-12-01: the post-norm cross-encoder, one `F32` row.
                ResidentProfile {
                    name: POST_NORM_PROFILE_NAME,
                    version: 1,
                    body: post_norm_body,
                    body_hash: profile_hash(
                        "a9c5c42bfe92383d5781c28aa6f194731076bc5c2b219fc1137a5631570658b1",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-12-02: Gemma 4's text decoder, four rows kept as stored. Version 2
                // (2026-12-07, MLX releases): the `BF16` vectors kept and the MLX affine rows. Version 3 (2026-12-07,
                // AMD's Quark MXFP4 release, ADR-0012 amendment of 2026-12-07): the BF16 and MXFP4 resident rows.
                // Version 4 (2026-12-11, NVIDIA's ModelOpt NVFP4 release, ADR-0012 amendment of 2026-12-11): the NVFP4
                // resident row.
                ResidentProfile {
                    name: GEMMA4_TEXT_PROFILE_NAME,
                    version: 4,
                    body: gemma4_body,
                    body_hash: profile_hash(
                        "e64c6b118890f25012499a3a81ef9f0068a7ce11681a5853c34a8af2902d1668",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-12-18: VoxCPM2, the Q8 step and three rows kept as stored. Version 2
                // (2026-12-18, the `Q4_K` release): the `Q4_K` step, and `Q4_K` and `Q4_0` kept. Version 3 (2026-12-18,
                // the MLX int4 release): the affine layout at 4 bits and a group of 64 in half pairs, and an affine
                // matrix's code words kept.
                ResidentProfile {
                    name: VOXCPM2_PROFILE_NAME,
                    version: 3,
                    body: fixed_profile_body(ResidentProfileKind::VoxCpm2)?,
                    body_hash: profile_hash(
                        "06c0d05d9fa353001fc2d82dcbc7e889ff437773e9f4d5d30f527652362ce5a6",
                    )?,
                    schema_ref: profile_schema_ref()?,
                },
                // ADR-0016 amendment of 2026-12-19: Muse Glimmer's text decoder, two rows kept as stored.
                ResidentProfile {
                    name: MUSE_GLIMMER_TEXT_PROFILE_NAME,
                    version: 1,
                    body: fixed_profile_body(ResidentProfileKind::MuseGlimmerText)?,
                    body_hash: profile_hash(MUSE_GLIMMER_TEXT_PROFILE_HASH)?,
                    schema_ref: profile_schema_ref()?,
                },
                ResidentProfile {
                    name: NEMOCHONK_PROFILE_NAME,
                    version: 1,
                    body: fixed_profile_body(ResidentProfileKind::NemoChonkNano)?,
                    body_hash: profile_hash(NEMOCHONK_PROFILE_HASH)?,
                    schema_ref: profile_schema_ref()?,
                },
                ResidentProfile {
                    name: NEMOCHONK_VISION_PROFILE_NAME,
                    version: 1,
                    body: fixed_profile_body(ResidentProfileKind::NemoChonkVision)?,
                    body_hash: profile_hash(NEMOCHONK_VISION_PROFILE_HASH)?,
                    schema_ref: profile_schema_ref()?,
                },
            ])
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// The one recipe kind and format table each profile kind is fixed to.
fn profile_recipe(profile_kind: ResidentProfileKind) -> (u32, Vec<ResidentFormatRecipe>) {
    match profile_kind {
        ResidentProfileKind::DenseNative => (0, dense_format_recipes()),
        ResidentProfileKind::Qwen38Mixed => (1, mixed_format_recipes()),
        ResidentProfileKind::Qwen36Nvfp4Mixed => (2, nvfp4_format_recipes()),
        ResidentProfileKind::Qwen3Dense => (3, qwen3_format_recipes()),
        ResidentProfileKind::LlamaBidirectional => (4, q8_format_recipes()),
        ResidentProfileKind::Qwen35Hybrid => (5, qwen35_format_recipes()),
        ResidentProfileKind::GemmaEmbedding2 => (6, gemma_format_recipes()),
        ResidentProfileKind::Qwen38Mxfp4 => (7, mxfp4_format_recipes()),
        ResidentProfileKind::WhisperEncoderDecoder => (8, whisper_format_recipes()),
        ResidentProfileKind::PiperVits => (9, piper_format_recipes()),
        ResidentProfileKind::QwenVisionTower => (10, vision_format_recipes()),
        ResidentProfileKind::RoutedExperts => (11, moe_format_recipes()),
        ResidentProfileKind::Qwen3Asr => (12, asr_format_recipes()),
        ResidentProfileKind::RoutedStream => (14, stream_format_recipes()),
        ResidentProfileKind::PostNormEncoder => (15, post_norm_format_recipes()),
        ResidentProfileKind::Gemma4Text => (16, gemma4_format_recipes()),
        ResidentProfileKind::VoxCpm2 => (17, vox_format_recipes()),
        ResidentProfileKind::MuseGlimmerText => (18, muse_glimmer_format_recipes()),
        ResidentProfileKind::NemoChonkNano => (19, kept_format_recipes(&NEMOCHONK_FORMATS)),
        ResidentProfileKind::NemoChonkVision => {
            (20, kept_format_recipes(&NEMOCHONK_VISION_FORMATS))
        }
    }
}

/// One row a storage of `formats`, each kept as its file stores it.
fn kept_format_recipes(formats: &[(u32, u32, u32, u32)]) -> Vec<ResidentFormatRecipe> {
    formats
        .iter()
        .map(|&(_, code, e, b)| ResidentFormatRecipe {
            source_encoding: code,
            destination_encoding: code,
            block_elements: e,
            block_bytes: b,
            interleave_rows: 1,
            row_padding_multiple: 1,
            scale_prefix_bytes: 0,
            value_bytes: b,
            padding_byte: 0,
            group_shift: 0,
        })
        .collect()
}

fn fixed_profile_body(profile_kind: ResidentProfileKind) -> ExecutionArtifactResult<&'static [u8]> {
    let (recipe_kind, formats) = profile_recipe(profile_kind);
    let body = ResidentProfileBody {
        body_version: 1,
        profile_kind,
        schema_name: RESIDENT_PROFILE_SCHEMA.to_owned(),
        schema_version: RESIDENT_PROFILE_SCHEMA_VERSION,
        recipes: vec![ResidentRecipe {
            recipe_kind,
            formats,
            recipe_flags: 0,
        }],
    }
    .encode()?;
    Ok(Box::leak(body.into_boxed_slice()))
}

/// The SHA-256 of `qwen4-exp` version 3's body (`goldens/qwen4-exp-v3.bin`).
const STREAM_STORED_PROFILE_HASH: &str =
    "409b70d4093b380ee859956654629351f55ce805fd6f5619eff496db23ed0154";

/// The body of `qwen4-exp` version 3: the routed-stream kind with the stored member's kept rows
/// ([`stream_stored_format_recipes`]).
fn fixed_stream_stored_body() -> ExecutionArtifactResult<&'static [u8]> {
    let (recipe_kind, _) = profile_recipe(ResidentProfileKind::RoutedStream);
    let body = ResidentProfileBody {
        body_version: 1,
        profile_kind: ResidentProfileKind::RoutedStream,
        schema_name: RESIDENT_PROFILE_SCHEMA.to_owned(),
        schema_version: RESIDENT_PROFILE_SCHEMA_VERSION,
        recipes: vec![ResidentRecipe {
            recipe_kind,
            formats: stream_stored_format_recipes(),
            recipe_flags: 0,
        }],
    }
    .encode()?;
    Ok(Box::leak(body.into_boxed_slice()))
}

/// The body of `qwen3vl-vision-tower` version 2: the vision kind with its three-row recipe.
fn fixed_vision_quantized_body() -> ExecutionArtifactResult<&'static [u8]> {
    let (recipe_kind, _) = profile_recipe(ResidentProfileKind::QwenVisionTower);
    let body = ResidentProfileBody {
        body_version: 1,
        profile_kind: ResidentProfileKind::QwenVisionTower,
        schema_name: RESIDENT_PROFILE_SCHEMA.to_owned(),
        schema_version: RESIDENT_PROFILE_SCHEMA_VERSION,
        recipes: vec![ResidentRecipe {
            recipe_kind,
            formats: vision_quantized_format_recipes(),
            recipe_flags: 0,
        }],
    }
    .encode()?;
    Ok(Box::leak(body.into_boxed_slice()))
}

pub fn lookup_resident_profile(
    reference: &ProfileDescriptor,
) -> ExecutionArtifactResult<&'static ResidentProfile> {
    let profile = resident_profiles()?
        .iter()
        .find(|candidate| candidate.descriptor() == *reference)
        .ok_or_else(|| refusal("resident profile reference is not registered"))?;
    profile.decode_body()?;
    Ok(profile)
}

fn profile_hash(hex: &str) -> ExecutionArtifactResult<ContentHash> {
    if hex.len() != 64 {
        return Err(refusal("resident profile hash width is invalid"));
    }
    let mut digest = [0_u8; 32];
    for (index, pair) in hex.as_bytes().as_chunks::<2>().0.iter().enumerate() {
        let high = pair
            .first()
            .copied()
            .ok_or_else(|| refusal("resident profile hash is truncated"))?;
        let low = pair
            .get(1)
            .copied()
            .ok_or_else(|| refusal("resident profile hash is truncated"))?;
        let value = (hex_value(high), hex_value(low));
        if !is_hex(high) || !is_hex(low) {
            return Err(refusal("resident profile hash is not hexadecimal"));
        }
        *digest
            .get_mut(index)
            .ok_or_else(|| refusal("resident profile hash is too long"))? =
            (value.0 << 4) | value.1;
    }
    Ok(ContentHash::new(
        SchemaId::new(RESIDENT_PROFILE_SCHEMA, RESIDENT_PROFILE_SCHEMA_VERSION)
            .map_err(|_| refusal("resident profile schema is invalid"))?,
        digest,
    ))
}

fn profile_schema_ref() -> ExecutionArtifactResult<ContentHash> {
    Ok(ContentHash::new(
        SchemaId::new(RESIDENT_PROFILE_SCHEMA_REF, 1)
            .map_err(|_| refusal("resident profile schema reference is invalid"))?,
        Sha256::digest(b"tentaforge-amd-resident-profile/1").into(),
    ))
}

fn hex_value(value: u8) -> u8 {
    match value {
        b'0'..=b'9' => value - b'0',
        b'a'..=b'f' => value - b'a' + 10,
        _ => 0,
    }
}

fn is_hex(value: u8) -> bool {
    matches!(value, b'0'..=b'9' | b'a'..=b'f')
}

fn dense_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![
        ResidentFormatRecipe {
            source_encoding: 3,
            destination_encoding: 3,
            block_elements: 256,
            block_bytes: 144,
            interleave_rows: 1,
            row_padding_multiple: 1,
            scale_prefix_bytes: 0,
            value_bytes: 144,
            padding_byte: 0,
            group_shift: 0,
        },
        ResidentFormatRecipe {
            source_encoding: 4,
            destination_encoding: 4,
            block_elements: 256,
            block_bytes: 210,
            interleave_rows: 1,
            row_padding_multiple: 1,
            scale_prefix_bytes: 0,
            value_bytes: 210,
            padding_byte: 0,
            group_shift: 0,
        },
    ]
}

/// **The interleaved resident step every mixed engine's products read**, one row a source encoding it keeps a matrix
/// in: the mixed profile's `Q8_0`, `Q4_K` and `Q6_K` rows and the `BF16` row of the MXFP4 profile. An engine that lays a
/// kept file's row-major tensors out itself (`tenta_schedule::stream::stream_plan`) re-lays each by these.
#[must_use]
pub fn interleaved_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut recipes = mixed_format_recipes();
    recipes.extend(
        mxfp4_format_recipes()
            .into_iter()
            .filter(|recipe| recipe.source_encoding == 1),
    );
    recipes
}

fn mixed_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![
        ResidentFormatRecipe {
            source_encoding: 9,
            destination_encoding: 6,
            block_elements: 256,
            block_bytes: 272,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 16,
            value_bytes: 256,
            padding_byte: 0x80,
            group_shift: 5,
        },
        ResidentFormatRecipe {
            source_encoding: 3,
            destination_encoding: 7,
            block_elements: 256,
            block_bytes: 144,
            interleave_rows: 32,
            row_padding_multiple: 256,
            scale_prefix_bytes: 0,
            value_bytes: 144,
            padding_byte: 0,
            group_shift: 5,
        },
        ResidentFormatRecipe {
            source_encoding: 4,
            destination_encoding: 8,
            block_elements: 256,
            block_bytes: 210,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 0,
            value_bytes: 210,
            padding_byte: 0,
            group_shift: 5,
        },
    ]
}

/// The dense `qwen3` profile's three rows, by increasing destination code (ADR-0016 amendments of
/// 2026-10-04 and 2026-10-06). All are the mixed profile's interleaved step: 32 rows a group,
/// padded to 128.
///
/// - **`9 → 6`** is `Q8_0` resident, the mixed profile's row unchanged (amendment of 2026-10-06):
///   every matrix of a file converted from a pinned 16-bit release, the embedding and tied head
///   included.
/// - **`4 → 8`** is `Q6_K` resident, the mixed profile's row unchanged. It holds the embedding,
///   which is also the tied head, and any matrix the file stores as `Q6_K`.
/// - **`120 → 121`** is `Q5_K` resident: the 176-byte block copied whole. 120 and 121 are the
///   registry codes of `gguf-q5-k` (ADR-0012 amendment of 2026-10-04).
/// - **`184 → 185`**, eighteen times, is MLX affine resident (version 3, ADR-0016 amendment of
///   2026-10-07, MLX serving): one row per setting the family admits, by bits then group — see
///   [`affine_format_recipes`].
fn qwen3_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = qwen3_block_format_recipes();
    rows.extend(affine_format_recipes());
    rows
}

/// **The MLX affine rows**, one per (bits, group) in `AFFINE_BITS` × `AFFINE_GROUPS` order: a
/// 128-column step ([`AffineResident`]) of `8 · 128 / group` bytes of scale and bias pairs
/// (`scale_prefix_bytes`) then `16 · bits` bytes of codes (`value_bytes`), rows interleaved in 32s
/// and padded to 128 with zero bytes. The prefix and the value bytes together name the setting, so
/// two settings with one step size — 3 bits at group 64 and 2 at group 32 — are two rows.
pub fn affine_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = Vec::with_capacity(AFFINE_BITS.len() * AFFINE_GROUPS.len());
    for bits in AFFINE_BITS {
        for group in AFFINE_GROUPS {
            let Ok(layout) = AffineResident::new(bits, group) else {
                continue;
            };
            rows.push(ResidentFormatRecipe {
                source_encoding: tenta_core_types::encoding_code::MLX_AFFINE_SOURCE,
                destination_encoding: tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT,
                block_elements: AFFINE_STEP_COLUMNS as u32,
                block_bytes: layout.step_bytes() as u32,
                interleave_rows: INTERLEAVE_ROWS as u32,
                row_padding_multiple: AFFINE_ROW_PADDING as u32,
                scale_prefix_bytes: layout.header_bytes() as u32,
                value_bytes: layout.code_bytes() as u32,
                padding_byte: 0,
                group_shift: 5,
            });
        }
    }
    rows
}

/// The three block rows (`Q8_0`, `Q6_K`, `Q5_K`) the MLX affine rows join.
fn qwen3_block_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![
        ResidentFormatRecipe {
            source_encoding: 9,
            destination_encoding: 6,
            block_elements: 256,
            block_bytes: 272,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 16,
            value_bytes: 256,
            padding_byte: 0x80,
            group_shift: 5,
        },
        ResidentFormatRecipe {
            source_encoding: 4,
            destination_encoding: 8,
            block_elements: 256,
            block_bytes: 210,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 0,
            value_bytes: 210,
            padding_byte: 0,
            group_shift: 5,
        },
        ResidentFormatRecipe {
            source_encoding: tenta_core_types::encoding_code::Q5_K_SOURCE,
            destination_encoding: tenta_core_types::encoding_code::Q5_K_RESIDENT,
            block_elements: 256,
            block_bytes: 176,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 0,
            value_bytes: 176,
            padding_byte: 0,
            group_shift: 5,
        },
    ]
}

/// The Llama bidirectional profile's one row (ADR-0016 amendment of 2026-10-07): **`9 → 6`**, the
/// mixed profile's `Q8_0` row unchanged, which `amd-qwen3-dense` uses for its converted files.
/// Every matrix of the converted Nemotron files, the embedding and tied head included, is `Q8_0`;
/// the norms and the rotary divisors are F32 constants, copied whole, and take no row.
fn q8_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![ResidentFormatRecipe {
        source_encoding: 9,
        destination_encoding: 6,
        block_elements: 256,
        block_bytes: 272,
        interleave_rows: 32,
        row_padding_multiple: 128,
        scale_prefix_bytes: 16,
        value_bytes: 256,
        padding_byte: 0x80,
        group_shift: 5,
    }]
}

/// The `qwen35-hybrid` profile's four rows (ADR-0016 amendment of 2026-10-06): the mixed profile's
/// three (`Q8_0 → 6`, `Q4_K → 7`, `Q6_K → 8`, the last holding the embedding that is also the tied
/// head) and the dense `qwen3` profile's `Q5_K → 121`, each unchanged.
fn qwen35_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = mixed_format_recipes();
    rows.extend(
        qwen3_format_recipes().into_iter().filter(|row| {
            row.destination_encoding == tenta_core_types::encoding_code::Q5_K_RESIDENT
        }),
    );
    rows
}

/// **The Gemma text encoder's rows** (ADR-0016 amendment of 2026-10-07, version 3): the hybrid's
/// four (`Q8_0 → 6`, `Q4_K → 7`, `Q6_K → 8`, `Q5_K → 121`) and the MLX affine rows of the four
/// settings the pinned MLX repositories use, group 64 at 4, 5, 6 and 8 bits.
fn gemma_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = qwen35_format_recipes();
    rows.extend(affine_format_recipes().into_iter().filter(|row| {
        row.scale_prefix_bytes == 16 && matches!(row.value_bytes, 64 | 80 | 96 | 128)
    }));
    rows
}

/// Bytes of one resident MXFP4 step of 256 elements: eight E8M0 scales, then 128 bytes of codes in
/// the NVFP4 step's code order (`transcode::relay_mxfp4_step`).
pub const MXFP4_STEP_BYTES: usize = 136;
/// Bytes of one resident BF16 step: 256 values.
pub const BF16_STEP_BYTES: usize = 512;
/// **One 256-column step of an `fp8-e4m3-channel` row in the ADR-0016 resident layout** (code 199,
/// owner rule of 2026-11-13): the row's 256 E4M3 codes of those columns as stored. A record is
/// `stored_rows / 32` groups of `steps · 32` such blocks (step-major, a group's 32 rows inside a
/// step), rows padded to 128 with `0x00` (`+0`), then one little-endian `f32` scale a stored row
/// (the BF16 channel scale widened, exact; a padding row's `+0`).
pub const FP8_CHANNEL_STEP_BYTES: usize = 256;

/// **Whisper's one row** (ADR-0016 amendment of 2026-10-27): a half-precision matrix kept as its
/// file stores it, row-major, one element a block.
fn whisper_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![ResidentFormatRecipe {
        source_encoding: 2,
        destination_encoding: 2,
        block_elements: 1,
        block_bytes: 2,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: 2,
        padding_byte: 0,
        group_shift: 0,
    }]
}

/// **Piper's one row** (ADR-0016 amendment of 2026-11-01): an `F32` tensor kept as the ONNX file
/// stores it, one element a block.
fn piper_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![ResidentFormatRecipe {
        source_encoding: 0,
        destination_encoding: 0,
        block_elements: 1,
        block_bytes: 4,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: 4,
        padding_byte: 0,
        group_shift: 0,
    }]
}

/// **The post-norm encoder's one row** (ADR-0043 amendment of 2026-12-01): an `F32` tensor kept row-major as the
/// release stores it, one element a block.
fn post_norm_format_recipes() -> Vec<ResidentFormatRecipe> {
    piper_format_recipes()
}

/// **Gemma 4's four rows** (ADR-0016 amendment of 2026-12-02, decision 2), each an encoding of the QAT file kept row-major
/// as the file stores it, byte for byte: `F32` (the norms, the layer scalars and the full layers' rotary factors), `F16`
/// (the per-layer input projection), `Q6_K` (the word table, which is also the head, and the per-layer token table, 210
/// bytes a 256-value block) and `Q4_0` (every matrix of every layer, ggml's 18-byte block of 32 values: an `F16` scale,
/// then sixteen bytes of 4-bit codes).
fn gemma4_format_recipes() -> Vec<ResidentFormatRecipe> {
    let row_major = |code: u32, elements: u32, bytes: u32| ResidentFormatRecipe {
        source_encoding: code,
        destination_encoding: code,
        block_elements: elements,
        block_bytes: bytes,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: bytes,
        padding_byte: 0,
        group_shift: 0,
    };
    let mut rows = vec![
        row_major(0, 1, 4),
        row_major(2, 1, 2),
        row_major(4, 256, 210),
        row_major(
            tenta_core_types::encoding_code::Q4_0_SOURCE,
            32,
            tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES as u32,
        ),
        // version 2 (the owner's decision of 2026-12-07, MLX releases served in their own encoding): the `BF16`
        // vectors a release stores, kept, and one row per MLX affine setting, as `amd-qwen3-dense` carries them
        row_major(1, 1, 2),
    ];
    rows.extend(affine_format_recipes());
    // version 3 (the owner's order of 2026-12-07, AMD's Quark MXFP4 release served in its own encoding): the embedding
    // (and tied head) BF16 resident, and every layer matrix MXFP4 resident, the two rows `amd-qwen38-mxfp4` carries
    rows.extend(mxfp4_format_recipes());
    // version 4 (the owner's order of 2026-12-11, NVIDIA's ModelOpt NVFP4 release served in its own encoding): every
    // feed-forward matrix NVFP4 resident, the row `amd-qwen36-nvfp4` carries
    rows.push(nvfp4_resident_recipe());
    rows
}

/// **VoxCPM2's nine rows** (ADR-0016 amendment of 2026-12-18; version 2 adds the `Q4_K` release's three rows, version 3
/// the MLX int4 release's two), by increasing source code, then destination code:
///
/// - **`0 → 0`**, **`2 → 2`**: `F32` and `F16` kept row-major as stored, one value a block.
/// - **`3 → 3`**: `Q4_K` kept row-major as stored, ggml's 144-byte block of 256 values. No tensor lands there (every
///   `Q4_K` row is whole 256-value steps, so it takes the step below); the row states the encoding's stored length,
///   which [`vox_placement`] holds every source to.
/// - **`3 → 7`**: a `Q4_K` matrix in the mixed profile's interleaved step (the 144-byte block copied whole), rows
///   interleaved by 32 and padded to 32, as the Q8 step's.
/// - **`9 → 6`**: a `Q8_0` matrix whose rows are whole 256-value steps, in ADR-0016's Q8 step (eight blocks' half
///   scales, then their 256 codes biased by `0x80`), rows interleaved by 32 and padded to 32, not the mixed profile's
///   128: a VoxCPM2 matrix is read by the Q8 step's 32-row tile alone.
/// - **`9 → 9`**: any other `Q8_0` matrix kept row-major as stored, ggml's 34-byte block of 32 values.
/// - **`108 → 108`**: `Q4_0` kept row-major as stored, ggml's 18-byte block of 32 values (the `Q4_K` release's 64-wide
///   in-projections).
/// - **`184 → 184`**: an MLX affine matrix's code words kept as stored, one `u32` word a block (the int4 release's 64-wide
///   in-projections, whose rows are no whole 128-value step), its `.scales` and `.biases` kept beside it by `2 → 2`.
/// - **`184 → 185`**: an MLX affine matrix at 4 bits and a group of 64 whose rows are whole 128-value steps, in the affine
///   layout of the ADR-0016 amendment of 2026-10-07 with its pairs in the release's own half width (an 8-byte header and
///   64 bytes of codes a step), rows interleaved by 32 and padded to 128 ([`vox_affine_placement`]).
pub(crate) fn vox_format_recipes() -> Vec<ResidentFormatRecipe> {
    let kept = |code: u32, elements: u32, bytes: u32| ResidentFormatRecipe {
        source_encoding: code,
        destination_encoding: code,
        block_elements: elements,
        block_bytes: bytes,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: bytes,
        padding_byte: 0,
        group_shift: 0,
    };
    // the mixed profile's step of `source`, its rows padded to one group
    let step = |source: u32| {
        mixed_format_recipes()
            .into_iter()
            .find(|row| row.source_encoding == source)
            .map(|row| ResidentFormatRecipe {
                row_padding_multiple: INTERLEAVE_ROWS as u32,
                ..row
            })
    };
    let mut rows = vec![kept(0, 1, 4), kept(2, 1, 2), kept(3, 256, 144)];
    rows.extend(step(3));
    rows.extend(step(9));
    rows.push(kept(9, 32, 34));
    rows.push(kept(
        tenta_core_types::encoding_code::Q4_0_SOURCE,
        32,
        tenta_core_types::encoding_code::Q4_0_BLOCK_BYTES as u32,
    ));
    rows.push(kept(VOX_AFFINE_CODES, 1, 4));
    let affine = AffineResident::new(VOX_AFFINE_BITS, VOX_AFFINE_GROUP)
        .map(|setting| setting.with_header(AffineScaleEncoding::F16));
    if let Ok(layout) = affine {
        rows.push(ResidentFormatRecipe {
            source_encoding: VOX_AFFINE_CODES,
            destination_encoding: VOX_AFFINE,
            block_elements: AFFINE_STEP_COLUMNS as u32,
            block_bytes: layout.step_bytes() as u32,
            interleave_rows: INTERLEAVE_ROWS as u32,
            row_padding_multiple: AFFINE_ROW_PADDING as u32,
            scale_prefix_bytes: layout.header_bytes() as u32,
            value_bytes: layout.code_bytes() as u32,
            padding_byte: 0,
            group_shift: 5,
        });
    }
    rows
}

/// The SHA-256 of `muse-glimmer-text` version 1's body (`goldens/muse-glimmer-text-v1.bin`).
const MUSE_GLIMMER_TEXT_PROFILE_HASH: &str =
    "aa5bc5e2ce80d70bf54bfe65e7c51b30cf08e2ea2727795dc4612d450128c80e";

/// **Muse Glimmer's two rows** (ADR-0016 amendment of 2026-12-19, decision 5), each an encoding of the GGUF kept
/// row-major as the file stores it, byte for byte: `F32` (the norms and the query and key gains) and `Q4_K` (every
/// matrix: the word table, the untied head and every layer's projections, ggml's 144-byte superblock of 256 values).
/// A release in another encoding (its `NVFP4`, `Q8_0`, `BF16` or MLX affine planes) is a later version's rows.
pub(crate) fn muse_glimmer_format_recipes() -> Vec<ResidentFormatRecipe> {
    let kept = |code: u32, elements: u32, bytes: u32| ResidentFormatRecipe {
        source_encoding: code,
        destination_encoding: code,
        block_elements: elements,
        block_bytes: bytes,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: bytes,
        padding_byte: 0,
        group_shift: 0,
    };
    vec![
        kept(MUSE_GLIMMER_F32, 1, 4),
        kept(MUSE_GLIMMER_Q4_K, 256, 144),
    ]
}

/// **The vision tower's one row** (ADR-0016 amendment of 2026-11-01): a `BF16` matrix kept
/// row-major as the mmproj file stores it, one element a block. The backend converts and pads at
/// its seal; the resident bytes are the file's.
fn vision_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![ResidentFormatRecipe {
        source_encoding: 1,
        destination_encoding: 1,
        block_elements: 1,
        block_bytes: 2,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: 2,
        padding_byte: 0,
        group_shift: 0,
    }]
}

/// **Qwen3-ASR's two rows** (ADR-0016 amendment of 2026-11-05): the Llama bidirectional profile's
/// `Q8_0` row for the decoder, then the vision tower's `BF16` row for the audio tower.
fn asr_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = q8_format_recipes();
    rows.extend(vision_format_recipes());
    rows
}

/// **The vision tower's rows of version 2** (ADR-0016 amendment of 2026-11-02): version 1's `BF16`
/// row, a half-precision row (`F16`, code 2, as Whisper's) kept as the file stores it, and raw
/// `Q8_0` (source code 9: ggml's 34-byte blocks of 32 values, an `F16` scale then 32 `i8`) **widened
/// by the host to `F16` row-major** (destination code 2): each value is `f16(f32(scale) * f32(code))`,
/// round to nearest even, so a backend reads one more source of the plane it already reads.
fn vision_quantized_format_recipes() -> Vec<ResidentFormatRecipe> {
    let mut rows = vision_format_recipes();
    rows.push(ResidentFormatRecipe {
        source_encoding: 2,
        destination_encoding: 2,
        block_elements: 1,
        block_bytes: 2,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: 2,
        padding_byte: 0,
        group_shift: 0,
    });
    rows.push(ResidentFormatRecipe {
        source_encoding: 9,
        destination_encoding: 2,
        block_elements: 1,
        block_bytes: 2,
        interleave_rows: 1,
        row_padding_multiple: 1,
        scale_prefix_bytes: 0,
        value_bytes: 2,
        padding_byte: 0,
        group_shift: 0,
    });
    rows
}

/// **The Quark MXFP4 profile's two rows** (ADR-0016 amendment of 2026-10-16), by increasing
/// destination code.
///
/// - **`1 → 71`** is BF16 resident: 256 values a step copied whole, rows interleaved in 32s and
///   padded to 128 with zero — the embedding and the head, bit for bit.
/// - **`180 → 95`** is MXFP4 resident: ggml's eight 17-byte blocks of a 256-element step re-laid
///   into one 136-byte step, the eight E8M0 scales first (`scale_prefix_bytes`), then the 128
///   bytes of codes in the order the NVFP4 product reads them; rows interleaved in 32s, padded to
///   128 with zero (scale `2^-127`, code `+0`: a padded row computes zero).
pub(crate) fn mxfp4_format_recipes() -> Vec<ResidentFormatRecipe> {
    use tenta_core_types::encoding_code::{BF16_RESIDENT, MXFP4_RESIDENT, MXFP4_SOURCE};
    vec![
        ResidentFormatRecipe {
            source_encoding: 1,
            destination_encoding: BF16_RESIDENT,
            block_elements: 256,
            block_bytes: BF16_STEP_BYTES as u32,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 0,
            value_bytes: BF16_STEP_BYTES as u32,
            padding_byte: 0,
            group_shift: 5,
        },
        ResidentFormatRecipe {
            source_encoding: MXFP4_SOURCE,
            destination_encoding: MXFP4_RESIDENT,
            block_elements: 256,
            block_bytes: MXFP4_STEP_BYTES as u32,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 8,
            value_bytes: 128,
            padding_byte: 0,
            group_shift: 5,
        },
    ]
}

/// **`5 → 5`, NVFP4 kept as NVFP4** (the row of [`nvfp4_format_recipes`]; `gemma4-text` version 4 carries it too).
pub(crate) const fn nvfp4_resident_recipe() -> ResidentFormatRecipe {
    ResidentFormatRecipe {
        source_encoding: 5,
        destination_encoding: 5,
        block_elements: 256,
        block_bytes: 144,
        interleave_rows: 32,
        row_padding_multiple: 128,
        scale_prefix_bytes: 16,
        value_bytes: 128,
        padding_byte: 0,
        group_shift: 5,
    }
}

/// The NVFP4 mixed profile's two rows, by increasing destination code.
///
/// **`5 → 5` is NVFP4 kept as NVFP4.** A 256-element step of one row is the source's four 36-byte
/// blocks re-laid into 144 bytes: the sixteen E4M3 group scales first (`scale_prefix_bytes`), then
/// the 128 bytes of E2M1 codes (`value_bytes`), in the order the half-precision product reads them —
/// see `transcode::pack_nvfp4_row`. Rows interleave in 32s and pad to 128 like `Q6_K` and `Q8_0`.
/// **`9 → 6` is the mixed profile's `Q8_0` row, unchanged.**
fn nvfp4_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![
        nvfp4_resident_recipe(),
        ResidentFormatRecipe {
            source_encoding: 9,
            destination_encoding: 6,
            block_elements: 256,
            block_bytes: 272,
            interleave_rows: 32,
            row_padding_multiple: 128,
            scale_prefix_bytes: 16,
            value_bytes: 256,
            padding_byte: 0x80,
            group_shift: 5,
        },
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    const DENSE_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/amd-dense-native-v1.bin");
    const MIXED_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/amd-qwen38-mixed-v1.bin");
    const NVFP4_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/amd-qwen36-nvfp4-v1.bin");
    const QWEN3_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/amd-qwen3-dense-v3.bin");
    const LLAMA_BIDIRECTIONAL_PROFILE_GOLDEN: &[u8] =
        include_bytes!("../goldens/amd-llama-bidirectional-v1.bin");
    const QWEN35_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/qwen35-hybrid-v1.bin");
    const MXFP4_PROFILE_GOLDEN: &[u8] = include_bytes!("../goldens/amd-qwen38-mxfp4-v1.bin");

    type Mutation = Box<dyn FnOnce(&mut ExecutionManifest)>;
    fn hash_value(name: &str) -> ContentHash {
        ContentHash::new(SchemaId::new(name, 1).expect("schema"), [7; 32])
    }
    fn valid_manifest() -> ExecutionManifest {
        ExecutionManifest {
            profile: ProfileDescriptor {
                name: "decoder".to_owned(),
                version: 1,
                body_hash: hash_value("profile-body"),
                schema_ref: hash_value("profile-schema"),
            },
            model_snapshot_hash: hash_value("model-snapshot"),
            binding_schema_id: "binding".to_owned(),
            binding_schema_version: 1,
            binding_schema_hash: hash_value("binding-schema"),
            schedule_class: 0,
            schedule_hash: hash_value("tentaforge-execution-schedule"),
            spans: vec![SpanDescriptor {
                ordinal: 0,
                kind: 0,
                arena_offset: 0,
                length: 8,
                alignment: 4,
                hash: hash_value("tentaforge-model-span"),
            }],
            tensors: vec![ManifestTensorDescriptor {
                role: 0,
                name: "weight".to_owned(),
                dimensions: vec![4],
                encoding: 0,
                span: 0,
                offset: 4,
                length: 4,
                alignment: 4,
                chunks: vec![[3; 32]],
                hash: hash_value("tentaforge-model-tensor"),
                provenance: "fixture".to_owned(),
            }],
            sections: vec![SectionDescriptor {
                kind: 0,
                span: 0,
                offset: 0,
                length: 4,
                alignment: 4,
                hash: hash_value("tentaforge-model-section"),
            }],
            regions: vec![RegionDescriptor {
                ordinal: 0,
                kind: 0,
                section_start: 0,
                section_count: 1,
                state_role: 0,
                hash: hash_value("tentaforge-execution-region"),
            }],
        }
        .with_derived_hashes()
        .expect("derived hashes")
    }

    #[test]
    fn chunk_hash_uses_exact_digest_and_rejects_empty() {
        let hash = chunk_hash(b"abc").expect("hash");
        let expected: [u8; 32] = Sha256::digest(b"abc").into();
        assert_eq!(hash.digest(), &expected);
        assert!(chunk_hash(&[]).is_err());
    }

    #[test]
    fn decoder_rejects_header_and_trailing_bytes_before_iteration() {
        assert!(ExecutionManifest::decode(b"bad").is_err());
        let mut bytes = Vec::new();
        bytes.extend_from_slice(DOMAIN);
        bytes.extend_from_slice(MAGIC);
        bytes.extend_from_slice(&MANIFEST_FORMAT_VERSION.to_le_bytes());
        bytes.extend_from_slice(&[0; 4]);
        assert!(ExecutionManifest::decode(&bytes).is_err());
    }

    #[test]
    fn valid_manifest_roundtrips_and_has_manual_header_bytes() {
        let bytes = valid_manifest().encode().expect("valid manifest");
        let mut expected = Vec::new();
        expected.extend_from_slice(DOMAIN);
        expected.extend_from_slice(MAGIC);
        expected.extend_from_slice(&2_u32.to_le_bytes());
        assert_eq!(&bytes[..expected.len()], expected.as_slice());
        let decoded = ExecutionManifest::decode(&bytes).expect("roundtrip");
        assert_eq!(decoded, valid_manifest());
        let digest: [u8; 32] = Sha256::digest(&bytes).into();
        assert_ne!(digest, [0; 32]);
    }

    #[test]
    fn derived_region_and_schedule_hashes_refuse_tampering() {
        let mut manifest = valid_manifest();
        manifest.regions[0].kind = 1;
        assert!(manifest.encode().is_err());
        let mut manifest = valid_manifest();
        manifest.schedule_class = 1;
        assert!(manifest.encode().is_err());
        let mut manifest = valid_manifest();
        manifest.schedule_hash = ContentHash::new(
            SchemaId::new("tentaforge-execution-schedule", 1).expect("schema"),
            [9; 32],
        );
        assert!(manifest.encode().is_err());
    }

    #[test]
    fn structural_mutations_are_refused() {
        let cases: Vec<Mutation> = vec![
            Box::new(|m| m.spans[0].alignment = 3),
            Box::new(|m| m.spans[0].arena_offset = 1),
            Box::new(|m| m.tensors[0].offset = 5),
            Box::new(|m| m.tensors[0].dimensions = vec![u64::MAX, 2]),
            Box::new(|m| m.tensors[0].dimensions = vec![0; 65]),
            Box::new(|m| m.sections[0].offset = 5),
            Box::new(|m| m.tensors[0].hash = hash_value("wrong-schema")),
            Box::new(|m| {
                m.sections[0].hash = ContentHash::new(
                    SchemaId::new("tentaforge-model-section", 2).expect("schema"),
                    [7; 32],
                )
            }),
        ];
        for mutate in cases {
            let mut manifest = valid_manifest();
            mutate(&mut manifest);
            assert!(manifest.encode().is_err());
        }
    }

    const GOLDEN_REFUSED_MANIFEST: &[u8] = include_bytes!("../goldens/golden-manifest-v1.bin");
    const GOLDEN_MANIFEST: &[u8] = include_bytes!("../goldens/golden-manifest-v2.bin");

    fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|byte| format!("{byte:02x}")).collect()
    }

    /// ADR-0035: version 1 is not read. There is no compatibility table; the header alone refuses.
    #[test]
    fn a_version_one_manifest_is_refused() {
        let error = ExecutionManifest::decode(GOLDEN_REFUSED_MANIFEST)
            .expect_err("version 1 must be refused");
        assert!(error.to_string().contains("manifest header is invalid"));
        let mut relabelled = GOLDEN_REFUSED_MANIFEST.to_vec();
        relabelled[..DOMAIN.len()].copy_from_slice(DOMAIN);
        relabelled[DOMAIN.len()..DOMAIN.len() + 8].copy_from_slice(MAGIC);
        assert!(ExecutionManifest::decode(&relabelled).is_err());
    }

    /// The golden was written by `golden_manifest_v2.py`, an encoder that shares no code with this
    /// one; its tensor and span nodes are the script's own known answers.
    #[test]
    fn independent_golden_manifest_decodes_and_reencodes() {
        let manifest =
            ExecutionManifest::decode(GOLDEN_MANIFEST).expect("independent golden manifest");
        assert_eq!(
            manifest.encode().expect("canonical encoding"),
            GOLDEN_MANIFEST
        );
        assert_eq!(
            hex(manifest
                .content_address()
                .expect("content address")
                .digest()),
            "8d773ea88a25be058f6677ca1541e3db75ead37b4eab062d6617f1ddb929dcf1"
        );
        assert_eq!(
            hex(manifest.tensors[0].hash.digest()),
            "7ed33c8ad7969e23349fbd03cf6aac606869414fa7ec4c17e3c0abdfea95edba"
        );
        assert_eq!(
            hex(manifest.spans[0].hash.digest()),
            "1c66d7f9db191a13b37980b7a995de6062c67c4e50b6781044ec24b02d8ad060"
        );
        assert_eq!(manifest.tensors[0].chunks.len(), 2);
        assert_eq!(
            manifest.clone().with_derived_hashes().expect("derived"),
            manifest
        );
    }

    /// **A manifest names its resident metadata by its one resident-metadata section** (ABI 58, [`metadata_named_by`]):
    /// the golden with its one section (over `b"meta"`) made that section names `b"meta"` under the section's address; the
    /// golden as written (no such section), another address, other bytes of another length, two such sections and bytes
    /// that do not decode do not.
    ///
    /// **Mutation.** Drop the address, the length or the one-section check: this fails.
    #[test]
    fn a_manifest_names_its_resident_metadata_by_its_one_section() {
        let named = |manifest: &ExecutionManifest| manifest.encode().expect("encoded");
        let mut manifest = ExecutionManifest::decode(GOLDEN_MANIFEST).expect("golden");
        manifest.sections[0].kind = metadata::METADATA_SECTION_KIND;
        let manifest = manifest.with_derived_hashes().expect("derived");
        let address = manifest.sections[0].hash.clone();
        let bytes = named(&manifest);
        assert_eq!(metadata_named_by(&bytes, (b"meta", &address)), Ok(()));
        assert!(metadata_named_by(GOLDEN_MANIFEST, (b"meta", &address)).is_err());
        let other = hash_value("another-section");
        assert!(metadata_named_by(&bytes, (b"meta", &other)).is_err());
        assert!(metadata_named_by(&bytes, (b"metadata", &address)).is_err());
        let mut twice = manifest.clone();
        twice.sections.push(SectionDescriptor {
            offset: 8,
            ..twice.sections[0].clone()
        });
        let twice = named(&twice.with_derived_hashes().expect("two sections"));
        assert!(metadata_named_by(&twice, (b"meta", &address)).is_err());
        assert!(metadata_named_by(&bytes[..bytes.len() - 1], (b"meta", &address)).is_err());
    }

    #[test]
    fn every_truncated_golden_prefix_is_refused() {
        for length in 0..GOLDEN_MANIFEST.len() {
            assert!(
                ExecutionManifest::decode(&GOLDEN_MANIFEST[..length]).is_err(),
                "prefix {length}"
            );
        }
        let mut trailing = GOLDEN_MANIFEST.to_vec();
        trailing.push(0);
        assert!(ExecutionManifest::decode(&trailing).is_err());
    }

    /// Every leaf is bound: changing one digest in the body, anywhere, is refused, and re-deriving
    /// the tensor node alone still leaves the span node to refuse it.
    #[test]
    fn a_changed_leaf_is_refused_by_the_tensor_and_then_by_the_span() {
        let manifest = ExecutionManifest::decode(GOLDEN_MANIFEST).expect("golden");
        let encoded = manifest.encode().expect("encoded");
        let leaf = manifest.tensors[0].chunks[1];
        let at = encoded
            .windows(32)
            .position(|window| window == leaf)
            .expect("leaf in the body");
        let mut flipped = encoded.clone();
        flipped[at + 5] ^= 1;
        assert!(ExecutionManifest::decode(&flipped).is_err());
        let mut changed = manifest.clone();
        changed.tensors[0].chunks[1][5] ^= 1;
        assert!(changed.encode().is_err(), "the stale tensor node refuses");
        changed.tensors[0].hash =
            tensor_tree_hash(changed.tensors[0].length, &changed.tensors[0].chunks).expect("node");
        let error = changed.encode().expect_err("the stale span node refuses");
        assert!(error.to_string().contains("derived span hash mismatch"));
        assert!(
            changed
                .with_derived_hashes()
                .expect("rederived")
                .encode()
                .is_ok()
        );
    }

    #[test]
    fn a_chunk_count_that_disagrees_with_the_tensor_length_is_refused() {
        let mut short = valid_manifest();
        short.tensors[0].chunks.clear();
        assert!(short.clone().with_derived_hashes().is_err());
        assert!(short.encode().is_err());
        let mut long = valid_manifest();
        long.tensors[0].chunks.push([4; 32]);
        assert!(long.clone().with_derived_hashes().is_err());
        assert!(long.encode().is_err());
        let encoded = valid_manifest().encode().expect("valid");
        let count_at = encoded
            .windows(4 + 32)
            .position(|window| window[..4] == 1_u32.to_le_bytes() && window[4..] == [3; 32])
            .expect("chunk count in the body");
        let mut forged = encoded.clone();
        forged[count_at..count_at + 4].copy_from_slice(&2_u32.to_le_bytes());
        let error = ExecutionManifest::decode(&forged).expect_err("count must match the length");
        assert!(error.to_string().contains("tensor chunk count is invalid"));
    }

    #[test]
    fn long_hash_schema_name_is_refused_without_panicking() {
        let mut manifest = valid_manifest();
        let long_name = "x".repeat(33);
        manifest.profile.body_hash = ContentHash::new(
            SchemaId::new(&long_name, 1).expect("schema names allow this length"),
            [7; 32],
        );
        assert!(manifest.encode().is_err());
    }

    #[test]
    fn long_profile_name_is_refused_without_panicking() {
        let mut manifest = valid_manifest();
        manifest.profile.name = "x".repeat(33);
        assert!(manifest.encode().is_err());
    }

    #[test]
    fn canonical_table_order_and_duplicate_keys_are_refused() {
        let mut bad_tensor_order = valid_manifest();
        bad_tensor_order.spans[0].length = 12;
        bad_tensor_order.tensors.push(ManifestTensorDescriptor {
            name: "alpha".to_owned(),
            offset: 8,
            ..bad_tensor_order.tensors[0].clone()
        });
        assert!(bad_tensor_order.encode().is_err());
        let mut duplicate_tensor = valid_manifest();
        duplicate_tensor.spans[0].length = 12;
        duplicate_tensor.tensors.push(ManifestTensorDescriptor {
            offset: 8,
            ..duplicate_tensor.tensors[0].clone()
        });
        assert!(duplicate_tensor.encode().is_err());
        let mut bad_section_order = valid_manifest();
        bad_section_order.spans[0].length = 12;
        bad_section_order.tensors[0].offset = 8;
        bad_section_order.sections[0].offset = 4;
        bad_section_order.sections.push(SectionDescriptor {
            offset: 0,
            ..bad_section_order.sections[0].clone()
        });
        let bad_section_order = bad_section_order
            .with_derived_hashes()
            .expect("derived hashes");
        assert!(bad_section_order.encode().is_err());
        let mut duplicate_section = valid_manifest();
        duplicate_section
            .sections
            .push(duplicate_section.sections[0].clone());
        let duplicate_section = duplicate_section
            .with_derived_hashes()
            .expect("derived hashes");
        assert!(duplicate_section.encode().is_err());
    }

    #[test]
    fn span_overlap_is_refused_but_ordinal_order_does_not_sort_arena_offsets() {
        let mut overlap = valid_manifest();
        overlap.spans.push(SpanDescriptor {
            ordinal: 1,
            kind: 0,
            arena_offset: 4,
            length: 8,
            alignment: 4,
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-span", 1).expect("schema"),
                [7; 32],
            ),
        });
        assert!(overlap.encode().is_err());
        let mut reverse = valid_manifest();
        reverse.spans[0].arena_offset = 8;
        reverse.spans.push(SpanDescriptor {
            ordinal: 1,
            kind: 0,
            arena_offset: 0,
            length: 8,
            alignment: 4,
            hash: ContentHash::new(
                SchemaId::new("tentaforge-model-span", 1).expect("schema"),
                [7; 32],
            ),
        });
        let reverse = reverse.with_derived_hashes().expect("derived hashes");
        let bytes = reverse
            .encode()
            .expect("disjoint spans may have reverse arena offsets");
        assert_eq!(
            ExecutionManifest::decode(&bytes).expect("canonical body"),
            reverse
        );
    }

    #[test]
    fn each_payload_hash_requires_its_fixed_schema_and_version() {
        let cases: Vec<Mutation> = vec![
            Box::new(|m| m.spans[0].hash = hash_value("wrong-span")),
            Box::new(|m| {
                m.spans[0].hash = ContentHash::new(
                    SchemaId::new("tentaforge-model-span", 2).expect("schema"),
                    [7; 32],
                )
            }),
            Box::new(|m| m.tensors[0].hash = hash_value("wrong-tensor")),
            Box::new(|m| {
                m.tensors[0].hash = ContentHash::new(
                    SchemaId::new("tentaforge-model-tensor", 2).expect("schema"),
                    [7; 32],
                )
            }),
            Box::new(|m| m.sections[0].hash = hash_value("wrong-section")),
            Box::new(|m| {
                m.sections[0].hash = ContentHash::new(
                    SchemaId::new("tentaforge-model-section", 2).expect("schema"),
                    [7; 32],
                )
            }),
        ];
        for mutate in cases {
            let mut manifest = valid_manifest();
            mutate(&mut manifest);
            assert!(manifest.encode().is_err());
        }
    }

    #[test]
    fn resident_profile_goldens_decode_with_all_fixed_fields() {
        let profiles = resident_profiles().expect("fixed profile registry");
        assert_eq!(profiles.len(), 22);
        let expected = [
            (
                "amd-dense-native",
                DENSE_PROFILE_GOLDEN,
                "33d6105860bd6bd45d7abd495661181ce08e901dd6d6d9261fa7a7c018eb32b0",
            ),
            (
                "amd-qwen38-mixed",
                MIXED_PROFILE_GOLDEN,
                "42a8782e9ee13102139ca9f82e6d144a02178e24e6646d5c6e6dd75c423cff59",
            ),
            (
                "amd-qwen36-nvfp4",
                NVFP4_PROFILE_GOLDEN,
                "70f98ee65a503944a20d1f494a90d09cc60bf5060d9ba5de833f31be89715fa1",
            ),
            (
                "amd-qwen3-dense",
                QWEN3_PROFILE_GOLDEN,
                "ee85847cc6cea99b4091dcd09af914679aee10408e1d2a1db26690e0f48e05f7",
            ),
            (
                "amd-llama-bidirectional",
                LLAMA_BIDIRECTIONAL_PROFILE_GOLDEN,
                "00189f82228c2f1a6d434a5e6cbf06dfc57adcc16998560db491788483d52665",
            ),
            (
                "qwen35-hybrid",
                QWEN35_PROFILE_GOLDEN,
                "1587e91908677e8f8614316032037ba944b49a26849a962d461a12eda0844aa1",
            ),
            (
                "amd-gemma-embedding2",
                include_bytes!("../goldens/amd-gemma-embedding2-v3.bin").as_slice(),
                "6b7e9c2c3e4f5e3129c13950abfa5b348ff3e8c9e52fbe75d43022c0eab051ab",
            ),
            (
                "amd-qwen38-mxfp4",
                MXFP4_PROFILE_GOLDEN,
                "778b84439d9420aed61ad03a161e6ee1a3f26610acd4502d7fe3661bf7728b4a",
            ),
            (
                "whisper-encoder-decoder",
                include_bytes!("../goldens/whisper-encoder-decoder-v1.bin").as_slice(),
                "870234427df5a6198fc4886f4d5cfb5513ee5d6f6b4d1ab8e962e2e63c84963a",
            ),
            (
                "piper-vits",
                include_bytes!("../goldens/piper-vits-v1.bin").as_slice(),
                "71fd565602ba62f02c5a7652cc9b38a8de4f7a3f0b2c2c9128a8e84ac9f67e17",
            ),
            (
                "qwen3vl-vision-tower",
                include_bytes!("../goldens/qwen3vl-vision-tower-v1.bin").as_slice(),
                "5e5a825801100febf9f415a6e9a2b42cdaeb5295797fedb096f14dda8f588a2b",
            ),
            (
                "qwen3vl-vision-tower",
                include_bytes!("../goldens/qwen3vl-vision-tower-v2.bin").as_slice(),
                "fdace6ff28e5e7d161c05bc3b5a22335c24cfd7b8a0f366aac79dfac95b59039",
            ),
            (
                "routed-experts",
                include_bytes!("../goldens/routed-experts-v1.bin").as_slice(),
                "6c47534da14acfd87c7ebb09653389099ff25ae1dee1e7845af6102a17d32bfe",
            ),
            (
                "qwen3-asr",
                include_bytes!("../goldens/qwen3-asr-v1.bin").as_slice(),
                "ce8cfb5f50a453bdbf7304dcad1862a5206396c83194c1cd3a1af965e7a0b050",
            ),
            (
                "qwen4-exp",
                include_bytes!("../goldens/qwen4-exp-v1.bin").as_slice(),
                "69e5c66060f66dc6757bb175adde2d28ed2eea696e6e6724a8d2eebd0dcdee75",
            ),
            (
                "qwen4-exp",
                include_bytes!("../goldens/qwen4-exp-v3.bin").as_slice(),
                "409b70d4093b380ee859956654629351f55ce805fd6f5619eff496db23ed0154",
            ),
            (
                "post-norm-encoder",
                include_bytes!("../goldens/post-norm-encoder-v1.bin").as_slice(),
                "a9c5c42bfe92383d5781c28aa6f194731076bc5c2b219fc1137a5631570658b1",
            ),
            (
                "gemma4-text",
                include_bytes!("../goldens/gemma4-text-v4.bin").as_slice(),
                "e64c6b118890f25012499a3a81ef9f0068a7ce11681a5853c34a8af2902d1668",
            ),
            (
                "voxcpm2",
                include_bytes!("../goldens/voxcpm2-v3.bin").as_slice(),
                "06c0d05d9fa353001fc2d82dcbc7e889ff437773e9f4d5d30f527652362ce5a6",
            ),
            (
                "muse-glimmer-text",
                include_bytes!("../goldens/muse-glimmer-text-v1.bin").as_slice(),
                MUSE_GLIMMER_TEXT_PROFILE_HASH,
            ),
            (
                "nemochonk-nano",
                include_bytes!("../goldens/nemochonk-nano-v1.bin").as_slice(),
                NEMOCHONK_PROFILE_HASH,
            ),
            (
                "nemochonk-vision-tower",
                include_bytes!("../goldens/nemochonk-vision-tower-v1.bin").as_slice(),
                NEMOCHONK_VISION_PROFILE_HASH,
            ),
        ];
        // `amd-qwen3-dense` is at version 3 since its MLX affine rows, the vision tower's second entry is its version 2,
        // the routed stream's its version 3 (a stored member, ADR-0068 amendment of 2026-12-09), VoxCPM2's its version 3
        // (the MLX int4 release); the rest at 1.
        let versions = [
            1, 1, 1, 3, 1, 1, 3, 1, 1, 1, 1, 2, 1, 1, 1, 3, 1, 4, 3, 1, 1, 1,
        ];
        for ((profile, (name, golden, hash)), version) in
            profiles.iter().zip(expected).zip(versions)
        {
            assert_eq!(profile.name, name);
            assert_eq!(profile.body, golden);
            assert_eq!(profile.body.len(), golden.len());
            assert_eq!(profile.body_hash, profile_hash(hash).expect("profile hash"));
            let body = profile.decode_body().expect("profile golden");
            assert_eq!(body.encode().expect("canonical profile body"), profile.body);
            assert_eq!(profile.descriptor().name, profile.name);
            assert_eq!(profile.descriptor().version, version);
            assert_eq!(profile.descriptor().body_hash, profile.body_hash);
            assert_eq!(profile.descriptor().schema_ref, profile.schema_ref);
        }
    }

    /// **`amd-llama-bidirectional` is profile kind 4 with recipe kind 4 and one row**: the `Q8_0`
    /// row `amd-qwen3-dense` already carries, unchanged, on the mixed engine's interleaved
    /// layout (ADR-0016 amendment of 2026-10-07).
    ///
    /// **Mutation caught.** A second row, a changed row field or the profile run by the dense
    /// engine: the body hash or one of the assertions below changes.
    #[test]
    fn the_llama_bidirectional_profile_is_one_q8_0_row_on_the_mixed_engine() {
        let profile = lookup_resident_profile(&ProfileDescriptor {
            name: "amd-llama-bidirectional".to_owned(),
            version: 1,
            body_hash: profile_hash(
                "00189f82228c2f1a6d434a5e6cbf06dfc57adcc16998560db491788483d52665",
            )
            .expect("profile hash"),
            schema_ref: profile_schema_ref().expect("schema reference"),
        })
        .expect("registered profile");
        let body = profile.decode_body().expect("profile body");
        assert_eq!(body.profile_kind, ResidentProfileKind::LlamaBidirectional);
        assert_eq!(body.recipes.len(), 1);
        assert_eq!(body.recipes[0].recipe_kind, 4);
        let qwen3 = decode_resident_profile_body(QWEN3_PROFILE_GOLDEN).expect("qwen3 body");
        assert_eq!(
            body.recipes[0].formats.as_slice(),
            &qwen3.recipes[0].formats[..1],
            "the qwen3 profile's Q8_0 row, unchanged"
        );
        let kind = body.profile_kind;
        assert!(!kind.is_mixed());
        assert!(kind.interleaves());
        assert_eq!(kind.schedule_class(), 1);
        assert_eq!(ResidentProfileKind::from_code(4), Ok(kind));
        // Kind 5 is the hybrid; kind 6 is the Gemma text encoder.
        assert_eq!(
            ResidentProfileKind::from_code(5),
            Ok(ResidentProfileKind::Qwen35Hybrid)
        );
        assert_eq!(
            ResidentProfileKind::from_code(6),
            Ok(ResidentProfileKind::GemmaEmbedding2)
        );
        // Kind 7 is the Quark MXFP4 hybrid (ADR-0016 amendment of 2026-10-16).
        assert_eq!(
            ResidentProfileKind::from_code(7),
            Ok(ResidentProfileKind::Qwen38Mxfp4)
        );
        // Kind 8 is Whisper (ADR-0016 amendment of 2026-10-27).
        assert_eq!(
            ResidentProfileKind::from_code(8),
            Ok(ResidentProfileKind::WhisperEncoderDecoder)
        );
        // Kind 9 is Piper (ADR-0016 amendment of 2026-11-01).
        assert_eq!(
            ResidentProfileKind::from_code(9),
            Ok(ResidentProfileKind::PiperVits)
        );
        // Kind 10 is the vision tower (ADR-0016 amendment of 2026-11-01, ADR-0065).
        assert_eq!(
            ResidentProfileKind::from_code(10),
            Ok(ResidentProfileKind::QwenVisionTower)
        );
        // Kind 11 is the routed-experts decoders (ADR-0016 amendment of 2026-11-05, ADR-0066).
        assert_eq!(
            ResidentProfileKind::from_code(11),
            Ok(ResidentProfileKind::RoutedExperts)
        );
        // Kind 12 is Qwen3-ASR (ADR-0016 amendment of 2026-11-05, TF-P02-104).
        assert_eq!(
            ResidentProfileKind::from_code(12),
            Ok(ResidentProfileKind::Qwen3Asr)
        );
        assert!(ResidentProfileKind::from_code(13).is_err());
    }

    /// **`amd-qwen3-dense` version 3 is version 2's three rows, unchanged, then one MLX affine row
    /// per (bits, group)** (ADR-0016 amendment of 2026-10-07, MLX serving): 184 → 185, a 128-column
    /// step of `8 · 128 / group` prefix bytes and `16 · bits` code bytes, interleaved in 32s,
    /// padded to 128 with zeros. No two rows name one setting, and the two settings with a 64-byte
    /// step (2 bits at group 32, 3 at group 64) are two rows.
    ///
    /// **Mutation caught.** A version 2 row changed, a setting dropped or doubled, or a row whose
    /// prefix and codes do not add up to its step.
    #[test]
    fn the_qwen3_profile_version_3_appends_one_affine_row_per_setting() {
        let body = decode_resident_profile_body(QWEN3_PROFILE_GOLDEN).expect("qwen3 body");
        let rows = &body.recipes[0].formats;
        assert_eq!(rows.len(), 21);
        assert_eq!(
            rows[..3]
                .iter()
                .map(|row| (row.source_encoding, row.destination_encoding))
                .collect::<Vec<_>>(),
            [(9, 6), (4, 8), (120, 121)]
        );
        let mut settings = Vec::new();
        for row in &rows[3..] {
            assert_eq!((row.source_encoding, row.destination_encoding), (184, 185));
            assert_eq!(
                (
                    row.block_elements,
                    row.interleave_rows,
                    row.row_padding_multiple
                ),
                (128, 32, 128)
            );
            assert_eq!((row.padding_byte, row.group_shift), (0, 5));
            assert_eq!(row.block_bytes, row.scale_prefix_bytes + row.value_bytes);
            settings.push((row.value_bytes / 16, 1024 / row.scale_prefix_bytes));
        }
        let expected: Vec<(u32, u32)> = AFFINE_BITS
            .iter()
            .flat_map(|bits| {
                AFFINE_GROUPS
                    .iter()
                    .map(move |group| (*bits, *group as u32))
            })
            .collect();
        assert_eq!(settings, expected);
        let sixty_four = rows[3..].iter().filter(|row| row.block_bytes == 64).count();
        assert_eq!(sixty_four, 2, "two settings share the 64-byte step");
    }

    #[test]
    fn resident_profile_lookup_requires_the_complete_reference() {
        let profiles = resident_profiles().expect("fixed profile registry");
        for profile in profiles {
            assert_eq!(
                lookup_resident_profile(&profile.descriptor()).expect("registered profile"),
                profile
            );
            let mut changed = profile.descriptor();
            changed.name.push('x');
            assert!(lookup_resident_profile(&changed).is_err());
            let mut changed = profile.descriptor();
            changed.version += 1;
            assert!(lookup_resident_profile(&changed).is_err());
            let mut changed = profile.descriptor();
            changed.body_hash = ContentHash::new(
                SchemaId::new(RESIDENT_PROFILE_SCHEMA, 1).expect("schema"),
                [0; 32],
            );
            assert!(lookup_resident_profile(&changed).is_err());
            let mut changed = profile.descriptor();
            changed.schema_ref = ContentHash::new(
                SchemaId::new(RESIDENT_PROFILE_SCHEMA_REF, 1).expect("schema"),
                [0; 32],
            );
            assert!(lookup_resident_profile(&changed).is_err());
        }
    }

    #[test]
    fn resident_profile_parser_refuses_closed_codes_counts_and_trailing_data() {
        let profiles = resident_profiles().expect("fixed profile registry");
        for profile in profiles {
            for length in 0..profile.body.len() {
                assert!(
                    decode_resident_profile_body(&profile.body[..length]).is_err(),
                    "prefix {length}"
                );
            }
            let mut trailing = profile.body.to_vec();
            trailing.push(0);
            assert!(decode_resident_profile_body(&trailing).is_err());

            let mut body = profile.decode_body().expect("profile body");
            body.body_version = 2;
            assert!(body.encode().is_err());
            let mut body = profile.decode_body().expect("profile body");
            body.schema_name.push('x');
            assert!(body.encode().is_err());
            let mut body = profile.decode_body().expect("profile body");
            body.recipes[0].recipe_flags = 1;
            assert!(body.encode().is_err());
            let mut body = profile.decode_body().expect("profile body");
            body.recipes[0].formats[0].destination_encoding = 9;
            assert!(body.encode().is_err());
        }
    }

    #[test]
    fn resident_profile_parser_refuses_every_mutable_recipe_field() {
        for profile in resident_profiles().expect("fixed profile registry") {
            let body = profile.decode_body().expect("profile body");
            let mutations: [fn(&mut ResidentFormatRecipe); 10] = [
                |format| format.source_encoding += 1,
                |format| format.destination_encoding += 1,
                |format| format.block_elements += 1,
                |format| format.block_bytes += 1,
                |format| format.interleave_rows += 1,
                |format| format.row_padding_multiple += 1,
                |format| format.scale_prefix_bytes += 1,
                |format| format.value_bytes += 1,
                |format| format.padding_byte += 1,
                |format| format.group_shift += 1,
            ];
            for mutate in mutations {
                let mut changed = body.clone();
                mutate(&mut changed.recipes[0].formats[0]);
                assert!(changed.encode().is_err());
            }
            // Every other profile's recipe kind, and one no profile has.
            for recipe_kind in 0..7 {
                if recipe_kind == body.recipes[0].recipe_kind {
                    continue;
                }
                let mut changed = body.clone();
                changed.recipes[0].recipe_kind = recipe_kind;
                assert!(changed.encode().is_err());
            }
            let mut changed = body.clone();
            changed.recipes.push(changed.recipes[0].clone());
            assert!(changed.encode().is_err());
        }
    }

    #[test]
    fn generic_manifest_accepts_resident_destinations_and_mixed_state() {
        for encoding in [5, 6, 7, 8] {
            let mut manifest = valid_manifest();
            manifest.tensors[0].encoding = encoding;
            manifest.regions[0].state_role = 3;
            manifest = manifest.with_derived_hashes().expect("derived hashes");
            assert!(manifest.encode().is_ok());
        }
        // raw `Q8_0` kept as stored is a destination too (`qwen4-exp` version 3); a reserved fixed code is not
        let mut manifest = valid_manifest();
        manifest.tensors[0].encoding = 9;
        manifest = manifest.with_derived_hashes().expect("derived hashes");
        assert!(manifest.encode().is_ok());
        let mut manifest = valid_manifest();
        manifest.tensors[0].encoding = 10;
        assert!(manifest.encode().is_err());
    }

    /// **The grammar carries a registry destination only when it is a weight encoding** (ADR-0012
    /// amendment; ABI 18 review MEDIUM-4): Q5_K's two codes pass, and an unregistered ordinal, a
    /// codebook, the registry spelling of a fixed pair and a reserved fixed code are refused.
    #[test]
    fn generic_manifest_refuses_registry_codes_that_are_not_weight_encodings() {
        let encoded = |encoding: u32| {
            let mut manifest = valid_manifest();
            manifest.tensors[0].encoding = encoding;
            manifest
                .with_derived_hashes()
                .and_then(|manifest| manifest.encode())
        };
        for admitted in [120, 121] {
            assert!(encoded(admitted).is_ok(), "{admitted}");
        }
        // The first unregistered ordinal moves as identities are appended (the MLX entries took
        // 60 to 66, codes 184 to 197); it is read from the registry's count, not written here.
        let unregistered = tenta_core_types::encoding_code::registry_encoding_code(
            tenta_core_types::encoding_code::REGISTERED_IDENTITIES,
            tenta_core_types::encoding_code::EncodingLayout::RowMajor,
        )
        .expect("a code");
        for refused in [10, 63, 66, 93, 118, 119, 128, unregistered, 575, 576] {
            assert!(encoded(refused).is_err(), "{refused}");
        }
    }
}
