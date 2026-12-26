// =============================================================================
// File: nemochonk.rs
// Description: Canonical Nano Preview target block and physical layout (ADR-0013).
// Example: let metadata = nemochonk_resident_metadata(snapshot, members, spans)?;
// =============================================================================

use super::{
    AdmittedSourceDescriptor, CONSTANTS_SPAN_KIND, ConstructorLayout, ResidentMetadata,
    ResidentMetadataContext, ResidentMetadataSource, ResidentRegionMetadata, WEIGHTS_SPAN_KIND,
    align_up,
};
use crate::{ExecutionArtifactResult, NEMOCHONK_FORMATS, Reader, Writer, refusal};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use tenta_core_types::{ContentHash, GdpSchedule, ModelShape, SchemaId};

pub const NEMOCHONK_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/14";
pub const NEMOCHONK_METADATA_VERSION: u32 = 14;
pub const NEMOCHONK_BINDING_ID: &str = "decode-nemochonk-nano";
pub const NEMOCHONK_BINDING_DIGEST: [u8; 32] = [
    57, 39, 157, 67, 23, 13, 191, 213, 207, 38, 73, 116, 245, 164, 106, 216, 47, 14, 191, 66, 19,
    207, 240, 251, 67, 195, 196, 203, 69, 117, 77, 158,
];
pub const NEMOCHONK_EXPERT_SCALE: f32 = 3.16;
pub const NEMOCHONK_EXPERTS: usize = 512;
const HEADER: [u32; 15] = [
    NEMOCHONK_EXPERTS as u32,
    10,
    4096,
    1,
    4096,
    28,
    768,
    2,
    1,
    NEMOCHONK_EXPERT_SCALE.to_bits(),
    1e-6f32.to_bits(),
    4,
    128,
    2048,
    40,
];

/// One or two GGUF members in physical order. The schedule and routing
/// constants are closed by the version and never taken from unchecked input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NemoChonkMetadata {
    pub members: Vec<(u64, [u8; 32])>,
}

fn layer(i: usize) -> (u32, u32) {
    let sparse = (GdpSchedule::NanoPreview.words()[0] >> i) & 1;
    (
        sparse as u32,
        match i {
            2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 => 0,
            0 | 1 | 38 | 39 => 1,
            _ => 2,
        },
    )
}

impl NemoChonkMetadata {
    pub fn identity(&self) -> ExecutionArtifactResult<AdmittedSourceDescriptor> {
        if matches!(self.members.as_slice(), [first, second] if first == second) {
            return Err(refusal("duplicate Nano member"));
        }
        let mut digest = Sha256::new();
        digest.update(b"tentaforge-gguf-set/2");
        digest.update((self.members.len() as u32).to_be_bytes());
        let mut length = 0u64;
        for (ordinal, (len, hash)) in self.members.iter().enumerate() {
            if *len == 0 || *hash == [0; 32] {
                return Err(refusal("empty Nano member"));
            }
            length = length
                .checked_add(*len)
                .ok_or_else(|| refusal("Nano member sum overflow"))?;
            digest.update((ordinal as u32).to_be_bytes());
            digest.update(len.to_be_bytes());
            digest.update(hash);
        }
        let (name, hash) = match self.members.as_slice() {
            [(_, single)] => ("gguf-artifact", *single),
            [_, _] => ("gguf-set", digest.finalize().into()),
            _ => return Err(refusal("invalid Nano member count")),
        };
        Ok(AdmittedSourceDescriptor {
            identity: ContentHash::new(
                SchemaId::of_source(name).map_err(|_| refusal("bad GGUF domain"))?,
                hash,
            ),
            length,
        })
    }
    pub(super) fn encoded_len(&self) -> usize {
        32 + 4 * HEADER.len() + 40 * 8 + 4 + self.members.len() * 44
    }
    pub(super) fn encode(&self, w: &mut Writer) {
        for word in GdpSchedule::NanoPreview.words() {
            w.u64(word);
        }
        for word in HEADER {
            w.u32(word);
        }
        for i in 0..40 {
            let (a, b) = layer(i);
            w.u32(a);
            w.u32(b);
        }
        w.u32(self.members.len() as u32);
        for (i, (len, digest)) in self.members.iter().enumerate() {
            w.u32(i as u32);
            w.u64(*len);
            w.bytes(digest);
        }
    }
    pub(super) fn decode(r: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        for word in GdpSchedule::NanoPreview.words() {
            if r.u64()? != word {
                return Err(refusal("invalid Nano GDP schedule"));
            }
        }
        for word in HEADER {
            if r.u32()? != word {
                return Err(refusal("invalid Nano routing or index constants"));
            }
        }
        for i in 0..40 {
            if (r.u32()?, r.u32()?) != layer(i) {
                return Err(refusal("invalid Nano layer order"));
            }
        }
        let n = r.u32()?;
        if !(1..=2).contains(&n) {
            return Err(refusal("invalid Nano member count"));
        }
        let mut members = Vec::new();
        for i in 0..n {
            if r.u32()? != i {
                return Err(refusal("invalid Nano member order"));
            }
            let len = r.u64()?;
            let mut hash = [0; 32];
            hash.copy_from_slice(r.take(32)?);
            members.push((len, hash));
        }
        let result = Self { members };
        result.identity()?;
        Ok(result)
    }
}

/// Expected canonical dimensions without the optional GGUF singleton suffix.
fn directory() -> BTreeMap<String, Vec<u64>> {
    let mut names = BTreeMap::new();
    let mut add = |p: &str, roles: &str, dims: &[u64]| {
        for role in roles.split_whitespace() {
            let suffix = if role.ends_with(".bias") {
                ""
            } else {
                ".weight"
            };
            names.insert(format!("{p}{role}{suffix}"), dims.to_vec());
        }
    };
    add("", "hc_head_read", &[3]);
    add("", "token_embd output", &[3072, 262144]);
    add("", "output_norm", &[3072]);
    for i in 0..40 {
        let p = &format!("blk.{i}.");
        let (attention, ff) = layer(i);
        add(p, "attn_norm", &[3072]);
        add(p, "hc_attn_mix", &[3, 3]);
        add(p, "hc_attn_read hc_attn_write", &[3]);
        if attention == 1 {
            add(p, "attn_k attn_v", &[3072, 256]);
            add(p, "attn_q", &[3072, 4096]);
            add(p, "attn_output", &[4096, 3072]);
            add(p, "indexer.attn_k", &[3072, 128]);
            add(p, "indexer.attn_q_b", &[3072, 512]);
            add(p, "indexer.proj", &[3072, 4]);
            add(p, "indexer.k_norm.bias indexer.k_norm", &[128]);
            add(p, "indexer.q_norm.bias indexer.q_norm", &[3072]);
        } else {
            add(p, "attn_gate", &[3072, 1536]);
            add(p, "attn_k", &[3072, 9216]);
            add(p, "attn_v", &[3072, 4608]);
            add(p, "attn_q", &[3072, 3072]);
            add(p, "attn_output", &[1536, 3072]);
            add(p, "ssm_a ssm_dt.bias", &[24]);
            add(p, "ssm_alpha", &[3072, 24]);
            add(p, "ssm_beta", &[3072, 72]);
            add(p, "ssm_conv1d", &[4, 16896]);
            add(p, "ssm_norm", &[1536]);
        }
        if ff == 0 {
            continue;
        }
        add(p, "hc_ffn_mix", &[3, 3]);
        add(p, "hc_ffn_read hc_ffn_write", &[3]);
        add(p, "ffn_norm", &[3072]);
        if ff == 1 {
            add(p, "ffn_up", &[3072, 12288]);
            add(p, "ffn_down", &[12288, 3072]);
        } else {
            add(p, "hc_moe_read", &[3]);
            add(p, "exp_probs_b.bias", &[512]);
            add(p, "ffn_down_exps", &[4096, 768, 512]);
            add(p, "ffn_up_exps", &[768, 4096, 512]);
            add(p, "ffn_down_shexp", &[4096, 3072]);
            add(p, "ffn_up_shexp", &[3072, 4096]);
            add(p, "ffn_gate_inp", &[3072, 512]);
            add(p, "ffn_latent_down", &[3072, 768]);
            add(p, "ffn_latent_up", &[768, 3072]);
            add(p, "ffn_pre_exp_norm", &[3072]);
            add(p, "ffn_routed_norm", &[768]);
        }
    }
    names
}

/// The immutable directory fields of a target tensor. Offsets are measured
/// from the start of the ordered concatenation of the original members.
#[derive(Clone, Debug)]
pub struct NanoSourceSpan {
    pub name: String,
    pub dimensions: Vec<u64>,
    pub offset: u64,
    pub length: u64,
    pub ggml_type: u32,
    pub digest: [u8; 32],
}

fn permitted(name: &str, rank: usize, cols: u64, code: u32) -> bool {
    if rank == 1 || name.ends_with(".ssm_conv1d.weight") || name.ends_with(".ffn_gate_inp.weight") {
        code == 0
    } else if cols == 3 || name.ends_with(".indexer.proj.weight") {
        matches!(code, 0 | 30)
    } else if name.ends_with("_exps.weight") {
        matches!(code, 39 | 16 | 17 | 22 | 18 | 21 | 19)
    } else {
        matches!(code, 8 | 30 | 12 | 13 | 14 | 23)
    }
}

/// Recompute the complete canonical target layout from authenticated spans.
/// The caller separately verifies member contents against the source files.
pub fn nemochonk_resident_metadata(
    snapshot: ContentHash,
    block: NemoChonkMetadata,
    spans: Vec<NanoSourceSpan>,
) -> ExecutionArtifactResult<ResidentMetadata> {
    build(snapshot, block, spans).map(|(metadata, _)| metadata)
}

/// Packed geometry of one Nano tensor, with all outer dimensions flattened.
/// This describes storage only. Admission still requires the complete profile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct NanoRowGeometry {
    pub ggml_type: u32,
    pub columns: u64,
    pub rows: u64,
    pub stride: u64,
}

fn nano_format(encoding: u32) -> ExecutionArtifactResult<(u32, u32, u32, u32)> {
    NEMOCHONK_FORMATS
        .iter()
        .copied()
        .find(|r| r.1 == encoding)
        .ok_or_else(|| refusal("invalid Nano source code"))
}

impl NanoRowGeometry {
    fn checked(
        dimensions: &[u64],
        length: u64,
        format: (u32, u32, u32, u32),
    ) -> ExecutionArtifactResult<Self> {
        let (ggml_type, _, elements, bytes) = format;
        let elements = u64::from(elements);
        let invalid = || refusal("invalid Nano tensor encoding or row size");
        let (&columns, outer) = dimensions.split_first().ok_or_else(invalid)?;
        if outer.len() > 3 || length == 0 || !columns.is_multiple_of(elements) {
            return Err(invalid());
        }
        let rows = outer
            .iter()
            .try_fold(1u64, |n, &d| n.checked_mul(d))
            .ok_or_else(invalid)?;
        let stride = (columns / elements)
            .checked_mul(u64::from(bytes))
            .ok_or_else(invalid)?;
        if rows.checked_mul(stride) != Some(length) {
            return Err(invalid());
        }
        Ok(Self {
            ggml_type,
            columns,
            rows,
            stride,
        })
    }

    /// **The rows of the tensor `name` of `dimensions`, innermost first, stored as `ggml_type`**, where the model's files
    /// have that type for it.
    ///
    /// # Errors
    ///
    /// Any other type, by the tensor and the type.
    pub fn stored(name: &str, dimensions: &[u64], ggml_type: u32) -> ExecutionArtifactResult<Self> {
        let columns = dimensions.first().copied().unwrap_or(0);
        let format = NEMOCHONK_FORMATS.iter().copied();
        let format = format
            .filter(|_| permitted(name, dimensions.len(), columns, ggml_type))
            .find(|own| own.0 == ggml_type)
            .ok_or_else(|| refusal(&format!("{name} is stored as type {ggml_type}")))?;
        let elements = dimensions.iter().product::<u64>();
        let length = elements / u64::from(format.2) * u64::from(format.3);
        Self::checked(dimensions, length, format)
    }

    /// The bytes of all its rows.
    #[must_use]
    pub const fn bytes(&self) -> u64 {
        self.rows * self.stride
    }

    /// The code its GGML type has in a manifest.
    ///
    /// # Errors
    ///
    /// None for rows [`Self::stored`] answered.
    pub fn encoding(&self) -> ExecutionArtifactResult<u32> {
        let format = NEMOCHONK_FORMATS.iter().find(|r| r.0 == self.ggml_type);
        format
            .map(|own| own.1)
            .ok_or_else(|| refusal("unknown Nano storage"))
    }
}

impl crate::ManifestTensorDescriptor {
    /// Recover the original GGML storage code and byte pitch from the Nano registry.
    pub fn nano_row_geometry(&self) -> ExecutionArtifactResult<NanoRowGeometry> {
        NanoRowGeometry::checked(&self.dimensions, self.length, nano_format(self.encoding)?)
    }
}

fn build(
    snapshot: ContentHash,
    block: NemoChonkMetadata,
    spans: Vec<NanoSourceSpan>,
) -> ExecutionArtifactResult<(ResidentMetadata, ConstructorLayout)> {
    let source = block.identity()?;
    let names = directory();
    if spans.len() != 1048 || spans.len() != names.len() {
        return Err(refusal("invalid Nano reference count"));
    }
    let boundary = block
        .members
        .first()
        .ok_or_else(|| refusal("missing Nano member"))?
        .0;
    let domain = SchemaId::of_source("tentaforge-model-source")
        .map_err(|_| refusal("invalid Nano tensor domain"))?;
    let mut ranges = Vec::with_capacity(names.len());
    let mut sources = Vec::with_capacity(names.len());
    let (mut weights, mut constants) = (0u64, 0u64);
    for ((name, dims), span) in names.into_iter().zip(spans) {
        if span.name != name
            || span.dimensions.len() > 4
            || !span
                .dimensions
                .strip_prefix(dims.as_slice())
                .is_some_and(|tail| tail.iter().all(|&d| d == 1))
            || span.digest == [0; 32]
        {
            return Err(refusal("invalid Nano tensor directory"));
        }
        let columns = *dims.first().ok_or_else(|| refusal("empty Nano tensor"))?;
        let &format = NEMOCHONK_FORMATS
            .iter()
            .find(|r| r.0 == span.ggml_type)
            .ok_or_else(|| refusal("unknown Nano storage"))?;
        let encoding = format.1;
        if !permitted(&name, dims.len(), columns, span.ggml_type) {
            return Err(refusal("invalid Nano tensor encoding or row size"));
        }
        let geometry = NanoRowGeometry::checked(&span.dimensions, span.length, format)?;
        let end = span
            .offset
            .checked_add(span.length)
            .filter(|&end| end <= source.length)
            .ok_or_else(|| refusal("Nano tensor exceeds file set"))?;
        if span.offset < boundary && end > boundary {
            return Err(refusal("Nano tensor straddles members"));
        }
        ranges.push((span.offset, end));
        let (cursor, alignment, kind) = if dims.len() == 1 {
            (&mut constants, 4, CONSTANTS_SPAN_KIND)
        } else {
            (&mut weights, 256, WEIGHTS_SPAN_KIND)
        };
        let offset = align_up(*cursor, alignment)?;
        *cursor = offset
            .checked_add(span.length)
            .ok_or_else(|| refusal("Nano destination overflow"))?;
        sources.push(ResidentMetadataSource {
            name,
            source_artifact_hash: source.identity.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: span.dimensions,
            source_encoding: encoding,
            source_content_hash: ContentHash::new(domain.clone(), span.digest),
            destination_span: kind,
            destination_offset: offset,
            destination_length: span.length,
            destination_rows: geometry.rows as u32,
            destination_columns: columns as u32,
            destination_groups: 0,
            destination_encoding: encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: format.3,
            destination_alignment: alignment,
        });
    }
    ranges.sort_unstable();
    if ranges
        .windows(2)
        .any(|pair| matches!(pair,[a,b] if a.1>b.0))
        || !ranges.iter().any(|r| r.0 < boundary)
        || (block.members.len() == 2 && !ranges.iter().any(|r| r.0 >= boundary))
    {
        return Err(refusal("overlapping or unused Nano member"));
    }
    let index = |name: &str| {
        sources
            .binary_search_by(|s| s.name.as_str().cmp(name))
            .map(|i| i as u32)
            .map_err(|_| refusal("missing Nano output source"))
    };
    Ok((
        ResidentMetadata {
            metadata_version: NEMOCHONK_METADATA_VERSION,
            model_snapshot_hash: snapshot,
            architecture_name: "nemochonk".to_owned(),
            shape: ModelShape::nemochonk_nano(),
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            moe: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            muse_glimmer: None,
            nemochonk: Some(block),
            head_source_index: index("output.weight")?,
            output_norm_source_index: index("output_norm.weight")?,
            embedding_source_index: index("token_embd.weight")?,
            sources,
            layers: Vec::new(),
            schedule_class: 7,
            regions: (0..2)
                .map(|ordinal| ResidentRegionMetadata {
                    region_ordinal: ordinal,
                    region_kind: ordinal,
                    state_role: 3,
                    layer_start: 0,
                    layer_count: 40,
                })
                .collect(),
        },
        ConstructorLayout {
            weight_length: align_up(weights, 256)?,
            metadata_offset: align_up(constants, 8)?,
        },
    ))
}

pub(super) fn validate(
    metadata: &ResidentMetadata,
    ctx: &ResidentMetadataContext<'_>,
) -> ExecutionArtifactResult<ConstructorLayout> {
    let binding = ctx.expected_binding_schema;
    let block = metadata
        .nemochonk
        .as_ref()
        .ok_or_else(|| refusal("missing Nano block"))?;
    if block.identity()? != *ctx.admitted_source
        || metadata.model_snapshot_hash != *ctx.expected_model_snapshot
        || binding.id != NEMOCHONK_BINDING_ID
        || binding.version != 1
        || binding.hash.domain().name() != "binding-schema"
        || binding.hash.domain().version() != 1
        || *binding.hash.digest() != NEMOCHONK_BINDING_DIGEST
        || ctx
            .manifest
            .is_some_and(|m| m.profile != ctx.profile.descriptor() || m.schedule_class != 7)
    {
        return Err(refusal("invalid Nano binding"));
    }
    if let Some(manifest) = ctx.manifest {
        if manifest.sections.len() != 1
            || manifest.spans.iter().any(|span| span.alignment != 256)
            || manifest
                .spans
                .first()
                .is_none_or(|span| span.arena_offset != 0)
        {
            return Err(refusal("noncanonical Nano spans or sections"));
        }
        for source in &metadata.sources {
            let tensor = super::manifest_tensor(
                manifest,
                &source.name,
                u32::from(source.source_encoding == 0),
            )?;
            if tensor.provenance != "gguf" || !valid_leaves(source, &tensor.chunks)? {
                return Err(refusal("inconsistent Nano tensor provenance or leaves"));
            }
        }
    }
    let spans = metadata
        .sources
        .iter()
        .map(|s| {
            Ok(NanoSourceSpan {
                name: s.name.clone(),
                dimensions: s.source_dimensions.clone(),
                offset: s.source_byte_offset,
                length: s.source_byte_length,
                ggml_type: nano_format(s.source_encoding)?.0,
                digest: *s.source_content_hash.digest(),
            })
        })
        .collect::<ExecutionArtifactResult<Vec<_>>>()?;
    let (expected, layout) = build(ctx.expected_model_snapshot.clone(), block.clone(), spans)?;
    if metadata != &expected || metadata.shape.rope_base.to_bits() != 0 {
        return Err(refusal("noncanonical Nano metadata"));
    }
    Ok(layout)
}

/// Whether these are the leaves the source's digest was made over: a tensor stored as the file has it, so its own.
fn valid_leaves(
    source: &ResidentMetadataSource,
    leaves: &[crate::ChunkDigest],
) -> ExecutionArtifactResult<bool> {
    Ok(
        leaves.len() == crate::chunk_count(source.source_byte_length)?
            && crate::source_tree_digest(source.source_byte_length, leaves)?
                == *source.source_content_hash.digest(),
    )
}

/// Derive a manifest from already authenticated leaves. The encoded section
/// must be byte-identical to the canonical target in this source context.
pub fn nemochonk_manifest(
    metadata: &ResidentMetadata,
    bytes: &[u8],
    ctx: &ResidentMetadataContext<'_>,
    leaves: Vec<Vec<crate::ChunkDigest>>,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    if ctx.profile.name != crate::NEMOCHONK_PROFILE_NAME || metadata.encode(ctx)? != bytes {
        return Err(refusal("inconsistent Nano metadata section"));
    }
    let layout = validate(metadata, ctx)?;
    for (source, chunks) in metadata.sources.iter().zip(&leaves) {
        if !valid_leaves(source, chunks)? {
            return Err(refusal("inconsistent Nano leaf digest"));
        }
    }
    super::kept_rows_manifest(
        metadata,
        bytes,
        ctx.profile,
        ctx.expected_binding_schema,
        leaves,
        (layout.weight_length, layout.metadata_offset),
        7,
    )
}

/// Metadata-14 branch words as (sparse attention, feed-forward kind).
/// The feed-forward tag is 0 for absent, 1 for dense, and 2 for routed.
#[must_use]
pub fn nemochonk_branches(id: usize) -> Option<(bool, u32)> {
    if id >= 40 {
        return None;
    }
    let (a, b) = layer(id);
    Some((a == 1, b))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BindingSchemaExpectation, ResidentProfileKind};

    #[test]
    fn nano_set_refuses_a_repeated_member_before_placement() {
        let first = (17, [1; 32]);
        let second = (17, [2; 32]);
        let identity = |members| NemoChonkMetadata { members }.identity();
        assert!(identity(vec![first, first]).is_err());
        assert_eq!(identity(vec![first]).unwrap().length, 17);
        let pair = identity(vec![first, second]).unwrap();
        assert_eq!(pair.length, 34);
        assert_ne!(
            pair.identity,
            identity(vec![second, first]).unwrap().identity
        );
    }

    fn hash(name: &str, version: u32, digest: [u8; 32]) -> ContentHash {
        ContentHash::new(SchemaId::new(name, version).unwrap(), digest)
    }

    fn fixture(split: bool) -> ResidentMetadata {
        let mut cursor = 64;
        let mut members = vec![];
        let mut spans = vec![];
        for (i, (name, dimensions)) in directory().into_iter().enumerate() {
            if i == 500 && split {
                members.push((cursor, [4; 32]));
                cursor += 64;
            }
            let (ggml_type, block, bytes) = if name.ends_with("_exps.weight") {
                (39, 32, 17)
            } else if permitted(&name, dimensions.len(), dimensions[0], 8) {
                (8, 32, 34)
            } else {
                (0, 1, 4)
            };
            let length = dimensions.iter().product::<u64>() / block * bytes;
            spans.push(NanoSourceSpan {
                name,
                dimensions,
                offset: cursor,
                length,
                ggml_type,
                digest: crate::source_tree_digest(
                    length,
                    &vec![[13; 32]; crate::chunk_count(length).unwrap()],
                )
                .unwrap(),
            });
            cursor += length;
        }
        members.push((cursor - members.first().map_or(0, |m| m.0), [6; 32]));
        nemochonk_resident_metadata(
            hash("model-snapshot", 2, [1; 32]),
            NemoChonkMetadata { members },
            spans,
        )
        .unwrap()
    }

    #[test]
    fn nano_rows_preserve_each_storage_code_and_reject_invalid_extents() {
        for format @ (ggml_type, encoding, elements, bytes) in NEMOCHONK_FORMATS {
            let columns = u64::from(elements) * 2;
            let stride = u64::from(bytes) * 2;
            assert_eq!(nano_format(encoding).unwrap(), format);
            assert_eq!(
                NanoRowGeometry::checked(&[columns, 3, 7, 1], stride * 21, format).unwrap(),
                NanoRowGeometry {
                    ggml_type,
                    columns,
                    rows: 21,
                    stride
                }
            );
            assert!(NanoRowGeometry::checked(&[columns], stride - 1, format).is_err());
            if elements > 1 {
                assert!(NanoRowGeometry::checked(&[columns + 1], stride, format).is_err());
            }
        }
        assert!(nano_format(u32::MAX).is_err());
        let f = nano_format(0).unwrap();
        for dims in [
            &[][..],
            &[0],
            &[1, 0],
            &[1, 1, 1, 1, 1],
            &[u64::MAX],
            &[1, u64::MAX, 2],
            &[1, u64::MAX],
        ] {
            assert!(NanoRowGeometry::checked(dims, 4, f).is_err());
        }
        assert!(NanoRowGeometry::checked(&[1, 0], 0, f).is_err());
    }

    #[test]
    fn nano_complete_metadata_and_tree_round_trip() {
        let profile = crate::resident_profiles()
            .unwrap()
            .iter()
            .find(|p| p.name == crate::NEMOCHONK_PROFILE_NAME)
            .unwrap();
        let binding = BindingSchemaExpectation {
            id: NEMOCHONK_BINDING_ID.into(),
            version: 1,
            hash: hash("binding-schema", 1, NEMOCHONK_BINDING_DIGEST),
        };
        assert_eq!(
            profile.decode_body().unwrap().profile_kind,
            ResidentProfileKind::NemoChonkNano
        );
        for split in [false, true] {
            let m = fixture(split);
            let source = m.nemochonk.as_ref().unwrap().identity().unwrap();
            let ctx = ResidentMetadataContext {
                profile,
                manifest: None,
                admitted_source: &source,
                expected_model_snapshot: &m.model_snapshot_hash,
                expected_binding_schema: &binding,
            };
            let bytes = m.encode(&ctx).unwrap();
            let leaves = m
                .sources
                .iter()
                .map(|s| vec![[13; 32]; crate::chunk_count(s.destination_length).unwrap()])
                .collect();
            let manifest = nemochonk_manifest(&m, &bytes, &ctx, leaves).unwrap();
            let manifest = crate::ExecutionManifest::decode(&manifest.encode().unwrap()).unwrap();
            let full = ResidentMetadataContext {
                manifest: Some(&manifest),
                ..ctx
            };
            assert_eq!(ResidentMetadata::decode(&bytes, &full).unwrap(), m);
            for change in 0..6 {
                let mut malformed = manifest.clone();
                match change {
                    0 => malformed.sections.push(malformed.sections[0].clone()),
                    1 => malformed.spans[0].alignment = 8,
                    2 => malformed.spans[1].alignment = 8,
                    3 => malformed.tensors[0].provenance = "other".into(),
                    4 => {
                        malformed
                            .tensors
                            .iter_mut()
                            .find(|t| t.chunks.len() == 1)
                            .unwrap()
                            .chunks[0][0] ^= 1
                    }
                    _ => {
                        malformed
                            .tensors
                            .iter_mut()
                            .find(|t| t.chunks.len() > 1)
                            .unwrap()
                            .chunks[1][0] ^= 1
                    }
                }
                let context = ResidentMetadataContext {
                    manifest: Some(&malformed),
                    ..ctx
                };
                assert!(validate(&m, &context).is_err());
            }
            let mut foreign = manifest.clone();
            foreign.schedule_class = 1;
            assert!(foreign.encode().is_err());
            let mut bad = bytes.clone();
            bad.push(0);
            assert!(ResidentMetadata::decode_wire(&bad).is_err());
            assert!(ResidentMetadata::decode_wire(&bytes[..bytes.len() - 1]).is_err());
            let offset = bytes
                .windows(32)
                .position(|w| {
                    w == GdpSchedule::NanoPreview
                        .words()
                        .into_iter()
                        .flat_map(u64::to_le_bytes)
                        .collect::<Vec<_>>()
                })
                .unwrap();
            for pos in [
                27,
                28,
                offset,
                offset + 8,
                offset + 16,
                offset + 24,
                offset + 32,
                offset + 92,
                offset + 96,
                offset + 412,
                offset + 416,
            ] {
                let mut bad = bytes.clone();
                bad[pos] ^= 1;
                assert!(ResidentMetadata::decode_wire(&bad).is_err(), "offset {pos}");
            }
            for field in 0..12 {
                let mut bad = m.clone();
                let first = &mut bad.sources[0];
                match field {
                    0 => first.destination_offset += 256,
                    1 => first.source_dimensions[0] += 1,
                    2 => first.destination_row_padding = 1,
                    3 => first.source_byte_length -= 1,
                    4 => first.source_content_hash = hash("tentaforge-model-source", 2, [0; 32]),
                    5 => bad.shape.rope_base = -0.0,
                    6 => {
                        bad.shape
                            .recurrence
                            .as_mut()
                            .unwrap()
                            .full_attention_interval = 4
                    }
                    7 => bad.nemochonk.as_mut().unwrap().members[0].1[1] ^= 1,
                    8 => bad.sources.swap(0, 1),
                    9 => first.source_byte_offset = u64::MAX,
                    10 => first.source_byte_offset = m.nemochonk.as_ref().unwrap().members[0].0 - 1,
                    _ => bad.regions[0].state_role = 1,
                }
                assert!(bad.encode(&ctx).is_err(), "case {field}");
            }
        }
    }
}
