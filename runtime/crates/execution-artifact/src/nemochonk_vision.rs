// =============================================================================
// File: nemochonk_vision.rs
// Description: NemoChonk Nano's vision tower as a resident profile (ADR-0016 amendment of 2026-12-23): metadata version 15, the closed source table of its `pixtral` mmproj with every tensor kept in its file's encoding, the structural validation that holds a manifest to it, and the builder of its metadata.
// Example: let metadata = nemochonk_vision_resident_metadata(vision, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `nemochonk-vision-tower` (profile kind 20, schedule class 2, the other
//! tower's): every tensor of the mmproj GGUF under its own name and in its own encoding, matrices
//! row-major in the weights span on 256-byte boundaries, vectors in the constants span. The block is
//! [`VisionMetadata`], the words of metadata version 5 under a domain of its own: the profile, never
//! the block, says which graph a tower runs. Two of its words read differently here, for the tower
//! learns no position table and writes a break row between its merged rows:
//!
//! - `position_side` is the most patches a side the rotary reaches (110: 1,540 pixels of 14);
//! - `max_rows` is what an image of that side leaves, `n² + n − 1` rows for `n` merged rows a side
//!   (3,079), and `min_rows` is one.
//!
//! The manifest is [`super::vision_manifest`]'s, as every tower's is.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, ResidentMetadata, ResidentMetadataContext,
    ResidentMetadataSource, VISION_SCHEDULE_CLASS, VisionMetadata, VisionSourceSpan,
    WEIGHTS_SPAN_KIND, align_up, is_zero,
};
use crate::{ExecutionArtifactResult, NEMOCHONK_VISION_FORMATS, refusal};
use tenta_core_types::{ContentHash, ModelShape, SchemaId};

/// Metadata version 15, which only this profile carries, and its domain.
pub const NEMOCHONK_VISION_METADATA_VERSION: u32 = 15;
pub const NEMOCHONK_VISION_METADATA_DOMAIN: &[u8; 28] = b"tentaforge-model-metadata/15";
/// The architecture name the tower's metadata declares.
pub const NEMOCHONK_VISION_ARCHITECTURE: &str = "nemochonk-vision";

/// Every matrix starts on this boundary of the weights span.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The encoding of a vector, the patch embedding and the patch merger: `F32`, fixed code 0.
const CONSTANT_ENCODING: u32 = 0;

/// **Holds a block to the tower's geometry**: what every tower's block is held to, two rotary axes a
/// head, a side of whole merged rows and the rows that side leaves.
///
/// # Errors
/// A block of another geometry.
pub fn admit_nemochonk_vision(vision: &VisionMetadata) -> ExecutionArtifactResult<()> {
    vision.admit()?;
    let side = vision.position_side / vision.spatial_merge;
    if !vision.position_side.is_multiple_of(vision.spatial_merge)
        || !(vision.hidden / vision.heads).is_multiple_of(4)
        || vision.min_rows != 1
        || side
            .checked_mul(side)
            .and_then(|rows| rows.checked_add(side - 1))
            != Some(vision.max_rows)
    {
        return Err(refusal("the vision block is not a Nano tower's geometry"));
    }
    Ok(())
}

/// **The model shape the block determines**: every tower's ([`VisionMetadata::model_shape`]), its
/// window the most patches of one image, `position_side²` (12,100): a break row stands for no patch.
///
/// # Errors
/// A block [`admit_nemochonk_vision`] refuses.
pub fn nemochonk_vision_shape(vision: &VisionMetadata) -> ExecutionArtifactResult<ModelShape> {
    admit_nemochonk_vision(vision)?;
    let side = vision.position_side as usize;
    Ok(ModelShape {
        context: side * side,
        ..vision.model_shape()?
    })
}

/// **Every source the block determines, in byte order of its name, with its dimensions** (GGUF
/// order, innermost first).
#[must_use]
pub fn nemochonk_vision_sources(vision: &VisionMetadata) -> Vec<(String, Vec<u64>)> {
    let [h, f, out, p, c] = [
        vision.hidden,
        vision.feed_forward,
        vision.projection,
        vision.patch_size,
        vision.channels,
    ]
    .map(u64::from);
    let mut sources = Vec::with_capacity(vision.blocks as usize * 9 + 7);
    for block in 0..vision.blocks {
        for (suffix, dimensions) in [
            ("attn_k", vec![h, h]),
            ("attn_out", vec![h, h]),
            ("attn_q", vec![h, h]),
            ("attn_v", vec![h, h]),
            ("ffn_down", vec![f, h]),
            ("ffn_gate", vec![h, f]),
            ("ffn_up", vec![h, f]),
            ("ln1", vec![h]),
            ("ln2", vec![h]),
        ] {
            sources.push((format!("v.blk.{block}.{suffix}.weight"), dimensions));
        }
    }
    for (name, dimensions) in [
        ("mm.1.weight", vec![h, out]),
        ("mm.2.weight", vec![out, out]),
        ("mm.input_norm.weight", vec![h]),
        (
            "mm.patch_merger.weight",
            vec![u64::from(vision.merged_width()), h],
        ),
        ("v.patch_embd.weight", vec![p, p, c, h]),
        ("v.pre_ln.weight", vec![h]),
        ("v.token_embd.img_break", vec![out]),
    ] {
        sources.push((name.to_owned(), dimensions));
    }
    sources.sort_unstable();
    sources
}

/// The resident code a Nano tower keeps a tensor of the GGUF storage `ggml_type` in, or `None` for a
/// storage it does not hold.
#[must_use]
pub fn nemochonk_vision_encoding(ggml_type: u32) -> Option<u32> {
    NEMOCHONK_VISION_FORMATS
        .iter()
        .find(|format| format.0 == ggml_type)
        .map(|format| format.1)
}

/// Whether the tower's graph reads `name` as `F32` alone: a vector, the patch embedding and the
/// merger, which its converter never quantises.
fn is_f32_alone(name: &str, dimensions: &[u64]) -> bool {
    dimensions.len() == 1 || matches!(name, "v.patch_embd.weight" | "mm.patch_merger.weight")
}

fn build(
    snapshot: ContentHash,
    vision: VisionMetadata,
    identity: &ContentHash,
    spans: &[VisionSourceSpan],
) -> ExecutionArtifactResult<(ResidentMetadata, ConstructorLayout)> {
    let shape = nemochonk_vision_shape(&vision)?;
    let names = nemochonk_vision_sources(&vision);
    if spans.len() != names.len() {
        return Err(refusal("the file's tensors are not a Nano tower's"));
    }
    let mut ordered: Vec<&VisionSourceSpan> = spans.iter().collect();
    ordered.sort_unstable_by(|left, right| left.name.cmp(&right.name));
    let (mut weights, mut constants) = (0_u64, 0_u64);
    let mut sources = Vec::with_capacity(names.len());
    let mut ranges = Vec::with_capacity(names.len());
    for ((name, dimensions), span) in names.into_iter().zip(ordered) {
        if span.name != name || span.dimensions != dimensions {
            return Err(refusal(&format!(
                "{} is not the Nano tower's {name} of {dimensions:?}",
                span.name
            )));
        }
        let &(_, _, elements, block_bytes) = NEMOCHONK_VISION_FORMATS
            .iter()
            .find(|format| format.1 == span.encoding)
            .filter(|_| span.encoding == CONSTANT_ENCODING || !is_f32_alone(&name, &dimensions))
            .ok_or_else(|| {
                refusal(&format!(
                    "{name} is stored in encoding {}, which a Nano tower does not hold there",
                    span.encoding
                ))
            })?;
        let vector = dimensions.len() == 1;
        // a matrix is its last dimension's rows of the product of the others
        let (rows, columns) = match dimensions.split_last() {
            Some((rows, rest)) if !vector => (*rows, rest.iter().product::<u64>()),
            _ => (dimensions.iter().product::<u64>(), 1),
        };
        let blocks = if vector {
            Some(rows)
        } else {
            columns
                .is_multiple_of(u64::from(elements))
                .then(|| rows * (columns / u64::from(elements)))
        };
        if blocks.and_then(|blocks| blocks.checked_mul(u64::from(block_bytes))) != Some(span.length)
        {
            return Err(refusal(&format!(
                "{name}'s payload is not its dimensions in its encoding"
            )));
        }
        let end = span
            .offset
            .checked_add(span.length)
            .ok_or_else(|| refusal("a Nano tower tensor lies past the file"))?;
        ranges.push((span.offset, end));
        let (kind, cursor, alignment) = if vector {
            (CONSTANTS_SPAN_KIND, &mut constants, 4)
        } else {
            (WEIGHTS_SPAN_KIND, &mut weights, WEIGHT_ALIGNMENT)
        };
        let offset = align_up(*cursor, alignment)?;
        *cursor = offset
            .checked_add(span.length)
            .ok_or_else(|| refusal("the Nano tower's arena overflows"))?;
        sources.push(ResidentMetadataSource {
            name,
            source_artifact_hash: identity.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: kind,
            destination_offset: offset,
            destination_length: span.length,
            destination_rows: u32::try_from(rows).map_err(|_| refusal("rows exceed limit"))?,
            destination_columns: u32::try_from(columns)
                .map_err(|_| refusal("columns exceed limit"))?,
            destination_groups: 0,
            destination_encoding: span.encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block_bytes,
            destination_alignment: alignment,
        });
    }
    ranges.sort_unstable();
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("the Nano tower's tensors overlap in the file"));
    }
    Ok((
        ResidentMetadata {
            metadata_version: NEMOCHONK_VISION_METADATA_VERSION,
            model_snapshot_hash: snapshot,
            architecture_name: NEMOCHONK_VISION_ARCHITECTURE.to_owned(),
            shape,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: Some(vision),
            audio: None,
            moe: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            muse_glimmer: None,
            nemochonk: None,
            sources,
            layers: Vec::new(),
            head_source_index: 0,
            output_norm_source_index: 0,
            embedding_source_index: 0,
            schedule_class: VISION_SCHEDULE_CLASS,
            regions: Vec::new(),
        },
        ConstructorLayout {
            weight_length: align_up(weights, WEIGHT_ALIGNMENT)?,
            metadata_offset: align_up(constants, 8)?,
        },
    ))
}

/// **The resident metadata of a Nano tower file**: every tensor of `spans` held to the block's
/// names, dimensions and encodings, then placed in name order.
///
/// # Errors
/// A block of another geometry, or a tensor that is missing, foreign, reshaped or in an encoding the
/// tower does not hold there, by its name.
pub fn nemochonk_vision_resident_metadata(
    vision: VisionMetadata,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[VisionSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    build(model_snapshot_hash, vision, source_artifact_hash, spans).map(|(metadata, _)| metadata)
}

/// **Holds a metadata section to the amendment**: it is the one its own block and spans build,
/// inside the admitted file and under the expected snapshot. Answers the constructor layout.
pub(super) fn validate(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
) -> ExecutionArtifactResult<ConstructorLayout> {
    let vision = metadata
        .vision
        .as_ref()
        .ok_or_else(|| refusal("a Nano tower's metadata carries the vision block"))?;
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || manifest.schedule_class != VISION_SCHEDULE_CLASS
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    let mut spans = Vec::with_capacity(metadata.sources.len());
    for source in &metadata.sources {
        let hash = &source.source_content_hash;
        if hash.domain().name() != "tentaforge-model-source"
            || hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(hash.digest())
            || source
                .source_byte_offset
                .checked_add(source.source_byte_length)
                .is_none_or(|end| end > context.admitted_source.length)
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        spans.push(VisionSourceSpan {
            name: source.name.clone(),
            offset: source.source_byte_offset,
            length: source.source_byte_length,
            dimensions: source.source_dimensions.clone(),
            encoding: source.source_encoding,
            content_hash: hash.clone(),
        });
    }
    let (expected, layout) = build(
        context.expected_model_snapshot.clone(),
        vision.clone(),
        &context.admitted_source.identity,
        &spans,
    )?;
    if *metadata != expected {
        return Err(refusal("the Nano tower's metadata is not canonical"));
    }
    Ok(layout)
}

#[cfg(test)]
#[path = "nemochonk_vision_tests.rs"]
mod tests;
