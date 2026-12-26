// =============================================================================
// File: manifest.rs
// Description: An ADR-0016 resident manifest read the same way by every backend: its spans, the
//              weights arena's records, a record's real rows and row bytes, the norms in the
//              constants span, and the arena's resident tail.
// Example: let (sources, end) = arena_of(&metadata)?;
// =============================================================================

//! Moved out of the AMD backend's `kernels/plan.rs` unchanged (TF-P02-077, B1 slice S4). These read
//! only `tenta-execution-artifact`'s manifest and metadata and answer plain values; what an engine
//! makes of them — its planes, layers and programs — stays the engine's.

use std::io;
use tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT;
use tenta_execution_artifact::{
    AFFINE_STEP_COLUMNS, ResidentLayerMetadata, ResidentMetadata, ResidentMetadataSource,
    ResidentNormReference,
};

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The destination span holding the weights arena.
pub const SPAN_WEIGHTS: u32 = 0;
/// The destination span holding the constants.
pub const SPAN_CONSTANTS: u32 = 1;

/// One source record's place in the weights arena, in the order the manifest lists it.
///
/// The `fill` callbacks below walk these: a caller that owns the file reads the source tensor the
/// record's `index` names and transcodes it into a destination slice of exactly `length` bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ArenaSource {
    /// The record's index in `ResidentMetadata::sources`.
    pub index: u32,
    /// Where the record's destination bytes begin in the weights arena.
    pub offset: u64,
    /// How many destination bytes the record occupies.
    pub length: u64,
}

/// The source record a reference names.
///
/// # Errors
///
/// `InvalidData` for an index the manifest does not hold.
pub fn source_at(metadata: &ResidentMetadata, index: u32) -> io::Result<&ResidentMetadataSource> {
    metadata.sources.get(index as usize).ok_or_else(|| {
        invalid(format!(
            "the manifest names source {index}, which it does not hold"
        ))
    })
}

/// What one row of an embedding table occupies, from the record's own block width: whole
/// 256-element super-blocks, or for an MLX affine table (code 185) whole 128-column steps.
pub fn embedding_row_bytes(source: &ResidentMetadataSource) -> io::Result<usize> {
    let columns = usize::try_from(source.destination_columns)
        .map_err(|_| invalid("an embedding is wider than a usize can name".to_owned()))?;
    let block = usize::try_from(source.destination_block_bytes)
        .map_err(|_| invalid("an embedding block is wider than a usize can name".to_owned()))?;
    let step = if source.destination_encoding == MLX_AFFINE_RESIDENT {
        AFFINE_STEP_COLUMNS
    } else {
        256
    };
    if columns == 0 || columns % step != 0 {
        return Err(invalid(format!(
            "an embedding row is a whole number of {step}-element blocks"
        )));
    }
    columns
        .checked_div(step)
        .and_then(|steps| steps.checked_mul(block))
        .ok_or_else(|| invalid("an embedding row length overflows".to_owned()))
}

/// The rows a record really carries, padding excluded.
pub fn real_rows(source: &ResidentMetadataSource) -> io::Result<usize> {
    let rows = usize::try_from(source.destination_rows)
        .map_err(|_| invalid("a plane has more rows than a usize can name".to_owned()))?;
    let padding = usize::try_from(source.destination_row_padding)
        .map_err(|_| invalid("a plane's padding exceeds a usize".to_owned()))?;
    rows.checked_sub(padding)
        .ok_or_else(|| invalid("a plane's padding underflows its rows".to_owned()))
}

/// The `f32` values one norm reference names inside the constants span.
pub fn norm_values(norm: &ResidentNormReference, constants: &[u8]) -> io::Result<Vec<f32>> {
    let start = usize::try_from(norm.destination_offset)
        .map_err(|_| invalid("a constant offset exceeds a usize".to_owned()))?;
    let length = usize::try_from(norm.destination_length)
        .map_err(|_| invalid("a constant length exceeds a usize".to_owned()))?;
    if length % 4 != 0 {
        return Err(invalid(format!(
            "a norm of {length} bytes is not a whole number of f32 values"
        )));
    }
    let end = start
        .checked_add(length)
        .ok_or_else(|| invalid("a constant span end overflows".to_owned()))?;
    let bytes = constants.get(start..end).ok_or_else(|| {
        invalid(format!(
            "the constants span is {} bytes and a norm reaches {end}",
            constants.len()
        ))
    })?;
    let mut values = Vec::with_capacity(length / 4);
    for word in bytes.as_chunks::<4>().0 {
        let mut buffer = [0_u8; 4];
        buffer.copy_from_slice(word);
        values.push(f32::from_le_bytes(buffer));
    }
    Ok(values)
}

/// The norm a layer declares for `role`, as host values.
pub fn layer_norm(
    layer: &ResidentLayerMetadata,
    role: u32,
    constants: &[u8],
) -> io::Result<Vec<f32>> {
    let reference = layer
        .norms
        .iter()
        .find(|norm| norm.field_role == role)
        .ok_or_else(|| {
            invalid(format!(
                "layer {} declares no norm for role {role}",
                layer.layer_ordinal
            ))
        })?;
    norm_values(reference, constants)
}

/// The weights-span records, in manifest order, and the arena they end at. An MLX affine
/// weight's scales and biases own no destination bytes (their codes' record holds them all), so
/// they are no arena records.
pub fn arena_of(metadata: &ResidentMetadata) -> io::Result<(Vec<ArenaSource>, u64)> {
    let mut sources = Vec::new();
    let mut end = 0_u64;
    for (index, source) in metadata.sources.iter().enumerate() {
        if source.destination_span != SPAN_WEIGHTS
            || tenta_execution_artifact::is_affine_sidecar(source)
        {
            continue;
        }
        let index = u32::try_from(index)
            .map_err(|_| invalid("a source index exceeds the manifest width".to_owned()))?;
        let record_end = source
            .destination_offset
            .checked_add(source.destination_length)
            .ok_or_else(|| invalid("a weights record ends past the arena".to_owned()))?;
        end = end.max(record_end);
        sources.push(ArenaSource {
            index,
            offset: source.destination_offset,
            length: source.destination_length,
        });
    }
    if sources.is_empty() {
        return Err(invalid("the manifest declares no weights".to_owned()));
    }
    Ok((sources, end))
}

/// **Where a manifest's weight arena stops being layers, and where it ends** (ADR-0040): the
/// lowest offset of a weights record that is no layer's, and the end of the last weights record.
/// The bytes between them never stream — the output head and the embedding, which the manifest's
/// constructor order (`tenta-execution-artifact`) places after every layer — and are what this
/// backend keeps in host memory whenever anything streams.
///
/// **The one reading of the tail, before a load and inside it.** Group 19's window report answers
/// `end - start` for the manifest a host asks about, and a load that streams refuses unless its
/// plan's own tail ([`streaming_unit_starts`]' last entry) and arena end are these two figures, so
/// the bytes a host held its ceiling to before the load are the bytes the load keeps.
///
/// A layer's record is one the codec names `blk.<ordinal>.…`. Refused when the manifest has no
/// weights record past the layers, or one that ends past a word.
pub fn resident_tail(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> io::Result<(u64, u64)> {
    let weights = tensors.iter().filter(|tensor| tensor.span == SPAN_WEIGHTS);
    let end = weights
        .clone()
        .map(|tensor| tensor.offset.checked_add(tensor.length))
        .try_fold(0_u64, |end, tensor_end| {
            tensor_end.map(|tensor_end| end.max(tensor_end))
        })
        .ok_or_else(|| invalid("a weights record ends past a word".to_owned()))?;
    let start = weights
        .filter(|tensor| !tensor.name.starts_with("blk."))
        .map(|tensor| tensor.offset)
        .min()
        .ok_or_else(|| {
            invalid(
                "the manifest has no weights record past its layers to keep in host memory"
                    .to_owned(),
            )
        })?;
    Ok((start, end))
}

/// **Where each layer's streaming unit begins in the weights arena, and where the tail begins**
/// (ADR-0040), read off the manifest alone: one entry a layer — the lowest offset of any of its
/// `blk.<ordinal>.` weights records — and then [`resident_tail`]'s start. Layer `i` streams as
/// `[starts[i], starts[i + 1])`, so the alignment gap after a layer travels with it.
///
/// The reading a backend that has no plane plan of its own before the load uses (the Metal engine;
/// the AMD engine reads the same partition off its planes). Refused, naming the layer, unless the
/// ordinals run `0..n` with no gap, each layer's records lie inside its own unit in ordinal order,
/// and the tail starts at or past the last layer's end.
pub fn layer_unit_starts(
    tensors: &[tenta_execution_artifact::ManifestTensorDescriptor],
) -> io::Result<Vec<u64>> {
    let mut extents: Vec<Option<(u64, u64)>> = Vec::new();
    for tensor in tensors.iter().filter(|tensor| tensor.span == SPAN_WEIGHTS) {
        let Some(rest) = tensor.name.strip_prefix("blk.") else {
            continue;
        };
        let ordinal = rest
            .split('.')
            .next()
            .and_then(|ordinal| ordinal.parse::<usize>().ok())
            .ok_or_else(|| invalid(format!("weights record {} names no layer", tensor.name)))?;
        let end = tensor
            .offset
            .checked_add(tensor.length)
            .ok_or_else(|| invalid(format!("weights record {} ends past a word", tensor.name)))?;
        if extents.len() <= ordinal {
            extents.resize(ordinal + 1, None);
        }
        if let Some(extent) = extents.get_mut(ordinal) {
            *extent = Some(match *extent {
                Some((start, last)) => (start.min(tensor.offset), last.max(end)),
                None => (tensor.offset, end),
            });
        }
    }
    let (tail, _) = resident_tail(tensors)?;
    let mut starts = Vec::with_capacity(extents.len() + 1);
    let mut previous_end = 0_u64;
    for (layer, extent) in extents.iter().enumerate() {
        let (start, end) =
            extent.ok_or_else(|| invalid(format!("layer {layer} has no weights record")))?;
        if start < previous_end {
            return Err(invalid(format!(
                "layer {layer} begins at {start}, inside the layer before it, which ends at \
                 {previous_end}: the arena's layers are not runs a disk tier can stream"
            )));
        }
        starts.push(start);
        previous_end = end;
    }
    if starts.is_empty() {
        return Err(invalid("the manifest has no layers to stream".to_owned()));
    }
    if tail < previous_end {
        return Err(invalid(format!(
            "the tail starts at {tail}, inside the last layer, which ends at {previous_end}: the \
             arena's layers are not runs a disk tier can stream"
        )));
    }
    starts.push(tail);
    Ok(starts)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tensor(
        name: &str,
        span: u32,
        offset: u64,
        length: u64,
    ) -> tenta_execution_artifact::ManifestTensorDescriptor {
        tenta_execution_artifact::ManifestTensorDescriptor {
            role: 0,
            name: name.to_owned(),
            dimensions: vec![length],
            encoding: 0,
            span,
            offset,
            length,
            alignment: 256,
            chunks: Vec::new(),
            hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("tentaforge-model-tensor", 2).expect("a schema"),
                [0; 32],
            ),
            provenance: "gguf".to_owned(),
        }
    }

    /// One resident record: an MLX affine codes record at `bits` and `group` over `columns`, or with
    /// `sidecar` its scales, owning no bytes.
    fn affine_record(
        name: &str,
        bits: u64,
        group: u64,
        columns: u32,
        sidecar: bool,
    ) -> ResidentMetadataSource {
        let hash = tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("a schema"),
            [1; 32],
        );
        let step = 8 * (128 / group) + 16 * bits;
        ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: hash.clone(),
            source_byte_offset: 0,
            source_byte_length: 0,
            source_dimensions: if sidecar {
                vec![u64::from(columns) / group, 256]
            } else {
                vec![u64::from(columns) * bits / 32, 256]
            },
            source_encoding: if sidecar { 0 } else { 184 },
            source_content_hash: hash,
            destination_span: SPAN_WEIGHTS,
            destination_offset: 512,
            destination_length: if sidecar {
                0
            } else {
                256 * u64::from(columns) / 128 * step
            },
            destination_rows: if sidecar { 0 } else { 256 },
            destination_columns: if sidecar { 0 } else { columns },
            destination_groups: if sidecar { 0 } else { 8 },
            destination_encoding: MLX_AFFINE_RESIDENT,
            destination_group_shift: if sidecar { 0 } else { 5 },
            destination_row_padding: 0,
            destination_block_bytes: if sidecar { 0 } else { step as u32 },
            destination_alignment: 256,
        }
    }

    /// **An affine record is read at its own setting and its own step** (TF-P02-079, ADR-0016
    /// amendment of 2026-10-07): the plane's kind carries the bits the words make over the width
    /// and the group the step leaves for the pairs, its block is the 128-column step, an embedding
    /// row of it is whole steps — 384 columns are three — and a sidecar is no arena record. A step
    /// that names no setting, or a non-affine plane 384 wide, is refused.
    ///
    /// **Mutation caught:** the group read off the step alone without the bits, a 256-column block
    /// assumed for every kind, or a sidecar counted into the arena.
    #[test]
    fn an_affine_record_is_read_at_its_own_setting_and_step() {
        use crate::dense::{affine_of, plane_of};
        use crate::plane::Kind;
        use tenta_execution_artifact::{AffineResident, AffineScaleEncoding};
        let stride = |kind: Kind| match kind {
            Kind::Affine(layout) => layout.step_bytes(),
            _ => 272,
        };
        for (bits, group) in [(4, 64), (2, 32), (3, 64), (8, 128)] {
            let codes = affine_record("blk.0.attn_q.weight", bits, group, 384, false);
            let layout = AffineResident::new(bits as u32, group as usize).expect("a setting");
            assert_eq!(
                affine_of(&codes, AffineScaleEncoding::F32).expect("a setting"),
                layout
            );
            let plane = plane_of(&codes, stride).expect("a plane");
            assert_eq!(plane.kind, Kind::Affine(layout));
            assert_eq!(plane.kind.block_columns(), 128);
            assert_eq!(plane.block_bytes, layout.step_bytes());
            assert_eq!(
                embedding_row_bytes(&codes).expect("a row"),
                3 * layout.step_bytes()
            );
        }
        let mut odd = affine_record("blk.0.attn_q.weight", 4, 64, 384, false);
        odd.destination_block_bytes += 8;
        assert!(affine_of(&odd, AffineScaleEncoding::F32).is_err());
        // **a half header is read only where its reader names it**: a 64-group `BF16` step of 8 bits is a 128-group
        // `f32` step's 136 bytes, so the same record is the one setting or the other by the width its plan states, and
        // a half header past group 64 (which no plan keeps) is refused
        let mut half = affine_record("blk.0.attn_q.weight", 8, 128, 384, false);
        let narrow = AffineResident::new(8, 64)
            .expect("a setting")
            .with_header(AffineScaleEncoding::Bf16);
        assert_eq!(half.destination_block_bytes as usize, narrow.step_bytes());
        assert_eq!(
            affine_of(&half, AffineScaleEncoding::Bf16).expect("a setting"),
            narrow
        );
        assert_eq!(
            affine_of(&half, AffineScaleEncoding::F32)
                .expect("a setting")
                .group(),
            128
        );
        half.destination_block_bytes = 16 * 8 + 4;
        assert!(affine_of(&half, AffineScaleEncoding::Bf16).is_err());
        let mut q8 = affine_record("blk.0.attn_q.weight", 4, 64, 384, false);
        q8.destination_encoding = 6;
        q8.destination_block_bytes = 272;
        assert!(
            plane_of(&q8, stride).is_err(),
            "a Q8_0 plane of 384 columns"
        );
        let metadata = ResidentMetadata {
            metadata_version: 1,
            attention_kinds: Vec::new(),
            embedding_scale_bits: 1.0_f32.to_bits(),
            per_layer_input: 0,
            speech: None,
            voice: None,
            vision: None,
            audio: None,
            routed_stream: None,
            post_norm: None,
            gemma4: None,
            vox: None,
            nemochonk: None,
            muse_glimmer: None,
            moe: None,
            model_snapshot_hash: tenta_core_types::ContentHash::new(
                tenta_core_types::SchemaId::new("model-snapshot", 1).expect("a schema"),
                [2; 32],
            ),
            architecture_name: "qwen3".to_owned(),
            shape: tenta_core_types::ModelShape {
                kv_layout: None,
                moe: None,
                stream: None,
                layers: 0,
                hidden: 384,
                feed_forward: 1_536,
                query_heads: 6,
                kv_heads: 2,
                head_dim: 64,
                kv_elements: 128,
                rotary_dim: 64,
                rope_base: 1.0e6,
                epsilon: 1.0e-6,
                context: 512,
                vocabulary: 256,
                recurrence: None,
            },
            sources: vec![
                affine_record("token_embd.biases", 4, 64, 384, true),
                affine_record("token_embd.scales", 4, 64, 384, true),
                affine_record("token_embd.weight", 4, 64, 384, false),
            ],
            layers: Vec::new(),
            head_source_index: 2,
            output_norm_source_index: 0,
            embedding_source_index: 2,
            schedule_class: 1,
            regions: Vec::new(),
        };
        let (arena, end) = arena_of(&metadata).expect("an arena");
        assert_eq!(arena.len(), 1);
        assert_eq!(arena[0].index, 2);
        assert_eq!(end, 512 + 256 * 3 * 80);
    }

    /// **The layers' units and the tail, off the manifest's names** (ADR-0040): each layer starts at
    /// its lowest record, whatever order the records are listed in, the gap after a layer is its
    /// own, and the tail is [`resident_tail`]'s start.
    ///
    /// **Mutation.** Take a layer's start from its first-listed record, skip the order check, or
    /// end the list at the last layer: a row fails.
    #[test]
    fn the_layer_units_are_read_off_the_manifest() {
        let tensors = [
            tensor("blk.1.ffn_down.weight", 0, 1300, 700),
            tensor("blk.0.attn_k.weight", 0, 500, 300),
            tensor("output.weight", 0, 2048, 700),
            tensor("blk.1.attn_q.weight", 0, 1024, 200),
            tensor("blk.0.attn_q.weight", 0, 0, 400),
            tensor("token_embd.weight", 0, 2816, 600),
            tensor("output_norm.weight", 1, 90_000, 64),
        ];
        assert_eq!(
            layer_unit_starts(&tensors).expect("units"),
            vec![0, 1024, 2048]
        );
        // A layer that begins inside the one before it.
        let mut overlapping = tensors.clone();
        overlapping[3].offset = 700;
        assert!(layer_unit_starts(&overlapping).is_err());
        // A missing ordinal.
        let mut gap = tensors.clone();
        gap[0].name = "blk.2.ffn_down.weight".to_owned();
        gap[3].name = "blk.2.attn_q.weight".to_owned();
        assert!(layer_unit_starts(&gap).is_err());
        // A tail inside the last layer.
        let mut early = tensors.clone();
        early[2].offset = 1900;
        assert!(layer_unit_starts(&early).is_err());
    }
}
