// =============================================================================
// File: dense.rs
// Description: The dense plan an ADR-0016 resident manifest describes — its layers' planes and
//              norms, the head, the embedding and the model shape — with every plane admitted at
//              the stride the calling engine's kernels read.
// Example: let plan = dense_plan(&metadata, &constants, kernel_block_bytes)?;
// =============================================================================

//! Moved out of the AMD backend's `kernels/plan.rs` and `kernels/chunk.rs` (TF-P02-077, B1 slice
//! S6). The one change is the stride: the AMD reading admitted a plane against its own kernel
//! constants; here the engine passes the stride its products read, and the plane is refused when
//! the profile body declares another.

use crate::manifest::{
    ArenaSource, SPAN_CONSTANTS, SPAN_WEIGHTS, arena_of, embedding_row_bytes, layer_norm,
    norm_values, real_rows, source_at,
};
use crate::plane::{Kind, Plane};
use std::io;
use tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT;
use tenta_execution_artifact::{
    AffineResident, AffineScaleEncoding, ResidentLayerMetadata, ResidentMetadata,
    ResidentMetadataSource, ResidentNormReference,
};

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The schedule class ADR-0016 gives a dense transformer.
const SCHEDULE_DENSE: u32 = 0;

/// **The three dimensions a model has to share with the programs this engine emits.**
///
/// Moved from the AMD engine's `kernels/chunk.rs` (TF-P02-077, B1 slice S6).
///
/// One argument instead of three, because they are one fact: *which model shape the emitted machine
/// code can answer for*. `TF-P02-047` stages four and five established, one at a time, that none of
/// them is free — each is an immediate or a shift baked in at emission — so a constructor taking
/// them separately would invite a caller to pass two of the three and think it had said something.
///
/// Every field is the **model's own**, read from its file. The engine compares them with what its
/// programs were built for and refuses a model it cannot answer for, rather than dispatching a grid
/// that addresses rows that are not there.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProgramShape {
    /// Query heads, from `attention.head_count`.
    pub query_heads: usize,
    /// Model width, from `embedding_length`.
    pub hidden: usize,
    /// Key-and-value elements one position occupies, from the grouped head count times the key
    /// length.
    pub kv_elements: usize,
}

/// Everything one layer needs that lives on the device or is constant across a chunk.
#[derive(Clone, Debug)]
pub struct LayerPlan {
    pub query: Plane,
    pub key: Plane,
    pub value: Plane,
    pub output: Plane,
    pub gate: Plane,
    pub up: Plane,
    pub down: Plane,
    pub attention_norm: Vec<f32>,
    pub feed_forward_norm: Vec<f32>,
}

/// The dense plan a manifest describes.
#[derive(Clone, Debug)]
pub struct DensePlan {
    pub layers: Vec<LayerPlan>,
    pub head: Plane,
    pub output_norm: Vec<f32>,
    pub embedding_offset: u64,
    pub embedding_row_bytes: usize,
    pub vocabulary: usize,
    pub layer_count: usize,
    pub feed_forward: usize,
    pub arena_bytes: u64,
    pub shape: ProgramShape,
    pub rms_epsilon: f32,
    pub rope_frequency_base: f32,
    /// Every weights-span record, in manifest order. See [`ArenaSource`].
    pub arena_sources: Vec<ArenaSource>,
}

/// **The `Plane` one source record describes**, field for field and with nothing recomputed, its
/// super-block stride admitted against `kernel_stride` — the stride the engine's products read a
/// plane of that kind at.
///
/// # Errors
///
/// `InvalidData` for an encoding that is not a resident matrix format, a figure past a `usize`, or a
/// declared stride the kernels do not read.
pub fn plane_of(
    source: &ResidentMetadataSource,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<Plane> {
    plane_of_kind(source, kind_of(source)?, kernel_stride)
}

/// The plane kind a record's destination encoding names (an MLX affine record's setting by [`affine_of`]).
fn kind_of(source: &ResidentMetadataSource) -> io::Result<Kind> {
    Ok(match source.destination_encoding {
        3 | 7 => Kind::Q4,
        4 | 8 => Kind::Q6,
        // `Q5_K` resident interleaved: the registry's code for `gguf-q5-k` in the ADR-0016 layout
        // (`amd-qwen3-dense`, TF-P02-079).
        tenta_core_types::encoding_code::Q5_K_RESIDENT => Kind::Q5,
        5 => Kind::Nvfp4,
        tenta_core_types::encoding_code::MXFP4_RESIDENT => Kind::Mxfp4,
        tenta_core_types::encoding_code::BF16_RESIDENT => Kind::Bf16,
        6 => Kind::Q8,
        // The release's FP8 channel matrices as released (TF-P02-139, `amd-qwen36-nvfp4`).
        tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT => Kind::Fp8,
        // a dense manifest's affine record keeps its pairs `f32` (a routed-stream plan's half header is read by
        // [`plane_of_kind`], its layout named by the plan, never by these bytes)
        MLX_AFFINE_RESIDENT => Kind::Affine(affine_of(source, AffineScaleEncoding::F32)?),
        other => {
            return Err(invalid(format!(
                "destination encoding {other} is not a resident matrix format"
            )));
        }
    })
}

/// **[`plane_of`] for a record whose kind the caller knows**: a routed-stream plan's MLX affine plane whose pairs keep
/// the release's own width ([`tenta_execution_artifact::AffineResident::with_header`]), which its step bytes alone do
/// not name.
///
/// # Errors
///
/// As [`plane_of`].
pub fn plane_of_kind(
    source: &ResidentMetadataSource,
    kind: Kind,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<Plane> {
    let columns = usize::try_from(source.destination_columns)
        .map_err(|_| invalid("a plane is wider than a usize can name".to_owned()))?;
    if columns == 0 || columns % kind.block_columns() != 0 {
        return Err(invalid(format!(
            "a {kind:?} plane of {columns} columns is not a whole number of {}-column blocks",
            kind.block_columns()
        )));
    }
    // **An FP8 plane's products walk its steps two at a time and tile 128 rows** (TF-P02-139): a
    // plane of an odd step count or of rows that are not whole groups of 128 has no product.
    if kind == Kind::Fp8
        && (!columns.is_multiple_of(512)
            || source.destination_rows == 0
            || !source.destination_rows.is_multiple_of(128))
    {
        return Err(invalid(format!(
            "an FP8 plane of {} rows and {columns} columns is not whole 128-row groups of whole \
             pairs of 256-column steps",
            source.destination_rows
        )));
    }
    let bytes = usize::try_from(source.destination_length)
        .map_err(|_| invalid("a plane is longer than a usize can name".to_owned()))?;
    // **The stride the profile body declares is the stride this backend's kernels read**
    // (TF-P02-077, B1 slice S5). A plane carries its own super-block bytes now; one the kernels do
    // not share would be read at the wrong offset in every super-block, with nothing reported.
    let block_bytes = usize::try_from(source.destination_block_bytes)
        .map_err(|_| invalid("a plane's block bytes exceed a usize".to_owned()))?;
    if block_bytes != kernel_stride(kind) {
        return Err(invalid(format!(
            "a {kind:?} plane declares {block_bytes}-byte super-blocks and this backend's kernels \
             read {}",
            kernel_stride(kind)
        )));
    }
    Ok(Plane {
        offset: source.destination_offset,
        scales: 0,
        rows: usize::try_from(source.destination_rows)
            .map_err(|_| invalid("a plane has more rows than a usize can name".to_owned()))?,
        groups: usize::try_from(source.destination_groups)
            .map_err(|_| invalid("a plane has more groups than a usize can name".to_owned()))?,
        columns,
        kind,
        bytes,
        block_bytes,
        group_shift: source.destination_group_shift,
        // the plane's own scale, when its layer carries one, is set by the mixed plan
        tensor_scale: 1.0,
    })
}

/// **The MLX affine setting of a resident record whose pairs its plan keeps in `header`** (ADR-0016 amendment of
/// 2026-10-07, MLX serving; ADR-0016 amendment of 2026-12-11 for a half header): bits from the code words a row holds
/// over the declared width, the group from the step those bits leave for the `header`-wide scale and bias pairs. The
/// step bytes alone do not name the header: a 64-group `BF16` step is a 128-group `f32` step's 136 bytes at 8 bits, so
/// the reader states the width its plan writes (a dense manifest's records are `f32`), and a half header whose group
/// the routed-stream plan never keeps (past 64) is refused. The codec held the record to a profile row naming exactly
/// this setting; a record whose figures name none is refused here too.
///
/// # Errors
///
/// `InvalidData` for a record whose words, width or step name no MLX setting under `header`.
pub fn affine_of(
    source: &ResidentMetadataSource,
    header: AffineScaleEncoding,
) -> io::Result<AffineResident> {
    let refused = || {
        invalid(format!(
            "the affine record {} names no MLX setting under {header:?} pairs",
            source.name
        ))
    };
    let columns = u64::from(source.destination_columns);
    let words = *source.source_dimensions.first().ok_or_else(refused)?;
    if columns == 0 || (words * 32) % columns != 0 {
        return Err(refused());
    }
    let bits = u32::try_from(words * 32 / columns).map_err(|_| refused())?;
    // a step's header is two values of the width a group: `2 · width · 128 / group` bytes
    let pairs = 2 * 128 * header.width() as u64;
    let header_bytes = u64::from(source.destination_block_bytes)
        .checked_sub(16 * u64::from(bits))
        .filter(|bytes| *bytes > 0 && pairs.is_multiple_of(*bytes))
        .ok_or_else(refused)?;
    let group = usize::try_from(pairs / header_bytes).map_err(|_| refused())?;
    if header != AffineScaleEncoding::F32 && group > 64 {
        return Err(refused());
    }
    let layout = AffineResident::new(bits, group)
        .map_err(|_| refused())?
        .with_header(header);
    if layout.step_bytes() as u64 != u64::from(source.destination_block_bytes) {
        return Err(refused());
    }
    Ok(layout)
}

/// The plane a layer declares for `role`.
///
/// # Errors
///
/// `InvalidData` when the layer declares no such plane, or [`plane_of`] refuses it.
pub fn layer_plane(
    metadata: &ResidentMetadata,
    layer: &ResidentLayerMetadata,
    role: u32,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<Plane> {
    let reference = layer
        .planes
        .iter()
        .find(|plane| plane.field_role == role)
        .ok_or_else(|| {
            invalid(format!(
                "layer {} declares no plane for role {role}",
                layer.layer_ordinal
            ))
        })?;
    plane_of(source_at(metadata, reference.source_index)?, kernel_stride)
}

/// The dense plan a manifest describes, with its norms read from the constants span and every
/// plane admitted against `kernel_stride`.
///
/// Refuses a metadata whose `schedule_class` is not dense, whose plane count per layer is not
/// seven, or whose destination encoding is outside **{0, 3, 4}** — code 0 is the F32 constants
/// rule, which both profiles use for their norms.
///
/// # Errors
///
/// `InvalidData` as the summary above says, or for a manifest whose layer count, spans or norms
/// disagree with its shape.
///
/// **Why the constants span is an argument.** `LayerPlan`'s two norms and the plan's output norm
/// are host `Vec<f32>` values, not arena offsets: a dense engine uploads them itself. A plan built from the metadata alone could not fill them, so the span that
/// holds them is handed over with the metadata that describes it.
pub fn dense_plan(
    metadata: &ResidentMetadata,
    constants: &[u8],
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<DensePlan> {
    plan_of(metadata, Some(constants), kernel_stride)
}

/// **The plan [`dense_plan`] builds, read from the metadata alone** (ABI 58: what a working-set word prices beside the
/// metadata, with no constants span; beside `mixed::mixed_geometry`): every plane, layer, head and embedding record
/// exactly [`dense_plan`]'s, admitted against `kernel_stride` by the same rules, and nothing read from the constants:
/// each layer's two norms and the output norm hold no value. For sizing only; a plan that runs is [`dense_plan`]'s.
///
/// # Errors
///
/// As [`dense_plan`], less the refusals of the norms: a layer that declares no norm for a role, and a norm's extent
/// or width in the constants.
pub fn dense_geometry(
    metadata: &ResidentMetadata,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<DensePlan> {
    plan_of(metadata, None, kernel_stride)
}

/// [`dense_plan`] over `constants`, or [`dense_geometry`] without them.
fn plan_of(
    metadata: &ResidentMetadata,
    constants: Option<&[u8]>,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<DensePlan> {
    if metadata.schedule_class != SCHEDULE_DENSE {
        return Err(invalid(format!(
            "schedule class {} is not the dense one",
            metadata.schedule_class
        )));
    }
    for source in &metadata.sources {
        if !matches!(source.destination_encoding, 0 | 3 | 4) {
            return Err(invalid(format!(
                "the dense recipe has no destination encoding {} (tensor {})",
                source.destination_encoding, source.name
            )));
        }
        if source.destination_span == SPAN_WEIGHTS && source.destination_row_padding != 0 {
            return Err(invalid(format!(
                "the dense recipe pads no rows, and {} declares {}",
                source.name, source.destination_row_padding
            )));
        }
    }
    let shape = metadata.shape;
    if metadata.layers.len() != shape.layers {
        return Err(invalid(format!(
            "the manifest declares {} layers and carries {}",
            shape.layers,
            metadata.layers.len()
        )));
    }
    let mut layers = Vec::with_capacity(metadata.layers.len());
    for layer in &metadata.layers {
        if layer.planes.len() != 7 {
            return Err(invalid(format!(
                "a dense layer has seven planes, and layer {} declares {}",
                layer.layer_ordinal,
                layer.planes.len()
            )));
        }
        layers.push(LayerPlan {
            query: layer_plane(metadata, layer, 0, kernel_stride)?,
            key: layer_plane(metadata, layer, 1, kernel_stride)?,
            value: layer_plane(metadata, layer, 2, kernel_stride)?,
            output: layer_plane(metadata, layer, 3, kernel_stride)?,
            gate: layer_plane(metadata, layer, 9, kernel_stride)?,
            up: layer_plane(metadata, layer, 10, kernel_stride)?,
            down: layer_plane(metadata, layer, 11, kernel_stride)?,
            attention_norm: match constants {
                Some(constants) => layer_norm(layer, 12, constants)?,
                None => Vec::new(),
            },
            feed_forward_norm: match constants {
                Some(constants) => layer_norm(layer, 13, constants)?,
                None => Vec::new(),
            },
        });
    }
    let head_source = source_at(metadata, metadata.head_source_index)?;
    let head = plane_of(head_source, kernel_stride)?;
    let embedding_source = source_at(metadata, metadata.embedding_source_index)?;
    let output_norm_source = source_at(metadata, metadata.output_norm_source_index)?;
    if output_norm_source.destination_span != SPAN_CONSTANTS {
        return Err(invalid(
            "the output norm belongs to the constants span".to_owned(),
        ));
    }
    let output_norm = match constants {
        Some(constants) => norm_values(
            &ResidentNormReference {
                field_role: 0,
                source_index: metadata.output_norm_source_index,
                destination_offset: output_norm_source.destination_offset,
                destination_length: output_norm_source.destination_length,
            },
            constants,
        )?,
        None => Vec::new(),
    };
    let (arena_sources, arena_bytes) = arena_of(metadata)?;
    Ok(DensePlan {
        layers,
        head,
        output_norm,
        embedding_offset: embedding_source.destination_offset,
        embedding_row_bytes: embedding_row_bytes(embedding_source)?,
        vocabulary: real_rows(head_source)?,
        layer_count: shape.layers,
        feed_forward: shape.feed_forward,
        arena_bytes,
        shape: ProgramShape {
            query_heads: shape.query_heads,
            hidden: shape.hidden,
            kv_elements: shape.kv_elements,
        },
        rms_epsilon: shape.epsilon,
        rope_frequency_base: shape.rope_base,
        arena_sources,
    })
}

/// Every plane of each dense layer, for [`streaming_unit_starts`].
#[must_use]
pub fn dense_layer_planes(plan: &DensePlan) -> Vec<Vec<Plane>> {
    plan.layers
        .iter()
        .map(|layer| {
            vec![
                layer.query,
                layer.key,
                layer.value,
                layer.output,
                layer.gate,
                layer.up,
                layer.down,
            ]
        })
        .collect()
}

#[cfg(test)]
mod geometry_tests {
    use super::*;
    use tenta_execution_artifact::{ResidentLayerMetadata, ResidentPlaneReference};

    /// The stride the test's kernels read: a Q4_K super-block of 144 bytes, a Q6_K one of 210.
    fn stride(kind: Kind) -> usize {
        match kind {
            Kind::Q6 => 210,
            _ => 144,
        }
    }

    fn hash(byte: u8) -> tenta_core_types::ContentHash {
        tenta_core_types::ContentHash::new(
            tenta_core_types::SchemaId::of_source("tentaforge-model-source").expect("a schema"),
            [byte; 32],
        )
    }

    /// A weights-span plane of `rows` x `columns` in `encoding` (3 Q4_K, 4 Q6_K) at `offset`.
    fn plane(
        name: &str,
        encoding: u32,
        rows: u32,
        columns: u32,
        offset: u64,
    ) -> ResidentMetadataSource {
        let block = if encoding == 4 { 210 } else { 144 };
        ResidentMetadataSource {
            name: name.to_owned(),
            source_artifact_hash: hash(1),
            source_byte_offset: 0,
            source_byte_length: 0,
            source_dimensions: vec![u64::from(columns), u64::from(rows)],
            source_encoding: 0,
            source_content_hash: hash(1),
            destination_span: SPAN_WEIGHTS,
            destination_offset: offset,
            destination_length: u64::from(rows) * u64::from(columns / 256) * block,
            destination_rows: rows,
            destination_columns: columns,
            destination_groups: rows / 32,
            destination_encoding: encoding,
            destination_group_shift: 0,
            destination_row_padding: 0,
            destination_block_bytes: block as u32,
            destination_alignment: 256,
        }
    }

    /// A constants-span norm of `values` `f32` at `offset`.
    fn norm(name: &str, values: u64, offset: u64) -> ResidentMetadataSource {
        ResidentMetadataSource {
            destination_span: SPAN_CONSTANTS,
            destination_length: values * 4,
            destination_encoding: 0,
            destination_block_bytes: 0,
            destination_rows: 1,
            destination_columns: values as u32,
            destination_groups: 0,
            source_dimensions: vec![values],
            ..plane(name, 3, 32, 256, offset)
        }
    }

    /// **A dense model of two layers**: hidden 256, feed-forward 512, seven planes a layer (the gate and up Q6_K,
    /// the rest Q4_K) and two norms, a head, an embedding and an output norm. The constants span is 256 `f32` a norm.
    fn model() -> (ResidentMetadata, Vec<u8>) {
        let (hidden, feed_forward) = (256_u32, 512_u32);
        let mut sources = Vec::new();
        let mut layers = Vec::new();
        let mut at = 0_u64;
        let mut constant = 0_u64;
        for ordinal in 0..2_u32 {
            let mut planes = Vec::new();
            for (role, tag, encoding, rows, columns) in [
                (0, "attn_q", 3, hidden, hidden),
                (1, "attn_k", 3, hidden, hidden),
                (2, "attn_v", 3, hidden, hidden),
                (3, "attn_output", 3, hidden, hidden),
                (9, "ffn_gate", 4, feed_forward, hidden),
                (10, "ffn_up", 4, feed_forward, hidden),
                (11, "ffn_down", 3, hidden, feed_forward),
            ] {
                let source = plane(
                    &format!("blk.{ordinal}.{tag}.weight"),
                    encoding,
                    rows,
                    columns,
                    at,
                );
                at += source.destination_length;
                planes.push(ResidentPlaneReference {
                    field_role: role,
                    source_index: sources.len() as u32,
                });
                sources.push(source);
            }
            let mut norms = Vec::new();
            for (role, tag) in [(12, "attn_norm"), (13, "ffn_norm")] {
                let source = norm(
                    &format!("blk.{ordinal}.{tag}.weight"),
                    u64::from(hidden),
                    constant,
                );
                norms.push(ResidentNormReference {
                    field_role: role,
                    source_index: sources.len() as u32,
                    destination_offset: constant,
                    destination_length: source.destination_length,
                });
                constant += source.destination_length;
                sources.push(source);
            }
            layers.push(ResidentLayerMetadata {
                layer_ordinal: ordinal,
                layer_kind: 0,
                planes,
                norms,
            });
        }
        let head = sources.len() as u32;
        let head_source = plane("output.weight", 3, 512, hidden, at);
        at += head_source.destination_length;
        sources.push(head_source);
        let embedding = sources.len() as u32;
        // more rows than the head, so a vocabulary read from the wrong record shows
        sources.push(plane("token_embd.weight", 3, 768, hidden, at));
        let output_norm = sources.len() as u32;
        sources.push(norm("output_norm.weight", u64::from(hidden), constant));
        constant += u64::from(hidden) * 4;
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
            model_snapshot_hash: hash(2),
            architecture_name: "llama".to_owned(),
            shape: tenta_core_types::ModelShape {
                kv_layout: None,
                moe: None,
                stream: None,
                layers: 2,
                hidden: hidden as usize,
                feed_forward: feed_forward as usize,
                query_heads: 4,
                kv_heads: 4,
                head_dim: 64,
                kv_elements: 256,
                rotary_dim: 64,
                rope_base: 1.0e4,
                epsilon: 1.0e-5,
                context: 512,
                vocabulary: 512,
                recurrence: None,
            },
            sources,
            layers,
            head_source_index: head,
            output_norm_source_index: output_norm,
            embedding_source_index: embedding,
            schedule_class: SCHEDULE_DENSE,
            regions: Vec::new(),
        };
        let constants = (0..constant / 4)
            .flat_map(|index| (index as f32).to_le_bytes())
            .collect();
        (metadata, constants)
    }

    /// **The geometry is the plan without its norms** (TF-P02-104, 2026-11-19): for one model, every plane of
    /// [`dense_geometry`] is [`dense_plan`]'s (offset, rows, groups, columns, kind, bytes, stride), with the head,
    /// the embedding record, the widths, the layer count and the arena; the norms hold no value. And a metadata
    /// both refuse, both refuse with the same words: the first refusal of [`dense_plan`]'s order.
    ///
    /// **Mutation.** Read a plane in the geometry from another role, read the vocabulary from the embedding, fill a
    /// norm, or skip the schedule-class or the seven-plane check: a row fails. (The other refusals of
    /// [`dense_plan`] have no row here; both roads share them through one body.)
    #[test]
    fn the_geometry_is_the_plan_without_its_norms() {
        let (metadata, constants) = model();
        let plan = dense_plan(&metadata, &constants, stride).expect("a plan");
        let geometry = dense_geometry(&metadata, stride).expect("a geometry");
        assert_eq!(geometry.layers.len(), 2);
        assert_eq!(geometry.layers.len(), plan.layers.len());
        assert_eq!(
            format!("{:?}", dense_layer_planes(&geometry)),
            format!("{:?}", dense_layer_planes(&plan)),
            "every layer's seven planes"
        );
        // the planes the W8A8 product rewrites keep their shapes: the gate and up are Q6_K of 512 x 256
        let gate = geometry.layers[1].gate;
        assert_eq!(
            (gate.kind, gate.rows, gate.columns, gate.block_bytes),
            (Kind::Q6, 512, 256, 210)
        );
        assert_eq!(format!("{:?}", geometry.head), format!("{:?}", plan.head));
        assert_eq!(
            (
                geometry.embedding_offset,
                geometry.embedding_row_bytes,
                geometry.vocabulary,
                geometry.layer_count,
                geometry.feed_forward,
                geometry.arena_bytes,
                geometry.shape,
                geometry.rms_epsilon.to_bits(),
                geometry.rope_frequency_base.to_bits(),
            ),
            (
                plan.embedding_offset,
                plan.embedding_row_bytes,
                plan.vocabulary,
                plan.layer_count,
                plan.feed_forward,
                plan.arena_bytes,
                plan.shape,
                plan.rms_epsilon.to_bits(),
                plan.rope_frequency_base.to_bits(),
            )
        );
        assert_eq!(
            format!("{:?}", geometry.arena_sources),
            format!("{:?}", plan.arena_sources)
        );
        // the plan read its norms from the constants; the geometry holds none
        assert_eq!(plan.layers[1].attention_norm.len(), 256);
        assert_eq!(plan.output_norm.len(), 256);
        assert!(geometry.output_norm.is_empty());
        assert!(
            geometry
                .layers
                .iter()
                .all(|layer| layer.attention_norm.is_empty() && layer.feed_forward_norm.is_empty())
        );
        // one refusal, in the plan's order: the second layer's six planes are refused by both, in the same words
        let mut six = metadata.clone();
        six.layers[1].planes.pop();
        let refused = |result: io::Result<DensePlan>| result.expect_err("refused").to_string();
        let planes = refused(dense_geometry(&six, stride));
        assert_eq!(planes, refused(dense_plan(&six, &constants, stride)));
        assert!(planes.contains("seven planes"), "{planes}");
        // and the first of two faults is the one both name: a wrong schedule class before the six planes
        six.schedule_class = SCHEDULE_DENSE + 1;
        let class = refused(dense_geometry(&six, stride));
        assert_eq!(class, refused(dense_plan(&six, &constants, stride)));
        assert!(class.contains("schedule class"), "{class}");
        // a fault of the constants alone is the plan's, not the geometry's
        let short = refused(dense_plan(&metadata, &constants[..8], stride));
        assert!(short.contains("the constants span is 8 bytes"), "{short}");
        assert_eq!(
            plan.vocabulary, 512,
            "the head's rows, not the embedding's 768"
        );
    }
}
