// =============================================================================
// File: mixed.rs
// Description: The mixed plan an ADR-0016 resident manifest describes — the Qwen hybrid's
//              attention and recurrent layers, the head, the embedding and the vector arena of norms
//              and recurrence constants — with every plane admitted at the calling engine's strides.
// Example: let plan = mixed_plan(&metadata, &constants, kernel_block_bytes)?;
// =============================================================================

//! Moved out of the AMD backend's `kernels/plan.rs` and `kernels/schedule.rs` (TF-P02-077, B5 slice
//! M1, the mixed half of the move list's item 3). As for the dense plan, the one change is the
//! stride, which the calling engine passes.

use crate::dense::{layer_plane, plane_of};
use crate::manifest::{
    ArenaSource, SPAN_CONSTANTS, arena_of, embedding_row_bytes, layer_norm, norm_values, real_rows,
    source_at,
};
use crate::plane::{Kind, Plane};
use std::io;
use tenta_core_types::{ModelShape, RecurrenceShape};
use tenta_execution_artifact::{
    ResidentAttentionKind, ResidentLayerMetadata, ResidentMetadata, ResidentNormReference,
    TENSOR_SCALE_ROLE_BASE,
};

fn invalid(message: String) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// The schedule class ADR-0016 gives the mixed recurrence-and-attention model.
pub const SCHEDULE_MIXED: u32 = 1;

/// **The recurrence widths of a schedule with no recurrent block** (TF-P02-079): dense `qwen3`
/// runs on this engine as a schedule whose every block is full attention.
///
/// The interval is one, so every layer counts as an attention layer, and there are no recurrent
/// heads, so the state, the window, the convolution channels and every buffer sized from them are
/// empty (the allocator's floor). `ModelShape::kind_of` answers full attention for every layer of
/// a shape that declares no recurrence, so no recurrent block is ever planned; `state` is one only
/// so that no width here is a divisor of zero.
pub const NO_RECURRENCE: RecurrenceShape = RecurrenceShape {
    gdp: None,
    state: 1,
    key_heads: 0,
    value_heads: 0,
    conv_kernel: 1,
    full_attention_interval: 1,
};

/// The manifest's layer kind for a bidirectional attention block (ADR-0016's
/// `amd-llama-bidirectional`): full attention whose every query sees every key of its input.
pub const LAYER_BIDIRECTIONAL: u32 = 2;

/// The extra operations and the declared per-layer geometry of a Gemma embedding block.
#[derive(Clone, Debug)]
pub struct GemmaLayer {
    pub attention: ResidentAttentionKind,
    pub rope_table: u64,
    pub input: Plane,
    pub input_norm: u64,
    pub post_attention_norm: u64,
    pub post_feed_norm: u64,
    pub gate: Plane,
    pub projection: Plane,
    pub post_input_norm: u64,
    pub scalar: u64,
    pub embedding_scale: u64,
}

/// One mixed layer: its planes, present for the roles its kind carries, and the offsets of its
/// norms and recurrence constants in the plan's vector arena.
#[derive(Clone, Debug)]
pub struct Layer {
    pub query: Option<Plane>,
    pub key: Option<Plane>,
    pub value: Option<Plane>,
    pub output: Option<Plane>,
    pub qkv: Option<Plane>,
    pub gate: Option<Plane>,
    pub alpha: Option<Plane>,
    pub beta: Option<Plane>,
    pub ssm_out: Option<Plane>,
    pub ffn_gate: Plane,
    pub ffn_up: Plane,
    pub ffn_down: Plane,
    pub attn_norm: u64,
    pub post_norm: u64,
    pub q_norm: u64,
    pub k_norm: u64,
    pub ssm_norm: u64,
    pub conv: u64,
    pub ssm_a: u64,
    pub dt_bias: u64,
    pub gemma: Option<GemmaLayer>,
    /// **A routed layer's feed-forward** (schedule class 4, ADR-0066): present on every layer of a
    /// routed-experts plan, where `ffn_gate`, `ffn_up` and `ffn_down` are the three expert tensors
    /// (each plane describing one expert's, `bytes` the whole tensor) and `q_norm`/`k_norm` are the
    /// whole-vector norms. `None` on every other plan.
    pub routed: Option<RoutedLayer>,
}

/// **What a routed layer adds to a mixed layer**: where its router stands in the vector arena and
/// the router record its route program reads (ADR-0066 §1).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RoutedLayer {
    /// The router's `experts · hidden` values in the vector arena from this word, expert after expert: `f32`, or a
    /// release's `BF16` as stored, two a word, where [`Self::router_bf16`] (`tenta_schedule::stream::StreamRouter`).
    pub router: u64,
    pub router_bf16: bool,
    pub experts: usize,
    pub top_k: usize,
    /// One expert's width (the gate and up planes' rows, the down plane's columns).
    pub width: usize,
    /// Whether the chosen weights are renormalised, and the multiplier after it.
    pub normalise: bool,
    pub scale: f32,
    /// One expert plane's bytes of each tensor: expert `e`'s plane is `e` of them past the tensor's
    /// offset.
    pub gate_plane_bytes: usize,
    pub up_plane_bytes: usize,
    pub down_plane_bytes: usize,
}

impl RoutedLayer {
    /// The bytes of one expert's plane of an expert tensor: its stored rows of whole steps.
    #[must_use]
    pub const fn plane_bytes_of(tensor: &Plane) -> usize {
        tensor.rows * (tensor.columns / tensor.kind.block_columns()) * tensor.block_bytes
    }
}

/// The mixed plan a manifest describes.
#[derive(Clone, Debug)]
pub struct MixedPlan {
    pub shape: ModelShape,
    pub recurrence: RecurrenceShape,
    /// **Whether every query sees every key of its input** (layer kind 2, ADR-0016's
    /// `amd-llama-bidirectional`, TF-P02-079 Nemotron): an encoder's attention, with no causal
    /// mask. A manifest's attention layers are all one or all the other.
    pub bidirectional: bool,
    /// Whether the attention layers normalize each query and key head (roles 14 and 15) before the
    /// rotary. `amd-qwen3-dense` and the hybrid's attention layers do; the Llama encoders do not,
    /// and their `q_norm` and `k_norm` offsets are then zero and never read.
    pub head_norms: bool,
    /// **Where the rotary's per-pair rates stand in the vector arena**, when the manifest carries
    /// `rope_freqs.weight` (the Llama-3 divisors): `rotary_dim` values, a high and a low `f32` part
    /// a pair of its rate in **turns a position**, `rope_base ^ (-2i / rotary_dim)` over its divisor
    /// over 2π, computed here once in `f64`. `None` keeps the plain base-raised frequencies the
    /// programs compute themselves.
    pub rope_table: Option<u64>,
    pub layers: Vec<Layer>,
    pub head: Plane,
    pub output_norm: u64,
    pub embedding_offset: u64,
    pub embedding_row_bytes: usize,
    /// How the embedding table is stored: `Q4` is the row-major `Q4_K` table of ADR-0016's code 3,
    /// `Q8` the interleaved `Q8_0` steps of code 6 (the NVFP4 profile).
    pub embedding_kind: Kind,
    /// **How the embedding table holds its rows, as a shift** ([`Plane::group_shift`]'s meaning):
    /// zero is row after row, five the interleaved steps of 32 rows. `Q4_K` is stored both ways
    /// (code 3 and code 7) under the one [`Kind::Q4`], so a gather reads the two together.
    pub embedding_group_shift: u32,
    pub vocabulary: usize,
    pub arena_bytes: u64,
    pub vector_values: Vec<f32>,
    /// Every weights-span record, in manifest order. See [`ArenaSource`].
    pub arena_sources: Vec<ArenaSource>,
    /// **The routed-stream part** (schedule class 5, [`crate::stream::stream_plan`]): the gated residual reads, the
    /// shared expert, the n-gram layer, the final mixer and where each tensor of the file lands. `None` on every other
    /// plan.
    pub stream: Option<Box<crate::stream::StreamParts>>,
}

/// A mixed layer's optional plane: present for the roles that layer kind carries, absent otherwise.
fn optional_plane(
    metadata: &ResidentMetadata,
    layer: &ResidentLayerMetadata,
    role: u32,
    present: bool,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<Option<Plane>> {
    if present {
        Ok(Some(layer_plane(metadata, layer, role, kernel_stride)?))
    } else {
        Ok(None)
    }
}

/// Appends one norm's values to the vector arena and answers where they landed; a plan built without its constants
/// ([`mixed_geometry`]) reads none and answers zero.
fn take_norm(
    layer: &ResidentLayerMetadata,
    role: u32,
    constants: Option<&[u8]>,
    values: &mut Vec<f32>,
    present: bool,
) -> io::Result<u64> {
    let (true, Some(constants)) = (present, constants) else {
        return Ok(0);
    };
    let offset = u64::try_from(values.len())
        .map_err(|_| invalid("the vector arena exceeds a u64".to_owned()))?;
    values.extend(layer_norm(layer, role, constants)?);
    Ok(offset)
}

/// **Puts each plane's tensor scale on it**, from the scale records its layer carries.
///
/// A record for a plane the layer does not have, for a plane that is not NVFP4, or whose value is
/// not a positive finite number, is refused: the value multiplies every weight of the product, and
/// none of those has a meaning. A scaled NVFP4 plane without a record keeps one, which is what the
/// file's `attn_qkv` tensors are.
fn attach_tensor_scales(
    layer: &ResidentLayerMetadata,
    planes: &mut [(u32, &mut Option<Plane>)],
    constants: &[u8],
    gemma: bool,
) -> io::Result<()> {
    for norm in &layer.norms {
        if gemma && matches!(norm.field_role, 32 | 33 | 36 | 37) {
            continue;
        }
        // a cache scale is the attention's, read by the backend at its cache (no plane's)
        if tenta_execution_artifact::CACHE_SCALE_ROLES.contains(&norm.field_role) {
            continue;
        }
        let Some(role) = norm.field_role.checked_sub(TENSOR_SCALE_ROLE_BASE) else {
            continue;
        };
        let Some((_, plane)) = planes.iter_mut().find(|(owner, _)| *owner == role) else {
            return Err(invalid(format!(
                "layer {} carries a tensor scale for role {role}, which has no plane",
                layer.layer_ordinal
            )));
        };
        let Some(plane) = plane.as_mut() else {
            return Err(invalid(format!(
                "layer {} carries a tensor scale for role {role}, a plane this layer kind lacks",
                layer.layer_ordinal
            )));
        };
        if plane.kind != Kind::Nvfp4 {
            return Err(invalid(format!(
                "layer {} scales its role {role} plane, and only an NVFP4 plane has a tensor scale",
                layer.layer_ordinal
            )));
        }
        let values = norm_values(norm, constants)?;
        let [value] = values.as_slice() else {
            return Err(invalid(format!(
                "a tensor scale is one value, and layer {}'s role {role} carries {}",
                layer.layer_ordinal,
                values.len()
            )));
        };
        if !(value.is_finite() && *value > 0.0) {
            return Err(invalid(format!(
                "layer {}'s role {role} tensor scale is {value}, not a positive number",
                layer.layer_ordinal
            )));
        }
        plane.tensor_scale = *value;
    }
    Ok(())
}

/// The mixed plan a manifest describes, with its vector arena read from the constants span and
/// every plane admitted against `kernel_stride`.
///
/// # Errors
///
/// `InvalidData` as below, or for a manifest whose layers, spans or norms disagree with its shape.
///
/// Refuses a `schedule_class` that is not mixed and any destination encoding outside
/// {0, 3, 5, 6, 7, 8, 121, 185} — code 3 because raw embeddings use the dense row-major rule in the
/// `qwen38-27b` profile, code 5 because the NVFP4 profile keeps its matrices as NVFP4, 121
/// because dense `qwen3` keeps its `Q5_K` matrices as `Q5_K` (TF-P02-079), and 185 because its
/// version 3 keeps an MLX file's affine matrices as MLX affine; and the registry's MXFP4 and BF16
/// (95, 71) and FP8 channel (199, TF-P02-139: the NVFP4 release's FP8 matrices as released) codes.
///
/// **A shape with no recurrence is a schedule of attention blocks only** (`amd-qwen3-dense`): its
/// recurrence widths are `schedule::NO_RECURRENCE`, and every layer it carries must be one.
pub fn mixed_plan(
    metadata: &ResidentMetadata,
    constants: &[u8],
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<MixedPlan> {
    plan_of(metadata, Some(constants), kernel_stride)
}

/// **The plan [`mixed_plan`] builds, read from the metadata alone** (ABI 58: what a working-set word prices beside the
/// metadata, with no constants span): every plane, layer, attention geometry, head and embedding record exactly
/// [`mixed_plan`]'s, admitted against `kernel_stride` by the same rules, and nothing read from the constants: every norm
/// offset zero, no tensor scale attached (each plane's stays one), no rotary divisor table, and a vector arena that holds
/// no value of the span. For sizing only; a plan that runs is [`mixed_plan`]'s.
///
/// # Errors
///
/// As [`mixed_plan`], less the refusals of the constants' values (a norm's extent or width, a tensor scale, a divisor).
pub fn mixed_geometry(
    metadata: &ResidentMetadata,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<MixedPlan> {
    plan_of(metadata, None, kernel_stride)
}

/// [`mixed_plan`] over `constants`, or [`mixed_geometry`] without them.
fn plan_of(
    metadata: &ResidentMetadata,
    constants: Option<&[u8]>,
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<MixedPlan> {
    if metadata.schedule_class != SCHEDULE_MIXED {
        return Err(invalid(format!(
            "schedule class {} is not the mixed one",
            metadata.schedule_class
        )));
    }
    for source in &metadata.sources {
        if !matches!(
            source.destination_encoding,
            0 | 3
                | 5
                | 6
                | 7
                | 8
                | tenta_core_types::encoding_code::Q5_K_RESIDENT
                | tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT
                | tenta_core_types::encoding_code::MXFP4_RESIDENT
                | tenta_core_types::encoding_code::BF16_RESIDENT
                | tenta_core_types::encoding_code::FP8_CHANNEL_RESIDENT
        ) {
            return Err(invalid(format!(
                "the mixed recipe has no destination encoding {} (tensor {})",
                source.destination_encoding, source.name
            )));
        }
    }
    let shape = metadata.shape;
    let gemma = !metadata.attention_kinds.is_empty();
    if !gemma && metadata.layers.iter().any(|layer| layer.layer_kind == 3) {
        return Err(invalid(
            "sliding attention requires the Gemma geometry table".to_owned(),
        ));
    }
    if shape.recurrence.is_some_and(|r| r.gdp.is_some()) {
        return Err(invalid("GDP requires a dedicated schedule".to_owned()));
    }
    let recurrence = match shape.recurrence {
        Some(recurrence) => recurrence,
        None => {
            if let Some(layer) = metadata
                .layers
                .iter()
                .find(|layer| !matches!(layer.layer_kind, 0 | LAYER_BIDIRECTIONAL | 3))
            {
                return Err(invalid(format!(
                    "the manifest declares no recurrence and layer {} is not full attention",
                    layer.layer_ordinal
                )));
            }
            NO_RECURRENCE
        }
    };
    // **One attention for the whole model**: every attention layer bidirectional, or none. A
    // recurrent model's attention layers are causal.
    let bidirectional = metadata
        .layers
        .iter()
        .any(|layer| layer.layer_kind == LAYER_BIDIRECTIONAL);
    if bidirectional
        && (shape.recurrence.is_some()
            || metadata.layers.iter().any(|layer| {
                layer.layer_kind != LAYER_BIDIRECTIONAL && !(gemma && layer.layer_kind == 3)
            }))
    {
        return Err(invalid(
            "a manifest whose attention is bidirectional in some layers and causal or recurrent \
             in others"
                .to_owned(),
        ));
    }
    // **Per-head norms are all or nothing too**, read from the roles the attention layers carry.
    let carries_head_norms = |layer: &ResidentLayerMetadata| {
        layer.norms.iter().any(|norm| norm.field_role == 14)
            && layer.norms.iter().any(|norm| norm.field_role == 15)
    };
    let attention_layers = || {
        metadata
            .layers
            .iter()
            .filter(|layer| matches!(layer.layer_kind, 0 | LAYER_BIDIRECTIONAL | 3))
    };
    let head_norms = attention_layers().all(carries_head_norms);
    if !head_norms && attention_layers().any(carries_head_norms) {
        return Err(invalid(
            "a manifest whose attention layers carry per-head norms in some layers only".to_owned(),
        ));
    }
    if metadata.layers.len() != shape.layers {
        return Err(invalid(format!(
            "the manifest declares {} layers and carries {}",
            shape.layers,
            metadata.layers.len()
        )));
    }
    let mut vector_values: Vec<f32> = Vec::new();
    let gemma_globals = if gemma {
        let source = metadata
            .sources
            .iter()
            .find(|source| source.name == "per_layer_model_proj.weight")
            .ok_or_else(|| invalid("Gemma declares no per-layer model projection".to_owned()))?;
        let input = plane_of(source, kernel_stride)?;
        if metadata.per_layer_input != 512
            || input.rows != shape.layers * 512
            || input.columns != shape.hidden
            || input.group_shift != 5
            || source.destination_row_padding != 0
        {
            return Err(invalid(
                "the per-layer projection cannot be sliced into whole 512-row groups".to_owned(),
            ));
        }
        let norm = metadata
            .sources
            .iter()
            .enumerate()
            .find(|(_, source)| source.name == "per_layer_proj_norm.weight")
            .ok_or_else(|| invalid("Gemma declares no per-layer projection norm".to_owned()))?;
        let input_norm = vector_values.len() as u64;
        if let Some(constants) = constants {
            let weights = norm_values(
                &ResidentNormReference {
                    field_role: 0,
                    source_index: norm.0 as u32,
                    destination_offset: norm.1.destination_offset,
                    destination_length: norm.1.destination_length,
                },
                constants,
            )?;
            if weights.len() != metadata.per_layer_input as usize {
                return Err(invalid("the per-layer norm has the wrong width".to_owned()));
            }
            vector_values.extend(weights);
        }
        let embedding_scale = vector_values.len() as u64;
        vector_values.push(f32::from_bits(metadata.embedding_scale_bits));
        let mut tables = Vec::new();
        for kind in &metadata.attention_kinds {
            let offset = vector_values.len() as u64;
            for pair in 0..kind.rotary_dim / 2 {
                let rate = f64::from(f32::from_bits(kind.rope_base_bits))
                    .powf(-2.0 * f64::from(pair) / f64::from(kind.rotary_dim))
                    / std::f64::consts::TAU;
                let high = rate as f32;
                vector_values.push(high);
                vector_values.push((rate - f64::from(high)) as f32);
            }
            tables.push((kind.layer_kind, offset));
        }
        Some((input, input_norm, embedding_scale, tables))
    } else {
        None
    };
    let mut layers = Vec::with_capacity(metadata.layers.len());
    for layer in &metadata.layers {
        // `layer_kind` is the manifest's own word for which block this is: zero is full attention,
        // one is the recurrence. It is read rather than recomputed from the layer ordinal, because
        // the interval belongs to the file and not to this reader.
        let full = matches!(layer.layer_kind, 0 | LAYER_BIDIRECTIONAL | 3);
        let mut query = optional_plane(metadata, layer, 0, full, kernel_stride)?;
        let mut key = optional_plane(metadata, layer, 1, full, kernel_stride)?;
        let mut value = optional_plane(metadata, layer, 2, full, kernel_stride)?;
        let mut output = optional_plane(metadata, layer, 3, full, kernel_stride)?;
        let mut qkv = optional_plane(metadata, layer, 4, !full, kernel_stride)?;
        let mut gate = optional_plane(metadata, layer, 5, !full, kernel_stride)?;
        let mut alpha = optional_plane(metadata, layer, 6, !full, kernel_stride)?;
        let mut beta = optional_plane(metadata, layer, 7, !full, kernel_stride)?;
        let mut ssm_out = optional_plane(metadata, layer, 8, !full, kernel_stride)?;
        let mut ffn_gate = Some(layer_plane(metadata, layer, 9, kernel_stride)?);
        let mut ffn_up = Some(layer_plane(metadata, layer, 10, kernel_stride)?);
        let mut ffn_down = Some(layer_plane(metadata, layer, 11, kernel_stride)?);
        if let Some(constants) = constants {
            attach_tensor_scales(
                layer,
                &mut [
                    (0, &mut query),
                    (1, &mut key),
                    (2, &mut value),
                    (3, &mut output),
                    (4, &mut qkv),
                    (5, &mut gate),
                    (6, &mut alpha),
                    (7, &mut beta),
                    (8, &mut ssm_out),
                    (9, &mut ffn_gate),
                    (10, &mut ffn_up),
                    (11, &mut ffn_down),
                ],
                constants,
                gemma,
            )?;
        }
        let present = |plane: Option<Plane>, role: u32| {
            plane.ok_or_else(|| invalid(format!("layer {} lost role {role}", layer.layer_ordinal)))
        };
        let gemma_layer = if let Some((input, input_norm, embedding_scale, tables)) = &gemma_globals
        {
            let attention = metadata
                .attention_kinds
                .iter()
                .find(|kind| kind.layer_kind == layer.layer_kind)
                .ok_or_else(|| {
                    invalid("a Gemma layer has no declared attention geometry".to_owned())
                })?
                .clone();
            let mut input = *input;
            let slice_bytes = input.bytes / shape.layers;
            input.offset += layer.layer_ordinal as u64 * slice_bytes as u64;
            input.rows = metadata.per_layer_input as usize;
            input.groups = input.rows / 32;
            input.bytes = slice_bytes;
            Some(GemmaLayer {
                rope_table: tables
                    .iter()
                    .find(|(kind, _)| *kind == layer.layer_kind)
                    .ok_or_else(|| invalid("a Gemma layer has no rotary table".to_owned()))?
                    .1,
                attention,
                input,
                input_norm: *input_norm,
                embedding_scale: *embedding_scale,
                post_attention_norm: take_norm(layer, 32, constants, &mut vector_values, true)?,
                post_feed_norm: take_norm(layer, 33, constants, &mut vector_values, true)?,
                gate: layer_plane(metadata, layer, 34, kernel_stride)?,
                projection: layer_plane(metadata, layer, 35, kernel_stride)?,
                post_input_norm: take_norm(layer, 36, constants, &mut vector_values, true)?,
                scalar: take_norm(layer, 37, constants, &mut vector_values, true)?,
            })
        } else {
            None
        };
        layers.push(Layer {
            query,
            key,
            value,
            output,
            qkv,
            gate,
            alpha,
            beta,
            ssm_out,
            ffn_gate: present(ffn_gate, 9)?,
            ffn_up: present(ffn_up, 10)?,
            ffn_down: present(ffn_down, 11)?,
            attn_norm: take_norm(layer, 12, constants, &mut vector_values, true)?,
            post_norm: take_norm(layer, 13, constants, &mut vector_values, true)?,
            q_norm: take_norm(layer, 14, constants, &mut vector_values, full && head_norms)?,
            k_norm: take_norm(layer, 15, constants, &mut vector_values, full && head_norms)?,
            ssm_norm: take_norm(layer, 16, constants, &mut vector_values, !full)?,
            conv: take_norm(layer, 17, constants, &mut vector_values, !full)?,
            ssm_a: take_norm(layer, 18, constants, &mut vector_values, !full)?,
            dt_bias: take_norm(layer, 19, constants, &mut vector_values, !full)?,
            gemma: gemma_layer,
            routed: None,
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
    let output_norm = u64::try_from(vector_values.len())
        .map_err(|_| invalid("the vector arena exceeds a u64".to_owned()))?;
    let rope_table = match constants {
        Some(constants) => {
            vector_values.extend(norm_values(
                &ResidentNormReference {
                    field_role: 0,
                    source_index: metadata.output_norm_source_index,
                    destination_offset: output_norm_source.destination_offset,
                    destination_length: output_norm_source.destination_length,
                },
                constants,
            )?);
            rope_table(metadata, &shape, constants, &mut vector_values)?
        }
        None => None,
    };
    let (arena_sources, arena_bytes) = arena_of(metadata)?;
    // **Which gather reads the embedding**, from its own record: the row-major `Q4_K` table both
    // older profiles store (code 3), the interleaved `Q8_0` steps of the NVFP4 profile (code 6,
    // 32-row groups), the interleaved `Q6_K` steps dense `qwen3` ties its head to (code 8), or the interleaved `Q5_K`
    // steps (code 121).
    // Anything else has no gather.
    let embedding_kind = match (
        embedding_source.destination_encoding,
        embedding_source.destination_group_shift,
    ) {
        (3, 0) => Kind::Q4,
        // The interleaved `Q4_K` steps of Qwen 3.8 27B's stock `Q4_K_M` embedding (TF-P02-096).
        (7, 5) => Kind::Q4,
        (6, 5) => Kind::Q8,
        (8, 5) => Kind::Q6,
        // The interleaved `Q5_K` steps of the `UD-Q5_K_XL` EmbeddingGemma file (TF-P02-089).
        (tenta_core_types::encoding_code::Q5_K_RESIDENT, 5) => Kind::Q5,
        // An MLX affine table (`amd-qwen3-dense` version 3), at its own setting.
        // The BF16 table of the Quark MXFP4 file (TF-P02-095).
        (tenta_core_types::encoding_code::BF16_RESIDENT, 5) => Kind::Bf16,
        (tenta_core_types::encoding_code::MLX_AFFINE_RESIDENT, 5) => {
            Kind::Affine(crate::dense::affine_of(
                embedding_source,
                tenta_execution_artifact::AffineScaleEncoding::F32,
            )?)
        }
        (encoding, shift) => {
            return Err(invalid(format!(
                "no embedding gather reads destination encoding {encoding} at group shift {shift}"
            )));
        }
    };
    Ok(MixedPlan {
        shape,
        recurrence,
        bidirectional,
        head_norms,
        rope_table,
        layers,
        head,
        output_norm,
        embedding_offset: embedding_source.destination_offset,
        embedding_row_bytes: embedding_row_bytes(embedding_source)?,
        embedding_kind,
        embedding_group_shift: embedding_source.destination_group_shift,
        vocabulary: real_rows(head_source)?,
        arena_bytes,
        vector_values,
        arena_sources,
        stream: None,
    })
}

/// **The rotary's per-pair rate table**, when the manifest carries the Llama-3 divisors as
/// `rope_freqs.weight` (ADR-0016's `amd-llama-bidirectional`): pair `i` turns at
/// `rope_base ^ (-2i / rotary_dim) / divisor[i]` radians a position — llama.cpp's frequency for a
/// file that carries the same tensor — held as its rate in **turns** a position, `f64`, split into
/// a high `f32` and the low `f32` remainder (TF-P02-079 Nemotron review L-3). The program forms the
/// angle from both with a fused multiply-add, so a long position keeps the bits a single `f32`
/// rate would spend on whole turns: the angle's error stays a few units of 2^-24 turns where one
/// `f32` product lost 5.1e-4 rad at position 8,192 and 3.9e-2 at 131,000. The table is appended to
/// the vector arena and its offset answered; a manifest without the tensor answers `None`.
///
/// A divisor that is not a positive finite number, or a table that is not one value a pair, is
/// refused: it would turn every head of every layer.
fn rope_table(
    metadata: &ResidentMetadata,
    shape: &ModelShape,
    constants: &[u8],
    values: &mut Vec<f32>,
) -> io::Result<Option<u64>> {
    let Some((index, source)) = metadata
        .sources
        .iter()
        .enumerate()
        .find(|(_, source)| source.name == "rope_freqs.weight")
    else {
        return Ok(None);
    };
    if source.destination_span != SPAN_CONSTANTS {
        return Err(invalid(
            "the rotary divisors belong to the constants span".to_owned(),
        ));
    }
    let divisors = norm_values(
        &ResidentNormReference {
            field_role: 0,
            source_index: u32::try_from(index)
                .map_err(|_| invalid("a source index exceeds a u32".to_owned()))?,
            destination_offset: source.destination_offset,
            destination_length: source.destination_length,
        },
        constants,
    )?;
    let pairs = shape.rotary_dim / 2;
    if divisors.len() != pairs {
        return Err(invalid(format!(
            "the rotary turns {pairs} pairs and rope_freqs.weight carries {} divisors",
            divisors.len()
        )));
    }
    if let Some(divisor) = divisors
        .iter()
        .find(|divisor| !(divisor.is_finite() && **divisor > 0.0))
    {
        return Err(invalid(format!(
            "a rotary divisor of {divisor} is not a positive number"
        )));
    }
    let offset = u64::try_from(values.len())
        .map_err(|_| invalid("the vector arena exceeds a u64".to_owned()))?;
    let base = f64::from(shape.rope_base);
    for (pair, divisor) in divisors.iter().enumerate() {
        let turns = base.powf(-2.0 * pair as f64 / shape.rotary_dim as f64)
            / f64::from(*divisor)
            / std::f64::consts::TAU;
        let high = turns as f32;
        values.push(high);
        values.push((turns - f64::from(high)) as f32);
    }
    Ok(Some(offset))
}

/// **The routed plan a routed-experts manifest describes** (schedule class 4, ADR-0016 amendment of
/// 2026-11-05, ADR-0066): the mixed plan's attention-only schedule — every layer full attention,
/// no recurrence, no per-head norms — whose layers carry the whole-vector query and key norms
/// (roles 14 and 15, the query's and the cache row's width), the router (role 54, in the vector
/// arena after the four norms) and the three expert tensors (roles 55 to 57) in place of a dense
/// feed-forward.
///
/// The vector arena holds, a layer after another, `attn_norm`, `ffn_norm`, the query norm, the key
/// norm and the router, then `output_norm`: the order and the count the AMD placement words predict
/// (`routed_vector_elements`).
///
/// # Errors
///
/// `InvalidData` for a manifest that is not schedule class 4, carries no routed block or a router
/// record the route program does not compute (a sigmoid score, the chosen-only scope), a layer that
/// is not routed, an expert tensor whose length is not its experts' planes, or a norm or router of
/// the wrong width.
pub fn routed_plan(
    metadata: &ResidentMetadata,
    constants: &[u8],
    kernel_stride: fn(Kind) -> usize,
) -> io::Result<MixedPlan> {
    use tenta_execution_artifact::{
        EXPERT_DOWN_ROLE, EXPERT_GATE_ROLE, EXPERT_UP_ROLE, MOE_SCHEDULE_CLASS,
        ROUTED_ATTENTION_LAYER, ROUTER_ROLE, SCOPE_ALL_EXPERTS, SCORING_SOFTMAX,
    };
    if metadata.schedule_class != MOE_SCHEDULE_CLASS {
        return Err(invalid(format!(
            "schedule class {} is not the routed one",
            metadata.schedule_class
        )));
    }
    let block = metadata
        .moe
        .as_ref()
        .ok_or_else(|| invalid("a routed plan's metadata carries no routed block".to_owned()))?;
    let shape = metadata.shape;
    if shape.recurrence.is_some()
        || block.scoring != SCORING_SOFTMAX
        || block.softmax_scope != SCOPE_ALL_EXPERTS
        || block.leading_dense_layers != 0
        || block.shared_experts != 0
        || shape.moe != Some(block.moe_shape())
    {
        return Err(invalid(
            "the routed plan runs a softmax over every expert on every layer, with no recurrence \
             and no shared expert"
                .to_owned(),
        ));
    }
    if metadata.layers.len() != shape.layers {
        return Err(invalid(format!(
            "the manifest declares {} layers and carries {}",
            shape.layers,
            metadata.layers.len()
        )));
    }
    let (experts, top_k, width) = (
        block.expert_count as usize,
        block.top_k as usize,
        block.expert_width as usize,
    );
    let mut vector_values: Vec<f32> = Vec::new();
    let mut layers = Vec::with_capacity(metadata.layers.len());
    for layer in &metadata.layers {
        if layer.layer_kind != ROUTED_ATTENTION_LAYER {
            return Err(invalid(format!(
                "layer {} is kind {}, not a routed layer",
                layer.layer_ordinal, layer.layer_kind
            )));
        }
        let plane = |role| layer_plane(metadata, layer, role, kernel_stride);
        let (gate, up, down) = (
            plane(EXPERT_GATE_ROLE)?,
            plane(EXPERT_UP_ROLE)?,
            plane(EXPERT_DOWN_ROLE)?,
        );
        let mut plane_bytes = [0_usize; 3];
        for (bytes, (tensor, rows, columns)) in plane_bytes.iter_mut().zip([
            (&gate, width, shape.hidden),
            (&up, width, shape.hidden),
            (&down, shape.hidden, width),
        ]) {
            let one = RoutedLayer::plane_bytes_of(tensor);
            if tensor.rows != rows
                || tensor.columns != columns
                || tensor.group_shift != 5
                || one.checked_mul(experts) != Some(tensor.bytes)
            {
                return Err(invalid(format!(
                    "layer {}'s expert tensor of {} rows by {} columns and {} bytes is not {experts} \
                     interleaved planes of {rows} by {columns}",
                    layer.layer_ordinal, tensor.rows, tensor.columns, tensor.bytes
                )));
            }
            *bytes = one;
        }
        let attn_norm = take_norm(layer, 12, Some(constants), &mut vector_values, true)?;
        let post_norm = take_norm(layer, 13, Some(constants), &mut vector_values, true)?;
        let q_norm = take_norm(layer, 14, Some(constants), &mut vector_values, true)?;
        let k_norm = take_norm(layer, 15, Some(constants), &mut vector_values, true)?;
        let router = take_norm(
            layer,
            ROUTER_ROLE,
            Some(constants),
            &mut vector_values,
            true,
        )?;
        let widths = [
            (attn_norm, shape.hidden),
            (post_norm, shape.hidden),
            (q_norm, shape.query_heads * shape.head_dim),
            (k_norm, shape.kv_elements),
            (router, experts * shape.hidden),
        ];
        let ends: Vec<u64> = widths
            .iter()
            .skip(1)
            .map(|(offset, _)| *offset)
            .chain([vector_values.len() as u64])
            .collect();
        if widths
            .iter()
            .zip(&ends)
            .any(|((offset, width), end)| end - offset != *width as u64)
        {
            return Err(invalid(format!(
                "layer {}'s norms or router are not the shape's widths",
                layer.layer_ordinal
            )));
        }
        layers.push(Layer {
            query: Some(plane(0)?),
            key: Some(plane(1)?),
            value: Some(plane(2)?),
            output: Some(plane(3)?),
            qkv: None,
            gate: None,
            alpha: None,
            beta: None,
            ssm_out: None,
            ffn_gate: gate,
            ffn_up: up,
            ffn_down: down,
            attn_norm,
            post_norm,
            q_norm,
            k_norm,
            ssm_norm: 0,
            conv: 0,
            ssm_a: 0,
            dt_bias: 0,
            gemma: None,
            routed: Some(RoutedLayer {
                router,
                router_bf16: false,
                experts,
                top_k,
                width,
                normalise: block.normalise_topk != 0,
                scale: f32::from_bits(block.routed_scale_bits),
                gate_plane_bytes: plane_bytes[0],
                up_plane_bytes: plane_bytes[1],
                down_plane_bytes: plane_bytes[2],
            }),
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
    let output_norm = vector_values.len() as u64;
    vector_values.extend(norm_values(
        &ResidentNormReference {
            field_role: 0,
            source_index: metadata.output_norm_source_index,
            destination_offset: output_norm_source.destination_offset,
            destination_length: output_norm_source.destination_length,
        },
        constants,
    )?);
    if (
        embedding_source.destination_encoding,
        embedding_source.destination_group_shift,
    ) != (3, 0)
    {
        return Err(invalid(
            "the routed plan gathers a row-major Q4_K embedding (code 3) only".to_owned(),
        ));
    }
    let (arena_sources, arena_bytes) = arena_of(metadata)?;
    Ok(MixedPlan {
        shape,
        recurrence: NO_RECURRENCE,
        bidirectional: false,
        head_norms: false,
        rope_table: None,
        layers,
        head,
        output_norm,
        embedding_offset: embedding_source.destination_offset,
        embedding_row_bytes: embedding_row_bytes(embedding_source)?,
        embedding_kind: Kind::Q4,
        embedding_group_shift: 0,
        vocabulary: real_rows(head_source)?,
        arena_bytes,
        vector_values,
        arena_sources,
        stream: None,
    })
}

/// Every plane of each mixed layer, whichever kind it is, for [`streaming_unit_starts`].
#[must_use]
pub fn mixed_layer_planes(plan: &MixedPlan) -> Vec<Vec<Plane>> {
    plan.layers
        .iter()
        .map(|layer| {
            [
                layer.query,
                layer.key,
                layer.value,
                layer.output,
                layer.qkv,
                layer.gate,
                layer.alpha,
                layer.beta,
                layer.ssm_out,
            ]
            .into_iter()
            .flatten()
            .chain([layer.ffn_gate, layer.ffn_up, layer.ffn_down])
            .chain(
                layer
                    .gemma
                    .iter()
                    .flat_map(|gemma| [gemma.gate, gemma.projection]),
            )
            .collect()
        })
        .collect()
}
