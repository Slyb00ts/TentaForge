// =============================================================================
// File: moe.rs
// Description: The routed-experts resident profile's metadata (ADR-0016 amendment of 2026-11-05, ADR-0066): the routed block of metadata version 6, the closed source table of a mixture-of-experts text model with three-dimensional expert tensors, the rank-3 placement rule, the structural validation that holds a manifest to them, and the builders of its metadata and manifest.
// Example: let metadata = moe_resident_metadata(block, shape, snapshot, &identity, &spans)?;
// =============================================================================

//! **What this module is.** `routed-experts` (profile kind 11, schedule class 4, ADR-0066 and the
//! ADR-0016 amendment of 2026-11-05): a decoder whose layers run full causal attention and a routed
//! feed-forward. Every matrix keeps the format its file stores (`Q4_K` interleaved as code 7, `Q6_K`
//! as code 8, the `Q4_K` embedding row-major as code 3), every `F32` tensor is a constant, and the
//! routed block of metadata version 6 carries the router record the tensors cannot say alone.
//!
//! **The rank-3 rule.** A three-dimensional expert tensor `[in, out, experts]` stays **one** source
//! and one manifest tensor. Its destination is `experts` planes laid end to end, each the 2-D
//! plane's resident layout (`out` rows padded to the row's multiple, `in / 256` steps a row), so
//! expert `e` starts at `destination_offset + e * plane_bytes`. `destination_rows`,
//! `destination_columns`, `destination_groups` and `destination_row_padding` describe **one**
//! plane; `destination_length` is `experts * plane_bytes`; the experts are the source's third
//! dimension and no field of the record is added.

use super::{
    CONSTANTS_SPAN_KIND, ConstructorLayout, MAX_RESIDENT_LAYER_RECORDS, MAX_SOURCES,
    ResidentLayerMetadata, ResidentMetadata, ResidentMetadataContext, ResidentMetadataSource,
    ResidentNormReference, ResidentPlaneReference, ResidentRegionMetadata, WEIGHTS_SPAN_KIND,
    align_up, is_zero, round_up,
};
use crate::{ExecutionArtifactResult, Reader, ResidentFormatRecipe, Writer, refusal};
use tenta_core_types::{ContentHash, ModelShape, MoeShape, SchemaId};

/// The domain of metadata version 6, which only this profile carries.
pub const MOE_METADATA_DOMAIN: &[u8; 27] = b"tentaforge-model-metadata/6";
/// The routed-experts schedule (ADR-0066 §5, owner decision of 2026-11-05: a class of its own).
pub const MOE_SCHEDULE_CLASS: u32 = 4;
/// **The binding schema every routed-experts manifest names** (owner decision of 2026-11-05): its
/// own id, so no manifest of another class can be read as one of this class. Like `decode-v1` it
/// has no fields: the step payload and the logits rows cross the executable's bound buffers.
pub const MOE_BINDING_SCHEMA_ID: &str = "decode-routed";
pub const MOE_BINDING_SCHEMA_VERSION: u32 = 1;
/// **The canonical hash of that schema**, `binding-schema`/1 over `tenta-plan`'s canonical writer
/// (`BindingSchema::seal("decode-routed", 1, [], [])`). Pinned here, because this crate does not
/// depend on `tenta-plan`; `tenta-serving`'s test `the_routed_binding_schema_is_the_pinned_one`
/// seals the schema and compares it with this digest.
pub const MOE_BINDING_SCHEMA_DIGEST: [u8; 32] = [
    0x11, 0x64, 0x75, 0x22, 0xf5, 0x64, 0xa9, 0x88, 0x1b, 0x86, 0xc0, 0xe7, 0xbb, 0x52, 0x9f, 0xf5,
    0x46, 0xdf, 0x2a, 0x4f, 0xb9, 0x96, 0x0f, 0xbb, 0x46, 0x57, 0x19, 0xa6, 0x68, 0x8f, 0x2c, 0x14,
];
/// The architectures whose source table this version names (the GGUF `general.architecture`).
pub const MOE_ARCHITECTURE: &str = "olmoe";
/// A layer of full causal attention and a routed feed-forward (`layer_kind` 5; 4 is Whisper's
/// cross-attention). A dense layer of a pattern is `layer_kind` 0, the dense profiles' kind.
pub const ROUTED_ATTENTION_LAYER: u32 = 5;
const CAUSAL_ATTENTION_LAYER: u32 = 0;

/// `field_role` 54: the router, `[hidden, experts]` `F32`, one row of `hidden` an expert.
pub const ROUTER_ROLE: u32 = 54;
/// `field_role` 55: the experts' gate projection, `[hidden, expert_width, experts]`.
pub const EXPERT_GATE_ROLE: u32 = 55;
/// `field_role` 56: the experts' up projection, `[hidden, expert_width, experts]`.
pub const EXPERT_UP_ROLE: u32 = 56;
/// `field_role` 57: the experts' down projection, `[expert_width, hidden, experts]`.
pub const EXPERT_DOWN_ROLE: u32 = 57;
/// `field_role` 58 to 60: the shared experts' gate, up and down. **Reserved**: no version of this
/// profile names them yet, and a block declaring a shared expert is refused.
pub const SHARED_EXPERT_ROLES: [u32; 3] = [58, 59, 60];

/// The planes of a routed layer, in constructor order.
const ROUTED_PLANE_ROLES: &[u32] = &[
    0,
    1,
    2,
    3,
    EXPERT_GATE_ROLE,
    EXPERT_UP_ROLE,
    EXPERT_DOWN_ROLE,
];
/// The constants of a routed layer, in constructor order: the two layer norms, the whole-vector
/// query and key norms, then the router.
const ROUTED_NORM_ROLES: &[u32] = &[12, 13, 14, 15, ROUTER_ROLE];
/// The planes and constants of a dense layer of a pattern (the dense profiles' roles).
const DENSE_PLANE_ROLES: &[u32] = &[0, 1, 2, 3, 9, 10, 11];
const DENSE_NORM_ROLES: &[u32] = &[12, 13, 14, 15];

/// `scoring`: a softmax of the logits (ADR-0066 §1).
pub const SCORING_SOFTMAX: u32 = 0;
/// `scoring`: a sigmoid of each logit.
pub const SCORING_SIGMOID: u32 = 1;
/// `softmax_scope`: the normaliser runs over every expert.
pub const SCOPE_ALL_EXPERTS: u32 = 0;
/// `softmax_scope`: the normaliser runs over the chosen experts.
pub const SCOPE_CHOSEN_ONLY: u32 = 1;
/// `expert_form`: `Wdown (silu(Wgate h) * Wup h)`.
pub const EXPERT_FORM_SWIGLU: u32 = 0;
/// `qk_norm`: an RMS norm over the whole projected query (and key), before the head split.
pub const QK_NORM_WHOLE_VECTOR: u32 = 1;
/// `rotary_form`: rotate-half (NEOX) over the whole head.
pub const ROTARY_ROTATE_HALF: u32 = 0;
/// `tie_break`: equal logits order by ascending expert index, a NaN below every number.
pub const TIE_BREAK_LOWER_INDEX: u32 = 0;

/// The most experts a routed layer may declare.
const MAX_EXPERTS: u32 = 1_024;
/// The words of the block.
const BLOCK_WORDS: usize = 20;
/// The weights span's planes start on this boundary.
const WEIGHT_ALIGNMENT: u64 = 256;
/// The constants cursor's metadata alignment.
const METADATA_ALIGNMENT: u64 = 8;
/// Source and destination codes of the formats this version reads.
const F32_ENCODING: u32 = 0;
const Q4_K_SOURCE: u32 = 3;
const Q6_K_SOURCE: u32 = 4;
const Q4_K_ROW_MAJOR: u32 = 3;
const Q4_K_INTERLEAVED: u32 = 7;
const Q6_K_INTERLEAVED: u32 = 8;

/// **The routed block of metadata version 6**: the router record of ADR-0066 §2 (a lowering of the
/// IR's `MoERoutingSpec` with the inference-time constants fixed) and the forms of the attention
/// that differ from the dense profiles'. Twenty little-endian `u32` words, in this order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeMetadata {
    /// Experts a routed layer holds (64).
    pub expert_count: u32,
    /// Experts a token uses (8).
    pub top_k: u32,
    /// The feed-forward width of one expert (1,024).
    pub expert_width: u32,
    /// Always-on shared experts of a routed layer (0; reserved, refused when positive).
    pub shared_experts: u32,
    /// The width of each shared expert (0 exactly when there is none).
    pub shared_width: u32,
    /// The shared experts' gate form (0 when there is none).
    pub shared_gate: u32,
    /// Layers that carry the routed block (16).
    pub moe_layers: u32,
    /// Layers before the first routed one, which run a dense feed-forward (0).
    pub leading_dense_layers: u32,
    /// `SCORING_SOFTMAX` or `SCORING_SIGMOID`.
    pub scoring: u32,
    /// `SCOPE_ALL_EXPERTS` or `SCOPE_CHOSEN_ONLY`.
    pub softmax_scope: u32,
    /// 1 when the chosen weights are renormalised (0 for OLMoE).
    pub normalise_topk: u32,
    /// The multiplier after normalisation, `f32` bits (1.0).
    pub routed_scale_bits: u32,
    /// 1 when a per-expert selection bias is carried (0; refused when positive).
    pub selection_bias: u32,
    /// Groups of group-limited routing (0: none; refused when positive).
    pub expert_groups: u32,
    /// Groups that survive (0).
    pub kept_groups: u32,
    /// The score rule of a group (0).
    pub group_score: u32,
    /// `EXPERT_FORM_SWIGLU`.
    pub expert_form: u32,
    /// `QK_NORM_WHOLE_VECTOR`.
    pub qk_norm: u32,
    /// `ROTARY_ROTATE_HALF`.
    pub rotary_form: u32,
    /// `TIE_BREAK_LOWER_INDEX`.
    pub tie_break: u32,
}

impl MoeMetadata {
    /// **OLMoE-1B-7B's block** (ADR-0066 §2's table): 64 experts, 8 used, width 1,024, no shared
    /// expert, every one of its 16 layers routed, a softmax over every expert without
    /// renormalisation, scale 1.0, no bias, no groups, SwiGLU experts, the whole-vector Q/K norm and
    /// rotate-half rotary.
    #[must_use]
    pub const fn olmoe() -> Self {
        Self {
            expert_count: 64,
            top_k: 8,
            expert_width: 1_024,
            shared_experts: 0,
            shared_width: 0,
            shared_gate: 0,
            moe_layers: 16,
            leading_dense_layers: 0,
            scoring: SCORING_SOFTMAX,
            softmax_scope: SCOPE_ALL_EXPERTS,
            normalise_topk: 0,
            routed_scale_bits: 0x3f80_0000,
            selection_bias: 0,
            expert_groups: 0,
            kept_groups: 0,
            group_score: 0,
            expert_form: EXPERT_FORM_SWIGLU,
            qk_norm: QK_NORM_WHOLE_VECTOR,
            rotary_form: ROTARY_ROTATE_HALF,
            tie_break: TIE_BREAK_LOWER_INDEX,
        }
    }

    /// **Admits a block this version describes**: positive counts, `top_k` at most the experts, a
    /// whole number of 256-element steps an expert row, a closed value for every enumerated word,
    /// a finite positive scale, and none of what this version cannot name yet (shared experts,
    /// whose roles 58 to 60 are reserved; a selection bias; group-limited routing; another expert
    /// form, Q/K norm or rotary). A softmax over the chosen experts already sums to one, so it is
    /// refused with renormalisation (ADR-0066 §1).
    pub fn admit(&self) -> ExecutionArtifactResult<()> {
        let scale = f32::from_bits(self.routed_scale_bits);
        if self.expert_count == 0
            || self.expert_count > MAX_EXPERTS
            || self.top_k == 0
            || self.top_k > self.expert_count
            || self.expert_width == 0
            || !self.expert_width.is_multiple_of(256)
            || self.moe_layers == 0
            || self.scoring > SCORING_SIGMOID
            || self.softmax_scope > SCOPE_CHOSEN_ONLY
            || self.normalise_topk > 1
            || (self.softmax_scope == SCOPE_CHOSEN_ONLY && self.normalise_topk != 0)
            || !scale.is_finite()
            || scale <= 0.0
        {
            return Err(refusal(
                "the routed block is not a router this profile defines",
            ));
        }
        if self.shared_experts != 0
            || self.shared_width != 0
            || self.shared_gate != 0
            || self.selection_bias != 0
            || self.expert_groups != 0
            || self.kept_groups != 0
            || self.group_score != 0
            || self.expert_form != EXPERT_FORM_SWIGLU
            || self.qk_norm != QK_NORM_WHOLE_VECTOR
            || self.rotary_form != ROTARY_ROTATE_HALF
            || self.tie_break != TIE_BREAK_LOWER_INDEX
        {
            return Err(refusal(
                "the routed block names a form this profile version does not admit",
            ));
        }
        Ok(())
    }

    /// The ABI 40 shape block this record determines.
    #[must_use]
    pub const fn moe_shape(&self) -> MoeShape {
        MoeShape {
            expert_count: self.expert_count as usize,
            top_k: self.top_k as usize,
            expert_width: self.expert_width as usize,
            shared_experts: self.shared_experts as usize,
            shared_width: self.shared_width as usize,
            moe_layers: self.moe_layers as usize,
            shared_gate: self.shared_gate == 1,
        }
    }

    /// Whether layer `ordinal` carries the routed block (every layer after the leading dense ones).
    #[must_use]
    pub const fn routes(&self, ordinal: u32) -> bool {
        ordinal >= self.leading_dense_layers
    }

    fn words(&self) -> [u32; BLOCK_WORDS] {
        [
            self.expert_count,
            self.top_k,
            self.expert_width,
            self.shared_experts,
            self.shared_width,
            self.shared_gate,
            self.moe_layers,
            self.leading_dense_layers,
            self.scoring,
            self.softmax_scope,
            self.normalise_topk,
            self.routed_scale_bits,
            self.selection_bias,
            self.expert_groups,
            self.kept_groups,
            self.group_score,
            self.expert_form,
            self.qk_norm,
            self.rotary_form,
            self.tie_break,
        ]
    }

    /// The block's bytes as metadata version 6 holds them.
    #[must_use]
    pub fn to_bytes(&self) -> Vec<u8> {
        self.words()
            .iter()
            .flat_map(|word| word.to_le_bytes())
            .collect()
    }

    pub(super) fn encode(&self, writer: &mut Writer) {
        for word in self.words() {
            writer.u32(word);
        }
    }

    pub(super) fn decode(reader: &mut Reader<'_>) -> ExecutionArtifactResult<Self> {
        let mut words = [0_u32; BLOCK_WORDS];
        for word in &mut words {
            *word = reader.u32()?;
        }
        let [
            expert_count,
            top_k,
            expert_width,
            shared_experts,
            shared_width,
            shared_gate,
            moe_layers,
            leading_dense_layers,
            scoring,
            softmax_scope,
            normalise_topk,
            routed_scale_bits,
            selection_bias,
            expert_groups,
            kept_groups,
            group_score,
            expert_form,
            qk_norm,
            rotary_form,
            tie_break,
        ] = words;
        Ok(Self {
            expert_count,
            top_k,
            expert_width,
            shared_experts,
            shared_width,
            shared_gate,
            moe_layers,
            leading_dense_layers,
            scoring,
            softmax_scope,
            normalise_topk,
            routed_scale_bits,
            selection_bias,
            expert_groups,
            kept_groups,
            group_score,
            expert_form,
            qk_norm,
            rotary_form,
            tie_break,
        })
    }

    /// The block's encoded length: twenty words.
    pub(super) const fn encoded_len() -> usize {
        BLOCK_WORDS * 4
    }
}

/// **The closed shapes this version admits**, with the block's shape in them: OLMoE-1B-7B (the
/// frozen identity's GGUF header, `evidence/TF-P02-104/amd-moe-olmoe-design-note-20261105.md` §2).
#[must_use]
pub fn moe_shapes() -> [ModelShape; 1] {
    [ModelShape {
        kv_layout: None,
        moe: Some(MoeMetadata::olmoe().moe_shape()),
        layers: 16,
        hidden: 2_048,
        feed_forward: 1_024,
        query_heads: 16,
        kv_heads: 16,
        head_dim: 128,
        kv_elements: 2_048,
        rotary_dim: 128,
        rope_base: 10_000.0,
        epsilon: 1.0e-5,
        context: 4_096,
        vocabulary: 50_304,
        recurrence: None,
        stream: None,
    }]
}

/// The suffix of the source a layer's role names.
fn role_suffix(role: u32) -> ExecutionArtifactResult<&'static str> {
    Ok(match role {
        0 => "attn_q.weight",
        1 => "attn_k.weight",
        2 => "attn_v.weight",
        3 => "attn_output.weight",
        9 => "ffn_gate.weight",
        10 => "ffn_up.weight",
        11 => "ffn_down.weight",
        12 => "attn_norm.weight",
        13 => "ffn_norm.weight",
        14 => "attn_q_norm.weight",
        15 => "attn_k_norm.weight",
        ROUTER_ROLE => "ffn_gate_inp.weight",
        EXPERT_GATE_ROLE => "ffn_gate_exps.weight",
        EXPERT_UP_ROLE => "ffn_up_exps.weight",
        EXPERT_DOWN_ROLE => "ffn_down_exps.weight",
        _ => return Err(refusal("field role is not admitted under routed-experts")),
    })
}

/// The `layer_kind` and the plane and constant roles of layer `ordinal`.
fn layer_roles(block: &MoeMetadata, ordinal: u32) -> (u32, &'static [u32], &'static [u32]) {
    if block.routes(ordinal) {
        (
            ROUTED_ATTENTION_LAYER,
            ROUTED_PLANE_ROLES,
            ROUTED_NORM_ROLES,
        )
    } else {
        (CAUSAL_ATTENTION_LAYER, DENSE_PLANE_ROLES, DENSE_NORM_ROLES)
    }
}

fn layer_name(ordinal: u32, role: u32) -> ExecutionArtifactResult<String> {
    Ok(format!("blk.{ordinal}.{}", role_suffix(role)?))
}

/// **Every source name the shape and the block determine**, in byte order (the order the metadata
/// holds them): each layer's planes and constants by its kind, the untied head, the output norm and
/// the embedding.
pub fn moe_source_names(
    shape: &ModelShape,
    block: &MoeMetadata,
) -> ExecutionArtifactResult<Vec<String>> {
    let layers = u32::try_from(shape.layers).map_err(|_| refusal("layers exceed limit"))?;
    let mut names = Vec::with_capacity(shape.layers * 12 + 3);
    for ordinal in 0..layers {
        let (_, planes, norms) = layer_roles(block, ordinal);
        for role in planes.iter().chain(norms) {
            names.push(layer_name(ordinal, *role)?);
        }
    }
    for name in ["output.weight", "output_norm.weight", "token_embd.weight"] {
        names.push(name.to_owned());
    }
    names.sort_unstable_by(|left, right| left.as_bytes().cmp(right.as_bytes()));
    Ok(names)
}

/// What a source is: a matrix (2-D), an expert tensor (3-D, the experts last) or an `F32` constant.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SourceClass {
    Matrix,
    Experts,
    Constant,
}

/// **A source's dimensions (GGUF order, innermost first) and class**, as the shape and the block
/// determine them.
fn source_dimensions(
    shape: &ModelShape,
    block: &MoeMetadata,
    name: &str,
) -> ExecutionArtifactResult<(Vec<u64>, SourceClass)> {
    let wide = |value: usize| u64::try_from(value).map_err(|_| refusal("a width exceeds limit"));
    let hidden = wide(shape.hidden)?;
    let query = wide(
        shape
            .query_heads
            .checked_mul(shape.head_dim)
            .ok_or_else(|| refusal("query width"))?,
    )?;
    let kv = wide(shape.kv_elements)?;
    let feed_forward = wide(shape.feed_forward)?;
    let vocabulary = wide(shape.vocabulary)?;
    let (experts, width) = (u64::from(block.expert_count), u64::from(block.expert_width));
    type Dimensions = ExecutionArtifactResult<(Vec<u64>, SourceClass)>;
    let matrix = |inputs: u64, outputs: u64| -> Dimensions {
        Ok((vec![inputs, outputs], SourceClass::Matrix))
    };
    let constant = |dimensions: Vec<u64>| -> Dimensions { Ok((dimensions, SourceClass::Constant)) };
    match name {
        "output.weight" | "token_embd.weight" => return matrix(hidden, vocabulary),
        "output_norm.weight" => return constant(vec![hidden]),
        _ => {}
    }
    let (ordinal, suffix) = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'))
        .filter(|(text, _)| {
            text.parse::<u32>().is_ok_and(|ordinal| {
                (ordinal as usize) < shape.layers && ordinal.to_string() == *text
            })
        })
        .and_then(|(text, suffix)| text.parse::<u32>().ok().map(|ordinal| (ordinal, suffix)))
        .ok_or_else(|| refusal("a routed-experts source name is not canonical"))?;
    let (_, planes, norms) = layer_roles(block, ordinal);
    let role = planes
        .iter()
        .chain(norms)
        .copied()
        .find(|role| role_suffix(*role).is_ok_and(|candidate| candidate == suffix))
        .ok_or_else(|| refusal("a routed-experts source name is not canonical"))?;
    match role {
        0 => matrix(hidden, query),
        1 | 2 => matrix(hidden, kv),
        3 => matrix(query, hidden),
        9 | 10 => matrix(hidden, feed_forward),
        11 => matrix(feed_forward, hidden),
        12 | 13 => constant(vec![hidden]),
        // ADR-0066 §1: the whole projected query (and key), not one head.
        14 => constant(vec![query]),
        15 => constant(vec![kv]),
        ROUTER_ROLE => constant(vec![hidden, experts]),
        EXPERT_GATE_ROLE | EXPERT_UP_ROLE => {
            Ok((vec![hidden, width, experts], SourceClass::Experts))
        }
        EXPERT_DOWN_ROLE => Ok((vec![width, hidden, experts], SourceClass::Experts)),
        _ => Err(refusal("field role is not admitted under routed-experts")),
    }
}

/// **The destination encoding of a matrix's source encoding**: `Q4_K` interleaved (7) and `Q6_K`
/// interleaved (8) — the mixed profile's rows — except the `Q4_K` embedding, which the mixed engine
/// gathers row-major (3), as under `amd-qwen38-mixed`.
fn destination_encoding(name: &str, source_encoding: u32) -> ExecutionArtifactResult<u32> {
    match (name == "token_embd.weight", source_encoding) {
        (true, Q4_K_SOURCE) => Ok(Q4_K_ROW_MAJOR),
        (false, Q4_K_SOURCE) => Ok(Q4_K_INTERLEAVED),
        (_, Q6_K_SOURCE) => Ok(Q6_K_INTERLEAVED),
        _ => Err(refusal("a routed-experts matrix is neither Q4_K nor Q6_K")),
    }
}

/// `(block bytes, row multiple, interleaved)` of a destination encoding.
fn destination_step(encoding: u32) -> ExecutionArtifactResult<(u64, u64, bool)> {
    match encoding {
        Q4_K_ROW_MAJOR => Ok((144, 1, false)),
        Q4_K_INTERLEAVED => Ok((144, 256, true)),
        Q6_K_INTERLEAVED => Ok((210, 128, true)),
        _ => Err(refusal("a routed-experts destination encoding is invalid")),
    }
}

/// The bytes of a K-quant source: `product / 256` blocks of 144 (`Q4_K`) or 210 (`Q6_K`) bytes.
fn quantized_length(product: u64, source_encoding: u32) -> ExecutionArtifactResult<u64> {
    let block = match source_encoding {
        Q4_K_SOURCE => 144,
        Q6_K_SOURCE => 210,
        _ => return Err(refusal("a routed-experts matrix is neither Q4_K nor Q6_K")),
    };
    if !product.is_multiple_of(256) {
        return Err(refusal(
            "a routed-experts matrix is not whole 256-element blocks",
        ));
    }
    (product / 256)
        .checked_mul(block)
        .ok_or_else(|| refusal("a source length overflows"))
}

/// **Where a source lands, and its bytes in the file**: the expected record of one source, with
/// `destination_offset` left to the constructor.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Placement {
    source_length: u64,
    span: u32,
    rows: u32,
    columns: u32,
    groups: u32,
    group_shift: u32,
    row_padding: u32,
    block_bytes: u32,
    alignment: u64,
    length: u64,
    destination_encoding: u32,
}

/// **The rank-3 rule and the plane rule** (ADR-0016 amendment of 2026-11-05): a matrix `[in, out]`
/// is `out` rows (padded to the row multiple) of `in / 256` steps; an expert tensor `[in, out,
/// experts]` is `experts` such planes end to end, the record describing one plane; an `F32`
/// constant is `product` rows of one value.
fn placement(
    name: &str,
    dimensions: &[u64],
    class: SourceClass,
    source_encoding: u32,
) -> ExecutionArtifactResult<Placement> {
    let product = dimensions
        .iter()
        .try_fold(1_u64, |product, dimension| product.checked_mul(*dimension))
        .filter(|product| *product > 0)
        .ok_or_else(|| refusal("a routed-experts tensor has no elements or overflows"))?;
    let narrow =
        |value: u64| u32::try_from(value).map_err(|_| refusal("a dimension exceeds limit"));
    if class == SourceClass::Constant {
        if source_encoding != F32_ENCODING {
            return Err(refusal("a routed-experts constant is not F32"));
        }
        let length = product
            .checked_mul(4)
            .ok_or_else(|| refusal("a constant's length overflows"))?;
        return Ok(Placement {
            source_length: length,
            span: CONSTANTS_SPAN_KIND,
            rows: narrow(product)?,
            columns: 1,
            groups: 0,
            group_shift: 0,
            row_padding: 0,
            block_bytes: 4,
            alignment: 4,
            length,
            destination_encoding: F32_ENCODING,
        });
    }
    let (columns, rows, planes) = match (class, dimensions) {
        (SourceClass::Matrix, [columns, rows]) => (*columns, *rows, 1),
        (SourceClass::Experts, [columns, rows, experts]) => (*columns, *rows, *experts),
        _ => return Err(refusal("a routed-experts tensor has the wrong rank")),
    };
    if !columns.is_multiple_of(256) {
        return Err(refusal(
            "a routed-experts matrix row is not whole 256-element steps",
        ));
    }
    let destination_encoding = destination_encoding(name, source_encoding)?;
    let (block_bytes, multiple, interleaved) = destination_step(destination_encoding)?;
    let stored_rows = round_up(rows, multiple)?;
    let plane_bytes = stored_rows
        .checked_mul(columns / 256)
        .and_then(|bytes| bytes.checked_mul(block_bytes))
        .ok_or_else(|| refusal("a plane's length overflows"))?;
    Ok(Placement {
        source_length: quantized_length(product, source_encoding)?,
        span: WEIGHTS_SPAN_KIND,
        rows: narrow(stored_rows)?,
        columns: narrow(columns)?,
        groups: narrow(rows.div_ceil(32))?,
        group_shift: if interleaved { 5 } else { 0 },
        row_padding: narrow(stored_rows - rows)?,
        block_bytes: narrow(block_bytes)?,
        alignment: WEIGHT_ALIGNMENT,
        length: plane_bytes
            .checked_mul(planes)
            .ok_or_else(|| refusal("an expert tensor's length overflows"))?,
        destination_encoding,
    })
}

/// **The constructor order**: every layer's planes in role order, then the head, then the
/// embedding, at the weights cursor (rounded up to 256 bytes after each); every layer's constants
/// in role order, then the output norm, back to back in the constants span; the metadata at the
/// next 8-byte boundary.
fn constructor_order(
    shape: &ModelShape,
    block: &MoeMetadata,
) -> ExecutionArtifactResult<(Vec<String>, Vec<String>)> {
    let layers = u32::try_from(shape.layers).map_err(|_| refusal("layers exceed limit"))?;
    let (mut weights, mut constants) = (Vec::new(), Vec::new());
    for ordinal in 0..layers {
        let (_, planes, norms) = layer_roles(block, ordinal);
        for role in planes {
            weights.push(layer_name(ordinal, *role)?);
        }
        for role in norms {
            constants.push(layer_name(ordinal, *role)?);
        }
    }
    weights.push("output.weight".to_owned());
    weights.push("token_embd.weight".to_owned());
    constants.push("output_norm.weight".to_owned());
    Ok((weights, constants))
}

fn index_of(sources: &[ResidentMetadataSource], name: &str) -> ExecutionArtifactResult<usize> {
    sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .map_err(|_| refusal("a routed-experts source is missing"))
}

/// **The expected destination offset of every source** (in `sources` order) and the layout.
fn constructor_offsets(
    shape: &ModelShape,
    block: &MoeMetadata,
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<(Vec<u64>, ConstructorLayout)> {
    let (weights_order, constants_order) = constructor_order(shape, block)?;
    let mut offsets = vec![u64::MAX; sources.len()];
    let mut cursor = 0_u64;
    for name in &weights_order {
        let index = index_of(sources, name)?;
        let source = sources.get(index).ok_or_else(|| refusal("source index"))?;
        *offsets
            .get_mut(index)
            .ok_or_else(|| refusal("source index"))? = cursor;
        cursor = align_up(
            cursor
                .checked_add(source.destination_length)
                .ok_or_else(|| refusal("weight cursor overflow"))?,
            WEIGHT_ALIGNMENT,
        )?;
    }
    let weight_length = cursor;
    let mut constants = 0_u64;
    for name in &constants_order {
        let index = index_of(sources, name)?;
        let source = sources.get(index).ok_or_else(|| refusal("source index"))?;
        *offsets
            .get_mut(index)
            .ok_or_else(|| refusal("source index"))? = constants;
        constants = constants
            .checked_add(source.destination_length)
            .ok_or_else(|| refusal("constants offset overflow"))?;
    }
    if offsets.contains(&u64::MAX) {
        return Err(refusal(
            "a routed-experts source has no constructor position",
        ));
    }
    Ok((
        offsets,
        ConstructorLayout {
            weight_length,
            metadata_offset: align_up(constants, METADATA_ALIGNMENT)?,
        },
    ))
}

/// The layer records the shape, the block and the placed `sources` determine.
fn layer_records(
    shape: &ModelShape,
    block: &MoeMetadata,
    sources: &[ResidentMetadataSource],
) -> ExecutionArtifactResult<Vec<ResidentLayerMetadata>> {
    let layers = u32::try_from(shape.layers).map_err(|_| refusal("layers exceed limit"))?;
    let mut records = Vec::with_capacity(shape.layers);
    for ordinal in 0..layers {
        let (layer_kind, plane_roles, norm_roles) = layer_roles(block, ordinal);
        let mut planes = Vec::with_capacity(plane_roles.len());
        for role in plane_roles {
            let index = index_of(sources, &layer_name(ordinal, *role)?)?;
            planes.push(ResidentPlaneReference {
                field_role: *role,
                source_index: u32::try_from(index).map_err(|_| refusal("source index"))?,
            });
        }
        let mut norms = Vec::with_capacity(norm_roles.len());
        for role in norm_roles {
            let index = index_of(sources, &layer_name(ordinal, *role)?)?;
            let source = sources.get(index).ok_or_else(|| refusal("source index"))?;
            norms.push(ResidentNormReference {
                field_role: *role,
                source_index: u32::try_from(index).map_err(|_| refusal("source index"))?,
                destination_offset: source.destination_offset,
                destination_length: source.destination_length,
            });
        }
        records.push(ResidentLayerMetadata {
            layer_ordinal: ordinal,
            layer_kind,
            planes,
            norms,
        });
    }
    Ok(records)
}

/// The two regions of a decoder: prefill and decode, each holding the KV cache of every layer.
fn regions(shape: &ModelShape) -> ExecutionArtifactResult<Vec<ResidentRegionMetadata>> {
    let layers = u32::try_from(shape.layers).map_err(|_| refusal("layers exceed limit"))?;
    Ok((0..2)
        .map(|ordinal| ResidentRegionMetadata {
            region_ordinal: ordinal,
            region_kind: ordinal,
            state_role: 1,
            layer_start: 0,
            layer_count: layers,
        })
        .collect())
}

/// Whether the context's binding schema is the routed one, hash included.
fn names_routed_binding(context: &ResidentMetadataContext<'_>) -> bool {
    context.expected_binding_schema.id == MOE_BINDING_SCHEMA_ID
        && context.expected_binding_schema.version == MOE_BINDING_SCHEMA_VERSION
        && context.expected_binding_schema.hash.domain().name() == "binding-schema"
        && context.expected_binding_schema.hash.domain().version() == 1
        && *context.expected_binding_schema.hash.digest() == MOE_BINDING_SCHEMA_DIGEST
}

/// **The rows the profile body carries**: the mixed profile's `Q4_K → 7` and `Q6_K → 8`, unchanged.
#[must_use]
pub fn moe_format_recipes() -> Vec<ResidentFormatRecipe> {
    vec![
        ResidentFormatRecipe {
            source_encoding: Q4_K_SOURCE,
            destination_encoding: Q4_K_INTERLEAVED,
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
            source_encoding: Q6_K_SOURCE,
            destination_encoding: Q6_K_INTERLEAVED,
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

/// **Holds a routed-experts metadata section to the amendment** and answers the constructor layout.
pub(super) fn validate_structure(
    metadata: &ResidentMetadata,
    context: &ResidentMetadataContext<'_>,
    formats: &[ResidentFormatRecipe],
) -> ExecutionArtifactResult<ConstructorLayout> {
    let block = metadata
        .moe
        .as_ref()
        .ok_or_else(|| refusal("a routed-experts manifest carries the routed block"))?;
    block.admit()?;
    let shape = &metadata.shape;
    if metadata.metadata_version != 6
        || metadata.speech.is_some()
        || metadata.voice.is_some()
        || metadata.vision.is_some()
        || !metadata.attention_kinds.is_empty()
        || metadata.embedding_scale_bits != 1.0_f32.to_bits()
        || metadata.per_layer_input != 0
        || metadata.architecture_name != MOE_ARCHITECTURE
        || metadata.schedule_class != MOE_SCHEDULE_CLASS
        || formats != moe_format_recipes().as_slice()
        || shape.moe != Some(block.moe_shape())
        || !moe_shapes().contains(shape)
        || u64::from(block.leading_dense_layers) + u64::from(block.moe_layers)
            != shape.layers as u64
        || shape.layers > MAX_RESIDENT_LAYER_RECORDS
    {
        return Err(refusal(
            "the routed-experts metadata header is not canonical",
        ));
    }
    if !names_routed_binding(context) {
        return Err(refusal(
            "a routed-experts manifest is bound to the decode-routed binding schema",
        ));
    }
    if metadata.model_snapshot_hash != *context.expected_model_snapshot
        || context.manifest.is_some_and(|manifest| {
            manifest.profile != context.profile.descriptor()
                || manifest.schedule_class != MOE_SCHEDULE_CLASS
        })
    {
        return Err(refusal("resident metadata identity is inconsistent"));
    }
    let names = moe_source_names(shape, block)?;
    if metadata.sources.len() != names.len() || metadata.sources.len() > MAX_SOURCES {
        return Err(refusal(
            "the routed-experts source count does not match its shape",
        ));
    }
    let (offsets, layout) = constructor_offsets(shape, block, &metadata.sources)
        .map_err(|_| refusal("the routed-experts source name set is not canonical"))?;
    let mut ranges = Vec::with_capacity(names.len());
    for ((source, name), offset) in metadata.sources.iter().zip(&names).zip(offsets) {
        if &source.name != name {
            return Err(refusal(
                "the routed-experts source name set is not canonical",
            ));
        }
        let end = source
            .source_byte_offset
            .checked_add(source.source_byte_length)
            .filter(|end| *end <= context.admitted_source.length)
            .ok_or_else(|| refusal("source identity or bounds are invalid"))?;
        if source.source_artifact_hash != context.admitted_source.identity
            || source.source_content_hash.domain().name() != "tentaforge-model-source"
            || source.source_content_hash.domain().version() != SchemaId::SOURCE_DIGEST_VERSION
            || is_zero(source.source_content_hash.digest())
        {
            return Err(refusal("source identity or bounds are invalid"));
        }
        let (dimensions, class) = source_dimensions(shape, block, name)?;
        let expected = placement(name, &dimensions, class, source.source_encoding)?;
        if source.source_dimensions != dimensions
            || source.destination_encoding != expected.destination_encoding
            || source.destination_span != expected.span
            || source.destination_rows != expected.rows
            || source.destination_columns != expected.columns
            || source.destination_groups != expected.groups
            || source.destination_group_shift != expected.group_shift
            || source.destination_row_padding != expected.row_padding
            || source.destination_block_bytes != expected.block_bytes
            || source.destination_alignment != expected.alignment
            || source.destination_length != expected.length
            || source.source_byte_length != expected.source_length
            || source.destination_offset != offset
        {
            return Err(refusal(
                "the routed-experts source encoding or layout is invalid",
            ));
        }
        ranges.push((source.source_byte_offset, end));
    }
    ranges.sort_unstable_by_key(|(offset, _)| *offset);
    if ranges
        .windows(2)
        .any(|pair| matches!(pair, [left, right] if left.1 > right.0))
    {
        return Err(refusal("source ranges overlap"));
    }
    if metadata.layers != layer_records(shape, block, &metadata.sources)? {
        return Err(refusal(
            "the routed-experts layer records are not canonical",
        ));
    }
    let index = |name: &str| -> ExecutionArtifactResult<u32> {
        u32::try_from(index_of(&metadata.sources, name)?).map_err(|_| refusal("source index"))
    };
    if metadata.head_source_index != index("output.weight")?
        || metadata.output_norm_source_index != index("output_norm.weight")?
        || metadata.embedding_source_index != index("token_embd.weight")?
        || metadata.regions != regions(shape)?
    {
        return Err(refusal("the routed-experts associations are not canonical"));
    }
    Ok(layout)
}

/// **One tensor as the file holds it**: its name, where its payload is, its dimensions (GGUF order)
/// and encoding, and the `tentaforge-model-source`/1 hash of its payload bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeSourceSpan {
    pub name: String,
    pub offset: u64,
    pub length: u64,
    pub dimensions: Vec<u64>,
    pub encoding: u32,
    pub content_hash: ContentHash,
}

/// **The resident metadata of a routed-experts file**: every tensor of `spans` held to the names,
/// dimensions and encodings the shape and the block determine, placed by the rank-3 and plane
/// rules in constructor order. The result still passes through [`ResidentMetadata::encode`], which
/// checks every rule again.
pub fn moe_resident_metadata(
    block: MoeMetadata,
    shape: ModelShape,
    model_snapshot_hash: ContentHash,
    source_artifact_hash: &ContentHash,
    spans: &[MoeSourceSpan],
) -> ExecutionArtifactResult<ResidentMetadata> {
    block.admit()?;
    if shape.moe != Some(block.moe_shape()) || !moe_shapes().contains(&shape) {
        return Err(refusal("the shape is not one routed-experts admits"));
    }
    let names = moe_source_names(&shape, &block)?;
    if spans.len() != names.len() {
        return Err(refusal(
            "the file's tensors are not the set the routed block names",
        ));
    }
    let mut sources = Vec::with_capacity(names.len());
    for name in &names {
        let span = spans
            .iter()
            .find(|span| &span.name == name)
            .ok_or_else(|| refusal("the file lacks a tensor the routed block names"))?;
        let (dimensions, class) = source_dimensions(&shape, &block, name)?;
        if span.dimensions != dimensions {
            return Err(refusal(
                "a routed-experts tensor is not the shape's dimensions",
            ));
        }
        let placed = placement(name, &dimensions, class, span.encoding)?;
        if span.length != placed.source_length {
            return Err(refusal(
                "a routed-experts tensor's payload is not its dimensions",
            ));
        }
        sources.push(ResidentMetadataSource {
            name: name.clone(),
            source_artifact_hash: source_artifact_hash.clone(),
            source_byte_offset: span.offset,
            source_byte_length: span.length,
            source_dimensions: dimensions,
            source_encoding: span.encoding,
            source_content_hash: span.content_hash.clone(),
            destination_span: placed.span,
            destination_offset: 0,
            destination_length: placed.length,
            destination_rows: placed.rows,
            destination_columns: placed.columns,
            destination_groups: placed.groups,
            destination_encoding: placed.destination_encoding,
            destination_group_shift: placed.group_shift,
            destination_row_padding: placed.row_padding,
            destination_block_bytes: placed.block_bytes,
            destination_alignment: placed.alignment,
        });
    }
    let (offsets, _) = constructor_offsets(&shape, &block, &sources)?;
    for (source, offset) in sources.iter_mut().zip(offsets) {
        source.destination_offset = offset;
    }
    let layers = layer_records(&shape, &block, &sources)?;
    let index = |name: &str| -> ExecutionArtifactResult<u32> {
        u32::try_from(index_of(&sources, name)?).map_err(|_| refusal("source index"))
    };
    Ok(ResidentMetadata {
        metadata_version: 6,
        model_snapshot_hash,
        architecture_name: MOE_ARCHITECTURE.to_owned(),
        shape,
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
        head_source_index: index("output.weight")?,
        output_norm_source_index: index("output_norm.weight")?,
        embedding_source_index: index("token_embd.weight")?,
        moe: Some(block),
        sources,
        layers,
        schedule_class: MOE_SCHEDULE_CLASS,
        regions: regions(&shape)?,
    })
}

/// **The weights arena's length and where the metadata section starts** in the constants span, for
/// metadata [`moe_resident_metadata`] laid out.
pub fn moe_layout(metadata: &ResidentMetadata) -> ExecutionArtifactResult<(u64, u64)> {
    let block = metadata
        .moe
        .as_ref()
        .ok_or_else(|| refusal("the metadata carries no routed block"))?;
    let (_, layout) = constructor_offsets(&metadata.shape, block, &metadata.sources)?;
    Ok((layout.weight_length, layout.metadata_offset))
}

/// **The finalized manifest of routed-experts metadata**: the two spans, one tensor a source (an
/// expert tensor is one tensor of `experts` planes; `leaves` in source order, each the
/// `TREE_CHUNK_BYTES` leaves of the source's **resident** bytes), the metadata section, and the two
/// decoder regions, under the `decode-routed` binding schema and schedule class 4.
pub fn moe_manifest(
    metadata: &ResidentMetadata,
    metadata_bytes: &[u8],
    profile: &crate::ResidentProfile,
    binding: &super::BindingSchemaExpectation,
    leaves: Vec<Vec<crate::ChunkDigest>>,
) -> ExecutionArtifactResult<crate::ExecutionManifest> {
    use crate::{ManifestTensorDescriptor, RegionDescriptor, SectionDescriptor, SpanDescriptor};
    use sha2::{Digest, Sha256};
    use tenta_core_types::SchemaId;
    let derived = |name: &str, version: u32| -> ExecutionArtifactResult<ContentHash> {
        Ok(ContentHash::new(
            SchemaId::new(name, version).map_err(|_| refusal("a manifest schema is invalid"))?,
            [0; 32],
        ))
    };
    if binding.id != MOE_BINDING_SCHEMA_ID
        || binding.version != MOE_BINDING_SCHEMA_VERSION
        || *binding.hash.digest() != MOE_BINDING_SCHEMA_DIGEST
    {
        return Err(refusal(
            "a routed-experts manifest is bound to the decode-routed binding schema",
        ));
    }
    let (weight_length, metadata_offset) = moe_layout(metadata)?;
    if leaves.len() != metadata.sources.len() {
        return Err(refusal("a source has no destination leaves"));
    }
    let metadata_length =
        u64::try_from(metadata_bytes.len()).map_err(|_| refusal("metadata length"))?;
    let spans = vec![
        SpanDescriptor {
            ordinal: 0,
            kind: WEIGHTS_SPAN_KIND,
            arena_offset: 0,
            length: weight_length,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
        SpanDescriptor {
            ordinal: 1,
            kind: CONSTANTS_SPAN_KIND,
            arena_offset: align_up(weight_length, WEIGHT_ALIGNMENT)?,
            length: metadata_offset
                .checked_add(metadata_length)
                .ok_or_else(|| refusal("constants span overflow"))?,
            alignment: WEIGHT_ALIGNMENT,
            hash: derived("tentaforge-model-span", 2)?,
        },
    ];
    let mut tensors = Vec::with_capacity(metadata.sources.len());
    for (source, chunks) in metadata.sources.iter().zip(leaves) {
        tensors.push(ManifestTensorDescriptor {
            role: u32::from(source.source_encoding == F32_ENCODING),
            name: source.name.clone(),
            dimensions: source.source_dimensions.clone(),
            encoding: source.destination_encoding,
            span: source.destination_span,
            offset: source.destination_offset,
            length: source.destination_length,
            alignment: source.destination_alignment,
            chunks,
            hash: derived("tentaforge-model-tensor", 2)?,
            provenance: "gguf".to_owned(),
        });
    }
    let metadata_hash = ContentHash::new(
        SchemaId::new("tentaforge-model-section", 1)
            .map_err(|_| refusal("metadata section schema is invalid"))?,
        Sha256::digest(metadata_bytes).into(),
    );
    let regions = (0..2)
        .map(|ordinal| RegionDescriptor {
            ordinal,
            kind: ordinal,
            section_start: 0,
            section_count: 1,
            state_role: 1,
            hash: metadata.model_snapshot_hash.clone(),
        })
        .collect();
    crate::ExecutionManifest {
        profile: profile.descriptor(),
        model_snapshot_hash: metadata.model_snapshot_hash.clone(),
        binding_schema_id: binding.id.clone(),
        binding_schema_version: binding.version,
        binding_schema_hash: binding.hash.clone(),
        schedule_class: MOE_SCHEDULE_CLASS,
        schedule_hash: metadata_hash.clone(),
        spans,
        tensors,
        sections: vec![SectionDescriptor {
            kind: super::METADATA_SECTION_KIND,
            span: 1,
            offset: metadata_offset,
            length: metadata_length,
            alignment: 8,
            hash: metadata_hash,
        }],
        regions,
    }
    .with_derived_hashes()
}

#[cfg(test)]
#[path = "moe_tests.rs"]
mod tests;
