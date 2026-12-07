// =============================================================================
// File: dspine.rs
// Description: Reads a DSpine drafter as Tencent publishes it (TF-P02-104): a `DFlashDraftModel`
//              `config.json` with a code bridge (`selected_prefix_code_bridge`) and one BF16
//              safetensors file: a DFlash backbone without convolutions, the bridge's read, write
//              and gate matrices and its codebook.
// Example: let config = read_dspine_config(&config_bytes)?;
//          let weights = DSpineWeights::read(&DFlashSource::read(&bytes)?, &config)?;
// =============================================================================

//! **What the file means** (`evidence/TF-P02-104/amd-dspine-drafter-design-20261108.md`, section 3,
//! which cites the publisher's code line by line): the backbone is DFlash's — `fc` and
//! `hidden_norm` over the target's residuals after `target_layer_ids`, Qwen 3 layers with query and
//! key norms — but causal inside the block and within a one-sided window of `sliding_window`
//! positions, and with no convolutions. After every layer named by
//! `selected_prefix_feature_layers` (one-based) a **code bridge write** reads the row into a code of
//! `code_size`, gates a message of `rank` from the previous row's code and adds it back
//! (`early_read_weights` for every layer but the last, `read_weight` for the last; one
//! `feature_write_weights` a layer; `gate`, `predecessor_gate` and `prev` shared by every layer).
//! The head takes the target's `head_topk` largest logits of each proposal row and redoes the last
//! write with each candidate predecessor's exact code (`codebook`).
//!
//! **What is refused**: every option that would change that computation and that the publisher's own
//! loader refuses (`sglang_dspine/models/dspine.py:28-138,393-428` of `github.com/Tencent/DSpine`
//! at `0cc92d857a8f`), a terminal projection `out.weight` that is not all zero, a version scalar
//! that is not 1, and any tensor the drafter does not name. Nothing here is executed.

use crate::DFlashConfig;
use crate::dflash::{
    CONFIG_LIMITS, DFlashError, DFlashSource, config_error, expect_bool, expect_text, field, float,
    object, tensor_error, unsigned,
};
use crate::dflash2::Bf16Matrix;
use crate::json::{self, JsonBudget, JsonValue};
use crate::safetensors::SafetensorsDtype;

/// **A DSpine drafter's configuration**: the DFlash backbone it shares (`base`, no convolutions)
/// and its code bridge and head.
#[derive(Clone, Debug, PartialEq)]
pub struct DSpineConfig {
    /// The backbone. `conv_kernel` and `conv_group` are zero; `sliding_window` is twice the largest
    /// distance a query reaches (the [`DFlashConfig`] spelling), so `window - 1` times two.
    pub base: DFlashConfig,
    /// **The causal window**: a query at position `p` sees the keys at `p - window + 1 ..= p`, the
    /// block's own rows only up to its own (FlashAttention `window_left = window - 1`).
    pub window: u32,
    /// The width of a bridge code (`selected_prefix_code_bridge.code_size`).
    pub code_size: usize,
    /// The width of a bridge message (`selected_prefix_code_bridge.rank`).
    pub rank: usize,
    /// The bridge's epsilon (`selected_prefix_code_bridge.eps`), in the read's `u / (rms + eps)`
    /// and the code's `p / (‖p‖ + eps)`; the norms keep `rms_norm_eps`.
    pub bridge_epsilon: f32,
    /// **The drafter layers a bridge write follows**, zero-based and increasing; the last layer is
    /// always among them.
    pub bridge_layers: Vec<usize>,
    /// Candidates the head's serial refinement scores each proposal row over.
    pub head_top_k: usize,
}

fn usize_of(members: &[(String, JsonValue)], key: &str) -> Result<usize, DFlashError> {
    usize::try_from(unsigned(members, key)?)
        .map_err(|_| config_error(format!("{key} is too large")))
}

fn u32_of(members: &[(String, JsonValue)], key: &str) -> Result<u32, DFlashError> {
    u32::try_from(unsigned(members, key)?).map_err(|_| config_error(format!("{key} is past u32")))
}

/// Whether a member is absent or one of the values the reference reads as "off": `null`, `false`,
/// zero, an empty string or an empty array.
fn off(members: &[(String, JsonValue)], key: &str) -> bool {
    match json::member(members, key) {
        None | Some(JsonValue::Null | JsonValue::Bool(false)) => true,
        Some(JsonValue::Number(number)) => number.lexeme().parse::<f64>() == Ok(0.0),
        Some(JsonValue::Text(text)) => text.is_empty(),
        Some(JsonValue::Array(items)) => items.is_empty(),
        Some(JsonValue::Object(members)) => members.is_empty(),
        Some(JsonValue::Bool(true)) => false,
    }
}

fn refuse_unless_off(members: &[(String, JsonValue)], key: &str) -> Result<(), DFlashError> {
    if off(members, key) {
        Ok(())
    } else {
        Err(config_error(format!(
            "{key} is set; a DSpine drafter of this runtime has none"
        )))
    }
}

fn refine_width(value: &JsonValue, what: &str) -> Result<usize, DFlashError> {
    let members = object(value, what)?;
    usize_of(members, "head_topk")
}

/// **Reads a DSpine drafter's `config.json`** and holds it to the computation the module note
/// describes.
pub fn read_dspine_config(bytes: &[u8]) -> Result<DSpineConfig, DFlashError> {
    let mut budget = JsonBudget::new(CONFIG_LIMITS.values, 1 << 20, 1 << 16);
    let root = json::read_json(bytes, CONFIG_LIMITS, &mut budget)
        .map_err(|error| config_error(format!("{error:?}")))?;
    let root = object(&root, "the document")?;
    let architectures = field(root, "architectures")?
        .as_array()
        .ok_or_else(|| config_error("architectures is not an array"))?;
    if !matches!(architectures, [only] if only.as_text() == Some("DFlashDraftModel")) {
        return Err(config_error("architectures is not [\"DFlashDraftModel\"]"));
    }
    let draft = object(field(root, "dflash_config")?, "dflash_config")?;
    let Some(bridge) = json::member(draft, "selected_prefix_code_bridge") else {
        return Err(config_error(
            "dflash_config.selected_prefix_code_bridge is missing: not a DSpine drafter",
        ));
    };
    let bridge = object(bridge, "selected_prefix_code_bridge")?;
    expect_text(root, "model_type", "qwen3")?;
    expect_text(root, "hidden_act", "silu")?;
    expect_bool(root, "attention_bias", false)?;
    expect_bool(root, "is_causal", true)?;
    expect_bool(root, "tie_word_embeddings", false)?;
    expect_bool(root, "use_sliding_window", true)?;
    if json::member(root, "rope_scaling").is_some_and(|value| *value != JsonValue::Null) {
        return Err(config_error("rope_scaling is not supported"));
    }
    if let Some(factor) = json::member(root, "partial_rotary_factor")
        && *factor != JsonValue::Null
        && float(root, "partial_rotary_factor")? != 1.0
    {
        return Err(config_error("partial_rotary_factor must be 1"));
    }
    refuse_unless_off(root, "has_embed_tokens")?;
    let rope = object(field(root, "rope_parameters")?, "rope_parameters")?;
    expect_text(rope, "rope_type", "default")?;
    let rope_base = float(rope, "rope_theta")?;

    let layers = usize_of(root, "num_hidden_layers")?;
    let layer_types = field(root, "layer_types")?
        .as_array()
        .ok_or_else(|| config_error("layer_types is not an array"))?;
    if layers == 0
        || layer_types.len() != layers
        || layer_types
            .iter()
            .any(|kind| kind.as_text() != Some("sliding_attention"))
        || usize_of(root, "max_window_layers")? < layers
    {
        return Err(config_error(
            "every layer must be a sliding-window attention layer",
        ));
    }
    let window = u32_of(root, "sliding_window")?;

    // The draft's own switches (`dspine.py:83-99,393-428`).
    expect_bool(draft, "draft_block_causal", true)?;
    expect_bool(draft, "selected_prefix_terminal", false)?;
    expect_text(draft, "selected_prefix_feature_write_mode", "independent")?;
    expect_bool(draft, "selected_prefix_feature_writes", true)?;
    for key in [
        "selected_prefix_feature_reliability",
        "selected_prefix_feature_next_token_rows",
        "selected_prefix_terminal_residual_rank",
        "conv_kernel_size",
        "selector_rank",
        "selector_top_k",
        "projector_type",
        "attention_sink_bias",
        "attention_value_scale",
    ] {
        refuse_unless_off(draft, key)?;
    }
    if json::member(draft, "selected_prefix_decode_mode").is_some() {
        expect_text(draft, "selected_prefix_decode_mode", "serial")?;
    }
    let bridge_layers = field(draft, "selected_prefix_feature_layers")?
        .as_array()
        .ok_or_else(|| config_error("selected_prefix_feature_layers is not an array"))?
        .iter()
        .map(|value| {
            value
                .as_unsigned()
                .ok()
                .flatten()
                .and_then(|layer| usize::try_from(layer).ok())
                .filter(|layer| (1..=layers).contains(layer))
                .map(|layer| layer - 1)
                .ok_or_else(|| {
                    config_error("selected_prefix_feature_layers names a layer the draft lacks")
                })
        })
        .collect::<Result<Vec<usize>, _>>()?;
    if !bridge_layers.windows(2).all(|pair| pair[0] < pair[1])
        || bridge_layers.last() != Some(&(layers - 1))
    {
        return Err(config_error(
            "selected_prefix_feature_layers must increase and end with the last layer",
        ));
    }

    // The head's refinement width, stated once or twice and the same both times
    // (`dspine.py:28-73`).
    let mut widths = Vec::new();
    if let Some(second) = json::member(root, "code_bridge_second_pass") {
        let members = object(second, "code_bridge_second_pass")?;
        if members
            .iter()
            .any(|(key, _)| !matches!(key.as_str(), "mode" | "first_exact" | "head_topk"))
        {
            return Err(config_error("code_bridge_second_pass has an unknown key"));
        }
        expect_text(members, "mode", "serial_table")?;
        if usize_of(members, "first_exact")? != layers - 1 {
            return Err(config_error(
                "code_bridge_second_pass.first_exact must be the last layer",
            ));
        }
        widths.push(refine_width(second, "code_bridge_second_pass")?);
    }
    if let Some(refine) = json::member(draft, "selected_prefix_last_write_refine") {
        let members = object(refine, "selected_prefix_last_write_refine")?;
        if members
            .iter()
            .any(|(key, _)| !matches!(key.as_str(), "kind" | "version" | "head_topk" | "weight"))
        {
            return Err(config_error(
                "selected_prefix_last_write_refine has an unknown key",
            ));
        }
        expect_text(members, "kind", "exact_sender")?;
        if json::member(members, "version").is_some() && unsigned(members, "version")? != 1 {
            return Err(config_error(
                "selected_prefix_last_write_refine.version must be 1",
            ));
        }
        if json::member(members, "weight").is_some() && float(members, "weight")? < 0.0 {
            return Err(config_error(
                "selected_prefix_last_write_refine.weight is negative",
            ));
        }
        widths.push(refine_width(refine, "selected_prefix_last_write_refine")?);
    }
    let head_top_k = match widths.as_slice() {
        [] => {
            return Err(config_error(
                "the configuration names no refinement width (head_topk)",
            ));
        }
        [first, rest @ ..] if rest.iter().all(|width| width == first) => *first,
        _ => return Err(config_error("the two refinement widths disagree")),
    };
    if !head_top_k.is_power_of_two() || !(2..=64).contains(&head_top_k) {
        return Err(config_error("head_topk must be a power of two in [2, 64]"));
    }

    let code_size = usize_of(bridge, "code_size")?;
    let rank = usize_of(bridge, "rank")?;
    let bridge_epsilon = float(bridge, "eps")? as f32;
    // `kappa` is read by training alone (the MLX port parses it and nothing reads it).

    let num_target_layers = u32_of(root, "num_target_layers")?;
    let target_layer_ids = field(draft, "target_layer_ids")?
        .as_array()
        .ok_or_else(|| config_error("target_layer_ids is not an array"))?
        .iter()
        .map(|value| {
            value
                .as_unsigned()
                .ok()
                .flatten()
                .and_then(|id| u32::try_from(id).ok())
                .filter(|id| *id < num_target_layers)
                .ok_or_else(|| config_error("a target layer id is not a layer of the target"))
        })
        .collect::<Result<Vec<u32>, _>>()?;
    if target_layer_ids.is_empty() || !target_layer_ids.windows(2).all(|pair| pair[0] < pair[1]) {
        return Err(config_error(
            "target_layer_ids is empty or not strictly increasing",
        ));
    }
    let vocab_size = u32_of(root, "vocab_size")?;
    if json::member(root, "draft_vocab_size").is_some()
        && u32_of(root, "draft_vocab_size")? != vocab_size
    {
        return Err(config_error(
            "draft_vocab_size differs from vocab_size: a reduced draft vocabulary is not supported",
        ));
    }

    let head_dim = usize_of(root, "head_dim")?;
    let base = DFlashConfig {
        model_dim: usize_of(root, "hidden_size")?,
        hidden_dim: usize_of(root, "intermediate_size")?,
        // DSpine keeps the block at the top level, DFlash 2 inside `dflash_config`.
        block_size: usize_of(root, "block_size")?,
        mask_token_id: u32_of(draft, "mask_token_id")?,
        target_layer_ids,
        num_target_layers,
        vocab_size,
        layers,
        heads: usize_of(root, "num_attention_heads")?,
        kv_heads: usize_of(root, "num_key_value_heads")?,
        head_dim,
        rope_base,
        norm_epsilon: float(root, "rms_norm_eps")? as f32,
        attention_scale: (1.0 / (head_dim as f64).sqrt()) as f32,
        sliding_window: window.saturating_sub(1).saturating_mul(2),
        conv_kernel: 0,
        conv_group: 0,
        causal_windows: vec![None; layers],
        soft_cap: 0.0,
    };
    let config = DSpineConfig {
        base,
        window,
        code_size,
        rank,
        bridge_epsilon,
        bridge_layers,
        head_top_k,
    };
    let b = &config.base;
    let shaped = b.kv_heads > 0
        && b.heads.is_multiple_of(b.kv_heads)
        && b.head_dim.is_multiple_of(2)
        && b.block_size >= 2
        && b.mask_token_id < b.vocab_size
        && window > 1
        && b.rope_base > 0.0
        && b.norm_epsilon > 0.0
        && config.bridge_epsilon > 0.0
        && config.code_size > 0
        && config.rank > 0
        && config.head_top_k <= b.vocab_size as usize;
    if !shaped {
        return Err(config_error(
            "the shape is not one this runtime computes (grouped heads, block, window, bridge)",
        ));
    }
    Ok(config)
}

/// **One drafter layer's weights**, borrowed from the source; vectors widened exactly.
#[derive(Debug)]
pub struct DSpineLayerWeights<'a> {
    pub input_norm: Vec<f32>,
    pub post_attention_norm: Vec<f32>,
    pub query: Bf16Matrix<'a>,
    pub key: Bf16Matrix<'a>,
    pub value: Bf16Matrix<'a>,
    pub output: Bf16Matrix<'a>,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub gate: Bf16Matrix<'a>,
    pub up: Bf16Matrix<'a>,
    pub down: Bf16Matrix<'a>,
    /// The bridge read after this layer (`code_size × model_dim`), `None` for a layer no write
    /// follows.
    pub bridge_read: Option<Bf16Matrix<'a>>,
    /// The bridge write after this layer (`model_dim × rank`), with [`Self::bridge_read`].
    pub bridge_write: Option<Bf16Matrix<'a>>,
}

/// **A DSpine drafter's weights**, every tensor's dtype and shape checked and no tensor left over.
#[derive(Debug)]
pub struct DSpineWeights<'a> {
    /// `model_dim × (target layers · model_dim)`.
    pub context: Bf16Matrix<'a>,
    pub context_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<DSpineLayerWeights<'a>>,
    /// `vocabulary × code_size`: every token's unit-length code.
    pub codebook: Bf16Matrix<'a>,
    /// `G_q`, `rank × code_size`, and its bias.
    pub gate: Bf16Matrix<'a>,
    pub gate_bias: Vec<f32>,
    /// `G_p`, `rank × code_size`.
    pub predecessor_gate: Bf16Matrix<'a>,
    /// `A`, `rank × code_size`.
    pub prev: Bf16Matrix<'a>,
}

/// The version scalars the publisher's loader holds to 1 (`dspine.py:176-177,209-211,533-544`).
const VERSION_TENSORS: [&str; 4] = [
    "draft_block_causal_version",
    "last_write_refine_version",
    "selected_prefix_bridge.independent_write_version",
    "selected_prefix_bridge.terminal_disabled_version",
];

/// The terminal projection a terminal-disabled checkpoint carries as zeros (`dspine.py:205-208`).
const TERMINAL_PROJECTION: &str = "selected_prefix_bridge.out.weight";

impl<'a> DSpineWeights<'a> {
    /// **Every tensor `config` names**, checked; the four version scalars must be 1, the terminal
    /// projection all zero (either sign), and the file must hold nothing else.
    pub fn read(source: &DFlashSource<'a>, config: &DSpineConfig) -> Result<Self, DFlashError> {
        let b = &config.base;
        let d = b.model_dim;
        let (code, rank) = (config.code_size, config.rank);
        let query_width = b.heads * b.head_dim;
        let kv_width = b.kv_heads * b.head_dim;
        let early = config.bridge_layers.len() - 1;
        let mut named: Vec<String> = Vec::new();
        let mut matrix = |name: &str, rows: usize, columns: usize| {
            named.push(name.to_owned());
            source.bf16_matrix(name, rows, columns)
        };
        let context = matrix("fc.weight", d, b.target_layer_ids.len() * d)?;
        let codebook = matrix(
            "selected_prefix_bridge.codebook",
            b.vocab_size as usize,
            code,
        )?;
        let gate = matrix("selected_prefix_bridge.gate.weight", rank, code)?;
        let predecessor_gate =
            matrix("selected_prefix_bridge.predecessor_gate.weight", rank, code)?;
        let prev = matrix("selected_prefix_bridge.prev.weight", rank, code)?;
        let read_last = matrix("selected_prefix_bridge.read_weight", code, d)?;
        let terminal = matrix(TERMINAL_PROJECTION, code, rank)?;
        let mut layers = Vec::with_capacity(b.layers);
        for layer in 0..b.layers {
            let name = |part: &str| format!("layers.{layer}.{part}");
            layers.push(DSpineLayerWeights {
                input_norm: Vec::new(),
                post_attention_norm: Vec::new(),
                query: matrix(&name("self_attn.q_proj.weight"), query_width, d)?,
                key: matrix(&name("self_attn.k_proj.weight"), kv_width, d)?,
                value: matrix(&name("self_attn.v_proj.weight"), kv_width, d)?,
                output: matrix(&name("self_attn.o_proj.weight"), d, query_width)?,
                query_norm: Vec::new(),
                key_norm: Vec::new(),
                gate: matrix(&name("mlp.gate_proj.weight"), b.hidden_dim, d)?,
                up: matrix(&name("mlp.up_proj.weight"), b.hidden_dim, d)?,
                down: matrix(&name("mlp.down_proj.weight"), d, b.hidden_dim)?,
                bridge_read: None,
                bridge_write: None,
            });
        }
        let mut vector = |name: String, length: usize| {
            named.push(name.clone());
            source.bf16_tensor(&name, &[length as u64])
        };
        let context_norm = vector("hidden_norm.weight".to_owned(), d)?;
        let output_norm = vector("norm.weight".to_owned(), d)?;
        let gate_bias = vector("selected_prefix_bridge.gate.bias".to_owned(), rank)?;
        for (index, layer) in layers.iter_mut().enumerate() {
            layer.input_norm = vector(format!("layers.{index}.input_layernorm.weight"), d)?;
            layer.post_attention_norm =
                vector(format!("layers.{index}.post_attention_layernorm.weight"), d)?;
            layer.query_norm = vector(
                format!("layers.{index}.self_attn.q_norm.weight"),
                b.head_dim,
            )?;
            layer.key_norm = vector(
                format!("layers.{index}.self_attn.k_norm.weight"),
                b.head_dim,
            )?;
        }

        // The stacked bridge tensors: one read for every write but the last, one write a layer
        // (`dspine.py:149-166,221-226`).
        let early_name = "selected_prefix_bridge.early_read_weights";
        let early_bytes = source.tensor(
            early_name,
            SafetensorsDtype::Bf16,
            &[early as u64, code as u64, d as u64],
        )?;
        let write_name = "selected_prefix_bridge.feature_write_weights";
        let write_bytes = source.tensor(
            write_name,
            SafetensorsDtype::Bf16,
            &[b.layers as u64, d as u64, rank as u64],
        )?;
        named.push(early_name.to_owned());
        named.push(write_name.to_owned());
        let read_stride = code * d * 2;
        let write_stride = d * rank * 2;
        for (ordinal, layer) in config.bridge_layers.iter().enumerate() {
            let read = if ordinal == early {
                read_last
            } else {
                Bf16Matrix::borrowed(
                    code,
                    d,
                    &early_bytes[ordinal * read_stride..(ordinal + 1) * read_stride],
                )
            };
            layers[*layer].bridge_read = Some(read);
            layers[*layer].bridge_write = Some(Bf16Matrix::borrowed(
                d,
                rank,
                &write_bytes[layer * write_stride..(layer + 1) * write_stride],
            ));
        }

        if terminal
            .bytes()
            .as_chunks::<2>()
            .0
            .iter()
            .any(|word| u16::from_le_bytes(*word) & 0x7fff != 0)
        {
            return Err(tensor_error(
                TERMINAL_PROJECTION,
                "is not all zero: a terminal-corrected bridge is not supported",
            ));
        }
        for name in VERSION_TENSORS {
            let bytes = source.tensor(name, SafetensorsDtype::I64, &[])?;
            named.push(name.to_owned());
            let value = bytes
                .as_chunks::<8>()
                .0
                .first()
                .map(|word| i64::from_le_bytes(*word));
            if value != Some(1) {
                return Err(tensor_error(name, "is not version 1"));
            }
        }
        if let Some(extra) = source
            .document()
            .tensors()
            .iter()
            .find(|tensor| !named.contains(&tensor.name))
        {
            return Err(tensor_error(
                &extra.name,
                "is not a tensor of the DSpine drafter this runtime reads",
            ));
        }
        Ok(Self {
            context,
            context_norm,
            output_norm,
            layers,
            codebook,
            gate,
            gate_bias,
            predecessor_gate,
            prev,
        })
    }
}

#[cfg(test)]
mod dspine_tests {
    use super::*;

    /// One tensor of a test file: its name, dtype, shape and bytes.
    type Part = (String, &'static str, Vec<u64>, Vec<u8>);

    /// A configuration of the published file's form at a small shape.
    const CONFIG: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,
        "block_size":4,"code_bridge_second_pass":{"first_exact":1,"head_topk":4,"mode":"serial_table"},
        "dflash_config":{"context_fusion_checkpointing":true,"draft_block_causal":true,"mask_token_id":7,
        "selected_prefix_code_bridge":{"code_size":8,"eps":1e-06,"kappa":10.0,"rank":4},
        "selected_prefix_decode_mode":"serial","selected_prefix_feature_gt_training":true,
        "selected_prefix_feature_layers":[1,2],"selected_prefix_feature_write_mode":"independent",
        "selected_prefix_feature_writes":true,
        "selected_prefix_last_write_refine":{"head_topk":4,"kind":"exact_sender","version":1,"weight":1.0},
        "selected_prefix_terminal":false,"target_layer_ids":[0,2]},
        "draft_vocab_size":32,"dtype":"bfloat16","head_dim":4,"hidden_act":"silu","hidden_size":16,
        "intermediate_size":24,"is_causal":true,"layer_types":["sliding_attention","sliding_attention"],
        "max_window_layers":2,"model_type":"qwen3","num_attention_heads":4,"num_hidden_layers":2,
        "num_key_value_heads":2,"num_target_layers":4,"rms_norm_eps":1e-06,
        "rope_parameters":{"rope_theta":10000000,"rope_type":"default"},"rope_scaling":null,
        "sliding_window":64,"tie_word_embeddings":false,"use_sliding_window":true,"vocab_size":32}"#;

    fn file(parts: &[Part]) -> Vec<u8> {
        let mut header = String::from("{");
        let mut offset = 0_usize;
        for (index, (tensor, dtype, shape, bytes)) in parts.iter().enumerate() {
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            if index > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "\"{tensor}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                shape.join(","),
                offset + bytes.len()
            ));
            offset += bytes.len();
        }
        header.push('}');
        while (8 + header.len()) % 8 != 0 {
            header.push(' ');
        }
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend_from_slice(header.as_bytes());
        for (_, _, _, bytes) in parts {
            out.extend_from_slice(bytes);
        }
        out
    }

    /// BF16 bytes of `count` small distinct values (`k / 64` for a counter `k`).
    fn bf16(count: usize, seed: usize) -> Vec<u8> {
        (0..count)
            .flat_map(|at| {
                let value = (((at * 7 + seed) % 61) as f32 - 30.0) / 64.0;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect()
    }

    /// Every tensor of [`CONFIG`]'s drafter, by name, BF16 unless named otherwise.
    fn parts() -> Vec<Part> {
        let mut parts = Vec::new();
        let mut put = |name: String, shape: Vec<u64>| {
            let count = shape.iter().product::<u64>() as usize;
            let seed = parts.len();
            parts.push((name, "BF16", shape, bf16(count, seed)));
        };
        put("fc.weight".into(), vec![16, 32]);
        put("hidden_norm.weight".into(), vec![16]);
        put("norm.weight".into(), vec![16]);
        for layer in 0..2 {
            let name = |part: &str| format!("layers.{layer}.{part}");
            put(name("input_layernorm.weight"), vec![16]);
            put(name("post_attention_layernorm.weight"), vec![16]);
            put(name("self_attn.q_proj.weight"), vec![16, 16]);
            put(name("self_attn.k_proj.weight"), vec![8, 16]);
            put(name("self_attn.v_proj.weight"), vec![8, 16]);
            put(name("self_attn.o_proj.weight"), vec![16, 16]);
            put(name("self_attn.q_norm.weight"), vec![4]);
            put(name("self_attn.k_norm.weight"), vec![4]);
            put(name("mlp.gate_proj.weight"), vec![24, 16]);
            put(name("mlp.up_proj.weight"), vec![24, 16]);
            put(name("mlp.down_proj.weight"), vec![16, 24]);
        }
        put("selected_prefix_bridge.codebook".into(), vec![32, 8]);
        put(
            "selected_prefix_bridge.early_read_weights".into(),
            vec![1, 8, 16],
        );
        put("selected_prefix_bridge.read_weight".into(), vec![8, 16]);
        put(
            "selected_prefix_bridge.feature_write_weights".into(),
            vec![2, 16, 4],
        );
        put("selected_prefix_bridge.gate.weight".into(), vec![4, 8]);
        put("selected_prefix_bridge.gate.bias".into(), vec![4]);
        put(
            "selected_prefix_bridge.predecessor_gate.weight".into(),
            vec![4, 8],
        );
        put("selected_prefix_bridge.prev.weight".into(), vec![4, 8]);
        parts.push((TERMINAL_PROJECTION.into(), "BF16", vec![8, 4], vec![0; 64]));
        for name in VERSION_TENSORS {
            parts.push((name.into(), "I64", vec![], 1_i64.to_le_bytes().to_vec()));
        }
        parts
    }

    /// **The published form reads**, and each layer's bridge matrices are the stacked tensors'
    /// slices: the early reads for every write but the last, the last write's read `read_weight`.
    #[test]
    fn a_dspine_drafter_reads_with_its_bridge_cut_by_layer() {
        let config = read_dspine_config(CONFIG.as_bytes()).expect("supported");
        assert_eq!(config.base.block_size, 4);
        assert_eq!(config.window, 64);
        assert_eq!(config.base.sliding_window, 2 * 63);
        assert_eq!(
            (config.code_size, config.rank, config.head_top_k),
            (8, 4, 4)
        );
        assert_eq!(config.bridge_layers, [0, 1]);
        assert_eq!((config.base.conv_kernel, config.base.conv_group), (0, 0));
        let parts = parts();
        let bytes = file(&parts);
        let source = DFlashSource::read(&bytes).expect("a container");
        let weights = DSpineWeights::read(&source, &config).expect("read");
        let early = &parts
            .iter()
            .find(|part| part.0 == "selected_prefix_bridge.early_read_weights")
            .expect("early")
            .3;
        let last = &parts
            .iter()
            .find(|part| part.0 == "selected_prefix_bridge.read_weight")
            .expect("read")
            .3;
        let writes = &parts
            .iter()
            .find(|part| part.0 == "selected_prefix_bridge.feature_write_weights")
            .expect("write")
            .3;
        let read = |layer: usize| weights.layers[layer].bridge_read.expect("a read").bytes();
        let write = |layer: usize| weights.layers[layer].bridge_write.expect("a write").bytes();
        assert_eq!(read(0), &early[..]);
        assert_eq!(read(1), &last[..]);
        assert_eq!(write(0), &writes[..128]);
        assert_eq!(write(1), &writes[128..]);
        assert_eq!(weights.gate_bias.len(), 4);
    }

    /// **The tensors are held to the drafter**: a nonzero terminal projection, a version that is
    /// not 1, a tensor of another shape, a missing tensor and a tensor the drafter does not name
    /// are each refused by name.
    #[test]
    fn a_dspine_file_that_is_not_the_drafter_is_refused() {
        let config = read_dspine_config(CONFIG.as_bytes()).expect("supported");
        let refused = |change: &dyn Fn(&mut Vec<Part>)| {
            let mut parts = parts();
            change(&mut parts);
            let bytes = file(&parts);
            let source = DFlashSource::read(&bytes).expect("a container");
            DSpineWeights::read(&source, &config)
                .expect_err("refused")
                .to_string()
        };
        let reason = refused(&|parts| {
            let terminal = parts
                .iter_mut()
                .find(|part| part.0 == TERMINAL_PROJECTION)
                .expect("terminal");
            terminal.3[10] = 0x3f;
        });
        assert!(reason.contains("not all zero"), "{reason}");
        // A negative zero is still zero.
        let mut parts = parts();
        parts
            .iter_mut()
            .find(|part| part.0 == TERMINAL_PROJECTION)
            .expect("terminal")
            .3[1] = 0x80;
        let bytes = file(&parts);
        let source = DFlashSource::read(&bytes).expect("a container");
        assert!(DSpineWeights::read(&source, &config).is_ok());
        let reason = refused(&|parts| {
            parts
                .iter_mut()
                .find(|part| part.0 == VERSION_TENSORS[2])
                .expect("version")
                .3 = 2_i64.to_le_bytes().to_vec();
        });
        assert!(reason.contains("version 1"), "{reason}");
        let reason = refused(&|parts| {
            let fc = parts
                .iter_mut()
                .find(|part| part.0 == "fc.weight")
                .expect("fc");
            fc.2 = vec![32, 16];
        });
        assert!(reason.contains("fc.weight"), "{reason}");
        let reason = refused(&|parts| parts.retain(|part| part.0 != "norm.weight"));
        assert!(
            reason.contains("norm.weight is missing") || reason.contains("missing"),
            "{reason}"
        );
        let reason = refused(&|parts| {
            parts.push(("embed_proj.weight".into(), "BF16", vec![2], vec![0; 4]));
        });
        assert!(reason.contains("embed_proj.weight"), "{reason}");
    }

    /// **The configuration is held to the computation**: every switch the publisher's loader
    /// refuses is refused here too.
    #[test]
    fn a_dspine_option_the_runtime_does_not_compute_is_refused() {
        assert!(read_dspine_config(CONFIG.as_bytes()).is_ok());
        for (from, to) in [
            ("\"is_causal\":true", "\"is_causal\":false"),
            (
                "\"draft_block_causal\":true",
                "\"draft_block_causal\":false",
            ),
            (
                "\"selected_prefix_terminal\":false",
                "\"selected_prefix_terminal\":true",
            ),
            (
                "\"selected_prefix_feature_write_mode\":\"independent\"",
                "\"selected_prefix_feature_write_mode\":\"shared\"",
            ),
            (
                "\"selected_prefix_feature_writes\":true",
                "\"selected_prefix_feature_writes\":false",
            ),
            ("\"first_exact\":1", "\"first_exact\":0"),
            ("\"mode\":\"serial_table\"", "\"mode\":\"tree\""),
            ("\"head_topk\":4,\"kind\"", "\"head_topk\":8,\"kind\""),
            ("\"head_topk\":4,\"mode\"", "\"head_topk\":3,\"mode\""),
            ("\"kind\":\"exact_sender\"", "\"kind\":\"predicted\""),
            ("\"version\":1,", "\"version\":2,"),
            ("\"weight\":1.0", "\"weight\":-1.0"),
            (
                "\"selected_prefix_feature_layers\":[1,2]",
                "\"selected_prefix_feature_layers\":[1]",
            ),
            (
                "\"selected_prefix_feature_layers\":[1,2]",
                "\"selected_prefix_feature_layers\":[2,3]",
            ),
            ("\"draft_vocab_size\":32", "\"draft_vocab_size\":16"),
            (
                "\"selected_prefix_terminal\":false,",
                "\"selected_prefix_terminal\":false,\"conv_kernel_size\":2,",
            ),
            (
                "\"selected_prefix_terminal\":false,",
                "\"selected_prefix_terminal\":false,\"selected_prefix_terminal_residual_rank\":8,",
            ),
            (
                "\"selected_prefix_terminal\":false,",
                "\"selected_prefix_terminal\":false,\"selected_prefix_feature_next_token_rows\":true,",
            ),
            (
                "\"rope_scaling\":null",
                "\"rope_scaling\":{\"type\":\"yarn\"}",
            ),
            (
                "\"use_sliding_window\":true",
                "\"use_sliding_window\":false",
            ),
            (
                "\"sliding_attention\",\"sliding_attention\"",
                "\"full_attention\",\"sliding_attention\"",
            ),
            ("\"DFlashDraftModel\"", "\"DFlash2DraftModel\""),
            (
                "\"selected_prefix_code_bridge\"",
                "\"selected_prefix_code_bridges\"",
            ),
        ] {
            assert!(CONFIG.contains(from), "{from}");
            let changed = CONFIG.replace(from, to);
            assert!(
                read_dspine_config(changed.as_bytes()).is_err(),
                "{to} was admitted"
            );
        }
    }

    /// **The published Qwen 3.8 27B drafter** (`tencent/Qwen3.8-27B-DSpine-b16` at
    /// `ea909c0f5fab`), fetched into the drafter cache of the card machine: its configuration is the
    /// shape the design note states and its 71 tensors read.
    #[test]
    #[ignore = "reads the 4 GB published drafter from the card machine's drafter cache"]
    fn the_published_qwen38_drafter_reads() {
        let directory = std::path::Path::new(tenta_test_models::path(
            "drafter-cache/tencent-qwen3.8-27b-dspine-b16",
        ));
        let config =
            read_dspine_config(&std::fs::read(directory.join("config.json")).expect("config"))
                .expect("supported");
        assert_eq!(config.base.block_size, 16);
        assert_eq!(config.base.target_layer_ids, [1, 16, 31, 46, 61]);
        assert_eq!(config.window, 8192);
        assert_eq!(
            (config.code_size, config.rank, config.head_top_k),
            (1024, 512, 16)
        );
        assert_eq!(config.bridge_layers, [0, 1, 2, 3, 4]);
        assert_eq!(config.base.mask_token_id, 248_070);
        assert_eq!(config.base.rope_base, 1.0e7);
        let bytes = std::fs::read(directory.join("model.safetensors")).expect("weights");
        let source = DFlashSource::read(&bytes).expect("a container");
        assert_eq!(source.document().tensors().len(), 71);
        let weights = DSpineWeights::read(&source, &config).expect("read");
        assert_eq!(weights.codebook.rows(), 248_320);
        assert_eq!(weights.layers.len(), 5);
    }
}
