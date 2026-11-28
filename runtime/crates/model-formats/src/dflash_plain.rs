// =============================================================================
// File: dflash_plain.rs
// Description: Reads a DFlash drafter as the DFlash project publishes it for a dense target (the SpeakLeash Bielik drafters, TF-P02-104): a `DFlashDraftModel` `config.json` of `model_type` `qwen3` and one BF16 safetensors file with no convolutions and no candidate selector.
// Example: let config = read_plain_dflash_config(&config_bytes)?;
//          let weights = PlainDFlashWeights::read(&DFlashSource::read(&bytes)?, &config)?;
// =============================================================================

//! **What the file means** (`z-lab/dflash`, `dflash/model.py`): `fc` and `hidden_norm` fuse the
//! target's residuals after `target_layer_ids`; each Qwen 3 layer (query and key norms) projects the
//! block's rows into queries and the fused context and the block's rows into keys and values with the
//! same matrices, attends non-causally over all of them, and a final norm precedes the **target's**
//! head. There are no convolutions and no selector: the proposals are the argmax of each block row.
//!
//! **What is refused**: a configuration that is not the above (a DSpine bridge, a DFlash 2
//! convolution or selector, sliding-window layers, biases, a rotary scaling) and any tensor the
//! drafter does not name. Nothing here is executed.

use crate::DFlashConfig;
use crate::dflash::{
    CONFIG_LIMITS, DFlashError, DFlashSource, config_error, expect_bool, expect_text, field, float,
    object, tensor_error, unsigned,
};
use crate::dflash2::Bf16Matrix;
use crate::json::{self, JsonBudget, JsonValue};

fn usize_of(members: &[(String, JsonValue)], key: &str) -> Result<usize, DFlashError> {
    usize::try_from(unsigned(members, key)?)
        .map_err(|_| config_error(format!("{key} is too large")))
}

fn u32_of(members: &[(String, JsonValue)], key: &str) -> Result<u32, DFlashError> {
    u32::try_from(unsigned(members, key)?).map_err(|_| config_error(format!("{key} is past u32")))
}

/// Whether a member is absent or null.
fn unset(members: &[(String, JsonValue)], key: &str) -> bool {
    matches!(json::member(members, key), None | Some(JsonValue::Null))
}

/// **Reads a published DFlash drafter's `config.json`** (convolution-free, selector-free) and holds
/// it to the computation the module note describes. The answer's `conv_kernel` and `conv_group` are
/// zero; its `sliding_window` is twice `max_position_embeddings` (the attention reaches the whole
/// context, which the [`DFlashConfig`] spelling states as a distance of half of it).
pub fn read_plain_dflash_config(bytes: &[u8]) -> Result<DFlashConfig, DFlashError> {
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
    for key in [
        "selected_prefix_code_bridge",
        "conv_kernel_size",
        "conv_group_size",
        "selector_rank",
        "selector_top_k",
    ] {
        if !unset(draft, key) || !unset(root, key) {
            return Err(config_error(format!(
                "{key} is set: not a published DFlash drafter of this reader"
            )));
        }
    }
    expect_text(root, "model_type", "qwen3")?;
    expect_text(root, "hidden_act", "silu")?;
    expect_bool(root, "attention_bias", false)?;
    expect_bool(root, "tie_word_embeddings", false)?;
    if json::member(root, "use_sliding_window").is_some() {
        expect_bool(root, "use_sliding_window", false)?;
    }
    if !unset(root, "sliding_window") || !unset(root, "rope_scaling") {
        return Err(config_error(
            "a sliding window or a rope scaling is not supported",
        ));
    }
    if json::member(root, "mlp_bias").is_some() {
        expect_bool(root, "mlp_bias", false)?;
    }
    let layers = usize_of(root, "num_hidden_layers")?;
    if let Some(types) = json::member(root, "layer_types") {
        let types = types
            .as_array()
            .ok_or_else(|| config_error("layer_types is not an array"))?;
        if types.len() != layers
            || types
                .iter()
                .any(|kind| kind.as_text() != Some("full_attention"))
        {
            return Err(config_error("every layer must be a full attention layer"));
        }
    }
    let rope_base = float(root, "rope_theta")?;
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
    let head_dim = usize_of(root, "head_dim")?;
    let reach = u32_of(root, "max_position_embeddings")?;
    let config = DFlashConfig {
        model_dim: usize_of(root, "hidden_size")?,
        hidden_dim: usize_of(root, "intermediate_size")?,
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
        sliding_window: reach.saturating_mul(2),
        conv_kernel: 0,
        conv_group: 0,
    };
    let shaped = layers > 0
        && config.kv_heads > 0
        && config.heads.is_multiple_of(config.kv_heads)
        && head_dim.is_multiple_of(2)
        && config.block_size >= 2
        && config.mask_token_id < vocab_size
        && config.rope_base > 0.0
        && config.norm_epsilon > 0.0
        && reach > 0;
    if !shaped {
        return Err(config_error(
            "the shape is not one this runtime computes (grouped heads, block, reach)",
        ));
    }
    Ok(config)
}

/// **One drafter layer's weights**, borrowed from the source; vectors widened exactly.
#[derive(Debug)]
pub struct PlainDFlashLayerWeights<'a> {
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
}

/// **A published DFlash drafter's weights**, every tensor's dtype and shape checked and no tensor
/// left over.
#[derive(Debug)]
pub struct PlainDFlashWeights<'a> {
    /// `model_dim × (target layers · model_dim)`.
    pub context: Bf16Matrix<'a>,
    pub context_norm: Vec<f32>,
    pub output_norm: Vec<f32>,
    pub layers: Vec<PlainDFlashLayerWeights<'a>>,
}

impl<'a> PlainDFlashWeights<'a> {
    /// **Every tensor `config` names**, checked; the file must hold nothing else.
    pub fn read(source: &DFlashSource<'a>, config: &DFlashConfig) -> Result<Self, DFlashError> {
        let d = config.model_dim;
        let query_width = config.heads * config.head_dim;
        let kv_width = config.kv_heads * config.head_dim;
        let mut named: Vec<String> = Vec::new();
        let mut matrix = |name: &str, rows: usize, columns: usize| {
            named.push(name.to_owned());
            source.bf16_matrix(name, rows, columns)
        };
        let context = matrix("fc.weight", d, config.target_layer_ids.len() * d)?;
        let mut layers = Vec::with_capacity(config.layers);
        for layer in 0..config.layers {
            let name = |part: &str| format!("layers.{layer}.{part}");
            layers.push(PlainDFlashLayerWeights {
                input_norm: Vec::new(),
                post_attention_norm: Vec::new(),
                query: matrix(&name("self_attn.q_proj.weight"), query_width, d)?,
                key: matrix(&name("self_attn.k_proj.weight"), kv_width, d)?,
                value: matrix(&name("self_attn.v_proj.weight"), kv_width, d)?,
                output: matrix(&name("self_attn.o_proj.weight"), d, query_width)?,
                query_norm: Vec::new(),
                key_norm: Vec::new(),
                gate: matrix(&name("mlp.gate_proj.weight"), config.hidden_dim, d)?,
                up: matrix(&name("mlp.up_proj.weight"), config.hidden_dim, d)?,
                down: matrix(&name("mlp.down_proj.weight"), d, config.hidden_dim)?,
            });
        }
        let mut vector = |name: String, length: usize| {
            named.push(name.clone());
            source.bf16_tensor(&name, &[length as u64])
        };
        let context_norm = vector("hidden_norm.weight".to_owned(), d)?;
        let output_norm = vector("norm.weight".to_owned(), d)?;
        for (index, layer) in layers.iter_mut().enumerate() {
            layer.input_norm = vector(format!("layers.{index}.input_layernorm.weight"), d)?;
            layer.post_attention_norm =
                vector(format!("layers.{index}.post_attention_layernorm.weight"), d)?;
            layer.query_norm = vector(
                format!("layers.{index}.self_attn.q_norm.weight"),
                config.head_dim,
            )?;
            layer.key_norm = vector(
                format!("layers.{index}.self_attn.k_norm.weight"),
                config.head_dim,
            )?;
        }
        if let Some(extra) = source
            .document()
            .tensors()
            .iter()
            .find(|tensor| !named.contains(&tensor.name))
        {
            return Err(tensor_error(
                &extra.name,
                "is not a tensor of the DFlash drafter this runtime reads",
            ));
        }
        Ok(Self {
            context,
            context_norm,
            output_norm,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The 7B drafter's `config.json`, as published (resolved 2026-11-10).
    const BIELIK_7B: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,
        "attention_dropout":0.0,"block_size":16,"dflash_config":{"mask_token_id":32127,
        "target_layer_ids":[1,10,19,28,37]},"dtype":"bfloat16","head_dim":128,"hidden_act":"silu",
        "hidden_size":4096,"initializer_range":0.02,"intermediate_size":11264,
        "layer_types":["full_attention","full_attention","full_attention","full_attention","full_attention"],
        "max_position_embeddings":32768,"max_window_layers":28,"mlp_bias":false,"model_type":"qwen3",
        "num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"num_target_layers":40,
        "rms_norm_eps":1e-05,"rope_scaling":null,"rope_theta":1000000,"sliding_window":null,
        "tie_word_embeddings":false,"transformers_version":"4.57.5","use_cache":true,
        "use_sliding_window":false,"vocab_size":32128}"#;

    #[test]
    fn the_published_bielik_7b_configuration_reads() {
        let config = read_plain_dflash_config(BIELIK_7B.as_bytes()).unwrap();
        assert_eq!(config.model_dim, 4096);
        assert_eq!(config.hidden_dim, 11264);
        assert_eq!(config.block_size, 16);
        assert_eq!(config.mask_token_id, 32127);
        assert_eq!(config.target_layer_ids, [1, 10, 19, 28, 37]);
        assert_eq!(
            (config.heads, config.kv_heads, config.head_dim),
            (32, 8, 128)
        );
        assert_eq!((config.conv_kernel, config.conv_group), (0, 0));
        assert_eq!(config.vocab_size, 32128);
    }

    #[test]
    fn a_dspine_a_selector_or_a_sliding_window_is_refused_by_name() {
        for (from, to) in [
            (
                "\"mask_token_id\"",
                "\"selected_prefix_code_bridge\":{},\"mask_token_id\"",
            ),
            (
                "\"dflash_config\":{",
                "\"dflash_config\":{\"selector_rank\":8,",
            ),
            ("\"sliding_window\":null", "\"sliding_window\":4096"),
            (
                "\"full_attention\",\"full_attention\",\"full_attention\",\"full_attention\",\"full_attention\"",
                "\"sliding_attention\",\"full_attention\",\"full_attention\",\"full_attention\",\"full_attention\"",
            ),
            ("\"DFlashDraftModel\"", "\"DFlash2DraftModel\""),
        ] {
            let text = BIELIK_7B.replacen(from, to, 1);
            assert!(
                read_plain_dflash_config(text.as_bytes()).is_err(),
                "{to} must be refused"
            );
        }
    }
}
