// =============================================================================
// File: dflash_plain.rs
// Description: Reads a DFlash drafter as the DFlash project publishes it for a dense target (the SpeakLeash Bielik drafters, TF-P02-104; z-lab's Gemma 4 31B drafter, whose layers name their own causal windows): a `DFlashDraftModel` `config.json` of `model_type` `qwen3` and one BF16 safetensors file with no convolutions and no candidate selector.
// Example: let config = read_plain_dflash_config(&config_bytes)?;
//          let weights = PlainDFlashWeights::read(&DFlashSource::read(&bytes)?, &config)?;
// =============================================================================

//! **What the file means** (`z-lab/dflash`, `dflash/model.py`): `fc` and `hidden_norm` fuse the
//! target's residuals after `target_layer_ids` (the target's hidden state `layer_id + 1`, the output of
//! that decoder layer); each Qwen 3 layer (query and key norms) projects the block's rows into queries
//! and the fused context and the block's rows into keys and values with the same matrices, attends over
//! all of them, and a final norm precedes the **target's** head (its soft cap, where the drafter's
//! configuration names one, changes no greedy proposal). There are no convolutions and no selector: the
//! proposals are the argmax of each block row. The block's rows are the target's raw embedding rows (an
//! `input_embedding_scale` the publisher's code reads, absent here, is refused by name).
//!
//! **The layers' attention** follows `layer_types`: a `full_attention` layer attends non-causally over
//! the whole context and the block; a `sliding_attention` layer (z-lab's Gemma 4 31B drafter, four of
//! its five) attends causally under `sliding_window` ([`DFlashConfig::causal_windows`]).
//!
//! **What is refused**: a configuration that is not the above (a DSpine bridge, a DFlash 2
//! convolution or selector, an explicit `is_causal`, biases, a rotary scaling) and any tensor the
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

/// A member that must be a boolean, either value.
fn expect_bool_any(members: &[(String, JsonValue)], key: &str) -> Result<(), DFlashError> {
    match json::member(members, key) {
        Some(JsonValue::Bool(_)) => Ok(()),
        _ => Err(config_error(format!("{key} is not a boolean"))),
    }
}

/// Whether a member is absent or null.
/// **The rotary base**: `rope_theta` at the root (the 31B drafter's `transformers` 5.6), or `rope_parameters` holding only
/// a `default` type and its `rope_theta` (the 12B drafter's `transformers` 5.10); both at once must name one base, and
/// any other rotary type or parameter is refused.
fn rope_base(root: &[(String, JsonValue)]) -> Result<f64, DFlashError> {
    let nested = match json::member(root, "rope_parameters") {
        None | Some(JsonValue::Null) => None,
        Some(value) => {
            let parameters = object(value, "rope_parameters")?;
            if let Some((key, _)) = parameters
                .iter()
                .find(|(key, _)| key != "rope_theta" && key != "rope_type")
            {
                return Err(config_error(format!(
                    "rope_parameters names {key}: a rope scaling is not supported"
                )));
            }
            expect_text(parameters, "rope_type", "default")?;
            Some(float(parameters, "rope_theta")?)
        }
    };
    match (unset(root, "rope_theta"), nested) {
        (true, Some(base)) => Ok(base),
        (true, None) => Err(config_error(
            "no rope_theta at the root or in rope_parameters",
        )),
        (false, None) => float(root, "rope_theta"),
        (false, Some(base)) => {
            let root_base = float(root, "rope_theta")?;
            if root_base.to_bits() == base.to_bits() {
                Ok(base)
            } else {
                Err(config_error(
                    "rope_theta and rope_parameters name two bases",
                ))
            }
        }
    }
}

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
    // The drafter holds no embedding and no head of its own (it reads the target's), so a tied
    // or untied flag of its configuration names nothing it computes.
    if !unset(root, "tie_word_embeddings") {
        expect_bool_any(root, "tie_word_embeddings")?;
    }
    if !unset(root, "rope_scaling") {
        return Err(config_error("a rope scaling is not supported"));
    }
    for key in ["is_causal", "input_embedding_scale"] {
        if !unset(draft, key) || !unset(root, key) {
            return Err(config_error(format!(
                "{key} is set: not a published DFlash drafter of this reader"
            )));
        }
    }
    if json::member(root, "mlp_bias").is_some() {
        expect_bool(root, "mlp_bias", false)?;
    }
    let layers = usize_of(root, "num_hidden_layers")?;
    let sliding: Vec<bool> = match json::member(root, "layer_types") {
        None => vec![false; layers],
        Some(types) => {
            let types = types
                .as_array()
                .ok_or_else(|| config_error("layer_types is not an array"))?;
            if types.len() != layers {
                return Err(config_error("layer_types does not name every layer"));
            }
            types
                .iter()
                .map(|kind| match kind.as_text() {
                    Some("full_attention") => Ok(false),
                    Some("sliding_attention") => Ok(true),
                    _ => Err(config_error(
                        "a layer type is neither full_attention nor sliding_attention",
                    )),
                })
                .collect::<Result<_, _>>()?
        }
    };
    let window = if sliding.iter().any(|layer| *layer) {
        expect_bool(root, "use_sliding_window", true)?;
        let window = u32_of(root, "sliding_window")?;
        if window == 0 {
            return Err(config_error("sliding_window is zero"));
        }
        Some(window)
    } else {
        if json::member(root, "use_sliding_window").is_some() {
            expect_bool(root, "use_sliding_window", false)?;
        }
        if !unset(root, "sliding_window") {
            return Err(config_error(
                "a sliding window with no sliding_attention layer is not supported",
            ));
        }
        None
    };
    let causal_windows = sliding
        .iter()
        .map(|layer| if *layer { window } else { None })
        .collect();
    let soft_cap = if unset(root, "final_logit_softcapping") {
        0.0
    } else {
        let cap = float(root, "final_logit_softcapping")?;
        if cap <= 0.0 {
            return Err(config_error("final_logit_softcapping is not positive"));
        }
        cap as f32
    };
    let rope_base = rope_base(root)?;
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
        causal_windows,
        soft_cap,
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

    /// z-lab's Gemma 4 31B drafter's `config.json`, as published (`z-lab/gemma-4-31B-it-DFlash` at
    /// `eabd648301ce28583cc14757912e5e0f84e152e1`, resolved 2026-12-07).
    const ZLAB_GEMMA4_31B: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,
        "attention_dropout":0.0,"block_size":16,"bos_token_id":2,"dflash_config":{"mask_token_id":4,
        "target_layer_ids":[1,12,23,35,46,57]},"dtype":"bfloat16","eos_token_id":1,
        "final_logit_softcapping":30.0,"head_dim":128,"hidden_act":"silu","hidden_size":5376,
        "initializer_range":0.02,"intermediate_size":10752,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        "max_position_embeddings":262144,"max_window_layers":5,"model_type":"qwen3",
        "num_attention_heads":64,"num_hidden_layers":5,"num_key_value_heads":8,"num_target_layers":60,
        "pad_token_id":0,"rms_norm_eps":1e-06,"sliding_window":2048,"tie_word_embeddings":true,
        "transformers_version":"5.6.0","use_cache":true,"use_sliding_window":true,"vocab_size":262144,
        "rope_theta":1000000,"rope_scaling":null}"#;

    #[test]
    fn the_published_gemma4_31b_configuration_reads_with_its_causal_windows() {
        let config = read_plain_dflash_config(ZLAB_GEMMA4_31B.as_bytes()).unwrap();
        assert_eq!(
            (config.model_dim, config.hidden_dim, config.block_size),
            (5376, 10752, 16)
        );
        assert_eq!(config.mask_token_id, 4);
        assert_eq!(config.target_layer_ids, [1, 12, 23, 35, 46, 57]);
        assert_eq!(config.num_target_layers, 60);
        assert_eq!(
            (config.heads, config.kv_heads, config.head_dim),
            (64, 8, 128)
        );
        assert_eq!(
            config.causal_windows,
            [Some(2048), Some(2048), Some(2048), Some(2048), None]
        );
        assert!(config.has_causal_windows());
        assert_eq!(config.soft_cap, 30.0);
        assert_eq!(config.vocab_size, 262_144);
        // the full layer reaches the whole context
        assert_eq!(config.sliding_window, 2 * 262_144);
        let bielik = read_plain_dflash_config(BIELIK_7B.as_bytes()).unwrap();
        assert!(!bielik.has_causal_windows());
        assert_eq!(bielik.soft_cap, 0.0);
    }

    /// z-lab's Gemma 4 12B drafter's `config.json`, as published (`z-lab/gemma4-12B-it-DFlash` at
    /// `541d351de6dc9cd698fc348612bd5cdf03c636d0`, resolved 2026-12-16): the 31B's form at the 12B's widths, its rotary
    /// base in `rope_parameters`.
    const ZLAB_GEMMA4_12B: &str = r#"{"architectures":["DFlashDraftModel"],"attention_bias":false,
        "attention_dropout":0.0,"block_size":16,"bos_token_id":2,"dflash_config":{"mask_token_id":4,
        "target_layer_ids":[1,10,19,27,36,45]},"dtype":"bfloat16","eos_token_id":1,
        "final_logit_softcapping":30.0,"head_dim":128,"hidden_act":"silu","hidden_size":3840,
        "initializer_range":0.02,"intermediate_size":7680,
        "layer_types":["sliding_attention","sliding_attention","sliding_attention","sliding_attention","full_attention"],
        "max_position_embeddings":262144,"max_window_layers":5,"model_type":"qwen3",
        "num_attention_heads":32,"num_hidden_layers":5,"num_key_value_heads":8,"num_target_layers":48,
        "pad_token_id":0,"rms_norm_eps":1e-06,"rope_parameters":{"rope_theta":1000000,"rope_type":"default"},
        "sliding_window":2048,"tie_word_embeddings":true,"transformers_version":"5.10.2","use_cache":true,
        "use_sliding_window":true,"vocab_size":262144}"#;

    /// **The 12B drafter reads with its rotary base in `rope_parameters`**, the 31B's form at its own widths; a scaled
    /// rotary type, a parameter past the base, two disagreeing bases or none at all is refused.
    ///
    /// **Mutation.** Read the base from the root alone, take any `rope_type`, or prefer one of two bases: an assertion
    /// fails.
    #[test]
    fn the_published_gemma4_12b_configuration_reads_its_nested_rotary_base() {
        let config = read_plain_dflash_config(ZLAB_GEMMA4_12B.as_bytes()).unwrap();
        assert_eq!(
            (config.model_dim, config.hidden_dim, config.block_size),
            (3840, 7680, 16)
        );
        assert_eq!(config.target_layer_ids, [1, 10, 19, 27, 36, 45]);
        assert_eq!(config.num_target_layers, 48);
        assert_eq!(
            (config.heads, config.kv_heads, config.head_dim),
            (32, 8, 128)
        );
        assert_eq!(
            config.causal_windows,
            [Some(2048), Some(2048), Some(2048), Some(2048), None]
        );
        assert_eq!(config.rope_base, 1_000_000.0);
        assert_eq!(config.soft_cap, 30.0);
        let nested = "\"rope_parameters\":{\"rope_theta\":1000000,\"rope_type\":\"default\"}";
        assert!(ZLAB_GEMMA4_12B.contains(nested));
        for refused in [
            "\"rope_parameters\":{\"rope_theta\":1000000,\"rope_type\":\"yarn\"}",
            "\"rope_parameters\":{\"rope_theta\":1000000,\"rope_type\":\"default\",\"factor\":8}",
            "\"rope_parameters\":{\"rope_type\":\"default\"}",
            "\"rope_theta\":10000,\"rope_parameters\":{\"rope_theta\":1000000,\"rope_type\":\"default\"}",
            "\"rope_parameters\":null",
        ] {
            let text = ZLAB_GEMMA4_12B.replacen(nested, refused, 1);
            assert!(
                read_plain_dflash_config(text.as_bytes()).is_err(),
                "{refused}"
            );
        }
        let both = ZLAB_GEMMA4_12B.replacen(
            nested,
            "\"rope_theta\":1000000,\"rope_parameters\":{\"rope_theta\":1000000,\"rope_type\":\"default\"}",
            1,
        );
        assert_eq!(
            read_plain_dflash_config(both.as_bytes()).unwrap().rope_base,
            1_000_000.0
        );
    }

    #[test]
    fn a_sliding_layer_without_its_window_or_an_explicit_causality_is_refused() {
        for (from, to) in [
            (
                "\"use_sliding_window\":true",
                "\"use_sliding_window\":false",
            ),
            ("\"sliding_window\":2048", "\"sliding_window\":null"),
            ("\"sliding_window\":2048", "\"sliding_window\":0"),
            ("\"use_cache\":true", "\"is_causal\":false"),
            ("\"use_cache\":true", "\"input_embedding_scale\":73.3"),
            (
                "\"final_logit_softcapping\":30.0",
                "\"final_logit_softcapping\":-1",
            ),
            ("\"full_attention\"]", "\"chunked_attention\"]"),
        ] {
            let text = ZLAB_GEMMA4_31B.replacen(from, to, 1);
            assert_ne!(text, ZLAB_GEMMA4_31B, "{from} must be in the document");
            assert!(
                read_plain_dflash_config(text.as_bytes()).is_err(),
                "{to} must be refused"
            );
        }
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
