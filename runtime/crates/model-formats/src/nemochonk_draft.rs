// =============================================================================
// File: nemochonk_draft.rs
// Description: Validate Nano Preview's separate block-readout DFlash2 source.
// Example: validate_nemochonk_draft_config(config_bytes)?;
// =============================================================================

use crate::{JsonValue as J, SafetensorsDocument, SafetensorsDtype, read_hf_json};

fn field<'a>(obj: &'a J, key: &str) -> Result<&'a J, String> {
    obj.as_object()
        .and_then(|pairs| pairs.iter().find(|(k, _)| k == key))
        .map(|(_, v)| v)
        .ok_or_else(|| format!("missing {key}"))
}

fn closed(obj: &J, keys: &str) -> Result<(), String> {
    for (name, _) in obj.as_object().ok_or("expected configuration object")? {
        if !keys.split_ascii_whitespace().any(|key| key == name) {
            return Err(format!("unsupported Nano draft field {name:?}"));
        }
    }
    Ok(())
}

/// Check Nano's noncausal five-layer schedule without constructing an
/// all-sliding DFlash2Config, which would lose the final layer's semantics.
pub fn validate_nemochonk_draft_config(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() > 65536 {
        return Err("oversized configuration".into());
    }
    let root = read_hf_json(bytes).map_err(|e| e.to_string())?;
    let draft = field(&root, "dflash_config")?;
    let rope = field(&root, "rope_parameters")?;
    closed(
        &root,
        "architectures attention_bias attention_dropout bos_token_id dflash_config
        draft_vocab_size dtype eos_token_id head_dim hidden_act hidden_size initializer_range
        intermediate_size is_causal layer_types max_position_embeddings max_window_layers
        model_type no_rope_layers num_attention_heads num_hidden_layers num_key_value_heads
        num_target_layers pad_token_id rms_norm_eps rope_parameters rope_theta sliding_window
        tie_word_embeddings use_cache use_sliding_window vocab_size",
    )?;
    closed(
        draft,
        "block_size conv_group_size conv_kernel_size mask_token_id selector_rank
        selector_top_k tap_mode target_layer_ids",
    )?;
    closed(rope, "rope_theta rope_type")?;
    for (obj, key, value) in [
        (&root, "model_type", "qwen3"),
        (&root, "dtype", "bfloat16"),
        (&root, "hidden_act", "silu"),
        (rope, "rope_type", "default"),
    ] {
        if field(obj, key)?.as_text() != Some(value) {
            return Err(format!("wrong {key}"));
        }
    }
    for (key, value) in [
        ("attention_bias", false),
        ("tie_word_embeddings", false),
        ("use_sliding_window", true),
        ("use_cache", true),
    ] {
        if field(&root, key)? != &J::Bool(value) {
            return Err(format!("wrong {key}"));
        }
    }
    for (obj, key, value) in [
        (&root, "attention_dropout", 0.),
        (&root, "rms_norm_eps", 1e-6),
        (&root, "rope_theta", 10000.),
        (rope, "rope_theta", 10000.),
    ] {
        let actual = crate::dflash::float(obj.as_object().ok_or("expected object")?, key)
            .map_err(|e| e.to_string())?;
        if actual != value {
            return Err(format!("wrong {key}"));
        }
    }
    let number = |v: &J| v.as_unsigned().ok().flatten();
    for (obj, key, value) in [
        (&root, "bos_token_id", 1),
        (&root, "eos_token_id", 2),
        (&root, "pad_token_id", 11),
        (&root, "max_position_embeddings", 1048576),
        (&root, "max_window_layers", 5),
        (&root, "intermediate_size", 12288),
        (&root, "hidden_size", 3072),
        (&root, "vocab_size", 262144),
        (&root, "draft_vocab_size", 262144),
        (&root, "num_hidden_layers", 5),
        (&root, "num_target_layers", 40),
        (&root, "num_attention_heads", 24),
        (&root, "num_key_value_heads", 8),
        (&root, "head_dim", 128),
        (&root, "sliding_window", 4096),
        (draft, "conv_kernel_size", 4),
        (draft, "conv_group_size", 16),
        (draft, "selector_rank", 256),
        (draft, "selector_top_k", 32),
        (draft, "block_size", 16),
        (draft, "mask_token_id", 999),
    ] {
        if number(field(obj, key)?) != Some(value) {
            return Err(format!("wrong {key}"));
        }
    }
    let array = |obj, key| {
        field(obj, key)?
            .as_array()
            .ok_or_else(|| format!("expected array for {key}"))
    };
    if !matches!(array(&root,"architectures")?, [a] if a.as_text() == Some("DFlash2DraftModel"))
        || field(draft, "tap_mode")?.as_text() != Some("block_readout")
        || !array(draft, "target_layer_ids")?
            .iter()
            .map(number)
            .eq([0, 10, 19, 29, 39].map(Some))
        || !array(&root, "no_rope_layers")?
            .iter()
            .map(number)
            .eq([Some(4)])
        || !array(&root, "layer_types")?.iter().map(J::as_text).eq([
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ]
        .map(Some))
        || field(&root, "is_causal")? != &J::Bool(false)
    {
        return Err("unexpected tap or attention schedule".into());
    }
    Ok(())
}

/// Check the exact BF16 directory against the Nano block-readout geometry.
/// This does not authorize attachment to a particular target.
pub fn validate_nemochonk_draft_tensors(doc: &SafetensorsDocument) -> Result<(), String> {
    check_tensors(doc.tensors())
}

fn directory() -> std::collections::BTreeMap<String, Vec<u64>> {
    let mut shapes = std::collections::BTreeMap::<String, Vec<u64>>::new();
    let mut add = |name: &str, dims: &[u64]| {
        shapes.insert(name.to_owned(), dims.to_vec());
    };
    add("candidate_selector.hidden_projection.weight", &[256, 3072]);
    for side in ["predecessor", "successor"] {
        add(
            &format!("candidate_selector.{side}_codebook"),
            &[262144, 256],
        );
    }
    add("fc.weight", &[3072, 15360]);
    add("hidden_norm.weight", &[3072]);
    add("norm.weight", &[3072]);
    for i in 0..5 {
        let mut layer = |keys: &str, dims: &[u64]| {
            for key in keys.split_whitespace() {
                add(&format!("layers.{i}.{key}"), dims);
            }
        };
        layer(
            "attention_conv.base_kernel mlp_conv.base_kernel",
            &[2, 4, 3072],
        );
        layer(
            "attention_conv.kernel_projection.weight mlp_conv.kernel_projection.weight",
            &[1536, 3072],
        );
        layer(
            "input_layernorm.weight post_attention_layernorm.weight",
            &[3072],
        );
        layer("mlp.down_proj.weight", &[3072, 12288]);
        layer("mlp.up_proj.weight mlp.gate_proj.weight", &[12288, 3072]);
        layer("self_attn.k_norm.weight self_attn.q_norm.weight", &[128]);
        layer(
            "self_attn.k_proj.weight self_attn.v_proj.weight",
            &[1024, 3072],
        );
        layer(
            "self_attn.q_proj.weight self_attn.o_proj.weight",
            &[3072, 3072],
        );
    }
    shapes
}

fn check_tensors(tensors: &[crate::SafetensorsTensor]) -> Result<(), String> {
    let mut shapes = directory();
    if tensors.len() != shapes.len() {
        return Err("unexpected DFlash2 tensor count".into());
    }
    for t in tensors {
        let dims = shapes
            .remove(&t.name)
            .ok_or("unexpected or repeated DFlash2 tensor")?;
        if t.dtype != SafetensorsDtype::Bf16 || t.shape != dims {
            return Err(format!("expected BF16 {} {dims:?}", t.name));
        }
    }
    Ok(())
}

#[test]
fn every_draft_tensor_is_required_once_in_bf16() {
    let mut tensors = directory()
        .into_iter()
        .map(|(name, shape)| crate::SafetensorsTensor {
            name,
            dtype: SafetensorsDtype::Bf16,
            byte_len: shape.iter().product::<u64>() * 2,
            shape,
            relative_offset: 0,
        })
        .collect::<Vec<_>>();
    assert_eq!(tensors.len(), 81);
    check_tensors(&tensors).unwrap();
    assert!(check_tensors(&tensors[1..]).is_err());
    tensors[0].dtype = SafetensorsDtype::F16;
    assert!(check_tensors(&tensors).is_err());
    tensors[0].dtype = SafetensorsDtype::Bf16;
    tensors[0].shape.reverse();
    assert!(check_tensors(&tensors).is_err());
    tensors[0] = tensors[1].clone();
    assert!(check_tensors(&tensors).is_err());
    tensors[0].name.push_str(".extra");
    assert!(check_tensors(&tensors).is_err());
}

#[test]
fn nano_block_readout_is_distinct_from_the_sliding_runtime_config() {
    // Synthetic configuration, with the schedule stated independently of the parser.
    let config = r#"{
        "architectures":["DFlash2DraftModel"], "model_type":"qwen3",
        "dtype":"bfloat16", "hidden_size":3072, "intermediate_size":12288,
        "hidden_act":"silu", "attention_bias":false, "attention_dropout":0,
        "num_hidden_layers":5, "num_target_layers":40, "num_attention_heads":24,
        "num_key_value_heads":8, "head_dim":128, "vocab_size":262144,
        "draft_vocab_size":262144, "max_position_embeddings":1048576,
        "bos_token_id":1, "eos_token_id":2, "pad_token_id":11,
        "tie_word_embeddings":false, "use_cache":true, "rms_norm_eps":0.000001,
        "is_causal":false, "max_window_layers":5, "use_sliding_window":true,
        "sliding_window":4096, "no_rope_layers":[4], "rope_theta":10000,
        "rope_parameters":{"rope_type":"default","rope_theta":10000},
        "layer_types":["sliding_attention","sliding_attention","sliding_attention",
                       "sliding_attention","full_attention"],
        "dflash_config":{"tap_mode":"block_readout","target_layer_ids":[0,10,19,29,39],
            "block_size":16,"mask_token_id":999,"selector_rank":256,"selector_top_k":32,
            "conv_kernel_size":4,"conv_group_size":16}
    }"#;
    validate_nemochonk_draft_config(config.as_bytes()).unwrap();
    assert!(crate::read_dflash2_config(config.as_bytes()).is_err());
    for (from, to) in [
        ("block_readout", "hidden"),
        ("19,29", "29,19"),
        ("full_attention", "sliding_attention"),
        ("[4]", "[3]"),
        ("10000", "5000"),
        ("bfloat16", "float16"),
        ("0.000001", "0.001"),
        ("12288", "8192"),
        ("silu", "gelu"),
        (r#""conv_kernel_size":4"#, r#""conv_kernel_size":2"#),
        (r#""is_causal":false"#, r#""is_causal":true"#),
        (r#""rope_type":"#, r#""factor":2,"rope_type":"#),
        (
            r#""model_type":"#,
            r#""quantization_config":{},"model_type":"#,
        ),
    ] {
        let changed = config.replacen(from, to, 1);
        assert!(
            validate_nemochonk_draft_config(changed.as_bytes()).is_err(),
            "{from}"
        );
    }
    assert!(validate_nemochonk_draft_config(&vec![b' '; 65537]).is_err());
}
