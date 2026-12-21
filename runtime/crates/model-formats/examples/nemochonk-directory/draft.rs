// =============================================================================
// File: draft.rs
// Description: Inspect the block-readout DFlash2 sidecar for Nano 95B Preview.
// Example: nemochonk-directory dflash config.json model.safetensors
// =============================================================================

use std::{fs::File, io::Read};
use tenta_model_formats::{
    JsonValue as J, SafetensorsDocument, SafetensorsDtype, SafetensorsLimits, read_hf_json,
};

fn field<'a>(obj: &'a J, key: &str) -> Result<&'a J, String> {
    obj.as_object()
        .and_then(|pairs| pairs.iter().find(|(k, _)| k == key))
        .map(|(_, v)| v)
        .ok_or_else(|| format!("missing {key}"))
}

fn config(bytes: &[u8]) -> Result<(), String> {
    let root = read_hf_json(bytes).map_err(|e| e.to_string())?;
    let draft = field(&root, "dflash_config")?;
    let number = |v: &J| v.as_unsigned().ok().flatten();
    for (obj, key, value) in [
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
    if field(draft, "tap_mode")?.as_text() != Some("block_readout")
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

pub(super) fn check(config_path: &str, weights: &str) -> Result<(), String> {
    let mut bytes = Vec::new();
    File::open(config_path)
        .and_then(|f| f.take(65537).read_to_end(&mut bytes))
        .map_err(|e| e.to_string())?;
    if bytes.len() > 65536 {
        return Err("oversized configuration".into());
    }
    config(&bytes)?;
    let doc = SafetensorsDocument::read_file(weights, SafetensorsLimits::default())
        .map_err(|e| e.to_string())?;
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
    if doc.tensors().len() != shapes.len() {
        return Err("unexpected DFlash2 tensor count".into());
    }
    for (name, dims) in shapes {
        if !doc
            .tensor(&name)
            .is_some_and(|t| t.dtype == SafetensorsDtype::Bf16 && t.shape == dims)
        {
            return Err(format!("expected BF16 {name} {dims:?}"));
        }
    }
    let hash = doc.sha256().map(|b| format!("{b:02x}")).concat();
    println!(
        "dflash tensors={} dtype=bf16 sha256={hash}",
        doc.tensors().len()
    );
    Ok(())
}
