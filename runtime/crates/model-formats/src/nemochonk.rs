// =============================================================================
// File: nemochonk.rs
// Description: Metadata-only validation of Nano Preview GGUF tensor directories.
// Example: validate_nemochonk_directory("target", &[&first, &second])?;
// =============================================================================

use crate::{GgufMetadata, MetadataValue as Value, QuantizationType as Q, TensorDescriptor};
use std::collections::BTreeMap;

type Layout = BTreeMap<String, Vec<u64>>;

fn layer_widths(layer: usize) -> [i32; 3] {
    let kv = i32::from(matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36 | 40));
    let (dense, expert) = match layer {
        0 | 1 | 38 | 39 => (12288, 0),
        2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 => (0, 0),
        _ => (0, 4096),
    };
    [kv, dense, expert]
}

fn layout(role: &str) -> Layout {
    let mut result = Layout::new();
    let mut add = |prefix: &str, names: &str, shape: &[u64]| {
        for name in names.split_whitespace() {
            let suffix = if name.ends_with(".bias") || name.ends_with("img_break") {
                ""
            } else {
                ".weight"
            };
            assert!(
                result
                    .insert(format!("{prefix}{name}{suffix}"), shape.to_vec())
                    .is_none()
            );
        }
    };
    if role == "vision" {
        add("", "mm.patch_merger", &[8192, 2048]);
        add("", "mm.input_norm v.pre_ln", &[2048]);
        add("", "v.token_embd.img_break", &[3072]);
        add("", "v.patch_embd", &[14, 14, 3, 2048]);
        add("", "mm.1", &[2048, 3072]);
        add("", "mm.2", &[3072, 3072]);
        for i in 0..30 {
            let p = &format!("v.blk.{i}.");
            add(p, "attn_k attn_q attn_v attn_out", &[2048, 2048]);
            add(p, "ln1 ln2", &[2048]);
            add(p, "ffn_gate ffn_up", &[2048, 6144]);
            add(p, "ffn_down", &[6144, 2048]);
        }
        return result;
    }
    let mtp = role == "mtp";
    add("", "token_embd output", &[3072, 262144]);
    if !mtp {
        add("", "hc_head_read", &[3]);
        add("", "output_norm", &[3072]);
    }
    for i in if mtp { 40..41 } else { 0..40 } {
        let p = &format!("blk.{i}.");
        let [kv, dense, expert] = layer_widths(i);
        add(p, "attn_norm", &[3072]);
        if kv == 1 {
            add(p, "attn_k attn_v", &[3072, 256]);
            add(p, "attn_q", &[3072, 4096]);
            add(p, "attn_output", &[4096, 3072]);
            add(p, "indexer.attn_k", &[3072, 128]);
            add(p, "indexer.attn_q_b", &[3072, 512]);
            add(p, "indexer.k_norm.bias indexer.k_norm", &[128]);
            add(p, "indexer.proj", &[3072, 4]);
            add(p, "indexer.q_norm.bias indexer.q_norm", &[3072]);
        } else {
            add(p, "attn_gate", &[3072, 1536]);
            add(p, "attn_k", &[3072, 9216]);
            add(p, "attn_v", &[3072, 4608]);
            add(p, "attn_q", &[3072, 3072]);
            add(p, "attn_output", &[1536, 3072]);
            add(p, "ssm_a ssm_dt.bias", &[24]);
            add(p, "ssm_alpha", &[3072, 24]);
            add(p, "ssm_beta", &[3072, 72]);
            add(p, "ssm_conv1d", &[4, 16896]);
            add(p, "ssm_norm", &[1536]);
        }
        if mtp {
            add(p, "nextn.eh_proj", &[6144, 3072]);
            add(p, "nextn.enorm nextn.hnorm nextn.shared_head_norm", &[3072]);
        } else {
            add(p, "hc_attn_mix", &[3, 3]);
            add(p, "hc_attn_read hc_attn_write", &[3]);
            if dense == 0 && expert == 0 {
                continue;
            }
            add(p, "hc_ffn_mix", &[3, 3]);
            add(p, "hc_ffn_read hc_ffn_write", &[3]);
        }
        add(p, "ffn_norm", &[3072]);
        if dense != 0 {
            add(p, "ffn_up", &[3072, 12288]);
            add(p, "ffn_down", &[12288, 3072]);
        } else {
            if !mtp {
                add(p, "hc_moe_read", &[3]);
            }
            add(p, "exp_probs_b.bias", &[512]);
            add(p, "ffn_down_exps", &[4096, 768, 512]);
            add(p, "ffn_up_exps", &[768, 4096, 512]);
            add(p, "ffn_down_shexp", &[4096, 3072]);
            add(p, "ffn_up_shexp", &[3072, 4096]);
            add(p, "ffn_gate_inp", &[3072, 512]);
            add(p, "ffn_latent_down", &[3072, 768]);
            add(p, "ffn_latent_up", &[768, 3072]);
            add(p, "ffn_pre_exp_norm", &[3072]);
            add(p, "ffn_routed_norm", &[768]);
        }
    }
    result
}

fn check_role(h: &dyn GgufMetadata, role: &str) -> Result<(), String> {
    let require = |key: &str, value: Value| {
        if h.metadata(key) == Some(&value) {
            Ok(())
        } else {
            Err(format!("unexpected or missing {key}"))
        }
    };
    let text = |key: &str, s: &str| require(key, Value::String(s.into()));
    if role == "vision" {
        text("general.architecture", "clip")?;
        text("clip.projector_type", "pixtral")?;
        text("clip.vision.image_resize_algo", "bicubic_opencv")?;
        require("clip.has_vision_encoder", Value::Bool(true))?;
        for (key, n) in [
            ("block_count", 30),
            ("embedding_length", 2048),
            ("projection_dim", 3072),
            ("patch_size", 14),
            ("spatial_merge_size", 2),
            ("attention.head_count", 16),
            ("image_size", 1540),
            ("preproc_image_size", 1540),
            ("feed_forward_length", 6144),
        ] {
            require(&format!("clip.vision.{key}"), Value::Unsigned(n))?;
        }
    } else {
        text("general.architecture", "nemochonk")?;
        for (key, n) in [
            ("block_count", if role == "mtp" { 41 } else { 40 }),
            ("embedding_length", 3072),
            ("vocab_size", 262144),
            ("context_length", 1048576),
            ("attention.head_count", 16),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.head_count", 4),
            ("attention.indexer.key_length", 128),
            ("ssm.conv_kernel", 4),
            ("ssm.group_count", 24),
            ("ssm.state_size", 128),
            ("ssm.time_step_rank", 24),
            ("ssm.inner_size", 1536),
            ("expert_count", 512),
            ("expert_shared_count", 1),
            ("expert_gating_func", 2),
            ("expert_used_count", 10),
            ("moe_latent_size", 768),
            ("attention.indexer.top_k", 2048),
        ] {
            require(&format!("nemochonk.{key}"), Value::Unsigned(n))?;
        }
        text("nemochonk.router_bias_space", "score")?;
        require("nemochonk.expert_weights_norm", Value::Bool(true))?;
        for (key, expected) in [
            ("expert_weights_scale", 3.16f32),
            ("attention.layer_norm_epsilon", 1e-6),
            ("attention.layer_norm_rms_epsilon", 1e-5),
        ] {
            if h.metadata(&format!("nemochonk.{key}"))
                .and_then(Value::as_f64)
                != Some(f64::from(expected))
            {
                return Err(format!("invalid {key}"));
            }
        }
        let count = if role == "mtp" { 41 } else { 40 };
        for (column, key) in [
            "attention.head_count_kv",
            "feed_forward_length",
            "expert_feed_forward_length",
        ]
        .into_iter()
        .enumerate()
        {
            let Some(crate::MetadataArray::Int32(values)) = h.array(&format!("nemochonk.{key}"))
            else {
                return Err(format!("missing or mistyped {key}"));
            };
            if values
                .iter()
                .copied()
                .ne((0..count).map(|i| layer_widths(i)[column]))
            {
                return Err(format!("invalid schedule for {key}"));
            }
        }
        if role == "mtp" {
            require("nemochonk.nextn_predict_layers", Value::Unsigned(1))?;
        } else {
            text("tokenizer.ggml.model", "gpt2")?;
            text("tokenizer.ggml.pre", "tekken-num3")?;
            require("nemochonk.hyper_connection.count", Value::Unsigned(3))?;
            if h.metadata("nemochonk.nextn_predict_layers").is_some() {
                return Err("unexpected MTP metadata".into());
            }
        }
    }
    Ok(())
}

fn consume(expected: &mut Layout, name: &str, mut dims: &[u64]) -> Result<(), String> {
    let shape = expected
        .get(name)
        .ok_or_else(|| format!("unexpected or duplicate {name:?}"))?;
    while dims.last() == Some(&1) {
        dims = &dims[..dims.len() - 1];
    }
    if dims != shape {
        return Err(format!(
            "wrong dimensions for {name:?}: {dims:?}, expected {shape:?}"
        ));
    }
    expected.remove(name);
    Ok(())
}

// Unsloth also writes a complete split tuple for single-file releases.
fn check_split<'a>(
    i: usize,
    count: usize,
    total: usize,
    metadata: impl Fn(&str) -> Option<&'a Value>,
) -> Result<(), String> {
    let split = [
        ("split.no", Value::Unsigned(i as u64)),
        ("split.count", Value::Unsigned(count as u64)),
        ("split.tensors.count", Value::Signed(total as i64)),
    ];
    if count == 1 && split.iter().all(|(k, _)| metadata(k).is_none()) {
        return Ok(());
    }
    for (key, value) in split {
        if metadata(key) != Some(&value) {
            return Err(format!("inconsistent {key} at shard {i}"));
        }
    }
    Ok(())
}

#[test]
fn split_metadata_is_all_or_nothing() {
    let mut fields = BTreeMap::new();
    assert!(check_split(0, 1, 1048, |k| fields.get(k)).is_ok());
    assert!(check_split(0, 2, 1048, |k| fields.get(k)).is_err());
    fields.insert("split.no", Value::Unsigned(0));
    assert!(check_split(0, 1, 1048, |k| fields.get(k)).is_err());
    fields.insert("split.count", Value::Unsigned(1));
    fields.insert("split.tensors.count", Value::Signed(1048));
    assert!(check_split(0, 1, 1048, |k| fields.get(k)).is_ok());
    fields.insert("split.count", Value::Unsigned(2));
    assert!(check_split(0, 1, 1048, |k| fields.get(k)).is_err());
    assert!(check_split(1, 2, 1048, |k| fields.get(k)).is_err());
    assert!(check_split(0, 2, 1048, |k| fields.get(k)).is_ok());
    assert!(check_split(0, 2, 1047, |k| fields.get(k)).is_err());
}

#[test]
fn roles_and_shapes() {
    let mut target = layout("target");
    assert_eq!(target.len(), 1048);
    assert_eq!(layout("mtp").len(), 29);
    assert_eq!(layout("vision").len(), 277);
    assert!(consume(&mut target, "blk.40.attn_k.weight", &[3072, 256]).is_err());
    let name = "blk.3.ffn_down_exps.weight";
    assert!(consume(&mut target, name, &[768, 4096, 512]).is_err());
    consume(&mut target, name, &[4096, 768, 512, 1]).unwrap();
    assert!(consume(&mut target, name, &[4096, 768, 512]).is_err());
}

// Validate the tensor geometry separately from the format's storage geometry.
// In particular an IQ file can have K projections and MXFP4 is also used in
// releases with Q4 in the file name. Neither the name nor file_type decides.
fn check_storage(t: &TensorDescriptor) -> Result<(), String> {
    let q = t.quantization;
    let dims = &t.dimensions;
    let (block, size) = q.storage();
    let Some((&columns, rest)) = dims.split_first() else {
        return Err("missing tensor dimensions".into());
    };
    let expected = rest
        .iter()
        .try_fold(columns / block, |a, b| a.checked_mul(*b))
        .and_then(|n| n.checked_mul(size));
    if columns == 0
        || !columns.is_multiple_of(block)
        || expected != Some(t.byte_len)
        || t.byte_len == 0
    {
        return Err(format!("invalid storage length for {:?}", t.name));
    }
    let valid = if rest.iter().all(|&d| d == 1)
        || t.name.ends_with(".ssm_conv1d.weight")
        || t.name.ends_with(".ffn_gate_inp.weight")
        || t.name == "v.patch_embd.weight"
        || t.name == "mm.patch_merger.weight"
    {
        q == Q::F32
    } else if columns == 3 || t.name.ends_with(".indexer.proj.weight") {
        matches!(q, Q::F32 | Q::Bf16)
    } else if t.name.ends_with("_exps.weight") {
        matches!(
            q,
            Q::Mxfp4 | Q::Iq2Xxs | Q::Iq2Xs | Q::Iq2S | Q::Iq3Xxs | Q::Iq3S | Q::Iq1S
        )
    } else {
        matches!(q, Q::Q8_0 | Q::Bf16 | Q::Q4K | Q::Q5K | Q::Q6K | Q::Iq4Xs)
    };
    if !valid {
        return Err(format!("unsupported {} storage for {:?}", q.name(), t.name));
    }
    Ok(())
}

/// Check Nano Preview metadata, tensor shapes and row storage across the
/// supplied members in order. The role is target, mtp or vision. Only the
/// target may span two files. No payload identity or execution authority is
/// established by this check, even when called with complete documents.
pub fn validate_nemochonk_directory(
    role: &str,
    members: &[&dyn GgufMetadata],
) -> Result<(), String> {
    if !matches!(
        (role, members.len()),
        ("target", 1 | 2) | ("mtp" | "vision", 1)
    ) {
        return Err("invalid Nano role or member count".into());
    }
    let mut expected = layout(role);
    let total = expected.len();
    for (i, &h) in members.iter().enumerate() {
        if h.is_release() {
            return Err("expected GGUF member".into());
        }
        if i == 0 {
            check_role(h, role)?;
        } else if h.metadata_entries().iter().any(|e| {
            !matches!(
                e.key.as_str(),
                "split.no" | "split.count" | "split.tensors.count"
            )
        }) {
            return Err("unexpected metadata in continuation shard".into());
        }
        check_split(i, members.len(), total, |key| h.metadata(key))?;
        if h.tensors().is_empty() {
            return Err(format!("empty shard {i}"));
        }
        for t in h.tensors() {
            consume(&mut expected, &t.name, &t.dimensions)?;
            check_storage(t)?;
        }
    }
    if let Some((name, _)) = expected.first_key_value() {
        return Err(format!("missing {name}"));
    }
    Ok(())
}

#[test]
fn storage_is_checked_per_tensor() {
    let mut tensor = TensorDescriptor {
        name: "blk.3.ffn_down_exps.weight".into(),
        dimensions: vec![4096, 768, 512],
        quantization: Q::Mxfp4,
        relative_offset: 0,
        byte_len: 4096 * 768 * 512 / 32 * 17,
    };
    check_storage(&tensor).unwrap();
    tensor.byte_len -= 1;
    assert!(check_storage(&tensor).is_err());
    tensor.byte_len += 1;
    tensor.name = "blk.3.ffn_gate_inp.weight".into();
    assert!(check_storage(&tensor).is_err());
    tensor.dimensions = vec![u64::MAX - 31, 512];
    assert!(check_storage(&tensor).is_err());
    assert!(validate_nemochonk_directory("target", &[]).is_err());
}
