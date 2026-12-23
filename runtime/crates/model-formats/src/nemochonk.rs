// =============================================================================
// File: nemochonk.rs
// Description: Nano Preview GGUF directory checks and authenticated tensor ranges.
// Example: validate_nemochonk_directory("target", &[&first, &second])?;
// =============================================================================

use crate::{GgufByteOrder, GgufReadReady};
use crate::{GgufMetadata, MetadataValue as Value, QuantizationType as Q, TensorDescriptor};
use sha2::{Digest, Sha256};
use std::fs::File;
#[cfg(test)]
use std::io::{Seek, SeekFrom};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::{collections::BTreeMap, io::Read};
use tenta_core_types::{ContentHash, SchemaId};
use tenta_ngram::PositionalRead;

const LEAF_BYTES: usize = 1024 * 1024;

type Layout = BTreeMap<String, Vec<u64>>;
/// The SHA-256 of every MiB of one tensor.
type Leaves = Vec<[u8; 32]>;

fn layer_widths(layer: usize) -> [i32; 3] {
    let kv = i32::from(matches!(layer, 3 | 7 | 12 | 17 | 22 | 27 | 32 | 36 | 40));
    let (dense, expert) = match layer {
        0 | 1 | 38 | 39 => (12288, 0),
        2 | 6 | 11 | 16 | 21 | 26 | 31 | 35 => (0, 0),
        _ => (0, 4096),
    };
    [kv, dense, expert]
}

pub(crate) fn target_rule(name: &str) -> Option<(Option<usize>, &'static str)> {
    static TARGET: std::sync::LazyLock<Layout> = std::sync::LazyLock::new(|| layout("target"));
    let name = TARGET.get_key_value(name)?.0.as_str();
    if let Some(block) = name.strip_prefix("blk.") {
        let (index, rule) = block.split_once('.')?;
        Some((Some(index.parse().ok()?), rule))
    } else {
        Some((None, name))
    }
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

fn check_target_fields(
    tokens: Option<&crate::MetadataArray>,
    frequency: Option<&Value>,
    dimensions: Option<&Value>,
) -> Result<(), String> {
    let shape = tenta_core_types::ModelShape::nemochonk_nano();
    if !matches!(tokens, Some(crate::MetadataArray::String(items)) if items.len() == shape.vocabulary)
    {
        return Err("Nano tokenizer does not match the embedding and output vocabulary".into());
    }
    if !frequency
        .and_then(Value::as_f64)
        .is_some_and(|x| (x as f32).is_finite() && (x as f32) > 0.0)
    {
        return Err("invalid Nano rotary base declaration".into());
    }
    if !matches!(dimensions, None | Some(Value::Unsigned(0))) {
        return Err("Nano GDP has no rotary dimensions".into());
    }
    Ok(())
}

#[test]
fn nano_target_fields_bind_the_token_count_and_zero_rotary_width() {
    let mut tokens = crate::MetadataArray::String(vec![Box::default(); 262144]);
    let valid = Value::Float(10_000.);
    let check = |freq, dims| check_target_fields(Some(&tokens), freq, dims);
    check(Some(&valid), None).unwrap();
    check(Some(&valid), Some(&Value::Unsigned(0))).unwrap();
    for x in [
        0.0,
        -1.0,
        f64::NAN,
        f64::INFINITY,
        f64::MAX,
        f64::MIN_POSITIVE,
    ] {
        assert!(check_target_fields(Some(&tokens), Some(&Value::Float(x)), None).is_err());
    }
    assert!(check(None, None).is_err());
    assert!(check(Some(&valid), Some(&Value::Unsigned(1))).is_err());
    assert!(check_target_fields(None, Some(&valid), None).is_err());
    let crate::MetadataArray::String(items) = &mut tokens else {
        unreachable!()
    };
    items.pop();
    assert!(check_target_fields(Some(&tokens), Some(&valid), None).is_err());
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
            check_target_fields(
                h.array("tokenizer.ggml.tokens"),
                h.metadata("nemochonk.rope.freq_base"),
                h.metadata("nemochonk.rope.dimension_count"),
            )?;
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

fn identity(members: &[(u64, [u8; 32])]) -> Result<(u64, [u8; 32]), String> {
    if !matches!(members.len(), 1 | 2) {
        return Err("unexpected number of members".into());
    }
    if matches!(members, [first, second] if first == second) {
        return Err("duplicate Nano member".into());
    }
    let mut sha = Sha256::new();
    sha.update(b"tentaforge-gguf-set/1");
    sha.update((members.len() as u32).to_be_bytes());
    let mut total = 0u64;
    for (i, (len, digest)) in members.iter().enumerate() {
        if *len == 0 || *digest == [0; 32] {
            return Err("empty set descriptor".into());
        }
        total = total.checked_add(*len).ok_or("set length overflow")?;
        sha.update((i as u32).to_be_bytes());
        sha.update(len.to_be_bytes());
        sha.update(digest);
    }
    Ok((
        total,
        if members.len() == 1 {
            members[0].1
        } else {
            sha.finalize().into()
        },
    ))
}

fn range(base: u64, len: u64, data: u64, relative: u64, size: u64) -> Result<(u64, u64), String> {
    let local = data.checked_add(relative).ok_or("local offset overflow")?;
    if data == 0 || size == 0 || local.checked_add(size).is_none_or(|end| end > len) {
        return Err("tensor outside member".into());
    }
    let global = base.checked_add(local).ok_or("global offset overflow")?;
    global.checked_add(size).ok_or("global end overflow")?;
    Ok((local, global))
}

fn verify(
    input: &mut impl Read,
    bytes: u64,
    expected: [u8; 32],
    buffer: &mut [u8],
) -> Result<(), String> {
    let mut digest = Sha256::new();
    let mut left = bytes;
    while left > 0 {
        let n = left.min(buffer.len() as u64) as usize;
        if n == 0 {
            return Err("empty transfer buffer".into());
        }
        input
            .read_exact(&mut buffer[..n])
            .map_err(|e| e.to_string())?;
        digest.update(&buffer[..n]);
        left -= n as u64;
    }
    let actual: [u8; 32] = digest.finalize().into();
    if actual != expected {
        return Err("tensor changed after first read".into());
    }
    Ok(())
}

/// A complete target or sidecar directory. Only whole-file reads supply the
/// per-tensor digests. The caller retains the original files and owns cleanup.
pub struct NanoGgufSet<'a> {
    length: u64,
    digest: ContentHash,
    members: Vec<(u64, [u8; 32])>,
    chunks: Option<Vec<Leaves>>,
    inputs: Vec<(&'a File, u64)>,
    entries: BTreeMap<&'a str, NanoTensorSource<'a>>,
}

/// The two offsets name the same bytes. Only the local one is a seek offset.
pub struct NanoTensorSource<'a> {
    tensor: &'a TensorDescriptor,
    member: usize,
    local: u64,
    global: u64,
    digest: [u8; 32],
}

impl<'a> NanoGgufSet<'a> {
    pub fn from_files(role: &str, owners: &'a mut [GgufReadReady<File>]) -> Result<Self, String> {
        if !(1..=2).contains(&owners.len()) {
            return Err("unexpected member count".into());
        }
        let mut retained = Vec::with_capacity(owners.len());
        for owner in owners {
            let (document, file) = owner.retained_file().ok_or("missing retained file")?;
            retained.push((document, &*file));
        }
        Self::from_retained(role, retained)
    }

    pub(crate) fn from_retained(
        role: &str,
        retained: Vec<(&'a crate::GgufDocument, &'a File)>,
    ) -> Result<Self, String> {
        let (documents, inputs): (Vec<_>, Vec<_>) = retained
            .into_iter()
            .map(|(doc, file)| (doc, (file, doc.file_len())))
            .unzip();
        if documents
            .iter()
            .any(|d| d.byte_order() != GgufByteOrder::Little)
        {
            return Err("expected one or two little-endian GGUF documents".into());
        }
        let headers = documents
            .iter()
            .map(|&d| d as &dyn GgufMetadata)
            .collect::<Vec<_>>();
        validate_nemochonk_directory(role, &headers)?;
        let descriptors = documents
            .iter()
            .map(|d| (d.file_len(), d.sha256()))
            .collect::<Vec<_>>();
        let (length, digest) = identity(&descriptors)?;
        let mut entries = BTreeMap::new();
        let mut base = 0u64;
        for (member, &doc) in documents.iter().enumerate() {
            let mut end = doc.data_offset();
            let mut ordered = doc.tensors().iter().enumerate().collect::<Vec<_>>();
            ordered.sort_unstable_by_key(|(_, t)| t.relative_offset);
            for (index, tensor) in ordered {
                let (local, global) = range(
                    base,
                    doc.file_len(),
                    doc.data_offset(),
                    tensor.relative_offset,
                    tensor.byte_len,
                )?;
                if local < end {
                    return Err("overlapping tensor ranges".into());
                }
                end = local + tensor.byte_len;
                let digest = doc.tensor_sha256(index).ok_or("missing tensor digest")?;
                let entry = NanoTensorSource {
                    tensor,
                    member,
                    local,
                    global,
                    digest,
                };
                if entries.insert(tensor.name.as_str(), entry).is_some() {
                    return Err("duplicate tensor".into());
                }
            }
            base = base.checked_add(doc.file_len()).ok_or("set overflow")?;
        }
        Ok(Self {
            length,
            digest: ContentHash::new(
                SchemaId::new(
                    if documents.len() == 1 {
                        "gguf-artifact"
                    } else {
                        "gguf-set"
                    },
                    1,
                )
                .map_err(|e| e.to_string())?,
                digest,
            ),
            chunks: None,
            members: descriptors,
            inputs,
            entries,
        })
    }

    /// The domain is gguf-artifact/1 for one member and gguf-set/1 for two.
    pub fn identity(&self) -> (u64, &ContentHash) {
        (self.length, &self.digest)
    }

    /// Original lengths and file digests, in authenticated member order.
    pub fn members(&self) -> &[(u64, [u8; 32])] {
        &self.members
    }

    pub fn tensors(&self) -> impl ExactSizeIterator<Item = &NanoTensorSource<'a>> {
        self.entries.values()
    }

    /// Validate a virtual source against its complete authenticated tensor.
    /// A valid aggregate byte range alone cannot authorize a member read.
    pub fn resolve(
        &self,
        identity: (u64, &ContentHash),
        name: &str,
        offset: u64,
        len: u64,
        dimensions: &[u64],
        quantization: Q,
    ) -> Result<&NanoTensorSource<'a>, String> {
        if self.identity() != identity {
            return Err("source identity mismatch".into());
        }
        self.entries
            .get(name)
            .filter(|e| {
                e.global == offset
                    && e.tensor.byte_len == len
                    && e.tensor.dimensions == dimensions
                    && e.tensor.quantization == quantization
            })
            .ok_or_else(|| "tensor binding mismatch".into())
    }

    /// One-MiB SHA-256 leaves of the exact tensor bytes, in name order, read and hashed on up to
    /// `threads` threads, a whole tensor each.
    /// No leaf escapes if a payload or the retained length changes.
    pub fn verified_leaves(&mut self, threads: usize) -> Result<Vec<Leaves>, String> {
        self.chunks = None;
        for (input, length) in &self.inputs {
            check_length(input, *length)?;
        }
        let entries = self.entries.values().collect::<Vec<_>>();
        let inputs = &self.inputs;
        let next = AtomicUsize::new(0);
        let work = || -> Result<Vec<(usize, Leaves)>, String> {
            let mut buffer = vec![0; LEAF_BYTES];
            let mut done = Vec::new();
            while let Some((at, entry)) = {
                let at = next.fetch_add(1, Ordering::Relaxed);
                entries.get(at).map(|entry| (at, entry))
            } {
                let (input, _) = inputs.get(entry.member).ok_or("missing Nano member")?;
                match entry.leaves(input, &mut buffer) {
                    Ok(leaves) => done.push((at, leaves)),
                    Err(error) => {
                        // The other threads take no further tensor.
                        next.store(entries.len(), Ordering::Relaxed);
                        return Err(error);
                    }
                }
            }
            Ok(done)
        };
        let replies = std::thread::scope(|scope| {
            let handles = (0..threads.clamp(1, entries.len().max(1)))
                .map(|_| scope.spawn(work))
                .collect::<Vec<_>>();
            handles
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err("a Nano leaf thread panicked".into()))
                })
                .collect::<Vec<_>>()
        });
        let mut result = vec![Vec::new(); entries.len()];
        for reply in replies {
            for (at, leaves) in reply? {
                *result.get_mut(at).ok_or("a Nano leaf names no tensor")? = leaves;
            }
        }
        for (input, length) in &self.inputs {
            check_length(input, *length)?;
        }
        self.chunks = Some(result.clone());
        Ok(result)
    }

    /// Recheck the retained source between manifest creation and upload.
    /// The callback sees only authenticated leaves. It must keep the upload
    /// private and discard all earlier writes if the pass fails.
    pub fn stream_authenticated(
        &mut self,
        scratch: &mut [u8],
        mut cancelled: impl FnMut() -> bool,
        mut consume: impl FnMut(&NanoTensorSource<'_>, u64, &[u8]) -> Result<(), String>,
    ) -> Result<(), String> {
        let chunks = self.chunks.as_ref().ok_or("Nano manifest not prepared")?;
        if chunks.len() != self.entries.len() {
            return Err("incomplete Nano tensor tree".into());
        }
        let buffer = scratch
            .get_mut(..LEAF_BYTES)
            .ok_or("Nano requires a one-MiB leaf buffer")?;
        for (input, length) in &self.inputs {
            check_length(input, *length)?;
        }
        for (entry, tree) in self.entries.values().zip(chunks) {
            let (input, _) = self
                .inputs
                .get_mut(entry.member)
                .ok_or("missing Nano member")?;
            if cancelled() {
                return Err("Nano upload cancelled".into());
            }
            let mut offset = 0;
            for expected in tree {
                let left = entry
                    .tensor
                    .byte_len
                    .checked_sub(offset)
                    .ok_or("invalid Nano leaf offset")?;
                let take = left.min(LEAF_BYTES as u64) as usize;
                if take == 0 {
                    return Err("unexpected Nano leaf".into());
                }
                if cancelled() {
                    return Err("Nano upload cancelled".into());
                }
                let data = &mut buffer[..take];
                input
                    .read_exact_at(data, entry.local + offset)
                    .map_err(|e| e.to_string())?;
                if <[u8; 32]>::from(Sha256::digest(&*data)) != *expected {
                    return Err("Nano upload source changed".into());
                }
                if cancelled() {
                    return Err("Nano upload cancelled".into());
                }
                consume(entry, offset, data)?;
                offset += take as u64;
            }
            if offset != entry.tensor.byte_len {
                return Err("incomplete Nano leaf sequence".into());
            }
        }
        for (input, length) in &self.inputs {
            check_length(input, *length)?;
        }
        if cancelled() {
            return Err("Nano upload cancelled".into());
        }
        Ok(())
    }

    /// Recheck every original stream before emitting a receipt. The caller
    /// must still authenticate the actual bytes used by any later upload.
    pub fn verify_all(&mut self, scratch: &mut [u8]) -> Result<(), String> {
        for (member, (input, length)) in self.inputs.iter_mut().enumerate() {
            check_length(input, *length)?;
            for entry in self.entries.values().filter(|e| e.member == member) {
                entry.verify(input, scratch)?;
            }
        }
        for (input, length) in &self.inputs {
            check_length(input, *length)?;
        }
        Ok(())
    }
}

fn check_length(input: &File, length: u64) -> Result<(), String> {
    if input.metadata().map_err(|e| e.to_string())?.len() != length {
        return Err("member length changed".into());
    }
    Ok(())
}

// Read against the retained descriptor without disturbing another payload loan.
struct TensorReader<'a> {
    file: &'a File,
    offset: u64,
}

impl Read for TensorReader<'_> {
    fn read(&mut self, data: &mut [u8]) -> std::io::Result<usize> {
        self.file.read_exact_at(data, self.offset)?;
        self.offset = self
            .offset
            .checked_add(data.len() as u64)
            .ok_or(std::io::ErrorKind::InvalidInput)?;
        Ok(data.len())
    }
}

impl NanoTensorSource<'_> {
    fn verify(&self, file: &File, scratch: &mut [u8]) -> Result<(), String> {
        let mut reader = TensorReader {
            file,
            offset: self.local,
        };
        verify(&mut reader, self.tensor.byte_len, self.digest, scratch)
    }

    /// The leaves of this tensor's bytes, which must still be the bytes admission hashed.
    fn leaves(&self, file: &File, buffer: &mut [u8]) -> Result<Leaves, String> {
        let mut leaves = Vec::new();
        let mut digest = Sha256::new();
        let mut left = self.tensor.byte_len;
        while left != 0 {
            let take = left.min(LEAF_BYTES as u64) as usize;
            let data = buffer.get_mut(..take).ok_or("invalid Nano leaf size")?;
            file.read_exact_at(data, self.local + (self.tensor.byte_len - left))
                .map_err(|e| e.to_string())?;
            digest.update(&*data);
            leaves.push(Sha256::digest(&*data).into());
            left -= take as u64;
        }
        if <[u8; 32]>::from(digest.finalize()) != self.digest {
            return Err("Nano leaf source changed".into());
        }
        Ok(leaves)
    }

    pub fn tensor(&self) -> &TensorDescriptor {
        self.tensor
    }
    pub fn member(&self) -> usize {
        self.member
    }
    pub fn local_offset(&self) -> u64 {
        self.local
    }
    pub fn aggregate_offset(&self) -> u64 {
        self.global
    }
    pub fn sha256(&self) -> [u8; 32] {
        self.digest
    }
}

#[test]
fn retained_member_length_must_still_match() {
    let file = File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let len = file.metadata().unwrap().len();
    let mut set = NanoGgufSet {
        members: vec![(len, [0; 32])],
        length: len,
        digest: ContentHash::new(SchemaId::new("gguf-artifact", 1).unwrap(), [0; 32]),
        chunks: None,
        inputs: vec![(&file, len)],
        entries: BTreeMap::new(),
    };
    set.verify_all(&mut [0; 4]).unwrap();
    for wrong in [len - 1, len + 1] {
        set.inputs[0].1 = wrong;
        assert_eq!(set.verified_leaves(2).unwrap_err(), "member length changed");
        assert_eq!(
            set.verify_all(&mut [0; 4]).unwrap_err(),
            "member length changed"
        );
    }
}

#[test]
fn exact_member_boundary_and_overflow() {
    assert_eq!(range(80, 32, 12, 16, 4).unwrap(), (28, 108));
    for r in [
        range(80, 32, 12, 16, 5),
        range(0, 32, 0, 1, 1),
        range(0, u64::MAX, 4, u64::MAX, 1),
        range(u64::MAX - 4, 10, 4, 0, 1),
    ] {
        assert!(r.is_err());
    }
}
#[test]
fn second_read_can_neither_change_nor_end_early() {
    let mut buf = [0; 2];
    let hash = Sha256::digest(b"abc").into();
    verify(&mut &b"abc"[..], 3, hash, &mut buf).unwrap();
    assert!(verify(&mut &b"abd"[..], 3, hash, &mut buf).is_err());
    assert!(verify(&mut &b"ab"[..], 3, hash, &mut buf).is_err());
}
#[test]
fn ordered_identity_binds_both_handles() {
    let a = (17, [1; 32]);
    let b = (23, [2; 32]);
    assert_eq!(identity(&[a]).unwrap(), a);
    assert!(identity(&[a, a]).is_err());
    let pair = identity(&[a, b]).unwrap();
    assert_ne!(pair, identity(&[b, a]).unwrap());
    assert_ne!(pair, identity(&[a, (23, [3; 32])]).unwrap());
    assert_ne!(pair, identity(&[a, (24, [2; 32])]).unwrap());
    assert!(identity(&[a, (u64::MAX, [3; 32])]).is_err());
}

#[test]
fn virtual_binding_requires_the_exact_tensor_and_original_digest() {
    use std::io::Write;
    let tensor = TensorDescriptor {
        name: "x".into(),
        dimensions: vec![1],
        quantization: Q::F32,
        relative_offset: 0,
        byte_len: 4,
    };
    let entry = NanoTensorSource {
        tensor: &tensor,
        member: 1,
        local: 2,
        global: 8,
        digest: Sha256::digest(b"abcd").into(),
    };
    let set = NanoGgufSet {
        members: vec![(6, [1; 32]), (6, [2; 32])],
        length: 12,
        digest: ContentHash::new(SchemaId::new("gguf-set", 1).unwrap(), [7; 32]),
        chunks: None,
        inputs: Vec::new(),
        entries: BTreeMap::from([("x", entry)]),
    };
    let id = set.identity();
    assert_eq!(
        set.resolve(id, "x", 8, 4, &[1], Q::F32)
            .unwrap()
            .local_offset(),
        2
    );
    for (identity, name, offset, len, dim, q) in [
        (
            (
                12,
                &ContentHash::new(SchemaId::new("gguf-set", 1).unwrap(), [6; 32]),
            ),
            "x",
            8,
            4,
            1,
            Q::F32,
        ),
        (
            (
                12,
                &ContentHash::new(SchemaId::new("gguf-artifact", 1).unwrap(), [7; 32]),
            ),
            "x",
            8,
            4,
            1,
            Q::F32,
        ),
        (id, "y", 8, 4, 1, Q::F32),
        (id, "x", 5, 4, 1, Q::F32),
        (id, "x", 8, 3, 1, Q::F32),
        (id, "x", 8, 4, 2, Q::F32),
        (id, "x", 8, 4, 1, Q::Bf16),
        (id, "x", u64::MAX, 4, 1, Q::F32),
    ] {
        assert!(set.resolve(identity, name, offset, len, &[dim], q).is_err());
    }
    let mut scratch = [0; 3];
    let entry = &set.entries["x"];
    let path = std::env::temp_dir().join(format!("tenta-nano-binding-{}", std::process::id()));
    let mut file = File::options()
        .create_new(true)
        .read(true)
        .write(true)
        .open(&path)
        .unwrap();
    file.write_all(b"--abcd").unwrap();
    entry.verify(&file, &mut scratch).unwrap();
    file.rewind().unwrap();
    file.write_all(b"------").unwrap();
    assert!(entry.verify(&file, &mut scratch).is_err());
    drop(file);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn upload_rechecks_the_bytes_and_stops_before_a_changed_second_leaf() {
    use std::io::Write;
    let path = std::env::temp_dir().join(format!("tenta-nano-upload-{}", std::process::id()));
    let mut writer = File::options()
        .create_new(true)
        .write(true)
        .open(&path)
        .unwrap();
    let data = vec![3; LEAF_BYTES + 4];
    writer.write_all(b"head").unwrap();
    writer.write_all(&data).unwrap();
    let input = File::open(&path).unwrap();
    let len = data.len() as u64;
    let tensor = TensorDescriptor {
        name: "x".into(),
        dimensions: vec![len / 4],
        quantization: Q::F32,
        relative_offset: 0,
        byte_len: len,
    };
    let entry = NanoTensorSource {
        tensor: &tensor,
        member: 1,
        local: 4,
        global: 12,
        digest: Sha256::digest(&data).into(),
    };
    let first = File::open(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml")).unwrap();
    let first_len = first.metadata().unwrap().len();
    let mut set = NanoGgufSet {
        members: vec![(first_len, [1; 32]), (len + 4, [2; 32])],
        length: first_len + len + 4,
        digest: ContentHash::new(SchemaId::new("gguf-set", 1).unwrap(), [7; 32]),
        inputs: vec![(&first, first_len), (&input, len + 4)],
        entries: BTreeMap::from([(
            "x",
            NanoTensorSource {
                global: first_len + 4,
                ..entry
            },
        )]),
        chunks: None,
    };
    let mut buf = vec![0; LEAF_BYTES];
    assert!(
        set.stream_authenticated(&mut buf, || false, |_, _, _| unreachable!())
            .is_err()
    );
    let one = set.verified_leaves(1).unwrap();
    assert_eq!(
        one,
        [data
            .chunks(LEAF_BYTES)
            .map(|leaf| Sha256::digest(leaf).into())
            .collect::<Vec<[u8; 32]>>()]
    );
    assert_eq!(set.verified_leaves(8).unwrap(), one);
    let mut out = vec![];
    set.stream_authenticated(
        &mut buf,
        || false,
        |source, offset, bytes| {
            assert_eq!(source.member(), 1);
            assert_eq!(offset, out.len() as u64);
            out.extend_from_slice(bytes);
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(out, data);
    assert_eq!(
        set.stream_authenticated(&mut buf, || false, |_, _, _| Err("device refused".into()))
            .unwrap_err(),
        "device refused"
    );
    let stop = std::cell::Cell::new(false);
    assert_eq!(
        set.stream_authenticated(
            &mut buf,
            || stop.get(),
            |_, offset, _| {
                assert_eq!(offset, 0);
                stop.set(true);
                Ok(())
            }
        )
        .unwrap_err(),
        "Nano upload cancelled"
    );
    writer.seek(SeekFrom::Start(len)).unwrap();
    writer.write_all(b"xxxx").unwrap();
    let mut seen = 0;
    assert_eq!(
        set.stream_authenticated(
            &mut buf,
            || false,
            |_, _, bytes| {
                seen += bytes.len();
                Ok(())
            }
        )
        .unwrap_err(),
        "Nano upload source changed"
    );
    assert_eq!(seen, LEAF_BYTES);
    assert!(set.verified_leaves(1).is_err());
    assert!(set.verified_leaves(8).is_err());
    assert!(
        set.stream_authenticated(&mut buf, || false, |_, _, _| unreachable!())
            .is_err()
    );
    drop(set);
    drop(input);
    drop(writer);
    std::fs::remove_file(path).unwrap();
}
