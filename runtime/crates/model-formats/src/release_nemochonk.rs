// =============================================================================
// File: release_nemochonk.rs
// Description: NemoChonk Nano's original safetensors release read as the document of its target: parameters, index, shards and tokenizer held to the one directory the producer published, each target tensor placed over the source ranges it comes from (ADR-0016 amendment of 2026-12-31).
// Example: let (document, files) = read(Path::new("NemoChonk-Nano-95B-A7B-Preview"))?;
// =============================================================================

//! **The directory** holds `params.json`, `tekken.json`, `consolidated.safetensors.index.json` and the shards the index
//! names, and no `config.json`. `params.json` must say what [`PARAMETERS`] says, key by key. The shards must hold exactly
//! the tensors that [`place`] asks for over the target's, the draft head's and the vision tower's layouts, each in the
//! producer's type and shape. The head, the tower and the `qscale_weight` tensors are part of the release's identity and
//! no part of the target.
//!
//! **The map.** The producer counts sublayers. A recurrence `M` or an attention `*` opens a block. Experts `E` keep that
//! sublayer's number, a dense feed-forward `-` has the next one. A matrix keeps its BF16 bits and an expert its MXFP4
//! codes and scales. The rows of a recurrence's keys, values and betas are ordered by head, then update; the target orders
//! them by update, then head ([`by_update`]). Small tensors become F32 ([`Rule`]).
//!
//! **What is not applied.** `params.json` declares FP8 E4M3 for some matrices and its scales are in the shards. The target
//! holds the stored BF16 numbers, and [`DECLARED_FORMAT_KEY`] says what was declared.

use std::collections::BTreeMap;
use std::fs::File;
use std::io::{self, Read};
use std::path::Path;

use tenta_execution_artifact::{
    ChunkDigest, NANO_MTP_TENSORS, NEMOCHONK_RELEASE_SHARDS, NanoFileRole, NanoMtpHead,
    NanoRelease, nano_mtp_tensor_name, release_storage,
};

use super::nemochonk_values::Rule;
use super::{
    Backing, FourBit, Metadata, ReleaseError, ReleaseFiles, Segment, Shard, header_of, holds_file,
    json_of, object, refused,
};
use crate::gguf::{
    GgufDocument, GgufHeader, MetadataArray, QuantizationType, TensorDescriptor, ValueType,
};
use crate::json::{JsonValue, member};
use crate::nemochonk::{layer_widths, layout, target_rule};
use crate::safetensors::{SafetensorsDtype as Dtype, SafetensorsLimits, read_retained_directory};

#[path = "release_nemochonk_admit.rs"]
mod admit;
#[path = "release_nemochonk_tekken.rs"]
mod tekken;
#[cfg(test)]
#[path = "release_nemochonk_tests.rs"]
mod tests;

const PARAMS: &str = "params.json";
const TOKENIZER: &str = "tekken.json";
const INDEX: &str = "consolidated.safetensors.index.json";

/// The most bytes each file beside the shards may have.
const PARAMS_BYTES: u64 = 1 << 20;
const TOKENIZER_BYTES: u64 = 64 << 20;
const INDEX_BYTES: u64 = 16 << 20;
/// The most tensors the index may name.
const INDEX_ENTRIES: usize = 65_536;
/// A shard's bounds. One of this release names 22,578 tensors, more than other formats' files may.
const SHARD_LIMITS: SafetensorsLimits = SafetensorsLimits {
    header_bytes: 16 << 20,
    tensors: 32_768,
    tensor_dimensions: 8,
    metadata_entries: 1_024,
    name_bytes: 4_096,
    number_bytes: 65_536,
};

/// The key under which the document says which weight format the producer declares beside the stored numbers.
const DECLARED_FORMAT_KEY: &str = "tentaforge.release.declared_weight_format";

/// The sublayers in order: `M` a recurrence, `*` an attention, `E` experts, `-` a dense feed-forward.
const PATTERN: &str = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";

/// **What `params.json` says**, whole: a key more or fewer, or another value, is another model or another recipe.
const PARAMETERS: &str = r#"{
"dim":3072,"n_layers":72,"head_dim":256,"hidden_dim":12288,"n_heads":16,"n_kv_heads":1,"rope_theta":10000.0,
"norm_eps":1e-05,"vocab_size":262144,"tied_embeddings":false,"max_position_embeddings":1048576,
"ragged_attention":null,"nope":"nope","softmax_tanh_gating":null,"llama_4_scaling":null,"q_lora_rank":null,
"qk_rope_head_dim":null,"qk_nope_head_dim":null,"kv_lora_rank":null,"v_head_dim":null,"ssmax_scaling":false,
"lerope":false,"yarn":null,"kv_sharing":null,"layer_naming_convention":"megatron","ffn_type":"squared_relu",
"squared_relu_tanh_clamp_scale":16.0,"unemb_logits_in_fp32":true,
"hybrid_layer_pattern":"M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
"dsa":{"topk":2048,"n_heads":4,"head_dim":128,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,
"norm_eps":1e-06,"fp8_indexer":true,"fp8_kv_cache":true,
"sharing":"off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,off,off,full,off,off,off,off,off,off,full,off,off,off,off,off,off,off"},
"moe":{"expert_parallel":1,"expert_model_parallel":1,"route_every_n":1,"first_k_dense_replace":0,"num_experts":512,
"num_experts_per_tok":10,"num_expert_groups":1,"num_expert_groups_per_tok":1,"routed_scale":3.16,
"expert_hidden_dim":4096,"num_shared_experts":1,"expert_latent_dim":768,"expert_latent_rms_norm":true,
"shortcut_moe_pos1":true,"experts_fake_quant":"mxfp4","renorm_strategy":"NORMALIZED_SIGMOID",
"use_load_balancing_bias":true,"router_bias_space":"score"},
"vision_encoder":{"image_token_id":10,"image_break_token_id":12,"image_end_token_id":13,"intermediate_size":6144,
"num_hidden_layers":30,"num_attention_heads":16,"mm_projector_id":"patch_merge","spatial_merge_size":2,
"hidden_size":2048,"num_channels":3,"image_size":1540,"max_image_size":1540,"patch_size":14,"rope_theta":10000.0,
"add_pre_mm_projector_layer_norm":true,"adapter_bias":false,"projector_gelu_tanh_approximate":true},
"mtp":{"n_layers":1,"depth":3,"ragged_attention":null,"target_activation_layers":"-1","norm_strategy":"megatron",
"dspark":null,"is_moe":true,"nope":"nope","shortcut_moe":true,"dsa":{"topk":2048,"n_heads":4,"head_dim":128,
"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-06,"sharing":null,"fp8_indexer":true,
"fp8_kv_cache":false}},
"gdp":{"n_qk_heads":24,"n_v_heads":24,"qk_head_dim":128,"v_head_dim":64,"conv_kernel_size":4,"output_gate":"mamba2",
"decay":{"activation":"softplus","lower_bound":null},"num_householder":3},
"residual":{"residual_discount":null,"wide_residual":{"num_residuals":3,"wide_embedding":false,"write_init_scale":0.01,
"retention":{"init":0.999,"max_forget":0.1}}},
"quantization":{"qscheme_act":"BLOCK","qformat_weight":"fp8_e4m3","qdynamic_act":true,"qscheme_weight":"BLOCK",
"use_ue8m0_for_qscales":true,"block_size_out":1,"block_size_in":32,"quantize_kv_a":false,"qformat_act":"fp8_e4m3",
"quantize_attn_projections":true,"quantize_indexer_q_projection":true},
"converted":{"PackMxfp4RoutedExperts":true}}"#;

/// Whether a directory holds the three files that make it a candidate.
pub(super) fn is_candidate(directory: &Path) -> io::Result<bool> {
    for name in [PARAMS, TOKENIZER, INDEX] {
        if !holds_file(directory, name)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// **Whether a directory is read by this road**: a candidate, refused when it also holds another family's configuration.
pub(super) fn is_release(directory: &Path) -> Result<bool, ReleaseError> {
    let there = |held: io::Result<bool>| held.map_err(|e| ReleaseError::Io(directory.into(), e));
    if !there(is_candidate(directory))? {
        return Ok(false);
    }
    if there(holds_file(directory, "config.json"))? {
        return Err(refused(format!(
            "the directory holds both config.json and {PARAMS} with {INDEX}: two releases, or one that says twice what it is"
        )));
    }
    Ok(true)
}

/// The release's header and bytes, no tensor read.
pub(super) fn open(directory: &Path) -> Result<(GgufHeader, ReleaseFiles), ReleaseError> {
    let parts = Parts::of(directory)?;
    let header = header_of(parts.metadata, parts.tensors, &parts.files);
    Ok((header, parts.files))
}

/// The release admitted: every byte of every file read once and bound to the identity the document carries.
pub(super) fn read(directory: &Path) -> Result<(GgufDocument, ReleaseFiles), ReleaseError> {
    Parts::of(directory)?.admit()
}

/// The release's tokenizer alone, as a document without tensors, and the bytes it was read from.
pub(super) fn tokenizer(directory: &Path) -> Result<(Metadata, Vec<u8>), ReleaseError> {
    let bytes = read_bounded(directory, TOKENIZER, TOKENIZER_BYTES)?;
    let mut metadata = Metadata::default();
    tekken::tekken_tokenizer(&bytes, &mut metadata)?;
    Ok((metadata, bytes))
}

/// One tensor of a shard: its first byte in the file, its length and its type.
#[derive(Clone, Debug)]
struct Source {
    name: String,
    shard: usize,
    offset: u64,
    length: u64,
    dtype: Dtype,
    shape: Vec<u64>,
}

/// One of the head's 27 tensors. Its offsets address only the head's image.
#[derive(Debug)]
struct Prediction {
    segments: Vec<Segment>,
    length: u64,
    leaves: Vec<ChunkDigest>,
}

/// The target's admission and the head derived during the same reads.
#[derive(Clone, Debug)]
pub(super) struct AdmittedNano {
    pub(super) release: NanoRelease,
    prediction: std::sync::Arc<[Prediction]>,
}

/// Two disjoint address spaces, with only the target in the document.
#[derive(Debug)]
struct Streams {
    tensors: Vec<TensorDescriptor>,
    segments: Vec<Segment>,
    total: u64,
    prediction: Vec<Prediction>,
}

/// The release opened and held to its map, before its tensors are read.
struct Parts {
    metadata: Metadata,
    tensors: Vec<TensorDescriptor>,
    files: ReleaseFiles,
    prediction: Vec<Prediction>,
    /// Every byte of each shard before its data.
    headers: Vec<Vec<u8>>,
    /// Every tensor of the shards, by shard and offset.
    sources: Vec<Source>,
    /// The files beside the shards, in the identity's order.
    beside: [(NanoFileRole, Vec<u8>); 3],
}

impl Parts {
    fn of(directory: &Path) -> Result<Self, ReleaseError> {
        let parameters = read_bounded(directory, PARAMS, PARAMS_BYTES)?;
        check_parameters(&parameters)?;
        let index = read_bounded(directory, INDEX, INDEX_BYTES)?;
        let named = named_shards(&index)?;
        let (mut shards, mut headers, mut sources) = (Vec::new(), Vec::new(), Vec::new());
        for (shard, (name, listed)) in named.into_iter().enumerate() {
            let (path, file) = open_regular(directory, &name)?;
            let (length, header, tensors) = read_retained_directory(&file, SHARD_LIMITS)
                .map_err(|error| ReleaseError::Safetensors(name.clone(), error))?;
            let mut held: Vec<&str> = tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            held.sort_unstable();
            if held != listed.iter().map(String::as_str).collect::<Vec<_>>() {
                return Err(refused(format!(
                    "{name} does not hold exactly the tensors the index places in it"
                )));
            }
            let first = header.len() as u64;
            sources.extend(tensors.into_iter().map(|tensor| Source {
                name: tensor.name,
                shard,
                offset: first + tensor.relative_offset,
                length: tensor.byte_len,
                dtype: tensor.dtype,
                shape: tensor.shape,
            }));
            headers.push(header);
            shards.push(Shard { path, file, length });
        }
        sources.sort_by_key(|source| (source.shard, source.offset));
        let Streams {
            tensors,
            segments,
            total,
            prediction,
        } = target_of(&sources)?;
        let (tokenizer_metadata, tokenizer) = tokenizer(directory)?;
        let mut metadata = target_metadata();
        metadata.entries.extend(tokenizer_metadata.entries);
        metadata.arrays.extend(tokenizer_metadata.arrays);
        Ok(Self {
            metadata,
            tensors,
            prediction,
            files: ReleaseFiles {
                shards,
                segments,
                total,
                nano: None,
            },
            headers,
            sources,
            beside: [
                (NanoFileRole::Index, index),
                (NanoFileRole::Parameters, parameters),
                (NanoFileRole::Tokenizer, tokenizer),
            ],
        })
    }
}

/// A file of the directory, opened, once it is known to be a regular one.
fn open_regular(directory: &Path, name: &str) -> Result<(std::path::PathBuf, File), ReleaseError> {
    let path = directory.join(name);
    let opened = path.metadata().and_then(|metadata| {
        if metadata.is_file() {
            File::open(&path)
        } else {
            Err(io::Error::other("not a regular file"))
        }
    });
    match opened {
        Ok(file) => Ok((path, file)),
        Err(error) => Err(ReleaseError::Io(path, error)),
    }
}

/// A whole file of at most `limit` bytes.
fn read_bounded(directory: &Path, name: &str, limit: u64) -> Result<Vec<u8>, ReleaseError> {
    let (path, file) = open_regular(directory, name)?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| ReleaseError::Io(path, error))?;
    if bytes.is_empty() || bytes.len() as u64 > limit {
        return Err(refused(format!(
            "{name} is empty or longer than {limit} bytes"
        )));
    }
    Ok(bytes)
}

/// The shards the index names, sorted, each with its tensors' names, sorted.
fn named_shards(index: &[u8]) -> Result<Vec<(String, Vec<String>)>, ReleaseError> {
    let index = json_of(index, INDEX)?;
    let index = object(&index, INDEX)?;
    if let Some((unknown, _)) = index
        .iter()
        .find(|(key, _)| !matches!(key.as_str(), "metadata" | "weight_map"))
    {
        return Err(refused(format!("{INDEX} holds an unknown key {unknown:?}")));
    }
    let map = member(index, "weight_map")
        .and_then(JsonValue::as_object)
        .filter(|map| (1..=INDEX_ENTRIES).contains(&map.len()))
        .ok_or_else(|| {
            refused(format!(
                "{INDEX} has no `weight_map` of 1 to {INDEX_ENTRIES} tensors"
            ))
        })?;
    let mut shards: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (tensor, shard) in map {
        let plain = |name: &&str| {
            name.ends_with(".safetensors")
                && !name.starts_with('.')
                && !name.contains(['/', '\\', ':', '\0'])
        };
        let shard = shard.as_text().filter(plain).ok_or_else(|| {
            refused(format!(
                "{INDEX} places {tensor:?} in no safetensors file of the directory"
            ))
        })?;
        shards.entry(shard).or_default().push(tensor.clone());
        if shards.len() > NEMOCHONK_RELEASE_SHARDS {
            return Err(refused(format!(
                "{INDEX} names more than {NEMOCHONK_RELEASE_SHARDS} shards"
            )));
        }
    }
    Ok(shards
        .into_iter()
        .map(|(shard, mut tensors)| {
            tensors.sort_unstable();
            (shard.to_owned(), tensors)
        })
        .collect())
}

fn check_parameters(bytes: &[u8]) -> Result<(), ReleaseError> {
    same(
        &json_of(PARAMETERS.as_bytes(), PARAMS)?,
        &json_of(bytes, PARAMS)?,
        PARAMS,
    )
}

/// The exact value of a JSON number: whether it is negative, its digits without zeros at either end and the power of ten
/// of the last one. Two spellings of one value give the same answer, and two values never do, however near they are.
/// `None` for a power past `i64`.
fn decimal(lexeme: &str) -> Option<(bool, String, i64)> {
    let unsigned = lexeme.strip_prefix('-');
    let (mantissa, power) = unsigned
        .unwrap_or(lexeme)
        .split_once(['e', 'E'])
        .unwrap_or((unsigned.unwrap_or(lexeme), "0"));
    let (whole, fraction) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let digits = format!("{whole}{fraction}");
    let kept = digits.trim_end_matches('0');
    let significant = kept.trim_start_matches('0');
    if significant.is_empty() {
        return Some((false, String::new(), 0));
    }
    let power = power
        .parse::<i64>()
        .ok()?
        .checked_sub(i64::try_from(fraction.len()).ok()?)?
        .checked_add(i64::try_from(digits.len() - kept.len()).ok()?)?;
    Some((unsigned.is_some(), significant.to_owned(), power))
}

/// Holds a value to the expected one and names the first place that differs.
fn same(expected: &JsonValue, found: &JsonValue, at: &str) -> Result<(), ReleaseError> {
    let equal = match (expected, found) {
        (JsonValue::Object(expected), JsonValue::Object(found)) => {
            if let Some((unknown, _)) = found
                .iter()
                .find(|(key, _)| member(expected, key).is_none())
            {
                return Err(refused(format!("{at} holds an unknown key {unknown:?}")));
            }
            for (key, value) in expected {
                let held =
                    member(found, key).ok_or_else(|| refused(format!("{at} holds no {key:?}")))?;
                same(value, held, &format!("{at}: {key}"))?;
            }
            true
        }
        (JsonValue::Number(expected), JsonValue::Number(found)) => {
            decimal(expected.lexeme()).is_some_and(|value| decimal(found.lexeme()) == Some(value))
        }
        (JsonValue::Text(expected), JsonValue::Text(found)) => expected == found,
        (JsonValue::Bool(expected), JsonValue::Bool(found)) => expected == found,
        (JsonValue::Null, JsonValue::Null) => true,
        _ => false,
    };
    if equal {
        Ok(())
    } else {
        Err(refused(format!(
            "{at} is not the value of NemoChonk Nano's release"
        )))
    }
}

/// The target's keys, as its GGUF spells them: [`PARAMETERS`] leaves none of them open.
fn target_metadata() -> Metadata {
    let mut metadata = Metadata::default();
    metadata.text("general.architecture", "nemochonk");
    let key = |name: &str| format!("nemochonk.{name}");
    for (name, value) in [
        ("block_count", 40),
        ("context_length", 1_048_576),
        ("embedding_length", 3_072),
        ("vocab_size", 262_144),
        ("attention.head_count", 16),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2_048),
        ("expert_count", 512),
        ("expert_used_count", 10),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", 768),
        ("ssm.conv_kernel", 4),
        ("ssm.group_count", 24),
        ("ssm.state_size", 128),
        ("ssm.time_step_rank", 24),
        ("ssm.inner_size", 1_536),
        ("hyper_connection.count", 3),
    ] {
        metadata.unsigned(&key(name), value);
    }
    for (name, value) in [
        ("rope.freq_base", 10_000.0),
        ("attention.layer_norm_rms_epsilon", 1e-5),
        ("attention.layer_norm_epsilon", 1e-6),
        ("expert_weights_scale", 3.16),
    ] {
        metadata.float(&key(name), value);
    }
    metadata.flag(&key("expert_weights_norm"), true);
    metadata.text(&key("router_bias_space"), "score");
    for (column, name) in [
        "attention.head_count_kv",
        "feed_forward_length",
        "expert_feed_forward_length",
    ]
    .into_iter()
    .enumerate()
    {
        let values = (0..40).map(|block| layer_widths(block)[column]).collect();
        metadata.array(&key(name), ValueType::Int32, MetadataArray::Int32(values));
    }
    metadata.text(DECLARED_FORMAT_KEY, "fp8_e4m3");
    metadata
}

/// How a target tensor comes from a tensor of the release.
#[derive(Clone, Copy)]
enum How {
    /// The stored BF16 matrix.
    Stored,
    /// The same, beside the producer's FP8 scales for it.
    Scaled,
    /// The stored matrix with its rows, this many a head and update, in the target's order.
    Rows(u64),
    /// F32 values of the stored BF16 numbers.
    Values(Rule),
    /// Stored F32 numbers.
    Wide,
    /// The three convolutions of a recurrence, one after another.
    Convolutions,
    /// One matrix of each of the 512 experts.
    Experts,
}

/// A target tensor's name within its block, the release's within its sublayer, and the way from one to the other.
type Entry = (&'static str, &'static str, How);

const RECURRENCE: [Entry; 11] = [
    ("attn_q.weight", "attention.wq.weight", How::Stored),
    ("attn_k.weight", "attention.wk.weight", How::Rows(128)),
    ("attn_v.weight", "attention.wv.weight", How::Rows(64)),
    ("attn_gate.weight", "attention.wo_gate.weight", How::Stored),
    ("attn_output.weight", "attention.wo.weight", How::Stored),
    ("ssm_alpha.weight", "attention.w_decay.weight", How::Stored),
    ("ssm_beta.weight", "attention.w_beta.weight", How::Rows(1)),
    ("ssm_conv1d.weight", "attention.", How::Convolutions),
    (
        "ssm_a.weight",
        "attention.decay.A_log",
        How::Values(Rule::MinusExp),
    ),
    (
        "ssm_dt.bias",
        "attention.decay.dt_bias",
        How::Values(Rule::Widen),
    ),
    (
        "ssm_norm.weight",
        "attention.o_norm.weight",
        How::Values(Rule::Widen),
    ),
];

const ATTENTION: [Entry; 11] = [
    ("attn_q.weight", "attention.wq.weight", How::Scaled),
    ("attn_k.weight", "attention.wk.weight", How::Scaled),
    ("attn_v.weight", "attention.wv.weight", How::Scaled),
    ("attn_output.weight", "attention.wo.weight", How::Scaled),
    (
        "indexer.attn_k.weight",
        "attention.indexer.wk.weight",
        How::Stored,
    ),
    (
        "indexer.attn_q_b.weight",
        "attention.indexer.wq_b.weight",
        How::Scaled,
    ),
    (
        "indexer.proj.weight",
        "attention.indexer.weights_proj.weight",
        How::Stored,
    ),
    (
        "indexer.k_norm.weight",
        "attention.indexer.k_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "indexer.k_norm.bias",
        "attention.indexer.k_norm.bias",
        How::Values(Rule::Widen),
    ),
    (
        "indexer.q_norm.weight",
        "attention.indexer.q_input_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "indexer.q_norm.bias",
        "attention.indexer.q_input_norm.bias",
        How::Values(Rule::Widen),
    ),
];

const MIXER: [Entry; 4] = [
    (
        "attn_norm.weight",
        "attention_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "hc_attn_read.weight",
        "attention_connection.reader.read_logit",
        How::Values(Rule::Sigmoid),
    ),
    (
        "hc_attn_write.weight",
        "attention_connection.writer.write_logit",
        How::Values(Rule::TwiceSigmoid),
    ),
    (
        "hc_attn_mix.weight",
        "attention_connection.writer.discount.retention_logit",
        How::Values(Rule::Retention),
    ),
];

const FEED_FORWARD: [Entry; 18] = [
    (
        "ffn_norm.weight",
        "ffn_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "hc_ffn_read.weight",
        "ffn_connection.reader.read_logit",
        How::Values(Rule::Sigmoid),
    ),
    (
        "hc_ffn_write.weight",
        "ffn_connection.writer.write_logit",
        How::Values(Rule::TwiceSigmoid),
    ),
    (
        "hc_ffn_mix.weight",
        "ffn_connection.writer.discount.retention_logit",
        How::Values(Rule::Retention),
    ),
    ("ffn_up.weight", "ffn.ffn.w1.weight", How::Scaled),
    ("ffn_down.weight", "ffn.ffn.w2.weight", How::Scaled),
    (
        "ffn_gate_inp.weight",
        "gate.weight",
        How::Values(Rule::Widen),
    ),
    ("exp_probs_b.bias", "router_biases", How::Wide),
    (
        "ffn_latent_down.weight",
        "routed_expert_down_proj.weight",
        How::Stored,
    ),
    (
        "ffn_latent_up.weight",
        "routed_expert_up_proj.weight",
        How::Stored,
    ),
    (
        "ffn_routed_norm.weight",
        "routed_expert_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "ffn_up_shexp.weight",
        "shared_experts.w1.weight",
        How::Scaled,
    ),
    (
        "ffn_down_shexp.weight",
        "shared_experts.w2.weight",
        How::Scaled,
    ),
    (
        "ffn_pre_exp_norm.weight",
        "shortcut_moe_pre_norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "hc_moe_read.weight",
        "shortcut_moe_reader.read_logit",
        How::Values(Rule::Sigmoid),
    ),
    ("ffn_up_exps.weight", "w1", How::Experts),
    ("ffn_down_exps.weight", "w2", How::Experts),
    // the draft head's own, whose release names stand outside its layer
    ("nextn.eh_proj.weight", "mtp_linear.weight", How::Scaled),
];

const GLOBAL: [Entry; 7] = [
    ("token_embd.weight", "tok_embeddings.weight", How::Stored),
    ("output.weight", "output.weight", How::Stored),
    (
        "output_norm.weight",
        "norm.weight",
        How::Values(Rule::Widen),
    ),
    (
        "hc_head_read.weight",
        "wide_residual_readout.read_logit",
        How::Values(Rule::Sigmoid),
    ),
    (
        "nextn.enorm.weight",
        "mtp_norm_e.weight",
        How::Values(Rule::Widen),
    ),
    (
        "nextn.hnorm.weight",
        "mtp_norm_h.weight",
        How::Values(Rule::Widen),
    ),
    (
        "nextn.shared_head_norm.weight",
        "mtp_norm.weight",
        How::Values(Rule::Widen),
    ),
];

/// The vision tower's tensors by the names of its GGUF: globals, then those of a layer.
const VISION: [(&str, &str); 6] = [
    (
        "mm.patch_merger.weight",
        "patch_merger.merging_layer.weight",
    ),
    ("mm.input_norm.weight", "pre_mm_projector_norm.weight"),
    ("v.pre_ln.weight", "vision_encoder.ln_pre.weight"),
    ("v.patch_embd.weight", "vision_encoder.patch_conv.weight"),
    ("mm.1.weight", "vision_language_adapter.w_in.weight"),
    ("mm.2.weight", "vision_language_adapter.w_out.weight"),
];
const VISION_LAYER: [(&str, &str); 9] = [
    ("attn_k.weight", "attention.wk.weight"),
    ("attn_q.weight", "attention.wq.weight"),
    ("attn_v.weight", "attention.wv.weight"),
    ("attn_out.weight", "attention.wo.weight"),
    ("ln1.weight", "attention_norm.weight"),
    ("ln2.weight", "ffn_norm.weight"),
    ("ffn_gate.weight", "feed_forward.w1.weight"),
    ("ffn_up.weight", "feed_forward.w3.weight"),
    ("ffn_down.weight", "feed_forward.w2.weight"),
];

/// Where a tensor of the release lies: its shard, first byte and length.
type Range = (usize, u64, u64);

/// Answers where the release's tensor of this name, type and shape lies, each asked for once.
type Find<'a> = dyn FnMut(&str, Dtype, &[u64]) -> Result<Range, ReleaseError> + 'a;

/// The producer's sublayer of each block's mixer and of its feed-forward, if it has one.
fn sublayers() -> Vec<(usize, usize)> {
    let mut blocks: Vec<(usize, usize)> = Vec::with_capacity(40);
    for (sublayer, kind) in PATTERN.bytes().enumerate() {
        match (kind, blocks.last_mut()) {
            // experts keep the number of the mixer before them
            (b'E', _) => {}
            (b'-', Some(block)) => block.1 = sublayer,
            _ => blocks.push((sublayer, sublayer)),
        }
    }
    blocks
}

/// **The pieces a tensor of a layout is made of, in order**, each with its length. `dimensions` are the target's, the
/// columns first.
fn place(
    rule: &str,
    dimensions: &[u64],
    (mixer, feed_forward): (&str, &str),
    find: &mut Find<'_>,
) -> Result<Vec<(u64, Backing)>, ReleaseError> {
    let columns = dimensions.first().copied().unwrap_or(0);
    let shape: Vec<u64> = dimensions.iter().rev().copied().collect();
    let recurrent = !rule.contains("nextn") && target_is_recurrent(dimensions, rule);
    let own: &[Entry] = if recurrent { &RECURRENCE } else { &ATTENTION };
    let tables = [
        (own, mixer),
        (&MIXER, mixer),
        (&FEED_FORWARD, feed_forward),
        (&GLOBAL, ""),
    ];
    let (prefix, name, how) = tables
        .into_iter()
        .find_map(|(table, prefix)| {
            let (_, name, how) = table.iter().find(|(target, ..)| *target == rule)?;
            Some((
                if name.starts_with("mtp_") { "" } else { prefix },
                *name,
                *how,
            ))
        })
        .ok_or_else(|| refused(format!("no tensor of the release gives {rule}")))?;
    let source = format!("{prefix}{name}");
    let stored = |(shard, offset, length): Range| vec![(length, Backing::Shard { shard, offset })];
    Ok(match how {
        How::Stored => stored(find(&source, Dtype::Bf16, &shape)?),
        How::Wide => stored(find(&source, Dtype::F32, &shape)?),
        How::Scaled => {
            let scales = source.replace(".weight", ".qscale_weight");
            find(&scales, Dtype::F32, &[shape[0], columns / 32])?;
            stored(find(&source, Dtype::Bf16, &shape)?)
        }
        How::Rows(rows) => {
            let range = find(&source, Dtype::Bf16, &shape)?;
            vec![(
                range.2,
                Backing::Joined(by_update(range, rows * columns * 2)),
            )]
        }
        How::Values(rule) => {
            let shape = if rule == Rule::Retention {
                &shape[..1]
            } else {
                &shape[..]
            };
            let range = find(&source, Dtype::Bf16, shape)?;
            let length = dimensions.iter().product::<u64>() * 4;
            vec![(
                length,
                Backing::Values {
                    rule,
                    pieces: vec![range],
                },
            )]
        }
        How::Convolutions => {
            let mut pieces = vec![find(
                &format!("{source}q_conv1d.weight"),
                Dtype::Bf16,
                &[3072, 4],
            )?];
            for (name, rows) in [("k", 128), ("v", 64)] {
                let name = format!("{source}{name}_conv1d.weight");
                pieces.extend(by_update(
                    find(&name, Dtype::Bf16, &[72 * rows, 4])?,
                    rows * 8,
                ));
            }
            let length = dimensions.iter().product::<u64>() * 4;
            vec![(
                length,
                Backing::Values {
                    rule: Rule::Widen,
                    pieces,
                },
            )]
        }
        How::Experts => {
            let rows = shape[1];
            let mut pieces = Vec::with_capacity(512);
            for expert in 0..shape[0] {
                let name = format!("{prefix}experts.{expert}.{name}");
                let codes = find(&format!("{name}.weight"), Dtype::U8, &[rows, columns / 2])?;
                let scales = find(
                    &format!("{name}.weight_scale"),
                    Dtype::U8,
                    &[rows, columns / 32],
                )?;
                pieces.push((
                    codes.2 + scales.2,
                    Backing::FourBit {
                        kind: FourBit::Mxfp4,
                        codes: (codes.0, codes.1),
                        scales: (scales.0, scales.1),
                    },
                ));
            }
            pieces
        }
    })
}

/// Whether a mixer's tensor is a recurrence's: the widths of its projections and the names of its own.
fn target_is_recurrent(dimensions: &[u64], rule: &str) -> bool {
    match rule {
        "attn_q.weight" => dimensions == [3072, 3072],
        "attn_k.weight" => dimensions == [3072, 9216],
        "attn_v.weight" => dimensions == [3072, 4608],
        "attn_output.weight" => dimensions == [1536, 3072],
        other => other.starts_with("ssm_") || other == "attn_gate.weight",
    }
}

/// **Rows by head, then update, read by update, then head**: 24 heads of three updates, `length` bytes each.
fn by_update((shard, offset, whole): Range, length: u64) -> Vec<Range> {
    debug_assert_eq!(whole, 72 * length);
    (0..72)
        .map(|row| (shard, offset + (3 * (row % 24) + row / 24) * length, length))
        .collect()
}

/// The two streams, from exactly the release's tensors.
fn target_of(sources: &[Source]) -> Result<Streams, ReleaseError> {
    let mut left: BTreeMap<&str, &Source> = BTreeMap::new();
    for source in sources {
        if left.insert(&source.name, source).is_some() {
            return Err(refused(format!("two shards hold {:?}", source.name)));
        }
    }
    let mut find = |name: &str, dtype: Dtype, shape: &[u64]| {
        let source = left
            .remove(name)
            .ok_or_else(|| refused(format!("the release holds no {name:?}")))?;
        if source.dtype != dtype || source.shape != shape {
            return Err(refused(format!(
                "{name:?} is {:?} {:?}, not {dtype:?} {shape:?}",
                source.dtype, source.shape
            )));
        }
        Ok((source.shard, source.offset, source.length))
    };
    let (placed, prediction) = place_all(&mut find)?;
    if let Some(name) = left.keys().next() {
        return Err(refused(format!(
            "the release holds an unknown tensor {name:?}"
        )));
    }
    let (mut tensors, mut segments, mut end) = (Vec::new(), Vec::new(), 0_u64);
    for (name, dimensions, pieces) in placed {
        end = end.next_multiple_of(super::SEGMENT_ALIGNMENT);
        let start = end;
        for (length, backing) in pieces {
            segments.push(Segment {
                start: end,
                length,
                backing,
            });
            end += length;
        }
        let quantization = match release_storage(&name, dimensions.len(), dimensions[0]) {
            0 => QuantizationType::F32,
            30 => QuantizationType::Bf16,
            _ => QuantizationType::Mxfp4,
        };
        tensors.push(TensorDescriptor {
            name,
            dimensions,
            quantization,
            relative_offset: start,
            byte_len: end - start,
        });
    }
    Ok(Streams {
        tensors,
        segments,
        total: end,
        prediction,
    })
}

/// A target tensor's name, its dimensions and its pieces.
type Placed = (String, Vec<u64>, Vec<(u64, Backing)>);

/// The head shares the embedding and output with the target. Only its own block occupies its image.
fn prediction_of(find: &mut Find<'_>) -> Result<Vec<Prediction>, ReleaseError> {
    let head = NanoMtpHead::from_release().map_err(|e| refused(e.to_string()))?;
    let image = head.tensors();
    let mut directory = layout("mtp");
    if image.len() != NANO_MTP_TENSORS.len() {
        return Err(refused("the prediction head has an incomplete layout"));
    }
    let mut prediction = Vec::with_capacity(image.len());
    for ((name, start, geometry), (rule, shape)) in image.into_iter().zip(NANO_MTP_TENSORS) {
        let key = nano_mtp_tensor_name(rule);
        if name != rule || directory.remove(&key).as_deref() != Some(shape) {
            return Err(refused(format!("the two layouts disagree on {key}")));
        }
        let pieces = place(rule, shape, ("mtp_layers.0.", "mtp_layers.0."), find)?;
        let mut at = start;
        let mut segments = Vec::with_capacity(pieces.len());
        for (length, backing) in pieces {
            segments.push(Segment {
                start: at,
                length,
                backing,
            });
            at = at
                .checked_add(length)
                .ok_or_else(|| refused("the prediction head is too long"))?;
        }
        if at - start != geometry.bytes() {
            return Err(refused(format!(
                "the placed bytes of {key} disagree with its rows"
            )));
        }
        prediction.push(Prediction {
            segments,
            length: geometry.bytes(),
            leaves: Vec::new(),
        });
    }
    if !directory
        .keys()
        .map(String::as_str)
        .eq(["output.weight", "token_embd.weight"])
    {
        return Err(refused(
            "the prediction head must share just the embedding and the output",
        ));
    }
    Ok(prediction)
}

/// Ask `find` once per source. Only the target's tensors enter the main directory.
fn place_all(find: &mut Find<'_>) -> Result<(Vec<Placed>, Vec<Prediction>), ReleaseError> {
    let blocks = sublayers();
    let mut placed = Vec::with_capacity(1_048);
    for (name, dimensions) in layout("target") {
        let (block, rule) =
            target_rule(&name).ok_or_else(|| refused(format!("{name} is no target tensor")))?;
        let (mixer, feed_forward) = block.map_or((0, 0), |block| blocks[block]);
        let prefixes = (
            format!("layers.{mixer}."),
            format!("layers.{feed_forward}."),
        );
        let pieces = place(rule, &dimensions, (&prefixes.0, &prefixes.1), find)?;
        placed.push((name, dimensions, pieces));
    }
    let prediction = prediction_of(find)?;
    for (name, dimensions) in layout("vision") {
        let named = |table: &[(&str, &str)], name: &str| {
            let found = table.iter().find(|(target, _)| *target == name)?;
            Some(found.1.to_owned())
        };
        let source = match name
            .strip_prefix("v.blk.")
            .and_then(|rest| rest.split_once('.'))
        {
            Some((layer, part)) => named(&VISION_LAYER, part)
                .map(|part| format!("vision_encoder.transformer.layers.{layer}.{part}")),
            None => named(&VISION, &name),
        };
        // the row that breaks an image's lines is a row of the token embedding
        if let Some(source) = source {
            let shape: Vec<u64> = dimensions.iter().rev().copied().collect();
            find(&source, Dtype::Bf16, &shape)?;
        } else if name != "v.token_embd.img_break" {
            return Err(refused(format!("no tensor of the release gives {name}")));
        }
    }
    Ok((placed, prediction))
}
