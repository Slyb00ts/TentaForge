// =============================================================================
// File: release_qwen4.rs
// Description: The release door's Qwen4 MoE family (`qwen4_moe_text`, profile kind 14, ADR-0068 amendment of 2026-12-09): `config.json`'s text model under the `qwen4exp.*` keys the GGUF reader reads, every text tensor under the name `read_qwen4exp` expects in the encoding its shard stores (MLX affine matrices as their three tensors, each module's width and group held to `config.json`'s declaration), the n-gram hash's buffers read from the release's own tensors, and the n-gram table's row shards joined into the one table they are.
// Example: let (document, files) = read_release(Path::new("Qwen4-35B-A3B-oQ4e-mtp"))?; let model = read_qwen4exp(&document)?;
// =============================================================================

//! **What is read** (the bar release `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`, its headers read on 2026-12-09, beside
//! `Qwen/Qwen4-35B-A3B`'s BF16 checkpoint): a `config.json` of `model_type` `qwen4_moe` whose `text_config` is
//! `qwen4_moe_text`, and shards naming the text model under `language_model.model.` (MLX), `model.language_model.`
//! (Hugging Face) or `model.` (`mlx-lm`), the head under `language_model.lm_head.` or `lm_head.`, the prediction block
//! under `mtp.`, the vision tower set aside.
//!
//! **The keys** are the ones llama.cpp's converter writes for the family (`qwen4exp.rs`'s list), each from its own field:
//! `num_hidden_layers` (plus `mtp_num_hidden_layers` where the release carries the `mtp.` block), `hidden_size`,
//! `max_position_embeddings`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `rope_parameters`
//! (`rope_theta`, `partial_rotary_factor`, `mrope_section`), `rms_norm_eps`, the linear attention's
//! `linear_{key,value}_head_dim`, `linear_num_{key,value}_heads` and `linear_conv_kernel_dim`, `layer_types`,
//! `full_attention_interval`, `num_experts`, `num_experts_per_tok`, `moe_intermediate_size`,
//! `shared_expert_intermediate_size`, `hc_count`, `hc_lowrank`, the indexer's `indexer_n_heads`, `indexer_head_dim`,
//! `indexer_budget`, `indexer_compress_ratio` (one key head: `indexer_kv_heads` 1), and the n-gram layer's
//! `ple_layer_ids` (one, counted from one), `ngram_size`, `heads_per_ngram`, `ple_conv_kernel_size`, `ple_embed_dim`
//! (a head's row is it over the heads), `eos_token_id` and the release's `image_token_id`. The document states
//! `qwen4exp.tensor_form = hugging-face`: the tensors are the checkpoint's, none of llama.cpp's transformations applied.
//!
//! **The n-gram hash is the release's own** (ADR-0068 amendment of 2026-12-08, decision 1): its I64 tensors
//! `ple_embedding.layer_multipliers`, `ngram_heads_offsets` and `ngram_heads_vocab_sizes`, read here and written as the
//! GGUF's `ple.layer_multipliers`, `ple.head_offsets` and `ple.head_vocab_sizes`. A release without them (the plain
//! `mlx-community/Qwen4-35B-A3B-4bit`) is refused by name: the buffers are never derived from a seed. The table's
//! `ngram_embedding.weight_scale` (`BF16 [1]`, one in the bar release) is read and must be exactly one: a table whose
//! rows another factor scales is refused by name, never served unscaled.
//!
//! **The table** is published as `ngram_embedding.shards.<p>` (MLX) or `ngram_embedding.shard_<p>.weight` (BF16): row
//! shards of equal rows, in order. The door names them the one tensor `per_layer_token_embd.weight` (with its `.scales`
//! and `.biases` where affine), each part a run of the shards' ranges in the virtual stream (`Backing::Joined`), no byte
//! moved; the reader then sees one `[width, rows]` table.
//!
//! **The encodings** are the shards': an MLX affine matrix stays its `U32` code words (read as `I32`), its scales and
//! its biases, the module's width and group (`config.json`'s `quantization`, a module's own entry over the default) held
//! to the stored shapes, a disagreement refused; `BF16`, `F16` and `F32` as stored. Every shape is the shard's, reversed
//! (the reader matches a convolution's `[channels, kernel, 1]` and the shared expert gate's `[1, hidden]` to its rules
//! with their extents of one set aside).
//!
//! **The tokenizer**, by the release's files: the bar release ships `tiktoken.model` and remote code, no
//! `tokenizer.json`, so its tokenizer is read by the tiktoken road (`release_tiktoken.rs`); a release with no rank file
//! carries no `tokenizer.*` key.

use std::fs::File;
use std::path::Path;

use crate::gguf::{MetadataArray, QuantizationType, ValueType};
use crate::json::{JsonValue, member};
use crate::safetensors::{SafetensorsDtype, SafetensorsLimits, read_safetensors_directory};

use super::tiktoken;
use super::{
    Backing, Metadata, Placed, ReleaseError, ReleaseParts, Shard, card_base_models, float_of,
    lay_out, narrow, object, refused, required_float, required_unsigned, shard_names, text_of,
    unsigned_of,
};

#[cfg(windows)]
use crate::admitted::positional::AdmittedFileExt as FileExt;
#[cfg(unix)]
use std::os::unix::fs::FileExt;

/// The text model's `model_type` this door reads.
pub(super) const TEXT_MODEL_TYPE: &str = "qwen4_moe_text";

/// The prefixes a release names its text model's tensors under: MLX's, Hugging Face's, `mlx-lm`'s.
const TEXT_PREFIXES: [&str; 3] = ["language_model.model.", "model.language_model.", "model."];
/// The prefixes of its head.
const HEAD_PREFIXES: [&str; 2] = ["language_model.lm_head.", "lm_head."];
/// The prefix of its prediction block.
const PREDICTION_PREFIX: &str = "mtp.";
/// The prefixes of the vision tower, set aside.
const TOWER_PREFIXES: [&str; 4] = [
    "vision_tower.",
    "visual.",
    "model.visual.",
    "model.vision_tower.",
];

/// The n-gram layer's tensors under the table layer's `ple.ple_embedding.`.
const LAYER_MULTIPLIERS: &str = "ple_embedding.layer_multipliers";
const HEAD_OFFSETS: &str = "ple_embedding.ngram_heads_offsets";
const HEAD_SIZES: &str = "ple_embedding.ngram_heads_vocab_sizes";
const TABLE_SCALE: &str = "ple_embedding.ngram_embedding.weight_scale";
/// The table's tensor in the document.
const TABLE: &str = "per_layer_token_embd";

/// Every module of a block, published (after `layers.<n>.`) and as `read_qwen4exp` names it (after `blk.<n>.`).
const LAYER_MODULES: [(&str, &str); 35] = [
    ("attn_hyper_connection.hc_norm", "hc_attn_norm"),
    ("attn_hyper_connection.input_mix_weight_up", "hc_attn_up"),
    (
        "attn_hyper_connection.input_mix_weight_down",
        "hc_attn_down",
    ),
    (
        "attn_hyper_connection.block_inject_weight",
        "hc_attn_inject",
    ),
    ("mlp_hyper_connection.hc_norm", "hc_ffn_norm"),
    ("mlp_hyper_connection.input_mix_weight_up", "hc_ffn_up"),
    ("mlp_hyper_connection.input_mix_weight_down", "hc_ffn_down"),
    ("mlp_hyper_connection.block_inject_weight", "hc_ffn_inject"),
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("self_attn.q_norm", "attn_q_norm"),
    ("self_attn.k_norm", "attn_k_norm"),
    ("self_attn.indexer.index_qk_proj", "indexer.qk_proj"),
    ("self_attn.indexer.q_layernorm", "indexer.q_norm"),
    ("self_attn.indexer.k_layernorm", "indexer.k_norm"),
    ("linear_attn.in_proj_qkv", "attn_qkv"),
    ("linear_attn.in_proj_z", "attn_gate"),
    ("linear_attn.in_proj_b", "ssm_beta"),
    ("linear_attn.in_proj_a", "ssm_alpha"),
    ("linear_attn.conv1d", "ssm_conv1d"),
    ("linear_attn.norm", "ssm_norm"),
    ("linear_attn.out_proj", "ssm_out"),
    ("ple.key_proj", "ple_key"),
    ("ple.value_proj", "ple_value"),
    ("ple.norm_key", "ple_norm_key"),
    ("ple.norm_query", "ple_norm_query"),
    ("ple.norm_conv", "ple_norm_conv"),
    ("ple.conv1d", "ple_conv1d"),
    ("mlp.gate", "ffn_gate_inp"),
    ("mlp.shared_expert_gate", "ffn_gate_inp_shexp"),
    ("mlp.shared_expert.gate_proj", "ffn_gate_shexp"),
    ("mlp.shared_expert.up_proj", "ffn_up_shexp"),
    ("mlp.shared_expert.down_proj", "ffn_down_shexp"),
];

/// A block's routed experts and the tensors stored without a module suffix: published, and the whole name read.
const LAYER_WHOLE: [(&str, &str); 7] = [
    ("mlp.switch_mlp.gate_proj.weight", "ffn_gate_exps.weight"),
    ("mlp.switch_mlp.up_proj.weight", "ffn_up_exps.weight"),
    ("mlp.switch_mlp.down_proj.weight", "ffn_down_exps.weight"),
    ("mlp.experts.gate_up_proj", "ffn_gate_up_exps.weight"),
    ("mlp.experts.down_proj", "ffn_down_exps.weight"),
    ("linear_attn.dt_bias", "ssm_dt.bias"),
    ("linear_attn.A_log", "ssm_a"),
];

/// The global modules (after the text prefix) and the prediction block's own (after `mtp.`).
const GLOBAL_MODULES: [(&str, &str); 4] = [
    ("embed_tokens", "token_embd"),
    ("hyper_connection_mixer.hc_norm", "output_hc_norm"),
    (
        "hyper_connection_mixer.input_mix_weight_down",
        "output_hc_down",
    ),
    ("hyper_connection_mixer.input_mix_weight_up", "output_hc_up"),
];
const PREDICTION_MODULES: [(&str, &str); 7] = [
    ("fc_embedding", "nextn.eh_proj_embedding"),
    ("fc_hidden", "nextn.eh_proj_hidden"),
    ("pre_fc_norm_embedding", "nextn.enorm"),
    ("pre_fc_norm_hidden", "nextn.hnorm"),
    ("hyper_connection_mixer.hc_norm", "nextn.hc_head_norm"),
    (
        "hyper_connection_mixer.input_mix_weight_down",
        "nextn.hc_head_down",
    ),
    (
        "hyper_connection_mixer.input_mix_weight_up",
        "nextn.hc_head_up",
    ),
];

/// Splits a published name into its module and its part (`weight`, `scales` or `biases`).
fn module_and_part(name: &str) -> Option<(&str, &str)> {
    let (module, part) = name.rsplit_once('.')?;
    matches!(part, "weight" | "scales" | "biases").then_some((module, part))
}

/// **The document's name of a block's tensor** (`rest` after `layers.<n>.` or `mtp.layers.<n>.`), `None` for a name
/// the family does not hold.
fn layer_name(block: usize, rest: &str) -> Option<String> {
    if let Some((_, read)) = LAYER_WHOLE.iter().find(|(published, _)| *published == rest) {
        return Some(format!("blk.{block}.{read}"));
    }
    let (module, part) = module_and_part(rest)?;
    let read = LAYER_MODULES
        .iter()
        .find(|(published, _)| *published == module)
        .map(|(_, read)| *read)
        .or_else(|| {
            // an affine expert plane's scales and biases
            LAYER_WHOLE.iter().find_map(|(published, read)| {
                (published.strip_suffix(".weight") == Some(module))
                    .then(|| read.strip_suffix(".weight"))
                    .flatten()
            })
        })?;
    Some(format!("blk.{block}.{read}.{part}"))
}

/// What one published tensor is to the door.
enum Named {
    /// A tensor of the document, under this name.
    Tensor(String),
    /// Part `part` (`weight`, `scales`, `biases`) of the table's row shard `shard`.
    TableShard { shard: usize, part: String },
    /// One of the n-gram hash's buffers or the table's scale, read here.
    Read(&'static str),
    /// A tower's tensor, set aside.
    Aside,
}

/// **What a published name is**, `None` for a name of no text tensor of the family.
fn name_of(published: &str, layers: usize) -> Option<Named> {
    if TOWER_PREFIXES
        .iter()
        .any(|prefix| published.starts_with(prefix))
    {
        return Some(Named::Aside);
    }
    if let Some(part) = HEAD_PREFIXES
        .iter()
        .find_map(|prefix| published.strip_prefix(prefix))
    {
        return matches!(part, "weight" | "scales" | "biases")
            .then(|| Named::Tensor(format!("output.{part}")));
    }
    if let Some(rest) = published.strip_prefix(PREDICTION_PREFIX) {
        if let Some(rest) = rest.strip_prefix("layers.") {
            let (index, rest) = rest.split_once('.')?;
            return layer_name(layers + index.parse::<usize>().ok()?, rest).map(Named::Tensor);
        }
        let (module, part) = module_and_part(rest)?;
        let (_, read) = PREDICTION_MODULES
            .iter()
            .find(|(name, _)| *name == module)?;
        return Some(Named::Tensor(format!("blk.{layers}.{read}.{part}")));
    }
    let text = TEXT_PREFIXES
        .iter()
        .find_map(|prefix| published.strip_prefix(prefix))?;
    if let Some(rest) = text.strip_prefix("layers.") {
        let (index, rest) = rest.split_once('.')?;
        let block = index.parse::<usize>().ok()?;
        if let Some(table) = rest.strip_prefix("ple.") {
            for buffer in [LAYER_MULTIPLIERS, HEAD_OFFSETS, HEAD_SIZES, TABLE_SCALE] {
                if table == buffer {
                    return Some(Named::Read(buffer));
                }
            }
            if let Some(shard) = table.strip_prefix("ple_embedding.ngram_embedding.") {
                // `shards.<p>.<part>` (MLX) or `shard_<p>.weight` (BF16)
                let (index, part) = match shard.strip_prefix("shards.") {
                    Some(rest) => rest.split_once('.')?,
                    None => shard.strip_prefix("shard_")?.split_once('.')?,
                };
                let shard = index.parse().ok()?;
                return matches!(part, "weight" | "scales" | "biases").then(|| Named::TableShard {
                    shard,
                    part: part.to_owned(),
                });
            }
        }
        return layer_name(block, rest).map(Named::Tensor);
    }
    let (module, part) = module_and_part(text)?;
    let (_, read) = GLOBAL_MODULES.iter().find(|(name, _)| *name == module)?;
    Some(Named::Tensor(format!("{read}.{part}")))
}

/// A shard tensor's type in the document: MLX code words as the same 32 bits, floats as stored.
fn type_of(dtype: SafetensorsDtype) -> Option<QuantizationType> {
    match dtype {
        SafetensorsDtype::U32 | SafetensorsDtype::I32 => Some(QuantizationType::I32),
        SafetensorsDtype::Bf16 => Some(QuantizationType::Bf16),
        SafetensorsDtype::F16 => Some(QuantizationType::F16),
        SafetensorsDtype::F32 => Some(QuantizationType::F32),
        _ => None,
    }
}

/// **A tensor's dimensions in the document**: its shape reversed (GGUF order).
fn dimensions_of(shape: &[u64]) -> Vec<u64> {
    shape.iter().rev().copied().collect()
}

/// **`config.json`'s quantization of the release**: the default width and group and each module's own (`false` a
/// module left unquantized), MLX's `quantization` (or a `quantization_config` that names no method); only the affine
/// mode is read.
struct Declared {
    default: Option<(u64, u64)>,
    modules: Vec<(String, Option<(u64, u64)>)>,
}

fn declared(config: &[(String, JsonValue)]) -> Result<Declared, ReleaseError> {
    let quantization =
        match member(config, "quantization").or_else(|| member(config, "quantization_config")) {
            None | Some(JsonValue::Null) => {
                return Ok(Declared {
                    default: None,
                    modules: Vec::new(),
                });
            }
            Some(value) => object(value, "config.json's `quantization`")?,
        };
    if let Some(method) = text_of(quantization, "quant_method") {
        return Err(refused(format!(
            "config.json quantizes by `{method}`; a Qwen4 MoE release is read as released in 16 bits or by MLX"
        )));
    }
    let setting =
        |members: &[(String, JsonValue)], what: &str| -> Result<(u64, u64), ReleaseError> {
            if let Some(mode) = text_of(members, "mode")
                && mode != "affine"
            {
                return Err(refused(format!(
                    "config.json quantizes {what} in MLX's `{mode}` mode; only `affine` is read"
                )));
            }
            Ok((
                required_unsigned(members, "bits")?,
                required_unsigned(members, "group_size")?,
            ))
        };
    let default = setting(quantization, "the release")?;
    let mut modules = Vec::new();
    for (key, value) in quantization {
        match value {
            JsonValue::Object(members) => modules.push((key.clone(), Some(setting(members, key)?))),
            JsonValue::Bool(false) => modules.push((key.clone(), None)),
            _ => {}
        }
    }
    Ok(Declared {
        default: Some(default),
        modules,
    })
}

impl Declared {
    /// The width and group `config.json` declares for `module` (its published name without the part).
    fn of(&self, module: &str) -> Option<(u64, u64)> {
        match self.modules.iter().find(|(name, _)| name == module) {
            Some((_, setting)) => *setting,
            None => self.default,
        }
    }
}

/// One published tensor of a shard, where it lies.
struct Found {
    published: String,
    shard: usize,
    offset: u64,
    length: u64,
    dtype: SafetensorsDtype,
    shape: Vec<u64>,
}

/// **A small tensor's bytes, read from its shard** (the n-gram buffers and the table's scale; at most a few KiB).
fn small_bytes(shards: &[Shard], found: &Found) -> Result<Vec<u8>, ReleaseError> {
    let length = usize::try_from(found.length)
        .ok()
        .filter(|length| *length <= 1 << 20)
        .ok_or_else(|| {
            refused(format!(
                "{} is too long for what it states",
                found.published
            ))
        })?;
    let shard = &shards[found.shard];
    let mut bytes = vec![0_u8; length];
    shard
        .file
        .read_exact_at(&mut bytes, found.offset)
        .map_err(|error| ReleaseError::Io(shard.path.clone(), error))?;
    Ok(bytes)
}

/// **An n-gram buffer**: an I64 vector of `length`, each entry at least zero.
fn buffer(
    shards: &[Shard],
    found: Option<&Found>,
    length: usize,
) -> Result<Vec<u64>, ReleaseError> {
    let found = found.ok_or_else(|| {
        refused(
            "the release carries no n-gram hash buffers (ple_embedding.layer_multipliers, ngram_heads_offsets, \
             ngram_heads_vocab_sizes); they are read from the release, never derived from a seed",
        )
    })?;
    if found.dtype != SafetensorsDtype::I64 || found.shape != [length as u64] {
        return Err(refused(format!(
            "{} is {:?} {:?}, not I64 [{length}]",
            found.published, found.dtype, found.shape
        )));
    }
    small_bytes(shards, found)?
        .as_chunks::<8>()
        .0
        .iter()
        .map(|word| {
            u64::try_from(i64::from_le_bytes(*word))
                .map_err(|_| refused(format!("{} holds a negative entry", found.published)))
        })
        .collect()
}

/// **The table's scale is exactly one**, or the table is refused by name.
fn check_table_scale(shards: &[Shard], found: Option<&Found>) -> Result<(), ReleaseError> {
    let Some(found) = found else {
        return Ok(());
    };
    let bytes = small_bytes(shards, found)?;
    let value = match (found.dtype, bytes.as_slice()) {
        (SafetensorsDtype::Bf16, &[low, high]) => {
            f32::from_bits(u32::from(u16::from_le_bytes([low, high])) << 16)
        }
        (SafetensorsDtype::F32, &[a, b, c, d]) => f32::from_le_bytes([a, b, c, d]),
        (SafetensorsDtype::F16, &[low, high]) if u16::from_le_bytes([low, high]) == 0x3c00 => 1.0,
        (SafetensorsDtype::F16, _) => f32::NAN,
        _ => {
            return Err(refused(format!(
                "{} is {:?} {:?}, not one scalar",
                found.published, found.dtype, found.shape
            )));
        }
    };
    if value == 1.0 {
        Ok(())
    } else {
        Err(refused(format!(
            "{} is {value}; a table whose rows a factor other than one scales is not read",
            found.published
        )))
    }
}

/// **The table's row shards joined into its parts**: shards `0..n`, each part of every shard one shape and type, the
/// rows summed. Each part a [`Placed`] tensor `per_layer_token_embd.<part>` over the shards' ranges.
fn joined_table(mut parts: Vec<(usize, String, Found)>) -> Result<Vec<Placed>, ReleaseError> {
    parts.sort_by(|left, right| (left.1.as_str(), left.0).cmp(&(right.1.as_str(), right.0)));
    let mut placed = Vec::new();
    for part in ["biases", "scales", "weight"] {
        let shards: Vec<&(usize, String, Found)> =
            parts.iter().filter(|(_, name, _)| name == part).collect();
        let Some((_, _, first)) = shards.first() else {
            continue;
        };
        if shards.iter().enumerate().any(|(at, (shard, _, found))| {
            *shard != at || found.dtype != first.dtype || found.shape != first.shape
        }) {
            return Err(refused(format!(
                "the n-gram table's {part} shards are not shards 0 to {} of one shape and type",
                shards.len() - 1
            )));
        }
        let [rows, columns] = first.shape[..] else {
            return Err(refused(format!("{} is not a matrix", first.published)));
        };
        let quantization = type_of(first.dtype).ok_or_else(|| {
            refused(format!(
                "{} is stored as {:?}",
                first.published, first.dtype
            ))
        })?;
        placed.push(Placed {
            name: format!("{TABLE}.{part}"),
            dimensions: vec![columns, rows * shards.len() as u64],
            quantization,
            length: shards.iter().map(|(_, _, found)| found.length).sum(),
            backing: Backing::Joined(
                shards
                    .iter()
                    .map(|(_, _, found)| (found.shard, found.offset, found.length))
                    .collect(),
            ),
        });
    }
    if placed.is_empty() {
        return Err(refused("the release carries no n-gram table shard"));
    }
    Ok(placed)
}

/// **A Qwen4 MoE release's metadata** under the `qwen4exp.*` keys (the module documentation's list); the decoder's
/// blocks, the n-gram order and the n-gram heads.
fn metadata_of(
    config: &[(String, JsonValue)],
    text: &[(String, JsonValue)],
    prediction: bool,
    metadata: &mut Metadata,
) -> Result<(usize, usize, usize), ReleaseError> {
    let key = |suffix: &str| format!("qwen4exp.{suffix}");
    let unsigned = |field: &str| -> Result<u32, ReleaseError> {
        narrow(required_unsigned(text, field)?, field)
    };
    let layers = unsigned("num_hidden_layers")? as usize;
    let draft = if prediction {
        narrow(
            unsigned_of(text, "mtp_num_hidden_layers")?.unwrap_or(1),
            "mtp_num_hidden_layers",
        )? as usize
    } else {
        0
    };
    let blocks = layers + draft;
    let layer_types = member(text, "layer_types")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused("config.json declares no `layer_types`"))?;
    if layer_types.len() != layers {
        return Err(refused(format!(
            "config.json declares {} layer types for {layers} layers",
            layer_types.len()
        )));
    }
    let mut recurrent = layer_types
        .iter()
        .map(|kind| match kind.as_text() {
            Some("linear_attention") => Ok(true),
            Some("full_attention") => Ok(false),
            _ => Err(refused(format!(
                "config.json's layer type {kind:?} is neither `linear_attention` nor `full_attention`"
            ))),
        })
        .collect::<Result<Vec<bool>, ReleaseError>>()?;
    recurrent.resize(blocks, false);
    let head_dim = unsigned("head_dim")?;
    let rope = member(text, "rope_parameters")
        .and_then(JsonValue::as_object)
        .unwrap_or(text);
    if let Some(kind) = text_of(rope, "type").or_else(|| text_of(rope, "rope_type"))
        && kind != "default"
    {
        return Err(refused(format!(
            "config.json rotates by the rope type `{kind}`, which no engine computes"
        )));
    }
    let partial = float_of(rope, "partial_rotary_factor")?
        .or(float_of(text, "partial_rotary_factor")?)
        .unwrap_or(1.0);
    if !(partial > 0.0 && partial <= 1.0) {
        return Err(refused(
            "config.json rotates a part of the head outside (0, 1]",
        ));
    }
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "llama.cpp's int(head_dim * partial_rotary_factor) of a factor in (0, 1]"
    )]
    let rotary = (f64::from(head_dim) * partial) as u32;
    let sections = member(rope, "mrope_section")
        .and_then(JsonValue::as_array)
        .map(|sections| {
            sections
                .iter()
                .map(|section| {
                    section
                        .as_unsigned()
                        .ok()
                        .flatten()
                        .and_then(|section| u32::try_from(section).ok())
                        .ok_or_else(|| refused("config.json's `mrope_section` is not counts"))
                })
                .collect::<Result<Vec<u32>, _>>()
        })
        .transpose()?;
    let key_dim = unsigned("linear_key_head_dim")?;
    if unsigned("linear_value_head_dim")? != key_dim {
        return Err(refused(
            "config.json's linear attention has value heads of another width than its key heads",
        ));
    }
    let value_heads = unsigned("linear_num_value_heads")?;
    if unsigned_of(text, "indexer_kv_heads")?.unwrap_or(1) != 1 {
        return Err(refused(
            "config.json's indexer reads other than one key head",
        ));
    }
    let ratio = unsigned("indexer_compress_ratio")?;
    let ple_layer = match member(text, "ple_layer_ids").and_then(JsonValue::as_array) {
        Some([id]) => {
            id.as_unsigned()
                .ok()
                .flatten()
                .filter(|id| (1..=layers as u64).contains(id))
                .ok_or_else(|| refused("config.json's `ple_layer_ids` names no layer"))?
                - 1
        }
        _ => return Err(refused("config.json's `ple_layer_ids` is not one layer")),
    };
    let order = unsigned("ngram_size")?;
    let heads_per_order = unsigned("heads_per_ngram")?;
    let heads = order.saturating_sub(1) * heads_per_order;
    let ple_width = unsigned("ple_embed_dim")?;
    if heads == 0 || ple_width % heads != 0 {
        return Err(refused(
            "config.json's `ple_embed_dim` is not whole rows of its n-gram heads",
        ));
    }
    let eos = match member(text, "eos_token_id") {
        Some(JsonValue::Array(ids)) => ids.first().and_then(|id| id.as_unsigned().ok().flatten()),
        Some(id) => id.as_unsigned().ok().flatten(),
        None => None,
    }
    .ok_or_else(|| refused("config.json declares no `eos_token_id`"))?;

    metadata.text("general.architecture", crate::QWEN4EXP_ARCHITECTURE);
    metadata.text(
        crate::QWEN4EXP_TENSOR_FORM_KEY,
        crate::QWEN4EXP_HUGGING_FACE_FORM,
    );
    metadata.unsigned(
        &key("block_count"),
        narrow(blocks as u64, "num_hidden_layers")?,
    );
    if draft > 0 {
        metadata.unsigned(&key("nextn_predict_layers"), draft as u32);
    }
    metadata.unsigned(&key("context_length"), unsigned("max_position_embeddings")?);
    metadata.unsigned(&key("embedding_length"), unsigned("hidden_size")?);
    metadata.unsigned(
        &key("attention.head_count"),
        unsigned("num_attention_heads")?,
    );
    metadata.unsigned(
        &key("attention.head_count_kv"),
        unsigned("num_key_value_heads")?,
    );
    metadata.unsigned(&key("attention.key_length"), head_dim);
    metadata.unsigned(&key("attention.value_length"), head_dim);
    metadata.unsigned(&key("rope.dimension_count"), rotary);
    if let Some(sections) = sections {
        metadata.array(
            &key("rope.dimension_sections"),
            ValueType::Uint32,
            MetadataArray::Uint32(sections),
        );
    }
    let theta = match float_of(rope, "rope_theta")? {
        Some(theta) => theta,
        None => required_float(text, "rope_theta")?,
    };
    metadata.float(&key("rope.freq_base"), theta);
    metadata.float(
        &key("attention.layer_norm_rms_epsilon"),
        required_float(text, "rms_norm_eps")?,
    );
    metadata.unsigned(&key("ssm.state_size"), key_dim);
    metadata.unsigned(&key("ssm.group_count"), unsigned("linear_num_key_heads")?);
    metadata.unsigned(&key("ssm.time_step_rank"), value_heads);
    metadata.unsigned(
        &key("ssm.inner_size"),
        value_heads
            .checked_mul(key_dim)
            .ok_or_else(|| refused("config.json's linear attention is past 32 bits"))?,
    );
    metadata.unsigned(&key("ssm.conv_kernel"), unsigned("linear_conv_kernel_dim")?);
    metadata.array(
        &key("attention.recurrent_layers"),
        ValueType::Bool,
        MetadataArray::Bool(recurrent.clone()),
    );
    metadata.unsigned(
        &key("full_attention_interval"),
        unsigned("full_attention_interval")?,
    );
    metadata.unsigned(&key("expert_count"), unsigned("num_experts")?);
    metadata.unsigned(&key("expert_used_count"), unsigned("num_experts_per_tok")?);
    metadata.unsigned(
        &key("expert_feed_forward_length"),
        unsigned("moe_intermediate_size")?,
    );
    metadata.unsigned(
        &key("expert_shared_feed_forward_length"),
        unsigned("shared_expert_intermediate_size")?,
    );
    metadata.unsigned(&key("hyper_connection.count"), unsigned("hc_count")?);
    metadata.unsigned(&key("hyper_connection.low_rank"), unsigned("hc_lowrank")?);
    metadata.unsigned(
        &key("attention.indexer.head_count"),
        unsigned("indexer_n_heads")?,
    );
    metadata.unsigned(
        &key("attention.indexer.key_length"),
        unsigned("indexer_head_dim")?,
    );
    metadata.unsigned(&key("attention.indexer.top_k"), unsigned("indexer_budget")?);
    metadata.array(
        &key("attention.compress_ratios"),
        ValueType::Uint32,
        MetadataArray::Uint32(
            recurrent
                .iter()
                .map(|recurrent| if *recurrent { 0 } else { ratio })
                .collect(),
        ),
    );
    metadata.array(
        &key("ple.layers"),
        ValueType::Uint32,
        MetadataArray::Uint32(vec![narrow(ple_layer, "ple_layer_ids")?]),
    );
    metadata.unsigned(&key("ple.ngram_size"), order);
    metadata.unsigned(&key("ple.heads_per_ngram"), heads_per_order);
    metadata.unsigned(&key("ple.conv_kernel"), unsigned("ple_conv_kernel_size")?);
    metadata.unsigned(&key("ple.eos_token_id"), narrow(eos, "eos_token_id")?);
    if let Some(image) = unsigned_of(config, "image_token_id")? {
        metadata.unsigned(&key("ple.image_token_id"), narrow(image, "image_token_id")?);
    }
    metadata.unsigned(&key("embedding_length_per_layer_input"), ple_width / heads);
    Ok((layers, order as usize, heads as usize))
}

/// **Reads a Qwen4 MoE release directory** (the module documentation).
pub(super) fn release_parts(
    directory: &Path,
    config_bytes: Vec<u8>,
    config: &[(String, JsonValue)],
    text: &[(String, JsonValue)],
) -> Result<ReleaseParts, ReleaseError> {
    let declared = declared(config)?;
    // every published tensor first: whether the release carries the prediction block decides the block count
    let mut found = Vec::new();
    let mut shards = Vec::new();
    for (index, (name, listed)) in shard_names(directory)?.into_iter().enumerate() {
        let path = directory.join(&name);
        let (length, data_offset, tensors) =
            read_safetensors_directory(&path, SafetensorsLimits::default())
                .map_err(|error| ReleaseError::Safetensors(name.clone(), error))?;
        if !listed.is_empty() {
            let mut declared: Vec<&str> =
                tensors.iter().map(|tensor| tensor.name.as_str()).collect();
            let mut named: Vec<&str> = listed.iter().map(String::as_str).collect();
            declared.sort_unstable();
            named.sort_unstable();
            if declared != named {
                return Err(refused(format!(
                    "{name} does not hold exactly the tensors the index places in it"
                )));
            }
        }
        for tensor in tensors {
            found.push(Found {
                published: tensor.name,
                shard: index,
                offset: data_offset + tensor.relative_offset,
                length: tensor.byte_len,
                dtype: tensor.dtype,
                shape: tensor.shape,
            });
        }
        let file = File::open(&path).map_err(|error| ReleaseError::Io(path.clone(), error))?;
        shards.push(Shard { path, file, length });
    }
    let prediction = found
        .iter()
        .any(|tensor| tensor.published.starts_with(PREDICTION_PREFIX));
    let mut metadata = Metadata::default();
    let (layers, order, heads) = metadata_of(config, text, prediction, &mut metadata)?;
    for (index, base) in card_base_models(directory).iter().enumerate() {
        metadata.text(
            &format!("general.base_model.{index}.repo_url"),
            &format!("https://huggingface.co/{base}"),
        );
    }

    // every MLX matrix's code words: its width and group as config.json declares them, held to its scales' shape
    for codes in found
        .iter()
        .filter(|tensor| matches!(tensor.dtype, SafetensorsDtype::U32 | SafetensorsDtype::I32))
    {
        let scales = codes
            .published
            .strip_suffix(".weight")
            .map(|module| format!("{module}.scales"))
            .and_then(|name| found.iter().find(|tensor| tensor.published == name));
        check_declared(&declared, codes, scales)?;
    }
    let mut placed = Vec::new();
    let mut table = Vec::new();
    let mut read: Vec<(&'static str, Found)> = Vec::new();
    let mut towers = 0_usize;
    for tensor in found {
        let named = name_of(&tensor.published, layers).ok_or_else(|| {
            refused(format!(
                "{} is no tensor of Qwen4 MoE's text model",
                tensor.published
            ))
        })?;
        match named {
            Named::Aside => towers += 1,
            Named::Read(buffer) => read.push((buffer, tensor)),
            Named::TableShard { shard, part } => table.push((shard, part, tensor)),
            Named::Tensor(name) => {
                let quantization = type_of(tensor.dtype).ok_or_else(|| {
                    refused(format!(
                        "{} is stored as {:?}, which no Qwen4 MoE tensor is",
                        tensor.published, tensor.dtype
                    ))
                })?;
                placed.push(Placed {
                    name,
                    dimensions: dimensions_of(&tensor.shape),
                    quantization,
                    length: tensor.length,
                    backing: Backing::Shard {
                        shard: tensor.shard,
                        offset: tensor.offset,
                    },
                });
            }
        }
    }
    let of = |buffer: &str| {
        read.iter()
            .find(|(name, _)| *name == buffer)
            .map(|(_, found)| found)
    };
    let multipliers = buffer(&shards, of(LAYER_MULTIPLIERS), order)?;
    let offsets = buffer(&shards, of(HEAD_OFFSETS), heads)?;
    let sizes = buffer(&shards, of(HEAD_SIZES), heads)?;
    check_table_scale(&shards, of(TABLE_SCALE))?;
    for (suffix, values) in [
        ("ple.layer_multipliers", multipliers),
        ("ple.head_offsets", offsets),
        ("ple.head_vocab_sizes", sizes),
    ] {
        metadata.array(
            &format!("qwen4exp.{suffix}"),
            ValueType::Uint64,
            MetadataArray::Uint64(values),
        );
    }
    placed.extend(joined_table(table)?);
    if placed.is_empty() {
        return Err(refused(format!(
            "the release holds no text tensor ({towers} tower tensors)"
        )));
    }
    let mut sources = vec![("config.json", config_bytes)];
    // the tokenizer, by the release's files: a rank file is read by the tiktoken road
    if directory.join(tiktoken::RANK_FILE).is_file() {
        let vocabulary = required_unsigned(text, "vocab_size")?;
        sources.extend(tiktoken::tiktoken_tokenizer(
            directory,
            vocabulary,
            &mut metadata,
        )?);
    }
    sources.extend(super::release_suppressed_tokens(directory, &mut metadata)?);
    let (tensors, files) = lay_out(placed, shards);
    Ok(ReleaseParts {
        sources,
        metadata,
        tensors,
        files,
    })
}

/// **An MLX matrix's code words held to `config.json`**: the module's declared width and group give, from its code
/// words `[rows…, words]`, its columns (`words · 32 / bits`) and its scales `[rows…, columns / group]`; a module declared
/// unquantized, a release that declares no quantization, code words without scales or shapes of another setting are
/// refused by name.
fn check_declared(
    declared: &Declared,
    codes: &Found,
    scales: Option<&Found>,
) -> Result<(), ReleaseError> {
    let module = codes.published.strip_suffix(".weight").ok_or_else(|| {
        refused(format!(
            "{} holds code words and is no matrix",
            codes.published
        ))
    })?;
    let (bits, group) = declared.of(module).ok_or_else(|| {
        refused(format!(
            "{} holds code words where config.json declares {module} unquantized",
            codes.published
        ))
    })?;
    let scales =
        scales.ok_or_else(|| refused(format!("{} has no {module}.scales", codes.published)))?;
    let (Some((&words, rows)), Some((&groups, scale_rows))) =
        (codes.shape.split_last(), scales.shape.split_last())
    else {
        return Err(refused(format!("{} has no dimensions", codes.published)));
    };
    let columns = words * 32;
    let holds = bits > 0
        && group > 0
        && rows == scale_rows
        && columns.is_multiple_of(bits)
        && (columns / bits).is_multiple_of(group)
        && columns / bits / group == groups;
    if holds {
        Ok(())
    } else {
        Err(refused(format!(
            "{} ({:?}) and its scales ({:?}) are not {bits}-bit codes in groups of {group}, as config.json declares \
             {module}",
            codes.published, codes.shape, scales.shape
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{read_release, read_release_header};
    use crate::qwen4exp_fixture::{
        EOS, RELEASE_TABLE_WIDTH, ReleaseFixture, release_table_config, release_table_row,
        write_release,
    };
    use crate::{QuantizationType, Qwen4ExpForm, Qwen4ExpRole, read_qwen4exp};
    use tenta_ngram::{NgramHash, RowEncoding, TableFile, TableRows};

    /// A fresh directory of the system's temporary space for one test.
    fn directory(test: &str) -> std::path::PathBuf {
        let directory =
            std::env::temp_dir().join(format!("tenta-qwen4-release-{test}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&directory);
        directory
    }

    /// **A small MLX release of Qwen4 MoE is read as the family's document**: the reader recognises its shape (four
    /// layers and one prediction block, width 64, the table of two heads of 32 at layer 1), its form (the checkpoint's),
    /// its hash (the release's own buffers, equal to the configuration's derivation), the query projections and the
    /// experts as MLX affine 4 bits a group of 32, the shared gate 8 bits a group of 64, and its two row shards as the
    /// one table; the vision tower set aside.
    ///
    /// **Mutation caught.** Extents of one compared (the convolutions and the shared gate refused); the table's shards
    /// not joined (the table missing); the ple layer counted from zero.
    #[test]
    fn a_fixture_release_is_read_as_the_familys_document() {
        let directory = directory("read");
        write_release(&directory, ReleaseFixture::default());
        let (document, _files) = read_release(&directory).expect("the release");
        let model = read_qwen4exp(&document).expect("the family's document");
        assert_eq!(model.form, Qwen4ExpForm::HuggingFace);
        assert!(model.has_decoder);
        let shape = &model.shape;
        assert_eq!((shape.layers, shape.hidden, shape.vocabulary), (4, 64, 64));
        assert_eq!((shape.rotary_dim, shape.head_dim), (8, 16));
        let stream = shape.stream.expect("the stream block");
        assert_eq!(
            (stream.table_layer, stream.table_heads, stream.table_width),
            (1, 2, 32)
        );
        assert_eq!(stream.draft_layers, 1);
        let derived = NgramHash::derive(&release_table_config(), EOS).expect("derive");
        assert_eq!(model.ngram.as_ref(), Some(&derived));
        let query = model
            .tensor(Qwen4ExpRole::AttnQ, Some(3))
            .expect("the query projection");
        let affine = query.affine.expect("affine");
        assert_eq!((affine.bits, affine.group), (4, 32));
        assert_eq!(query.dimensions, [64, 64]);
        let gate = model
            .tensor(Qwen4ExpRole::SharedGate, Some(0))
            .and_then(|tensor| tensor.affine)
            .expect("the shared gate");
        assert_eq!((gate.bits, gate.group), (8, 64));
        let table = model
            .tensor(Qwen4ExpRole::NgramTable, None)
            .expect("the table");
        assert_eq!(table.dimensions, [32, derived.table_rows()]);
        assert_eq!(
            table.affine.and_then(|affine| affine.row_encoding()),
            RowEncoding::mlx_affine(4, 32, tenta_ngram::AffineParameter::Bf16)
        );
        assert!(
            model
                .tensor(Qwen4ExpRole::IndexerQkJoined, Some(3))
                .is_some()
        );
        assert!(model.tensor(Qwen4ExpRole::NextnEhHidden, Some(4)).is_some());
        assert!(
            document
                .tensors()
                .iter()
                .all(|tensor| !tensor.name.contains("vision"))
        );
        assert_eq!(
            document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == "blk.0.ssm_conv1d.weight")
                .map(|tensor| (tensor.dimensions.clone(), tensor.quantization)),
            Some((vec![1, 4, 64], QuantizationType::Bf16))
        );
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **The table read from the release's virtual stream decodes to its stored rows**: every row of both shards read
    /// through `TableFile::in_parts` over the document's three tensors is its codes, scale and bias, and decodes to
    /// `scale · code + bias` of [`release_table_row`]'s values.
    ///
    /// **Mutation caught.** The shards joined in another order; the biases read in the scales' place.
    #[test]
    fn the_release_table_rows_decode_to_their_stored_values() {
        let directory = directory("rows");
        write_release(&directory, ReleaseFixture::default());
        let (document, files) = read_release(&directory).expect("the release");
        let model = read_qwen4exp(&document).expect("read");
        let table = model.tensor(Qwen4ExpRole::NgramTable, None).expect("table");
        let affine = table.affine.expect("affine");
        let encoding = affine.row_encoding().expect("an encoding");
        let width = RELEASE_TABLE_WIDTH as usize;
        let parts = encoding.row_parts(width).expect("parts");
        let at = |index: usize| document.tensors()[index].relative_offset;
        let mut reader = TableFile::in_parts(
            files,
            &[
                (at(table.index), parts[0]),
                (at(affine.scales), parts[1]),
                (at(affine.biases), parts[2]),
            ],
            table.dimensions[1],
            2,
        );
        let rows: Vec<u64> = (0..table.dimensions[1]).collect();
        let row_bytes = encoding.row_bytes(width).expect("bytes");
        let mut bytes = vec![0_u8; rows.len() * row_bytes];
        reader
            .read_rows(&rows, row_bytes, &mut bytes)
            .expect("read");
        for (row, stored) in rows.iter().zip(bytes.chunks(row_bytes)) {
            let (codes, scale, bias) = release_table_row(*row);
            assert_eq!(
                stored,
                [codes, scale.to_vec(), bias.to_vec()].concat(),
                "row {row}"
            );
            let mut values = vec![0.0_f32; width];
            encoding.decode(stored, &mut values).expect("decode");
            let (scale, bias) = ((row % 4 + 1) as f32 / 8.0, -((row % 3) as f32));
            for (k, value) in values.iter().enumerate() {
                assert_eq!(*value, scale * ((*row + k as u64) % 16) as f32 + bias);
            }
        }
        let _ = std::fs::remove_dir_all(&directory);
    }

    /// **What the door refuses by name**: a release without the n-gram hash buffers (never derived from a seed), a
    /// table scaled by another factor than one, code words of another width than `config.json` declares, and another
    /// family's text model (the plain refusal it always gave, naming the model type).
    #[test]
    fn a_release_without_its_buffers_or_its_declared_settings_is_refused_by_name() {
        let refusal = |test: &str, options: ReleaseFixture| {
            let directory = directory(test);
            write_release(&directory, options);
            let refusal = read_release_header(&directory)
                .expect_err("refused")
                .to_string();
            let _ = std::fs::remove_dir_all(&directory);
            refusal
        };
        let bufferless = refusal(
            "bufferless",
            ReleaseFixture {
                buffers: false,
                ..ReleaseFixture::default()
            },
        );
        assert!(
            bufferless.contains("the release carries no n-gram hash buffers")
                && bufferless.contains("never derived from a seed"),
            "{bufferless}"
        );
        let scaled = refusal(
            "scaled",
            ReleaseFixture {
                table_scale: 2.0,
                ..ReleaseFixture::default()
            },
        );
        assert!(scaled.contains("weight_scale is 2"), "{scaled}");
        let declared = refusal(
            "declared",
            ReleaseFixture {
                declared_query_bits: 8,
                ..ReleaseFixture::default()
            },
        );
        assert!(
            declared.contains("q_proj.weight") && declared.contains("8-bit"),
            "{declared}"
        );
        let directory = directory("llama");
        std::fs::create_dir_all(&directory).expect("directory");
        std::fs::write(directory.join("config.json"), r#"{"model_type": "llama"}"#)
            .expect("config");
        let other = read_release_header(&directory)
            .expect_err("refused")
            .to_string();
        let _ = std::fs::remove_dir_all(&directory);
        assert!(
            other.contains("config.json's text model is `llama`"),
            "{other}"
        );
    }

    /// **The bar release `mlx-community/Qwen4-35B-A3B-oQ4e-mtp` through the door** (its headers and three small
    /// buffers read, no weight): Qwen4-35B-A3B's shape, its hash the release's buffers, every text tensor of the
    /// family's grammar with its encoding from the shards and `config.json` (affine 4 bits a group of 64 for the experts,
    /// 8 bits for the gated residual's maps, the table 4 bits a group of 32 over 128 row shards), the vision tower set
    /// aside.
    #[test]
    #[ignore = "reads the 33 GB release's headers"]
    fn the_bar_release_is_read_as_qwen4_35b_a3b() {
        let directory =
            std::path::PathBuf::from(tenta_test_models::path("mlx/Qwen4-35B-A3B-oQ4e-mtp"));
        let header = read_release_header(&directory).expect("the release's header");
        let model = read_qwen4exp(&header).expect("the family's grammar");
        let shape = &model.shape;
        assert_eq!(
            (shape.layers, shape.hidden, shape.vocabulary),
            (40, 2048, 248_320)
        );
        assert_eq!(
            (
                shape.query_heads,
                shape.kv_heads,
                shape.head_dim,
                shape.rotary_dim
            ),
            (16, 2, 256, 64)
        );
        let moe = shape.moe.expect("routed");
        assert_eq!(
            (
                moe.expert_count,
                moe.top_k,
                moe.expert_width,
                moe.shared_width
            ),
            (256, 8, 512, 512)
        );
        let stream = shape.stream.expect("stream");
        assert_eq!(
            (
                stream.branches,
                stream.branch_rank,
                stream.table_layer,
                stream.table_rows,
                stream.table_width
            ),
            (4, 256, 1, 160_003_584, 128)
        );
        assert_eq!(stream.draft_layers, 1);
        let hash = model.ngram.as_ref().expect("the hash");
        assert_eq!(hash.heads(), 16);
        assert_eq!(
            hash,
            &NgramHash::derive(&tenta_ngram::NgramConfig::qwen4_35b_a3b(), 248_044)
                .expect("derive")
        );
        let setting = |role: Qwen4ExpRole, block: Option<usize>| {
            model
                .tensor(role, block)
                .map(|tensor| tensor.affine.map(|affine| (affine.bits, affine.group)))
        };
        assert_eq!(
            setting(Qwen4ExpRole::ExpertsGate, Some(0)),
            Some(Some((4, 64)))
        );
        assert_eq!(setting(Qwen4ExpRole::NgramTable, None), Some(Some((4, 32))));
        assert_eq!(
            setting(Qwen4ExpRole::HcAttnDown, Some(1)),
            Some(Some((8, 64)))
        );
        assert_eq!(setting(Qwen4ExpRole::Router, Some(0)), Some(None));
        let mut counts = std::collections::BTreeMap::new();
        for tensor in &model.tensors {
            *counts
                .entry(format!(
                    "{:?}",
                    tensor.affine.map(|affine| (affine.bits, affine.group))
                ))
                .or_insert(0) += 1;
        }
        eprintln!("{} tensors by setting: {counts:?}", model.tensors.len());
    }
}
