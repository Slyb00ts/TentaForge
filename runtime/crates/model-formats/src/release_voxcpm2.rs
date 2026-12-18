// =============================================================================
// File: release_voxcpm2.rs
// Description: VoxCPM2's release directory read through the door (ADR-0070, ADR-0071): `config.json` under the keys a `voxcpm2` GGUF carries, the special tokens from `tokenizer.json`, every tensor under its GGUF name in its own encoding, and the rotation's short factors as the tensor the GGUF stores.
// Example: let (document, files) = read_release(Path::new("VoxCPM2-MLX-int4"))?;
// =============================================================================

//! **VoxCPM2's door.** A release whose `config.json` names `"architecture": "voxcpm2"` (aufklarer's `VoxCPM2-MLX-int4`,
//! mlx-audio's conversions) is read as the document a `voxcpm2` GGUF is: its keys (`voxcpm2.tslm.n_layers`, ...) from
//! `config.json`'s own fields, its four special tokens' ids from `tokenizer.json`'s vocabulary, and every tensor under
//! the GGUF's name with the type and dimensions its shard declares. Nothing is decoded or folded here:
//!
//! - an MLX affine matrix stays its code words (`U32`, read as `I32`) and its `.scales` and `.biases` in their own type,
//!   each held to `config.json`'s `quantization` (its bits and group);
//! - a convolution the release stores with its weight norm folded and channels-last (MLX's `conv1d`, a `.weight` where
//!   the GGUF holds `.weight_g` and `.weight_v`) keeps its name `.weight` and its layout: the loader turns it
//!   (`tenta_voxcpm2::mlx`);
//! - norms, biases and the VAE stay in their stored type;
//! - the rotation's LongRoPE short factors, which the release keeps in `config.json`
//!   (`lm_config.rope_scaling.short_factor`), are the `F32` tensor `tslm.rope_short_factors` the GGUF stores, bytes held
//!   by the door; the release's own `rope.*` buffers and the VAE's sample-rate boundaries (`config.json`'s too) are set
//!   aside, never read.
//!
//! A tensor whose name is not VoxCPM2's refuses the release by name.

use std::fs::File;
use std::path::Path;

use crate::gguf::{MetadataArray, QuantizationType, ValueType};
use crate::json::{JsonValue, member};
use crate::safetensors::{SafetensorsDtype, SafetensorsLimits, read_safetensors_directory};

use super::{
    Backing, Metadata, Placed, ReleaseError, ReleaseParts, Shard, json_of, lay_out, narrow, object,
    read_file, refused, release_suppressed_tokens, required_float, required_unsigned, shard_names,
    text_of,
};

/// The family `config.json` names (`architecture`).
pub(crate) const ARCHITECTURE: &str = "voxcpm2";

/// The residual units of a VAE block: one a dilation (1, 3 and 9).
const UNITS: usize = 3;

/// The release's prefix of a stack's layers, and the GGUF's stem of it.
const STACKS: [(&str, &str); 4] = [
    ("base_lm.", "tslm"),
    ("residual_lm.", "ralm"),
    ("feat_encoder.encoder.", "locenc"),
    ("feat_decoder.estimator.decoder.", "locdit"),
];

/// A layer's part: the release's module, the GGUF's.
const LAYER_PARTS: [(&str, &str); 9] = [
    ("self_attn.q_proj", "attn_q"),
    ("self_attn.k_proj", "attn_k"),
    ("self_attn.v_proj", "attn_v"),
    ("self_attn.o_proj", "attn_output"),
    ("mlp.gate_proj", "ffn_gate"),
    ("mlp.up_proj", "ffn_up"),
    ("mlp.down_proj", "ffn_down"),
    ("input_layernorm", "attn_norm"),
    ("post_attention_layernorm", "ffn_norm"),
];

/// The modules outside the stacks and the VAE: the release's, the GGUF's.
const MODULES: [(&str, &str); 19] = [
    ("base_lm.embed_tokens", "tslm.token_embd"),
    ("feat_encoder.in_proj", "locenc.in_proj"),
    ("feat_decoder.estimator.in_proj", "locdit.in_proj"),
    ("feat_decoder.estimator.out_proj", "locdit.out_proj"),
    ("feat_decoder.estimator.cond_proj", "locdit.cond_proj"),
    (
        "feat_decoder.estimator.time_mlp.linear_1",
        "locdit.time_mlp.0",
    ),
    (
        "feat_decoder.estimator.time_mlp.linear_2",
        "locdit.time_mlp.1",
    ),
    (
        "feat_decoder.estimator.delta_time_mlp.linear_1",
        "locdit.dt_mlp.0",
    ),
    (
        "feat_decoder.estimator.delta_time_mlp.linear_2",
        "locdit.dt_mlp.1",
    ),
    ("fsq_layer.in_proj", "fsq.in_proj"),
    ("fsq_layer.out_proj", "fsq.out_proj"),
    ("enc_to_lm_proj", "proj.enc_to_lm"),
    ("lm_to_dit_proj", "proj.lm_to_dit"),
    ("res_to_dit_proj", "proj.res_to_dit"),
    ("fusion_concat_proj", "proj.fusion"),
    ("stop_proj", "stop.proj"),
    ("stop_head", "stop.head"),
    ("audio_vae.encoder.conv_in", "vae.enc.conv0"),
    ("audio_vae.encoder.fc_mu", "vae.enc.fc_mu"),
];

/// The parts a module's tensor may be: a plain or folded weight, a bias, MLX's codes' two sidecars, a Snake's alpha.
const TENSOR_PARTS: [&str; 5] = ["weight", "bias", "scales", "biases", "alpha"];

/// A residual unit's parts in the VAE: the release's, the GGUF's index.
const UNIT_PARTS: [(&str, usize); 4] = [("snake1", 0), ("conv1", 1), ("snake2", 2), ("conv2", 3)];

/// The four special tokens the prompt layout writes, by their spelling, and the keys the GGUF names them by.
const SPECIAL_TOKENS: [(&str, &str); 4] = [
    ("<|audio_start|>", "voxcpm2.audio_start_token"),
    ("<|audio_end|>", "voxcpm2.audio_end_token"),
    ("<|ref_audio_start|>", "voxcpm2.ref_audio_start_token"),
    ("<|ref_audio_end|>", "voxcpm2.ref_audio_end_token"),
];

/// The tensor the GGUF stores the rotation's short factors in.
const FACTORS_TENSOR: &str = "tslm.rope_short_factors";

/// **What the door makes of a release's tensor.**
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Named {
    /// The tensor the GGUF names so.
    Tensor(String),
    /// A tensor no road reads: the rotation's own buffers, the VAE's sample-rate boundaries.
    Aside,
}

fn index(text: &str) -> Option<usize> {
    if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    text.parse().ok()
}

/// `module.part` split at the last dot, the part one of [`TENSOR_PARTS`].
fn split_part(name: &str) -> Option<(&str, &str)> {
    let (module, part) = name.rsplit_once('.')?;
    TENSOR_PARTS.contains(&part).then_some((module, part))
}

/// `res{1,2,3}.{snake1,conv1,snake2,conv2}` as the GGUF's (unit, index).
fn unit_of(module: &str) -> Option<(usize, usize)> {
    let (unit, part) = module.split_once('.')?;
    let unit = index(unit.strip_prefix("res")?)?.checked_sub(1)?;
    if unit >= UNITS {
        return None;
    }
    let (_, at) = UNIT_PARTS.iter().find(|(name, _)| *name == part)?;
    Some((unit, *at))
}

/// A VAE decoder module (`audio_vae.decoder.` stripped), `blocks` its upsampling blocks.
fn decoder_module(module: &str, blocks: usize) -> Option<String> {
    if let Some(layer) = module.strip_prefix("conv_in.layers.") {
        let layer = index(layer)?;
        return (layer < 2).then(|| format!("vae.dec.layer.{layer}"));
    }
    match module {
        "snake_out" => return Some(format!("vae.dec.layer.{}", blocks + 2)),
        "conv_out" => return Some(format!("vae.dec.layer.{}", blocks + 3)),
        _ => {}
    }
    if let Some(rest) = module.strip_prefix("sr_cond_layers.") {
        let (block, embed) = rest.split_once('.')?;
        let block = index(block)?;
        return (block < blocks && matches!(embed, "scale_embed" | "bias_embed"))
            .then(|| format!("vae.dec.sr_cond.{}.{embed}", block + 2));
    }
    let rest = module.strip_prefix("blocks.layers.")?;
    let (block, inner) = rest.split_once('.')?;
    let block = index(block)?;
    if block >= blocks {
        return None;
    }
    let stem = format!("vae.dec.layer.{}.block", block + 2);
    match inner {
        "snake" => Some(format!("{stem}.0")),
        "conv_t" => Some(format!("{stem}.1")),
        unit => {
            let (unit, at) = unit_of(unit)?;
            Some(format!("{stem}.{}.{at}", unit + 2))
        }
    }
}

/// A VAE encoder block's module (`audio_vae.encoder.blocks.layers.` stripped).
fn encoder_module(rest: &str, blocks: usize) -> Option<String> {
    let (block, inner) = rest.split_once('.')?;
    let block = index(block)?;
    if block >= blocks {
        return None;
    }
    let stem = format!("vae.enc.blk.{block}");
    match inner {
        "snake" => Some(format!("{stem}.sub.3")),
        "conv" => Some(format!("{stem}.sub.4")),
        unit => {
            let (unit, at) = unit_of(unit)?;
            Some(format!("{stem}.res.{unit}.{at}"))
        }
    }
}

/// **The GGUF's name of a release's tensor**, `(decoder_blocks, encoder_blocks)` the VAE's block counts, or `None` for a
/// name that is not VoxCPM2's.
pub(crate) fn name_of(
    published: &str,
    (decoder_blocks, encoder_blocks): (usize, usize),
) -> Option<Named> {
    for (prefix, stem) in STACKS {
        let Some(rest) = published.strip_prefix(prefix) else {
            continue;
        };
        if let Some(rope) = rest.strip_prefix("rope.") {
            return matches!(rope, "inv_freq" | "long_factor" | "short_factor")
                .then_some(Named::Aside);
        }
        if rest == "norm.weight" {
            return Some(Named::Tensor(format!("{stem}.output_norm.weight")));
        }
        let Some(rest) = rest.strip_prefix("layers.") else {
            continue;
        };
        let (layer, inner) = rest.split_once('.')?;
        let layer = index(layer)?;
        let (module, part) = split_part(inner)?;
        let (_, gguf) = LAYER_PARTS.iter().find(|(release, _)| *release == module)?;
        return Some(Named::Tensor(format!("{stem}.blk.{layer}.{gguf}.{part}")));
    }
    if published == "feat_encoder.special_token" {
        return Some(Named::Tensor("locenc.cls_token".to_owned()));
    }
    if published == "audio_vae.decoder._sr_boundaries" {
        return Some(Named::Aside);
    }
    let (module, part) = split_part(published)?;
    if let Some((_, gguf)) = MODULES.iter().find(|(release, _)| *release == module) {
        return Some(Named::Tensor(format!("{gguf}.{part}")));
    }
    if let Some(decoder) = module.strip_prefix("audio_vae.decoder.") {
        let stem = decoder_module(decoder, decoder_blocks)?;
        // the sample-rate tables are whole tensors (`….scale_embed.weight`), named without a part by the GGUF
        return Some(Named::Tensor(if stem.contains(".sr_cond.") {
            (part == "weight").then_some(stem)?
        } else {
            format!("{stem}.{part}")
        }));
    }
    if let Some(rest) = module.strip_prefix("audio_vae.encoder.blocks.layers.") {
        let stem = encoder_module(rest, encoder_blocks)?;
        return Some(Named::Tensor(format!("{stem}.{part}")));
    }
    None
}

fn type_of(dtype: SafetensorsDtype) -> Option<QuantizationType> {
    match dtype {
        SafetensorsDtype::U32 | SafetensorsDtype::I32 => Some(QuantizationType::I32),
        SafetensorsDtype::Bf16 => Some(QuantizationType::Bf16),
        SafetensorsDtype::F16 => Some(QuantizationType::F16),
        SafetensorsDtype::F32 => Some(QuantizationType::F32),
        _ => None,
    }
}

/// A member object of `config.json`.
fn section<'a>(
    config: &'a [(String, JsonValue)],
    key: &str,
) -> Result<&'a [(String, JsonValue)], ReleaseError> {
    object(
        member(config, key).ok_or_else(|| refused(format!("config.json declares no `{key}`")))?,
        &format!("config.json's `{key}`"),
    )
}

fn flag_of(members: &[(String, JsonValue)], key: &str) -> Result<bool, ReleaseError> {
    match member(members, key) {
        Some(JsonValue::Bool(value)) => Ok(*value),
        None => Ok(false),
        Some(_) => Err(refused(format!("config.json's `{key}` is not a flag"))),
    }
}

fn counts_of(members: &[(String, JsonValue)], key: &str) -> Result<Vec<u32>, ReleaseError> {
    member(members, key)
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused(format!("config.json declares no list `{key}`")))?
        .iter()
        .map(|value| {
            value
                .as_unsigned()
                .ok()
                .flatten()
                .and_then(|value| u32::try_from(value).ok())
                .ok_or_else(|| refused(format!("config.json's `{key}` is not a list of counts")))
        })
        .collect()
}

/// **The rotation's short factors** `config.json` gives (`lm_config.rope_scaling`, LongRoPE): the type held to
/// `longrope`, every factor a finite number.
fn short_factors(lm: &[(String, JsonValue)]) -> Result<Vec<f32>, ReleaseError> {
    let scaling = section(lm, "rope_scaling")?;
    if text_of(scaling, "type") != Some("longrope") {
        return Err(refused(
            "config.json's `lm_config.rope_scaling` is not LongRoPE",
        ));
    }
    member(scaling, "short_factor")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| refused("config.json declares no `short_factor`"))?
        .iter()
        .map(|value| match value {
            #[expect(
                clippy::cast_possible_truncation,
                reason = "the GGUF stores the factors as f32, as its converter writes them"
            )]
            JsonValue::Number(number) => number
                .lexeme()
                .parse::<f64>()
                .ok()
                .filter(|value| value.is_finite())
                .map(|value| value as f32)
                .ok_or_else(|| refused("a short factor is not a finite number")),
            _ => Err(refused("a short factor is not a number")),
        })
        .collect()
}

/// **The four special tokens' ids**, from `tokenizer.json`'s vocabulary (`model.vocab`) or its added tokens.
fn special_tokens(tokenizer: &JsonValue, metadata: &mut Metadata) -> Result<(), ReleaseError> {
    let tokenizer = object(tokenizer, "tokenizer.json")?;
    let vocabulary = member(tokenizer, "model")
        .and_then(JsonValue::as_object)
        .and_then(|model| member(model, "vocab"))
        .and_then(JsonValue::as_object);
    let added = member(tokenizer, "added_tokens").and_then(JsonValue::as_array);
    for (spelling, key) in SPECIAL_TOKENS {
        let in_vocabulary = vocabulary
            .and_then(|vocabulary| member(vocabulary, spelling))
            .and_then(|id| id.as_unsigned().ok().flatten());
        let in_added = || {
            added?.iter().find_map(|token| {
                let token = token.as_object()?;
                (text_of(token, "content") == Some(spelling))
                    .then(|| member(token, "id")?.as_unsigned().ok().flatten())
                    .flatten()
            })
        };
        let id = in_vocabulary
            .or_else(in_added)
            .ok_or_else(|| refused(format!("tokenizer.json holds no `{spelling}`")))?;
        metadata.unsigned(key, narrow(id, spelling)?);
    }
    Ok(())
}

/// **`config.json` under the keys a `voxcpm2` GGUF carries.** Returns the VAE's decoder and encoder block counts.
fn metadata_of(
    config: &[(String, JsonValue)],
    metadata: &mut Metadata,
) -> Result<(usize, usize), ReleaseError> {
    let lm = section(config, "lm_config")?;
    metadata.text("general.architecture", ARCHITECTURE);
    let unsigned = |metadata: &mut Metadata,
                    members: &[(String, JsonValue)],
                    from: &str,
                    key: &str|
     -> Result<(), ReleaseError> {
        metadata.unsigned(key, narrow(required_unsigned(members, from)?, from)?);
        Ok(())
    };
    for (from, key) in [
        ("num_hidden_layers", "voxcpm2.tslm.n_layers"),
        ("hidden_size", "voxcpm2.tslm.d_model"),
        ("num_attention_heads", "voxcpm2.tslm.n_heads"),
        ("num_key_value_heads", "voxcpm2.tslm.n_kv_heads"),
        ("kv_channels", "voxcpm2.tslm.head_dim"),
        ("intermediate_size", "voxcpm2.tslm.ff_dim"),
        ("max_position_embeddings", "voxcpm2.tslm.max_pos"),
        ("vocab_size", "voxcpm2.tslm.vocab_size"),
    ] {
        unsigned(metadata, lm, from, key)?;
    }
    unsigned(
        metadata,
        section(lm, "rope_scaling")?,
        "original_max_position_embeddings",
        "voxcpm2.tslm.rope_orig_max_pos",
    )?;
    metadata.float(
        "voxcpm2.tslm.rms_norm_eps",
        required_float(lm, "rms_norm_eps")?,
    );
    metadata.float("voxcpm2.tslm.rope_theta", required_float(lm, "rope_theta")?);
    metadata.flag("voxcpm2.tslm.use_mup", flag_of(lm, "use_mup")?);
    unsigned(
        metadata,
        config,
        "residual_lm_num_layers",
        "voxcpm2.ralm.n_layers",
    )?;
    metadata.flag(
        "voxcpm2.ralm.no_rope",
        flag_of(config, "residual_lm_no_rope")?,
    );
    for (from, stem) in [("encoder_config", "locenc"), ("dit_config", "locdit")] {
        let stack = section(config, from)?;
        for (field, key) in [
            ("num_layers", "n_layers"),
            ("hidden_dim", "d_model"),
            ("num_heads", "n_heads"),
            ("ffn_dim", "ff_dim"),
            ("kv_channels", "head_dim"),
        ] {
            unsigned(metadata, stack, field, &format!("voxcpm2.{stem}.{key}"))?;
        }
    }
    for (from, key) in [
        ("patch_size", "voxcpm2.patch_size"),
        ("feat_dim", "voxcpm2.feat_dim"),
        ("scalar_quantization_latent_dim", "voxcpm2.fsq.latent_dim"),
        ("scalar_quantization_scale", "voxcpm2.fsq.scale"),
        ("max_length", "voxcpm2.max_length"),
    ] {
        unsigned(metadata, config, from, key)?;
    }
    let flow = section(section(config, "dit_config")?, "cfm_config")?;
    metadata.float(
        "voxcpm2.cfm.inference_cfg_rate",
        required_float(flow, "inference_cfg_rate")?,
    );
    let vae = section(config, "audio_vae_config")?;
    for (from, key) in [
        ("latent_dim", "voxcpm2.vae.latent_dim"),
        ("decoder_dim", "voxcpm2.vae.decoder_dim"),
        ("encoder_dim", "voxcpm2.vae.encoder_dim"),
        ("sample_rate", "voxcpm2.vae.sample_rate"),
        ("out_sample_rate", "voxcpm2.vae.out_sample_rate"),
    ] {
        unsigned(metadata, vae, from, key)?;
    }
    let mut blocks = (0, 0);
    for (from, key) in [
        ("decoder_rates", "voxcpm2.vae.decoder_rates"),
        ("encoder_rates", "voxcpm2.vae.encoder_rates"),
        ("sr_bin_boundaries", "voxcpm2.vae.sr_bin_boundaries"),
    ] {
        let values = counts_of(vae, from)?;
        match from {
            "decoder_rates" => blocks.0 = values.len(),
            "encoder_rates" => blocks.1 = values.len(),
            _ => {}
        }
        metadata.array(key, ValueType::Uint32, MetadataArray::Uint32(values));
    }
    Ok(blocks)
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

/// **`config.json`'s quantization** (`quantization`: `bits`, `group_size`), none for a release in 16 bits.
fn declared(config: &[(String, JsonValue)]) -> Result<Option<(u64, u64)>, ReleaseError> {
    let Some(quantization) = member(config, "quantization") else {
        return Ok(None);
    };
    let quantization = object(quantization, "config.json's `quantization`")?;
    if let Some(mode) = text_of(quantization, "mode")
        && mode != "affine"
    {
        return Err(refused(format!(
            "config.json quantizes in MLX's `{mode}` mode; only `affine` is read"
        )));
    }
    Ok(Some((
        required_unsigned(quantization, "bits")?,
        required_unsigned(quantization, "group_size")?,
    )))
}

/// **An MLX matrix's code words held to the declared setting**: `[rows, words]` codes whose `.scales` and `.biases` are
/// `[rows, columns / group]` of one half or `f32` type, `columns` the words' codes at `bits` each.
fn check_codes(
    codes: &Found,
    found: &[Found],
    setting: Option<(u64, u64)>,
) -> Result<(), ReleaseError> {
    let refuse = |why: &str| {
        refused(format!(
            "{} is MLX affine code words {why}",
            codes.published
        ))
    };
    let (bits, group) = setting.ok_or_else(|| refuse("in a release config.json quantizes not"))?;
    let module = codes
        .published
        .strip_suffix(".weight")
        .ok_or_else(|| refuse("that are not a module's weight"))?;
    let sidecar = |part: &str| {
        found
            .iter()
            .find(|tensor| tensor.published == format!("{module}.{part}"))
    };
    let (Some(scales), Some(biases)) = (sidecar("scales"), sidecar("biases")) else {
        return Err(refuse("without its scales and biases"));
    };
    let [rows, words] = codes.shape.as_slice() else {
        return Err(refuse("that are not a matrix"));
    };
    let columns = words.saturating_mul(32) / bits.max(1);
    if bits == 0
        || group == 0
        || scales.shape != biases.shape
        || scales.dtype != biases.dtype
        || !matches!(
            scales.dtype,
            SafetensorsDtype::F16 | SafetensorsDtype::Bf16 | SafetensorsDtype::F32
        )
        || scales.shape != [*rows, columns / group]
        || columns % group != 0
    {
        return Err(refuse(&format!(
            "whose scales are not {bits} bits at a group of {group}"
        )));
    }
    Ok(())
}

/// **Reads a VoxCPM2 release directory** as the parts of its document.
pub(super) fn release_parts(
    directory: &Path,
    config_bytes: Vec<u8>,
    config: &[(String, JsonValue)],
) -> Result<ReleaseParts, ReleaseError> {
    let mut metadata = Metadata::default();
    let blocks = metadata_of(config, &mut metadata)?;
    let factors = short_factors(section(config, "lm_config")?)?;
    let tokenizer_bytes = read_file(directory, "tokenizer.json")?;
    special_tokens(&json_of(&tokenizer_bytes, "tokenizer.json")?, &mut metadata)?;
    let setting = declared(config)?;
    let mut found = Vec::new();
    let mut shards = Vec::new();
    for (index, (name, _)) in shard_names(directory)?.into_iter().enumerate() {
        let path = directory.join(&name);
        let (length, data_offset, tensors) =
            read_safetensors_directory(&path, SafetensorsLimits::default())
                .map_err(|error| ReleaseError::Safetensors(name.clone(), error))?;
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
    for codes in found
        .iter()
        .filter(|tensor| matches!(tensor.dtype, SafetensorsDtype::U32))
    {
        check_codes(codes, &found, setting)?;
    }
    let mut placed = Vec::with_capacity(found.len() + 1);
    for tensor in &found {
        match name_of(&tensor.published, blocks) {
            Some(Named::Aside) => {}
            Some(Named::Tensor(name)) => {
                let quantization = type_of(tensor.dtype).ok_or_else(|| {
                    refused(format!(
                        "{} is stored as {:?}, which no VoxCPM2 tensor is",
                        tensor.published, tensor.dtype
                    ))
                })?;
                placed.push(Placed {
                    name,
                    dimensions: tensor.shape.iter().rev().copied().collect(),
                    quantization,
                    length: tensor.length,
                    backing: Backing::Shard {
                        shard: tensor.shard,
                        offset: tensor.offset,
                    },
                });
            }
            None => {
                return Err(refused(format!(
                    "{} is no tensor of VoxCPM2",
                    tensor.published
                )));
            }
        }
    }
    let bytes: Vec<u8> = factors
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect();
    placed.push(Placed {
        name: FACTORS_TENSOR.to_owned(),
        dimensions: vec![factors.len() as u64],
        quantization: QuantizationType::F32,
        length: bytes.len() as u64,
        backing: Backing::Bytes(bytes.into_boxed_slice()),
    });
    let mut sources = vec![
        ("config.json", config_bytes),
        ("tokenizer.json", tokenizer_bytes),
    ];
    if directory.join("tokenizer_config.json").is_file() {
        sources.push((
            "tokenizer_config.json",
            read_file(directory, "tokenizer_config.json")?,
        ));
    }
    sources.extend(release_suppressed_tokens(directory, &mut metadata)?);
    let (tensors, files) = lay_out(placed, shards);
    Ok(ReleaseParts {
        sources,
        metadata,
        tensors,
        files,
    })
}

#[cfg(test)]
#[path = "release_voxcpm2_tests.rs"]
mod tests;
