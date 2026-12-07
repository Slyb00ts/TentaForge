// =============================================================================
// File: dflash.rs
// Description: Reads a DFlash block-diffusion drafter as its publisher exports it (a lalamo
//              speculator: `config.json` plus one safetensors file of 4-bit asymmetric matrices
//              under a block-32 randomized Hadamard transform) and decodes every matrix to the
//              effective weights the drafter computes with.
// Example: let config = read_dflash_config(&config_bytes)?;
//          let source = DFlashSource::read(&model_bytes)?;
//          let matrix = source.matrix("speculator.draft_model.context_projection", 5120, 25600)?;
// =============================================================================

//! **What the published file stores, and what it means.** Every drafter matrix `W` (`out × in`)
//! is published as a `HybridSpec`: 4-bit codes `q` with a BF16 scale `s` and a 4-bit zero point
//! `z` per group of 64 input columns, so the stored matrix is `Q[o, i] = (q - z) · s`, and two sign
//! vectors `s_in`, `s_out` of `±1`. The drafter computes `y = s_out ⊙ H(Q · H(s_in ⊙ x))`, where
//! `H` is the orthonormal Walsh–Hadamard transform applied independently to every block of 32
//! consecutive channels. `H` is symmetric, so the matrix that product applies is
//!
//! ```text
//! W[o, i] = s_out[o] · (H · Q · H)[o, i] · s_in[i]
//! ```
//!
//! and [`HybridMatrix::effective_rows`] computes exactly that, 32 rows at a time: the transform
//! along the input axis of each row, then along the output axis of each column, then the signs.
//! A consumer re-encodes those rows into its own resident format (the AMD drafter uses `Q8_0`),
//! which is the one lossy step and is recorded as the drafter's lineage there.
//!
//! **Layout of the exported parameters** (the publisher's `IntSpec` export, `output_input`):
//! `weights` is `U8 [out, in/2]`, two codes per byte, the lower nibble first; `scales` is
//! `BF16 [in/64, out]` and `zero_points` is `U8 [in/64, out/2]`, the lower nibble first along the
//! output axis — the group axis leads. Signs are `I32`. Nothing here is executed: the file is data
//! read through [`SafetensorsDocument`], which bounds the header, validates every extent and
//! hashes every byte it is handed.

use crate::json::{self, JsonBudget, JsonLimits, JsonValue};
use crate::safetensors::{
    SafetensorsBudget, SafetensorsDocument, SafetensorsDtype, SafetensorsError, SafetensorsLimits,
};

/// The Hadamard block the publisher's incoherence processing uses.
pub const DFLASH_HADAMARD_BLOCK: usize = 32;
/// The input columns one scale and zero point cover.
pub const DFLASH_GROUP: usize = 64;

/// The `HybridSpec` string every drafter matrix of the supported export carries, exactly.
const HYBRID_SPEC: &str = "{\"adapter_spec\":null,\"incoherence_block_size\":32,\"incoherence_processing_mode\":\"input_output\",\"quantization_spec\":{\"bits\":4,\"group_size\":64,\"is_symmetric\":false,\"layout\":\"output_input\",\"type\":\"IntSpec\"},\"type\":\"HybridSpec\"}";
/// The `IntSpec` string of its quantized part, exactly.
const INT_SPEC: &str = "{\"bits\":4,\"group_size\":64,\"is_symmetric\":false,\"layout\":\"output_input\",\"type\":\"IntSpec\"}";

/// Why a drafter source was refused.
#[derive(Debug)]
pub enum DFlashError {
    /// `config.json` is not a supported DFlash speculator configuration.
    Config(String),
    /// The safetensors container itself was refused.
    Container(SafetensorsError),
    /// A tensor is missing, of another dtype or shape, or carries an unsupported encoding.
    Tensor { name: String, reason: String },
}

impl std::fmt::Display for DFlashError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Config(reason) => write!(formatter, "DFlash config: {reason}"),
            Self::Container(error) => write!(formatter, "DFlash weights: {error}"),
            Self::Tensor { name, reason } => write!(formatter, "DFlash tensor {name}: {reason}"),
        }
    }
}

impl std::error::Error for DFlashError {}

pub(crate) fn config_error(reason: impl Into<String>) -> DFlashError {
    DFlashError::Config(reason.into())
}

pub(crate) fn tensor_error(name: &str, reason: impl Into<String>) -> DFlashError {
    DFlashError::Tensor {
        name: name.to_owned(),
        reason: reason.into(),
    }
}

/// **The supported DFlash drafter's shape**, read from `config.json` and held to the one
/// architecture this runtime computes: attention mixers without gate, biases, sinks or soft cap,
/// pre-norms only, a gated SiLU MLP, and a dynamic two-tap causal convolution around both the
/// mixer and the MLP.
#[derive(Clone, Debug, PartialEq)]
pub struct DFlashConfig {
    pub model_dim: usize,
    pub hidden_dim: usize,
    /// Positions one draft pass runs: the anchor token and `block_size - 1` mask positions.
    pub block_size: usize,
    pub mask_token_id: u32,
    /// The target layers (0-based) whose residual output conditions the drafter, in order.
    pub target_layer_ids: Vec<u32>,
    pub num_target_layers: u32,
    pub vocab_size: u32,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_base: f64,
    /// Every RMS norm's epsilon.
    pub norm_epsilon: f32,
    pub attention_scale: f32,
    /// The attention window: a block query sees a context key at distance at most
    /// `sliding_window / 2` (the publisher's non-causal window rule).
    pub sliding_window: u32,
    pub conv_kernel: usize,
    pub conv_group: usize,
    /// **Each drafter layer's own window, where the publisher's layer kinds name one** (`layer_types`, z-lab's Gemma 4
    /// drafter): `Some(w)` is a `sliding_attention` layer, causal over the context and the block, a query at `q` seeing
    /// a key at `k` where `k <= q` and `q - k < w`; `None` is the rule of [`Self::sliding_window`] (non-causal). One
    /// entry a layer.
    pub causal_windows: Vec<Option<u32>>,
    /// The publisher's soft cap of the drafter's logits (`final_logit_softcapping`; zero none): it changes no greedy
    /// proposal, only a drawn one's distribution.
    pub soft_cap: f32,
}

impl DFlashConfig {
    /// **Whether a layer of this drafter attends causally under its own window** ([`Self::causal_windows`]).
    #[must_use]
    pub fn has_causal_windows(&self) -> bool {
        self.causal_windows.iter().any(Option::is_some)
    }

    /// The width of one position's context features: every target layer's residual, concatenated.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.target_layer_ids.len() * self.model_dim
    }

    /// `heads · head_dim + 2 · kv_heads · head_dim`: the fused query/key/value projection's rows.
    #[must_use]
    pub fn qkv_rows(&self) -> usize {
        (self.heads + 2 * self.kv_heads) * self.head_dim
    }

    /// One layer's key and value width: `2 · kv_heads · head_dim`.
    #[must_use]
    pub fn layer_kv_width(&self) -> usize {
        2 * self.kv_heads * self.head_dim
    }

    /// The rows of one convolution's coefficient projection: two sides, `conv_kernel` taps, one
    /// coefficient per group of `conv_group` channels.
    #[must_use]
    pub fn conv_projection_rows(&self) -> usize {
        2 * self.conv_kernel * (self.model_dim / self.conv_group)
    }
}

pub(crate) fn object<'a>(
    value: &'a JsonValue,
    what: &str,
) -> Result<&'a [(String, JsonValue)], DFlashError> {
    value
        .as_object()
        .ok_or_else(|| config_error(format!("{what} is not an object")))
}

pub(crate) fn field<'a>(
    members: &'a [(String, JsonValue)],
    key: &str,
) -> Result<&'a JsonValue, DFlashError> {
    json::member(members, key).ok_or_else(|| config_error(format!("{key} is missing")))
}

pub(crate) fn unsigned(members: &[(String, JsonValue)], key: &str) -> Result<u64, DFlashError> {
    field(members, key)?
        .as_unsigned()
        .map_err(|error| config_error(format!("{key}: {error:?}")))?
        .ok_or_else(|| config_error(format!("{key} is not an unsigned integer")))
}

pub(crate) fn float(members: &[(String, JsonValue)], key: &str) -> Result<f64, DFlashError> {
    match field(members, key)? {
        JsonValue::Number(number) => number
            .lexeme()
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite())
            .ok_or_else(|| config_error(format!("{key} is not a finite number"))),
        _ => Err(config_error(format!("{key} is not a number"))),
    }
}

pub(crate) fn text<'a>(
    members: &'a [(String, JsonValue)],
    key: &str,
) -> Result<&'a str, DFlashError> {
    field(members, key)?
        .as_text()
        .ok_or_else(|| config_error(format!("{key} is not a string")))
}

pub(crate) fn expect_text(
    members: &[(String, JsonValue)],
    key: &str,
    wanted: &str,
) -> Result<(), DFlashError> {
    let found = text(members, key)?;
    if found == wanted {
        Ok(())
    } else {
        Err(config_error(format!(
            "{key} is {found}; only {wanted} is supported"
        )))
    }
}

pub(crate) fn expect_bool(
    members: &[(String, JsonValue)],
    key: &str,
    wanted: bool,
) -> Result<(), DFlashError> {
    match field(members, key)? {
        JsonValue::Bool(value) if *value == wanted => Ok(()),
        _ => Err(config_error(format!("{key} must be {wanted}"))),
    }
}

/// A member that must be `null` (an absent optional part), or absent.
fn expect_null(members: &[(String, JsonValue)], key: &str) -> Result<(), DFlashError> {
    match json::member(members, key) {
        None | Some(JsonValue::Null) => Ok(()),
        Some(_) => Err(config_error(format!(
            "{key} must be null; it is not supported"
        ))),
    }
}

/// An RMS norm with a scale and nothing else; answers its epsilon.
fn rms_norm(value: &JsonValue, what: &str) -> Result<f64, DFlashError> {
    let members = object(value, what)?;
    expect_null(members, "scale_offset")?;
    expect_bool(members, "subtract_mean", false)?;
    expect_bool(members, "has_scale", true)?;
    expect_bool(members, "has_biases", false)?;
    float(members, "epsilon")
}

/// An unscaled rotary embedding; answers its base and head width.
fn rope(value: &JsonValue) -> Result<(f64, u64), DFlashError> {
    let members = object(value, "rope_config")?;
    expect_text(members, "type", "UnscaledRoPEConfig")?;
    Ok((float(members, "base")?, unsigned(members, "head_dim")?))
}

fn conv(value: &JsonValue) -> Result<(u64, u64), DFlashError> {
    let members = object(value, "conv config")?;
    let inner = object(field(members, "conv_config")?, "conv_config")?;
    expect_bool(inner, "has_biases", false)?;
    Ok((
        unsigned(members, "conv_kernel_size")?,
        unsigned(members, "conv_group_size")?,
    ))
}

/// Two values that spell the same configuration: equal structure, keys and spellings, wherever in
/// the file each was written (a number's position is part of its parsed form, not of its value).
fn same_value(left: &JsonValue, right: &JsonValue) -> bool {
    match (left, right) {
        (JsonValue::Object(a), JsonValue::Object(b)) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b)
                    .all(|((ka, va), (kb, vb))| ka == kb && same_value(va, vb))
        }
        (JsonValue::Array(a), JsonValue::Array(b)) => {
            a.len() == b.len() && a.iter().zip(b).all(|(va, vb)| same_value(va, vb))
        }
        (JsonValue::Number(a), JsonValue::Number(b)) => a.lexeme() == b.lexeme(),
        (a, b) => a == b,
    }
}

/// The limits `config.json` is read under: a few kilobytes of nested objects.
pub(crate) const CONFIG_LIMITS: JsonLimits = JsonLimits {
    depth: 16,
    string_bytes: 4096,
    values: 16_384,
    number_bytes: 64,
};

/// **Reads a DFlash speculator `config.json`** and holds it to the supported architecture: every
/// option that would change what a layer computes must have the one value this runtime computes,
/// and every layer must be the same as the first. A weaver tree builder, if present, is ignored
/// (drafts are linear chains).
pub fn read_dflash_config(bytes: &[u8]) -> Result<DFlashConfig, DFlashError> {
    let mut budget = JsonBudget::new(CONFIG_LIMITS.values, 1 << 20, 1 << 16);
    let root = json::read_json(bytes, CONFIG_LIMITS, &mut budget)
        .map_err(|error| config_error(format!("{error:?}")))?;
    let root = object(&root, "the document")?;
    expect_text(root, "type", "SpeculatorModelConfig")?;
    let speculator = object(field(root, "speculator_config")?, "speculator_config")?;
    expect_text(speculator, "type", "DFlashSpeculatorConfig")?;
    let draft = object(field(speculator, "draft_config")?, "draft_config")?;

    let usize_of = |key: &str| -> Result<usize, DFlashError> {
        usize::try_from(unsigned(draft, key)?)
            .map_err(|_| config_error(format!("{key} is too large")))
    };
    let model_dim = usize_of("model_dim")?;
    let hidden_dim = usize_of("hidden_dim")?;
    let block_size = usize_of("block_size")?;
    let mask_token_id = u32::try_from(unsigned(draft, "mask_token_id")?)
        .map_err(|_| config_error("mask_token_id is past u32"))?;
    let num_target_layers = u32::try_from(unsigned(draft, "num_target_layers")?)
        .map_err(|_| config_error("num_target_layers is past u32"))?;
    let vocab_size = u32::try_from(unsigned(draft, "vocab_size")?)
        .map_err(|_| config_error("vocab_size is past u32"))?;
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
    if object(
        field(draft, "context_projection_config")?,
        "context_projection_config",
    )?
    .iter()
    .next()
    .is_some()
    {
        return Err(config_error("context_projection_config carries options"));
    }
    let context_epsilon = rms_norm(field(draft, "context_norm_config")?, "context_norm_config")?;
    let output_epsilon = rms_norm(field(draft, "output_norm_config")?, "output_norm_config")?;
    let (rope_base, rope_head) = rope(field(draft, "rope_config")?)?;

    let layer_values = field(draft, "layer_configs")?
        .as_array()
        .ok_or_else(|| config_error("layer_configs is not an array"))?;
    let first = layer_values
        .first()
        .ok_or_else(|| config_error("layer_configs is empty"))?;
    if layer_values.iter().any(|layer| !same_value(layer, first)) {
        return Err(config_error("the layers are not all the same"));
    }
    let layer = object(first, "a layer config")?;
    for key in [
        "post_mixer_norm_config",
        "post_mlp_norm_config",
        "hidden_dim",
        "ple_config",
        "kv_source_layer_index",
    ] {
        expect_null(layer, key)?;
    }
    expect_bool(layer, "has_post_layer_scalar", false)?;
    let pre_mixer = rms_norm(
        field(layer, "pre_mixer_norm_config")?,
        "pre_mixer_norm_config",
    )?;
    let pre_mlp = rms_norm(field(layer, "pre_mlp_norm_config")?, "pre_mlp_norm_config")?;
    let mixer_conv = conv(field(layer, "mixer_conv_config")?)?;
    let mlp_conv = conv(field(layer, "mlp_conv_config")?)?;
    if mixer_conv != mlp_conv {
        return Err(config_error(
            "the mixer and MLP convolutions differ in shape",
        ));
    }
    let (layer_rope_base, layer_rope_head) = rope(field(layer, "rope_config")?)?;

    let mixer = object(field(layer, "mixer_config")?, "mixer_config")?;
    expect_text(mixer, "type", "AttentionConfig")?;
    for (key, wanted) in [
        ("is_causal", false),
        ("has_sinks", false),
        ("has_out_biases", false),
        ("normalize_values", false),
        ("is_kv_sharing", false),
        ("has_qkvg_biases", false),
        ("has_gate", false),
    ] {
        expect_bool(mixer, key, wanted)?;
    }
    expect_null(mixer, "logit_soft_cap")?;
    let query_epsilon = rms_norm(field(mixer, "query_norm_config")?, "query_norm_config")?;
    let key_epsilon = rms_norm(field(mixer, "key_norm_config")?, "key_norm_config")?;
    let heads =
        usize::try_from(unsigned(mixer, "num_heads")?).map_err(|_| config_error("num_heads"))?;
    let kv_heads =
        usize::try_from(unsigned(mixer, "num_groups")?).map_err(|_| config_error("num_groups"))?;
    let head_dim =
        usize::try_from(unsigned(mixer, "head_dim")?).map_err(|_| config_error("head_dim"))?;
    let attention_scale = float(mixer, "scale")?;
    let sliding_window = u32::try_from(unsigned(mixer, "sliding_window_size")?)
        .map_err(|_| config_error("sliding_window_size is past u32"))?;

    let mlp = object(field(layer, "mlp_config")?, "mlp_config")?;
    expect_text(mlp, "type", "DenseMLPConfig")?;
    for key in ["has_up_biases", "has_down_biases"] {
        expect_bool(mlp, key, false)?;
    }
    for key in ["gate_clipping", "up_clipping"] {
        expect_null(mlp, key)?;
    }
    let activation = object(field(mlp, "activation")?, "activation")?;
    expect_text(activation, "type", "SiLU")?;
    if float(activation, "alpha")? != 1.0 {
        return Err(config_error("only SiLU with alpha 1 is supported"));
    }

    let epsilons = [
        context_epsilon,
        output_epsilon,
        pre_mixer,
        pre_mlp,
        query_epsilon,
        key_epsilon,
    ];
    if epsilons.iter().any(|epsilon| *epsilon != epsilons[0]) {
        return Err(config_error("the norms do not share one epsilon"));
    }
    let (conv_kernel, conv_group) = mixer_conv;
    let config = DFlashConfig {
        model_dim,
        hidden_dim,
        block_size,
        mask_token_id,
        target_layer_ids,
        num_target_layers,
        vocab_size,
        layers: layer_values.len(),
        heads,
        kv_heads,
        head_dim,
        rope_base,
        norm_epsilon: epsilons[0] as f32,
        attention_scale: attention_scale as f32,
        sliding_window,
        conv_kernel: usize::try_from(conv_kernel).map_err(|_| config_error("conv_kernel_size"))?,
        conv_group: usize::try_from(conv_group).map_err(|_| config_error("conv_group_size"))?,
        causal_windows: vec![None; layer_values.len()],
        soft_cap: 0.0,
    };
    let rope_head_matches = rope_head == layer_rope_head
        && layer_rope_base == rope_base
        && usize::try_from(rope_head).ok() == Some(head_dim);
    let shaped = rope_head_matches
        && config.heads.is_multiple_of(config.kv_heads.max(1))
        && config.kv_heads > 0
        && config.head_dim.is_multiple_of(2)
        && config.block_size >= 2
        && config.conv_kernel == 2
        && config.conv_group > 0
        && config.model_dim.is_multiple_of(config.conv_group)
        && config.model_dim.is_multiple_of(DFLASH_GROUP)
        && config.hidden_dim.is_multiple_of(DFLASH_GROUP)
        && (config.heads * config.head_dim).is_multiple_of(DFLASH_GROUP)
        && config.mask_token_id < config.vocab_size;
    if !shaped {
        return Err(config_error(
            "the shape is not one this runtime computes (rotary head, grouped heads, block, \
             two-tap convolution, 64-column groups)",
        ));
    }
    Ok(config)
}

/// **A drafter's published weights**: the validated container over the bytes it was read from.
/// The SHA-256 [`Self::sha256`] answers is of exactly those bytes — the ones every decode reads.
#[derive(Debug)]
pub struct DFlashSource<'a> {
    bytes: &'a [u8],
    document: SafetensorsDocument,
}

/// One published matrix: its codes, scales, zero points and signs, borrowed from the source.
#[derive(Clone, Copy, Debug)]
pub struct HybridMatrix<'a> {
    rows: usize,
    columns: usize,
    codes: &'a [u8],
    scales: &'a [u8],
    zero_points: &'a [u8],
    input_signs: &'a [u8],
    output_signs: &'a [u8],
}

impl<'a> DFlashSource<'a> {
    /// **Validates `bytes` as a safetensors container** and hashes every byte of it. The bytes are
    /// the ones every later decode reads, so a caller that compares [`Self::sha256`] with a pin has
    /// verified exactly what it converts.
    pub fn read(bytes: &'a [u8]) -> Result<Self, DFlashError> {
        let mut budget = SafetensorsBudget::single_file(SafetensorsLimits::default())
            .map_err(DFlashError::Container)?;
        let document = SafetensorsDocument::read(bytes, bytes.len() as u64, &mut budget)
            .map_err(DFlashError::Container)?;
        Ok(Self { bytes, document })
    }

    #[must_use]
    pub const fn sha256(&self) -> [u8; 32] {
        self.document.sha256()
    }

    #[must_use]
    pub const fn document(&self) -> &SafetensorsDocument {
        &self.document
    }

    pub(crate) fn tensor(
        &self,
        name: &str,
        dtype: SafetensorsDtype,
        shape: &[u64],
    ) -> Result<&'a [u8], DFlashError> {
        let tensor = self
            .document
            .tensor(name)
            .ok_or_else(|| tensor_error(name, "is missing"))?;
        if tensor.dtype != dtype || tensor.shape != shape {
            return Err(tensor_error(
                name,
                format!(
                    "is {:?} {:?}; {dtype:?} {shape:?} was expected",
                    tensor.dtype, tensor.shape
                ),
            ));
        }
        let start = self
            .document
            .data_offset()
            .checked_add(tensor.relative_offset)
            .and_then(|start| usize::try_from(start).ok())
            .ok_or_else(|| tensor_error(name, "lies past the address space"))?;
        let end = usize::try_from(tensor.byte_len)
            .ok()
            .and_then(|length| start.checked_add(length))
            .ok_or_else(|| tensor_error(name, "lies past the address space"))?;
        self.bytes
            .get(start..end)
            .ok_or_else(|| tensor_error(name, "lies past the file"))
    }

    /// An `F32` vector of `length` values.
    pub fn f32_vector(&self, name: &str, length: usize) -> Result<Vec<f32>, DFlashError> {
        let bytes = self.tensor(name, SafetensorsDtype::F32, &[length as u64])?;
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
            .collect())
    }

    /// A `BF16` tensor of `shape`, widened exactly to `f32`, in storage order.
    pub fn bf16_tensor(&self, name: &str, shape: &[u64]) -> Result<Vec<f32>, DFlashError> {
        let bytes = self.tensor(name, SafetensorsDtype::Bf16, shape)?;
        Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|half| bf16_to_f32(u16::from_le_bytes([half[0], half[1]])))
            .collect())
    }

    /// **The published matrix `<prefix>.weights`** of `rows × columns`, checked against the
    /// supported encoding and every part's dtype and shape.
    pub fn matrix(
        &self,
        prefix: &str,
        rows: usize,
        columns: usize,
    ) -> Result<HybridMatrix<'a>, DFlashError> {
        let name = format!("{prefix}.weights");
        let blocked = rows.is_multiple_of(DFLASH_HADAMARD_BLOCK)
            && columns.is_multiple_of(DFLASH_GROUP)
            && rows.is_multiple_of(4);
        if !blocked {
            return Err(tensor_error(&name, "is not a whole number of blocks"));
        }
        for (key, wanted) in [
            (format!("{name}.spec"), HYBRID_SPEC),
            (format!("{name}.quantized.spec"), INT_SPEC),
        ] {
            if self.document.metadata(&key) != Some(wanted) {
                return Err(tensor_error(
                    &name,
                    format!("{key} is not the supported encoding"),
                ));
            }
        }
        let groups = (columns / DFLASH_GROUP) as u64;
        let (r, c) = (rows as u64, columns as u64);
        let matrix = HybridMatrix {
            rows,
            columns,
            codes: self.tensor(
                &format!("{name}.quantized.weights"),
                SafetensorsDtype::U8,
                &[r, c / 2],
            )?,
            scales: self.tensor(
                &format!("{name}.quantized.scales"),
                SafetensorsDtype::Bf16,
                &[groups, r],
            )?,
            zero_points: self.tensor(
                &format!("{name}.quantized.zero_points"),
                SafetensorsDtype::U8,
                &[groups, r / 2],
            )?,
            input_signs: self.tensor(
                &format!("{name}.incoherence_signs.input_signs"),
                SafetensorsDtype::I32,
                &[c],
            )?,
            output_signs: self.tensor(
                &format!("{name}.incoherence_signs.output_signs"),
                SafetensorsDtype::I32,
                &[r],
            )?,
        };
        let signs_are_units = [matrix.input_signs, matrix.output_signs]
            .iter()
            .all(|signs| {
                signs.as_chunks::<4>().0.iter().all(|word| {
                    matches!(
                        i32::from_le_bytes([word[0], word[1], word[2], word[3]]),
                        1 | -1
                    )
                })
            });
        if !signs_are_units {
            return Err(tensor_error(&name, "a sign is neither 1 nor -1"));
        }
        Ok(matrix)
    }
}

/// `bf16` bits widened to `f32`: exact.
#[must_use]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

fn sign(bytes: &[u8], index: usize) -> f32 {
    let word = &bytes[index * 4..index * 4 + 4];
    if i32::from_le_bytes([word[0], word[1], word[2], word[3]]) < 0 {
        -1.0
    } else {
        1.0
    }
}

/// The orthonormal Walsh–Hadamard transform of 32 values in natural (Sylvester) order, in place.
fn hadamard32(values: &mut [f32]) {
    let mut half = 1;
    while half < DFLASH_HADAMARD_BLOCK {
        for start in (0..DFLASH_HADAMARD_BLOCK).step_by(2 * half) {
            for index in start..start + half {
                let (left, right) = (values[index], values[index + half]);
                values[index] = left + right;
                values[index + half] = left - right;
            }
        }
        half *= 2;
    }
    let normalization = 1.0 / (DFLASH_HADAMARD_BLOCK as f32).sqrt();
    for value in values.iter_mut() {
        *value *= normalization;
    }
}

impl HybridMatrix<'_> {
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.rows
    }

    #[must_use]
    pub const fn columns(&self) -> usize {
        self.columns
    }

    /// The stored (pre-transform) value `Q[row, column] = (q - z) · s`.
    #[must_use]
    pub fn stored(&self, row: usize, column: usize) -> f32 {
        let byte = self.codes[row * (self.columns / 2) + column / 2];
        let code = (byte >> (4 * (column % 2))) & 0x0f;
        let group = column / DFLASH_GROUP;
        let scale_at = (group * self.rows + row) * 2;
        let scale = bf16_to_f32(u16::from_le_bytes([
            self.scales[scale_at],
            self.scales[scale_at + 1],
        ]));
        let zero_byte = self.zero_points[group * (self.rows / 2) + row / 2];
        let zero = (zero_byte >> (4 * (row % 2))) & 0x0f;
        (f32::from(code) - f32::from(zero)) * scale
    }

    /// The input sign of `column` and the output sign of `row`, as `±1`.
    #[must_use]
    pub fn signs(&self, row: usize, column: usize) -> (f32, f32) {
        (sign(self.output_signs, row), sign(self.input_signs, column))
    }

    /// **The effective weights of rows `first .. first + 32`**, row-major into `out`
    /// (`32 × columns` values): the stored matrix transformed along both axes and signed. `first`
    /// must be a multiple of 32.
    ///
    /// # Panics
    /// When `first` is not a block start inside the matrix or `out` is not `32 × columns` long.
    pub fn effective_rows(&self, first: usize, out: &mut [f32]) {
        let block = DFLASH_HADAMARD_BLOCK;
        assert!(first.is_multiple_of(block) && first + block <= self.rows);
        assert_eq!(out.len(), block * self.columns);
        for (offset, row) in out.chunks_exact_mut(self.columns).enumerate() {
            let at = first + offset;
            for (column, value) in row.iter_mut().enumerate() {
                *value = self.stored(at, column);
            }
            for chunk in row.chunks_exact_mut(block) {
                hadamard32(chunk);
            }
        }
        let mut column_values = [0.0_f32; DFLASH_HADAMARD_BLOCK];
        for column in 0..self.columns {
            for (offset, value) in column_values.iter_mut().enumerate() {
                *value = out[offset * self.columns + column];
            }
            hadamard32(&mut column_values);
            for (offset, value) in column_values.iter().enumerate() {
                out[offset * self.columns + column] = *value;
            }
        }
        for (offset, row) in out.chunks_exact_mut(self.columns).enumerate() {
            let output_sign = sign(self.output_signs, first + offset);
            for (column, value) in row.iter_mut().enumerate() {
                *value *= output_sign * sign(self.input_signs, column);
            }
        }
    }
}

#[cfg(test)]
mod dflash_tests {
    use super::*;

    /// A tiny xorshift generator, so the tests need nothing outside this crate.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
    }

    fn bf16_bits(value: f32) -> u16 {
        // Truncation is enough for test inputs: they are compared after the same widening.
        (value.to_bits() >> 16) as u16
    }

    /// Builds one published matrix of `rows × columns` with random codes, scales, zero points and
    /// signs, as a whole safetensors file.
    fn synthetic(rows: usize, columns: usize, seed: u64) -> Vec<u8> {
        let mut rng = Rng(seed);
        let groups = columns / DFLASH_GROUP;
        let name = "m.weights";
        let codes: Vec<u8> = (0..rows * columns / 2).map(|_| rng.next() as u8).collect();
        let scales: Vec<u8> = (0..groups * rows)
            .flat_map(|_| {
                let scale = 0.001 + (rng.next() % 1000) as f32 * 1e-5;
                bf16_bits(scale).to_le_bytes()
            })
            .collect();
        let zeros: Vec<u8> = (0..groups * rows / 2).map(|_| rng.next() as u8).collect();
        let signs = |count: usize, rng: &mut Rng| -> Vec<u8> {
            (0..count)
                .flat_map(|_| if rng.next() & 1 == 0 { 1_i32 } else { -1 }.to_le_bytes())
                .collect()
        };
        let input_signs = signs(columns, &mut rng);
        let output_signs = signs(rows, &mut rng);
        let parts: Vec<(String, &str, Vec<u64>, Vec<u8>)> = vec![
            (
                format!("{name}.quantized.weights"),
                "U8",
                vec![rows as u64, columns as u64 / 2],
                codes,
            ),
            (
                format!("{name}.quantized.scales"),
                "BF16",
                vec![groups as u64, rows as u64],
                scales,
            ),
            (
                format!("{name}.quantized.zero_points"),
                "U8",
                vec![groups as u64, rows as u64 / 2],
                zeros,
            ),
            (
                format!("{name}.incoherence_signs.input_signs"),
                "I32",
                vec![columns as u64],
                input_signs,
            ),
            (
                format!("{name}.incoherence_signs.output_signs"),
                "I32",
                vec![rows as u64],
                output_signs,
            ),
        ];
        let escape = |text: &str| text.replace('"', "\\\"");
        let mut header = format!(
            "{{\"__metadata__\":{{\"{name}.spec\":\"{}\",\"{name}.quantized.spec\":\"{}\"}}",
            escape(HYBRID_SPEC),
            escape(INT_SPEC)
        );
        let mut offset = 0_usize;
        for (tensor, dtype, shape, bytes) in &parts {
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            header.push_str(&format!(
                ",\"{tensor}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{}]}}",
                shape.join(","),
                offset + bytes.len()
            ));
            offset += bytes.len();
        }
        header.push('}');
        while (8 + header.len()) % 8 != 0 {
            header.push(' ');
        }
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend_from_slice(header.as_bytes());
        for (_, _, _, bytes) in parts {
            file.extend_from_slice(&bytes);
        }
        file
    }

    /// `H[a][b] = (-1)^popcount(a & b) / sqrt(32)`, written from the definition rather than the
    /// butterfly.
    fn hadamard_entry(a: usize, b: usize) -> f64 {
        let sign = if (a & b).count_ones().is_multiple_of(2) {
            1.0
        } else {
            -1.0
        };
        sign / (DFLASH_HADAMARD_BLOCK as f64).sqrt()
    }

    #[test]
    fn effective_rows_are_the_signed_two_sided_hadamard_of_the_stored_matrix() {
        let (rows, columns) = (64, 128);
        let file = synthetic(rows, columns, 0x9e37_79b9_7f4a_7c15);
        let source = DFlashSource::read(&file).expect("a valid container");
        let matrix = source.matrix("m", rows, columns).expect("the matrix");
        let mut rng = Rng(7);
        for first in [0, 32] {
            let mut band = vec![0.0_f32; 32 * columns];
            matrix.effective_rows(first, &mut band);
            for _ in 0..200 {
                let offset = (rng.next() % 32) as usize;
                let column = (rng.next() % columns as u64) as usize;
                let row = first + offset;
                // W[o,i] = s_out[o] s_in[i] Σ_a Σ_b H[o%32][a] Q[o0+a, i0+b] H[b][i%32].
                let (row_block, column_block) = (row - row % 32, column - column % 32);
                let mut expected = 0.0_f64;
                for a in 0..32 {
                    for b in 0..32 {
                        expected += hadamard_entry(row % 32, a)
                            * f64::from(matrix.stored(row_block + a, column_block + b))
                            * hadamard_entry(b, column % 32);
                    }
                }
                let (output_sign, input_sign) = matrix.signs(row, column);
                expected *= f64::from(output_sign * input_sign);
                let found = f64::from(band[offset * columns + column]);
                assert!(
                    (found - expected).abs() <= 1e-5 * (1.0 + expected.abs()),
                    "W[{row},{column}] = {found}, the definition gives {expected}"
                );
            }
        }
    }

    #[test]
    fn effective_rows_apply_what_the_published_product_computes() {
        // The publisher's product: y = s_out ⊙ H(Q · H(s_in ⊙ x)), evaluated on random inputs, must
        // equal the folded matrix times x.
        let (rows, columns) = (32, 128);
        let file = synthetic(rows, columns, 42);
        let source = DFlashSource::read(&file).expect("a valid container");
        let matrix = source.matrix("m", rows, columns).expect("the matrix");
        let mut band = vec![0.0_f32; rows * columns];
        matrix.effective_rows(0, &mut band);
        let mut rng = Rng(99);
        for _ in 0..8 {
            let x: Vec<f64> = (0..columns)
                .map(|_| (rng.next() % 2001) as f64 / 1000.0 - 1.0)
                .collect();
            let transformed: Vec<f64> = (0..columns)
                .map(|column| {
                    let block = column - column % 32;
                    (0..32)
                        .map(|b| {
                            hadamard_entry(column % 32, b)
                                * f64::from(matrix.signs(0, block + b).1)
                                * x[block + b]
                        })
                        .sum()
                })
                .collect();
            let stored: Vec<f64> = (0..rows)
                .map(|row| {
                    (0..columns)
                        .map(|column| f64::from(matrix.stored(row, column)) * transformed[column])
                        .sum()
                })
                .collect();
            for row in 0..rows {
                let published: f64 = (0..32)
                    .map(|a| hadamard_entry(row % 32, a) * stored[a])
                    .sum::<f64>()
                    * f64::from(matrix.signs(row, 0).0);
                let folded: f64 = (0..columns)
                    .map(|column| f64::from(band[row * columns + column]) * x[column])
                    .sum();
                assert!(
                    (published - folded).abs() <= 1e-4 * (1.0 + published.abs()),
                    "row {row}: published {published}, folded {folded}"
                );
            }
        }
    }

    #[test]
    fn a_matrix_in_another_encoding_or_shape_is_refused() {
        let file = synthetic(32, 64, 5);
        let source = DFlashSource::read(&file).expect("a valid container");
        assert!(
            source.matrix("m", 32, 128).is_err(),
            "a wrong shape was admitted"
        );
        assert!(
            source.matrix("n", 32, 64).is_err(),
            "a missing matrix was admitted"
        );
        let changed = String::from_utf8_lossy(&file).replace("\"bits\\\":4", "\"bits\\\":8");
        let mut changed = changed.into_bytes();
        changed.truncate(file.len());
        if let Ok(source) = DFlashSource::read(&changed) {
            assert!(
                source.matrix("m", 32, 64).is_err(),
                "an 8-bit spec was admitted"
            );
        }
    }

    #[test]
    fn the_butterfly_is_the_natural_order_hadamard() {
        for index in 0..32 {
            let mut unit = [0.0_f32; 32];
            unit[index] = 1.0;
            hadamard32(&mut unit);
            for (other, value) in unit.iter().enumerate() {
                assert!((f64::from(*value) - hadamard_entry(other, index)).abs() < 1e-7);
            }
        }
    }
}

#[cfg(test)]
mod dflash_config_tests {
    use super::*;

    /// The published Mirai drafter's own `config.json`, when `TENTA_DFLASH_DIR` names a directory
    /// holding it (the drafter cache a fetch fills). Ignored otherwise: the file is not vendored.
    #[test]
    #[ignore = "reads the fetched drafter's config.json from TENTA_DFLASH_DIR"]
    fn the_published_config_reads_as_the_supported_shape() {
        let directory = std::env::var("TENTA_DFLASH_DIR").expect("TENTA_DFLASH_DIR");
        let bytes = std::fs::read(std::path::Path::new(&directory).join("config.json"))
            .expect("config.json");
        let config = read_dflash_config(&bytes).expect("a supported config");
        assert_eq!(config.model_dim, 5120);
        assert_eq!(config.hidden_dim, 17408);
        assert_eq!(config.block_size, 16);
        assert_eq!(config.mask_token_id, 248_070);
        assert_eq!(config.target_layer_ids, [5, 19, 33, 47, 61]);
        assert_eq!(
            (
                config.layers,
                config.heads,
                config.kv_heads,
                config.head_dim
            ),
            (5, 32, 8, 128)
        );
        assert_eq!(config.feature_width(), 25_600);
        assert_eq!(config.conv_projection_rows(), 1280);
        assert_eq!(config.sliding_window, 4095);
    }
}
