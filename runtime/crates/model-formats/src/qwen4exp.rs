// =============================================================================
// File: qwen4exp.rs
// Description: Reading a llama.cpp `qwen4exp` GGUF (Qwen3.8-Flash-Next, Qwen4-35B-A3B and every other member of the `qwen4_exp` / `qwen4_moe` family, profile kind 14) from its own metadata (ADR-0070, ADR-0068 amendment of 2026-12-08): the shape and its residual-stream block from the `qwen4exp.*` keys, the n-gram hash from the file's own buffers, and every tensor matched to one rule of llama.cpp's tensor grammar at that shape, its encoding the file's.
// Example: let model = read_qwen4exp(&document)?; let hash = model.ngram.as_ref(); let shape = &model.shape;
// =============================================================================

//! **What is read, and from where** (llama.cpp `src/models/qwen4exp.cpp` and `conversion/qwen4exp.py` at PR 33626,
//! merged 2026-12-03; the published `ggml-org/Qwen4-35B-A3B-GGUF` header read on 2026-12-08). A file names
//! `general.architecture = qwen4exp` and its keys under `qwen4exp.`:
//!
//! - the decoder: `block_count` (prediction blocks included, `nextn_predict_layers` of them after the decoder),
//!   `embedding_length`, `context_length`, `attention.head_count`, `head_count_kv`, `key_length` = `value_length`,
//!   `rope.dimension_count`, `rope.freq_base`, `rope.dimension_sections`, `attention.layer_norm_rms_epsilon`;
//! - the recurrence: `ssm.state_size`, `ssm.group_count` (key heads), `ssm.time_step_rank` (value heads),
//!   `ssm.inner_size`, `ssm.conv_kernel`, and which blocks are recurrent (`attention.recurrent_layers`, else
//!   `full_attention_interval`);
//! - the routed block: `expert_count`, `expert_used_count`, `expert_feed_forward_length`,
//!   `expert_shared_feed_forward_length` (one sigmoid-gated shared expert);
//! - the residual stream: `hyper_connection.count`, `hyper_connection.low_rank`; the indexer
//!   (`attention.indexer.head_count`, `key_length`, `top_k`, one key head) and its block (`attention.compress_ratios`,
//!   one ratio on every sparse attention block, zero elsewhere);
//! - the n-gram table: `ple.layers` (one zero-based layer), `ple.ngram_size`, `ple.heads_per_ngram`, `ple.conv_kernel`
//!   (the dilation is the n-gram size), `ple.eos_token_id`, `ple.image_token_id`, `embedding_length_per_layer_input`
//!   (a head's row width), and the hash's buffers `ple.layer_multipliers`, `ple.head_offsets`, `ple.head_vocab_sizes`,
//!   which are the model's own and never recomputed (ADR-0068 amendment of 2026-12-08); the table's rows are its
//!   tensor's.
//!
//! **What a backend must know of llama.cpp's encoding of the family** (the converter's transformations, each a
//! difference from the Hugging Face checkpoint the `tenta-reference` oracle reads):
//!
//! - every zero-centred RMS norm weight is stored as `1 + w` (the converter adds one in the checkpoint's BF16), so a
//!   kernel multiplies by the stored value; the Gated DeltaNet output norm (`ssm_norm`) is a plain weight, as stored;
//! - `ssm_a` is `−exp(A_log)`;
//! - the Gated DeltaNet's value heads are reordered from grouped by key head to tiled (`[K0, K1, …, K0, K1, …]`) in
//!   `attn_qkv_gate` / `attn_gate`, `ssm_beta_alpha`, `ssm_conv1d`, `ssm_a`, `ssm_dt`, `ssm_out`;
//! - matrices that read one input may be merged: `attn_qkv_gate` (`[q k v | z]`), `ssm_beta_alpha` (`[β | α]`),
//!   `hc_*_down_inject` (`[down | inject]`), `ffn_gate_up_exps` (`[gate | up]`); each has its split form, and either is
//!   read;
//! - the indexer's fused `index_qk_proj` is split into `indexer.q_proj` and `indexer.k_proj`; the prediction block's
//!   `fc_embedding` and `fc_hidden` are joined into `nextn.eh_proj` (`[embedding | hidden]` along its inputs);
//! - the n-gram table is one tensor `per_layer_token_embd` of `width × rows`, in any row encoding (the published
//!   `Q4_K_M` and `Q8_0` files: `IQ4_NL`), an FP8 table carrying its `per_layer_token_embd.scale`.
//!
//! **A release read as one document** (`crate::read_release` over a `qwen4_moe` release directory, ADR-0068
//! amendment of 2026-12-09) names its keys and tensors as above and states `qwen4exp.tensor_form = hugging-face`
//! ([`Qwen4ExpForm::HuggingFace`]): none of the converter's transformations is applied, so its zero-centred norms are
//! the checkpoint's `w`, `ssm_a` is `A_log`, the value heads stay grouped by key head and no matrix is merged; the
//! indexer's `index_qk_proj` stays joined (`indexer.qk_proj`, [`Qwen4ExpRole::IndexerQkJoined`]) and the prediction
//! block's `fc_embedding` and `fc_hidden` stay apart (`nextn.eh_proj_embedding`, `nextn.eh_proj_hidden`). An MLX affine
//! matrix is three tensors: `<name>.weight` (`I32` code words, `[columns · bits / 32, rows…]`), `<name>.scales` and
//! `<name>.biases` (`[columns / group, rows…]`, `BF16`, `F16` or `F32`); its width and group are read from those shapes
//! against the shape's columns ([`Qwen4ExpAffine`]). The n-gram table so stored is one such matrix.
//!
//! A prediction-block sidecar (`mtp-*.gguf`: `nextn_predict_layers` blocks and the embedding and head, no decoder
//! block and no table) is read too: its shape's stream block then states no table, and [`Qwen4ExpGguf::ngram`] is none.

use crate::gguf::{GgufMetadata, MetadataArray, MetadataValue, QuantizationType};
use tenta_core_types::{ModelShape, MoeShape, RecurrenceShape, StreamShape};
use tenta_ngram::NgramHash;

/// The architecture every member of the family names.
pub const QWEN4EXP_ARCHITECTURE: &str = "qwen4exp";

/// **Why a `qwen4exp` file was refused**, each naming what it found.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Qwen4ExpGgufError {
    /// `general.architecture` is not `qwen4exp`.
    Architecture(String),
    /// A key is missing, mistyped or out of its bounds.
    Key { key: String, reason: String },
    /// Two keys that state one fact disagree, or the shape is not one the family has.
    Inconsistent(String),
    /// A tensor no rule names, at a layer no rule places it, or of other dimensions than its rule's.
    Tensor { name: String, reason: String },
    /// A tensor the shape requires is absent.
    Missing(String),
}

impl std::fmt::Display for Qwen4ExpGgufError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Architecture(name) => {
                write!(formatter, "general.architecture {name:?} is not qwen4exp")
            }
            Self::Key { key, reason } => write!(formatter, "{key} {reason}"),
            Self::Inconsistent(what) => write!(formatter, "the qwen4exp file declares {what}"),
            Self::Tensor { name, reason } => write!(formatter, "tensor {name}: {reason}"),
            Self::Missing(name) => write!(formatter, "the qwen4exp file lacks {name}"),
        }
    }
}

impl std::error::Error for Qwen4ExpGgufError {}

/// **What a tensor of the family is**, as llama.cpp's grammar names it. A merged matrix and each half of its split
/// form are roles of their own; [`Qwen4ExpRole::name`] is the name's suffix after `blk.<layer>.` (or the whole name
/// for a global).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Qwen4ExpRole {
    TokenEmbedding,
    Output,
    OutputHcNorm,
    OutputHcDown,
    OutputHcUp,
    NgramTable,
    NgramTableScale,
    HcAttnNorm,
    HcAttnUp,
    HcAttnDownInject,
    HcAttnDown,
    HcAttnInject,
    HcFfnNorm,
    HcFfnUp,
    HcFfnDownInject,
    HcFfnDown,
    HcFfnInject,
    AttnQ,
    AttnK,
    AttnV,
    AttnQkvJoined,
    AttnOutput,
    AttnQNorm,
    AttnKNorm,
    IndexerQ,
    IndexerK,
    IndexerQkJoined,
    IndexerQNorm,
    IndexerKNorm,
    SsmQkvGate,
    SsmQkv,
    SsmGate,
    SsmConv,
    SsmDt,
    SsmA,
    SsmBetaAlpha,
    SsmBeta,
    SsmAlpha,
    SsmNorm,
    SsmOut,
    PleKey,
    PleValue,
    PleNormKey,
    PleNormQuery,
    PleNormConv,
    PleConv,
    Router,
    ExpertsGateUp,
    ExpertsGate,
    ExpertsUp,
    ExpertsDown,
    SharedGate,
    SharedGateProj,
    SharedUp,
    SharedDown,
    NextnEhProj,
    NextnEhEmbedding,
    NextnEhHidden,
    NextnEnorm,
    NextnHnorm,
    NextnHcHeadNorm,
    NextnHcHeadDown,
    NextnHcHeadUp,
}

impl Qwen4ExpRole {
    /// The tensor's name: whole for a global, after `blk.<layer>.` inside a block.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::TokenEmbedding => "token_embd.weight",
            Self::Output => "output.weight",
            Self::OutputHcNorm => "output_hc_norm.weight",
            Self::OutputHcDown => "output_hc_down.weight",
            Self::OutputHcUp => "output_hc_up.weight",
            Self::NgramTable => "per_layer_token_embd.weight",
            Self::NgramTableScale => "per_layer_token_embd.scale",
            Self::HcAttnNorm => "hc_attn_norm.weight",
            Self::HcAttnUp => "hc_attn_up.weight",
            Self::HcAttnDownInject => "hc_attn_down_inject.weight",
            Self::HcAttnDown => "hc_attn_down.weight",
            Self::HcAttnInject => "hc_attn_inject.weight",
            Self::HcFfnNorm => "hc_ffn_norm.weight",
            Self::HcFfnUp => "hc_ffn_up.weight",
            Self::HcFfnDownInject => "hc_ffn_down_inject.weight",
            Self::HcFfnDown => "hc_ffn_down.weight",
            Self::HcFfnInject => "hc_ffn_inject.weight",
            Self::AttnQ => "attn_q.weight",
            Self::AttnK => "attn_k.weight",
            Self::AttnV => "attn_v.weight",
            Self::AttnQkvJoined => "attn_qkv.weight",
            Self::AttnOutput => "attn_output.weight",
            Self::AttnQNorm => "attn_q_norm.weight",
            Self::AttnKNorm => "attn_k_norm.weight",
            Self::IndexerQ => "indexer.q_proj.weight",
            Self::IndexerK => "indexer.k_proj.weight",
            Self::IndexerQkJoined => "indexer.qk_proj.weight",
            Self::IndexerQNorm => "indexer.q_norm.weight",
            Self::IndexerKNorm => "indexer.k_norm.weight",
            Self::SsmQkvGate => "attn_qkv_gate.weight",
            Self::SsmQkv => "attn_qkv.weight",
            Self::SsmGate => "attn_gate.weight",
            Self::SsmConv => "ssm_conv1d.weight",
            Self::SsmDt => "ssm_dt.bias",
            Self::SsmA => "ssm_a",
            Self::SsmBetaAlpha => "ssm_beta_alpha.weight",
            Self::SsmBeta => "ssm_beta.weight",
            Self::SsmAlpha => "ssm_alpha.weight",
            Self::SsmNorm => "ssm_norm.weight",
            Self::SsmOut => "ssm_out.weight",
            Self::PleKey => "ple_key.weight",
            Self::PleValue => "ple_value.weight",
            Self::PleNormKey => "ple_norm_key.weight",
            Self::PleNormQuery => "ple_norm_query.weight",
            Self::PleNormConv => "ple_norm_conv.weight",
            Self::PleConv => "ple_conv1d.weight",
            Self::Router => "ffn_gate_inp.weight",
            Self::ExpertsGateUp => "ffn_gate_up_exps.weight",
            Self::ExpertsGate => "ffn_gate_exps.weight",
            Self::ExpertsUp => "ffn_up_exps.weight",
            Self::ExpertsDown => "ffn_down_exps.weight",
            Self::SharedGate => "ffn_gate_inp_shexp.weight",
            Self::SharedGateProj => "ffn_gate_shexp.weight",
            Self::SharedUp => "ffn_up_shexp.weight",
            Self::SharedDown => "ffn_down_shexp.weight",
            Self::NextnEhProj => "nextn.eh_proj.weight",
            Self::NextnEhEmbedding => "nextn.eh_proj_embedding.weight",
            Self::NextnEhHidden => "nextn.eh_proj_hidden.weight",
            Self::NextnEnorm => "nextn.enorm.weight",
            Self::NextnHnorm => "nextn.hnorm.weight",
            Self::NextnHcHeadNorm => "nextn.hc_head_norm.weight",
            Self::NextnHcHeadDown => "nextn.hc_head_down.weight",
            Self::NextnHcHeadUp => "nextn.hc_head_up.weight",
        }
    }
}

/// **An MLX affine matrix's setting, read from its three tensors' shapes** against the columns its role gives: the code
/// width, the group, the scales' and biases' type, and where the two sidecars stand in the document.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4ExpAffine {
    pub bits: u8,
    pub group: u16,
    pub parameter: QuantizationType,
    pub scales: usize,
    pub biases: usize,
}

impl Qwen4ExpAffine {
    /// The n-gram row encoding of a table so stored.
    #[must_use]
    pub fn row_encoding(&self) -> Option<tenta_ngram::RowEncoding> {
        let parameter = match self.parameter {
            QuantizationType::Bf16 => tenta_ngram::AffineParameter::Bf16,
            QuantizationType::F16 => tenta_ngram::AffineParameter::F16,
            QuantizationType::F32 => tenta_ngram::AffineParameter::F32,
            _ => return None,
        };
        tenta_ngram::RowEncoding::mlx_affine(self.bits, self.group, parameter)
    }
}

/// **One tensor of the file as the grammar read it**: its role, its block (`None` for a global), its dimensions (GGUF
/// order: an MLX affine matrix's logical ones, `[columns, rows…]`, not its code words') and its encoding, the file's
/// (an MLX affine matrix `I32` with its setting in `affine`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4ExpTensor {
    pub index: usize,
    pub role: Qwen4ExpRole,
    pub block: Option<usize>,
    pub dimensions: Vec<u64>,
    pub quantization: QuantizationType,
    pub affine: Option<Qwen4ExpAffine>,
}

/// **Which conventions a document's tensors follow.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpForm {
    /// llama.cpp's converter's (the module documentation's list): a `qwen4exp` GGUF file.
    LlamaCpp,
    /// The Hugging Face checkpoint's, as stored: a release directory read by `crate::read_release`.
    HuggingFace,
}

/// The key a release's document states its form under, and the form's spelling there.
pub const QWEN4EXP_TENSOR_FORM_KEY: &str = "qwen4exp.tensor_form";
/// [`Qwen4ExpForm::HuggingFace`]'s spelling under [`QWEN4EXP_TENSOR_FORM_KEY`].
pub const QWEN4EXP_HUGGING_FACE_FORM: &str = "hugging-face";

/// **A `qwen4exp` file read from its own metadata.**
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpGguf {
    /// The shape (`layers` the decoder blocks; the prediction blocks are the stream block's `draft_layers`). A
    /// prediction-block sidecar's stream block states no table (its table words zero).
    pub shape: ModelShape,
    /// `rope.dimension_sections` (the interleaved multimodal rotary's sections; text positions rotate every section
    /// alike).
    pub rope_sections: Vec<u32>,
    /// The n-gram hash from the file's own buffers over its table's rows; `None` for a sidecar.
    pub ngram: Option<NgramHash>,
    /// `ple.image_token_id`: the id an image position hashes as, where the file names one.
    pub image_token: Option<u32>,
    /// Whether the file carries the decoder's blocks (a sidecar carries the prediction blocks alone).
    pub has_decoder: bool,
    /// The conventions its tensors follow: llama.cpp's for a GGUF file, the checkpoint's for a release.
    pub form: Qwen4ExpForm,
    /// Every tensor, in the file's order.
    pub tensors: Vec<Qwen4ExpTensor>,
}

impl Qwen4ExpGguf {
    /// The tensor of `role` in block `block` (`None` for a global), if the file carries it.
    #[must_use]
    pub fn tensor(&self, role: Qwen4ExpRole, block: Option<usize>) -> Option<&Qwen4ExpTensor> {
        self.tensors
            .iter()
            .find(|tensor| tensor.role == role && tensor.block == block)
    }
}

/// The longest a key's widths may be (as `recognise`'s bound).
const MAX_WIDTH: u64 = 1 << 24;
/// The most blocks a file may declare.
const MAX_BLOCKS: usize = 1024;

fn key(suffix: &str) -> String {
    format!("{QWEN4EXP_ARCHITECTURE}.{suffix}")
}

fn key_error(key: &str, reason: &str) -> Qwen4ExpGgufError {
    Qwen4ExpGgufError::Key {
        key: key.to_owned(),
        reason: reason.to_owned(),
    }
}

fn optional_unsigned(
    document: &dyn GgufMetadata,
    suffix: &str,
) -> Result<Option<usize>, Qwen4ExpGgufError> {
    let name = key(suffix);
    match document.metadata(&name) {
        None => Ok(None),
        Some(MetadataValue::Unsigned(value)) if *value <= MAX_WIDTH => Ok(Some(*value as usize)),
        Some(MetadataValue::Unsigned(_)) => Err(key_error(&name, "is past its bound")),
        Some(_) => Err(key_error(&name, "is not an unsigned integer")),
    }
}

fn unsigned(document: &dyn GgufMetadata, suffix: &str) -> Result<usize, Qwen4ExpGgufError> {
    optional_unsigned(document, suffix)?.ok_or_else(|| key_error(&key(suffix), "is missing"))
}

fn positive(document: &dyn GgufMetadata, suffix: &str) -> Result<usize, Qwen4ExpGgufError> {
    match unsigned(document, suffix)? {
        0 => Err(key_error(&key(suffix), "is zero")),
        value => Ok(value),
    }
}

fn float(document: &dyn GgufMetadata, suffix: &str) -> Result<f32, Qwen4ExpGgufError> {
    let name = key(suffix);
    match document.metadata(&name).and_then(MetadataValue::as_f64) {
        Some(value) if value.is_finite() && value > 0.0 => Ok(value as f32),
        Some(_) => Err(key_error(&name, "is not a finite positive number")),
        None => Err(key_error(&name, "is missing or not a number")),
    }
}

/// An array of integers (any of the integer element types), each at least zero.
fn integers(
    document: &dyn GgufMetadata,
    suffix: &str,
) -> Result<Option<Vec<u64>>, Qwen4ExpGgufError> {
    let name = key(suffix);
    let values: Option<Vec<i128>> = match document.array(&name) {
        None => return Ok(None),
        Some(MetadataArray::Uint32(values)) => {
            Some(values.iter().map(|value| i128::from(*value)).collect())
        }
        Some(MetadataArray::Int32(values)) => {
            Some(values.iter().map(|value| i128::from(*value)).collect())
        }
        Some(MetadataArray::Uint64(values)) => {
            Some(values.iter().map(|value| i128::from(*value)).collect())
        }
        Some(MetadataArray::Int64(values)) => {
            Some(values.iter().map(|value| i128::from(*value)).collect())
        }
        Some(_) => None,
    };
    values
        .ok_or_else(|| key_error(&name, "is not an array of integers"))?
        .into_iter()
        .map(|value| u64::try_from(value).map_err(|_| key_error(&name, "holds a negative entry")))
        .collect::<Result<Vec<u64>, _>>()
        .map(Some)
}

/// **The pattern of sparse attention blocks** among the `blocks` (prediction blocks after the `layers` decoder
/// blocks are sparse attention): `attention.recurrent_layers` where stated, else `full_attention_interval`.
fn attention_pattern(
    document: &dyn GgufMetadata,
    blocks: usize,
    layers: usize,
) -> Result<Vec<bool>, Qwen4ExpGgufError> {
    let name = key("attention.recurrent_layers");
    match document.array(&name) {
        Some(MetadataArray::Bool(recurrent)) if recurrent.len() == blocks => {
            Ok(recurrent.iter().map(|recurrent| !recurrent).collect())
        }
        Some(_) => Err(key_error(&name, "is not one boolean a block")),
        None => {
            let interval = positive(document, "full_attention_interval")?;
            Ok((0..blocks)
                .map(|block| block >= layers || (block + 1).is_multiple_of(interval))
                .collect())
        }
    }
}

/// **The geometry every rule is computed from.**
struct Geometry {
    hidden: u64,
    vocabulary: u64,
    branches: u64,
    rank: u64,
    query: u64,
    kv: u64,
    head: u64,
    index_heads: u64,
    index_dim: u64,
    channels: u64,
    inner: u64,
    value_heads: u64,
    state: u64,
    conv: u64,
    experts: u64,
    expert_width: u64,
    shared_width: u64,
    table_width: u64,
    table_rows: u64,
    table_conv: u64,
}

/// Where a block sits: a decoder sparse attention block, a recurrent one, the table's, a prediction block.
#[derive(Clone, Copy)]
struct Place {
    attends: bool,
    table: bool,
    prediction: bool,
}

/// **The dimensions a role's tensor has** at `place` (`None`: the role is not one this block holds); each is a list
/// of accepted forms (a norm of the stream width may be flat or `[hidden, branches]`, as llama.cpp reshapes it).
fn dimensions(
    geometry: &Geometry,
    role: Qwen4ExpRole,
    place: Option<Place>,
) -> Option<Vec<Vec<u64>>> {
    use Qwen4ExpRole as R;
    let g = geometry;
    let width = g.hidden * g.branches;
    let stream_norm = vec![vec![width], vec![g.hidden, g.branches]];
    let one = |dims: Vec<u64>| Some(vec![dims]);
    let Some(place) = place else {
        return match role {
            R::TokenEmbedding | R::Output => one(vec![g.hidden, g.vocabulary]),
            R::OutputHcNorm => Some(stream_norm),
            R::OutputHcDown => one(vec![width, g.rank]),
            R::OutputHcUp => one(vec![g.rank, width]),
            R::NgramTable => one(vec![g.table_width, g.table_rows]),
            R::NgramTableScale => one(vec![1]),
            _ => None,
        };
    };
    let attention = place.attends || place.prediction;
    match role {
        R::HcAttnNorm | R::HcFfnNorm => Some(stream_norm),
        R::HcAttnUp | R::HcFfnUp => one(vec![g.rank, width]),
        R::HcAttnDownInject | R::HcFfnDownInject => one(vec![width, g.rank + g.branches]),
        R::HcAttnDown | R::HcFfnDown => one(vec![width, g.rank]),
        R::HcAttnInject | R::HcFfnInject => one(vec![width, g.branches]),
        R::AttnQ if attention => one(vec![g.hidden, 2 * g.query * g.head]),
        R::AttnK | R::AttnV if attention => one(vec![g.hidden, g.kv * g.head]),
        R::AttnQkvJoined if attention => {
            one(vec![g.hidden, 2 * g.query * g.head + 2 * g.kv * g.head])
        }
        R::AttnOutput if attention => one(vec![g.query * g.head, g.hidden]),
        R::AttnQNorm | R::AttnKNorm if attention => one(vec![g.head]),
        R::IndexerQ if attention => one(vec![g.hidden, g.index_heads * g.index_dim]),
        R::IndexerK if attention => one(vec![g.hidden, g.index_dim]),
        R::IndexerQkJoined if attention => {
            one(vec![g.hidden, g.index_heads * g.index_dim + g.index_dim])
        }
        R::IndexerQNorm | R::IndexerKNorm if attention => one(vec![g.index_dim]),
        R::SsmQkvGate if !attention => one(vec![g.hidden, g.channels + g.inner]),
        R::SsmQkv if !attention => one(vec![g.hidden, g.channels]),
        R::SsmGate if !attention => one(vec![g.hidden, g.inner]),
        R::SsmConv if !attention => one(vec![g.conv, g.channels]),
        R::SsmDt | R::SsmA if !attention => one(vec![g.value_heads]),
        R::SsmBetaAlpha if !attention => one(vec![g.hidden, 2 * g.value_heads]),
        R::SsmBeta | R::SsmAlpha if !attention => one(vec![g.hidden, g.value_heads]),
        R::SsmNorm if !attention => one(vec![g.state]),
        R::SsmOut if !attention => one(vec![g.inner, g.hidden]),
        R::PleKey if place.table => one(vec![g.hidden, width]),
        R::PleValue if place.table => one(vec![g.hidden, g.hidden]),
        R::PleNormKey | R::PleNormQuery | R::PleNormConv if place.table => Some(stream_norm),
        R::PleConv if place.table => Some(vec![
            vec![g.table_conv, width],
            vec![g.table_conv, 1, width],
        ]),
        R::Router => one(vec![g.hidden, g.experts]),
        R::ExpertsGateUp => one(vec![g.hidden, 2 * g.expert_width, g.experts]),
        R::ExpertsGate | R::ExpertsUp => one(vec![g.hidden, g.expert_width, g.experts]),
        R::ExpertsDown => one(vec![g.expert_width, g.hidden, g.experts]),
        R::SharedGate => one(vec![g.hidden]),
        R::SharedGateProj | R::SharedUp => one(vec![g.hidden, g.shared_width]),
        R::SharedDown => one(vec![g.shared_width, g.hidden]),
        R::NextnEhProj if place.prediction => one(vec![2 * g.hidden, g.hidden]),
        R::NextnEhEmbedding | R::NextnEhHidden if place.prediction => one(vec![g.hidden, g.hidden]),
        R::NextnEnorm if place.prediction => one(vec![g.hidden]),
        R::NextnHnorm if place.prediction => one(vec![width]),
        R::NextnHcHeadNorm if place.prediction => Some(stream_norm),
        R::NextnHcHeadDown if place.prediction => one(vec![width, g.rank]),
        R::NextnHcHeadUp if place.prediction => one(vec![g.rank, width]),
        _ => None,
    }
}

/// Every role, for the name lookup.
const ROLES: [Qwen4ExpRole; 63] = {
    use Qwen4ExpRole as R;
    [
        R::TokenEmbedding,
        R::Output,
        R::OutputHcNorm,
        R::OutputHcDown,
        R::OutputHcUp,
        R::NgramTable,
        R::NgramTableScale,
        R::HcAttnNorm,
        R::HcAttnUp,
        R::HcAttnDownInject,
        R::HcAttnDown,
        R::HcAttnInject,
        R::HcFfnNorm,
        R::HcFfnUp,
        R::HcFfnDownInject,
        R::HcFfnDown,
        R::HcFfnInject,
        R::AttnQ,
        R::AttnK,
        R::AttnV,
        R::AttnQkvJoined,
        R::AttnOutput,
        R::AttnQNorm,
        R::AttnKNorm,
        R::IndexerQ,
        R::IndexerK,
        R::IndexerQkJoined,
        R::IndexerQNorm,
        R::IndexerKNorm,
        R::SsmQkvGate,
        R::SsmQkv,
        R::SsmGate,
        R::SsmConv,
        R::SsmDt,
        R::SsmA,
        R::SsmBetaAlpha,
        R::SsmBeta,
        R::SsmAlpha,
        R::SsmNorm,
        R::SsmOut,
        R::PleKey,
        R::PleValue,
        R::PleNormKey,
        R::PleNormQuery,
        R::PleNormConv,
        R::PleConv,
        R::Router,
        R::ExpertsGateUp,
        R::ExpertsGate,
        R::ExpertsUp,
        R::ExpertsDown,
        R::SharedGate,
        R::SharedGateProj,
        R::SharedUp,
        R::SharedDown,
        R::NextnEhProj,
        R::NextnEhEmbedding,
        R::NextnEhHidden,
        R::NextnEnorm,
        R::NextnHnorm,
        R::NextnHcHeadNorm,
        R::NextnHcHeadDown,
        R::NextnHcHeadUp,
    ]
};

/// **The role a tensor name holds at `place`** (`attn_qkv.weight` is the joined query/key/value of an attention block
/// and the joined `q k v` of a recurrent one).
fn role_of(suffix: &str, place: Option<Place>) -> Option<Qwen4ExpRole> {
    use Qwen4ExpRole as R;
    if suffix == "attn_qkv.weight" {
        return place.map(|place| {
            if place.attends || place.prediction {
                R::AttnQkvJoined
            } else {
                R::SsmQkv
            }
        });
    }
    ROLES.into_iter().find(|role| role.name() == suffix)
}

/// **The alternatives a block requires**: each entry is a list of forms, one of which (all of its roles) must be
/// present, and no role of another form may be.
fn required(place: Place, has_table: bool) -> Vec<Vec<Vec<Qwen4ExpRole>>> {
    use Qwen4ExpRole as R;
    let mut forms = vec![
        vec![vec![R::HcAttnNorm]],
        vec![vec![R::HcAttnUp]],
        vec![
            vec![R::HcAttnDownInject],
            vec![R::HcAttnDown, R::HcAttnInject],
        ],
        vec![vec![R::HcFfnNorm]],
        vec![vec![R::HcFfnUp]],
        vec![vec![R::HcFfnDownInject], vec![R::HcFfnDown, R::HcFfnInject]],
        vec![vec![R::Router]],
        vec![vec![R::ExpertsGateUp], vec![R::ExpertsGate, R::ExpertsUp]],
        vec![vec![R::ExpertsDown]],
        vec![vec![R::SharedGate]],
        vec![vec![R::SharedGateProj]],
        vec![vec![R::SharedUp]],
        vec![vec![R::SharedDown]],
    ];
    if place.attends || place.prediction {
        forms.extend([
            vec![vec![R::AttnQ, R::AttnK, R::AttnV], vec![R::AttnQkvJoined]],
            vec![vec![R::AttnOutput]],
            vec![vec![R::AttnQNorm]],
            vec![vec![R::AttnKNorm]],
            vec![vec![R::IndexerQ, R::IndexerK], vec![R::IndexerQkJoined]],
            vec![vec![R::IndexerQNorm]],
            vec![vec![R::IndexerKNorm]],
        ]);
    } else {
        forms.extend([
            vec![vec![R::SsmQkvGate], vec![R::SsmQkv, R::SsmGate]],
            vec![vec![R::SsmConv]],
            vec![vec![R::SsmDt]],
            vec![vec![R::SsmA]],
            vec![vec![R::SsmBetaAlpha], vec![R::SsmBeta, R::SsmAlpha]],
            vec![vec![R::SsmNorm]],
            vec![vec![R::SsmOut]],
        ]);
    }
    if place.table && has_table {
        for role in [
            R::PleKey,
            R::PleValue,
            R::PleNormKey,
            R::PleNormQuery,
            R::PleNormConv,
            R::PleConv,
        ] {
            forms.push(vec![vec![role]]);
        }
    }
    if place.prediction {
        forms.push(vec![
            vec![R::NextnEhProj],
            vec![R::NextnEhEmbedding, R::NextnEhHidden],
        ]);
        for role in [
            R::NextnEnorm,
            R::NextnHnorm,
            R::NextnHcHeadNorm,
            R::NextnHcHeadDown,
            R::NextnHcHeadUp,
        ] {
            forms.push(vec![vec![role]]);
        }
    }
    forms
}

/// Splits `blk.<n>.<suffix>` into the block and the suffix; a global's name is its own suffix.
fn split_name(name: &str) -> Result<(Option<usize>, &str), Qwen4ExpGgufError> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok((None, name));
    };
    let (digits, suffix) = rest
        .split_once('.')
        .ok_or_else(|| Qwen4ExpGgufError::Tensor {
            name: name.to_owned(),
            reason: "names no block".to_owned(),
        })?;
    if digits.is_empty() || digits.len() > 4 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(Qwen4ExpGgufError::Tensor {
            name: name.to_owned(),
            reason: "names no block".to_owned(),
        });
    }
    let block = digits
        .parse::<usize>()
        .map_err(|_| Qwen4ExpGgufError::Tensor {
            name: name.to_owned(),
            reason: "names no block".to_owned(),
        })?;
    Ok((Some(block), suffix))
}

/// **Reads a `qwen4exp` file**: its shape, its n-gram hash and every tensor checked against the shape.
///
/// # Errors
///
/// [`Qwen4ExpGgufError`], naming the first key or tensor that is not the family's at the file's own shape.
#[allow(
    clippy::too_many_lines,
    reason = "one reading of the family's keys, in the order the docs list them"
)]
pub fn read_qwen4exp(document: &dyn GgufMetadata) -> Result<Qwen4ExpGguf, Qwen4ExpGgufError> {
    match document.metadata("general.architecture") {
        Some(MetadataValue::String(name)) if name == QWEN4EXP_ARCHITECTURE => {}
        Some(MetadataValue::String(name)) => {
            return Err(Qwen4ExpGgufError::Architecture(name.clone()));
        }
        _ => return Err(Qwen4ExpGgufError::Architecture(String::new())),
    }
    let inconsistent = |what: &str| Err(Qwen4ExpGgufError::Inconsistent(what.to_owned()));
    let blocks = positive(document, "block_count")?;
    let draft_layers = optional_unsigned(document, "nextn_predict_layers")?.unwrap_or(0);
    if blocks > MAX_BLOCKS || draft_layers > 1 || draft_layers >= blocks {
        return inconsistent("a block count past its bound, or more than one prediction block");
    }
    let layers = blocks - draft_layers;
    let hidden = positive(document, "embedding_length")?;
    let query_heads = positive(document, "attention.head_count")?;
    let kv_heads = positive(document, "attention.head_count_kv")?;
    let head_dim = positive(document, "attention.key_length")?;
    if unsigned(document, "attention.value_length")? != head_dim
        || !query_heads.is_multiple_of(kv_heads)
    {
        return inconsistent(
            "a value width other than the key width, or query heads that are not whole groups",
        );
    }
    let rotary_dim = positive(document, "rope.dimension_count")?;
    if rotary_dim > head_dim || !rotary_dim.is_multiple_of(2) {
        return inconsistent("a rotary width past the head or odd");
    }
    let rope_sections = integers(document, "rope.dimension_sections")?
        .unwrap_or_default()
        .into_iter()
        .map(|section| {
            u32::try_from(section)
                .map_err(|_| key_error(&key("rope.dimension_sections"), "is past u32"))
        })
        .collect::<Result<Vec<u32>, _>>()?;
    let attends = attention_pattern(document, blocks, layers)?;
    // the decoder's pattern is one sparse attention block every interval
    let interval = attends
        .iter()
        .position(|attends| *attends)
        .map_or(0, |at| at + 1);
    if interval < 2
        || (0..layers).any(|layer| attends[layer] != (layer + 1).is_multiple_of(interval))
        || attends[layers..].iter().any(|attends| !attends)
    {
        return inconsistent(
            "recurrent blocks that are not every block but one sparse attention block an interval",
        );
    }
    if let Some(stated) = optional_unsigned(document, "full_attention_interval")?
        && stated != interval
    {
        return inconsistent("a full-attention interval other than its recurrent blocks' pattern");
    }
    let recurrence = RecurrenceShape {
        gdp: None,
        state: positive(document, "ssm.state_size")?,
        key_heads: positive(document, "ssm.group_count")?,
        value_heads: positive(document, "ssm.time_step_rank")?,
        conv_kernel: positive(document, "ssm.conv_kernel")?,
        full_attention_interval: interval,
    };
    if !recurrence.value_heads.is_multiple_of(recurrence.key_heads)
        || unsigned(document, "ssm.inner_size")? != recurrence.value_heads * recurrence.state
    {
        return inconsistent(
            "value heads that are not whole key groups, or an inner width other than theirs",
        );
    }
    let expert_count = positive(document, "expert_count")?;
    let top_k = positive(document, "expert_used_count")?;
    let expert_width = positive(document, "expert_feed_forward_length")?;
    let shared_width = positive(document, "expert_shared_feed_forward_length")?;
    if top_k > expert_count {
        return inconsistent("more experts used than held");
    }
    let branches = positive(document, "hyper_connection.count")?;
    let branch_rank = positive(document, "hyper_connection.low_rank")?;
    if branches < 2 {
        return inconsistent("a residual stream of one branch");
    }
    let index_heads = positive(document, "attention.indexer.head_count")?;
    let index_head_dim = positive(document, "attention.indexer.key_length")?;
    let index_budget = positive(document, "attention.indexer.top_k")?;
    let ratios = integers(document, "attention.compress_ratios")?
        .ok_or_else(|| key_error(&key("attention.compress_ratios"), "is missing"))?;
    let index_block = ratios
        .iter()
        .copied()
        .find(|ratio| *ratio != 0)
        .unwrap_or(0) as usize;
    if ratios.len() != blocks
        || ratios
            .iter()
            .zip(&attends)
            .any(|(ratio, attends)| (*ratio as usize) != if *attends { index_block } else { 0 })
        || index_block < 2
        || !index_budget.is_multiple_of(index_block)
    {
        return inconsistent(
            "compress ratios that are not one ratio above one on every sparse attention block, dividing the budget",
        );
    }
    let vocabulary = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == Qwen4ExpRole::TokenEmbedding.name())
        .and_then(|tensor| tensor.dimensions.get(1).copied())
        .filter(|rows| *rows > 0 && *rows <= MAX_WIDTH)
        .ok_or_else(|| Qwen4ExpGgufError::Missing(Qwen4ExpRole::TokenEmbedding.name().to_owned()))?
        as usize;
    let has_decoder = document
        .tensors()
        .iter()
        .any(|tensor| matches!(split_name(&tensor.name), Ok((Some(block), _)) if block < layers));
    // the n-gram table: present in a decoder's file exactly when `ple.layers` names one layer
    let ple_layers = integers(document, "ple.layers")?;
    let (table, ngram, image_token) = match (&ple_layers, has_decoder) {
        (None, false) => (None, None, None),
        (None, true) => {
            return Err(key_error(
                &key("ple.layers"),
                "is missing in a decoder's file",
            ));
        }
        (Some(layers_listed), _) => {
            let [table_layer] = layers_listed.as_slice() else {
                return inconsistent("other than one n-gram layer");
            };
            let table_layer = *table_layer as usize;
            if table_layer >= layers || attends[table_layer] {
                return inconsistent(
                    "an n-gram layer past the decoder or at a sparse attention block",
                );
            }
            let order = positive(document, "ple.ngram_size")?;
            let heads_per_order = positive(document, "ple.heads_per_ngram")?;
            let conv_kernel = positive(document, "ple.conv_kernel")?;
            let width = positive(document, "embedding_length_per_layer_input")?;
            let eos = u32::try_from(unsigned(document, "ple.eos_token_id")?)
                .map_err(|_| key_error(&key("ple.eos_token_id"), "is past u32"))?;
            let image_token = optional_unsigned(document, "ple.image_token_id")?
                .map(|id| {
                    u32::try_from(id)
                        .map_err(|_| key_error(&key("ple.image_token_id"), "is past u32"))
                })
                .transpose()?;
            let rows = document
                .tensors()
                .iter()
                .find(|tensor| tensor.name == Qwen4ExpRole::NgramTable.name())
                .and_then(|tensor| tensor.dimensions.get(1).copied())
                .ok_or_else(|| {
                    Qwen4ExpGgufError::Missing(Qwen4ExpRole::NgramTable.name().to_owned())
                })?;
            let buffer = |suffix: &str| {
                integers(document, suffix)?.ok_or_else(|| key_error(&key(suffix), "is missing"))
            };
            let hash = NgramHash::from_buffers(
                order,
                heads_per_order,
                &buffer("ple.layer_multipliers")?,
                &buffer("ple.head_vocab_sizes")?,
                &buffer("ple.head_offsets")?,
                rows,
                eos,
            )
            .map_err(|error| Qwen4ExpGgufError::Inconsistent(error.to_string()))?;
            if hash.heads() * width != hidden {
                return inconsistent("n-gram heads whose rows are not the model width together");
            }
            let rows = usize::try_from(rows).map_err(|_| {
                Qwen4ExpGgufError::Inconsistent("a table past the address space".to_owned())
            })?;
            (
                Some((table_layer, rows, width, hash.heads(), conv_kernel, order)),
                Some(hash),
                image_token,
            )
        }
    };
    let (table_layer, table_rows, table_width, table_heads, table_conv_kernel, table_conv_dilation) =
        table.unwrap_or((0, 0, 0, 0, 0, 0));
    let shape = ModelShape {
        kv_layout: None,
        layers,
        hidden,
        feed_forward: expert_width,
        query_heads,
        kv_heads,
        head_dim,
        kv_elements: kv_heads * head_dim,
        rotary_dim,
        rope_base: float(document, "rope.freq_base")?,
        epsilon: float(document, "attention.layer_norm_rms_epsilon")?,
        context: positive(document, "context_length")?,
        vocabulary,
        recurrence: Some(recurrence),
        moe: Some(MoeShape {
            expert_count,
            top_k,
            expert_width,
            shared_experts: 1,
            shared_width,
            moe_layers: layers,
            shared_gate: true,
        }),
        stream: Some(StreamShape {
            branches,
            branch_rank,
            index_heads,
            index_kv_heads: 1,
            index_head_dim,
            index_budget,
            index_block,
            table_layer,
            table_rows,
            table_width,
            table_heads,
            table_conv_kernel,
            table_conv_dilation,
            draft_layers,
        }),
    };
    let geometry = Geometry {
        hidden: hidden as u64,
        vocabulary: vocabulary as u64,
        branches: branches as u64,
        rank: branch_rank as u64,
        query: query_heads as u64,
        kv: kv_heads as u64,
        head: head_dim as u64,
        index_heads: index_heads as u64,
        index_dim: index_head_dim as u64,
        channels: ((2 * recurrence.key_heads + recurrence.value_heads) * recurrence.state) as u64,
        inner: (recurrence.value_heads * recurrence.state) as u64,
        value_heads: recurrence.value_heads as u64,
        state: recurrence.state as u64,
        conv: recurrence.conv_kernel as u64,
        experts: expert_count as u64,
        expert_width: expert_width as u64,
        shared_width: shared_width as u64,
        table_width: table_width as u64,
        table_rows: table_rows as u64,
        table_conv: table_conv_kernel as u64,
    };
    let place_of = |block: usize| Place {
        attends: attends[block],
        table: table.is_some() && block == table_layer,
        prediction: block >= layers,
    };
    let form = match document.metadata(QWEN4EXP_TENSOR_FORM_KEY) {
        None => Qwen4ExpForm::LlamaCpp,
        Some(MetadataValue::String(form)) if form == QWEN4EXP_HUGGING_FACE_FORM => {
            Qwen4ExpForm::HuggingFace
        }
        Some(_) => {
            return Err(key_error(
                QWEN4EXP_TENSOR_FORM_KEY,
                "names a form other than hugging-face",
            ));
        }
    };
    let index_of: std::collections::HashMap<&str, usize> = document
        .tensors()
        .iter()
        .enumerate()
        .map(|(index, tensor)| (tensor.name.as_str(), index))
        .collect();
    let mut tensors = Vec::with_capacity(document.tensors().len());
    for (index, tensor) in document.tensors().iter().enumerate() {
        let refuse = |reason: &str| Qwen4ExpGgufError::Tensor {
            name: tensor.name.clone(),
            reason: reason.to_owned(),
        };
        // an MLX affine matrix's scales and biases are read with its code words
        if let Some(base) = sidecar_base(&tensor.name) {
            if !index_of.contains_key(format!("{base}.weight").as_str()) {
                return Err(refuse("is the scales or biases of no matrix"));
            }
            continue;
        }
        let (block, suffix) = split_name(&tensor.name)?;
        if block.is_some_and(|block| block >= blocks) {
            return Err(refuse("names a block past the file's"));
        }
        let place = block.map(place_of);
        let role = role_of(suffix, place).ok_or_else(|| refuse("is no tensor of the family"))?;
        let forms = dimensions(&geometry, role, place)
            .ok_or_else(|| refuse("is no tensor of its block"))?;
        let (logical, affine) = if tensor.quantization == QuantizationType::I32 {
            let (logical, affine) = affine_of(document, &index_of, tensor, &forms)?;
            (logical, Some(affine))
        } else {
            let base = tensor.name.strip_suffix(".weight").unwrap_or(&tensor.name);
            if index_of.contains_key(format!("{base}.scales").as_str())
                || index_of.contains_key(format!("{base}.biases").as_str())
            {
                return Err(refuse(
                    "has scales or biases beside codes that are not MLX's words",
                ));
            }
            (tensor.dimensions.clone(), None)
        };
        // a form matched with its extents of one set aside (a release's `[1, kernel, channels]` convolution)
        let Some(logical) = forms
            .iter()
            .find(|form| squeezed(form) == squeezed(&logical))
            .cloned()
        else {
            return Err(refuse(&format!(
                "has dimensions {:?} where the shape gives {forms:?}",
                tensor.dimensions
            )));
        };
        if tensors
            .iter()
            .any(|seen: &Qwen4ExpTensor| seen.role == role && seen.block == block)
        {
            return Err(refuse("is named twice"));
        }
        tensors.push(Qwen4ExpTensor {
            index,
            role,
            block,
            dimensions: logical,
            quantization: tensor.quantization,
            affine,
        });
    }
    let present = |role: Qwen4ExpRole, block: Option<usize>| {
        tensors
            .iter()
            .any(|tensor| tensor.role == role && tensor.block == block)
    };
    let missing = |role: Qwen4ExpRole, block: Option<usize>| {
        Qwen4ExpGgufError::Missing(match block {
            Some(block) => format!("blk.{block}.{}", role.name()),
            None => role.name().to_owned(),
        })
    };
    let mut globals = vec![Qwen4ExpRole::TokenEmbedding];
    if has_decoder {
        globals.extend([
            Qwen4ExpRole::OutputHcNorm,
            Qwen4ExpRole::OutputHcDown,
            Qwen4ExpRole::OutputHcUp,
            Qwen4ExpRole::NgramTable,
        ]);
    }
    if let Some(role) = globals.into_iter().find(|role| !present(*role, None)) {
        return Err(missing(role, None));
    }
    let carried: Vec<usize> = if has_decoder {
        (0..blocks).collect()
    } else {
        (layers..blocks).collect()
    };
    for block in carried {
        for forms in required(place_of(block), table.is_some()) {
            let held: Vec<bool> = forms
                .iter()
                .map(|form| form.iter().all(|role| present(*role, Some(block))))
                .collect();
            let touched = forms
                .iter()
                .flatten()
                .filter(|role| present(**role, Some(block)))
                .count();
            match held.iter().position(|held| *held) {
                Some(form) if touched == forms[form].len() => {}
                Some(_) => {
                    return Err(Qwen4ExpGgufError::Inconsistent(format!(
                        "block {block} carries both the merged and the split form of {}",
                        forms[0][0].name()
                    )));
                }
                None => return Err(missing(forms[0][0], Some(block))),
            }
        }
    }
    if !has_decoder
        && tensors
            .iter()
            .any(|tensor| tensor.block.is_some_and(|block| block < layers))
    {
        return inconsistent("a sidecar with a decoder block");
    }
    Ok(Qwen4ExpGguf {
        shape,
        rope_sections,
        ngram,
        image_token,
        has_decoder,
        form,
        tensors,
    })
}

/// Dimensions with their extents of one set aside (the bytes of a row-major tensor are the same either way).
fn squeezed(dimensions: &[u64]) -> Vec<u64> {
    dimensions
        .iter()
        .copied()
        .filter(|extent| *extent != 1)
        .collect()
}

/// The matrix a `.scales` or `.biases` tensor belongs to (its name before the suffix), `None` for any other name.
fn sidecar_base(name: &str) -> Option<&str> {
    name.strip_suffix(".scales")
        .or_else(|| name.strip_suffix(".biases"))
}

/// **An MLX affine matrix's logical dimensions and setting**: `tensor` its `I32` code words `[words, rows…]`, beside
/// `<base>.scales` and `<base>.biases` of one type (`BF16`, `F16` or `F32`) and one shape `[groups, rows…]`; the form of
/// `forms` whose rows are `rows…` gives the columns, `words · 32 / columns` the width (one of MLX's) and
/// `columns / groups` the group (one of MLX's).
fn affine_of(
    document: &dyn GgufMetadata,
    index_of: &std::collections::HashMap<&str, usize>,
    tensor: &crate::gguf::TensorDescriptor,
    forms: &[Vec<u64>],
) -> Result<(Vec<u64>, Qwen4ExpAffine), Qwen4ExpGgufError> {
    let refuse = |reason: String| Qwen4ExpGgufError::Tensor {
        name: tensor.name.clone(),
        reason,
    };
    let base = tensor
        .name
        .strip_suffix(".weight")
        .ok_or_else(|| refuse("is stored as I32 and is no matrix's code words".to_owned()))?;
    let sidecar = |part: &str| {
        let name = format!("{base}.{part}");
        index_of
            .get(name.as_str())
            .map(|index| (*index, &document.tensors()[*index]))
            .ok_or_else(|| refuse(format!("is MLX affine code words without {name}")))
    };
    let (scales, scale_tensor) = sidecar("scales")?;
    let (biases, bias_tensor) = sidecar("biases")?;
    let parameter = scale_tensor.quantization;
    if !matches!(
        parameter,
        QuantizationType::Bf16 | QuantizationType::F16 | QuantizationType::F32
    ) || bias_tensor.quantization != parameter
        || bias_tensor.dimensions != scale_tensor.dimensions
    {
        return Err(refuse(
            "has scales and biases that are not one shape of one BF16, F16 or F32 type".to_owned(),
        ));
    }
    let (Some((&words, rows)), Some((&groups, scale_rows))) = (
        tensor.dimensions.split_first(),
        scale_tensor.dimensions.split_first(),
    ) else {
        return Err(refuse("has no dimensions".to_owned()));
    };
    for form in forms {
        let Some((&columns, form_rows)) = form.split_first() else {
            continue;
        };
        if squeezed(form_rows) != squeezed(rows)
            || rows != scale_rows
            || columns == 0
            || groups == 0
        {
            continue;
        }
        let bits = words
            .checked_mul(32)
            .filter(|bits| bits % columns == 0)
            .map(|bits| bits / columns);
        let group = columns.is_multiple_of(groups).then(|| columns / groups);
        if let (Some(bits), Some(group)) = (bits, group)
            && let (Ok(bits), Ok(group)) = (u8::try_from(bits), u16::try_from(group))
            && tenta_ngram::AFFINE_BITS.contains(&bits)
            && tenta_ngram::AFFINE_GROUPS.contains(&group)
        {
            return Ok((
                form.clone(),
                Qwen4ExpAffine {
                    bits,
                    group,
                    parameter,
                    scales,
                    biases,
                },
            ));
        }
    }
    Err(refuse(format!(
        "has code words {:?} and scales {:?} that are no MLX affine form of {forms:?}",
        tensor.dimensions, scale_tensor.dimensions
    )))
}

#[cfg(test)]
#[path = "qwen4exp_tests.rs"]
mod tests;
