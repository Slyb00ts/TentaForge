// =============================================================================
// File: recognise.rs
// Description: Recognising a model from its own GGUF metadata (ADR-0070): the family `general.architecture` names, its
//              bounded `<arch>.*` keys, and every tensor matched to exactly one rule of the family's grammar, its
//              dimensions computed from the shape. No length, digest or tensor count is compared with anything.
// Example: let model = recognise(&document)?; assert_eq!(model.family, ModelFamily::Gemma4Text);
// =============================================================================

//! **How a file is recognised** (ADR-0070, decision 1), as llama.cpp recognises it:
//!
//! 1. `general.architecture` names a family; another name is [`RecognitionError::UnsupportedArchitecture`].
//! 2. The family's keys are read, type-checked and bounded: at most [`MAX_BLOCKS`] blocks, widths and the vocabulary at
//!    most [`MAX_WIDTH`]. Keys that state one fact must agree (`read_shape`'s checks).
//! 3. A rotary scaling the CPU oracle does not define is refused by its key: only the Llama-3 divisors a bidirectional
//!    Llama file carries as `rope_freqs.weight` are computed.
//! 4. Every tensor matches exactly one rule of the family's [`TensorRule`] table: its name, its layer below the block
//!    count and its dimensions equal to the rule's [`GeometryTerm`]s on this file's geometry. A matrix may be stored as MLX code
//!    words beside their scales and biases, as FP8 codes beside a channel scale, or as NVFP4 beside its tensor and
//!    input scales; each such companion is checked against the matrix it belongs to. A required tensor that is absent is
//!    refused by name.
//!
//! The tensors' types are not judged here beyond the norms, biases and constants a family keeps in `F32`: whether a
//! backend computes a matrix's type is its product table's answer at the load.

use crate::gguf::{GgufMetadata, MetadataArray, MetadataValue, QuantizationType};
use crate::shape::{ShapeError, read_shape, refuse_foreign_geometry};
use std::fmt;
use tenta_core_types::{ActivationFormat, ModelFamily, ModelShape};

/// The most blocks a file may declare.
pub const MAX_BLOCKS: usize = 1024;
/// The widest dimension (a model width, a feed-forward width, a vocabulary) a file may declare.
pub const MAX_WIDTH: usize = 1 << 20;
/// The longest context a file may declare.
pub const MAX_CONTEXT: usize = 1 << 26;

/// **Why a file was not recognised**, each naming what it found.
#[derive(Clone, Debug, PartialEq)]
pub enum RecognitionError {
    /// The file declares no `general.architecture` string.
    MissingArchitecture,
    /// The file's architecture is no family this runtime serves.
    UnsupportedArchitecture { name: String },
    /// A key is missing, of another type, or past its bound.
    Key { key: String, reason: String },
    /// The shape's keys disagree (`read_shape`).
    Shape(ShapeError),
    /// A rotary scaling the runtime does not compute.
    RopeScaling { key: String, reason: String },
    /// A tensor that matches no rule of the family.
    UnexpectedTensor { name: String, family: ModelFamily },
    /// A tensor whose layer is past the file's blocks, or in a layer its rule does not hold.
    MisplacedTensor { name: String, reason: String },
    /// A tensor whose dimensions are not the ones the shape gives it.
    Dimensions {
        name: String,
        expected: Vec<u64>,
        found: Vec<u64>,
    },
    /// A tensor stored in a type its rule does not take.
    TensorType {
        name: String,
        expected: &'static str,
        found: QuantizationType,
    },
    /// A tensor the family requires that the file lacks.
    MissingTensor { name: String },
    /// A tensor name the file carries twice.
    DuplicateTensor { name: String },
}

impl fmt::Display for RecognitionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingArchitecture => {
                write!(formatter, "the file declares no general.architecture")
            }
            Self::UnsupportedArchitecture { name } => {
                write!(
                    formatter,
                    "general.architecture {name:?} is no family this runtime serves"
                )
            }
            Self::Key { key, reason } => write!(formatter, "{key}: {reason}"),
            Self::Shape(error) => write!(formatter, "the file's shape: {error}"),
            Self::RopeScaling { key, reason } => write!(formatter, "{key}: {reason}"),
            Self::UnexpectedTensor { name, family } => write!(
                formatter,
                "{name} is no tensor of the {} family",
                family.architecture()
            ),
            Self::MisplacedTensor { name, reason } => write!(formatter, "{name}: {reason}"),
            Self::Dimensions {
                name,
                expected,
                found,
            } => write!(
                formatter,
                "{name} has dimensions {found:?}; the shape gives {expected:?}"
            ),
            Self::TensorType {
                name,
                expected,
                found,
            } => write!(
                formatter,
                "{name} is stored as {found:?}; the family keeps it {expected}"
            ),
            Self::MissingTensor { name } => write!(formatter, "the file lacks {name}"),
            Self::DuplicateTensor { name } => write!(formatter, "the file carries {name} twice"),
        }
    }
}

impl std::error::Error for RecognitionError {}

impl From<ShapeError> for RecognitionError {
    fn from(error: ShapeError) -> Self {
        Self::Shape(error)
    }
}

/// **What part of a rule's tensor a file's tensor is.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TensorPart {
    /// The tensor itself: a norm, a constant, or a matrix in any single-tensor encoding.
    Whole,
    /// An MLX matrix's per-group scales (`<module>.scales`).
    MlxScales,
    /// An MLX matrix's per-group biases (`<module>.biases`).
    MlxBiases,
    /// An FP8 matrix's channel scale (`<module>.weight_scale`).
    ChannelScale,
    /// An NVFP4 matrix's tensor scale (`<module>.scale`).
    TensorScale,
    /// An NVFP4 matrix's activation scale (`<module>.input_scale`).
    InputScale,
}

/// **One tensor of a recognised file**: where it is in the directory, the rule it matched and what part of it it is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecognisedTensor {
    /// The tensor's index in the file's directory.
    pub index: usize,
    /// The block the tensor belongs to; `None` outside the blocks.
    pub layer: Option<usize>,
    /// The rule's name (`attn_q.weight`, `token_embd.weight`).
    pub rule: &'static str,
    /// What part of the rule's tensor this is.
    pub part: TensorPart,
    /// The type the file stores it in.
    pub quantization: QuantizationType,
}

/// **The lineage a file names in its `general.*` keys** (ADR-0070, descriptive): the base models its model card
/// declares (`general.base_model.N.repo_url` as a hub repository id, or the base's `name` where no address is given),
/// and its own names (`general.name`, `general.basename`, its own `general.repo_url` as a repository id). No compute
/// decision reads it: it only offers a catalogued drafter, which is lossless whatever it is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Lineage {
    /// The base models the file declares, as hub repository ids where it gives an address.
    pub base_models: Vec<String>,
    /// The file's own names.
    pub names: Vec<String>,
}

/// The hub's address prefix a repository id is read after.
const HUB_ADDRESS: &str = "https://huggingface.co/";

/// The most base models a file's lineage is read for.
const MAX_BASE_MODELS: usize = 16;

impl Lineage {
    /// **The lineage `document` names** (absent keys name nothing).
    #[must_use]
    pub fn read(document: &dyn GgufMetadata) -> Self {
        let text = |key: &str| match document.metadata(key) {
            Some(MetadataValue::String(value)) if !value.is_empty() => Some(value.clone()),
            _ => None,
        };
        let repository = |address: String| {
            address
                .strip_prefix(HUB_ADDRESS)
                .map_or(address.clone(), |id| id.trim_end_matches('/').to_owned())
        };
        let base_models = (0..MAX_BASE_MODELS)
            .map_while(|index| {
                text(&format!("general.base_model.{index}.repo_url"))
                    .map(repository)
                    .or_else(|| text(&format!("general.base_model.{index}.name")))
            })
            .collect();
        let names = [
            text("general.name"),
            text("general.basename"),
            text("general.repo_url").map(repository),
        ]
        .into_iter()
        .flatten()
        .collect();
        Self { base_models, names }
    }

    /// **Whether the file descends from one of `accepted`**, compared without case: its declared base models where it
    /// declares any, else its own names.
    #[must_use]
    pub fn names_one_of(&self, accepted: &[&str]) -> bool {
        let read = if self.base_models.is_empty() {
            &self.names
        } else {
            &self.base_models
        };
        read.iter()
            .any(|name| accepted.iter().any(|one| one.eq_ignore_ascii_case(name)))
    }
}

/// **A file recognised by its own metadata** (ADR-0070).
#[derive(Clone, Debug, PartialEq)]
pub struct RecognisedModel {
    /// The family `general.architecture` named.
    pub family: ModelFamily,
    /// The blocks the file stores (decoder layers and any prediction blocks after them).
    pub blocks: usize,
    /// The decoder layers among them.
    pub decoder_layers: usize,
    /// The model width.
    pub hidden: usize,
    /// The rows of the word table.
    pub vocabulary: usize,
    /// Every tensor of the file, in directory order.
    pub tensors: Vec<RecognisedTensor>,
    /// The lineage its `general.*` keys name (descriptive, [`Lineage`]).
    pub lineage: Lineage,
    /// **The tokens no pick of the model's rows answers** (ADR-0013 amendment of 2026-12-17): the file's
    /// `tokenizer.ggml.suppress_tokens`, ascending and distinct, an id past the vocabulary dropped as llama.cpp drops
    /// it; empty for a file that names none ([`suppressed_tokens`]).
    pub suppressed: Vec<u32>,
}

impl RecognisedModel {
    /// Whether the file carries a tensor of rule `rule` outside the blocks.
    #[must_use]
    pub fn has_global(&self, rule: &str) -> bool {
        self.tensors
            .iter()
            .any(|tensor| tensor.layer.is_none() && tensor.rule == rule)
    }

    /// **Whether the file carries a one-row score head for the host** (`cls.output.weight` beside a bidirectional
    /// Llama encoder: the Nemotron reranker's), read by the serving host off the pooled hidden state.
    #[must_use]
    pub fn has_score_head(&self) -> bool {
        self.family == ModelFamily::LlamaBidirectional && self.has_global("cls.output.weight")
    }

    /// **Whether the file carries a sequence classifier for the host** (`cls.dense.*` and `cls.output.*`: the RoBERTa
    /// cross-encoder's `tanh` layer and one-logit row over the first position's final hidden state).
    #[must_use]
    pub fn has_classifier_head(&self) -> bool {
        self.has_global("cls.dense.weight")
    }

    /// **Whether the file is a listwise reranker**, with a projector for the host (`projector.0`, `projector.2`).
    #[must_use]
    pub fn is_listwise_reranker(&self) -> bool {
        self.has_global("projector.0.weight")
    }

    /// **The temperature a score head's logit is divided by**: one, the Nemotron reranker's `config.json`
    /// (`"temperature": 1.0`); `None` with no score head.
    #[must_use]
    pub fn score_temperature(&self) -> Option<f64> {
        self.has_score_head().then_some(1.0)
    }

    /// **The format the file's matrix products read their activations in** (TF-P02-095 S21): MXFP4 blocks for a
    /// hybrid whose matrices are MXFP4 (the Quark W4A4 export quantizes its activations so at run time), the engine's
    /// working precision for every other file.
    #[must_use]
    pub fn activation_format(&self) -> ActivationFormat {
        if self.family == ModelFamily::Qwen35Hybrid && self.stores(QuantizationType::Mxfp4) {
            ActivationFormat::Mxfp4Block32
        } else {
            ActivationFormat::Working
        }
    }

    /// Whether any whole tensor of the file is stored as `quantization`.
    #[must_use]
    pub fn stores(&self, quantization: QuantizationType) -> bool {
        self.tensors
            .iter()
            .any(|tensor| tensor.part == TensorPart::Whole && tensor.quantization == quantization)
    }
}

/// **A dimension a rule computes from the file's geometry.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GeometryTerm {
    /// One.
    One,
    /// The model width.
    Hidden,
    /// Twice the model width (a prediction block's joined input).
    DoubleHidden,
    /// The word table's rows.
    Vocabulary,
    /// The declared context.
    Context,
    /// The layer's feed-forward width.
    FeedForward,
    /// The layer's head width.
    HeadWidth,
    /// Half the widest head width (the rotary divisors' count).
    HalfHeadWidth,
    /// Query heads times the layer's head width.
    QueryWidth,
    /// Twice that (a gated query: the query and its gate).
    GatedQueryWidth,
    /// The layer's key/value heads times its head width.
    KvWidth,
    /// The recurrence's convolved channels: two key groups of the state width and the inner width.
    RecurrentChannels,
    /// The recurrence's inner width.
    RecurrentInner,
    /// The recurrence's value heads.
    ValueHeads,
    /// The recurrence's convolution kernel.
    ConvKernel,
    /// The recurrence's state width.
    State,
    /// The routed experts a layer holds.
    ExpertCount,
    /// One routed expert's width.
    ExpertWidth,
    /// The per-layer input width.
    PerLayerInput,
    /// Every layer's per-layer inputs: the blocks times the per-layer input width.
    PerLayerInputs,
    /// The host projection's output width (`embedding_length_out`).
    OutputWidth,
    /// A listwise projector's width, as its first matrix gives it.
    ProjectorWidth,
}

/// **Which blocks a rule's tensor sits in.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockPlace {
    /// Outside the blocks.
    Global,
    /// Every block.
    EveryBlock,
    /// Every block with attention (a prediction block included).
    Attention,
    /// Every recurrent block.
    Recurrent,
    /// Every prediction block after the decoder.
    Prediction,
    /// Every block that writes its own keys and values (every attention block of a family with no shared layers).
    OwnsKeys,
    /// Every block that writes its own keys and projects its own values (a Gemma 4 full layer of the 12B and 31B reads
    /// its values from its keys and carries no value projection).
    OwnsValues,
    /// Every block of a file with a per-layer input (Gemma 4 E2B and E4B; the 12B and 31B have none).
    PerLayerBlock,
    /// Outside the blocks, in a file with a per-layer input.
    PerLayerGlobal,
}

impl BlockPlace {
    /// Whether the place is outside the blocks.
    const fn is_global(self) -> bool {
        matches!(self, Self::Global | Self::PerLayerGlobal)
    }
}

/// **The type a rule's tensor is stored in.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Storage {
    /// A matrix: any encoding, judged by the backend's product table at the load; companions allowed.
    Matrix,
    /// A norm, bias or constant: `F32`, or `BF16` where the file stores it so (an MLX or Hugging Face release's
    /// own norms; a backend widens it exactly at the load).
    Vector,
    /// A launch scalar read on the host (a release's static cache scale): `F32` alone, of the rule's dimensions.
    Scalar,
}

/// **Rules whose tensors a block carries together or not at all**: a release's static E4M3 cache scales, a pair a
/// full-attention layer (ADR-0050 amendment of 2026-12-16).
const PAIRED_RULES: &[(&str, &str)] = &[("attn_k.cache_scale", "attn_v.cache_scale")];

/// **One rule of a family's tensor grammar.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TensorRule {
    /// The name, without the `blk.<layer>.` prefix for a rule inside the blocks.
    pub name: &'static str,
    /// Which blocks hold it.
    pub place: BlockPlace,
    /// Its dimensions in GGUF order (columns first).
    pub dims: &'static [GeometryTerm],
    /// The type it is stored in.
    pub storage: Storage,
    /// Whether every block of its place (or the file, for a global rule) must carry it.
    pub required: bool,
}

const fn rule(
    name: &'static str,
    place: BlockPlace,
    dims: &'static [GeometryTerm],
    storage: Storage,
    required: bool,
) -> TensorRule {
    TensorRule {
        name,
        place,
        dims,
        storage,
        required,
    }
}

use BlockPlace::{
    Attention, EveryBlock, Global, OwnsKeys, OwnsValues, PerLayerBlock, PerLayerGlobal, Prediction,
    Recurrent,
};
use GeometryTerm::{
    ConvKernel, DoubleHidden, ExpertCount, ExpertWidth, FeedForward, GatedQueryWidth,
    HalfHeadWidth, HeadWidth, Hidden, KvWidth, One, OutputWidth, PerLayerInput, PerLayerInputs,
    ProjectorWidth, QueryWidth, RecurrentChannels, RecurrentInner, State, ValueHeads, Vocabulary,
};
use Storage::{Matrix, Scalar, Vector};

const EMBEDDING: TensorRule = rule(
    "token_embd.weight",
    Global,
    &[Hidden, Vocabulary],
    Matrix,
    true,
);
const OUTPUT_NORM: TensorRule = rule("output_norm.weight", Global, &[Hidden], Vector, true);
const UNTIED_HEAD: TensorRule = rule("output.weight", Global, &[Hidden, Vocabulary], Matrix, true);
const ATTN_NORM: TensorRule = rule("attn_norm.weight", EveryBlock, &[Hidden], Vector, true);
const FFN_NORM: TensorRule = rule("ffn_norm.weight", EveryBlock, &[Hidden], Vector, true);
const ATTN_Q: TensorRule = rule(
    "attn_q.weight",
    Attention,
    &[Hidden, QueryWidth],
    Matrix,
    true,
);
const ATTN_K: TensorRule = rule("attn_k.weight", OwnsKeys, &[Hidden, KvWidth], Matrix, true);
const ATTN_V: TensorRule = rule("attn_v.weight", OwnsKeys, &[Hidden, KvWidth], Matrix, true);
const ATTN_OUTPUT: TensorRule = rule(
    "attn_output.weight",
    Attention,
    &[QueryWidth, Hidden],
    Matrix,
    true,
);
const FFN_GATE: TensorRule = rule(
    "ffn_gate.weight",
    EveryBlock,
    &[Hidden, FeedForward],
    Matrix,
    true,
);
const FFN_UP: TensorRule = rule(
    "ffn_up.weight",
    EveryBlock,
    &[Hidden, FeedForward],
    Matrix,
    true,
);
const FFN_DOWN: TensorRule = rule(
    "ffn_down.weight",
    EveryBlock,
    &[FeedForward, Hidden],
    Matrix,
    true,
);
const Q_NORM: TensorRule = rule("attn_q_norm.weight", Attention, &[HeadWidth], Vector, true);
const K_NORM: TensorRule = rule("attn_k_norm.weight", OwnsKeys, &[HeadWidth], Vector, true);

/// **A causal Llama decoder** (Bielik): the standard block, an untied head.
const LLAMA_DENSE: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    UNTIED_HEAD,
    ATTN_NORM,
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    FFN_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
];

/// **A bidirectional Llama encoder** (Nemotron): the standard block, the head tied, the Llama-3 rotary divisors and a
/// reranker's one-row score head for the host.
const LLAMA_BIDIRECTIONAL: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    rule("rope_freqs.weight", Global, &[HalfHeadWidth], Vector, false),
    rule("cls.output.weight", Global, &[Hidden, One], Matrix, false),
    ATTN_NORM,
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    FFN_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
];

/// **The Qwen 3.5 hybrid**: gated attention (the query projection twice the query width, query and gate) every
/// `full_attention_interval` layers, the gated delta rule between, a head tied or untied, and the prediction blocks'
/// joined projection and norms after the decoder.
const QWEN35_HYBRID: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    rule(
        "output.weight",
        Global,
        &[Hidden, Vocabulary],
        Matrix,
        false,
    ),
    ATTN_NORM,
    rule(
        "post_attention_norm.weight",
        EveryBlock,
        &[Hidden],
        Vector,
        true,
    ),
    rule(
        "attn_q.weight",
        Attention,
        &[Hidden, GatedQueryWidth],
        Matrix,
        true,
    ),
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    Q_NORM,
    K_NORM,
    // a release's static E4M3 cache scales, a pair a full-attention layer or none (ADR-0050 amendment of 2026-12-16)
    rule("attn_k.cache_scale", Attention, &[One], Scalar, false),
    rule("attn_v.cache_scale", Attention, &[One], Scalar, false),
    rule(
        "attn_qkv.weight",
        Recurrent,
        &[Hidden, RecurrentChannels],
        Matrix,
        true,
    ),
    rule(
        "attn_gate.weight",
        Recurrent,
        &[Hidden, RecurrentInner],
        Matrix,
        true,
    ),
    rule(
        "ssm_conv1d.weight",
        Recurrent,
        &[ConvKernel, RecurrentChannels],
        Vector,
        true,
    ),
    rule("ssm_a", Recurrent, &[ValueHeads], Vector, true),
    rule("ssm_dt.bias", Recurrent, &[ValueHeads], Vector, true),
    rule(
        "ssm_alpha.weight",
        Recurrent,
        &[Hidden, ValueHeads],
        Matrix,
        true,
    ),
    rule(
        "ssm_beta.weight",
        Recurrent,
        &[Hidden, ValueHeads],
        Matrix,
        true,
    ),
    rule("ssm_norm.weight", Recurrent, &[State], Vector, true),
    rule(
        "ssm_out.weight",
        Recurrent,
        &[RecurrentInner, Hidden],
        Matrix,
        true,
    ),
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
    rule(
        "nextn.eh_proj.weight",
        Prediction,
        &[DoubleHidden, Hidden],
        Matrix,
        true,
    ),
    rule("nextn.enorm.weight", Prediction, &[Hidden], Vector, true),
    rule("nextn.hnorm.weight", Prediction, &[Hidden], Vector, true),
    rule(
        "nextn.shared_head_norm.weight",
        Prediction,
        &[Hidden],
        Vector,
        true,
    ),
];

/// **The dense `qwen3` encoder**: per-head query and key norms, the head tied, a listwise reranker's projector for
/// the host.
const QWEN3_DENSE: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    rule(
        "output.weight",
        Global,
        &[Hidden, Vocabulary],
        Matrix,
        false,
    ),
    rule(
        "projector.0.weight",
        Global,
        &[Hidden, ProjectorWidth],
        Matrix,
        false,
    ),
    rule(
        "projector.2.weight",
        Global,
        &[ProjectorWidth, ProjectorWidth],
        Matrix,
        false,
    ),
    ATTN_NORM,
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    Q_NORM,
    K_NORM,
    FFN_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
];

/// The sandwich norms, per-layer input norm and layer scalar of the Gemma blocks.
const GEMMA_LAYER_NORMS: [TensorRule; 6] = [
    ATTN_NORM,
    rule(
        "post_attention_norm.weight",
        EveryBlock,
        &[Hidden],
        Vector,
        true,
    ),
    FFN_NORM,
    rule("post_ffw_norm.weight", EveryBlock, &[Hidden], Vector, true),
    rule("post_norm.weight", PerLayerBlock, &[Hidden], Vector, true),
    rule(
        "layer_output_scale.weight",
        EveryBlock,
        &[One],
        Vector,
        true,
    ),
];

/// **EmbeddingGemma 2**: the Gemma block run bidirectionally, per-layer inputs, and the host's projection.
const GEMMA_EMBEDDING2: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    rule(
        "output.weight",
        Global,
        &[Hidden, OutputWidth],
        Matrix,
        true,
    ),
    rule(
        "per_layer_model_proj.weight",
        Global,
        &[Hidden, PerLayerInputs],
        Matrix,
        true,
    ),
    rule(
        "per_layer_proj_norm.weight",
        Global,
        &[PerLayerInput],
        Vector,
        true,
    ),
    GEMMA_LAYER_NORMS[0],
    GEMMA_LAYER_NORMS[1],
    GEMMA_LAYER_NORMS[2],
    GEMMA_LAYER_NORMS[3],
    GEMMA_LAYER_NORMS[4],
    GEMMA_LAYER_NORMS[5],
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    Q_NORM,
    K_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
    rule(
        "inp_gate.weight",
        EveryBlock,
        &[Hidden, PerLayerInput],
        Matrix,
        true,
    ),
    rule(
        "proj.weight",
        EveryBlock,
        &[PerLayerInput, Hidden],
        Matrix,
        true,
    ),
];

/// **Gemma 4's text decoder**: the Gemma block, keys and values only in the layers before the shared ones, a value
/// projection only where a layer's values are not read from its keys, per-layer embeddings only where the file declares
/// a per-layer input, the full layers' proportional rotary divisors, and the head tied.
const GEMMA4_TEXT: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    rule(
        "per_layer_token_embd.weight",
        PerLayerGlobal,
        &[PerLayerInputs, Vocabulary],
        Matrix,
        true,
    ),
    rule(
        "per_layer_model_proj.weight",
        PerLayerGlobal,
        &[Hidden, PerLayerInputs],
        Matrix,
        true,
    ),
    rule(
        "per_layer_proj_norm.weight",
        PerLayerGlobal,
        &[PerLayerInput],
        Vector,
        true,
    ),
    rule("rope_freqs.weight", Global, &[HalfHeadWidth], Vector, false),
    GEMMA_LAYER_NORMS[0],
    GEMMA_LAYER_NORMS[1],
    GEMMA_LAYER_NORMS[2],
    GEMMA_LAYER_NORMS[3],
    GEMMA_LAYER_NORMS[4],
    GEMMA_LAYER_NORMS[5],
    ATTN_Q,
    ATTN_K,
    rule(
        "attn_v.weight",
        OwnsValues,
        &[Hidden, KvWidth],
        Matrix,
        true,
    ),
    ATTN_OUTPUT,
    Q_NORM,
    K_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
    rule(
        "inp_gate.weight",
        PerLayerBlock,
        &[Hidden, PerLayerInput],
        Matrix,
        true,
    ),
    rule(
        "proj.weight",
        PerLayerBlock,
        &[PerLayerInput, Hidden],
        Matrix,
        true,
    ),
];

/// **OLMoE**: dense attention with norms over the whole projected query and key, a router and three-dimensional expert
/// tensors, an untied head.
const OLMOE_ROUTED: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    UNTIED_HEAD,
    ATTN_NORM,
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    ATTN_OUTPUT,
    rule("attn_q_norm.weight", Attention, &[QueryWidth], Vector, true),
    rule("attn_k_norm.weight", OwnsKeys, &[KvWidth], Vector, true),
    FFN_NORM,
    rule(
        "ffn_gate_inp.weight",
        EveryBlock,
        &[Hidden, ExpertCount],
        Vector,
        true,
    ),
    rule(
        "ffn_gate_exps.weight",
        EveryBlock,
        &[Hidden, ExpertWidth, ExpertCount],
        Matrix,
        true,
    ),
    rule(
        "ffn_up_exps.weight",
        EveryBlock,
        &[Hidden, ExpertWidth, ExpertCount],
        Matrix,
        true,
    ),
    rule(
        "ffn_down_exps.weight",
        EveryBlock,
        &[ExpertWidth, Hidden, ExpertCount],
        Matrix,
        true,
    ),
];

/// **A RoBERTa post-norm cross-encoder**: learned positions, biases on every product, LayerNorms with biases, and the
/// host's two-layer classifier.
const ROBERTA_POST_NORM: &[TensorRule] = &[
    EMBEDDING,
    rule(
        "position_embd.weight",
        Global,
        &[Hidden, GeometryTerm::Context],
        Matrix,
        true,
    ),
    rule("token_embd_norm.weight", Global, &[Hidden], Vector, true),
    rule("token_embd_norm.bias", Global, &[Hidden], Vector, true),
    rule("cls.dense.weight", Global, &[Hidden, Hidden], Matrix, true),
    rule("cls.dense.bias", Global, &[Hidden], Vector, true),
    rule("cls.output.weight", Global, &[Hidden, One], Matrix, true),
    rule("cls.output.bias", Global, &[One], Vector, true),
    ATTN_Q,
    rule("attn_q.bias", Attention, &[QueryWidth], Vector, true),
    ATTN_K,
    rule("attn_k.bias", OwnsKeys, &[KvWidth], Vector, true),
    ATTN_V,
    rule("attn_v.bias", OwnsKeys, &[KvWidth], Vector, true),
    ATTN_OUTPUT,
    rule("attn_output.bias", Attention, &[Hidden], Vector, true),
    rule(
        "attn_output_norm.weight",
        EveryBlock,
        &[Hidden],
        Vector,
        true,
    ),
    rule("attn_output_norm.bias", EveryBlock, &[Hidden], Vector, true),
    FFN_UP,
    rule("ffn_up.bias", EveryBlock, &[FeedForward], Vector, true),
    FFN_DOWN,
    rule("ffn_down.bias", EveryBlock, &[Hidden], Vector, true),
    rule(
        "layer_output_norm.weight",
        EveryBlock,
        &[Hidden],
        Vector,
        true,
    ),
    rule(
        "layer_output_norm.bias",
        EveryBlock,
        &[Hidden],
        Vector,
        true,
    ),
];

/// **Muse Glimmer's text decoder** (ADR-0016 amendment of 2026-12-19): the sandwich-normed block of one head width,
/// weightless query and key norms stored as their gains (the query's `qk_scale_factor`, the key's ones), the attention
/// output's sigmoid gate (`attn_gate`, a query-wide projection of the block's normed input), an untied head. No rotary
/// factors: the full layers rotate nothing.
const MUSE_GLIMMER_TEXT: &[TensorRule] = &[
    EMBEDDING,
    OUTPUT_NORM,
    UNTIED_HEAD,
    GEMMA_LAYER_NORMS[0],
    GEMMA_LAYER_NORMS[1],
    GEMMA_LAYER_NORMS[2],
    GEMMA_LAYER_NORMS[3],
    ATTN_Q,
    ATTN_K,
    ATTN_V,
    rule(
        "attn_gate.weight",
        Attention,
        &[Hidden, QueryWidth],
        Matrix,
        true,
    ),
    ATTN_OUTPUT,
    Q_NORM,
    K_NORM,
    FFN_GATE,
    FFN_UP,
    FFN_DOWN,
];

/// **The keys Muse Glimmer reads beside the shared shape**: one sliding-window pattern entry a block, the window, the
/// soft cap and the head's multiplier finite and positive, and no second rotary base (its sliding layers rotate by the
/// one base, its full layers by none).
fn muse_glimmer_keys(document: &dyn GgufMetadata, blocks: usize) -> Result<(), RecognitionError> {
    let family = ModelFamily::MuseGlimmerText;
    let key = |suffix: &str| family.key(suffix);
    sliding_pattern(document, &key("attention.sliding_window_pattern"), blocks)?;
    if unsigned(document, &key("attention.sliding_window"), MAX_CONTEXT)? == 0 {
        return Err(key_error(&key("attention.sliding_window"), "is no window"));
    }
    positive(document, &key("final_logit_softcapping"))?;
    positive(document, &key("logit_scale"))?;
    if let Some(swa) = document
        .metadata(&key("rope.freq_base_swa"))
        .and_then(MetadataValue::as_f64)
    {
        let base = positive(document, &key("rope.freq_base"))?;
        if swa as f32 != base {
            return Err(key_error(
                &key("rope.freq_base_swa"),
                "a second rotary base: the sliding layers rotate by the one base",
            ));
        }
    }
    Ok(())
}

/// **The tensor grammar of `family`.**
#[must_use]
pub(crate) const fn tensor_rules(family: ModelFamily) -> &'static [TensorRule] {
    match family {
        ModelFamily::LlamaDense => LLAMA_DENSE,
        ModelFamily::LlamaBidirectional => LLAMA_BIDIRECTIONAL,
        ModelFamily::Qwen35Hybrid => QWEN35_HYBRID,
        ModelFamily::Qwen3Dense => QWEN3_DENSE,
        ModelFamily::GemmaEmbedding2 => GEMMA_EMBEDDING2,
        ModelFamily::OlmoeRouted => OLMOE_ROUTED,
        ModelFamily::RobertaPostNorm => ROBERTA_POST_NORM,
        ModelFamily::Gemma4Text => GEMMA4_TEXT,
        ModelFamily::MuseGlimmerText => MUSE_GLIMMER_TEXT,
        // its grammar is `read_qwen4exp`'s, which `recognise` hands the file to
        ModelFamily::Qwen4Exp | ModelFamily::NemoChonkNano => &[],
    }
}

/// **What one block is**, as the grammar reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Block {
    attention: bool,
    recurrent: bool,
    prediction: bool,
    owns_keys: bool,
    owns_values: bool,
    per_layer_input: bool,
    head_width: usize,
    kv_heads: usize,
    feed_forward: usize,
}

/// **The file's geometry**: everything a [`GeometryTerm`] is computed from.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Geometry {
    hidden: usize,
    vocabulary: usize,
    context: usize,
    query_heads: usize,
    widest_head: usize,
    blocks: Vec<Block>,
    decoder_layers: usize,
    recurrent_channels: usize,
    recurrent_inner: usize,
    value_heads: usize,
    conv_kernel: usize,
    state: usize,
    experts: usize,
    expert_width: usize,
    per_layer_input: usize,
    output_width: usize,
    projector: Option<usize>,
}

impl Geometry {
    fn dim(&self, dim: GeometryTerm, block: Option<&Block>) -> Option<u64> {
        let width = |value: usize| u64::try_from(value).ok();
        let layer = |read: fn(&Block) -> usize| block.map(read);
        let value = match dim {
            GeometryTerm::One => Some(1),
            GeometryTerm::Hidden => Some(self.hidden),
            GeometryTerm::DoubleHidden => self.hidden.checked_mul(2),
            GeometryTerm::Vocabulary => Some(self.vocabulary),
            GeometryTerm::Context => Some(self.context),
            GeometryTerm::FeedForward => layer(|block| block.feed_forward),
            GeometryTerm::HeadWidth => layer(|block| block.head_width),
            GeometryTerm::HalfHeadWidth => Some(self.widest_head / 2),
            GeometryTerm::QueryWidth => {
                layer(|block| block.head_width).and_then(|head| head.checked_mul(self.query_heads))
            }
            GeometryTerm::GatedQueryWidth => layer(|block| block.head_width)
                .and_then(|head| head.checked_mul(self.query_heads))
                .and_then(|width| width.checked_mul(2)),
            GeometryTerm::KvWidth => {
                block.and_then(|block| block.head_width.checked_mul(block.kv_heads))
            }
            GeometryTerm::RecurrentChannels => Some(self.recurrent_channels),
            GeometryTerm::RecurrentInner => Some(self.recurrent_inner),
            GeometryTerm::ValueHeads => Some(self.value_heads),
            GeometryTerm::ConvKernel => Some(self.conv_kernel),
            GeometryTerm::State => Some(self.state),
            GeometryTerm::ExpertCount => Some(self.experts),
            GeometryTerm::ExpertWidth => Some(self.expert_width),
            GeometryTerm::PerLayerInput => Some(self.per_layer_input),
            GeometryTerm::PerLayerInputs => self.per_layer_input.checked_mul(self.blocks.len()),
            GeometryTerm::OutputWidth => Some(self.output_width),
            GeometryTerm::ProjectorWidth => self.projector,
        }?;
        width(value)
    }
}

fn key_error(key: &str, reason: impl Into<String>) -> RecognitionError {
    RecognitionError::Key {
        key: key.to_owned(),
        reason: reason.into(),
    }
}

/// An unsigned key at most `bound`.
fn unsigned(
    document: &dyn GgufMetadata,
    key: &str,
    bound: usize,
) -> Result<usize, RecognitionError> {
    match document.metadata(key) {
        Some(MetadataValue::Unsigned(value)) => usize::try_from(*value)
            .ok()
            .filter(|value| *value <= bound)
            .ok_or_else(|| key_error(key, format!("{value} is past {bound}"))),
        Some(_) => Err(key_error(key, "is not an unsigned integer")),
        None => Err(key_error(key, "is missing")),
    }
}

/// A float key that is finite and positive.
fn positive(document: &dyn GgufMetadata, key: &str) -> Result<f32, RecognitionError> {
    match document.metadata(key).and_then(MetadataValue::as_f64) {
        Some(value) if value.is_finite() && value > 0.0 => Ok(value as f32),
        Some(value) => Err(key_error(
            key,
            format!("{value} is not a finite positive number"),
        )),
        None => Err(key_error(key, "is missing or is not a float")),
    }
}

/// An array of unsigned widths (or one width every block's), each at most [`MAX_WIDTH`], one a block.
fn widths(
    document: &dyn GgufMetadata,
    key: &str,
    blocks: usize,
) -> Result<Vec<usize>, RecognitionError> {
    let entries: Vec<i64> = match document.array(key) {
        Some(MetadataArray::Uint32(values)) => {
            values.iter().map(|value| i64::from(*value)).collect()
        }
        Some(MetadataArray::Int32(values)) => {
            values.iter().map(|value| i64::from(*value)).collect()
        }
        Some(_) => return Err(key_error(key, "is not an array of widths")),
        None => return Ok(vec![unsigned(document, key, MAX_WIDTH)?; blocks]),
    };
    if entries.len() != blocks {
        return Err(key_error(
            key,
            format!("has {} entries for {blocks} blocks", entries.len()),
        ));
    }
    entries
        .into_iter()
        .map(|value| {
            usize::try_from(value)
                .ok()
                .filter(|value| *value <= MAX_WIDTH)
                .ok_or_else(|| key_error(key, format!("an entry {value} is not a width")))
        })
        .collect()
}

/// The sliding-window pattern: one boolean a block, `true` for a sliding layer.
fn sliding_pattern(
    document: &dyn GgufMetadata,
    key: &str,
    blocks: usize,
) -> Result<Vec<bool>, RecognitionError> {
    match document.array(key) {
        Some(MetadataArray::Bool(pattern)) if pattern.len() == blocks => Ok(pattern.clone()),
        Some(MetadataArray::Bool(pattern)) => Err(key_error(
            key,
            format!("has {} entries for {blocks} blocks", pattern.len()),
        )),
        Some(_) => Err(key_error(key, "is not an array of booleans")),
        None => Err(key_error(key, "is missing")),
    }
}

/// The key a file names the tokens its picks never answer by (llama.cpp's `LLM_KV_TOKENIZER_SUPPRESS_TOKENS`).
pub const SUPPRESS_TOKENS_KEY: &str = "tokenizer.ggml.suppress_tokens";

/// **The tokens a file's picks never answer** (ADR-0013 amendment of 2026-12-17), as llama.cpp reads them: the file's
/// [`SUPPRESS_TOKENS_KEY`], an array of 32-bit integers (signed as the converter writes it, or unsigned), each id at or
/// past the `vocabulary` (or below zero) dropped; ascending and distinct; empty where the key is absent. A key of any
/// other type is refused by name, as llama.cpp refuses it.
pub fn suppressed_tokens(
    document: &dyn GgufMetadata,
    vocabulary: usize,
) -> Result<Vec<u32>, RecognitionError> {
    // the key's presence is its entry's, so a scalar under the key is refused rather than read as absent
    if document.metadata(SUPPRESS_TOKENS_KEY).is_none() {
        return Ok(Vec::new());
    }
    let mut ids: Vec<u32> = match document.array(SUPPRESS_TOKENS_KEY) {
        Some(MetadataArray::Int32(ids)) => ids
            .iter()
            .filter_map(|id| u32::try_from(*id).ok())
            .collect(),
        Some(MetadataArray::Uint32(ids)) => ids.clone(),
        _ => {
            return Err(key_error(
                SUPPRESS_TOKENS_KEY,
                "is not an array of 32-bit integers",
            ));
        }
    };
    ids.retain(|id| usize::try_from(*id).is_ok_and(|id| id < vocabulary));
    ids.sort_unstable();
    ids.dedup();
    Ok(ids)
}

/// **The family `general.architecture` names** (`llama` split by its causal key).
fn family_of(document: &dyn GgufMetadata) -> Result<ModelFamily, RecognitionError> {
    family_named(|key| document.metadata(key))
}

/// **The family a header's metadata entries name**, for a reader that holds the entries rather than a whole document
/// (the streaming reader's directory loan, a tokenizer's contract): `None` where the file names none this engine
/// recognises, which the whole file's recognition refuses by name.
#[must_use]
pub fn family_of_metadata(entries: &[crate::MetadataEntry]) -> Option<ModelFamily> {
    family_named(|key| {
        entries
            .iter()
            .find(|entry| entry.key == key)
            .map(|entry| &entry.value)
    })
    .ok()
}

fn family_named<'a>(
    metadata: impl Fn(&str) -> Option<&'a MetadataValue>,
) -> Result<ModelFamily, RecognitionError> {
    let Some(MetadataValue::String(name)) = metadata("general.architecture") else {
        return Err(RecognitionError::MissingArchitecture);
    };
    let family = match name.as_str() {
        "llama" => match metadata("llama.attention.causal") {
            None | Some(MetadataValue::Bool(true)) => ModelFamily::LlamaDense,
            Some(MetadataValue::Bool(false)) => ModelFamily::LlamaBidirectional,
            Some(_) => return Err(key_error("llama.attention.causal", "is not a boolean")),
        },
        "qwen35" => ModelFamily::Qwen35Hybrid,
        "qwen3" => ModelFamily::Qwen3Dense,
        "gemma-embedding2" => ModelFamily::GemmaEmbedding2,
        "olmoe" => ModelFamily::OlmoeRouted,
        "roberta" => ModelFamily::RobertaPostNorm,
        "gemma4" => ModelFamily::Gemma4Text,
        "muse-glimmer" => ModelFamily::MuseGlimmerText,
        "nemochonk" => ModelFamily::NemoChonkNano,
        crate::qwen4exp::QWEN4EXP_ARCHITECTURE => ModelFamily::Qwen4Exp,
        other => {
            return Err(RecognitionError::UnsupportedArchitecture {
                name: other.to_owned(),
            });
        }
    };
    Ok(family)
}

/// **A declared rotary scaling is computed or refused, never ignored** (ADR-0070, decision 3).
fn rotary_scaling(
    document: &dyn GgufMetadata,
    family: ModelFamily,
) -> Result<(), RecognitionError> {
    let prefix = family.key("rope.scaling.");
    for entry in document.metadata_entries() {
        if !entry.key.starts_with(&prefix) {
            continue;
        }
        let none = entry.key == family.key("rope.scaling.type")
            && matches!(&entry.value, MetadataValue::String(kind) if kind == "none");
        if !none {
            return Err(RecognitionError::RopeScaling {
                key: entry.key.clone(),
                reason: "no engine computes this rotary scaling; a file declaring it is refused"
                    .to_owned(),
            });
        }
    }
    if family == ModelFamily::LlamaDense
        && document
            .tensors()
            .iter()
            .any(|tensor| tensor.name == "rope_freqs.weight")
    {
        return Err(RecognitionError::RopeScaling {
            key: "rope_freqs.weight".to_owned(),
            reason: "the causal Llama engine computes no rotary divisors; only the bidirectional Llama encoder \
                     reads them"
                .to_owned(),
        });
    }
    Ok(())
}

/// The rows of a global two-dimensional tensor.
fn rows_of(document: &dyn GgufMetadata, name: &str) -> Result<usize, RecognitionError> {
    let tensor = document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == name)
        .ok_or_else(|| RecognitionError::MissingTensor {
            name: name.to_owned(),
        })?;
    match tensor.dimensions.as_slice() {
        [_, rows] => usize::try_from(*rows)
            .ok()
            .filter(|rows| *rows > 0 && *rows <= MAX_WIDTH)
            .ok_or_else(|| RecognitionError::Dimensions {
                name: name.to_owned(),
                expected: vec![],
                found: tensor.dimensions.clone(),
            }),
        _ => Err(RecognitionError::Dimensions {
            name: name.to_owned(),
            expected: vec![],
            found: tensor.dimensions.clone(),
        }),
    }
}

fn bounded(what: &str, value: usize) -> Result<usize, RecognitionError> {
    if value == 0 || value > MAX_WIDTH {
        return Err(key_error(
            what,
            format!("{value} is not a width in 1..={MAX_WIDTH}"),
        ));
    }
    Ok(value)
}

/// **The geometry of a family the shared shape reader reads** (every family but the two Gemma ones).
fn plain_geometry(
    document: &dyn GgufMetadata,
    family: ModelFamily,
    shape: &ModelShape,
) -> Result<Geometry, RecognitionError> {
    let blocks = unsigned(document, &family.key("block_count"), MAX_BLOCKS)?;
    if blocks == 0 {
        return Err(key_error(&family.key("block_count"), "declares no block"));
    }
    for (what, value) in [
        ("the model width", shape.hidden),
        ("the feed-forward width", shape.feed_forward),
        ("the query heads", shape.query_heads),
        ("the key heads", shape.kv_heads),
        ("the head width", shape.head_dim),
    ] {
        bounded(what, value)?;
    }
    if shape.context == 0 || shape.context > MAX_CONTEXT {
        return Err(key_error(
            &family.key("context_length"),
            "is no context in bounds",
        ));
    }
    let recurrence = shape.recurrence;
    let (recurrent_channels, recurrent_inner, value_heads, conv_kernel, state) = match recurrence {
        Some(recurrence) => {
            let inner = recurrence
                .value_heads
                .checked_mul(recurrence.state)
                .ok_or_else(|| key_error(&family.key("ssm.inner_size"), "overflows"))?;
            let channels = recurrence
                .key_heads
                .checked_mul(recurrence.state)
                .and_then(|keys| keys.checked_mul(2))
                .and_then(|keys| keys.checked_add(inner))
                .ok_or_else(|| key_error(&family.key("ssm.group_count"), "overflows"))?;
            (
                bounded("the recurrent channels", channels)?,
                inner,
                bounded("the recurrent value heads", recurrence.value_heads)?,
                bounded("the convolution kernel", recurrence.conv_kernel)?,
                bounded("the recurrent state", recurrence.state)?,
            )
        }
        None => (0, 0, 0, 0, 0),
    };
    let (experts, expert_width) = match shape.moe {
        Some(moe) => (
            bounded("the experts", moe.expert_count)?,
            bounded("the expert width", moe.expert_width)?,
        ),
        None => (0, 0),
    };
    let block = |layer: usize| {
        let prediction = layer >= shape.layers;
        let attention = prediction || recurrence.is_none_or(|recurrence| recurrence.attends(layer));
        Block {
            attention,
            recurrent: !attention,
            prediction,
            owns_keys: attention,
            owns_values: attention,
            per_layer_input: false,
            head_width: shape.head_dim,
            kv_heads: shape.kv_heads,
            feed_forward: shape.feed_forward,
        }
    };
    let vocabulary = rows_of(document, "token_embd.weight")?;
    let projector = match document
        .tensors()
        .iter()
        .find(|tensor| tensor.name == "projector.0.weight")
    {
        Some(tensor) => tensor
            .dimensions
            .get(1)
            .and_then(|width| usize::try_from(*width).ok())
            .filter(|width| *width > 0 && *width <= MAX_WIDTH),
        None => None,
    };
    Ok(Geometry {
        hidden: shape.hidden,
        vocabulary,
        context: shape.context,
        query_heads: shape.query_heads,
        widest_head: shape.head_dim,
        blocks: (0..blocks).map(block).collect(),
        decoder_layers: shape.layers,
        recurrent_channels,
        recurrent_inner,
        value_heads,
        conv_kernel,
        state,
        experts,
        expert_width,
        per_layer_input: 0,
        output_width: 0,
        projector,
    })
}

/// **The geometry of a Gemma family**: a sliding-window pattern, two head widths, key heads (a count, or one a block),
/// feed-forward widths (one, or one a block), shared key/value layers at the end and per-layer inputs.
fn gemma_geometry(
    document: &dyn GgufMetadata,
    family: ModelFamily,
) -> Result<Geometry, RecognitionError> {
    let key = |suffix: &str| family.key(suffix);
    let blocks = unsigned(document, &key("block_count"), MAX_BLOCKS)?;
    if blocks == 0 {
        return Err(key_error(&key("block_count"), "declares no block"));
    }
    let hidden = bounded(
        "the model width",
        unsigned(document, &key("embedding_length"), MAX_WIDTH)?,
    )?;
    let query_heads = bounded(
        "the query heads",
        unsigned(document, &key("attention.head_count"), MAX_WIDTH)?,
    )?;
    let kv_heads = widths(document, &key("attention.head_count_kv"), blocks)?;
    let feed_forward = widths(document, &key("feed_forward_length"), blocks)?;
    let sliding = sliding_pattern(document, &key("attention.sliding_window_pattern"), blocks)?;
    let full_width = bounded(
        "the full head width",
        unsigned(document, &key("attention.key_length"), MAX_WIDTH)?,
    )?;
    let sliding_width = bounded(
        "the sliding head width",
        unsigned(document, &key("attention.key_length_swa"), MAX_WIDTH)?,
    )?;
    if unsigned(document, &key("attention.value_length"), MAX_WIDTH)? != full_width
        || unsigned(document, &key("attention.value_length_swa"), MAX_WIDTH)? != sliding_width
    {
        return Err(key_error(
            &key("attention.value_length"),
            "a value width differs from its key width",
        ));
    }
    unsigned(document, &key("attention.sliding_window"), MAX_CONTEXT)?;
    let shared = unsigned(document, &key("attention.shared_kv_layers"), MAX_BLOCKS)?;
    let owning = blocks
        .checked_sub(shared)
        .filter(|owning| *owning > 0)
        .ok_or_else(|| {
            key_error(
                &key("attention.shared_kv_layers"),
                "leaves no layer that owns keys",
            )
        })?;
    // Gemma 4's 12B and 31B declare no per-layer input (a width of zero); EmbeddingGemma 2 always reads one
    let per_layer_input = unsigned(
        document,
        &key("embedding_length_per_layer_input"),
        MAX_WIDTH,
    )?;
    if per_layer_input > 0 || family != ModelFamily::Gemma4Text {
        bounded("the per-layer input width", per_layer_input)?;
    }
    let context = unsigned(document, &key("context_length"), MAX_CONTEXT)?;
    for suffix in [
        "rope.freq_base",
        "rope.freq_base_swa",
        "attention.layer_norm_rms_epsilon",
    ] {
        positive(document, &key(suffix))?;
    }
    if family == ModelFamily::Gemma4Text {
        positive(document, &key("final_logit_softcapping"))?;
    }
    let output_width = if family == ModelFamily::GemmaEmbedding2 {
        bounded(
            "the output width",
            unsigned(document, &key("embedding_length_out"), MAX_WIDTH)?,
        )?
    } else {
        0
    };
    // only Gemma 4's full kind may read its values from its keys (the 12B's and 31B's full layers), and only where none
    // of its owning layers carries a value projection: the road is the kind's, so a sliding layer, or one full layer of
    // a projecting full kind, without its own `attn_v` lacks it
    let kind_projects_values = |sliding_kind: bool| {
        family != ModelFamily::Gemma4Text
            || sliding_kind
            || (0..owning).any(|layer| {
                sliding.get(layer) == Some(&false)
                    && document
                        .tensors()
                        .iter()
                        .any(|tensor| tensor.name == format!("blk.{layer}.attn_v.weight"))
            })
    };
    let mut layers = Vec::with_capacity(blocks);
    for layer in 0..blocks {
        let (Some(sliding), Some(kv), Some(width)) = (
            sliding.get(layer),
            kv_heads.get(layer),
            feed_forward.get(layer),
        ) else {
            return Err(key_error(&key("block_count"), "a block has no geometry"));
        };
        if *kv == 0 || query_heads % kv != 0 {
            return Err(key_error(
                &key("attention.head_count_kv"),
                format!("block {layer}'s {kv} key heads do not divide {query_heads} query heads"),
            ));
        }
        layers.push(Block {
            attention: true,
            recurrent: false,
            prediction: false,
            owns_keys: layer < owning,
            owns_values: layer < owning && kind_projects_values(*sliding),
            per_layer_input: per_layer_input > 0,
            head_width: if *sliding { sliding_width } else { full_width },
            kv_heads: *kv,
            feed_forward: bounded("a feed-forward width", *width)?,
        });
    }
    Ok(Geometry {
        hidden,
        vocabulary: rows_of(document, "token_embd.weight")?,
        context,
        query_heads,
        widest_head: full_width.max(sliding_width),
        blocks: layers,
        decoder_layers: blocks,
        recurrent_channels: 0,
        recurrent_inner: 0,
        value_heads: 0,
        conv_kernel: 0,
        state: 0,
        experts: 0,
        expert_width: 0,
        per_layer_input,
        output_width,
        projector: None,
    })
}

fn place_holds(place: BlockPlace, block: &Block) -> bool {
    match place {
        BlockPlace::Global => false,
        BlockPlace::EveryBlock => true,
        BlockPlace::Attention => block.attention,
        BlockPlace::Recurrent => block.recurrent,
        BlockPlace::Prediction => block.prediction,
        BlockPlace::OwnsKeys => block.owns_keys,
        BlockPlace::OwnsValues => block.owns_values,
        BlockPlace::PerLayerBlock => block.per_layer_input,
        BlockPlace::PerLayerGlobal => false,
    }
}

/// **A tensor's name split into its block and the rest**; a block ordinal must be canonical (no leading zero).
fn split_name(name: &str) -> Result<(Option<usize>, &str), RecognitionError> {
    let Some(rest) = name.strip_prefix("blk.") else {
        return Ok((None, name));
    };
    let misplaced = || RecognitionError::MisplacedTensor {
        name: name.to_owned(),
        reason: "its block ordinal is not a canonical number".to_owned(),
    };
    let (ordinal, suffix) = rest.split_once('.').ok_or_else(misplaced)?;
    let layer = ordinal.parse::<usize>().map_err(|_| misplaced())?;
    if layer.to_string() != ordinal {
        return Err(misplaced());
    }
    Ok((Some(layer), suffix))
}

/// The matrix rule a companion suffix belongs to: `attn_q.scales` → (`attn_q.weight`, MLX scales).
fn companion_of(suffix: &str) -> Option<(String, TensorPart)> {
    let (module, part) = suffix.rsplit_once('.')?;
    let part = match part {
        "scales" => TensorPart::MlxScales,
        "biases" => TensorPart::MlxBiases,
        "weight_scale" => TensorPart::ChannelScale,
        "scale" => TensorPart::TensorScale,
        "input_scale" => TensorPart::InputScale,
        _ => return None,
    };
    Some((format!("{module}.weight"), part))
}

/// The MLX bit widths a code word may pack.
const MLX_BITS: [u64; 6] = [2, 3, 4, 5, 6, 8];
/// The MLX group sizes a scale may cover.
const MLX_GROUPS: [u64; 3] = [32, 64, 128];

/// **Whether a matrix's stored dimensions are its logical ones under its encoding**: MLX code words pack `bits` values
/// a 32-bit word along the columns; every other encoding stores the logical dimensions.
fn stored_as(expected: &[u64], found: &[u64], quantization: QuantizationType) -> bool {
    if quantization != QuantizationType::I32 {
        return expected == found;
    }
    match (expected.split_first(), found.split_first()) {
        (Some((columns, rows)), Some((words, found_rows))) => {
            rows == found_rows
                && MLX_BITS
                    .iter()
                    .any(|bits| words.checked_mul(32) == columns.checked_mul(*bits))
        }
        _ => false,
    }
}

/// **Whether a companion's dimensions and type fit the matrix it belongs to.**
fn companion_fits(
    part: TensorPart,
    expected: &[u64],
    found: &[u64],
    quantization: QuantizationType,
) -> bool {
    let float = matches!(
        quantization,
        QuantizationType::F32 | QuantizationType::F16 | QuantizationType::Bf16
    );
    match part {
        TensorPart::Whole => false,
        TensorPart::MlxScales | TensorPart::MlxBiases => {
            float
                && match (expected.split_first(), found.split_first()) {
                    (Some((columns, rows)), Some((groups, found_rows))) => {
                        rows == found_rows
                            && MLX_GROUPS
                                .iter()
                                .any(|group| groups.checked_mul(*group) == Some(*columns))
                    }
                    _ => false,
                }
        }
        TensorPart::ChannelScale => float && expected.get(1).is_some_and(|rows| found == [*rows]),
        TensorPart::TensorScale | TensorPart::InputScale => {
            quantization == QuantizationType::F32 && found == [1]
        }
    }
}

/// The encoding a companion requires of its matrix.
const fn companion_needs(part: TensorPart) -> Option<QuantizationType> {
    match part {
        TensorPart::Whole => None,
        TensorPart::MlxScales | TensorPart::MlxBiases => Some(QuantizationType::I32),
        TensorPart::ChannelScale => Some(QuantizationType::I8),
        TensorPart::TensorScale | TensorPart::InputScale => Some(QuantizationType::Nvfp4),
    }
}

/// **The digest of a file's layout** (ADR-0070, the full class): its architecture, every `<arch>.*` geometry key
/// (head counts and widths, feed-forward width, block count, any per-layer array; never the context length, a rotary
/// or an epsilon key, which choose no kernel) and every tensor's name, dimensions and encoding in directory order. Two
/// files of one layout run the same kernels on the same tiles at every role: a renamed copy and a fine-tune quantized
/// by the same recipe have one; `Q4_K_S` and `Q4_K_M` of one base do not. A table whose row chooses a kernel path a
/// permanent test held to its bits keys on it.
#[must_use]
pub fn layout_digest(document: &dyn GgufMetadata) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    let mut text = |bytes: &[u8]| {
        hash.update((bytes.len() as u64).to_le_bytes());
        hash.update(bytes);
    };
    text(b"tentaforge-layout-2");
    let architecture = match document.metadata("general.architecture") {
        Some(MetadataValue::String(name)) => name.as_str(),
        _ => "",
    };
    text(architecture.as_bytes());
    let prefix = format!("{architecture}.");
    let chooses_no_kernel = |suffix: &str| {
        suffix == "context_length" || suffix.starts_with("rope.") || suffix.contains("epsilon")
    };
    // sorted by key and by name, and every integer by its value, so another converter's order or integer width of
    // the same recipe is the same layout
    let mut entries: Vec<_> = document
        .metadata_entries()
        .iter()
        .filter(|entry| {
            entry
                .key
                .strip_prefix(&prefix)
                .is_some_and(|suffix| !architecture.is_empty() && !chooses_no_kernel(suffix))
        })
        .collect();
    entries.sort_by(|left, right| left.key.cmp(&right.key));
    for entry in entries {
        text(entry.key.as_bytes());
        match &entry.value {
            MetadataValue::Unsigned(value) => text(&i128::from(*value).to_le_bytes()),
            MetadataValue::Signed(value) => text(&i128::from(*value).to_le_bytes()),
            MetadataValue::Float(value) => text(&value.to_bits().to_le_bytes()),
            MetadataValue::Float32Bits(bits) => text(&bits.to_le_bytes()),
            MetadataValue::Bool(value) => text(&[u8::from(*value)]),
            MetadataValue::String(value) => text(value.as_bytes()),
            MetadataValue::Bytes(value) => text(value),
            MetadataValue::Array { .. } => match document.array(&entry.key) {
                Some(MetadataArray::Uint32(values)) => {
                    values
                        .iter()
                        .for_each(|value| text(&i128::from(*value).to_le_bytes()));
                }
                Some(MetadataArray::Int32(values)) => {
                    values
                        .iter()
                        .for_each(|value| text(&i128::from(*value).to_le_bytes()));
                }
                Some(MetadataArray::Bool(values)) => {
                    values.iter().for_each(|value| text(&[u8::from(*value)]));
                }
                Some(other) => text(format!("{other:?}").as_bytes()),
                None => text(b"absent"),
            },
        }
    }
    let mut tensors: Vec<_> = document.tensors().iter().collect();
    tensors.sort_by(|left, right| left.name.cmp(&right.name));
    for tensor in tensors {
        text(tensor.name.as_bytes());
        text(&(tensor.dimensions.len() as u64).to_le_bytes());
        for dimension in &tensor.dimensions {
            text(&dimension.to_le_bytes());
        }
        text(&tensor.quantization.ggml_type().to_le_bytes());
    }
    hash.finalize().into()
}

/// **The digest of a file's vocabulary** (ADR-0070, a drafter's match): its tokens and merges as the file stores them,
/// each length-prefixed. Two files whose digests agree number every text alike, so a drafter trained for one proposes
/// the other's token ids.
#[must_use]
pub fn vocabulary_digest(document: &dyn GgufMetadata) -> [u8; 32] {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    for key in ["tokenizer.ggml.tokens", "tokenizer.ggml.merges"] {
        let items: &[Box<[u8]>] = match document.array(key) {
            Some(MetadataArray::String(items)) => items,
            _ => &[],
        };
        hash.update((key.len() as u64).to_le_bytes());
        hash.update(key.as_bytes());
        hash.update((items.len() as u64).to_le_bytes());
        for item in items {
            hash.update((item.len() as u64).to_le_bytes());
            hash.update(item);
        }
    }
    hash.finalize().into()
}

/// **Recognises a model from the file's own metadata** (ADR-0070).
///
/// # Errors
///
/// The first thing that does not fit the family the file names, by name.
pub fn recognise(document: &dyn GgufMetadata) -> Result<RecognisedModel, RecognitionError> {
    let family = family_of(document)?;
    if family == ModelFamily::NemoChonkNano {
        rotary_scaling(document, family)?;
        crate::validate_nemochonk_directory("target", &[document]).map_err(|reason| {
            RecognitionError::Key {
                key: family.architecture().to_owned(),
                reason,
            }
        })?;
        let shape = tenta_core_types::ModelShape::nemochonk_nano();
        let mut tensors = Vec::with_capacity(document.tensors().len());
        for (index, tensor) in document.tensors().iter().enumerate() {
            let (layer, rule) = crate::nemochonk::target_rule(&tensor.name).ok_or_else(|| {
                RecognitionError::MissingTensor {
                    name: tensor.name.clone(),
                }
            })?;
            tensors.push(RecognisedTensor {
                index,
                layer,
                rule,
                part: TensorPart::Whole,
                quantization: tensor.quantization,
            });
        }
        return Ok(RecognisedModel {
            family,
            blocks: shape.layers,
            decoder_layers: shape.layers,
            hidden: shape.hidden,
            vocabulary: shape.vocabulary,
            tensors,
            lineage: Lineage::read(document),
            suppressed: suppressed_tokens(document, shape.vocabulary)?,
        });
    }
    if family == ModelFamily::Qwen4Exp {
        return recognise_qwen4exp(document);
    }
    rotary_scaling(document, family)?;
    refuse_foreign_geometry(document, family)?;
    let geometry = if family.has_sliding_layers() {
        gemma_geometry(document, family)?
    } else {
        let shape = read_shape(document, family)?;
        if family.has_rotary() {
            positive(document, &family.key("rope.freq_base"))?;
        } else if document.metadata(&family.key("rope.freq_base")).is_some() {
            return Err(key_error(
                &family.key("rope.freq_base"),
                "a family with learned positions declares no rotary base",
            ));
        }
        positive(document, &family.key(family.epsilon_suffix()))?;
        let geometry = plain_geometry(document, family, &shape)?;
        if family == ModelFamily::MuseGlimmerText {
            muse_glimmer_keys(document, geometry.blocks.len())?;
        }
        geometry
    };
    bounded("the vocabulary", geometry.vocabulary)?;
    let rules = tensor_rules(family);
    let tensors = document.tensors();
    let mut seen = std::collections::BTreeSet::new();
    let mut recognised = Vec::with_capacity(tensors.len());
    for (index, tensor) in tensors.iter().enumerate() {
        if !seen.insert(tensor.name.as_str()) {
            return Err(RecognitionError::DuplicateTensor {
                name: tensor.name.clone(),
            });
        }
        let (layer, suffix) = split_name(&tensor.name)?;
        let block = match layer {
            Some(layer) => Some(geometry.blocks.get(layer).ok_or_else(|| {
                RecognitionError::MisplacedTensor {
                    name: tensor.name.clone(),
                    reason: format!("the file declares {} blocks", geometry.blocks.len()),
                }
            })?),
            None => None,
        };
        let find = |name: &str| {
            rules
                .iter()
                .find(|rule| rule.name == name && (rule.place.is_global() == block.is_none()))
        };
        let (matched, part) = match find(suffix) {
            Some(rule) => (rule, TensorPart::Whole),
            None => match companion_of(suffix) {
                Some((matrix, part)) => match find(&matrix) {
                    Some(rule) if rule.storage == Storage::Matrix => (rule, part),
                    _ => {
                        return Err(RecognitionError::UnexpectedTensor {
                            name: tensor.name.clone(),
                            family,
                        });
                    }
                },
                None => {
                    return Err(RecognitionError::UnexpectedTensor {
                        name: tensor.name.clone(),
                        family,
                    });
                }
            },
        };
        if let Some(block) = block
            && !place_holds(matched.place, block)
        {
            return Err(RecognitionError::MisplacedTensor {
                name: tensor.name.clone(),
                reason: format!(
                    "block {} holds no {}",
                    layer.unwrap_or_default(),
                    matched.name
                ),
            });
        }
        let expected = matched
            .dims
            .iter()
            .map(|dim| geometry.dim(*dim, block))
            .collect::<Option<Vec<u64>>>()
            .ok_or_else(|| RecognitionError::MisplacedTensor {
                name: tensor.name.clone(),
                reason: "the file's geometry gives it no dimensions".to_owned(),
            })?;
        let fits = match part {
            TensorPart::Whole => match matched.storage {
                Storage::Vector => {
                    if !matches!(
                        tensor.quantization,
                        QuantizationType::F32 | QuantizationType::Bf16
                    ) {
                        return Err(RecognitionError::TensorType {
                            name: tensor.name.clone(),
                            expected: "F32 or BF16",
                            found: tensor.quantization,
                        });
                    }
                    expected == tensor.dimensions
                }
                Storage::Scalar => {
                    if tensor.quantization != QuantizationType::F32 {
                        return Err(RecognitionError::TensorType {
                            name: tensor.name.clone(),
                            expected: "F32",
                            found: tensor.quantization,
                        });
                    }
                    expected == tensor.dimensions
                }
                Storage::Matrix => stored_as(&expected, &tensor.dimensions, tensor.quantization),
            },
            part => companion_fits(part, &expected, &tensor.dimensions, tensor.quantization),
        };
        if !fits {
            return Err(RecognitionError::Dimensions {
                name: tensor.name.clone(),
                expected,
                found: tensor.dimensions.clone(),
            });
        }
        recognised.push(RecognisedTensor {
            index,
            layer,
            rule: matched.name,
            part,
            quantization: tensor.quantization,
        });
    }
    // every companion beside the matrix encoding it belongs to, and every packed matrix beside its companions
    for tensor in &recognised {
        let matrix = recognised.iter().find(|other| {
            other.part == TensorPart::Whole
                && other.layer == tensor.layer
                && other.rule == tensor.rule
        });
        let name = |rule: &str| match tensor.layer {
            Some(layer) => format!("blk.{layer}.{rule}"),
            None => rule.to_owned(),
        };
        if let Some(needs) = companion_needs(tensor.part)
            && matrix.is_none_or(|matrix| matrix.quantization != needs)
        {
            return Err(RecognitionError::TensorType {
                name: name(tensor.rule),
                expected: match needs {
                    QuantizationType::I32 => "I32 (MLX code words) beside its scales and biases",
                    QuantizationType::I8 => "I8 (FP8 codes) beside its channel scale",
                    _ => "NVFP4 beside its tensor scales",
                },
                found: matrix.map_or(QuantizationType::F32, |matrix| matrix.quantization),
            });
        }
        let has = |part: TensorPart| {
            recognised.iter().any(|other| {
                other.part == part && other.layer == tensor.layer && other.rule == tensor.rule
            })
        };
        // an activation scale belongs to a tensor scale's recipe (the W4A4 export writes the two together)
        if tensor.part == TensorPart::InputScale && !has(TensorPart::TensorScale) {
            let module = tensor.rule.strip_suffix(".weight").unwrap_or(tensor.rule);
            return Err(RecognitionError::MissingTensor {
                name: name(&format!("{module}.scale")),
            });
        }
        if tensor.part == TensorPart::Whole {
            let needed: &[(TensorPart, &str)] = match tensor.quantization {
                QuantizationType::I32 => &[
                    (TensorPart::MlxScales, "scales"),
                    (TensorPart::MlxBiases, "biases"),
                ],
                QuantizationType::I8 => &[(TensorPart::ChannelScale, "weight_scale")],
                // an NVFP4 block carries its own block scales; the tensor scale is a multiplier a file may omit
                // (one), as the published Qwen 3.6 NVFP4 file does for every matrix but its converted `ffn_up`s
                _ => &[],
            };
            for (part, word) in needed {
                if !has(*part) {
                    let module = tensor.rule.strip_suffix(".weight").unwrap_or(tensor.rule);
                    return Err(RecognitionError::MissingTensor {
                        name: name(&format!("{module}.{word}")),
                    });
                }
            }
        }
    }
    // a pair's tensors together in a block, or neither
    for tensor in recognised
        .iter()
        .filter(|tensor| tensor.part == TensorPart::Whole)
    {
        for &(one, other) in PAIRED_RULES {
            let partner = if tensor.rule == one {
                other
            } else if tensor.rule == other {
                one
            } else {
                continue;
            };
            let paired = recognised.iter().any(|candidate| {
                candidate.part == TensorPart::Whole
                    && candidate.layer == tensor.layer
                    && candidate.rule == partner
            });
            if !paired {
                return Err(RecognitionError::MissingTensor {
                    name: match tensor.layer {
                        Some(layer) => format!("blk.{layer}.{partner}"),
                        None => partner.to_owned(),
                    },
                });
            }
        }
    }
    // every required tensor present
    for rule in rules.iter().filter(|rule| rule.required) {
        let present = |layer: Option<usize>| {
            recognised.iter().any(|tensor| {
                tensor.part == TensorPart::Whole
                    && tensor.layer == layer
                    && tensor.rule == rule.name
            })
        };
        if rule.place.is_global() {
            let holds = rule.place == BlockPlace::Global || geometry.per_layer_input > 0;
            if holds && !present(None) {
                return Err(RecognitionError::MissingTensor {
                    name: rule.name.to_owned(),
                });
            }
            continue;
        }
        for (layer, block) in geometry.blocks.iter().enumerate() {
            if place_holds(rule.place, block) && !present(Some(layer)) {
                return Err(RecognitionError::MissingTensor {
                    name: format!("blk.{layer}.{}", rule.name),
                });
            }
        }
    }
    if rules
        .iter()
        .any(|rule| rule.dims.contains(&GeometryTerm::ProjectorWidth))
        && recognised
            .iter()
            .any(|tensor| tensor.rule.starts_with("projector."))
        && !(recognised
            .iter()
            .any(|tensor| tensor.rule == "projector.0.weight")
            && recognised
                .iter()
                .any(|tensor| tensor.rule == "projector.2.weight"))
    {
        return Err(RecognitionError::MissingTensor {
            name: "projector.0.weight and projector.2.weight".to_owned(),
        });
    }
    Ok(RecognisedModel {
        family,
        blocks: geometry.blocks.len(),
        decoder_layers: geometry.decoder_layers,
        hidden: geometry.hidden,
        vocabulary: geometry.vocabulary,
        tensors: recognised,
        lineage: Lineage::read(document),
        suppressed: suppressed_tokens(document, geometry.vocabulary)?,
    })
}

/// **A `qwen4exp` file is recognised by its own reader** (`read_qwen4exp`: llama.cpp's grammar at the file's shape, the
/// table's hash from its own buffers), each tensor's rule its role's name; its refusals keep their names.
fn recognise_qwen4exp(document: &dyn GgufMetadata) -> Result<RecognisedModel, RecognitionError> {
    use crate::qwen4exp::Qwen4ExpGgufError;
    let model = crate::qwen4exp::read_qwen4exp(document).map_err(|error| match error {
        Qwen4ExpGgufError::Architecture(name) => RecognitionError::UnsupportedArchitecture { name },
        Qwen4ExpGgufError::Key { key, reason } => RecognitionError::Key { key, reason },
        Qwen4ExpGgufError::Inconsistent(what) => RecognitionError::Key {
            key: crate::qwen4exp::QWEN4EXP_ARCHITECTURE.to_owned(),
            reason: format!("the file declares {what}"),
        },
        Qwen4ExpGgufError::Tensor { name, reason } => {
            RecognitionError::MisplacedTensor { name, reason }
        }
        Qwen4ExpGgufError::Missing(name) => RecognitionError::MissingTensor { name },
    })?;
    if !model.has_decoder {
        return Err(RecognitionError::Key {
            key: "qwen4exp.nextn_predict_layers".to_owned(),
            reason:
                "the file carries prediction blocks alone (a sidecar), never a model of its own"
                    .to_owned(),
        });
    }
    let shape = &model.shape;
    let draft_layers = shape.stream.map_or(0, |stream| stream.draft_layers);
    let vocabulary = bounded("the vocabulary", shape.vocabulary)?;
    let tensors = model
        .tensors
        .iter()
        .map(|tensor| RecognisedTensor {
            index: tensor.index,
            layer: tensor.block,
            rule: tensor.role.name(),
            part: TensorPart::Whole,
            quantization: tensor.quantization,
        })
        .collect();
    Ok(RecognisedModel {
        family: ModelFamily::Qwen4Exp,
        blocks: shape.layers + draft_layers,
        decoder_layers: shape.layers,
        hidden: shape.hidden,
        vocabulary,
        tensors,
        lineage: Lineage::read(document),
        suppressed: suppressed_tokens(document, vocabulary)?,
    })
}

#[cfg(test)]
#[path = "recognise_tests.rs"]
mod tests;
