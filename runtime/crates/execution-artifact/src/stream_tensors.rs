// =============================================================================
// File: stream_tensors.rs
// Description: The tensors a routed-stream engine reads from a member kept as stored (profile `qwen4-exp` version 3,
//              ADR-0068 amendments of 2026-12-08 and 2026-12-09): a llama.cpp `qwen4exp` GGUF or an MLX release, every
//              layer's gated residual reads, its Gated DeltaNet or QSA mixer, its routed feed-forward with the shared
//              expert, the n-gram layer, the final mixer, the head and the embedding, each by the reader's name with the
//              encodings an engine may read it in, the dimensions the shape gives it and the convention its values
//              follow; a pair of matrices merged or split as the file stores it. One list for every backend: a backend
//              maps each tensor into its own buffers and refuses by name what it does not compute.
// Example: let tensors = StreamTensors::of_sources(&shape, form, &metadata.sources)?; tensors.admit(&metadata.sources)?;
// =============================================================================

//! **Written once, read by every backend** (the coordinator's rule of 2026-12-08: a mechanism of this model is shared,
//! a backend keeps its kernels). The names and dimensions are the family's tensor grammar (`read_qwen4exp`'s, llama.cpp's
//! names for a GGUF and for a release alike) at the shape's widths. Dimensions are GGUF order: `k` the contraction
//! (columns), `n` the rows, `outer` the experts (one for a matrix or a vector).
//!
//! **The encodings follow the form** ([`StreamForm`]): a llama.cpp file's tensors are in the encodings the published
//! files store each in (`Q8_0`, `BF16`, `F32`, `Q4_K`; where a file may store a residual product in either of two, both
//! are admitted); a release's matrices are `BF16`, `F16` or MLX affine and its vectors `F32`, `BF16`, `F16` or MLX affine,
//! each the one the release chose. An affine matrix is its code words (dimensions `[k · bits / 32, n, outer]`) with its
//! `.scales` and `.biases` ([`StreamTensor::affine`]); its logical dimensions are the role's.
//!
//! **A pair of matrices that read one input** ([`StreamPair`]) is one record or two, as the file stores it: the gated
//! residual's `down` and `inject`, the Gated DeltaNet's `qkv` and `gate` (`z`), its `beta` and `alpha`, the indexer's
//! query and key. llama.cpp's converter merges the first three and splits the fourth; a release keeps the checkpoint's
//! (the first three split, the indexer joined). The routed experts' `gate` and `up` are [`StreamGateUp`].
//!
//! **What a kernel reads** of a vector is llama.cpp's convention: a load turns a release's stored value into it
//! ([`StreamConvention::read_under`]): a zero-centred norm's gain `w` into `1 + w`, `A_log` into `−exp(A_log)`.

use tenta_core_types::ModelShape;

use super::{
    ExecutionArtifactResult, ResidentMetadataSource, STREAM_GGUF_BF16, STREAM_GGUF_F16,
    STREAM_GGUF_F32, STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0, STREAM_MLX_AFFINE, StreamForm,
};

fn refused(what: String) -> crate::ExecutionArtifactRefusal {
    crate::ExecutionArtifactRefusal::Invalid { message: what }
}

/// `Q8_0` alone (a llama.cpp file).
const LLAMA_Q8: &[u32] = &[STREAM_GGUF_Q8_0];
/// `BF16` alone (a llama.cpp file).
const LLAMA_BF16: &[u32] = &[STREAM_GGUF_BF16];
/// `F32` alone (a llama.cpp file's vectors).
const LLAMA_F32: &[u32] = &[STREAM_GGUF_F32];
/// `Q4_K` alone (a llama.cpp file's experts).
const LLAMA_Q4_K: &[u32] = &[STREAM_GGUF_Q4_K];
/// A gated residual's product in a llama.cpp file: `Q8_0` or `BF16`, as the file chose.
const LLAMA_Q8_OR_BF16: &[u32] = &[STREAM_GGUF_Q8_0, STREAM_GGUF_BF16];
/// A release's matrix: `BF16`, `F16` or MLX affine, as the release chose.
const CHECKPOINT_MATRIX: &[u32] = &[STREAM_GGUF_BF16, STREAM_GGUF_F16, STREAM_MLX_AFFINE];
/// A release's vector: `F32`, `BF16`, `F16` or MLX affine (the shared expert's gate a one-row affine matrix).
const CHECKPOINT_VECTOR: &[u32] = &[
    STREAM_GGUF_F32,
    STREAM_GGUF_BF16,
    STREAM_GGUF_F16,
    STREAM_MLX_AFFINE,
];

/// **What a vector's stored values are to a kernel** (ADR-0068 amendment of 2026-12-09, decision 4): the kernels read
/// llama.cpp's convention, the reference code's arithmetic (`tenta-reference`'s `qwen4_exp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamConvention {
    /// The stored value in every form: the Gated DeltaNet's gated output norm (`ssm_norm`, `weight · norm(x) · σ(z)`),
    /// its convolution, its time-step bias, a router, the shared expert's gate, the n-gram convolution.
    Plain,
    /// **A zero-centred RMS norm's gain** (`x · rms⁻¹(x) · (1 + w)`): llama.cpp's converter stores `1 + w`, a release `w`.
    /// The gated residual's three norms (attention, feed-forward, the final mixer's), the QSA `q_norm` and `k_norm`, the
    /// indexer's two, the n-gram layer's three.
    ZeroCentred,
    /// **The Gated DeltaNet's decay** `ssm_a`: llama.cpp's converter stores `−exp(A_log)`, a release `A_log`.
    LogDecay,
}

impl StreamConvention {
    /// **What a load does to a stored value of this convention under `form`** so a kernel reads llama.cpp's.
    #[must_use]
    pub const fn read_under(self, form: StreamForm) -> StreamVectorRead {
        match (self, form) {
            (Self::ZeroCentred, StreamForm::Checkpoint) => StreamVectorRead::PlusOne,
            (Self::LogDecay, StreamForm::Checkpoint) => StreamVectorRead::NegatedExp,
            _ => StreamVectorRead::AsStored,
        }
    }
}

/// **What a load writes for a stored vector value** ([`StreamConvention::read_under`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StreamVectorRead {
    /// The value as stored (widened to `f32` exactly).
    AsStored,
    /// `1 + w` in `f32`, as the reference code's `(1.0 + weight)`.
    PlusOne,
    /// `−exp(A_log)` in `f64`, rounded to `f32` once (as `convert_hybrid` writes `ssm_a`).
    NegatedExp,
}

impl StreamVectorRead {
    /// The value a kernel reads for the stored (widened) `value`.
    #[must_use]
    pub fn apply(self, value: f32) -> f32 {
        match self {
            Self::AsStored => value,
            Self::PlusOne => 1.0 + value,
            Self::NegatedExp => (-f64::from(value).exp()) as f32,
        }
    }
}

/// **The figures of a routed-stream shape** a backend's cut and pass are sized by.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamFigures {
    pub hidden: u64,
    pub layers: usize,
    pub vocabulary: u64,
    pub branches: u64,
    pub rank: u64,
    pub query_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    /// Gated DeltaNet: the state (head) width, the key heads, the value heads and the convolution's taps.
    pub state: u64,
    pub key_heads: u64,
    pub value_heads: u64,
    pub conv_kernel: u64,
    pub interval: usize,
    pub experts: u64,
    pub top_k: u64,
    pub expert_width: u64,
    pub shared_width: u64,
    pub table_layer: usize,
    pub table_heads: u64,
    pub table_width: u64,
    pub table_conv_kernel: u64,
    pub table_conv_dilation: u64,
    pub index_heads: u64,
    pub index_width: u64,
    pub index_budget: u64,
    pub index_block: u64,
}

impl StreamFigures {
    /// **The figures of `shape`**, or the refusal of a shape without its recurrence, stream or routed block.
    ///
    /// # Errors
    /// A shape that is not a routed-stream shape.
    pub fn of(shape: &ModelShape) -> ExecutionArtifactResult<Self> {
        let recurrence = shape
            .recurrence
            .as_ref()
            .ok_or_else(|| refused("a routed-stream shape names its recurrence".to_owned()))?;
        let stream = shape
            .stream
            .as_ref()
            .ok_or_else(|| refused("a routed-stream shape names its stream block".to_owned()))?;
        let moe = shape
            .moe
            .as_ref()
            .ok_or_else(|| refused("a routed-stream shape names its routed block".to_owned()))?;
        if recurrence.full_attention_interval == 0 || stream.index_kv_heads != 1 {
            return Err(refused(
                "a routed-stream shape has an attention interval and one indexer key head"
                    .to_owned(),
            ));
        }
        let wide = |value: usize| value as u64;
        Ok(Self {
            hidden: wide(shape.hidden),
            layers: shape.layers,
            vocabulary: wide(shape.vocabulary),
            branches: wide(stream.branches),
            rank: wide(stream.branch_rank),
            query_heads: wide(shape.query_heads),
            kv_heads: wide(shape.kv_heads),
            head_dim: wide(shape.head_dim),
            state: wide(recurrence.state),
            key_heads: wide(recurrence.key_heads),
            value_heads: wide(recurrence.value_heads),
            conv_kernel: wide(recurrence.conv_kernel),
            interval: recurrence.full_attention_interval,
            experts: wide(moe.expert_count),
            top_k: wide(moe.top_k),
            expert_width: wide(moe.expert_width),
            shared_width: wide(moe.shared_width),
            table_layer: stream.table_layer,
            table_heads: wide(stream.table_heads),
            table_width: wide(stream.table_width),
            table_conv_kernel: wide(stream.table_conv_kernel),
            table_conv_dilation: wide(stream.table_conv_dilation),
            index_heads: wide(stream.index_heads),
            index_width: wide(stream.index_head_dim),
            index_budget: wide(stream.index_budget),
            index_block: wide(stream.index_block),
        })
    }

    /// Whether layer `layer` is a QSA layer (the last of each run of `interval`).
    #[must_use]
    pub const fn is_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.interval)
    }

    /// The QSA layers.
    #[must_use]
    pub const fn attention_layers(&self) -> usize {
        self.layers / self.interval
    }

    /// The stream's values a row: `branches` copies of the hidden width.
    #[must_use]
    pub const fn stream_width(&self) -> u64 {
        self.branches * self.hidden
    }

    /// The Gated DeltaNet convolution's channels: the query and key heads, then the value heads.
    #[must_use]
    pub const fn channels(&self) -> u64 {
        (2 * self.key_heads + self.value_heads) * self.state
    }

    /// The Gated DeltaNet's value width (its output gate's width).
    #[must_use]
    pub const fn inner(&self) -> u64 {
        self.value_heads * self.state
    }

    /// The query projection's width (the gate's is the same).
    #[must_use]
    pub const fn query_width(&self) -> u64 {
        self.query_heads * self.head_dim
    }

    /// A key or value projection's width.
    #[must_use]
    pub const fn kv_width(&self) -> u64 {
        self.kv_heads * self.head_dim
    }

    /// The n-gram layer's input values a row: its heads' table rows concatenated.
    #[must_use]
    pub const fn table_values(&self) -> u64 {
        self.table_heads * self.table_width
    }

    /// The stream rows of a seat's n-gram convolution history.
    #[must_use]
    pub const fn history_rows(&self) -> u64 {
        (self.table_conv_kernel - 1) * self.table_conv_dilation
    }
}

/// **An MLX affine matrix as the sources hold it** ([`StreamTensor::affine`]): its setting and where its scales and
/// biases are, and their encoding (`F32`, `BF16` or `F16`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamAffine {
    pub bits: u32,
    pub group: u64,
    pub scales: usize,
    pub biases: usize,
    pub parameter: u32,
}

/// **One tensor an engine reads**: its name, the encodings it may be stored in, its dimensions and the convention its
/// values follow.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTensor {
    pub name: String,
    pub encodings: &'static [u32],
    /// The contraction (GGUF's innermost dimension): a vector's length.
    pub k: u64,
    /// The rows: one for a vector.
    pub n: u64,
    /// The experts of a stack: one otherwise.
    pub outer: u64,
    pub convention: StreamConvention,
}

/// The dimensions without their extents of one (a release's `[1, hidden]` gate, `[channels, kernel, 1]` convolution).
fn squeezed(dimensions: &[u64]) -> Vec<u64> {
    dimensions
        .iter()
        .copied()
        .filter(|dimension| *dimension != 1)
        .collect()
}

/// The source named `name`, in sources sorted by their names' bytes.
fn find<'a>(
    sources: &'a [ResidentMetadataSource],
    name: &str,
) -> Option<(usize, &'a ResidentMetadataSource)> {
    sources
        .binary_search_by(|source| source.name.as_bytes().cmp(name.as_bytes()))
        .ok()
        .and_then(|at| sources.get(at).map(|source| (at, source)))
}

impl StreamTensor {
    fn matrix(name: String, encodings: &'static [u32], k: u64, n: u64) -> Self {
        Self {
            name,
            encodings,
            k,
            n,
            outer: 1,
            convention: StreamConvention::Plain,
        }
    }

    fn vector(name: String, encodings: &'static [u32], values: u64) -> Self {
        Self::matrix(name, encodings, values, 1)
    }

    fn with(mut self, convention: StreamConvention) -> Self {
        self.convention = convention;
        self
    }

    /// The values the tensor holds.
    #[must_use]
    pub const fn values(&self) -> u64 {
        self.k * self.n * self.outer
    }

    /// **The tensor's MLX affine setting** where its source is an affine matrix's code words: bits from the words a row
    /// holds over [`Self::k`], the group from the scales a row holds, the two sidecars' places and encoding; `None` for a
    /// source in another encoding.
    ///
    /// # Errors
    /// A missing source, or code words whose sidecars or widths name no MLX setting at this tensor's columns.
    pub fn affine(
        &self,
        sources: &[ResidentMetadataSource],
    ) -> ExecutionArtifactResult<Option<StreamAffine>> {
        let (_, codes) = find(sources, &self.name)
            .ok_or_else(|| refused(format!("the qwen4-exp file holds no {}", self.name)))?;
        if codes.source_encoding != STREAM_MLX_AFFINE {
            return Ok(None);
        }
        let not_whole = || {
            refused(format!(
                "{} is no MLX affine matrix of {} columns with its scales and biases",
                self.name, self.k
            ))
        };
        let base = self.name.strip_suffix(".weight").ok_or_else(not_whole)?;
        let (scales_at, scales) = find(sources, &format!("{base}.scales")).ok_or_else(not_whole)?;
        let (biases_at, biases) = find(sources, &format!("{base}.biases")).ok_or_else(not_whole)?;
        let (Some((words, rows)), Some((groups, scale_rows))) = (
            codes.source_dimensions.split_first(),
            scales.source_dimensions.split_first(),
        ) else {
            return Err(not_whole());
        };
        if self.k == 0
            || *groups == 0
            || rows != scale_rows
            || scales.source_dimensions != biases.source_dimensions
            || scales.source_encoding != biases.source_encoding
            || !(words * 32).is_multiple_of(self.k)
            || !self.k.is_multiple_of(*groups)
        {
            return Err(not_whole());
        }
        let bits = u32::try_from(words * 32 / self.k).map_err(|_| not_whole())?;
        let group = self.k / groups;
        let admitted = crate::AFFINE_BITS.contains(&bits)
            && crate::AFFINE_GROUPS.iter().any(|g| *g as u64 == group)
            && matches!(
                scales.source_encoding,
                STREAM_GGUF_F32 | STREAM_GGUF_BF16 | STREAM_GGUF_F16
            );
        if !admitted {
            return Err(not_whole());
        }
        Ok(Some(StreamAffine {
            bits,
            group,
            scales: scales_at,
            biases: biases_at,
            parameter: scales.source_encoding,
        }))
    }

    /// **The source that holds this tensor**, held to its encodings and dimensions (an affine matrix's logical ones,
    /// `[k, rows…]` of its code words' rows); a vector's values in any shape, a matrix's dimensions without their extents of one (a file may write a
    /// vector `[k]` or `[k, 1]`, a release a convolution `[1, kernel, channels]`).
    ///
    /// # Errors
    /// A missing source, an encoding outside [`Self::encodings`], other dimensions or an affine matrix that is not whole,
    /// by name.
    pub fn source<'a>(
        &self,
        sources: &'a [ResidentMetadataSource],
    ) -> ExecutionArtifactResult<&'a ResidentMetadataSource> {
        let (_, source) = find(sources, &self.name)
            .ok_or_else(|| refused(format!("the qwen4-exp file holds no {}", self.name)))?;
        if !self.encodings.contains(&source.source_encoding) {
            return Err(refused(format!(
                "{} is stored in encoding {}; an engine reads it in {:?} only",
                self.name, source.source_encoding, self.encodings
            )));
        }
        let dimensions = match self.affine(sources)? {
            Some(_) => {
                let mut logical = source.source_dimensions.clone();
                if let Some(columns) = logical.first_mut() {
                    *columns = self.k;
                }
                logical
            }
            None => source.source_dimensions.clone(),
        };
        // a vector's values in any shape (a convolution `[kernel, channels]`), a matrix's by their extents
        let vector = self.n == 1 && self.outer == 1 && dimensions.iter().product::<u64>() == self.k;
        if !vector && squeezed(&dimensions) != squeezed(&[self.k, self.n, self.outer]) {
            return Err(refused(format!(
                "{} is {dimensions:?}, not {} x {} x {}",
                self.name, self.k, self.n, self.outer
            )));
        }
        Ok(source)
    }
}

/// **Two matrices that read one input, one record or two** as the file stores them: `Merged` the one record whose rows
/// are the first's then the second's, `Split` the two.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamPair {
    Merged(StreamTensor),
    Split {
        first: StreamTensor,
        second: StreamTensor,
    },
}

impl StreamPair {
    /// The pair's records, in order.
    #[must_use]
    pub fn tensors(&self) -> Vec<&StreamTensor> {
        match self {
            Self::Merged(merged) => vec![merged],
            Self::Split { first, second } => vec![first, second],
        }
    }

    /// The merged record, `None` where the file stores the two apart.
    #[must_use]
    pub const fn merged(&self) -> Option<&StreamTensor> {
        match self {
            Self::Merged(merged) => Some(merged),
            Self::Split { .. } => None,
        }
    }

    /// **The pair of `name` (merged) or of `first` and `second`**: `rows` the first's rows and `second_rows` the
    /// second's, each `k` wide.
    fn of(
        merged: bool,
        names: [String; 3],
        encodings: &'static [u32],
        k: u64,
        rows: [u64; 2],
    ) -> Self {
        let [name, first, second] = names;
        if merged {
            Self::Merged(StreamTensor::matrix(name, encodings, k, rows[0] + rows[1]))
        } else {
            Self::Split {
                first: StreamTensor::matrix(first, encodings, k, rows[0]),
                second: StreamTensor::matrix(second, encodings, k, rows[1]),
            }
        }
    }
}

/// A gated residual read's tensors: the norm over the stream, the `down`-and-inject product and the `up` product.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamResidualTensors {
    pub norm: StreamTensor,
    /// `stream_width -> rank + branches`: `[down | inject]` merged, or `down` and `inject` apart (the final mixer's:
    /// `stream_width -> rank`, one record, no inject).
    pub down_inject: StreamPair,
    pub up: StreamTensor,
}

/// A Gated DeltaNet mixer's tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamGdnTensors {
    /// `hidden -> channels + inner`: `[q k v | z]` merged, or `qkv` and `gate` apart.
    pub qkv_gate: StreamPair,
    /// `hidden -> 2 * value_heads`: `[beta | alpha]` merged, or `beta` and `alpha` apart.
    pub beta_alpha: StreamPair,
    pub conv: StreamTensor,
    pub a: StreamTensor,
    pub dt_bias: StreamTensor,
    pub norm: StreamTensor,
    pub out: StreamTensor,
}

/// A QSA mixer's tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamQsaTensors {
    /// `hidden -> 2 * query`: each head's query, then its gate.
    pub q: StreamTensor,
    pub k: StreamTensor,
    pub v: StreamTensor,
    pub q_norm: StreamTensor,
    pub k_norm: StreamTensor,
    pub out: StreamTensor,
    /// The indexer's `hidden -> index_heads * index_width` query and `hidden -> index_width` key: joined (the
    /// checkpoint's `index_qk_proj`) or apart (llama.cpp's `q_proj` and `k_proj`).
    pub index_qk: StreamPair,
    pub index_q_norm: StreamTensor,
    pub index_k_norm: StreamTensor,
}

/// A layer's mixer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamMixerTensors {
    Gdn(Box<StreamGdnTensors>),
    Qsa(Box<StreamQsaTensors>),
}

/// The routed experts' `gate` and `up` stacks: one merged record, or two.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamGateUp {
    /// `ffn_gate_up_exps`: `hidden -> 2 * width` an expert, each expert's gate rows then its up rows.
    Merged(StreamTensor),
    /// `ffn_gate_exps` and `ffn_up_exps`: `hidden -> width` an expert each.
    Split {
        gate: StreamTensor,
        up: StreamTensor,
    },
}

/// A layer's routed feed-forward.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamRoutedTensors {
    /// `hidden -> experts`.
    pub router: StreamTensor,
    /// The shared expert's gate: `hidden` values.
    pub shared_gate: StreamTensor,
    pub gate_up: StreamGateUp,
    pub down: StreamTensor,
    /// The shared expert's `gate`, `up` and `down`.
    pub shared: [StreamTensor; 3],
}

/// One layer's tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamLayerTensors {
    pub attn: StreamResidualTensors,
    pub mixer: StreamMixerTensors,
    pub ffn: StreamResidualTensors,
    pub routed: StreamRoutedTensors,
}

/// The n-gram layer's tensors (at [`StreamFigures::table_layer`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamNgramTensors {
    /// `table_values -> stream_width`.
    pub key: StreamTensor,
    /// `table_values -> hidden`.
    pub value: StreamTensor,
    /// The depthwise convolution's taps: `table_conv_kernel x stream_width`.
    pub conv: StreamTensor,
    pub norm_key: StreamTensor,
    pub norm_query: StreamTensor,
    pub norm_conv: StreamTensor,
}

/// **Which pairs a file stores as one record** ([`StreamPair`], [`StreamGateUp`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StreamJoins {
    /// The routed experts' `ffn_gate_up_exps`.
    pub gate_up: bool,
    /// The gated residual's `hc_*_down_inject`.
    pub down_inject: bool,
    /// The Gated DeltaNet's `attn_qkv_gate`.
    pub qkv_gate: bool,
    /// The Gated DeltaNet's `ssm_beta_alpha`.
    pub beta_alpha: bool,
    /// The indexer's joined `indexer.qk_proj`.
    pub index_qk: bool,
}

impl StreamJoins {
    /// **The published llama.cpp files'**: the residual, `qkv`/`gate` and `beta`/`alpha` pairs merged, the indexer's
    /// query and key apart, the experts' `gate` and `up` as `gate_up` says.
    #[must_use]
    pub const fn llama_cpp(gate_up: bool) -> Self {
        Self {
            gate_up,
            down_inject: true,
            qkv_gate: true,
            beta_alpha: true,
            index_qk: false,
        }
    }

    /// **The pairs `sources` store as one record**: each read from the first block that holds the pair (layer 0's
    /// residual and experts, the first Gated DeltaNet and the first QSA layer of `figures`).
    #[must_use]
    pub fn of_sources(figures: &StreamFigures, sources: &[ResidentMetadataSource]) -> Self {
        let holds = |name: String| find(sources, &name).is_some();
        let recurrent = (0..figures.layers)
            .find(|layer| !figures.is_attention(*layer))
            .unwrap_or_default();
        let attention = (0..figures.layers)
            .find(|layer| figures.is_attention(*layer))
            .unwrap_or_default();
        Self {
            gate_up: holds("blk.0.ffn_gate_up_exps.weight".to_owned()),
            down_inject: holds("blk.0.hc_attn_down_inject.weight".to_owned()),
            qkv_gate: holds(format!("blk.{recurrent}.attn_qkv_gate.weight")),
            beta_alpha: holds(format!("blk.{recurrent}.ssm_beta_alpha.weight")),
            index_qk: holds(format!("blk.{attention}.indexer.qk_proj.weight")),
        }
    }
}

/// **Every tensor a routed-stream engine reads**, the n-gram table excepted (its rows come from the host, group 50).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTensors {
    pub figures: StreamFigures,
    /// The conventions the file's tensors follow.
    pub form: StreamForm,
    pub layers: Vec<StreamLayerTensors>,
    pub ngram: StreamNgramTensors,
    pub final_mix: StreamResidualTensors,
    /// `hidden -> vocabulary`.
    pub head: StreamTensor,
    /// The embedding: `vocabulary` rows of `hidden`.
    pub embedding: StreamTensor,
}

impl StreamTensors {
    /// **The tensors of a published llama.cpp file of `shape`** ([`StreamJoins::llama_cpp`]), the routed experts' gate
    /// and up stacks as `merged` says the file holds them.
    ///
    /// # Errors
    /// A shape that is not a routed-stream shape.
    pub fn of(shape: &ModelShape, merged: bool) -> ExecutionArtifactResult<Self> {
        Self::of_layout(shape, StreamForm::LlamaCpp, StreamJoins::llama_cpp(merged))
    }

    /// **The tensors of `shape` in `form`, its pairs as `joins` says**.
    ///
    /// # Errors
    /// A shape that is not a routed-stream shape.
    #[allow(clippy::too_many_lines)]
    pub fn of_layout(
        shape: &ModelShape,
        form: StreamForm,
        joins: StreamJoins,
    ) -> ExecutionArtifactResult<Self> {
        use StreamConvention::{LogDecay, ZeroCentred};
        let f = StreamFigures::of(shape)?;
        let (hidden, width, rank, branches) = (f.hidden, f.stream_width(), f.rank, f.branches);
        let llama = form == StreamForm::LlamaCpp;
        // the encodings a role's record may be in: llama.cpp's published choice, or a release's own
        let matrix = |published: &'static [u32]| if llama { published } else { CHECKPOINT_MATRIX };
        let vector_codes = if llama { LLAMA_F32 } else { CHECKPOINT_VECTOR };
        let vector = |name: String, values: u64| StreamTensor::vector(name, vector_codes, values);
        let residual = |prefix: &str, kind: &str| StreamResidualTensors {
            norm: vector(format!("{prefix}.hc_{kind}_norm.weight"), width).with(ZeroCentred),
            down_inject: StreamPair::of(
                joins.down_inject,
                [
                    format!("{prefix}.hc_{kind}_down_inject.weight"),
                    format!("{prefix}.hc_{kind}_down.weight"),
                    format!("{prefix}.hc_{kind}_inject.weight"),
                ],
                matrix(LLAMA_Q8_OR_BF16),
                width,
                [rank, branches],
            ),
            up: StreamTensor::matrix(
                format!("{prefix}.hc_{kind}_up.weight"),
                matrix(LLAMA_Q8_OR_BF16),
                rank,
                width,
            ),
        };
        let mut layers = Vec::with_capacity(f.layers);
        for layer in 0..f.layers {
            let p = format!("blk.{layer}");
            let n = |part: &str| format!("{p}.{part}");
            let mixer = if f.is_attention(layer) {
                StreamMixerTensors::Qsa(Box::new(StreamQsaTensors {
                    q: StreamTensor::matrix(
                        n("attn_q.weight"),
                        matrix(LLAMA_Q8),
                        hidden,
                        2 * f.query_width(),
                    ),
                    k: StreamTensor::matrix(
                        n("attn_k.weight"),
                        matrix(LLAMA_Q8),
                        hidden,
                        f.kv_width(),
                    ),
                    v: StreamTensor::matrix(
                        n("attn_v.weight"),
                        matrix(LLAMA_Q8),
                        hidden,
                        f.kv_width(),
                    ),
                    q_norm: vector(n("attn_q_norm.weight"), f.head_dim).with(ZeroCentred),
                    k_norm: vector(n("attn_k_norm.weight"), f.head_dim).with(ZeroCentred),
                    out: StreamTensor::matrix(
                        n("attn_output.weight"),
                        matrix(LLAMA_Q8),
                        f.query_width(),
                        hidden,
                    ),
                    index_qk: StreamPair::of(
                        joins.index_qk,
                        [
                            n("indexer.qk_proj.weight"),
                            n("indexer.q_proj.weight"),
                            n("indexer.k_proj.weight"),
                        ],
                        matrix(LLAMA_Q8_OR_BF16),
                        hidden,
                        [f.index_heads * f.index_width, f.index_width],
                    ),
                    index_q_norm: vector(n("indexer.q_norm.weight"), f.index_width)
                        .with(ZeroCentred),
                    index_k_norm: vector(n("indexer.k_norm.weight"), f.index_width)
                        .with(ZeroCentred),
                }))
            } else {
                StreamMixerTensors::Gdn(Box::new(StreamGdnTensors {
                    qkv_gate: StreamPair::of(
                        joins.qkv_gate,
                        [
                            n("attn_qkv_gate.weight"),
                            n("attn_qkv.weight"),
                            n("attn_gate.weight"),
                        ],
                        matrix(LLAMA_Q8),
                        hidden,
                        [f.channels(), f.inner()],
                    ),
                    beta_alpha: StreamPair::of(
                        joins.beta_alpha,
                        [
                            n("ssm_beta_alpha.weight"),
                            n("ssm_beta.weight"),
                            n("ssm_alpha.weight"),
                        ],
                        matrix(LLAMA_BF16),
                        hidden,
                        [f.value_heads, f.value_heads],
                    ),
                    conv: vector(n("ssm_conv1d.weight"), f.conv_kernel * f.channels()),
                    a: vector(n("ssm_a"), f.value_heads).with(LogDecay),
                    dt_bias: vector(n("ssm_dt.bias"), f.value_heads),
                    norm: vector(n("ssm_norm.weight"), f.state),
                    out: StreamTensor::matrix(
                        n("ssm_out.weight"),
                        matrix(LLAMA_Q8),
                        f.inner(),
                        hidden,
                    ),
                }))
            };
            let stack = |part: &str, rows: u64| StreamTensor {
                name: n(&format!("ffn_{part}_exps.weight")),
                encodings: matrix(LLAMA_Q4_K),
                k: hidden,
                n: rows,
                outer: f.experts,
                convention: StreamConvention::Plain,
            };
            let gate_up = if joins.gate_up {
                StreamGateUp::Merged(stack("gate_up", 2 * f.expert_width))
            } else {
                StreamGateUp::Split {
                    gate: stack("gate", f.expert_width),
                    up: stack("up", f.expert_width),
                }
            };
            layers.push(StreamLayerTensors {
                attn: residual(&p, "attn"),
                mixer,
                ffn: residual(&p, "ffn"),
                routed: StreamRoutedTensors {
                    router: StreamTensor::matrix(
                        n("ffn_gate_inp.weight"),
                        vector_codes,
                        hidden,
                        f.experts,
                    ),
                    shared_gate: vector(n("ffn_gate_inp_shexp.weight"), hidden),
                    gate_up,
                    down: StreamTensor {
                        name: n("ffn_down_exps.weight"),
                        encodings: matrix(LLAMA_Q4_K),
                        k: f.expert_width,
                        n: hidden,
                        outer: f.experts,
                        convention: StreamConvention::Plain,
                    },
                    shared: [
                        StreamTensor::matrix(
                            n("ffn_gate_shexp.weight"),
                            matrix(LLAMA_Q8),
                            hidden,
                            f.shared_width,
                        ),
                        StreamTensor::matrix(
                            n("ffn_up_shexp.weight"),
                            matrix(LLAMA_Q8),
                            hidden,
                            f.shared_width,
                        ),
                        StreamTensor::matrix(
                            n("ffn_down_shexp.weight"),
                            matrix(LLAMA_Q8),
                            f.shared_width,
                            hidden,
                        ),
                    ],
                },
            });
        }
        let t = format!("blk.{}", f.table_layer);
        let ngram = StreamNgramTensors {
            key: StreamTensor::matrix(
                format!("{t}.ple_key.weight"),
                matrix(LLAMA_Q8),
                f.table_values(),
                width,
            ),
            value: StreamTensor::matrix(
                format!("{t}.ple_value.weight"),
                matrix(LLAMA_Q8),
                f.table_values(),
                hidden,
            ),
            conv: StreamTensor::matrix(
                format!("{t}.ple_conv1d.weight"),
                matrix(LLAMA_BF16),
                f.table_conv_kernel,
                width,
            ),
            norm_key: vector(format!("{t}.ple_norm_key.weight"), width).with(ZeroCentred),
            norm_query: vector(format!("{t}.ple_norm_query.weight"), width).with(ZeroCentred),
            norm_conv: vector(format!("{t}.ple_norm_conv.weight"), width).with(ZeroCentred),
        };
        let final_mix = StreamResidualTensors {
            norm: vector("output_hc_norm.weight".to_owned(), width).with(ZeroCentred),
            down_inject: StreamPair::Merged(StreamTensor::matrix(
                "output_hc_down.weight".to_owned(),
                matrix(LLAMA_Q8_OR_BF16),
                width,
                rank,
            )),
            up: StreamTensor::matrix(
                "output_hc_up.weight".to_owned(),
                matrix(LLAMA_Q8_OR_BF16),
                rank,
                width,
            ),
        };
        Ok(Self {
            figures: f,
            form,
            layers,
            ngram,
            final_mix,
            head: StreamTensor::matrix(
                "output.weight".to_owned(),
                matrix(LLAMA_Q8),
                hidden,
                f.vocabulary,
            ),
            embedding: StreamTensor::matrix(
                "token_embd.weight".to_owned(),
                matrix(LLAMA_Q8),
                hidden,
                f.vocabulary,
            ),
        })
    }

    /// **The tensors of a file's sources in `form`**: [`Self::of_layout`] with each pair as the sources hold it
    /// ([`StreamJoins::of_sources`]).
    ///
    /// # Errors
    /// As [`Self::of_layout`].
    pub fn of_sources(
        shape: &ModelShape,
        form: StreamForm,
        sources: &[ResidentMetadataSource],
    ) -> ExecutionArtifactResult<Self> {
        let figures = StreamFigures::of(shape)?;
        Self::of_layout(shape, form, StreamJoins::of_sources(&figures, sources))
    }

    /// **Every tensor**, layer by layer and then the n-gram layer's, the final mixer's, the head and the embedding.
    pub fn all(&self) -> impl Iterator<Item = &StreamTensor> {
        fn residual(r: &StreamResidualTensors) -> Vec<&StreamTensor> {
            let mut tensors = vec![&r.norm];
            tensors.extend(r.down_inject.tensors());
            tensors.push(&r.up);
            tensors
        }
        self.layers
            .iter()
            .flat_map(move |layer| {
                let mut tensors: Vec<&StreamTensor> = residual(&layer.attn);
                match &layer.mixer {
                    StreamMixerTensors::Gdn(g) => {
                        tensors.extend(g.qkv_gate.tensors());
                        tensors.extend(g.beta_alpha.tensors());
                        tensors.extend([&g.conv, &g.a, &g.dt_bias, &g.norm, &g.out]);
                    }
                    StreamMixerTensors::Qsa(q) => {
                        tensors.extend([&q.q, &q.k, &q.v, &q.q_norm, &q.k_norm, &q.out]);
                        tensors.extend(q.index_qk.tensors());
                        tensors.extend([&q.index_q_norm, &q.index_k_norm]);
                    }
                }
                tensors.extend(residual(&layer.ffn));
                let r = &layer.routed;
                tensors.extend([&r.router, &r.shared_gate]);
                match &r.gate_up {
                    StreamGateUp::Merged(merged) => tensors.push(merged),
                    StreamGateUp::Split { gate, up } => tensors.extend([gate, up]),
                }
                tensors.push(&r.down);
                tensors.extend(r.shared.iter());
                tensors
            })
            .chain([
                &self.ngram.key,
                &self.ngram.value,
                &self.ngram.conv,
                &self.ngram.norm_key,
                &self.ngram.norm_query,
                &self.ngram.norm_conv,
            ])
            .chain(residual(&self.final_mix))
            .chain([&self.head, &self.embedding])
    }

    /// **Holds every tensor to the sources** (each present, in an admitted encoding, of its dimensions, an affine matrix
    /// whole), so a load is refused by name before any weight is placed.
    ///
    /// # Errors
    /// The first tensor [`StreamTensor::source`] refuses.
    pub fn admit(&self, sources: &[ResidentMetadataSource]) -> ExecutionArtifactResult<()> {
        self.all()
            .try_for_each(|tensor| tensor.source(sources).map(|_| ()))
    }
}
