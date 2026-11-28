// =============================================================================
// File: embeddinggemma2.rs
// Description: A whole-model CPU reference for EmbeddingGemma 2's text embedder (a Gemma 4 family encoder) read from the official safetensors directory, an MLX repository or a `gemma-embedding2` GGUF file: the pooled, projected and L2-normalized 768-wide sentence embedding of a token list, in f32 storage with f64 reductions, with no device involved.
// Example: let model = EmbeddingGemma2::from_safetensors(&ReferenceSafetensors::open(dir)?)?; let embedding = model.embed(&tokens)?;
// =============================================================================

//! **What this is the reference for.** TF-P02-089 serves `google/embeddinggemma-2`'s text model in
//! every format it is published in. This module computes, once and slowly, the embedding the
//! published model defines for one token list, from the official `model.safetensors` (whose vision
//! and audio towers it never reads) and `config.json`; every format and backend is held to it.
//!
//! **The model, as the published code defines it** (`EmbeddingGemma2TextModel` in
//! `huggingface/transformers` `92cd495f`, `modeling_embedding_gemma2.py`; sentence-transformers
//! v6.1.0 `Pooling` and `Normalize`):
//!
//! - `e = embed_tokens[token] · √hidden`;
//! - **per-layer input, projection-only**: `P = rms(W_ple · e · hidden^−½)` taken as `layers` slices
//!   of `hidden_size_per_layer_input`, each normalized with the one shared `per_layer_projection_norm`;
//! - per layer `l`: `x = rms(h)·input_norm`; `q = Wq x`, `k = Wk x`, `v = Wv x`; every query head and
//!   key head is RMS-normalized with its weight (`q_norm`, `k_norm`) and every value head without one;
//!   q and k turn by the rotate-half rotary of the layer's kind — `θ^(−2i/d)` over the kind's own head
//!   width; attention is **bidirectional**, its scores are **not scaled** (scale 1.0), and a sliding
//!   layer reads only positions within `sliding_window` of the query, inclusive (a radius);
//!   `h += rms(Wo attention)·post_attention_norm`; `h += rms(Wdown (gelu_tanh(Wgate x') ⊙ Wup x'))
//!   ·post_feedforward_norm` with `x' = rms(h)·pre_feedforward_norm`; then the per-layer block
//!   `h += rms(Wproj (gelu_tanh(Wgate_ple h) ⊙ P[l]))·post_per_layer_input_norm`, on the un-normed
//!   stream; finally `h *= layer_scalar`;
//! - every position: `y = W_out · (rms(h)·norm)` — the 512 → 768 projection, per token, no bias;
//! - the sentence embedding: the mean of `y` over every position (the prompt, `<bos>` and `<eos>`
//!   included), L2-normalized.
//!
//! Every norm is `x · (mean(x²) + ε)^−½ · w` with the weight **as stored** (not `1 + w`). The layer
//! kinds, head widths, key-value counts and rotary bases are read from `layer_types`,
//! `per_layer_config` and `rope_parameters`; nothing is assumed from a family default.
//!
//! **One choice the published code leaves to the dtype.** The code multiplies the embedding by
//! `√hidden` cast to the weights' dtype: 22.627417 when the model runs in float32 and 22.625 when it
//! runs in BF16. This reference is the full-precision one and uses `√hidden`.
//!
//! **Independent by construction (ADR-0002).** It reads through this crate's own safetensors and
//! GGUF readers, reduces every dot product, norm, softmax and mean in `f64`, and shares nothing
//! with a backend.
//!
//! **Every format's own weights (TF-P02-089 slice 0).** The quality rule judges a served cell
//! against this reference run on the very weights the cell serves, so the same forward reads three
//! sources: the official safetensors (BF16, widened exactly); an `mlx-community` repository, whose
//! affine weights the safetensors reader dequantizes ([`crate::mlx`]) under the same published
//! names; and a `gemma-embedding2` GGUF file, whose F32, F16, BF16 and `Q8_0` tensors the GGUF
//! reader decodes exactly ([`crate::gguf::ReferenceQuantization::decode_row`]) under ggml's names
//! ([`gguf_name`]). [`EmbeddingGemma2::round_weights_q8_0_keeping`] rounds chosen matrices through
//! `Q8_0` as a converter would, and [`EmbeddingGemma2::embed_with_ranges`] reports the largest
//! magnitude each half-precision operand reaches.

use std::ops::Range;

use crate::ReferenceError;
use crate::gguf::{ReferenceGguf, ReferenceQuantization, ReferenceValue};
use crate::llama::rotate;
use crate::qwen3::{Matrix, Qwen3Error, add_in_place, dot, project, rms_in_place, rms_rows};
use crate::safetensors::{Json, ReferenceSafetensors};
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder,
    decode_block, standard_alias,
};

/// The `model_type` of the published composite model.
pub const EMBEDDING_GEMMA2_MODEL_TYPE: &str = "embedding_gemma2";

/// The architecture a GGUF file of this model declares (`general.architecture`).
pub const GEMMA_EMBEDDING2_ARCHITECTURE: &str = "gemma-embedding2";

/// The prefix of the text model's tensors in the composite model's file.
const TEXT_PREFIX: &str = "language_model.";

/// **Every per-layer tensor under its two names**: the published one under `layers.<l>.` (the
/// official safetensors and the MLX repositories, after `language_model.`) and ggml's under
/// `blk.<l>.`, as `convert_hf_to_gguf.py` wrote the `ggml-org` files (their `convert.log`).
const LAYER_NAMES: [(&str, &str); 17] = [
    ("input_layernorm.weight", "attn_norm.weight"),
    (
        "post_attention_layernorm.weight",
        "post_attention_norm.weight",
    ),
    ("pre_feedforward_layernorm.weight", "ffn_norm.weight"),
    ("post_feedforward_layernorm.weight", "post_ffw_norm.weight"),
    ("self_attn.q_proj.weight", "attn_q.weight"),
    ("self_attn.k_proj.weight", "attn_k.weight"),
    ("self_attn.v_proj.weight", "attn_v.weight"),
    ("self_attn.o_proj.weight", "attn_output.weight"),
    ("self_attn.q_norm.weight", "attn_q_norm.weight"),
    ("self_attn.k_norm.weight", "attn_k_norm.weight"),
    ("mlp.gate_proj.weight", "ffn_gate.weight"),
    ("mlp.up_proj.weight", "ffn_up.weight"),
    ("mlp.down_proj.weight", "ffn_down.weight"),
    ("ple_block.per_layer_input_gate.weight", "inp_gate.weight"),
    ("ple_block.per_layer_projection.weight", "proj.weight"),
    (
        "ple_block.post_per_layer_input_norm.weight",
        "post_norm.weight",
    ),
    ("layer_scalar", "layer_output_scale.weight"),
];

/// **Every global tensor under its two names.** `output.weight` is the 512 → 768 projection, not a
/// vocabulary head.
const GLOBAL_NAMES: [(&str, &str); 5] = [
    ("embed_tokens.weight", "token_embd.weight"),
    (
        "ple.per_layer_model_projection.weight",
        "per_layer_model_proj.weight",
    ),
    (
        "ple.per_layer_projection_norm.weight",
        "per_layer_proj_norm.weight",
    ),
    ("norm.weight", "output_norm.weight"),
    ("embedding_projection.weight", "output.weight"),
];

/// **The GGUF name of a published text tensor** (without `language_model.`), or `None` for a name
/// the text model does not have.
#[must_use]
pub fn gguf_name(published: &str) -> Option<String> {
    if let Some(rest) = published.strip_prefix("layers.") {
        let (layer, part) = rest.split_once('.')?;
        layer.parse::<usize>().ok()?;
        let (_, gguf) = LAYER_NAMES.iter().find(|(name, _)| *name == part)?;
        return Some(format!("blk.{layer}.{gguf}"));
    }
    GLOBAL_NAMES
        .iter()
        .find(|(name, _)| *name == published)
        .map(|(_, gguf)| (*gguf).to_owned())
}

/// **The matrix roles [`EmbeddingGemma2::round_weights_q8_0_keeping`] names**, by the published
/// tensor each stands for: the seven per-layer matrices of attention and feed-forward, the two of
/// the per-layer block, the embedding, the global per-layer projection and the 512 → 768
/// projection.
pub const Q8_0_ROLES: [&str; 12] = [
    "query",
    "key",
    "value",
    "output",
    "gate",
    "up",
    "down",
    "per_layer_input_gate",
    "per_layer_projection",
    "embedding",
    "per_layer_model_projection",
    "embedding_projection",
];

/// GGUF metadata keys of a `gemma-embedding2` file that declare arithmetic this reference does not
/// compute; a file that carries one is refused rather than run without it.
const REFUSED_GGUF_KEYS: [&str; 5] = [
    "attention.scale",
    "attn_logit_softcapping",
    "final_logit_softcapping",
    "activation_sparsity_scale",
    "rope.scaling.type",
];

/// **One layer's attention**, as `layer_types`, `per_layer_config` and `rope_parameters` declare it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerAttention {
    /// A `sliding_attention` layer (reads within the window radius) or a `full_attention` one.
    pub sliding: bool,
    pub head_dim: usize,
    pub kv_heads: usize,
    /// The rotary base `θ` of the layer's kind.
    pub rope_base: f64,
}

impl LayerAttention {
    /// **The rotary frequencies of one head**, `θ^(−2i/d)` for `i < d/2`, with this layer kind's
    /// base and head width.
    #[must_use]
    pub fn inverse_frequencies(&self) -> Vec<f64> {
        (0..self.head_dim / 2)
            .map(|index| {
                self.rope_base
                    .powf(-2.0 * index as f64 / self.head_dim as f64)
            })
            .collect()
    }
}

/// Every width the reference reads, from `config.json`'s `text_config` and the tensors.
#[derive(Clone, Debug, PartialEq)]
pub struct EmbeddingGemma2Shape {
    pub hidden: usize,
    pub feed_forward: usize,
    pub query_heads: usize,
    pub vocabulary: usize,
    /// `hidden_size_per_layer_input`: the width of each layer's slice of the per-layer input.
    pub per_layer_input: usize,
    /// `embedding_dim`: the width of the projected token embeddings and of the sentence embedding.
    pub output: usize,
    /// `sliding_window`: the inclusive radius a sliding layer reads around each position.
    pub window: usize,
    pub epsilon: f32,
    /// One entry per layer, in order.
    pub attention: Vec<LayerAttention>,
}

impl EmbeddingGemma2Shape {
    /// Reads the text configuration of a published `config.json`, refusing any other model type and
    /// any declaration this reference does not compute (attention bias, another activation, a
    /// non-default rotary).
    pub fn read(config: &Json) -> Result<Self, Qwen3Error> {
        let model_type = config
            .get("model_type")
            .and_then(Json::as_text)
            .unwrap_or("");
        if model_type != EMBEDDING_GEMMA2_MODEL_TYPE {
            return Err(Qwen3Error::UnexpectedArchitecture(model_type.to_owned()));
        }
        let text = config
            .get("text_config")
            .ok_or(Qwen3Error::MissingMetadata("text_config"))?;
        let number = |key: &'static str| {
            text.get(key)
                .and_then(Json::as_usize)
                .ok_or(Qwen3Error::MissingMetadata(key))
        };
        if text.get("hidden_activation").and_then(Json::as_text) != Some("gelu_pytorch_tanh") {
            return Err(Qwen3Error::MissingMetadata(
                "hidden_activation gelu_pytorch_tanh",
            ));
        }
        if text.get("attention_bias").and_then(Json::as_bool) != Some(false) {
            return Err(Qwen3Error::MissingMetadata("attention_bias false"));
        }
        let layers = number("num_hidden_layers")?;
        let query_heads = number("num_attention_heads")?;
        let default_head_dim = number("head_dim")?;
        let default_kv_heads = number("num_key_value_heads")?;
        let Some(Json::Array(kinds)) = text.get("layer_types") else {
            return Err(Qwen3Error::MissingMetadata("layer_types"));
        };
        if kinds.len() != layers {
            return Err(Qwen3Error::InconsistentShape);
        }
        // `per_layer_config` is keyed by the layer index as text ("05"); a key that is not an index
        // of this model is refused rather than ignored.
        let mut overrides = vec![(default_head_dim, default_kv_heads); layers];
        if let Some(Json::Object(entries)) = text.get("per_layer_config") {
            for (key, entry) in entries {
                let index: usize = key
                    .parse()
                    .map_err(|_| Qwen3Error::MissingMetadata("a per_layer_config layer index"))?;
                let slot = overrides
                    .get_mut(index)
                    .ok_or(Qwen3Error::InconsistentShape)?;
                if let Some(head_dim) = entry.get("head_dim").and_then(Json::as_usize) {
                    slot.0 = head_dim;
                }
                if let Some(kv_heads) = entry.get("num_key_value_heads").and_then(Json::as_usize) {
                    slot.1 = kv_heads;
                }
            }
        }
        let mut attention = Vec::with_capacity(layers);
        for (kind, (head_dim, kv_heads)) in kinds.iter().zip(overrides) {
            let kind = kind
                .as_text()
                .ok_or(Qwen3Error::MissingMetadata("layer_types"))?;
            let sliding = match kind {
                "sliding_attention" => true,
                "full_attention" => false,
                _ => return Err(Qwen3Error::MissingMetadata("a known layer type")),
            };
            let rope = text
                .get("rope_parameters")
                .and_then(|parameters| parameters.get(kind))
                .ok_or(Qwen3Error::MissingMetadata("rope_parameters"))?;
            if rope.get("rope_type").and_then(Json::as_text) != Some("default") {
                return Err(Qwen3Error::MissingMetadata("rope_type default"));
            }
            let rope_base = rope
                .get("rope_theta")
                .and_then(Json::as_f64)
                .ok_or(Qwen3Error::MissingMetadata("rope_theta"))?;
            if head_dim == 0
                || head_dim % 2 != 0
                || kv_heads == 0
                || query_heads % kv_heads != 0
                || !(rope_base.is_finite() && rope_base > 0.0)
            {
                return Err(Qwen3Error::InconsistentShape);
            }
            attention.push(LayerAttention {
                sliding,
                head_dim,
                kv_heads,
                rope_base,
            });
        }
        let epsilon = text
            .get("rms_norm_eps")
            .and_then(Json::as_f64)
            .ok_or(Qwen3Error::MissingMetadata("rms_norm_eps"))? as f32;
        let shape = Self {
            hidden: number("hidden_size")?,
            feed_forward: number("intermediate_size")?,
            query_heads,
            vocabulary: number("vocab_size")?,
            per_layer_input: number("hidden_size_per_layer_input")?,
            output: number("embedding_dim")?,
            window: number("sliding_window")?,
            epsilon,
            attention,
        };
        if shape.hidden == 0
            || query_heads == 0
            || shape.per_layer_input == 0
            || shape.output == 0
            || !(epsilon.is_finite() && epsilon > 0.0)
        {
            return Err(Qwen3Error::InconsistentShape);
        }
        Ok(shape)
    }

    /// **Reads the shape a `gemma-embedding2` GGUF file declares**, refusing any other architecture
    /// and any key that declares arithmetic this reference does not compute. The file's
    /// `attention.sliding_window` is the window's full **width** (1,024), where `config.json` stores
    /// the radius (512): the radius is half of it, and an odd width is refused. A layer is sliding
    /// where `attention.sliding_window_pattern` is true; each kind's head width, rotary width and
    /// base are the `_swa` keys (sliding) or the plain ones (full), and the key-value head count is
    /// the per-layer array `attention.head_count_kv`. The rotary must cover each head whole and the
    /// value width equal the key width, as the published model computes; a causal file, a pooling
    /// other than the mean, or shared key-value layers are refused. The vocabulary is the rows of
    /// `token_embd.weight`, never of `output.weight` (the 768-row projection).
    pub fn from_gguf(model: &ReferenceGguf) -> Result<Self, Qwen3Error> {
        let architecture = model
            .metadata("general.architecture")
            .and_then(ReferenceValue::as_text)
            .unwrap_or("");
        if architecture != GEMMA_EMBEDDING2_ARCHITECTURE {
            return Err(Qwen3Error::UnexpectedArchitecture(architecture.to_owned()));
        }
        let value =
            |suffix: &str| model.metadata(&format!("{GEMMA_EMBEDDING2_ARCHITECTURE}.{suffix}"));
        for key in REFUSED_GGUF_KEYS {
            if value(key).is_some() {
                return Err(Qwen3Error::UnexpectedArchitecture(format!(
                    "{GEMMA_EMBEDDING2_ARCHITECTURE} with {key}"
                )));
            }
        }
        let unsigned = |suffix: &'static str| {
            value(suffix)
                .and_then(ReferenceValue::as_usize)
                .ok_or(Qwen3Error::MissingMetadata(suffix))
        };
        let float = |suffix: &'static str| {
            value(suffix)
                .and_then(ReferenceValue::as_f32)
                .ok_or(Qwen3Error::MissingMetadata(suffix))
        };
        let layers = unsigned("block_count")?;
        let query_heads = unsigned("attention.head_count")?;
        let full_head = unsigned("attention.key_length")?;
        let sliding_head = unsigned("attention.key_length_swa")?;
        if unsigned("attention.value_length")? != full_head
            || unsigned("attention.value_length_swa")? != sliding_head
            || unsigned("rope.dimension_count")? != full_head
            || unsigned("rope.dimension_count_swa")? != sliding_head
        {
            return Err(Qwen3Error::InconsistentShape);
        }
        if value("attention.causal").and_then(ReferenceValue::as_bool) != Some(false) {
            return Err(Qwen3Error::MissingMetadata("attention.causal false"));
        }
        if unsigned("pooling_type")? != 1 {
            return Err(Qwen3Error::MissingMetadata("pooling_type 1 (mean)"));
        }
        if value("attention.shared_kv_layers").is_some_and(|shared| shared.as_usize() != Some(0)) {
            return Err(Qwen3Error::MissingMetadata("attention.shared_kv_layers 0"));
        }
        let width = unsigned("attention.sliding_window")?;
        if width % 2 != 0 {
            return Err(Qwen3Error::InconsistentShape);
        }
        let per_layer = |suffix: &'static str| -> Result<&[ReferenceValue], Qwen3Error> {
            let values = value(suffix)
                .and_then(ReferenceValue::as_array)
                .ok_or(Qwen3Error::MissingMetadata(suffix))?;
            if values.len() != layers {
                return Err(Qwen3Error::InconsistentShape);
            }
            Ok(values)
        };
        let pattern = per_layer("attention.sliding_window_pattern")?;
        let kv_heads = per_layer("attention.head_count_kv")?;
        let (full_base, sliding_base) = (
            f64::from(float("rope.freq_base")?),
            f64::from(float("rope.freq_base_swa")?),
        );
        let mut attention = Vec::with_capacity(layers);
        for (sliding, kv_heads) in pattern.iter().zip(kv_heads) {
            let sliding = sliding.as_bool().ok_or(Qwen3Error::MissingMetadata(
                "attention.sliding_window_pattern",
            ))?;
            let kv_heads = kv_heads
                .as_usize()
                .ok_or(Qwen3Error::MissingMetadata("attention.head_count_kv"))?;
            let (head_dim, rope_base) = if sliding {
                (sliding_head, sliding_base)
            } else {
                (full_head, full_base)
            };
            if head_dim == 0
                || head_dim % 2 != 0
                || kv_heads == 0
                || query_heads % kv_heads != 0
                || !(rope_base.is_finite() && rope_base > 0.0)
            {
                return Err(Qwen3Error::InconsistentShape);
            }
            attention.push(LayerAttention {
                sliding,
                head_dim,
                kv_heads,
                rope_base,
            });
        }
        let hidden = unsigned("embedding_length")?;
        let embedding = model.tensor("token_embd.weight")?;
        if embedding.columns()? != hidden {
            return Err(Qwen3Error::InconsistentShape);
        }
        let epsilon = float("attention.layer_norm_rms_epsilon")?;
        let shape = Self {
            hidden,
            feed_forward: unsigned("feed_forward_length")?,
            query_heads,
            vocabulary: embedding.rows()?,
            per_layer_input: unsigned("embedding_length_per_layer_input")?,
            output: unsigned("embedding_length_out")?,
            window: width / 2,
            epsilon,
            attention,
        };
        if shape.hidden == 0
            || query_heads == 0
            || shape.per_layer_input == 0
            || shape.output == 0
            || !(epsilon.is_finite() && epsilon > 0.0)
        {
            return Err(Qwen3Error::InconsistentShape);
        }
        Ok(shape)
    }

    #[must_use]
    pub fn layers(&self) -> usize {
        self.attention.len()
    }
}

/// Where the forward's weights come from: a tensor named by its published name (without
/// `language_model.`), widened or decoded to `f32`, held to the shape the forward reads.
trait WeightSource {
    fn matrix(&self, published: &str, rows: usize, columns: usize) -> Result<Matrix, Qwen3Error>;
    fn vector(&self, published: &str, length: usize) -> Result<Vec<f32>, Qwen3Error>;
}

/// The official safetensors or an MLX repository: the published names under `language_model.`.
struct Safetensors<'a>(&'a ReferenceSafetensors);

impl WeightSource for Safetensors<'_> {
    fn matrix(&self, published: &str, rows: usize, columns: usize) -> Result<Matrix, Qwen3Error> {
        Ok(Matrix {
            rows,
            columns,
            values: self
                .0
                .read(&format!("{TEXT_PREFIX}{published}"), &[rows, columns])?,
        })
    }

    fn vector(&self, published: &str, length: usize) -> Result<Vec<f32>, Qwen3Error> {
        Ok(self
            .0
            .vector(&format!("{TEXT_PREFIX}{published}"), length)?)
    }
}

/// A `gemma-embedding2` GGUF file: ggml's names ([`gguf_name`]), dimensions `[columns, rows]`,
/// every tensor decoded exactly by its own format, the K-quants through the registry.
struct Gguf<'a> {
    file: &'a ReferenceGguf,
    numeric: KQuants,
}

/// **The three K-quant storages a published GGUF may hold**, decoded through the `tenta-quant`
/// registry, which owns what their values are; the layouts alone do not define them.
struct KQuants {
    registry: NumericRegistry,
    q4_k: RegisteredSemanticRef,
    q5_k: RegisteredSemanticRef,
    q6_k: RegisteredSemanticRef,
}

impl KQuants {
    fn standard() -> Result<Self, Qwen3Error> {
        let registry = NumericRegistry::with_standard_formats().map_err(ReferenceError::from)?;
        let storage = |name: &str| -> Result<RegisteredSemanticRef, ReferenceError> {
            let id = standard_alias(&registry, name)?;
            Ok(RegisteredSemanticRef::of(registry.resolve(&id)?)?)
        };
        let (q4_k, q5_k, q6_k) = (
            storage("gguf-q4-k")?,
            storage("gguf-q5-k")?,
            storage("gguf-q6-k")?,
        );
        Ok(Self {
            registry,
            q4_k,
            q5_k,
            q6_k,
        })
    }

    /// One row of a K-quant tensor, block by block, within an exact budget for `blocks` blocks.
    fn decode_row(
        &self,
        format: ReferenceQuantization,
        source: &[u8],
        row: &mut [f32],
        budget: &mut BlockDecodeBudget,
    ) -> Result<(), Qwen3Error> {
        let (storage, name, block_bytes) = match format {
            ReferenceQuantization::Q4K => (&self.q4_k, "gguf-q4-k", Q4_K_BLOCK_BYTES),
            ReferenceQuantization::Q5K => (&self.q5_k, "gguf-q5-k", Q5_K_BLOCK_BYTES),
            ReferenceQuantization::Q6K => (&self.q6_k, "gguf-q6-k", Q6_K_BLOCK_BYTES),
            other => return Err(Qwen3Error::UnexpectedTensorFormat(other)),
        };
        self.registry
            .require_standard_block_storage(storage, name)
            .map_err(ReferenceError::from)?;
        for (slot, block) in row
            .chunks_mut(K_QUANT_ELEMENTS)
            .zip(source.chunks_exact(block_bytes))
        {
            let mut bits = [0_u32; K_QUANT_ELEMENTS];
            decode_block(
                &self.registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits,
                budget,
            )
            .map_err(ReferenceError::from)?;
            for (value, word) in slot.iter_mut().zip(bits) {
                *value = f32::from_bits(word);
            }
        }
        Ok(())
    }
}

impl WeightSource for Gguf<'_> {
    fn matrix(&self, published: &str, rows: usize, columns: usize) -> Result<Matrix, Qwen3Error> {
        let name = gguf_name(published).ok_or(Qwen3Error::InconsistentShape)?;
        let tensor = self.file.tensor(&name)?;
        if tensor.columns()? != columns || tensor.rows()? != rows {
            return Err(Qwen3Error::TensorShape {
                tensor: name,
                expected: (columns, rows),
                actual: (tensor.columns()?, tensor.rows()?),
            });
        }
        let bytes = self.file.read_rows(tensor, 0, rows)?;
        let row_bytes = tensor.quantization.row_bytes(columns)?;
        let mut values = vec![0.0_f32; rows * columns];
        let k_quant = matches!(
            tensor.quantization,
            ReferenceQuantization::Q4K | ReferenceQuantization::Q5K | ReferenceQuantization::Q6K
        );
        // a K-quant tensor is decoded within a budget of exactly its own blocks
        let blocks = (rows * columns).div_ceil(K_QUANT_ELEMENTS) as u64;
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks,
            input_bytes: blocks * Q6_K_BLOCK_BYTES as u64,
            output_elements: blocks * K_QUANT_ELEMENTS as u64,
        });
        for (row, source) in values
            .chunks_mut(columns)
            .zip(bytes.chunks_exact(row_bytes))
        {
            if k_quant {
                self.numeric
                    .decode_row(tensor.quantization, source, row, &mut budget)?;
            } else {
                tensor.quantization.decode_row(source, row)?;
            }
        }
        Ok(Matrix {
            rows,
            columns,
            values,
        })
    }

    fn vector(&self, published: &str, length: usize) -> Result<Vec<f32>, Qwen3Error> {
        Ok(self.matrix(published, 1, length)?.values)
    }
}

/// **The largest magnitude each operand of one layer reaches**, over every position of an input:
/// the values a half-precision engine would hold or multiply (TF-P02-089 slice 0's range
/// diagnostic). Every figure is `max |x|` in `f64`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LayerRanges {
    /// The residual stream: at the layer's entry, after each of its three additions and after the
    /// layer scalar.
    pub residual: f64,
    /// The input norm's output, the operand of the Q, K and V products.
    pub attention_input: f64,
    /// Every query head after its weighted norm and the rotary, the operand of the scores.
    pub query: f64,
    /// Every key head after its weighted norm and the rotary.
    pub key: f64,
    /// Every value head after its unweighted norm, the operand of the weighted sum.
    pub value: f64,
    /// The attention scores `q·k`, unscaled, before the softmax.
    pub score: f64,
    /// The attended rows, the operand of the output projection.
    pub attended: f64,
    /// The pre-feed-forward norm's output, the operand of the gate and up products.
    pub feed_forward_input: f64,
    /// The gate product, before the activation.
    pub gate: f64,
    /// The up product.
    pub up: f64,
    /// `gelu_tanh(gate) ⊙ up`, the feed-forward intermediate: the operand of the down product.
    pub intermediate: f64,
    /// The un-normed residual entering the per-layer gate product, its operand.
    pub per_layer_gate_input: f64,
    /// This layer's slice of the per-layer input `P[l]`.
    pub per_layer_input: f64,
    /// `gelu_tanh(gate · h) ⊙ P[l]`, the operand of the per-layer projection.
    pub per_layer_gated: f64,
}

impl LayerRanges {
    /// Every figure with its name, in declaration order.
    #[must_use]
    pub const fn named(&self) -> [(&'static str, f64); 14] {
        [
            ("residual", self.residual),
            ("attention_input", self.attention_input),
            ("query", self.query),
            ("key", self.key),
            ("value", self.value),
            ("score", self.score),
            ("attended", self.attended),
            ("feed_forward_input", self.feed_forward_input),
            ("gate", self.gate),
            ("up", self.up),
            ("intermediate", self.intermediate),
            ("per_layer_gate_input", self.per_layer_gate_input),
            ("per_layer_input", self.per_layer_input),
            ("per_layer_gated", self.per_layer_gated),
        ]
    }
}

/// **The largest magnitudes of one forward**: per layer, and the operands outside the layers.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ForwardRanges {
    /// The gathered embedding rows as stored, the operand of the global per-layer projection when
    /// an engine projects the unscaled row (the proposed profile's section 9).
    pub embedding: f64,
    /// The embedding rows times `√hidden`, the residual stream's start.
    pub scaled_embedding: f64,
    pub layers: Vec<LayerRanges>,
    /// The final norm's output, the operand of the 512 → 768 projection.
    pub final_normed: f64,
}

/// `max |x|` over `values`, in `f64`.
fn largest(values: &[f32]) -> f64 {
    values.iter().fold(0.0_f64, |largest, value| {
        largest.max(f64::from(value.abs()))
    })
}

struct Layer {
    input_norm: Vec<f32>,
    post_attention_norm: Vec<f32>,
    pre_feedforward_norm: Vec<f32>,
    post_feedforward_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    per_layer_gate: Matrix,
    per_layer_projection: Matrix,
    per_layer_norm: Vec<f32>,
    scalar: f32,
}

/// EmbeddingGemma 2's text model, widened once into `f32`.
pub struct EmbeddingGemma2 {
    shape: EmbeddingGemma2Shape,
    embedding: Matrix,
    per_layer_projection: Matrix,
    per_layer_norm: Vec<f32>,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    projection: Matrix,
}

impl EmbeddingGemma2 {
    /// Reads the text model of a published `embedding_gemma2` directory — the official one, or an
    /// `mlx-community` repository, whose affine weights are dequantized exactly
    /// ([`ReferenceSafetensors::read`]); the vision and audio towers in the same file are never read.
    pub fn from_safetensors(model: &ReferenceSafetensors) -> Result<Self, Qwen3Error> {
        Self::assemble(
            EmbeddingGemma2Shape::read(model.config())?,
            &Safetensors(model),
        )
    }

    /// Reads the text model of a `gemma-embedding2` GGUF file: its shape from the file's own
    /// metadata ([`EmbeddingGemma2Shape::from_gguf`]), every tensor under ggml's name
    /// ([`gguf_name`]) decoded exactly — F32 as stored, F16 and BF16 widened, `Q8_0` as `d·q`. The
    /// norms are read as stored, as the safetensors' are: the converter writes `w`, not `1 + w`.
    pub fn from_gguf(model: &ReferenceGguf) -> Result<Self, Qwen3Error> {
        Self::assemble(
            EmbeddingGemma2Shape::from_gguf(model)?,
            &Gguf {
                file: model,
                numeric: KQuants::standard()?,
            },
        )
    }

    fn assemble(
        shape: EmbeddingGemma2Shape,
        source: &impl WeightSource,
    ) -> Result<Self, Qwen3Error> {
        let hidden = shape.hidden;
        let mut layers = Vec::with_capacity(shape.layers());
        for (index, attention) in shape.attention.iter().enumerate() {
            let name = |part: &str| format!("layers.{index}.{part}");
            let matrix =
                |part: &str, columns: usize, rows: usize| source.matrix(&name(part), rows, columns);
            let vector = |part: &str, length: usize| source.vector(&name(part), length);
            let query_width = shape.query_heads * attention.head_dim;
            let kv_width = attention.kv_heads * attention.head_dim;
            let scalar = vector("layer_scalar", 1)?;
            layers.push(Layer {
                input_norm: vector("input_layernorm.weight", hidden)?,
                post_attention_norm: vector("post_attention_layernorm.weight", hidden)?,
                pre_feedforward_norm: vector("pre_feedforward_layernorm.weight", hidden)?,
                post_feedforward_norm: vector("post_feedforward_layernorm.weight", hidden)?,
                query: matrix("self_attn.q_proj.weight", hidden, query_width)?,
                key: matrix("self_attn.k_proj.weight", hidden, kv_width)?,
                value: matrix("self_attn.v_proj.weight", hidden, kv_width)?,
                output: matrix("self_attn.o_proj.weight", query_width, hidden)?,
                query_norm: vector("self_attn.q_norm.weight", attention.head_dim)?,
                key_norm: vector("self_attn.k_norm.weight", attention.head_dim)?,
                gate: matrix("mlp.gate_proj.weight", hidden, shape.feed_forward)?,
                up: matrix("mlp.up_proj.weight", hidden, shape.feed_forward)?,
                down: matrix("mlp.down_proj.weight", shape.feed_forward, hidden)?,
                per_layer_gate: matrix(
                    "ple_block.per_layer_input_gate.weight",
                    hidden,
                    shape.per_layer_input,
                )?,
                per_layer_projection: matrix(
                    "ple_block.per_layer_projection.weight",
                    shape.per_layer_input,
                    hidden,
                )?,
                per_layer_norm: vector("ple_block.post_per_layer_input_norm.weight", hidden)?,
                scalar: scalar
                    .first()
                    .copied()
                    .ok_or(Qwen3Error::InconsistentShape)?,
            });
        }
        Ok(Self {
            embedding: source.matrix("embed_tokens.weight", shape.vocabulary, hidden)?,
            per_layer_projection: source.matrix(
                "ple.per_layer_model_projection.weight",
                shape.layers() * shape.per_layer_input,
                hidden,
            )?,
            per_layer_norm: source.vector(
                "ple.per_layer_projection_norm.weight",
                shape.per_layer_input,
            )?,
            norm: source.vector("norm.weight", hidden)?,
            projection: source.matrix("embedding_projection.weight", shape.output, hidden)?,
            layers,
            shape,
        })
    }

    /// **Rounds every weight matrix through `Q8_0` and back**, as a converter writing them as
    /// `Q8_0` would, keeping the matrices of the roles named in `kept` (from [`Q8_0_ROLES`]) as
    /// read; norms and layer scalars always stay as read. `Q8_0` blocks run along a row (the input
    /// dimension), as ggml stores them. A role outside [`Q8_0_ROLES`] is refused, so a misspelt
    /// role cannot silently keep nothing.
    pub fn round_weights_q8_0_keeping(&mut self, kept: &[&str]) -> Result<(), Qwen3Error> {
        if kept.iter().any(|role| !Q8_0_ROLES.contains(role)) {
            return Err(Qwen3Error::InconsistentShape);
        }
        let keep = |role: &str| kept.contains(&role);
        let mut matrices: Vec<&mut Matrix> = Vec::new();
        for (role, matrix) in [
            ("embedding", &mut self.embedding),
            ("per_layer_model_projection", &mut self.per_layer_projection),
            ("embedding_projection", &mut self.projection),
        ] {
            if !keep(role) {
                matrices.push(matrix);
            }
        }
        for layer in &mut self.layers {
            for (role, matrix) in [
                ("query", &mut layer.query),
                ("key", &mut layer.key),
                ("value", &mut layer.value),
                ("output", &mut layer.output),
                ("gate", &mut layer.gate),
                ("up", &mut layer.up),
                ("down", &mut layer.down),
                ("per_layer_input_gate", &mut layer.per_layer_gate),
                ("per_layer_projection", &mut layer.per_layer_projection),
            ] {
                if !keep(role) {
                    matrices.push(matrix);
                }
            }
        }
        for matrix in matrices {
            crate::q8::round_trip_q8_0(&mut matrix.values)
                .map_err(|_| Qwen3Error::InconsistentShape)?;
        }
        Ok(())
    }

    #[must_use]
    pub const fn shape(&self) -> &EmbeddingGemma2Shape {
        &self.shape
    }

    /// **The sentence embedding** of `tokens` as one sequence from position zero: every position's
    /// projected token embedding, their mean, L2-normalized — `shape().output` wide. A Matryoshka
    /// size is [`crate::qwen3::truncate_and_normalize`] of it.
    pub fn embed(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        let residual = self.residual(tokens, None)?;
        sentence_embedding(
            &residual,
            self.shape.hidden,
            &self.norm,
            &self.projection,
            self.shape.epsilon,
        )
    }

    /// [`Self::embed`], and the largest magnitude every operand reached on the way. The embedding
    /// is the same arithmetic, so it equals [`Self::embed`]'s bit for bit.
    pub fn embed_with_ranges(
        &self,
        tokens: &[u32],
    ) -> Result<(Vec<f32>, ForwardRanges), Qwen3Error> {
        let mut ranges = ForwardRanges::default();
        let residual = self.residual(tokens, Some(&mut ranges))?;
        ranges.final_normed = largest(&rms_rows(
            &residual,
            self.shape.hidden,
            &self.norm,
            self.shape.epsilon,
        ));
        let embedding = sentence_embedding(
            &residual,
            self.shape.hidden,
            &self.norm,
            &self.projection,
            self.shape.epsilon,
        )?;
        Ok((embedding, ranges))
    }

    /// The residual stream of every position after the last layer, before the final norm; with
    /// `ranges`, the largest magnitude of every operand on the way.
    fn residual(
        &self,
        tokens: &[u32],
        mut ranges: Option<&mut ForwardRanges>,
    ) -> Result<Vec<f32>, Qwen3Error> {
        let shape = &self.shape;
        let count = tokens.len();
        if count == 0 {
            return Err(Qwen3Error::InvalidInputLength(0));
        }
        let scale = (shape.hidden as f64).sqrt();
        let mut hidden = Vec::with_capacity(count * shape.hidden);
        for token in tokens {
            let row =
                usize::try_from(*token).map_err(|_| Qwen3Error::TokenOutsideVocabulary(*token))?;
            if row >= shape.vocabulary {
                return Err(Qwen3Error::TokenOutsideVocabulary(*token));
            }
            hidden.extend(
                self.embedding
                    .row(row)
                    .iter()
                    .map(|value| (f64::from(*value) * scale) as f32),
            );
            if let Some(ranges) = ranges.as_deref_mut() {
                ranges.embedding = ranges.embedding.max(largest(self.embedding.row(row)));
            }
        }
        if let Some(ranges) = ranges.as_deref_mut() {
            ranges.scaled_embedding = largest(&hidden);
        }
        let per_layer = per_layer_inputs(
            &hidden,
            count,
            &self.per_layer_projection,
            &self.per_layer_norm,
            shape.hidden,
            shape.per_layer_input,
            shape.epsilon,
        );
        for (index, (layer, attention)) in self.layers.iter().zip(&shape.attention).enumerate() {
            let mut seen = ranges.is_some().then(|| LayerRanges {
                residual: largest(&hidden),
                ..LayerRanges::default()
            });
            let epsilon = shape.epsilon;
            let normed = rms_rows(&hidden, shape.hidden, &layer.input_norm, epsilon);
            let mut query = project(&layer.query, &normed, count);
            let mut key = project(&layer.key, &normed, count);
            let mut value = project(&layer.value, &normed, count);
            let frequencies = attention.inverse_frequencies();
            let unit = vec![1.0_f32; attention.head_dim];
            for (position, head) in query.chunks_mut(attention.head_dim).enumerate() {
                rms_in_place(head, &layer.query_norm, epsilon);
                rotate(head, position / shape.query_heads, &frequencies);
            }
            for (position, head) in key.chunks_mut(attention.head_dim).enumerate() {
                rms_in_place(head, &layer.key_norm, epsilon);
                rotate(head, position / attention.kv_heads, &frequencies);
            }
            for head in value.chunks_mut(attention.head_dim) {
                rms_in_place(head, &unit, epsilon);
            }
            let (attended, score) = attend(
                shape.query_heads,
                *attention,
                shape.window,
                &query,
                &key,
                &value,
                count,
            );
            if let Some(seen) = seen.as_mut() {
                seen.attention_input = largest(&normed);
                seen.query = largest(&query);
                seen.key = largest(&key);
                seen.value = largest(&value);
                seen.score = score;
                seen.attended = largest(&attended);
            }
            let mixed = project(&layer.output, &attended, count);
            add_in_place(
                &mut hidden,
                &rms_rows(&mixed, shape.hidden, &layer.post_attention_norm, epsilon),
            );
            let normed = rms_rows(&hidden, shape.hidden, &layer.pre_feedforward_norm, epsilon);
            let gate = project(&layer.gate, &normed, count);
            let up = project(&layer.up, &normed, count);
            let activated: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| (gelu_tanh(f64::from(*gate)) * f64::from(*up)) as f32)
                .collect();
            if let Some(seen) = seen.as_mut() {
                seen.residual = seen.residual.max(largest(&hidden));
                seen.feed_forward_input = largest(&normed);
                seen.gate = largest(&gate);
                seen.up = largest(&up);
                seen.intermediate = largest(&activated);
            }
            let fed = project(&layer.down, &activated, count);
            add_in_place(
                &mut hidden,
                &rms_rows(&fed, shape.hidden, &layer.post_feedforward_norm, epsilon),
            );
            let own: Vec<f32> = per_layer
                .chunks(shape.per_layer_input)
                .skip(index)
                .step_by(shape.layers())
                .flatten()
                .copied()
                .collect();
            let gated = per_layer_block(
                &mut hidden,
                shape.hidden,
                &layer.per_layer_gate,
                &layer.per_layer_projection,
                &layer.per_layer_norm,
                &own,
                epsilon,
            );
            if let Some(seen) = seen.as_mut() {
                // `per_layer_block` gated the stream as it stood after the feed-forward addition.
                seen.per_layer_gate_input = gated.input;
                seen.residual = seen.residual.max(gated.input).max(largest(&hidden));
                seen.per_layer_input = largest(&own);
                seen.per_layer_gated = gated.operand;
            }
            for value in &mut hidden {
                *value = (f64::from(*value) * f64::from(layer.scalar)) as f32;
            }
            if let (Some(ranges), Some(mut seen)) = (ranges.as_deref_mut(), seen) {
                seen.residual = seen.residual.max(largest(&hidden));
                ranges.layers.push(seen);
            }
        }
        if hidden.iter().any(|value| !value.is_finite()) {
            return Err(Qwen3Error::Reference(ReferenceError::NonFiniteOutput));
        }
        Ok(hidden)
    }
}

/// `gelu_pytorch_tanh`: `x/2 · (1 + tanh(√(2/π) · (x + 0.044715 x³)))`.
fn gelu_tanh(x: f64) -> f64 {
    let inner = (2.0 / std::f64::consts::PI).sqrt() * (x + 0.044_715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

/// **Every position's per-layer input**: the scaled embedding projected to `layers × width`, times
/// `hidden^−½`, and each layer's `width`-wide slice RMS-normalized with the one shared `norm`.
/// Row-major by position, then layer, then element.
fn per_layer_inputs(
    embedded: &[f32],
    count: usize,
    projection: &Matrix,
    norm: &[f32],
    hidden: usize,
    width: usize,
    epsilon: f32,
) -> Vec<f32> {
    let scale = (hidden as f64).powf(-0.5);
    let mut projected = project(projection, embedded, count);
    for value in &mut projected {
        *value = (f64::from(*value) * scale) as f32;
    }
    for slice in projected.chunks_mut(width) {
        rms_in_place(slice, norm, epsilon);
    }
    projected
}

/// The largest magnitudes of the per-layer block's two product operands.
struct BlockOperands {
    /// The un-normed stream the gate product reads.
    input: f64,
    /// `gelu_tanh(gate · hidden) ⊙ own`, which the projection reads.
    operand: f64,
}

/// **The per-layer block** of one layer, on the un-normed stream `hidden` (`count × width`):
/// `hidden += rms(projection · (gelu_tanh(gate · hidden) ⊙ own)) · norm`, where `own` is this
/// layer's slice of every position's per-layer input. Answers its operands' largest magnitudes.
fn per_layer_block(
    hidden: &mut [f32],
    width: usize,
    gate: &Matrix,
    projection: &Matrix,
    norm: &[f32],
    own: &[f32],
    epsilon: f32,
) -> BlockOperands {
    let count = hidden.len() / width;
    let input = largest(hidden);
    let gated: Vec<f32> = project(gate, hidden, count)
        .iter()
        .zip(own)
        .map(|(gate, input)| (gelu_tanh(f64::from(*gate)) * f64::from(*input)) as f32)
        .collect();
    let projected = project(projection, &gated, count);
    add_in_place(hidden, &rms_rows(&projected, width, norm, epsilon));
    BlockOperands {
        input,
        operand: largest(&gated),
    }
}

/// **The positions a query at `position` reads**: all `count` of them on a full layer
/// (`radius` absent), and on a sliding layer those with `|position − other| ≤ radius`.
fn reach(position: usize, count: usize, radius: Option<usize>) -> Range<usize> {
    match radius {
        None => 0..count,
        Some(radius) => position.saturating_sub(radius)..(position + radius + 1).min(count),
    }
}

/// Bidirectional grouped-query attention with unscaled scores and the softmax in `f64`, over every
/// position or the sliding window's reach; one band of positions per worker. Answers the attended
/// rows and the largest score magnitude.
fn attend(
    query_heads: usize,
    layer: LayerAttention,
    window: usize,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    count: usize,
) -> (Vec<f32>, f64) {
    let head_dim = layer.head_dim;
    let group = query_heads / layer.kv_heads;
    let query_width = query_heads * head_dim;
    let kv_width = layer.kv_heads * head_dim;
    let radius = layer.sliding.then_some(window);
    let mut output = vec![0.0_f32; count * query_width];
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(count)
        .max(1);
    let per_worker = count.div_ceil(workers);
    let mut peaks = vec![0.0_f64; count.div_ceil(per_worker)];
    std::thread::scope(|scope| {
        for ((band, slice), largest_score) in output
            .chunks_mut(per_worker * query_width)
            .enumerate()
            .zip(peaks.iter_mut())
        {
            scope.spawn(move || {
                let mut sum = vec![0.0_f64; head_dim];
                for (offset, row) in slice.chunks_mut(query_width).enumerate() {
                    let position = band * per_worker + offset;
                    let span = reach(position, count, radius);
                    for head in 0..query_heads {
                        let kv_head = head / group;
                        let start = position * query_width + head * head_dim;
                        let q = &query[start..start + head_dim];
                        let at = |other: usize| other * kv_width + kv_head * head_dim;
                        let scores: Vec<f64> = span
                            .clone()
                            .map(|other| dot(q, &key[at(other)..at(other) + head_dim]))
                            .collect();
                        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        *largest_score = scores
                            .iter()
                            .fold(*largest_score, |largest, score| largest.max(score.abs()));
                        sum.fill(0.0);
                        let mut total = 0.0_f64;
                        for (other, score) in span.clone().zip(&scores) {
                            let weight = (score - peak).exp();
                            total += weight;
                            for (slot, element) in
                                sum.iter_mut().zip(&value[at(other)..at(other) + head_dim])
                            {
                                *slot += weight * f64::from(*element);
                            }
                        }
                        for (target, slot) in row[head * head_dim..(head + 1) * head_dim]
                            .iter_mut()
                            .zip(&sum)
                        {
                            *target = (slot / total) as f32;
                        }
                    }
                }
            });
        }
    });
    (output, peaks.into_iter().fold(0.0, f64::max))
}

/// **The sentence embedding of a residual stream** (`count × hidden`): each position's final norm,
/// then the per-token projection, then the mean over positions in `f64`, then L2 normalization —
/// the published order (projection inside the model, `Pooling` mean, `Normalize`).
fn sentence_embedding(
    residual: &[f32],
    hidden: usize,
    norm: &[f32],
    projection: &Matrix,
    epsilon: f32,
) -> Result<Vec<f32>, Qwen3Error> {
    let count = residual.len() / hidden;
    let normed = rms_rows(residual, hidden, norm, epsilon);
    let tokens = project(projection, &normed, count);
    let width = projection.rows;
    let mean: Vec<f64> = (0..width)
        .map(|column| {
            tokens
                .iter()
                .skip(column)
                .step_by(width)
                .map(|value| f64::from(*value))
                .sum::<f64>()
                / count as f64
        })
        .collect();
    let length = mean.iter().map(|value| value * value).sum::<f64>().sqrt();
    if !(length.is_finite() && length > 0.0) {
        return Err(Qwen3Error::Reference(ReferenceError::NonFiniteOutput));
    }
    Ok(mean.iter().map(|value| (value / length) as f32).collect())
}

#[cfg(test)]
mod tests {
    use super::{
        EmbeddingGemma2, EmbeddingGemma2Shape, Layer, LayerAttention, Matrix, Q8_0_ROLES, attend,
        gelu_tanh, gguf_name, per_layer_block, per_layer_inputs, reach, sentence_embedding,
    };
    use crate::gguf::ReferenceGguf;
    use crate::llama::rotate;
    use crate::safetensors::Json;

    fn matrix(rows: usize, columns: usize, values: &[f32]) -> Matrix {
        Matrix {
            rows,
            columns,
            values: values.to_vec(),
        }
    }

    fn close(found: &[f32], expected: &[f64], tolerance: f64) {
        assert_eq!(found.len(), expected.len());
        for (index, (found, expected)) in found.iter().zip(expected).enumerate() {
            assert!(
                (f64::from(*found) - expected).abs() < tolerance,
                "element {index}: {found} against {expected}"
            );
        }
    }

    /// **The per-layer input is the scaled projection of the embedding, normed slice by slice
    /// with one shared weight.** One position, hidden 2, two layers of width 2, `ε = 1` so the
    /// `hidden^−½` scale stays visible through the norm: `W·e = [3, 4, 6, 0]`, scaled by `2^−½`;
    /// the slices `[2.1213, 2.8284]` and `[4.2426, 0]` normalize with `(mean x² + 1)^−½` and the
    /// weight `[1, 2]` to `[0.787839, 2.100903]` and `[1.341641, 0]`. The expected figures were
    /// computed separately in float64 numpy.
    ///
    /// Mutation caught: dropping the `hidden^−½` scale (`[0.816497, 2.177324, 1.376494, 0]`), or
    /// norming the four values as one vector (`[0.722315, 1.926174, 1.444630, 0]`).
    #[test]
    fn the_per_layer_input_is_the_scaled_projection_normed_per_layer() {
        let projection = matrix(4, 2, &[1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0]);
        let found = per_layer_inputs(&[3.0, 4.0], 1, &projection, &[1.0, 2.0], 2, 2, 1.0);
        close(&found, &[0.787_838_6, 2.100_902_9, 1.341_640_8, 0.0], 1e-6);
    }

    /// **The per-layer block gates the un-normed stream, projects, then norms, then adds.**
    /// `h = [1, −1]`, the gate is the identity, the projection swaps the two elements, the layer's
    /// per-layer input is `[2, 3]` and the norm weight `[1, 1]`: `gelu_tanh(h) ⊙ [2, 3] =
    /// [1.682384, −0.476424]`, swapped `[−0.476424, 1.682384]`, normed `[−0.385330, 1.360706]`,
    /// added `[0.614670, 0.360706]` (float64 numpy).
    ///
    /// Mutation caught: multiplying by the per-layer input before the activation (`[0.997368,
    /// 0.414211]`), norming before the projection, gating a normed stream, or replacing the stream
    /// instead of adding to it.
    #[test]
    fn the_per_layer_block_gates_projects_norms_and_adds() {
        let mut hidden = vec![1.0_f32, -1.0];
        let identity = matrix(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let swap = matrix(2, 2, &[0.0, 1.0, 1.0, 0.0]);
        per_layer_block(
            &mut hidden,
            2,
            &identity,
            &swap,
            &[1.0, 1.0],
            &[2.0, 3.0],
            1e-6,
        );
        close(&hidden, &[0.614_670_1, 0.360_705_5], 1e-6);
        assert!((gelu_tanh(1.0) - 0.841_191_990_608_276_8).abs() < 1e-15);
    }

    /// **The per-layer block reports its two product operands' largest magnitudes**: the stream
    /// it gates, `[1, −1]` as it stood before the block (1), and the projection's operand
    /// `gelu_tanh(h) ⊙ [2, 3] = [1.682384, −0.476424]` (1.682384); the projection doubles it.
    ///
    /// Mutation caught: measuring the stream after the block's addition (2.360706), or the
    /// projection's output instead of its operand (3.364768).
    #[test]
    fn the_per_layer_block_reports_its_operands() {
        let mut hidden = vec![1.0_f32, -1.0];
        let identity = matrix(2, 2, &[1.0, 0.0, 0.0, 1.0]);
        let doubling = matrix(2, 2, &[2.0, 0.0, 0.0, 2.0]);
        let operands = per_layer_block(
            &mut hidden,
            2,
            &identity,
            &doubling,
            &[1.0, 2.0],
            &[2.0, 3.0],
            1e-6,
        );
        assert_eq!(operands.input, 1.0);
        assert!((operands.operand - 1.682_383_98).abs() < 1e-6);
    }

    /// **Every published text tensor has exactly one GGUF name, the one `convert_hf_to_gguf.py`
    /// wrote.** The 22 distinct name shapes are those of the `ggml-org` files' directory (raw
    /// `gguf-ggml-org-BF16-inspect.txt`); the pre- and post-feed-forward norms, the per-layer
    /// block's three tensors and the layer scalar are pinned one by one, because those are the
    /// names a guess would get wrong. A vision-tower name and an unknown part have none.
    ///
    /// Mutation caught: the pre- and post-feed-forward norms swapped (`ffn_norm` is the *pre*
    /// norm), the per-layer output norm mapped to `post_attention_norm` (two published names on
    /// one GGUF name), or the global per-layer projection mapped to the block's `proj`.
    #[test]
    fn every_published_text_tensor_has_one_gguf_name() {
        let pinned = [
            (
                "layers.3.pre_feedforward_layernorm.weight",
                "blk.3.ffn_norm.weight",
            ),
            (
                "layers.3.post_feedforward_layernorm.weight",
                "blk.3.post_ffw_norm.weight",
            ),
            (
                "layers.3.post_attention_layernorm.weight",
                "blk.3.post_attention_norm.weight",
            ),
            ("layers.3.input_layernorm.weight", "blk.3.attn_norm.weight"),
            (
                "layers.17.ple_block.per_layer_input_gate.weight",
                "blk.17.inp_gate.weight",
            ),
            (
                "layers.17.ple_block.per_layer_projection.weight",
                "blk.17.proj.weight",
            ),
            (
                "layers.17.ple_block.post_per_layer_input_norm.weight",
                "blk.17.post_norm.weight",
            ),
            ("layers.23.layer_scalar", "blk.23.layer_output_scale.weight"),
            (
                "layers.0.self_attn.o_proj.weight",
                "blk.0.attn_output.weight",
            ),
            (
                "ple.per_layer_model_projection.weight",
                "per_layer_model_proj.weight",
            ),
            (
                "ple.per_layer_projection_norm.weight",
                "per_layer_proj_norm.weight",
            ),
            ("embedding_projection.weight", "output.weight"),
            ("embed_tokens.weight", "token_embd.weight"),
            ("norm.weight", "output_norm.weight"),
        ];
        for (published, gguf) in pinned {
            assert_eq!(gguf_name(published).as_deref(), Some(gguf), "{published}");
        }
        let mut shapes: Vec<String> = super::LAYER_NAMES
            .iter()
            .map(|(published, _)| {
                gguf_name(&format!("layers.7.{published}"))
                    .expect("a layer name maps")
                    .replace("blk.7.", "blk.N.")
            })
            .chain(
                super::GLOBAL_NAMES
                    .iter()
                    .map(|(published, _)| gguf_name(published).expect("a global name maps")),
            )
            .collect();
        shapes.sort();
        let expected = [
            "blk.N.attn_k.weight",
            "blk.N.attn_k_norm.weight",
            "blk.N.attn_norm.weight",
            "blk.N.attn_output.weight",
            "blk.N.attn_q.weight",
            "blk.N.attn_q_norm.weight",
            "blk.N.attn_v.weight",
            "blk.N.ffn_down.weight",
            "blk.N.ffn_gate.weight",
            "blk.N.ffn_norm.weight",
            "blk.N.ffn_up.weight",
            "blk.N.inp_gate.weight",
            "blk.N.layer_output_scale.weight",
            "blk.N.post_attention_norm.weight",
            "blk.N.post_ffw_norm.weight",
            "blk.N.post_norm.weight",
            "blk.N.proj.weight",
            "output.weight",
            "output_norm.weight",
            "per_layer_model_proj.weight",
            "per_layer_proj_norm.weight",
            "token_embd.weight",
        ];
        assert_eq!(shapes, expected);
        assert_eq!(
            gguf_name("vision_tower.encoder.layers.0.mlp.fc1.weight"),
            None
        );
        assert_eq!(gguf_name("layers.0.self_attn.rotary.weight"), None);
        assert_eq!(gguf_name("layers.x.mlp.up_proj.weight"), None);
    }

    /// A `gemma-embedding2` container in memory: the shape metadata of a two-layer model (one
    /// sliding layer, one full) and a 3 × 4 F32 `token_embd.weight`, with `extra` keys appended.
    fn gemma_container(width: u32, causal: bool, extra: &[(&str, f32)]) -> Vec<u8> {
        fn text(bytes: &mut Vec<u8>, value: &str) {
            bytes.extend_from_slice(&(value.len() as u64).to_le_bytes());
            bytes.extend_from_slice(value.as_bytes());
        }
        let unsigned = [
            ("block_count", 2_u32),
            ("embedding_length", 4),
            ("feed_forward_length", 8),
            ("attention.head_count", 4),
            ("attention.key_length", 512),
            ("attention.value_length", 512),
            ("attention.key_length_swa", 256),
            ("attention.value_length_swa", 256),
            ("rope.dimension_count", 512),
            ("rope.dimension_count_swa", 256),
            ("attention.sliding_window", width),
            ("attention.shared_kv_layers", 0),
            ("embedding_length_per_layer_input", 4),
            ("embedding_length_out", 6),
            ("pooling_type", 1),
        ];
        let floats = [
            ("rope.freq_base", 1.0e6_f32),
            ("rope.freq_base_swa", 1.0e4),
            ("attention.layer_norm_rms_epsilon", 1.0e-6),
        ];
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&1u64.to_le_bytes());
        let count = 1 + unsigned.len() + floats.len() + 3 + extra.len();
        bytes.extend_from_slice(&(count as u64).to_le_bytes());
        text(&mut bytes, "general.architecture");
        bytes.extend_from_slice(&8u32.to_le_bytes());
        text(&mut bytes, "gemma-embedding2");
        for (key, value) in unsigned {
            text(&mut bytes, &format!("gemma-embedding2.{key}"));
            bytes.extend_from_slice(&4u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        for (key, value) in floats.iter().chain(extra) {
            text(&mut bytes, &format!("gemma-embedding2.{key}"));
            bytes.extend_from_slice(&6u32.to_le_bytes());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        text(&mut bytes, "gemma-embedding2.attention.causal");
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.push(u8::from(causal));
        text(
            &mut bytes,
            "gemma-embedding2.attention.sliding_window_pattern",
        );
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&7u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&[1, 0]);
        text(&mut bytes, "gemma-embedding2.attention.head_count_kv");
        bytes.extend_from_slice(&9u32.to_le_bytes());
        bytes.extend_from_slice(&5u32.to_le_bytes());
        bytes.extend_from_slice(&2u64.to_le_bytes());
        bytes.extend_from_slice(&2i32.to_le_bytes());
        bytes.extend_from_slice(&1i32.to_le_bytes());
        text(&mut bytes, "token_embd.weight");
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&4u64.to_le_bytes());
        bytes.extend_from_slice(&3u64.to_le_bytes());
        bytes.extend_from_slice(&0u32.to_le_bytes());
        bytes.extend_from_slice(&0u64.to_le_bytes());
        while bytes.len() % 32 != 0 {
            bytes.push(0);
        }
        bytes.extend(std::iter::repeat_n(0u8, 3 * 4 * 4));
        bytes
    }

    fn shape_of(name: &str, bytes: &[u8]) -> Result<EmbeddingGemma2Shape, super::Qwen3Error> {
        let path = std::env::temp_dir().join(name);
        std::fs::write(&path, bytes).expect("the test can write its own fixture");
        let shape =
            EmbeddingGemma2Shape::from_gguf(&ReferenceGguf::open(&path).expect("a container"));
        std::fs::remove_file(&path).expect("the fixture is removed");
        shape
    }

    /// **A GGUF file's shape: the stored window is the full width, each kind has its own keys,
    /// and the pattern marks the sliding layers.** The stored width 1,024 is the radius 512;
    /// layer 0 (pattern true) is sliding with the `_swa` head width 256, two key-value heads and
    /// `θ = 10⁴`, layer 1 full with 512, one and `10⁶`; the vocabulary is `token_embd`'s three
    /// rows. An odd width, a causal file and a file declaring an attention scale are refused.
    ///
    /// Mutation caught: the width read as the radius (1,024), the pattern read inverted, the two
    /// bases swapped, or the vocabulary read from the width of a row.
    #[test]
    fn a_gguf_shape_halves_the_stored_window_and_reads_each_kind() {
        let shape = shape_of(
            "tenta-reference-gemma-shape.gguf",
            &gemma_container(1_024, false, &[]),
        )
        .expect("the shape reads");
        assert_eq!(shape.window, 512);
        assert_eq!((shape.hidden, shape.vocabulary, shape.output), (4, 3, 6));
        assert_eq!(
            shape.attention,
            [
                LayerAttention {
                    sliding: true,
                    head_dim: 256,
                    kv_heads: 2,
                    rope_base: 1e4
                },
                LayerAttention {
                    sliding: false,
                    head_dim: 512,
                    kv_heads: 1,
                    rope_base: 1e6
                }
            ]
        );
        assert_eq!(shape.epsilon, 1.0e-6);
        assert!(
            shape_of(
                "tenta-reference-gemma-odd.gguf",
                &gemma_container(1_023, false, &[])
            )
            .is_err()
        );
        assert!(
            shape_of(
                "tenta-reference-gemma-causal.gguf",
                &gemma_container(1_024, true, &[])
            )
            .is_err()
        );
        assert!(
            shape_of(
                "tenta-reference-gemma-scale.gguf",
                &gemma_container(1_024, false, &[("attention.scale", 0.0625)])
            )
            .is_err()
        );
    }

    /// A one-layer-per-kind model of width 32 with deterministic weights, so every matrix row is
    /// one `Q8_0` block.
    fn tiny_model() -> EmbeddingGemma2 {
        let mut seed = 0_u32;
        let mut values = |count: usize, scale: f32| -> Vec<f32> {
            (0..count)
                .map(|_| {
                    seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                    (f64::from(seed >> 8) / f64::from(1_u32 << 24) - 0.5) as f32 * scale
                })
                .collect()
        };
        let mut random = |rows: usize, columns: usize, scale: f32| Matrix {
            rows,
            columns,
            values: values(rows * columns, scale),
        };
        let attention = vec![
            LayerAttention {
                sliding: true,
                head_dim: 16,
                kv_heads: 2,
                rope_base: 1e4,
            },
            LayerAttention {
                sliding: false,
                head_dim: 32,
                kv_heads: 1,
                rope_base: 1e6,
            },
        ];
        let shape = EmbeddingGemma2Shape {
            hidden: 32,
            feed_forward: 64,
            query_heads: 2,
            vocabulary: 8,
            per_layer_input: 32,
            output: 32,
            window: 2,
            epsilon: 1e-6,
            attention: attention.clone(),
        };
        let layers = attention
            .iter()
            .map(|kind| {
                let query = 2 * kind.head_dim;
                let kv = kind.kv_heads * kind.head_dim;
                Layer {
                    input_norm: vec![1.5; 32],
                    post_attention_norm: vec![0.5; 32],
                    pre_feedforward_norm: vec![1.0; 32],
                    post_feedforward_norm: vec![0.5; 32],
                    query: random(query, 32, 0.4),
                    key: random(kv, 32, 0.4),
                    value: random(kv, 32, 0.4),
                    output: random(32, query, 0.4),
                    query_norm: vec![1.0; kind.head_dim],
                    key_norm: vec![1.0; kind.head_dim],
                    gate: random(64, 32, 0.4),
                    up: random(64, 32, 0.4),
                    down: random(32, 64, 0.4),
                    per_layer_gate: random(32, 32, 0.4),
                    per_layer_projection: random(32, 32, 0.4),
                    per_layer_norm: vec![0.5; 32],
                    scalar: 0.75,
                }
            })
            .collect();
        EmbeddingGemma2 {
            embedding: random(8, 32, 0.2),
            per_layer_projection: random(64, 32, 0.4),
            per_layer_norm: vec![1.0; 32],
            norm: vec![1.0; 32],
            projection: random(32, 32, 0.4),
            layers,
            shape,
        }
    }

    /// **`Q8_0` rounding reaches every matrix role, keeps exactly the named ones, and refuses an
    /// unknown role.** Rounding with the global per-layer projection kept leaves it bit for bit as
    /// read and changes every other matrix — the per-layer block's two included, as the `ggml-org`
    /// `Q8_0` file stores them — while norms and scalars stay as read. A misspelt role is refused
    /// rather than keeping nothing.
    ///
    /// Mutation caught: leaving the per-layer block's gate or projection out of the rounding,
    /// rounding a kept role, or ignoring an unknown role.
    #[test]
    fn q8_0_rounding_reaches_every_role_and_keeps_the_named_ones() {
        let original = tiny_model();
        let mut rounded = tiny_model();
        rounded
            .round_weights_q8_0_keeping(&["per_layer_model_projection"])
            .expect("a known role");
        assert_eq!(
            rounded.per_layer_projection.values,
            original.per_layer_projection.values
        );
        let changed = |left: &Matrix, right: &Matrix| left.values != right.values;
        assert!(changed(&rounded.embedding, &original.embedding));
        assert!(changed(&rounded.projection, &original.projection));
        for (rounded, original) in rounded.layers.iter().zip(&original.layers) {
            for (left, right) in [
                (&rounded.query, &original.query),
                (&rounded.key, &original.key),
                (&rounded.value, &original.value),
                (&rounded.output, &original.output),
                (&rounded.gate, &original.gate),
                (&rounded.up, &original.up),
                (&rounded.down, &original.down),
                (&rounded.per_layer_gate, &original.per_layer_gate),
                (
                    &rounded.per_layer_projection,
                    &original.per_layer_projection,
                ),
            ] {
                assert!(changed(left, right));
            }
            assert_eq!(rounded.input_norm, original.input_norm);
            assert_eq!(rounded.scalar, original.scalar);
        }
        let mut every = tiny_model();
        every.round_weights_q8_0_keeping(&[]).expect("no role kept");
        assert!(changed(
            &every.per_layer_projection,
            &original.per_layer_projection
        ));
        assert_eq!(Q8_0_ROLES.len(), 12);
        assert!(tiny_model().round_weights_q8_0_keeping(&["ple"]).is_err());
    }

    /// **The range probe changes nothing it measures**: `embed_with_ranges` answers `embed`'s
    /// embedding bit for bit, one record a layer, and each layer's residual figure covers the
    /// stream it entered with (layer 0's is at least the scaled embedding's).
    ///
    /// Mutation caught: a probe that measures on a copy rounded differently, or one that skips a
    /// layer's record.
    #[test]
    fn the_range_probe_changes_nothing_it_measures() {
        let model = tiny_model();
        let tokens = [1, 5, 2, 7, 0, 3];
        let plain = model.embed(&tokens).expect("an embedding");
        let (probed, ranges) = model.embed_with_ranges(&tokens).expect("an embedding");
        assert_eq!(
            plain
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            probed
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
        assert_eq!(ranges.layers.len(), 2);
        assert!(ranges.layers[0].residual >= ranges.scaled_embedding);
        assert!(ranges.scaled_embedding > ranges.embedding);
        for layer in &ranges.layers {
            assert!(
                layer
                    .named()
                    .iter()
                    .all(|(_, value)| value.is_finite() && *value > 0.0)
            );
            // The unweighted value norm bounds every element by the head width's square root.
            assert!(layer.value <= 32.0_f64.sqrt() + 1e-6);
        }
    }

    /// **A sliding layer reads an inclusive radius around each position; a full layer reads every
    /// position.** Radius 2 over ten positions: position 5 reads 3 to 7, position 0 reads 0 to 2,
    /// position 9 reads 7 to 9. At the published radius 512, an interior position of a 1,513-token
    /// input reads 1,025 positions, both sides of it.
    ///
    /// Mutation caught: an exclusive bound (1,024 positions, the window the model card names as its
    /// width), a one-sided causal window, or a full layer that slides.
    #[test]
    fn the_sliding_window_is_an_inclusive_radius_on_both_sides() {
        assert_eq!(reach(5, 10, Some(2)), 3..8);
        assert_eq!(reach(0, 10, Some(2)), 0..3);
        assert_eq!(reach(9, 10, Some(2)), 7..10);
        assert_eq!(reach(4, 10, None), 0..10);
        assert_eq!(reach(700, 1513, Some(512)).len(), 1025);
        assert_eq!(reach(1000, 1513, Some(512)), 488..1513);
    }

    /// **Each layer kind rotates with its own base over its own head width**, read from
    /// `layer_types`, `per_layer_config` (keyed `"05"`) and `rope_parameters`. Six layers, the last
    /// full: layer 4 is sliding (head 256, two key-value heads, `θ = 10⁴`), layer 5 full (head 512,
    /// one, `θ = 10⁶`). Frequency 64 is `10⁴^(−128/256) = 0.01` on the sliding kind and
    /// `10⁶^(−128/512) = 0.0316228` on the full one. The rotation pairs element `i` with `i + d/2`:
    /// `[1, 0, 0, 0]` at position 1 with frequencies `[1, 0.01]` turns to `[cos 1, 0, sin 1, 0]`.
    ///
    /// Mutation caught: one base for both kinds, the sliding width on the full layers, a
    /// `per_layer_config` key read as anything but its layer, or interleaved pairs.
    #[test]
    fn each_layer_kind_rotates_with_its_own_base_and_width() {
        let config = Json::parse(
            r#"{"model_type": "embedding_gemma2", "text_config": {
                "hidden_activation": "gelu_pytorch_tanh", "attention_bias": false,
                "num_hidden_layers": 6, "num_attention_heads": 4, "head_dim": 256,
                "num_key_value_heads": 2, "hidden_size": 512, "intermediate_size": 2048,
                "vocab_size": 262144, "hidden_size_per_layer_input": 512, "embedding_dim": 768,
                "sliding_window": 512, "rms_norm_eps": 1e-6,
                "layer_types": ["sliding_attention", "sliding_attention", "sliding_attention",
                    "sliding_attention", "sliding_attention", "full_attention"],
                "per_layer_config": {"05": {"head_dim": 512, "num_key_value_heads": 1}},
                "rope_parameters": {
                    "full_attention": {"rope_theta": 1000000.0, "rope_type": "default"},
                    "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"}}}}"#,
        )
        .expect("the test configuration parses");
        let shape = EmbeddingGemma2Shape::read(&config).expect("the configuration reads");
        assert_eq!(
            shape.attention[4],
            LayerAttention {
                sliding: true,
                head_dim: 256,
                kv_heads: 2,
                rope_base: 1e4
            }
        );
        assert_eq!(
            shape.attention[5],
            LayerAttention {
                sliding: false,
                head_dim: 512,
                kv_heads: 1,
                rope_base: 1e6
            }
        );
        let sliding = shape.attention[4].inverse_frequencies();
        let full = shape.attention[5].inverse_frequencies();
        assert_eq!((sliding.len(), full.len()), (128, 256));
        assert!((sliding[64] - 0.01).abs() < 1e-15);
        assert!((full[64] - 0.031_622_776_601_683_79).abs() < 1e-15);
        let mut head = [1.0_f32, 0.0, 0.0, 0.0];
        rotate(&mut head, 1, &[1.0, 0.01]);
        close(&head, &[1.0_f64.cos(), 0.0, 1.0_f64.sin(), 0.0], 1e-7);
    }

    /// **Attention scores are not scaled, and a full layer reads both directions.** One head of
    /// width 4 over two positions: the query `[1, 1, 0, 0]` scores the keys `[1, 0, 0, 0]` and
    /// zero at 1 and 0, so position 0 weighs the values `[1, 0, 0, 0]` and `[0, 1, 0, 0]` by
    /// `e/(e + 1) = 0.731059` and `0.268941`.
    ///
    /// Mutation caught: dividing the scores by `√d` (`0.622459`), or a causal mask (position 0
    /// would answer its own value).
    #[test]
    fn attention_is_unscaled_and_bidirectional() {
        let layer = LayerAttention {
            sliding: false,
            head_dim: 4,
            kv_heads: 1,
            rope_base: 1e4,
        };
        let query = [1.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
        let key = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        let value = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let (found, score) = attend(1, layer, 512, &query, &key, &value, 2);
        close(&found[..4], &[0.731_058_58, 0.268_941_42, 0.0, 0.0], 1e-7);
        assert_eq!(score, 1.0);
    }

    /// **The sentence embedding norms every position, projects it, means the projections, then
    /// L2-normalizes.** Two positions `[3, 4]` and `[0, 2]`, norm weight `[1, 1]`, projection
    /// `[[1, 0], [0, 1], [1, 1]]`: normed `[0.848528, 1.131371]` and `[0, 1.414213]`, projected
    /// and averaged `[0.424264, 1.272792, 1.697056]`, normalized `[0.196116, 0.588348,
    /// 0.784465]` (float64 numpy). The projection itself commutes with the mean (it is linear and
    /// has no bias); what the order decides is where the norms sit.
    ///
    /// Mutation caught: pooling the un-normed stream (`[0.267261, 0.534522, 0.801784]`), or
    /// normalizing each projected token before the mean, or norming after the projection (both
    /// `[0.178704, 0.600611, 0.779315]`).
    #[test]
    fn pooling_norms_projects_every_position_then_means_and_normalizes() {
        let projection = matrix(3, 2, &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
        let found = sentence_embedding(&[3.0, 4.0, 0.0, 2.0], 2, &[1.0, 1.0], &projection, 1e-6)
            .expect("a finite embedding");
        close(&found, &[0.196_116_15, 0.588_348_4, 0.784_464_5], 1e-6);
    }
}
