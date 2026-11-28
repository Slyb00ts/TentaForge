// =============================================================================
// File: qwen3.rs
// Description: A whole-model CPU reference for the dense Qwen3 block (QK-norm, rotate-half rotary, tied head): the last position's final hidden state and logits, in f32 storage with f64 reductions, with no device involved.
// Example: let model = Qwen3Model::load(&gguf, numeric, &mut budget)?; let hidden = model.final_hidden(&tokens)?;
// =============================================================================

//! **What this is the reference for.** TF-P02-079 serves embedding and reranking models whose GGUF
//! architecture is `qwen3`: Jina embeddings v5 (last-token pooling) and Qwen3-Reranker (the
//! `yes`/`no` logits of the last position). Both need the same thing from a forward pass — the last
//! position's hidden state after the output normalization — and the reranker also needs two rows of
//! the tied vocabulary head applied to it. This module computes exactly that, once, slowly, from the
//! file and nothing else.
//!
//! **Independent by construction (ADR-0002).** It shares no code with any backend: it depends on
//! `tenta-quant` alone, which decodes a block of a published GGUF format into the values the format
//! defines, and on this crate's own container reader. Every width comes from the file's metadata.
//! The reductions are its own: every dot product, every sum of squares and every softmax is
//! accumulated in `f64` and rounded to `f32` once at the end — a choice no device kernel of this tree
//! makes, so an agreement between the two is not an agreement of shared rounding.
//!
//! **The block, as the published model defines it** (Qwen3 dense):
//!
//! - `x = token_embd[token]`;
//! - per layer: `h = rms_norm(x) * attn_norm`; `q = Wq h`, `k = Wk h`, `v = Wv h`; each query and
//!   key head is RMS-normalized over its own width and scaled by `attn_q_norm` / `attn_k_norm`;
//!   the rotary embedding rotates the two halves of each head (element `i` with `i + d/2`) by
//!   `position * base^(-2i/d)`; causal grouped-query attention with scale `1/sqrt(d)`;
//!   `x += Wo attention`; `h = rms_norm(x) * ffn_norm`; `x += Wdown (silu(Wgate h) * Wup h)`;
//! - `hidden = rms_norm(x_last) * output_norm`; `logits = token_embd · hidden` (the head is tied
//!   to the embedding when the file carries no `output.weight`).

use std::fmt;

use tenta_quant::{
    BlockDecodeBudget, BlockInput, K_QUANT_ELEMENTS, NumericRegistry, Q6_K_BLOCK_BYTES,
    RegisteredSemanticRef, ScalarByteOrder, decode_block,
};

use crate::gguf::{
    Q5_K_BLOCK_BYTES, ReferenceGguf, ReferenceGgufError, ReferenceQuantization, ReferenceTensor,
};
use crate::safetensors::{Json, ReferenceSafetensors, ReferenceSafetensorsError};
use crate::{ReferenceError, gguf::ReferenceValue};

/// The architecture name this reference runs, as the file's `general.architecture` spells it.
pub const QWEN3_ARCHITECTURE: &str = "qwen3";

/// Every width this reference needs, read from the model's own metadata and tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen3Shape {
    pub layers: usize,
    pub hidden: usize,
    pub feed_forward: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocabulary: usize,
    pub context: usize,
    pub rope_base: f32,
    pub epsilon: f32,
    /// Whether the file carries its own `output.weight`; without one the head is the embedding.
    pub separate_head: bool,
}

impl Qwen3Shape {
    /// Reads the shape, refusing any file that is not a `qwen3` model or whose metadata and tensors
    /// disagree about a width.
    pub fn read(model: &ReferenceGguf) -> Result<Self, Qwen3Error> {
        let architecture = match model.metadata("general.architecture") {
            Some(ReferenceValue::Text(name)) => name.clone(),
            _ => return Err(Qwen3Error::MissingMetadata("general.architecture")),
        };
        if architecture != QWEN3_ARCHITECTURE {
            return Err(Qwen3Error::UnexpectedArchitecture(architecture));
        }
        let unsigned = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_usize)
                .ok_or(Qwen3Error::MissingMetadata(key))
        };
        let float = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_f32)
                .ok_or(Qwen3Error::MissingMetadata(key))
        };
        let layers = unsigned("qwen3.block_count")?;
        let hidden = unsigned("qwen3.embedding_length")?;
        let feed_forward = unsigned("qwen3.feed_forward_length")?;
        let query_heads = unsigned("qwen3.attention.head_count")?;
        let kv_heads = unsigned("qwen3.attention.head_count_kv")?;
        let head_dim = unsigned("qwen3.attention.key_length")?;
        let value_dim = unsigned("qwen3.attention.value_length")?;
        let context = unsigned("qwen3.context_length")?;
        let rope_base = float("qwen3.rope.freq_base")?;
        let epsilon = float("qwen3.attention.layer_norm_rms_epsilon")?;
        let embedding = model.tensor("token_embd.weight")?;
        let vocabulary = embedding.rows()?;
        if layers == 0
            || hidden == 0
            || query_heads == 0
            || kv_heads == 0
            || head_dim == 0
            || head_dim % 2 != 0
            || value_dim != head_dim
            || query_heads % kv_heads != 0
            || embedding.columns()? != hidden
            || !(rope_base.is_finite() && rope_base > 0.0)
            || !(epsilon.is_finite() && epsilon > 0.0)
        {
            return Err(Qwen3Error::InconsistentShape);
        }
        let separate_head = model.tensor("output.weight").is_ok();
        Ok(Self {
            layers,
            hidden,
            feed_forward,
            query_heads,
            kv_heads,
            head_dim,
            vocabulary,
            context,
            rope_base,
            epsilon,
            separate_head,
        })
    }

    /// Elements of the concatenated query heads.
    #[must_use]
    pub const fn query_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    /// Elements of the concatenated key (or value) heads.
    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// The decode budget a whole-model load of this shape needs: every quantized block of every
    /// matrix and the embedding table, decoded once.
    pub fn load_budget(&self) -> Result<tenta_quant::BlockDecodeLimits, Qwen3Error> {
        let overflow = || Qwen3Error::Reference(ReferenceError::SizeOverflow);
        let product = |left: usize, right: usize| left.checked_mul(right).ok_or_else(overflow);
        let per_layer = product(self.hidden, self.query_width())?
            .checked_add(
                product(self.hidden, self.kv_width())?
                    .checked_mul(2)
                    .ok_or_else(overflow)?,
            )
            .and_then(|value| value.checked_add(self.query_width() * self.hidden))
            .and_then(|value| value.checked_add(3 * self.hidden * self.feed_forward))
            .ok_or_else(overflow)?;
        let heads = if self.separate_head { 2 } else { 1 };
        let elements = product(per_layer, self.layers)?
            .checked_add(product(product(self.hidden, self.vocabulary)?, heads)?)
            .ok_or_else(overflow)?;
        let blocks = u64::try_from(elements.div_ceil(K_QUANT_ELEMENTS)).map_err(|_| overflow())?;
        Ok(tenta_quant::BlockDecodeLimits {
            blocks,
            input_bytes: blocks
                .checked_mul(Q6_K_BLOCK_BYTES as u64)
                .ok_or_else(overflow)?,
            output_elements: blocks
                .checked_mul(K_QUANT_ELEMENTS as u64)
                .ok_or_else(overflow)?,
        })
    }
}

/// The two registered K-quant storages this reference decodes, and the registry that owns them.
pub struct Qwen3Numeric<'a> {
    pub registry: &'a NumericRegistry,
    pub q5_k: &'a RegisteredSemanticRef,
    pub q6_k: &'a RegisteredSemanticRef,
}

/// One block's dequantized weights, row-major: `rows` rows of `columns` values.
pub(crate) struct Matrix {
    pub(crate) rows: usize,
    pub(crate) columns: usize,
    pub(crate) values: Vec<f32>,
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// A whole Qwen3 model, dequantized once into `f32`.
pub struct Qwen3Model {
    shape: Qwen3Shape,
    embedding: Matrix,
    head: Option<Matrix>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
}

impl Qwen3Model {
    /// Reads and dequantizes every tensor the forward pass reads.
    pub fn load(
        model: &ReferenceGguf,
        numeric: &Qwen3Numeric<'_>,
        budget: &mut BlockDecodeBudget,
    ) -> Result<Self, Qwen3Error> {
        let shape = Qwen3Shape::read(model)?;
        numeric
            .registry
            .require_standard_block_storage(numeric.q5_k, "gguf-q5-k")
            .map_err(ReferenceError::from)?;
        numeric
            .registry
            .require_standard_block_storage(numeric.q6_k, "gguf-q6-k")
            .map_err(ReferenceError::from)?;
        let mut decoder = WeightDecoder { numeric, budget };
        let embedding =
            decoder.matrix(model, "token_embd.weight", shape.hidden, shape.vocabulary)?;
        let head = if shape.separate_head {
            Some(decoder.matrix(model, "output.weight", shape.hidden, shape.vocabulary)?)
        } else {
            None
        };
        let output_norm = vector(model, "output_norm.weight", shape.hidden)?;
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            layers.push(Layer {
                attn_norm: vector(model, &name("attn_norm"), shape.hidden)?,
                ffn_norm: vector(model, &name("ffn_norm"), shape.hidden)?,
                q_norm: vector(model, &name("attn_q_norm"), shape.head_dim)?,
                k_norm: vector(model, &name("attn_k_norm"), shape.head_dim)?,
                query: decoder.matrix(model, &name("attn_q"), shape.hidden, shape.query_width())?,
                key: decoder.matrix(model, &name("attn_k"), shape.hidden, shape.kv_width())?,
                value: decoder.matrix(model, &name("attn_v"), shape.hidden, shape.kv_width())?,
                output: decoder.matrix(
                    model,
                    &name("attn_output"),
                    shape.query_width(),
                    shape.hidden,
                )?,
                gate: decoder.matrix(model, &name("ffn_gate"), shape.hidden, shape.feed_forward)?,
                up: decoder.matrix(model, &name("ffn_up"), shape.hidden, shape.feed_forward)?,
                down: decoder.matrix(model, &name("ffn_down"), shape.feed_forward, shape.hidden)?,
            });
        }
        Ok(Self {
            shape,
            embedding,
            head,
            output_norm,
            layers,
        })
    }

    /// **Reads a Hugging Face Qwen3 directory** — `config.json` and its safetensors — widening every
    /// BF16, F16 or F32 tensor to `f32` (TF-P02-079 slice 4). Tensor names are the published ones,
    /// with or without the `model.` prefix a `Qwen3ForCausalLM` export carries; without an
    /// `lm_head.weight`, or with `tie_word_embeddings`, the head is the embedding.
    pub fn from_safetensors(model: &ReferenceSafetensors) -> Result<Self, Qwen3Error> {
        let config = |key: &'static str| model.config_usize(key).map_err(Qwen3Error::from);
        let prefix = if model.has("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };
        let embedding_name = format!("{prefix}embed_tokens.weight");
        let embedding_shape =
            model.logical_shape(&embedding_name, model.config_usize("hidden_size")?)?;
        let rope_base = model
            .config()
            .get("rope_theta")
            .and_then(Json::as_f64)
            .or_else(|| {
                model
                    .config()
                    .get("rope_parameters")
                    .and_then(|parameters| parameters.get("rope_theta"))
                    .and_then(Json::as_f64)
            })
            .ok_or(Qwen3Error::MissingMetadata("rope_theta"))? as f32;
        let tied = model
            .config()
            .get("tie_word_embeddings")
            .and_then(Json::as_bool)
            .unwrap_or(false);
        let shape = Qwen3Shape {
            layers: config("num_hidden_layers")?,
            hidden: config("hidden_size")?,
            feed_forward: config("intermediate_size")?,
            query_heads: config("num_attention_heads")?,
            kv_heads: config("num_key_value_heads")?,
            head_dim: config("head_dim")?,
            vocabulary: embedding_shape.first().copied().unwrap_or(0),
            context: config("max_position_embeddings")?,
            rope_base,
            epsilon: model.config_f64("rms_norm_eps")? as f32,
            separate_head: !tied && model.has("lm_head.weight"),
        };
        if shape.layers == 0
            || shape.query_heads == 0
            || shape.kv_heads == 0
            || !shape.head_dim.is_multiple_of(2)
            || !shape.query_heads.is_multiple_of(shape.kv_heads)
            || embedding_shape != [shape.vocabulary, shape.hidden]
            || !(rope_base.is_finite() && rope_base > 0.0)
        {
            return Err(Qwen3Error::InconsistentShape);
        }
        let matrix = |name: &str, columns: usize, rows: usize| -> Result<Matrix, Qwen3Error> {
            Ok(Matrix {
                rows,
                columns,
                values: model.read(name, &[rows, columns])?,
            })
        };
        let vector = |name: &str, length: usize| -> Result<Vec<f32>, Qwen3Error> {
            Ok(model.vector(name, length)?)
        };
        let embedding = matrix(&embedding_name, shape.hidden, shape.vocabulary)?;
        let head = if shape.separate_head {
            Some(matrix("lm_head.weight", shape.hidden, shape.vocabulary)?)
        } else {
            None
        };
        let output_norm = vector(&format!("{prefix}norm.weight"), shape.hidden)?;
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("{prefix}layers.{layer}.{part}.weight");
            layers.push(Layer {
                attn_norm: vector(&name("input_layernorm"), shape.hidden)?,
                ffn_norm: vector(&name("post_attention_layernorm"), shape.hidden)?,
                q_norm: vector(&name("self_attn.q_norm"), shape.head_dim)?,
                k_norm: vector(&name("self_attn.k_norm"), shape.head_dim)?,
                query: matrix(&name("self_attn.q_proj"), shape.hidden, shape.query_width())?,
                key: matrix(&name("self_attn.k_proj"), shape.hidden, shape.kv_width())?,
                value: matrix(&name("self_attn.v_proj"), shape.hidden, shape.kv_width())?,
                output: matrix(&name("self_attn.o_proj"), shape.query_width(), shape.hidden)?,
                gate: matrix(&name("mlp.gate_proj"), shape.hidden, shape.feed_forward)?,
                up: matrix(&name("mlp.up_proj"), shape.hidden, shape.feed_forward)?,
                down: matrix(&name("mlp.down_proj"), shape.feed_forward, shape.hidden)?,
            });
        }
        Ok(Self {
            shape,
            embedding,
            head,
            output_norm,
            layers,
        })
    }

    /// **Rounds every weight matrix through Q8_0 and back** (embedding, projections, feed-forward
    /// and a separate head; norms stay as read), so this model computes what one served as Q8_0
    /// would, in the same `f32`/`f64` arithmetic (TF-P02-079 slice 4, PM decision 1).
    pub fn round_weights_q8_0(&mut self) -> Result<(), Qwen3Error> {
        self.round_weights_q8_0_keeping(&[])
    }

    /// [`Self::round_weights_q8_0`], keeping the matrices of the named roles as stored —
    /// `embedding`, `head`, `query`, `key`, `value`, `output`, `gate`, `up`, `down` — to measure
    /// which ones a model needs at 16 bits.
    pub fn round_weights_q8_0_keeping(&mut self, kept: &[&str]) -> Result<(), Qwen3Error> {
        let keep = |role: &str| kept.contains(&role);
        let mut matrices: Vec<&mut Matrix> = Vec::new();
        if !keep("embedding") {
            matrices.push(&mut self.embedding);
        }
        if let Some(head) = &mut self.head
            && !keep("head")
        {
            matrices.push(head);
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
    pub const fn shape(&self) -> &Qwen3Shape {
        &self.shape
    }

    /// **The last position's hidden state after the output normalization**, for `tokens` run as a
    /// whole sequence from position zero.
    pub fn final_hidden(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        let last = tokens
            .len()
            .checked_sub(1)
            .ok_or(Qwen3Error::InvalidInputLength(0))?;
        self.hidden_at(tokens, &[last])?
            .pop()
            .ok_or(Qwen3Error::InconsistentShape)
    }

    /// **The hidden state after the output normalization at each of `positions`**, for `tokens`
    /// run as one sequence from position zero — what a listwise reranker reads at its marker
    /// tokens (TF-P02-079 slice 4).
    pub fn hidden_at(
        &self,
        tokens: &[u32],
        positions: &[usize],
    ) -> Result<Vec<Vec<f32>>, Qwen3Error> {
        let shape = &self.shape;
        let rows = self.residual_rows(tokens)?;
        positions
            .iter()
            .map(|position| {
                if *position >= tokens.len() {
                    return Err(Qwen3Error::InvalidInputLength(*position));
                }
                let mut output =
                    rows[position * shape.hidden..(position + 1) * shape.hidden].to_vec();
                rms_in_place(&mut output, &self.output_norm, shape.epsilon);
                if output.iter().any(|value| !value.is_finite()) {
                    return Err(Qwen3Error::Reference(ReferenceError::NonFiniteOutput));
                }
                Ok(output)
            })
            .collect()
    }

    /// The residual stream of every position after the last block, before the output norm.
    fn residual_rows(&self, tokens: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        let shape = &self.shape;
        let count = tokens.len();
        if count == 0 || count > shape.context {
            return Err(Qwen3Error::InvalidInputLength(count));
        }
        let mut hidden = Vec::with_capacity(count * shape.hidden);
        for token in tokens {
            let row =
                usize::try_from(*token).map_err(|_| Qwen3Error::TokenOutsideVocabulary(*token))?;
            if row >= shape.vocabulary {
                return Err(Qwen3Error::TokenOutsideVocabulary(*token));
            }
            hidden.extend_from_slice(self.embedding.row(row));
        }
        for layer in &self.layers {
            let normed = rms_rows(&hidden, shape.hidden, &layer.attn_norm, shape.epsilon);
            let mut query = project(&layer.query, &normed, count);
            let mut key = project(&layer.key, &normed, count);
            let value = project(&layer.value, &normed, count);
            for position in 0..count {
                for head in 0..shape.query_heads {
                    let start = position * shape.query_width() + head * shape.head_dim;
                    let span = &mut query[start..start + shape.head_dim];
                    rms_in_place(span, &layer.q_norm, shape.epsilon);
                    rotate_half(span, position, shape.rope_base);
                }
                for head in 0..shape.kv_heads {
                    let start = position * shape.kv_width() + head * shape.head_dim;
                    let span = &mut key[start..start + shape.head_dim];
                    rms_in_place(span, &layer.k_norm, shape.epsilon);
                    rotate_half(span, position, shape.rope_base);
                }
            }
            let attended = causal_attention(shape, &query, &key, &value, count);
            let mixed = project(&layer.output, &attended, count);
            add_in_place(&mut hidden, &mixed);
            let normed = rms_rows(&hidden, shape.hidden, &layer.ffn_norm, shape.epsilon);
            let gate = project(&layer.gate, &normed, count);
            let up = project(&layer.up, &normed, count);
            let activated: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| {
                    let gate = f64::from(*gate);
                    (gate / (1.0 + (-gate).exp()) * f64::from(*up)) as f32
                })
                .collect();
            let projected = project(&layer.down, &activated, count);
            add_in_place(&mut hidden, &projected);
        }
        Ok(hidden)
    }

    /// The logits at `ids`, for a hidden state [`Self::final_hidden`] answered: the head's rows
    /// for those ids, each dotted with the hidden state in `f64`.
    pub fn logits_at(&self, hidden: &[f32], ids: &[u32]) -> Result<Vec<f32>, Qwen3Error> {
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        if hidden.len() != head.columns {
            return Err(Qwen3Error::InconsistentShape);
        }
        ids.iter()
            .map(|id| {
                let row =
                    usize::try_from(*id).map_err(|_| Qwen3Error::TokenOutsideVocabulary(*id))?;
                if row >= head.rows {
                    return Err(Qwen3Error::TokenOutsideVocabulary(*id));
                }
                Ok(dot(head.row(row), hidden) as f32)
            })
            .collect()
    }

    /// The token the whole head ranks first for a hidden state, and its logit: a sanity read beside
    /// the selected logits, never a score.
    pub fn argmax(&self, hidden: &[f32]) -> Result<(u32, f32), Qwen3Error> {
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        if hidden.len() != head.columns {
            return Err(Qwen3Error::InconsistentShape);
        }
        let mut best = (0_u32, f64::NEG_INFINITY);
        for row in 0..head.rows {
            let logit = dot(head.row(row), hidden);
            if logit > best.1 {
                best = (
                    u32::try_from(row).map_err(|_| Qwen3Error::InconsistentShape)?,
                    logit,
                );
            }
        }
        Ok((best.0, best.1 as f32))
    }
}

/// **jina-reranker-v3's projector**: `linear2 · relu(linear1 · hidden)`, 1024 → 512 → 512, from
/// the model's own `projector.0.weight` and `projector.2.weight` or the MLX export's
/// `linear1.weight` and `linear2.weight`, every product in `f64`.
pub struct Projector {
    first: Matrix,
    second: Matrix,
}

impl Projector {
    /// Reads the projector from `model`, under either export's names.
    pub fn from_safetensors(model: &ReferenceSafetensors) -> Result<Self, Qwen3Error> {
        let (first, second) = if model.has("projector.0.weight") {
            ("projector.0.weight", "projector.2.weight")
        } else {
            ("linear1.weight", "linear2.weight")
        };
        let read = |name: &str| -> Result<Matrix, Qwen3Error> {
            let shape = model.tensor(name)?.shape.clone();
            let [rows, columns] = shape[..] else {
                return Err(Qwen3Error::InconsistentShape);
            };
            Ok(Matrix {
                rows,
                columns,
                values: model.read(name, &[rows, columns])?,
            })
        };
        let first = read(first)?;
        let second = read(second)?;
        if second.columns != first.rows {
            return Err(Qwen3Error::InconsistentShape);
        }
        Ok(Self { first, second })
    }

    /// The projected vector of one hidden state.
    pub fn project(&self, hidden: &[f32]) -> Result<Vec<f32>, Qwen3Error> {
        if hidden.len() != self.first.columns {
            return Err(Qwen3Error::InconsistentShape);
        }
        let inner: Vec<f32> = (0..self.first.rows)
            .map(|row| dot(self.first.row(row), hidden).max(0.0) as f32)
            .collect();
        Ok((0..self.second.rows)
            .map(|row| dot(self.second.row(row), &inner) as f32)
            .collect())
    }
}

/// **The L2-normalized first `dimensions` elements of a pooled vector**: Matryoshka truncation is
/// "truncate, then normalize", which equals normalizing, truncating and normalizing again.
pub fn truncate_and_normalize(pooled: &[f32], dimensions: usize) -> Result<Vec<f32>, Qwen3Error> {
    if dimensions == 0 || dimensions > pooled.len() {
        return Err(Qwen3Error::InconsistentShape);
    }
    let kept = &pooled[..dimensions];
    let norm = kept
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        .sqrt();
    if !(norm.is_finite() && norm > 0.0) {
        return Err(Qwen3Error::Reference(ReferenceError::NonFiniteOutput));
    }
    Ok(kept
        .iter()
        .map(|value| (f64::from(*value) / norm) as f32)
        .collect())
}

/// **The Qwen3-Reranker score**: the two-way softmax of the `yes` and `no` logits, `σ(ℓ_yes − ℓ_no)`.
#[must_use]
pub fn yes_no_score(yes: f32, no: f32) -> f64 {
    1.0 / (1.0 + (f64::from(no) - f64::from(yes)).exp())
}

/// The cosine of two vectors, in `f64`.
#[must_use]
pub fn cosine(left: &[f32], right: &[f32]) -> f64 {
    let product = dot(left, right);
    let left_norm = dot(left, left).sqrt();
    let right_norm = dot(right, right).sqrt();
    product / (left_norm * right_norm)
}

impl Matrix {
    pub(crate) fn row(&self, index: usize) -> &[f32] {
        &self.values[index * self.columns..(index + 1) * self.columns]
    }
}

struct WeightDecoder<'a, 'b> {
    numeric: &'a Qwen3Numeric<'a>,
    budget: &'b mut BlockDecodeBudget,
}

impl WeightDecoder<'_, '_> {
    /// Reads and dequantizes one weight tensor of `columns` by `rows`, refusing any other shape.
    fn matrix(
        &mut self,
        model: &ReferenceGguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<Matrix, Qwen3Error> {
        let tensor = model.tensor(name)?;
        expect_shape(tensor, columns, rows)?;
        let bytes = model.read_rows(tensor, 0, rows)?;
        let row_bytes = tensor.quantization.row_bytes(columns)?;
        let mut values = vec![0.0_f32; rows * columns];
        for (row, source) in values
            .chunks_mut(columns)
            .zip(bytes.chunks_exact(row_bytes))
        {
            self.decode_row(tensor.quantization, source, row)?;
        }
        Ok(Matrix {
            rows,
            columns,
            values,
        })
    }

    fn decode_row(
        &mut self,
        format: ReferenceQuantization,
        source: &[u8],
        row: &mut [f32],
    ) -> Result<(), Qwen3Error> {
        let (storage, name, block_bytes) = match format {
            ReferenceQuantization::F32 => {
                for (slot, word) in row.iter_mut().zip(source.as_chunks::<4>().0.iter()) {
                    *slot = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                }
                return Ok(());
            }
            ReferenceQuantization::Q5K => (self.numeric.q5_k, "gguf-q5-k", Q5_K_BLOCK_BYTES),
            ReferenceQuantization::Q6K => (self.numeric.q6_k, "gguf-q6-k", Q6_K_BLOCK_BYTES),
            other => return Err(Qwen3Error::UnexpectedTensorFormat(other)),
        };
        self.numeric
            .registry
            .require_standard_block_storage(storage, name)
            .map_err(ReferenceError::from)?;
        for (slot, block) in row
            .chunks_mut(K_QUANT_ELEMENTS)
            .zip(source.chunks_exact(block_bytes))
        {
            let mut bits = [0_u32; K_QUANT_ELEMENTS];
            decode_block(
                self.numeric.registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits,
                self.budget,
            )
            .map_err(ReferenceError::from)?;
            for (value, word) in slot.iter_mut().zip(bits) {
                *value = f32::from_bits(word);
            }
        }
        Ok(())
    }
}

fn vector(model: &ReferenceGguf, name: &str, width: usize) -> Result<Vec<f32>, Qwen3Error> {
    let tensor = model.tensor(name)?;
    expect_shape(tensor, width, 1)?;
    if tensor.quantization != ReferenceQuantization::F32 {
        return Err(Qwen3Error::UnexpectedTensorFormat(tensor.quantization));
    }
    let bytes = model.read_rows(tensor, 0, 1)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

fn expect_shape(tensor: &ReferenceTensor, columns: usize, rows: usize) -> Result<(), Qwen3Error> {
    if tensor.columns()? != columns || tensor.rows()? != rows {
        return Err(Qwen3Error::TensorShape {
            tensor: tensor.name.clone(),
            expected: (columns, rows),
            actual: (tensor.columns()?, tensor.rows()?),
        });
    }
    Ok(())
}

/// `Σ left[i]·right[i]`, accumulated in `f64`.
pub(crate) fn dot(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(left, right)| f64::from(*left) * f64::from(*right))
        .sum()
}

/// RMS normalization of one span in place, scaled by `weight`, with the mean square in `f64`.
pub(crate) fn rms_in_place(span: &mut [f32], weight: &[f32], epsilon: f32) {
    let mean = span
        .iter()
        .map(|value| f64::from(*value) * f64::from(*value))
        .sum::<f64>()
        / span.len() as f64;
    let inverse = 1.0 / (mean + f64::from(epsilon)).sqrt();
    for (value, scale) in span.iter_mut().zip(weight) {
        *value = (f64::from(*value) * inverse * f64::from(*scale)) as f32;
    }
}

pub(crate) fn rms_rows(rows: &[f32], width: usize, weight: &[f32], epsilon: f32) -> Vec<f32> {
    let mut output = rows.to_vec();
    for row in output.chunks_mut(width) {
        rms_in_place(row, weight, epsilon);
    }
    output
}

/// The rotate-half rotary embedding: element `i` pairs with `i + d/2` and both turn by
/// `position * base^(-2i/d)`, computed in `f64`.
fn rotate_half(head: &mut [f32], position: usize, base: f32) {
    let half = head.len() / 2;
    for index in 0..half {
        let exponent = -2.0 * index as f64 / head.len() as f64;
        let angle = position as f64 * f64::from(base).powf(exponent);
        let (sin, cos) = angle.sin_cos();
        let first = f64::from(head[index]);
        let second = f64::from(head[index + half]);
        head[index] = (first * cos - second * sin) as f32;
        head[index + half] = (first * sin + second * cos) as f32;
    }
}

pub(crate) fn add_in_place(target: &mut [f32], addend: &[f32]) {
    for (value, add) in target.iter_mut().zip(addend) {
        *value = (f64::from(*value) + f64::from(*add)) as f32;
    }
}

/// `output[token][row] = matrix[row] · input[token]`, one band of rows per worker.
pub(crate) fn project(matrix: &Matrix, input: &[f32], count: usize) -> Vec<f32> {
    let rows = matrix.rows;
    let columns = matrix.columns;
    let mut by_row = vec![0.0_f32; rows * count];
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(rows)
        .max(1);
    let per_worker = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        for (band, slice) in by_row.chunks_mut(per_worker * count).enumerate() {
            scope.spawn(move || {
                for (offset, destination) in slice.chunks_mut(count).enumerate() {
                    let row = matrix.row(band * per_worker + offset);
                    for (token, slot) in destination.iter_mut().enumerate() {
                        *slot = dot(row, &input[token * columns..(token + 1) * columns]) as f32;
                    }
                }
            });
        }
    });
    let mut output = vec![0.0_f32; count * rows];
    for row in 0..rows {
        for token in 0..count {
            output[token * rows + row] = by_row[row * count + token];
        }
    }
    output
}

/// **`sums[lane] = Σ_position weights[position] · value[position * stride + offset + lane]`**, every
/// lane accumulated in `f64` from zero in position order.
///
/// Every lane keeps its own ordered sum over the positions; only the walk changes. The lanes were
/// summed one after another, each reading one `f32` out of every position's row of values — a
/// stride of `stride` floats a read. Here the positions are the outer loop and a position's lanes
/// are read together from one contiguous run, each lane still adding position 0, then 1, then 2 to
/// a sum that starts at zero, so every sum is the same sequence of the same `f64` operations.
fn weighted_values(weights: &[f64], value: &[f32], stride: usize, offset: usize, sums: &mut [f64]) {
    sums.fill(0.0);
    let lanes = sums.len();
    for (position, weight) in weights.iter().enumerate() {
        let start = position * stride + offset;
        for (sum, lane) in sums.iter_mut().zip(&value[start..start + lanes]) {
            *sum += weight * f64::from(*lane);
        }
    }
}

/// Causal grouped-query attention over every position, with the softmax in `f64`.
fn causal_attention(
    shape: &Qwen3Shape,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    count: usize,
) -> Vec<f32> {
    let group = shape.query_heads / shape.kv_heads;
    let scale = 1.0 / (shape.head_dim as f64).sqrt();
    let mut output = vec![0.0_f32; count * shape.query_width()];
    let mut sums = vec![0.0_f64; shape.head_dim];
    for position in 0..count {
        for head in 0..shape.query_heads {
            let kv_head = head / group;
            let q_start = position * shape.query_width() + head * shape.head_dim;
            let q = &query[q_start..q_start + shape.head_dim];
            let scores: Vec<f64> = (0..=position)
                .map(|other| {
                    let k_start = other * shape.kv_width() + kv_head * shape.head_dim;
                    dot(q, &key[k_start..k_start + shape.head_dim]) * scale
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = weights.iter().sum();
            weighted_values(
                &weights,
                value,
                shape.kv_width(),
                kv_head * shape.head_dim,
                &mut sums,
            );
            for (slot, sum) in output[q_start..q_start + shape.head_dim]
                .iter_mut()
                .zip(&sums)
            {
                *slot = (*sum / total) as f32;
            }
        }
    }
    output
}

#[derive(Debug)]
pub enum Qwen3Error {
    Gguf(ReferenceGgufError),
    Safetensors(ReferenceSafetensorsError),
    Reference(ReferenceError),
    MissingMetadata(&'static str),
    UnexpectedArchitecture(String),
    InconsistentShape,
    UnexpectedTensorFormat(ReferenceQuantization),
    TensorShape {
        tensor: String,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    InvalidInputLength(usize),
    TokenOutsideVocabulary(u32),
}

impl fmt::Display for Qwen3Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(error) => write!(formatter, "{error}"),
            Self::Safetensors(error) => write!(formatter, "{error}"),
            Self::Reference(error) => write!(formatter, "{error:?}"),
            Self::MissingMetadata(key) => write!(formatter, "the file declares no `{key}`"),
            Self::UnexpectedArchitecture(name) => {
                write!(
                    formatter,
                    "the file is `{name}`, not `{QWEN3_ARCHITECTURE}`"
                )
            }
            Self::InconsistentShape => {
                write!(
                    formatter,
                    "the file's metadata and tensors disagree about a width"
                )
            }
            Self::UnexpectedTensorFormat(format) => {
                write!(
                    formatter,
                    "a tensor is stored as {format:?}, which this reference does not read"
                )
            }
            Self::TensorShape {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "`{tensor}` is {actual:?} (columns, rows), not {expected:?}"
            ),
            Self::InvalidInputLength(count) => {
                write!(
                    formatter,
                    "an input of {count} tokens is outside the model's context"
                )
            }
            Self::TokenOutsideVocabulary(token) => {
                write!(formatter, "token {token} is outside the vocabulary")
            }
        }
    }
}

impl std::error::Error for Qwen3Error {}

impl From<ReferenceSafetensorsError> for Qwen3Error {
    fn from(error: ReferenceSafetensorsError) -> Self {
        Self::Safetensors(error)
    }
}

impl From<ReferenceGgufError> for Qwen3Error {
    fn from(error: ReferenceGgufError) -> Self {
        Self::Gguf(error)
    }
}

impl From<ReferenceError> for Qwen3Error {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rotary_turns_the_two_halves_and_is_the_identity_at_position_zero() {
        let mut head = [1.0_f32, 2.0, 3.0, 4.0];
        rotate_half(&mut head, 0, 10_000.0);
        assert_eq!(head, [1.0, 2.0, 3.0, 4.0]);
        // At position one, element 0 pairs with element 2 and turns by one radian (frequency one);
        // element 1 pairs with element 3 and turns by 1/100 radian (base^(-1/2)).
        let mut head = [1.0_f32, 0.0, 0.0, 1.0];
        rotate_half(&mut head, 1, 10_000.0);
        let (sin, cos) = 1.0_f64.sin_cos();
        assert!((f64::from(head[0]) - cos).abs() < 1e-7);
        assert!((f64::from(head[2]) - sin).abs() < 1e-7);
        let (sin, cos) = 0.01_f64.sin_cos();
        assert!((f64::from(head[1]) + sin).abs() < 1e-7);
        assert!((f64::from(head[3]) - cos).abs() < 1e-7);
    }

    #[test]
    fn rms_normalization_matches_a_hand_calculated_span() {
        let mut span = [3.0_f32, 4.0];
        rms_in_place(&mut span, &[2.0, 0.5], 1.0);
        let inverse = 1.0 / (12.5_f64 + 1.0).sqrt();
        assert!((f64::from(span[0]) - 6.0 * inverse).abs() < 1e-6);
        assert!((f64::from(span[1]) - 2.0 * inverse).abs() < 1e-6);
    }

    #[test]
    fn a_single_position_attends_only_to_itself() {
        let shape = Qwen3Shape {
            layers: 1,
            hidden: 4,
            feed_forward: 4,
            query_heads: 2,
            kv_heads: 1,
            head_dim: 2,
            vocabulary: 4,
            context: 8,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            separate_head: false,
        };
        let query = [1.0, 0.0, 0.0, 1.0];
        let key = [0.5, 0.5];
        let value = [3.0, -2.0];
        let output = causal_attention(&shape, &query, &key, &value, 1);
        assert_eq!(output, vec![3.0, -2.0, 3.0, -2.0]);
    }

    /// The sums as they were before TF-P02-091: each lane walked the positions alone, reading one
    /// value out of every position's row. Kept here as the control the contiguous walk is held to
    /// bit for bit; it is not a second road in production source. `reversed` sums the positions in
    /// the opposite order, which is what a careless reordering would be: a control that proves the
    /// comparison can tell a changed sum from an unchanged one.
    fn lane_by_lane(
        weights: &[f64],
        value: &[f32],
        stride: usize,
        offset: usize,
        lanes: usize,
        reversed: bool,
    ) -> Vec<f64> {
        (0..lanes)
            .map(|element| {
                let mut sum = 0.0_f64;
                let mut add = |other: usize| {
                    sum += weights[other] * f64::from(value[other * stride + offset + element]);
                };
                if reversed {
                    (0..weights.len()).rev().for_each(&mut add);
                } else {
                    (0..weights.len()).for_each(&mut add);
                }
                sum
            })
            .collect()
    }

    fn attention_shape(query_heads: usize, kv_heads: usize, head_dim: usize) -> Qwen3Shape {
        Qwen3Shape {
            layers: 1,
            hidden: query_heads * head_dim,
            feed_forward: 4,
            query_heads,
            kv_heads,
            head_dim,
            vocabulary: 4,
            context: 4096,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            separate_head: false,
        }
    }

    /// Deterministic `f32`s over a wide range, with signs, zeros of both signs and subnormals.
    fn pseudo_random(seed: u64, count: usize) -> Vec<f32> {
        let mut state = seed;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                match state % 17 {
                    0 => 0.0,
                    1 => -0.0,
                    2 => f32::from_bits((state >> 32) as u32 & 0x007f_ffff),
                    _ => {
                        let unit = (state >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
                        unit * 10f32.powi((state % 7) as i32 - 3)
                    }
                }
            })
            .collect()
    }

    /// Scores of the order of one, so that the softmax weights are spread over many positions and
    /// the sums have many terms of comparable size.
    fn moderate(seed: u64, count: usize) -> Vec<f32> {
        pseudo_random(seed, count)
            .into_iter()
            .map(|value| value.clamp(-1.0, 1.0) * 0.25)
            .collect()
    }

    fn f64_bits(values: &[f64]) -> Vec<u64> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    /// Softmax-like weights over `positions`, spread over many positions of comparable size.
    fn spread_weights(seed: u64, positions: usize) -> Vec<f64> {
        moderate(seed, positions)
            .into_iter()
            .map(|score| f64::from(score * 4.0).exp())
            .collect()
    }

    /// **The contiguous walk is the lane-by-lane one, bit for bit, in the `f64` sums themselves** —
    /// not only after the cast to `f32`, which would hide a changed sum behind its own rounding —
    /// over the head widths and strides the models use and sums of hundreds of terms.
    #[test]
    fn contiguous_value_reads_are_bit_identical_to_the_lane_by_lane_sum() {
        for (lanes, kv_heads, positions, seed) in [
            (2, 1, 1, 1),
            (8, 2, 17, 2),
            (64, 8, 96, 3),
            (128, 8, 257, 4),
            (128, 2, 1_000, 5),
        ] {
            let stride = kv_heads * lanes;
            let value = pseudo_random(seed + 200, positions * stride);
            let weights = spread_weights(seed, positions);
            for kv_head in 0..kv_heads {
                let offset = kv_head * lanes;
                let expected = lane_by_lane(&weights, &value, stride, offset, lanes, false);
                let mut sums = vec![f64::NAN; lanes];
                weighted_values(&weights, &value, stride, offset, &mut sums);
                assert_eq!(
                    f64_bits(&sums),
                    f64_bits(&expected),
                    "lanes {lanes} kv heads {kv_heads} positions {positions} head {kv_head}"
                );
            }
        }
    }

    /// **The comparison is able to fail**: the same sums taken in the opposite position order differ
    /// in some bit on data of this kind, so an identical result above is evidence and not a blind
    /// comparison.
    #[test]
    fn a_reversed_position_order_is_seen_by_the_bit_comparison() {
        let (lanes, positions) = (128, 257);
        let value = pseudo_random(204, positions * lanes);
        let weights = spread_weights(4, positions);
        let forward = lane_by_lane(&weights, &value, lanes, 0, lanes, false);
        let reversed = lane_by_lane(&weights, &value, lanes, 0, lanes, true);
        assert_ne!(f64_bits(&reversed), f64_bits(&forward));
    }

    /// Diagnostic, not a gate (TF-P02-091): ten alternating trials of the lane-by-lane sum and the
    /// contiguous one over the sums of a 4096-position prompt at a head of 128 lanes with eight key
    /// heads, the shape the Qwen3 encoders attend with. Run by hand:
    /// `cargo test --release -p tenta-reference --lib diagnostic_value_sum_timing -- --ignored --nocapture`.
    #[test]
    #[ignore = "diagnostic timing, run by hand in a release build"]
    fn diagnostic_value_sum_timing() {
        let (lanes, kv_heads, positions) = (128, 8, 4_096);
        let stride = kv_heads * lanes;
        let value = pseudo_random(9, positions * stride);
        let weights = spread_weights(9, positions);
        let mut sums = vec![0.0_f64; lanes];
        let repeat = 8;
        let (mut old, mut new) = (Vec::new(), Vec::new());
        for _ in 0..10 {
            let started = std::time::Instant::now();
            let mut sink = 0.0_f64;
            for kv_head in 0..repeat {
                let sums = lane_by_lane(
                    &weights,
                    &value,
                    stride,
                    kv_head % kv_heads * lanes,
                    lanes,
                    false,
                );
                sink += sums[0];
            }
            old.push(started.elapsed().as_secs_f64() * 1e3);
            let started = std::time::Instant::now();
            for kv_head in 0..repeat {
                weighted_values(
                    &weights,
                    &value,
                    stride,
                    kv_head % kv_heads * lanes,
                    &mut sums,
                );
                sink += sums[0];
            }
            new.push(started.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(sink);
        }
        let median = |values: &mut Vec<f64>| {
            values.sort_by(f64::total_cmp);
            (values[0], values[4] / 2.0 + values[5] / 2.0, values[9])
        };
        println!(
            "lane_by_lane  ms min/median/max over {repeat} sums: {:?}",
            median(&mut old)
        );
        println!(
            "contiguous    ms min/median/max over {repeat} sums: {:?}",
            median(&mut new)
        );
    }

    /// The whole attention still answers: one position attends to itself and two equal positions
    /// share the weight.
    #[test]
    fn two_equal_keys_split_the_weight_evenly() {
        let shape = attention_shape(1, 1, 2);
        let query = [1.0, 0.0, 1.0, 0.0];
        let key = [0.5, 0.5, 0.5, 0.5];
        let value = [1.0, 2.0, 3.0, 6.0];
        let output = causal_attention(&shape, &query, &key, &value, 2);
        assert_eq!(output, vec![1.0, 2.0, 2.0, 4.0]);
    }

    #[test]
    fn matryoshka_truncation_normalizes_what_it_keeps() {
        let pooled = [3.0_f32, 4.0, 12.0];
        let truncated = truncate_and_normalize(&pooled, 2).expect("two of three");
        assert_eq!(truncated, vec![0.6, 0.8]);
        assert!(truncate_and_normalize(&pooled, 0).is_err());
        assert!(truncate_and_normalize(&pooled, 4).is_err());
    }

    #[test]
    fn the_yes_no_score_is_the_two_way_softmax() {
        assert!((yes_no_score(0.0, 0.0) - 0.5).abs() < 1e-12);
        let score = yes_no_score(2.0, -1.0);
        assert!((score - 1.0 / (1.0 + (-3.0_f64).exp())).abs() < 1e-12);
    }
}
