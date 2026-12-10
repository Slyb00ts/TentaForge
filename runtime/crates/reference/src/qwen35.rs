// =============================================================================
// File: qwen35.rs
// Description: A whole-model CPU reference for the Qwen3.5 hybrid (`general.architecture = qwen35`):
//              gated delta-rule layers and gated full-attention layers, every width read from the
//              file, the head tied to the embedding when the file has none, all activations in f64.
// Example: let model = Qwen35Model::load(&gguf, &numeric, &mut budget)?;
//          let mut session = model.session(); let logits = session.feed(&model, &tokens)?;
// =============================================================================

//! **What this is the reference for.** TF-P02-077 runs the small Qwen3.5 models (0.8B, 4B) on the
//! Metal engine under the `qwen35-hybrid` profile (the ADR-0016 amendment of 2026-10-06). The
//! second-engine rule (PLAYBOOK-MODEL §7) needs an engine that shares nothing with a device to decide
//! the near ties: this module.
//!
//! **Independent by construction (ADR-0002).** It reads the file through this crate's own container
//! reader and decodes blocks through `tenta-quant`, which decodes a published GGUF format into the
//! values the format defines. It shares no code with any backend or with `tenta-schedule`. Weights
//! are the exact decoded `f32` values; **every activation, every reduction, the recurrent state and
//! the attention cache are `f64`**, rounded to `f32` only in the logits it answers — so where a
//! device kernel and this reference agree, they do not agree by sharing a rounding.
//!
//! **The two blocks, as the published model defines them.** llama.cpp's `qwen35` graph and the
//! Hugging Face `Qwen3_5` modelling code agree on every step below but one: the L2 norm of the
//! recurrence's query and key heads, `x / max(‖x‖, eps)` in llama.cpp (`ggml_l2_norm`) and
//! `x · rsqrt(Σx² + eps)` in Hugging Face. This reference follows the GGUF ecosystem's form — the
//! file's own definition, which the Metal kernel and the AMD 27B engine also compute — so that it
//! does not differ systematically from the engines it arbitrates. The two forms differ by a relative
//! `eps / (2‖x‖²)` for a head of norm `‖x‖`: they part where `‖x‖` approaches `√eps` (1e-3 at the
//! files' `eps` of 1e-6), not `eps`, and are 0.5% apart at `‖x‖ = 0.01`. On the two files they move
//! the logits by at most 1.1e-3 (TF-P02-077 review L-2, and the second review's LOW 7).
//!
//! - every layer: `h = rms_norm(x) * attn_norm`; the layer's mixer; `x += mixer`;
//!   `h = rms_norm(x) * post_attention_norm`; `x += Wdown (silu(Wgate h) * Wup h)`;
//! - **full attention** (layer `l` with `(l + 1) % full_attention_interval == 0`): `Wq h` carries
//!   each head's query and its output gate side by side; query and key heads are RMS-normalized over
//!   their whole width (`attn_q_norm`, `attn_k_norm`), then the first `rope.dimension_count`
//!   elements of each are rotated (element `i` with `i + d/2`, angle `position · base^(-2i/d)` — the
//!   multi-axis rotary of the vision model restricted to text, where every axis holds the same
//!   position); causal grouped-query attention with scale `1/sqrt(head width)`; each head's output
//!   is multiplied by `sigmoid(gate)`; `Wo` projects it;
//! - **gated delta rule** (every other layer): `Wqkv h` is the query, key and value streams, which
//!   pass through a causal depthwise convolution of `ssm.conv_kernel` taps and `silu`; each query
//!   and key head is L2-normalized (the divisor clamped below by epsilon), the query scaled by
//!   `1/sqrt(state)`; per value head `g = softplus(alpha + dt_bias) · ssm_a`, `beta = sigmoid(beta)`,
//!   and the state `S` (`state × state`, indexed `[key, value]`) steps
//!   `S ← S·exp(g); u = Sᵀk; S ← S + k (beta (v − u))ᵀ; o = Sᵀq`; key heads are tiled across the
//!   value heads (`head % key_heads`); each head's output is RMS-normalized by `ssm_norm` and
//!   multiplied by `silu(z)`, `z = Wgate_attn h`; `Wssm_out` projects it;
//! - `logits = head · (rms_norm(x_last) * output_norm)`, the head being `output.weight` or, when
//!   the file has none, `token_embd.weight`.

use std::fmt;

use tenta_quant::{
    BlockDecodeBudget, BlockInput, K_QUANT_ELEMENTS, NumericRegistry, Q4_K_BLOCK_BYTES,
    Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block,
};

use crate::ReferenceError;
use crate::gguf::{
    Q5_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS, ReferenceGguf, ReferenceGgufError,
    ReferenceQuantization, ReferenceTensor, ReferenceValue,
};

/// The architecture name this reference runs.
pub const QWEN35_ARCHITECTURE: &str = "qwen35";

/// Every width the hybrid needs, read from the model's own metadata and tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Qwen35Shape {
    pub layers: usize,
    pub hidden: usize,
    pub feed_forward: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// Rotated elements of an attention head; the rest pass through.
    pub rotary_dim: usize,
    pub rope_base: f32,
    pub epsilon: f32,
    pub vocabulary: usize,
    pub context: usize,
    /// The recurrence's state width, which is also the width of one of its heads.
    pub state: usize,
    /// The recurrence's key (and query) heads, tiled across its value heads.
    pub key_heads: usize,
    pub value_heads: usize,
    pub conv_kernel: usize,
    /// Every this-many-th layer (counting from one) is full attention.
    pub full_attention_interval: usize,
    /// Whether the file carries its own `output.weight`; without one the head is the embedding.
    pub separate_head: bool,
}

impl Qwen35Shape {
    /// Reads the shape, refusing any file that is not a `qwen35` model or whose metadata and
    /// tensors disagree about a width.
    pub fn read(model: &ReferenceGguf) -> Result<Self, Qwen35Error> {
        let architecture = match model.metadata("general.architecture") {
            Some(ReferenceValue::Text(name)) => name.clone(),
            _ => return Err(Qwen35Error::MissingMetadata("general.architecture")),
        };
        if architecture != QWEN35_ARCHITECTURE {
            return Err(Qwen35Error::UnexpectedArchitecture(architecture));
        }
        let unsigned = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_usize)
                .ok_or(Qwen35Error::MissingMetadata(key))
        };
        let float = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_f32)
                .ok_or(Qwen35Error::MissingMetadata(key))
        };
        let embedding = model.tensor("token_embd.weight")?;
        let shape = Self {
            layers: unsigned("qwen35.block_count")?,
            hidden: unsigned("qwen35.embedding_length")?,
            feed_forward: unsigned("qwen35.feed_forward_length")?,
            query_heads: unsigned("qwen35.attention.head_count")?,
            kv_heads: unsigned("qwen35.attention.head_count_kv")?,
            head_dim: unsigned("qwen35.attention.key_length")?,
            rotary_dim: unsigned("qwen35.rope.dimension_count")?,
            rope_base: float("qwen35.rope.freq_base")?,
            epsilon: float("qwen35.attention.layer_norm_rms_epsilon")?,
            vocabulary: embedding.rows()?,
            context: unsigned("qwen35.context_length")?,
            state: unsigned("qwen35.ssm.state_size")?,
            key_heads: unsigned("qwen35.ssm.group_count")?,
            value_heads: unsigned("qwen35.ssm.time_step_rank")?,
            conv_kernel: unsigned("qwen35.ssm.conv_kernel")?,
            full_attention_interval: unsigned("qwen35.full_attention_interval")?,
            separate_head: model.tensor("output.weight").is_ok(),
        };
        let inner = unsigned("qwen35.ssm.inner_size")?;
        let value_dim = unsigned("qwen35.attention.value_length")?;
        if shape.layers == 0
            || shape.hidden == 0
            || shape.query_heads == 0
            || shape.kv_heads == 0
            || !shape.query_heads.is_multiple_of(shape.kv_heads)
            || shape.head_dim == 0
            || value_dim != shape.head_dim
            || shape.rotary_dim == 0
            || !shape.rotary_dim.is_multiple_of(2)
            || shape.rotary_dim > shape.head_dim
            || shape.key_heads == 0
            || !shape.value_heads.is_multiple_of(shape.key_heads)
            || inner != shape.value_heads * shape.state
            || shape.conv_kernel == 0
            || shape.full_attention_interval == 0
            || embedding.columns()? != shape.hidden
            || !(shape.rope_base.is_finite() && shape.rope_base > 0.0)
            || !(shape.epsilon.is_finite() && shape.epsilon > 0.0)
        {
            return Err(Qwen35Error::InconsistentShape);
        }
        Ok(shape)
    }

    /// Whether layer `layer` is full attention (and not the gated delta rule).
    #[must_use]
    pub const fn full_attention(&self, layer: usize) -> bool {
        (layer + 1).is_multiple_of(self.full_attention_interval)
    }

    /// Channels of the recurrence's convolution: the query, key and value streams.
    #[must_use]
    pub const fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.state + self.value_heads * self.state
    }

    /// The decode budget a whole-model load needs: every block of every tensor, decoded once —
    /// bounded by the file's own length in the smallest block a format here stores.
    pub fn load_budget(&self, file_len: u64) -> tenta_quant::BlockDecodeLimits {
        let blocks = file_len / Q8_0_BLOCK_BYTES as u64 + 1;
        tenta_quant::BlockDecodeLimits {
            blocks,
            input_bytes: file_len,
            output_elements: blocks.saturating_mul(K_QUANT_ELEMENTS as u64),
        }
    }
}

/// The registered block storages this reference decodes, and the registry that owns them.
pub struct Qwen35Numeric<'a> {
    pub registry: &'a NumericRegistry,
    pub q4_k: &'a RegisteredSemanticRef,
    pub q5_k: &'a RegisteredSemanticRef,
    pub q6_k: &'a RegisteredSemanticRef,
    pub q8_0: &'a RegisteredSemanticRef,
}

/// One tensor's weights, row-major: `rows` rows of `columns` values.
///
/// **A format whose values are a pure function of its bytes is kept as its bytes** — ggml `MXFP4`
/// and BF16, the Quark W4A4 file's (TF-P02-095) — and each row is decoded exactly where it is read,
/// so the 27B model's 19 GB stay 19 GB rather than 108 GB of `f32`. The K-quants and `Q8_0` are
/// decoded once at load through the registry, as before.
struct Matrix {
    rows: usize,
    columns: usize,
    values: Vec<f32>,
    /// The raw row-major bytes of a matrix kept in its stored format, with that format.
    packed: Option<(ReferenceQuantization, Vec<u8>)>,
}

impl Matrix {
    /// Row `index`'s values, exactly.
    fn row(&self, index: usize) -> std::borrow::Cow<'_, [f32]> {
        match &self.packed {
            None => std::borrow::Cow::Borrowed(
                &self.values[index * self.columns..(index + 1) * self.columns],
            ),
            Some((format, bytes)) => {
                let row_bytes = bytes.len() / self.rows;
                let mut values = vec![0.0_f32; self.columns];
                // a stored row of a format whose layout alone defines its values
                if format
                    .decode_row(
                        &bytes[index * row_bytes..(index + 1) * row_bytes],
                        &mut values,
                    )
                    .is_err()
                {
                    values.fill(f32::NAN);
                }
                std::borrow::Cow::Owned(values)
            }
        }
    }

    /// **Whether this matrix's input is quantized MXFP4 first**: the W4A4 file's quantized linear
    /// layers quantize their activations per 32 along the reduction (`crate::mxfp4`).
    fn quantizes_input(&self) -> bool {
        matches!(self.packed, Some((ReferenceQuantization::Mxfp4, _)))
    }

    /// `row(index) · input` in `f64`.
    fn dot(&self, index: usize, input: &[f64]) -> f64 {
        match &self.packed {
            Some((ReferenceQuantization::Mxfp4, bytes)) => {
                let row_bytes = bytes.len() / self.rows;
                let row = &bytes[index * row_bytes..(index + 1) * row_bytes];
                let mut sum = 0.0_f64;
                for (block, values) in row
                    .as_chunks::<{ crate::mxfp4::MXFP4_GGUF_BLOCK_BYTES }>()
                    .0
                    .iter()
                    .zip(
                        input
                            .as_chunks::<{ crate::mxfp4::MXFP4_BLOCK_ELEMENTS }>()
                            .0,
                    )
                {
                    let decoded = crate::mxfp4::decode_gguf_mxfp4_block(block);
                    sum += decoded
                        .iter()
                        .zip(values)
                        .map(|(weight, input)| f64::from(*weight) * input)
                        .sum::<f64>();
                }
                sum
            }
            _ => dot(&self.row(index), input),
        }
    }
}

/// A full-attention layer's own tensors.
struct Attention {
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
}

/// A gated-delta-rule layer's own tensors.
struct Recurrence {
    qkv: Matrix,
    gate: Matrix,
    alpha: Matrix,
    beta: Matrix,
    output: Matrix,
    conv: Vec<f32>,
    a: Vec<f32>,
    dt_bias: Vec<f32>,
    norm: Vec<f32>,
}

enum Mixer {
    Attention(Attention),
    Recurrence(Recurrence),
}

struct Layer {
    attn_norm: Vec<f32>,
    post_norm: Vec<f32>,
    mixer: Mixer,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
}

/// A whole Qwen3.5 hybrid, its weights decoded once into `f32`.
pub struct Qwen35Model {
    shape: Qwen35Shape,
    embedding: Matrix,
    head: Option<Matrix>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
}

/// What one layer carries from one call to the next: the attention cache, or the recurrent state
/// and the convolution's window.
enum LayerState {
    Attention { keys: Vec<f64>, values: Vec<f64> },
    Recurrence { state: Vec<f64>, window: Vec<f64> },
}

/// **One sequence through the model**, fed in calls that continue where the last one stopped.
pub struct Qwen35Session {
    position: usize,
    states: Vec<LayerState>,
}

impl Qwen35Model {
    /// Reads and decodes every tensor the forward pass reads.
    pub fn load(
        model: &ReferenceGguf,
        numeric: &Qwen35Numeric<'_>,
        budget: &mut BlockDecodeBudget,
    ) -> Result<Self, Qwen35Error> {
        let shape = Qwen35Shape::read(model)?;
        for (reference, name) in [
            (numeric.q4_k, "gguf-q4-k"),
            (numeric.q5_k, "gguf-q5-k"),
            (numeric.q6_k, "gguf-q6-k"),
            (numeric.q8_0, "gguf-q8-0"),
        ] {
            numeric
                .registry
                .require_standard_block_storage(reference, name)
                .map_err(ReferenceError::from)?;
        }
        let mut decoder = Decoder { numeric, budget };
        let embedding =
            decoder.matrix(model, "token_embd.weight", shape.hidden, shape.vocabulary)?;
        let head = if shape.separate_head {
            Some(decoder.matrix(model, "output.weight", shape.hidden, shape.vocabulary)?)
        } else {
            None
        };
        let output_norm = vector(model, "output_norm.weight", shape.hidden)?;
        let attention_width = shape.query_heads * shape.head_dim;
        let kv_width = shape.kv_heads * shape.head_dim;
        let inner = shape.value_heads * shape.state;
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            let mixer = if shape.full_attention(layer) {
                Mixer::Attention(Attention {
                    query: decoder.matrix(
                        model,
                        &name("attn_q"),
                        shape.hidden,
                        2 * attention_width,
                    )?,
                    key: decoder.matrix(model, &name("attn_k"), shape.hidden, kv_width)?,
                    value: decoder.matrix(model, &name("attn_v"), shape.hidden, kv_width)?,
                    output: decoder.matrix(
                        model,
                        &name("attn_output"),
                        attention_width,
                        shape.hidden,
                    )?,
                    q_norm: vector(model, &name("attn_q_norm"), shape.head_dim)?,
                    k_norm: vector(model, &name("attn_k_norm"), shape.head_dim)?,
                })
            } else {
                Mixer::Recurrence(Recurrence {
                    qkv: decoder.matrix(
                        model,
                        &name("attn_qkv"),
                        shape.hidden,
                        shape.conv_channels(),
                    )?,
                    gate: decoder.matrix(model, &name("attn_gate"), shape.hidden, inner)?,
                    alpha: decoder.matrix(
                        model,
                        &name("ssm_alpha"),
                        shape.hidden,
                        shape.value_heads,
                    )?,
                    beta: decoder.matrix(
                        model,
                        &name("ssm_beta"),
                        shape.hidden,
                        shape.value_heads,
                    )?,
                    output: decoder.matrix(model, &name("ssm_out"), inner, shape.hidden)?,
                    conv: {
                        let tensor = model.tensor(&name("ssm_conv1d"))?;
                        expect_shape(tensor, shape.conv_kernel, shape.conv_channels())?;
                        floats(model, tensor)?
                    },
                    a: vector(model, &format!("blk.{layer}.ssm_a"), shape.value_heads)?,
                    dt_bias: vector(
                        model,
                        &format!("blk.{layer}.ssm_dt.bias"),
                        shape.value_heads,
                    )?,
                    norm: vector(model, &name("ssm_norm"), shape.state)?,
                })
            };
            layers.push(Layer {
                attn_norm: vector(model, &name("attn_norm"), shape.hidden)?,
                post_norm: vector(model, &name("post_attention_norm"), shape.hidden)?,
                mixer,
                ffn_gate: decoder.matrix(
                    model,
                    &name("ffn_gate"),
                    shape.hidden,
                    shape.feed_forward,
                )?,
                ffn_up: decoder.matrix(model, &name("ffn_up"), shape.hidden, shape.feed_forward)?,
                ffn_down: decoder.matrix(
                    model,
                    &name("ffn_down"),
                    shape.feed_forward,
                    shape.hidden,
                )?,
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

    #[must_use]
    pub const fn shape(&self) -> &Qwen35Shape {
        &self.shape
    }

    /// A sequence at position zero: empty caches, zero states and windows.
    #[must_use]
    pub fn session(&self) -> Qwen35Session {
        let shape = &self.shape;
        Qwen35Session {
            position: 0,
            states: (0..shape.layers)
                .map(|layer| {
                    if shape.full_attention(layer) {
                        LayerState::Attention {
                            keys: Vec::new(),
                            values: Vec::new(),
                        }
                    } else {
                        LayerState::Recurrence {
                            state: vec![0.0; shape.value_heads * shape.state * shape.state],
                            window: vec![0.0; shape.conv_kernel * shape.conv_channels()],
                        }
                    }
                })
                .collect(),
        }
    }

    /// The head's whole row of logits for one final hidden state, each a dot product in `f64`.
    fn logits(&self, hidden: &[f64]) -> Vec<f32> {
        let head = self.head.as_ref().unwrap_or(&self.embedding);
        parallel_rows(head.rows, |row| head.dot(row, hidden))
            .into_iter()
            .map(|logit| logit as f32)
            .collect()
    }
}

impl Qwen35Session {
    /// Positions the session holds.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// **Feeds `tokens` at the session's next positions** and answers the logits of every one of
    /// them that `rows` asks for (`rows` counted within this call; the last is always answered).
    pub fn feed_rows(
        &mut self,
        model: &Qwen35Model,
        tokens: &[u32],
        rows: &[usize],
    ) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        self.feed_rows_observed(model, tokens, rows, &mut |_, _, _| {})
    }

    /// [`Self::feed`], showing `observe` the hidden rows of the call's tokens (token-major) after
    /// every layer's mixer and its residual (`false`) and after its feed-forward and residual
    /// (`true`): what an engine's layer-by-layer comparison reads. Observing changes nothing.
    pub fn feed_observed(
        &mut self,
        model: &Qwen35Model,
        tokens: &[u32],
        observe: &mut dyn FnMut(usize, bool, &[f64]),
    ) -> Result<Vec<f32>, Qwen35Error> {
        self.feed_rows_observed(model, tokens, &[], observe)?
            .pop()
            .ok_or(Qwen35Error::InconsistentShape)
    }

    fn feed_rows_observed(
        &mut self,
        model: &Qwen35Model,
        tokens: &[u32],
        rows: &[usize],
        observe: &mut dyn FnMut(usize, bool, &[f64]),
    ) -> Result<Vec<Vec<f32>>, Qwen35Error> {
        let shape = &model.shape;
        let count = tokens.len();
        if count == 0 || self.position + count > shape.context {
            return Err(Qwen35Error::InvalidInputLength(self.position + count));
        }
        let mut hidden = Vec::with_capacity(count * shape.hidden);
        for token in tokens {
            let row =
                usize::try_from(*token).map_err(|_| Qwen35Error::TokenOutsideVocabulary(*token))?;
            if row >= shape.vocabulary {
                return Err(Qwen35Error::TokenOutsideVocabulary(*token));
            }
            hidden.extend(
                model
                    .embedding
                    .row(row)
                    .iter()
                    .map(|value| f64::from(*value)),
            );
        }
        for (ordinal, (layer, state)) in model.layers.iter().zip(&mut self.states).enumerate() {
            let normed = rms_rows(&hidden, shape.hidden, &layer.attn_norm, shape.epsilon);
            let mixed = match (&layer.mixer, state) {
                (Mixer::Attention(weights), LayerState::Attention { keys, values }) => {
                    attention(shape, weights, &normed, count, self.position, keys, values)
                }
                (Mixer::Recurrence(weights), LayerState::Recurrence { state, window }) => {
                    recurrence(shape, weights, &normed, count, state, window)
                }
                _ => return Err(Qwen35Error::InconsistentShape),
            };
            add(&mut hidden, &mixed);
            observe(ordinal, false, &hidden);
            let normed = rms_rows(&hidden, shape.hidden, &layer.post_norm, shape.epsilon);
            let gate = project(&layer.ffn_gate, &normed, count);
            let up = project(&layer.ffn_up, &normed, count);
            let activated: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| silu(*gate) * up)
                .collect();
            let down = project(&layer.ffn_down, &activated, count);
            add(&mut hidden, &down);
            observe(ordinal, true, &hidden);
        }
        self.position += count;
        let mut answers = Vec::new();
        for row in rows
            .iter()
            .copied()
            .filter(|row| *row + 1 < count)
            .chain([count - 1])
        {
            let mut last = hidden[row * shape.hidden..(row + 1) * shape.hidden].to_vec();
            rms_in_place(&mut last, &model.output_norm, shape.epsilon);
            let logits = model.logits(&last);
            if logits.iter().any(|value| !value.is_finite()) {
                return Err(Qwen35Error::Reference(ReferenceError::NonFiniteOutput));
            }
            answers.push(logits);
        }
        Ok(answers)
    }

    /// [`Self::feed_rows`] answering the last token's logits only.
    pub fn feed(&mut self, model: &Qwen35Model, tokens: &[u32]) -> Result<Vec<f32>, Qwen35Error> {
        self.feed_rows(model, tokens, &[])?
            .pop()
            .ok_or(Qwen35Error::InconsistentShape)
    }
}

/// A full-attention layer over `count` new tokens from `first`, its cache extended.
fn attention(
    shape: &Qwen35Shape,
    weights: &Attention,
    normed: &[f64],
    count: usize,
    first: usize,
    keys: &mut Vec<f64>,
    values: &mut Vec<f64>,
) -> Vec<f64> {
    let width = shape.head_dim;
    let heads = shape.query_heads;
    let kv_width = shape.kv_heads * width;
    let mixed = project(&weights.query, normed, count);
    let mut key = project(&weights.key, normed, count);
    let value = project(&weights.value, normed, count);
    let mut queries = vec![0.0; count * heads * width];
    let mut gates = vec![0.0; count * heads * width];
    for token in 0..count {
        let row = &mixed[token * 2 * heads * width..(token + 1) * 2 * heads * width];
        for head in 0..heads {
            let target = token * heads * width + head * width;
            queries[target..target + width]
                .copy_from_slice(&row[head * 2 * width..head * 2 * width + width]);
            gates[target..target + width]
                .copy_from_slice(&row[head * 2 * width + width..(head + 1) * 2 * width]);
            let span = &mut queries[target..target + width];
            rms_in_place(span, &weights.q_norm, shape.epsilon);
            rotate(span, first + token, shape.rotary_dim, shape.rope_base);
        }
        for head in 0..shape.kv_heads {
            let start = token * kv_width + head * width;
            let span = &mut key[start..start + width];
            rms_in_place(span, &weights.k_norm, shape.epsilon);
            rotate(span, first + token, shape.rotary_dim, shape.rope_base);
        }
    }
    keys.extend_from_slice(&key);
    values.extend_from_slice(&value);
    let group = heads / shape.kv_heads;
    let scale = 1.0 / (width as f64).sqrt();
    let mut attended = vec![0.0; count * heads * width];
    for token in 0..count {
        let positions = first + token + 1;
        for head in 0..heads {
            let kv = head / group;
            let at = token * heads * width + head * width;
            let query = &queries[at..at + width];
            let scores: Vec<f64> = (0..positions)
                .map(|other| {
                    let start = other * kv_width + kv * width;
                    query
                        .iter()
                        .zip(&keys[start..start + width])
                        .map(|(left, right)| left * right)
                        .sum::<f64>()
                        * scale
                })
                .collect();
            let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights_of: Vec<f64> = scores.iter().map(|score| (score - peak).exp()).collect();
            let total: f64 = weights_of.iter().sum();
            for element in 0..width {
                let mut sum = 0.0;
                for (other, weight) in weights_of.iter().enumerate() {
                    sum += weight * values[other * kv_width + kv * width + element];
                }
                attended[at + element] = sum / total * sigmoid(gates[at + element]);
            }
        }
    }
    project(&weights.output, &attended, count)
}

/// A gated-delta-rule layer over `count` new tokens, its state and window advanced.
fn recurrence(
    shape: &Qwen35Shape,
    weights: &Recurrence,
    normed: &[f64],
    count: usize,
    state: &mut [f64],
    window: &mut [f64],
) -> Vec<f64> {
    let channels = shape.conv_channels();
    let width = shape.state;
    let key_span = shape.key_heads * width;
    let inner = shape.value_heads * width;
    let kernel = shape.conv_kernel;
    let mixed = project(&weights.qkv, normed, count);
    let z = project(&weights.gate, normed, count);
    let alpha = project(&weights.alpha, normed, count);
    let beta = project(&weights.beta, normed, count);
    let scale = 1.0 / (width as f64).sqrt();
    let mut attended = vec![0.0; count * inner];
    for token in 0..count {
        window.copy_within(channels.., 0);
        window[(kernel - 1) * channels..]
            .copy_from_slice(&mixed[token * channels..(token + 1) * channels]);
        let mut convolved: Vec<f64> = (0..channels)
            .map(|channel| {
                let sum: f64 = (0..kernel)
                    .map(|tap| {
                        window[tap * channels + channel]
                            * f64::from(weights.conv[channel * kernel + tap])
                    })
                    .sum();
                silu(sum)
            })
            .collect();
        for head in 0..shape.key_heads {
            l2_in_place(
                &mut convolved[head * width..(head + 1) * width],
                shape.epsilon,
            );
            let base = key_span + head * width;
            l2_in_place(&mut convolved[base..base + width], shape.epsilon);
        }
        for head in 0..shape.value_heads {
            let key_head = head % shape.key_heads;
            let query: Vec<f64> = convolved[key_head * width..(key_head + 1) * width]
                .iter()
                .map(|value| value * scale)
                .collect();
            let key = &convolved[key_span + key_head * width..key_span + (key_head + 1) * width];
            let value = &convolved[2 * key_span + head * width..2 * key_span + (head + 1) * width];
            let gate = softplus(
                alpha[token * shape.value_heads + head] + f64::from(weights.dt_bias[head]),
            ) * f64::from(weights.a[head]);
            let beta = sigmoid(beta[token * shape.value_heads + head]);
            let head_state = &mut state[head * width * width..(head + 1) * width * width];
            let decay = gate.exp();
            for slot in head_state.iter_mut() {
                *slot *= decay;
            }
            let mut read = vec![0.0; width];
            for (i, scale) in key.iter().enumerate() {
                for (slot, cell) in read.iter_mut().zip(&head_state[i * width..(i + 1) * width]) {
                    *slot += cell * scale;
                }
            }
            let correction: Vec<f64> = value
                .iter()
                .zip(&read)
                .map(|(value, read)| beta * (value - read))
                .collect();
            for (i, scale) in key.iter().enumerate() {
                for (cell, delta) in head_state[i * width..(i + 1) * width]
                    .iter_mut()
                    .zip(&correction)
                {
                    *cell += scale * delta;
                }
            }
            let output =
                &mut attended[token * inner + head * width..token * inner + (head + 1) * width];
            for (i, scale) in query.iter().enumerate() {
                for (slot, cell) in output
                    .iter_mut()
                    .zip(&head_state[i * width..(i + 1) * width])
                {
                    *slot += cell * scale;
                }
            }
            rms_in_place(output, &weights.norm, shape.epsilon);
            for (slot, gate) in output
                .iter_mut()
                .zip(&z[token * inner + head * width..token * inner + (head + 1) * width])
            {
                *slot *= silu(*gate);
            }
        }
    }
    project(&weights.output, &attended, count)
}

struct Decoder<'a, 'b> {
    numeric: &'a Qwen35Numeric<'a>,
    budget: &'b mut BlockDecodeBudget,
}

impl Decoder<'_, '_> {
    /// Reads and decodes one tensor of `columns` by `rows`, refusing any other shape. The rows
    /// are decoded on every core, each band under a decode budget of exactly its own blocks.
    fn matrix(
        &mut self,
        model: &ReferenceGguf,
        name: &str,
        columns: usize,
        rows: usize,
    ) -> Result<Matrix, Qwen35Error> {
        let tensor = model.tensor(name)?;
        expect_shape(tensor, columns, rows)?;
        let bytes = model.read_rows(tensor, 0, rows)?;
        if matches!(
            tensor.quantization,
            ReferenceQuantization::Mxfp4 | ReferenceQuantization::Bf16
        ) {
            return Ok(Matrix {
                rows,
                columns,
                values: Vec::new(),
                packed: Some((tensor.quantization, bytes)),
            });
        }
        let row_bytes = tensor.quantization.row_bytes(columns)?;
        let mut values = vec![0.0_f32; rows * columns];
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(rows)
            .max(1);
        let per = rows.div_ceil(workers);
        let format = tensor.quantization;
        let numeric = self.numeric;
        let decoded: Vec<Result<(), Qwen35Error>> = std::thread::scope(|scope| {
            let handles: Vec<_> = values
                .chunks_mut(per * columns)
                .zip(bytes.chunks(per * row_bytes))
                .map(|(target, source)| {
                    scope.spawn(move || {
                        let blocks = (source.len() as u64).div_ceil(Q8_0_BLOCK_BYTES as u64) + 1;
                        let mut budget = BlockDecodeBudget::new(tenta_quant::BlockDecodeLimits {
                            blocks,
                            input_bytes: source.len() as u64,
                            output_elements: blocks * K_QUANT_ELEMENTS as u64,
                        });
                        let mut decoder = Decoder {
                            numeric,
                            budget: &mut budget,
                        };
                        for (row, source) in target
                            .chunks_mut(columns)
                            .zip(source.chunks_exact(row_bytes))
                        {
                            decoder.decode_row(format, source, row)?;
                        }
                        Ok(())
                    })
                })
                .collect();
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or(Err(Qwen35Error::InconsistentShape)))
                .collect()
        });
        for outcome in decoded {
            outcome?;
        }
        Ok(Matrix {
            rows,
            columns,
            values,
            packed: None,
        })
    }

    fn decode_row(
        &mut self,
        format: ReferenceQuantization,
        source: &[u8],
        row: &mut [f32],
    ) -> Result<(), Qwen35Error> {
        let (storage, block_bytes, block_elements) = match format {
            ReferenceQuantization::F32 => {
                for (slot, word) in row.iter_mut().zip(source.as_chunks::<4>().0.iter()) {
                    *slot = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                }
                return Ok(());
            }
            ReferenceQuantization::F16 | ReferenceQuantization::Bf16 => {
                format.decode_row(source, row)?;
                return Ok(());
            }
            ReferenceQuantization::Q4K => (self.numeric.q4_k, Q4_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Q5K => (self.numeric.q5_k, Q5_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Q6K => (self.numeric.q6_k, Q6_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Q8_0 => {
                (self.numeric.q8_0, Q8_0_BLOCK_BYTES, Q8_0_BLOCK_ELEMENTS)
            }
            ReferenceQuantization::Mxfp4 | ReferenceQuantization::Q4_0 => {
                format.decode_row(source, row)?;
                return Ok(());
            }
            ReferenceQuantization::Iq4Nl
            | ReferenceQuantization::I8
            | ReferenceQuantization::I64 => {
                return Err(ReferenceGgufError::NotDecodableByLayout(format).into());
            }
        };
        for (slot, block) in row
            .chunks_mut(block_elements)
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
                &mut bits[..block_elements],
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

/// An `f32` vector of `width` values.
fn vector(model: &ReferenceGguf, name: &str, width: usize) -> Result<Vec<f32>, Qwen35Error> {
    let tensor = model.tensor(name)?;
    expect_shape(tensor, width, 1)?;
    floats(model, tensor)
}

/// Every value of an `f32` tensor, in the container's order.
fn floats(model: &ReferenceGguf, tensor: &ReferenceTensor) -> Result<Vec<f32>, Qwen35Error> {
    if tensor.quantization != ReferenceQuantization::F32 {
        return Err(Qwen35Error::UnexpectedTensorFormat(tensor.quantization));
    }
    let bytes = model.read_rows(tensor, 0, tensor.rows()?)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect())
}

fn expect_shape(tensor: &ReferenceTensor, columns: usize, rows: usize) -> Result<(), Qwen35Error> {
    if tensor.columns()? != columns || tensor.rows()? != rows {
        return Err(Qwen35Error::TensorShape {
            tensor: tensor.name.clone(),
            expected: (columns, rows),
            actual: (tensor.columns()?, tensor.rows()?),
        });
    }
    Ok(())
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}

/// `ln(1 + e^x)`, finite for large arguments.
fn softplus(value: f64) -> f64 {
    if value > 20.0 {
        value
    } else {
        value.exp().ln_1p()
    }
}

/// `Σ weight[i] · input[i]` in `f64`.
fn dot(weight: &[f32], input: &[f64]) -> f64 {
    weight
        .iter()
        .zip(input)
        .map(|(weight, input)| f64::from(*weight) * input)
        .sum()
}

/// RMS normalization of one span in place, scaled by `weight`.
fn rms_in_place(span: &mut [f64], weight: &[f32], epsilon: f32) {
    let mean = span.iter().map(|value| value * value).sum::<f64>() / span.len() as f64;
    let inverse = 1.0 / (mean + f64::from(epsilon)).sqrt();
    for (value, scale) in span.iter_mut().zip(weight) {
        *value *= inverse * f64::from(*scale);
    }
}

fn rms_rows(rows: &[f64], width: usize, weight: &[f32], epsilon: f32) -> Vec<f64> {
    let mut output = rows.to_vec();
    for row in output.chunks_mut(width) {
        rms_in_place(row, weight, epsilon);
    }
    output
}

/// L2 normalization with the divisor clamped below by epsilon.
fn l2_in_place(span: &mut [f64], epsilon: f32) {
    let norm = span.iter().map(|value| value * value).sum::<f64>().sqrt();
    let inverse = 1.0 / norm.max(f64::from(epsilon));
    for value in span.iter_mut() {
        *value *= inverse;
    }
}

/// Rotates the first `rotary` elements of a head, element `i` with `i + rotary/2`.
fn rotate(head: &mut [f64], position: usize, rotary: usize, base: f32) {
    let half = rotary / 2;
    for index in 0..half {
        let frequency = f64::from(base).powf(-2.0 * index as f64 / rotary as f64);
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (low, high) = (head[index], head[index + half]);
        head[index] = low * cos - high * sin;
        head[index + half] = low * sin + high * cos;
    }
}

fn add(target: &mut [f64], addend: &[f64]) {
    for (value, add) in target.iter_mut().zip(addend) {
        *value += add;
    }
}

/// `f(row)` for every row of a table, spread over the machine.
fn parallel_rows(rows: usize, f: impl Fn(usize) -> f64 + Sync) -> Vec<f64> {
    let mut output = vec![0.0; rows];
    let workers = std::thread::available_parallelism()
        .map(std::num::NonZeroUsize::get)
        .unwrap_or(1)
        .min(rows)
        .max(1);
    let per = rows.div_ceil(workers);
    std::thread::scope(|scope| {
        for (band, slice) in output.chunks_mut(per).enumerate() {
            let f = &f;
            scope.spawn(move || {
                for (offset, slot) in slice.iter_mut().enumerate() {
                    *slot = f(band * per + offset);
                }
            });
        }
    });
    output
}

/// `output[token][row] = matrix[row] · input[token]`.
fn project(matrix: &Matrix, input: &[f64], count: usize) -> Vec<f64> {
    let columns = matrix.columns;
    // **The W4A4 file's linear layers see their input quantized MXFP4** (TF-P02-095): each token's
    // row, per 32 along the reduction, by Quark's own definition.
    let quantized;
    let input = if matrix.quantizes_input() {
        let mut copy = input.to_vec();
        for row in copy.chunks_mut(columns) {
            crate::mxfp4::quark_mxfp4_qdq_row(row);
        }
        quantized = copy;
        quantized.as_slice()
    } else {
        input
    };
    let by_row = parallel_rows(matrix.rows * count, |index| {
        let (row, token) = (index / count, index % count);
        matrix.dot(row, &input[token * columns..(token + 1) * columns])
    });
    let mut output = vec![0.0; count * matrix.rows];
    for row in 0..matrix.rows {
        for token in 0..count {
            output[token * matrix.rows + row] = by_row[row * count + token];
        }
    }
    output
}

#[derive(Debug)]
pub enum Qwen35Error {
    Gguf(ReferenceGgufError),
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

impl fmt::Display for Qwen35Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(error) => write!(formatter, "{error}"),
            Self::Reference(error) => write!(formatter, "{error:?}"),
            Self::MissingMetadata(key) => write!(formatter, "the file declares no `{key}`"),
            Self::UnexpectedArchitecture(name) => {
                write!(
                    formatter,
                    "the file is `{name}`, not `{QWEN35_ARCHITECTURE}`"
                )
            }
            Self::InconsistentShape => {
                formatter.write_str("the file's metadata and tensors disagree about a width")
            }
            Self::UnexpectedTensorFormat(format) => write!(
                formatter,
                "a tensor is stored as {format:?}, which this reference does not read there"
            ),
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
                    "{count} positions are outside the model's context"
                )
            }
            Self::TokenOutsideVocabulary(token) => {
                write!(formatter, "token {token} is outside the vocabulary")
            }
        }
    }
}

impl std::error::Error for Qwen35Error {}

impl From<ReferenceGgufError> for Qwen35Error {
    fn from(error: ReferenceGgufError) -> Self {
        Self::Gguf(error)
    }
}

impl From<ReferenceError> for Qwen35Error {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **`softplus` stays finite and the L2 norm clamps its divisor** rather than offsetting the
    /// sum, as the recurrence defines them.
    #[test]
    fn softplus_and_l2_follow_their_definitions() {
        assert!((softplus(0.0) - std::f64::consts::LN_2).abs() < 1e-15);
        assert_eq!(softplus(100.0), 100.0);
        let mut values = [3.0, 4.0];
        l2_in_place(&mut values, 1e-6);
        assert!((values[0] - 0.6).abs() < 1e-15 && (values[1] - 0.8).abs() < 1e-15);
        let mut tiny = [1e-9, 0.0];
        l2_in_place(&mut tiny, 1e-6);
        assert!(
            (tiny[0] - 1e-3).abs() < 1e-9,
            "the divisor is clamped, not offset"
        );
    }

    /// **The rotary turns the first `rotary` elements only, pairing `i` with `i + rotary/2`.**
    #[test]
    fn the_rotary_leaves_the_rest_of_the_head_alone() {
        let mut head = vec![1.0; 8];
        rotate(&mut head, 3, 4, 10_000.0);
        assert_eq!(&head[4..], &[1.0; 4]);
        let angle = 3.0_f64;
        assert!((head[0] - (angle.cos() - angle.sin())).abs() < 1e-12);
        assert!((head[2] - (angle.sin() + angle.cos())).abs() < 1e-12);
    }

    /// The integer rule the golden script builds every weight from: multiples of 1/64, exact in
    /// `f32` (`evidence/TF-P02-077/scripts/qwen35-tiny-golden.py`, `value`).
    fn value(seed: usize, index: usize) -> f32 {
        let step = (index * 37 + seed * 101) % 97;
        (step as f32 - 48.0) / 64.0
    }

    fn matrix(seed: usize, rows: usize, columns: usize) -> Matrix {
        Matrix {
            rows,
            columns,
            values: (0..rows * columns)
                .map(|index| value(seed, index))
                .collect(),
            packed: None,
        }
    }

    fn norm_weight(seed: usize, width: usize) -> Vec<f32> {
        (0..width)
            .map(|index| 1.0 + value(seed, index) / 4.0)
            .collect()
    }

    /// **A two-layer hybrid small enough to compute by hand**: layer 0 the gated delta rule (two
    /// key heads tiled across four value heads of width 3, a three-tap convolution), layer 1 gated
    /// full attention (four query heads over two key heads of width 4, a rotary of 2), a
    /// five-token vocabulary and the head tied to the embedding — the script's model, weight for
    /// weight.
    fn tiny_model() -> Qwen35Model {
        tiny_model_with(4, 2)
    }

    /// The tiny model with heads of `head_dim` whose first `rotary_dim` elements turn.
    fn tiny_model_with(head_dim: usize, rotary_dim: usize) -> Qwen35Model {
        let shape = Qwen35Shape {
            layers: 2,
            hidden: 6,
            feed_forward: 5,
            query_heads: 4,
            kv_heads: 2,
            head_dim,
            rotary_dim,
            rope_base: 10_000.0,
            epsilon: 1e-6,
            vocabulary: 5,
            context: 64,
            state: 3,
            key_heads: 2,
            value_heads: 4,
            conv_kernel: 3,
            full_attention_interval: 2,
            separate_head: false,
        };
        let (hidden, ff) = (shape.hidden, shape.feed_forward);
        let channels = shape.conv_channels();
        let inner = shape.value_heads * shape.state;
        let conv = matrix(17, channels, shape.conv_kernel).values;
        let recurrence = Layer {
            attn_norm: norm_weight(10, hidden),
            post_norm: norm_weight(11, hidden),
            mixer: Mixer::Recurrence(Recurrence {
                qkv: matrix(12, channels, hidden),
                gate: matrix(13, inner, hidden),
                alpha: matrix(14, shape.value_heads, hidden),
                beta: matrix(15, shape.value_heads, hidden),
                output: matrix(16, hidden, inner),
                conv,
                a: (0..shape.value_heads)
                    .map(|head| -((head + 1) as f32) / 8.0)
                    .collect(),
                dt_bias: (0..shape.value_heads)
                    .map(|head| (head as f32 - 1.5) / 4.0)
                    .collect(),
                norm: norm_weight(18, shape.state),
            }),
            ffn_gate: matrix(19, ff, hidden),
            ffn_up: matrix(20, ff, hidden),
            ffn_down: matrix(21, hidden, ff),
        };
        let attention = Layer {
            attn_norm: norm_weight(30, hidden),
            post_norm: norm_weight(31, hidden),
            mixer: Mixer::Attention(Attention {
                query: matrix(32, 2 * shape.query_heads * shape.head_dim, hidden),
                key: matrix(33, shape.kv_heads * shape.head_dim, hidden),
                value: matrix(34, shape.kv_heads * shape.head_dim, hidden),
                output: matrix(35, hidden, shape.query_heads * shape.head_dim),
                q_norm: norm_weight(36, shape.head_dim),
                k_norm: norm_weight(37, shape.head_dim),
            }),
            ffn_gate: matrix(38, ff, hidden),
            ffn_up: matrix(39, ff, hidden),
            ffn_down: matrix(40, hidden, ff),
        };
        Qwen35Model {
            shape,
            embedding: matrix(1, shape.vocabulary, hidden),
            head: None,
            output_norm: norm_weight(2, hidden),
            layers: vec![recurrence, attention],
        }
    }

    /// The golden script's own bytes: the constants below are what this file printed.
    const GOLDEN_SCRIPT: &[u8] =
        include_bytes!("../../../../evidence/TF-P02-077/scripts/qwen35-tiny-golden.py");
    const GOLDEN_SCRIPT_SHA256: &str =
        "2fb22db81dcc37b8c3214b5a98fa0adbd4be6e6a86528fce421f46bddb7f99ae";

    /// **The golden script is the one the constants came from** (TF-P02-077 second review, LOW 6):
    /// its SHA-256 is pinned, so a script edited without the constants being printed again fails
    /// here rather than leaving two numbers that no longer belong together.
    #[test]
    fn the_golden_script_is_the_one_the_constants_came_from() {
        use sha2::{Digest, Sha256};
        let digest: String = Sha256::digest(GOLDEN_SCRIPT)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect();
        assert_eq!(digest, GOLDEN_SCRIPT_SHA256);
    }

    /// Compares the tiny model's two calls with the golden rows, each to within the reference's
    /// own `f32` rounding.
    fn assert_golden(model: &Qwen35Model, golden: [[f64; 5]; 2]) {
        let mut session = model.session();
        let first = session.feed(model, &[3, 1, 4]).expect("the first call");
        let second = session.feed(model, &[1, 0]).expect("the second call");
        for (name, row, golden) in [("first", &first, golden[0]), ("second", &second, golden[1])] {
            for (token, (logit, expected)) in row.iter().zip(golden).enumerate() {
                let rounded = expected as f32;
                assert_eq!(
                    *logit, rounded,
                    "{name} call, token {token}: {logit} against the golden {expected}"
                );
            }
        }
    }

    /// **The rotary frequencies against the `float64` implementation** (TF-P02-077 second review,
    /// LOW 6): the tiny model's rotary of 2 uses one frequency, 1, so the exponent of the frequency
    /// formula is not seen there. Heads of 8 whose first 4 elements turn use two, `1` and
    /// `base^(-2/4)`, and the same script prints this model's rows.
    ///
    /// **Mutation.** Take the frequency exponent over the head width instead of the rotary width
    /// (the review's R5b): the second frequency moves and a row differs.
    #[test]
    fn the_rotary_frequencies_match_the_float64_implementation() {
        const WIDE_FIRST_CALL: [f64; 5] = [
            0.8712927770115655,
            1.7613073981847005,
            -2.070612922806631,
            -0.2491150291360899,
            0.6103582299532226,
        ];
        const WIDE_SECOND_CALL: [f64; 5] = [
            1.7077410030804312,
            0.20058883480732304,
            -0.5424780398528243,
            0.9754109388494923,
            -1.6351234178733731,
        ];
        assert_golden(&tiny_model_with(8, 4), [WIDE_FIRST_CALL, WIDE_SECOND_CALL]);
    }

    /// **The whole forward pass against an independent `float64` implementation** (TF-P02-077
    /// review M-2): `qwen35-tiny-golden.py` (its SHA-256 pinned in
    /// `the_golden_script_is_the_one_the_constants_came_from`), written from the
    /// published Hugging Face definitions and sharing no code with this file, prints these logits
    /// for the tiny model fed `3, 1, 4` and then `1, 0`. The reference answers `f32` logits, so each
    /// is compared to within its own rounding.
    ///
    /// The arbiter decides the second engine's near ties (PLAYBOOK-MODEL §7), so its forward pass
    /// is pinned by something other than itself: the second call reads the first's recurrent state,
    /// convolution window and attention cache.
    ///
    /// **Mutations** (the review's R1–R3, each killed here): read key head `h / (value / key)`
    /// instead of `h % key`; stop shifting the convolution window; swap the decay and `beta`.
    #[test]
    fn the_forward_pass_matches_an_independent_float64_implementation() {
        const FIRST_CALL: [f64; 5] = [
            1.8199274743874894,
            -0.6905520031787818,
            0.6293685382311178,
            -0.1390810232884326,
            0.6537549562084786,
        ];
        const SECOND_CALL: [f64; 5] = [
            1.4279664245144645,
            0.040299191863981565,
            0.8069751657968823,
            0.32146795592071375,
            -1.3511801079280183,
        ];
        assert_golden(&tiny_model(), [FIRST_CALL, SECOND_CALL]);
    }

    /// **A prompt's answer does not depend on how it is cut into calls**: the five tokens fed at
    /// once, three then two, and one at a time give the last row bit for bit — the recurrent state,
    /// the window and the cache carry across calls exactly.
    ///
    /// **Mutation.** Start each call's attention at position zero instead of where the session
    /// stands: the rotary and the cache place the later calls' tokens wrongly and the cut answers
    /// differ.
    #[test]
    fn the_answer_does_not_depend_on_the_calls_a_prompt_is_cut_into() {
        let model = tiny_model();
        let tokens = [3, 1, 4, 1, 0];
        let mut whole = model.session();
        let whole = whole.feed(&model, &tokens).expect("whole");
        let mut halves = model.session();
        halves.feed(&model, &tokens[..3]).expect("first");
        let halves = halves.feed(&model, &tokens[3..]).expect("second");
        let mut singles = model.session();
        let mut last = Vec::new();
        for token in tokens {
            last = singles.feed(&model, &[token]).expect("one token");
        }
        assert_eq!(whole, halves);
        assert_eq!(whole, last);
    }

    /// The file a real-model test reads: `variable`, or the bench directory, or `~/models`.
    fn real_file(variable: &str, name: &str) -> std::path::PathBuf {
        if let Some(path) = std::env::var_os(variable) {
            return std::path::PathBuf::from(path);
        }
        let bench = std::path::Path::new(tenta_test_models::path("bench")).join(name);
        if bench.is_file() {
            return bench;
        }
        std::path::PathBuf::from(std::env::var_os("HOME").expect("a home directory"))
            .join("models")
            .join(name)
    }

    /// **The frozen records of the two files, pinned with their margins** (TF-P02-077 review M-2):
    /// the synthetic prompt `1 + i` for `i < 512`, the first token and four greedy continuations,
    /// each step's margin over its runner-up to 1e-4 of the recorded run
    /// (`evidence/TF-P02-077/qwen35-cpu-reference-20261007.md`). These are the records the Metal
    /// engine is held to.
    #[test]
    #[ignore = "reads the 0.5 GB and 2.7 GB Qwen3.5 files and runs them in f64 for minutes"]
    fn the_two_files_give_their_frozen_records() {
        let registry = NumericRegistry::with_standard_formats().expect("the registry");
        let reference = |name| {
            RegisteredSemanticRef::of(
                registry
                    .resolve(&tenta_quant::standard_alias(&registry, name).expect("identity"))
                    .expect("resolved"),
            )
            .expect("a reference")
        };
        let (q4_k, q5_k, q6_k, q8_0) = (
            reference("gguf-q4-k"),
            reference("gguf-q5-k"),
            reference("gguf-q6-k"),
            reference("gguf-q8-0"),
        );
        let numeric = Qwen35Numeric {
            registry: &registry,
            q4_k: &q4_k,
            q5_k: &q5_k,
            q6_k: &q6_k,
            q8_0: &q8_0,
        };
        for (variable, name, tokens, margins) in [
            (
                "TENTA_QWEN35_08B",
                "Qwen3.5-0.8B-Q4_K_M.gguf",
                [75, 198, 1, 248_046, 198],
                [0.155_155, 0.531_933, 0.737_166, 0.055_377, 8.835_775],
            ),
            (
                "TENTA_QWEN35_4B",
                "Qwen3.5-4B-Q4_K_M.gguf",
                [334, 29, 198, 1, 198],
                [0.078_628, 0.078_496, 0.152_530, 1.241_686, 0.460_255],
            ),
        ] {
            let path = real_file(variable, name);
            let file = ReferenceGguf::open(&path).expect("the file");
            let shape = Qwen35Shape::read(&file).expect("the shape");
            let mut budget = BlockDecodeBudget::new(shape.load_budget(file.file_len()));
            let model = Qwen35Model::load(&file, &numeric, &mut budget).expect("loaded");
            let mut session = model.session();
            let prompt: Vec<u32> = (0..512).map(|index| 1 + index).collect();
            let mut row = session.feed(&model, &prompt).expect("the prompt");
            for (step, (token, margin)) in tokens.iter().zip(margins).enumerate() {
                let mut ranked: Vec<(usize, f32)> = row.iter().copied().enumerate().collect();
                ranked.sort_by(|left, right| right.1.total_cmp(&left.1));
                assert_eq!(ranked[0].0, *token as usize, "{name}: step {step}");
                let gap = f64::from(ranked[0].1 - ranked[1].1);
                assert!(
                    (gap - margin).abs() < 1e-4,
                    "{name}: step {step} margin {gap} against the recorded {margin}"
                );
                if step + 1 < tokens.len() {
                    row = session.feed(&model, &[*token]).expect("a continuation");
                }
            }
        }
    }
}
