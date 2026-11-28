// =============================================================================
// File: llama.rs
// Description: A whole-model CPU reference for the Llama-family encoders TentaFlow serves — Nemotron embed and rerank (Llama 3.2, bidirectional, Llama-3 rope scaling) and EuroBERT (bidirectional) — read from a Hugging Face directory, with mean or last-token pooling and an optional score row.
// Example: let model = LlamaEncoder::from_safetensors(&ReferenceSafetensors::open(dir)?)?; let pooled = model.pool(&tokens, Pooling::Mean)?;
// =============================================================================

//! **The block, as the published models define it** (`LlamaBidirectionalModel`, `EuroBertModel`):
//!
//! - `x = embed_tokens[token]`;
//! - per layer: `h = rms_norm(x) * input_layernorm`; `q = Wq h`, `k = Wk h`, `v = Wv h`; the
//!   rotary embedding rotates the two halves of each head (element `i` with `i + d/2`) by
//!   `position * inv_freq[i]`, where `inv_freq[i] = base^(-2i/d)`, adjusted by Llama-3 scaling when
//!   the configuration declares it; grouped-query attention over **every** position (no causal
//!   mask) with scale `1/sqrt(d)`; `x += Wo attention`; `h = rms_norm(x) * post_attention_layernorm`;
//!   `x += Wdown (silu(Wgate h) * Wup h)`;
//! - `hidden = rms_norm(x) * norm` at every position.
//!
//! Pooling is the model's declaration: the mean over every position (Nemotron, `pooling: avg`,
//! prompt included) or the last position (EuroBERT nano, `pooling_mode_lasttoken`). The reranker
//! applies its `score` row to the pooled vector and divides by `temperature`.
//!
//! **Independent by construction (ADR-0002).** Reads through this crate's own safetensors reader,
//! reduces in `f64`, and shares nothing with a backend.

use std::f64::consts::PI;

use crate::ReferenceError;
use crate::qwen3::{Matrix, Qwen3Error, add_in_place, dot, project, rms_in_place, rms_rows};
use crate::safetensors::{Json, ReferenceSafetensors};

/// How the published model pools its hidden states into one vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pooling {
    /// The mean of every position's hidden state.
    Mean,
    /// The last position's hidden state.
    Last,
}

/// Llama-3 rope scaling, as `rope_scaling` declares it with `rope_type: "llama3"`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Llama3Scaling {
    pub factor: f64,
    pub low_frequency_factor: f64,
    pub high_frequency_factor: f64,
    pub original_context: f64,
}

/// Every width the reference reads, from `config.json` and the tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaShape {
    pub layers: usize,
    pub hidden: usize,
    pub feed_forward: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub vocabulary: usize,
    pub epsilon: f32,
    pub rope_base: f64,
    pub scaling: Option<Llama3Scaling>,
    pub bidirectional: bool,
}

impl LlamaShape {
    #[must_use]
    pub const fn query_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    #[must_use]
    pub const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    /// **The rotary frequencies of one head**, `base^(-2i/d)` for `i < d/2`, through Llama-3
    /// scaling when declared: frequencies whose wavelength is below `original / high` are kept,
    /// above `original / low` are divided by `factor`, and the band between is interpolated.
    #[must_use]
    pub fn inverse_frequencies(&self) -> Vec<f64> {
        let half = self.head_dim / 2;
        (0..half)
            .map(|index| {
                let frequency = self
                    .rope_base
                    .powf(-2.0 * index as f64 / self.head_dim as f64);
                let Some(scaling) = self.scaling else {
                    return frequency;
                };
                let wavelength = 2.0 * PI / frequency;
                let low_wavelength = scaling.original_context / scaling.low_frequency_factor;
                let high_wavelength = scaling.original_context / scaling.high_frequency_factor;
                if wavelength < high_wavelength {
                    frequency
                } else if wavelength > low_wavelength {
                    frequency / scaling.factor
                } else {
                    let smooth = (scaling.original_context / wavelength
                        - scaling.low_frequency_factor)
                        / (scaling.high_frequency_factor - scaling.low_frequency_factor);
                    (1.0 - smooth) * frequency / scaling.factor + smooth * frequency
                }
            })
            .collect()
    }
}

struct Layer {
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
}

/// A whole Llama-family encoder, widened once into `f32`.
pub struct LlamaEncoder {
    shape: LlamaShape,
    embedding: Matrix,
    norm: Vec<f32>,
    layers: Vec<Layer>,
    /// The reranker's `score` row and its temperature, when the model carries one.
    score: Option<(Vec<f32>, f64)>,
}

impl LlamaEncoder {
    /// Reads a Hugging Face `llama_bidirec` (Nemotron) or `eurobert` directory.
    pub fn from_safetensors(model: &ReferenceSafetensors) -> Result<Self, Qwen3Error> {
        let config = model.config();
        let usize_of = |key: &'static str| model.config_usize(key).map_err(Qwen3Error::from);
        let model_type = config
            .get("model_type")
            .and_then(Json::as_text)
            .unwrap_or("");
        let bidirectional = match model_type {
            "llama_bidirec" | "eurobert" => true,
            "llama" => config
                .get("use_bidirectional_attention")
                .and_then(Json::as_bool)
                .unwrap_or(false),
            other => return Err(Qwen3Error::UnexpectedArchitecture(other.to_owned())),
        };
        let prefix = if model.has("model.embed_tokens.weight") {
            "model."
        } else {
            ""
        };
        let rope_base = config
            .get("rope_theta")
            .and_then(Json::as_f64)
            .or_else(|| {
                config
                    .get("rope_parameters")
                    .and_then(|parameters| parameters.get("rope_theta"))
                    .and_then(Json::as_f64)
            })
            .ok_or(Qwen3Error::MissingMetadata("rope_theta"))?;
        let scaling = match config.get("rope_scaling") {
            Some(scaling @ Json::Object(_))
                if scaling.get("rope_type").and_then(Json::as_text) == Some("llama3") =>
            {
                let number = |key: &'static str| {
                    scaling
                        .get(key)
                        .and_then(Json::as_f64)
                        .ok_or(Qwen3Error::MissingMetadata(key))
                };
                Some(Llama3Scaling {
                    factor: number("factor")?,
                    low_frequency_factor: number("low_freq_factor")?,
                    high_frequency_factor: number("high_freq_factor")?,
                    original_context: number("original_max_position_embeddings")?,
                })
            }
            None | Some(Json::Null) => None,
            Some(_) => return Err(Qwen3Error::MissingMetadata("a rope_scaling this reads")),
        };
        let embedding_name = format!("{prefix}embed_tokens.weight");
        let embedding_shape =
            model.logical_shape(&embedding_name, model.config_usize("hidden_size")?)?;
        let hidden = usize_of("hidden_size")?;
        let query_heads = usize_of("num_attention_heads")?;
        let shape = LlamaShape {
            layers: usize_of("num_hidden_layers")?,
            hidden,
            feed_forward: usize_of("intermediate_size")?,
            query_heads,
            kv_heads: usize_of("num_key_value_heads")?,
            head_dim: model
                .config_usize("head_dim")
                .unwrap_or(hidden / query_heads.max(1)),
            vocabulary: embedding_shape.first().copied().unwrap_or(0),
            epsilon: model.config_f64("rms_norm_eps")? as f32,
            rope_base,
            scaling,
            bidirectional,
        };
        if shape.query_heads == 0
            || shape.kv_heads == 0
            || !shape.query_heads.is_multiple_of(shape.kv_heads)
            || !shape.head_dim.is_multiple_of(2)
            || embedding_shape != [shape.vocabulary, shape.hidden]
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
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("{prefix}layers.{layer}.{part}.weight");
            layers.push(Layer {
                attn_norm: vector(&name("input_layernorm"), shape.hidden)?,
                ffn_norm: vector(&name("post_attention_layernorm"), shape.hidden)?,
                query: matrix(&name("self_attn.q_proj"), shape.hidden, shape.query_width())?,
                key: matrix(&name("self_attn.k_proj"), shape.hidden, shape.kv_width())?,
                value: matrix(&name("self_attn.v_proj"), shape.hidden, shape.kv_width())?,
                output: matrix(&name("self_attn.o_proj"), shape.query_width(), shape.hidden)?,
                gate: matrix(&name("mlp.gate_proj"), shape.hidden, shape.feed_forward)?,
                up: matrix(&name("mlp.up_proj"), shape.hidden, shape.feed_forward)?,
                down: matrix(&name("mlp.down_proj"), shape.feed_forward, shape.hidden)?,
            });
        }
        let score = if model.has("score.weight") {
            let temperature = config
                .get("temperature")
                .and_then(Json::as_f64)
                .unwrap_or(1.0);
            Some((model.read("score.weight", &[1, shape.hidden])?, temperature))
        } else {
            None
        };
        Ok(Self {
            shape,
            embedding: matrix(&embedding_name, shape.hidden, shape.vocabulary)?,
            norm: vector(&format!("{prefix}norm.weight"), shape.hidden)?,
            layers,
            score,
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
    pub const fn shape(&self) -> &LlamaShape {
        &self.shape
    }

    /// **Every position's hidden state after the final norm**, for `tokens` as one sequence.
    pub fn hidden_states(&self, tokens: &[u32]) -> Result<Vec<Vec<f32>>, Qwen3Error> {
        let shape = &self.shape;
        let count = tokens.len();
        if count == 0 {
            return Err(Qwen3Error::InvalidInputLength(0));
        }
        let mut hidden = Vec::with_capacity(count * shape.hidden);
        for token in tokens {
            let row = *token as usize;
            if row >= shape.vocabulary {
                return Err(Qwen3Error::TokenOutsideVocabulary(*token));
            }
            hidden.extend_from_slice(self.embedding.row(row));
        }
        let frequencies = shape.inverse_frequencies();
        for layer in &self.layers {
            let normed = rms_rows(&hidden, shape.hidden, &layer.attn_norm, shape.epsilon);
            let mut query = project(&layer.query, &normed, count);
            let mut key = project(&layer.key, &normed, count);
            let value = project(&layer.value, &normed, count);
            for position in 0..count {
                for head in 0..shape.query_heads {
                    let start = position * shape.query_width() + head * shape.head_dim;
                    rotate(
                        &mut query[start..start + shape.head_dim],
                        position,
                        &frequencies,
                    );
                }
                for head in 0..shape.kv_heads {
                    let start = position * shape.kv_width() + head * shape.head_dim;
                    rotate(
                        &mut key[start..start + shape.head_dim],
                        position,
                        &frequencies,
                    );
                }
            }
            let attended = attention(shape, &query, &key, &value, count);
            add_in_place(&mut hidden, &project(&layer.output, &attended, count));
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
            add_in_place(&mut hidden, &project(&layer.down, &activated, count));
        }
        let mut rows: Vec<Vec<f32>> = hidden.chunks(shape.hidden).map(<[f32]>::to_vec).collect();
        for row in &mut rows {
            rms_in_place(row, &self.norm, shape.epsilon);
            if row.iter().any(|value| !value.is_finite()) {
                return Err(Qwen3Error::Reference(ReferenceError::NonFiniteOutput));
            }
        }
        Ok(rows)
    }

    /// **The pooled vector, before any normalization**: the mean or the last of
    /// [`Self::hidden_states`], in `f64`.
    pub fn pool(&self, tokens: &[u32], pooling: Pooling) -> Result<Vec<f32>, Qwen3Error> {
        let rows = self.hidden_states(tokens)?;
        Ok(match pooling {
            Pooling::Last => rows
                .last()
                .cloned()
                .ok_or(Qwen3Error::InvalidInputLength(0))?,
            Pooling::Mean => mean_rows(&rows, self.shape.hidden),
        })
    }

    /// **The reranker's score** of one rendered pair: the `score` row of the mean-pooled vector,
    /// divided by the configured temperature. Refused for a model with no score row.
    pub fn score(&self, tokens: &[u32]) -> Result<f64, Qwen3Error> {
        let (row, temperature) = self
            .score
            .as_ref()
            .ok_or(Qwen3Error::MissingMetadata("score.weight"))?;
        let pooled = self.pool(tokens, Pooling::Mean)?;
        Ok(dot(row, &pooled) / temperature)
    }
}

/// **The mean of every row**, column by column, summed in `f64` and divided by the number of rows:
/// the pooling the published Nemotron embedder declares (`mean_tokens`, every position counted).
fn mean_rows(rows: &[Vec<f32>], width: usize) -> Vec<f32> {
    (0..width)
        .map(|column| {
            (rows.iter().map(|row| f64::from(row[column])).sum::<f64>() / rows.len() as f64) as f32
        })
        .collect()
}

/// The rotate-half rotary embedding with explicit per-pair frequencies, in `f64`.
pub(crate) fn rotate(head: &mut [f32], position: usize, frequencies: &[f64]) {
    let half = head.len() / 2;
    for (index, frequency) in frequencies.iter().enumerate().take(half) {
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let first = f64::from(head[index]);
        let second = f64::from(head[index + half]);
        head[index] = (first * cos - second * sin) as f32;
        head[index + half] = (first * sin + second * cos) as f32;
    }
}

/// Grouped-query attention over every position — or the causal prefix when the shape is not
/// bidirectional — with the softmax in `f64`.
fn attention(
    shape: &LlamaShape,
    query: &[f32],
    key: &[f32],
    value: &[f32],
    count: usize,
) -> Vec<f32> {
    let group = shape.query_heads / shape.kv_heads;
    let scale = 1.0 / (shape.head_dim as f64).sqrt();
    let mut output = vec![0.0_f32; count * shape.query_width()];
    std::thread::scope(|scope| {
        let workers = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(count)
            .max(1);
        let per_worker = count.div_ceil(workers);
        for (band, slice) in output
            .chunks_mut(per_worker * shape.query_width())
            .enumerate()
        {
            scope.spawn(move || {
                for (offset, row) in slice.chunks_mut(shape.query_width()).enumerate() {
                    let position = band * per_worker + offset;
                    let reach = if shape.bidirectional {
                        count
                    } else {
                        position + 1
                    };
                    for head in 0..shape.query_heads {
                        let kv_head = head / group;
                        let q_start = position * shape.query_width() + head * shape.head_dim;
                        let q = &query[q_start..q_start + shape.head_dim];
                        let scores: Vec<f64> = (0..reach)
                            .map(|other| {
                                let k_start = other * shape.kv_width() + kv_head * shape.head_dim;
                                dot(q, &key[k_start..k_start + shape.head_dim]) * scale
                            })
                            .collect();
                        let peak = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                        let weights: Vec<f64> =
                            scores.iter().map(|score| (score - peak).exp()).collect();
                        let total: f64 = weights.iter().sum();
                        for element in 0..shape.head_dim {
                            let mut sum = 0.0_f64;
                            for (other, weight) in weights.iter().enumerate() {
                                let v_start = other * shape.kv_width() + kv_head * shape.head_dim;
                                sum += weight * f64::from(value[v_start + element]);
                            }
                            row[head * shape.head_dim + element] = (sum / total) as f32;
                        }
                    }
                }
            });
        }
    });
    output
}

#[cfg(test)]
mod tests {
    use super::{Llama3Scaling, LlamaShape, attention, mean_rows};

    /// **The mean pools every row and divides by their number** (TF-P02-079 review L-9): three rows
    /// `[1, 2]`, `[3, 4]`, `[5, 9]` pool to `[3, 5]`.
    ///
    /// Mutation caught: dividing by `n + 1` (`[2.25, 3.75]`) or by one row fewer.
    #[test]
    fn the_mean_pools_every_row_and_divides_by_their_number() {
        let rows = vec![vec![1.0_f32, 2.0], vec![3.0, 4.0], vec![5.0, 9.0]];
        assert_eq!(mean_rows(&rows, 2), vec![3.0, 5.0]);
    }

    /// **Llama-3 rope scaling keeps, divides and interpolates the published way** (review L-9),
    /// at Nemotron's own figures over a head of 64: base `5e5`, factor 32, low 1, high 4, original
    /// context 8192. Pairs 15, 16 and 17 fall in the band, at smoothing `0.593`, `0.281` and
    /// `0.075`; 14 is kept and 18 divided. The expected figures were computed separately from
    /// Hugging Face's `_compute_llama3_parameters` formula.
    ///
    /// Mutation caught: swapping `smooth` and `1 - smooth` inside the band, or either edge.
    #[test]
    fn llama3_scaling_keeps_divides_and_interpolates_by_the_published_formula() {
        let shape = LlamaShape {
            layers: 1,
            hidden: 64,
            feed_forward: 64,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 64,
            vocabulary: 1,
            epsilon: 1e-5,
            rope_base: 500_000.0,
            scaling: Some(Llama3Scaling {
                factor: 32.0,
                low_frequency_factor: 1.0,
                high_frequency_factor: 4.0,
                original_context: 8192.0,
            }),
            bidirectional: true,
        };
        let frequencies = shape.inverse_frequencies();
        for (index, expected) in [
            (14, 0.003_211_445_994_752_591),
            (15, 0.001_290_547_928_209_264),
            (16, 0.000_429_556_796_559_368_15),
            (17, 9.708_287_802_627_67e-5),
            (18, 1.946_163_818_483_112_5e-5),
        ] {
            let found = frequencies[index];
            assert!(
                ((found - expected) / expected).abs() < 1e-12,
                "pair {index}: {found} against {expected}"
            );
        }
    }

    /// **Bidirectional attention lets the first position read the last; causal attention does
    /// not.** One head of width two, two positions, keys equal so the weights are one half each:
    /// bidirectional, position 0 answers the mean of both values `[(1 + 3)/2, (0 + 4)/2] = [2, 2]`;
    /// causal, it answers its own value `[1, 0]`. Position 1 answers `[2, 2]` either way.
    ///
    /// Mutation caught: a causal mask under `bidirectional` (Nemotron and EuroBERT encode every
    /// token with the whole input in view).
    #[test]
    fn bidirectional_attention_reads_every_position() {
        let mut shape = LlamaShape {
            layers: 1,
            hidden: 2,
            feed_forward: 1,
            query_heads: 1,
            kv_heads: 1,
            head_dim: 2,
            vocabulary: 1,
            epsilon: 1e-5,
            rope_base: 10_000.0,
            scaling: None,
            bidirectional: true,
        };
        let query = [1.0, 0.0, 1.0, 0.0];
        let key = [0.5, 0.5, 0.5, 0.5];
        let value = [1.0, 0.0, 3.0, 4.0];
        assert_eq!(
            attention(&shape, &query, &key, &value, 2),
            vec![2.0, 2.0, 2.0, 2.0]
        );
        shape.bidirectional = false;
        assert_eq!(
            attention(&shape, &query, &key, &value, 2),
            vec![1.0, 0.0, 2.0, 2.0]
        );
    }

    fn shape(scaling: Option<Llama3Scaling>) -> LlamaShape {
        LlamaShape {
            layers: 16,
            hidden: 2048,
            feed_forward: 8192,
            query_heads: 32,
            kv_heads: 8,
            head_dim: 64,
            vocabulary: 128_256,
            epsilon: 1e-5,
            rope_base: 500_000.0,
            scaling,
            bidirectional: true,
        }
    }

    /// **Llama-3 rope scaling keeps the high frequencies, divides the low ones and interpolates the
    /// band between**, as `rope_type: "llama3"` defines it. With Nemotron's figures (factor 32,
    /// low 1, high 4, original 8192) the first frequency (wavelength 2π) is kept and the last
    /// (wavelength far above 8192) is divided by 32.
    #[test]
    fn llama3_scaling_keeps_high_and_divides_low_frequencies() {
        let plain = shape(None).inverse_frequencies();
        let scaled = shape(Some(Llama3Scaling {
            factor: 32.0,
            low_frequency_factor: 1.0,
            high_frequency_factor: 4.0,
            original_context: 8192.0,
        }))
        .inverse_frequencies();
        assert_eq!(plain.len(), 32);
        assert_eq!(scaled[0], plain[0]);
        assert!((scaled[31] - plain[31] / 32.0).abs() < 1e-18);
        let between = scaled
            .iter()
            .zip(&plain)
            .filter(|(scaled, plain)| *scaled < *plain && **scaled > **plain / 32.0)
            .count();
        assert!(between > 0, "the band between is interpolated");
    }
}
