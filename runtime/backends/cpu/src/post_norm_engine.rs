// =============================================================================
// File: post_norm_engine.rs
// Description: The CPU's post-norm encoder (profile kind 15, ADR-0043 amendment of 2026-12-01): the RoBERTa-style cross-encoder read in place from its resident image, every value f32, its last hidden rows a function of the sequence alone.
// Example: let hidden = model.encode(&tokens)?;
// =============================================================================

//! **What this is.** The reference engine of the Polish reranker on the CPU: the oracle every GPU backend's encode
//! word is held to, and the CPU's own serving engine. It reads the `post-norm-encoder` image the producer lays out
//! (every tensor `F32` as released: a matrix row-major in the weights span, a vector a constant) and answers the last
//! hidden rows of one sequence; the host reads the first one and runs the classifier (`cls.*`) itself.
//!
//! **The model.** `x = LayerNorm(token[id] + position[t])` with the position table's row `t` (the converter moved the
//! release's padding offset of two into the table); then each layer, post-norm:
//! `x = LayerNorm(x + O·attention(Qx+q, Kx+k, Vx+v) + o)` and `x = LayerNorm(x + D·GELU(Ux+u) + d)`. The attention is
//! bidirectional over the sequence, sixteen heads of sixty-four scaled by `1/8`.
//!
//! **Numerics.** Every value is `f32`. A matrix product is the vision tower's `F32` product
//! ([`crate::vision_engine::f32_product_rows`]): each output one dot product through sixteen lanes in ascending column
//! order and the fixed tree, no fused multiply-add, at every SIMD level. An attention score is a sequential sum over
//! the head's elements times the scale; the softmax subtracts the row's maximum, sums the exponentials in ascending
//! position order and divides once; the weighted values are summed in ascending position order. LayerNorm is
//! Whisper's: the mean, then the mean squared deviation, each a sequential sum. GELU is the exact
//! `0.5 x (1 + erf(x / sqrt 2))` rounded once from `f64` ([`crate::whisper_engine::gelu`]). No order depends on how
//! many sequences a call carries or how work is split between threads, so **a sequence's rows are the same bits alone
//! or beside any other**. No bit identity with another engine is claimed.

use std::sync::{Arc, Mutex, PoisonError};
use tenta_cpu_simd::{Isa, WorkerPool};
use tenta_execution_artifact::{PostNormMetadata, ResidentMetadata};

/// The participants one product or one attention takes.
const PARTICIPANTS: usize = 32;

/// **Why the engine refused**: an image it cannot read (a load's refusal), or memory it could not take (`BUSY`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum PostNormRefusal {
    Invalid(String),
    Busy(String),
}

impl std::fmt::Display for PostNormRefusal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(reason) | Self::Busy(reason) => f.write_str(reason),
        }
    }
}

fn invalid(reason: impl Into<String>) -> PostNormRefusal {
    PostNormRefusal::Invalid(reason.into())
}

/// **The geometry an engine runs**, the block's words as host sizes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct PostNormShape {
    pub hidden: usize,
    pub heads: usize,
    pub feed_forward: usize,
    pub layers: usize,
    pub positions: usize,
    pub vocabulary: usize,
    pub epsilon: f32,
}

impl PostNormShape {
    fn of(block: &PostNormMetadata) -> Result<Self, PostNormRefusal> {
        block
            .admit()
            .map_err(|error| invalid(format!("the post-norm block: {error}")))?;
        let size = |value: u32| usize::try_from(value).map_err(|_| invalid("a post-norm size"));
        let shape = Self {
            hidden: size(block.hidden)?,
            heads: size(block.heads)?,
            feed_forward: size(block.feed_forward)?,
            layers: size(block.layers)?,
            positions: size(block.positions)?,
            vocabulary: size(block.vocabulary)?,
            epsilon: f32::from_bits(block.epsilon_bits),
        };
        // the product's sixteen lanes run over whole chunks of the inputs
        if !shape.hidden.is_multiple_of(16) || !shape.feed_forward.is_multiple_of(16) {
            return Err(invalid(
                "the CPU post-norm encoder runs widths of whole sixteens",
            ));
        }
        Ok(shape)
    }

    pub(crate) const fn head_width(&self) -> usize {
        self.hidden / self.heads
    }
}

/// An `F32` plane of the weights arena: `rows` outputs of `columns` inputs, row-major, from byte `start`.
#[derive(Clone, Copy, Debug)]
struct Plane {
    start: usize,
    rows: usize,
    columns: usize,
}

impl Plane {
    const fn bytes(self) -> std::ops::Range<usize> {
        self.start..self.start + self.rows * self.columns * 4
    }
}

struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

struct Linear {
    plane: Plane,
    bias: Vec<f32>,
}

struct Layer {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    attention_norm: Norm,
    up: Linear,
    down: Linear,
    output_norm: Norm,
}

/// **A loaded post-norm encoder**: its shape, the arena its planes and tables are read from in place, and the vectors
/// copied out of the constants span.
pub(crate) struct PostNormModel {
    shape: PostNormShape,
    weights: Arc<Vec<u8>>,
    token_table: Plane,
    position_table: Plane,
    embedding_norm: Norm,
    layers: Vec<Layer>,
    /// The bytes copied out of the constants span: what the model holds beyond the arena.
    copied_bytes: u64,
    isa: Isa,
}

/// Reads the image's sources by name, each held to its span and size.
struct Sources<'a> {
    metadata: &'a ResidentMetadata,
    weights: &'a [u8],
    constants: &'a [u8],
    copied: u64,
}

impl Sources<'_> {
    fn find(&self, name: &str, span: u32, elements: usize) -> Result<usize, PostNormRefusal> {
        let source = self
            .metadata
            .sources
            .iter()
            .find(|source| source.name == name)
            .ok_or_else(|| invalid(format!("the post-norm image has no `{name}`")))?;
        let start = usize::try_from(source.destination_offset)
            .map_err(|_| invalid(format!("`{name}` lies past this host's addresses")))?;
        if source.destination_span != span
            || source.destination_encoding != 0
            || source.destination_length != (elements * 4) as u64
        {
            return Err(invalid(format!(
                "`{name}` is not {elements} F32 values in span {span}"
            )));
        }
        let within = if span == 0 {
            self.weights.len()
        } else {
            self.constants.len()
        };
        if start + elements * 4 > within {
            return Err(invalid(format!("`{name}` lies past its span")));
        }
        Ok(start)
    }

    fn vector(&mut self, name: &str, count: usize) -> Result<Vec<f32>, PostNormRefusal> {
        let start = self.find(name, 1, count)?;
        let mut out = Vec::new();
        out.try_reserve_exact(count)
            .map_err(|_| PostNormRefusal::Busy(format!("`{name}` could not be copied")))?;
        out.extend(
            self.constants[start..start + count * 4]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word)),
        );
        self.copied += (count * 4) as u64;
        Ok(out)
    }

    fn plane(&self, name: &str, rows: usize, columns: usize) -> Result<Plane, PostNormRefusal> {
        Ok(Plane {
            start: self.find(name, 0, rows * columns)?,
            rows,
            columns,
        })
    }

    fn norm(&mut self, prefix: &str, width: usize) -> Result<Norm, PostNormRefusal> {
        Ok(Norm {
            weight: self.vector(&format!("{prefix}.weight"), width)?,
            bias: self.vector(&format!("{prefix}.bias"), width)?,
        })
    }

    fn linear(
        &mut self,
        prefix: &str,
        rows: usize,
        columns: usize,
    ) -> Result<Linear, PostNormRefusal> {
        Ok(Linear {
            plane: self.plane(&format!("{prefix}.weight"), rows, columns)?,
            bias: self.vector(&format!("{prefix}.bias"), rows)?,
        })
    }
}

impl PostNormModel {
    /// **The model of a sealed image**: every source the engine reads found by name and held to its span, encoding and
    /// size; the planes and tables read in place from `weights`, the vectors copied out of `constants`.
    ///
    /// # Errors
    ///
    /// An image without the post-norm block, a source missing or of another shape, or memory not taken.
    pub(crate) fn from_resident(
        metadata: &ResidentMetadata,
        weights: &Arc<Vec<u8>>,
        constants: &[u8],
    ) -> Result<Self, PostNormRefusal> {
        let block = metadata
            .post_norm
            .as_ref()
            .ok_or_else(|| invalid("a post-norm image carries the post-norm block"))?;
        let shape = PostNormShape::of(block)?;
        let (h, f) = (shape.hidden, shape.feed_forward);
        let mut sources = Sources {
            metadata,
            weights,
            constants,
            copied: 0,
        };
        let mut layers = Vec::new();
        layers
            .try_reserve_exact(shape.layers)
            .map_err(|_| PostNormRefusal::Busy("the post-norm layers".to_owned()))?;
        for layer in 0..shape.layers {
            let name = |suffix: &str| format!("blk.{layer}.{suffix}");
            layers.push(Layer {
                query: sources.linear(&name("attn_q"), h, h)?,
                key: sources.linear(&name("attn_k"), h, h)?,
                value: sources.linear(&name("attn_v"), h, h)?,
                output: sources.linear(&name("attn_output"), h, h)?,
                attention_norm: sources.norm(&name("attn_output_norm"), h)?,
                up: sources.linear(&name("ffn_up"), f, h)?,
                down: sources.linear(&name("ffn_down"), h, f)?,
                output_norm: sources.norm(&name("layer_output_norm"), h)?,
            });
        }
        let token_table = sources.plane("token_embd.weight", shape.vocabulary, h)?;
        let position_table = sources.plane("position_embd.weight", shape.positions, h)?;
        let embedding_norm = sources.norm("token_embd_norm", h)?;
        Ok(Self {
            shape,
            weights: Arc::clone(weights),
            token_table,
            position_table,
            embedding_norm,
            layers,
            copied_bytes: sources.copied,
            isa: Isa::configured(),
        })
    }

    pub(crate) const fn shape(&self) -> &PostNormShape {
        &self.shape
    }

    /// The bytes the model copied out of the constants span.
    pub(crate) const fn copied_bytes(&self) -> u64 {
        self.copied_bytes
    }

    fn table_row(&self, table: Plane, row: usize, out: &mut [f32]) {
        let start = table.start + row * table.columns * 4;
        for (value, word) in out.iter_mut().zip(
            self.weights[start..start + table.columns * 4]
                .as_chunks::<4>()
                .0,
        ) {
            *value = f32::from_le_bytes(*word);
        }
    }

    fn linear(&self, linear: &Linear, x: &[f32], tokens: usize, out: &mut [f32], residual: bool) {
        let plane = linear.plane;
        crate::vision_engine::f32_product_rows(
            self.isa,
            PARTICIPANTS,
            &self.weights[plane.bytes()],
            plane.rows,
            plane.columns,
            &linear.bias,
            x,
            tokens,
            out,
            residual,
        );
    }

    /// **The last hidden rows of one sequence** (`tokens.len() x hidden` values, row-major).
    ///
    /// # Errors
    ///
    /// An empty sequence, one past the position table, a token past the vocabulary, or memory not taken.
    pub(crate) fn encode(&self, tokens: &[u32]) -> Result<Vec<f32>, PostNormRefusal> {
        let s = self.shape;
        let (n, h, f) = (tokens.len(), s.hidden, s.feed_forward);
        if n == 0 || n > s.positions {
            return Err(invalid(format!(
                "a post-norm sequence holds 1 to {} tokens, not {n}",
                s.positions
            )));
        }
        let zeroed = |len: usize| -> Result<Vec<f32>, PostNormRefusal> {
            let mut values = Vec::new();
            values
                .try_reserve_exact(len)
                .map_err(|_| PostNormRefusal::Busy("the post-norm working rows".to_owned()))?;
            values.resize(len, 0.0);
            Ok(values)
        };
        let mut x = zeroed(n * h)?;
        let mut sum = zeroed(h)?;
        let mut position = zeroed(h)?;
        for (t, &token) in tokens.iter().enumerate() {
            let id = usize::try_from(token).unwrap_or(usize::MAX);
            if id >= s.vocabulary {
                return Err(invalid(format!(
                    "token {token} is past the vocabulary of {}",
                    s.vocabulary
                )));
            }
            self.table_row(self.token_table, id, &mut sum);
            self.table_row(self.position_table, t, &mut position);
            for (value, p) in sum.iter_mut().zip(&position) {
                *value += p;
            }
            layer_norm(
                &sum,
                &self.embedding_norm,
                s.epsilon,
                &mut x[t * h..(t + 1) * h],
            );
        }
        let (mut q, mut k, mut v) = (zeroed(n * h)?, zeroed(n * h)?, zeroed(n * h)?);
        let mut context = zeroed(n * h)?;
        let mut wide = zeroed(n * f)?;
        let mut row = zeroed(h)?;
        for layer in &self.layers {
            self.linear(&layer.query, &x, n, &mut q, false);
            self.linear(&layer.key, &x, n, &mut k, false);
            self.linear(&layer.value, &x, n, &mut v, false);
            self.attention(&q, &k, &v, n, &mut context);
            // the residual stream takes the output projection, then its norm
            self.linear(&layer.output, &context, n, &mut x, true);
            norm_rows(&mut x, &layer.attention_norm, s.epsilon, h, &mut row);
            self.linear(&layer.up, &x, n, &mut wide, false);
            for value in &mut wide {
                *value = crate::whisper_engine::gelu(*value);
            }
            self.linear(&layer.down, &wide, n, &mut x, true);
            norm_rows(&mut x, &layer.output_norm, s.epsilon, h, &mut row);
        }
        Ok(x)
    }

    /// **Bidirectional attention of every head** into `context` (`n x hidden`): a task a head, each query's scores a
    /// sequential sum scaled by `1 / sqrt(head width)`, the softmax and the weighted values in ascending position order.
    fn attention(&self, q: &[f32], k: &[f32], v: &[f32], n: usize, context: &mut [f32]) {
        let (h, d) = (self.shape.hidden, self.shape.head_width());
        let scale = 1.0 / (d as f32).sqrt();
        let heads: Vec<Mutex<Vec<f32>>> = (0..self.shape.heads)
            .map(|_| Mutex::new(vec![0.0_f32; n * d]))
            .collect();
        let mut lease = WorkerPool::global().lease_spanning(PARTICIPANTS);
        lease.run(self.shape.heads, &|head| {
            let mut out = heads[head].lock().unwrap_or_else(PoisonError::into_inner);
            let mut scores = vec![0.0_f32; n];
            let column = head * d;
            for i in 0..n {
                let query = &q[i * h + column..i * h + column + d];
                let mut max = f32::NEG_INFINITY;
                for (j, score) in scores.iter_mut().enumerate() {
                    let key = &k[j * h + column..j * h + column + d];
                    let dot = query
                        .iter()
                        .zip(key)
                        .fold(0.0_f32, |sum, (a, b)| sum + a * b);
                    *score = dot * scale;
                    max = max.max(*score);
                }
                let mut total = 0.0_f32;
                for score in &mut scores {
                    *score = (*score - max).exp();
                    total += *score;
                }
                let into = &mut out[i * d..(i + 1) * d];
                into.fill(0.0);
                for (j, weight) in scores.iter().enumerate() {
                    let value = &v[j * h + column..j * h + column + d];
                    for (to, x) in into.iter_mut().zip(value) {
                        *to += weight * x;
                    }
                }
                for to in into.iter_mut() {
                    *to /= total;
                }
            }
        });
        drop(lease);
        for (head, values) in heads.into_iter().enumerate() {
            let values = values.into_inner().unwrap_or_else(PoisonError::into_inner);
            for (i, from) in values.chunks_exact(d).enumerate() {
                context[i * h + head * d..i * h + (head + 1) * d].copy_from_slice(from);
            }
        }
    }
}

/// LayerNorm of one row: `(x - mean) / sqrt(var + eps) * w + b`, the mean and the variance each a sequential sum.
fn layer_norm(input: &[f32], norm: &Norm, epsilon: f32, out: &mut [f32]) {
    let n = input.len() as f32;
    let mean = input.iter().fold(0.0_f32, |sum, x| sum + x) / n;
    let variance = input
        .iter()
        .fold(0.0_f32, |sum, x| sum + (x - mean) * (x - mean))
        / n;
    let inverse = (variance + epsilon).sqrt().recip();
    for (((to, x), w), b) in out.iter_mut().zip(input).zip(&norm.weight).zip(&norm.bias) {
        *to = (x - mean) * inverse * w + b;
    }
}

/// LayerNorm of every row of `x` in place, through `row`.
fn norm_rows(x: &mut [f32], norm: &Norm, epsilon: f32, width: usize, row: &mut [f32]) {
    for values in x.chunks_exact_mut(width) {
        layer_norm(values, norm, epsilon, row);
        values.copy_from_slice(row);
    }
}

#[cfg(test)]
#[path = "post_norm_engine_tests.rs"]
mod tests;
