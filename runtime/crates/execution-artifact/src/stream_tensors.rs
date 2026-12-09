// =============================================================================
// File: stream_tensors.rs
// Description: The tensors a routed-stream engine reads from a llama.cpp `qwen4exp` GGUF (profile `qwen4-exp` version 2,
//              ADR-0068 amendment of 2026-12-08): every layer's gated residual reads, its Gated DeltaNet or QSA mixer, its
//              routed feed-forward with the shared expert, the n-gram layer, the final mixer, the head and the embedding,
//              each by its GGUF name with the encodings an engine may read it in and the dimensions the shape gives it.
//              One list for every backend: a backend maps each tensor into its own buffers and refuses by name what it
//              does not compute.
// Example: let tensors = StreamTensors::of(&shape)?; tensors.admit(&metadata.sources)?;
// =============================================================================

//! **Written once, read by every backend** (the coordinator's rule of 2026-12-08: a mechanism of this model is shared,
//! a backend keeps its kernels). The names and dimensions are llama.cpp's `qwen4exp` tensor grammar at the shape's
//! widths; the encodings are those the published files store each tensor in (`Q8_0`, `BF16`, `F32`, `Q4_K`), and
//! where a file may store a residual product in either of two (`Q8_0` or `BF16`), both are admitted and the engine
//! reads the one the file chose. Dimensions are GGUF order: `k` the contraction (columns), `n` the rows, `outer` the
//! experts (one for a matrix or a vector).

use tenta_core_types::ModelShape;

use super::{ExecutionArtifactResult, ResidentMetadataSource, STREAM_GGUF_BF16, STREAM_GGUF_F32};
use super::{STREAM_GGUF_Q4_K, STREAM_GGUF_Q8_0};

fn refused(what: String) -> crate::ExecutionArtifactRefusal {
    crate::ExecutionArtifactRefusal::Invalid { message: what }
}

/// `Q8_0` alone.
pub const STREAM_Q8_ONLY: &[u32] = &[STREAM_GGUF_Q8_0];
/// `BF16` alone.
pub const STREAM_BF16_ONLY: &[u32] = &[STREAM_GGUF_BF16];
/// `F32` alone.
pub const STREAM_F32_ONLY: &[u32] = &[STREAM_GGUF_F32];
/// `Q4_K` alone.
pub const STREAM_Q4_K_ONLY: &[u32] = &[STREAM_GGUF_Q4_K];
/// A gated residual's product: `Q8_0` or `BF16`, as the file chose.
pub const STREAM_Q8_OR_BF16: &[u32] = &[STREAM_GGUF_Q8_0, STREAM_GGUF_BF16];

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

/// **One tensor an engine reads**: its GGUF name, the encodings it may be stored in, and its dimensions.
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
}

impl StreamTensor {
    fn matrix(name: String, encodings: &'static [u32], k: u64, n: u64) -> Self {
        Self {
            name,
            encodings,
            k,
            n,
            outer: 1,
        }
    }

    fn vector(name: String, values: u64) -> Self {
        Self::matrix(name, STREAM_F32_ONLY, values, 1)
    }

    /// The values the tensor holds.
    #[must_use]
    pub const fn values(&self) -> u64 {
        self.k * self.n * self.outer
    }

    /// **The source that holds this tensor**, held to its encodings and dimensions; a vector's dimensions are
    /// compared by their count of values (a file may write `[k]` or `[k, 1]`).
    ///
    /// # Errors
    /// A missing source, an encoding outside [`Self::encodings`] or other dimensions, by name.
    pub fn source<'a>(
        &self,
        sources: &'a [ResidentMetadataSource],
    ) -> ExecutionArtifactResult<&'a ResidentMetadataSource> {
        let source = sources
            .binary_search_by(|source| source.name.as_bytes().cmp(self.name.as_bytes()))
            .ok()
            .and_then(|at| sources.get(at))
            .ok_or_else(|| refused(format!("the qwen4-exp file holds no {}", self.name)))?;
        if !self.encodings.contains(&source.source_encoding) {
            return Err(refused(format!(
                "{} is stored in encoding {}; an engine reads it in {:?} only",
                self.name, source.source_encoding, self.encodings
            )));
        }
        let dimensions = &source.source_dimensions;
        let fits =
            match dimensions.as_slice() {
                [k] => self.n == 1 && self.outer == 1 && *k == self.k,
                [k, n] => self.outer == 1 && *k == self.k && *n == self.n,
                [k, n, outer] => *k == self.k && *n == self.n && *outer == self.outer,
                _ => false,
            } || (self.n == 1 && self.outer == 1 && dimensions.iter().product::<u64>() == self.k);
        if !fits {
            return Err(refused(format!(
                "{} is {dimensions:?}, not {} x {} x {}",
                self.name, self.k, self.n, self.outer
            )));
        }
        Ok(source)
    }
}

/// A gated residual read's tensors: the norm over the stream, the `down`-and-inject product and the `up` product.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamResidualTensors {
    pub norm: StreamTensor,
    /// `stream_width -> rank + branches` (the final mixer's: `stream_width -> rank`, no inject).
    pub down_inject: StreamTensor,
    pub up: StreamTensor,
}

/// A Gated DeltaNet mixer's tensors.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamGdnTensors {
    /// `hidden -> channels + inner`: `[q k v | z]`.
    pub qkv_gate: StreamTensor,
    /// `hidden -> 2 * value_heads`: `[beta | alpha]`.
    pub beta_alpha: StreamTensor,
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
    pub index_q: StreamTensor,
    pub index_k: StreamTensor,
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
    /// `hidden -> experts`, `F32`.
    pub router: StreamTensor,
    /// The shared expert's gate: `hidden` values, `F32`.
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
    /// The depthwise convolution's taps: `table_conv_kernel x stream_width`, `BF16`.
    pub conv: StreamTensor,
    pub norm_key: StreamTensor,
    pub norm_query: StreamTensor,
    pub norm_conv: StreamTensor,
}

/// **Every tensor a routed-stream engine reads**, the n-gram table excepted (its rows come from the host, group 50).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StreamTensors {
    pub figures: StreamFigures,
    pub layers: Vec<StreamLayerTensors>,
    pub ngram: StreamNgramTensors,
    pub final_mix: StreamResidualTensors,
    /// `hidden -> vocabulary`, `Q8_0`.
    pub head: StreamTensor,
    /// The embedding: `vocabulary` rows of `hidden`, `Q8_0`.
    pub embedding: StreamTensor,
}

impl StreamTensors {
    /// **The tensors of `shape`**, the routed experts' gate and up stacks as `merged` says the file holds them.
    ///
    /// # Errors
    /// A shape that is not a routed-stream shape.
    pub fn of(shape: &ModelShape, merged: bool) -> ExecutionArtifactResult<Self> {
        let f = StreamFigures::of(shape)?;
        let (hidden, width, rank, branches) = (f.hidden, f.stream_width(), f.rank, f.branches);
        let residual = |prefix: &str, kind: &str| StreamResidualTensors {
            norm: StreamTensor::vector(format!("{prefix}.hc_{kind}_norm.weight"), width),
            down_inject: StreamTensor::matrix(
                format!("{prefix}.hc_{kind}_down_inject.weight"),
                STREAM_Q8_OR_BF16,
                width,
                rank + branches,
            ),
            up: StreamTensor::matrix(
                format!("{prefix}.hc_{kind}_up.weight"),
                STREAM_Q8_OR_BF16,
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
                        STREAM_Q8_ONLY,
                        hidden,
                        2 * f.query_width(),
                    ),
                    k: StreamTensor::matrix(
                        n("attn_k.weight"),
                        STREAM_Q8_ONLY,
                        hidden,
                        f.kv_width(),
                    ),
                    v: StreamTensor::matrix(
                        n("attn_v.weight"),
                        STREAM_Q8_ONLY,
                        hidden,
                        f.kv_width(),
                    ),
                    q_norm: StreamTensor::vector(n("attn_q_norm.weight"), f.head_dim),
                    k_norm: StreamTensor::vector(n("attn_k_norm.weight"), f.head_dim),
                    out: StreamTensor::matrix(
                        n("attn_output.weight"),
                        STREAM_Q8_ONLY,
                        f.query_width(),
                        hidden,
                    ),
                    index_q: StreamTensor::matrix(
                        n("indexer.q_proj.weight"),
                        STREAM_Q8_OR_BF16,
                        hidden,
                        f.index_heads * f.index_width,
                    ),
                    index_k: StreamTensor::matrix(
                        n("indexer.k_proj.weight"),
                        STREAM_Q8_OR_BF16,
                        hidden,
                        f.index_width,
                    ),
                    index_q_norm: StreamTensor::vector(n("indexer.q_norm.weight"), f.index_width),
                    index_k_norm: StreamTensor::vector(n("indexer.k_norm.weight"), f.index_width),
                }))
            } else {
                StreamMixerTensors::Gdn(Box::new(StreamGdnTensors {
                    qkv_gate: StreamTensor::matrix(
                        n("attn_qkv_gate.weight"),
                        STREAM_Q8_ONLY,
                        hidden,
                        f.channels() + f.inner(),
                    ),
                    beta_alpha: StreamTensor::matrix(
                        n("ssm_beta_alpha.weight"),
                        STREAM_BF16_ONLY,
                        hidden,
                        2 * f.value_heads,
                    ),
                    conv: StreamTensor::vector(
                        n("ssm_conv1d.weight"),
                        f.conv_kernel * f.channels(),
                    ),
                    a: StreamTensor::vector(n("ssm_a"), f.value_heads),
                    dt_bias: StreamTensor::vector(n("ssm_dt.bias"), f.value_heads),
                    norm: StreamTensor::vector(n("ssm_norm.weight"), f.state),
                    out: StreamTensor::matrix(
                        n("ssm_out.weight"),
                        STREAM_Q8_ONLY,
                        f.inner(),
                        hidden,
                    ),
                }))
            };
            let gate_up = if merged {
                StreamGateUp::Merged(StreamTensor {
                    name: n("ffn_gate_up_exps.weight"),
                    encodings: STREAM_Q4_K_ONLY,
                    k: hidden,
                    n: 2 * f.expert_width,
                    outer: f.experts,
                })
            } else {
                let stack = |part: &str| StreamTensor {
                    name: n(&format!("ffn_{part}_exps.weight")),
                    encodings: STREAM_Q4_K_ONLY,
                    k: hidden,
                    n: f.expert_width,
                    outer: f.experts,
                };
                StreamGateUp::Split {
                    gate: stack("gate"),
                    up: stack("up"),
                }
            };
            layers.push(StreamLayerTensors {
                attn: residual(&p, "attn"),
                mixer,
                ffn: residual(&p, "ffn"),
                routed: StreamRoutedTensors {
                    router: StreamTensor::matrix(
                        n("ffn_gate_inp.weight"),
                        STREAM_F32_ONLY,
                        hidden,
                        f.experts,
                    ),
                    shared_gate: StreamTensor::vector(n("ffn_gate_inp_shexp.weight"), hidden),
                    gate_up,
                    down: StreamTensor {
                        name: n("ffn_down_exps.weight"),
                        encodings: STREAM_Q4_K_ONLY,
                        k: f.expert_width,
                        n: hidden,
                        outer: f.experts,
                    },
                    shared: [
                        StreamTensor::matrix(
                            n("ffn_gate_shexp.weight"),
                            STREAM_Q8_ONLY,
                            hidden,
                            f.shared_width,
                        ),
                        StreamTensor::matrix(
                            n("ffn_up_shexp.weight"),
                            STREAM_Q8_ONLY,
                            hidden,
                            f.shared_width,
                        ),
                        StreamTensor::matrix(
                            n("ffn_down_shexp.weight"),
                            STREAM_Q8_ONLY,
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
                STREAM_Q8_ONLY,
                f.table_values(),
                width,
            ),
            value: StreamTensor::matrix(
                format!("{t}.ple_value.weight"),
                STREAM_Q8_ONLY,
                f.table_values(),
                hidden,
            ),
            conv: StreamTensor::matrix(
                format!("{t}.ple_conv1d.weight"),
                STREAM_BF16_ONLY,
                f.table_conv_kernel,
                width,
            ),
            norm_key: StreamTensor::vector(format!("{t}.ple_norm_key.weight"), width),
            norm_query: StreamTensor::vector(format!("{t}.ple_norm_query.weight"), width),
            norm_conv: StreamTensor::vector(format!("{t}.ple_norm_conv.weight"), width),
        };
        let final_mix = StreamResidualTensors {
            norm: StreamTensor::vector("output_hc_norm.weight".to_owned(), width),
            down_inject: StreamTensor::matrix(
                "output_hc_down.weight".to_owned(),
                STREAM_Q8_OR_BF16,
                width,
                rank,
            ),
            up: StreamTensor::matrix(
                "output_hc_up.weight".to_owned(),
                STREAM_Q8_OR_BF16,
                rank,
                width,
            ),
        };
        Ok(Self {
            figures: f,
            layers,
            ngram,
            final_mix,
            head: StreamTensor::matrix(
                "output.weight".to_owned(),
                STREAM_Q8_ONLY,
                hidden,
                f.vocabulary,
            ),
            embedding: StreamTensor::matrix(
                "token_embd.weight".to_owned(),
                STREAM_Q8_ONLY,
                hidden,
                f.vocabulary,
            ),
        })
    }

    /// **The tensors of a file's sources**: [`Self::of`] with the gate and up stacks as the sources hold them
    /// (merged where `blk.0.ffn_gate_up_exps.weight` is a source).
    ///
    /// # Errors
    /// As [`Self::of`].
    pub fn of_sources(
        shape: &ModelShape,
        sources: &[ResidentMetadataSource],
    ) -> ExecutionArtifactResult<Self> {
        let merged = sources
            .binary_search_by(|source| source.name.as_bytes().cmp(b"blk.0.ffn_gate_up_exps.weight"))
            .is_ok();
        Self::of(shape, merged)
    }

    /// **Every tensor**, layer by layer and then the n-gram layer's, the final mixer's, the head and the embedding.
    pub fn all(&self) -> impl Iterator<Item = &StreamTensor> {
        fn residual(r: &StreamResidualTensors) -> [&StreamTensor; 3] {
            [&r.norm, &r.down_inject, &r.up]
        }
        self.layers
            .iter()
            .flat_map(move |layer| {
                let mut tensors: Vec<&StreamTensor> = residual(&layer.attn).to_vec();
                match &layer.mixer {
                    StreamMixerTensors::Gdn(g) => tensors.extend([
                        &g.qkv_gate,
                        &g.beta_alpha,
                        &g.conv,
                        &g.a,
                        &g.dt_bias,
                        &g.norm,
                        &g.out,
                    ]),
                    StreamMixerTensors::Qsa(q) => tensors.extend([
                        &q.q,
                        &q.k,
                        &q.v,
                        &q.q_norm,
                        &q.k_norm,
                        &q.out,
                        &q.index_q,
                        &q.index_k,
                        &q.index_q_norm,
                        &q.index_k_norm,
                    ]),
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

    /// **Holds every tensor to the sources** (each present, in an admitted encoding, of its dimensions), so a load
    /// is refused by name before any weight is placed.
    ///
    /// # Errors
    /// The first tensor [`StreamTensor::source`] refuses.
    pub fn admit(&self, sources: &[ResidentMetadataSource]) -> ExecutionArtifactResult<()> {
        self.all()
            .try_for_each(|tensor| tensor.source(sources).map(|_| ()))
    }
}
