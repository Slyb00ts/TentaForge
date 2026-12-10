// =============================================================================
// File: qwen4_exp_gguf.rs
// Description: The f32 oracle's store over a llama.cpp `qwen4exp` GGUF (Qwen4-35B-A3B's `Q4_K_M` first): the configuration from the file's own `qwen4exp.*` keys, every tensor the oracle reads by its Hugging Face name with each of llama.cpp's converter transformations undone, the routed experts dequantized one at a time as a row reaches them, and the n-gram table read a row at a time.
// Example: let store = Qwen4ExpGgufStore::open(path)?; let logits = teacher_forced(store.config(), &store, &sequences, &mut |_| {})?;
// =============================================================================

//! **The reference on the file the engines serve.** AMD's and NVIDIA's `Stream` engines read a llama.cpp `qwen4exp`
//! file; the oracle (`crate::qwen4_exp`) is defined over the Hugging Face checkpoint's names and conventions. This store
//! answers the oracle's names from the GGUF, read with this crate's own reader (ADR-0002: nothing shared with a
//! backend), every value exact: `F32`, `BF16`, `F16` and `Q8_0` decoded by their layout, `Q4_K`, `Q5_K`, `Q6_K` and
//! `IQ4_NL` through the `tenta-quant` registry that defines them.
//!
//! **What llama.cpp's converter did, undone here** (`conversion/qwen4exp.py` and `conversion/qwen.py`'s
//! `Qwen3NextModel` and `_LinearAttentionVReorderBase`; `tenta_model_formats::qwen4exp`'s list):
//!
//! - every zero-centred RMS norm gain is stored as `1 + w` (`hc_*_norm`, `output_hc_norm`, `attn_q_norm`,
//!   `attn_k_norm`, `indexer.q_norm`, `indexer.k_norm`, `ple_norm_*`): the store answers `stored − 1`, so the oracle's
//!   `1 + w` is the stored gain again (exactly wherever `stored − 1` is exact, every gain in `[0.5, ∞)`); the Gated
//!   DeltaNet's output norm (`ssm_norm`) is a plain gain, as stored;
//! - `ssm_a` is `−exp(A_log)`: the store answers the `f32` whose `tenta-exp` is the stored magnitude where one lies
//!   within a few ulps of its logarithm (the oracle computes `−exp(A_log)` again), else the rounded logarithm;
//! - the DeltaNet's value heads are reordered from grouped by key head (`h = k · r + v`) to tiled (`t = v · K + k`) in
//!   the `v` and `z` rows of `attn_qkv_gate`, the `β` and `α` rows of `ssm_beta_alpha`, the `v` channels of
//!   `ssm_conv1d`, `ssm_a`, `ssm_dt.bias` and the columns of `ssm_out`: the store puts head `h` back where it was;
//! - matrices that read one input are merged (`attn_qkv_gate` = `[q k v | z]`, `ssm_beta_alpha` = `[β | α]`,
//!   `hc_*_down_inject` = `[down | inject]`, `ffn_gate_up_exps` = `[gate | up]` an expert): the store cuts the rows
//!   back apart, and reads the split form where a file carries it;
//! - the indexer's `index_qk_proj` is split into `indexer.q_proj` and `indexer.k_proj`: joined again;
//! - the convolutions' `[channels, 1, kernel]` are squeezed to `[channels, kernel]`: the same order;
//! - the n-gram table's 512 shards are one tensor `per_layer_token_embd` (`IQ4_NL` in the published `Q4_K_M`): read a
//!   row at a time; the hash's buffers are the file's metadata (`ple.layer_multipliers`, `ple.head_offsets`,
//!   `ple.head_vocab_sizes`), answered as the checkpoint's `I64` buffers so the oracle holds its own derivation to them.
//!
//! **The configuration** is the one `Qwen4ExpConfig::from_json` builds from a checkpoint's `config.json`, its keys
//! written from the file's metadata (`Qwen4ExpGgufStore::config`): the DeltaNet's output gate is `sigmoid` (llama.cpp's
//! `build_norm_gated`), the router's top-k renormalised (`build_moe_ffn`'s `norm_w`), the n-gram end-of-text id the
//! file's `ple.eos_token_id`. The prediction block (`nextn`) is not read.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex};

use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q4_K_BLOCK_BYTES, Q5_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_ELEMENTS, RegisteredSemanticRef,
    ScalarByteOrder, decode_block, standard_alias,
};

use crate::gguf::{ReferenceGguf, ReferenceQuantization, ReferenceTensor, ReferenceValue};
use crate::qwen4_exp::{
    ExpertFetch, ExpertWeights, Experts, Qwen4ExpConfig, Qwen4ExpError, Qwen4ExpStore, RowFetch,
    TableValues,
};
use crate::safetensors::Json;

/// The architecture the file must name.
const ARCHITECTURE: &str = "qwen4exp";
/// `IQ4_NL`'s block: 32 values under one half-precision scale, 18 bytes.
const IQ4_NL_BLOCK_BYTES: usize = 18;
/// How far from the rounded logarithm the store looks for an `A_log` whose exponential is the stored magnitude.
const A_LOG_SEARCH_ULPS: i32 = 8;

fn failed(what: impl std::fmt::Display) -> Qwen4ExpError {
    Qwen4ExpError::Config(what.to_string())
}

// ------------------------------------------------------------------------------------------------
// Decoding
// ------------------------------------------------------------------------------------------------

/// **The block storages the registry defines** (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`); every other format the file holds
/// is decoded by its layout (`ReferenceQuantization::decode_row`).
struct Decoder {
    registry: NumericRegistry,
    q4_k: RegisteredSemanticRef,
    q5_k: RegisteredSemanticRef,
    q6_k: RegisteredSemanticRef,
    iq4_nl: RegisteredSemanticRef,
}

impl Decoder {
    fn standard() -> Result<Self, Qwen4ExpError> {
        let registry = NumericRegistry::with_standard_formats().map_err(failed)?;
        let reference = |name: &str| -> Result<RegisteredSemanticRef, Qwen4ExpError> {
            let alias = standard_alias(&registry, name).map_err(failed)?;
            let resolved = registry.resolve(&alias).map_err(failed)?;
            let reference = RegisteredSemanticRef::of(resolved).map_err(failed)?;
            registry
                .require_standard_block_storage(&reference, name)
                .map_err(failed)?;
            Ok(reference)
        };
        let (q4_k, q5_k, q6_k, iq4_nl) = (
            reference("gguf-q4-k")?,
            reference("gguf-q5-k")?,
            reference("gguf-q6-k")?,
            reference("gguf-iq4-nl")?,
        );
        Ok(Self {
            registry,
            q4_k,
            q5_k,
            q6_k,
            iq4_nl,
        })
    }

    /// Whole rows stored as `format` decoded into `out` (`source` exactly their bytes).
    fn decode(
        &self,
        format: ReferenceQuantization,
        columns: usize,
        source: &[u8],
        out: &mut [f32],
    ) -> Result<(), Qwen4ExpError> {
        let (storage, block_bytes, block_elements) = match format {
            ReferenceQuantization::Q4K => (&self.q4_k, Q4_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Q5K => (&self.q5_k, Q5_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Q6K => (&self.q6_k, Q6_K_BLOCK_BYTES, K_QUANT_ELEMENTS),
            ReferenceQuantization::Iq4Nl => (&self.iq4_nl, IQ4_NL_BLOCK_BYTES, Q8_0_ELEMENTS),
            layout => {
                let row_bytes = layout.row_bytes(columns).map_err(failed)?;
                for (row, bytes) in out.chunks_mut(columns).zip(source.chunks(row_bytes)) {
                    layout.decode_row(bytes, row).map_err(failed)?;
                }
                return Ok(());
            }
        };
        if !source.len().is_multiple_of(block_bytes)
            || out.len() != source.len() / block_bytes * block_elements
        {
            return Err(failed(format!(
                "{} {format:?} bytes for {} values",
                source.len(),
                out.len()
            )));
        }
        let blocks = (source.len() / block_bytes) as u64;
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks,
            input_bytes: source.len() as u64,
            output_elements: blocks * block_elements as u64,
        });
        let mut bits = [0_u32; K_QUANT_ELEMENTS];
        for (values, block) in out
            .chunks_exact_mut(block_elements)
            .zip(source.chunks_exact(block_bytes))
        {
            decode_block(
                &self.registry,
                storage,
                BlockInput {
                    bytes: block,
                    offset: 0,
                    order: ScalarByteOrder::Little,
                },
                &mut bits[..block_elements],
                &mut budget,
            )
            .map_err(failed)?;
            for (value, word) in values.iter_mut().zip(&bits[..block_elements]) {
                *value = f32::from_bits(*word);
            }
        }
        Ok(())
    }
}

/// **The file's bytes and the registry, shared** by the store, its expert fetches and its table reads.
struct Source {
    file: Mutex<ReferenceGguf>,
    tensors: HashMap<String, ReferenceTensor>,
    decoder: Decoder,
}

impl Source {
    fn tensor(&self, name: &str) -> Result<&ReferenceTensor, Qwen4ExpError> {
        self.tensors
            .get(name)
            .ok_or_else(|| failed(format!("the file has no tensor `{name}`")))
    }

    fn has(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// **`count` rows of `name` from `first`, as `f32`**: the bytes read under the file's lock, the rows decoded in
    /// bands on every core.
    fn rows(&self, name: &str, first: usize, count: usize) -> Result<Vec<f32>, Qwen4ExpError> {
        let tensor = self.tensor(name)?;
        let columns = tensor.columns().map_err(failed)?;
        let bytes = self
            .file
            .lock()
            .map_err(|_| failed("the file's lock"))?
            .read_rows(tensor, first, count)
            .map_err(failed)?;
        let row_bytes = tensor.quantization.row_bytes(columns).map_err(failed)?;
        let mut values = vec![0.0_f32; count * columns];
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZeroUsize::get)
            .min(count.max(1));
        let band = count.div_ceil(threads).max(1);
        let format = tensor.quantization;
        std::thread::scope(|scope| -> Result<(), Qwen4ExpError> {
            let handles: Vec<_> = values
                .chunks_mut(band * columns)
                .zip(bytes.chunks(band * row_bytes))
                .map(|(out, source)| {
                    scope.spawn(move || self.decoder.decode(format, columns, source, out))
                })
                .collect();
            for handle in handles {
                handle
                    .join()
                    .map_err(|_| failed("a decoding thread panicked"))??;
            }
            Ok(())
        })?;
        Ok(values)
    }

    fn whole(&self, name: &str) -> Result<Vec<f32>, Qwen4ExpError> {
        let rows = self.tensor(name)?.rows().map_err(failed)?;
        self.rows(name, 0, rows)
    }
}

// ------------------------------------------------------------------------------------------------
// The transformations
// ------------------------------------------------------------------------------------------------

/// **Value heads from tiled back to grouped**: `values` past its first `skip` elements is `value_heads` blocks of
/// `head` elements in llama.cpp's tiled order (block `t = v · K + k`); the answer puts the block of grouped head
/// `h = k · r + v` at `h` (the inverse of `_LinearAttentionVReorderBase._reorder_v_heads` along a row axis).
fn grouped_heads(
    values: &[f32],
    skip: usize,
    head: usize,
    key_heads: usize,
    value_heads: usize,
) -> Vec<f32> {
    let per_key = value_heads / key_heads;
    let mut out = Vec::with_capacity(values.len());
    out.extend_from_slice(&values[..skip]);
    let tiled = &values[skip..];
    for grouped in 0..value_heads {
        let (key, within) = (grouped / per_key, grouped % per_key);
        let at = within * key_heads + key;
        out.extend_from_slice(&tiled[at * head..(at + 1) * head]);
    }
    out
}

/// The same along each row's columns (`ssm_out`'s inputs): `rows` rows of `value_heads · head` columns.
fn grouped_columns(values: &[f32], head: usize, key_heads: usize, value_heads: usize) -> Vec<f32> {
    values
        .chunks(value_heads * head)
        .flat_map(|row| grouped_heads(row, 0, head, key_heads, value_heads))
        .collect()
}

/// **`A_log` from `ssm_a = −exp(A_log)`**: the `f32` within [`A_LOG_SEARCH_ULPS`] of the rounded logarithm whose
/// `tenta-exp`, rounded to `f32`, is the stored magnitude, else the rounded logarithm.
fn a_log_of(stored: f32) -> f32 {
    let magnitude = -stored;
    let guess = f64::from(magnitude).ln() as f32;
    let exp = |value: f32| tenta_numerics::tenta_exp(f64::from(value)) as f32;
    if exp(guess) == magnitude {
        return guess;
    }
    let (mut up, mut down) = (guess, guess);
    for _ in 0..A_LOG_SEARCH_ULPS {
        (up, down) = (up.next_up(), down.next_down());
        for candidate in [up, down] {
            if exp(candidate) == magnitude {
                return candidate;
            }
        }
    }
    guess
}

/// **How one oracle tensor is made from the file's**.
enum Plan {
    /// A tensor as stored.
    Whole(String),
    /// A zero-centred gain stored as `1 + w`: `stored − 1`.
    Centred(String),
    /// Rows `first..first + count` of a merged matrix.
    Rows {
        name: String,
        first: usize,
        count: usize,
    },
    /// The inner plan's value heads put back in grouped order (see [`grouped_heads`]).
    Grouped {
        inner: Box<Plan>,
        skip: usize,
        head: usize,
    },
    /// The inner plan's columns' value heads put back in grouped order (see [`grouped_columns`]).
    GroupedColumns { inner: Box<Plan>, head: usize },
    /// Several plans' values one after another.
    Joined(Vec<Plan>),
    /// `A_log` of the inner plan's `−exp(A_log)`.
    ALog(Box<Plan>),
}

impl Plan {
    fn exists(&self, source: &Source) -> bool {
        match self {
            Self::Whole(name) | Self::Centred(name) | Self::Rows { name, .. } => source.has(name),
            Self::Grouped { inner, .. }
            | Self::GroupedColumns { inner, .. }
            | Self::ALog(inner) => inner.exists(source),
            Self::Joined(parts) => parts.iter().all(|part| part.exists(source)),
        }
    }

    fn values(&self, source: &Source, config: &Qwen4ExpConfig) -> Result<Vec<f32>, Qwen4ExpError> {
        let (key_heads, value_heads) = (config.key_heads, config.value_heads);
        Ok(match self {
            Self::Whole(name) => source.whole(name)?,
            Self::Centred(name) => source
                .whole(name)?
                .into_iter()
                .map(|value| value - 1.0)
                .collect(),
            Self::Rows { name, first, count } => source.rows(name, *first, *count)?,
            Self::Grouped { inner, skip, head } => grouped_heads(
                &inner.values(source, config)?,
                *skip,
                *head,
                key_heads,
                value_heads,
            ),
            Self::GroupedColumns { inner, head } => grouped_columns(
                &inner.values(source, config)?,
                *head,
                key_heads,
                value_heads,
            ),
            Self::Joined(parts) => {
                let mut values = Vec::new();
                for part in parts {
                    values.extend(part.values(source, config)?);
                }
                values
            }
            Self::ALog(inner) => inner
                .values(source, config)?
                .into_iter()
                .map(a_log_of)
                .collect(),
        })
    }
}

// ------------------------------------------------------------------------------------------------
// The store
// ------------------------------------------------------------------------------------------------

/// **A llama.cpp `qwen4exp` GGUF as the oracle's store.**
pub struct Qwen4ExpGgufStore {
    source: Arc<Source>,
    config: Qwen4ExpConfig,
    /// The n-gram hash's buffers: the multipliers, the heads' offsets and their sizes.
    hash: [Vec<i64>; 3],
}

impl Qwen4ExpGgufStore {
    /// Opens the file, reads its configuration from its own keys and refuses a file that is not `qwen4exp`.
    ///
    /// # Errors
    ///
    /// A file the reader refuses, a key missing or of the wrong kind, a configuration the oracle refuses.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, Qwen4ExpError> {
        let file = ReferenceGguf::open(path).map_err(failed)?;
        let architecture = file
            .metadata("general.architecture")
            .and_then(ReferenceValue::as_text);
        if architecture != Some(ARCHITECTURE) {
            return Err(failed(format!(
                "general.architecture {architecture:?} is not {ARCHITECTURE}"
            )));
        }
        let tensors = file
            .tensor_names()
            .map(|name| Ok((name.to_owned(), file.tensor(name).map_err(failed)?.clone())))
            .collect::<Result<HashMap<_, _>, Qwen4ExpError>>()?;
        let integers = |key: &str| -> Result<Vec<i64>, Qwen4ExpError> {
            file.metadata(&format!("{ARCHITECTURE}.{key}"))
                .and_then(ReferenceValue::as_array)
                .ok_or_else(|| failed(format!("no {ARCHITECTURE}.{key} array")))?
                .iter()
                .map(|value| match value {
                    ReferenceValue::Unsigned(value) => i64::try_from(*value).map_err(failed),
                    ReferenceValue::Signed(value) => Ok(*value),
                    other => Err(failed(format!("{key} holds {other:?}"))),
                })
                .collect()
        };
        let hash = [
            integers("ple.layer_multipliers")?,
            integers("ple.head_offsets")?,
            integers("ple.head_vocab_sizes")?,
        ];
        let json = config_json(&file, &tensors, &hash[2])?;
        let config = Qwen4ExpConfig::from_json(&json)?;
        Ok(Self {
            source: Arc::new(Source {
                file: Mutex::new(file),
                tensors,
                decoder: Decoder::standard()?,
            }),
            config,
            hash,
        })
    }

    /// The configuration read from the file's keys.
    #[must_use]
    pub const fn config(&self) -> &Qwen4ExpConfig {
        &self.config
    }

    /// The file's dimensions of `name` (GGUF order, the row's length first), if it holds the tensor.
    #[must_use]
    pub fn dimensions(&self, name: &str) -> Option<&[u64]> {
        self.source
            .tensors
            .get(name)
            .map(|tensor| tensor.dimensions.as_slice())
    }

    /// **How the oracle's `name` is made from the file**, `None` for a name the file does not answer.
    #[allow(clippy::too_many_lines)]
    fn plan(&self, name: &str) -> Option<Plan> {
        let config = &self.config;
        let whole = |name: &str| Plan::Whole(name.to_owned());
        let centred = |name: &str| Plan::Centred(name.to_owned());
        if name == "lm_head.weight" {
            return Some(whole("output.weight"));
        }
        let name = name.strip_prefix("model.")?;
        match name {
            "embed_tokens.weight" => return Some(whole("token_embd.weight")),
            "hyper_connection_mixer.hc_norm.weight" => {
                return Some(centred("output_hc_norm.weight"));
            }
            "hyper_connection_mixer.input_mix_weight_down.weight" => {
                return Some(whole("output_hc_down.weight"));
            }
            "hyper_connection_mixer.input_mix_weight_up.weight" => {
                return Some(whole("output_hc_up.weight"));
            }
            _ => {}
        }
        let rest = name.strip_prefix("layers.")?;
        let (layer, rest) = rest.split_once('.')?;
        let layer: usize = layer.parse().ok()?;
        if layer >= config.layers.len() {
            return None;
        }
        let blk = |suffix: &str| format!("blk.{layer}.{suffix}");
        // a merged matrix's rows, or its split half where the file carries that form
        let either = |merged: &str, first: usize, count: usize, split: &str| -> Plan {
            if self.source.has(&blk(merged)) {
                Plan::Rows {
                    name: blk(merged),
                    first,
                    count,
                }
            } else {
                Plan::Whole(blk(split))
            }
        };
        let (rank, branches) = (config.branch_rank, config.branches);
        let hidden = config.hidden;
        let key_span = config.key_heads * config.key_dim;
        let channels = 2 * key_span + config.value_heads * config.value_dim;
        let inner = config.value_heads * config.value_dim;
        let value_dim = config.value_dim;
        let grouped = |inner: Plan, skip: usize, head: usize| Plan::Grouped {
            inner: Box::new(inner),
            skip,
            head,
        };
        for (hf, gguf) in [
            ("attn_hyper_connection.", "attn"),
            ("mlp_hyper_connection.", "ffn"),
        ] {
            if let Some(part) = rest.strip_prefix(hf) {
                return match part {
                    "hc_norm.weight" => Some(Plan::Centred(blk(&format!("hc_{gguf}_norm.weight")))),
                    "input_mix_weight_up.weight" => {
                        Some(Plan::Whole(blk(&format!("hc_{gguf}_up.weight"))))
                    }
                    "input_mix_weight_down.weight" => Some(either(
                        &format!("hc_{gguf}_down_inject.weight"),
                        0,
                        rank,
                        &format!("hc_{gguf}_down.weight"),
                    )),
                    "block_inject_weight.weight" => Some(either(
                        &format!("hc_{gguf}_down_inject.weight"),
                        rank,
                        branches,
                        &format!("hc_{gguf}_inject.weight"),
                    )),
                    _ => None,
                };
            }
        }
        let plan = match rest {
            // ---- Gated DeltaNet ----
            "linear_attn.in_proj_qkv.weight" => grouped(
                either("attn_qkv_gate.weight", 0, channels, "attn_qkv.weight"),
                2 * key_span * hidden,
                value_dim * hidden,
            ),
            "linear_attn.in_proj_z.weight" => grouped(
                either("attn_qkv_gate.weight", channels, inner, "attn_gate.weight"),
                0,
                value_dim * hidden,
            ),
            "linear_attn.in_proj_b.weight" => grouped(
                either(
                    "ssm_beta_alpha.weight",
                    0,
                    config.value_heads,
                    "ssm_beta.weight",
                ),
                0,
                hidden,
            ),
            "linear_attn.in_proj_a.weight" => grouped(
                either(
                    "ssm_beta_alpha.weight",
                    config.value_heads,
                    config.value_heads,
                    "ssm_alpha.weight",
                ),
                0,
                hidden,
            ),
            "linear_attn.conv1d.weight" => grouped(
                whole(&blk("ssm_conv1d.weight")),
                2 * key_span * config.conv_kernel,
                value_dim * config.conv_kernel,
            ),
            "linear_attn.dt_bias" => grouped(whole(&blk("ssm_dt.bias")), 0, 1),
            "linear_attn.A_log" => Plan::ALog(Box::new(grouped(whole(&blk("ssm_a")), 0, 1))),
            "linear_attn.norm.weight" => whole(&blk("ssm_norm.weight")),
            "linear_attn.out_proj.weight" => Plan::GroupedColumns {
                inner: Box::new(whole(&blk("ssm_out.weight"))),
                head: value_dim,
            },
            // ---- sparse attention and its indexer ----
            "self_attn.q_proj.weight" => whole(&blk("attn_q.weight")),
            "self_attn.k_proj.weight" => whole(&blk("attn_k.weight")),
            "self_attn.v_proj.weight" => whole(&blk("attn_v.weight")),
            "self_attn.o_proj.weight" => whole(&blk("attn_output.weight")),
            "self_attn.q_norm.weight" => centred(&blk("attn_q_norm.weight")),
            "self_attn.k_norm.weight" => centred(&blk("attn_k_norm.weight")),
            "self_attn.indexer.index_qk_proj.weight" => Plan::Joined(vec![
                whole(&blk("indexer.q_proj.weight")),
                whole(&blk("indexer.k_proj.weight")),
            ]),
            "self_attn.indexer.q_layernorm.weight" => centred(&blk("indexer.q_norm.weight")),
            "self_attn.indexer.k_layernorm.weight" => centred(&blk("indexer.k_norm.weight")),
            // ---- the routed block's dense parts ----
            "mlp.gate.weight" => whole(&blk("ffn_gate_inp.weight")),
            "mlp.shared_expert.gate_proj.weight" => whole(&blk("ffn_gate_shexp.weight")),
            "mlp.shared_expert.up_proj.weight" => whole(&blk("ffn_up_shexp.weight")),
            "mlp.shared_expert.down_proj.weight" => whole(&blk("ffn_down_shexp.weight")),
            "mlp.shared_expert_gate.weight" => whole(&blk("ffn_gate_inp_shexp.weight")),
            // ---- the n-gram layer ----
            "ple.key_proj.weight" => whole(&blk("ple_key.weight")),
            "ple.value_proj.weight" => whole(&blk("ple_value.weight")),
            "ple.norm_key.weight" => centred(&blk("ple_norm_key.weight")),
            "ple.norm_query.weight" => centred(&blk("ple_norm_query.weight")),
            "ple.norm_conv.weight" => centred(&blk("ple_norm_conv.weight")),
            "ple.conv1d.weight" => whole(&blk("ple_conv1d.weight")),
            _ => return None,
        };
        Some(plan)
    }

    /// The n-gram hash buffer an oracle name ends with: its index in `hash`.
    fn hash_buffer(name: &str) -> Option<usize> {
        [
            "ple_embedding.layer_multipliers",
            "ple_embedding.ngram_heads_offsets",
            "ple_embedding.ngram_heads_vocab_sizes",
        ]
        .iter()
        .position(|suffix| name.ends_with(suffix))
    }
}

/// **The checkpoint's `config.json` keys, written from the file's metadata** (llama.cpp's converter's
/// `set_gguf_parameters` read backwards), for `Qwen4ExpConfig::from_json`.
fn config_json(
    file: &ReferenceGguf,
    tensors: &HashMap<String, ReferenceTensor>,
    head_sizes: &[i64],
) -> Result<Json, Qwen4ExpError> {
    let key = |name: &str| format!("{ARCHITECTURE}.{name}");
    let value = |name: &str| -> Result<&ReferenceValue, Qwen4ExpError> {
        file.metadata(&key(name))
            .ok_or_else(|| failed(format!("no {}", key(name))))
    };
    let count = |name: &str| -> Result<usize, Qwen4ExpError> {
        value(name)?
            .as_usize()
            .ok_or_else(|| failed(format!("{} is not a count", key(name))))
    };
    let float = |name: &str| -> Result<f64, Qwen4ExpError> {
        match value(name)? {
            ReferenceValue::Float(value) => Ok(*value),
            other => Err(failed(format!("{} is {other:?}", key(name)))),
        }
    };
    let array = |name: &str| -> Result<&[ReferenceValue], Qwen4ExpError> {
        value(name)?
            .as_array()
            .ok_or_else(|| failed(format!("{} is not an array", key(name))))
    };
    let number = |value: usize| Json::Number(value as f64);
    let hidden = count("embedding_length")?;
    let head_dim = count("attention.key_length")?;
    let layers = count("block_count")?
        - file
            .metadata(&key("nextn_predict_layers"))
            .and_then(ReferenceValue::as_usize)
            .unwrap_or(0);
    let recurrent = array("attention.recurrent_layers")?;
    let layer_types = (0..layers)
        .map(
            |layer| match recurrent.get(layer).and_then(ReferenceValue::as_bool) {
                Some(true) => Ok(Json::Text("linear_attention".to_owned())),
                Some(false) => Ok(Json::Text("full_attention".to_owned())),
                None => Err(failed(format!("no recurrence flag for layer {layer}"))),
            },
        )
        .collect::<Result<Vec<_>, _>>()?;
    let ratio = array("attention.compress_ratios")?
        .iter()
        .filter_map(ReferenceValue::as_usize)
        .find(|ratio| *ratio > 0)
        .ok_or_else(|| failed("no sparse attention block's compress ratio"))?;
    let vocabulary = tensors
        .get("token_embd.weight")
        .ok_or_else(|| failed("no token_embd.weight"))?
        .rows()
        .map_err(failed)?;
    let value_heads = count("ssm.time_step_rank")?;
    let ngram_size = count("ple.ngram_size")?;
    let heads_per_ngram = count("ple.heads_per_ngram")?;
    let ple_layers = array("ple.layers")?
        .iter()
        .map(|layer| {
            layer
                .as_usize()
                .map(|layer| number(layer + 1))
                .ok_or_else(|| failed("a PLE layer is not a count"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // the first head's size is the first prime from the base on: the base that names it
    let base = usize::try_from(*head_sizes.first().ok_or_else(|| failed("no n-gram head"))?)
        .map_err(failed)?;
    let mut rope = std::collections::BTreeMap::new();
    rope.insert("rope_type".to_owned(), Json::Text("default".to_owned()));
    rope.insert(
        "rope_theta".to_owned(),
        Json::Number(float("rope.freq_base")?),
    );
    rope.insert(
        "partial_rotary_factor".to_owned(),
        Json::Number(count("rope.dimension_count")? as f64 / head_dim as f64),
    );
    let entries: Vec<(&str, Json)> = vec![
        ("model_type", Json::Text("qwen4_moe_text".to_owned())),
        ("vocab_size", number(vocabulary)),
        ("hidden_size", number(hidden)),
        ("num_hidden_layers", number(layers)),
        ("layer_types", Json::Array(layer_types)),
        (
            "num_attention_heads",
            number(count("attention.head_count")?),
        ),
        (
            "num_key_value_heads",
            number(count("attention.head_count_kv")?),
        ),
        ("head_dim", number(head_dim)),
        ("rope_parameters", Json::Object(rope)),
        (
            "rms_norm_eps",
            Json::Number(float("attention.layer_norm_rms_epsilon")?),
        ),
        ("hidden_act", Json::Text("silu".to_owned())),
        ("output_gate_type", Json::Text("sigmoid".to_owned())),
        ("hc_count", number(count("hyper_connection.count")?)),
        ("hc_lowrank", number(count("hyper_connection.low_rank")?)),
        (
            "indexer_n_heads",
            number(count("attention.indexer.head_count")?),
        ),
        (
            "indexer_head_dim",
            number(count("attention.indexer.key_length")?),
        ),
        ("indexer_budget", number(count("attention.indexer.top_k")?)),
        ("indexer_compress_ratio", number(ratio)),
        ("linear_num_key_heads", number(count("ssm.group_count")?)),
        ("linear_num_value_heads", number(value_heads)),
        ("linear_key_head_dim", number(count("ssm.state_size")?)),
        (
            "linear_value_head_dim",
            number(count("ssm.inner_size")? / value_heads.max(1)),
        ),
        ("linear_conv_kernel_dim", number(count("ssm.conv_kernel")?)),
        ("num_experts", number(count("expert_count")?)),
        ("num_experts_per_tok", number(count("expert_used_count")?)),
        (
            "moe_intermediate_size",
            number(count("expert_feed_forward_length")?),
        ),
        (
            "shared_expert_intermediate_size",
            number(count("expert_shared_feed_forward_length")?),
        ),
        ("norm_topk_prob", Json::Bool(true)),
        ("ple_layer_ids", Json::Array(ple_layers)),
        (
            "ple_embed_dim",
            number(count("embedding_length_per_layer_input")? * (ngram_size - 1) * heads_per_ngram),
        ),
        ("ple_conv_kernel_size", number(count("ple.conv_kernel")?)),
        ("ngram_size", number(ngram_size)),
        ("heads_per_ngram", number(heads_per_ngram)),
        ("ngram_vocab_size_base", number(base)),
        ("eos_token_id", number(count("ple.eos_token_id")?)),
        ("mtp_num_hidden_layers", number(0)),
    ];
    Ok(Json::Object(
        entries
            .into_iter()
            .map(|(name, value)| (name.to_owned(), value))
            .collect(),
    ))
}

impl Qwen4ExpStore for Qwen4ExpGgufStore {
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError> {
        let plan = self
            .plan(name)
            .ok_or_else(|| failed(format!("the file answers no `{name}`")))?;
        let values = plan.values(&self.source, &self.config)?;
        let elements: usize = shape.iter().product();
        if values.len() != elements {
            return Err(failed(format!(
                "`{name}`: {} values, not {shape:?}",
                values.len()
            )));
        }
        Ok(values)
    }

    fn has(&self, name: &str) -> bool {
        Self::hash_buffer(name).is_some()
            || self
                .plan(name)
                .is_some_and(|plan| plan.exists(&self.source))
    }

    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError> {
        let index = Self::hash_buffer(name)
            .ok_or_else(|| failed(format!("the file holds no integer buffer `{name}`")))?;
        let values = self.hash[index].clone();
        if values.len() != length {
            return Err(failed(format!(
                "`{name}`: {} values, not {length}",
                values.len()
            )));
        }
        Ok(values)
    }

    fn experts(
        &self,
        prefix: &str,
        experts: usize,
        width: usize,
        hidden: usize,
    ) -> Result<Experts, Qwen4ExpError> {
        let layer = prefix
            .strip_prefix("model.layers.")
            .and_then(|rest| rest.strip_suffix(".mlp"))
            .ok_or_else(|| failed(format!("experts under `{prefix}`")))?;
        let name = |role: &str| format!("blk.{layer}.{role}.weight");
        let joined = self.source.has(&name("ffn_gate_up_exps"));
        for (role, rows, columns) in [
            if joined {
                ("ffn_gate_up_exps", 2 * width, hidden)
            } else {
                ("ffn_gate_exps", width, hidden)
            },
            ("ffn_down_exps", hidden, width),
        ] {
            let tensor = self.source.tensor(&name(role))?;
            if tensor.dimensions != [columns as u64, rows as u64, experts as u64] {
                return Err(failed(format!(
                    "{} is {:?}, not [{columns}, {rows}, {experts}]",
                    name(role),
                    tensor.dimensions
                )));
            }
        }
        Ok(Experts::Fetched(Arc::new(ExpertRows {
            source: Arc::clone(&self.source),
            gate: name(if joined {
                "ffn_gate_up_exps"
            } else {
                "ffn_gate_exps"
            }),
            up: (!joined).then(|| name("ffn_up_exps")),
            down: name("ffn_down_exps"),
            width,
            hidden,
            kept: Mutex::new(HashMap::new()),
        })))
    }

    fn table(
        &self,
        _prefix: &str,
        rows: usize,
        per_head: usize,
        _parts: usize,
    ) -> Result<TableValues, Qwen4ExpError> {
        const TABLE: &str = "per_layer_token_embd.weight";
        if self.source.has("per_layer_token_embd.scale") {
            return Err(failed("an FP8 n-gram table and its scale"));
        }
        let tensor = self.source.tensor(TABLE)?;
        let (columns, held) = (
            tensor.columns().map_err(failed)?,
            tensor.rows().map_err(failed)?,
        );
        if columns != per_head {
            return Err(failed(format!(
                "{TABLE}'s rows hold {columns} values, not {per_head}"
            )));
        }
        // the oracle's padding of the table is its own; every row a hash names lies below the heads' sizes
        let _ = rows;
        let named = self.hash[1]
            .iter()
            .zip(&self.hash[2])
            .map(|(offset, size)| offset + size)
            .max()
            .unwrap_or(0);
        if usize::try_from(named).map_err(failed)? > held {
            return Err(failed(format!(
                "{TABLE} holds {held} rows, the hash names {named}"
            )));
        }
        Ok(TableValues::Fetched(Arc::new(TableRows {
            source: Arc::clone(&self.source),
        })))
    }
}

/// **A layer's experts, each dequantized the first time a row reaches it** (and kept while the layer runs).
struct ExpertRows {
    source: Arc<Source>,
    /// The gate rows, or the merged `[gate | up]` rows when `up` is none.
    gate: String,
    up: Option<String>,
    down: String,
    width: usize,
    hidden: usize,
    kept: Mutex<HashMap<usize, ExpertWeights>>,
}

impl ExpertFetch for ExpertRows {
    fn expert(&self, expert: usize) -> Result<ExpertWeights, Qwen4ExpError> {
        if let Some(kept) = self
            .kept
            .lock()
            .map_err(|_| failed("an expert cache's lock"))?
            .get(&expert)
        {
            return Ok(Arc::clone(kept));
        }
        let width = self.width;
        let gate_up = match &self.up {
            None => self
                .source
                .rows(&self.gate, expert * 2 * width, 2 * width)?,
            Some(up) => {
                let mut gate_up = self.source.rows(&self.gate, expert * width, width)?;
                gate_up.extend(self.source.rows(up, expert * width, width)?);
                gate_up
            }
        };
        let down = self
            .source
            .rows(&self.down, expert * self.hidden, self.hidden)?;
        let weights = Arc::new((gate_up, down));
        self.kept
            .lock()
            .map_err(|_| failed("an expert cache's lock"))?
            .insert(expert, Arc::clone(&weights));
        Ok(weights)
    }
}

/// The n-gram table, a row at a time.
struct TableRows {
    source: Arc<Source>,
}

impl RowFetch for TableRows {
    fn row(&self, row: u64) -> Result<Vec<f32>, Qwen4ExpError> {
        self.source.rows(
            "per_layer_token_embd.weight",
            usize::try_from(row).map_err(failed)?,
            1,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// llama.cpp's `_reorder_v_heads` along a row axis: grouped (`[K][r][head]`) to tiled (`[r][K][head]`).
    fn tiled(values: &[f32], head: usize, key_heads: usize, value_heads: usize) -> Vec<f32> {
        let per_key = value_heads / key_heads;
        let mut out = Vec::with_capacity(values.len());
        for within in 0..per_key {
            for key in 0..key_heads {
                let at = key * per_key + within;
                out.extend_from_slice(&values[at * head..(at + 1) * head]);
            }
        }
        out
    }

    /// **The store's untiling is the inverse of the converter's tiling**, along rows (after a kept head part) and
    /// along each row's columns, at the published model's 16 key and 32 value heads and at an uneven ratio.
    ///
    /// Mutation caught: the tiled index written `k · r + v` (the grouped one), the skipped part dropped or untiled.
    #[test]
    fn value_heads_come_back_grouped() {
        for (key_heads, value_heads, head) in [(16, 32, 3), (2, 6, 2), (4, 4, 1)] {
            let grouped: Vec<f32> = (0..value_heads * head).map(|value| value as f32).collect();
            let kept = [-1.0_f32, -2.0, -3.0];
            let mut stored = kept.to_vec();
            stored.extend(tiled(&grouped, head, key_heads, value_heads));
            let mut want = kept.to_vec();
            want.extend_from_slice(&grouped);
            assert_eq!(
                grouped_heads(&stored, kept.len(), head, key_heads, value_heads),
                want
            );
            let rows = 3;
            let matrix: Vec<f32> = (0..rows * value_heads * head)
                .map(|value| value as f32)
                .collect();
            let stored: Vec<f32> = matrix
                .chunks(value_heads * head)
                .flat_map(|row| tiled(row, head, key_heads, value_heads))
                .collect();
            assert_eq!(
                grouped_columns(&stored, head, key_heads, value_heads),
                matrix
            );
        }
    }

    /// **`A_log` comes back so the oracle's `−exp(A_log)` is the stored value** for the magnitudes a checkpoint holds.
    ///
    /// Mutation caught: the logarithm's sign dropped, the search stepping the wrong way past zero.
    #[test]
    fn a_log_answers_the_stored_decay_rate() {
        for a_log in [-3.5_f32, -0.25, 0.0, 0.693, 1.5, 2.75, 4.0] {
            let stored = -(tenta_numerics::tenta_exp(f64::from(a_log)) as f32);
            let back = a_log_of(stored);
            assert_eq!(
                -(tenta_numerics::tenta_exp(f64::from(back)) as f32),
                stored,
                "{a_log}"
            );
        }
    }

    /// **The registry decodes `IQ4_NL` as ggml does**: a block of scale one names `kvalues_iq4nl`, element `j` the low
    /// nibble of byte `j` and `j + 16` its high nibble.
    ///
    /// Mutation caught: the nibbles swapped, the codebook read as a linear code.
    #[test]
    fn iq4_nl_rows_decode_to_ggmls_codebook() {
        const KVALUES: [f32; 16] = [
            -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0,
            69.0, 89.0, 113.0,
        ];
        let decoder = Decoder::standard().expect("the registry");
        let mut block = vec![0x00_u8, 0x3c]; // half-precision 1.0
        block.extend((0..16_u8).map(|j| j | ((15 - j) << 4)));
        let mut row = [0.0_f32; 32];
        decoder
            .decode(ReferenceQuantization::Iq4Nl, 32, &block, &mut row)
            .expect("a block");
        for j in 0..16 {
            assert_eq!(row[j], KVALUES[j]);
            assert_eq!(row[j + 16], KVALUES[15 - j]);
        }
    }

    const FILE: &str = "qwen4-35b-a3b-gguf/Qwen4-35B-A3B-Q4_K_M.gguf";
    /// The file's ids of `<think>`, `The` and ` Paris`.
    const THINK: u32 = 248_068;
    const THE: u32 = 760;
    const PARIS: u32 = 11_751;

    fn open() -> Option<Qwen4ExpGgufStore> {
        let path = tenta_test_models::path(FILE);
        if !Path::new(path).exists() {
            eprintln!("SKIPPED: {path} is absent");
            return None;
        }
        Some(Qwen4ExpGgufStore::open(path).expect("the store"))
    }

    /// **Qwen4-35B-A3B's `Q4_K_M` file read as the oracle's store**: its configuration from its keys, a tensor of every
    /// transformation at the oracle's shape, and the first two layers walked (the n-gram layer among them, so the
    /// oracle's derivation of the hash is held to the file's buffers and table rows are read).
    #[test]
    #[ignore = "reads the 21 GB Qwen4-35B-A3B Q4_K_M file"]
    fn the_published_q4_k_m_file_answers_the_oracles_names() {
        let Some(store) = open() else { return };
        let config = store.config().clone();
        eprintln!("{config:?}");
        assert_eq!(
            (config.vocab, config.hidden, config.layers.len()),
            (248_320, 2_048, 40)
        );
        assert_eq!((config.branches, config.branch_rank), (4, 256));
        assert_eq!(
            (
                config.query_heads,
                config.kv_heads,
                config.head_dim,
                config.rotary_dim
            ),
            (16, 2, 256, 64)
        );
        assert_eq!(
            (
                config.key_heads,
                config.value_heads,
                config.key_dim,
                config.value_dim
            ),
            (16, 32, 128, 128)
        );
        assert_eq!(
            (
                config.experts,
                config.top_k,
                config.expert_width,
                config.shared_width
            ),
            (256, 8, 512, 512)
        );
        assert_eq!(
            (
                config.indexer_heads,
                config.indexer_dim,
                config.token_budget,
                config.block_tokens
            ),
            (4, 128, 2_048, 4)
        );
        assert_eq!(
            (config.ple_layers.clone(), config.ple_dim, config.eos),
            (vec![1], 2_048, 248_044)
        );
        assert!(config.sigmoid_output_gate && config.normalise_topk);
        for (index, kind) in config.layers.iter().enumerate() {
            assert_eq!(
                *kind == crate::qwen4_exp::Qwen4ExpLayer::SparseAttention,
                index % 4 == 3,
                "layer {index}"
            );
        }
        let hidden = config.hidden;
        for (name, shape) in [
            (
                "model.layers.0.linear_attn.in_proj_qkv.weight",
                vec![8_192, hidden],
            ),
            (
                "model.layers.0.linear_attn.in_proj_z.weight",
                vec![4_096, hidden],
            ),
            (
                "model.layers.0.linear_attn.in_proj_a.weight",
                vec![32, hidden],
            ),
            (
                "model.layers.0.linear_attn.conv1d.weight",
                vec![8_192, 1, 4],
            ),
            ("model.layers.0.linear_attn.A_log", vec![32]),
            (
                "model.layers.0.linear_attn.out_proj.weight",
                vec![hidden, 4_096],
            ),
            (
                "model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
                vec![256, 8_192],
            ),
            (
                "model.layers.0.attn_hyper_connection.block_inject_weight.weight",
                vec![4, 8_192],
            ),
            (
                "model.layers.3.self_attn.indexer.index_qk_proj.weight",
                vec![640, hidden],
            ),
            ("model.layers.3.self_attn.q_norm.weight", vec![256]),
            ("model.hyper_connection_mixer.hc_norm.weight", vec![8_192]),
        ] {
            let values = Qwen4ExpStore::read(&store, name, &shape).expect(name);
            assert!(values.iter().all(|value| value.is_finite()), "{name}");
        }
        let a_log =
            Qwen4ExpStore::read(&store, "model.layers.0.linear_attn.A_log", &[32]).expect("A_log");
        eprintln!("layer 0 A_log {a_log:?}");
        let started = std::time::Instant::now();
        let streams = crate::qwen4_exp::teacher_forced_streams(
            &config,
            &store,
            &[vec![248_045, 846, 198, 3_710, 369]],
            2,
            &mut |layer| eprintln!("layer {layer} at {:.1} s", started.elapsed().as_secs_f64()),
        )
        .expect("two layers");
        assert!(streams[0].iter().flatten().all(|value| value.is_finite()));
    }

    /// **The sanity check of the mapping**: a short chat prompt teacher-forced through the whole model, the top tokens
    /// at its last position printed (ids of the file's vocabulary). A wrong mapping answers noise there.
    #[test]
    #[ignore = "runs the f32 oracle over the 21 GB Qwen4-35B-A3B Q4_K_M file"]
    fn a_chat_prompt_answers_a_sensible_first_token() {
        let Some(store) = open() else { return };
        // "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n" in the file's ids
        let prompt: Vec<u32> = vec![
            248_045, 846, 198, 3_710, 369, 279, 6_511, 314, 9_338, 30, 248_046, 198, 248_045,
            74_455, 198,
        ];
        // the same with an empty thought after it: "<think>\n\n</think>\n\n"
        let mut answered = prompt.clone();
        answered.extend([THINK, 271, 248_069, 271]);
        let started = std::time::Instant::now();
        let runs = crate::qwen4_exp::teacher_forced(
            store.config(),
            &store,
            &[prompt, answered],
            &mut |layer| {
                eprintln!(
                    "oracle layer {layer} at {:.0} s",
                    started.elapsed().as_secs_f64()
                );
            },
        )
        .expect("the oracle");
        let mut picks = Vec::new();
        for logits in &runs {
            let last = logits.last().expect("a row");
            assert!(last.iter().all(|value| value.is_finite()));
            let mut order: Vec<usize> = (0..last.len()).collect();
            order.sort_by(|a, b| last[*b].total_cmp(&last[*a]));
            let top: Vec<(usize, f32)> = order
                .iter()
                .take(8)
                .map(|index| (*index, last[*index]))
                .collect();
            eprintln!("top tokens at the last position: {top:?}");
            picks.push(order[0]);
        }
        assert_eq!(
            picks[0], THINK as usize,
            "the assistant's turn opens a thought"
        );
        assert!(
            [THE, PARIS].contains(&(picks[1] as u32)),
            "the answer begins with \"The\" or \" Paris\", not {}",
            picks[1]
        );
    }
}
