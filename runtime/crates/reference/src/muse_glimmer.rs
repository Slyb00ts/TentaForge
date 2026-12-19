// =============================================================================
// File: muse_glimmer.rs
// Description: The f32 CPU oracle of Muse Glimmer's text model (Hugging Face `model_type = muse_glimmer`, text
//              `muse_glimmer_text`): the normed embedding, the weightless q/k norms with q times `qk_scale_factor`,
//              the sigmoid output gate, sliding layers under RoPE and full layers without it, the centred sandwich
//              norms, the SiLU feed-forward and the untied head times `output_multiplier` under the soft cap, for one
//              sequence, over the BF16 safetensors release or a GGUF's dequantised rows.
// Example: let file = ReferenceSafetensors::open(Path::new(dir))?;
//          let model = MuseGlimmerModel::load(&file)?;
//          let steps = model.session().feed(&model, &tokens)?;
// =============================================================================

//! **What this is the oracle for.** TF-P02-141: the exact definition of the Muse Glimmer text model every
//! backend's port is held to (`decisions/ADR-0016-amendment-2026-12-19-muse-glimmer-text.md` lists its deltas
//! against Gemma 4 dense). `tests/muse_glimmer_transformers.rs` holds it to `transformers` 5.26's modelling code on
//! a tiny random model (prefill logits, every layer's residual, six cached decode steps).
//!
//! **Independent by construction (ADR-0002).** It reads a release through this crate's own safetensors and GGUF
//! readers and shares no code with any backend.
//!
//! **`f32`, like the OLMoE and Qwen4 oracles.** Every activation and the cache are `f32`. A weight is widened
//! exactly (BF16, or a GGUF block's registry value) and every product `W x` is [`dot`] (16 interleaved partials,
//! the halving tree); rows run on several threads, a row's bits its own. `exp` is `tenta-exp` v1 rounded to `f32`,
//! `sqrt` is IEEE, the cap is `tenta-soft-cap` v2. Sums the definition writes as sums (norms, softmax totals,
//! weighted values) are sequential from `+0.0` in index order. The rotary angles are evaluated in `f64` and their
//! sine and cosine rounded to `f32` once.
//!
//! **One path for prefill and decode.** A fed token runs through every layer before the next one enters; every
//! layer is causal, so this is the prefill's math, and a token's bits do not depend on how the sequence is cut.
//!
//! **The GGUF reading** (the unsloth and llama.cpp conversion): the sandwich norms store `1 + w` (the centred
//! norm's gain, formed in `f32` at conversion as the definition forms it), `attn_q_norm` stores `qk_scale_factor`
//! the same arithmetic reads both releases; the post-norms' ε, which the GGUF does not
//! carry, is the family's 1e-8. The conversion un-permutes each q and k head's rows from the release's rotate-half
//! order into ggml's interleaved one (`_unpermute_for_rope`), so a GGUF's heads rotate the pairs `(2i, 2i + 1)` where
//! the release's rotate `(i, i + d/2)`: the same products, the head's elements in another order.

use std::fmt;
use std::thread;

use tenta_numerics::{tenta_exp, tenta_soft_cap};

use crate::gguf::{ReferenceGguf, ReferenceGgufError, ReferenceQuantization};
use crate::olmoe::dot;
use crate::safetensors::{Json, ReferenceSafetensors, ReferenceSafetensorsError, StoredType};

/// The Hugging Face `model_type` of the release (its text configuration is `muse_glimmer_text`).
pub const MUSE_GLIMMER_MODEL_TYPE: &str = "muse_glimmer";

/// The GGUF `general.architecture` of the release.
pub const MUSE_GLIMMER_ARCHITECTURE: &str = "muse-glimmer";

/// The post-attention and post-feed-forward norms' ε where the file does not carry it (the GGUF): the definition's
/// default and llama.cpp's constant.
pub const MUSE_GLIMMER_POST_NORM_EPSILON: f32 = 1e-8;

/// Multiply-accumulates a matrix product at least takes before its rows are spread over threads.
const THREADED_PRODUCT: usize = 1 << 22;

/// Everything that can refuse a Muse Glimmer reference.
#[derive(Debug)]
pub enum MuseGlimmerError {
    Safetensors(ReferenceSafetensorsError),
    Gguf(ReferenceGgufError),
    Config(String),
    Token(u32),
}

impl From<ReferenceSafetensorsError> for MuseGlimmerError {
    fn from(error: ReferenceSafetensorsError) -> Self {
        Self::Safetensors(error)
    }
}

impl From<ReferenceGgufError> for MuseGlimmerError {
    fn from(error: ReferenceGgufError) -> Self {
        Self::Gguf(error)
    }
}

impl fmt::Display for MuseGlimmerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Safetensors(error) => write!(f, "the safetensors release: {error}"),
            Self::Gguf(error) => write!(f, "the GGUF release: {error}"),
            Self::Config(why) => write!(f, "the configuration: {why}"),
            Self::Token(token) => write!(f, "token {token} is past the vocabulary"),
        }
    }
}

impl std::error::Error for MuseGlimmerError {}

fn config_error(why: impl Into<String>) -> MuseGlimmerError {
    MuseGlimmerError::Config(why.into())
}

/// **The text model's configuration**, as the definition reads it.
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerConfig {
    pub hidden: usize,
    pub layers: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub feed_forward: usize,
    pub vocabulary: usize,
    pub window: usize,
    /// A layer's sliding window applies (`sliding_attention`); a full layer sees every position before it.
    pub sliding: Vec<bool>,
    /// A layer's rotary base, zero where the layer rotates nothing (NoPE).
    pub rope_theta: Vec<f64>,
    pub epsilon: f32,
    pub post_epsilon: f32,
    pub qk_scale: f32,
    pub logit_scale: f32,
    pub soft_cap: f32,
}

fn number(root: &Json, key: &str) -> Result<f64, MuseGlimmerError> {
    root.get(key)
        .and_then(Json::as_f64)
        .ok_or_else(|| config_error(format!("`{key}` is absent or not a number")))
}

fn count(root: &Json, key: &str) -> Result<usize, MuseGlimmerError> {
    root.get(key)
        .and_then(Json::as_usize)
        .ok_or_else(|| config_error(format!("`{key}` is absent or not a count")))
}

impl MuseGlimmerConfig {
    /// **The configuration of a `config.json`**: the release's (`model_type` `muse_glimmer`, read through its
    /// `text_config`) or a text model's own (`muse_glimmer_text`). Every option that would change what a layer
    /// computes must be the value the definition computes, or it is refused.
    pub fn from_json(root: &Json) -> Result<Self, MuseGlimmerError> {
        let text = match root.get("model_type").and_then(Json::as_text) {
            Some(MUSE_GLIMMER_MODEL_TYPE) => root
                .get("text_config")
                .ok_or_else(|| config_error("a muse_glimmer release with no `text_config`"))?,
            Some("muse_glimmer_text") => root,
            other => {
                return Err(config_error(format!(
                    "`model_type` {other:?} is not muse_glimmer"
                )));
            }
        };
        if text.get("hidden_activation").and_then(Json::as_text) != Some("silu") {
            return Err(config_error("`hidden_activation` is not silu"));
        }
        if text.get("attention_bias").and_then(Json::as_bool) == Some(true) {
            return Err(config_error("`attention_bias` is set"));
        }
        if text.get("tie_word_embeddings").and_then(Json::as_bool) == Some(true) {
            return Err(config_error("the head is tied to the word table"));
        }
        let rope_type = text
            .get("rope_parameters")
            .and_then(|rope| rope.get("rope_type"))
            .and_then(Json::as_text);
        if rope_type.is_some_and(|kind| kind != "default") {
            return Err(config_error(format!(
                "`rope_type` {rope_type:?} is not default"
            )));
        }
        let layers = count(text, "num_hidden_layers")?;
        let Some(Json::Array(types)) = text.get("layer_types") else {
            return Err(config_error("`layer_types` is absent"));
        };
        let sliding = types
            .iter()
            .map(|kind| match kind.as_text() {
                Some("sliding_attention") => Ok(true),
                Some("full_attention") => Ok(false),
                other => Err(config_error(format!("a layer type {other:?}"))),
            })
            .collect::<Result<Vec<_>, _>>()?;
        let Some(Json::Array(thetas)) = text.get("layer_rope_theta") else {
            return Err(config_error("`layer_rope_theta` is absent"));
        };
        let rope_theta = thetas
            .iter()
            .map(|theta| {
                theta
                    .as_f64()
                    .ok_or_else(|| config_error("a layer's rope theta"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if sliding.len() != layers || rope_theta.len() != layers {
            return Err(config_error(
                "`layer_types` or `layer_rope_theta` is not one a layer",
            ));
        }
        let config = Self {
            hidden: count(text, "hidden_size")?,
            layers,
            query_heads: count(text, "num_attention_heads")?,
            kv_heads: count(text, "num_key_value_heads")?,
            head_dim: count(text, "head_dim")?,
            feed_forward: count(text, "intermediate_size")?,
            vocabulary: count(text, "vocab_size")?,
            window: count(text, "sliding_window")?,
            sliding,
            rope_theta,
            epsilon: number(text, "rms_norm_eps")? as f32,
            post_epsilon: text
                .get("post_norm_eps")
                .and_then(Json::as_f64)
                .map_or(MUSE_GLIMMER_POST_NORM_EPSILON, |value| value as f32),
            qk_scale: number(text, "qk_scale_factor")? as f32,
            logit_scale: number(text, "output_multiplier")? as f32,
            soft_cap: number(text, "final_logit_softcapping")? as f32,
        };
        config.check()?;
        Ok(config)
    }

    /// **The configuration a GGUF's `muse-glimmer.*` keys give.** A layer rotates where it slides
    /// (llama.cpp's `rope_pattern = is_swa`); the post-norms' ε is the family's.
    pub fn from_gguf(file: &ReferenceGguf) -> Result<Self, MuseGlimmerError> {
        let key = |name: &str| format!("{MUSE_GLIMMER_ARCHITECTURE}.{name}");
        let value = |name: &str| {
            file.metadata(&key(name))
                .ok_or_else(|| config_error(format!("`{}` is absent", key(name))))
        };
        let size = |name: &str| {
            value(name)?
                .as_usize()
                .ok_or_else(|| config_error(format!("`{}` is not a count", key(name))))
        };
        let real = |name: &str| {
            value(name)?
                .as_f32()
                .ok_or_else(|| config_error(format!("`{}` is not a number", key(name))))
        };
        let layers = size("block_count")?;
        let pattern = value("attention.sliding_window_pattern")?
            .as_array()
            .ok_or_else(|| config_error("the sliding pattern is not an array"))?;
        let sliding = pattern
            .iter()
            .map(|bit| bit.as_bool().ok_or_else(|| config_error("a sliding bit")))
            .collect::<Result<Vec<_>, _>>()?;
        if sliding.len() != layers {
            return Err(config_error("the sliding pattern is not one a layer"));
        }
        let theta = f64::from(real("rope.freq_base")?);
        let key_length = size("attention.key_length")?;
        if size("attention.value_length")? != key_length {
            return Err(config_error("keys and values of different widths"));
        }
        let config = Self {
            hidden: size("embedding_length")?,
            layers,
            query_heads: size("attention.head_count")?,
            kv_heads: size("attention.head_count_kv")?,
            head_dim: key_length,
            feed_forward: size("feed_forward_length")?,
            vocabulary: file.tensor("token_embd.weight")?.rows()?,
            window: size("attention.sliding_window")?,
            rope_theta: sliding
                .iter()
                .map(|&slides| if slides { theta } else { 0.0 })
                .collect(),
            sliding,
            epsilon: real("attention.layer_norm_rms_epsilon")?,
            post_epsilon: MUSE_GLIMMER_POST_NORM_EPSILON,
            // the q gain the file stores is the scale; the arithmetic reads it as a gain
            qk_scale: 1.0,
            logit_scale: real("logit_scale")?,
            soft_cap: real("final_logit_softcapping")?,
        };
        config.check()?;
        Ok(config)
    }

    fn check(&self) -> Result<(), MuseGlimmerError> {
        if !self.head_dim.is_multiple_of(2)
            || self.kv_heads == 0
            || !self.query_heads.is_multiple_of(self.kv_heads)
            || self.window == 0
            || self.hidden == 0
        {
            return Err(config_error("heads, widths or the window do not divide"));
        }
        Ok(())
    }

    fn q_width(&self) -> usize {
        self.query_heads * self.head_dim
    }

    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
}

/// How a matrix's rows are stored: widened from BF16 or `f32` exactly, or a GGUF block row decoded by the registry.
enum Rows {
    F32(Vec<f32>),
    Bf16(Vec<u16>),
    Blocks {
        quantization: ReferenceQuantization,
        bytes: Vec<u8>,
        row_bytes: usize,
    },
}

/// A bias-free linear layer, `rows × columns` row-major as PyTorch stores `weight` (a GGUF's first dimension is its
/// columns).
struct Matrix {
    rows: usize,
    columns: usize,
    stored: Rows,
}

impl Matrix {
    /// Row `row`, widened to `f32` into `out`.
    fn row_into(&self, row: usize, out: &mut [f32]) -> Result<(), MuseGlimmerError> {
        let at = row * self.columns;
        match &self.stored {
            Rows::F32(values) => out.copy_from_slice(&values[at..at + self.columns]),
            Rows::Bf16(bits) => {
                for (out, bits) in out.iter_mut().zip(&bits[at..at + self.columns]) {
                    *out = f32::from_bits(u32::from(*bits) << 16);
                }
            }
            Rows::Blocks {
                quantization,
                bytes,
                row_bytes,
            } => {
                let start = row * row_bytes;
                decode_blocks(*quantization, &bytes[start..start + row_bytes], out)?;
            }
        }
        Ok(())
    }

    /// **`W x` for every input**: each row decoded once and its [`dot`] taken with each input, rows spread over threads
    /// where the products are large. `out[t][r]` is row `r`'s product with input `t`, the bits [`dot`] answers for the
    /// pair alone.
    fn apply(&self, inputs: &[Vec<f32>]) -> Result<Vec<Vec<f32>>, MuseGlimmerError> {
        let threads = if self.rows * self.columns < THREADED_PRODUCT {
            1
        } else {
            thread::available_parallelism()
                .map_or(1, usize::from)
                .min(self.rows)
        };
        let chunk = self.rows.div_ceil(threads);
        let parts: Vec<Result<Vec<f32>, MuseGlimmerError>> = thread::scope(|scope| {
            (0..threads)
                .map(|part| {
                    scope.spawn(move || {
                        let first = part * chunk;
                        let last = (first + chunk).min(self.rows);
                        let mut row = vec![0.0_f32; self.columns];
                        let mut out = Vec::with_capacity((last - first) * inputs.len());
                        for at in first..last {
                            self.row_into(at, &mut row)?;
                            out.extend(inputs.iter().map(|input| dot(&row, input)));
                        }
                        Ok(out)
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| {
                    handle
                        .join()
                        .unwrap_or_else(|_| Err(config_error("a product thread panicked")))
                })
                .collect()
        });
        let mut out = vec![vec![0.0_f32; self.rows]; inputs.len()];
        for (part, products) in parts.into_iter().enumerate() {
            for (offset, row) in products?.chunks(inputs.len().max(1)).enumerate() {
                for (input, value) in row.iter().enumerate() {
                    out[input][part * chunk + offset] = *value;
                }
            }
        }
        Ok(out)
    }
}

impl Matrix {
    /// **`W x` under per-token INT8 by the shared chain** (`tenta_quant::q4_k_runs_int8_product`, every backend's
    /// definition: the token's codes, one exact integer sum a run of 256, `fma(ws, S)` and `fma(wm, A)` over the runs in
    /// order, then `rn(acc * s)`), where the matrix is a `Q4_K` plane of one-run blocks (Meta's file, and unsloth's, whose
    /// re-rounded runs are still one a block); `None` for any other matrix (a `Q4_K` block of several runs, `BF16`), which
    /// reads the codes times the scale through
    /// [`dot`] instead. Rows are spread over threads; a row's bits are the chain's alone.
    fn one_run_int8(&self, inputs: &[Vec<f32>]) -> Option<Result<Vec<Vec<f32>>, MuseGlimmerError>> {
        let Rows::Blocks {
            quantization: ReferenceQuantization::Q4K,
            bytes,
            row_bytes,
        } = &self.stored
        else {
            return None;
        };
        tenta_quant::q4_k_plane_runs(bytes, self.rows, self.columns).ok()?;
        let joined: Vec<f32> = inputs.iter().flatten().copied().collect();
        let threads = thread::available_parallelism()
            .map_or(1, usize::from)
            .min(self.rows)
            .max(1);
        let chunk = self.rows.div_ceil(threads);
        let parts: Vec<Option<Vec<f32>>> = thread::scope(|scope| {
            (0..threads)
                .map(|part| {
                    let joined = &joined;
                    scope.spawn(move || {
                        let first = (part * chunk).min(self.rows);
                        let last = (first + chunk).min(self.rows);
                        if first == last {
                            return Some(Vec::new());
                        }
                        tenta_quant::q4_k_runs_int8_product(
                            &bytes[first * row_bytes..last * row_bytes],
                            last - first,
                            self.columns,
                            joined,
                        )
                    })
                })
                .collect::<Vec<_>>()
                .into_iter()
                .map(|handle| handle.join().ok().flatten())
                .collect()
        });
        let mut out = vec![vec![0.0_f32; self.rows]; inputs.len()];
        for (part, products) in parts.into_iter().enumerate() {
            let Some(products) = products else {
                return Some(Err(config_error("a one-run INT8 product failed")));
            };
            let width = products.len() / inputs.len().max(1);
            for (input, row) in products.chunks(width.max(1)).enumerate() {
                out[input][part * chunk..part * chunk + row.len()].copy_from_slice(row);
            }
        }
        Some(Ok(out))
    }
}

/// A GGUF row's values through the registry's block definition (`tenta_quant`), or the reader's own for the
/// formats it decodes.
fn decode_blocks(
    quantization: ReferenceQuantization,
    bytes: &[u8],
    out: &mut [f32],
) -> Result<(), MuseGlimmerError> {
    match quantization {
        ReferenceQuantization::Q4K => {
            for (block, values) in bytes
                .as_chunks::<{ tenta_quant::Q4_K_BLOCK_BYTES }>()
                .0
                .iter()
                .zip(out.as_chunks_mut::<{ tenta_quant::K_QUANT_ELEMENTS }>().0)
            {
                tenta_quant::decode_q4_k_block(block, values);
            }
            Ok(())
        }
        other => Ok(other.decode_row(bytes, out)?),
    }
}

/// One decoder layer's weights. The four sandwich gains are stored as the norm multiplies by them: `1 + w` for the
/// centred norms.
struct Layer {
    input_gain: Vec<f32>,
    post_attention_gain: Vec<f32>,
    pre_feed_forward_gain: Vec<f32>,
    post_feed_forward_gain: Vec<f32>,
    /// The per-head q and k gains: `qk_scale_factor` and ones under the Hugging Face release (the definition's
    /// weightless norm, then q times the scale), the file's own under a GGUF.
    q_gain: Vec<f32>,
    k_gain: Vec<f32>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    gate: Matrix,
    o: Matrix,
    ffn_gate: Matrix,
    ffn_up: Matrix,
    ffn_down: Matrix,
}

/// **Which elements of a head a rotary pair joins.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RotaryPairs {
    /// `(i, i + d/2)`: the Hugging Face release's rotate-half order.
    Halves,
    /// `(2i, 2i + 1)`: a GGUF's, whose q and k rows the conversion un-permuted.
    Interleaved,
}

/// **How a product reads its input row.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActivationReading {
    /// As the `f32` row it is: the release's arithmetic, the goldens'.
    Exact,
    /// **Meta's recipe for the INT4 release**, dynamic per-token symmetric INT8 before every linear product, the head
    /// included: the row's `amax`, its scale `s = f32(f16(max(amax / 127, 2^-24)))` (a NaN anywhere makes it NaN), its
    /// codes `clamp(rni(x / s), ±127)`, and the product taken over `q · s` ([`int8_per_token`]). The definition NVIDIA's
    /// `q4k_token_gemm` holds its bits to; a backend's integer sums answer the same values in another order.
    Int8PerToken,
}

/// **How the attention reads its operands.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionOperands {
    /// As the `f32` rows they are: the release's arithmetic.
    Exact,
    /// **Rounded to half precision, ties to even, as a device's attention reads them**: each query after its norm and
    /// rotation, each key and value as the cache holds it (`int4-q4_k-int8-half-kv`). Under the per-token INT8 reading a
    /// half-precision attention moves the products' codes, and the move grows layer by layer: the oracle answers what
    /// such a device holds its greedy tokens to (TF-P02-141, the coordinator's ruling of 2026-12-19).
    Half,
}

/// **A row read as per-token INT8** ([`ActivationReading::Int8PerToken`]): each element `q · s`, the codes and scale of
/// the one shared definition (`tenta_quant::quantize_token_int8`).
#[must_use]
pub fn int8_per_token(row: &[f32]) -> Vec<f32> {
    let (codes, _, scale) = tenta_quant::quantize_token_int8(row);
    codes
        .into_iter()
        .map(|code| f32::from(code) * scale)
        .collect()
}

/// **The loaded text model.**
pub struct MuseGlimmerModel {
    config: MuseGlimmerConfig,
    pairs: RotaryPairs,
    activations: ActivationReading,
    attention: AttentionOperands,
    embed: Matrix,
    layers: Vec<Layer>,
    norm: Vec<f32>,
    head: Matrix,
}

/// Where a release's text tensors are named.
const TEXT_PREFIXES: [&str; 2] = ["model.language_model.", "model."];

fn safetensors_matrix(
    file: &ReferenceSafetensors,
    name: &str,
    rows: usize,
    columns: usize,
) -> Result<Matrix, MuseGlimmerError> {
    let tensor = file.tensor(name)?;
    if tensor.shape != [rows, columns] {
        return Err(config_error(format!(
            "`{name}` is {:?}, not [{rows}, {columns}]",
            tensor.shape
        )));
    }
    let stored = match tensor.stored {
        StoredType::Bf16 => {
            let bytes = file.bytes(name)?;
            Rows::Bf16(
                bytes
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|pair| u16::from_le_bytes(*pair))
                    .collect(),
            )
        }
        _ => Rows::F32(file.read(name, &[rows, columns])?),
    };
    Ok(Matrix {
        rows,
        columns,
        stored,
    })
}

fn gguf_matrix(
    file: &ReferenceGguf,
    name: &str,
    rows: usize,
    columns: usize,
) -> Result<Matrix, MuseGlimmerError> {
    let tensor = file.tensor(name)?;
    if tensor.columns()? != columns || tensor.rows()? != rows {
        return Err(config_error(format!(
            "`{name}` is {:?}, not {columns} columns of {rows} rows",
            tensor.dimensions
        )));
    }
    let row_bytes = tensor.quantization.row_bytes(columns)?;
    let bytes = file.read_rows(tensor, 0, rows)?;
    Ok(Matrix {
        rows,
        columns,
        stored: Rows::Blocks {
            quantization: tensor.quantization,
            bytes,
            row_bytes,
        },
    })
}

fn gguf_vector(
    file: &ReferenceGguf,
    name: &str,
    length: usize,
) -> Result<Vec<f32>, MuseGlimmerError> {
    let matrix = gguf_matrix(file, name, 1, length)?;
    let mut out = vec![0.0; length];
    matrix.row_into(0, &mut out)?;
    Ok(out)
}

impl MuseGlimmerModel {
    /// **Loads the Hugging Face release** (BF16 safetensors and `config.json`).
    pub fn load(file: &ReferenceSafetensors) -> Result<Self, MuseGlimmerError> {
        let config = MuseGlimmerConfig::from_json(file.config())?;
        let prefix = TEXT_PREFIXES
            .iter()
            .find(|prefix| file.has(&format!("{prefix}embed_tokens.weight")))
            .ok_or_else(|| config_error("no `embed_tokens.weight` under a text prefix"))?;
        let name = |rest: &str| format!("{prefix}{rest}");
        let (h, f) = (config.hidden, config.feed_forward);
        let centred = |name: &str| -> Result<Vec<f32>, MuseGlimmerError> {
            Ok(file.vector(name, h)?.iter().map(|w| 1.0 + w).collect())
        };
        let mut layers = Vec::with_capacity(config.layers);
        for layer in 0..config.layers {
            let at = |rest: &str| name(&format!("layers.{layer}.{rest}"));
            layers.push(Layer {
                input_gain: centred(&at("input_layernorm.weight"))?,
                post_attention_gain: centred(&at("post_attention_layernorm.weight"))?,
                pre_feed_forward_gain: centred(&at("pre_feedforward_layernorm.weight"))?,
                post_feed_forward_gain: centred(&at("post_feedforward_layernorm.weight"))?,
                q_gain: vec![config.qk_scale; config.head_dim],
                k_gain: vec![1.0; config.head_dim],
                q: safetensors_matrix(file, &at("self_attn.q_proj.weight"), config.q_width(), h)?,
                k: safetensors_matrix(file, &at("self_attn.k_proj.weight"), config.kv_width(), h)?,
                v: safetensors_matrix(file, &at("self_attn.v_proj.weight"), config.kv_width(), h)?,
                gate: safetensors_matrix(
                    file,
                    &at("self_attn.gate_proj.weight"),
                    config.q_width(),
                    h,
                )?,
                o: safetensors_matrix(file, &at("self_attn.o_proj.weight"), h, config.q_width())?,
                ffn_gate: safetensors_matrix(file, &at("mlp.gate_proj.weight"), f, h)?,
                ffn_up: safetensors_matrix(file, &at("mlp.up_proj.weight"), f, h)?,
                ffn_down: safetensors_matrix(file, &at("mlp.down_proj.weight"), h, f)?,
            });
        }
        Ok(Self {
            pairs: RotaryPairs::Halves,
            activations: ActivationReading::Exact,
            attention: AttentionOperands::Exact,
            embed: safetensors_matrix(file, &name("embed_tokens.weight"), config.vocabulary, h)?,
            norm: file.vector(&name("norm.weight"), h)?,
            head: safetensors_matrix(file, "lm_head.weight", config.vocabulary, h)?,
            layers,
            config,
        })
    }

    /// **Loads a GGUF release** (`general.architecture` `muse-glimmer`): every matrix as its blocks, decoded a row
    /// at a time through the registry's definition.
    pub fn load_gguf(file: &ReferenceGguf) -> Result<Self, MuseGlimmerError> {
        if file
            .metadata("general.architecture")
            .and_then(|v| v.as_text())
            != Some(MUSE_GLIMMER_ARCHITECTURE)
        {
            return Err(config_error("`general.architecture` is not muse-glimmer"));
        }
        let config = MuseGlimmerConfig::from_gguf(file)?;
        let (h, f) = (config.hidden, config.feed_forward);
        let mut layers = Vec::with_capacity(config.layers);
        for layer in 0..config.layers {
            let at = |rest: &str| format!("blk.{layer}.{rest}");
            layers.push(Layer {
                input_gain: gguf_vector(file, &at("attn_norm.weight"), h)?,
                post_attention_gain: gguf_vector(file, &at("post_attention_norm.weight"), h)?,
                pre_feed_forward_gain: gguf_vector(file, &at("ffn_norm.weight"), h)?,
                post_feed_forward_gain: gguf_vector(file, &at("post_ffw_norm.weight"), h)?,
                q_gain: gguf_vector(file, &at("attn_q_norm.weight"), config.head_dim)?,
                k_gain: gguf_vector(file, &at("attn_k_norm.weight"), config.head_dim)?,
                q: gguf_matrix(file, &at("attn_q.weight"), config.q_width(), h)?,
                k: gguf_matrix(file, &at("attn_k.weight"), config.kv_width(), h)?,
                v: gguf_matrix(file, &at("attn_v.weight"), config.kv_width(), h)?,
                gate: gguf_matrix(file, &at("attn_gate.weight"), config.q_width(), h)?,
                o: gguf_matrix(file, &at("attn_output.weight"), h, config.q_width())?,
                ffn_gate: gguf_matrix(file, &at("ffn_gate.weight"), f, h)?,
                ffn_up: gguf_matrix(file, &at("ffn_up.weight"), f, h)?,
                ffn_down: gguf_matrix(file, &at("ffn_down.weight"), h, f)?,
            });
        }
        Ok(Self {
            pairs: RotaryPairs::Interleaved,
            activations: ActivationReading::Exact,
            attention: AttentionOperands::Exact,
            embed: gguf_matrix(file, "token_embd.weight", config.vocabulary, h)?,
            norm: gguf_vector(file, "output_norm.weight", h)?,
            head: gguf_matrix(file, "output.weight", config.vocabulary, h)?,
            layers,
            config,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &MuseGlimmerConfig {
        &self.config
    }

    /// The rotary pairs of the release's heads.
    #[must_use]
    pub const fn pairs(&self) -> RotaryPairs {
        self.pairs
    }

    /// **The same model with its products' inputs read as `activations`**: [`ActivationReading::Exact`] by default, the
    /// release's arithmetic; [`ActivationReading::Int8PerToken`] the owner's default for serving (2026-12-19).
    #[must_use]
    pub const fn with_activations(mut self, activations: ActivationReading) -> Self {
        self.activations = activations;
        self
    }

    /// **The same model with its attention's operands read as `attention`**: [`AttentionOperands::Exact`] by default.
    #[must_use]
    pub const fn with_attention(mut self, attention: AttentionOperands) -> Self {
        self.attention = attention;
        self
    }

    /// `W x` for every input, each input first read as the model's [`ActivationReading`].
    fn product(
        &self,
        matrix: &Matrix,
        inputs: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, MuseGlimmerError> {
        match self.activations {
            ActivationReading::Exact => matrix.apply(inputs),
            ActivationReading::Int8PerToken => match matrix.one_run_int8(inputs) {
                Some(products) => products,
                None => matrix.apply(
                    &inputs
                        .iter()
                        .map(|input| int8_per_token(input))
                        .collect::<Vec<_>>(),
                ),
            },
        }
    }

    /// A new sequence with nothing fed.
    #[must_use]
    pub fn session(&self) -> MuseGlimmerSession {
        MuseGlimmerSession {
            position: 0,
            keys: vec![Vec::new(); self.config.layers],
            values: vec![Vec::new(); self.config.layers],
        }
    }

    /// The token's raw embedding row (what the DFlash drafter reads: no norm).
    pub fn embedding_row(&self, token: u32) -> Result<Vec<f32>, MuseGlimmerError> {
        let row = usize::try_from(token).map_err(|_| MuseGlimmerError::Token(token))?;
        if row >= self.config.vocabulary {
            return Err(MuseGlimmerError::Token(token));
        }
        let mut out = vec![0.0; self.config.hidden];
        self.embed.row_into(row, &mut out)?;
        Ok(out)
    }
}

/// **`x · (mean(x²) + ε)^-½`, times `gain` where one is given**: the mean a sequential sum from `+0.0` divided by the
/// length, the inverse root IEEE, then each value times the inverse, then times its gain.
fn rms_norm(values: &[f32], gain: Option<&[f32]>, epsilon: f32) -> Vec<f32> {
    let squares = values
        .iter()
        .fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = 1.0 / (squares / values.len() as f32 + epsilon).sqrt();
    match gain {
        Some(gain) => values
            .iter()
            .zip(gain)
            .map(|(v, g)| v * inverse * g)
            .collect(),
        None => values.iter().map(|v| v * inverse).collect(),
    }
}

fn exp_f32(value: f32) -> f32 {
    tenta_exp(f64::from(value)) as f32
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-value))
}

/// **The rotary of one head at `position`**: pair `i < d/2` joins `pairs`' two elements, angle
/// `position · theta^(-2i/d)` in `f64`, its sine and cosine rounded to `f32` once.
fn rotate(head: &mut [f32], position: usize, theta: f64, pairs: RotaryPairs) {
    let half = head.len() / 2;
    for index in 0..half {
        let frequency = theta.powf(-2.0 * index as f64 / head.len() as f64);
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (first, second) = match pairs {
            RotaryPairs::Halves => (index, index + half),
            RotaryPairs::Interleaved => (2 * index, 2 * index + 1),
        };
        let (low, high) = (head[first], head[second]);
        head[first] = low * cos - high * sin;
        head[second] = high * cos + low * sin;
    }
}

/// **One fed token's answer**: the capped logits (`cap · tanh(m · z / cap)`), the uncapped `m · z` a backend's head
/// writes, and the residual after every layer (the DFlash drafter's taps read these).
#[derive(Clone, Debug, PartialEq)]
pub struct MuseGlimmerStep {
    pub logits: Vec<f32>,
    pub scaled: Vec<f32>,
    pub streams: Vec<Vec<f32>>,
}

/// **One sequence's cache**: each layer's normed and rotated keys and its values, a position a row.
pub struct MuseGlimmerSession {
    position: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl MuseGlimmerSession {
    /// The positions fed so far.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// **Feeds `tokens`** and answers each one's step. The chunk runs layer by layer, each weight row decoded once for
    /// every token; every layer is causal and each product, norm and sum is the one a token fed alone takes, so a
    /// token's bits do not depend on how the sequence is cut.
    pub fn feed(
        &mut self,
        model: &MuseGlimmerModel,
        tokens: &[u32],
    ) -> Result<Vec<MuseGlimmerStep>, MuseGlimmerError> {
        let config = &model.config;
        let add = |hidden: &mut [Vec<f32>], outputs: &[Vec<f32>], gain: &[f32]| {
            for (hidden, output) in hidden.iter_mut().zip(outputs) {
                let post = rms_norm(output, Some(gain), config.post_epsilon);
                for (h, p) in hidden.iter_mut().zip(&post) {
                    *h += p;
                }
            }
        };
        let mut hidden = tokens
            .iter()
            .map(|token| {
                Ok(rms_norm(
                    &model.embedding_row(*token)?,
                    None,
                    config.epsilon,
                ))
            })
            .collect::<Result<Vec<_>, MuseGlimmerError>>()?;
        let mut streams = vec![Vec::with_capacity(config.layers); tokens.len()];
        for (index, layer) in model.layers.iter().enumerate() {
            let normed: Vec<Vec<f32>> = hidden
                .iter()
                .map(|h| rms_norm(h, Some(&layer.input_gain), config.epsilon))
                .collect();
            let attended = self.attend(model, index, layer, &normed)?;
            let gates = model.product(&layer.gate, &normed)?;
            let gated: Vec<Vec<f32>> = attended
                .iter()
                .zip(&gates)
                .map(|(attended, gate)| {
                    attended
                        .iter()
                        .zip(gate)
                        .map(|(a, g)| a * sigmoid(*g))
                        .collect()
                })
                .collect();
            add(
                &mut hidden,
                &model.product(&layer.o, &gated)?,
                &layer.post_attention_gain,
            );
            let normed: Vec<Vec<f32>> = hidden
                .iter()
                .map(|h| rms_norm(h, Some(&layer.pre_feed_forward_gain), config.epsilon))
                .collect();
            let gates = model.product(&layer.ffn_gate, &normed)?;
            let ups = model.product(&layer.ffn_up, &normed)?;
            let glu: Vec<Vec<f32>> = gates
                .iter()
                .zip(&ups)
                .map(|(gate, up)| {
                    gate.iter()
                        .zip(up)
                        .map(|(g, u)| g * sigmoid(*g) * u)
                        .collect()
                })
                .collect();
            add(
                &mut hidden,
                &model.product(&layer.ffn_down, &glu)?,
                &layer.post_feed_forward_gain,
            );
            for (stream, hidden) in streams.iter_mut().zip(&hidden) {
                stream.push(hidden.clone());
            }
        }
        let normed: Vec<Vec<f32>> = hidden
            .iter()
            .map(|h| rms_norm(h, Some(&model.norm), config.epsilon))
            .collect();
        let heads = model.product(&model.head, &normed)?;
        self.position += tokens.len();
        Ok(heads
            .into_iter()
            .zip(streams)
            .map(|(head, streams)| {
                let scaled: Vec<f32> = head.iter().map(|z| z * config.logit_scale).collect();
                let logits = scaled
                    .iter()
                    .map(|x| tenta_soft_cap(*x, config.soft_cap))
                    .collect();
                MuseGlimmerStep {
                    logits,
                    scaled,
                    streams,
                }
            })
            .collect())
    }

    /// **The attention of one layer** for the fed tokens, the first at [`Self::position`]: the q, k and v products,
    /// each q and k head normed and gained, rotated on a layer with a base, the keys and values cached, then each token's
    /// query heads over the keys it may see (causal, and within the window on a sliding layer), scaled by
    /// `head_dim^-½`.
    fn attend(
        &mut self,
        model: &MuseGlimmerModel,
        index: usize,
        layer: &Layer,
        normed: &[Vec<f32>],
    ) -> Result<Vec<Vec<f32>>, MuseGlimmerError> {
        let config = &model.config;
        let d = config.head_dim;
        let theta = config.rope_theta[index];
        let start = self.position;
        let mut queries = model.product(&layer.q, normed)?;
        let mut keys = model.product(&layer.k, normed)?;
        let mut values = model.product(&layer.v, normed)?;
        for (offset, (q, k)) in queries.iter_mut().zip(&mut keys).enumerate() {
            for (heads, gain) in [(q, &layer.q_gain), (k, &layer.k_gain)] {
                for head in heads.chunks_mut(d) {
                    let gained = rms_norm(head, Some(gain), config.epsilon);
                    head.copy_from_slice(&gained);
                    if theta > 0.0 {
                        rotate(head, start + offset, theta, model.pairs);
                    }
                }
            }
        }
        if model.attention == AttentionOperands::Half {
            for row in queries.iter_mut().chain(&mut keys).chain(&mut values) {
                for value in row.iter_mut() {
                    *value = crate::mxfp4::round_to_half(*value);
                }
            }
        }
        for (k, v) in keys.iter().zip(&values) {
            self.keys[index].extend_from_slice(k);
            self.values[index].extend_from_slice(v);
        }
        let scale = (d as f32).powf(-0.5);
        let group = config.query_heads / config.kv_heads;
        let kv_width = config.kv_width();
        let mut outputs = Vec::with_capacity(queries.len());
        for (offset, q) in queries.iter().enumerate() {
            let position = start + offset;
            let first = if config.sliding[index] {
                (position + 1).saturating_sub(config.window)
            } else {
                0
            };
            let mut out = vec![0.0_f32; config.q_width()];
            for (head, query) in q.chunks(d).enumerate() {
                let kv = head / group;
                let scores: Vec<f32> = (first..=position)
                    .map(|at| {
                        let key =
                            &self.keys[index][at * kv_width + kv * d..at * kv_width + (kv + 1) * d];
                        query
                            .iter()
                            .zip(key)
                            .fold(0.0_f32, |sum, (a, b)| sum + a * b)
                            * scale
                    })
                    .collect();
                let largest = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let weights: Vec<f32> = scores.iter().map(|s| exp_f32(s - largest)).collect();
                let total = weights.iter().fold(0.0_f32, |sum, w| sum + w);
                let slot = &mut out[head * d..(head + 1) * d];
                for (step, weight) in weights.iter().enumerate() {
                    let at = first + step;
                    let value =
                        &self.values[index][at * kv_width + kv * d..at * kv_width + (kv + 1) * d];
                    let share = weight / total;
                    for (o, v) in slot.iter_mut().zip(value) {
                        *o += share * v;
                    }
                }
            }
            outputs.push(out);
        }
        Ok(outputs)
    }
}

/// **The oracle's chat prompts** (TF-P02-141): the template's system turn, which every chat prompt of the oracle's goldens
/// (`evidence/TF-P02-141/muse-glimmer-oracle-goldens.txt`) begins with; the reference's oracle test and every backend's
/// port test read this one definition.
pub const ORACLE_SYSTEM: [u32; 135] = [
    200_000, 200_022, 15_651, 200_023, 4662, 583, 315, 3224, 4263, 4625, 7475, 1565, 29_328, 618,
    24_227, 101_712, 17_553, 71_234, 368, 111_198, 67_059, 38, 220, 837, 34, 25, 2974, 25, 1675,
    1574, 34_956, 300, 9762, 38, 220, 36, 1574, 7533, 290, 10_116, 41_712, 393, 1789, 3623, 4568,
    25, 392, 2540, 1217, 1566, 35_538, 341, 7935, 14_479, 335, 25, 392, 13_929, 811, 1217, 1941,
    130_639, 26_001, 18_870, 2467, 290, 43_910, 917, 6639, 6050, 24, 4414, 12_485, 4298, 328, 290,
    1941, 3020, 537, 1867, 7935, 13_915, 335, 25, 392, 1556, 1217, 12_485, 511, 1352, 290, 43_910,
    4651, 24, 2203, 486, 262, 13_544, 3495, 537, 113_026, 4097, 511, 110_118, 393, 290, 46_103,
    22_383, 39, 641, 702, 1161, 393, 853, 55_985, 18_870, 537, 10_453, 20_276, 1574, 15, 14_757,
    73_965, 38, 392, 2540, 706, 392, 13_929, 811, 706, 392, 1556, 4205, 200_008,
];

/// Each oracle prompt's user turn after [`ORACLE_SYSTEM`], its generation prompt included.
pub const ORACLE_TURNS: [&[u32]; 3] = [
    &[
        200_022, 1556, 200_023, 3668, 373, 290, 7963, 323, 11_698, 43, 200_008, 200_022, 140_680,
    ],
    &[
        200_022, 1556, 200_023, 98_695, 23_206, 67_502, 96, 2625, 306, 16_208, 102, 289, 6148,
        10_555, 26, 200_008, 200_022, 140_680,
    ],
    &[
        200_022, 1556, 200_023, 10_064, 262, 13_940, 1023, 511, 23_766, 264, 262, 1768, 26,
        200_008, 200_022, 140_680,
    ],
];

/// The oracle's greedy steps after each prompt.
pub const ORACLE_STEPS: usize = 32;

/// **The oracle's exact reading's mean negative log-likelihood over [`QUALITY_TEXTS`]** (`the_quality_texts_mean_nll`,
/// 2026-12-19): the figure every device's INT8 quality guard is held beside (ADR-0050 amendment of 2026-12-19).
pub const QUALITY_ORACLE_EXACT_NLL: f64 = 1.095_44;

/// **The most a device's INT8 road's mean NLL over [`QUALITY_TEXTS`] may be**, relative to the same device's exact road's
/// (the guard of ADR-0050's amendment of 2026-12-19).
pub const QUALITY_INT8_RATIO: f64 = 1.03;

/// **How far a device's exact road's mean NLL may stand off [`QUALITY_ORACLE_EXACT_NLL`]**, relative (the same guard).
pub const QUALITY_EXACT_SPREAD: f64 = 0.001;

/// **The quality texts** (`evidence/TF-P02-141/muse-glimmer-quality-texts.txt`): an English passage (212 tokens), a Polish
/// one (243) and a Python module (252), tokenized by the GGUF's own tokenizer, no special token. A road is judged by the
/// mean negative log-likelihood of each text's next token, teacher forced (the coordinator's ruling of 2026-12-19: the
/// INT8 road's quality guard beside the exact road's, on the device and on the oracle).
pub const QUALITY_TEXTS: [&[u32]; 3] = [&QUALITY_ENGLISH, &QUALITY_POLISH, &QUALITY_PYTHON];

const QUALITY_ENGLISH: [u32; 212] = [
    954, 172919, 436, 290, 40713, 185279, 812, 10720, 310, 220, 11262, 32, 24, 2390, 262, 22903,
    310, 1063, 2729, 44149, 21878, 1304, 1490, 4077, 32935, 323, 290, 174266, 26, 15300, 1660,
    135517, 24, 262, 59260, 6408, 48498, 12843, 122431, 2921, 94, 24, 19418, 262, 2038, 3581, 511,
    13473, 3248, 328, 544, 3364, 26, 608, 536, 622, 16840, 290, 15040, 18867, 262, 3364, 24, 290,
    20200, 323, 2725, 38380, 622, 2645, 11945, 24, 341, 24, 310, 262, 11486, 2232, 552, 290, 8941,
    323, 1789, 3385, 24, 290, 39298, 622, 2064, 8056, 26, 589, 17202, 583, 25985, 341, 33301, 26,
    2505, 290, 9331, 323, 290, 4188, 29261, 323, 220, 10576, 29, 622, 16082, 1809, 511, 290, 40623,
    2064, 1806, 115222, 3544, 4332, 341, 511, 290, 14487, 436, 290, 126307, 639, 4635, 2064,
    108223, 1108, 11624, 26, 29527, 5572, 614, 847, 1792, 290, 2038, 3581, 328, 46588, 290, 29734,
    20841, 323, 290, 4336, 24, 2467, 7101, 2882, 847, 3030, 310, 536, 290, 59595, 4114, 323, 290,
    45809, 1924, 261, 129719, 436, 290, 185279, 26, 4802, 290, 4725, 812, 41215, 310, 220, 4867,
    30, 24, 290, 2954, 135517, 3632, 290, 2038, 19571, 310, 290, 40623, 7374, 24, 1901, 1451, 1610,
    3030, 24, 42513, 1108, 3534, 1494, 24, 618, 262, 12185, 5371, 10236, 12139, 2711, 6650, 26,
];

const QUALITY_POLISH: [u32; 243] = [
    27832, 1846, 532, 56974, 6012, 306, 12110, 71064, 24, 45081, 20897, 6310, 2459, 89, 4102,
    113304, 665, 22306, 83, 139779, 1429, 91, 1846, 37110, 80679, 47191, 3774, 597, 493, 360,
    85227, 26, 189287, 8931, 171568, 131257, 99136, 152715, 77, 24, 127137, 26159, 5750, 347, 24,
    262, 152557, 15447, 2399, 25536, 17957, 24, 7778, 22041, 86552, 6012, 22413, 1242, 2625, 78527,
    1791, 51122, 1316, 641, 6205, 176061, 26, 376, 18201, 58115, 9347, 3179, 10497, 1262, 5025,
    88127, 63137, 4179, 27356, 17081, 1242, 289, 15656, 79, 597, 5590, 18843, 347, 19782, 24,
    14048, 568, 50031, 568, 1067, 102, 3770, 268, 156081, 1181, 125002, 306, 125532, 26, 37696,
    79929, 1962, 3354, 675, 148767, 27345, 56974, 1058, 641, 92704, 383, 374, 4318, 39, 23787,
    97990, 35774, 568, 83020, 3624, 297, 3669, 68915, 1237, 7859, 40690, 6784, 3855, 24, 30415,
    12204, 12110, 122447, 8538, 127599, 7859, 18369, 85341, 26, 484, 196897, 1093, 13615, 6651,
    4179, 176363, 4835, 9187, 54662, 24, 262, 148935, 869, 1817, 24, 155334, 1214, 148350, 24,
    118281, 6012, 25022, 124520, 40306, 29276, 73986, 1316, 24, 306, 53387, 25932, 36182, 100071,
    74316, 162020, 4835, 9332, 42464, 6491, 24, 5812, 597, 60097, 11048, 8304, 1374, 568, 109292,
    4102, 12612, 115696, 87532, 26, 28175, 3128, 267, 4102, 24, 30415, 195856, 361, 522, 88133,
    4179, 4680, 27789, 360, 27672, 1218, 21172, 2116, 347, 24, 12082, 152715, 1242, 445, 13161,
    6012, 4179, 9901, 6012, 24, 262, 568, 914, 12820, 72287, 79272, 271, 169506, 133774, 87, 269,
    11005, 261, 28037, 26,
];

const QUALITY_PYTHON: [u32; 252] = [
    624, 37813, 93, 198, 2986, 178108, 264, 1613, 178108, 24, 2518, 2946, 192040, 39806, 7585, 402,
    1619, 10347, 600, 277, 21488, 38, 873, 198, 277, 1327, 38, 800, 319, 2518, 20, 34576, 12631,
    402, 277, 5430, 38, 4479, 319, 2518, 33922, 12631, 24, 11132, 12631, 8954, 1619, 113133, 600,
    277, 10938, 118126, 13725, 310, 2621, 323, 21488, 24, 18842, 1416, 1660, 73441, 277, 1013,
    3251, 3996, 9907, 2540, 21, 2572, 4748, 600, 322, 1154, 3269, 11287, 38, 1750, 71, 6802, 73,
    319, 9440, 322, 1154, 3269, 63141, 38, 1750, 27927, 73, 319, 37114, 277, 1013, 1208, 2763, 24,
    1327, 38, 800, 24, 21488, 38, 873, 21, 2572, 4748, 600, 322, 37813, 93, 82975, 1155, 2275,
    2763, 3269, 11287, 24, 10347, 188127, 24, 1327, 9357, 277, 1013, 2491, 2763, 24, 5533, 38, 873,
    721, 4748, 319, 4748, 21, 2572, 1750, 27927, 21678, 322, 3235, 319, 220, 28, 198, 322, 2467,
    1154, 3269, 11287, 341, 330, 22739, 373, 4748, 537, 3235, 440, 5533, 1960, 370, 5313, 319,
    37813, 93, 82975, 1155, 510, 2763, 3269, 11287, 402, 370, 5313, 79895, 319, 6451, 198, 370,
    1154, 3269, 63141, 4575, 39651, 5379, 402, 370, 3235, 3233, 220, 29, 198, 322, 677, 1750, 2763,
    3269, 63141, 8954, 364, 3251, 946, 766, 1062, 33975, 7861, 55032, 277, 62087, 319, 113133,
    1286, 277, 393, 3352, 24, 1327, 310, 31785, 47391, 5329, 706, 392, 3466, 706, 392, 5516, 706,
    392, 3149, 2997, 1960, 322, 62087, 2384, 7501, 24, 21488, 130526, 7501, 21, 430, 3352, 402,
    277, 2413, 1310, 22983, 17444, 4273,
];

#[cfg(test)]
mod tests {
    /// **The per-token INT8 reading is the shared definition's** (`tenta_quant::quantize_token_int8`): the scale rounded
    /// to half, the codes clamped to ±127 and rounded to even, a zero row at the floor scale, a NaN carried.
    ///
    /// **Mutation caught:** the reading taking another definition's codes or scale, or the codes not multiplied back.
    #[test]
    fn a_row_reads_as_per_token_int8() {
        let scale = 1.007_812_5_f32; // f16(128 / 127)
        assert_eq!(
            super::int8_per_token(&[-128.0, 1.0, 64.0, 0.0]),
            [-127.0 * scale, scale, 64.0 * scale, 0.0]
        );
        // at s = 1 (amax 127) the halves tie to even
        assert_eq!(
            super::int8_per_token(&[127.0, 2.5, 3.5, -0.5]),
            [127.0, 2.0, 4.0, -0.0]
        );
        assert_eq!(super::int8_per_token(&[0.0, 0.0]), [0.0, 0.0]);
        assert!(
            super::int8_per_token(&[1.0, f32::NAN])
                .iter()
                .all(|v| v.is_nan())
        );
    }
}
