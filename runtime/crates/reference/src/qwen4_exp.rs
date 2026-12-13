// =============================================================================
// File: qwen4_exp.rs
// Description: The f32 CPU oracle of Qwen3.8-Flash-Next (Hugging Face `model_type = qwen4_exp`):
//              the four-branch gated residual, the hashed n-gram embedding (PLE), Gated DeltaNet,
//              Qwen Sparse Attention with its compressed indexer, the routed feed-forward with a
//              gated shared expert, and the multi-token-prediction (MTP) module, for one sequence,
//              generic over the configuration.
// Example: let file = ReferenceSafetensors::open(Path::new(dir))?;
//          let model = Qwen4ExpModel::load(&file)?;
//          let mut session = model.session(); let steps = session.feed(&model, &tokens)?;
// =============================================================================

//! **What this is the oracle for.** TF-P02-138 phase F0: the exact definition of the
//! Qwen3.8-Flash-Next text model every backend's port is held to. The architecture note
//! `evidence/TF-P02-138/qwen38-flash-next-architecture-20261111.md` states each block's math; this
//! module computes it, and `tests/qwen4_exp_transformers.rs` holds it to the `transformers` 5.22.2
//! modelling code on a tiny random model (prefill, decode and MTP logits).
//!
//! **Independent by construction (ADR-0002).** It reads the checkpoint through this crate's own
//! safetensors reader and shares no code with any backend. It reuses this crate's ADR-0066 router
//! pieces (`olmoe::dot`, `olmoe::route`, `olmoe::combine`, the ranking rule) because the routed
//! block is the same definition. The Qwen3.5 reference's delta rule (`qwen35.rs`) is not reused: it
//! is an `f64` reference over GGUF files, which reorder the value heads (`head % key_heads`) and
//! carry llama.cpp's L2 norm (`x / max(‖x‖, eps)`); this model is defined by the Hugging Face code,
//! whose value head `j` reads key head `j / (value_heads / key_heads)` and whose L2 norm is
//! `x · rsqrt(Σx² + 1e-6)`.
//!
//! **`f32`, like the OLMoE oracle.** Every activation, the recurrent state and the caches are
//! `f32`. Every product `W x` is [`dot`] (16 interleaved partials, the halving tree). `exp` is
//! `tenta-exp` v1 rounded to `f32`; `sqrt` is IEEE; `softplus` is `ln_1p(exp x)` in `f64` rounded
//! once (the identity above 20, as PyTorch's threshold). Sums the definition writes as sums
//! (norms, softmax totals, pooling, the branch mean) are sequential from `+0.0` in index order.
//! The rotary angles are evaluated in `f64` and rounded to `f32` once (the PyTorch code evaluates
//! them in `f32`; see the note's numerics section).
//!
//! **One path for prefill and decode.** A fed token runs through every layer before the next one
//! enters; every layer is causal, so this is the prefill's math, and a token's bits do not depend
//! on how the sequence is cut into calls (a test holds that). The QSA block keys of a complete
//! block are pooled once and kept: they are functions of the block's raw keys and its start alone.
//!
//! **Selection rules this oracle fixes.** The router ranks experts by logit, ties by the lower
//! index (ADR-0066 §1). The indexer ranks blocks by score, ties by the lower block index; PyTorch's
//! `topk` leaves ties unspecified, and the indexer's `ReLU` makes exact zero scores common in a
//! low-precision model, so the rule is stated here and in the note.
//!
//! **Memory.** Every weight is held as `f32`. That suits the configurations it is tested on; the
//! published model (and its 320,001,536 × 160 n-gram table) needs a streaming loader first.

use std::fmt;

use tenta_numerics::tenta_exp;

use crate::olmoe::{
    OlmoeError, RouterScoring, RouterSpec, SoftmaxScope, combine, dot, rank, route,
};
use crate::safetensors::{Json, ReferenceSafetensors, ReferenceSafetensorsError, StoredType};

/// The Hugging Face `model_type` this oracle runs (its text configuration is `qwen4_exp_text`).
pub const QWEN4_EXP_MODEL_TYPE: &str = "qwen4_exp";

/// The family's other `model_type`, Qwen4-35B-A3B's (`qwen4_moe`, text configuration `qwen4_moe_text`): transformers'
/// `modular_qwen4_moe.py` inherits every module of `qwen4_exp` (its router `Qwen4MoeTextTopKRouter` the same softmax
/// over every expert, top-k renormalised under `norm_topk_prob`), so one oracle computes both at their own widths.
pub const QWEN4_MOE_MODEL_TYPE: &str = "qwen4_moe";

/// The L2 norm's epsilon of the delta rule (fixed in the modelling code, not the config's).
const DELTA_L2_EPSILON: f32 = 1e-6;
/// The floor of `|gate|` under the PLE gate's square root.
const PLE_GATE_FLOOR: f32 = 1e-6;
/// PyTorch's `softplus` returns its argument above this.
const SOFTPLUS_LINEAR_ABOVE: f32 = 20.0;
/// The n-gram hash's multiplier derivation (`_build_layer_multipliers`): splitmix64's constants
/// and the prime that separates the PLE layers' seeds.
const MIX_GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const MIX_FIRST: u64 = 0xBF58_476D_1CE4_E5B9;
const MIX_SECOND: u64 = 0x94D0_49BB_1331_11EB;
const PLE_SEED_STRIDE: u64 = 10_007;

/// The mixer of a decoder layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Qwen4ExpLayer {
    /// `linear_attention`: Gated DeltaNet.
    DeltaNet,
    /// `full_attention` / `indexed_attention`: Qwen Sparse Attention with its indexer.
    SparseAttention,
}

/// **Every width and rule the forward pass needs**, read from `config.json` (its `text_config`
/// when the file is the multimodal checkpoint's).
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpConfig {
    pub vocab: usize,
    pub hidden: usize,
    pub layers: Vec<Qwen4ExpLayer>,
    pub epsilon: f32,
    /// `hc_count`: the residual stream's branches.
    pub branches: usize,
    /// `hc_lowrank`: the read gate's bottleneck.
    pub branch_rank: usize,
    pub query_heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    /// `head_dim * partial_rotary_factor`: the leading elements of a head that rotate.
    pub rotary_dim: usize,
    pub rope_theta: f64,
    pub indexer_heads: usize,
    pub indexer_dim: usize,
    /// `indexer_budget`: tokens selected from complete blocks.
    pub token_budget: usize,
    /// `indexer_compress_ratio`: tokens pooled into one block key.
    pub block_tokens: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub key_dim: usize,
    pub value_dim: usize,
    pub conv_kernel: usize,
    /// The DeltaNet output gate is `sigmoid` (else `silu`).
    pub sigmoid_output_gate: bool,
    pub experts: usize,
    pub top_k: usize,
    pub expert_width: usize,
    pub shared_width: usize,
    pub normalise_topk: bool,
    /// The zero-based layers that add the n-gram embedding (`ple_layer_ids` is one-based).
    pub ple_layers: Vec<usize>,
    pub ple_dim: usize,
    pub ple_conv_kernel: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_base: u64,
    pub ngram_divisor: u64,
    pub ngram_seed: u64,
    pub ngram_parts: usize,
    pub eos: u32,
    /// The MTP module's decoder layers (zero: none).
    pub mtp_layers: usize,
    /// **What the experts' products take as their inputs** (not the checkpoint's: a choice of the
    /// run, `F32` from [`Self::from_json`]): quality comparison A of the W4A8 amendment (§11) runs
    /// the same weights once with `f32` inputs and once with the W4A8 product's.
    pub expert_activations: ExpertActivations,
}

/// **The inputs of every expert product** (the routed experts' and the shared expert's two
/// products each): exact `f32`, rounded to `Q8B32` blocks (the W4A8 amendment §4: int8 codes under
/// an `f32` scale a block of 32) as the W4A8 product rounds them, or to MXFP4 blocks as the
/// checkpoint's W4A4 does; the arithmetic otherwise exact in `f32` (the product of the rounded
/// values, which the definitions' integer sums equal).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertActivations {
    F32,
    W4a8,
    /// MXFP4 blocks by Quark's static rule (`crate::mxfp4::quark_mxfp4_qdq`: the checkpoint's own
    /// W4A4, as Quark and vLLM's emulated path run it).
    W4a4,
}

impl ExpertActivations {
    /// `v` as the product reads it.
    fn admit(self, v: Vec<f32>) -> Vec<f32> {
        match self {
            Self::F32 => v,
            Self::W4a8 => {
                let (codes, scales) = crate::w4a8::q8b32(&v);
                codes
                    .iter()
                    .enumerate()
                    .map(|(index, &code)| f32::from(code) * scales[index / 32])
                    .collect()
            }
            Self::W4a4 => {
                let mut v = v;
                for block in v.as_chunks_mut::<32>().0 {
                    crate::mxfp4::quark_mxfp4_qdq(block);
                }
                v
            }
        }
    }

    /// The run's name (`f32`, `w4a8`, `w4a4`).
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::W4a8 => "w4a8",
            Self::W4a4 => "w4a4",
        }
    }

    /// The run named `name`.
    #[must_use]
    pub fn named(name: &str) -> Option<Self> {
        [Self::F32, Self::W4a8, Self::W4a4]
            .into_iter()
            .find(|rule| rule.name() == name)
    }
}

impl Qwen4ExpConfig {
    /// Reads the configuration, refusing what this oracle does not compute.
    pub fn from_json(root: &Json) -> Result<Self, Qwen4ExpError> {
        let config = root.get("text_config").unwrap_or(root);
        let model_type = config.get("model_type").and_then(Json::as_text);
        if !matches!(
            model_type,
            None | Some(
                "qwen4_exp_text" | QWEN4_EXP_MODEL_TYPE | "qwen4_moe_text" | QWEN4_MOE_MODEL_TYPE
            )
        ) {
            return Err(Qwen4ExpError::Config(format!(
                "model_type {model_type:?} is not qwen4_exp_text or qwen4_moe_text"
            )));
        }
        let hidden = need(config, "hidden_size")?;
        let query_heads = need(config, "num_attention_heads")?;
        let layer_count = need(config, "num_hidden_layers")?;
        let layers = match config.get("layer_types") {
            Some(Json::Array(kinds)) => kinds
                .iter()
                .map(|kind| match kind.as_text() {
                    Some("linear_attention") => Ok(Qwen4ExpLayer::DeltaNet),
                    Some("full_attention" | "indexed_attention") => {
                        Ok(Qwen4ExpLayer::SparseAttention)
                    }
                    other => Err(Qwen4ExpError::Unsupported(format!("layer type {other:?}"))),
                })
                .collect::<Result<Vec<_>, _>>()?,
            _ => {
                let interval = optional(config, "full_attention_interval", 4)?;
                (0..layer_count)
                    .map(|layer| {
                        if (layer + 1) % interval.max(1) == 0 {
                            Qwen4ExpLayer::SparseAttention
                        } else {
                            Qwen4ExpLayer::DeltaNet
                        }
                    })
                    .collect()
            }
        };
        if layers.len() != layer_count {
            return Err(Qwen4ExpError::Config(format!(
                "{} layer types for {layer_count} layers",
                layers.len()
            )));
        }
        let rope = config.get("rope_parameters");
        let rope_number = |key: &str| {
            rope.and_then(|rope| rope.get(key))
                .or_else(|| config.get(key))
                .and_then(Json::as_f64)
        };
        if let Some(kind) = rope
            .and_then(|rope| rope.get("rope_type"))
            .and_then(Json::as_text)
            && kind != "default"
        {
            return Err(Qwen4ExpError::Unsupported(format!("rope_type {kind}")));
        }
        let head_dim = optional(config, "head_dim", hidden / query_heads.max(1))?;
        let rotary_factor = rope_number("partial_rotary_factor").unwrap_or(1.0);
        let rotary_dim = (head_dim as f64 * rotary_factor) as usize;
        let rope_theta = rope_number("rope_theta")
            .ok_or_else(|| Qwen4ExpError::Config("no rope_theta".to_owned()))?;
        let hidden_act = config.get("hidden_act").and_then(Json::as_text);
        if hidden_act != Some("silu") {
            return Err(Qwen4ExpError::Unsupported(format!(
                "hidden_act {hidden_act:?}"
            )));
        }
        let output_gate = config
            .get("output_gate_type")
            .and_then(Json::as_text)
            .or(hidden_act);
        let sigmoid_output_gate = match output_gate {
            Some("sigmoid") => true,
            Some("silu") => false,
            other => {
                return Err(Qwen4ExpError::Unsupported(format!(
                    "output_gate_type {other:?}"
                )));
            }
        };
        let eos = match config.get("eos_token_id") {
            Some(Json::Array(ids)) => ids.first().and_then(Json::as_usize),
            Some(id) => id.as_usize(),
            None => None,
        };
        let mut ple_layers: Vec<usize> = match config.get("ple_layer_ids") {
            Some(Json::Array(ids)) => ids
                .iter()
                .map(|id| match id.as_usize() {
                    Some(id) if (1..=layer_count).contains(&id) => Ok(id - 1),
                    _ => Err(Qwen4ExpError::Config(format!("ple layer id {id:?}"))),
                })
                .collect::<Result<_, _>>()?,
            _ => Vec::new(),
        };
        ple_layers.sort_unstable();
        ple_layers.dedup();
        let mtp_layers = optional(config, "mtp_num_hidden_layers", 0)?;
        let normalise_topk = config
            .get("norm_topk_prob")
            .and_then(Json::as_bool)
            .unwrap_or(true);
        let shape = Self {
            vocab: need(config, "vocab_size")?,
            hidden,
            layers,
            epsilon: config
                .get("rms_norm_eps")
                .and_then(Json::as_f64)
                .unwrap_or(1e-6) as f32,
            branches: optional(config, "hc_count", 4)?,
            branch_rank: optional(config, "hc_lowrank", 320)?,
            query_heads,
            kv_heads: need(config, "num_key_value_heads")?,
            head_dim,
            rotary_dim,
            rope_theta,
            indexer_heads: need(config, "indexer_n_heads")?,
            indexer_dim: need(config, "indexer_head_dim")?,
            token_budget: need(config, "indexer_budget")?,
            block_tokens: need(config, "indexer_compress_ratio")?,
            key_heads: optional(config, "linear_num_key_heads", 16)?,
            value_heads: optional(config, "linear_num_value_heads", 32)?,
            key_dim: optional(config, "linear_key_head_dim", 128)?,
            value_dim: optional(config, "linear_value_head_dim", 128)?,
            conv_kernel: optional(config, "linear_conv_kernel_dim", 4)?,
            sigmoid_output_gate,
            experts: need(config, "num_experts")?,
            top_k: need(config, "num_experts_per_tok")?,
            expert_width: need(config, "moe_intermediate_size")?,
            shared_width: need(config, "shared_expert_intermediate_size")?,
            normalise_topk,
            ple_dim: optional(config, "ple_embed_dim", hidden)?,
            ple_conv_kernel: optional(config, "ple_conv_kernel_size", 4)?,
            ngram_size: optional(config, "ngram_size", 3)?,
            heads_per_ngram: optional(config, "heads_per_ngram", 8)?,
            ngram_vocab_base: optional(config, "ngram_vocab_size_base", 20_000_000)? as u64,
            ngram_divisor: optional(config, "make_ngram_vocab_size_divisible_by", 128)? as u64,
            ngram_seed: optional(config, "seed", 1234)? as u64,
            ngram_parts: optional(config, "split_ngram_parts", 512)?,
            eos: eos
                .and_then(|id| u32::try_from(id).ok())
                .ok_or_else(|| Qwen4ExpError::Config("no eos_token_id".to_owned()))?,
            ple_layers,
            mtp_layers,
            expert_activations: ExpertActivations::F32,
        };
        shape.admit()?;
        Ok(shape)
    }

    /// The modelling code's own invariants, and what this oracle needs beyond them.
    fn admit(&self) -> Result<(), Qwen4ExpError> {
        let refuse = |why: &str| Err(Qwen4ExpError::Config(why.to_owned()));
        if self.hidden == 0 || self.vocab == 0 || self.layers.is_empty() {
            return refuse("an empty model");
        }
        if self.branches < 2 || self.branch_rank == 0 {
            return refuse("hc_count must exceed 1 and hc_lowrank be positive");
        }
        if self.kv_heads == 0 || !self.query_heads.is_multiple_of(self.kv_heads) {
            return refuse("query heads must be a multiple of the key/value heads");
        }
        if self.rotary_dim == 0
            || !self.rotary_dim.is_multiple_of(2)
            || self.rotary_dim > self.head_dim
            || self.rotary_dim > self.indexer_dim
        {
            return refuse("the rotary width must be even and fit the head and the indexer head");
        }
        if self.block_tokens == 0 || !self.token_budget.is_multiple_of(self.block_tokens) {
            return refuse("indexer_budget must be a multiple of indexer_compress_ratio");
        }
        if self.indexer_heads == 0 {
            return refuse("the indexer has no query head");
        }
        if self.key_heads == 0 || !self.value_heads.is_multiple_of(self.key_heads) {
            return refuse("value heads must be a multiple of the key heads");
        }
        if self.conv_kernel == 0 || self.ple_conv_kernel == 0 {
            return refuse("a convolution of no taps");
        }
        if self.top_k == 0 || self.top_k > self.experts {
            return refuse("num_experts_per_tok must be in 1..=num_experts");
        }
        if !self.ple_layers.is_empty() {
            let heads = self.ngram_heads();
            if heads == 0 || self.ple_dim == 0 || !self.ple_dim.is_multiple_of(heads) {
                return refuse("ple_embed_dim must be a positive multiple of the n-gram heads");
            }
            if self.ngram_divisor == 0 || self.ngram_parts == 0 {
                return refuse("the n-gram table's divisor and shard count must be positive");
            }
            if self
                .ple_layers
                .iter()
                .any(|&layer| self.layers[layer] != Qwen4ExpLayer::DeltaNet)
            {
                return refuse("PLE is only defined on linear_attention layers");
            }
        }
        Ok(())
    }

    /// `(ngram_size - 1) * heads_per_ngram`: the hashed heads of one PLE layer.
    #[must_use]
    pub const fn ngram_heads(&self) -> usize {
        self.ngram_size.saturating_sub(1) * self.heads_per_ngram
    }

    /// The residual stream's width, `hc_count * hidden_size`.
    #[must_use]
    pub const fn stream_width(&self) -> usize {
        self.branches * self.hidden
    }

    fn conv_channels(&self) -> usize {
        2 * self.key_heads * self.key_dim + self.value_heads * self.value_dim
    }

    fn router(&self) -> RouterSpec {
        RouterSpec {
            expert_count: self.experts,
            top_k: self.top_k,
            scoring: RouterScoring::Softmax,
            softmax_scope: SoftmaxScope::AllExperts,
            normalise_topk: self.normalise_topk,
            routed_scale: 1.0,
        }
    }

    /// **The n-gram table of the `ple_index`-th PLE layer** (`Qwen4ExpTextNGramEmbedding`): head
    /// `h` (bigram heads first, then trigram) has the `(ple_index * heads + h + 1)`-th prime above
    /// `ngram_vocab_size_base - 1` rows at the running offset; the table is padded up to a multiple
    /// of `make_ngram_vocab_size_divisible_by`; the multipliers are `_build_layer_multipliers`'.
    fn ngram_table(&self, ple_index: usize) -> NgramTable {
        let heads = self.ngram_heads();
        let mut sizes = Vec::with_capacity(heads);
        let mut offsets = Vec::with_capacity(heads);
        let mut prime = self.ngram_vocab_base.saturating_sub(1);
        // the primes of earlier PLE layers come first
        for _ in 0..ple_index * heads {
            prime = next_prime(prime);
        }
        let mut total = 0_u64;
        for _ in 0..heads {
            prime = next_prime(prime);
            sizes.push(prime);
            offsets.push(total);
            total += prime;
        }
        let rows = total.div_ceil(self.ngram_divisor) * self.ngram_divisor;
        let multiplier_max = (i64::MAX as u64) / (self.vocab as u64).max(1);
        let half_bound = (multiplier_max / 2).max(1);
        let base_seed = self
            .ngram_seed
            .wrapping_add(PLE_SEED_STRIDE.wrapping_mul(ple_index as u64));
        let multipliers = (0..self.ngram_size as u64)
            .map(|index| {
                let value = base_seed.wrapping_add(MIX_GAMMA.wrapping_mul(index + 1));
                (2 * (splitmix64(value) % half_bound) + 1) as i64
            })
            .collect();
        NgramTable {
            sizes,
            offsets,
            multipliers,
            rows,
        }
    }
}

fn need(config: &Json, key: &str) -> Result<usize, Qwen4ExpError> {
    config
        .get(key)
        .and_then(Json::as_usize)
        .ok_or_else(|| Qwen4ExpError::Config(format!("no `{key}`")))
}

fn optional(config: &Json, key: &str, default: usize) -> Result<usize, Qwen4ExpError> {
    match config.get(key) {
        None | Some(Json::Null) => Ok(default),
        Some(value) => value
            .as_usize()
            .ok_or_else(|| Qwen4ExpError::Config(format!("`{key}` is not a count"))),
    }
}

fn splitmix64(value: u64) -> u64 {
    let mut value = value.wrapping_add(MIX_GAMMA);
    value = (value ^ (value >> 30)).wrapping_mul(MIX_FIRST);
    value = (value ^ (value >> 27)).wrapping_mul(MIX_SECOND);
    value ^ (value >> 31)
}

fn is_prime(value: u64) -> bool {
    if value < 2 {
        return false;
    }
    if value.is_multiple_of(2) {
        return value == 2;
    }
    let mut divisor = 3;
    while divisor * divisor <= value {
        if value.is_multiple_of(divisor) {
            return false;
        }
        divisor += 2;
    }
    true
}

/// The least prime strictly above `value` (`_find_nth_prime_after(value, 1)`).
fn next_prime(value: u64) -> u64 {
    let mut candidate = value + 1;
    while !is_prime(candidate) {
        candidate += 1;
    }
    candidate
}

/// One PLE layer's hashing constants and its table's padded row count.
#[derive(Clone, Debug, PartialEq, Eq)]
struct NgramTable {
    sizes: Vec<u64>,
    offsets: Vec<u64>,
    multipliers: Vec<i64>,
    rows: u64,
}

impl NgramTable {
    /// **The table rows of the token at the end of `history`**: for order `n` in `2..=ngram_size`,
    /// `mixed = t₀·m₀ ⊕ t₁·m₁ ⊕ … ⊕ t_{n-1}·m_{n-1}` over [`ngram_context`] (wrapping `i64`
    /// products, as `torch.long`), and for each of the order's heads `mixed mod size_h + offset_h`
    /// (`torch.remainder`, never negative for a positive size).
    fn rows_of(&self, config: &Qwen4ExpConfig, history: &[u32]) -> Vec<u64> {
        let context: Vec<i64> = (0..config.ngram_size)
            .map(|shift| i64::from(ngram_context(history, shift, config.eos)))
            .collect();
        let mut rows = Vec::with_capacity(config.ngram_heads());
        for order in 2..=config.ngram_size {
            let mut mixed = context[0].wrapping_mul(self.multipliers[0]);
            for (token, multiplier) in context.iter().zip(&self.multipliers).take(order).skip(1) {
                mixed ^= token.wrapping_mul(*multiplier);
            }
            let first = (order - 2) * config.heads_per_ngram;
            for head in first..first + config.heads_per_ngram {
                let size = self.sizes[head] as i64;
                rows.push(mixed.rem_euclid(size) as u64 + self.offsets[head]);
            }
        }
        rows
    }
}

/// **The token `shift` places before the end of `history`, as the n-gram hash sees it**
/// (`_shift_right_ignore_eos`): the token itself when no end-of-text token lies strictly between it
/// and the current one, else the end-of-text id; positions before the sequence are end-of-text too.
/// A sequence never sees across an end of text into the document before it.
fn ngram_context(history: &[u32], shift: usize, eos: u32) -> u32 {
    let current = history.len() - 1;
    if shift == 0 {
        return history[current];
    }
    if shift > current {
        return eos;
    }
    if history[current - shift + 1..current].contains(&eos) {
        return eos;
    }
    history[current - shift]
}

// ------------------------------------------------------------------------------------------------
// Arithmetic
// ------------------------------------------------------------------------------------------------

/// `tenta-exp` v1 of an `f32`, widened exactly and rounded once to nearest even.
fn exp_f32(value: f32) -> f32 {
    tenta_exp(f64::from(value)) as f32
}

fn sigmoid(value: f32) -> f32 {
    1.0 / (1.0 + exp_f32(-value))
}

fn silu(value: f32) -> f32 {
    value * sigmoid(value)
}

fn softplus(value: f32) -> f32 {
    if value > SOFTPLUS_LINEAR_ABOVE {
        value
    } else {
        tenta_exp(f64::from(value)).ln_1p() as f32
    }
}

/// `1 / sqrt(Σx² / n + eps)`, the squares summed in order from `+0.0`.
fn inverse_rms(values: &[f32], epsilon: f32) -> f32 {
    let squares = values
        .iter()
        .fold(0.0_f32, |sum, value| sum + value * value);
    1.0 / (squares / values.len() as f32 + epsilon).sqrt()
}

/// **The zero-centred RMSNorm** (`Qwen4ExpTextRMSNorm`): `x · inverse_rms(x) · (1 + w)`, over
/// groups of `group` elements when the norm is grouped (one inverse per group).
fn centred_rms(values: &[f32], weight: &[f32], group: usize, epsilon: f32) -> Vec<f32> {
    let mut out = Vec::with_capacity(values.len());
    for (chunk, weights) in values.chunks(group).zip(weight.chunks(group)) {
        let inverse = inverse_rms(chunk, epsilon);
        out.extend(
            chunk
                .iter()
                .zip(weights)
                .map(|(value, weight)| value * inverse * (1.0 + weight)),
        );
    }
    out
}

/// `x · rsqrt(Σx² + 1e-6)` in place (the delta rule's `l2norm`).
fn l2_normalise(values: &mut [f32]) {
    let squares = values
        .iter()
        .fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = 1.0 / (squares + DELTA_L2_EPSILON).sqrt();
    for value in values {
        *value *= inverse;
    }
}

/// **Partial rotate-half rotary** of one head at `position`: element `i < rotary/2` with
/// `i + rotary/2`, angle `position · theta^(-2i/rotary)` (in `f64`, its sine and cosine rounded
/// to `f32` once); the elements from `rotary` on are not rotated. Text positions put the same
/// position on all three multimodal axes, so the interleaved sections select nothing.
fn rotate(head: &mut [f32], position: usize, rotary: usize, theta: f64) {
    let half = rotary / 2;
    for index in 0..half {
        let frequency = theta.powf(-2.0 * index as f64 / rotary as f64);
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (low, high) = (head[index], head[index + half]);
        head[index] = low * cos - high * sin;
        head[index + half] = high * cos + low * sin;
    }
}

/// A bias-free linear layer, `rows × columns` row-major as PyTorch stores `weight`.
#[derive(Clone)]
struct Linear {
    columns: usize,
    values: Vec<f32>,
}

impl Linear {
    fn apply(&self, input: &[f32]) -> Vec<f32> {
        self.values
            .chunks_exact(self.columns)
            .map(|row| dot(row, input))
            .collect()
    }
}

// ------------------------------------------------------------------------------------------------
// Blocks
// ------------------------------------------------------------------------------------------------

/// **The gated residual** (`Qwen4ExpTextGatedResidual`): read the `branches` streams into one
/// block input, and (the layer's two, not the final mixer) the per-branch write scalars.
#[derive(Clone)]
struct GatedResidual {
    norm: Vec<f32>,
    down: Linear,
    up: Linear,
    inject: Option<Linear>,
}

impl GatedResidual {
    /// `R̂ = group_rms(R)`; `G = σ(W_up · silu(W_down · R̂ / n))`; `x = (Σ_b G_b ⊙ R̂_b) / n`;
    /// `s = 2 σ(W_inject · R̂ / n)`.
    fn read(&self, config: &Qwen4ExpConfig, stream: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (hidden, branches) = (config.hidden, config.branches as f32);
        let normed = centred_rms(stream, &self.norm, hidden, config.epsilon);
        let low: Vec<f32> = self
            .down
            .apply(&normed)
            .into_iter()
            .map(|value| silu(value / branches))
            .collect();
        let gate: Vec<f32> = self.up.apply(&low).into_iter().map(sigmoid).collect();
        let mut mixed = vec![0.0_f32; hidden];
        for (branch, (gates, values)) in gate.chunks(hidden).zip(normed.chunks(hidden)).enumerate()
        {
            for ((slot, gate), value) in mixed.iter_mut().zip(gates).zip(values) {
                let term = gate * value;
                *slot = if branch == 0 { term } else { *slot + term };
            }
        }
        for slot in &mut mixed {
            *slot /= branches;
        }
        let inject = self.inject.as_ref().map_or_else(Vec::new, |inject| {
            inject
                .apply(&normed)
                .into_iter()
                .map(|value| 2.0 * sigmoid(value / branches))
                .collect()
        });
        (mixed, inject)
    }
}

/// `R_b += s_b · y` for every branch.
fn write_branches(stream: &mut [f32], inject: &[f32], output: &[f32]) {
    for (branch, scale) in stream.chunks_mut(output.len()).zip(inject) {
        for (slot, value) in branch.iter_mut().zip(output) {
            *slot += value * scale;
        }
    }
}

/// **Gated DeltaNet** (`Qwen4ExpTextGatedDeltaNet`).
#[derive(Clone)]
struct DeltaNet {
    qkv: Linear,
    z: Linear,
    beta: Linear,
    alpha: Linear,
    /// `[channel][tap]`.
    conv: Vec<f32>,
    dt_bias: Vec<f32>,
    a_log: Vec<f32>,
    norm: Vec<f32>,
    out: Linear,
}

#[derive(Clone)]
struct DeltaNetState {
    /// The previous `conv_kernel - 1` projected rows, oldest first.
    window: Vec<f32>,
    /// Per value head, `S[key][value]`.
    state: Vec<f32>,
}

impl DeltaNet {
    fn step(&self, config: &Qwen4ExpConfig, state: &mut DeltaNetState, input: &[f32]) -> Vec<f32> {
        let channels = config.conv_channels();
        let kernel = config.conv_kernel;
        let (key_dim, value_dim) = (config.key_dim, config.value_dim);
        let key_span = config.key_heads * key_dim;
        let projected = self.qkv.apply(input);
        let z = self.z.apply(input);
        let beta = self.beta.apply(input);
        let alpha = self.alpha.apply(input);
        // the causal depthwise convolution: tap `kernel - 1` is the current row
        let mut convolved: Vec<f32> = (0..channels)
            .map(|channel| {
                let taps = &self.conv[channel * kernel..(channel + 1) * kernel];
                let mut sum = 0.0_f32;
                for (tap, weight) in taps.iter().enumerate() {
                    let value = if tap + 1 == kernel {
                        projected[channel]
                    } else {
                        state.window[tap * channels + channel]
                    };
                    sum += weight * value;
                }
                silu(sum)
            })
            .collect();
        if kernel > 1 {
            state.window.copy_within(channels.., 0);
            let last = (kernel - 2) * channels;
            state.window[last..].copy_from_slice(&projected);
        }
        for head in 0..config.key_heads {
            l2_normalise(&mut convolved[head * key_dim..(head + 1) * key_dim]);
            let key = key_span + head * key_dim;
            l2_normalise(&mut convolved[key..key + key_dim]);
        }
        let query_scale = 1.0 / (key_dim as f32).sqrt();
        let group = config.value_heads / config.key_heads;
        let mut attended = vec![0.0_f32; config.value_heads * value_dim];
        for head in 0..config.value_heads {
            let key_head = head / group;
            let query: Vec<f32> = convolved[key_head * key_dim..(key_head + 1) * key_dim]
                .iter()
                .map(|value| value * query_scale)
                .collect();
            let key =
                &convolved[key_span + key_head * key_dim..key_span + (key_head + 1) * key_dim];
            let value_at = 2 * key_span + head * value_dim;
            let value = &convolved[value_at..value_at + value_dim];
            let decay = -exp_f32(self.a_log[head]) * softplus(alpha[head] + self.dt_bias[head]);
            let decay = exp_f32(decay);
            let write = sigmoid(beta[head]);
            let cells =
                &mut state.state[head * key_dim * value_dim..(head + 1) * key_dim * value_dim];
            for cell in cells.iter_mut() {
                *cell *= decay;
            }
            let mut remembered = vec![0.0_f32; value_dim];
            for (row, scale) in cells.chunks(value_dim).zip(key) {
                for (slot, cell) in remembered.iter_mut().zip(row) {
                    *slot += cell * scale;
                }
            }
            let delta: Vec<f32> = value
                .iter()
                .zip(&remembered)
                .map(|(value, remembered)| (value - remembered) * write)
                .collect();
            for (row, scale) in cells.chunks_mut(value_dim).zip(key) {
                for (cell, delta) in row.iter_mut().zip(&delta) {
                    *cell += scale * delta;
                }
            }
            let output = &mut attended[head * value_dim..(head + 1) * value_dim];
            for (row, scale) in cells.chunks(value_dim).zip(&query) {
                for (slot, cell) in output.iter_mut().zip(row) {
                    *slot += cell * scale;
                }
            }
            gate_head(
                config,
                &self.norm,
                &z[head * value_dim..(head + 1) * value_dim],
                output,
            );
        }
        self.out.apply(&attended)
    }
}

/// **The gated norm of one value head's output**, in place: the norm multiplies by its weight (not `1 + w`), then by
/// the output gate (`sigmoid(z)` where the configuration names it, else `silu(z)`).
fn gate_head(config: &Qwen4ExpConfig, norm: &[f32], gates: &[f32], output: &mut [f32]) {
    let inverse = inverse_rms(output, config.epsilon);
    for ((slot, weight), gate) in output.iter_mut().zip(norm).zip(gates) {
        let gated = if config.sigmoid_output_gate {
            sigmoid(*gate)
        } else {
            silu(*gate)
        };
        *slot = weight * (*slot * inverse) * gated;
    }
}

/// **Qwen Sparse Attention** (`Qwen4ExpTextAttention` with `Qwen4ExpTextQSAIndexer`).
#[derive(Clone)]
struct SparseAttention {
    query: Linear,
    key: Linear,
    value: Linear,
    output: Linear,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    index: Linear,
    index_query_norm: Vec<f32>,
    index_key_norm: Vec<f32>,
}

#[derive(Clone, Default)]
struct AttentionCache {
    /// Per position, the rotated, normalised keys of every key/value head.
    keys: Vec<f32>,
    values: Vec<f32>,
    /// Per position, the indexer's raw key (no norm, no rotation).
    index_keys: Vec<f32>,
    /// Per complete block, its pooled, normalised key rotated to the block's first position.
    blocks: Vec<f32>,
}

impl SparseAttention {
    fn step(
        &self,
        config: &Qwen4ExpConfig,
        cache: &mut AttentionCache,
        input: &[f32],
        position: usize,
    ) -> Vec<f32> {
        let (heads, width) = (config.query_heads, config.head_dim);
        let selected = self.select(config, cache, input, position);
        let mixed = self.query.apply(input);
        let mut keys = self.key.apply(input);
        let values = self.value.apply(input);
        let mut queries = Vec::with_capacity(heads * width);
        let mut gates = Vec::with_capacity(heads * width);
        for head in mixed.chunks(2 * width) {
            let mut query = centred_rms(&head[..width], &self.query_norm, width, config.epsilon);
            rotate(&mut query, position, config.rotary_dim, config.rope_theta);
            queries.extend(query);
            gates.extend_from_slice(&head[width..]);
        }
        for head in keys.chunks_mut(width) {
            let mut key = centred_rms(head, &self.key_norm, width, config.epsilon);
            rotate(&mut key, position, config.rotary_dim, config.rope_theta);
            head.copy_from_slice(&key);
        }
        cache.keys.extend_from_slice(&keys);
        cache.values.extend_from_slice(&values);
        let attended = attend(
            config,
            &queries,
            &gates,
            (&cache.keys, &cache.values),
            &selected,
        );
        self.output.apply(&attended)
    }

    /// **The indexer's selection for the query at `position`** (positions it may attend, in
    /// ascending order): every complete block of `r` visible tokens scores
    /// `Σ_h ReLU(q_h · k̄_b) / sqrt(d)`; the top `min(budget / r, blocks)` blocks by [`rank`]
    /// (score descending, ties by the lower block) are expanded to their tokens, and the tokens
    /// after the last complete block (the tail, the current one among them when the block is
    /// incomplete) are added. With no more complete blocks than the budget holds, that is every
    /// visible token: dense causal attention.
    fn select(
        &self,
        config: &Qwen4ExpConfig,
        cache: &mut AttentionCache,
        input: &[f32],
        position: usize,
    ) -> Vec<usize> {
        let (dim, ratio) = (config.indexer_dim, config.block_tokens);
        let projected = self.index.apply(input);
        let (queries, raw_key) = projected.split_at(config.indexer_heads * dim);
        let queries: Vec<Vec<f32>> = queries
            .chunks(dim)
            .map(|head| {
                let mut query = centred_rms(head, &self.index_query_norm, dim, config.epsilon);
                rotate(&mut query, position, config.rotary_dim, config.rope_theta);
                query
            })
            .collect();
        cache.index_keys.extend_from_slice(raw_key);
        let visible = position + 1;
        let complete = visible / ratio;
        while cache.blocks.len() / dim < complete {
            let block = cache.blocks.len() / dim;
            let mut pooled = vec![0.0_f32; dim];
            for token in block * ratio..(block + 1) * ratio {
                for (slot, value) in pooled
                    .iter_mut()
                    .zip(&cache.index_keys[token * dim..(token + 1) * dim])
                {
                    *slot += value;
                }
            }
            for slot in &mut pooled {
                *slot /= ratio as f32;
            }
            let mut key = centred_rms(&pooled, &self.index_key_norm, dim, config.epsilon);
            rotate(
                &mut key,
                block * ratio,
                config.rotary_dim,
                config.rope_theta,
            );
            cache.blocks.extend(key);
        }
        let root = (dim as f32).sqrt();
        let scores: Vec<f32> = cache
            .blocks
            .chunks(dim)
            .take(complete)
            .map(|block| {
                queries
                    .iter()
                    .map(|query| dot(query, block).max(0.0))
                    .fold(0.0_f32, |sum, score| sum + score)
                    / root
            })
            .collect();
        let blocks = chosen_blocks(&scores, config.token_budget / ratio);
        let mut tokens: Vec<usize> = blocks
            .iter()
            .flat_map(|block| block * ratio..(block + 1) * ratio)
            .collect();
        tokens.extend(complete * ratio..visible);
        tokens
    }
}

/// **The attention of one row over the positions it attends** (`selected`, ascending): each query head's scores
/// `q · k_j / sqrt(d)` against its key head, softmax from the peak with the weights summed in order, the values weighted
/// in order, then `/ total · sigmoid(gate)`. `keys` and `values` hold every position's `kv_heads · head_dim` values.
fn attend(
    config: &Qwen4ExpConfig,
    queries: &[f32],
    gates: &[f32],
    (keys, values): (&[f32], &[f32]),
    selected: &[usize],
) -> Vec<f32> {
    let (heads, width) = (config.query_heads, config.head_dim);
    let kv_width = config.kv_heads * width;
    let group = heads / config.kv_heads;
    let scale = 1.0 / (width as f32).sqrt();
    let mut attended = vec![0.0_f32; heads * width];
    for head in 0..heads {
        let kv = head / group;
        let query = &queries[head * width..(head + 1) * width];
        let scores: Vec<f32> = selected
            .iter()
            .map(|&other| {
                let at = other * kv_width + kv * width;
                dot(query, &keys[at..at + width]) * scale
            })
            .collect();
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| exp_f32(score - peak)).collect();
        let total = weights.iter().fold(0.0_f32, |sum, weight| sum + weight);
        let out = &mut attended[head * width..(head + 1) * width];
        for (&other, weight) in selected.iter().zip(&weights) {
            let at = other * kv_width + kv * width;
            for (slot, value) in out.iter_mut().zip(&values[at..at + width]) {
                *slot += weight * value;
            }
        }
        for (slot, gate) in out.iter_mut().zip(&gates[head * width..(head + 1) * width]) {
            *slot = *slot / total * sigmoid(*gate);
        }
    }
    attended
}

/// **The blocks a query attends**: the first `min(budget_blocks, scores.len())` of [`rank`] (score
/// descending, equal scores by the lower block index, NaN last), in ascending block order.
fn chosen_blocks(scores: &[f32], budget_blocks: usize) -> Vec<usize> {
    let mut blocks = rank(scores);
    blocks.truncate(budget_blocks.min(scores.len()));
    blocks.sort_unstable();
    blocks
}

/// **The routed feed-forward with its gated shared expert** (`Qwen4ExpTextSparseMoeBlock`).
#[derive(Clone)]
struct Moe {
    /// `[expert][hidden]`.
    router: Vec<f32>,
    /// `[expert][2 · width][hidden]` (the gate rows, then the up rows) and `[expert][hidden][width]`,
    /// whole or fetched an expert at a time.
    experts: std::sync::Arc<Experts>,
    shared_gate: Linear,
    shared_up: Linear,
    shared_down: Linear,
    /// The shared expert's scalar gate, `[hidden]`.
    shared_scale: Vec<f32>,
}

impl Moe {
    /// `routed = Σ_e w_e · down_e(silu(gate_e x) ⊙ up_e x)` over the top `k` by the ADR-0066
    /// router (softmax over every expert, the chosen renormalised), in ascending expert order;
    /// `out = routed + σ(w_s · x) · down_s(silu(gate_s x) ⊙ up_s x)`.
    fn step(
        &self,
        config: &Qwen4ExpConfig,
        input: &[f32],
    ) -> Result<(Vec<f32>, Vec<u32>), Qwen4ExpError> {
        let raw = input;
        let (hidden, width) = (config.hidden, config.expert_width);
        let spec = config.router();
        let logits: Vec<f32> = self
            .router
            .chunks_exact(hidden)
            .map(|row| dot(row, input))
            .collect();
        let chosen = route(&spec, &logits)?;
        let rule = config.expert_activations;
        let read = rule.admit(input.to_vec());
        let input = read.as_slice();
        let mut outputs: Vec<Vec<f32>> = Vec::with_capacity(chosen.experts.len());
        for &expert in &chosen.experts {
            let fetched;
            let (gate_up, down) = match self.experts.as_ref() {
                Experts::Whole { gate_up, down } => (
                    &gate_up[expert * 2 * width * hidden..(expert + 1) * 2 * width * hidden],
                    &down[expert * hidden * width..(expert + 1) * hidden * width],
                ),
                Experts::Fetched(fetch) => {
                    fetched = fetch.expert(expert)?;
                    (fetched.0.as_slice(), fetched.1.as_slice())
                }
            };
            outputs.push({
                let activated: Vec<f32> = (0..width)
                    .map(|row| {
                        let gate = dot(&gate_up[row * hidden..(row + 1) * hidden], input);
                        let up = dot(
                            &gate_up[(width + row) * hidden..(width + row + 1) * hidden],
                            input,
                        );
                        silu(gate) * up
                    })
                    .collect();
                let activated = rule.admit(activated);
                down.chunks_exact(width)
                    .map(|row| dot(row, &activated))
                    .collect()
            });
        }
        let terms: Vec<(usize, f32, &[f32])> = chosen
            .experts
            .iter()
            .zip(&chosen.weights)
            .zip(&outputs)
            .map(|((&expert, &weight), output)| (expert, weight, output.as_slice()))
            .collect();
        let mut out = combine(hidden, &terms)?;
        let activated: Vec<f32> = self
            .shared_gate
            .apply(input)
            .into_iter()
            .zip(self.shared_up.apply(input))
            .map(|(gate, up)| silu(gate) * up)
            .collect();
        let shared = self.shared_down.apply(&rule.admit(activated));
        let scale = sigmoid(dot(&self.shared_scale, raw));
        for (slot, value) in out.iter_mut().zip(shared) {
            *slot += scale * value;
        }
        let experts = chosen.experts.iter().map(|&expert| expert as u32).collect();
        Ok((out, experts))
    }
}

/// **The n-gram embedding layer** (`Qwen4ExpTextPLELayer`).
#[derive(Clone)]
struct Ple {
    table: NgramTable,
    /// `[row][ple_dim / heads]`, every shard concatenated, or fetched a row at a time.
    embedding: std::sync::Arc<TableValues>,
    key: Linear,
    value: Linear,
    norm_key: Vec<f32>,
    norm_query: Vec<f32>,
    norm_conv: Vec<f32>,
    /// `[channel][tap]`.
    conv: Vec<f32>,
}

impl Ple {
    /// The rows of the last `(kernel - 1) · ngram_size` convolution inputs it keeps.
    const fn history_rows(config: &Qwen4ExpConfig) -> usize {
        (config.ple_conv_kernel - 1) * config.ngram_size
    }

    /// **What the layer adds to the stream** for the token at the end of `history`:
    /// `e = concat_h E[row_h]`; `K = group_rms(W_k e)`, `v = W_v e`, `Q = group_rms(R)`;
    /// `g_b = K_b · Q_b / sqrt(hidden)`, `g_b = sign(g_b) · sqrt(max(|g_b|, 1e-6))`;
    /// `u_b = σ(g_b) · v`; `out = u + silu(dilated_conv(group_rms(u)))`, the convolution depthwise
    /// over `ple_conv_kernel` taps `ngram_size` positions apart, causal, zero before the sequence.
    fn step(
        &self,
        config: &Qwen4ExpConfig,
        conv_history: &mut Vec<f32>,
        history: &[u32],
        stream: &[f32],
    ) -> Result<Vec<f32>, Qwen4ExpError> {
        let per_head = config.ple_dim / config.ngram_heads();
        let mut embedded = Vec::with_capacity(config.ple_dim);
        for row in self.table.rows_of(config, history) {
            match self.embedding.as_ref() {
                TableValues::Whole(values) => {
                    let at = row as usize * per_head;
                    embedded.extend_from_slice(&values[at..at + per_head]);
                }
                TableValues::Fetched(fetch) => embedded.extend(fetch.row(row)?),
            }
        }
        Ok(self.mix(config, conv_history, &embedded, stream))
    }

    /// **What the layer adds for the gathered rows `embedded`** (`ple_dim` values, the heads' rows in order): the
    /// second half of [`Self::step`], from the products to the convolution.
    fn mix(
        &self,
        config: &Qwen4ExpConfig,
        conv_history: &mut Vec<f32>,
        embedded: &[f32],
        stream: &[f32],
    ) -> Vec<f32> {
        let hidden = config.hidden;
        let width = config.stream_width();
        let keys = centred_rms(
            &self.key.apply(embedded),
            &self.norm_key,
            hidden,
            config.epsilon,
        );
        let value = self.value.apply(embedded);
        let queries = centred_rms(stream, &self.norm_query, hidden, config.epsilon);
        let root = (hidden as f32).sqrt();
        let mut gated = Vec::with_capacity(width);
        for (key, query) in keys.chunks(hidden).zip(queries.chunks(hidden)) {
            let gate = dot(key, query) / root;
            let gate = ple_signed_root(gate);
            let scale = sigmoid(gate);
            gated.extend(value.iter().map(|value| scale * value));
        }
        let normed = centred_rms(&gated, &self.norm_conv, hidden, config.epsilon);
        conv_history.extend_from_slice(&normed);
        let rows = conv_history.len() / width;
        let kernel = config.ple_conv_kernel;
        let dilation = config.ngram_size;
        let mut out = gated;
        for (channel, slot) in out.iter_mut().enumerate() {
            let mut sum = 0.0_f32;
            for tap in 0..kernel {
                let back = (kernel - 1 - tap) * dilation;
                let value = if back < rows {
                    conv_history[(rows - 1 - back) * width + channel]
                } else {
                    0.0
                };
                sum += self.conv[channel * kernel + tap] * value;
            }
            *slot += silu(sum);
        }
        let keep = Self::history_rows(config).min(rows);
        conv_history.drain(..(rows - keep) * width);
        out
    }
}

/// `torch.sign`: `-1`, `0` or `1`.
/// **The n-gram gate's signed root** `ssqrt(g) = sign(g) * sqrt(max(|g|, floor))`, as AMD's `StreamPleGate` computes it:
/// a zero dot answers `+0` (its gate `sigmoid(0)`, one half), and a NaN dot answers itself, so the branch carries it
/// (the floor's maximum alone would answer the floor beside a NaN, and the gate a finite one half).
fn ple_signed_root(gate: f32) -> f32 {
    if gate.is_nan() {
        return gate;
    }
    if gate == 0.0 {
        return 0.0;
    }
    gate.abs().max(PLE_GATE_FLOOR).sqrt() * sign(gate)
}

fn sign(value: f32) -> f32 {
    if value > 0.0 {
        1.0
    } else if value < 0.0 {
        -1.0
    } else {
        0.0
    }
}

#[derive(Clone)]
enum Mixer {
    DeltaNet(DeltaNet),
    SparseAttention(SparseAttention),
}

/// One decoder layer: an optional n-gram injection, the mixer and the routed feed-forward, each
/// read and written through its own gated residual.
#[derive(Clone)]
struct Layer {
    ple: Option<Ple>,
    mixer: Mixer,
    moe: Moe,
    mixer_residual: GatedResidual,
    moe_residual: GatedResidual,
}

#[derive(Clone)]
enum MixerState {
    DeltaNet(DeltaNetState),
    SparseAttention(AttentionCache),
}

#[derive(Clone)]
struct LayerState {
    mixer: MixerState,
    /// The PLE convolution's input history (empty on a layer without PLE).
    ple: Vec<f32>,
    /// The experts the routed block chose at each position stepped, ascending.
    routes: Vec<Vec<u32>>,
}

impl Layer {
    fn state(&self, config: &Qwen4ExpConfig) -> LayerState {
        let mixer = match self.mixer {
            Mixer::DeltaNet(_) => MixerState::DeltaNet(DeltaNetState {
                window: vec![0.0; config.conv_kernel.saturating_sub(1) * config.conv_channels()],
                state: vec![0.0; config.value_heads * config.key_dim * config.value_dim],
            }),
            Mixer::SparseAttention(_) => MixerState::SparseAttention(AttentionCache::default()),
        };
        LayerState {
            mixer,
            ple: Vec::new(),
            routes: Vec::new(),
        }
    }

    fn step(
        &self,
        config: &Qwen4ExpConfig,
        state: &mut LayerState,
        history: &[u32],
        stream: &mut [f32],
        position: usize,
    ) -> Result<(), Qwen4ExpError> {
        if let Some(ple) = &self.ple {
            let added = ple.step(config, &mut state.ple, history, stream)?;
            for (slot, value) in stream.iter_mut().zip(added) {
                *slot += value;
            }
        }
        let (input, inject) = self.mixer_residual.read(config, stream);
        let output = match (&self.mixer, &mut state.mixer) {
            (Mixer::DeltaNet(mixer), MixerState::DeltaNet(state)) => {
                mixer.step(config, state, &input)
            }
            (Mixer::SparseAttention(mixer), MixerState::SparseAttention(cache)) => {
                mixer.step(config, cache, &input, position)
            }
            _ => {
                return Err(Qwen4ExpError::Config(
                    "a layer state of the wrong kind".to_owned(),
                ));
            }
        };
        write_branches(stream, &inject, &output);
        let (input, inject) = self.moe_residual.read(config, stream);
        let (output, experts) = self.moe.step(config, &input)?;
        state.routes.push(experts);
        write_branches(stream, &inject, &output);
        Ok(())
    }
}

/// **The multi-token-prediction module** (`mtp.*`; SGLang's `qwen4_exp_mtp.py`, which transformers
/// does not implement): `x_b = W_e · rms(embed(t)) + W_h · rms(R)_b` for each branch (one norm over
/// the whole stream, not per branch), its own attention layers, its own final mixer, the main head.
#[derive(Clone)]
struct Mtp {
    norm_embedding: Vec<f32>,
    norm_hidden: Vec<f32>,
    fc_embedding: Linear,
    fc_hidden: Linear,
    layers: Vec<Layer>,
    mixer: GatedResidual,
}

// ------------------------------------------------------------------------------------------------
// One block at a time (a backend's kernel tests at a small fixture shape)
// ------------------------------------------------------------------------------------------------

/// **The gated residual's read of one row's stream** (`GatedResidual::read`, the oracle's own code): `norm` the
/// stream's zero-centred gain `w` as the checkpoint stores it (`branches · hidden`), `down` `[rank][stream]`, `up`
/// `[stream][rank]` and `inject` `[branches][stream]` row-major as PyTorch stores them, `inject` absent for the final
/// mixer. Answers the block input (`hidden`) and the write scalars (`branches`, empty without `inject`).
#[must_use]
pub fn gated_residual_read(
    config: &Qwen4ExpConfig,
    norm: &[f32],
    down: &[f32],
    up: &[f32],
    inject: Option<&[f32]>,
    stream: &[f32],
) -> (Vec<f32>, Vec<f32>) {
    let width = config.stream_width();
    let linear = |values: &[f32], columns: usize| Linear {
        columns,
        values: values.to_vec(),
    };
    GatedResidual {
        norm: norm.to_vec(),
        down: linear(down, width),
        up: linear(up, config.branch_rank),
        inject: inject.map(|values| linear(values, width)),
    }
    .read(config, stream)
}

/// **The gated residual's write** (`write_branches`): `R_b += y · s_b` for every branch, in place.
pub fn gated_residual_write(stream: &mut [f32], inject: &[f32], output: &[f32]) {
    write_branches(stream, inject, output);
}

/// **One row through the routed block** (`Moe::step`, the oracle's own code): `router` `[experts][hidden]`, `gate_up`
/// `[experts][2 · width][hidden]` (each expert's gate rows, then its up rows), `down` `[experts][hidden][width]`, the
/// shared expert's `gate` and `up` `[shared width][hidden]` and `down` `[hidden][shared width]`, its scalar gate
/// `shared_scale` `[hidden]`. Answers the block's output and the chosen experts, ascending.
///
/// # Errors
///
/// The router's refusal of a configuration it does not admit.
#[allow(clippy::too_many_arguments)]
pub fn routed_block(
    config: &Qwen4ExpConfig,
    router: &[f32],
    gate_up: &[f32],
    down: &[f32],
    shared: [&[f32]; 3],
    shared_scale: &[f32],
    input: &[f32],
) -> Result<(Vec<f32>, Vec<u32>), Qwen4ExpError> {
    let linear = |values: &[f32], columns: usize| Linear {
        columns,
        values: values.to_vec(),
    };
    Moe {
        router: router.to_vec(),
        experts: std::sync::Arc::new(Experts::Whole {
            gate_up: gate_up.to_vec(),
            down: down.to_vec(),
        }),
        shared_gate: linear(shared[0], config.hidden),
        shared_up: linear(shared[1], config.hidden),
        shared_down: linear(shared[2], config.shared_width),
        shared_scale: shared_scale.to_vec(),
    }
    .step(config, input)
}

/// **The Gated DeltaNet's gated norm of one row's recurrence output** (`attended`, `value_heads · value_dim`, in place):
/// each value head normed by its own inverse and multiplied by `norm` (its weight as stored, `value_dim` values), then
/// by the output gate of `z` (the configuration's `sigmoid` or `silu`).
pub fn delta_gated_output(config: &Qwen4ExpConfig, norm: &[f32], z: &[f32], attended: &mut [f32]) {
    let width = config.value_dim;
    for (output, gates) in attended.chunks_mut(width).zip(z.chunks(width)) {
        gate_head(config, norm, gates, output);
    }
}

/// **The indexer's selection of every row of one sequence** (`SparseAttention::select`, the oracle's own code): `index`
/// `[(indexer_heads + 1) · indexer_dim][hidden]` row-major (the query heads' rows, then the raw key's), the stored
/// `q_layernorm` and `k_layernorm` gains `w` (the norm multiplies by `1 + w`), and `inputs` the layer input of positions
/// `0, 1, …` (`hidden` values each). Answers each row's attended positions, ascending.
#[must_use]
pub fn sparse_attention_selection(
    config: &Qwen4ExpConfig,
    index: &[f32],
    query_norm: &[f32],
    key_norm: &[f32],
    inputs: &[f32],
) -> Vec<Vec<usize>> {
    let unread = || Linear {
        columns: config.hidden,
        values: Vec::new(),
    };
    let attention = SparseAttention {
        query: unread(),
        key: unread(),
        value: unread(),
        output: unread(),
        query_norm: Vec::new(),
        key_norm: Vec::new(),
        index: Linear {
            columns: config.hidden,
            values: index.to_vec(),
        },
        index_query_norm: query_norm.to_vec(),
        index_key_norm: key_norm.to_vec(),
    };
    let mut cache = AttentionCache::default();
    inputs
        .chunks(config.hidden)
        .enumerate()
        .map(|(position, input)| attention.select(config, &mut cache, input, position))
        .collect()
}

/// **One row's attention over the positions it attends** (`attend`, the oracle's own code): `queries` its normed and
/// rotated query heads, `gates` their output gates (`query_heads · head_dim` each), `keys` and `values` every
/// position's normed and rotated keys and its values (`kv_heads · head_dim` a position), `selected` ascending. Answers
/// the gated attention, before the output product.
#[must_use]
pub fn sparse_attention_attend(
    config: &Qwen4ExpConfig,
    queries: &[f32],
    gates: &[f32],
    keys: &[f32],
    values: &[f32],
    selected: &[usize],
) -> Vec<f32> {
    attend(config, queries, gates, (keys, values), selected)
}

/// **One row through the n-gram layer after its gather** (`Ple::mix`, the oracle's own code): `key` `[stream width]
/// [ple_dim]` and `value` `[hidden][ple_dim]` row-major, the stored gains `w` of `norm_key`, `norm_query` and
/// `norm_conv` (`stream width` each), `conv` `[stream width][ple_conv_kernel]`, `history` the convolution's inputs of
/// the rows before (advanced in place), `embedded` the row's gathered table rows (`ple_dim`) and `stream` the row's
/// stream. Answers what the layer adds to the stream.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn ngram_layer(
    config: &Qwen4ExpConfig,
    key: &[f32],
    value: &[f32],
    norms: [&[f32]; 3],
    conv: &[f32],
    history: &mut Vec<f32>,
    embedded: &[f32],
    stream: &[f32],
) -> Vec<f32> {
    let table = NgramTable {
        sizes: Vec::new(),
        offsets: Vec::new(),
        multipliers: Vec::new(),
        rows: 0,
    };
    Ple {
        table,
        embedding: std::sync::Arc::new(TableValues::Whole(Vec::new())),
        key: Linear {
            columns: config.ple_dim,
            values: key.to_vec(),
        },
        value: Linear {
            columns: config.ple_dim,
            values: value.to_vec(),
        },
        norm_key: norms[0].to_vec(),
        norm_query: norms[1].to_vec(),
        norm_conv: norms[2].to_vec(),
        conv: conv.to_vec(),
    }
    .mix(config, history, embedded, stream)
}

/// **The model**: every weight as `f32`.
pub struct Qwen4ExpModel {
    config: Qwen4ExpConfig,
    embedding: Vec<f32>,
    head: Linear,
    layers: Vec<Layer>,
    mixer: GatedResidual,
    mtp: Option<Mtp>,
}

/// **One token's answer**: its logits, and the residual stream (`hc_count · hidden` values)
/// before the final mixer, which is what the MTP module reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Qwen4ExpStep {
    pub logits: Vec<f32>,
    pub stream: Vec<f32>,
}

/// **One sequence through the model**, fed in calls that continue where the last stopped.
#[derive(Clone)]
pub struct Qwen4ExpSession {
    history: Vec<u32>,
    layers: Vec<LayerState>,
}

/// **The MTP module's own sequence**: slot `i` reads a stream and the token after it, at position
/// `i` (the target positions, as SGLang's draft passes them).
#[derive(Clone)]
pub struct Qwen4ExpMtpSession {
    position: usize,
    layers: Vec<LayerState>,
}

struct Reader<'a> {
    file: &'a dyn Qwen4ExpStore,
}

/// **Where the oracle's weights come from**: every tensor read whole as `f32` by its checkpoint
/// name, and two families read on demand when the store chooses to (the routed experts of a layer
/// and the n-gram table's rows), so a model too large to hold whole in `f32` (the published
/// checkpoint) runs layer by layer ([`teacher_forced`]). The safetensors reader is one store; a
/// converted file is another (`crate::qwen4_exp_stream`).
pub trait Qwen4ExpStore: Sync {
    /// The tensor `name` as `f32`, checked against `shape`.
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError>;
    /// Whether the store holds `name`.
    fn has(&self, name: &str) -> bool;
    /// An `I64` buffer's values, if the store holds it as one.
    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError>;
    /// **The routed experts under `prefix`** (`…mlp`): whole, or fetched one at a time.
    fn experts(
        &self,
        prefix: &str,
        experts: usize,
        width: usize,
        hidden: usize,
    ) -> Result<Experts, Qwen4ExpError> {
        Ok(Experts::Whole {
            gate_up: self.read(
                &format!("{prefix}.experts.gate_up_proj"),
                &[experts, 2 * width, hidden],
            )?,
            down: self.read(
                &format!("{prefix}.experts.down_proj"),
                &[experts, hidden, width],
            )?,
        })
    }
    /// **The n-gram table under `prefix`** (`…ple_embedding`): whole, or read a row at a time.
    fn table(
        &self,
        prefix: &str,
        rows: usize,
        per_head: usize,
        parts: usize,
    ) -> Result<TableValues, Qwen4ExpError> {
        let whole = format!("{prefix}.ngram_embedding.weight");
        if self.has(&whole) {
            return Ok(TableValues::Whole(self.read(&whole, &[rows, per_head])?));
        }
        if !rows.is_multiple_of(parts) {
            return Err(Qwen4ExpError::Config(format!(
                "{rows} n-gram rows do not split into {parts} shards"
            )));
        }
        let mut embedding = Vec::with_capacity(rows * per_head);
        for part in 0..parts {
            let name = format!("{prefix}.ngram_embedding.shard_{part}.weight");
            embedding.extend(self.read(&name, &[rows / parts, per_head])?);
        }
        Ok(TableValues::Whole(embedding))
    }
}

impl Qwen4ExpStore for ReferenceSafetensors {
    fn read(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError> {
        Ok(ReferenceSafetensors::read(self, name, shape)?)
    }

    fn has(&self, name: &str) -> bool {
        ReferenceSafetensors::has(self, name)
    }

    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError> {
        let tensor = self.tensor(name)?;
        if tensor.stored != StoredType::I64 || tensor.shape != [length] {
            return Err(Qwen4ExpError::Config(format!(
                "`{name}` is {:?} {:?}, not I64 [{length}]",
                tensor.stored, tensor.shape
            )));
        }
        Ok(self
            .bytes(name)?
            .as_chunks::<8>()
            .0
            .iter()
            .map(|word| i64::from_le_bytes(*word))
            .collect())
    }
}

/// **One expert's weights, fetched**: the gate rows then the up rows (`[2 · width][hidden]`), and
/// the down rows (`[hidden][width]`).
pub type ExpertWeights = std::sync::Arc<(Vec<f32>, Vec<f32>)>;

/// A layer's experts read on demand.
pub trait ExpertFetch: Send + Sync {
    /// Expert `expert`'s weights.
    fn expert(&self, expert: usize) -> Result<ExpertWeights, Qwen4ExpError>;
}

/// A table's rows read on demand.
pub trait RowFetch: Send + Sync {
    /// Row `row`'s values.
    fn row(&self, row: u64) -> Result<Vec<f32>, Qwen4ExpError>;
}

/// A layer's routed experts, whole or fetched.
pub enum Experts {
    Whole { gate_up: Vec<f32>, down: Vec<f32> },
    Fetched(std::sync::Arc<dyn ExpertFetch>),
}

/// The n-gram table, whole or fetched a row at a time.
pub enum TableValues {
    Whole(Vec<f32>),
    Fetched(std::sync::Arc<dyn RowFetch>),
}

impl Reader<'_> {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>, Qwen4ExpError> {
        self.file.read(name, shape)
    }

    fn linear(&self, name: &str, rows: usize, columns: usize) -> Result<Linear, Qwen4ExpError> {
        Ok(Linear {
            columns,
            values: self.tensor(name, &[rows, columns])?,
        })
    }

    fn vector(&self, name: &str, length: usize) -> Result<Vec<f32>, Qwen4ExpError> {
        self.tensor(name, &[length])
    }

    /// A depthwise convolution's `[channels, 1, kernel]` weight.
    fn conv(&self, name: &str, channels: usize, kernel: usize) -> Result<Vec<f32>, Qwen4ExpError> {
        self.tensor(name, &[channels, 1, kernel])
    }

    /// An `I64` buffer of `length` values.
    fn integers(&self, name: &str, length: usize) -> Result<Vec<i64>, Qwen4ExpError> {
        self.file.integers(name, length)
    }

    fn residual(
        &self,
        config: &Qwen4ExpConfig,
        prefix: &str,
        inject: bool,
    ) -> Result<GatedResidual, Qwen4ExpError> {
        let width = config.stream_width();
        Ok(GatedResidual {
            norm: self.vector(&format!("{prefix}.hc_norm.weight"), width)?,
            down: self.linear(
                &format!("{prefix}.input_mix_weight_down.weight"),
                config.branch_rank,
                width,
            )?,
            up: self.linear(
                &format!("{prefix}.input_mix_weight_up.weight"),
                width,
                config.branch_rank,
            )?,
            inject: if inject {
                Some(self.linear(
                    &format!("{prefix}.block_inject_weight.weight"),
                    config.branches,
                    width,
                )?)
            } else {
                None
            },
        })
    }

    fn delta_net(&self, config: &Qwen4ExpConfig, prefix: &str) -> Result<DeltaNet, Qwen4ExpError> {
        let hidden = config.hidden;
        let inner = config.value_heads * config.value_dim;
        let channels = config.conv_channels();
        Ok(DeltaNet {
            qkv: self.linear(&format!("{prefix}.in_proj_qkv.weight"), channels, hidden)?,
            z: self.linear(&format!("{prefix}.in_proj_z.weight"), inner, hidden)?,
            beta: self.linear(
                &format!("{prefix}.in_proj_b.weight"),
                config.value_heads,
                hidden,
            )?,
            alpha: self.linear(
                &format!("{prefix}.in_proj_a.weight"),
                config.value_heads,
                hidden,
            )?,
            conv: self.conv(
                &format!("{prefix}.conv1d.weight"),
                channels,
                config.conv_kernel,
            )?,
            dt_bias: self.vector(&format!("{prefix}.dt_bias"), config.value_heads)?,
            a_log: self.vector(&format!("{prefix}.A_log"), config.value_heads)?,
            norm: self.vector(&format!("{prefix}.norm.weight"), config.value_dim)?,
            out: self.linear(&format!("{prefix}.out_proj.weight"), hidden, inner)?,
        })
    }

    fn attention(
        &self,
        config: &Qwen4ExpConfig,
        prefix: &str,
    ) -> Result<SparseAttention, Qwen4ExpError> {
        let (hidden, width) = (config.hidden, config.head_dim);
        let kv = config.kv_heads * width;
        let index_rows = (config.indexer_heads + 1) * config.indexer_dim;
        Ok(SparseAttention {
            query: self.linear(
                &format!("{prefix}.q_proj.weight"),
                2 * config.query_heads * width,
                hidden,
            )?,
            key: self.linear(&format!("{prefix}.k_proj.weight"), kv, hidden)?,
            value: self.linear(&format!("{prefix}.v_proj.weight"), kv, hidden)?,
            output: self.linear(
                &format!("{prefix}.o_proj.weight"),
                hidden,
                config.query_heads * width,
            )?,
            query_norm: self.vector(&format!("{prefix}.q_norm.weight"), width)?,
            key_norm: self.vector(&format!("{prefix}.k_norm.weight"), width)?,
            index: self.linear(
                &format!("{prefix}.indexer.index_qk_proj.weight"),
                index_rows,
                hidden,
            )?,
            index_query_norm: self.vector(
                &format!("{prefix}.indexer.q_layernorm.weight"),
                config.indexer_dim,
            )?,
            index_key_norm: self.vector(
                &format!("{prefix}.indexer.k_layernorm.weight"),
                config.indexer_dim,
            )?,
        })
    }

    fn moe(&self, config: &Qwen4ExpConfig, prefix: &str) -> Result<Moe, Qwen4ExpError> {
        let (hidden, experts, width) = (config.hidden, config.experts, config.expert_width);
        let shared = config.shared_width;
        Ok(Moe {
            router: self.tensor(&format!("{prefix}.gate.weight"), &[experts, hidden])?,
            experts: std::sync::Arc::new(self.file.experts(prefix, experts, width, hidden)?),
            shared_gate: self.linear(
                &format!("{prefix}.shared_expert.gate_proj.weight"),
                shared,
                hidden,
            )?,
            shared_up: self.linear(
                &format!("{prefix}.shared_expert.up_proj.weight"),
                shared,
                hidden,
            )?,
            shared_down: self.linear(
                &format!("{prefix}.shared_expert.down_proj.weight"),
                hidden,
                shared,
            )?,
            shared_scale: self
                .tensor(&format!("{prefix}.shared_expert_gate.weight"), &[1, hidden])?,
        })
    }

    /// The PLE layer, its constants derived and held to the checkpoint's own buffers.
    fn ple(
        &self,
        config: &Qwen4ExpConfig,
        prefix: &str,
        ple_index: usize,
    ) -> Result<Ple, Qwen4ExpError> {
        let table = config.ngram_table(ple_index);
        let heads = config.ngram_heads();
        let per_head = config.ple_dim / heads;
        let width = config.stream_width();
        let embedding_prefix = format!("{prefix}.ple_embedding");
        let held = [
            (
                "layer_multipliers",
                config.ngram_size,
                table.multipliers.clone(),
            ),
            (
                "ngram_heads_vocab_sizes",
                heads,
                table.sizes.iter().map(|&size| size as i64).collect(),
            ),
            (
                "ngram_heads_offsets",
                heads,
                table.offsets.iter().map(|&offset| offset as i64).collect(),
            ),
        ];
        for (buffer, length, derived) in held {
            let name = format!("{embedding_prefix}.{buffer}");
            if self.file.has(&name) && self.integers(&name, length)? != derived {
                return Err(Qwen4ExpError::NgramBuffer(name));
            }
        }
        let rows = usize::try_from(table.rows)
            .map_err(|_| Qwen4ExpError::Config("an n-gram table larger than memory".to_owned()))?;
        let embedding = std::sync::Arc::new(self.file.table(
            &embedding_prefix,
            rows,
            per_head,
            config.ngram_parts,
        )?);
        Ok(Ple {
            table,
            embedding,
            key: self.linear(&format!("{prefix}.key_proj.weight"), width, config.ple_dim)?,
            value: self.linear(
                &format!("{prefix}.value_proj.weight"),
                config.hidden,
                config.ple_dim,
            )?,
            norm_key: self.vector(&format!("{prefix}.norm_key.weight"), width)?,
            norm_query: self.vector(&format!("{prefix}.norm_query.weight"), width)?,
            norm_conv: self.vector(&format!("{prefix}.norm_conv.weight"), width)?,
            conv: self.conv(
                &format!("{prefix}.conv1d.weight"),
                width,
                config.ple_conv_kernel,
            )?,
        })
    }

    fn layer(
        &self,
        config: &Qwen4ExpConfig,
        prefix: &str,
        kind: Qwen4ExpLayer,
        ple_index: Option<usize>,
    ) -> Result<Layer, Qwen4ExpError> {
        Ok(Layer {
            ple: match ple_index {
                Some(index) => Some(self.ple(config, &format!("{prefix}.ple"), index)?),
                None => None,
            },
            mixer: match kind {
                Qwen4ExpLayer::DeltaNet => {
                    Mixer::DeltaNet(self.delta_net(config, &format!("{prefix}.linear_attn"))?)
                }
                Qwen4ExpLayer::SparseAttention => {
                    Mixer::SparseAttention(self.attention(config, &format!("{prefix}.self_attn"))?)
                }
            },
            moe: self.moe(config, &format!("{prefix}.mlp"))?,
            mixer_residual: self.residual(
                config,
                &format!("{prefix}.attn_hyper_connection"),
                true,
            )?,
            moe_residual: self.residual(config, &format!("{prefix}.mlp_hyper_connection"), true)?,
        })
    }
}

impl Qwen4ExpModel {
    /// Reads the configuration and every weight. The text model's tensors are found under
    /// `model.language_model.` (the published checkpoint) or `model.` (a text-only save); the
    /// head is `lm_head.weight`; the MTP module is read when `mtp_num_hidden_layers` is positive.
    pub fn load(file: &ReferenceSafetensors) -> Result<Self, Qwen4ExpError> {
        let config = Qwen4ExpConfig::from_json(file.config())?;
        let reader = Reader {
            file: file as &dyn Qwen4ExpStore,
        };
        let prefix = if file.has("model.language_model.embed_tokens.weight") {
            "model.language_model"
        } else {
            "model"
        };
        let (vocab, hidden) = (config.vocab, config.hidden);
        let embedding =
            reader.tensor(&format!("{prefix}.embed_tokens.weight"), &[vocab, hidden])?;
        let head = reader.linear("lm_head.weight", vocab, hidden)?;
        let layers = config
            .layers
            .iter()
            .enumerate()
            .map(|(index, &kind)| {
                let ple = config.ple_layers.iter().position(|&layer| layer == index);
                reader.layer(&config, &format!("{prefix}.layers.{index}"), kind, ple)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let mixer = reader.residual(&config, &format!("{prefix}.hyper_connection_mixer"), false)?;
        let mtp = if config.mtp_layers > 0 {
            Some(Mtp {
                norm_embedding: reader.vector("mtp.pre_fc_norm_embedding.weight", hidden)?,
                norm_hidden: reader
                    .vector("mtp.pre_fc_norm_hidden.weight", config.stream_width())?,
                fc_embedding: reader.linear("mtp.fc_embedding.weight", hidden, hidden)?,
                fc_hidden: reader.linear("mtp.fc_hidden.weight", hidden, hidden)?,
                layers: (0..config.mtp_layers)
                    .map(|index| {
                        reader.layer(
                            &config,
                            &format!("mtp.layers.{index}"),
                            Qwen4ExpLayer::SparseAttention,
                            None,
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?,
                mixer: reader.residual(&config, "mtp.hyper_connection_mixer", false)?,
            })
        } else {
            None
        };
        Ok(Self {
            config,
            embedding,
            head,
            layers,
            mixer,
            mtp,
        })
    }

    #[must_use]
    pub const fn config(&self) -> &Qwen4ExpConfig {
        &self.config
    }

    /// An empty sequence.
    #[must_use]
    pub fn session(&self) -> Qwen4ExpSession {
        Qwen4ExpSession {
            history: Vec::new(),
            layers: self
                .layers
                .iter()
                .map(|layer| layer.state(&self.config))
                .collect(),
        }
    }

    /// An empty MTP sequence, or `None` for a model without the module.
    #[must_use]
    pub fn mtp_session(&self) -> Option<Qwen4ExpMtpSession> {
        self.mtp.as_ref().map(|mtp| Qwen4ExpMtpSession {
            position: 0,
            layers: mtp
                .layers
                .iter()
                .map(|layer| layer.state(&self.config))
                .collect(),
        })
    }

    fn embed(&self, token: u32) -> Result<&[f32], Qwen4ExpError> {
        let hidden = self.config.hidden;
        let row = token as usize;
        if row >= self.config.vocab {
            return Err(Qwen4ExpError::TokenOutsideVocabulary(token));
        }
        Ok(&self.embedding[row * hidden..(row + 1) * hidden])
    }

    /// `logits = head · mix(R)`: the final mixer is the model's last norm (there is no other).
    fn finish(&self, mixer: &GatedResidual, stream: Vec<f32>) -> Qwen4ExpStep {
        let (mixed, _) = mixer.read(&self.config, &stream);
        Qwen4ExpStep {
            logits: self.head.apply(&mixed),
            stream,
        }
    }
}

impl Qwen4ExpSession {
    /// The positions fed so far.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.history.len()
    }

    /// **Feeds `tokens`**, each through every layer before the next, and answers each one's step.
    pub fn feed(
        &mut self,
        model: &Qwen4ExpModel,
        tokens: &[u32],
    ) -> Result<Vec<Qwen4ExpStep>, Qwen4ExpError> {
        let config = &model.config;
        let mut steps = Vec::with_capacity(tokens.len());
        for &token in tokens {
            let embedded = model.embed(token)?;
            let position = self.history.len();
            self.history.push(token);
            // the embedding is copied into every branch
            let mut stream = embedded.repeat(config.branches);
            for (layer, state) in model.layers.iter().zip(&mut self.layers) {
                layer.step(config, state, &self.history, &mut stream, position)?;
            }
            steps.push(model.finish(&model.mixer, stream));
        }
        Ok(steps)
    }
}

impl Qwen4ExpMtpSession {
    /// The positions fed so far.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// **Feeds slots** `(streams[i], tokens[i])`: a stream (`hc_count · hidden` values, the main
    /// model's at that position or the module's own from the slot before) and the token after
    /// it; answers each slot's logits (a prediction of the token after `tokens[i]`) and the
    /// module's own pre-mixer stream.
    pub fn feed(
        &mut self,
        model: &Qwen4ExpModel,
        streams: &[Vec<f32>],
        tokens: &[u32],
    ) -> Result<Vec<Qwen4ExpStep>, Qwen4ExpError> {
        let config = &model.config;
        let mtp = model.mtp.as_ref().ok_or(Qwen4ExpError::NoMtp)?;
        if streams.len() != tokens.len() {
            return Err(Qwen4ExpError::MismatchedInputs {
                streams: streams.len(),
                tokens: tokens.len(),
            });
        }
        let (hidden, width) = (config.hidden, config.stream_width());
        let mut steps = Vec::with_capacity(tokens.len());
        for (source, &token) in streams.iter().zip(tokens) {
            if source.len() != width {
                return Err(Qwen4ExpError::StreamWidth {
                    expected: width,
                    actual: source.len(),
                });
            }
            let embedded = centred_rms(
                model.embed(token)?,
                &mtp.norm_embedding,
                hidden,
                config.epsilon,
            );
            let embedded = mtp.fc_embedding.apply(&embedded);
            let normed = centred_rms(source, &mtp.norm_hidden, width, config.epsilon);
            let mut stream = Vec::with_capacity(width);
            for branch in normed.chunks(hidden) {
                stream.extend(
                    embedded
                        .iter()
                        .zip(mtp.fc_hidden.apply(branch))
                        .map(|(embedded, projected)| embedded + projected),
                );
            }
            for (layer, state) in mtp.layers.iter().zip(&mut self.layers) {
                layer.step(config, state, &[token], &mut stream, self.position)?;
            }
            self.position += 1;
            steps.push(model.finish(&mtp.mixer, stream));
        }
        Ok(steps)
    }
}

/// **Every sequence's stream after its first `layers` layers** (the same walk as
/// [`teacher_forced`], which runs all of them): what an engine's layer-by-layer check compares.
pub fn teacher_forced_streams(
    config: &Qwen4ExpConfig,
    store: &dyn Qwen4ExpStore,
    sequences: &[Vec<u32>],
    layers: usize,
    progress: &mut dyn FnMut(usize),
) -> Result<Vec<Vec<Vec<f32>>>, Qwen4ExpError> {
    let jobs: Vec<(Qwen4ExpConfig, &[u32])> = sequences
        .iter()
        .map(|tokens| (config.clone(), tokens.as_slice()))
        .collect();
    Ok(walk(store, &jobs, layers, progress)?
        .into_iter()
        .map(|(streams, _)| streams)
        .collect())
}

/// The layer-at-a-time walk of `jobs` (each a configuration and a sequence, on a thread of its own
/// a layer): each job's stream after `layers` layers and the experts each layer chose at each
/// position (`[layer][position]`).
#[allow(clippy::type_complexity)]
fn walk(
    store: &dyn Qwen4ExpStore,
    jobs: &[(Qwen4ExpConfig, &[u32])],
    layers: usize,
    progress: &mut dyn FnMut(usize),
) -> Result<Vec<(Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>)>, Qwen4ExpError> {
    let Some((config, _)) = jobs.first() else {
        return Ok(Vec::new());
    };
    let reader = Reader { file: store };
    let prefix = model_prefix(store);
    let (vocab, hidden) = (config.vocab, config.hidden);
    let embedding = reader.tensor(&format!("{prefix}.embed_tokens.weight"), &[vocab, hidden])?;
    let mut runs: Vec<(Vec<Vec<f32>>, Vec<Vec<Vec<u32>>>)> = Vec::with_capacity(jobs.len());
    for (_, tokens) in jobs {
        let mut rows = Vec::with_capacity(tokens.len());
        for &token in *tokens {
            let row = token as usize;
            if row >= vocab {
                return Err(Qwen4ExpError::TokenOutsideVocabulary(token));
            }
            rows.push(embedding[row * hidden..(row + 1) * hidden].repeat(config.branches));
        }
        runs.push((rows, Vec::new()));
    }
    drop(embedding);
    for (index, &kind) in config.layers.iter().enumerate().take(layers) {
        let ple = config.ple_layers.iter().position(|&layer| layer == index);
        let layer = reader.layer(config, &format!("{prefix}.layers.{index}"), kind, ple)?;
        std::thread::scope(|scope| -> Result<(), Qwen4ExpError> {
            let handles: Vec<_> = runs
                .iter_mut()
                .zip(jobs)
                .map(|((rows, routes), (config, tokens))| {
                    let layer = &layer;
                    scope.spawn(move || -> Result<(), Qwen4ExpError> {
                        let mut state = layer.state(config);
                        for (position, row) in rows.iter_mut().enumerate() {
                            layer.step(config, &mut state, &tokens[..=position], row, position)?;
                        }
                        routes.push(state.routes);
                        Ok(())
                    })
                })
                .collect();
            for handle in handles {
                handle.join().map_err(|_| {
                    Qwen4ExpError::Config("a sequence's thread panicked".to_owned())
                })??;
            }
            Ok(())
        })?;
        progress(index);
    }
    Ok(runs)
}

fn model_prefix(store: &dyn Qwen4ExpStore) -> &'static str {
    if store.has("model.language_model.embed_tokens.weight") {
        "model.language_model"
    } else {
        "model"
    }
}

/// **One teacher-forced run**: the expert inputs it rounded, the sequence's index, each position's
/// logits and each layer's chosen experts at each position (`routes[layer][position]`, ascending).
pub struct TeacherForced {
    pub activations: ExpertActivations,
    pub sequence: usize,
    pub logits: Vec<Vec<f32>>,
    pub routes: Vec<Vec<Vec<u32>>>,
}

/// **Teacher-forced logits of whole sequences, a layer at a time** (TF-P02-138 F3b, quality gate
/// A): every sequence's stream through layer `l` before layer `l + 1` is read from `store`, so only
/// one layer's weights (and the experts the rows reach, fetched by the store) are held at once; the
/// sequences of a layer run on threads of their own. The arithmetic is [`Qwen4ExpSession::feed`]'s,
/// token by token, so the answer is the same as a whole model's. MTP is not run. `progress` is
/// told each layer done.
pub fn teacher_forced(
    config: &Qwen4ExpConfig,
    store: &dyn Qwen4ExpStore,
    sequences: &[Vec<u32>],
    progress: &mut dyn FnMut(usize),
) -> Result<Vec<Vec<Vec<f32>>>, Qwen4ExpError> {
    Ok(teacher_forced_runs(
        config,
        store,
        sequences,
        &[config.expert_activations],
        progress,
    )?
    .into_iter()
    .map(|run| run.logits)
    .collect())
}

/// [`teacher_forced`] of every sequence under each of `activations` in one walk (every layer's
/// weights read once for all of them, a thread a run): the runs in `activations`' order, each the
/// sequences in order, with each run's routes.
pub fn teacher_forced_runs(
    config: &Qwen4ExpConfig,
    store: &dyn Qwen4ExpStore,
    sequences: &[Vec<u32>],
    activations: &[ExpertActivations],
    progress: &mut dyn FnMut(usize),
) -> Result<Vec<TeacherForced>, Qwen4ExpError> {
    let mut jobs = Vec::new();
    let mut names = Vec::new();
    for &rule in activations {
        for (sequence, tokens) in sequences.iter().enumerate() {
            let mut job = config.clone();
            job.expert_activations = rule;
            jobs.push((job, tokens.as_slice()));
            names.push((rule, sequence));
        }
    }
    let runs = walk(store, &jobs, config.layers.len(), progress)?;
    let reader = Reader { file: store };
    let prefix = model_prefix(store);
    let (vocab, hidden) = (config.vocab, config.hidden);
    let mixer = reader.residual(config, &format!("{prefix}.hyper_connection_mixer"), false)?;
    let head = reader.linear("lm_head.weight", vocab, hidden)?;
    std::thread::scope(|scope| {
        let handles: Vec<_> = runs
            .into_iter()
            .zip(names)
            .map(|((rows, routes), (activations, sequence))| {
                let (mixer, head) = (&mixer, &head);
                scope.spawn(move || TeacherForced {
                    activations,
                    sequence,
                    logits: rows
                        .iter()
                        .map(|row| head.apply(&mixer.read(config, row).0))
                        .collect(),
                    routes,
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| {
                handle
                    .join()
                    .map_err(|_| Qwen4ExpError::Config("a head thread panicked".to_owned()))
            })
            .collect()
    })
}

/// Why the oracle refused.
#[derive(Debug)]
pub enum Qwen4ExpError {
    Safetensors(ReferenceSafetensorsError),
    Router(OlmoeError),
    Config(String),
    Unsupported(String),
    /// A checkpoint's n-gram buffer differs from the configuration's derivation of it.
    NgramBuffer(String),
    TokenOutsideVocabulary(u32),
    NoMtp,
    MismatchedInputs {
        streams: usize,
        tokens: usize,
    },
    StreamWidth {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for Qwen4ExpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Safetensors(error) => write!(formatter, "{error}"),
            Self::Router(error) => write!(formatter, "{error}"),
            Self::Config(why) => write!(formatter, "qwen4_exp configuration: {why}"),
            Self::Unsupported(what) => write!(formatter, "qwen4_exp: {what} is not computed"),
            Self::NgramBuffer(name) => write!(
                formatter,
                "`{name}` differs from what the configuration derives for it"
            ),
            Self::TokenOutsideVocabulary(token) => {
                write!(formatter, "token {token} is outside the vocabulary")
            }
            Self::NoMtp => formatter.write_str("the model has no MTP module"),
            Self::MismatchedInputs { streams, tokens } => {
                write!(formatter, "{streams} streams for {tokens} tokens")
            }
            Self::StreamWidth { expected, actual } => {
                write!(formatter, "a stream of {actual} values, not {expected}")
            }
        }
    }
}

impl std::error::Error for Qwen4ExpError {}

impl From<ReferenceSafetensorsError> for Qwen4ExpError {
    fn from(error: ReferenceSafetensorsError) -> Self {
        Self::Safetensors(error)
    }
}

impl From<OlmoeError> for Qwen4ExpError {
    fn from(error: OlmoeError) -> Self {
        Self::Router(error)
    }
}

#[cfg(test)]
#[path = "qwen4_exp_tests.rs"]
mod tests;

#[cfg(test)]
mod ple_signed_root_tests {
    use super::*;

    /// **The signed root keeps a NaN and answers `+0` for a zero dot**, as the card's gate does; every other dot is
    /// `sign(g) * sqrt(max(|g|, floor))`.
    ///
    /// **Mutation caught:** the NaN taken by the floor's maximum (a gate of one half), or a zero dot given the floor's root.
    #[test]
    fn the_signed_root_keeps_a_nan_and_a_zero() {
        assert!(ple_signed_root(f32::NAN).is_nan());
        assert_eq!(ple_signed_root(0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(ple_signed_root(-0.0).to_bits(), 0.0_f32.to_bits());
        assert_eq!(ple_signed_root(4.0), 2.0);
        assert_eq!(ple_signed_root(-4.0), -2.0);
        assert_eq!(ple_signed_root(1e-9), PLE_GATE_FLOOR.sqrt());
        assert_eq!(ple_signed_root(-1e-9), -PLE_GATE_FLOOR.sqrt());
    }
}
