// =============================================================================
// File: olmoe.rs
// Description: The CPU oracle of ADR-0066 for OLMoE-1B-7B (`general.architecture = olmoe`): dense
//              multi-head attention with whole-vector q/k norms and rotate-half rotary, and a
//              routed mixture-of-experts feed-forward (router, selection, weights, SwiGLU experts,
//              combine) computed in `f32` exactly as ADR-0066 section 1 defines it.
// Example: let model = OlmoeModel::load(&gguf, workers)?;
//          let mut session = model.session(); let logits = session.feed(&model, &tokens)?;
// =============================================================================

//! **What this is the oracle for.** ADR-0066 (mixture-of-experts text models) defines the routed
//! feed-forward bit for bit and names a CPU oracle as the definition every backend's router is
//! held to (section 9, test 1) and every backend's answers agree with (test 8). Slice S3 of the AMD
//! design note (`evidence/TF-P02-104/amd-moe-olmoe-design-note-20261105.md`) puts that oracle here,
//! beside the other whole-model references.
//!
//! **Independent by construction (ADR-0002).** It reads the file through this crate's own container
//! reader, decodes the K-quant blocks through `tenta-quant` (which defines their values) and shares
//! no code with any backend, with `tenta-schedule` or with the serving crate's rank-3 reader.
//!
//! **`f32`, as ADR-0066 section 1 says, not this crate's usual `f64`.** The routed block is a
//! definition the backends must meet bit for bit given the same hidden row, so the oracle computes
//! it in the definition's own arithmetic:
//!
//! - every product (`W x`) is [`dot`]: a separate `f32` multiply per term, the terms summed in 16
//!   interleaved partials (partial `l` takes term `j` with `j mod 16 = l`, ascending `j`, from
//!   `+0.0`), the partials combined by the halving tree (`8 → 4 → 2 → 1`);
//! - the router's logits are that product over the router's rows; the selection, the weights and
//!   the combine are [`route`] and [`combine`], word for word the ADR;
//! - an expert is `y = Wdown (g / (1 + exp(-g)) * u)` with `g = Wgate h`, `u = Wup h`, the `exp`
//!   of the gate being the engines' `f32` one (ADR-0066 §1.3; making it a project-fixed function is
//!   a separate item for every engine);
//! - `rms_norm` is the engines' definition: a sequential `f32` sum of squares from `+0.0`,
//!   `inverse = 1 / sqrt(sum / n + eps)`, `x * inverse * weight`;
//! - attention: scores `dot(q, k) * (1 / sqrt(head))`, `exp(score - peak)` in `tenta-exp` rounded to
//!   `f32`, the total and the weighted values summed in ascending position, `sum / total`.
//!
//! Two choices are the oracle's own and not a backend's: **the key/value cache holds `f32`** (the
//! CPU serving engine holds half precision), and **the rotary angles are evaluated in `f64`**
//! (`position · base^(-2i/d)`, its sine and cosine) and rounded to `f32` once before the `f32`
//! rotation. ADR-0066 §3 lets attention and the expert products follow each engine's own order; only
//! the router, the selection, the weights and the combine order are shared definitions.
//!
//! **Row invariance by construction (ADR-0066 §1.4).** Every output element of a row is a function
//! of that row alone (and, for attention, of the cached rows before it, each itself such a
//! function): no reduction runs across rows, the experts' tokens are grouped (as a GPU groups
//! them) only to decode a plane once, and the combine sorts a row's terms by expert index whatever
//! order they were computed in. The worker count changes which thread computes an element, never
//! its operations. The tests hold all of this to bits.
//!
//! **The model, as the published files define it** (`llama.cpp`'s `olmoe` graph and the Hugging
//! Face `OlmoeForCausalLM`): per layer `h = rms_norm(x) * attn_norm`; `q, k, v = Wq h, Wk h, Wv h`;
//! `q = rms_norm(q) * attn_q_norm`, `k = rms_norm(k) * attn_k_norm` over the whole 2,048-vector;
//! rotate-half rotary per head (element `i` with `i + d/2`); causal multi-head attention; `x += Wo
//! attn`; `h = rms_norm(x) * ffn_norm`; `x += moe(h)`. Finally `logits = output · (rms_norm(x) *
//! output_norm)`. The memory it needs for the real file: the expert tensors kept as their 3.6 GiB of
//! stored blocks (a plane is decoded when a token is routed to it), the attention matrices and the
//! head decoded to `f32` (about 1.4 GiB), the embedding kept stored; about 5.5 GiB in all.

use std::borrow::Cow;
use std::cmp::Ordering;
use std::fmt;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicUsize, Ordering as AtomicOrdering};

use tenta_numerics::tenta_exp;
use tenta_quant::{
    BlockDecodeBudget, BlockDecodeLimits, BlockInput, K_QUANT_ELEMENTS, NumericRegistry,
    Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, RegisteredSemanticRef, ScalarByteOrder, decode_block,
    standard_alias,
};

use crate::ReferenceError;
use crate::gguf::{
    ReferenceGguf, ReferenceGgufError, ReferenceQuantization, ReferenceTensor, ReferenceValue,
};

/// The architecture name this oracle runs.
pub const OLMOE_ARCHITECTURE: &str = "olmoe";

/// The interleaved partial sums of ADR-0066 section 1's product.
const DOT_PARTIALS: usize = 16;

/// **ADR-0066 section 1's product**: `t_j = f32(w_j * x_j)` (a separate multiply, never fused),
/// added into partial `j mod 16` in ascending `j` from `+0.0`, the 16 partials then combined by the
/// halving tree: `eight[i] = a[i] + a[i + 8]`, `four[i] = eight[i] + eight[i + 4]`,
/// `two = [four[0] + four[2], four[1] + four[3]]`, `two[0] + two[1]`.
#[must_use]
pub fn dot(weight: &[f32], input: &[f32]) -> f32 {
    let mut partial = [0.0_f32; DOT_PARTIALS];
    for (index, (weight, input)) in weight.iter().zip(input).enumerate() {
        let term = weight * input;
        partial[index % DOT_PARTIALS] += term;
    }
    let mut eight = [0.0_f32; 8];
    for (index, slot) in eight.iter_mut().enumerate() {
        *slot = partial[index] + partial[index + 8];
    }
    let mut four = [0.0_f32; 4];
    for (index, slot) in four.iter_mut().enumerate() {
        *slot = eight[index] + eight[index + 4];
    }
    let two = [four[0] + four[2], four[1] + four[3]];
    two[0] + two[1]
}

/// How a router turns logits into weights (ADR-0066 section 2, `scoring`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterScoring {
    Softmax,
    Sigmoid,
}

/// Over which experts a softmax router normalises (ADR-0066 section 2, `softmax_scope`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SoftmaxScope {
    /// Mixtral, Qwen3-MoE, OLMoE: the softmax over every expert, then the top `k`.
    AllExperts,
    /// gpt-oss: the top `k`, then the softmax over the chosen.
    ChosenOnly,
}

/// **The router record of ADR-0066 section 2** for the fields this oracle computes. The fields the
/// ADR lists as absent for OLMoE (a selection bias, group-limited routing, shared experts) are not
/// represented: a model that needs them is not one this oracle runs.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RouterSpec {
    pub expert_count: usize,
    pub top_k: usize,
    pub scoring: RouterScoring,
    pub softmax_scope: SoftmaxScope,
    /// Divide the chosen weights by their own sum (Qwen3-MoE); OLMoE does not.
    pub normalise_topk: bool,
    /// One `f32` multiplication after normalisation (DeepSeek); OLMoE's is 1.0.
    pub routed_scale: f32,
}

impl RouterSpec {
    /// OLMoE's router: softmax over all experts, no renormalisation, scale 1.
    #[must_use]
    pub const fn olmoe(expert_count: usize, top_k: usize) -> Self {
        Self {
            expert_count,
            top_k,
            scoring: RouterScoring::Softmax,
            softmax_scope: SoftmaxScope::AllExperts,
            normalise_topk: false,
            routed_scale: 1.0,
        }
    }

    /// **Refuses a record no model can mean**: no experts, `top_k` of zero or above the expert
    /// count (ADR-0066 §1: refused at load), a chosen-only softmax that also renormalises (§1: a
    /// profile that sets both is refused), a scope on a sigmoid router, a non-finite scale.
    pub fn admit(&self) -> Result<(), OlmoeError> {
        if self.expert_count == 0 || self.top_k == 0 || self.top_k > self.expert_count {
            return Err(OlmoeError::TopKOutOfRange {
                top_k: self.top_k,
                expert_count: self.expert_count,
            });
        }
        if self.scoring == RouterScoring::Softmax
            && self.softmax_scope == SoftmaxScope::ChosenOnly
            && self.normalise_topk
        {
            return Err(OlmoeError::RouterRecord(
                "a chosen-only softmax is already normalised; renormalising it is refused",
            ));
        }
        if self.scoring == RouterScoring::Sigmoid && self.softmax_scope != SoftmaxScope::AllExperts
        {
            return Err(OlmoeError::RouterRecord(
                "a sigmoid router has no softmax scope",
            ));
        }
        if !self.routed_scale.is_finite() {
            return Err(OlmoeError::RouterRecord("the routed scale is not finite"));
        }
        Ok(())
    }
}

/// **One token's routing**: the chosen experts in ascending index, and their weights in that order.
#[derive(Clone, Debug, PartialEq)]
pub struct ExpertRoute {
    pub experts: Vec<usize>,
    pub weights: Vec<f32>,
}

/// `tenta-exp` v1 of an `f32`, widened exactly and rounded once to nearest even.
fn exp_f32(value: f32) -> f32 {
    tenta_exp(f64::from(value)) as f32
}

/// **The selection order of ADR-0066 §1**: numbers (anything but NaN, the infinities included) by
/// descending value, equal values by ascending index; every NaN after every number, by ascending
/// index. `-0.0` and `+0.0` are equal values.
pub(crate) fn rank(logits: &[f32]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&left, &right| {
        let (a, b) = (logits[left], logits[right]);
        match (a.is_nan(), b.is_nan()) {
            (false, false) => b
                .partial_cmp(&a)
                .unwrap_or(Ordering::Equal)
                .then(left.cmp(&right)),
            (true, true) => left.cmp(&right),
            (true, false) => Ordering::Greater,
            (false, true) => Ordering::Less,
        }
    });
    order
}

/// **The router's logits for one row**: `dot(Wr[i], h)` for every expert `i`, `router` holding the
/// experts' rows end to end.
pub fn router_logits(spec: &RouterSpec, router: &[f32], hidden: &[f32]) -> Vec<f32> {
    router
        .chunks_exact(hidden.len().max(1))
        .take(spec.expert_count)
        .map(|row| dot(row, hidden))
        .collect()
}

/// **Selection, weights and scale of ADR-0066 §1 for one row of raw logits.**
///
/// The top `k` by [`rank`], sorted by expert index. Softmax: `m` is the logit of the first-ranked
/// expert (the largest number, NaN when there is none); `e_i = f32(tenta_exp(f64(f32(logit_i -
/// m))))`; the normaliser is the ascending sum from `+0.0` of every expert's `e` (all-experts) or
/// of the chosen ones (`normalise_topk`, or the chosen-only scope); `p_i = f32(e_i / Z)`. Sigmoid:
/// `s_i = f32(1 / (1 + tenta_exp(-f64(logit_i))))` in binary64, divided by the ascending sum of the
/// chosen `s` when `normalise_topk`. Then `w_i = f32(p_i * routed_scale)`. Non-finite logits follow
/// IEEE arithmetic: nothing is special-cased.
pub fn route(spec: &RouterSpec, logits: &[f32]) -> Result<ExpertRoute, OlmoeError> {
    spec.admit()?;
    if logits.len() != spec.expert_count {
        return Err(OlmoeError::LogitCount {
            expected: spec.expert_count,
            actual: logits.len(),
        });
    }
    let ranked = rank(logits);
    let peak = logits[ranked[0]];
    let mut experts = ranked[..spec.top_k].to_vec();
    experts.sort_unstable();
    let weights: Vec<f32> = match spec.scoring {
        RouterScoring::Softmax => {
            let chosen: Vec<f32> = experts
                .iter()
                .map(|&expert| exp_f32(logits[expert] - peak))
                .collect();
            let normaliser =
                if spec.normalise_topk || spec.softmax_scope == SoftmaxScope::ChosenOnly {
                    chosen.iter().fold(0.0_f32, |sum, value| sum + value)
                } else {
                    logits
                        .iter()
                        .fold(0.0_f32, |sum, logit| sum + exp_f32(logit - peak))
                };
            chosen.iter().map(|value| value / normaliser).collect()
        }
        RouterScoring::Sigmoid => {
            let chosen: Vec<f32> = experts
                .iter()
                .map(|&expert| (1.0 / (1.0 + tenta_exp(-f64::from(logits[expert])))) as f32)
                .collect();
            if spec.normalise_topk {
                let normaliser = chosen.iter().fold(0.0_f32, |sum, value| sum + value);
                chosen.iter().map(|value| value / normaliser).collect()
            } else {
                chosen
            }
        }
    };
    Ok(ExpertRoute {
        experts,
        weights: weights
            .into_iter()
            .map(|weight| weight * spec.routed_scale)
            .collect(),
    })
}

/// **The combine of ADR-0066 §1.3**: `ffn[c] = Σ f32(w_e * y_e[c])` over the terms in ascending
/// expert index from `+0.0`, each addition rounded, **whatever order `terms` lists them in**. Two
/// terms of one expert, or a term of another width, are refused.
pub fn combine(width: usize, terms: &[(usize, f32, &[f32])]) -> Result<Vec<f32>, OlmoeError> {
    let mut order: Vec<usize> = (0..terms.len()).collect();
    order.sort_by_key(|&index| terms[index].0);
    for pair in order.windows(2) {
        if terms[pair[0]].0 == terms[pair[1]].0 {
            return Err(OlmoeError::DuplicateExpert(terms[pair[0]].0));
        }
    }
    let mut sum = vec![0.0_f32; width];
    for index in order {
        let (_, weight, output) = terms[index];
        if output.len() != width {
            return Err(OlmoeError::ExpertOutputWidth {
                expected: width,
                actual: output.len(),
            });
        }
        for (slot, value) in sum.iter_mut().zip(output) {
            let term = weight * value;
            *slot += term;
        }
    }
    Ok(sum)
}

/// `x * inverse * weight` with `inverse = 1 / sqrt(Σx² / n + eps)`, the squares summed in order from
/// `+0.0` in `f32` (the engines' `rms_norm`).
fn rms_norm(input: &[f32], weight: &[f32], epsilon: f32) -> Vec<f32> {
    let squared = input.iter().fold(0.0_f32, |sum, value| sum + value * value);
    let inverse = (squared / input.len() as f32 + epsilon).sqrt().recip();
    input
        .iter()
        .zip(weight)
        .map(|(value, scale)| value * inverse * scale)
        .collect()
}

/// `g / (1 + exp(-g)) * u` with the `f32` `exp` (ADR-0066 §1.3, the engines' `gated_silu`).
fn gated_silu(gate: f32, up: f32) -> f32 {
    (gate / (1.0 + (-gate).exp())) * up
}

/// Rotate-half rotary of one head at `position`: element `i` with `i + d/2`, angle
/// `position · base^(-2i/d)`, evaluated in `f64` and rounded to `f32` once.
fn rotate_half(head: &mut [f32], position: usize, base: f32) {
    let width = head.len();
    let half = width / 2;
    for index in 0..half {
        let frequency = f64::from(base).powf(-2.0 * index as f64 / width as f64);
        let (sin, cos) = (position as f64 * frequency).sin_cos();
        let (sin, cos) = (sin as f32, cos as f32);
        let (low, high) = (head[index], head[index + half]);
        head[index] = low * cos - high * sin;
        head[index + half] = low * sin + high * cos;
    }
}

/// Every width the oracle needs, read from the file's own metadata and checked against its tensors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct OlmoeShape {
    pub layers: usize,
    pub hidden: usize,
    /// Query heads; OLMoE is multi-head, so they are also the key and value heads.
    pub heads: usize,
    pub head_dim: usize,
    pub expert_width: usize,
    pub router: RouterSpec,
    pub rope_base: f32,
    pub epsilon: f32,
    pub vocabulary: usize,
    pub context: usize,
}

impl OlmoeShape {
    /// Reads the shape, refusing any file that is not an `olmoe` model this oracle computes: a
    /// grouped-query attention, a KQV clamp, shared experts, leading dense layers, renormalised
    /// expert weights or a router the ADR refuses.
    pub fn read(model: &ReferenceGguf) -> Result<Self, OlmoeError> {
        match model.metadata("general.architecture") {
            Some(ReferenceValue::Text(name)) if name == OLMOE_ARCHITECTURE => {}
            Some(ReferenceValue::Text(name)) => {
                return Err(OlmoeError::UnexpectedArchitecture(name.clone()));
            }
            _ => return Err(OlmoeError::MissingMetadata("general.architecture")),
        }
        let unsigned = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_usize)
                .ok_or(OlmoeError::MissingMetadata(key))
        };
        let float = |key: &'static str| {
            model
                .metadata(key)
                .and_then(ReferenceValue::as_f32)
                .ok_or(OlmoeError::MissingMetadata(key))
        };
        for key in [
            "olmoe.attention.clamp_kqv",
            "olmoe.expert_shared_count",
            "olmoe.leading_dense_block_count",
            "olmoe.expert_weights_norm",
            "olmoe.expert_weights_scale",
            "olmoe.expert_gating_func",
        ] {
            if model.metadata(key).is_some() {
                return Err(OlmoeError::UnsupportedMetadata(key));
            }
        }
        let heads = unsigned("olmoe.attention.head_count")?;
        if unsigned("olmoe.attention.head_count_kv")? != heads {
            return Err(OlmoeError::InconsistentShape(
                "the key heads are not the query heads",
            ));
        }
        let hidden = unsigned("olmoe.embedding_length")?;
        let expert_width = match model.metadata("olmoe.expert_feed_forward_length") {
            Some(value) => value.as_usize().ok_or(OlmoeError::MissingMetadata(
                "olmoe.expert_feed_forward_length",
            ))?,
            None => unsigned("olmoe.feed_forward_length")?,
        };
        let embedding = model.tensor("token_embd.weight")?;
        let shape = Self {
            layers: unsigned("olmoe.block_count")?,
            hidden,
            heads,
            head_dim: hidden.checked_div(heads).unwrap_or(0),
            expert_width,
            router: RouterSpec::olmoe(
                unsigned("olmoe.expert_count")?,
                unsigned("olmoe.expert_used_count")?,
            ),
            rope_base: float("olmoe.rope.freq_base")?,
            epsilon: float("olmoe.attention.layer_norm_rms_epsilon")?,
            vocabulary: embedding.rows()?,
            context: unsigned("olmoe.context_length")?,
        };
        if embedding.columns()? != hidden {
            return Err(OlmoeError::InconsistentShape(
                "the embedding's rows are not the hidden width",
            ));
        }
        shape.admit()?;
        Ok(shape)
    }

    /// The checks every shape passes, from a file or built by hand.
    fn admit(&self) -> Result<(), OlmoeError> {
        self.router.admit()?;
        if self.layers == 0
            || self.hidden == 0
            || self.heads == 0
            || self.head_dim * self.heads != self.hidden
            || !self.head_dim.is_multiple_of(2)
            || self.expert_width == 0
            || self.vocabulary == 0
            || self.context == 0
            || !(self.rope_base.is_finite() && self.rope_base > 0.0)
            || !(self.epsilon.is_finite() && self.epsilon > 0.0)
        {
            return Err(OlmoeError::InconsistentShape(
                "a width is zero or the heads do not tile the hidden width",
            ));
        }
        Ok(())
    }
}

/// The block storages the real file holds, decoded through the registry that defines them.
struct Decoder {
    registry: NumericRegistry,
    q4_k: RegisteredSemanticRef,
    q6_k: RegisteredSemanticRef,
}

impl Decoder {
    fn standard() -> Result<Self, OlmoeError> {
        let registry = NumericRegistry::with_standard_formats().map_err(ReferenceError::from)?;
        let reference = |name| -> Result<RegisteredSemanticRef, OlmoeError> {
            let alias = standard_alias(&registry, name).map_err(ReferenceError::from)?;
            let resolved = registry.resolve(&alias).map_err(ReferenceError::from)?;
            Ok(RegisteredSemanticRef::of(resolved).map_err(ReferenceError::from)?)
        };
        let (q4_k, q6_k) = (reference("gguf-q4-k")?, reference("gguf-q6-k")?);
        for (storage, name) in [(&q4_k, "gguf-q4-k"), (&q6_k, "gguf-q6-k")] {
            registry
                .require_standard_block_storage(storage, name)
                .map_err(ReferenceError::from)?;
        }
        Ok(Self {
            registry,
            q4_k,
            q6_k,
        })
    }

    /// Decodes whole rows stored as `format` into `out`, under a budget of exactly their blocks.
    fn decode(
        &self,
        format: ReferenceQuantization,
        source: &[u8],
        out: &mut [f32],
    ) -> Result<(), OlmoeError> {
        let (storage, block_bytes) = match format {
            ReferenceQuantization::Q4K => (&self.q4_k, Q4_K_BLOCK_BYTES),
            ReferenceQuantization::Q6K => (&self.q6_k, Q6_K_BLOCK_BYTES),
            other => {
                // a format whose layout alone defines its values (F32 here)
                let columns = out.len();
                return Ok(other.decode_row(source, &mut out[..columns])?);
            }
        };
        let blocks = (source.len() / block_bytes) as u64;
        let mut budget = BlockDecodeBudget::new(BlockDecodeLimits {
            blocks,
            input_bytes: source.len() as u64,
            output_elements: blocks * K_QUANT_ELEMENTS as u64,
        });
        if !source.len().is_multiple_of(block_bytes)
            || out.len() != source.len() / block_bytes * K_QUANT_ELEMENTS
        {
            return Err(OlmoeError::InconsistentShape(
                "stored bytes and decoded values disagree",
            ));
        }
        for (values, block) in out
            .as_chunks_mut::<K_QUANT_ELEMENTS>()
            .0
            .iter_mut()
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
                &mut budget,
            )
            .map_err(ReferenceError::from)?;
            for (value, word) in values.iter_mut().zip(bits) {
                *value = f32::from_bits(word);
            }
        }
        Ok(())
    }
}

/// How a matrix's values are held: decoded, or as the file's stored rows decoded when read.
enum Storage {
    Values(Vec<f32>),
    Stored {
        format: ReferenceQuantization,
        bytes: Vec<u8>,
    },
}

/// One tensor, row-major: `rows` rows of `columns` values. An expert tensor is `experts` planes of
/// `rows / experts` rows laid end to end, the file's own order.
struct Matrix {
    rows: usize,
    columns: usize,
    storage: Storage,
}

impl Matrix {
    /// Rows `first..first + count`, exactly.
    fn rows_of(
        &self,
        decoder: Option<&Decoder>,
        first: usize,
        count: usize,
    ) -> Result<Cow<'_, [f32]>, OlmoeError> {
        if first + count > self.rows {
            return Err(OlmoeError::InconsistentShape("a row outside its tensor"));
        }
        match &self.storage {
            Storage::Values(values) => Ok(Cow::Borrowed(
                &values[first * self.columns..(first + count) * self.columns],
            )),
            Storage::Stored { format, bytes } => {
                let row_bytes = bytes.len() / self.rows;
                let mut values = vec![0.0_f32; count * self.columns];
                decoder
                    .ok_or(OlmoeError::InconsistentShape(
                        "a stored tensor without a decoder",
                    ))?
                    .decode(
                        *format,
                        &bytes[first * row_bytes..(first + count) * row_bytes],
                        &mut values,
                    )?;
                Ok(Cow::Owned(values))
            }
        }
    }

    /// The decoded values of a whole matrix; a stored one has none until a row is read.
    fn values(&self) -> &[f32] {
        match &self.storage {
            Storage::Values(values) => values,
            Storage::Stored { .. } => &[],
        }
    }

    fn into_values(self) -> Vec<f32> {
        match self.storage {
            Storage::Values(values) => values,
            Storage::Stored { .. } => Vec::new(),
        }
    }
}

/// One layer's own tensors.
struct Layer {
    attn_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    /// `expert_count` rows of `hidden`.
    router: Vec<f32>,
    /// `expert_count` planes of `expert_width` rows of `hidden`.
    gate: Matrix,
    up: Matrix,
    /// `expert_count` planes of `hidden` rows of `expert_width`.
    down: Matrix,
}

/// A whole OLMoE model: attention and head decoded, experts and embedding kept as stored.
pub struct OlmoeModel {
    shape: OlmoeShape,
    decoder: Option<Decoder>,
    embedding: Matrix,
    head: Matrix,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    workers: usize,
}

/// **One sequence through the model**, fed in calls that continue where the last one stopped. A
/// clone continues the same history on its own (two continuations of one prompt share its rows).
#[derive(Clone)]
pub struct OlmoeSession {
    position: usize,
    /// Per layer, every position's key row then value row (`hidden` values each), in `f32`.
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

/// `f(i)` for `i` in `0..count`, spread over `workers` threads; the answer is in index order and
/// does not depend on the worker count.
fn parallel<T: Send>(
    workers: usize,
    count: usize,
    f: impl Fn(usize) -> T + Sync,
) -> Result<Vec<T>, OlmoeError> {
    let next = AtomicUsize::new(0);
    let threads = workers.clamp(1, count.max(1));
    let parts: Vec<Vec<(usize, T)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|_| {
                scope.spawn(|| {
                    let mut done = Vec::new();
                    loop {
                        let index = next.fetch_add(1, AtomicOrdering::Relaxed);
                        if index >= count {
                            break done;
                        }
                        done.push((index, f(index)));
                    }
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().map_err(|_| OlmoeError::WorkerPanicked))
            .collect::<Result<_, _>>()
    })?;
    let mut slots: Vec<Option<T>> = (0..count).map(|_| None).collect();
    for (index, value) in parts.into_iter().flatten() {
        slots[index] = Some(value);
    }
    slots
        .into_iter()
        .map(|slot| slot.ok_or(OlmoeError::WorkerPanicked))
        .collect()
}

/// `out[t][r] = dot(matrix[r], input[t])` for `count` rows of input; `matrix` decoded.
fn project(
    workers: usize,
    matrix: &[f32],
    rows: usize,
    input: &[f32],
    count: usize,
) -> Result<Vec<f32>, OlmoeError> {
    let columns = input.len() / count.max(1);
    let by_row = parallel(workers, rows, |row| {
        let weights = &matrix[row * columns..(row + 1) * columns];
        (0..count)
            .map(|token| dot(weights, &input[token * columns..(token + 1) * columns]))
            .collect::<Vec<f32>>()
    })?;
    let mut out = vec![0.0_f32; count * rows];
    for (row, values) in by_row.iter().enumerate() {
        for (token, value) in values.iter().enumerate() {
            out[token * rows + row] = *value;
        }
    }
    Ok(out)
}

impl OlmoeModel {
    /// Reads every tensor the forward pass reads: attention, router, norms and head decoded to
    /// `f32`, the experts and the embedding kept as the file stores them. `workers` threads decode
    /// and compute; the answers do not depend on how many.
    pub fn load(model: &ReferenceGguf, workers: NonZeroUsize) -> Result<Self, OlmoeError> {
        let shape = OlmoeShape::read(model)?;
        let decoder = Decoder::standard()?;
        let workers = workers.get();
        let hidden = shape.hidden;
        let experts = shape.router.expert_count;
        let width = shape.expert_width;
        let quantized = [ReferenceQuantization::Q4K, ReferenceQuantization::Q6K];
        let decoded = |name: &str, columns: usize, rows: usize| -> Result<Matrix, OlmoeError> {
            let stored = stored(model, name, columns, rows, &quantized)?;
            let Storage::Stored { format, bytes } = &stored.storage else {
                return Ok(stored);
            };
            let row_bytes = bytes.len() / rows;
            let bands = parallel(workers, rows.div_ceil(256), |band| {
                let first = band * 256;
                let count = 256.min(rows - first);
                let mut values = vec![0.0_f32; count * columns];
                decoder
                    .decode(
                        *format,
                        &bytes[first * row_bytes..(first + count) * row_bytes],
                        &mut values,
                    )
                    .map(|()| values)
            })?;
            let mut values = Vec::with_capacity(rows * columns);
            for band in bands {
                values.extend(band?);
            }
            Ok(Matrix {
                rows,
                columns,
                storage: Storage::Values(values),
            })
        };
        let embedding = stored(
            model,
            "token_embd.weight",
            hidden,
            shape.vocabulary,
            &quantized,
        )?;
        let head = decoded("output.weight", hidden, shape.vocabulary)?;
        let output_norm = vector(model, "output_norm.weight", hidden)?;
        let mut layers = Vec::with_capacity(shape.layers);
        for layer in 0..shape.layers {
            let name = |part: &str| format!("blk.{layer}.{part}.weight");
            let router = stored(
                model,
                &name("ffn_gate_inp"),
                hidden,
                experts,
                &[ReferenceQuantization::F32],
            )?
            .into_values();
            layers.push(Layer {
                attn_norm: vector(model, &name("attn_norm"), hidden)?,
                query: decoded(&name("attn_q"), hidden, hidden)?,
                key: decoded(&name("attn_k"), hidden, hidden)?,
                value: decoded(&name("attn_v"), hidden, hidden)?,
                output: decoded(&name("attn_output"), hidden, hidden)?,
                q_norm: vector(model, &name("attn_q_norm"), hidden)?,
                k_norm: vector(model, &name("attn_k_norm"), hidden)?,
                ffn_norm: vector(model, &name("ffn_norm"), hidden)?,
                router,
                gate: stored(
                    model,
                    &name("ffn_gate_exps"),
                    hidden,
                    width * experts,
                    &quantized,
                )?,
                up: stored(
                    model,
                    &name("ffn_up_exps"),
                    hidden,
                    width * experts,
                    &quantized,
                )?,
                down: stored(
                    model,
                    &name("ffn_down_exps"),
                    width,
                    hidden * experts,
                    &quantized,
                )?,
            });
        }
        Ok(Self {
            shape,
            decoder: Some(decoder),
            embedding,
            head,
            output_norm,
            layers,
            workers,
        })
    }

    #[must_use]
    pub const fn shape(&self) -> &OlmoeShape {
        &self.shape
    }

    /// A sequence at position zero.
    #[must_use]
    pub fn session(&self) -> OlmoeSession {
        OlmoeSession {
            position: 0,
            keys: vec![Vec::new(); self.shape.layers],
            values: vec![Vec::new(); self.shape.layers],
        }
    }

    /// **ADR-0066 test 1's oracle side**: the route layer `layer`'s router gives an injected hidden
    /// row (the row after `ffn_norm`, as a backend writes it into its working buffer).
    pub fn route_injected(&self, layer: usize, normed: &[f32]) -> Result<ExpertRoute, OlmoeError> {
        let weights = self
            .layers
            .get(layer)
            .ok_or(OlmoeError::InconsistentShape("no such layer"))?;
        if normed.len() != self.shape.hidden {
            return Err(OlmoeError::InconsistentShape(
                "an injected row of another width",
            ));
        }
        route(
            &self.shape.router,
            &router_logits(&self.shape.router, &weights.router, normed),
        )
    }

    /// **The routed feed-forward of `count` rows** (ADR-0066 §1.2-1.3). The rows' `(row, slot)`
    /// pairs are grouped by expert so that a plane is decoded once a call, as a GPU groups them; an
    /// expert no row chose costs nothing. Each row's terms are combined in ascending expert index.
    fn routed(&self, layer: &Layer, normed: &[f32], count: usize) -> Result<Vec<f32>, OlmoeError> {
        let hidden = self.shape.hidden;
        let width = self.shape.expert_width;
        let spec = &self.shape.router;
        let routes = (0..count)
            .map(|row| {
                let row = &normed[row * hidden..(row + 1) * hidden];
                route(spec, &router_logits(spec, &layer.router, row))
            })
            .collect::<Result<Vec<ExpertRoute>, _>>()?;
        let mut members: Vec<Vec<(usize, usize)>> = vec![Vec::new(); spec.expert_count];
        for (row, route) in routes.iter().enumerate() {
            for (slot, &expert) in route.experts.iter().enumerate() {
                members[expert].push((row, slot));
            }
        }
        let active: Vec<usize> = (0..spec.expert_count)
            .filter(|&expert| !members[expert].is_empty())
            .collect();
        let decoder = self.decoder.as_ref();
        let outputs = parallel(self.workers, active.len(), |index| {
            let expert = active[index];
            let gate = layer.gate.rows_of(decoder, expert * width, width)?;
            let up = layer.up.rows_of(decoder, expert * width, width)?;
            let down = layer.down.rows_of(decoder, expert * hidden, hidden)?;
            Ok::<_, OlmoeError>(
                members[expert]
                    .iter()
                    .map(|&(row, slot)| {
                        let h = &normed[row * hidden..(row + 1) * hidden];
                        let activated: Vec<f32> = gate
                            .chunks_exact(hidden)
                            .zip(up.chunks_exact(hidden))
                            .map(|(gate, up)| gated_silu(dot(gate, h), dot(up, h)))
                            .collect();
                        let output: Vec<f32> = down
                            .chunks_exact(width)
                            .map(|down| dot(down, &activated))
                            .collect();
                        (row, slot, output)
                    })
                    .collect::<Vec<_>>(),
            )
        })?;
        let mut table: Vec<Vec<Vec<f32>>> = routes
            .iter()
            .map(|route| vec![Vec::new(); route.experts.len()])
            .collect();
        for produced in outputs {
            for (row, slot, output) in produced? {
                table[row][slot] = output;
            }
        }
        let mut ffn = Vec::with_capacity(count * hidden);
        for (route, outputs) in routes.iter().zip(&table) {
            let terms: Vec<(usize, f32, &[f32])> = route
                .experts
                .iter()
                .zip(&route.weights)
                .zip(outputs)
                .map(|((&expert, &weight), output)| (expert, weight, output.as_slice()))
                .collect();
            ffn.extend(combine(hidden, &terms)?);
        }
        Ok(ffn)
    }
}

/// A tensor of `columns` by `rows` in one of `formats`, kept as the file stores it.
fn stored(
    model: &ReferenceGguf,
    name: &str,
    columns: usize,
    rows: usize,
    formats: &[ReferenceQuantization],
) -> Result<Matrix, OlmoeError> {
    let tensor = model.tensor(name)?;
    expect_shape(tensor, columns, rows)?;
    if !formats.contains(&tensor.quantization) {
        return Err(OlmoeError::UnexpectedTensorFormat {
            tensor: name.to_owned(),
            format: tensor.quantization,
        });
    }
    let bytes = model.read_rows(tensor, 0, rows)?;
    let storage = if tensor.quantization == ReferenceQuantization::F32 {
        Storage::Values(
            bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|word| f32::from_le_bytes(*word))
                .collect(),
        )
    } else {
        Storage::Stored {
            format: tensor.quantization,
            bytes,
        }
    };
    Ok(Matrix {
        rows,
        columns,
        storage,
    })
}

/// An `f32` vector of `width` values.
fn vector(model: &ReferenceGguf, name: &str, width: usize) -> Result<Vec<f32>, OlmoeError> {
    Ok(stored(model, name, width, 1, &[ReferenceQuantization::F32])?.into_values())
}

/// Refuses a tensor whose container shape is not `columns` by `rows` (an expert tensor's rows are
/// its planes' rows end to end, so `[in, out, experts]` is `in` by `out · experts`).
fn expect_shape(tensor: &ReferenceTensor, columns: usize, rows: usize) -> Result<(), OlmoeError> {
    if tensor.columns()? != columns || tensor.rows()? != rows {
        return Err(OlmoeError::TensorShape {
            tensor: tensor.name.clone(),
            expected: (columns, rows),
            actual: (tensor.columns()?, tensor.rows()?),
        });
    }
    Ok(())
}

impl OlmoeSession {
    /// Positions the session holds.
    #[must_use]
    pub const fn position(&self) -> usize {
        self.position
    }

    /// **Feeds `tokens` at the session's next positions** and answers the logits of every one of
    /// them `rows` names (counted within this call), then of the last, which is always answered.
    pub fn feed_rows(
        &mut self,
        model: &OlmoeModel,
        tokens: &[u32],
        rows: &[usize],
    ) -> Result<Vec<Vec<f32>>, OlmoeError> {
        let shape = &model.shape;
        let hidden = shape.hidden;
        let count = tokens.len();
        if count == 0 || self.position + count > shape.context {
            return Err(OlmoeError::InvalidInputLength(self.position + count));
        }
        let decoder = model.decoder.as_ref();
        let mut x = Vec::with_capacity(count * hidden);
        for &token in tokens {
            let row = usize::try_from(token)
                .ok()
                .filter(|row| *row < shape.vocabulary)
                .ok_or(OlmoeError::TokenOutsideVocabulary(token))?;
            x.extend_from_slice(&model.embedding.rows_of(decoder, row, 1)?);
        }
        let workers = model.workers;
        let first = self.position;
        for ((layer, keys), values) in model
            .layers
            .iter()
            .zip(&mut self.keys)
            .zip(&mut self.values)
        {
            let normed: Vec<f32> = x
                .chunks_exact(hidden)
                .flat_map(|row| rms_norm(row, &layer.attn_norm, shape.epsilon))
                .collect();
            let mut q = project(workers, layer.query.values(), hidden, &normed, count)?;
            let mut k = project(workers, layer.key.values(), hidden, &normed, count)?;
            let v = project(workers, layer.value.values(), hidden, &normed, count)?;
            for (token, (q, k)) in q
                .chunks_exact_mut(hidden)
                .zip(k.chunks_exact_mut(hidden))
                .enumerate()
            {
                let position = first + token;
                let normed_q = rms_norm(q, &layer.q_norm, shape.epsilon);
                let normed_k = rms_norm(k, &layer.k_norm, shape.epsilon);
                q.copy_from_slice(&normed_q);
                k.copy_from_slice(&normed_k);
                for head in q.chunks_exact_mut(shape.head_dim) {
                    rotate_half(head, position, shape.rope_base);
                }
                for head in k.chunks_exact_mut(shape.head_dim) {
                    rotate_half(head, position, shape.rope_base);
                }
            }
            keys.extend_from_slice(&k);
            values.extend_from_slice(&v);
            let attended = attention(shape, workers, &q, keys, values, first, count)?;
            let projected = project(workers, layer.output.values(), hidden, &attended, count)?;
            for (value, add) in x.iter_mut().zip(&projected) {
                *value += add;
            }
            let normed: Vec<f32> = x
                .chunks_exact(hidden)
                .flat_map(|row| rms_norm(row, &layer.ffn_norm, shape.epsilon))
                .collect();
            let ffn = model.routed(layer, &normed, count)?;
            for (value, add) in x.iter_mut().zip(&ffn) {
                *value += add;
            }
        }
        self.position += count;
        let mut answers = Vec::new();
        for row in rows
            .iter()
            .copied()
            .filter(|row| *row + 1 < count)
            .chain([count - 1])
        {
            let last = rms_norm(
                &x[row * hidden..(row + 1) * hidden],
                &model.output_norm,
                shape.epsilon,
            );
            let logits = project(workers, model.head.values(), shape.vocabulary, &last, 1)?;
            if logits.iter().any(|value| !value.is_finite()) {
                return Err(OlmoeError::NonFiniteLogits);
            }
            answers.push(logits);
        }
        Ok(answers)
    }

    /// [`Self::feed_rows`] answering the last token's logits only.
    pub fn feed(&mut self, model: &OlmoeModel, tokens: &[u32]) -> Result<Vec<f32>, OlmoeError> {
        self.feed_rows(model, tokens, &[])?
            .pop()
            .ok_or(OlmoeError::InvalidInputLength(0))
    }
}

/// Causal multi-head attention of `count` new rows from `first` over the cache (which already holds
/// them): per head, scores `dot(q, k) · (1 / sqrt(d))`, `exp(score − peak)` rounded to `f32`, the
/// total and the weighted values summed in ascending position, `sum / total`.
fn attention(
    shape: &OlmoeShape,
    workers: usize,
    queries: &[f32],
    keys: &[f32],
    values: &[f32],
    first: usize,
    count: usize,
) -> Result<Vec<f32>, OlmoeError> {
    let (hidden, width) = (shape.hidden, shape.head_dim);
    let scale = (width as f32).sqrt().recip();
    let heads = parallel(workers, count * shape.heads, |task| {
        let (token, head) = (task / shape.heads, task % shape.heads);
        let offset = head * width;
        let query = &queries[token * hidden + offset..token * hidden + offset + width];
        let context = first + token + 1;
        let scores: Vec<f32> = (0..context)
            .map(|position| {
                let at = position * hidden + offset;
                dot(query, &keys[at..at + width]) * scale
            })
            .collect();
        let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f32> = scores.iter().map(|score| exp_f32(score - peak)).collect();
        let total = weights.iter().fold(0.0_f32, |sum, weight| sum + weight);
        let mut sum = vec![0.0_f32; width];
        for (position, weight) in weights.iter().enumerate() {
            let at = position * hidden + offset;
            for (slot, value) in sum.iter_mut().zip(&values[at..at + width]) {
                let term = weight * value;
                *slot += term;
            }
        }
        sum.iter().map(|value| value / total).collect::<Vec<f32>>()
    })?;
    let mut out = vec![0.0_f32; count * hidden];
    for (task, head) in heads.iter().enumerate() {
        let (token, index) = (task / shape.heads, task % shape.heads);
        out[token * hidden + index * width..token * hidden + (index + 1) * width]
            .copy_from_slice(head);
    }
    Ok(out)
}

#[derive(Debug)]
pub enum OlmoeError {
    Gguf(ReferenceGgufError),
    Reference(ReferenceError),
    MissingMetadata(&'static str),
    UnsupportedMetadata(&'static str),
    UnexpectedArchitecture(String),
    InconsistentShape(&'static str),
    UnexpectedTensorFormat {
        tensor: String,
        format: ReferenceQuantization,
    },
    TensorShape {
        tensor: String,
        expected: (usize, usize),
        actual: (usize, usize),
    },
    TopKOutOfRange {
        top_k: usize,
        expert_count: usize,
    },
    RouterRecord(&'static str),
    LogitCount {
        expected: usize,
        actual: usize,
    },
    DuplicateExpert(usize),
    ExpertOutputWidth {
        expected: usize,
        actual: usize,
    },
    InvalidInputLength(usize),
    TokenOutsideVocabulary(u32),
    NonFiniteLogits,
    WorkerPanicked,
}

impl fmt::Display for OlmoeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gguf(error) => write!(formatter, "{error}"),
            Self::Reference(error) => write!(formatter, "{error:?}"),
            Self::MissingMetadata(key) => write!(formatter, "the file declares no `{key}`"),
            Self::UnsupportedMetadata(key) => write!(
                formatter,
                "the file declares `{key}`, which this oracle does not compute"
            ),
            Self::UnexpectedArchitecture(name) => write!(
                formatter,
                "the file is `{name}`, not `{OLMOE_ARCHITECTURE}`"
            ),
            Self::InconsistentShape(why) => write!(formatter, "inconsistent shape: {why}"),
            Self::UnexpectedTensorFormat { tensor, format } => write!(
                formatter,
                "`{tensor}` is stored as {format:?}, which this oracle does not read there"
            ),
            Self::TensorShape {
                tensor,
                expected,
                actual,
            } => write!(
                formatter,
                "`{tensor}` is {actual:?} (columns, rows), not {expected:?}"
            ),
            Self::TopKOutOfRange {
                top_k,
                expert_count,
            } => write!(
                formatter,
                "top_k {top_k} is not in 1..={expert_count} (the expert count)"
            ),
            Self::RouterRecord(why) => write!(formatter, "router record refused: {why}"),
            Self::LogitCount { expected, actual } => {
                write!(formatter, "{actual} router logits, not {expected}")
            }
            Self::DuplicateExpert(expert) => {
                write!(formatter, "expert {expert} contributes twice to one row")
            }
            Self::ExpertOutputWidth { expected, actual } => {
                write!(
                    formatter,
                    "an expert output of {actual} values, not {expected}"
                )
            }
            Self::InvalidInputLength(count) => {
                write!(
                    formatter,
                    "{count} positions are outside the model's context"
                )
            }
            Self::TokenOutsideVocabulary(token) => {
                write!(formatter, "token {token} is outside the vocabulary")
            }
            Self::NonFiniteLogits => formatter.write_str("a logit is not finite"),
            Self::WorkerPanicked => formatter.write_str("a worker thread panicked"),
        }
    }
}

impl std::error::Error for OlmoeError {}

impl From<ReferenceGgufError> for OlmoeError {
    fn from(error: ReferenceGgufError) -> Self {
        Self::Gguf(error)
    }
}

impl From<ReferenceError> for OlmoeError {
    fn from(error: ReferenceError) -> Self {
        Self::Reference(error)
    }
}

#[cfg(test)]
#[path = "olmoe_tests.rs"]
mod tests;
