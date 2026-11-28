// =============================================================================
// File: dspine.rs
// Description: The CPU f32 reference of the DSpine drafter (TF-P02-104 S1): from the target's
//              captured residual features, its embedding and its head, the drafter's context, its
//              block forward with a code bridge after every layer, and its 15 proposals a round by
//              the serial last-write refinement over each row's sixteen candidates.
// Example: let drafter = DSpineReferenceDrafter::load(directory, PlaneFormats::EXACT)?;
//          let mut context = drafter.context(); drafter.append(&mut context, &features, rows)?;
//          let draft = drafter.draft(&context, anchor, &vocabulary)?;
// =============================================================================

//! **The arithmetic is the one the design note writes down** (`evidence/TF-P02-104/
//! amd-dspine-drafter-design-20261108.md`, section 3), which cites the publisher's code
//! (`github.com/Tencent/DSpine` at `0cc92d857a8f`) line by line; each step below names its line.
//! This module is the definition every engine is compared with, and an acceptance oracle on
//! captured target features: it shares no code with a backend, `tenta-model-formats` or
//! `tenta-serving` (ADR-0002), and reads the published file through this crate's own reader.
//!
//! **Numbers.** Weights are the stored BF16 values widened exactly (or, for a measured quantized
//! configuration, those values rounded through the named format and back, [`PlaneFormat`]);
//! activations are `f32`; every dot product sums `f32` products in eight lanes, added in `f64`;
//! norms, softmax and rotary angles are `f64`. The publisher's runtime rounds activations to BF16
//! between its operations; this reference does not (it is the `f32` definition both the published
//! runtime and an engine approximate).
//!
//! - **Context** (`dspine_mlx/dspine_mlx/model.py:93-115,217,247`): a position's features are the
//!   target's residuals after `target_layer_ids`, side by side; `c = rms_norm(fc · f) · hidden_norm`;
//!   each layer's key `rope(k_norm(k_proj c))` and value `v_proj c` at the position.
//! - **Block** (`generate.py:128-139`, `model.py:57-60,211,222-223`): the anchor then mask tokens,
//!   embedded by the target, at positions `P .. P + block`, `P` the context's length.
//! - **Layer** (`model.py:43-91,130-136`; `sglang_dspine/layers/attention.py:107-193`): Qwen 3
//!   attention with query and key norms, causal over `[context ; block]` and within a one-sided
//!   window (a query at `p` sees keys at `p - window + 1 ..= p`), then the SwiGLU MLP.
//! - **Bridge** after each layer `selected_prefix_feature_layers` names
//!   (`sglang_dspine/kernels/dspine.py:11-108`, `models/dspine.py:279-352,483-504`,
//!   `dspine_mlx/dspine_mlx/bridge.py:104-163`): `rms = sqrt(max(mean(u²), FLT_MIN))`,
//!   `n = u / (rms + eps)`, `p = R_l n`, code `z = √C · p / (‖p‖ + eps)` (the anchor row
//!   `√C · codebook[anchor]`), `[q; s; v] = [G_q; G_p; A] z`, message `m_t = σ(q_t + s_{t-1} + b) ⊙
//!   v_{t-1}` (zero on row 0), `u' = u + rms · W_l m`, then the next norm.
//! - **Head** (`kernels/dspine.py:165-207,210-283,286-320,323-347`; `propose.py:19-58,102-111,
//!   191-216`): each proposal row's `top_k` largest target logits, ascending by id; for row `t` and
//!   the chosen predecessor token `s` (the anchor for row 1) the score of candidate `c` is
//!   `E[c] · (w_norm ⊙ (raw_t + rms_t · W_last (σ(q_t + G_p e_s + b) ⊙ A e_s)))`, `e_s = √C ·
//!   codebook[s]`, `raw_t`, `rms_t`, `q_t` the last write's pre-write state; the largest wins, a tie
//!   to the lowest id. This is `base[c] + rms_t · (M · TG[c])` of the publisher's tables written
//!   without them.

use std::fmt;
use std::path::Path;

use crate::gguf::{ReferenceGguf, ReferenceQuantization};
use crate::safetensors::{Json, ReferenceSafetensors, StoredType};

/// Why the reference refused.
#[derive(Debug)]
pub enum DSpineError {
    /// The configuration is not the drafter this reference computes.
    Config(String),
    /// A tensor is missing, of another shape, or not what the drafter needs.
    Tensor(String),
    /// A call's arguments do not fit the drafter (lengths, tokens, positions).
    Input(String),
}

impl fmt::Display for DSpineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(reason) => write!(formatter, "DSpine reference config: {reason}"),
            Self::Tensor(reason) => write!(formatter, "DSpine reference tensor: {reason}"),
            Self::Input(reason) => write!(formatter, "DSpine reference input: {reason}"),
        }
    }
}

impl std::error::Error for DSpineError {}

fn input(reason: impl Into<String>) -> DSpineError {
    DSpineError::Input(reason.into())
}

/// **The drafter's shape**, read from its `config.json`.
#[derive(Clone, Debug, PartialEq)]
pub struct DSpineReferenceShape {
    pub hidden: usize,
    pub intermediate: usize,
    pub layers: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    pub window: usize,
    pub code: usize,
    pub rank: usize,
    pub top_k: usize,
    pub vocabulary: usize,
    pub mask_token: u32,
    pub target_layers: Vec<usize>,
    /// Zero-based drafter layers a bridge write follows; the last layer is among them.
    pub bridge_layers: Vec<usize>,
    pub rope_base: f64,
    pub norm_epsilon: f64,
    pub bridge_epsilon: f64,
}

impl DSpineReferenceShape {
    fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }

    fn query_width(&self) -> usize {
        self.heads * self.head_dim
    }

    /// The width of one position's features: every target layer's residual.
    #[must_use]
    pub fn feature_width(&self) -> usize {
        self.target_layers.len() * self.hidden
    }

    fn read(config: &Json) -> Result<Self, DSpineError> {
        let refuse = |reason: &str| DSpineError::Config(reason.to_owned());
        let number = |owner: &Json, key: &'static str| {
            owner
                .get(key)
                .and_then(Json::as_usize)
                .ok_or_else(|| DSpineError::Config(format!("{key} is missing")))
        };
        let real = |owner: &Json, key: &'static str| {
            owner
                .get(key)
                .and_then(Json::as_f64)
                .ok_or_else(|| DSpineError::Config(format!("{key} is missing")))
        };
        let flag = |owner: &Json, key: &'static str| owner.get(key).and_then(Json::as_bool);
        let draft = config
            .get("dflash_config")
            .ok_or_else(|| refuse("dflash_config is missing"))?;
        let bridge = draft
            .get("selected_prefix_code_bridge")
            .ok_or_else(|| refuse("not a DSpine drafter: no selected_prefix_code_bridge"))?;
        if flag(config, "is_causal") != Some(true)
            || flag(draft, "draft_block_causal") != Some(true)
            || flag(draft, "selected_prefix_terminal") != Some(false)
            || flag(draft, "selected_prefix_feature_writes") != Some(true)
            || draft
                .get("selected_prefix_feature_write_mode")
                .and_then(Json::as_text)
                != Some("independent")
        {
            return Err(refuse(
                "only a causal, terminal-disabled, independent-write DSpine drafter is computed",
            ));
        }
        let layers = number(config, "num_hidden_layers")?;
        let list = |owner: &Json, key: &'static str| -> Result<Vec<usize>, DSpineError> {
            match owner.get(key) {
                Some(Json::Array(items)) => items
                    .iter()
                    .map(|item| {
                        item.as_usize()
                            .ok_or_else(|| DSpineError::Config(format!("{key} holds a non-index")))
                    })
                    .collect(),
                _ => Err(DSpineError::Config(format!("{key} is not an array"))),
            }
        };
        let bridge_layers: Vec<usize> = list(draft, "selected_prefix_feature_layers")?
            .into_iter()
            .map(|layer| layer.checked_sub(1).filter(|layer| *layer < layers))
            .collect::<Option<_>>()
            .ok_or_else(|| {
                refuse("selected_prefix_feature_layers names a layer the draft lacks")
            })?;
        if bridge_layers.last() != Some(&(layers - 1))
            || !bridge_layers.windows(2).all(|pair| pair[0] < pair[1])
        {
            return Err(refuse(
                "the bridge writes must increase and end with the last layer",
            ));
        }
        let top_k = config
            .get("code_bridge_second_pass")
            .map(|second| number(second, "head_topk"))
            .transpose()?
            .or(draft
                .get("selected_prefix_last_write_refine")
                .map(|refine| number(refine, "head_topk"))
                .transpose()?)
            .ok_or_else(|| refuse("no refinement width"))?;
        let rope = config
            .get("rope_parameters")
            .ok_or_else(|| refuse("rope_parameters is missing"))?;
        let shape = Self {
            hidden: number(config, "hidden_size")?,
            intermediate: number(config, "intermediate_size")?,
            layers,
            heads: number(config, "num_attention_heads")?,
            kv_heads: number(config, "num_key_value_heads")?,
            head_dim: number(config, "head_dim")?,
            block: number(config, "block_size")?,
            window: number(config, "sliding_window")?,
            code: number(bridge, "code_size")?,
            rank: number(bridge, "rank")?,
            top_k,
            vocabulary: number(config, "vocab_size")?,
            mask_token: u32::try_from(number(draft, "mask_token_id")?)
                .map_err(|_| refuse("mask_token_id is past u32"))?,
            target_layers: list(draft, "target_layer_ids")?,
            bridge_layers,
            rope_base: real(rope, "rope_theta")?,
            norm_epsilon: real(config, "rms_norm_eps")?,
            bridge_epsilon: real(bridge, "eps")?,
        };
        if shape.heads == 0
            || shape.kv_heads == 0
            || !shape.heads.is_multiple_of(shape.kv_heads)
            || !shape.head_dim.is_multiple_of(2)
            || shape.block < 2
            || shape.window < 2
            || shape.top_k == 0
            || shape.top_k > shape.vocabulary
            || shape.target_layers.is_empty()
        {
            return Err(refuse("a shape this reference does not compute"));
        }
        Ok(shape)
    }
}

/// **What a class of matrices is computed with**: the published values, or those values rounded
/// through a quantized format and back (a load-time quantization the design note measures).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PlaneFormat {
    /// The stored BF16 values, widened exactly.
    Exact,
    /// ggml `Q8_0`: blocks of 32 along a row, a half-precision scale `max|x| / 127`
    /// ([`crate::q8::round_trip_q8_0`]).
    Q8_0,
    /// FP8 E4M3 (OCP "fn") codes under one scale `max|x| / 448` a 128 × 128 block, the scale kept
    /// in BF16 (the DFlash 2 export's form).
    Fp8E4m3Block128,
    /// OCP MXFP4 weights (E2M1 codes, an E8M0 scale a 32-block along a row, Quark's rounding,
    /// [`crate::mxfp4::quark_mxfp4_qdq`]); activations stay `f32`.
    Mxfp4,
    /// MXFP4 weights and the product's input rounded through MXFP4 too, a 32-block at a time (the
    /// target's W4A4 product).
    Mxfp4W4a4,
}

/// **The format of every class of the drafter's matrices** (the design note's section 6.1): the
/// context projection, the attention projections, the MLP, and the bridge's reads, writes and gates.
/// The codebook is a host table and always exact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlaneFormats {
    pub context: PlaneFormat,
    pub attention: PlaneFormat,
    pub mlp: PlaneFormat,
    pub bridge: PlaneFormat,
    /// **Every product's input rounded to half precision first** (to nearest, ties to even), as the
    /// card's products read their tiles: a diagnostic, to measure what the card's activations cost
    /// against this reference's `f32` ones. Before an MXFP4 W4A4 product's own quantization.
    pub half_inputs: bool,
}

impl PlaneFormats {
    /// Every class as published.
    pub const EXACT: Self = Self {
        context: PlaneFormat::Exact,
        attention: PlaneFormat::Exact,
        mlp: PlaneFormat::Exact,
        bridge: PlaneFormat::Exact,
        half_inputs: false,
    };
}

/// One matrix, row-major `rows × columns`, and how its product's input is treated.
#[derive(Clone, Debug)]
pub(crate) struct Matrix {
    rows: usize,
    columns: usize,
    values: Vec<f32>,
    quantized_input: bool,
    half_input: bool,
}

const DOT_LANES: usize = 8;
/// Inputs one pass over a band of weight rows serves.
const INPUT_GROUP: usize = 16;

/// `Σ a_i b_i`: `f32` products in eight lanes, the lanes added in `f64`.
fn dot(left: &[f32], right: &[f32]) -> f64 {
    let mut lanes = [0.0_f32; DOT_LANES];
    let (left_chunks, left_tail) = left.as_chunks::<DOT_LANES>();
    let (right_chunks, right_tail) = right.as_chunks::<DOT_LANES>();
    for (a, b) in left_chunks.iter().zip(right_chunks) {
        for lane in 0..DOT_LANES {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    let mut sum: f64 = lanes.iter().map(|lane| f64::from(*lane)).sum();
    for (a, b) in left_tail.iter().zip(right_tail) {
        sum += f64::from(*a) * f64::from(*b);
    }
    sum
}

/// Runs `work(first, last)` over `0..total` cut into one band a thread.
fn bands(total: usize, work: &(dyn Fn(usize, usize) + Sync)) {
    let threads = std::thread::available_parallelism()
        .map_or(1, std::num::NonZero::get)
        .min(total.max(1));
    let band = total.div_ceil(threads.max(1));
    std::thread::scope(|scope| {
        for thread in 0..threads {
            let first = thread * band;
            let last = (first + band).min(total);
            if first < last {
                scope.spawn(move || work(first, last));
            }
        }
    });
}

impl Matrix {
    fn new(rows: usize, columns: usize, values: Vec<f32>) -> Self {
        Self {
            rows,
            columns,
            values,
            quantized_input: false,
            half_input: false,
        }
    }

    /// The stored values, row-major.
    #[cfg(test)]
    fn values(&self) -> &[f32] {
        &self.values
    }

    fn row(&self, row: usize) -> &[f32] {
        &self.values[row * self.columns..(row + 1) * self.columns]
    }

    /// Rounds every value through `format` and back.
    fn quantize(mut self, format: PlaneFormat, half_input: bool) -> Result<Self, DSpineError> {
        self.half_input = half_input;
        match format {
            PlaneFormat::Exact => {}
            PlaneFormat::Q8_0 => {
                for row in self.values.chunks_mut(self.columns) {
                    crate::q8::round_trip_q8_0(row)
                        .map_err(|reason| DSpineError::Tensor(reason.to_owned()))?;
                }
            }
            PlaneFormat::Fp8E4m3Block128 => fp8_block_round_trip(&mut self),
            PlaneFormat::Mxfp4 | PlaneFormat::Mxfp4W4a4 => {
                if !self.columns.is_multiple_of(32) {
                    return Err(DSpineError::Tensor(
                        "an MXFP4 row is not a whole number of 32-blocks".into(),
                    ));
                }
                for block in self.values.chunks_mut(32) {
                    crate::mxfp4::quark_mxfp4_qdq(block);
                }
                self.quantized_input = format == PlaneFormat::Mxfp4W4a4;
            }
        }
        Ok(self)
    }

    /// **`count` products `M x_i`**, `inputs` row-major `count × columns`; answers `count × rows`.
    fn times(&self, inputs: &[f32], count: usize) -> Vec<f32> {
        assert_eq!(inputs.len(), count * self.columns);
        let rounded;
        let inputs = if self.quantized_input || self.half_input {
            let mut copy = inputs.to_vec();
            if self.half_input {
                copy.iter_mut()
                    .for_each(|x| *x = crate::q8::f16_to_f32(crate::q8::f32_to_f16(*x)));
            }
            if self.quantized_input {
                for block in copy.chunks_mut(32) {
                    crate::mxfp4::quark_mxfp4_qdq(block);
                }
            }
            rounded = copy;
            &rounded[..]
        } else {
            inputs
        };
        let rows = self.rows;
        let columns = self.columns;
        // Each band computes its own rows of every output into a buffer of its own.
        let results = std::sync::Mutex::new(Vec::new());
        bands(rows, &|first, last| {
            let mut part = vec![0.0_f32; (last - first) * count];
            // Inputs a group at a time, so a group stays in cache while the band's rows pass.
            for group in (0..count).step_by(INPUT_GROUP) {
                let group_end = (group + INPUT_GROUP).min(count);
                for row in first..last {
                    let weights = self.row(row);
                    for index in group..group_end {
                        part[(row - first) * count + index] =
                            dot(weights, &inputs[index * columns..(index + 1) * columns]) as f32;
                    }
                }
            }
            results
                .lock()
                .expect("a band's lock")
                .push((first, last, part));
        });
        let mut out = vec![0.0_f32; count * rows];
        for (first, last, part) in results.into_inner().expect("the bands' results") {
            for row in first..last {
                for index in 0..count {
                    out[index * rows + row] = part[(row - first) * count + index];
                }
            }
        }
        out
    }
}

/// The 126 positive finite E4M3 ("fn") values, ascending, by code `1 ..= 0x7e`.
fn e4m3_positive() -> Vec<f32> {
    (1_u8..=0x7e)
        .map(|code| {
            let exponent = i32::from(code >> 3);
            let mantissa = f32::from(code & 7);
            if exponent == 0 {
                mantissa / 8.0 * 2.0_f32.powi(-6)
            } else {
                (1.0 + mantissa / 8.0) * 2.0_f32.powi(exponent - 7)
            }
        })
        .collect()
}

/// `value` (finite, `|value| <= 448`) rounded to the nearest E4M3 value, a tie to the even code.
fn round_e4m3(value: f32, table: &[f32]) -> f32 {
    let magnitude = value.abs().min(448.0);
    // `table[i]` is code `i + 1`; zero is code 0.
    let above = table.partition_point(|candidate| *candidate < magnitude);
    let (low, low_code) = if above == 0 {
        (0.0, 0_usize)
    } else {
        (table[above - 1], above)
    };
    // The next code up, `low_code + 1`; past the largest, the largest again.
    let high = table.get(above).copied().unwrap_or(low);
    let rounded = if magnitude - low < high - magnitude {
        low
    } else if magnitude - low > high - magnitude {
        high
    } else if low_code % 2 == 0 {
        low
    } else {
        high
    };
    rounded.copysign(value)
}

/// FP8 E4M3 under a `max|x| / 448` scale a 128 × 128 block, the scale rounded to BF16.
fn fp8_block_round_trip(matrix: &mut Matrix) {
    let table = e4m3_positive();
    let (rows, columns) = (matrix.rows, matrix.columns);
    for block_row in (0..rows).step_by(128) {
        for block_column in (0..columns).step_by(128) {
            let row_end = (block_row + 128).min(rows);
            let column_end = (block_column + 128).min(columns);
            let mut largest = 0.0_f32;
            for row in block_row..row_end {
                for column in block_column..column_end {
                    largest = largest.max(matrix.values[row * columns + column].abs());
                }
            }
            let scale = bf16_round(largest / 448.0);
            if scale == 0.0 {
                continue;
            }
            for row in block_row..row_end {
                for column in block_column..column_end {
                    let value = &mut matrix.values[row * columns + column];
                    *value = round_e4m3(*value / scale, &table) * scale;
                }
            }
        }
    }
}

/// `value` rounded to the nearest BF16, a tie to even.
fn bf16_round(value: f32) -> f32 {
    let bits = value.to_bits();
    let rounding = 0x7fff + ((bits >> 16) & 1);
    f32::from_bits((bits.wrapping_add(rounding)) & 0xffff_0000)
}

/// A reader of a named tensor of a given shape, widened to `f32`.
type TensorReader<'a> = dyn Fn(&str, &[usize]) -> Result<Vec<f32>, DSpineError> + 'a;

/// One drafter layer.
#[derive(Clone, Debug)]
struct Layer {
    input_norm: Vec<f32>,
    post_norm: Vec<f32>,
    query: Matrix,
    key: Matrix,
    value: Matrix,
    output: Matrix,
    query_norm: Vec<f32>,
    key_norm: Vec<f32>,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    /// The bridge write after this layer: its read (`code × hidden`) and write (`hidden × rank`).
    bridge: Option<(Matrix, Matrix)>,
}

/// **The DSpine drafter**: its shape and weights, each class in the format it was loaded with.
#[derive(Clone, Debug)]
pub struct DSpineReferenceDrafter {
    shape: DSpineReferenceShape,
    formats: PlaneFormats,
    context: Matrix,
    context_norm: Vec<f32>,
    output_norm: Vec<f32>,
    layers: Vec<Layer>,
    /// `vocabulary × code`, the stored unit-length codes.
    codebook: Matrix,
    /// `[G_q; G_p; A]`, `3 rank × code`, and `G_q`'s bias.
    packed: Matrix,
    gate_bias: Vec<f32>,
}

/// **The target's side the drafter borrows**: its token embedding and its vocabulary head, both
/// `vocabulary × hidden`.
#[derive(Clone, Debug)]
pub struct TargetVocabulary {
    embedding: Matrix,
    head: Matrix,
}

impl TargetVocabulary {
    /// From explicit tables (tests).
    pub fn new(
        vocabulary: usize,
        hidden: usize,
        embedding: Vec<f32>,
        head: Vec<f32>,
    ) -> Result<Self, DSpineError> {
        if embedding.len() != vocabulary * hidden || head.len() != vocabulary * hidden {
            return Err(input("the tables are not vocabulary × hidden"));
        }
        Ok(Self {
            embedding: Matrix::new(vocabulary, hidden, embedding),
            head: Matrix::new(vocabulary, hidden, head),
        })
    }

    /// **The target file's `token_embd.weight` and `output.weight`**, decoded exactly (F32, F16,
    /// BF16, `Q8_0` or MXFP4 rows).
    pub fn from_gguf(model: &ReferenceGguf) -> Result<Self, DSpineError> {
        let table = |name: &str| -> Result<Matrix, DSpineError> {
            let tensor = model
                .tensor(name)
                .map_err(|error| DSpineError::Tensor(error.to_string()))?;
            let columns = tensor
                .columns()
                .map_err(|error| DSpineError::Tensor(error.to_string()))?;
            let rows = tensor
                .rows()
                .map_err(|error| DSpineError::Tensor(error.to_string()))?;
            let quantization: ReferenceQuantization = tensor.quantization;
            let mut values = vec![0.0_f32; rows * columns];
            const CHUNK: usize = 4096;
            for first in (0..rows).step_by(CHUNK) {
                let count = CHUNK.min(rows - first);
                let bytes = model
                    .read_rows(tensor, first, count)
                    .map_err(|error| DSpineError::Tensor(error.to_string()))?;
                let row_bytes = bytes.len() / count;
                for (offset, source) in bytes.chunks_exact(row_bytes).enumerate() {
                    let at = (first + offset) * columns;
                    quantization
                        .decode_row(source, &mut values[at..at + columns])
                        .map_err(|error| DSpineError::Tensor(error.to_string()))?;
                }
            }
            Ok(Matrix::new(rows, columns, values))
        };
        let embedding = table("token_embd.weight")?;
        let head = table("output.weight")?;
        if (embedding.rows, embedding.columns) != (head.rows, head.columns) {
            return Err(DSpineError::Tensor(
                "the embedding and the head differ in shape".into(),
            ));
        }
        Ok(Self { embedding, head })
    }

    fn check(&self, shape: &DSpineReferenceShape) -> Result<(), DSpineError> {
        if self.head.rows != shape.vocabulary || self.head.columns != shape.hidden {
            return Err(input(format!(
                "the target's head is {} × {}; the drafter needs {} × {}",
                self.head.rows, self.head.columns, shape.vocabulary, shape.hidden
            )));
        }
        Ok(())
    }
}

/// **A seat's drafter context**: each layer's context keys (normed and turned) and values, one row
/// a position from zero.
#[derive(Clone, Debug, Default)]
pub struct DSpineContext {
    positions: usize,
    keys: Vec<Vec<f32>>,
    values: Vec<Vec<f32>>,
}

impl DSpineContext {
    /// Positions the context holds.
    #[must_use]
    pub const fn positions(&self) -> usize {
        self.positions
    }
}

/// The last bridge write's pre-write state of a block (`dspine.py:320-321,498-503`): each row's
/// residual, its `rms` and its receiver query `q`.
#[derive(Clone, Debug, PartialEq)]
pub struct LastWrite {
    pub raw: Vec<f32>,
    pub rms: Vec<f64>,
    pub query: Vec<f32>,
}

/// **One draft**: the proposals, and what produced them.
#[derive(Clone, Debug, PartialEq)]
pub struct DSpineDraft {
    /// `block - 1` tokens: what the drafter proposes after the anchor.
    pub proposals: Vec<u32>,
    /// Each proposal row's candidates, ascending by id.
    pub candidates: Vec<Vec<u32>>,
    /// Each proposal row's refined scores of its candidates given the chosen predecessor.
    pub scores: Vec<Vec<f64>>,
    /// The output norm's rows of the whole block (`block × hidden`).
    pub normed: Vec<f32>,
    pub last_write: LastWrite,
}

fn sigmoid(value: f64) -> f64 {
    1.0 / (1.0 + (-value).exp())
}

/// **The bridge's read normalization of one row** (`dspine.py:11-108`): `rms = sqrt(max(mean(u²),
/// FLT_MIN))` in `f64` and `n = u / (rms + eps)`. Answers `rms` and `n`.
#[must_use]
pub fn bridge_read(row: &[f32], epsilon: f64) -> (f64, Vec<f32>) {
    let mean = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / row.len() as f64;
    let rms = mean.max(f64::from(f32::MIN_POSITIVE)).sqrt();
    let normalized = row
        .iter()
        .map(|x| (f64::from(*x) / (rms + epsilon)) as f32)
        .collect();
    (rms, normalized)
}

/// **The bridge's code of one projected row** `p`: `z = √C · p / (‖p‖ + eps)`, `C` the row's width.
#[must_use]
pub fn bridge_code(row: &[f32], epsilon: f64) -> Vec<f32> {
    let scale = (row.len() as f64).sqrt();
    let norm = row
        .iter()
        .map(|x| f64::from(*x).powi(2))
        .sum::<f64>()
        .sqrt();
    row.iter()
        .map(|x| (scale * f64::from(*x) / (norm + epsilon)) as f32)
        .collect()
}

/// **The bridge's message over a block's packed rows** (`block × 3 rank`, each `[q; s; v]`): row `t`
/// takes `σ(q_t + s_{t-1} + b) ⊙ v_{t-1}`, row 0 zero. Answers `block × rank`.
#[must_use]
pub fn bridge_message(packed: &[f32], gate_bias: &[f32], rank: usize, block: usize) -> Vec<f32> {
    let mut message = vec![0.0_f32; block * rank];
    for row in 1..block {
        let receiver = &packed[row * 3 * rank..row * 3 * rank + rank];
        let sender = &packed[(row - 1) * 3 * rank + rank..(row - 1) * 3 * rank + 2 * rank];
        let value = &packed[(row - 1) * 3 * rank + 2 * rank..row * 3 * rank];
        for index in 0..rank {
            let gate = sigmoid(
                f64::from(receiver[index]) + f64::from(sender[index]) + f64::from(gate_bias[index]),
            );
            message[row * rank + index] = (gate * f64::from(value[index])) as f32;
        }
    }
    message
}

/// **The bridge write's addition over a block** (`block × width` rows): `u' = raw + rms · delta`
/// in `f64` for every row but row 0, which stays `raw`.
#[must_use]
pub fn bridge_finish(raw: &[f32], delta: &[f32], rms: &[f64], width: usize) -> Vec<f32> {
    let mut residual = raw.to_vec();
    for (row, scale) in rms.iter().enumerate().skip(1) {
        for index in 0..width {
            let at = row * width + index;
            residual[at] = (f64::from(raw[at]) + scale * f64::from(delta[at])) as f32;
        }
    }
    residual
}

/// **Where a block's attention looks**: the heads, the window and the block's rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockAttention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub block: usize,
    /// A query at `p` sees the keys at `p - window + 1 ..= p`.
    pub window: usize,
}

/// **One layer's attention of a block at `first`**: every block row's queries (`block × heads ×
/// head_dim`, normed and turned) over the context's keys and values (`first × kv_heads × head_dim`,
/// one row a position from zero) and the block's own (`block × kv_heads × head_dim`), causal and
/// within the window; the softmax and the weighted sum in `f64`, scale `1 / sqrt(head_dim)`.
#[must_use]
pub fn block_attention(
    geometry: BlockAttention,
    (context_keys, context_values): (&[f32], &[f32]),
    first: usize,
    queries: &[f32],
    (keys, values): (&[f32], &[f32]),
) -> Vec<f32> {
    let BlockAttention {
        heads,
        kv_heads,
        head_dim: hd,
        block,
        window,
    } = geometry;
    let (kv, group, width) = (kv_heads * hd, heads / kv_heads, heads * hd);
    let scale = 1.0 / (hd as f64).sqrt();
    let mut out = vec![0.0_f32; block * width];
    for row in 0..block {
        let position = first + row;
        let oldest = (position + 1).saturating_sub(window);
        for head in 0..heads {
            let kv_head = head / group;
            let query = &queries[row * width + head * hd..][..hd];
            let mut scores = Vec::new();
            let mut sources: Vec<&[f32]> = Vec::new();
            for key_position in oldest..first {
                let at = key_position * kv + kv_head * hd;
                scores.push(dot(query, &context_keys[at..at + hd]) * scale);
                sources.push(&context_values[at..at + hd]);
            }
            for key_row in 0..=row {
                if first + key_row < oldest {
                    continue;
                }
                let at = key_row * kv + kv_head * hd;
                scores.push(dot(query, &keys[at..at + hd]) * scale);
                sources.push(&values[at..at + hd]);
            }
            let largest = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|score| (score - largest).exp()).collect();
            let total: f64 = weights.iter().sum();
            let target = &mut out[row * width + head * hd..][..hd];
            for (index, slot) in target.iter_mut().enumerate() {
                let sum: f64 = weights
                    .iter()
                    .zip(&sources)
                    .map(|(weight, source)| weight * f64::from(source[index]))
                    .sum();
                *slot = (sum / total) as f32;
            }
        }
    }
    out
}

fn silu(value: f64) -> f64 {
    value * sigmoid(value)
}

/// `x / sqrt(mean(x²) + eps) · w` of every row, in `f64`.
fn rms_norm_rows(rows: &[f32], width: usize, weight: &[f32], epsilon: f64) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows.len()];
    for (row, target) in rows.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
        let mean = row.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>() / width as f64;
        let inverse = 1.0 / (mean + epsilon).sqrt();
        for ((slot, x), w) in target.iter_mut().zip(row).zip(weight) {
            *slot = (f64::from(*x) * inverse * f64::from(*w)) as f32;
        }
    }
    out
}

/// Rotate-half rotary of one head at `position` (`rope_type default`, full rotary).
fn rotate(head: &mut [f32], position: usize, base: f64) {
    let half = head.len() / 2;
    for pair in 0..half {
        let angle = position as f64 * base.powf(-2.0 * pair as f64 / head.len() as f64);
        let (sin, cos) = angle.sin_cos();
        let (first, second) = (f64::from(head[pair]), f64::from(head[pair + half]));
        head[pair] = (first * cos - second * sin) as f32;
        head[pair + half] = (second * cos + first * sin) as f32;
    }
}

impl DSpineReferenceDrafter {
    /// **Reads the published drafter in `directory`** (`config.json`, `model.safetensors`), each
    /// class of matrices in its format.
    pub fn load(directory: &Path, formats: PlaneFormats) -> Result<Self, DSpineError> {
        let file = ReferenceSafetensors::open(directory)
            .map_err(|error| DSpineError::Tensor(error.to_string()))?;
        let shape = DSpineReferenceShape::read(file.config())?;
        let read = |name: &str, dims: &[usize]| -> Result<Vec<f32>, DSpineError> {
            file.read(name, dims)
                .map_err(|error| DSpineError::Tensor(error.to_string()))
        };
        Self::assemble(shape, formats, &read, &|name| {
            let tensor = file
                .tensor(name)
                .map_err(|error| DSpineError::Tensor(error.to_string()))?;
            if tensor.stored != StoredType::I64 || !tensor.shape.is_empty() {
                return Err(DSpineError::Tensor(format!("{name} is not an I64 scalar")));
            }
            let bytes = file
                .bytes(name)
                .map_err(|error| DSpineError::Tensor(error.to_string()))?;
            let word: [u8; 8] = bytes
                .try_into()
                .map_err(|_| DSpineError::Tensor(format!("{name} is not eight bytes")))?;
            Ok(i64::from_le_bytes(word))
        })
    }

    /// Builds the drafter from a reader of `f32` tensors and one of `I64` scalars, by the
    /// published names; the terminal projection must be all zero and every version 1.
    fn assemble(
        shape: DSpineReferenceShape,
        formats: PlaneFormats,
        read: &TensorReader<'_>,
        scalar: &dyn Fn(&str) -> Result<i64, DSpineError>,
    ) -> Result<Self, DSpineError> {
        let s = &shape;
        let (d, code, rank) = (s.hidden, s.code, s.rank);
        let matrix = |name: &str, rows: usize, columns: usize, format: PlaneFormat| {
            Matrix::new(rows, columns, read(name, &[rows, columns])?)
                .quantize(format, formats.half_inputs)
        };
        for name in [
            "draft_block_causal_version",
            "last_write_refine_version",
            "selected_prefix_bridge.independent_write_version",
            "selected_prefix_bridge.terminal_disabled_version",
        ] {
            if scalar(name)? != 1 {
                return Err(DSpineError::Tensor(format!("{name} is not version 1")));
            }
        }
        let terminal = read("selected_prefix_bridge.out.weight", &[code, rank])?;
        if terminal.iter().any(|value| *value != 0.0) {
            return Err(DSpineError::Tensor(
                "selected_prefix_bridge.out.weight is not all zero".into(),
            ));
        }
        let early = read(
            "selected_prefix_bridge.early_read_weights",
            &[s.bridge_layers.len() - 1, code, d],
        )?;
        let last_read = read("selected_prefix_bridge.read_weight", &[code, d])?;
        let writes = read(
            "selected_prefix_bridge.feature_write_weights",
            &[s.layers, d, rank],
        )?;
        let mut layers = Vec::with_capacity(s.layers);
        for layer in 0..s.layers {
            let name = |part: &str| format!("layers.{layer}.{part}");
            let bridge = match s.bridge_layers.iter().position(|bridged| *bridged == layer) {
                None => None,
                Some(ordinal) => {
                    let read_values = if ordinal + 1 == s.bridge_layers.len() {
                        last_read.clone()
                    } else {
                        early[ordinal * code * d..(ordinal + 1) * code * d].to_vec()
                    };
                    Some((
                        Matrix::new(code, d, read_values)
                            .quantize(formats.bridge, formats.half_inputs)?,
                        Matrix::new(
                            d,
                            rank,
                            writes[layer * d * rank..(layer + 1) * d * rank].to_vec(),
                        )
                        .quantize(formats.bridge, formats.half_inputs)?,
                    ))
                }
            };
            layers.push(Layer {
                input_norm: read(&name("input_layernorm.weight"), &[d])?,
                post_norm: read(&name("post_attention_layernorm.weight"), &[d])?,
                query: matrix(
                    &name("self_attn.q_proj.weight"),
                    s.query_width(),
                    d,
                    formats.attention,
                )?,
                key: matrix(
                    &name("self_attn.k_proj.weight"),
                    s.kv_width(),
                    d,
                    formats.attention,
                )?,
                value: matrix(
                    &name("self_attn.v_proj.weight"),
                    s.kv_width(),
                    d,
                    formats.attention,
                )?,
                output: matrix(
                    &name("self_attn.o_proj.weight"),
                    d,
                    s.query_width(),
                    formats.attention,
                )?,
                query_norm: read(&name("self_attn.q_norm.weight"), &[s.head_dim])?,
                key_norm: read(&name("self_attn.k_norm.weight"), &[s.head_dim])?,
                gate: matrix(
                    &name("mlp.gate_proj.weight"),
                    s.intermediate,
                    d,
                    formats.mlp,
                )?,
                up: matrix(&name("mlp.up_proj.weight"), s.intermediate, d, formats.mlp)?,
                down: matrix(
                    &name("mlp.down_proj.weight"),
                    d,
                    s.intermediate,
                    formats.mlp,
                )?,
                bridge,
            });
        }
        let mut packed = read("selected_prefix_bridge.gate.weight", &[rank, code])?;
        packed.extend(read(
            "selected_prefix_bridge.predecessor_gate.weight",
            &[rank, code],
        )?);
        packed.extend(read("selected_prefix_bridge.prev.weight", &[rank, code])?);
        Ok(Self {
            context: matrix("fc.weight", d, s.feature_width(), formats.context)?,
            context_norm: read("hidden_norm.weight", &[d])?,
            output_norm: read("norm.weight", &[d])?,
            layers,
            codebook: Matrix::new(
                s.vocabulary,
                code,
                read("selected_prefix_bridge.codebook", &[s.vocabulary, code])?,
            ),
            packed: Matrix::new(3 * rank, code, packed)
                .quantize(formats.bridge, formats.half_inputs)?,
            gate_bias: read("selected_prefix_bridge.gate.bias", &[rank])?,
            formats,
            shape,
        })
    }

    #[must_use]
    pub const fn shape(&self) -> &DSpineReferenceShape {
        &self.shape
    }

    #[must_use]
    pub const fn formats(&self) -> PlaneFormats {
        self.formats
    }

    /// The stored codebook (`vocabulary × code`).
    #[cfg(test)]
    const fn codebook(&self) -> &Matrix {
        &self.codebook
    }

    /// An empty context.
    #[must_use]
    pub fn context(&self) -> DSpineContext {
        DSpineContext {
            positions: 0,
            keys: vec![Vec::new(); self.shape.layers],
            values: vec![Vec::new(); self.shape.layers],
        }
    }

    /// **Appends `count` positions' features** (`count × feature_width`, target layers side by
    /// side in `target_layer_ids` order) at the context's next positions.
    pub fn append(
        &self,
        context: &mut DSpineContext,
        features: &[f32],
        count: usize,
    ) -> Result<(), DSpineError> {
        let s = &self.shape;
        if features.len() != count * s.feature_width() {
            return Err(input("the features are not count × feature width"));
        }
        if context.keys.len() != s.layers {
            return Err(input("a context of another drafter"));
        }
        let projected = self.context.times(features, count);
        let normed = rms_norm_rows(&projected, s.hidden, &self.context_norm, s.norm_epsilon);
        for (layer, weights) in self.layers.iter().enumerate() {
            let mut keys = weights.key.times(&normed, count);
            let values = weights.value.times(&normed, count);
            for (row, key) in keys.chunks_exact_mut(s.kv_width()).enumerate() {
                self.norm_and_turn(key, &weights.key_norm, context.positions + row);
            }
            context.keys[layer].extend_from_slice(&keys);
            context.values[layer].extend_from_slice(&values);
        }
        context.positions += count;
        Ok(())
    }

    /// **Keeps the first `positions`** of a context (a rejected verify's rows given back).
    pub fn truncate(&self, context: &mut DSpineContext, positions: usize) {
        let width = self.shape.kv_width();
        let kept = positions.min(context.positions);
        for layer in 0..self.shape.layers {
            context.keys[layer].truncate(kept * width);
            context.values[layer].truncate(kept * width);
        }
        context.positions = kept;
    }

    /// Each head of `row` RMS-normed by `weight` and turned to `position`.
    fn norm_and_turn(&self, row: &mut [f32], weight: &[f32], position: usize) {
        let s = &self.shape;
        for head in row.chunks_exact_mut(s.head_dim) {
            let normed = rms_norm_rows(head, s.head_dim, weight, s.norm_epsilon);
            head.copy_from_slice(&normed);
            rotate(head, position, s.rope_base);
        }
    }

    /// **The packed sender of a token**: `[G_p e; A e]`, `e = √C · codebook[token]` — the
    /// publisher's `TSV[token]` (`kernels/dspine.py:323-347`), `2 rank` wide.
    pub fn sender_row(&self, token: u32) -> Result<Vec<f32>, DSpineError> {
        let s = &self.shape;
        let code = self.anchor_code(token)?;
        Ok(self.packed.times(&code, 1)[s.rank..3 * s.rank].to_vec())
    }

    /// `√C · codebook[token]`.
    fn anchor_code(&self, token: u32) -> Result<Vec<f32>, DSpineError> {
        let row = usize::try_from(token)
            .ok()
            .filter(|row| *row < self.shape.vocabulary)
            .ok_or_else(|| input(format!("token {token} is outside the vocabulary")))?;
        let scale = (self.shape.code as f64).sqrt();
        Ok(self
            .codebook
            .row(row)
            .iter()
            .map(|value| (f64::from(*value) * scale) as f32)
            .collect())
    }

    /// **One bridge write** over a block's rows `u` (`block × hidden`, updated in place) after
    /// `layer`; answers the pre-write state and the packed rows (`block × 3 rank`).
    fn bridge_write(
        &self,
        layer: usize,
        residual: &mut [f32],
        anchor: u32,
    ) -> Result<(LastWrite, Vec<f32>), DSpineError> {
        let s = &self.shape;
        let (d, rank, block) = (s.hidden, s.rank, s.block);
        let (read, write) = self.layers[layer]
            .bridge
            .as_ref()
            .ok_or_else(|| input(format!("no bridge write follows layer {layer}")))?;
        let raw = residual.to_vec();
        let mut rms = Vec::with_capacity(block);
        let mut normalized = Vec::with_capacity(block * d);
        for row in raw.chunks_exact(d) {
            let (value, row_normalized) = bridge_read(row, s.bridge_epsilon);
            normalized.extend(row_normalized);
            rms.push(value);
        }
        let projected = read.times(&normalized, block);
        let mut codes = Vec::with_capacity(block * s.code);
        codes.extend(self.anchor_code(anchor)?);
        for row in projected.chunks_exact(s.code).skip(1) {
            codes.extend(bridge_code(row, s.bridge_epsilon));
        }
        let packed = self.packed.times(&codes, block);
        let message = bridge_message(&packed, &self.gate_bias, rank, block);
        let delta = write.times(&message, block);
        residual.copy_from_slice(&bridge_finish(&raw, &delta, &rms, d));
        let query = (0..block)
            .flat_map(|row| {
                packed[row * 3 * rank..row * 3 * rank + rank]
                    .iter()
                    .copied()
            })
            .collect();
        Ok((LastWrite { raw, rms, query }, packed))
    }

    /// The attention of one layer over a block at `first` (`queries`, `keys`, `values` the block's
    /// own, normed and turned), against the context and within the window.
    fn attend(
        &self,
        context: &DSpineContext,
        layer: usize,
        first: usize,
        queries: &[f32],
        keys: &[f32],
        values: &[f32],
    ) -> Vec<f32> {
        let s = &self.shape;
        block_attention(
            BlockAttention {
                heads: s.heads,
                kv_heads: s.kv_heads,
                head_dim: s.head_dim,
                block: s.block,
                window: s.window,
            },
            (&context.keys[layer], &context.values[layer]),
            first,
            queries,
            (keys, values),
        )
    }

    /// **The block forward** from `anchor` at the context's end: the output norm's rows and the
    /// last bridge write's state.
    pub fn forward(
        &self,
        context: &DSpineContext,
        anchor: u32,
        vocabulary: &TargetVocabulary,
    ) -> Result<(Vec<f32>, LastWrite), DSpineError> {
        self.forward_staged(context, anchor, vocabulary, None)
    }

    /// **[`Self::forward`], leaving the block's residual rows after each layer's attention, its MLP
    /// and its bridge write in `stages`** (three a layer, each `block x hidden`, in that order): what
    /// an engine's pass is compared with stage by stage.
    pub fn forward_staged(
        &self,
        context: &DSpineContext,
        anchor: u32,
        vocabulary: &TargetVocabulary,
        stages: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<f32>, LastWrite), DSpineError> {
        let s = &self.shape;
        vocabulary.check(s)?;
        let mut residual = Vec::with_capacity(s.block * s.hidden);
        for row in 0..s.block {
            let token = if row == 0 { anchor } else { s.mask_token };
            let index = usize::try_from(token)
                .ok()
                .filter(|index| *index < s.vocabulary)
                .ok_or_else(|| input(format!("token {token} is outside the vocabulary")))?;
            residual.extend_from_slice(vocabulary.embedding.row(index));
        }
        self.forward_rows(context, anchor, residual, stages)
    }

    /// **[`Self::forward_staged`] from the block's embedding rows themselves** (`block x hidden`:
    /// the anchor's row, then the mask token's), as an engine gathered them from its own copy of the
    /// target's embedding: what an engine's pass is compared with when its table is a quantized one
    /// this reference does not decode.
    pub fn forward_rows(
        &self,
        context: &DSpineContext,
        anchor: u32,
        mut residual: Vec<f32>,
        mut stages: Option<&mut Vec<f32>>,
    ) -> Result<(Vec<f32>, LastWrite), DSpineError> {
        let s = &self.shape;
        let d = s.hidden;
        if residual.len() != s.block * d {
            return Err(input("the block's rows are not block x hidden"));
        }
        let first = context.positions;
        let mut normed = rms_norm_rows(&residual, d, &self.layers[0].input_norm, s.norm_epsilon);
        let mut last = None;
        for (index, layer) in self.layers.iter().enumerate() {
            let mut queries = layer.query.times(&normed, s.block);
            let mut keys = layer.key.times(&normed, s.block);
            let values = layer.value.times(&normed, s.block);
            for row in 0..s.block {
                self.norm_and_turn(
                    &mut queries[row * s.query_width()..(row + 1) * s.query_width()],
                    &layer.query_norm,
                    first + row,
                );
                self.norm_and_turn(
                    &mut keys[row * s.kv_width()..(row + 1) * s.kv_width()],
                    &layer.key_norm,
                    first + row,
                );
            }
            let attended = self.attend(context, index, first, &queries, &keys, &values);
            let projected = layer.output.times(&attended, s.block);
            for (slot, add) in residual.iter_mut().zip(&projected) {
                *slot += add;
            }
            if let Some(stages) = stages.as_deref_mut() {
                stages.extend_from_slice(&residual);
            }
            let post = rms_norm_rows(&residual, d, &layer.post_norm, s.norm_epsilon);
            let gate = layer.gate.times(&post, s.block);
            let up = layer.up.times(&post, s.block);
            let activated: Vec<f32> = gate
                .iter()
                .zip(&up)
                .map(|(gate, up)| (silu(f64::from(*gate)) * f64::from(*up)) as f32)
                .collect();
            let down = layer.down.times(&activated, s.block);
            for (slot, add) in residual.iter_mut().zip(&down) {
                *slot += add;
            }
            if let Some(stages) = stages.as_deref_mut() {
                stages.extend_from_slice(&residual);
            }
            if layer.bridge.is_some() {
                last = Some(self.bridge_write(index, &mut residual, anchor)?.0);
            }
            if let Some(stages) = stages.as_deref_mut() {
                stages.extend_from_slice(&residual);
            }
            let next = self
                .layers
                .get(index + 1)
                .map_or(&self.output_norm, |next| &next.input_norm);
            normed = rms_norm_rows(&residual, d, next, s.norm_epsilon);
        }
        let last = last.ok_or_else(|| input("no bridge write ran"))?;
        Ok((normed, last))
    }

    /// **The candidates of one proposal row**: the `top_k` largest of `logits`, ascending by id (a
    /// tie at the cut to the lower id, `kernels/dspine.py:165-171`).
    #[must_use]
    pub fn candidates_of(&self, logits: &[f32]) -> Vec<u32> {
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        order.sort_by(|left, right| {
            logits[*right as usize]
                .total_cmp(&logits[*left as usize])
                .then(left.cmp(right))
        });
        order.truncate(self.shape.top_k);
        order.sort_unstable();
        order
    }

    /// **The refined scores of `candidates` for block row `row`** (one-based proposal rows are
    /// `1 ..`) given the predecessor token `sender`.
    pub fn refined_scores(
        &self,
        last: &LastWrite,
        row: usize,
        sender: u32,
        candidates: &[u32],
        vocabulary: &TargetVocabulary,
    ) -> Result<Vec<f64>, DSpineError> {
        let s = &self.shape;
        let (d, rank) = (s.hidden, s.rank);
        let packed_sender = self.sender_row(sender)?;
        let query = &last.query[row * rank..(row + 1) * rank];
        let message: Vec<f32> = (0..rank)
            .map(|index| {
                let gate = sigmoid(
                    f64::from(query[index])
                        + f64::from(packed_sender[index])
                        + f64::from(self.gate_bias[index]),
                );
                (gate * f64::from(packed_sender[rank + index])) as f32
            })
            .collect();
        let write = &self
            .layers
            .last()
            .and_then(|layer| layer.bridge.as_ref())
            .ok_or_else(|| input("the last layer has no bridge write"))?
            .1;
        let update = write.times(&message, 1);
        let raw = &last.raw[row * d..(row + 1) * d];
        let refined: Vec<f32> = (0..d)
            .map(|index| {
                ((f64::from(raw[index]) + last.rms[row] * f64::from(update[index]))
                    * f64::from(self.output_norm[index])) as f32
            })
            .collect();
        candidates
            .iter()
            .map(|candidate| {
                let index = *candidate as usize;
                if index >= vocabulary.head.rows {
                    return Err(input(format!("candidate {candidate} is outside the head")));
                }
                Ok(dot(vocabulary.head.row(index), &refined))
            })
            .collect()
    }

    /// **One draft from `anchor`** at the context's end: the forward, each proposal row's
    /// candidates from the target's head, and the left-to-right walk.
    pub fn draft(
        &self,
        context: &DSpineContext,
        anchor: u32,
        vocabulary: &TargetVocabulary,
    ) -> Result<DSpineDraft, DSpineError> {
        let s = &self.shape;
        let (normed, last) = self.forward(context, anchor, vocabulary)?;
        let proposals_rows = s.block - 1;
        let logits = vocabulary.head.times(&normed[s.hidden..], proposals_rows);
        let mut proposals = Vec::with_capacity(proposals_rows);
        let mut candidates = Vec::with_capacity(proposals_rows);
        let mut scores = Vec::with_capacity(proposals_rows);
        let mut sender = anchor;
        for proposal in 0..proposals_rows {
            let row_logits = &logits[proposal * s.vocabulary..(proposal + 1) * s.vocabulary];
            let row_candidates = self.candidates_of(row_logits);
            let row_scores =
                self.refined_scores(&last, proposal + 1, sender, &row_candidates, vocabulary)?;
            let best = best_lane(&row_scores);
            sender = row_candidates[best];
            proposals.push(sender);
            candidates.push(row_candidates);
            scores.push(row_scores);
        }
        Ok(DSpineDraft {
            proposals,
            candidates,
            scores,
            normed,
            last_write: last,
        })
    }
}

/// The first lane holding the largest score.
fn best_lane(scores: &[f64]) -> usize {
    let mut best = 0;
    for (lane, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = lane;
        }
    }
    best
}

/// **The publisher's chain over a full table** (`kernels/dspine.py:286-320`): `table[n][j][c]` the
/// score of candidate lane `c` of proposal row `n` when the previous row chose lane `j` (row 0's
/// senders are all the anchor), walked from lane 0 of row 0.
#[must_use]
pub fn chain_of_table(table: &[Vec<Vec<f64>>], candidates: &[Vec<u32>]) -> Vec<u32> {
    let mut out = Vec::with_capacity(table.len());
    let mut previous = 0;
    for (row, senders) in table.iter().enumerate() {
        let lane = best_lane(&senders[previous]);
        out.push(candidates[row][lane]);
        previous = lane;
    }
    out
}

#[cfg(test)]
mod tests;
