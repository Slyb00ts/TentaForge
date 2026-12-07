// =============================================================================
// File: whisper.rs
// Description: The Whisper engine on NVIDIA (ADR-0060, TF-P02-081): the encoder over one 30 s log-mel window, the cross
//              keys and values it leaves in a seat's cross region, and the decoder step (causal self-attention over the
//              seat's half-precision cache, cross-attention over the region, the tied vocabulary head) answering the
//              logits rows the host's filters read. Half-precision planes on the matrix unit, `f32` everywhere else.
// Example: let mut engine = NvidiaWhisperEngine::from_tensors(&card, shape, &mut tensors, 4, 64)?; engine.encode_features(0, 80, 3000, &mel)?;
// =============================================================================

//! **The encoder** (`encoder.*`): `conv1` (mel bins to `d`, kernel 3, stride 1, padding 1) and GELU, `conv2` (`d` to `d`,
//! stride 2) and GELU, each as an im2col product on the half-precision matrix unit; the stored position table; pre-LayerNorm
//! blocks of bidirectional multi-head attention ([`encoder_flash`], head width 64) and a GELU MLP; `ln_post`. **The cross
//! region** of a seat holds, for every decoder layer, the encoder output's `cross_attn.key` (no bias) and
//! `cross_attn.value` products as half precision (`[layer][key, value][position][d]`). **The decoder**: the token
//! embedding plus the learned position row; blocks of causal self-attention over the seat's half-precision cache,
//! cross-attention over the region and a GELU MLP; `decoder.ln`; logits against the tied token embedding.
//!
//! **Numerics.** A weight is the file's half precision, exact in a product; an activation entering a product is rounded
//! to half once (the products accumulate in `f32` over 16-column steps in order); attention scores, softmax, LayerNorm,
//! GELU and residuals are `f32`; cached keys and values are rounded to half. A row's bits depend on its own token,
//! position and seat alone (no kernel mixes rows), so a token's logits are the same whether it is fed alone, in a batch
//! of rows or in a prompt cut into chunks; a window's cross region is a function of its frames alone. No bit identity
//! with another engine is claimed.

// `as_chunks` is newer than the workspace's rustc.
#![allow(clippy::chunks_exact_to_as_chunks)]

use std::sync::Arc;

use crate::driver::{Arg, Card, DeviceBuffer, Function, LoadedModule, Stream};
use crate::emitter::kernels::{
    elementwise, encoder_attention::NO_RADIUS, encoder_flash, f16_gemm, greedy_pick,
    whisper_kernels,
};
use crate::engine::graphs::DecodeGraphSet;
use crate::engine::held::{self, HeldKind};
use crate::engine::{EngineError, StepRow, e, f, fail, load_kernel};
use crate::kernel::Target;
use crate::weight_fill::{EngineCut, Pull, Pulled, WeightFill, WeightForm};

type R<T> = Result<T, EngineError>;

/// LayerNorm's epsilon in every Whisper block.
const NVIDIA_WHISPER_NORM_EPSILON: f32 = 1e-5;
/// The head width of every Whisper size.
pub(crate) const HEAD_DIM: usize = 64;

/// **Why a word was refused**; every rule is checked before any work.
#[derive(Debug, PartialEq, Eq)]
pub enum WhisperError {
    /// The seat is not in the state the word needs (it holds a cross region or positions): the ADR's `BUSY`.
    Busy(&'static str),
    /// The call names something the model or the seat cannot hold: the ADR's `INVALID`.
    Invalid(&'static str),
    /// A driver or kernel failure.
    Engine(EngineError),
}

impl std::fmt::Display for WhisperError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(why) => write!(formatter, "busy: {why}"),
            Self::Invalid(why) => write!(formatter, "invalid: {why}"),
            Self::Engine(error) => write!(formatter, "{error:?}"),
        }
    }
}

impl std::error::Error for WhisperError {}

impl From<EngineError> for WhisperError {
    fn from(error: EngineError) -> Self {
        Self::Engine(error)
    }
}

/// **A Whisper model's shape**: the hyperparameters of the GGML header that size it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NvidiaWhisperShape {
    pub vocabulary: usize,
    pub audio_context: usize,
    pub audio_state: usize,
    pub audio_heads: usize,
    pub audio_layers: usize,
    pub text_context: usize,
    pub text_state: usize,
    pub text_heads: usize,
    pub text_layers: usize,
    pub mel_bins: usize,
}

impl NvidiaWhisperShape {
    /// Admits a shape the kernels compute: widths a multiple of 32, head width 64.
    ///
    /// # Errors
    /// [`EngineError`] for another shape.
    pub fn admit(&self) -> R<()> {
        let widths = [self.audio_state, self.text_state];
        if self.vocabulary == 0
            || self.audio_context == 0
            || self.text_context == 0
            || self.audio_layers == 0
            || self.text_layers == 0
            || self.mel_bins == 0
            || widths.iter().any(|w| *w == 0 || w % 32 != 0)
            || self.audio_state != self.audio_heads * HEAD_DIM
            || self.text_state != self.text_heads * HEAD_DIM
            || self.audio_context > whisper_kernels::WHISPER_MAX_KEYS as usize
            || self.text_context > whisper_kernels::WHISPER_MAX_KEYS as usize
        {
            return Err(EngineError(
                "a Whisper shape the NVIDIA kernels do not compute".into(),
            ));
        }
        Ok(())
    }

    /// The feature frames one window carries: twice the encoder's positions.
    #[must_use]
    pub const fn frames(&self) -> usize {
        2 * self.audio_context
    }

    /// The bytes one seat's cross region takes: every decoder layer's keys and values of every encoder position, half
    /// precision (18,432,000 for base).
    #[must_use]
    pub const fn cross_region_bytes(&self) -> u64 {
        (self.audio_context * self.text_layers * 2 * self.text_state * 2) as u64
    }

    /// The bytes one seat's self-attention cache takes at `capacity` positions.
    #[must_use]
    pub const fn self_cache_bytes(&self, capacity: usize) -> u64 {
        (capacity * self.text_layers * 2 * self.text_state * 2) as u64
    }
}

/// One tensor as the source holds it: its payload bytes, little-endian.
pub struct WhisperMatrix {
    /// Rows (the last GGML dimension) and columns (the product of the others).
    pub rows: usize,
    pub columns: usize,
    pub bytes: Vec<u8>,
}

/// Where the engine's tensors come from, by their GGML names (`encoder.blocks.0.attn.query.weight`, ...).
pub trait WhisperTensors {
    /// A half-precision matrix, row-major as the file stores it.
    ///
    /// # Errors
    /// A missing tensor or one of another storage.
    fn matrix(&mut self, name: &str) -> R<WhisperMatrix>;
    /// **A half-precision matrix's rows and columns**, as a cut plans it. The default reads the matrix whole; a source
    /// that knows its tensors' shapes answers without reading them.
    ///
    /// # Errors
    /// What [`Self::matrix`] refuses.
    fn matrix_shape(&mut self, name: &str) -> R<(usize, usize)> {
        let m = self.matrix(name)?;
        Ok((m.rows, m.columns))
    }
    /// An `f32` vector or table (norms, biases, position tables) as little-endian bytes.
    ///
    /// # Errors
    /// A missing tensor or one of another storage.
    fn vector(&mut self, name: &str) -> R<Vec<u8>>;
}

/// The three product kernels of the f16 matrix unit: the tiled one, the large-block one on the cards that take it, and the
/// small-batch matrix-vector ones for up to 1, 2 and 4 groups.
pub(crate) struct Products<'a> {
    pub(crate) product: &'a Function,
    pub(crate) wide: Option<&'a (Function, f16_gemm::F16WideTiling)>,
    pub(crate) matvec: &'a [Function; 3],
}

/// A product's weights on the device: tile-major half precision, the `f32` bias when the layer has one, and the shape.
pub(crate) struct Weights<'a> {
    pub(crate) w: &'a DeviceBuffer,
    pub(crate) bias: Option<&'a DeviceBuffer>,
    pub(crate) k: u32,
    pub(crate) n: u32,
}

/// **Whether the cross-attention of a decode step is one launch (`kv_attention_ring_f16`) or the split pair
/// (`kv_scores_f16`, then `kv_attend_f16`), a table keyed by target.** The two roads and the fused definition
/// (`kv_attention_f16`) answer the same bits (`tests/whisper_attention.rs` holds all three together on the card it
/// opens), so the choice is time alone: on the GB10 the one launch took 22 % (large-v3-turbo) and 22 % (small) less
/// than the pair over the 1500 positions of a window (`evidence/TF-P02-104/gb10-whisper-step-20261130.md`); the other
/// targets keep the pair until they measure it. The self-attention, at most the text context's positions, is the one
/// launch everywhere.
const fn cross_in_one_launch(target: Target) -> bool {
    matches!(target, Target::Sm121a)
}

/// The product of `rows` rows of `x` (half precision, `w.k` columns) with `w`, into `out` as the flags say (see `f16_gemm`):
/// `segments.0` rows of the product to a segment, segments `segments.1` values apart. Which kernel runs is a function of the
/// shape alone.
///
/// # Errors
/// A launch the shape has no configuration for, or a driver refusal.
#[allow(clippy::too_many_arguments)]
pub(crate) fn launch_product(
    kernels: &Products<'_>,
    stream: &Stream,
    w: &Weights<'_>,
    x: &DeviceBuffer,
    out: Arg<'_>,
    rows: u32,
    flags: u32,
    segments: (u32, u32),
) -> R<()> {
    let flags = flags
        | if w.bias.is_some() {
            f16_gemm::FLAG_BIAS
        } else {
            0
        };
    let args = [
        Arg::Ptr(w.w),
        Arg::Ptr(x),
        Arg::Ptr(w.bias.unwrap_or(x)),
        out,
        Arg::U32(w.k),
        Arg::U32(w.n),
        Arg::U32(rows),
        Arg::U32(flags),
        Arg::U32(segments.0),
        Arg::U32(segments.1),
    ];
    let wide = kernels
        .wide
        .filter(|_| rows >= f16_gemm::F16_WIDE_MIN_TOKENS)
        .and_then(|(function, tiling)| {
            f16_gemm::f16_gemm_wide_launch_config(tiling, w.k, w.n, rows).map(|g| (function, g))
        });
    if let Some((groups, g)) = f16_gemm::f16_matvec_launch_config(w.k, w.n, rows) {
        kernels.matvec[groups.trailing_zeros() as usize].launch(
            g.grid,
            g.block,
            0,
            &args,
            Some(stream),
        )?;
    } else if let Some((function, g)) = wide {
        function.launch(g.grid, g.block, g.dynamic_shared_bytes, &args, Some(stream))?;
    } else {
        let g = f16_gemm::f16_gemm_launch_config(w.k, w.n, rows).ok_or("product launch")?;
        kernels
            .product
            .launch(g.grid, g.block, 0, &args, Some(stream))?;
    }
    Ok(())
}

/// A product's weights on the device: tile-major half precision, and the `f32` bias when the layer has one.
struct Mat {
    w: DeviceBuffer,
    bias: Option<DeviceBuffer>,
    k: u32,
    n: u32,
}

/// A LayerNorm's gain and bias.
struct Norm {
    gain: DeviceBuffer,
    bias: DeviceBuffer,
}

/// The projections of one encoder self-attention: queries, keys (no bias) and values stacked, and the output.
struct Attention {
    /// The queries, keys and values as one stacked product (`3 * d` rows).
    qkv: Mat,
    out: Mat,
}

/// The projections of one decoder cross-attention: the queries, the keys (no bias) and values of the encoder output
/// stacked, and the output.
struct CrossAttention {
    query: Mat,
    /// The keys and then the values as one stacked product (`2 * d` rows).
    kv: Mat,
    out: Mat,
}

struct EncoderLayer {
    attn_ln: Norm,
    attn: Attention,
    mlp_ln: Norm,
    up: Mat,
    down: Mat,
}

struct DecoderLayer {
    attn_ln: Norm,
    /// The self-attention's queries, keys and values as one stacked product (`3 * d` rows).
    qkv: Mat,
    attn_out: Mat,
    cross_ln: Norm,
    cross: CrossAttention,
    mlp_ln: Norm,
    up: Mat,
    down: Mat,
}

struct Kernels {
    _modules: Vec<Arc<LoadedModule>>,
    product: Function,
    /// The large-block product of [`f16_gemm::f16_gemm_wide`] and its tiling, on the cards that take it (the same bits
    /// as `product`).
    wide: Option<(Function, f16_gemm::F16WideTiling)>,
    /// The matrix-vector products for up to 8, 16 and 32 tokens.
    matvec: [Function; 3],
    to_half: Function,
    layer_norm: Function,
    layer_norm_half: Function,
    residual: Function,
    im2col: Function,
    gather: Function,
    flash: Function,
    /// The attention of one launch (`kv_attention_ring_f16`).
    ring: Function,
    /// The split pair, where [`cross_in_one_launch`] keeps it.
    scores: Function,
    attend: Function,
    kv_store: Function,
    greedy_pick: Function,
    rows_gather: Function,
}

/// The device buffers of one encoder window.
struct EncoderScratch {
    mel: DeviceBuffer,
    col: DeviceBuffer,
    x1: DeviceBuffer,
    x: DeviceBuffer,
    /// The half queries, keys and values of a layer, one after the other.
    qkv_half: DeviceBuffer,
    ff: DeviceBuffer,
    out: DeviceBuffer,
}

/// The device buffers of one decoder step, cut for `max_rows`.
struct DecoderScratch {
    ids: DeviceBuffer,
    slots: DeviceBuffer,
    positions: DeviceBuffer,
    lens: DeviceBuffer,
    cross_lens: DeviceBuffer,
    last_rows: DeviceBuffer,
    pos_rows: DeviceBuffer,
    x: DeviceBuffer,
    h: DeviceBuffer,
    /// The cross-attention's queries.
    q: DeviceBuffer,
    /// The self-attention's queries, keys and values: three `[max_rows][d]` matrices one after the other.
    qkv: DeviceBuffer,
    /// The attention output of a step, half precision.
    attended: DeviceBuffer,
    /// The cross-attention scores of a step: `[row][head][audio_context]`.
    scores: DeviceBuffer,
    /// The MLP's hidden activations, half precision.
    ff_half: DeviceBuffer,
    last: DeviceBuffer,
    logits: DeviceBuffer,
    /// The greedy picks of a step's rows: 16 bytes a row.
    picked: DeviceBuffer,
}

/// The Whisper engine of one model on one card.
pub struct NvidiaWhisperEngine {
    card: Arc<Card>,
    /// The stream every launch is queued on (blocking, so ordered against the legacy stream's copies).
    stream: Stream,
    /// The decode steps recorded as graphs, by row count.
    graph_set: DecodeGraphSet,
    /// [`cross_in_one_launch`] of the card's target.
    cross_ring: bool,
    shape: NvidiaWhisperShape,
    seats: usize,
    max_rows: usize,
    kernels: Kernels,
    conv1: Mat,
    conv2: Mat,
    /// Channels of `conv1`'s im2col rows: the mel bins padded to a multiple of 32.
    conv1_channels: u32,
    encoder_positions: DeviceBuffer,
    ln_post: Norm,
    encoder_layers: Vec<EncoderLayer>,
    decoder_layers: Vec<DecoderLayer>,
    /// The token embedding row-major (the gather) and tile-major (the head), and the learned position table (host rows).
    embedding: DeviceBuffer,
    head: Mat,
    decoder_positions: Vec<f32>,
    decoder_ln: Norm,
    /// Every seat's self-attention cache, a key and a value buffer a decoder layer: `[seat][position][d]` half precision.
    self_keys: Vec<DeviceBuffer>,
    self_values: Vec<DeviceBuffer>,
    /// Every seat's cross region: `[seat][layer][key, value][position][d]` half precision.
    cross: DeviceBuffer,
    cross_ready: Vec<bool>,
    encoder: EncoderScratch,
    decoder: DecoderScratch,
    /// A product's half-precision input and the logits rows of the last step.
    input_half: DeviceBuffer,
    last_per_seat: usize,
    last_rows: usize,
    /// Wall time in the engine since the last window began (encode, decode steps, logits copies) and the steps and
    /// rows copied; printed under `--diagnostics nvidia-whisper-timing`.
    spent: std::cell::Cell<EngineTiming>,
    /// What the build's weights and step buffers take on the card ([`Self::held_on_card_bytes`]).
    weights_held: u64,
    steps_held: u64,
    /// Of `steps_held`, the seats' caches ([`Self::seat_caches_bytes`]).
    seat_caches_held: u64,
    /// The reservations the small weights and the small step buffers lie in: kept while the engine lives, and
    /// dropped after every buffer above that is a range of them.
    _small_weights: Option<crate::driver::GrowableBuffer>,
    _small_steps: Option<crate::driver::GrowableBuffer>,
    /// The weights and the step buffers as accounts of the card's ledger (ADR-0069 step 2a), given back with the
    /// engine.
    _class_accounts: Vec<tenta_cache::device_ledger::Account>,
}

#[derive(Clone, Copy, Default)]
struct EngineTiming {
    encode: std::time::Duration,
    steps: std::time::Duration,
    inputs: std::time::Duration,
    launched: std::time::Duration,
    copies: std::time::Duration,
    step_count: u32,
    row_count: u32,
}

/// **A vector cut**: `values` `f32` values allocated unwritten and named in `fill` (its length is the fill's to hold).
fn vector_cut(
    card: &Arc<Card>,
    fill: &mut WeightFill,
    name: &str,
    values: usize,
) -> R<DeviceBuffer> {
    let buffer = held::weight_of(card, values * 4)?;
    fill.name(
        name,
        &buffer,
        (0, values * 4),
        (WeightForm::Copy, Pull::F32s),
    )?;
    Ok(buffer)
}

/// **A product's shape planned**: its rows and its columns, padded to `columns_padded` where given; refused where the
/// padding is narrower than the file's columns or the product's width is not whole 32-element steps.
fn planned(
    source: &mut dyn WhisperTensors,
    weight: &str,
    columns_padded: Option<usize>,
) -> R<(usize, usize, usize)> {
    let (n, columns) = source.matrix_shape(weight)?;
    let k = columns_padded.unwrap_or(columns);
    if k < columns || !k.is_multiple_of(32) {
        return Err(EngineError(format!(
            "{weight}: a half-precision matrix of {n} by {columns}, padded to {k}"
        )));
    }
    Ok((n, columns, k))
}

/// **A product cut**: its tile-major weights (and its `f32` bias when the layer has one) allocated unwritten and named
/// in `fill`.
fn mat(
    card: &Arc<Card>,
    source: &mut dyn WhisperTensors,
    fill: &mut WeightFill,
    (weight, bias): (&str, Option<&str>),
    columns_padded: Option<usize>,
) -> R<Mat> {
    let (n, columns, k) = planned(source, weight, columns_padded)?;
    let bytes = f16_gemm::f16_tile_major_bytes(n, k);
    let w = held::weight_of(card, bytes)?;
    fill.name(
        weight,
        &w,
        (0, bytes),
        (
            WeightForm::F16Tiles {
                rows: u32::try_from(n).map_err(fail)?,
                padded_rows: u32::try_from(n).map_err(fail)?,
                k: u32::try_from(k).map_err(fail)?,
                columns: u32::try_from(columns).map_err(fail)?,
            },
            Pull::F16Matrix,
        ),
    )?;
    Ok(Mat {
        w,
        bias: bias
            .map(|name| vector_cut(card, fill, name, n))
            .transpose()?,
        k: u32::try_from(k).map_err(fail)?,
        n: u32::try_from(n).map_err(fail)?,
    })
}

/// Weights of products over one input stacked into one matrix: the tile-major rows of each part one after the other
/// (every part `part_rows` rows, a multiple of 16), the biases joined with `-0.0` for a part without one (`x + (-0.0)` is `x`
/// exactly, so that part's outputs keep their bits), written at the cut.
fn stacked_mat(
    card: &Arc<Card>,
    source: &mut dyn WhisperTensors,
    fill: &mut WeightFill,
    parts: &[(&str, Option<&str>)],
    part_rows: usize,
) -> R<Mat> {
    let shapes = parts
        .iter()
        .map(|(weight, _)| planned(source, weight, None))
        .collect::<R<Vec<_>>>()?;
    let k = shapes[0].2;
    if shapes
        .iter()
        .any(|&(n, _, width)| width != k || n != part_rows)
        || !part_rows.is_multiple_of(16)
    {
        return Err(EngineError(
            "stacked products of other widths or of other row counts than the part's, a multiple of 16".into(),
        ));
    }
    let part_bytes = f16_gemm::f16_tile_major_bytes(part_rows, k);
    let w = held::weight_of(card, part_bytes * parts.len())?;
    let form = (
        WeightForm::F16Tiles {
            rows: u32::try_from(part_rows).map_err(fail)?,
            padded_rows: u32::try_from(part_rows).map_err(fail)?,
            k: u32::try_from(k).map_err(fail)?,
            columns: u32::try_from(k).map_err(fail)?,
        },
        Pull::F16Matrix,
    );
    for (index, (weight, _)) in parts.iter().enumerate() {
        fill.name(weight, &w, (index * part_bytes, part_bytes), form)?;
    }
    let bias = if parts.iter().any(|(_, bias)| bias.is_some()) {
        let joined = held::weight_of(card, part_rows * parts.len() * 4)?;
        for (index, (_, bias)) in parts.iter().enumerate() {
            let range = (index * part_rows * 4, part_rows * 4);
            match bias {
                Some(name) => {
                    fill.name(name, &joined, range, (WeightForm::Copy, Pull::F32s))?;
                }
                None => {
                    let zeros: Vec<u8> = (0..part_rows)
                        .flat_map(|_| (-0.0_f32).to_le_bytes())
                        .collect();
                    joined
                        .alias(range.0, range.1)
                        .and_then(|window| window.write(&zeros))
                        .map_err(|error| EngineError(format!("a stacked part's bias: {error}")))?;
                }
            }
        }
        Some(joined)
    } else {
        None
    };
    Ok(Mat {
        w,
        bias,
        k: u32::try_from(k).map_err(fail)?,
        n: u32::try_from(part_rows * parts.len()).map_err(fail)?,
    })
}

fn norm(card: &Arc<Card>, fill: &mut WeightFill, prefix: &str, width: usize) -> R<Norm> {
    Ok(Norm {
        gain: vector_cut(card, fill, &format!("{prefix}.weight"), width)?,
        bias: vector_cut(card, fill, &format!("{prefix}.bias"), width)?,
    })
}

fn attention(
    card: &Arc<Card>,
    source: &mut dyn WhisperTensors,
    fill: &mut WeightFill,
    prefix: &str,
    width: usize,
) -> R<Attention> {
    Ok(Attention {
        qkv: stacked_mat(
            card,
            source,
            fill,
            &[
                (
                    &format!("{prefix}.query.weight"),
                    Some(&format!("{prefix}.query.bias")),
                ),
                (&format!("{prefix}.key.weight"), None),
                (
                    &format!("{prefix}.value.weight"),
                    Some(&format!("{prefix}.value.bias")),
                ),
            ],
            width,
        )?,
        out: mat(
            card,
            source,
            fill,
            (
                &format!("{prefix}.out.weight"),
                Some(&format!("{prefix}.out.bias")),
            ),
            None,
        )?,
    })
}

fn cross_attention(
    card: &Arc<Card>,
    source: &mut dyn WhisperTensors,
    fill: &mut WeightFill,
    prefix: &str,
    width: usize,
) -> R<CrossAttention> {
    Ok(CrossAttention {
        query: mat(
            card,
            source,
            fill,
            (
                &format!("{prefix}.query.weight"),
                Some(&format!("{prefix}.query.bias")),
            ),
            None,
        )?,
        kv: stacked_mat(
            card,
            source,
            fill,
            &[
                (&format!("{prefix}.key.weight"), None),
                (
                    &format!("{prefix}.value.weight"),
                    Some(&format!("{prefix}.value.bias")),
                ),
            ],
            width,
        )?,
        out: mat(
            card,
            source,
            fill,
            (
                &format!("{prefix}.out.weight"),
                Some(&format!("{prefix}.out.bias")),
            ),
            None,
        )?,
    })
}

fn u32s(values: &[u32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// **One Whisper tensor read whole as its destination pulls it**: a half-precision plane, or a constant's values.
pub(crate) fn whisper_pull(source: &mut dyn WhisperTensors, name: &str, pull: Pull) -> R<Pulled> {
    match pull {
        Pull::F16Matrix => {
            let m = source.matrix(name)?;
            Ok(Pulled::F16 {
                bytes: m.bytes,
                rows: m.rows,
                columns: m.columns,
            })
        }
        Pull::F32s => Ok(Pulled::Bytes(source.vector(name)?)),
        other => Err(EngineError(format!(
            "{name}: Whisper's tensors hold no {other:?}"
        ))),
    }
}

impl NvidiaWhisperEngine {
    /// Loads the model of `source` onto `card` for `seats` seats and steps of at most `max_rows` rows.
    ///
    /// # Errors
    /// A shape the kernels do not compute, a tensor missing or of another storage or width, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub fn from_tensors(
        card: &Arc<Card>,
        shape: NvidiaWhisperShape,
        source: &mut dyn WhisperTensors,
        seats: usize,
        max_rows: usize,
    ) -> R<Self> {
        Self::cut(card, shape, source, seats, max_rows)?
            .filled_with(&mut |name, pull| whisper_pull(source, name, pull))
    }

    /// **The engine cut, for its weights to be placed as they arrive** ([`EngineCut`]): what [`Self::from_tensors`] builds
    /// before a matrix is read, `source` asked only each matrix's shape and the constants (the position tables).
    ///
    /// # Errors
    /// As [`Self::from_tensors`], but for what the weights' bytes refuse.
    pub(crate) fn cut(
        card: &Arc<Card>,
        shape: NvidiaWhisperShape,
        source: &mut dyn WhisperTensors,
        seats: usize,
        max_rows: usize,
    ) -> R<EngineCut<Self>> {
        shape.admit()?;
        // every buffer the build allocates is counted at what its allocation takes (the memory contract's C6): the
        // weights, and as step buffers the encoder's and the decoder's scratch and every seat's caches
        let weights_held = held::Held::open(card, HeldKind::Weights);
        let steps_held = held::Held::open(card, HeldKind::Steps);
        if shape.audio_state != shape.text_state {
            return Err(EngineError(
                "an encoder and a decoder of different widths".into(),
            ));
        }
        if (seats as u64) * (shape.cross_region_bytes() / 2) >= u64::from(u32::MAX) {
            return Err(EngineError(
                "more seats than the cross region's 32-bit element index addresses".into(),
            ));
        }
        if seats == 0 || max_rows == 0 || max_rows > 4096 {
            return Err(EngineError(
                "no seat, or a step of no rows or too many".into(),
            ));
        }
        let t: Target = crate::engine::target_of(card)?;
        let mut keep = Vec::new();
        let kernels = Kernels {
            product: {
                let (stages, blocks) =
                    f16_gemm::f16_gemm_stages_for(card.info().compute_capability);
                load_kernel(
                    card,
                    e(f16_gemm::f16_gemm_variant(t, stages, blocks))?,
                    &mut keep,
                )?
            },
            wide: match f16_gemm::f16_gemm_wide_for(card.info().compute_capability) {
                Some(tiling) => Some((
                    load_kernel(card, e(f16_gemm::f16_gemm_wide(t, tiling))?, &mut keep)?,
                    tiling,
                )),
                None => None,
            },
            matvec: [
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 1))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 2))?, &mut keep)?,
                load_kernel(card, e(f16_gemm::f16_matvec_tiled(t, 4))?, &mut keep)?,
            ],
            to_half: load_kernel(card, e(encoder_flash::f32_to_f16_rows(t))?, &mut keep)?,
            layer_norm: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, false))?,
                &mut keep,
            )?,
            layer_norm_half: load_kernel(
                card,
                e(whisper_kernels::layer_norm_f32(t, true))?,
                &mut keep,
            )?,
            residual: load_kernel(card, e(elementwise::residual_add_f32(t))?, &mut keep)?,
            im2col: load_kernel(card, e(whisper_kernels::im2col3_f32(t))?, &mut keep)?,
            gather: load_kernel(
                card,
                e(whisper_kernels::embedding_gather_f16_f32(t))?,
                &mut keep,
            )?,
            flash: load_kernel(
                card,
                e(encoder_flash::encoder_flash_attention_f16_half_out(t, 64))?,
                &mut keep,
            )?,
            ring: load_kernel(
                card,
                e(whisper_kernels::kv_attention_ring_f16(t))?,
                &mut keep,
            )?,
            scores: load_kernel(card, e(whisper_kernels::kv_scores_f16(t))?, &mut keep)?,
            attend: load_kernel(card, e(whisper_kernels::kv_attend_f16(t))?, &mut keep)?,
            kv_store: load_kernel(card, e(whisper_kernels::kv_store_f16(t))?, &mut keep)?,
            rows_gather: load_kernel(card, e(whisper_kernels::rows_gather_f32(t))?, &mut keep)?,
            greedy_pick: load_kernel(card, e(greedy_pick::greedy_pick_f32(t))?, &mut keep)?,
            _modules: keep,
        };
        let (da, dt) = (shape.audio_state, shape.text_state);
        let mut fill = WeightFill::default();
        let conv1_channels = shape.mel_bins.div_ceil(32) * 32;
        let conv1 = mat(
            card,
            source,
            &mut fill,
            ("encoder.conv1.weight", Some("encoder.conv1.bias")),
            Some(conv1_channels * 3),
        )?;
        let conv2 = mat(
            card,
            source,
            &mut fill,
            ("encoder.conv2.weight", Some("encoder.conv2.bias")),
            None,
        )?;
        if conv1.n as usize != da || conv2.n as usize != da || conv2.k as usize != da * 3 {
            return Err(EngineError(
                "a convolution of another width than the encoder's".into(),
            ));
        }
        let positions = source.vector("encoder.positional_embedding")?;
        if positions.len() != shape.audio_context * da * 4 {
            return Err(EngineError(
                "the encoder's position table is not its context by its width".into(),
            ));
        }
        let mut encoder_layers = Vec::with_capacity(shape.audio_layers);
        for l in 0..shape.audio_layers {
            let p = format!("encoder.blocks.{l}");
            let layer = EncoderLayer {
                attn_ln: norm(card, &mut fill, &format!("{p}.attn_ln"), da)?,
                attn: attention(card, source, &mut fill, &format!("{p}.attn"), da)?,
                mlp_ln: norm(card, &mut fill, &format!("{p}.mlp_ln"), da)?,
                up: mat(
                    card,
                    source,
                    &mut fill,
                    (
                        &format!("{p}.mlp.0.weight"),
                        Some(&format!("{p}.mlp.0.bias")),
                    ),
                    None,
                )?,
                down: mat(
                    card,
                    source,
                    &mut fill,
                    (
                        &format!("{p}.mlp.2.weight"),
                        Some(&format!("{p}.mlp.2.bias")),
                    ),
                    None,
                )?,
            };
            if layer.attn.qkv.n as usize != 3 * da
                || layer.up.n as usize != 4 * da
                || layer.down.k as usize != 4 * da
            {
                return Err(EngineError(format!(
                    "{p}: a width other than the encoder's"
                )));
            }
            encoder_layers.push(layer);
        }
        let ln_post = norm(card, &mut fill, "encoder.ln_post", da)?;
        let mut decoder_layers = Vec::with_capacity(shape.text_layers);
        for l in 0..shape.text_layers {
            let p = format!("decoder.blocks.{l}");
            let layer = DecoderLayer {
                attn_ln: norm(card, &mut fill, &format!("{p}.attn_ln"), dt)?,
                qkv: stacked_mat(
                    card,
                    source,
                    &mut fill,
                    &[
                        (
                            &format!("{p}.attn.query.weight"),
                            Some(&format!("{p}.attn.query.bias")),
                        ),
                        (&format!("{p}.attn.key.weight"), None),
                        (
                            &format!("{p}.attn.value.weight"),
                            Some(&format!("{p}.attn.value.bias")),
                        ),
                    ],
                    dt,
                )?,
                attn_out: mat(
                    card,
                    source,
                    &mut fill,
                    (
                        &format!("{p}.attn.out.weight"),
                        Some(&format!("{p}.attn.out.bias")),
                    ),
                    None,
                )?,
                cross_ln: norm(card, &mut fill, &format!("{p}.cross_attn_ln"), dt)?,
                cross: cross_attention(card, source, &mut fill, &format!("{p}.cross_attn"), dt)?,
                mlp_ln: norm(card, &mut fill, &format!("{p}.mlp_ln"), dt)?,
                up: mat(
                    card,
                    source,
                    &mut fill,
                    (
                        &format!("{p}.mlp.0.weight"),
                        Some(&format!("{p}.mlp.0.bias")),
                    ),
                    None,
                )?,
                down: mat(
                    card,
                    source,
                    &mut fill,
                    (
                        &format!("{p}.mlp.2.weight"),
                        Some(&format!("{p}.mlp.2.bias")),
                    ),
                    None,
                )?,
            };
            if layer.qkv.n as usize != 3 * dt
                || layer.attn_out.n as usize != dt
                || layer.cross.kv.k as usize != da
                || layer.cross.kv.n as usize != 2 * dt
                || layer.up.n as usize != 4 * dt
            {
                return Err(EngineError(format!(
                    "{p}: a width other than the decoder's"
                )));
            }
            decoder_layers.push(layer);
        }
        let token_table = "decoder.token_embedding.weight";
        let (rows, columns) = source.matrix_shape(token_table)?;
        if rows != shape.vocabulary || columns != dt || !dt.is_multiple_of(32) {
            return Err(EngineError(
                "the token embedding is not the vocabulary by the decoder's width".into(),
            ));
        }
        // the head and the embedding are one tensor's: its tiles and its rows
        let head_bytes = f16_gemm::f16_tile_major_bytes(shape.vocabulary, dt);
        let head = Mat {
            w: held::weight_of(card, head_bytes)?,
            bias: None,
            k: u32::try_from(dt).map_err(fail)?,
            n: u32::try_from(shape.vocabulary).map_err(fail)?,
        };
        fill.name(
            token_table,
            &head.w,
            (0, head_bytes),
            (
                WeightForm::F16Tiles {
                    rows: head.n,
                    padded_rows: head.n,
                    k: head.k,
                    columns: head.k,
                },
                Pull::F16Matrix,
            ),
        )?;
        let table_bytes = shape.vocabulary * dt * 2;
        let embedding = held::weight_of(card, table_bytes)?;
        fill.name(
            token_table,
            &embedding,
            (0, table_bytes),
            (WeightForm::Copy, Pull::F16Matrix),
        )?;
        let decoder_positions_bytes = source.vector("decoder.positional_embedding")?;
        if decoder_positions_bytes.len() != shape.text_context * dt * 4 {
            return Err(EngineError(
                "the decoder's position table is not its context by its width".into(),
            ));
        }
        let decoder_positions: Vec<f32> = decoder_positions_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let decoder_ln = norm(card, &mut fill, "decoder.ln", dt)?;

        // the caches and the scratch
        let cache = shape.text_context * dt * 2;
        let before_seat_caches = steps_held.taken();
        let mut self_keys = Vec::new();
        let mut self_values = Vec::new();
        for _ in 0..shape.text_layers {
            self_keys.push(held::step_zeros(card, seats * cache)?);
            self_values.push(held::step_zeros(card, seats * cache)?);
        }
        let cross = held::step_zeros(
            card,
            seats * usize::try_from(shape.cross_region_bytes()).map_err(fail)?,
        )?;
        let seat_caches_held = steps_held.taken() - before_seat_caches;
        let (frames, p) = (shape.frames(), shape.audio_context);
        let z = |n: usize| held::step_zeros(card, n * 4);
        let encoder = EncoderScratch {
            mel: z(shape.mel_bins * frames)?,
            col: z((frames * conv1_channels * 3).max(p * da * 3))?,
            x1: z(frames * da)?,
            x: z(p * da)?,
            qkv_half: held::step_zeros(card, 3 * p * da * 2)?,
            ff: z(p * da * 4)?,
            out: z(p * da)?,
        };
        let vocabulary_padded = shape.vocabulary.div_ceil(16) * 16;
        let decoder = DecoderScratch {
            ids: held::step_zeros(card, max_rows * 4)?,
            slots: held::step_zeros(card, max_rows * 4)?,
            positions: held::step_zeros(card, max_rows * 4)?,
            lens: held::step_zeros(card, max_rows * 4)?,
            cross_lens: held::step_upload(
                card,
                &u32s(&vec![u32::try_from(p).map_err(fail)?; max_rows]),
            )?,
            last_rows: held::step_zeros(card, max_rows * 4)?,
            pos_rows: z(max_rows * dt)?,
            x: z(max_rows * dt)?,
            h: z(max_rows * dt)?,
            q: z(max_rows * dt)?,
            qkv: z(3 * max_rows * dt)?,
            attended: held::step_zeros(card, max_rows * dt * 2)?,
            scores: z(max_rows * shape.text_heads * p)?,
            ff_half: held::step_zeros(card, max_rows * dt * 4 * 2)?,
            last: z(max_rows * dt)?,
            logits: z(max_rows * vocabulary_padded)?,
            picked: held::step_zeros(card, max_rows * 16)?,
        };
        let half_elements = (frames * conv1_channels * 3)
            .max(p * da * 3)
            .max(p * da * 4);
        let input_half = held::step_zeros(card, half_elements * 2)?;
        let encoder_positions = held::step_upload(card, &positions)?;
        let (weights_held, small_weights) = weights_held.close();
        let (steps_held, small_steps) = steps_held.close();
        let class_accounts = held::class_accounts(card, weights_held, steps_held);
        let engine = Self {
            card: Arc::clone(card),
            stream: card
                .create_stream(crate::driver::StreamKind::blocking())
                .map_err(fail)?,
            graph_set: DecodeGraphSet::new(usize::MAX),
            cross_ring: cross_in_one_launch(t),
            shape,
            seats,
            max_rows,
            kernels,
            conv1,
            conv2,
            conv1_channels: u32::try_from(conv1_channels).map_err(fail)?,
            encoder_positions,
            ln_post,
            encoder_layers,
            decoder_layers,
            embedding,
            head,
            decoder_positions,
            decoder_ln,
            self_keys,
            self_values,
            cross,
            cross_ready: vec![false; seats],
            encoder,
            decoder,
            input_half,
            last_per_seat: 1,
            last_rows: 0,
            spent: std::cell::Cell::default(),
            weights_held,
            steps_held,
            seat_caches_held,
            _small_weights: small_weights,
            _small_steps: small_steps,
            _class_accounts: class_accounts,
        };
        Ok(EngineCut::of(engine, fill))
    }

    /// **The bytes the engine's weights and its step buffers hold on the card**, as the build counted them
    /// (`engine::held`): what its `Weights` and `Fixed` accounts of the card's ledger hold.
    #[must_use]
    pub const fn held_on_card_bytes(&self) -> (u64, u64) {
        (self.weights_held, self.steps_held)
    }

    /// **The part of the step buffers' count that is the seats' self-attention and cross caches** (charged to `Fixed` with the scratch: this
    /// engine cuts them whole for its seats at the build, seats-mode; the host prices them outside the working set).
    /// The pass scratch is the step buffers' count less this.
    #[must_use]
    pub const fn seat_caches_bytes(&self) -> u64 {
        self.seat_caches_held
    }

    /// The values of one decoder step's matrix of queries (or keys, or values): the stride between the stacked
    /// product's segments.
    const fn decoder_segment(&self) -> usize {
        self.max_rows * self.shape.text_state
    }

    /// The seats the engine holds caches for.
    #[must_use]
    pub const fn seats(&self) -> usize {
        self.seats
    }

    /// The model's shape.
    #[must_use]
    pub const fn shape(&self) -> &NvidiaWhisperShape {
        &self.shape
    }

    /// Whether the seat holds a window's cross region.
    #[must_use]
    pub fn has_cross(&self, slot: usize) -> bool {
        self.cross_ready.get(slot).copied().unwrap_or(false)
    }

    /// **Releases the seat's cross region** (the self-attention rows of the seat are overwritten by its next window).
    ///
    /// # Errors
    /// A seat outside the engine's.
    pub fn drop_cross(&mut self, slot: usize) -> Result<(), WhisperError> {
        *self
            .cross_ready
            .get_mut(slot)
            .ok_or(WhisperError::Invalid("a seat outside the engine's"))? = false;
        Ok(())
    }

    /// Rounds `count` values of `input` to half precision into `output`.
    fn convert(&self, input: &DeviceBuffer, output: &DeviceBuffer, count: u32) -> R<()> {
        let c = encoder_flash::convert_launch_config(count).ok_or("convert launch")?;
        self.kernels.to_half.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(input), Arg::Ptr(output), Arg::U32(count)],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// The product of `rows` rows of `x` (half precision, `w.k` columns) with `w`, into `out` as the flags say (see
    /// `f16_gemm`): `segment_rows` rows of the product to a segment, segments `segment_stride` values apart.
    fn gemm(
        &self,
        x: &DeviceBuffer,
        w: &Mat,
        out: Arg<'_>,
        rows: u32,
        flags: u32,
        segments: (u32, u32),
    ) -> R<()> {
        launch_product(
            &Products {
                product: &self.kernels.product,
                wide: self.kernels.wide.as_ref(),
                matvec: &self.kernels.matvec,
            },
            &self.stream,
            &Weights {
                w: &w.w,
                bias: w.bias.as_ref(),
                k: w.k,
                n: w.n,
            },
            x,
            out,
            rows,
            flags,
            segments,
        )
    }

    /// A product of `rows` rows of `input` (`f32`, `w.k` columns) with `w`, into `out` (`f32`, `w.n` columns).
    fn product(
        &self,
        input: &DeviceBuffer,
        w: &Mat,
        out: &DeviceBuffer,
        rows: u32,
        gelu: bool,
    ) -> R<()> {
        self.convert(input, &self.input_half, rows * w.k)?;
        let flags = if gelu { f16_gemm::FLAG_GELU } else { 0 };
        self.gemm(&self.input_half, w, Arg::Ptr(out), rows, flags, (w.n, 0))
    }

    fn layer_norm(
        &self,
        x: &DeviceBuffer,
        n: &Norm,
        y: &DeviceBuffer,
        rows: u32,
        width: u32,
    ) -> R<()> {
        self.layer_norm_with(&self.kernels.layer_norm, x, n, y, rows, width)
    }

    /// The LayerNorm of `x` into `y` rounded to half precision: a product's input.
    fn layer_norm_half(
        &self,
        x: &DeviceBuffer,
        n: &Norm,
        y: &DeviceBuffer,
        rows: u32,
        width: u32,
    ) -> R<()> {
        self.layer_norm_with(&self.kernels.layer_norm_half, x, n, y, rows, width)
    }

    fn layer_norm_with(
        &self,
        kernel: &Function,
        x: &DeviceBuffer,
        n: &Norm,
        y: &DeviceBuffer,
        rows: u32,
        width: u32,
    ) -> R<()> {
        let c = whisper_kernels::layer_norm_launch_config(rows).ok_or("layer norm launch")?;
        kernel.launch(
            c.grid,
            c.block,
            0,
            &[
                Arg::Ptr(x),
                Arg::Ptr(&n.gain),
                Arg::Ptr(&n.bias),
                Arg::Ptr(y),
                Arg::U32(width),
                f(NVIDIA_WHISPER_NORM_EPSILON),
            ],
            Some(&self.stream),
        )?;
        Ok(())
    }

    fn add(&self, a: &DeviceBuffer, b: &DeviceBuffer, count: u32) -> R<()> {
        let c = elementwise::launch_config(count).ok_or("add launch")?;
        self.kernels.residual.launch(
            c.grid,
            c.block,
            0,
            &[Arg::Ptr(a), Arg::Ptr(b), Arg::Ptr(a), Arg::U32(count)],
            Some(&self.stream),
        )?;
        Ok(())
    }

    /// **Runs the encoder on one window** (`bins` by `frames` log-mel values, bin-major) into the seat's cross region and
    /// answers the cross positions written.
    ///
    /// # Errors
    /// [`WhisperError::Busy`] for a seat that holds a cross region, [`WhisperError::Invalid`] for a seat or a window the
    /// model does not take, or a driver failure (which leaves the seat with no cross region).
    #[allow(clippy::too_many_lines)]
    pub fn encode_features(
        &mut self,
        slot: usize,
        bins: usize,
        frames: usize,
        mel: &[f32],
    ) -> Result<usize, WhisperError> {
        if slot >= self.seats {
            return Err(WhisperError::Invalid("a seat outside the engine's"));
        }
        if self.cross_ready[slot] {
            return Err(WhisperError::Busy("a seat that holds a cross region"));
        }
        if bins != self.shape.mel_bins
            || frames != self.shape.frames()
            || mel.len() != bins * frames
        {
            return Err(WhisperError::Invalid(
                "a window of another shape than the model's",
            ));
        }
        self.report_timing();
        let began = std::time::Instant::now();
        let result = self.encode_window(slot, mel);
        self.note_timing(|t| t.encode += began.elapsed());
        if result.is_err() {
            self.cross_ready[slot] = false;
        }
        result?;
        self.cross_ready[slot] = true;
        Ok(self.shape.audio_context)
    }

    #[allow(clippy::too_many_lines)]
    fn encode_window(&self, slot: usize, mel: &[f32]) -> R<()> {
        let s = &self.encoder;
        let (da, p, frames) = (
            u32::try_from(self.shape.audio_state).map_err(fail)?,
            u32::try_from(self.shape.audio_context).map_err(fail)?,
            u32::try_from(self.shape.frames()).map_err(fail)?,
        );
        s.mel
            .write(
                &mel.iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
            .map_err(fail)?;
        let im2col = |input: &DeviceBuffer,
                      channels: u32,
                      steps: u32,
                      stride: u32,
                      positions: u32,
                      cs: u32,
                      ps: u32,
                      real: u32|
         -> R<()> {
            let total = steps * channels * 3;
            self.kernels.im2col.launch(
                [total.div_ceil(256), 1, 1],
                [256, 1, 1],
                0,
                &[
                    Arg::Ptr(input),
                    Arg::Ptr(&s.col),
                    Arg::U32(channels),
                    Arg::U32(steps),
                    Arg::U32(stride),
                    Arg::U32(positions),
                    Arg::U32(cs),
                    Arg::U32(ps),
                    Arg::U32(real),
                ],
                Some(&self.stream),
            )?;
            Ok(())
        };
        // conv1: mel bins (channel-major input) to d, stride 1, GELU
        im2col(
            &s.mel,
            self.conv1_channels,
            frames,
            1,
            frames,
            frames,
            1,
            u32::try_from(self.shape.mel_bins).map_err(fail)?,
        )?;
        self.product(&s.col, &self.conv1, &s.x1, frames, true)?;
        // conv2: d to d over the frame-major output, stride 2, GELU
        im2col(&s.x1, da, p, 2, frames, 1, da, da)?;
        self.product(&s.col, &self.conv2, &s.x, p, true)?;
        self.add(&s.x, &self.encoder_positions, p * da)?;
        let heads = u32::try_from(self.shape.audio_heads).map_err(fail)?;
        for layer in &self.encoder_layers {
            self.layer_norm_half(&s.x, &layer.attn_ln, &self.input_half, p, da)?;
            self.gemm(
                &self.input_half,
                &layer.attn.qkv,
                Arg::Ptr(&s.qkv_half),
                p,
                f16_gemm::FLAG_HALF_OUT,
                (da, p * da),
            )?;
            let plane_bytes = (p * da * 2) as usize;
            let queries = s.qkv_half.view(0, plane_bytes).map_err(fail)?;
            let keys = s.qkv_half.view(plane_bytes, plane_bytes).map_err(fail)?;
            let values = s
                .qkv_half
                .view(2 * plane_bytes, plane_bytes)
                .map_err(fail)?;
            let a = encoder_flash::flash_launch_config(p, heads).ok_or("flash launch")?;
            self.kernels.flash.launch(
                a.grid,
                a.block,
                0,
                &[
                    Arg::View(&queries),
                    Arg::View(&keys),
                    Arg::View(&values),
                    Arg::Ptr(&self.input_half),
                    Arg::U32(p),
                    Arg::U32(heads),
                    Arg::U32(heads),
                    Arg::U32(0),
                    Arg::U32(NO_RADIUS),
                    f(1.0 / (HEAD_DIM as f32).sqrt()),
                    Arg::U32(0),
                ],
                Some(&self.stream),
            )?;
            self.gemm(
                &self.input_half,
                &layer.attn.out,
                Arg::Ptr(&s.x),
                p,
                f16_gemm::FLAG_ACCUMULATE,
                (da, 0),
            )?;
            self.layer_norm_half(&s.x, &layer.mlp_ln, &self.input_half, p, da)?;
            self.gemm(
                &self.input_half,
                &layer.up,
                Arg::Ptr(&s.ff),
                p,
                f16_gemm::FLAG_GELU | f16_gemm::FLAG_HALF_OUT,
                (layer.up.n, 0),
            )?;
            self.gemm(
                &s.ff,
                &layer.down,
                Arg::Ptr(&s.x),
                p,
                f16_gemm::FLAG_ACCUMULATE,
                (da, 0),
            )?;
        }
        self.layer_norm(&s.x, &self.ln_post, &s.out, p, da)?;
        self.convert(&s.out, &self.input_half, p * da)?;
        // every decoder layer's cross keys (no bias) and values into the seat's region
        let dt = u32::try_from(self.shape.text_state).map_err(fail)?;
        let plane = self.shape.audio_context * self.shape.text_state * 2;
        let seat_bytes = usize::try_from(self.shape.cross_region_bytes()).map_err(fail)?;
        for (l, layer) in self.decoder_layers.iter().enumerate() {
            let view = self
                .cross
                .view(slot * seat_bytes + l * 2 * plane, 2 * plane)
                .map_err(fail)?;
            self.gemm(
                &self.input_half,
                &layer.cross.kv,
                Arg::View(&view),
                p,
                f16_gemm::FLAG_HALF_OUT,
                (dt, p * dt),
            )?;
        }
        self.card.synchronize().map_err(fail)?;
        Ok(())
    }

    /// **One decoder step.** `rows` are grouped by seat, `per_seat` consecutive rows each (1 for decode rows, a chunk's
    /// length for a prompt: one seat's tokens at consecutive positions); a seat must hold a cross region. The logits are
    /// left for [`Self::logits`]: every row for `per_seat == 1`, each seat's last row otherwise.
    ///
    /// # Errors
    /// More rows than the engine's, rows not a multiple of `per_seat`, a chunk that is not one seat's consecutive
    /// positions, a seat without a cross region or outside the engine's, a position past the text context, a token
    /// outside the vocabulary, or a driver refusal.
    #[allow(clippy::too_many_lines)]
    pub fn step(&mut self, rows: &[StepRow], per_seat: usize) -> Result<(), WhisperError> {
        if rows.is_empty()
            || per_seat == 0
            || !rows.len().is_multiple_of(per_seat)
            || rows.len() > self.max_rows
        {
            return Err(WhisperError::Invalid(
                "rows that do not fit a step of this engine",
            ));
        }
        for row in rows {
            if row.slot as usize >= self.seats
                || row.position as usize >= self.shape.text_context
                || row.token as usize >= self.shape.vocabulary
            {
                return Err(WhisperError::Invalid(
                    "a row outside the engine's seats, context or vocabulary",
                ));
            }
            if !self.cross_ready[row.slot as usize] {
                return Err(WhisperError::Invalid("a seat that holds no cross region"));
            }
        }
        for chunk in rows.chunks(per_seat) {
            if chunk
                .windows(2)
                .any(|w| w[1].slot != w[0].slot || w[1].position != w[0].position + 1)
            {
                return Err(WhisperError::Invalid(
                    "a chunk that is not one seat's tokens at consecutive positions",
                ));
            }
        }
        let began = std::time::Instant::now();
        self.run_step(rows, per_seat)?;
        self.note_timing(|t| {
            t.steps += began.elapsed();
            t.step_count += 1;
        });
        self.last_per_seat = per_seat;
        self.last_rows = rows.len();
        Ok(())
    }

    /// Runs one step: the rows' inputs go to the card, then the step's launches run as the recorded graph of this row
    /// count when decode rows are stepped (recorded at the first such step, the same launches and the same bits), else
    /// directly.
    fn run_step(&mut self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let began = std::time::Instant::now();
        self.write_inputs(rows, per_seat)?;
        self.note_timing(|t| t.inputs += began.elapsed());
        let began = std::time::Instant::now();
        let m = u32::try_from(rows.len()).map_err(fail)?;
        if !self.graph_set.enabled() || per_seat != 1 {
            self.launches(m, per_seat)?;
        } else if !(self.graph_set.contains(m) || self.record_graph(m)?)
            || !self.graph_set.launch(m, &self.stream).map_err(fail)?
        {
            self.graph_set.note_eager_step();
            self.launches(m, 1)?;
        }
        self.note_timing(|t| t.launched += began.elapsed());
        self.card.synchronize().map_err(fail)?;
        Ok(())
    }

    /// Records the decode graph of `m` rows when the card has room for it; answers whether it is recorded.
    fn record_graph(&mut self, m: u32) -> R<bool> {
        if !self.graph_set.worth_capturing(&self.card, m)? {
            return Ok(false);
        }
        let Some(capture) = self.stream.begin_capture().map_err(fail)? else {
            // the capture was skipped: nothing is recorded and the step launches its kernels directly
            return Ok(false);
        };
        let launched = self.launches(m, 1);
        let template = capture.end();
        launched?;
        self.graph_set
            .admit(&self.card, m, 0, template.map_err(fail)?)
    }

    /// Writes the inputs of a step: the tokens, seats, positions, key counts, position-table rows and, for chunks, the
    /// rows whose logits are asked for.
    fn write_inputs(&self, rows: &[StepRow], per_seat: usize) -> R<()> {
        let s = &self.decoder;
        s.ids
            .write(&u32s(&rows.iter().map(|r| r.token).collect::<Vec<_>>()))
            .map_err(fail)?;
        s.slots
            .write(&u32s(&rows.iter().map(|r| r.slot).collect::<Vec<_>>()))
            .map_err(fail)?;
        s.positions
            .write(&u32s(&rows.iter().map(|r| r.position).collect::<Vec<_>>()))
            .map_err(fail)?;
        s.lens
            .write(&u32s(
                &rows.iter().map(|r| r.position + 1).collect::<Vec<_>>(),
            ))
            .map_err(fail)?;
        let mut pos_rows = Vec::with_capacity(rows.len() * self.shape.text_state * 4);
        for r in rows {
            let from = r.position as usize * self.shape.text_state;
            for v in &self.decoder_positions[from..from + self.shape.text_state] {
                pos_rows.extend_from_slice(&v.to_le_bytes());
            }
        }
        s.pos_rows.write(&pos_rows).map_err(fail)?;
        if per_seat > 1 {
            let chosen: Vec<u32> = (0..rows.len() / per_seat)
                .map(|i| (i * per_seat + per_seat - 1) as u32)
                .collect();
            s.last_rows.write(&u32s(&chosen)).map_err(fail)?;
        }
        Ok(())
    }

    /// Queues one step's launches for `m` rows of `per_seat` a seat on the engine's stream: they depend on `m` and
    /// `per_seat` alone, the inputs being read from the card, so a recording of them serves every step of that shape.
    #[allow(clippy::too_many_lines)]
    fn launches(&self, m: u32, per_seat: usize) -> R<()> {
        let s = &self.decoder;
        let dt = u32::try_from(self.shape.text_state).map_err(fail)?;
        let heads = u32::try_from(self.shape.text_heads).map_err(fail)?;
        // x = embedding[token] + position row
        let g = whisper_kernels::gather_launch_config(m, dt).ok_or("gather launch")?;
        self.kernels.gather.launch(
            g.grid,
            g.block,
            0,
            &[
                Arg::Ptr(&self.embedding),
                Arg::Ptr(&s.ids),
                Arg::Ptr(&s.x),
                Arg::U32(dt),
                Arg::U32(u32::try_from(self.shape.vocabulary).map_err(fail)?),
            ],
            Some(&self.stream),
        )?;
        self.add(&s.x, &s.pos_rows, m * dt)?;
        let cache_elements =
            u32::try_from(self.shape.text_context * self.shape.text_state).map_err(fail)?;
        let cross_stride = u32::try_from(
            self.shape.text_layers * 2 * self.shape.audio_context * self.shape.text_state,
        )
        .map_err(fail)?;
        let plane = self.shape.audio_context * self.shape.text_state * 2;
        let audio_context = u32::try_from(self.shape.audio_context).map_err(fail)?;
        let scale = 1.0 / (HEAD_DIM as f32).sqrt();
        let half_hidden = &self.input_half;
        let segment = u32::try_from(self.decoder_segment()).map_err(fail)?;
        let qkv_views = [
            s.qkv.view(0, segment as usize * 4).map_err(fail)?,
            s.qkv
                .view(segment as usize * 4, segment as usize * 4)
                .map_err(fail)?,
            s.qkv
                .view(2 * segment as usize * 4, segment as usize * 4)
                .map_err(fail)?,
        ];
        let [queries, new_keys, new_values] = &qkv_views;
        for (l, layer) in self.decoder_layers.iter().enumerate() {
            // self-attention over the seat's cache, the chunk's own rows included
            self.layer_norm_half(&s.x, &layer.attn_ln, half_hidden, m, dt)?;
            self.gemm(
                half_hidden,
                &layer.qkv,
                Arg::Ptr(&s.qkv),
                m,
                0,
                (dt, segment),
            )?;
            self.kernels.kv_store.launch(
                [dt.div_ceil(256), m, 2],
                [256, 1, 1],
                0,
                &[
                    Arg::View(new_keys),
                    Arg::View(new_values),
                    Arg::Ptr(&self.self_keys[l]),
                    Arg::Ptr(&self.self_values[l]),
                    Arg::Ptr(&s.slots),
                    Arg::Ptr(&s.positions),
                    Arg::U32(dt),
                    Arg::U32(cache_elements),
                ],
                Some(&self.stream),
            )?;
            let c =
                whisper_kernels::kv_attention_launch_config(m, heads).ok_or("attention launch")?;
            self.kernels.ring.launch(
                c.grid,
                c.block,
                0,
                &[
                    Arg::View(queries),
                    Arg::Ptr(&self.self_keys[l]),
                    Arg::Ptr(&self.self_values[l]),
                    Arg::Ptr(&s.slots),
                    Arg::Ptr(&s.lens),
                    Arg::Ptr(&s.attended),
                    Arg::U32(heads),
                    Arg::U32(cache_elements),
                    f(scale),
                ],
                Some(&self.stream),
            )?;
            self.gemm(
                &s.attended,
                &layer.attn_out,
                Arg::Ptr(&s.x),
                m,
                f16_gemm::FLAG_ACCUMULATE,
                (dt, 0),
            )?;
            // cross-attention over the seat's region
            self.layer_norm_half(&s.x, &layer.cross_ln, half_hidden, m, dt)?;
            self.gemm(
                half_hidden,
                &layer.cross.query,
                Arg::Ptr(&s.q),
                m,
                0,
                (dt, 0),
            )?;
            let keys = self
                .cross
                .view((l * 2) * plane, self.cross.len() - (l * 2) * plane)
                .map_err(fail)?;
            let values = self
                .cross
                .view((l * 2 + 1) * plane, self.cross.len() - (l * 2 + 1) * plane)
                .map_err(fail)?;
            let attended =
                whisper_kernels::kv_attend_launch_config(m, heads).ok_or("attention launch")?;
            if self.cross_ring {
                self.kernels.ring.launch(
                    attended.grid,
                    attended.block,
                    0,
                    &[
                        Arg::Ptr(&s.q),
                        Arg::View(&keys),
                        Arg::View(&values),
                        Arg::Ptr(&s.slots),
                        Arg::Ptr(&s.cross_lens),
                        Arg::Ptr(&s.attended),
                        Arg::U32(heads),
                        Arg::U32(cross_stride),
                        f(scale),
                    ],
                    Some(&self.stream),
                )?;
            } else {
                let keys_scored = whisper_kernels::kv_scores_launch_config(m, heads, audio_context)
                    .ok_or("scores launch")?;
                self.kernels.scores.launch(
                    keys_scored.grid,
                    keys_scored.block,
                    0,
                    &[
                        Arg::Ptr(&s.q),
                        Arg::View(&keys),
                        Arg::Ptr(&s.slots),
                        Arg::Ptr(&s.cross_lens),
                        Arg::Ptr(&s.scores),
                        Arg::U32(heads),
                        Arg::U32(cross_stride),
                        Arg::U32(audio_context),
                        f(scale),
                    ],
                    Some(&self.stream),
                )?;
                self.kernels.attend.launch(
                    attended.grid,
                    attended.block,
                    0,
                    &[
                        Arg::View(&values),
                        Arg::Ptr(&s.slots),
                        Arg::Ptr(&s.cross_lens),
                        Arg::Ptr(&s.scores),
                        Arg::Ptr(&s.attended),
                        Arg::U32(heads),
                        Arg::U32(cross_stride),
                        Arg::U32(audio_context),
                    ],
                    Some(&self.stream),
                )?;
            }
            self.gemm(
                &s.attended,
                &layer.cross.out,
                Arg::Ptr(&s.x),
                m,
                f16_gemm::FLAG_ACCUMULATE,
                (dt, 0),
            )?;
            // the MLP
            self.layer_norm_half(&s.x, &layer.mlp_ln, half_hidden, m, dt)?;
            self.gemm(
                half_hidden,
                &layer.up,
                Arg::Ptr(&s.ff_half),
                m,
                f16_gemm::FLAG_GELU | f16_gemm::FLAG_HALF_OUT,
                (layer.up.n, 0),
            )?;
            self.gemm(
                &s.ff_half,
                &layer.down,
                Arg::Ptr(&s.x),
                m,
                f16_gemm::FLAG_ACCUMULATE,
                (dt, 0),
            )?;
        }
        self.layer_norm(&s.x, &self.decoder_ln, &s.h, m, dt)?;
        // the rows whose logits are asked for: every row, or each seat's last
        let (input, out_rows): (&DeviceBuffer, u32) = if per_seat == 1 {
            (&s.h, m)
        } else {
            let chosen = m / u32::try_from(per_seat).map_err(fail)?;
            let g = whisper_kernels::gather_launch_config(chosen, dt).ok_or("rows launch")?;
            self.kernels.rows_gather.launch(
                g.grid,
                g.block,
                0,
                &[
                    Arg::Ptr(&s.h),
                    Arg::Ptr(&s.last),
                    Arg::Ptr(&s.last_rows),
                    Arg::U32(dt),
                ],
                Some(&self.stream),
            )?;
            (&s.last, chosen)
        };
        self.product(input, &self.head, &s.logits, out_rows, false)
    }

    /// The logits row of step row `row` (the vocabulary's values).
    ///
    /// # Errors
    /// A row without logits (inside a prompt chunk) or past the last step.
    pub fn logits(&self, row: usize) -> R<Vec<f32>> {
        if row >= self.last_rows {
            return Err(EngineError(format!(
                "row {row} is past the last step's {} rows",
                self.last_rows
            )));
        }
        let per = self.last_per_seat;
        let index = if per > 1 {
            if row % per != per - 1 {
                return Err(EngineError(format!(
                    "row {row} has no logits: the last step carried {per} rows a seat and answers each seat's last"
                )));
            }
            row / per
        } else {
            row
        };
        let began = std::time::Instant::now();
        let mut bytes = vec![0u8; self.shape.vocabulary * 4];
        self.decoder
            .logits
            .view(index * self.shape.vocabulary * 4, self.shape.vocabulary * 4)
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        self.note_timing(|t| {
            t.copies += began.elapsed();
            t.row_count += 1;
        });
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }

    /// **The greedy pick of each of the first `rows` rows of the last decode step**, made on the card
    /// (`GreedyPickRepr::of_row`: the lowest index holding the largest value, the count above negative infinity, the
    /// value's bits, zero), so the logits do not cross.
    ///
    /// # Errors
    /// A step that carried more than one row a seat, more rows than the step had, or a driver refusal.
    pub fn greedy_picks(&self, rows: usize) -> R<Vec<[u32; 4]>> {
        if self.last_per_seat != 1 || rows > self.last_rows {
            return Err(EngineError(format!(
                "{rows} picks of a step that carried {} rows of {} a seat",
                self.last_rows, self.last_per_seat
            )));
        }
        if rows == 0 {
            return Ok(Vec::new());
        }
        let launch = greedy_pick::launch_config(u32::try_from(rows).map_err(fail)?)
            .ok_or("greedy pick launch")?;
        self.kernels.greedy_pick.launch(
            launch.grid,
            launch.block,
            0,
            &[
                Arg::Ptr(&self.decoder.logits),
                Arg::Ptr(&self.decoder.picked),
                Arg::U32(u32::try_from(self.shape.vocabulary).map_err(fail)?),
            ],
            Some(&self.stream),
        )?;
        self.stream.synchronize().map_err(fail)?;
        let mut bytes = vec![0u8; 16 * rows];
        self.decoder
            .picked
            .view(0, 16 * rows)
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        Ok(bytes
            .as_chunks::<16>()
            .0
            .iter()
            .map(|record| {
                let word = |at: usize| {
                    u32::from_le_bytes([record[at], record[at + 1], record[at + 2], record[at + 3]])
                };
                [word(0), word(4), word(8), word(12)]
            })
            .collect())
    }

    /// The logits of the first `into.len()` rows of the last decode step in one copy, row `j` into `into[j]` (one
    /// vocabulary wide each), bit for bit [`Self::logits`]`(j)`.
    ///
    /// # Errors
    /// A step that carried more than one row a seat, more rows than the step had, a destination of another width, or a
    /// driver refusal.
    pub fn logits_into(&self, into: &mut [&mut [f32]]) -> R<()> {
        let (rows, width) = (into.len(), self.shape.vocabulary);
        if self.last_per_seat != 1 || rows > self.last_rows {
            return Err(EngineError(format!(
                "{rows} logits rows of a step that carried {} rows of {} a seat",
                self.last_rows, self.last_per_seat
            )));
        }
        if into.iter().any(|row| row.len() != width) {
            return Err(EngineError(format!(
                "a logits destination of another width than the vocabulary's {width}"
            )));
        }
        if rows == 0 {
            return Ok(());
        }
        let began = std::time::Instant::now();
        let mut bytes = vec![0u8; rows * width * 4];
        self.decoder
            .logits
            .view(0, bytes.len())
            .map_err(fail)?
            .read(&mut bytes)
            .map_err(fail)?;
        self.note_timing(|t| {
            t.copies += began.elapsed();
            t.row_count += u32::try_from(rows).unwrap_or(u32::MAX);
        });
        for (destination, row) in into.iter_mut().zip(bytes.chunks_exact(width * 4)) {
            for (value, c) in destination.iter_mut().zip(row.as_chunks::<4>().0) {
                *value = f32::from_le_bytes(*c);
            }
        }
        Ok(())
    }

    fn note_timing(&self, change: impl FnOnce(&mut EngineTiming)) {
        let mut t = self.spent.get();
        change(&mut t);
        self.spent.set(t);
    }

    /// The engine's wall time since the previous call, under `--diagnostics nvidia-whisper-timing` (a developer
    /// diagnostic).
    fn report_timing(&self) {
        let t = self.spent.replace(EngineTiming::default());
        if crate::diagnostics::whisper_timing_on() && t.step_count > 0 {
            eprintln!(
                "tenta whisper nvidia engine encode_ms={:.1} steps={} step_ms={:.1} (inputs_ms={:.1} launch_ms={:.1}) logits_rows={} copy_ms={:.1}",
                t.encode.as_secs_f64() * 1e3,
                t.step_count,
                t.steps.as_secs_f64() * 1e3,
                t.inputs.as_secs_f64() * 1e3,
                t.launched.as_secs_f64() * 1e3,
                t.row_count,
                t.copies.as_secs_f64() * 1e3,
            );
        }
    }

    /// The encoder's last output (`audio_context` by `audio_state`, `f32`) of the most recent window, for checks.
    ///
    /// # Errors
    /// A driver refusal.
    pub fn read_encoder_output(&self) -> R<Vec<f32>> {
        let n = self.shape.audio_context * self.shape.audio_state;
        let mut bytes = vec![0u8; n * 4];
        self.encoder.out.read(&mut bytes).map_err(fail)?;
        Ok(bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect())
    }
}
