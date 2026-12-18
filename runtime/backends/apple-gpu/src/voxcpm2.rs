// =============================================================================
// File: voxcpm2.rs
// Description: VoxCPM2 on Metal (ADR-0071): the seats' two LMs, the local encoder, the DiT's flow and the streaming VAE decoder, a patch of every speaking seat a round; the products are the backend's shared resident products, the rest voxcpm2.metal.
// Example: let mut engine = VoxEngine::new(&device, dims, arena, &planes, room)?; let seat = engine.acquire()?; engine.prefill_rows(&device, arena, &[(seat, &prompt, &request)])?; let patches = engine.step(&device, &rows)?;
// =============================================================================

//! **The weights** lie in one arena under the release's own names: every product whose columns are whole 256-wide
//! steps reads the resident Q8 step (ADR-0016, rows interleaved by 32) or half plane through the shared decode tile or
//! prompt product (`KernelSet::gemv_nax_decode`, `gemm_mpp_f16`, which give a row the same bits at any row count);
//! the 64-wide in-projections are dequantised once to `f32`, the VAE's weight-normed planes folded once
//! (`tenta_tts::voxcpm2::tables`). A layer's `q`, `k`, `v` planes and its `gate`, `up` planes lie side by side in the
//! arena, so each triple or pair is one product.
//!
//! **A seat** holds both LMs' keys and values (half) in the key arena and, in the state arena, its stream state:
//! the base LM's and the residual LM's last rows, the last patch and the VAE's left contexts
//! (`tenta_tts::voxcpm2::stream_state`, frame-major). A round's rows are the speaking seats; every kernel works a row
//! from its own inputs, so a seat's patch is the same alone and beside any others.

use std::collections::BTreeMap;

use crate::device::{
    MetalBatch, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
    MetalViewMut,
};
use crate::error::MetalError;
use crate::kernels::KernelSet;
use crate::shape::{BlockFormat, GemmShape, GemvShape};
use tenta_tts::voxcpm2::MOST_PROMPT;
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_tts::voxcpm2::layout::{Position, SpecialTokens, SpeechPrompt};
use tenta_tts::voxcpm2::stream_state::{self, ContextOf, DILATIONS, KERNEL, VaeShape};
use tenta_tts::voxcpm2::tables;

use crate::refusal::{AppleRefusal, AppleResult};
use tenta_pool_runtime::speech_seats;

mod words;

/// The Metal source of VoxCPM2's own kernels.
pub(crate) const VOXCPM2_SOURCE: &str = include_str!("voxcpm2.metal");

/// The most seats one round steps (`step_speech_rows`'s row ceiling, group 51's own).
pub(crate) const MOST_SEATS: usize = tenta_device::plugin::repr::SPEECH_STEP_MAX_ROWS;
/// A product of at most this many rows runs the decode tile, past it the prompt product (the same bits).
const DECODE_TILE_ROWS: usize = 32;
/// **A product of at most this many output values (rows times the plane's rows) runs the decode tile at any row
/// count** (the same bits as the prompt product, `the_affine_decode_tile_writes_the_bits_of_the_prompt_product` (the Q8 step at 191 to 194 rows) and
/// `the_prompt_product_and_the_decode_tile_sum_in_one_order_for_the_resident_formats` hold them): VoxCPM2's local planes
/// are short and wide (1,024 to 8,192 rows), so the prompt product's grid of 64-row tiles leaves most of the M5 Max's 40
/// cores idle and each walks the whole of K alone, where the decode tile splits K. Measured on the M5 Max at the local
/// and LM shapes from 44 to 352 rows (`vox_q8step_gemm_scan`, a working set past the system cache, diagnostic): the
/// tile ran 1,024 x 4,096 at 176 rows in 55.9 against 88.0 us, 1,280 x 1,024 in 22.1 against 27.9, 2,560 x 2,048 at
/// 88 rows in 43.5 against 62.8, and stopped winning between 270K and 340K values (2,048 x 2,048 at 176 rows 59.5
/// against 54.5, 8,192 x 1,024 at 64 rows 45.3 against 40.0).
const DECODE_TILE_VALUES: usize = 294_912;
/// The frames of one seat a threadgroup of `vox_depthwise` convolves (its `DEPTHWISE_FRAMES`), and the widest dilation
/// its staged rows hold (`DEPTHWISE_MOST_DILATION`).
const DEPTHWISE_FRAMES: usize = 32;
const DEPTHWISE_MOST_DILATION: usize = 9;
/// The head width every attention kernel of the engine is written for (`vox_attend*`, `vox_rope_kv*`: 32 lanes of four).
const ATTENTION_HEAD_WIDTH: usize = 128;
/// The bytes a round's and a prompt's records take past the time rows (seat rows, block lists, step records).
const RECORDS_BESIDE_TIME_ROWS: usize = 4 << 20;

pub(crate) fn invalid(reason: impl Into<String>) -> MetalError {
    MetalError::InvalidShape {
        kernel: "voxcpm2",
        reason: reason.into(),
    }
}

fn narrow(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} is past a kernel word")))
}

/// **One MiniCPM-4 stack's shape.**
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxStack {
    /// The tensors' stem in the release (`tslm`, `ralm`, `locenc`, `locdit`).
    pub stem: String,
    pub layers: usize,
    pub width: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub ffn: usize,
    pub eps: f32,
    pub rope: bool,
}

impl VoxStack {
    const fn q_width(&self) -> usize {
        self.heads * self.head_dim
    }
    const fn kv_width(&self) -> usize {
        self.kv_heads * self.head_dim
    }
    const fn qkv_width(&self) -> usize {
        self.q_width() + 2 * self.kv_width()
    }
}

/// **The model's shape**, as the release declares it.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxDims {
    pub vocab: usize,
    pub base: VoxStack,
    pub residual: VoxStack,
    pub encoder: VoxStack,
    pub dit: VoxStack,
    pub latent: usize,
    pub frames: usize,
    pub fsq: usize,
    pub fsq_scale: f32,
    pub rope_theta: f32,
    pub vae: VaeShape,
    /// The VAE encoder's first width and its blocks' strides (a reference's patch is `frames · Π rates` samples).
    pub encoder_dim: usize,
    pub encoder_rates: Vec<usize>,
    /// The sample-rate condition's bucket and the buckets of its tables.
    pub sr_bucket: usize,
    pub sr_buckets: usize,
    pub max_positions: usize,
    /// The rates of the samples a patch writes and of a reference's input, in Hz.
    pub out_rate: u32,
    pub reference_rate: u32,
    /// The prompt's markers and the token that closes the audio (never written by the prompt layout).
    pub special: SpecialTokens,
    pub audio_end: u32,
    /// The release's guidance (`voxcpm2.inference_cfg`).
    pub cfg: f32,
}

impl VoxDims {
    pub(crate) const fn patch_values(&self) -> usize {
        self.latent * self.frames
    }
    pub(crate) fn patch_samples(&self) -> usize {
        self.frames * self.vae.samples_per_frame()
    }
}

/// How a plane of the arena is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneForm {
    /// ADR-0016's resident Q8 step, rows interleaved by `1 << shift`.
    Q8Step {
        shift: u32,
    },
    /// The release's own `Q8_0` blocks (a plane of no whole 256-wide step).
    Q8_0,
    F16,
    F32,
}

/// **Where a plane lies in the arena**, its form and its matrix shape (`rows × cols`; a vector is one row).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PlaneAt {
    pub offset: usize,
    pub bytes: usize,
    pub form: PlaneForm,
    pub rows: usize,
    pub cols: usize,
}

/// A product the shared kernels run.
#[derive(Clone, Copy, Debug)]
struct Product {
    offset: usize,
    bytes: usize,
    format: BlockFormat,
    shift: u32,
    rows: usize,
    cols: usize,
}

/// A run of `f32` values in a buffer, by byte offset.
#[derive(Clone, Copy, Debug)]
struct Floats {
    slot: usize,
    offset: usize,
    count: usize,
}

struct LayerPlanes {
    attn_norm: Floats,
    qkv: Product,
    o: Product,
    ffn_norm: Floats,
    gate_up: Product,
    down: Product,
}

struct StackPlanes {
    dims: VoxStack,
    layers: Vec<LayerPlanes>,
    output_norm: Floats,
}

/// A linear layer: its product and its bias.
#[derive(Clone, Copy)]
struct Linear {
    product: Product,
    bias: Floats,
}

/// A 64-wide in-projection, dequantised.
#[derive(Clone, Copy)]
struct SmallLinear {
    weight: Floats,
    bias: Floats,
    rows: usize,
    cols: usize,
}

struct UnitPlanes {
    alpha_in: Floats,
    dw: Floats,
    dw_bias: Floats,
    alpha_mid: Floats,
    mix: Floats,
    mix_bias: Floats,
    dilation: usize,
    context: usize,
}

struct BlockPlanes {
    inputs: usize,
    outputs: usize,
    stride: usize,
    scale: Floats,
    shift: Floats,
    alpha: Floats,
    up: Floats,
    up_bias: Floats,
    up_context: usize,
    units: Vec<UnitPlanes>,
}

struct VaePlanes {
    first: Floats,
    first_bias: Floats,
    first_context: usize,
    widen: Floats,
    widen_bias: Floats,
    blocks: Vec<BlockPlanes>,
    last_alpha: Floats,
    last: Floats,
    last_bias: f32,
    last_context: usize,
    last_channels: usize,
}

/// A strided causal convolution of the VAE encoder, run as gathered rows (`vox_im2col`) through the f32 product: its
/// weight `outputs × row`, a row's taps input-major and zero past `inputs · kernel`.
#[derive(Clone, Copy)]
struct Conv {
    weight: Floats,
    bias: Floats,
    inputs: usize,
    outputs: usize,
    kernel: usize,
    stride: usize,
    pad: usize,
    row: usize,
}

struct DownPlanes {
    channels: usize,
    units: Vec<UnitPlanes>,
    alpha: Floats,
    down: Conv,
}

/// **The VAE encoder**, which makes a reference recording's latents.
struct ReferencePlanes {
    first: Conv,
    blocks: Vec<DownPlanes>,
    mu: Conv,
}

struct Planes {
    embed: Product,
    base: StackPlanes,
    residual: StackPlanes,
    encoder: StackPlanes,
    dit: StackPlanes,
    rope: Floats,
    enc_in: SmallLinear,
    cls: Floats,
    enc_to_lm: Linear,
    lm_to_dit: Linear,
    res_to_dit: Linear,
    fusion: Linear,
    fsq_in: Linear,
    fsq_out: Linear,
    stop_proj: Linear,
    stop_head: Product,
    dit_in: SmallLinear,
    dit_cond: SmallLinear,
    dit_out: Linear,
    time: [Linear; 2],
    /// `delta_time_mlp(sin(0))`, which every time row adds.
    time_delta: Floats,
    vae: VaePlanes,
    reference: ReferencePlanes,
}

struct Pipes {
    add_norm: MetalPipeline,
    rope_kv: MetalPipeline,
    rope_kv_paged: MetalPipeline,
    attend: MetalPipeline,
    attend_paged: MetalPipeline,
    silu_mul: MetalPipeline,
    bias_act: MetalPipeline,
    small_linear: MetalPipeline,
    q8_rows: MetalPipeline,
    tokens: MetalPipeline,
    scatter: MetalPipeline,
    cfg_euler: MetalPipeline,
    depthwise: MetalPipeline,
    keep_context: MetalPipeline,
    up_gather: MetalPipeline,
    im2col: MetalPipeline,
    last: MetalPipeline,
    gemm: MetalPipeline,
    /// The guard's diagnostic road ([`VoxEngine::with_f32_dit`]): the DiT's products in `f32` over dequantised planes.
    #[cfg(test)]
    f32_dit: Option<F32Dit>,
    #[cfg(test)]
    gemm_ha: MetalPipeline,
}

/// **The DiT's products in `f32`** (ADR-0050 amendment of 2026-12-18, the guard's third check on the Apple GPU, a
/// diagnostic and never a served road): every DiT plane dequantised to `f32` rows in the derived slot, keyed by its
/// place in the arena, and the `f32` simdgroup product over half activations widened exactly.
#[cfg(test)]
struct F32Dit {
    planes: BTreeMap<usize, Floats>,
    zero: Floats,
}

// The engine's buffers, by slot in its set.
const ARENA: usize = 0;
const DERIVED: usize = 1;
const STATE: usize = 2;
const SEG: usize = 3;
const RECORDS: usize = 4;
const HIDDEN: usize = 5;
const XH: usize = 6;
const QKV: usize = 7;
const ATTH: usize = 8;
const DELTA: usize = 9;
const GU: usize = 10;
const FFH: usize = 11;
const OUT: usize = 12;
const AUX: usize = 13;
const AUXH: usize = 14;
const MU: usize = 15;
const COND: usize = 16;
const XTOK: usize = 17;
const XLAT: usize = 18;
const VEL: usize = 19;
const V1: usize = 20;
const V2: usize = 21;
const V3: usize = 22;
const GATHER: usize = 23;
const SAMPLES: usize = 24;
const LOGITS: usize = 25;
const EMB: usize = 26;
const FUSE: usize = 27;
const TIME: usize = 28;
/// Two buffers a kernel binds for an output it is told not to write.
const NOWHERE_F: usize = 29;
const NOWHERE_H: usize = 30;
/// The reference encoder's activations, its gathered rows and its zero left contexts, grown to a call's recording.
const ENC_A: usize = 31;
const ENC_B: usize = 32;
const ENC_C: usize = 33;
const ENC_G: usize = 34;
const ENC_ZERO: usize = 35;
const SLOTS: usize = 36;
/// **The pool's cache buffers**, from here on: a key buffer and a value buffer a layer of the seats' block table, the base
/// LM's layers first, then the residual LM's (`crate::seats`' paging; the buffers the pool's growth re-cuts).
const CACHES: usize = SLOTS;

/// A binding of a dispatch, in its kernel's buffer order: a slot, a byte offset and a length (zero: the rest of the
/// buffer from the offset).
#[derive(Clone, Copy)]
enum Bind {
    Read(usize, usize, usize),
    Write(usize, usize, usize),
}

const fn read(slot: usize) -> Bind {
    Bind::Read(slot, 0, 0)
}
const fn write(slot: usize) -> Bind {
    Bind::Write(slot, 0, 0)
}
const fn floats_read(f: Floats) -> Bind {
    Bind::Read(f.slot, f.offset, f.count * 4)
}
const fn records(offset: usize) -> Bind {
    Bind::Read(RECORDS, offset, 0)
}

fn words(values: &[u32]) -> Vec<u8> {
    let mut block = [0_u32; 16];
    for (slot, value) in block.iter_mut().zip(values) {
        *slot = *value;
    }
    block.iter().flat_map(|word| word.to_le_bytes()).collect()
}

/// Encodes one dispatch of `pipeline` over `bindings` (its buffers in order), then its sixteen words.
fn dispatch<'s, const N: usize>(
    batch: &mut MetalBatch<'s>,
    pipeline: &'s MetalPipeline,
    bindings: [Bind; N],
    params: &[u32],
    groups: [usize; 3],
    threads: [usize; 3],
) -> Result<(), MetalError> {
    let block = words(params);
    let mut reads: Vec<usize> = Vec::new();
    let mut writes: Vec<usize> = Vec::new();
    for bind in &bindings {
        match bind {
            Bind::Read(slot, ..) => {
                if !reads.contains(slot) {
                    reads.push(*slot);
                }
            }
            Bind::Write(slot, ..) => writes.push(*slot),
        }
    }
    batch.encode(move |set| {
        // a sealed arena the engine reads in place stands in for the set's own (`MetalDevice::batch_beside`)
        let external = set.external();
        let (shared, exclusive) = set.slots_listed(&reads, &writes)?;
        let mut exclusive: Vec<Option<&mut MetalBuffer>> =
            exclusive.into_iter().map(Some).collect();
        let mut list = Vec::with_capacity(N + 1);
        for bind in bindings {
            list.push(match bind {
                Bind::Read(slot, offset, length) => {
                    let at = reads
                        .iter()
                        .position(|r| *r == slot)
                        .ok_or_else(|| invalid("a read slot"))?;
                    let buffer = shared
                        .get(at)
                        .copied()
                        .ok_or_else(|| invalid("a read slot"))?;
                    let buffer = match external {
                        Some(arena) if slot == ARENA => arena,
                        _ => buffer,
                    };
                    if offset == 0 && length == 0 {
                        MetalBinding::Read(buffer)
                    } else {
                        let length = if length == 0 {
                            buffer.byte_len().saturating_sub(offset)
                        } else {
                            length
                        };
                        MetalBinding::ReadAt(MetalView::new(buffer, offset, length)?)
                    }
                }
                Bind::Write(slot, offset, length) => {
                    let at = writes
                        .iter()
                        .position(|w| *w == slot)
                        .ok_or_else(|| invalid("a write slot"))?;
                    let buffer = exclusive
                        .get_mut(at)
                        .and_then(Option::take)
                        .ok_or_else(|| invalid("a write slot bound twice"))?;
                    if offset == 0 && length == 0 {
                        MetalBinding::Write(buffer)
                    } else {
                        let length = if length == 0 {
                            buffer.byte_len().saturating_sub(offset)
                        } else {
                            length
                        };
                        MetalBinding::WriteAt(MetalViewMut::new(buffer, offset, length)?)
                    }
                }
            });
        }
        list.push(MetalBinding::Inline(block));
        Ok(MetalDispatch::checked(pipeline, list, groups, threads))
    })
}

/// The rows of one stack's pass: a record a row (`position, cache base, key count, slot`), where the cache is.
struct StackPass {
    rows: usize,
    /// The records' byte offset in [`RECORDS`].
    records: usize,
    /// [`SEG`] for a segment's keys; for a seat's, the first of the stack's cache buffers (a key and a value buffer a
    /// layer, from [`CACHES`]).
    cache: usize,
    /// **The keys are a seat's blocks** (`cache` the stack's first key buffer, a record's base the word of
    /// [`RECORDS`] its block list starts at); else flat in `cache` from a record's base.
    paged: bool,
    /// Elements between one layer's keys and values and the next's, and between a layer's keys and its values.
    layer_stride: usize,
    values_offset: usize,
}

/// **The host's uploads of a call**: records and rows written before the batch is encoded, each 16-byte aligned.
#[derive(Default)]
struct Uploads {
    bytes: Vec<u8>,
}

impl Uploads {
    fn push(&mut self, data: &[u8]) -> usize {
        let at = self.bytes.len().next_multiple_of(16);
        self.bytes.resize(at, 0);
        self.bytes.extend_from_slice(data);
        // a record list is never empty for its binding
        if data.is_empty() {
            self.bytes.extend_from_slice(&[0; 16]);
        }
        at
    }
    fn u32s(&mut self, values: &[u32]) -> usize {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(&bytes)
    }
    fn f32s(&mut self, values: &[f32]) -> usize {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.push(&bytes)
    }
}

/// **A seat of the engine**: how far it has spoken and its request.
#[derive(Clone, Debug)]
struct VoxSeatState {
    /// Whether its stream state record is charged to the budget (from its prefill to its release).
    charged: bool,
    /// The positions its prefill wrote (the promise's base, `tenta_pool_runtime::speech_seats`).
    prompt: usize,
    positions: usize,
    patch: u32,
    walk: Vec<EulerStep>,
    cfg: f32,
    min_patches: u32,
    max_patches: u32,
    done: bool,
}

impl VoxSeatState {
    /// A seat that holds nothing.
    const fn empty() -> Self {
        Self {
            charged: false,
            prompt: 0,
            positions: 0,
            patch: 0,
            walk: Vec::new(),
            cfg: 0.0,
            min_patches: 0,
            max_patches: 0,
            done: false,
        }
    }
}

/// **What a request asks of the flow**: its walk, its guidance and its bounds.
#[derive(Clone, Debug)]
pub(crate) struct VoxRequest {
    pub walk: Vec<EulerStep>,
    pub cfg: f32,
    pub min_patches: u32,
    pub max_patches: u32,
}

/// **One row of a round**: a seat and its patch's starting noise, frame-major.
pub(crate) struct VoxRow<'a> {
    pub seat: usize,
    pub noise: &'a [f32],
}

/// **One row's answer.**
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct VoxPatch {
    pub samples: Vec<f32>,
    pub latents: Vec<f32>,
    pub stop: bool,
    pub stop_logits: [f32; 2],
}

/// **VoxCPM2's engine.**
pub(crate) struct VoxEngine {
    dims: VoxDims,
    kernels: KernelSet,
    pipes: Pipes,
    planes: Planes,
    set: Vec<MetalBuffer>,
    /// **The seats' keys and values as blocks of `P`** (ADR-0071 §4): one block table over both LMs' layers, its cache
    /// buffers the set's from [`CACHES`], grown and cut through the shared backing (`crate::pool_view`).
    pool: crate::seats::SeatPool,
    seats: Vec<Option<VoxSeatState>>,
    /// Floats of one seat's stream state record.
    state_stride: usize,
}

fn product_of(at: &PlaneAt, name: &str) -> Result<Product, MetalError> {
    let (format, shift) = match at.form {
        PlaneForm::Q8Step { shift } => (BlockFormat::Q8Step, shift),
        PlaneForm::F16 => (BlockFormat::F16, 0),
        _ => return Err(invalid(format!("`{name}` is no resident product plane"))),
    };
    if !at.cols.is_multiple_of(256) {
        return Err(invalid(format!("`{name}` is not whole 256-wide steps")));
    }
    Ok(Product {
        offset: at.offset,
        bytes: at.bytes,
        format,
        shift,
        rows: at.rows,
        cols: at.cols,
    })
}

/// The planes by name, and the arena's bytes, for the host-side folds.
struct Lookup<'a> {
    planes: &'a BTreeMap<String, PlaneAt>,
    arena: &'a [u8],
}

fn floats_of(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|word| f32::from_le_bytes(*word))
        .collect()
}

impl Lookup<'_> {
    fn at(&self, name: &str) -> Result<PlaneAt, MetalError> {
        self.planes
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("the arena holds no `{name}`")))
    }
    fn product(&self, name: &str) -> Result<Product, MetalError> {
        product_of(&self.at(name)?, name)
    }
    fn bytes(&self, at: &PlaneAt, name: &str) -> Result<&[u8], MetalError> {
        self.arena
            .get(at.offset..at.offset + at.bytes)
            .ok_or_else(|| invalid(format!("`{name}` lies past the arena")))
    }
    fn floats(&self, name: &str, count: usize) -> Result<Floats, MetalError> {
        let at = self.at(name)?;
        if at.form != PlaneForm::F32 || at.bytes != count * 4 {
            return Err(invalid(format!(
                "`{name}` is {:?} of {} bytes, not {count} f32 values",
                at.form, at.bytes
            )));
        }
        Ok(Floats {
            slot: ARENA,
            offset: at.offset,
            count,
        })
    }
    fn host_floats(&self, name: &str, count: usize) -> Result<Vec<f32>, MetalError> {
        self.floats(name, count)?;
        let at = self.at(name)?;
        Ok(floats_of(self.bytes(&at, name)?))
    }
    /// A `Q8_0` or `f32` plane as `f32` rows.
    fn dequantised(&self, name: &str, rows: usize, cols: usize) -> Result<Vec<f32>, MetalError> {
        let at = self.at(name)?;
        let bytes = self.bytes(&at, name)?;
        match at.form {
            PlaneForm::F32 if at.bytes == rows * cols * 4 => Ok(floats_of(bytes)),
            PlaneForm::Q8_0 if at.bytes == rows * cols / 32 * 34 => {
                let mut values = Vec::with_capacity(rows * cols);
                for block in bytes.as_chunks::<34>().0 {
                    let [low, high, codes @ ..] = block;
                    let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([*low, *high]));
                    values.extend(codes.iter().map(|code| scale * f32::from(*code as i8)));
                }
                Ok(values)
            }
            _ => Err(invalid(format!(
                "`{name}` is {:?} of {} bytes, not {rows} x {cols}",
                at.form, at.bytes
            ))),
        }
    }
    /// A weight-normed convolution (`{stem}.weight_g`, `.weight_v`, PyTorch's `first × rest`), folded.
    fn folded(&self, stem: &str, first: usize, rest: usize) -> Result<Vec<f32>, MetalError> {
        let gain = self.host_floats(&format!("{stem}.weight_g"), first)?;
        let mut direction = self.host_floats(&format!("{stem}.weight_v"), first * rest)?;
        tables::fold_weight_norm(&gain, &mut direction, rest);
        Ok(direction)
    }
}

/// The engine's own `f32` planes, appended as they are made.
#[derive(Default)]
struct Derived {
    values: Vec<f32>,
}

impl Derived {
    fn push(&mut self, values: &[f32]) -> Floats {
        // every plane starts on a 16-byte boundary
        let at = self.values.len().next_multiple_of(4);
        self.values.resize(at, 0.0);
        self.values.extend_from_slice(values);
        Floats {
            slot: DERIVED,
            offset: at * 4,
            count: values.len(),
        }
    }
}

fn stack_planes(look: &Lookup<'_>, dims: &VoxStack) -> Result<StackPlanes, MetalError> {
    let mut layers = Vec::with_capacity(dims.layers);
    for layer in 0..dims.layers {
        let name = |part: &str| format!("{}.blk.{layer}.{part}.weight", dims.stem);
        // the fused products read side-by-side planes of one encoding and width
        let joined = |parts: &[&str], what: &str| -> Result<Product, MetalError> {
            let parts = parts
                .iter()
                .map(|part| look.product(&name(part)))
                .collect::<Result<Vec<_>, _>>()?;
            let first = *parts.first().ok_or_else(|| invalid("no planes"))?;
            let mut end = first.offset;
            for part in &parts {
                if part.offset != end
                    || part.format != first.format
                    || part.shift != first.shift
                    || part.cols != first.cols
                    || !part.rows.is_multiple_of(32)
                {
                    return Err(invalid(format!(
                        "{} layer {layer}'s {what} planes are not side by side in one encoding",
                        dims.stem
                    )));
                }
                end += part.bytes;
            }
            Ok(Product {
                bytes: end - first.offset,
                rows: parts.iter().map(|p| p.rows).sum(),
                ..first
            })
        };
        let qkv = joined(&["attn_q", "attn_k", "attn_v"], "q, k, v")?;
        let gate_up = joined(&["ffn_gate", "ffn_up"], "gate, up")?;
        if qkv.rows != dims.qkv_width() || gate_up.rows != 2 * dims.ffn || qkv.cols != dims.width {
            return Err(invalid(format!(
                "{} layer {layer}'s planes disagree with its shape",
                dims.stem
            )));
        }
        layers.push(LayerPlanes {
            attn_norm: look.floats(&name("attn_norm"), dims.width)?,
            qkv,
            o: look.product(&name("attn_output"))?,
            ffn_norm: look.floats(&name("ffn_norm"), dims.width)?,
            gate_up,
            down: look.product(&name("ffn_down"))?,
        });
    }
    Ok(StackPlanes {
        dims: dims.clone(),
        layers,
        output_norm: look.floats(&format!("{}.output_norm.weight", dims.stem), dims.width)?,
    })
}

fn linear(look: &Lookup<'_>, stem: &str, rows: usize) -> Result<Linear, MetalError> {
    let product = look.product(&format!("{stem}.weight"))?;
    if product.rows != rows {
        return Err(invalid(format!(
            "`{stem}` has {} rows, not {rows}",
            product.rows
        )));
    }
    Ok(Linear {
        product,
        bias: look.floats(&format!("{stem}.bias"), rows)?,
    })
}

fn small_linear(
    look: &Lookup<'_>,
    derived: &mut Derived,
    stem: &str,
    rows: usize,
    cols: usize,
) -> Result<SmallLinear, MetalError> {
    Ok(SmallLinear {
        weight: derived.push(&look.dequantised(&format!("{stem}.weight"), rows, cols)?),
        bias: look.floats(&format!("{stem}.bias"), rows)?,
        rows,
        cols,
    })
}

/// Where each context of the decoder lies in a seat's record (floats from its base), in the decoder's order, and
/// the floats of the record before the contexts.
fn context_offsets(dims: &VoxDims) -> (BTreeMap<String, usize>, usize) {
    let mut at = 2 * dims.base.width + dims.patch_values();
    let mut offsets = BTreeMap::new();
    for context in stream_state::decoder_contexts(&dims.vae) {
        offsets.insert(format!("{:?}", context.of), at);
        at += context.floats();
    }
    (offsets, at)
}

fn vae_planes(
    look: &Lookup<'_>,
    derived: &mut Derived,
    dims: &VoxDims,
    offsets: &BTreeMap<String, usize>,
) -> Result<VaePlanes, MetalError> {
    let context = |of: ContextOf| -> Result<usize, MetalError> {
        offsets
            .get(&format!("{of:?}"))
            .copied()
            .ok_or_else(|| invalid(format!("no context {of:?}")))
    };
    let shape = &dims.vae;
    let latent = shape.latent_dim;
    let width = shape.decoder_dim;
    let bucket = dims.sr_bucket;
    let first = derived.push(&look.folded("vae.dec.layer.0", latent, KERNEL)?);
    let widen = derived.push(&look.folded("vae.dec.layer.1", width, latent)?);
    let mut blocks = Vec::new();
    let mut inputs = width;
    for (index, stride) in shape.decoder_rates.iter().copied().enumerate() {
        let layer = index + 2;
        let outputs = inputs / 2;
        let stem = format!("vae.dec.layer.{layer}.block");
        let slice = |part: &str| -> Result<Floats, MetalError> {
            let table = look.floats(
                &format!("vae.dec.sr_cond.{layer}.{part}"),
                dims.sr_buckets * inputs,
            )?;
            Ok(Floats {
                offset: table.offset + bucket * inputs * 4,
                count: inputs,
                ..table
            })
        };
        let weight = look.folded(&format!("{stem}.1"), inputs, outputs * 2 * stride)?;
        let up = derived.push(&tables::up_phase_matrix(&weight, inputs, outputs, stride));
        let mut units = Vec::new();
        for (unit, dilation) in DILATIONS.iter().copied().enumerate() {
            let u = format!("{stem}.{}", unit + 2);
            units.push(UnitPlanes {
                alpha_in: look.floats(&format!("{u}.0.alpha"), outputs)?,
                dw: derived.push(&look.folded(&format!("{u}.1"), outputs, KERNEL)?),
                dw_bias: look.floats(&format!("{u}.1.bias"), outputs)?,
                alpha_mid: look.floats(&format!("{u}.2.alpha"), outputs)?,
                mix: derived.push(&look.folded(&format!("{u}.3"), outputs, outputs)?),
                mix_bias: look.floats(&format!("{u}.3.bias"), outputs)?,
                dilation,
                context: context(ContextOf::Residual { block: index, unit })?,
            });
        }
        blocks.push(BlockPlanes {
            inputs,
            outputs,
            stride,
            scale: slice("scale_embed")?,
            shift: slice("bias_embed")?,
            alpha: look.floats(&format!("{stem}.0.alpha"), inputs)?,
            up,
            up_bias: look.floats(&format!("{stem}.1.bias"), outputs)?,
            up_context: context(ContextOf::Upsample { block: index })?,
            units,
        });
        inputs = outputs;
    }
    let last_layer = shape.decoder_rates.len() + 2;
    let last_bias = look.host_floats(&format!("vae.dec.layer.{}.bias", last_layer + 1), 1)?;
    Ok(VaePlanes {
        first,
        first_bias: look.floats("vae.dec.layer.0.bias", latent)?,
        first_context: context(ContextOf::First)?,
        widen,
        widen_bias: look.floats("vae.dec.layer.1.bias", width)?,
        blocks,
        last_alpha: look.floats(&format!("vae.dec.layer.{last_layer}.alpha"), inputs)?,
        last: derived.push(&look.folded(
            &format!("vae.dec.layer.{}", last_layer + 1),
            1,
            inputs * KERNEL,
        )?),
        last_bias: last_bias.first().copied().unwrap_or(0.0),
        last_context: context(ContextOf::Last)?,
        last_channels: inputs,
    })
}

/// A dense causal convolution `{stem}` (weight-normed, PyTorch's `outputs × inputs × kernel`), its rows padded with
/// zeros to the f32 product's whole 32-wide steps.
#[allow(clippy::too_many_arguments)]
fn conv(
    look: &Lookup<'_>,
    derived: &mut Derived,
    stem: &str,
    (outputs, inputs, kernel): (usize, usize, usize),
    stride: usize,
    pad: usize,
) -> Result<Conv, MetalError> {
    let taps = inputs * kernel;
    let row = taps.next_multiple_of(32);
    let folded = look.folded(stem, outputs, taps)?;
    let mut padded = vec![0.0; outputs * row];
    for (to, from) in padded.chunks_exact_mut(row).zip(folded.chunks_exact(taps)) {
        to[..taps].copy_from_slice(from);
    }
    Ok(Conv {
        weight: derived.push(&padded),
        bias: look.floats(&format!("{stem}.bias"), outputs)?,
        inputs,
        outputs,
        kernel,
        stride,
        pad,
        row,
    })
}

fn reference_planes(
    look: &Lookup<'_>,
    derived: &mut Derived,
    dims: &VoxDims,
) -> Result<ReferencePlanes, MetalError> {
    let mut channels = dims.encoder_dim;
    let first = conv(
        look,
        derived,
        "vae.enc.conv0",
        (channels, 1, KERNEL),
        1,
        KERNEL - 1,
    )?;
    let mut blocks = Vec::new();
    for (index, stride) in dims.encoder_rates.iter().copied().enumerate() {
        let stem = format!("vae.enc.blk.{index}");
        let mut units = Vec::new();
        for (unit, dilation) in DILATIONS.iter().copied().enumerate() {
            let u = format!("{stem}.res.{unit}");
            units.push(UnitPlanes {
                alpha_in: look.floats(&format!("{u}.0.alpha"), channels)?,
                dw: derived.push(&look.folded(&format!("{u}.1"), channels, KERNEL)?),
                dw_bias: look.floats(&format!("{u}.1.bias"), channels)?,
                alpha_mid: look.floats(&format!("{u}.2.alpha"), channels)?,
                mix: derived.push(&look.folded(&format!("{u}.3"), channels, channels)?),
                mix_bias: look.floats(&format!("{u}.3.bias"), channels)?,
                dilation,
                context: 0,
            });
        }
        blocks.push(DownPlanes {
            channels,
            units,
            alpha: look.floats(&format!("{stem}.sub.3.alpha"), channels)?,
            down: conv(
                look,
                derived,
                &format!("{stem}.sub.4"),
                (2 * channels, channels, 2 * stride),
                stride,
                stride,
            )?,
        });
        channels *= 2;
    }
    let mu = conv(
        look,
        derived,
        "vae.enc.fc_mu",
        (dims.vae.latent_dim, channels, 3),
        1,
        2,
    )?;
    Ok(ReferencePlanes { first, blocks, mu })
}

impl VoxEngine {
    /// **Builds the engine** over `arena` (the release's planes, as `planes` places them) for `plan`'s seat ids and pool:
    /// a seat's window is the model's `max_positions`, its keys and values blocks of the pool, under `OneBudget(P)` where
    /// the plan names one.
    ///
    /// # Errors
    ///
    /// A plane absent or of another shape, two LMs of other key widths, a kernel that does not compile, memory refused.
    pub(crate) fn new(
        device: &MetalDevice,
        dims: VoxDims,
        arena: &MetalBuffer,
        planes: &BTreeMap<String, PlaneAt>,
        plan: crate::placement::SeatPlan,
    ) -> AppleResult<Self> {
        if plan.seats == 0 {
            return Err(invalid("an engine of no seats").into());
        }
        if dims.base.kv_width() != dims.residual.kv_width()
            || dims.base.head_dim != dims.residual.head_dim
        {
            return Err(invalid("two LMs whose keys are not one row of the seat's blocks").into());
        }
        for stack in [&dims.base, &dims.residual, &dims.encoder, &dims.dit] {
            if stack.head_dim != ATTENTION_HEAD_WIDTH {
                return Err(invalid(format!(
                    "`{}` has heads {} wide: the engine's attention is written for {ATTENTION_HEAD_WIDTH}",
                    stack.stem, stack.head_dim
                ))
                .into());
            }
        }
        let look = Lookup {
            planes,
            arena: arena.as_bytes(),
        };
        let mut derived = Derived::default();
        let factors = look.host_floats("tslm.rope_short_factors", dims.base.head_dim / 2)?;
        let rope = derived.push(&tables::rope_table(
            dims.max_positions,
            dims.rope_theta,
            &factors,
        ));
        let lm = dims.base.width;
        let local = dims.dit.width;
        let enc = dims.encoder.width;
        let (offsets, record) = context_offsets(&dims);
        let vae = vae_planes(&look, &mut derived, &dims, &offsets)?;
        let time_delta = derived.push(&vec![0.0; local]);
        let reference = reference_planes(&look, &mut derived, &dims)?;
        let reference_widest = reference
            .blocks
            .iter()
            .map(|b| b.channels)
            .max()
            .unwrap_or(1);
        let planes = Planes {
            embed: {
                // `vox_q8_rows` reads the Q8 step's rows of the LM's width, one a vocabulary word
                let embed = look.product("tslm.token_embd.weight")?;
                if embed.format != BlockFormat::Q8Step
                    || embed.cols != lm
                    || embed.rows < dims.vocab
                {
                    return Err(invalid(format!(
                        "the text embedding is {:?} {} x {}: the engine reads the Q8 step, {} x {lm}",
                        embed.format, embed.rows, embed.cols, dims.vocab
                    ))
                    .into());
                }
                embed
            },
            base: stack_planes(&look, &dims.base)?,
            residual: stack_planes(&look, &dims.residual)?,
            encoder: stack_planes(&look, &dims.encoder)?,
            dit: stack_planes(&look, &dims.dit)?,
            rope,
            enc_in: small_linear(&look, &mut derived, "locenc.in_proj", enc, dims.latent)?,
            cls: look.floats("locenc.cls_token", enc)?,
            enc_to_lm: linear(&look, "proj.enc_to_lm", lm)?,
            lm_to_dit: linear(&look, "proj.lm_to_dit", local)?,
            res_to_dit: linear(&look, "proj.res_to_dit", local)?,
            fusion: linear(&look, "proj.fusion", lm)?,
            fsq_in: linear(&look, "fsq.in_proj", dims.fsq)?,
            fsq_out: linear(&look, "fsq.out_proj", lm)?,
            stop_proj: linear(&look, "stop.proj", lm)?,
            stop_head: look.product("stop.head.weight")?,
            dit_in: small_linear(&look, &mut derived, "locdit.in_proj", local, dims.latent)?,
            dit_cond: small_linear(&look, &mut derived, "locdit.cond_proj", local, dims.latent)?,
            dit_out: linear(&look, "locdit.out_proj", dims.latent)?,
            time: [
                linear(&look, "locdit.time_mlp.0", local)?,
                linear(&look, "locdit.time_mlp.1", local)?,
            ],
            time_delta,
            vae,
            reference,
        };
        let dt = [
            linear(&look, "locdit.dt_mlp.0", local)?,
            linear(&look, "locdit.dt_mlp.1", local)?,
        ];
        let state_stride = record.next_multiple_of(lm.max(local));
        let library = device.compile(VOXCPM2_SOURCE)?;
        let pipe = |name: &str| device.pipeline(&library, name);
        let pipes = Pipes {
            add_norm: pipe("vox_add_norm")?,
            rope_kv: pipe("vox_rope_kv")?,
            rope_kv_paged: pipe("vox_rope_kv_paged")?,
            attend: pipe("vox_attend")?,
            attend_paged: pipe("vox_attend_paged")?,
            silu_mul: pipe("vox_silu_mul")?,
            bias_act: pipe("vox_bias_act")?,
            small_linear: pipe("vox_small_linear")?,
            q8_rows: pipe("vox_q8_rows")?,
            tokens: pipe("vox_tokens")?,
            scatter: pipe("vox_scatter")?,
            cfg_euler: pipe("vox_cfg_euler")?,
            depthwise: pipe("vox_depthwise")?,
            keep_context: pipe("vox_keep_context")?,
            up_gather: pipe("vox_up_gather")?,
            im2col: pipe("vox_im2col")?,
            last: pipe("vox_last")?,
            gemm: pipe("vox_gemm")?,
            #[cfg(test)]
            f32_dit: None,
            #[cfg(test)]
            gemm_ha: pipe("vox_gemm_ha")?,
        };
        let kernels = KernelSet::compile(device)?;
        let seats = plan.seats.min(MOST_SEATS);
        let rows = (seats * 2 * (3 + 2 * dims.frames)).max(MOST_PROMPT);
        let stacks = [&dims.base, &dims.residual, &dims.encoder, &dims.dit];
        let widest = stacks.iter().map(|s| s.width).max().unwrap_or(lm);
        let qkv = stacks.iter().map(|s| s.qkv_width()).max().unwrap_or(0);
        let ffn = stacks.iter().map(|s| s.ffn).max().unwrap_or(0);
        let q_width = stacks.iter().map(|s| s.q_width()).max().unwrap_or(0);
        let seg_kv = rows * dims.dit.kv_width().max(dims.encoder.kv_width()) * 2;
        // the VAE's widest stage: frames of a patch times the rates so far, by its channels
        let mut vae_floats = seats * dims.frames * dims.vae.decoder_dim;
        let mut frames = dims.frames;
        let mut channels = dims.vae.decoder_dim;
        for rate in &dims.vae.decoder_rates {
            vae_floats = vae_floats.max(seats * frames * 2 * channels);
            frames *= rate;
            channels /= 2;
            vae_floats = vae_floats.max(seats * frames * channels);
        }
        let sizes: [usize; SLOTS] = [
            0,
            derived.values.len() * 4,
            state_stride * 4,
            seg_kv * 2,
            // a round's time rows (every seat's every flow step, `local` floats each) and the rest beside them
            seats * flow::MAX_STEPS as usize * local * 4 + RECORDS_BESIDE_TIME_ROWS,
            rows * widest * 4,
            rows * 2 * lm * 2,
            rows * qkv * 4,
            rows * q_width * 2,
            rows * widest * 4,
            rows * 2 * ffn * 4,
            rows * ffn * 2,
            rows * widest * 4,
            rows * widest * 4,
            rows * widest * 2,
            seats * 2 * local * 4,
            seats * dims.frames * local * 4,
            seats * dims.frames * local * 4,
            seats * dims.patch_values() * 4,
            seats * 2 * dims.patch_values() * 4,
            vae_floats * 4,
            vae_floats * 4,
            vae_floats * 4,
            vae_floats * 4,
            seats * dims.patch_samples() * 4,
            seats * 2 * 4,
            rows * lm * 4,
            rows * 2 * lm * 2,
            seats * flow::MAX_STEPS as usize * local * 4,
            16,
            16,
            16,
            16,
            16,
            16,
            (KERNEL - 1) * DILATIONS.iter().max().copied().unwrap_or(1) * reference_widest * 4,
        ];
        let mut set = Vec::with_capacity(SLOTS);
        // the sealed arena the engine reads in place stands in for this placeholder (`MetalDevice::batch_beside`)
        set.push(device.allocate(16)?);
        for (slot, bytes) in sizes.iter().enumerate().skip(1) {
            let mut buffer = device.allocate((*bytes).max(16))?;
            let target = buffer.as_bytes_mut();
            target.fill(0);
            if slot == DERIVED {
                for (word, value) in target
                    .as_chunks_mut::<4>()
                    .0
                    .iter_mut()
                    .zip(&derived.values)
                {
                    *word = value.to_le_bytes();
                }
            }
            set.push(buffer);
        }
        // the seats' blocks: one table over both LMs' layers, its buffers cut small and grown with use under the budget
        let cache_buffers =
            speech_seats::speech_cache_buffers(dims.base.layers, dims.residual.layers);
        let mut pool = crate::seats::SeatPool::new(
            device,
            narrow(dims.base.kv_width())?,
            narrow(dims.base.head_dim)?,
            crate::placement::SeatPlan {
                window: dims.max_positions,
                ..plan
            },
        )?;
        let budget = match plan.budget {
            Some(bytes) => Some((
                bytes,
                crate::platform::page_bytes().ok_or(AppleRefusal::OutOfRange)?,
            )),
            None => None,
        };
        let start = budget.map_or(crate::seats::INITIAL_COMMIT_BLOCKS, |(bytes, page)| {
            crate::seats::INITIAL_COMMIT_BLOCKS
                .min(pool.cache_blocks_within(
                    pool.first_cut_bytes(bytes),
                    cache_buffers as u64,
                    page,
                ))
                .max(1)
        });
        pool.start_lazy(start, cache_buffers)?;
        let paging = pool.paging();
        let held = if budget.is_some() {
            crate::device::HeldAs::Pooled
        } else {
            crate::device::HeldAs::Fixed
        };
        for _ in 0..cache_buffers / 2 {
            set.push(device.allocate_as(held, paging.key_cache_bytes())?);
            set.push(device.allocate_as(held, paging.value_cache_bytes())?);
        }
        if let Some((bytes, page)) = budget {
            pool.hold_under(device.budget_ledger(), bytes, cache_buffers as u64, page)?;
        }
        let mut engine = Self {
            dims,
            kernels,
            pipes,
            planes,
            set,
            pool,
            seats: vec![None; plan.seats],
            state_stride,
        };
        engine.compute_time_delta(device, arena, &dt)?;
        Ok(engine)
    }

    /// `delta_time_mlp(sin(0))`, once at the load: the row every time row adds.
    fn compute_time_delta(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        dt: &[Linear; 2],
    ) -> Result<(), MetalError> {
        let local = self.dims.dit.width;
        let mut uploads = Uploads::default();
        let row = uploads.f32s(&tables::time_sinusoid(0.0, local));
        self.upload(&uploads)?;
        let delta = self.planes.time_delta;
        let Self {
            set,
            kernels,
            pipes,
            ..
        } = self;
        let g = Gpu { kernels, pipes };
        let mut batch = device.batch_beside(set, Some(arena))?;
        g.to_half(&mut batch, (RECORDS, row), (AUXH, 0), local)?;
        g.product(&mut batch, dt[0].product, 1, (AUXH, 0), (DELTA, 0))?;
        g.bias_act(
            &mut batch,
            (DELTA, 0),
            dt[0].bias,
            Act::Silu,
            None,
            Some((AUXH, 0, local)),
            local,
            1,
        )?;
        g.product(&mut batch, dt[1].product, 1, (AUXH, 0), (DELTA, 0))?;
        g.bias_act(
            &mut batch,
            (DELTA, 0),
            dt[1].bias,
            Act::None,
            Some((DERIVED, delta.offset / 4, local)),
            None,
            local,
            1,
        )?;
        batch.finish()?;
        Ok(())
    }

    fn upload(&mut self, uploads: &Uploads) -> Result<(), MetalError> {
        let buffer = self
            .set
            .get_mut(RECORDS)
            .ok_or_else(|| invalid("no records buffer"))?;
        let room = buffer.byte_len();
        let target = buffer
            .as_bytes_mut()
            .get_mut(..uploads.bytes.len())
            .ok_or_else(|| {
                invalid(format!(
                    "a call's records take {} bytes of {room}",
                    uploads.bytes.len()
                ))
            })?;
        target.copy_from_slice(&uploads.bytes);
        Ok(())
    }

    fn floats_into(&mut self, slot: usize, at: usize, values: &[f32]) -> Result<(), MetalError> {
        let buffer = self
            .set
            .get_mut(slot)
            .ok_or_else(|| invalid("no such buffer"))?;
        let target = buffer
            .as_bytes_mut()
            .get_mut(at * 4..(at + values.len()) * 4)
            .ok_or_else(|| invalid("a write past a buffer"))?;
        for (word, value) in target.as_chunks_mut::<4>().0.iter_mut().zip(values) {
            *word = value.to_le_bytes();
        }
        Ok(())
    }

    fn floats_from(&self, slot: usize, at: usize, count: usize) -> Result<Vec<f32>, MetalError> {
        let buffer = self
            .set
            .get(slot)
            .ok_or_else(|| invalid("no such buffer"))?;
        let bytes = buffer
            .as_bytes()
            .get(at * 4..(at + count) * 4)
            .ok_or_else(|| invalid("a read past a buffer"))?;
        Ok(floats_of(bytes))
    }

    /// **Takes the lowest seat id nobody took** (`acquire_seat`): the code of the exhausted ids where none is free,
    /// nothing taken. Its stream state is zeroed by its prefill, not here: a host lends a seat it keeps (the executor's
    /// anchor) without asking this word again. A seat costs nothing until its prefill charges its record and promise (the
    /// platform's rule: a seat's record at the window that makes it, never at `acquire_seat`).
    ///
    /// # Errors
    ///
    /// Memory refused for the stream state's buffer.
    pub(crate) fn acquire(&mut self, device: &MetalDevice) -> AppleResult<Result<usize, u32>> {
        let Some(slot) = self.seats.iter().position(Option::is_none) else {
            return Ok(Err(
                tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS,
            ));
        };
        self.grow_state(device, slot + 1)?;
        self.pool.mark_live(slot);
        self.seats[slot] = Some(VoxSeatState::empty());
        Ok(Ok(slot))
    }

    /// **The bytes of one seat's stream state record**, as the budget charges it at the seat's prefill.
    pub(crate) fn seat_record_bytes(&self) -> u64 {
        (self.state_stride * 4) as u64
    }

    /// **The patch a seat speaks next**, or `None` for a seat that holds no prompt or stopped.
    pub(crate) fn next_patch(&self, slot: usize) -> Option<u32> {
        self.seats
            .get(slot)
            .and_then(Option::as_ref)
            .filter(|seat| seat.positions != 0 && !seat.done)
            .map(|seat| seat.patch)
    }

    /// The seat ids the engine was cut for.
    pub(crate) fn seat_count(&self) -> usize {
        self.seats.len()
    }

    /// The seats' block pool.
    pub(crate) const fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    /// **One seat's figures and its pool's** (groups 15 and 16): a seat reused whole, its cache both LMs' keys and
    /// values; under the budget the bytes the pool maps and the records it charges, otherwise the buffers that exist.
    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        let buffers = self.set[CACHES..]
            .iter()
            .chain(std::iter::once(&self.set[STATE]))
            .map(|buffer| buffer.byte_len() as u64)
            .sum::<u64>();
        Ok(crate::placement::SeatFigures {
            held_positions: self.pool.held(seat) as u64,
            held_blocks: self.pool.held_blocks(seat) as u64,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.room_blocks() as u64,
            cache_bytes: match (self.pool.budget_mapped(), self.pool.budget_records()) {
                (Some(mapped), Some(records)) => mapped + records,
                _ => buffers,
            },
            occupancy: self.pool.occupancy(seat),
            rewinds: false,
        })
    }

    /// The seat ids nobody took.
    pub(crate) fn free_ids(&self) -> usize {
        self.seats.iter().filter(|seat| seat.is_none()).count()
    }

    /// Whether the pool is under one budget (`OneBudget(P)`).
    pub(crate) fn budgeted(&self) -> bool {
        self.pool.budget().is_some()
    }

    /// **Charges a seat's stream state record** (at its prefill): `records-short bytes=<N> need=state` where the budget
    /// cannot hold it, the caches cut down past their live blocks first where that makes room.
    fn charge_state(&mut self, device: &MetalDevice) -> AppleResult<()> {
        let bytes = self.seat_record_bytes();
        self.room_for_record(device, bytes)?;
        self.pool
            .hold_record(bytes)
            .map_err(|refusal| match refusal {
                AppleRefusal::BudgetShort { .. } | AppleRefusal::PoolShrunk { .. } => {
                    AppleRefusal::RecordsShort {
                        bytes,
                        need: "state",
                    }
                }
                other => other,
            })
    }

    /// **Makes room under the budget for a record of `bytes`**: the attention caches cut down past their live blocks
    /// where the record fits only so. Nothing without a budget.
    fn room_for_record(&mut self, device: &MetalDevice, bytes: u64) -> AppleResult<()> {
        self.pool.recover(|| crate::seats::device_can_give(device));
        if let crate::seats::RecordRoom::AfterRecut(target) = self.pool.record_room(bytes) {
            crate::pool_view::ArenaHost::recut(self, device, target)?;
        }
        Ok(())
    }

    /// **The stream state buffer for `seats` seat ids**, grown where it holds fewer, every live seat's record kept.
    fn grow_state(&mut self, device: &MetalDevice, seats: usize) -> AppleResult<()> {
        let bytes = seats * self.state_stride * 4;
        let state = self.set.get(STATE).ok_or_else(|| invalid("no state"))?;
        if state.byte_len() >= bytes {
            return Ok(());
        }
        let grown = crate::seats::regrown(device, crate::device::HeldAs::Fixed, state, bytes)?;
        self.set[STATE] = grown;
        Ok(())
    }

    /// **The guard's diagnostic road** (ADR-0050 amendment of 2026-12-18): from here on every product of the local DiT
    /// runs the `f32` simdgroup product (`vox_gemm_ha`) over its plane dequantised to `f32` (a step's scale times its
    /// code, as the release's `Q8_0`), appended to the derived slot; everything else is the shipped round.
    #[cfg(test)]
    pub(crate) fn with_f32_dit(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
    ) -> Result<(), MetalError> {
        const STEP_BYTES: usize = 272;
        let bytes = arena.as_bytes();
        let mut values = floats_of(self.set[DERIVED].as_bytes());
        let mut planes = BTreeMap::new();
        for layer in &self.planes.dit.layers {
            for p in [layer.qkv, layer.o, layer.gate_up, layer.down] {
                if p.format != BlockFormat::Q8Step {
                    return Err(invalid("a DiT plane that is not the Q8 step"));
                }
                let at = values.len().next_multiple_of(4);
                values.resize(at, 0.0);
                let steps = p.cols / 256;
                let plane = bytes
                    .get(p.offset..p.offset + p.bytes)
                    .ok_or_else(|| invalid("a DiT plane past the arena"))?;
                for row in 0..p.rows {
                    for step in 0..steps {
                        let group = row >> p.shift;
                        let within = row & ((1 << p.shift) - 1);
                        let block = ((group * steps + step) << p.shift) + within;
                        let block = &plane[block * STEP_BYTES..(block + 1) * STEP_BYTES];
                        for sub in 0..8 {
                            let scale = tenta_quant::fp16_to_f32(u16::from_le_bytes([
                                block[2 * sub],
                                block[2 * sub + 1],
                            ]));
                            values.extend(
                                block[16 + 32 * sub..16 + 32 * (sub + 1)]
                                    .iter()
                                    .map(|code| scale * (f32::from(*code) - 128.0)),
                            );
                        }
                    }
                }
                planes.insert(
                    p.offset,
                    Floats {
                        slot: DERIVED,
                        offset: at * 4,
                        count: p.rows * p.cols,
                    },
                );
            }
        }
        let zero_at = values.len().next_multiple_of(4);
        values.resize(zero_at + 4, 0.0);
        let mut buffer = device.allocate(values.len() * 4)?;
        for (word, value) in buffer
            .as_bytes_mut()
            .as_chunks_mut::<4>()
            .0
            .iter_mut()
            .zip(&values)
        {
            *word = value.to_le_bytes();
        }
        self.set[DERIVED] = buffer;
        self.pipes.f32_dit = Some(F32Dit {
            planes,
            zero: Floats {
                slot: DERIVED,
                offset: zero_at * 4,
                count: 1,
            },
        });
        Ok(())
    }

    /// A seat's base LM row and residual LM row, as the next patch reads them.
    #[cfg(test)]
    pub(crate) fn hidden_rows(&self, slot: usize) -> Result<(Vec<f32>, Vec<f32>), MetalError> {
        let lm = self.dims.base.width;
        let base = slot * self.state_stride;
        Ok((
            self.floats_from(STATE, base, lm)?,
            self.floats_from(STATE, base + lm, lm)?,
        ))
    }

    /// Grows the buffer of `slot` to hold `bytes`.
    fn ensure(
        &mut self,
        device: &MetalDevice,
        slot: usize,
        bytes: usize,
    ) -> Result<(), MetalError> {
        let held = self.set.get(slot).map_or(0, MetalBuffer::byte_len);
        if held < bytes {
            let buffer = device.allocate(bytes)?;
            *self
                .set
                .get_mut(slot)
                .ok_or_else(|| invalid("no such buffer"))? = buffer;
        }
        Ok(())
    }

    /// **A reference recording's latents** (`encode_reference`): `samples` at the reference rate, a whole number of the
    /// reference's patches, through the VAE encoder; `patch_frames × latent` floats a patch, frame-major. A function of the
    /// samples alone.
    ///
    /// # Errors
    ///
    /// No samples or not whole patches; memory refused; a device error.
    pub(crate) fn encode_reference(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        samples: &[f32],
    ) -> Result<Vec<f32>, MetalError> {
        let hop: usize = self.dims.encoder_rates.iter().product();
        let unit = self.dims.frames * hop;
        if samples.is_empty() || !samples.len().is_multiple_of(unit) {
            return Err(invalid(format!(
                "a reference of {} samples is not whole patches of {unit}",
                samples.len()
            )));
        }
        let n = samples.len();
        // every stage's activations and gathered rows
        let reference = &self.planes.reference;
        let mut activations = n * reference.first.outputs;
        let mut gathered = n * reference.first.row;
        let mut frames = n;
        for block in &reference.blocks {
            activations = activations.max(frames * block.channels);
            frames /= block.down.stride;
            gathered = gathered.max(frames * block.down.row);
            activations = activations.max(frames * block.down.outputs);
        }
        gathered = gathered.max(frames * reference.mu.row);
        let latent_frames = frames;
        for slot in [ENC_A, ENC_B, ENC_C] {
            self.ensure(device, slot, activations.max(n) * 4)?;
        }
        self.ensure(device, ENC_G, gathered * 4)?;
        self.floats_into(ENC_A, 0, samples)?;
        let mut uploads = Uploads::default();
        let bases = uploads.u32s(&[0]);
        self.upload(&uploads)?;
        let planes = &self.planes;
        let Self {
            set,
            kernels,
            pipes,
            ..
        } = self;
        let g = Gpu { kernels, pipes };
        let reference = &planes.reference;
        let mut batch = device.batch_beside(set, Some(arena))?;
        g.conv(&mut batch, &reference.first, (ENC_A, ENC_B), n, None)?;
        let (mut x, mut spare) = (ENC_B, ENC_A);
        let mut frames = n;
        for block in &reference.blocks {
            let channels = block.channels;
            for unit in &block.units {
                g.depthwise(
                    &mut batch,
                    (x, ENC_C, ENC_ZERO),
                    bases,
                    (channels, frames, unit.dilation, 0),
                    (unit.dw, unit.dw_bias),
                    (Some(unit.alpha_in), Some(unit.alpha_mid)),
                    1,
                )?;
                g.gemm(
                    &mut batch,
                    ENC_C,
                    unit.mix,
                    unit.mix_bias,
                    x,
                    (frames, channels, channels),
                    true,
                    channels,
                )?;
            }
            g.conv(
                &mut batch,
                &block.down,
                (x, spare),
                frames,
                Some(block.alpha),
            )?;
            frames /= block.down.stride;
            std::mem::swap(&mut x, &mut spare);
        }
        g.conv(&mut batch, &reference.mu, (x, spare), frames, None)?;
        batch.finish()?;
        self.floats_from(spare, 0, latent_frames * self.dims.vae.latent_dim)
    }

    /// **Releases what a seat holds** (`release_seat`): its blocks, its promise and its stream state record given back;
    /// its id stays taken, ready for another prompt.
    ///
    /// # Errors
    ///
    /// A seat nobody took; the pool's refusal of the give-back.
    pub(crate) fn release(&mut self, slot: usize) -> AppleResult<()> {
        let seat = self
            .seats
            .get_mut(slot)
            .and_then(Option::as_mut)
            .ok_or_else(|| invalid(format!("seat {slot} is not taken")))?;
        let charged = std::mem::replace(seat, VoxSeatState::empty()).charged;
        self.pool.release(slot)?;
        if charged {
            self.pool.release_record(self.seat_record_bytes())?;
        }
        Ok(())
    }

    /// **Gives a seat's id back** (`retire_seat`), what it holds released first.
    ///
    /// # Errors
    ///
    /// A seat nobody took; the pool's refusal.
    pub(crate) fn retire(&mut self, slot: usize) -> AppleResult<()> {
        self.release(slot)?;
        self.pool.retire(slot)?;
        self.seats[slot] = None;
        Ok(())
    }

    /// **A seat's block list through `positions`**, mapped (backed first where the pool must grow), as the paged
    /// kernels read it.
    fn blocks_through(
        &mut self,
        device: &MetalDevice,
        slot: usize,
        first: usize,
        positions: usize,
    ) -> AppleResult<Vec<u32>> {
        crate::pool_view::back_for(self, device, &[(slot, first, positions)])?;
        self.pool.map_through(slot, positions)?;
        self.pool.mapped_blocks(
            slot,
            positions.div_ceil(crate::engine::CACHE_BLOCK_POSITIONS as usize),
        )
    }

    /// **Promises `slot` the positions its next word writes** (`tenta_pool_runtime::speech_seats::speech_promise`):
    /// a shortfall the pool cannot make now is the word's ordinary `BUSY` (`MEMORY`), nothing moved.
    fn promise(&mut self, device: &MetalDevice, slot: usize, positions: usize) -> AppleResult<()> {
        let short = crate::pool_view::reserve_backed(self, device, |engine| {
            engine.pool.reserve(slot, positions)
        })?;
        match short {
            None => Ok(()),
            Some((wanted, room)) => {
                let block_bytes = self
                    .pool
                    .budget()
                    .map_or(0, crate::seats::PoolBudget::block_bytes);
                Err(AppleRefusal::RoomShort(format!(
                    "pool_room_short: speech seat {slot}'s promise of {positions} positions needs {wanted} blocks and \
                     the pool lets it hold {room} now landing=0 bytes_short={}",
                    (wanted.saturating_sub(room) as u64).saturating_mul(block_bytes)
                )))
            }
        }
    }

    /// The records of `count` causal rows of the stack whose keys start at `base`, from position `first`.
    fn causal(first: usize, count: usize, base: usize) -> Result<Vec<u32>, MetalError> {
        let mut records = Vec::with_capacity(count * 4);
        for position in first..first + count {
            records.extend([
                narrow(position)?,
                narrow(base)?,
                narrow(position + 1)?,
                narrow(position)?,
            ]);
        }
        Ok(records)
    }

    /// The base LM's pass over the seats' blocks: its layers the first of [`CACHES`].
    const fn base_pass(rows: usize, records: usize) -> StackPass {
        StackPass {
            rows,
            records,
            cache: CACHES,
            paged: true,
            layer_stride: 0,
            values_offset: 0,
        }
    }

    /// The residual LM's pass over the seats' blocks: its layers after the base LM's.
    const fn residual_pass(&self, rows: usize, records: usize) -> StackPass {
        StackPass {
            rows,
            records,
            cache: CACHES + 2 * self.dims.base.layers,
            paged: true,
            layer_stride: 0,
            values_offset: 0,
        }
    }

    /// The local encoder's records for `patches` patches: its input tokens (cls, then the frames), its stack's rows and
    /// each patch's cls row.
    fn encoder_records(
        &self,
        uploads: &mut Uploads,
        patches: usize,
    ) -> Result<(usize, usize, usize), MetalError> {
        let frames = self.dims.frames;
        let length = frames + 1;
        let kv = self.dims.encoder.kv_width();
        let mut tokens = Vec::new();
        let mut rows = Vec::new();
        let mut cls = Vec::new();
        for patch in 0..patches {
            tokens.extend([0_u32, 0]);
            for frame in 0..frames {
                tokens.extend([1_u32, narrow(patch * frames + frame)?]);
            }
            for position in 0..length {
                rows.extend([
                    narrow(position)?,
                    narrow(patch * 2 * length * kv)?,
                    narrow(length)?,
                    narrow(position)?,
                ]);
            }
            cls.extend([0_u32, narrow(patch * length)?]);
        }
        Ok((
            uploads.u32s(&tokens),
            uploads.u32s(&rows),
            uploads.u32s(&cls),
        ))
    }

    /// **Whether `slot` may take `prompt` under `request`**, nothing moved: a seat that holds no position, a prompt of
    /// one to [`MOST_PROMPT`] positions that leaves the window its patches, a flow of one to the most steps, whole
    /// latent patches whose encoder rows fit the prompt scratch, ids inside the vocabulary and audio positions naming
    /// the prompt's own patches.
    fn admit_prompt(
        &self,
        slot: usize,
        prompt: &SpeechPrompt,
        request: &VoxRequest,
    ) -> AppleResult<()> {
        let count = prompt.positions.len();
        let held = self
            .seats
            .get(slot)
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid("no such seat"))?
            .positions;
        if held != 0 {
            return Err(AppleRefusal::from(invalid(
                "the seat already holds positions",
            )));
        }
        if count == 0
            || count > MOST_PROMPT
            || count + request.max_patches as usize > self.dims.max_positions
        {
            return Err(invalid(format!(
                "a prompt of {count} positions does not fit the seat"
            ))
            .into());
        }
        if request.walk.is_empty() || request.walk.len() > flow::MAX_STEPS as usize {
            return Err(invalid("a flow of no steps or past the most").into());
        }
        let values = self.dims.patch_values();
        let patches = prompt.latents.len() / values;
        if patches * values != prompt.latents.len()
            || patches * (self.dims.frames + 1) > MOST_PROMPT
        {
            return Err(invalid("the prompt's latents are no whole patches").into());
        }
        for position in &prompt.positions {
            match position {
                Position::Text(id) if *id as usize >= self.dims.vocab => {
                    return Err(invalid(format!("token {id} is past the vocabulary")).into());
                }
                Position::Audio(patch) if *patch as usize >= patches => {
                    return Err(invalid("an audio position names a patch past the latents").into());
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// **Charges `slot`'s stream state record and promises it a prompt of `count` positions and `max_patches`
    /// patches** (`speech_promise`): a pool that cannot hold them now answers the ordinary `BUSY` (`MEMORY`), the record
    /// charged here given back, so a waiting request holds nothing.
    fn promise_prompt(
        &mut self,
        device: &MetalDevice,
        slot: usize,
        count: usize,
        max_patches: u32,
    ) -> AppleResult<()> {
        let charging = !self.seats[slot].as_ref().is_some_and(|seat| seat.charged);
        if charging {
            self.charge_state(device)?;
            if let Some(seat) = self.seats[slot].as_mut() {
                seat.charged = true;
            }
        }
        if let Err(refusal) = self.promise(
            device,
            slot,
            speech_seats::speech_promise(count, 0, max_patches as usize),
        ) {
            if charging {
                if let Some(seat) = self.seats[slot].as_mut() {
                    seat.charged = false;
                }
                self.pool.release_record(self.seat_record_bytes())?;
            }
            return Err(refusal);
        }
        Ok(())
    }

    /// **The prompts' pass, packed** (`prefill_speech`, ABI 88): each row's seat, which holds nothing, run over its
    /// prompt and left at its first patch, bit for bit as a call of its row alone leaves it. A row is admitted alone
    /// ([`Self::admit_prompt`]: its refusal is its own); the seats are then promised in row order, and a row the pool
    /// cannot promise now answers the ordinary `BUSY` (`MEMORY`) as does every row after it, untried, nothing held. The
    /// promised rows run in passes of at most [`MOST_PROMPT`] positions and encoder rows each: one base and one
    /// residual pass over every row of the pass, each row reading and writing its own seat's blocks.
    ///
    /// # Errors
    ///
    /// A device error after the rows began to run (the caller answers `PARTIAL` and releases every named seat).
    pub(crate) fn prefill_rows(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[(usize, &SpeechPrompt, &VoxRequest)],
    ) -> AppleResult<Vec<AppleResult<()>>> {
        let mut answers: Vec<AppleResult<()>> = Vec::with_capacity(rows.len());
        let mut promised: Vec<usize> = Vec::with_capacity(rows.len());
        let mut busy: Option<AppleRefusal> = None;
        for (index, &(slot, prompt, request)) in rows.iter().enumerate() {
            if let Some(refusal) = &busy {
                answers.push(Err(refusal.clone()));
                continue;
            }
            if let Err(refusal) = self.admit_prompt(slot, prompt, request) {
                answers.push(Err(refusal));
                continue;
            }
            match self.promise_prompt(device, slot, prompt.positions.len(), request.max_patches) {
                Ok(()) => {
                    promised.push(index);
                    answers.push(Ok(()));
                }
                Err(refusal) => {
                    if refusal.status() == tenta_device::plugin::status::Status::BUSY {
                        busy = Some(refusal.clone());
                    }
                    answers.push(Err(refusal));
                }
            }
        }
        // the promised rows in passes the prompt scratch holds
        let frames = self.dims.frames;
        let values = self.dims.patch_values();
        let mut pass: Vec<usize> = Vec::new();
        let (mut positions, mut encoder_rows) = (0_usize, 0_usize);
        for index in promised {
            let (_, prompt, _) = rows[index];
            let count = prompt.positions.len();
            let encoded = prompt.latents.len() / values * (frames + 1);
            if !pass.is_empty()
                && (positions + count > MOST_PROMPT || encoder_rows + encoded > MOST_PROMPT)
            {
                let taken: Vec<_> = pass.drain(..).map(|index| rows[index]).collect();
                self.prompt_pass(device, arena, &taken)?;
                (positions, encoder_rows) = (0, 0);
            }
            pass.push(index);
            positions += count;
            encoder_rows += encoded;
        }
        if !pass.is_empty() {
            let taken: Vec<_> = pass.drain(..).map(|index| rows[index]).collect();
            self.prompt_pass(device, arena, &taken)?;
        }
        Ok(answers)
    }

    /// **One pass over promised prompts**: every row's positions one after the other, each row's keys and values into
    /// its own seat's blocks (its causal records name its own block list), the stream state of each seat zeroed and
    /// written from its own last row, each seat left at its first patch.
    fn prompt_pass(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[(usize, &SpeechPrompt, &VoxRequest)],
    ) -> AppleResult<()> {
        let lm = self.dims.base.width;
        let values = self.dims.patch_values();
        let stride = self.state_stride;
        let mut uploads = Uploads::default();
        let mut text = Vec::new();
        let mut assemble = Vec::new();
        let mut first_half = Vec::new();
        let mut second_half = Vec::new();
        let mut latents = Vec::new();
        let mut causal = Vec::new();
        // each seat's state offset and its last row
        let mut lasts: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
        let mut count = 0_usize;
        for &(slot, prompt, _) in rows {
            let length = prompt.positions.len();
            let blocks = self.blocks_through(device, slot, 0, length)?;
            let blocks_at = uploads.u32s(&blocks) / 4;
            causal.extend(Self::causal(0, length, blocks_at)?);
            let first_patch = latents.len() / values;
            for (index, position) in prompt.positions.iter().enumerate() {
                let row = narrow(count + index)?;
                match position {
                    Position::Text(id) => {
                        assemble.extend([0_u32, narrow(text.len())?]);
                        text.push(*id);
                        first_half.extend([0_u32, row]);
                        second_half.extend([4_u32, row]);
                    }
                    Position::Audio(patch) => {
                        assemble.extend([1_u32, narrow(first_patch + *patch as usize)?]);
                        first_half.extend([1_u32, row]);
                        second_half.extend([0_u32, row]);
                    }
                }
            }
            latents.extend_from_slice(&prompt.latents);
            lasts.push((slot * stride, count + length - 1));
            count += length;
        }
        let patches = latents.len() / values;
        // a stream starts from zero contexts, whatever the seat's record held: a seat lent again without
        // `acquire_seat` (the executor's anchor) still holds the last request's tail there
        for &(slot, _, _) in rows {
            self.set
                .get_mut(STATE)
                .ok_or_else(|| invalid("no state"))?
                .as_bytes_mut()
                .get_mut(slot * stride * 4..(slot + 1) * stride * 4)
                .ok_or_else(|| invalid("a seat past the state"))?
                .fill(0);
        }
        let text_at = uploads.u32s(&text);
        let assemble_at = uploads.u32s(&assemble);
        let first_at = uploads.u32s(&first_half);
        let second_at = uploads.u32s(&second_half);
        let latents_at = uploads.f32s(&latents);
        let (enc_tokens, enc_rows, enc_cls) = self.encoder_records(&mut uploads, patches)?;
        let base_rows = uploads.u32s(&causal);
        let residual_rows = uploads.u32s(&causal);
        let last_rows: Vec<u32> = lasts
            .iter()
            .map(|&(_, last)| narrow(last).map(|last| [0, last]))
            .collect::<Result<Vec<_>, _>>()?
            .concat();
        let last_at = uploads.u32s(&last_rows);
        self.upload(&uploads)?;
        for &(slot, prompt, _) in rows {
            self.floats_into(
                STATE,
                slot * stride + 2 * lm,
                &prompt.previous_patch(values),
            )?;
        }
        let base_pass = Self::base_pass(count, base_rows);
        let residual_pass = self.residual_pass(count, residual_rows);
        let dims = &self.dims;
        let planes = &self.planes;
        let Self {
            set,
            kernels,
            pipes,
            ..
        } = self;
        let g = Gpu { kernels, pipes };
        let mut batch = device.batch_beside(set, Some(arena))?;
        if patches > 0 {
            g.encode_patches(
                &mut batch,
                planes,
                dims,
                patches,
                (RECORDS, latents_at),
                (enc_tokens, enc_rows, enc_cls),
            )?;
        }
        if !text.is_empty() {
            dispatch(
                &mut batch,
                &g.pipes.q8_rows,
                [
                    Bind::Read(ARENA, planes.embed.offset, planes.embed.bytes),
                    records(text_at),
                    write(AUX),
                ],
                &[narrow(lm)?, planes.embed.shift, narrow(dims.vocab)?],
                [text.len(), 1, 1],
                [256, 1, 1],
            )?;
        }
        // the positions' embeddings (HIDDEN), and the fused input's second half: the patch's embedding, zeros at text
        g.tokens(
            &mut batch,
            [AUX, EMB, AUX, AUX],
            records(assemble_at),
            (HIDDEN, lm, 0, false),
            lm,
            count,
        )?;
        g.tokens(
            &mut batch,
            [HIDDEN, HIDDEN, HIDDEN, HIDDEN],
            records(second_at),
            (FUSE, 2 * lm, lm, true),
            lm,
            count,
        )?;
        Gpu::stack(&g, &mut batch, &planes.base, &base_pass, planes.rope)?;
        // FSQ of every row (AUX); the fused input's first half and each seat's base row: FSQ at audio, the row at text
        g.fsq(&mut batch, planes, dims, count, (OUT, 0), (AUX, 0))?;
        g.tokens(
            &mut batch,
            [OUT, AUX, OUT, OUT],
            records(first_at),
            (FUSE, 2 * lm, 0, true),
            lm,
            count,
        )?;
        for &(base, last) in &lasts {
            g.tokens(
                &mut batch,
                [OUT, AUX, OUT, OUT],
                records(first_at + last * 8),
                (STATE, lm, base, false),
                lm,
                1,
            )?;
        }
        g.product(
            &mut batch,
            planes.fusion.product,
            count,
            (FUSE, 0),
            (DELTA, 0),
        )?;
        g.bias_act(
            &mut batch,
            (DELTA, 0),
            planes.fusion.bias,
            Act::None,
            Some((HIDDEN, 0, lm)),
            None,
            lm,
            count,
        )?;
        Gpu::stack(
            &g,
            &mut batch,
            &planes.residual,
            &residual_pass,
            planes.rope,
        )?;
        for (seat, &(base, _)) in lasts.iter().enumerate() {
            g.tokens(
                &mut batch,
                [OUT, OUT, OUT, OUT],
                records(last_at + seat * 8),
                (STATE, lm, base + lm, false),
                lm,
                1,
            )?;
        }
        batch.finish()?;
        for &(slot, prompt, request) in rows {
            let count = prompt.positions.len();
            let seat = self
                .seats
                .get_mut(slot)
                .and_then(Option::as_mut)
                .ok_or_else(|| invalid("no such seat"))?;
            seat.prompt = count;
            seat.positions = count;
            seat.patch = 0;
            seat.walk.clone_from(&request.walk);
            seat.cfg = request.cfg;
            seat.min_patches = request.min_patches;
            seat.max_patches = request.max_patches;
            seat.done = false;
        }
        Ok(())
    }

    /// **One round**: the next patch of every row's seat, each row answered alone. A row whose seat is absent, ended
    /// or not prefilled, whose noise is of another width or whose promise the pool cannot top up now
    /// (`speech_promise`: the ordinary `BUSY`, `MEMORY`) is refused alone and the others run; a seat whose patch stops
    /// runs no LM step after it. A row's answer is bit for bit the round naming it alone.
    ///
    /// # Errors
    ///
    /// The call's own shape (no rows, more than the round takes, a seat named twice), or a device error after the rows
    /// began to run.
    pub(crate) fn step(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[VoxRow<'_>],
    ) -> AppleResult<Vec<AppleResult<VoxPatch>>> {
        if rows.is_empty() || rows.len() > MOST_SEATS.min(self.seats.len()) {
            return Err(invalid(format!("a round of {} rows", rows.len())).into());
        }
        for (index, row) in rows.iter().enumerate() {
            if rows[..index].iter().any(|other| other.seat == row.seat) {
                return Err(invalid("a seat named twice").into());
            }
        }
        let mut answers: Vec<Option<AppleResult<VoxPatch>>> = rows.iter().map(|_| None).collect();
        let mut ready = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            match self.admit_row(device, row) {
                Ok(()) => ready.push(index),
                Err(refusal) => answers[index] = Some(Err(refusal)),
            }
        }
        if !ready.is_empty() {
            let chosen: Vec<VoxRow<'_>> = ready
                .iter()
                .map(|&index| VoxRow {
                    seat: rows[index].seat,
                    noise: rows[index].noise,
                })
                .collect();
            let patches = self.round(device, arena, &chosen)?;
            for (index, patch) in ready.into_iter().zip(patches) {
                answers[index] = Some(Ok(patch));
            }
        }
        Ok(answers
            .into_iter()
            .map(|answer| answer.unwrap_or_else(|| Err(invalid("a row left unanswered").into())))
            .collect())
    }

    /// **Whether a row may run this round**: its seat prefilled and speaking, its noise a patch wide, and its promise
    /// topped up to the position its step writes.
    fn admit_row(&mut self, device: &MetalDevice, row: &VoxRow<'_>) -> AppleResult<()> {
        let values = self.dims.patch_values();
        let seat = self
            .seats
            .get(row.seat)
            .and_then(Option::as_ref)
            .ok_or_else(|| invalid("no such seat"))?;
        if seat.done || seat.positions == 0 || row.noise.len() != values {
            return Err(
                invalid("a seat that ended or holds no prompt, or noise of another width").into(),
            );
        }
        if seat.positions + 1 > self.dims.max_positions {
            return Err(invalid("a seat past its positions").into());
        }
        let positions = speech_seats::speech_promise(
            seat.prompt,
            seat.patch as usize,
            seat.max_patches as usize,
        );
        self.promise(device, row.seat, positions)
    }

    /// **The round of rows [`Self::step`] admitted**: the next patch of every row's seat.
    fn round(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[VoxRow<'_>],
    ) -> AppleResult<Vec<VoxPatch>> {
        let s = rows.len();
        let values = self.dims.patch_values();
        let lm = self.dims.base.width;
        let local = self.dims.dit.width;
        let frames = self.dims.frames;
        if s == 0 || s > MOST_SEATS.min(self.seats.len()) {
            return Err(AppleRefusal::from(invalid(format!("a round of {s} rows"))));
        }
        let mut walks = Vec::with_capacity(s);
        for (index, row) in rows.iter().enumerate() {
            if rows[..index].iter().any(|other| other.seat == row.seat) {
                return Err(AppleRefusal::from(invalid("a seat named twice")));
            }
            let seat = self
                .seats
                .get(row.seat)
                .and_then(Option::as_ref)
                .ok_or_else(|| invalid("no such seat"))?;
            if seat.done || seat.positions == 0 || row.noise.len() != values {
                return Err(AppleRefusal::from(invalid(
                    "a seat that ended or holds no prompt, or noise of another width",
                )));
            }
            if seat.positions + 1 > self.dims.max_positions {
                return Err(AppleRefusal::from(invalid("a seat past its positions")));
            }
            walks.push((seat.walk.clone(), seat.cfg));
        }
        for (index, row) in rows.iter().enumerate() {
            self.floats_into(XLAT, index * values, row.noise)?;
        }
        let stride = self.state_stride;
        let mut uploads = Uploads::default();
        let lm_rows: Vec<u32> = rows
            .iter()
            .flat_map(|row| [0_u32, (row.seat * stride / lm) as u32])
            .collect();
        let res_rows: Vec<u32> = rows
            .iter()
            .flat_map(|row| [0_u32, ((row.seat * stride + lm) / lm) as u32])
            .collect();
        let prev_rows: Vec<u32> = rows
            .iter()
            .flat_map(|row| [0_u32, ((row.seat * stride + 2 * lm) / values) as u32])
            .collect();
        let lm_at = uploads.u32s(&lm_rows);
        let res_at = uploads.u32s(&res_rows);
        let prev_at = uploads.u32s(&prev_rows);
        // the time rows of every (seat, guided step), and each step's rows
        let mut sinusoids = Vec::new();
        let mut time_row = vec![Vec::new(); s];
        for (index, (walk, _)) in walks.iter().enumerate() {
            for step in walk {
                time_row[index].push(sinusoids.len() / local);
                if step.guided {
                    sinusoids.extend(tables::time_sinusoid(step.t, local));
                } else {
                    sinusoids.extend(std::iter::repeat_n(0.0, local));
                }
            }
        }
        let time_rows = sinusoids.len() / local;
        let sinusoid_at = uploads.f32s(&sinusoids);
        let longest = walks.iter().map(|(walk, _)| walk.len()).max().unwrap_or(0);
        let dit_length = 3 + 2 * frames;
        let dit_kv = self.dims.dit.kv_width();
        let mut steps = Vec::new();
        for k in 0..longest {
            let guided: Vec<usize> = (0..s)
                .filter(|&i| walks[i].0.get(k).is_some_and(|step| step.guided))
                .collect();
            if guided.is_empty() {
                continue;
            }
            let mut x_rows = Vec::new();
            let mut tokens = Vec::new();
            let mut stack_rows = Vec::new();
            let mut out_rows = Vec::new();
            let mut euler = Vec::new();
            for (g, &i) in guided.iter().enumerate() {
                x_rows.extend([0_u32, narrow(i)?]);
                let time = narrow(time_row[i][k])?;
                for conditional in [true, false] {
                    let segment = 2 * g + usize::from(!conditional);
                    if conditional {
                        tokens.extend([0_u32, narrow(2 * i)?, 0, narrow(2 * i + 1)?]);
                    } else {
                        tokens.extend([4_u32, 0, 4, 0]);
                    }
                    tokens.extend([1_u32, time]);
                    for f in 0..frames {
                        tokens.extend([2_u32, narrow(i * frames + f)?]);
                    }
                    for f in 0..frames {
                        tokens.extend([3_u32, narrow(g * frames + f)?]);
                    }
                    for position in 0..dit_length {
                        stack_rows.extend([
                            narrow(position)?,
                            narrow(segment * 2 * dit_length * dit_kv)?,
                            narrow(dit_length)?,
                            narrow(position)?,
                        ]);
                    }
                    for f in 0..frames {
                        out_rows.extend([
                            0_u32,
                            narrow(segment * dit_length + dit_length - frames + f)?,
                        ]);
                    }
                }
                let step = walks[i].0[k];
                euler.extend([narrow(i)?, step.dt.to_bits(), walks[i].1.to_bits(), 0]);
            }
            steps.push((
                guided.len(),
                uploads.u32s(&x_rows),
                uploads.u32s(&tokens),
                uploads.u32s(&stack_rows),
                uploads.u32s(&out_rows),
                uploads.u32s(&euler),
            ));
        }
        let bases: Vec<u32> = rows
            .iter()
            .map(|row| narrow(row.seat * stride))
            .collect::<Result<_, _>>()?;
        let bases_at = uploads.u32s(&bases);
        self.upload(&uploads)?;
        {
            let dims = &self.dims;
            let planes = &self.planes;
            let Self {
                set,
                kernels,
                pipes,
                ..
            } = self;
            let g = Gpu { kernels, pipes };
            let mut batch = device.batch_beside(set, Some(arena))?;
            // mu: [lm_to_dit(lm), res_to_dit(residual)] a seat
            g.tokens(
                &mut batch,
                [STATE, STATE, STATE, STATE],
                records(lm_at),
                (AUXH, lm, 0, true),
                lm,
                s,
            )?;
            g.tokens(
                &mut batch,
                [STATE, STATE, STATE, STATE],
                records(res_at),
                (AUXH, lm, s * lm, true),
                lm,
                s,
            )?;
            g.product(
                &mut batch,
                planes.lm_to_dit.product,
                s,
                (AUXH, 0),
                (DELTA, 0),
            )?;
            g.bias_act(
                &mut batch,
                (DELTA, 0),
                planes.lm_to_dit.bias,
                Act::None,
                Some((MU, 0, 2 * local)),
                None,
                local,
                s,
            )?;
            g.product(
                &mut batch,
                planes.res_to_dit.product,
                s,
                (AUXH, s * lm * 2),
                (DELTA, 0),
            )?;
            g.bias_act(
                &mut batch,
                (DELTA, 0),
                planes.res_to_dit.bias,
                Act::None,
                Some((MU, local, 2 * local)),
                None,
                local,
                s,
            )?;
            // the condition: the last patch's tokens
            g.tokens(
                &mut batch,
                [STATE, STATE, STATE, STATE],
                records(prev_at),
                (AUX, values, 0, false),
                values,
                s,
            )?;
            g.small(&mut batch, planes.dit_cond, (AUX, 0), (COND, 0), s * frames)?;
            // the time rows of every guided step
            if time_rows > 0 {
                g.to_half(
                    &mut batch,
                    (RECORDS, sinusoid_at),
                    (AUXH, 0),
                    time_rows * local,
                )?;
                g.product(
                    &mut batch,
                    planes.time[0].product,
                    time_rows,
                    (AUXH, 0),
                    (DELTA, 0),
                )?;
                g.bias_act(
                    &mut batch,
                    (DELTA, 0),
                    planes.time[0].bias,
                    Act::Silu,
                    None,
                    Some((FFH, 0, local)),
                    local,
                    time_rows,
                )?;
                g.product(
                    &mut batch,
                    planes.time[1].product,
                    time_rows,
                    (FFH, 0),
                    (DELTA, 0),
                )?;
                g.bias_act(
                    &mut batch,
                    (DELTA, 0),
                    planes.time[1].bias,
                    Act::None,
                    Some((AUX, 0, local)),
                    None,
                    local,
                    time_rows,
                )?;
                g.bias_act(
                    &mut batch,
                    (AUX, 0),
                    planes.time_delta,
                    Act::None,
                    Some((TIME, 0, local)),
                    None,
                    local,
                    time_rows,
                )?;
            }
            // the flow
            for (guided, x_rows, tokens, stack_rows, out_rows, euler) in &steps {
                let guided = *guided;
                g.tokens(
                    &mut batch,
                    [XLAT, XLAT, XLAT, XLAT],
                    records(*x_rows),
                    (AUX, values, 0, false),
                    values,
                    guided,
                )?;
                g.small(
                    &mut batch,
                    planes.dit_in,
                    (AUX, 0),
                    (XTOK, 0),
                    guided * frames,
                )?;
                let dit_rows = guided * 2 * dit_length;
                g.tokens(
                    &mut batch,
                    [MU, TIME, COND, XTOK],
                    records(*tokens),
                    (HIDDEN, local, 0, false),
                    local,
                    dit_rows,
                )?;
                let pass = StackPass {
                    rows: dit_rows,
                    records: *stack_rows,
                    cache: SEG,
                    paged: false,
                    layer_stride: 0,
                    values_offset: dit_length * dit_kv,
                };
                Gpu::stack(&g, &mut batch, &planes.dit, &pass, planes.rope)?;
                g.tokens(
                    &mut batch,
                    [OUT, OUT, OUT, OUT],
                    records(*out_rows),
                    (AUXH, local, 0, true),
                    local,
                    guided * 2 * frames,
                )?;
                g.product(
                    &mut batch,
                    planes.dit_out.product,
                    guided * 2 * frames,
                    (AUXH, 0),
                    (VEL, 0),
                )?;
                dispatch(
                    &mut batch,
                    &g.pipes.cfg_euler,
                    [
                        read(VEL),
                        floats_read(planes.dit_out.bias),
                        records(*euler),
                        write(XLAT),
                    ],
                    &[narrow(dims.latent)?, narrow(frames)?],
                    [guided, 1, 1],
                    [values.next_multiple_of(32), 1, 1],
                )?;
            }
            g.decode(&mut batch, planes, dims, s, bases_at)?;
            // the stop head on the row that conditioned the patch
            g.tokens(
                &mut batch,
                [STATE, STATE, STATE, STATE],
                records(lm_at),
                (AUXH, lm, 0, true),
                lm,
                s,
            )?;
            g.product(
                &mut batch,
                planes.stop_proj.product,
                s,
                (AUXH, 0),
                (DELTA, 0),
            )?;
            g.bias_act(
                &mut batch,
                (DELTA, 0),
                planes.stop_proj.bias,
                Act::Silu,
                None,
                Some((FFH, 0, lm)),
                lm,
                s,
            )?;
            g.product(&mut batch, planes.stop_head, s, (FFH, 0), (LOGITS, 0))?;
            batch.finish()?;
        }
        let patch_samples = self.dims.patch_samples();
        let logits = self.floats_from(LOGITS, 0, 2 * s)?;
        let samples = self.floats_from(SAMPLES, 0, s * patch_samples)?;
        let latents = self.floats_from(XLAT, 0, s * values)?;
        let mut answers = Vec::with_capacity(s);
        let mut going = Vec::new();
        for (index, row) in rows.iter().enumerate() {
            let seat = self
                .seats
                .get_mut(row.seat)
                .and_then(Option::as_mut)
                .ok_or_else(|| invalid("no such seat"))?;
            let pair = [logits[2 * index], logits[2 * index + 1]];
            let stop = flow::stops(
                seat.patch,
                pair[1] > pair[0],
                seat.min_patches,
                seat.max_patches,
            );
            if stop {
                seat.done = true;
            } else {
                going.push((index, row.seat, seat.positions));
                seat.positions += 1;
                seat.patch += 1;
            }
            answers.push(VoxPatch {
                samples: samples[index * patch_samples..(index + 1) * patch_samples].to_vec(),
                latents: latents[index * values..(index + 1) * values].to_vec(),
                stop,
                stop_logits: pair,
            });
        }
        if !going.is_empty() {
            self.lm_step(device, arena, &going)?;
        }
        Ok(answers)
    }

    /// **The LMs' step** of the seats that go on: each patch's embedding through the base LM (FSQ after), fused with
    /// it into the residual LM; both rows and the patch kept in the seat's record.
    fn lm_step(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        going: &[(usize, usize, usize)],
    ) -> AppleResult<()> {
        let c = going.len();
        let lm = self.dims.base.width;
        let values = self.dims.patch_values();
        let stride = self.state_stride;
        let mut lists = Vec::with_capacity(c);
        for (_, slot, position) in going {
            lists.push(self.blocks_through(device, *slot, *position, position + 1)?);
        }
        let mut uploads = Uploads::default();
        let lists_at: Vec<usize> = lists.iter().map(|list| uploads.u32s(list) / 4).collect();
        let latent_rows: Vec<u32> = going
            .iter()
            .flat_map(|(index, _, _)| [0_u32, *index as u32])
            .collect();
        let latent_at = uploads.u32s(&latent_rows);
        let (enc_tokens, enc_rows, enc_cls) = self.encoder_records(&mut uploads, c)?;
        let mut base_records = Vec::new();
        let mut residual_records = Vec::new();
        for ((_, _, position), list) in going.iter().zip(&lists_at) {
            base_records.extend(Self::causal(*position, 1, *list)?);
            residual_records.extend(Self::causal(*position, 1, *list)?);
        }
        let base_at = uploads.u32s(&base_records);
        let residual_at = uploads.u32s(&residual_records);
        let identity: Vec<u32> = (0..c).flat_map(|row| [0_u32, row as u32]).collect();
        let identity_at = uploads.u32s(&identity);
        let lm_index: Vec<u32> = going
            .iter()
            .map(|(_, slot, _)| (slot * stride / lm) as u32)
            .collect();
        let res_index: Vec<u32> = going
            .iter()
            .map(|(_, slot, _)| ((slot * stride + lm) / lm) as u32)
            .collect();
        let prev_index: Vec<u32> = going
            .iter()
            .map(|(_, slot, _)| ((slot * stride + 2 * lm) / values) as u32)
            .collect();
        let lm_at = uploads.u32s(&lm_index);
        let res_at = uploads.u32s(&res_index);
        let prev_at = uploads.u32s(&prev_index);
        self.upload(&uploads)?;
        let base_pass = Self::base_pass(c, base_at);
        let residual_pass = self.residual_pass(c, residual_at);
        let dims = &self.dims;
        let planes = &self.planes;
        let Self {
            set,
            kernels,
            pipes,
            ..
        } = self;
        let g = Gpu { kernels, pipes };
        let mut batch = device.batch_beside(set, Some(arena))?;
        g.tokens(
            &mut batch,
            [XLAT, XLAT, XLAT, XLAT],
            records(latent_at),
            (GATHER, values, 0, false),
            values,
            c,
        )?;
        g.encode_patches(
            &mut batch,
            planes,
            dims,
            c,
            (GATHER, 0),
            (enc_tokens, enc_rows, enc_cls),
        )?;
        g.tokens(
            &mut batch,
            [EMB, EMB, EMB, EMB],
            records(identity_at),
            (HIDDEN, lm, 0, false),
            lm,
            c,
        )?;
        g.tokens(
            &mut batch,
            [EMB, EMB, EMB, EMB],
            records(identity_at),
            (FUSE, 2 * lm, lm, true),
            lm,
            c,
        )?;
        Gpu::stack(&g, &mut batch, &planes.base, &base_pass, planes.rope)?;
        g.fsq(&mut batch, planes, dims, c, (OUT, 0), (AUX, 0))?;
        g.tokens(
            &mut batch,
            [AUX, AUX, AUX, AUX],
            records(identity_at),
            (FUSE, 2 * lm, 0, true),
            lm,
            c,
        )?;
        g.scatter(&mut batch, (AUX, 0), lm_at, (STATE, lm, 0), lm, c)?;
        g.product(&mut batch, planes.fusion.product, c, (FUSE, 0), (DELTA, 0))?;
        g.bias_act(
            &mut batch,
            (DELTA, 0),
            planes.fusion.bias,
            Act::None,
            Some((HIDDEN, 0, lm)),
            None,
            lm,
            c,
        )?;
        Gpu::stack(
            &g,
            &mut batch,
            &planes.residual,
            &residual_pass,
            planes.rope,
        )?;
        g.scatter(&mut batch, (OUT, 0), res_at, (STATE, lm, 0), lm, c)?;
        g.scatter(
            &mut batch,
            (GATHER, 0),
            prev_at,
            (STATE, values, 0),
            values,
            c,
        )?;
        batch.finish()?;
        Ok(())
    }
}

/// An activation of [`Gpu::bias_act`].
#[derive(Clone, Copy)]
enum Act {
    None,
    Silu,
    Fsq(f32),
}

/// The kernels a batch encodes with.
struct Gpu<'a> {
    kernels: &'a KernelSet,
    pipes: &'a Pipes,
}

impl<'a> Gpu<'a> {
    /// `output (f32) = input (half) · planeᵀ` over `tokens` rows: the decode tile, or past [`DECODE_TILE_ROWS`] and
    /// [`DECODE_TILE_VALUES`] the prompt product, which writes a row the same bits.
    fn product(
        &self,
        batch: &mut MetalBatch<'a>,
        p: Product,
        tokens: usize,
        input: (usize, usize),
        output: (usize, usize),
    ) -> Result<(), MetalError> {
        let kernels = self.kernels;
        let rows = narrow(p.rows)?;
        let cols = narrow(p.cols)?;
        let count = narrow(tokens)?;
        let in_bytes = tokens * p.cols * 2;
        let out_bytes = tokens * p.rows * 4;
        #[cfg(test)]
        if let Some(f32_dit) = &self.pipes.f32_dit
            && let Some(weight) = f32_dit.planes.get(&p.offset).copied()
        {
            if input.1 != 0 || output.1 != 0 {
                return Err(invalid(
                    "the f32 DiT diagnostic reads and writes whole slots",
                ));
            }
            return dispatch(
                batch,
                &self.pipes.gemm_ha,
                [
                    read(input.0),
                    floats_read(weight),
                    floats_read(f32_dit.zero),
                    write(output.0),
                ],
                &[count, rows, cols, cols, rows, 0, 1],
                [p.rows.div_ceil(64), tokens.div_ceil(32), 1],
                [128, 1, 1],
            );
        }
        let tile = tokens <= DECODE_TILE_ROWS
            || tokens * p.rows <= DECODE_TILE_VALUES
            || !kernels.mpp_gemm_serves(p.format, count, cols);
        batch.encode(move |set| {
            let external = set.external();
            let ([weights, source], [destination]) = set.slots([ARENA, input.0], [output.0])?;
            let weights = MetalView::new(external.unwrap_or(weights), p.offset, p.bytes)?;
            let source = MetalView::new(source, input.1, in_bytes)?;
            let destination = MetalViewMut::new(destination, output.1, out_bytes)?;
            if tile {
                let shape = GemvShape::new(p.format, rows, cols)?.with_group_shift(p.shift)?;
                kernels.gemv_nax_decode(shape, count, weights, source, destination)
            } else {
                let shape =
                    GemmShape::new(p.format, count, rows, cols)?.with_group_shift(p.shift)?;
                kernels.gemm_mpp_f16(shape, weights, source, destination)
            }
        })
    }

    /// A half copy of `count` f32 values.
    fn to_half(
        &self,
        batch: &mut MetalBatch<'a>,
        input: (usize, usize),
        output: (usize, usize),
        count: usize,
    ) -> Result<(), MetalError> {
        let kernels = self.kernels;
        let elements = narrow(count)?;
        batch.encode(move |set| {
            let ([source], [destination]) = set.slots([input.0], [output.0])?;
            let source = MetalView::new(source, input.1, count * 4)?;
            let destination = MetalViewMut::new(destination, output.1, count * 2)?;
            kernels.convert_f16(elements, source, destination)
        })
    }

    /// `HIDDEN += DELTA` (where `add`), then the row's norm by `weight` into `out` (half where `.1`).
    fn add_norm(
        &self,
        batch: &mut MetalBatch<'a>,
        add: bool,
        weight: Floats,
        d: &VoxStack,
        rows: usize,
        out: (usize, bool),
    ) -> Result<(), MetalError> {
        dispatch(
            batch,
            &self.pipes.add_norm,
            [
                write(HIDDEN),
                read(DELTA),
                floats_read(weight),
                write(out.0),
            ],
            &[
                narrow(d.width)?,
                d.eps.to_bits(),
                0,
                u32::from(add),
                u32::from(out.1),
                narrow(d.width)?,
            ],
            [rows, 1, 1],
            [256, 1, 1],
        )
    }

    /// `act(input + bias)`, `width` wide over `rows` rows (the input rows `width` apart), into an f32 destination
    /// `(slot, element offset, stride)` and/or a half one.
    #[allow(clippy::too_many_arguments)]
    fn bias_act(
        &self,
        batch: &mut MetalBatch<'a>,
        input: (usize, usize),
        bias: Floats,
        act: Act,
        f32_out: Option<(usize, usize, usize)>,
        half_out: Option<(usize, usize, usize)>,
        width: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let (mode, scale) = match act {
            Act::None => (0, 0.0_f32),
            Act::Silu => (1, 0.0),
            Act::Fsq(scale) => (2, scale),
        };
        let (f_slot, f_offset, f_stride) = f32_out.unwrap_or((NOWHERE_F, 0, 0));
        let (h_slot, h_offset, h_stride) = half_out.unwrap_or((NOWHERE_H, 0, 0));
        dispatch(
            batch,
            &self.pipes.bias_act,
            [
                Bind::Read(input.0, input.1, 0),
                floats_read(bias),
                write(f_slot),
                write(h_slot),
            ],
            &[
                narrow(width)?,
                narrow(rows)?,
                narrow(width)?,
                narrow(f_stride)?,
                narrow(f_offset)?,
                mode,
                scale.to_bits(),
                u32::from(f32_out.is_some()),
                u32::from(half_out.is_some()),
                narrow(h_stride)?,
                narrow(h_offset)?,
            ],
            [width.div_ceil(256), rows, 1],
            [256, 1, 1],
        )
    }

    /// Rows assembled from four sources of `width`-wide rows by records, into `(slot, stride, element offset, half)`.
    fn tokens(
        &self,
        batch: &mut MetalBatch<'a>,
        sources: [usize; 4],
        records: Bind,
        out: (usize, usize, usize, bool),
        width: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        if rows == 0 {
            return Ok(());
        }
        let [s0, s1, s2, s3] = sources;
        dispatch(
            batch,
            &self.pipes.tokens,
            [
                read(s0),
                read(s1),
                read(s2),
                read(s3),
                records,
                write(out.0),
            ],
            &[
                narrow(width)?,
                narrow(rows)?,
                narrow(out.1)?,
                narrow(out.2)?,
                u32::from(out.3),
            ],
            [width.div_ceil(256), rows, 1],
            [256, 1, 1],
        )
    }

    /// `out[index[r] stride + offset] = in[r]`, `width` wide; the index at `index` bytes into the records.
    fn scatter(
        &self,
        batch: &mut MetalBatch<'a>,
        input: (usize, usize),
        index: usize,
        out: (usize, usize, usize),
        width: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        dispatch(
            batch,
            &self.pipes.scatter,
            [
                Bind::Read(input.0, input.1, 0),
                records(index),
                write(out.0),
            ],
            &[
                narrow(width)?,
                narrow(rows)?,
                narrow(out.1)?,
                narrow(out.2)?,
            ],
            [width.div_ceil(256), rows, 1],
            [256, 1, 1],
        )
    }

    /// A 64-wide in-projection over `rows` rows: `out = in Wᵀ + b`.
    fn small(
        &self,
        batch: &mut MetalBatch<'a>,
        p: SmallLinear,
        input: (usize, usize),
        output: (usize, usize),
        rows: usize,
    ) -> Result<(), MetalError> {
        if rows == 0 {
            return Ok(());
        }
        dispatch(
            batch,
            &self.pipes.small_linear,
            [
                Bind::Read(input.0, input.1, 0),
                floats_read(p.weight),
                floats_read(p.bias),
                Bind::Write(output.0, output.1, 0),
            ],
            &[
                narrow(p.rows)?,
                narrow(p.cols)?,
                narrow(rows)?,
                narrow(p.rows)?,
                0,
            ],
            [p.rows.div_ceil(64), rows, 1],
            [64, 1, 1],
        )
    }

    /// FSQ over `rows` f32 rows at `input`: `out(round(tanh(in(x))))`, into `output` (f32).
    fn fsq(
        &self,
        batch: &mut MetalBatch<'a>,
        planes: &Planes,
        dims: &VoxDims,
        rows: usize,
        input: (usize, usize),
        output: (usize, usize),
    ) -> Result<(), MetalError> {
        let lm = dims.base.width;
        self.to_half(batch, input, (XH, 0), lm * rows)?;
        self.product(batch, planes.fsq_in.product, rows, (XH, 0), (DELTA, 0))?;
        self.bias_act(
            batch,
            (DELTA, 0),
            planes.fsq_in.bias,
            Act::Fsq(dims.fsq_scale),
            None,
            Some((FFH, 0, dims.fsq)),
            dims.fsq,
            rows,
        )?;
        self.product(batch, planes.fsq_out.product, rows, (FFH, 0), (DELTA, 0))?;
        self.bias_act(
            batch,
            (DELTA, 0),
            planes.fsq_out.bias,
            Act::None,
            Some((output.0, output.1 / 4, lm)),
            None,
            lm,
            rows,
        )
    }

    /// **The local encoder** over `patches` patches of f32 latents at `latents`: their embeddings in [`EMB`].
    fn encode_patches(
        &self,
        batch: &mut MetalBatch<'a>,
        planes: &Planes,
        dims: &VoxDims,
        patches: usize,
        latents: (usize, usize),
        (tokens_at, rows_at, cls_at): (usize, usize, usize),
    ) -> Result<(), MetalError> {
        let enc = dims.encoder.width;
        let lm = dims.base.width;
        let frames = dims.frames;
        self.small(batch, planes.enc_in, latents, (AUX, 0), patches * frames)?;
        let tokens = patches * (frames + 1);
        let cls = planes.cls;
        dispatch(
            batch,
            &self.pipes.tokens,
            [
                floats_read(cls),
                read(AUX),
                read(AUX),
                read(AUX),
                records(tokens_at),
                write(HIDDEN),
            ],
            &[narrow(enc)?, narrow(tokens)?, narrow(enc)?, 0, 0],
            [enc.div_ceil(256), tokens, 1],
            [256, 1, 1],
        )?;
        let pass = StackPass {
            rows: tokens,
            records: rows_at,
            cache: SEG,
            paged: false,
            layer_stride: 0,
            values_offset: (frames + 1) * dims.encoder.kv_width(),
        };
        Self::stack(self, batch, &planes.encoder, &pass, planes.rope)?;
        self.tokens(
            batch,
            [OUT, OUT, OUT, OUT],
            records(cls_at),
            (AUXH, enc, 0, true),
            enc,
            patches,
        )?;
        self.product(
            batch,
            planes.enc_to_lm.product,
            patches,
            (AUXH, 0),
            (DELTA, 0),
        )?;
        self.bias_act(
            batch,
            (DELTA, 0),
            planes.enc_to_lm.bias,
            Act::None,
            Some((EMB, 0, lm)),
            None,
            lm,
            patches,
        )
    }

    /// The pass of a stack's layers over `pass.rows` rows of [`HIDDEN`] (the input), its final norm into [`OUT`].
    fn stack(
        g: &Self,
        batch: &mut MetalBatch<'a>,
        stack: &StackPlanes,
        pass: &StackPass,
        table: Floats,
    ) -> Result<(), MetalError> {
        let d = &stack.dims;
        let rows = pass.rows;
        let row_records = records(pass.records);
        for (index, layer) in stack.layers.iter().enumerate() {
            g.add_norm(batch, index > 0, layer.attn_norm, d, rows, (XH, true))?;
            g.product(batch, layer.qkv, rows, (XH, 0), (QKV, 0))?;
            let threads = (d.heads + d.kv_heads) * d.head_dim / 2 + d.kv_width();
            let scale = (1.0 / (d.head_dim as f32).sqrt()).to_bits();
            if pass.paged {
                let (keys, values) = (pass.cache + 2 * index, pass.cache + 2 * index + 1);
                let block = crate::engine::CACHE_BLOCK_POSITIONS;
                let words = [
                    narrow(d.heads)?,
                    narrow(d.kv_heads)?,
                    narrow(d.head_dim)?,
                    u32::from(d.rope),
                    0,
                    0,
                    narrow(rows)?,
                    block,
                ];
                dispatch(
                    batch,
                    &g.pipes.rope_kv_paged,
                    [
                        write(QKV),
                        row_records,
                        floats_read(table),
                        write(keys),
                        write(values),
                        read(RECORDS),
                    ],
                    &words,
                    [threads.div_ceil(64), rows, 1],
                    [64, 1, 1],
                )?;
                dispatch(
                    batch,
                    &g.pipes.attend_paged,
                    [
                        read(QKV),
                        row_records,
                        read(keys),
                        read(values),
                        read(RECORDS),
                        write(ATTH),
                    ],
                    &[
                        narrow(d.heads)?,
                        narrow(d.kv_heads)?,
                        narrow(d.head_dim)?,
                        0,
                        0,
                        scale,
                        narrow(rows)?,
                        block,
                    ],
                    [d.heads, rows, 1],
                    [128, 1, 1],
                )?;
            } else {
                let layer_offset = narrow(index * pass.layer_stride)?;
                let values = narrow(pass.values_offset)?;
                dispatch(
                    batch,
                    &g.pipes.rope_kv,
                    [
                        write(QKV),
                        row_records,
                        floats_read(table),
                        write(pass.cache),
                    ],
                    &[
                        narrow(d.heads)?,
                        narrow(d.kv_heads)?,
                        narrow(d.head_dim)?,
                        u32::from(d.rope),
                        layer_offset,
                        values,
                        narrow(rows)?,
                    ],
                    [threads.div_ceil(64), rows, 1],
                    [64, 1, 1],
                )?;
                dispatch(
                    batch,
                    &g.pipes.attend,
                    [read(QKV), row_records, read(pass.cache), write(ATTH)],
                    &[
                        narrow(d.heads)?,
                        narrow(d.kv_heads)?,
                        narrow(d.head_dim)?,
                        layer_offset,
                        values,
                        scale,
                        narrow(rows)?,
                    ],
                    [d.heads, rows, 1],
                    [128, 1, 1],
                )?;
            }
            g.product(batch, layer.o, rows, (ATTH, 0), (DELTA, 0))?;
            g.add_norm(batch, true, layer.ffn_norm, d, rows, (XH, true))?;
            g.product(batch, layer.gate_up, rows, (XH, 0), (GU, 0))?;
            dispatch(
                batch,
                &g.pipes.silu_mul,
                [read(GU), write(FFH)],
                &[narrow(d.ffn)?, narrow(rows)?],
                [d.ffn.div_ceil(256), rows, 1],
                [256, 1, 1],
            )?;
            g.product(batch, layer.down, rows, (FFH, 0), (DELTA, 0))?;
        }
        g.add_norm(
            batch,
            !stack.layers.is_empty(),
            stack.output_norm,
            d,
            rows,
            (OUT, false),
        )
    }

    /// An f32 product of the VAE: `C = (accumulate ? C : 0) + A Wᵀ + bias[n % period]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm(
        &self,
        batch: &mut MetalBatch<'a>,
        a: usize,
        weight: Floats,
        bias: Floats,
        c: usize,
        (m, n, k): (usize, usize, usize),
        accumulate: bool,
        period: usize,
    ) -> Result<(), MetalError> {
        if weight.count != n * k || !n.is_multiple_of(32) || !k.is_multiple_of(32) {
            return Err(invalid(format!(
                "a VAE product of {n} x {k} over {} weights",
                weight.count
            )));
        }
        dispatch(
            batch,
            &self.pipes.gemm,
            [read(a), floats_read(weight), floats_read(bias), write(c)],
            &[
                narrow(m)?,
                narrow(n)?,
                narrow(k)?,
                narrow(k)?,
                narrow(n)?,
                u32::from(accumulate),
                narrow(period)?,
            ],
            [n.div_ceil(64), m.div_ceil(32), 1],
            [128, 1, 1],
        )
    }

    /// `keep_context`: a seat's context of `context` frames advanced past its chunk of `frames` at `x`.
    #[allow(clippy::too_many_arguments)]
    fn keep(
        &self,
        batch: &mut MetalBatch<'a>,
        x: usize,
        bases: usize,
        (channels, frames, context, offset): (usize, usize, usize, usize),
        affine: Option<(Floats, Floats)>,
        alpha: Option<Floats>,
        seats: usize,
    ) -> Result<(), MetalError> {
        let (scale, shift) =
            affine.unwrap_or((alpha.unwrap_or(nothing()), alpha.unwrap_or(nothing())));
        let alpha_bind = alpha.unwrap_or(scale);
        dispatch(
            batch,
            &self.pipes.keep_context,
            [
                read(x),
                records(bases),
                write(STATE),
                floats_read(scale),
                floats_read(shift),
                floats_read(alpha_bind),
            ],
            &[
                narrow(channels)?,
                narrow(frames)?,
                narrow(context)?,
                narrow(offset)?,
                u32::from(affine.is_some()),
                u32::from(alpha.is_some()),
                narrow(seats)?,
            ],
            [channels.div_ceil(64), seats, 1],
            [64, 1, 1],
        )
    }

    /// `depthwise`: a causal per-channel convolution of kernel 7 over every seat's chunk.
    #[allow(clippy::too_many_arguments)]
    fn depthwise(
        &self,
        batch: &mut MetalBatch<'a>,
        (x, out, state): (usize, usize, usize),
        bases: usize,
        (channels, frames, dilation, offset): (usize, usize, usize, usize),
        (weight, bias): (Floats, Floats),
        (alpha_in, alpha_out): (Option<Floats>, Option<Floats>),
        seats: usize,
    ) -> Result<(), MetalError> {
        if dilation > DEPTHWISE_MOST_DILATION {
            return Err(invalid(format!(
                "a depthwise convolution dilated {dilation} times, past the kernel's {DEPTHWISE_MOST_DILATION}"
            )));
        }
        dispatch(
            batch,
            &self.pipes.depthwise,
            [
                read(x),
                records(bases),
                read(state),
                floats_read(weight),
                floats_read(bias),
                floats_read(alpha_in.unwrap_or(bias)),
                floats_read(alpha_out.unwrap_or(bias)),
                write(out),
            ],
            &[
                narrow(channels)?,
                narrow(frames)?,
                narrow(dilation)?,
                narrow(offset)?,
                u32::from(alpha_in.is_some()),
                u32::from(alpha_out.is_some()),
                narrow(seats)?,
            ],
            [
                channels.div_ceil(64),
                seats * frames.div_ceil(DEPTHWISE_FRAMES),
                1,
            ],
            [64, 4, 1],
        )
    }

    /// A strided causal convolution over `frames` frames of `io.0`: its gathered rows (Snake by `alpha` first where
    /// given) into [`ENC_G`], then the product into `io.1`.
    fn conv(
        &self,
        batch: &mut MetalBatch<'a>,
        conv: &Conv,
        io: (usize, usize),
        frames: usize,
        alpha: Option<Floats>,
    ) -> Result<(), MetalError> {
        let out_frames = (conv.pad + frames - conv.kernel) / conv.stride + 1;
        dispatch(
            batch,
            &self.pipes.im2col,
            [
                read(io.0),
                floats_read(alpha.unwrap_or(conv.bias)),
                write(ENC_G),
            ],
            &[
                narrow(conv.inputs)?,
                narrow(frames)?,
                narrow(conv.kernel)?,
                narrow(conv.stride)?,
                narrow(conv.pad)?,
                narrow(out_frames)?,
                u32::from(alpha.is_some()),
                narrow(conv.row)?,
            ],
            [conv.row.div_ceil(256), out_frames, 1],
            [256, 1, 1],
        )?;
        self.gemm(
            batch,
            ENC_G,
            conv.weight,
            conv.bias,
            io.1,
            (out_frames, conv.outputs, conv.row),
            false,
            conv.outputs,
        )
    }

    /// **The VAE decoder** over every seat's patch in [`XLAT`] (frame-major): its samples in [`SAMPLES`], each seat's
    /// contexts advanced.
    fn decode(
        &self,
        batch: &mut MetalBatch<'a>,
        planes: &Planes,
        dims: &VoxDims,
        seats: usize,
        bases: usize,
    ) -> Result<(), MetalError> {
        let vae = &planes.vae;
        let latent = dims.vae.latent_dim;
        let width = dims.vae.decoder_dim;
        let mut frames = dims.frames;
        self.depthwise(
            batch,
            (XLAT, V1, STATE),
            bases,
            (latent, frames, 1, vae.first_context),
            (vae.first, vae.first_bias),
            (None, None),
            seats,
        )?;
        self.keep(
            batch,
            XLAT,
            bases,
            (latent, frames, KERNEL - 1, vae.first_context),
            None,
            None,
            seats,
        )?;
        self.gemm(
            batch,
            V1,
            vae.widen,
            vae.widen_bias,
            V2,
            (seats * frames, width, latent),
            false,
            width,
        )?;
        let (mut current, mut next) = (V2, V1);
        for block in &vae.blocks {
            let (inputs, outputs, s) = (block.inputs, block.outputs, block.stride);
            dispatch(
                batch,
                &self.pipes.up_gather,
                [
                    read(current),
                    records(bases),
                    read(STATE),
                    floats_read(block.scale),
                    floats_read(block.shift),
                    floats_read(block.alpha),
                    write(GATHER),
                ],
                &[
                    narrow(inputs)?,
                    narrow(frames)?,
                    narrow(block.up_context)?,
                    narrow(seats)?,
                ],
                [(2 * inputs).div_ceil(256), seats * frames, 1],
                [256, 1, 1],
            )?;
            self.keep(
                batch,
                current,
                bases,
                (inputs, frames, 1, block.up_context),
                Some((block.scale, block.shift)),
                Some(block.alpha),
                seats,
            )?;
            self.gemm(
                batch,
                GATHER,
                block.up,
                block.up_bias,
                next,
                (seats * frames, s * outputs, 2 * inputs),
                false,
                outputs,
            )?;
            frames *= s;
            for unit in &block.units {
                self.depthwise(
                    batch,
                    (next, V3, STATE),
                    bases,
                    (outputs, frames, unit.dilation, unit.context),
                    (unit.dw, unit.dw_bias),
                    (Some(unit.alpha_in), Some(unit.alpha_mid)),
                    seats,
                )?;
                self.keep(
                    batch,
                    next,
                    bases,
                    (outputs, frames, (KERNEL - 1) * unit.dilation, unit.context),
                    None,
                    Some(unit.alpha_in),
                    seats,
                )?;
                self.gemm(
                    batch,
                    V3,
                    unit.mix,
                    unit.mix_bias,
                    next,
                    (seats * frames, outputs, outputs),
                    true,
                    outputs,
                )?;
            }
            std::mem::swap(&mut current, &mut next);
        }
        let channels = vae.last_channels;
        dispatch(
            batch,
            &self.pipes.last,
            [
                read(current),
                records(bases),
                read(STATE),
                floats_read(vae.last),
                floats_read(vae.last_alpha),
                write(SAMPLES),
            ],
            &[
                narrow(channels)?,
                narrow(frames)?,
                narrow(vae.last_context)?,
                narrow(seats)?,
                vae.last_bias.to_bits(),
            ],
            [(seats * frames).div_ceil(256), 1, 1],
            [256, 1, 1],
        )?;
        self.keep(
            batch,
            current,
            bases,
            (channels, frames, KERNEL - 1, vae.last_context),
            None,
            Some(vae.last_alpha),
            seats,
        )
    }
}

/// A binding for an input a kernel is told not to read.
const fn nothing() -> Floats {
    Floats {
        slot: DERIVED,
        offset: 0,
        count: 1,
    }
}

impl VoxEngine {
    /// **Replaces the seats' cache buffers for `target` blocks**, larger or smaller (never below a live block), keeping
    /// every byte below it, with `moves` made in the same replacement: the hybrid engine's road over this engine's
    /// buffers (a growth held to the device's room, then charged; a cut down built first and credited after).
    fn cut_caches_for(
        &mut self,
        device: &MetalDevice,
        target: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        let before = self.pool.committed_blocks();
        if target < before {
            let paging = self
                .pool
                .plan_down(target, || crate::seats::device_can_give(device))?;
            let regrown = self.recut_caches(device, paging, moves)?;
            self.pool.commit(target)?;
            for (place, buffer) in regrown {
                self.set[place] = buffer;
            }
            return Ok(());
        }
        let free = || crate::seats::device_can_give(device);
        self.pool.plan_up(target, free)?;
        let charged = self.pool.budget_caches();
        self.pool.commit(target)?;
        let grown = self
            .pool
            .budget_caches()
            .zip(charged)
            .map_or(0, |(now, was)| now.saturating_sub(was));
        let paging = self.pool.paging();
        let regrown = match self.recut_caches(device, paging, moves) {
            Ok(regrown) => regrown,
            Err(error) => {
                self.pool.rewind_commit(before)?;
                return self.pool.backed(grown, free, Err(error));
            }
        };
        for (place, buffer) in regrown {
            self.set[place] = buffer;
        }
        Ok(())
    }

    /// The cache buffers re-cut for `paging`, each holding what the old one held below it, moved blocks copied.
    fn recut_caches(
        &self,
        device: &MetalDevice,
        paging: crate::shape::KvPaging,
        moves: &[(u32, u32)],
    ) -> AppleResult<Vec<(usize, MetalBuffer)>> {
        let mut regrown = Vec::new();
        for place in CACHES..self.set.len() {
            let (bytes, block) = if (place - CACHES).is_multiple_of(2) {
                (paging.key_cache_bytes(), paging.key_block_bytes())
            } else {
                (paging.value_cache_bytes(), paging.value_block_bytes())
            };
            let old = self.set.get(place).ok_or(AppleRefusal::OutOfRange)?;
            let mut new = crate::seats::regrown(device, self.pool.holding(), old, bytes)?;
            crate::seats::copy_moved_blocks(old, &mut new, moves, block)?;
            regrown.push((place, new));
        }
        Ok(regrown)
    }
}

impl crate::pool_view::ArenaHost for VoxEngine {
    fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    fn pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    fn arenas(&self) -> Vec<(tenta_pool_runtime::ArenaKind, &MetalBuffer)> {
        self.set
            .iter()
            .skip(CACHES)
            .enumerate()
            .map(|(place, buffer)| {
                let layer = u32::try_from(place / 2).unwrap_or(u32::MAX);
                let kind = if place % 2 == 0 {
                    tenta_pool_runtime::ArenaKind::Key { layer }
                } else {
                    tenta_pool_runtime::ArenaKind::Value { layer }
                };
                (kind, buffer)
            })
            .collect()
    }

    fn arenas_mut(&mut self) -> Vec<&mut MetalBuffer> {
        self.set.iter_mut().skip(CACHES).collect()
    }

    fn replace_arenas(&mut self, device: &MetalDevice, blocks: usize) -> AppleResult<()> {
        self.cut_caches_for(device, blocks, &[])
    }

    fn replace_arenas_moving(
        &mut self,
        device: &MetalDevice,
        blocks: usize,
        moves: &[(u32, u32)],
    ) -> AppleResult<()> {
        self.cut_caches_for(device, blocks, moves)
    }

    fn pending_verify(&self) -> bool {
        false
    }

    /// **The stream state records the promised seats still want**: none, since a seat's record is charged at its
    /// prefill, before its promise.
    fn records_still_wanted(&self, _region: Option<usize>, _optional: bool) -> u64 {
        0
    }
}
