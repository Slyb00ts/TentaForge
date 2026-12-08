// =============================================================================
// File: whisper.rs
// Description: The Whisper engine on one AMD card (TF-P02-129, ADR-0060): the encoder over one 30 s log-mel window, the cross keys and values it leaves in a seat's cross region, and the decoder step (causal self-attention over the seat's half-precision cache, cross-attention over the region, the tied vocabulary head) answering the logits rows the host's filters read.
// Example: let mut cut = WhisperCut::new(&context, &metadata, seats)?; cut.place(offset, bytes)?; let engine = cut.finish(&constants)?;
// =============================================================================

//! **The encoder**: `conv1` (mel bins to `d`, kernel 3, padding 1) and GELU, `conv2` (stride 2) and
//! GELU plus the stored position table, each one product over the input's rows read in place (a
//! convolution's columns are reordered kernel-major once, at the seal, so position `p`'s three
//! input rows are one contiguous span); pre-LayerNorm blocks of bidirectional attention (every
//! head flash style on the matrix unit over the queries, the keys and the values transposed) and a
//! GELU MLP; `ln_post`. **The
//! cross region** of a seat holds, for every decoder layer, the encoder output's `cross_attn.key`
//! (no bias) and `cross_attn.value` products in half precision (`[layer][key, value][position][d]`).
//! **The decoder**: the token embedding plus the learned position row; blocks of causal
//! self-attention over the seat's half-precision cache, cross-attention over the region and a GELU
//! MLP; `decoder.ln`; logits against the tied token embedding.
//!
//! **Numerics.** A weight is the file's half precision, exact in a product; an activation entering
//! a product is rounded to half once; every product accumulates in `f32` over ascending sixteen-
//! element steps; LayerNorm, softmax, attention, GELU and the residuals are `f32` in the fixed
//! orders `kernel-forge`'s `kernels::whisper` documents; cached keys and values are rounded to half.
//! No program mixes rows, so a token's logits are the same bits fed alone, in a batch of rows or in
//! a prompt cut into chunks, and a window's cross region is a function of its frames alone. No bit
//! identity with another engine is claimed.

use std::io;

use super::fences::{Extents, Reach};
use super::whisper_runner::{
    AttentionArgs, GemmArgs, GemmStore, WhisperRunner, embed_args, flash_args, half_bits,
    kv_store_args, layer_norm_args,
};
use crate::emitter::whisper_program::{WHISPER_KEYS_HELD, WHISPER_ROW_CHUNKS, WhisperKernel};
use crate::memory::{MemoryBuffer, MemoryKind};
use crate::submit::NativeContext;
use tenta_execution_artifact::{ResidentMetadata, ResidentMetadataSource, SpeechMetadata};

/// LayerNorm's epsilon in every Whisper block.
const EPSILON: f32 = 1e-5;
/// The head width of every Whisper size.
const HEAD: usize = 64;
/// `1 / √64`, the attention's scale.
const SCALE: f32 = 0.125;
/// The most rows one decoder step carries: the decoder's whole context.
const MAX_ROWS: usize = 448;

/// **Why a word was refused.** Every rule is checked before any work, so a refusal has no effect.
#[derive(Debug)]
pub(crate) enum AmdWhisperRefusal {
    /// The seat is not in the state the word needs: the ADR's `BUSY`.
    Busy(&'static str),
    /// The call names something the model or the seat cannot hold: the ADR's `INVALID`.
    Invalid(&'static str),
    /// A word or a road the Whisper engine has no part for: `INVALID`.
    Unsupported(String),
    /// The card refused or faulted; the seat holds no cross region after a failed encode.
    Device(io::Error),
}

/// **A refusal of the Whisper engine carried inside an `io::Error`**, so the plugin's
/// `device_refusal` reads it back as the speech refusal it is — `BUSY` or `INVALID`, never a lost
/// device.
#[derive(Debug)]
pub(crate) struct SpeechRefusal {
    pub busy: bool,
    pub reason: String,
}

impl std::fmt::Display for SpeechRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.reason)
    }
}

impl std::error::Error for SpeechRefusal {}

impl AmdWhisperRefusal {
    /// The refusal as an `io::Error`: a speech refusal inside, or the card's own error.
    #[must_use]
    pub(crate) fn into_io(self) -> io::Error {
        let (busy, reason) = match self {
            Self::Device(error) => return error,
            Self::Busy(why) => (true, why.to_owned()),
            Self::Invalid(why) => (false, why.to_owned()),
            Self::Unsupported(why) => (false, why),
        };
        io::Error::new(io::ErrorKind::InvalidInput, SpeechRefusal { busy, reason })
    }
}

impl std::fmt::Display for AmdWhisperRefusal {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Busy(why) => write!(formatter, "busy: {why}"),
            Self::Invalid(why) => write!(formatter, "invalid: {why}"),
            Self::Unsupported(why) => write!(formatter, "unsupported: {why}"),
            Self::Device(error) => write!(formatter, "device: {error}"),
        }
    }
}

impl From<io::Error> for AmdWhisperRefusal {
    fn from(error: io::Error) -> Self {
        Self::Device(error)
    }
}

fn invalid(what: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, what.into())
}

fn u32_of(value: usize) -> io::Result<u32> {
    u32::try_from(value).map_err(|_| invalid("a Whisper extent past 32 bits"))
}

/// **A Whisper model's shape**: the speech block's geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AmdWhisperShape {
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

impl AmdWhisperShape {
    /// The shape of a speech block, admitted: the programs' widths (multiples of 128 up to the
    /// widest row they hold, heads of 64), contexts the attention holds, and one width for both
    /// stacks.
    ///
    /// # Errors
    /// A shape these programs do not compute.
    pub(crate) fn of(speech: &SpeechMetadata) -> io::Result<Self> {
        let width = |value: u32| value as usize;
        let shape = Self {
            vocabulary: width(speech.vocabulary),
            audio_context: width(speech.audio_context),
            audio_state: width(speech.audio_state),
            audio_heads: width(speech.audio_heads),
            audio_layers: width(speech.audio_layers),
            text_context: width(speech.text_context),
            text_state: width(speech.text_state),
            text_heads: width(speech.text_heads),
            text_layers: width(speech.text_layers),
            mel_bins: width(speech.mel_bins),
        };
        let widest = 128 * WHISPER_ROW_CHUNKS as usize;
        let row = |w: usize| w > 0 && w.is_multiple_of(128) && w <= widest;
        if shape.vocabulary == 0
            || shape.audio_layers == 0
            || shape.text_layers == 0
            || shape.audio_state != shape.text_state
            || !row(shape.audio_state)
            || shape.audio_state != HEAD * shape.audio_heads
            || shape.text_state != HEAD * shape.text_heads
            || shape.audio_context == 0
            || shape.audio_context > WHISPER_KEYS_HELD as usize
            || shape.text_context == 0
            || shape.text_context > MAX_ROWS
            || shape.mel_bins == 0
            || !(3 * shape.mel_bins).is_multiple_of(16)
        {
            return Err(invalid("a Whisper shape the AMD programs do not compute"));
        }
        Ok(shape)
    }

    /// The feature frames one window carries: twice the encoder's positions.
    #[must_use]
    pub(crate) const fn frames(&self) -> usize {
        2 * self.audio_context
    }

    /// The bytes one seat's cross region takes (`SpeechMetadata::seat_bytes`'s first figure).
    #[must_use]
    pub(crate) const fn cross_region_bytes(&self) -> u64 {
        (self.text_layers * 2 * self.audio_context * self.text_state * 2) as u64
    }

    /// The bytes one seat's self cache takes over the decoder's whole context (the second).
    #[must_use]
    pub(crate) const fn self_cache_bytes(&self) -> u64 {
        (self.text_layers * 2 * self.text_context * self.text_state * 2) as u64
    }

    /// The encoder's score and probability rows, padded to the products' sixteen.
    const fn keys_padded(&self) -> usize {
        self.audio_context.next_multiple_of(16)
    }

    /// The logits row's stride: the vocabulary padded to the products' sixteen.
    const fn vocabulary_padded(&self) -> usize {
        self.vocabulary.next_multiple_of(16)
    }
}

/// The geometry a source declares (innermost first, as GGML writes it), its span and where it lies.
struct Source<'a> {
    record: &'a ResidentMetadataSource,
}

fn source<'a>(metadata: &'a ResidentMetadata, name: &str) -> io::Result<Source<'a>> {
    metadata
        .sources
        .iter()
        .find(|source| source.name == name)
        .map(|record| Source { record })
        .ok_or_else(|| invalid(format!("the Whisper image has no {name}")))
}

impl Source<'_> {
    /// A half-precision plane of `rows` rows of `columns`, in the weights span.
    fn plane(&self, rows: usize, columns: usize) -> io::Result<u64> {
        let r = self.record;
        if r.destination_span != 0
            || r.destination_encoding != 2
            || r.destination_length != (rows * columns * 2) as u64
            || r.source_dimensions.iter().product::<u64>() != (rows * columns) as u64
            || r.source_dimensions.last().copied() != Some(rows as u64)
        {
            return Err(invalid(format!(
                "{}: not a half plane of {rows} by {columns}",
                r.name
            )));
        }
        Ok(r.destination_offset)
    }

    /// An `f32` vector or table of `count` values, in the constants span.
    fn vector(&self, count: usize) -> io::Result<u64> {
        let r = self.record;
        if r.destination_span != 1
            || r.destination_encoding != 0
            || r.destination_length != (count * 4) as u64
        {
            return Err(invalid(format!("{}: not {count} f32 values", r.name)));
        }
        Ok(r.destination_offset)
    }
}

/// **The weights arena between its cut and the seal**: the weights span on the card, written as the
/// load's chunks arrive, and a host copy of the two convolutions, which the seal reorders.
pub(crate) struct WhisperCut {
    context: NativeContext,
    metadata: ResidentMetadata,
    shape: AmdWhisperShape,
    seats: usize,
    arena: MemoryBuffer,
    /// `(offset, bytes)` of the two convolutions in the weights span, and their host copies.
    convolutions: [(u64, Vec<u8>); 2],
}

impl WhisperCut {
    /// Cuts the arena for `metadata`'s weights span on `context`'s card, for `seats` seats.
    ///
    /// # Errors
    /// A shape the programs do not compute, more seats than the programs' 32-bit offsets address,
    /// or the card's refusal of the arena.
    pub(crate) fn new(
        context: &NativeContext,
        metadata: &ResidentMetadata,
        seats: usize,
    ) -> io::Result<Self> {
        let speech = metadata
            .speech
            .as_ref()
            .ok_or_else(|| invalid("a Whisper image carries the speech block"))?;
        let shape = AmdWhisperShape::of(speech)?;
        admit_seats(&shape, seats)?;
        let end = metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == 0)
            .map(|source| source.destination_offset + source.destination_length)
            .max()
            .ok_or_else(|| invalid("a Whisper image with no planes"))?;
        let mut arena =
            MemoryBuffer::allocate(context, end.next_multiple_of(4096), MemoryKind::DeviceData)?;
        // the model's weights on the card's ledger (ADR-0069 step 2a)
        arena.hold_as(crate::memory::ChargedAs::Weights);
        arena.zero()?;
        let (da, bins) = (shape.audio_state, shape.mel_bins);
        let conv = |name: &str, columns: usize| -> io::Result<(u64, Vec<u8>)> {
            let offset = source(metadata, name)?.plane(da, columns)?;
            Ok((offset, vec![0_u8; da * columns * 2]))
        };
        let convolutions = [
            conv("encoder.conv1.weight", 3 * bins)?,
            conv("encoder.conv2.weight", 3 * da)?,
        ];
        Ok(Self {
            context: context.clone(),
            metadata: metadata.clone(),
            shape,
            seats,
            arena,
            convolutions,
        })
    }

    /// The bytes the arena was cut for.
    pub(crate) fn arena_bytes(&self) -> u64 {
        self.arena.size() as u64
    }

    /// Places one verified-or-being-verified weights write at its arena offset.
    ///
    /// # Errors
    /// A write past the arena, or the card's refusal.
    pub(crate) fn place(&mut self, offset: u64, bytes: &[u8]) -> io::Result<()> {
        let at = usize::try_from(offset).map_err(|_| invalid("a weights offset"))?;
        self.arena.write(at, bytes)?;
        let end = offset + bytes.len() as u64;
        for (start, copy) in &mut self.convolutions {
            let stop = *start + copy.len() as u64;
            let (from, to) = (offset.max(*start), end.min(stop));
            if from < to {
                copy[(from - *start) as usize..(to - *start) as usize]
                    .copy_from_slice(&bytes[(from - offset) as usize..(to - offset) as usize]);
            }
        }
        Ok(())
    }

    /// **The engine**: the constants on the card, the convolutions reordered, every buffer of the
    /// seats and the scratch allocated, the programs emitted. Called by the seal alone, after
    /// every leaf is verified.
    ///
    /// # Errors
    /// A tensor of another geometry, or the card's refusal.
    pub(crate) fn finish(self, constants: &[u8]) -> io::Result<AmdWhisperEngine> {
        AmdWhisperEngine::new(self, constants)
    }
}

/// One product's weight on the card, and its bias when it has one.
#[derive(Clone, Copy)]
struct Mat {
    w: u64,
    bias: u64,
    n: u32,
    k: u32,
}

#[derive(Clone, Copy)]
struct Norm {
    gain: u64,
    bias: u64,
}

#[derive(Clone, Copy)]
struct Attention {
    query: Mat,
    key: Mat,
    value: Mat,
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
    attn: Attention,
    cross_ln: Norm,
    cross: Attention,
    mlp_ln: Norm,
    up: Mat,
    down: Mat,
}

/// The device buffers of one encoder window.
struct EncoderScratch {
    /// The window's log-mel, frame-major half precision with a zero frame before and after.
    mel: MemoryBuffer,
    /// `conv1`'s output, frame-major half precision with a zero frame before and after.
    x1: MemoryBuffer,
    x: MemoryBuffer,
    h: MemoryBuffer,
    q: MemoryBuffer,
    k: MemoryBuffer,
    /// The values transposed: `[d][keys padded]`, the padding zero.
    vt: MemoryBuffer,
    attended: MemoryBuffer,
    ff: MemoryBuffer,
    out: MemoryBuffer,
}

/// The device buffers of one decoder step, cut for `MAX_ROWS`.
struct DecoderScratch {
    /// Host memory: tokens, positions, seats, self lengths and cross lengths, `MAX_ROWS` each.
    inputs: MemoryBuffer,
    x: MemoryBuffer,
    h: MemoryBuffer,
    q: MemoryBuffer,
    k: MemoryBuffer,
    v: MemoryBuffer,
    attended: MemoryBuffer,
    ff: MemoryBuffer,
    /// Host memory: one logits row a segment.
    logits: MemoryBuffer,
}

/// Where the inputs block's five arrays start, in bytes.
const INPUT_ARRAY: usize = 4 * MAX_ROWS;

/// **One seat's run of a decoder step**: its tokens at consecutive positions from `first`. The
/// logits of its last token are answered.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct WhisperSegment {
    pub slot: usize,
    pub first: usize,
    pub tokens: Vec<u32>,
}

/// **The bytes this engine holds**, for the placement ledger.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct WhisperBytes {
    /// The planes, the reordered convolutions and the constants, on the card.
    pub weights: u64,
    /// Every seat's cross region and self cache, on the card.
    pub cache: u64,
    /// The encoder's and the decoder's scratch and the code, on the card.
    pub working: u64,
    /// The step's inputs, the logits and the argument arena, in host memory.
    pub host: u64,
}

/// **The Whisper engine of one model on one card.**
pub struct AmdWhisperEngine {
    context: NativeContext,
    /// What the card had free when the engine's context opened, as every engine's report reads it.
    opened_with: u64,
    runner: WhisperRunner,
    shape: AmdWhisperShape,
    seats: usize,
    _arena: MemoryBuffer,
    _constants: MemoryBuffer,
    _convolutions: MemoryBuffer,
    conv1: Mat,
    conv2: Mat,
    encoder_positions: u64,
    decoder_positions: u64,
    ln_post: Norm,
    decoder_ln: Norm,
    embedding: u64,
    encoder_layers: Vec<EncoderLayer>,
    decoder_layers: Vec<DecoderLayer>,
    /// Every decoder layer's self cache: keys then values, `[layer][key, value][seat][position][d]`.
    self_cache: MemoryBuffer,
    /// Every seat's cross region: `[seat][layer][key, value][position][d]`.
    cross: MemoryBuffer,
    cross_ready: Vec<bool>,
    encoder: EncoderScratch,
    decoder: DecoderScratch,
    /// The segments of the last step, whose logits rows `logits` holds.
    last_segments: usize,
    bytes: WhisperBytes,
    /// **Every buffer of the engine's**, which its dispatches' stated ranges are cut by ([`super::fences`]).
    extents: Extents,
}

// SAFETY: as for `ResidentEngine`: the buffers are mapped KFD allocations owned by the process, and
// every engine lives inside `AmdBackend`, reached through its lock or taken out of it by one
// stepping thread at a time (TF-P02-117).
unsafe impl Send for AmdWhisperEngine {}

fn mat(
    metadata: &ResidentMetadata,
    arena: u64,
    constants: u64,
    weight: &str,
    bias: Option<&str>,
    n: usize,
    k: usize,
) -> io::Result<Mat> {
    let w = arena + source(metadata, weight)?.plane(n, k)?;
    let bias = match bias {
        Some(name) => constants + source(metadata, name)?.vector(n)?,
        None => 0,
    };
    Ok(Mat {
        w,
        bias,
        n: u32_of(n)?,
        k: u32_of(k)?,
    })
}

fn norm(
    metadata: &ResidentMetadata,
    constants: u64,
    prefix: &str,
    width: usize,
) -> io::Result<Norm> {
    Ok(Norm {
        gain: constants + source(metadata, &format!("{prefix}.weight"))?.vector(width)?,
        bias: constants + source(metadata, &format!("{prefix}.bias"))?.vector(width)?,
    })
}

fn attention(
    metadata: &ResidentMetadata,
    arena: u64,
    constants: u64,
    prefix: &str,
    d: usize,
) -> io::Result<Attention> {
    let named = |part: &str, bias: bool| {
        mat(
            metadata,
            arena,
            constants,
            &format!("{prefix}.{part}.weight"),
            bias.then(|| format!("{prefix}.{part}.bias")).as_deref(),
            d,
            d,
        )
    };
    Ok(Attention {
        query: named("query", true)?,
        key: named("key", false)?,
        value: named("value", true)?,
        out: named("out", true)?,
    })
}

/// Reorders a convolution's rows from `(in, kernel)` to `(kernel, in)`: column `c · 3 + t` of the
/// file is column `t · channels + c` here, so position `p`'s three input rows are one span.
fn kernel_major(bytes: &[u8], rows: usize, channels: usize) -> Vec<u8> {
    let columns = 3 * channels;
    let mut out = vec![0_u8; bytes.len()];
    for row in 0..rows {
        for c in 0..channels {
            for t in 0..3 {
                let from = (row * columns + c * 3 + t) * 2;
                let to = (row * columns + t * channels + c) * 2;
                out[to..to + 2].copy_from_slice(&bytes[from..from + 2]);
            }
        }
    }
    out
}

fn device(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        (bytes.max(4) as u64).next_multiple_of(4096),
        MemoryKind::DeviceData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

fn host(context: &NativeContext, bytes: usize) -> io::Result<MemoryBuffer> {
    let mut buffer = MemoryBuffer::allocate(
        context,
        (bytes.max(4) as u64).next_multiple_of(4096),
        MemoryKind::HostData,
    )?;
    buffer.zero()?;
    Ok(buffer)
}

/// **Whether `seats` seats' cross regions are addressed by the programs' 32-bit offsets**: no seat,
/// or more than they address, is refused, by [`WhisperCut::new`] and by the pricing word
/// ([`whisper_working_set`]) alike.
///
/// # Errors
/// No seat, or more seats than the cross region's offsets address.
fn admit_seats(shape: &AmdWhisperShape, seats: usize) -> io::Result<()> {
    if seats == 0 || (seats as u64).saturating_mul(shape.cross_region_bytes()) >= 1 << 32 {
        return Err(invalid(
            "no seat, or more seats than the cross region's 32-bit offsets address",
        ));
    }
    Ok(())
}

/// **The bytes a buffer of `bytes` takes once allocated**: [`device`]'s and [`host`]'s rounding.
const fn allocated(bytes: usize) -> u64 {
    let bytes = if bytes < 4 { 4 } else { bytes };
    (bytes as u64).next_multiple_of(4096)
}

/// **The buffers a Whisper engine asks for beside its weights and caches**, in bytes before the page
/// rounding, for a shape and `seats` seats: the encoder's ten and the decoder's seven on the card, the
/// decoder's inputs block and the seats' logits rows in host memory. The one list
/// [`AmdWhisperEngine::new`] allocates and the pricing word sums (ABI 58, [`whisper_working_set`]), so
/// the working set a host is told before a load is the one the engine cuts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WhisperScratchBytes {
    /// `mel, x1, x, h, q, k, vt, attended, ff, out`.
    pub encoder: [usize; 10],
    /// `x, h, q, k, v, attended, ff`.
    pub decoder: [usize; 7],
    pub inputs: usize,
    pub logits: usize,
}

impl WhisperScratchBytes {
    pub(crate) const fn of(shape: &AmdWhisperShape, seats: usize) -> Self {
        let (da, dt, bins) = (shape.audio_state, shape.text_state, shape.mel_bins);
        let (frames, p, pp) = (shape.frames(), shape.audio_context, shape.keys_padded());
        Self {
            encoder: [
                (frames + 2) * bins * 2,
                (frames + 2) * da * 2,
                p * da * 4,
                p * da * 2,
                // the queries and keys hold the flash attention's padded rows, zeros never written
                p.next_multiple_of(32) * da * 2,
                p.next_multiple_of(32) * da * 2,
                da * pp * 2,
                p * da * 2,
                p * 4 * da * 2,
                p * da * 2,
            ],
            decoder: [
                MAX_ROWS * dt * 4,
                MAX_ROWS * dt * 2,
                MAX_ROWS * dt * 4,
                MAX_ROWS * dt * 4,
                MAX_ROWS * dt * 4,
                MAX_ROWS * dt * 2,
                MAX_ROWS * 4 * dt * 2,
            ],
            inputs: 5 * INPUT_ARRAY,
            logits: seats * shape.vocabulary_padded() * 4,
        }
    }
}

/// **The two convolutions reordered kernel-major in one buffer**: where the second starts (a
/// 256-byte boundary past the first) and the bytes the buffer asks for.
const fn convolutions_bytes(shape: &AmdWhisperShape) -> (usize, usize) {
    let (da, bins) = (shape.audio_state, shape.mel_bins);
    let second = (da * 3 * bins * 2).next_multiple_of(256);
    (second, second + da * 3 * da * 2)
}

/// **The weights a Whisper model puts on the card** (ABI 57 `device_weight_bytes`), from its
/// resident metadata before the load: the weights span as [`WhisperCut::new`] cuts it, the
/// constants span the seal uploads beside it and the reordered convolutions, each a buffer rounded
/// to the page, as [`WhisperBytes::weights`] counts them once loaded.
///
/// # Errors
/// A metadata with no speech block or no planes, or a shape these programs do not compute.
pub(crate) fn whisper_weight_bytes(metadata: &ResidentMetadata) -> io::Result<u64> {
    let speech = metadata
        .speech
        .as_ref()
        .ok_or_else(|| invalid("a Whisper image carries the speech block"))?;
    let shape = AmdWhisperShape::of(speech)?;
    let span_end = |span: u32| {
        metadata
            .sources
            .iter()
            .filter(|source| source.destination_span == span)
            .map(|source| source.destination_offset + source.destination_length)
            .max()
    };
    let arena = span_end(0).ok_or_else(|| invalid("a Whisper image with no planes"))?;
    let constants = usize::try_from(span_end(1).unwrap_or(0))
        .map_err(|_| invalid("a constants span past this platform's word"))?;
    Ok(arena.next_multiple_of(4096)
        + allocated(constants)
        + allocated(convolutions_bytes(&shape).1))
}

/// **What a Whisper engine holds beside its weights and its caches** (ABI 51's parts, priced from
/// the resident metadata, ABI 58): the runner's code and queue on the card (its `code`), the
/// encoder's and decoder's scratch on the card (its `pass_scratch`), each allocation as the ledger
/// counts it (a page) and as the driver charges it (a granule), and the inputs block, the seats'
/// logits rows and the runner's arguments in host memory (`host_held_bytes`). The seats' self
/// caches and cross regions are the ledger's cache, not here.
///
/// # Errors
/// A metadata with no speech block, a shape these programs do not compute, or a seat count the
/// seal refuses ([`admit_seats`]).
pub(crate) fn whisper_working_set(
    metadata: &ResidentMetadata,
    seats: usize,
    cwsr_size: u32,
) -> io::Result<tenta_device::plugin::repr::WorkingSetRepr> {
    let speech = metadata
        .speech
        .as_ref()
        .ok_or_else(|| invalid("a Whisper image carries the speech block"))?;
    let shape = AmdWhisperShape::of(speech)?;
    admit_seats(&shape, seats)?;
    let sizes = WhisperScratchBytes::of(&shape, seats);
    let mut runner = WhisperRunner::<WhisperKernel>::card_bytes().to_vec();
    runner.extend(crate::queue::device_buffer_bytes(cwsr_size));
    let scratch: Vec<u64> = sizes
        .encoder
        .iter()
        .chain(&sizes.decoder)
        .map(|bytes| allocated(*bytes))
        .collect();
    let host = allocated(sizes.inputs) + allocated(sizes.logits);
    runner_working_set(&runner, &scratch, host).map_err(|past| invalid(past.to_string()))
}

/// **A working set of a runner's allocations and an engine's scratch on the card**, each counted as
/// the ledger counts it (rounded to the page) and charged as the driver charges it (to the granule):
/// the runner's its `code_bytes`, the scratch its `pass_scratch_bytes`, `host` its host bytes. Read
/// by the Whisper engine and the vision tower, which share the runner.
pub(crate) fn runner_working_set(
    runner: &[u64],
    scratch: &[u64],
    host: u64,
) -> Result<tenta_device::plugin::repr::WorkingSetRepr, tenta_pool_runtime::PricedPastSixtyFourBits>
{
    let charge = crate::kernels::chunk::CHARGE;
    tenta_pool_runtime::price(
        &tenta_pool_runtime::WorkingParts {
            code: runner.to_vec(),
            pass_scratch: scratch.to_vec(),
            host_held: host,
            ..tenta_pool_runtime::WorkingParts::default()
        },
        tenta_pool_runtime::AllocationCharge {
            page: charge.page(),
            granule: charge.granule(),
        },
    )
}

impl AmdWhisperEngine {
    #[allow(clippy::too_many_lines)]
    fn new(cut: WhisperCut, constants: &[u8]) -> io::Result<Self> {
        let WhisperCut {
            context,
            metadata,
            shape,
            seats,
            arena,
            convolutions,
        } = cut;
        let m = &metadata;
        let (da, dt, bins) = (shape.audio_state, shape.text_state, shape.mel_bins);
        let mut constants_buffer = device(&context, constants.len())?;
        constants_buffer.write(0, constants)?;
        let (a, c) = (arena.va(), constants_buffer.va());
        // the two convolutions reordered kernel-major, each on a 256-byte boundary
        let [(_, conv1_bytes), (_, conv2_bytes)] = convolutions;
        let conv1_bytes = kernel_major(&conv1_bytes, da, bins);
        let conv2_bytes = kernel_major(&conv2_bytes, da, da);
        let (second, convolutions_length) = convolutions_bytes(&shape);
        let mut convs = device(&context, convolutions_length)?;
        convs.write(0, &conv1_bytes)?;
        convs.write(second, &conv2_bytes)?;
        let conv1 = Mat {
            w: convs.va(),
            bias: c + source(m, "encoder.conv1.bias")?.vector(da)?,
            n: u32_of(da)?,
            k: u32_of(3 * bins)?,
        };
        let conv2 = Mat {
            w: convs.va() + second as u64,
            bias: c + source(m, "encoder.conv2.bias")?.vector(da)?,
            n: u32_of(da)?,
            k: u32_of(3 * da)?,
        };
        let encoder_positions =
            c + source(m, "encoder.positional_embedding")?.vector(shape.audio_context * da)?;
        let decoder_positions =
            c + source(m, "decoder.positional_embedding")?.vector(shape.text_context * dt)?;
        let mut encoder_layers = Vec::with_capacity(shape.audio_layers);
        for l in 0..shape.audio_layers {
            let p = format!("encoder.blocks.{l}");
            encoder_layers.push(EncoderLayer {
                attn_ln: norm(m, c, &format!("{p}.attn_ln"), da)?,
                attn: attention(m, a, c, &format!("{p}.attn"), da)?,
                mlp_ln: norm(m, c, &format!("{p}.mlp_ln"), da)?,
                up: mat(
                    m,
                    a,
                    c,
                    &format!("{p}.mlp.0.weight"),
                    Some(&format!("{p}.mlp.0.bias")),
                    4 * da,
                    da,
                )?,
                down: mat(
                    m,
                    a,
                    c,
                    &format!("{p}.mlp.2.weight"),
                    Some(&format!("{p}.mlp.2.bias")),
                    da,
                    4 * da,
                )?,
            });
        }
        let mut decoder_layers = Vec::with_capacity(shape.text_layers);
        for l in 0..shape.text_layers {
            let p = format!("decoder.blocks.{l}");
            decoder_layers.push(DecoderLayer {
                attn_ln: norm(m, c, &format!("{p}.attn_ln"), dt)?,
                attn: attention(m, a, c, &format!("{p}.attn"), dt)?,
                cross_ln: norm(m, c, &format!("{p}.cross_attn_ln"), dt)?,
                cross: attention(m, a, c, &format!("{p}.cross_attn"), dt)?,
                mlp_ln: norm(m, c, &format!("{p}.mlp_ln"), dt)?,
                up: mat(
                    m,
                    a,
                    c,
                    &format!("{p}.mlp.0.weight"),
                    Some(&format!("{p}.mlp.0.bias")),
                    4 * dt,
                    dt,
                )?,
                down: mat(
                    m,
                    a,
                    c,
                    &format!("{p}.mlp.2.weight"),
                    Some(&format!("{p}.mlp.2.bias")),
                    dt,
                    4 * dt,
                )?,
            });
        }
        let embedding =
            a + source(m, "decoder.token_embedding.weight")?.plane(shape.vocabulary, dt)?;
        let ln_post = norm(m, c, "encoder.ln_post", da)?;
        let decoder_ln = norm(m, c, "decoder.ln", dt)?;

        let sizes = WhisperScratchBytes::of(&shape, seats);
        let [mel, x1, x, h, q, k, vt, attended, ff, out] = sizes.encoder;
        let encoder = EncoderScratch {
            mel: device(&context, mel)?,
            x1: device(&context, x1)?,
            x: device(&context, x)?,
            h: device(&context, h)?,
            q: device(&context, q)?,
            k: device(&context, k)?,
            vt: device(&context, vt)?,
            attended: device(&context, attended)?,
            ff: device(&context, ff)?,
            out: device(&context, out)?,
        };
        let [x, h, q, k, v, attended, ff] = sizes.decoder;
        let decoder = DecoderScratch {
            inputs: host(&context, sizes.inputs)?,
            x: device(&context, x)?,
            h: device(&context, h)?,
            q: device(&context, q)?,
            k: device(&context, k)?,
            v: device(&context, v)?,
            attended: device(&context, attended)?,
            ff: device(&context, ff)?,
            logits: host(&context, sizes.logits)?,
        };
        let self_cache = device(
            &context,
            usize::try_from(shape.self_cache_bytes()).map_err(|_| invalid("the self cache"))?
                * seats,
        )?;
        let cross = device(
            &context,
            usize::try_from(shape.cross_region_bytes()).map_err(|_| invalid("the cross region"))?
                * seats,
        )?;
        let runner = WhisperRunner::open(&context)?;
        let scratch_bytes = [
            &encoder.mel,
            &encoder.x1,
            &encoder.x,
            &encoder.h,
            &encoder.q,
            &encoder.k,
            &encoder.vt,
            &encoder.attended,
            &encoder.ff,
            &encoder.out,
            &decoder.x,
            &decoder.h,
            &decoder.q,
            &decoder.k,
            &decoder.v,
            &decoder.attended,
            &decoder.ff,
        ]
        .iter()
        .map(|buffer| buffer.size() as u64)
        .sum::<u64>();
        let extents = Extents::new(
            [
                &arena,
                &constants_buffer,
                &convs,
                &self_cache,
                &cross,
                &encoder.mel,
                &encoder.x1,
                &encoder.x,
                &encoder.h,
                &encoder.q,
                &encoder.k,
                &encoder.vt,
                &encoder.attended,
                &encoder.ff,
                &encoder.out,
                &decoder.inputs,
                &decoder.x,
                &decoder.h,
                &decoder.q,
                &decoder.k,
                &decoder.v,
                &decoder.attended,
                &decoder.ff,
                &decoder.logits,
            ]
            .map(|buffer| buffer.va()..buffer.va() + buffer.size() as u64),
        );
        let [code, arguments] = WhisperRunner::<WhisperKernel>::card_bytes();
        let bytes = WhisperBytes {
            weights: arena.size() as u64 + constants_buffer.size() as u64 + convs.size() as u64,
            cache: self_cache.size() as u64 + cross.size() as u64,
            working: scratch_bytes + code + arguments,
            host: decoder.inputs.size() as u64 + decoder.logits.size() as u64,
        };
        Ok(Self {
            opened_with: context.opened_with(),
            context,
            runner,
            shape,
            seats,
            _arena: arena,
            _constants: constants_buffer,
            _convolutions: convs,
            conv1,
            conv2,
            encoder_positions,
            decoder_positions,
            ln_post,
            decoder_ln,
            embedding,
            encoder_layers,
            decoder_layers,
            self_cache,
            cross,
            cross_ready: vec![false; seats],
            encoder,
            decoder,
            last_segments: 0,
            bytes,
            extents,
        })
    }

    /// The dispatch road, for the checks' profile.
    #[cfg(test)]
    pub(crate) fn runner_mut(&mut self) -> &mut WhisperRunner {
        &mut self.runner
    }

    /// The model's shape.
    #[must_use]
    pub(crate) const fn shape(&self) -> &AmdWhisperShape {
        &self.shape
    }

    /// The card this engine runs on.
    #[must_use]
    pub(crate) const fn card(&self) -> &NativeContext {
        &self.context
    }

    /// **The pool behind the seats**: none in blocks — a seat's cross region and self cache are
    /// its own, cut at the seal — and the bytes of every seat's.
    #[must_use]
    pub(crate) const fn kv_pool(&self) -> crate::kernels::chunk::KvPool {
        crate::kernels::chunk::KvPool::reported(
            0,
            0,
            self.bytes.cache,
            None,
            crate::kernels::chunk::KvPoolSize::Whole,
            None,
        )
    }

    /// **Where this engine put what it needed**, off the card's ledger, as every engine reports
    /// it: the weights whole on the card, the seats' cross regions and self caches as the cache.
    ///
    /// # Errors
    /// The card's refusal to answer its memory.
    pub(crate) fn placement(
        &self,
    ) -> io::Result<(
        crate::kernels::chunk::Placement,
        crate::memory::RetentionReport,
    )> {
        let ledger = self.context.resident();
        let plan = crate::kernels::chunk::Placement::reported(
            self.opened_with,
            self.context.device_memory()?.available(),
            self.bytes.weights,
            self.bytes.weights,
            0,
            &[
                std::slice::from_ref(&self.cross),
                std::slice::from_ref(&self.self_cache),
            ],
            ledger.on_the_card(),
            ledger.in_host_memory(),
        );
        Ok((plan, self.context.retention_report()))
    }

    /// **Releases the seat's cross region.** The seat's self cache is overwritten by its next
    /// window's tokens, so nothing else moves.
    ///
    /// # Errors
    /// A seat outside the engine's.
    pub(crate) fn drop_cross(&mut self, slot: usize) -> Result<(), AmdWhisperRefusal> {
        *self
            .cross_ready
            .get_mut(slot)
            .ok_or(AmdWhisperRefusal::Invalid("a seat outside the engine's"))? = false;
        Ok(())
    }

    /// Queues one product on whichever tile shape its rows want.
    fn product(&mut self, args: &GemmArgs) -> io::Result<()> {
        self.product_queued(args, true)
    }

    /// [`Self::product`], beside the dispatch before it when `barrier` is false.
    fn product_queued(&mut self, args: &GemmArgs, barrier: bool) -> io::Result<()> {
        let kernel = if args.m > 16 {
            WhisperKernel::Gemm4x4
        } else if args.k.is_multiple_of(128) {
            WhisperKernel::Gemm1x1s8
        } else {
            WhisperKernel::Gemm4x1
        };
        let (bytes, groups) = args.encode(kernel)?;
        let (reads, writes) = args.reaches();
        self.runner.state_next(&self.extents, &reads, &writes);
        if barrier {
            self.runner.push(kernel, groups, &bytes)
        } else {
            self.runner.push_beside(kernel, groups, &bytes)
        }
    }

    /// [`Self::linear`] beside the dispatch before it: it reads what that one reads and writes
    /// what nothing between them reads.
    fn linear_beside(
        &mut self,
        w: Mat,
        x: u64,
        c: u64,
        rows: u32,
        store: GemmStore,
    ) -> io::Result<()> {
        let mut args = GemmArgs::plain(w.w, x, c, w.n, rows, w.k);
        args.bias = w.bias;
        args.store = store;
        self.product_queued(&args, false)
    }

    /// `C = X · Wᵀ (+ bias)` over `rows` packed rows of `x` (half), into `c`.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &mut self,
        w: Mat,
        x: u64,
        c: u64,
        rows: u32,
        store: GemmStore,
        gelu: bool,
        residual: u64,
    ) -> io::Result<()> {
        let mut args = GemmArgs::plain(w.w, x, c, w.n, rows, w.k);
        args.bias = w.bias;
        args.store = store;
        args.gelu = gelu;
        args.residual = residual;
        self.product(&args)
    }

    fn layer_norm(&mut self, x: u64, norm: Norm, y: u64, rows: u32, width: u32) -> io::Result<()> {
        let args = layer_norm_args(x, norm.gain, norm.bias, y, width, EPSILON)?;
        self.runner.state_next(
            &self.extents,
            &[
                Reach::Buffer(x),
                Reach::Buffer(norm.gain),
                Reach::Buffer(norm.bias),
            ],
            &[Reach::Buffer(y)],
        );
        self.runner.push(WhisperKernel::LayerNorm, rows, &args)
    }

    /// **Runs the encoder on one window** (`bins` by `frames` log-mel values, bin-major) into the
    /// seat's cross region and answers the cross positions written.
    ///
    /// # Errors
    /// [`AmdWhisperRefusal::Busy`] for a seat that holds a cross region, [`AmdWhisperRefusal::Invalid`]
    /// for a seat or a window the model does not take — both before any work — or the card's
    /// failure, which leaves the seat with no cross region.
    pub(crate) fn encode_features(
        &mut self,
        slot: usize,
        bins: usize,
        frames: usize,
        mel: &[f32],
    ) -> Result<usize, AmdWhisperRefusal> {
        if slot >= self.seats {
            return Err(AmdWhisperRefusal::Invalid("a seat outside the engine's"));
        }
        if self.cross_ready[slot] {
            return Err(AmdWhisperRefusal::Busy("a seat that holds a cross region"));
        }
        if bins != self.shape.mel_bins
            || frames != self.shape.frames()
            || mel.len() != bins * frames
        {
            return Err(AmdWhisperRefusal::Invalid(
                "a window of another shape than the model's",
            ));
        }
        if let Err(error) = self.encode_window(slot, mel) {
            self.runner.discard();
            return Err(AmdWhisperRefusal::Device(error));
        }
        self.cross_ready[slot] = true;
        Ok(self.shape.audio_context)
    }

    #[allow(clippy::too_many_lines)]
    fn encode_window(&mut self, slot: usize, mel: &[f32]) -> io::Result<()> {
        let shape = self.shape;
        let (da, bins, frames) = (shape.audio_state, shape.mel_bins, shape.frames());
        let (p, pp, heads) = (shape.audio_context, shape.keys_padded(), shape.audio_heads);
        // the window frame-major in half precision, frame zero and the last the zero padding
        let mut transposed = vec![0_u8; (frames + 2) * bins * 2];
        for bin in 0..bins {
            for frame in 0..frames {
                let at = ((frame + 1) * bins + bin) * 2;
                transposed[at..at + 2]
                    .copy_from_slice(&half_bits(mel[bin * frames + frame]).to_le_bytes());
            }
        }
        self.encoder.mel.write(0, &transposed)?;
        let e = |buffer: &MemoryBuffer| buffer.va();
        let (mel_va, x1, x, h) = (
            e(&self.encoder.mel),
            e(&self.encoder.x1),
            e(&self.encoder.x),
            e(&self.encoder.h),
        );
        let (q, k, vt, attended, ff, out) = (
            e(&self.encoder.q),
            e(&self.encoder.k),
            e(&self.encoder.vt),
            e(&self.encoder.attended),
            e(&self.encoder.ff),
            e(&self.encoder.out),
        );
        let (da32, p32, pp32, frames32) = (u32_of(da)?, u32_of(p)?, u32_of(pp)?, u32_of(frames)?);
        // conv1: frame t's input is the frames t - 1, t, t + 1: rows t, t + 1, t + 2 of `mel`
        let mut args = GemmArgs::plain(
            self.conv1.w,
            mel_va,
            x1 + (da * 2) as u64,
            da32,
            frames32,
            self.conv1.k,
        );
        args.ldx = u32_of(bins)?;
        args.ldc = da32;
        args.bias = self.conv1.bias;
        args.gelu = true;
        args.store = GemmStore::Half;
        self.product(&args)?;
        // conv2: position p's input is the frames 2p - 1, 2p, 2p + 1: rows 2p .. 2p + 2 of `x1`
        let mut args = GemmArgs::plain(self.conv2.w, x1, x, da32, p32, self.conv2.k);
        args.ldx = 2 * da32;
        args.ldc = da32;
        args.bias = self.conv2.bias;
        args.gelu = true;
        args.residual = self.encoder_positions;
        self.product(&args)?;
        for index in 0..self.encoder_layers.len() {
            let layer = &self.encoder_layers[index];
            let (attn_ln, attn, mlp_ln, up, down) = (
                layer.attn_ln,
                layer.attn,
                layer.mlp_ln,
                layer.up,
                layer.down,
            );
            self.layer_norm(x, attn_ln, h, p32, da32)?;
            // the three projections read `h` alone and write three buffers: one barrier for them
            self.linear(attn.query, h, q, p32, GemmStore::Half, false, 0)?;
            self.linear_beside(attn.key, h, k, p32, GemmStore::Half)?;
            let mut values = GemmArgs::plain(attn.value.w, h, vt, da32, p32, da32);
            values.bias = attn.value.bias;
            values.store = GemmStore::HalfTransposed;
            values.ldc = pp32;
            self.product_queued(&values, false)?;
            // every head's attention over every position, flash style on the matrix unit
            let (flash, groups) =
                flash_args(q, k, vt, attended, p32, da32, pp32, u32_of(heads)?, SCALE)?;
            self.runner.state_next(
                &self.extents,
                &[Reach::Buffer(q), Reach::Buffer(k), Reach::Buffer(vt)],
                &[Reach::Buffer(attended)],
            );
            self.runner.push(WhisperKernel::Flash, groups, &flash)?;
            self.linear(attn.out, attended, x, p32, GemmStore::Single, false, x)?;
            self.layer_norm(x, mlp_ln, h, p32, da32)?;
            self.linear(up, h, ff, p32, GemmStore::Half, true, 0)?;
            self.linear(down, ff, x, p32, GemmStore::Single, false, x)?;
        }
        self.layer_norm(x, self.ln_post, out, p32, da32)?;
        // every decoder layer's cross keys (no bias) and values into the seat's region
        let plane = (p * shape.text_state * 2) as u64;
        let region = self.cross.va() + slot as u64 * shape.cross_region_bytes();
        for index in 0..self.decoder_layers.len() {
            let cross = self.decoder_layers[index].cross;
            let base = region + 2 * index as u64 * plane;
            // every product after the first reads `out` alone and writes its own plane
            if index == 0 {
                self.linear(cross.key, out, base, p32, GemmStore::Half, false, 0)?;
            } else {
                self.linear_beside(cross.key, out, base, p32, GemmStore::Half)?;
            }
            self.linear_beside(cross.value, out, base + plane, p32, GemmStore::Half)?;
        }
        self.runner.flush()
    }

    /// **One decoder step** over `segments`, each one seat's tokens at consecutive positions from
    /// its `first`; each seat must hold a cross region. The logits of each segment's last token
    /// are left for [`Self::logits_into`].
    ///
    /// # Errors
    /// No segment, more rows than the engine holds, a seat named twice, outside the engine's or
    /// with no cross region, a position past the decoder's context or a token outside the
    /// vocabulary — all before any work — or the card's failure.
    #[allow(clippy::too_many_lines)]
    pub(crate) fn step(&mut self, segments: &[WhisperSegment]) -> Result<(), AmdWhisperRefusal> {
        let rows: usize = segments.iter().map(|s| s.tokens.len()).sum();
        if segments.is_empty() || rows == 0 || rows > MAX_ROWS || segments.len() > self.seats {
            return Err(AmdWhisperRefusal::Invalid(
                "rows that do not fit a step of this engine",
            ));
        }
        let mut named = vec![false; self.seats];
        for segment in segments {
            if segment.slot >= self.seats || segment.tokens.is_empty() {
                return Err(AmdWhisperRefusal::Invalid("a seat outside the engine's"));
            }
            if std::mem::replace(&mut named[segment.slot], true) {
                return Err(AmdWhisperRefusal::Invalid("a seat named twice in one step"));
            }
            if !self.cross_ready[segment.slot] {
                return Err(AmdWhisperRefusal::Invalid(
                    "a seat that holds no cross region",
                ));
            }
            if segment.first + segment.tokens.len() > self.shape.text_context {
                return Err(AmdWhisperRefusal::Invalid(
                    "a position past the decoder's context",
                ));
            }
            if segment
                .tokens
                .iter()
                .any(|token| *token as usize >= self.shape.vocabulary)
            {
                return Err(AmdWhisperRefusal::Invalid("a token outside the vocabulary"));
            }
        }
        if let Err(error) = self.run_step(segments, rows) {
            self.runner.discard();
            self.last_segments = 0;
            return Err(AmdWhisperRefusal::Device(error));
        }
        self.last_segments = segments.len();
        Ok(())
    }

    #[allow(clippy::too_many_lines)]
    fn run_step(&mut self, segments: &[WhisperSegment], rows: usize) -> io::Result<()> {
        let shape = self.shape;
        let (dt, heads) = (shape.text_state, shape.text_heads);
        let mut arrays = vec![0_u8; 5 * INPUT_ARRAY];
        let mut row = 0_usize;
        for segment in segments {
            for (offset, token) in segment.tokens.iter().enumerate() {
                let position = segment.first + offset;
                for (array, value) in [
                    *token,
                    u32_of(position)?,
                    u32_of(segment.slot)?,
                    u32_of(position + 1)?,
                    u32_of(shape.audio_context)?,
                ]
                .into_iter()
                .enumerate()
                {
                    let at = array * INPUT_ARRAY + 4 * row;
                    arrays[at..at + 4].copy_from_slice(&value.to_le_bytes());
                }
                row += 1;
            }
        }
        self.decoder.inputs.write(0, &arrays)?;
        let inputs = self.decoder.inputs.va();
        let (tokens, positions, seats, lengths, cross_lengths) = (
            inputs,
            inputs + INPUT_ARRAY as u64,
            inputs + 2 * INPUT_ARRAY as u64,
            inputs + 3 * INPUT_ARRAY as u64,
            inputs + 4 * INPUT_ARRAY as u64,
        );
        let d = &self.decoder;
        let (x, h, q, k, v, attended, ff, logits) = (
            d.x.va(),
            d.h.va(),
            d.q.va(),
            d.k.va(),
            d.v.va(),
            d.attended.va(),
            d.ff.va(),
            d.logits.va(),
        );
        let (dt32, m) = (u32_of(dt)?, u32_of(rows)?);
        let args = embed_args(
            self.embedding,
            self.decoder_positions,
            tokens,
            positions,
            x,
            dt32,
        )?;
        self.runner.state_next(
            &self.extents,
            &[
                Reach::Buffer(self.embedding),
                Reach::Buffer(self.decoder_positions),
                Reach::Buffer(tokens),
                Reach::Buffer(positions),
            ],
            &[Reach::Buffer(x)],
        );
        self.runner.push(WhisperKernel::Embed, m, &args)?;
        let layer_cache = (self.seats as u64) * shape.self_cache_bytes() / shape.text_layers as u64;
        let seat_cache = u32_of(shape.text_context * dt)?;
        let plane = (shape.audio_context * dt * 2) as u64;
        let cross_seat = u32_of(shape.text_layers * 2 * shape.audio_context * dt)?;
        for index in 0..self.decoder_layers.len() {
            let layer = &self.decoder_layers[index];
            let (attn_ln, attn, cross_ln, cross, mlp_ln, up, down) = (
                layer.attn_ln,
                layer.attn,
                layer.cross_ln,
                layer.cross,
                layer.mlp_ln,
                layer.up,
                layer.down,
            );
            // self-attention over the seat's cache, the step's own rows included
            self.layer_norm(x, attn_ln, h, m, dt32)?;
            self.linear(attn.query, h, q, m, GemmStore::Single, false, 0)?;
            self.linear_beside(attn.key, h, k, m, GemmStore::Single)?;
            self.linear_beside(attn.value, h, v, m, GemmStore::Single)?;
            let cache_keys = self.self_cache.va() + index as u64 * layer_cache;
            let cache_values = cache_keys + layer_cache / 2;
            let store = kv_store_args(
                k,
                v,
                cache_keys,
                cache_values,
                seats,
                positions,
                dt32,
                seat_cache,
            )?;
            self.runner.state_next(
                &self.extents,
                &[
                    Reach::Buffer(k),
                    Reach::Buffer(v),
                    Reach::Buffer(seats),
                    Reach::Buffer(positions),
                ],
                &[Reach::Buffer(cache_keys), Reach::Buffer(cache_values)],
            );
            self.runner.push(WhisperKernel::KvStore, m, &store)?;
            let attend = AttentionArgs {
                q,
                keys: cache_keys,
                values: cache_values,
                seats,
                lengths,
                out: attended,
                heads: u32_of(heads)?,
                d: dt32,
                seat_stride: seat_cache,
                scale: SCALE,
            }
            .encode()?;
            self.runner.state_next(
                &self.extents,
                &[
                    Reach::Buffer(q),
                    Reach::Buffer(cache_keys),
                    Reach::Buffer(cache_values),
                    Reach::Buffer(seats),
                    Reach::Buffer(lengths),
                ],
                &[Reach::Buffer(attended)],
            );
            self.runner
                .push(WhisperKernel::Attention, m * u32_of(heads)?, &attend)?;
            self.linear(attn.out, attended, x, m, GemmStore::Single, false, x)?;
            // cross-attention over the seat's region
            self.layer_norm(x, cross_ln, h, m, dt32)?;
            self.linear(cross.query, h, q, m, GemmStore::Single, false, 0)?;
            let keys = self.cross.va() + 2 * index as u64 * plane;
            let attend = AttentionArgs {
                q,
                keys,
                values: keys + plane,
                seats,
                lengths: cross_lengths,
                out: attended,
                heads: u32_of(heads)?,
                d: dt32,
                seat_stride: cross_seat,
                scale: SCALE,
            }
            .encode()?;
            self.runner.state_next(
                &self.extents,
                &[
                    Reach::Buffer(q),
                    Reach::Buffer(keys),
                    Reach::Buffer(keys + plane),
                    Reach::Buffer(seats),
                    Reach::Buffer(cross_lengths),
                ],
                &[Reach::Buffer(attended)],
            );
            self.runner
                .push(WhisperKernel::Attention, m * u32_of(heads)?, &attend)?;
            self.linear(cross.out, attended, x, m, GemmStore::Single, false, x)?;
            // the MLP
            self.layer_norm(x, mlp_ln, h, m, dt32)?;
            self.linear(up, h, ff, m, GemmStore::Half, true, 0)?;
            self.linear(down, ff, x, m, GemmStore::Single, false, x)?;
        }
        self.layer_norm(x, self.decoder_ln, h, m, dt32)?;
        // each segment's last row against the tied embedding
        let stride = shape.vocabulary_padded();
        let mut last = 0_usize;
        for (index, segment) in segments.iter().enumerate() {
            last += segment.tokens.len();
            let mut head = GemmArgs::plain(
                self.embedding,
                h + ((last - 1) * dt * 2) as u64,
                logits + (index * stride * 4) as u64,
                u32_of(shape.vocabulary)?,
                1,
                dt32,
            );
            head.ldc = u32_of(stride)?;
            self.product(&head)?;
        }
        self.runner.flush()
    }

    /// The logits row of segment `index` of the last step, into `into` (the vocabulary's width).
    ///
    /// # Errors
    /// A segment past the last step's, a destination of another width, or the card's refusal.
    pub(crate) fn logits_into(&self, index: usize, into: &mut [f32]) -> io::Result<()> {
        if index >= self.last_segments || into.len() != self.shape.vocabulary {
            return Err(invalid(
                "a logits row past the last step's or of another width",
            ));
        }
        self.decoder
            .logits
            .read_f32_into(index * self.shape.vocabulary_padded() * 4, into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_convolution_is_reordered_kernel_major() {
        // two output rows of two channels: (in, kernel) order 00 01 02 10 11 12
        let bytes: Vec<u8> = (0_u16..12).flat_map(u16::to_le_bytes).collect();
        let out = kernel_major(&bytes, 2, 2);
        let values: Vec<u16> = out
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u16::from_le_bytes(*c))
            .collect();
        // (kernel, in): t0c0 t0c1 t1c0 t1c1 t2c0 t2c1 = 0 3 1 4 2 5
        assert_eq!(values, vec![0, 3, 1, 4, 2, 5, 6, 9, 7, 10, 8, 11]);
    }
}
