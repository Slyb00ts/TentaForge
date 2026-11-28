// =============================================================================
// File: whisper_engine.rs
// Description: The CPU's Whisper engine (TF-P02-118): the encoder over one 30 s log-mel window, the cross keys and values it leaves in a seat's cross region, and the decoder step (causal self-attention over the seat's fp16 cache, cross-attention over the region, tied vocabulary head) answering the logits rows the host's filters read.
// Example: let positions = model.encode_features(&mut seat, 80, 3000, &mel)?; let rows = model.step(&mut seat, &prompt, 0, &[3])?;
// =============================================================================

//! **What this engine is.** The two graphs of ADR-0060 §2 for the CPU, written against the word set
//! of ABI 31 group 32 (`encode_features`, `get_cross_region`, `drop_cross`) and the ordinary decode
//! and prompt words, which this module answers as [`WhisperModel::step`]. It is not reached from the
//! plugin's words yet: the shared group 32 plumbing lands separately, and the words are wired on it.
//!
//! **The encoder** (`encoder.*` tensors): `conv1` (mel bins -> d, kernel 3, stride 1, padding 1) and
//! GELU, `conv2` (d -> d, kernel 3, stride 2, padding 1) and GELU, both as an im2col product; the
//! model's stored sinusoidal position table; N pre-LayerNorm blocks (bidirectional multi-head
//! attention, a GELU MLP); `ln_post`. **The cross region** holds, for every decoder layer, the
//! encoder output's `cross_attn.key` (no bias) and `cross_attn.value` products as half precision:
//! `audio_context x layers x 2 x text_state x 2` bytes ([`WhisperShape::cross_region_bytes`]).
//! **The decoder**: token embedding plus the learned position row; N blocks of causal
//! self-attention over the seat's half-precision cache, cross-attention over the region and a GELU
//! MLP, each pre-LayerNorm; the final `decoder.ln`; logits against the tied token embedding.
//!
//! **Numerics.** Every value is `f32`; a weight matrix is the file's half precision converted
//! exactly. A matrix product is [`crate::dense_kernels::product`]: each (row, token) dot product
//! accumulates sixteen lanes in ascending column order and sums them by the fixed tree, with no
//! fused multiply-add. An attention score is the same sixteen-lane dot over the head's elements
//! times `1 / sqrt(head width)`; the softmax subtracts the maximum, sums the exponentials in
//! ascending position order and divides once; the weighted values are accumulated in ascending
//! position order. LayerNorm takes the mean and then the mean squared deviation, each a sequential
//! sum, with epsilon `1e-5`. GELU is the exact `0.5 x (1 + erf(x / sqrt 2))`, evaluated in `f64` and
//! rounded once (`0.5 x erfc(|x| / sqrt 2)` below zero). Cached keys and values are rounded to
//! half precision; a value past its range (65,504) becomes infinite, which real weights do not
//! reach. None of these orders depends on how many tokens a call carries or on how the work is
//! split between threads, so **a token's logits are the same bits** whether it is fed alone, in a
//! batch of rows, or in a prompt cut into chunks, and **a window's cross region is a function of its
//! frames alone**. No bit identity with another engine is claimed.

use crate::dense_kernels::{
    BLOCK_ELEMENTS, LANES, Quant, dequantize_row, f16_bits, f16_value, read_out, reduce, shared,
};
use crate::encoder_int::{Activations, Compute, IntFormat, Job, PlaneGeometry, product_group_in};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};
use tenta_cpu_simd::{Isa, SimdKernel, WorkerPool};

#[cfg(target_arch = "aarch64")]
use tenta_cpu_simd::Neon;
#[cfg(target_arch = "x86_64")]
use tenta_cpu_simd::{Avx2, Avx512};

/// LayerNorm's epsilon in every Whisper block.
const LAYER_NORM_EPSILON: f32 = 1e-5;
/// Query positions one encoder attention task takes.
const QUERY_BLOCK: usize = 16;
/// Elements one elementwise (GELU) task takes.
const ELEMENT_BLOCK: usize = 16_384;

thread_local! {
    /// The lease a decoder step or an encoder window holds across all its passes ([`hold_lease`]).
    static HELD: std::cell::RefCell<Option<tenta_cpu_simd::pool::Lease<'static>>> = const { std::cell::RefCell::new(None) };
}

/// **One lease for a whole step or window.** A decoder step runs about sixty products, norms and attentions; each took and gave back its own lease, and on a pool whose workers park between
/// leases every one paid the wake-up of its helpers (7.2 ms a token against 5.3 ms before the pool was pinned). The entry points hold one lease for the calling thread until their
/// guard drops, and each pass borrows it ([`PassLease`]). Every output's accumulation order is fixed by the contract, so no bit depends on the participant count or on which lease serves a pass.
struct HeldLease(bool);

/// `machine`: the lease takes helpers from every L3 domain (a decoder step streams the model's weights and wants every memory channel); otherwise at most eight from one (an encoder
/// window's passes are large enough to feed one domain's cores and gain nothing from the second: measured, 547-563 ms against 675-680 ms for `encode_features` on a 5900X).
fn hold_lease(machine: bool) -> HeldLease {
    HELD.with(|cell| {
        let mut held = cell.borrow_mut();
        if held.is_some() {
            HeldLease(false)
        } else {
            *held = Some(if machine {
                WorkerPool::global().lease_spanning(tenta_cpu_simd::MAX_SPANNING_PARTICIPANTS)
            } else {
                pass_lease()
            });
            HeldLease(true)
        }
    })
}

impl Drop for HeldLease {
    fn drop(&mut self) {
        if self.0 {
            HELD.with(|cell| *cell.borrow_mut() = None);
        }
    }
}

fn pass_lease() -> tenta_cpu_simd::pool::Lease<'static> {
    WorkerPool::global().lease(tenta_cpu_simd::pool::MAX_PARTICIPANTS)
}

/// The lease a pass runs on: the one the entry point holds, lent for the pass, or a fresh one for a pass made outside an entry point.
struct PassLease {
    lease: tenta_cpu_simd::pool::Lease<'static>,
    /// Whether the lease was lent by the thread's holder and goes back to it.
    lent: bool,
}

impl PassLease {
    fn take() -> PassLease {
        match HELD.with(|cell| cell.borrow_mut().take()) {
            Some(lease) => PassLease { lease, lent: true },
            None => PassLease {
                lease: pass_lease(),
                lent: false,
            },
        }
    }
}

impl std::ops::Deref for PassLease {
    type Target = tenta_cpu_simd::pool::Lease<'static>;
    fn deref(&self) -> &Self::Target {
        &self.lease
    }
}

impl std::ops::DerefMut for PassLease {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.lease
    }
}

impl Drop for PassLease {
    fn drop(&mut self) {
        if self.lent {
            // a one-participant placeholder takes the lent lease's place so it can move back to the holder
            let lent = std::mem::replace(&mut self.lease, WorkerPool::global().lease(1));
            HELD.with(|cell| *cell.borrow_mut() = Some(lent));
        }
    }
}

/// **Why a word was refused.** Every rule is checked before any work, so a refusal leaves the seat
/// as it was.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhisperRefusal {
    /// The seat is not in the state the word needs (it holds a cross region or positions). The
    /// ADR's `BUSY`.
    Busy(&'static str),
    /// The call names something the model or the seat cannot hold. The ADR's `INVALID`.
    Invalid(&'static str),
    /// The memory a seat needs is not there to give (an allocation refused). The ADR's `BUSY`.
    OutOfMemory(&'static str),
}

/// **A Whisper model's shape**: the eleven hyperparameters of the GGML header that size it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WhisperShape {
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

impl WhisperShape {
    /// Admits a shape the kernels compute: every width a whole number of sixteen-lane chunks
    /// (the products and the attention dot read whole chunks), heads that divide the widths.
    fn admit(&self) -> Result<(), WhisperRefusal> {
        let lanes = |width: usize| width > 0 && width.is_multiple_of(LANES);
        let heads = |width: usize, heads: usize| {
            heads > 0 && width.is_multiple_of(heads) && lanes(width / heads)
        };
        if self.vocabulary == 0
            || self.audio_context == 0
            || self.text_context == 0
            || self.audio_layers == 0
            || self.text_layers == 0
            || !lanes(self.audio_state)
            || !lanes(self.text_state)
            || !lanes(self.mel_bins * 3)
            || !heads(self.audio_state, self.audio_heads)
            || !heads(self.text_state, self.text_heads)
        {
            return Err(WhisperRefusal::Invalid(
                "a Whisper shape the CPU kernels do not compute",
            ));
        }
        Ok(())
    }

    /// The feature frames one window carries: twice the encoder's positions (`conv2` halves them).
    pub(crate) const fn frames(&self) -> usize {
        2 * self.audio_context
    }

    /// The positions a window's cross region holds.
    pub(crate) const fn cross_positions(&self) -> usize {
        self.audio_context
    }

    /// **The bytes one seat's cross region takes**: every decoder layer's keys and values of every
    /// encoder position, half precision (ADR-0060: 18,432,000 for base).
    pub(crate) const fn cross_region_bytes(&self) -> u64 {
        (self.audio_context * self.text_layers * 2 * self.text_state * 2) as u64
    }

    /// The bytes one seat's self-attention cache takes at `capacity` positions.
    pub(crate) const fn self_cache_bytes(&self, capacity: usize) -> u64 {
        (capacity * self.text_layers * 2 * self.text_state * 2) as u64
    }
}

/// How a tensor's payload is stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum WhisperStorage {
    F32,
    F16,
}

/// **One named tensor as the source holds it**: dimensions in storage order (the innermost first, as
/// GGML writes them), its storage and its payload bytes, little-endian.
#[derive(Clone, Copy, Debug)]
pub(crate) struct WhisperTensorView<'a> {
    pub dimensions: &'a [usize],
    pub storage: WhisperStorage,
    pub bytes: &'a [u8],
    /// Where `bytes` lie in the shared weights arena the reader was given, when they do: a
    /// half-precision matrix there is read in place rather than copied.
    pub arena_offset: Option<usize>,
}

/// A half-precision matrix of `rows` rows of `columns` elements, row-major.
#[derive(Debug)]
struct Matrix {
    storage: MatrixBytes,
    rows: usize,
    columns: usize,
}

/// A matrix's bytes: its own copy, or a range of the sealed weights arena it shares.
#[derive(Debug)]
enum MatrixBytes {
    Owned(Vec<u8>),
    Shared(Arc<Vec<u8>>, std::ops::Range<usize>),
}

impl Matrix {
    fn bytes(&self) -> &[u8] {
        match &self.storage {
            MatrixBytes::Owned(bytes) => bytes,
            MatrixBytes::Shared(arena, range) => arena.get(range.clone()).unwrap_or_default(),
        }
    }
}

/// A linear layer: `y = W x (+ b)`.
#[derive(Debug)]
struct Linear {
    weight: Matrix,
    bias: Option<Vec<f32>>,
    /// The weights quantised to 8 bits at the seal (an encoder layer whose width is whole 256-column steps, under the integer product), else `None`.
    int: Option<IntPlane>,
}

/// **An encoder layer's weights as the integer product reads them** (owner decision of 2026-11-06): the half-precision rows quantised to resident `Q8` steps (256 columns: eight half
/// scales, then eight groups of 32 signed codes stored XOR `0x80`), row-major. A scale is a group's largest magnitude over 127 rounded to half; a code is the value over that scale rounded to
/// nearest, ties away from zero, within +-127.
#[derive(Debug)]
pub(crate) struct IntPlane {
    bytes: Vec<u8>,
    geometry: PlaneGeometry,
}

impl IntPlane {
    /// The bytes of the plane of `rows` rows of `columns` columns, or `None` where the width is not whole steps.
    pub(crate) fn bytes_of(rows: usize, columns: usize) -> Option<usize> {
        columns
            .is_multiple_of(BLOCK_ELEMENTS)
            .then(|| rows * (columns / BLOCK_ELEMENTS) * 272)
    }

    fn quantise(half: &[u8], rows: usize, columns: usize) -> Result<Self, WhisperRefusal> {
        let length =
            Self::bytes_of(rows, columns).ok_or(invalid("a plane that is not whole steps"))?;
        let steps = columns / BLOCK_ELEMENTS;
        let mut bytes = Vec::new();
        bytes
            .try_reserve_exact(length)
            .map_err(|_| invalid("the quantised encoder plane cannot be allocated"))?;
        bytes.resize(length, 0);
        let row_bytes = steps * 272;
        let pieces: Vec<std::sync::Mutex<&mut [u8]>> = bytes
            .chunks_mut(row_bytes)
            .map(std::sync::Mutex::new)
            .collect();
        WorkerPool::global()
            .lease(tenta_cpu_simd::pool::MAX_PARTICIPANTS)
            .run(rows, &|row| {
                let mut out = pieces[row]
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                let source = &half[row * columns * 2..(row + 1) * columns * 2];
                for step in 0..steps {
                    let block = &mut out[step * 272..(step + 1) * 272];
                    for group in 0..8 {
                        let at = (step * BLOCK_ELEMENTS + group * 32) * 2;
                        let mut values = [0.0_f32; 32];
                        for (value, bits) in values
                            .iter_mut()
                            .zip(source[at..at + 64].as_chunks::<2>().0)
                        {
                            *value = tenta_quant::fp16_to_f32(u16::from_le_bytes(*bits));
                        }
                        let largest = values.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
                        let scale_bits = f16_bits(largest / 127.0);
                        let scale = tenta_quant::fp16_to_f32(scale_bits);
                        block[group * 2..group * 2 + 2].copy_from_slice(&scale_bits.to_le_bytes());
                        for (lane, value) in values.iter().enumerate() {
                            let code = if scale == 0.0 {
                                0
                            } else {
                                (value / scale).round().clamp(-127.0, 127.0) as i8
                            };
                            block[16 + group * 32 + lane] = (code as u8) ^ 0x80;
                        }
                    }
                }
            });
        drop(pieces);
        Ok(Self {
            bytes,
            geometry: PlaneGeometry {
                encoding: 6,
                rows,
                padding: 0,
                columns,
                block_bytes: 272,
                length: length as u64,
                offset: 0,
            },
        })
    }
}

#[derive(Debug)]
struct Norm {
    weight: Vec<f32>,
    bias: Vec<f32>,
}

#[derive(Debug)]
struct Attention {
    query: Linear,
    key: Linear,
    value: Linear,
    out: Linear,
}

#[derive(Debug)]
struct Mlp {
    up: Linear,
    down: Linear,
}

#[derive(Debug)]
struct EncoderBlock {
    attention_norm: Norm,
    attention: Attention,
    mlp_norm: Norm,
    mlp: Mlp,
}

#[derive(Debug)]
struct DecoderBlock {
    attention_norm: Norm,
    attention: Attention,
    cross_norm: Norm,
    cross: Attention,
    mlp_norm: Norm,
    mlp: Mlp,
}

/// **A seat's persistent state**: the decoder's half-precision self-attention keys and values of
/// every layer, the cross region (reserved at the seat's creation, so writing it never needs memory;
/// the encoder's working buffers are still allocated a call),
/// and how many positions of each are held.
#[derive(Debug)]
pub(crate) struct WhisperSeat {
    self_keys: Vec<Vec<u16>>,
    self_values: Vec<Vec<u16>>,
    capacity: usize,
    positions: usize,
    cross_keys: Vec<Vec<u16>>,
    cross_values: Vec<Vec<u16>>,
    cross_positions: usize,
}

impl WhisperSeat {
    /// **Every byte of the seat zeroed, no decoder position and no cross region held** (a spare record handed to
    /// another seat, ADR-0069 step 4).
    pub(crate) fn zero(&mut self) {
        for plane in self
            .self_keys
            .iter_mut()
            .chain(self.self_values.iter_mut())
            .chain(self.cross_keys.iter_mut())
            .chain(self.cross_values.iter_mut())
        {
            plane.fill(0);
        }
        self.positions = 0;
        self.cross_positions = 0;
    }

    /// The decoder positions the seat holds.
    pub(crate) const fn positions(&self) -> usize {
        self.positions
    }

    /// The decoder positions the seat has room for.
    pub(crate) const fn capacity(&self) -> usize {
        self.capacity
    }

    /// The cross positions the seat holds: zero, or the model's whole window.
    pub(crate) const fn cross_positions(&self) -> usize {
        self.cross_positions
    }

    /// Cuts the decoder back to `positions` (the cross region stays). The decoder has no recurrent
    /// state, so any earlier position is a whole state.
    pub(crate) fn truncate(&mut self, positions: usize) -> Result<(), WhisperRefusal> {
        if positions > self.positions {
            return Err(WhisperRefusal::Invalid(
                "a seat cannot be cut beyond what it holds",
            ));
        }
        self.positions = positions;
        Ok(())
    }
}

/// **What the model needs a seat to hold**: `get_cross_region`'s answer (ABI 31,
/// `CrossRegionRepr`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CrossRegionFacts {
    pub needs_cross: bool,
    pub bins: u32,
    pub frames: u32,
    pub cross_positions: u32,
    pub bytes: u64,
}

/// **A loaded Whisper model**: its shape and its weights, half-precision matrices kept as the file's
/// bytes and every vector as `f32`.
#[derive(Debug)]
pub(crate) struct WhisperModel {
    shape: WhisperShape,
    conv1: Linear,
    conv2: Linear,
    encoder_positions: Vec<f32>,
    encoder: Vec<EncoderBlock>,
    encoder_norm: Norm,
    token_embedding: Matrix,
    decoder_positions: Vec<f32>,
    decoder: Vec<DecoderBlock>,
    decoder_norm: Norm,
    isa: Isa,
    /// The product the encoder's layers are read by: the integer one (8-bit weights, `Q8` activations) or the exact `f32` one. The decoder is always the exact one.
    compute: Compute,
}

/// Reads the named tensors of a model against its shape.
struct Reader<'r, 's> {
    lookup: &'r dyn Fn(&str) -> Option<WhisperTensorView<'s>>,
    arena: Option<&'r Arc<Vec<u8>>>,
}

fn invalid(reason: &'static str) -> WhisperRefusal {
    WhisperRefusal::Invalid(reason)
}

impl<'s> Reader<'_, 's> {
    fn tensor(
        &self,
        name: &str,
        dimensions: &[usize],
    ) -> Result<WhisperTensorView<'s>, WhisperRefusal> {
        let view = (self.lookup)(name).ok_or(invalid("a Whisper tensor is missing"))?;
        if view.dimensions != dimensions {
            return Err(invalid(
                "a Whisper tensor has other dimensions than its shape",
            ));
        }
        let elements: usize = dimensions.iter().product();
        let width = match view.storage {
            WhisperStorage::F32 => 4,
            WhisperStorage::F16 => 2,
        };
        if view.bytes.len() != elements * width {
            return Err(invalid("a Whisper tensor's payload is not its dimensions"));
        }
        Ok(view)
    }

    /// An `f32` vector (or table) of `dimensions`.
    fn vector(&self, name: &str, dimensions: &[usize]) -> Result<Vec<f32>, WhisperRefusal> {
        let view = self.tensor(name, dimensions)?;
        if view.storage != WhisperStorage::F32 {
            return Err(invalid("a Whisper vector is not f32"));
        }
        let values: Vec<f32> = view
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|word| f32::from_le_bytes(*word))
            .collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(invalid("a Whisper vector is not finite"));
        }
        Ok(values)
    }

    /// A half-precision matrix stored `[columns, rows, ...]` innermost first; `dimensions` are the
    /// stored ones, `rows x columns` the product's.
    fn matrix(
        &self,
        name: &str,
        dimensions: &[usize],
        rows: usize,
        columns: usize,
    ) -> Result<Matrix, WhisperRefusal> {
        let view = self.tensor(name, dimensions)?;
        if view.storage != WhisperStorage::F16 {
            return Err(invalid("a Whisper matrix is not f16"));
        }
        let finite = view
            .bytes
            .as_chunks::<2>()
            .0
            .iter()
            .all(|bits| u16::from_le_bytes(*bits) & 0x7c00 != 0x7c00);
        if !finite {
            return Err(invalid("a Whisper matrix is not finite"));
        }
        let storage = match (self.arena, view.arena_offset) {
            (Some(arena), Some(offset)) => {
                let range = offset..offset + view.bytes.len();
                if arena.get(range.clone()) != Some(view.bytes) {
                    return Err(invalid("a Whisper matrix is not where the arena holds it"));
                }
                MatrixBytes::Shared(Arc::clone(arena), range)
            }
            _ => MatrixBytes::Owned(view.bytes.to_vec()),
        };
        Ok(Matrix {
            storage,
            rows,
            columns,
        })
    }

    fn linear(
        &self,
        prefix: &str,
        rows: usize,
        columns: usize,
        bias: bool,
    ) -> Result<Linear, WhisperRefusal> {
        Ok(Linear {
            weight: self.matrix(&format!("{prefix}.weight"), &[columns, rows], rows, columns)?,
            bias: if bias {
                Some(self.vector(&format!("{prefix}.bias"), &[rows])?)
            } else {
                None
            },
            int: None,
        })
    }

    fn norm(&self, prefix: &str, width: usize) -> Result<Norm, WhisperRefusal> {
        Ok(Norm {
            weight: self.vector(&format!("{prefix}.weight"), &[width])?,
            bias: self.vector(&format!("{prefix}.bias"), &[width])?,
        })
    }

    /// Whisper's attention: biases on query, value and out, none on key.
    fn attention(
        &self,
        prefix: &str,
        state: usize,
        source: usize,
    ) -> Result<Attention, WhisperRefusal> {
        Ok(Attention {
            query: self.linear(&format!("{prefix}.query"), state, state, true)?,
            key: self.linear(&format!("{prefix}.key"), state, source, false)?,
            value: self.linear(&format!("{prefix}.value"), state, source, true)?,
            out: self.linear(&format!("{prefix}.out"), state, state, true)?,
        })
    }

    fn mlp(&self, prefix: &str, state: usize) -> Result<Mlp, WhisperRefusal> {
        Ok(Mlp {
            up: self.linear(&format!("{prefix}.0"), 4 * state, state, true)?,
            down: self.linear(&format!("{prefix}.2"), state, 4 * state, true)?,
        })
    }
}

impl WhisperModel {
    /// **The model of `shape` over its named tensors** (the whisper.cpp GGML names and storage
    /// order). Every tensor's dimensions, storage and payload length are checked against the shape,
    /// and every value is checked finite, before anything is kept.
    #[cfg(test)]
    pub(crate) fn from_tensors<'s>(
        shape: WhisperShape,
        lookup: &dyn Fn(&str) -> Option<WhisperTensorView<'s>>,
    ) -> Result<Self, WhisperRefusal> {
        Self::read(shape, lookup, None)
    }

    fn read<'s>(
        shape: WhisperShape,
        lookup: &dyn Fn(&str) -> Option<WhisperTensorView<'s>>,
        arena: Option<&Arc<Vec<u8>>>,
    ) -> Result<Self, WhisperRefusal> {
        shape.admit()?;
        let reader = Reader { lookup, arena };
        let (d, t) = (shape.audio_state, shape.text_state);
        let conv1 = Linear {
            weight: reader.matrix(
                "encoder.conv1.weight",
                &[3, shape.mel_bins, d],
                d,
                3 * shape.mel_bins,
            )?,
            bias: Some(reader.vector("encoder.conv1.bias", &[1, d])?),
            int: None,
        };
        let conv2 = Linear {
            weight: reader.matrix("encoder.conv2.weight", &[3, d, d], d, 3 * d)?,
            bias: Some(reader.vector("encoder.conv2.bias", &[1, d])?),
            int: None,
        };
        let encoder_positions =
            reader.vector("encoder.positional_embedding", &[d, shape.audio_context])?;
        let mut encoder = Vec::with_capacity(shape.audio_layers);
        for layer in 0..shape.audio_layers {
            let prefix = format!("encoder.blocks.{layer}");
            encoder.push(EncoderBlock {
                attention_norm: reader.norm(&format!("{prefix}.attn_ln"), d)?,
                attention: reader.attention(&format!("{prefix}.attn"), d, d)?,
                mlp_norm: reader.norm(&format!("{prefix}.mlp_ln"), d)?,
                mlp: reader.mlp(&format!("{prefix}.mlp"), d)?,
            });
        }
        let encoder_norm = reader.norm("encoder.ln_post", d)?;
        let token_embedding = reader.matrix(
            "decoder.token_embedding.weight",
            &[t, shape.vocabulary],
            shape.vocabulary,
            t,
        )?;
        let decoder_positions =
            reader.vector("decoder.positional_embedding", &[t, shape.text_context])?;
        let mut decoder = Vec::with_capacity(shape.text_layers);
        for layer in 0..shape.text_layers {
            let prefix = format!("decoder.blocks.{layer}");
            decoder.push(DecoderBlock {
                attention_norm: reader.norm(&format!("{prefix}.attn_ln"), t)?,
                attention: reader.attention(&format!("{prefix}.attn"), t, t)?,
                cross_norm: reader.norm(&format!("{prefix}.cross_attn_ln"), t)?,
                cross: reader.attention(&format!("{prefix}.cross_attn"), t, d)?,
                mlp_norm: reader.norm(&format!("{prefix}.mlp_ln"), t)?,
                mlp: reader.mlp(&format!("{prefix}.mlp"), t)?,
            });
        }
        let decoder_norm = reader.norm("decoder.ln", t)?;
        Ok(Self {
            shape,
            conv1,
            conv2,
            encoder_positions,
            encoder,
            encoder_norm,
            token_embedding,
            decoder_positions,
            decoder,
            decoder_norm,
            isa: Isa::detect(),
            compute: Compute::Exact,
        })
    }

    /// **The model of a `whisper-encoder-decoder` resident image** (ADR-0016 amendment of
    /// 2026-10-27): the shape from the metadata's speech block, every tensor by its source name at
    /// its destination in the weights span (`fp16`, code 2) or the constants span (`F32`, code 0).
    /// The metadata is the one the codec admitted against the manifest; the spans are the image the
    /// host wrote, each tensor's bytes the file's own. The half-precision matrices are read in
    /// place: the model shares `weights` and copies none of it.
    pub(crate) fn from_resident(
        metadata: &tenta_execution_artifact::ResidentMetadata,
        weights: &Arc<Vec<u8>>,
        constants: &[u8],
        compute: Compute,
    ) -> Result<Self, WhisperRefusal> {
        let speech = metadata
            .speech
            .as_ref()
            .ok_or(invalid("a Whisper image carries the speech block"))?;
        if speech.weight_form != tenta_execution_artifact::WEIGHT_FORM_FP16 {
            return Err(invalid("the CPU engine reads fp16 Whisper planes only"));
        }
        let width = |value: u32| value as usize;
        let shape = WhisperShape {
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
        let mut views = Vec::with_capacity(metadata.sources.len());
        for source in &metadata.sources {
            let (storage, span) = match (source.destination_encoding, source.destination_span) {
                (2, 0) => (WhisperStorage::F16, weights.as_slice()),
                (0, 1) => (WhisperStorage::F32, constants),
                _ => return Err(invalid("a Whisper source of another encoding or span")),
            };
            let start = usize::try_from(source.destination_offset)
                .map_err(|_| invalid("a Whisper source offset"))?;
            let end = usize::try_from(source.destination_length)
                .ok()
                .and_then(|length| start.checked_add(length))
                .ok_or(invalid("a Whisper source length"))?;
            let bytes = span
                .get(start..end)
                .ok_or(invalid("a Whisper source lies outside its span"))?;
            let dimensions = source
                .source_dimensions
                .iter()
                .map(|dimension| usize::try_from(*dimension))
                .collect::<Result<Vec<usize>, _>>()
                .map_err(|_| invalid("a Whisper source dimension"))?;
            let in_arena = (storage == WhisperStorage::F16).then_some(start);
            views.push((source.name.as_str(), dimensions, storage, bytes, in_arena));
        }
        let lookup = |name: &str| {
            views
                .iter()
                .find(|(candidate, _, _, _, _)| *candidate == name)
                .map(
                    |(_, dimensions, storage, bytes, in_arena)| WhisperTensorView {
                        dimensions,
                        storage: *storage,
                        bytes,
                        arena_offset: *in_arena,
                    },
                )
        };
        let mut model = Self::read(shape, &lookup, Some(weights))?;
        model.compute = compute;
        if compute == Compute::Int {
            model.quantise_encoder()?;
        }
        Ok(model)
    }

    /// **The encoder's layers quantised to 8 bits** (owner decision of 2026-11-06): the second stem convolution and every block's query, key, value, out, up and down whose width is whole
    /// 256-column steps. The first convolution (80 or 128 mel bins times three) and any layer of another width stay in the exact product.
    fn quantise_encoder(&mut self) -> Result<(), WhisperRefusal> {
        let mut layers: Vec<&mut Linear> = vec![&mut self.conv2];
        for block in &mut self.encoder {
            layers.push(&mut block.attention.query);
            layers.push(&mut block.attention.key);
            layers.push(&mut block.attention.value);
            layers.push(&mut block.attention.out);
            layers.push(&mut block.mlp.up);
            layers.push(&mut block.mlp.down);
        }
        for layer in layers {
            let (rows, columns) = (layer.weight.rows, layer.weight.columns);
            if IntPlane::bytes_of(rows, columns).is_some() {
                layer.int = Some(IntPlane::quantise(layer.weight.bytes(), rows, columns)?);
            }
        }
        Ok(())
    }

    /// The bytes of the quantised encoder planes this model holds.
    pub(crate) fn int_bytes(&self) -> u64 {
        let mut layers: Vec<&Linear> = vec![&self.conv2];
        for block in &self.encoder {
            layers.extend([
                &block.attention.query,
                &block.attention.key,
                &block.attention.value,
                &block.attention.out,
                &block.mlp.up,
                &block.mlp.down,
            ]);
        }
        layers
            .iter()
            .filter_map(|layer| layer.int.as_ref())
            .map(|plane| plane.bytes.len() as u64)
            .sum()
    }

    /// **The host bytes the model copied out of the constants span**: every `f32` vector it holds (the convolutions' and
    /// linears' biases, the norms, the two positional tables), as allocated. The half-precision matrices are the weights
    /// arena's, shared, and copy nothing.
    pub(crate) fn copied_bytes(&self) -> u64 {
        fn linear(layer: &Linear) -> usize {
            layer.bias.as_ref().map_or(0, Vec::capacity)
        }
        fn norm(norm: &Norm) -> usize {
            norm.weight.capacity() + norm.bias.capacity()
        }
        fn attention(attention: &Attention) -> usize {
            [
                &attention.query,
                &attention.key,
                &attention.value,
                &attention.out,
            ]
            .into_iter()
            .map(linear)
            .sum()
        }
        let encoder: usize = self
            .encoder
            .iter()
            .map(|block| {
                norm(&block.attention_norm)
                    + attention(&block.attention)
                    + norm(&block.mlp_norm)
                    + linear(&block.mlp.up)
                    + linear(&block.mlp.down)
            })
            .sum();
        let decoder: usize = self
            .decoder
            .iter()
            .map(|block| {
                norm(&block.attention_norm)
                    + attention(&block.attention)
                    + norm(&block.cross_norm)
                    + attention(&block.cross)
                    + norm(&block.mlp_norm)
                    + linear(&block.mlp.up)
                    + linear(&block.mlp.down)
            })
            .sum();
        let floats = linear(&self.conv1)
            + linear(&self.conv2)
            + self.encoder_positions.capacity()
            + encoder
            + norm(&self.encoder_norm)
            + self.decoder_positions.capacity()
            + decoder
            + norm(&self.decoder_norm);
        (floats * std::mem::size_of::<f32>()) as u64
    }

    /// The product the encoder's layers run in.
    pub(crate) fn compute(&self) -> Compute {
        self.compute
    }

    pub(crate) const fn shape(&self) -> &WhisperShape {
        &self.shape
    }

    /// `get_cross_region`'s answer for this model.
    pub(crate) fn cross_region(&self) -> CrossRegionFacts {
        CrossRegionFacts {
            needs_cross: true,
            bins: self.shape.mel_bins as u32,
            frames: self.shape.frames() as u32,
            cross_positions: self.shape.cross_positions() as u32,
            bytes: self.shape.cross_region_bytes(),
        }
    }

    /// **A seat with room for `capacity` decoder positions** and the model's whole cross region,
    /// both allocated here, so the words that fill them never allocate them.
    pub(crate) fn seat(&self, capacity: usize) -> Result<WhisperSeat, WhisperRefusal> {
        if capacity == 0 || capacity > self.shape.text_context {
            return Err(invalid(
                "a seat's capacity is outside the decoder's context",
            ));
        }
        let layers = self.shape.text_layers;
        let per_self = capacity * self.shape.text_state;
        let per_cross = self.shape.audio_context * self.shape.text_state;
        // every buffer reserved before it is zeroed, so a machine short of memory refuses the seat instead of aborting
        let planes = |length: usize| -> Result<Vec<Vec<u16>>, WhisperRefusal> {
            let short = |_| WhisperRefusal::OutOfMemory("the memory of a speech seat is not there");
            let mut planes = Vec::new();
            planes.try_reserve_exact(layers).map_err(short)?;
            for _ in 0..layers {
                let mut plane = Vec::new();
                plane.try_reserve_exact(length).map_err(short)?;
                plane.resize(length, 0_u16);
                planes.push(plane);
            }
            Ok(planes)
        };
        Ok(WhisperSeat {
            self_keys: planes(per_self)?,
            self_values: planes(per_self)?,
            capacity,
            positions: 0,
            cross_keys: planes(per_cross)?,
            cross_values: planes(per_cross)?,
            cross_positions: 0,
        })
    }

    /// **`encode_features`**: runs the encoder on one window of `bins x frames` log-mel values
    /// (bin-major) and writes every decoder layer's cross keys and values into the seat's region.
    /// Answers the cross positions written. A seat holding a region or decoder positions is refused
    /// `Busy`; a window of another shape, length or a non-finite value `Invalid`; both before any
    /// work.
    pub(crate) fn encode_features(
        &self,
        seat: &mut WhisperSeat,
        bins: usize,
        frames: usize,
        features: &[f32],
    ) -> Result<u64, WhisperRefusal> {
        let _held = hold_lease(false);
        self.admit_seat(seat)?;
        if seat.cross_positions != 0 {
            return Err(WhisperRefusal::Busy(
                "the seat already holds a cross region",
            ));
        }
        if seat.positions != 0 {
            return Err(WhisperRefusal::Busy("the seat holds decoder positions"));
        }
        if bins != self.shape.mel_bins || frames != self.shape.frames() {
            return Err(invalid(
                "a feature window of another shape than the model's",
            ));
        }
        if features.len() != bins * frames {
            return Err(invalid("a feature window whose length is not its shape"));
        }
        if features.iter().any(|value| !value.is_finite()) {
            return Err(invalid("a feature window is not finite"));
        }
        let encoded = self.encode(features)?;
        let positions = self.shape.audio_context;
        for (layer, block) in self.decoder.iter().enumerate() {
            let keys = self.linear(&block.cross.key, &encoded, positions);
            let values = self.linear(&block.cross.value, &encoded, positions);
            if let (Some(to_keys), Some(to_values)) = (
                seat.cross_keys.get_mut(layer),
                seat.cross_values.get_mut(layer),
            ) {
                for (to, from) in to_keys.iter_mut().zip(&keys) {
                    *to = f16_bits(*from);
                }
                for (to, from) in to_values.iter_mut().zip(&values) {
                    *to = f16_bits(*from);
                }
            }
        }
        seat.cross_positions = positions;
        Ok(positions as u64)
    }

    /// **Whether `seat` is one this model made**: its capacity within the decoder's context and every
    /// plane exactly this model's length, so no word indexes past a plane of another model's seat.
    fn admit_seat(&self, seat: &WhisperSeat) -> Result<(), WhisperRefusal> {
        let s = &self.shape;
        let planes = |planes: &[Vec<u16>], length: usize| {
            planes.len() == s.text_layers && planes.iter().all(|plane| plane.len() == length)
        };
        let self_length = seat.capacity * s.text_state;
        let cross_length = s.audio_context * s.text_state;
        if seat.capacity == 0
            || seat.capacity > s.text_context
            || seat.positions > seat.capacity
            || !planes(&seat.self_keys, self_length)
            || !planes(&seat.self_values, self_length)
            || !planes(&seat.cross_keys, cross_length)
            || !planes(&seat.cross_values, cross_length)
            || (seat.cross_positions != 0 && seat.cross_positions != s.audio_context)
        {
            return Err(invalid("a seat of another model"));
        }
        Ok(())
    }

    /// **`drop_cross`**: releases the seat's cross region (its bytes are zeroed, the reservation
    /// stays the seat's) and its decoder positions, which attended to it.
    pub(crate) fn drop_cross(&self, seat: &mut WhisperSeat) {
        for plane in seat
            .cross_keys
            .iter_mut()
            .chain(seat.cross_values.iter_mut())
        {
            plane.fill(0);
        }
        seat.cross_positions = 0;
        seat.positions = 0;
    }

    /// **The encoder's output for one window**: `audio_context x audio_state`, row-major.
    pub(crate) fn encode(&self, mel: &[f32]) -> Result<Vec<f32>, WhisperRefusal> {
        let _held = hold_lease(false);
        let s = &self.shape;
        if mel.len() != s.mel_bins * s.frames() {
            return Err(invalid("a feature window whose length is not its shape"));
        }
        let (bins, frames, d) = (s.mel_bins, s.frames(), s.audio_state);
        // conv1: kernel 3, stride 1, padding 1; column `c * 3 + k` of frame `t` is `mel[c][t + k - 1]`
        let mut columns = vec![0.0_f32; frames * 3 * bins];
        for (t, row) in columns.chunks_exact_mut(3 * bins).enumerate() {
            for c in 0..bins {
                for k in 0..3 {
                    let source = (t + k).checked_sub(1).filter(|i| *i < frames);
                    row[c * 3 + k] = source.map_or(0.0, |i| mel[c * frames + i]);
                }
            }
        }
        let mut hidden = self.enc_linear(&self.conv1, &columns, frames)?;
        self.gelu(&mut hidden);
        // conv2: kernel 3, stride 2, padding 1; column `c * 3 + k` of position `t` is
        // `hidden[2t + k - 1][c]`
        let positions = s.audio_context;
        let mut columns = vec![0.0_f32; positions * 3 * d];
        for (t, row) in columns.chunks_exact_mut(3 * d).enumerate() {
            for k in 0..3 {
                let Some(source) = (2 * t + k).checked_sub(1).filter(|i| *i < frames) else {
                    continue;
                };
                let from = &hidden[source * d..(source + 1) * d];
                for (c, value) in from.iter().enumerate() {
                    row[c * 3 + k] = *value;
                }
            }
        }
        let mut state = self.enc_linear(&self.conv2, &columns, positions)?;
        self.gelu(&mut state);
        for (to, from) in state.iter_mut().zip(&self.encoder_positions) {
            *to += *from;
        }
        let mut normed = vec![0.0_f32; state.len()];
        for block in &self.encoder {
            layer_norm_rows(&state, &block.attention_norm, d, &mut normed);
            let query = self.enc_linear(&block.attention.query, &normed, positions)?;
            let key = self.enc_linear(&block.attention.key, &normed, positions)?;
            let value = self.enc_linear(&block.attention.value, &normed, positions)?;
            let attended = self.bidirectional(&query, &key, &value, positions);
            let projected = self.enc_linear(&block.attention.out, &attended, positions)?;
            add_into(&mut state, &projected);
            layer_norm_rows(&state, &block.mlp_norm, d, &mut normed);
            let projected = self.enc_mlp(&block.mlp, &normed, positions)?;
            add_into(&mut state, &projected);
        }
        let mut out = vec![0.0_f32; state.len()];
        layer_norm_rows(&state, &self.encoder_norm, d, &mut out);
        Ok(out)
    }

    /// **The decoder over `tokens` at positions `first_position ..`** of a seat holding a cross
    /// region, answering the logits row (the whole vocabulary) of each index of `rows` into
    /// `tokens`. The ordinary decode step is one token; a prompt is any number of them.
    pub(crate) fn step(
        &self,
        seat: &mut WhisperSeat,
        tokens: &[u32],
        first_position: usize,
        rows: &[usize],
    ) -> Result<Vec<Vec<f32>>, WhisperRefusal> {
        let _held = hold_lease(true);
        let s = &self.shape;
        if seat.cross_positions == 0 {
            return Err(invalid("the decoder needs the seat to hold a cross region"));
        }
        if tokens.is_empty() || first_position != seat.positions {
            return Err(invalid("a step that does not continue the seat"));
        }
        let end = first_position
            .checked_add(tokens.len())
            .ok_or(invalid("a step past the seat's capacity"))?;
        self.admit_seat(seat)?;
        if end > seat.capacity {
            return Err(invalid("a step past the seat's capacity"));
        }
        if tokens.iter().any(|token| *token as usize >= s.vocabulary) {
            return Err(invalid("a token outside the vocabulary"));
        }
        if rows.iter().any(|row| *row >= tokens.len()) {
            return Err(invalid("a logits row outside the step"));
        }
        let (t, count) = (s.text_state, tokens.len());
        let mut state = vec![0.0_f32; count * t];
        for (index, (row, token)) in state.chunks_exact_mut(t).zip(tokens).enumerate() {
            let start = *token as usize * t * 2;
            if let Some(bytes) = self.token_embedding.bytes().get(start..start + t * 2) {
                dequantize_row(Quant::F16, bytes, row);
            }
            let position = (first_position + index) * t;
            for (to, from) in row
                .iter_mut()
                .zip(&self.decoder_positions[position..position + t])
            {
                *to += *from;
            }
        }
        let mut normed = vec![0.0_f32; state.len()];
        for (layer, block) in self.decoder.iter().enumerate() {
            layer_norm_rows(&state, &block.attention_norm, t, &mut normed);
            let query = self.linear(&block.attention.query, &normed, count);
            let key = self.linear(&block.attention.key, &normed, count);
            let value = self.linear(&block.attention.value, &normed, count);
            let (keys, values) = (&mut seat.self_keys[layer], &mut seat.self_values[layer]);
            let offset = first_position * t;
            for (to, from) in keys[offset..offset + count * t].iter_mut().zip(&key) {
                *to = f16_bits(*from);
            }
            for (to, from) in values[offset..offset + count * t].iter_mut().zip(&value) {
                *to = f16_bits(*from);
            }
            let attended = self.cached_attention(
                &query,
                &seat.self_keys[layer],
                &seat.self_values[layer],
                count,
                |token| first_position + token + 1,
            );
            add_into(
                &mut state,
                &self.linear(&block.attention.out, &attended, count),
            );
            layer_norm_rows(&state, &block.cross_norm, t, &mut normed);
            let query = self.linear(&block.cross.query, &normed, count);
            let cross_positions = seat.cross_positions;
            let attended = self.cached_attention(
                &query,
                &seat.cross_keys[layer],
                &seat.cross_values[layer],
                count,
                |_| cross_positions,
            );
            add_into(&mut state, &self.linear(&block.cross.out, &attended, count));
            layer_norm_rows(&state, &block.mlp_norm, t, &mut normed);
            add_into(&mut state, &self.mlp(&block.mlp, &normed, count));
        }
        seat.positions = end;
        let mut finals = vec![0.0_f32; rows.len() * t];
        for (to, row) in finals.chunks_exact_mut(t).zip(rows) {
            layer_norm(&state[row * t..(row + 1) * t], &self.decoder_norm, to);
        }
        let out = shared(rows.len() * s.vocabulary);
        crate::dense_kernels::product_leased(
            &mut PassLease::take(),
            self.isa,
            Quant::F16,
            crate::dense_kernels::Layout::RowMajor,
            self.token_embedding.bytes(),
            s.vocabulary,
            t,
            &finals,
            rows.len(),
            &out,
        );
        let mut logits = vec![0.0_f32; out.len()];
        read_out(&out, &mut logits);
        Ok(logits
            .chunks_exact(s.vocabulary)
            .map(<[f32]>::to_vec)
            .collect())
    }

    /// **An encoder layer's product**: the integer one (the layer's 8-bit weights against `Q8` activations, row by row independent) where the layer has them, else [`Self::linear`].
    fn enc_linear(
        &self,
        linear: &Linear,
        x: &[f32],
        tokens: usize,
    ) -> Result<Vec<f32>, WhisperRefusal> {
        let Some(plane) = linear.int.as_ref() else {
            return Ok(self.linear(linear, x, tokens));
        };
        let (rows, columns) = (linear.weight.rows, linear.weight.columns);
        let activations =
            Activations::quantise(&x[..tokens * columns], tokens, columns, IntFormat::Q8)
                .map_err(|_| invalid("the encoder's activations cannot be quantised"))?;
        let mut plain = vec![0.0_f32; tokens * rows];
        let job = Job::over_layout(
            &plane.geometry,
            true,
            &plane.bytes,
            0,
            rows,
            &activations,
            &mut plain,
            None,
        )
        .map_err(|_| invalid("the encoder's integer product geometry"))?;
        product_group_in(&mut PassLease::take(), &[job])
            .map_err(|_| invalid("the encoder's integer product is not finite"))?;
        if let Some(bias) = &linear.bias {
            for row in plain.chunks_exact_mut(rows) {
                for (to, b) in row.iter_mut().zip(bias) {
                    *to += *b;
                }
            }
        }
        Ok(plain)
    }

    fn enc_mlp(&self, mlp: &Mlp, x: &[f32], tokens: usize) -> Result<Vec<f32>, WhisperRefusal> {
        let mut hidden = self.enc_linear(&mlp.up, x, tokens)?;
        self.gelu(&mut hidden);
        self.enc_linear(&mlp.down, &hidden, tokens)
    }

    /// `x W^T (+ b)` for `tokens` rows of `x`.
    fn linear(&self, linear: &Linear, x: &[f32], tokens: usize) -> Vec<f32> {
        let rows = linear.weight.rows;
        let out = shared(tokens * rows);
        crate::dense_kernels::product_leased(
            &mut PassLease::take(),
            self.isa,
            Quant::F16,
            crate::dense_kernels::Layout::RowMajor,
            linear.weight.bytes(),
            rows,
            linear.weight.columns,
            x,
            tokens,
            &out,
        );
        let mut plain = vec![0.0_f32; tokens * rows];
        read_out(&out, &mut plain);
        if let Some(bias) = &linear.bias {
            for row in plain.chunks_exact_mut(rows) {
                for (to, b) in row.iter_mut().zip(bias) {
                    *to += *b;
                }
            }
        }
        plain
    }

    fn mlp(&self, mlp: &Mlp, x: &[f32], tokens: usize) -> Vec<f32> {
        let mut hidden = self.linear(&mlp.up, x, tokens);
        self.gelu(&mut hidden);
        self.linear(&mlp.down, &hidden, tokens)
    }

    /// GELU over every element, spread over the pool (each element is its own function).
    fn gelu(&self, values: &mut [f32]) {
        let cells: Vec<AtomicU32> = values.iter().map(|v| AtomicU32::new(v.to_bits())).collect();
        let tasks = cells.len().div_ceil(ELEMENT_BLOCK);
        let mut lease = PassLease::take();
        lease.run(tasks, &|task| {
            let end = ((task + 1) * ELEMENT_BLOCK).min(cells.len());
            for cell in &cells[task * ELEMENT_BLOCK..end] {
                let x = f32::from_bits(cell.load(Ordering::Relaxed));
                cell.store(gelu(x).to_bits(), Ordering::Relaxed);
            }
        });
        read_out(&cells, values);
    }

    /// The encoder's bidirectional attention of every position over every position.
    fn bidirectional(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        positions: usize,
    ) -> Vec<f32> {
        let s = &self.shape;
        let (d, heads) = (s.audio_state, s.audio_heads);
        let width = d / heads;
        // each head's keys and values contiguous, `[head][position][width]`
        let headed = |from: &[f32]| -> Vec<f32> {
            let mut to = vec![0.0_f32; from.len()];
            for (position, row) in from.chunks_exact(d).enumerate() {
                for head in 0..heads {
                    let at = (head * positions + position) * width;
                    to[at..at + width].copy_from_slice(&row[head * width..(head + 1) * width]);
                }
            }
            to
        };
        let (keys, values) = (headed(key), headed(value));
        let out = shared(positions * d);
        let blocks = positions.div_ceil(QUERY_BLOCK);
        let isa = self.isa;
        let mut lease = PassLease::take();
        lease.run(heads * blocks, &|task| {
            let (head, block) = (task / blocks, task % blocks);
            let first = block * QUERY_BLOCK;
            isa.dispatch(AttendBlock {
                query,
                keys: &keys[head * positions * width..(head + 1) * positions * width],
                values: &values[head * positions * width..(head + 1) * positions * width],
                stride: d,
                offset: head * width,
                width,
                first,
                count: QUERY_BLOCK.min(positions - first),
                context: positions,
                out: &out,
            });
        });
        let mut plain = vec![0.0_f32; positions * d];
        read_out(&out, &mut plain);
        plain
    }

    /// Attention of every token of a step over a half-precision cache (`[position][state]`): the
    /// seat's own keys and values, causal, or the cross region, whole. `context(token)` is how many
    /// positions token `token` attends to.
    fn cached_attention(
        &self,
        query: &[f32],
        keys: &[u16],
        values: &[u16],
        count: usize,
        context: impl Fn(usize) -> usize + Sync,
    ) -> Vec<f32> {
        let s = &self.shape;
        let (t, heads) = (s.text_state, s.text_heads);
        let width = t / heads;
        let out = shared(count * t);
        let isa = self.isa;
        let mut lease = PassLease::take();
        lease.run(count * heads, &|task| {
            let (token, head) = (task / heads, task % heads);
            isa.dispatch(AttendCached {
                query: &query[token * t + head * width..token * t + (head + 1) * width],
                keys,
                values,
                stride: t,
                offset: head * width,
                context: context(token),
                out: &out[token * t + head * width..token * t + (head + 1) * width],
            });
        });
        let mut plain = vec![0.0_f32; count * t];
        read_out(&out, &mut plain);
        plain
    }
}

/// The sixteen-lane dot product of two equal-length rows (a whole number of chunks), summed by the
/// fixed tree.
#[inline(always)]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut lanes = [0.0_f32; LANES];
    for (x, y) in a
        .as_chunks::<LANES>()
        .0
        .iter()
        .zip(b.as_chunks::<LANES>().0)
    {
        for l in 0..LANES {
            lanes[l] += x[l] * y[l];
        }
    }
    reduce(&lanes)
}

/// The softmax of `scores` in place (maximum subtracted, ascending sum, one division a weight is
/// scaled by at the end) and answers the denominator.
#[inline(always)]
fn softmax_numerators(scores: &mut [f32]) -> f32 {
    let maximum = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut denominator = 0.0_f32;
    for score in scores.iter_mut() {
        *score = (*score - maximum).exp();
        denominator += *score;
    }
    denominator
}

/// **The scores of one query against `keys` (rows of `width`), four keys at a time**: each score is [`dot`] of the query and the key times `scale` -- the same sixteen lanes added in the same
/// ascending chunk order and the same fixed tree -- with the four keys' lane groups side by side so the query's chunk is loaded once for four keys. `width` is a whole number of chunks.
#[inline(always)]
fn scores_of(query: &[f32], keys: &[f32], width: usize, scale: f32, scores: &mut [f32]) {
    let mut rows = keys.chunks_exact(4 * width);
    let mut done = 0;
    for four in &mut rows {
        let (mut a0, mut a1) = ([0.0_f32; LANES], [0.0_f32; LANES]);
        let (mut a2, mut a3) = ([0.0_f32; LANES], [0.0_f32; LANES]);
        let (k0, rest) = four.split_at(width);
        let (k1, rest) = rest.split_at(width);
        let (k2, k3) = rest.split_at(width);
        for ((((q, c0), c1), c2), c3) in query
            .as_chunks::<LANES>()
            .0
            .iter()
            .zip(k0.as_chunks::<LANES>().0)
            .zip(k1.as_chunks::<LANES>().0)
            .zip(k2.as_chunks::<LANES>().0)
            .zip(k3.as_chunks::<LANES>().0)
        {
            for l in 0..LANES {
                a0[l] += q[l] * c0[l];
                a1[l] += q[l] * c1[l];
                a2[l] += q[l] * c2[l];
                a3[l] += q[l] * c3[l];
            }
        }
        scores[done] = reduce(&a0) * scale;
        scores[done + 1] = reduce(&a1) * scale;
        scores[done + 2] = reduce(&a2) * scale;
        scores[done + 3] = reduce(&a3) * scale;
        done += 4;
    }
    for (score, key) in scores[done..]
        .iter_mut()
        .zip(rows.remainder().chunks_exact(width))
    {
        *score = dot(query, key) * scale;
    }
}

/// **The weighted values of one query**: `result[w] = sum over keys, in ascending order, of score * value[w]`, each element added to from zero. For the 64-wide head of every Whisper size
/// the eight vector accumulators stay in registers across the keys (the same operations on the same elements in the same order as the loop over a slice, only the accumulator's home differs).
#[inline(always)]
fn weighted_values(scores: &[f32], values: &[f32], width: usize, result: &mut [f32]) {
    if width == 64 {
        let mut acc = [0.0_f32; 64];
        for (score, value) in scores.iter().zip(values.as_chunks::<64>().0) {
            for w in 0..64 {
                acc[w] += *score * value[w];
            }
        }
        result.copy_from_slice(&acc);
    } else {
        result.fill(0.0);
        for (score, value) in scores.iter().zip(values.chunks_exact(width)) {
            for (to, v) in result.iter_mut().zip(value) {
                *to += score * v;
            }
        }
    }
}

/// One block of encoder query positions of one head over every position.
struct AttendBlock<'a> {
    query: &'a [f32],
    keys: &'a [f32],
    values: &'a [f32],
    stride: usize,
    offset: usize,
    width: usize,
    first: usize,
    count: usize,
    context: usize,
    out: &'a [AtomicU32],
}

impl AttendBlock<'_> {
    #[inline(always)]
    fn run(self) {
        let scale = (self.width as f32).sqrt().recip();
        let mut scores = vec![0.0_f32; self.context];
        let mut result = vec![0.0_f32; self.width];
        let end = self.first + self.count;
        let mut position = self.first;
        // **Four queries at a time over the keys and the values** (bit-neutral): a key row and a value row are streamed from the second-level cache once for four queries instead of once each, which
        // is what bounded the one-query form; each query's score is the same sixteen lanes added in the same chunk order and reduced by the same tree, and each element of its weighted sum adds the
        // keys in ascending order from zero.
        if self.width.is_multiple_of(LANES) {
            let mut four: Vec<f32> = vec![0.0_f32; 4 * self.context];
            while position + 4 <= end {
                self.four(position, scale, &mut four);
                position += 4;
            }
        }
        for position in position..end {
            let at = position * self.stride + self.offset;
            let q = &self.query[at..at + self.width];
            scores_of(q, self.keys, self.width, scale, &mut scores);
            let denominator = softmax_numerators(&mut scores);
            weighted_values(&scores, self.values, self.width, &mut result);
            for (cell, value) in self.out[at..at + self.width].iter().zip(&result) {
                cell.store((value / denominator).to_bits(), Ordering::Relaxed);
            }
        }
    }

    /// The four queries from `position`: scores, softmax and weighted values, answered to `out`. `four` holds the four score rows. The four accumulators are four named arrays, not an array of
    /// arrays: the compiler keeps four named ones in registers and spills the other (measured, 5x).
    #[inline(always)]
    fn four(&self, position: usize, scale: f32, four: &mut [f32]) {
        let (width, context) = (self.width, self.context);
        let at: [usize; 4] = std::array::from_fn(|i| (position + i) * self.stride + self.offset);
        let q0 = self.query[at[0]..at[0] + width].as_chunks::<LANES>().0;
        let q1 = self.query[at[1]..at[1] + width].as_chunks::<LANES>().0;
        let q2 = self.query[at[2]..at[2] + width].as_chunks::<LANES>().0;
        let q3 = self.query[at[3]..at[3] + width].as_chunks::<LANES>().0;
        // scores: for each key, the four queries' sixteen-lane sums side by side, so the key's chunk is loaded once for four queries
        for (key_index, key) in self.keys.chunks_exact(width).enumerate().take(context) {
            let (mut s0, mut s1, mut s2, mut s3) = (
                [0.0_f32; LANES],
                [0.0_f32; LANES],
                [0.0_f32; LANES],
                [0.0_f32; LANES],
            );
            for ((((chunk, a0), a1), a2), a3) in key
                .as_chunks::<LANES>()
                .0
                .iter()
                .zip(q0)
                .zip(q1)
                .zip(q2)
                .zip(q3)
            {
                for l in 0..LANES {
                    s0[l] += a0[l] * chunk[l];
                    s1[l] += a1[l] * chunk[l];
                    s2[l] += a2[l] * chunk[l];
                    s3[l] += a3[l] * chunk[l];
                }
            }
            four[key_index] = reduce(&s0) * scale;
            four[context + key_index] = reduce(&s1) * scale;
            four[2 * context + key_index] = reduce(&s2) * scale;
            four[3 * context + key_index] = reduce(&s3) * scale;
        }
        let mut denominators = [0.0_f32; 4];
        for (i, denominator) in denominators.iter_mut().enumerate() {
            *denominator = softmax_numerators(&mut four[i * context..(i + 1) * context]);
        }
        let (r0, rest) = four.split_at(context);
        let (r1, rest) = rest.split_at(context);
        let (r2, r3) = rest.split_at(context);
        // weighted values: a column chunk of sixteen at a time, the four queries' accumulators in registers, each key's value chunk loaded once for four queries
        for column in (0..width).step_by(LANES) {
            let (mut s0, mut s1, mut s2, mut s3) = (
                [0.0_f32; LANES],
                [0.0_f32; LANES],
                [0.0_f32; LANES],
                [0.0_f32; LANES],
            );
            for ((((value, c0), c1), c2), c3) in self
                .values
                .chunks_exact(width)
                .zip(r0)
                .zip(r1)
                .zip(r2)
                .zip(r3)
            {
                let chunk: &[f32; LANES] = value[column..column + LANES]
                    .first_chunk::<LANES>()
                    .unwrap_or(&[0.0; LANES]);
                for l in 0..LANES {
                    s0[l] += *c0 * chunk[l];
                    s1[l] += *c1 * chunk[l];
                    s2[l] += *c2 * chunk[l];
                    s3[l] += *c3 * chunk[l];
                }
            }
            for (i, sum) in [s0, s1, s2, s3].iter().enumerate() {
                for (cell, value) in self.out[at[i] + column..at[i] + column + LANES]
                    .iter()
                    .zip(sum)
                {
                    cell.store((value / denominators[i]).to_bits(), Ordering::Relaxed);
                }
            }
        }
    }
}

/// One decoder token's head over a half-precision cache.
struct AttendCached<'a> {
    query: &'a [f32],
    keys: &'a [u16],
    values: &'a [u16],
    stride: usize,
    offset: usize,
    context: usize,
    out: &'a [AtomicU32],
}

impl AttendCached<'_> {
    #[inline(always)]
    fn run(self) {
        let width = self.query.len();
        let scale = (width as f32).sqrt().recip();
        let mut scores = vec![0.0_f32; self.context];
        let mut row = vec![0.0_f32; width];
        for (position, score) in scores.iter_mut().enumerate() {
            let at = position * self.stride + self.offset;
            for (to, bits) in row.iter_mut().zip(&self.keys[at..at + width]) {
                *to = f16_value(*bits);
            }
            *score = dot(self.query, &row) * scale;
        }
        let denominator = softmax_numerators(&mut scores);
        let mut result = vec![0.0_f32; width];
        for (position, score) in scores.iter().enumerate() {
            let at = position * self.stride + self.offset;
            for (to, bits) in result.iter_mut().zip(&self.values[at..at + width]) {
                *to += score * f16_value(*bits);
            }
        }
        for (cell, value) in self.out.iter().zip(&result) {
            cell.store((value / denominator).to_bits(), Ordering::Relaxed);
        }
    }
}

macro_rules! every_level {
    ($kernel:ident) => {
        impl SimdKernel for $kernel<'_> {
            type Output = ();

            fn scalar(self) {
                self.run();
            }

            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            fn avx2(self, _token: Avx2) {
                self.run();
            }

            #[cfg(target_arch = "x86_64")]
            #[inline(always)]
            fn avx512(self, _token: Avx512) {
                self.run();
            }

            #[cfg(target_arch = "aarch64")]
            #[inline(always)]
            fn neon(self, _token: Neon) {
                self.run();
            }
        }
    };
}

every_level!(AttendBlock);
every_level!(AttendCached);

/// LayerNorm of one row: `(x - mean) / sqrt(var + eps) * w + b`, the mean and the variance each a
/// sequential sum.
fn layer_norm(input: &[f32], norm: &Norm, out: &mut [f32]) {
    let n = input.len() as f32;
    let mean = input.iter().fold(0.0_f32, |sum, x| sum + x) / n;
    let variance = input
        .iter()
        .fold(0.0_f32, |sum, x| sum + (x - mean) * (x - mean))
        / n;
    let inverse = (variance + LAYER_NORM_EPSILON).sqrt().recip();
    for (((to, x), w), b) in out.iter_mut().zip(input).zip(&norm.weight).zip(&norm.bias) {
        *to = (x - mean) * inverse * w + b;
    }
}

/// Rows from which LayerNorm runs over the pool (a decoder step's few rows stay on the caller).
const PARALLEL_NORM_ROWS: usize = 64;
/// Rows one LayerNorm task takes.
const NORM_ROWS_PER_TASK: usize = 16;

/// LayerNorm of every row. A row depends on itself alone, so the rows are spread over the pool without moving a bit.
fn layer_norm_rows(input: &[f32], norm: &Norm, width: usize, out: &mut [f32]) {
    let rows = input.len() / width.max(1);
    if rows < PARALLEL_NORM_ROWS {
        for (from, to) in input.chunks_exact(width).zip(out.chunks_exact_mut(width)) {
            layer_norm(from, norm, to);
        }
        return;
    }
    let cells = shared(rows * width);
    let mut lease = PassLease::take();
    lease.run(rows.div_ceil(NORM_ROWS_PER_TASK), &|task| {
        let first = task * NORM_ROWS_PER_TASK;
        let mut row = vec![0.0_f32; width];
        for r in first..(first + NORM_ROWS_PER_TASK).min(rows) {
            layer_norm(&input[r * width..(r + 1) * width], norm, &mut row);
            for (cell, value) in cells[r * width..(r + 1) * width].iter().zip(&row) {
                cell.store(value.to_bits(), Ordering::Relaxed);
            }
        }
    });
    read_out(&cells, out);
}

fn add_into(into: &mut [f32], from: &[f32]) {
    for (to, value) in into.iter_mut().zip(from) {
        *to += *value;
    }
}

/// **GELU rounded once from the `f64` definition**, the bits of [`gelu_exact`] for every input, at a fraction of its cost: a tabulated Taylor
/// expansion of `erf` ([`erf_fast`], about 1e-16 off) gives the value in a handful of multiply-adds, and the value is used only when every
/// `f64` within [`GELU_ERROR`] of it rounds to the same `f32`, so the exact evaluation, whose own series and subtraction are off by far less, would
/// round there too (below -3.53 `erfc` is `exp(-w^2)` times a tabulated scaled `erfcx`, relatively as exact as the exact evaluation's continued
/// fraction, and under -14.85 the answer is `-0.0`). The few inputs that sit on a rounding boundary, `NaN` and the infinities are answered by [`gelu_exact`] itself.
pub(crate) fn gelu(x: f32) -> f32 {
    let wide = f64::from(x);
    let z = wide * std::f64::consts::FRAC_1_SQRT_2;
    if !wide.is_finite() {
        return gelu_exact(x);
    }
    if wide < 0.0 && -z >= TAIL_END {
        // `0.5 |x| erfc(w)` is under 1e-47 for `w >= 10.5` and every `|x|` the fraction answers (it answers zero from `w = 27`): under half the least subnormal
        return -0.0;
    }
    let table = erf_table();
    if wide < 0.0 && -z >= 2.5 {
        // the continued fraction's range: `erfc(w) = exp(-w^2) erfcx(w)` with the scaled `erfcx` tabulated, as relative as the fraction is
        let w = -z;
        let value = 0.5 * wide * ((-w * w).exp() * erfcx_fast(table, w));
        let slack = 1e-13 * value.abs();
        let (low, high) = ((value - slack) as f32, (value + slack) as f32);
        return if low.to_bits() == high.to_bits() {
            low
        } else {
            gelu_exact(x)
        };
    }
    let erf = erf_fast(table, z.abs());
    let value = if wide < 0.0 {
        0.5 * wide * (1.0 - erf)
    } else {
        0.5 * wide * (1.0 + erf)
    };
    // the exact evaluation's `erf` is off by under 1e-13 (an `erfc` below zero by that over the `erfc`)
    let slack = GELU_ERROR * (0.5 * wide.abs()) + 1e-14 * value.abs();
    let (low, high) = ((value - slack) as f32, (value + slack) as f32);
    if low.to_bits() == high.to_bits() {
        low
    } else {
        gelu_exact(x)
    }
}

/// The distance, as a multiple of `0.5 |x|`, within which the exact evaluation of `0.5 x (1 + erf(x / sqrt 2))` is taken to agree with
/// [`erf_fast`]'s (measured over the whole range: under 1e-13; this is ten times that).
const GELU_ERROR: f64 = 1e-12;

/// The tail tables start at 2.5 (where the exact evaluation turns from the series to the fraction), in intervals a quarter wide, and end here.
const TAIL_END: f64 = 10.5;
const TAIL_INTERVALS: usize = 32;

/// Taylor expansions of `erf` about the centres `0.125, 0.375 ..` of intervals a quarter wide over `[0, 6)`.
const ERF_INTERVALS: usize = 24;
/// Coefficients of one expansion (degree 14: the last term is under 1e-17 within an interval).
const ERF_TERMS: usize = 15;

struct ErfTable {
    coefficients: [[f64; ERF_TERMS]; ERF_INTERVALS],
    /// Expansions of `erfcx(w) = exp(w^2) erfc(w)` about `2.625, 2.875 ..`, up to 10.5
    tail: [[f64; ERF_TERMS]; TAIL_INTERVALS],
}

/// The table, built once: `erf(c)` by the series of positive terms (no cancellation), the rest by the recurrence of the derivatives of `exp(-t^2)`.
fn erf_table() -> &'static ErfTable {
    static TABLE: std::sync::OnceLock<ErfTable> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let mut coefficients = [[0.0_f64; ERF_TERMS]; ERF_INTERVALS];
        for (index, row) in coefficients.iter_mut().enumerate() {
            let c = 0.125 + 0.25 * index as f64;
            // erf(c) = 2/sqrt(pi) exp(-c^2) sum c^(2n+1) 2^n / (1 3 .. (2n+1)), positive terms
            let mut term = c;
            let mut sum = c;
            for n in 1..200 {
                term *= 2.0 * c * c / f64::from(2 * n + 1);
                sum += term;
                if term < 1e-18 * sum {
                    break;
                }
            }
            let g0 = std::f64::consts::FRAC_2_SQRT_PI * (-c * c).exp();
            row[0] = (-c * c).exp() * sum * std::f64::consts::FRAC_2_SQRT_PI;
            // g(h) = 2/sqrt(pi) exp(-(c+h)^2) = sum g_k h^k, (k+1) g_(k+1) = -2 (c g_k + g_(k-1)); erf' = g
            let mut g = [0.0_f64; ERF_TERMS];
            g[0] = g0;
            for k in 0..ERF_TERMS - 2 {
                let previous = if k == 0 { 0.0 } else { g[k - 1] };
                g[k + 1] = -2.0 * (c * g[k] + previous) / f64::from(k as u32 + 1);
            }
            for k in 0..ERF_TERMS - 1 {
                row[k + 1] = g[k] / f64::from(k as u32 + 1);
            }
        }
        // erfcx' = 2 w erfcx - 2/sqrt(pi): (k+1) f_(k+1) = 2 c f_k + 2 f_(k-1), f_1 = 2 c f_0 - 2/sqrt(pi); f_0 from the continued fraction (120 deep, as the exact evaluation)
        let mut tail = [[0.0_f64; ERF_TERMS]; TAIL_INTERVALS];
        for (index, row) in tail.iter_mut().enumerate() {
            let c = 2.5 + 0.125 + 0.25 * index as f64;
            let mut fraction = c;
            for n in (1..=120).rev() {
                fraction = c + f64::from(n) / 2.0 / fraction;
            }
            row[0] = 1.0 / std::f64::consts::PI.sqrt() / fraction;
            row[1] = 2.0 * c * row[0] - std::f64::consts::FRAC_2_SQRT_PI;
            for k in 1..ERF_TERMS - 1 {
                row[k + 1] = (2.0 * c * row[k] + 2.0 * row[k - 1]) / f64::from(k as u32 + 1);
            }
        }
        ErfTable { coefficients, tail }
    })
}

/// `erfcx(w)` for `2.5 <= w < 10`, relatively to about 1e-15: the interval's expansion by Horner's rule.
fn erfcx_fast(table: &ErfTable, w: f64) -> f64 {
    let index = (((w - 2.5) * 4.0) as usize).min(TAIL_INTERVALS - 1);
    let h = w - (2.625 + 0.25 * index as f64);
    let row = &table.tail[index];
    let mut value = row[ERF_TERMS - 1];
    for k in (0..ERF_TERMS - 1).rev() {
        value = value * h + row[k];
    }
    value
}

/// `erf(a)` for `a >= 0` to about 1e-16: the interval's expansion by Horner's rule, one past 6.
fn erf_fast(table: &ErfTable, a: f64) -> f64 {
    if a >= 6.0 {
        return 1.0;
    }
    let index = ((a * 4.0) as usize).min(ERF_INTERVALS - 1);
    let h = a - (0.125 + 0.25 * index as f64);
    let row = &table.coefficients[index];
    let mut value = row[ERF_TERMS - 1];
    for k in (0..ERF_TERMS - 1).rev() {
        value = value * h + row[k];
    }
    value
}

/// The exact GELU, `0.5 x (1 + erf(x / sqrt 2))`, in `f64` and rounded once. For `x < 0` it is
/// `0.5 x erfc(|x| / sqrt 2)`, so the tail carries no cancellation.
pub(crate) fn gelu_exact(x: f32) -> f32 {
    let x = f64::from(x);
    let z = x * std::f64::consts::FRAC_1_SQRT_2;
    let value = if x < 0.0 {
        0.5 * x * erfc_positive(-z)
    } else {
        0.5 * x * (1.0 + erf(z))
    };
    value as f32
}

/// `erf` in `f64`: the Maclaurin series below 2.5 (whose largest term is a few hundred, so the
/// cancellation costs three of sixteen digits), `1 - erfc` above it.
pub(crate) fn erf(x: f64) -> f64 {
    let a = x.abs();
    let value = if a < 2.5 {
        let squared = a * a;
        let mut term = a;
        let mut sum = a;
        for n in 1..=80 {
            let k = f64::from(n);
            term *= -squared / k;
            let addend = term / (2.0 * k + 1.0);
            sum += addend;
            if addend.abs() <= 1e-17 * sum.abs() {
                break;
            }
        }
        sum * std::f64::consts::FRAC_2_SQRT_PI
    } else {
        1.0 - erfc_positive(a)
    };
    value.copysign(x)
}

/// `erfc(z)` for `z >= 0`: `1 - erf` below 2.5 (where `erfc` is above `4e-4`, so the subtraction
/// costs under four digits), the continued fraction
/// `exp(-z^2) / sqrt(pi) / (z + (1/2) / (z + 1 / (z + (3/2) / (z + ...))))` evaluated from a fixed
/// depth back above it, and zero past 27 (where `erfc` is below the smallest `f64`).
pub(crate) fn erfc_positive(z: f64) -> f64 {
    if z < 2.5 {
        1.0 - erf(z)
    } else if z < 27.0 {
        let mut tail = z;
        for n in (1..=120).rev() {
            tail = z + f64::from(n) / 2.0 / tail;
        }
        (-z * z).exp() / std::f64::consts::PI.sqrt() / tail
    } else {
        0.0
    }
}

#[cfg(test)]
#[path = "whisper_engine_tests.rs"]
pub(crate) mod tests;
