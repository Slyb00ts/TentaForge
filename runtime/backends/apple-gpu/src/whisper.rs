// =============================================================================
// File: whisper.rs
// Description: The Whisper speech encoder and cross-attending decoder on Metal (TF-P02-081): one weight arena of named planes, the encoder over a 30 second log-mel window leaving its cross keys and values in half precision, and the decoder's steps over a self cache and that cross region.
// Example: let mut engine = WhisperEngine::new(&device, dims, &tensors)?; engine.encode(&device, &mel)?; let rows = engine.decode(&device, &[50258], &[0])?;
// =============================================================================

//! **One arena, named planes, one session.** The weights live in one Metal buffer, each tensor at a
//! 16-byte aligned offset under the name the original GGML file gives it; every kernel reads its
//! matrices through a checked view of that buffer. The activations, the self-attention cache and
//! the cross-attention region of the one session live in a second set of buffers the batch holds.
//!
//! **Numerics.** Activations are `f32`; matrices are `f16` or `f32` as stored; the caches the
//! decoder reads (self and cross keys and values) are `f16`, as the reference implementation's
//! are. Attention is the exact softmax over the allowed keys; GELU is the exact (erf) one.

use crate::device::{
    MetalBatch, MetalBinding, MetalBuffer, MetalDevice, MetalDispatch, MetalPipeline, MetalView,
    MetalViewMut,
};
use crate::error::MetalError;
use std::collections::BTreeMap;

/// The Metal source of every Whisper kernel.
pub(crate) const WHISPER_SOURCE: &str = include_str!("whisper.metal");
/// The matrix-unit products of the encoder, compiled after `WHISPER_SOURCE` where the compiler knows them.
pub(crate) const WHISPER_NAX_SOURCE: &str = include_str!("whisper_nax.metal");

/// The mel frames of one window, and the cross positions they leave (the encoder's stride is 2).
const SPEECH_WINDOW_FRAMES: usize = 3_000;
/// The widest key range one attention threadgroup holds scores for.
const MAX_KEYS: usize = 1_536;
/// The most logits rows one decode answers.
const MAX_ROWS: usize = 16;
/// The most seats one batched decode pass takes: the row bound of the multi-row product.
const BATCH_SEATS: usize = 8;
/// The head width every Whisper model has.
const SPEECH_HEAD_WIDTH: usize = 64;
/// LayerNorm's epsilon, PyTorch's default.
const NORM_EPSILON: f32 = 1.0e-5;

/// The shape of a Whisper model, from its hyperparameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct WhisperDims {
    pub vocabulary: usize,
    pub audio_context: usize,
    pub state: usize,
    pub heads: usize,
    pub audio_layers: usize,
    pub text_context: usize,
    pub text_layers: usize,
    pub mel_bands: usize,
}

/// How a stored tensor is held.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum PlaneKind {
    F32,
    F16,
}

/// One tensor handed to the engine under its original name.
#[cfg(test)]
pub(crate) struct NamedTensor<'a> {
    pub name: &'a str,
    pub kind: PlaneKind,
    pub bytes: &'a [u8],
}

#[derive(Clone, Copy, Debug)]
struct Plane {
    offset: usize,
    bytes: usize,
    kind: PlaneKind,
}

pub(crate) fn invalid(reason: impl Into<String>) -> MetalError {
    MetalError::InvalidShape {
        kernel: "whisper",
        reason: reason.into(),
    }
}

/// A byte range of a buffer in the session's set; zero length is the whole buffer.
#[derive(Clone, Copy)]
pub(crate) struct Part {
    pub(crate) slot: usize,
    pub(crate) offset: usize,
    pub(crate) length: usize,
}

pub(crate) const fn whole(slot: usize) -> Part {
    Part {
        slot,
        offset: 0,
        length: 0,
    }
}

// The session's buffers, by slot in the set.
const ARENA: usize = 0;
const MEL: usize = 1;
const CONV: usize = 2;
const X: usize = 3;
const X_NEXT: usize = 4;
const NORMED: usize = 5;
const QUERY: usize = 6;
const KEY: usize = 7;
const VALUE: usize = 8;
const CONTEXT: usize = 9;
const HIDDEN: usize = 10;
const ENCODED: usize = 11;
const TOKENS: usize = 12;
const LOGITS: usize = 13;
/// The encoder's half-precision activations: a layer norm's output, an attention's context and an
/// MLP's hidden rows, each the input of the products that follow.
const NORMED_H: usize = 14;
const CONTEXT_H: usize = 15;
const HIDDEN_H: usize = 16;
/// The first per-layer buffer: cross keys, cross values, self keys, self values, per layer.
const LAYERS: usize = 17;

const fn cross_key(base: usize, layer: usize) -> usize {
    base + 4 * layer
}
const fn cross_value(base: usize, layer: usize) -> usize {
    base + 4 * layer + 1
}
const fn self_key(base: usize, layer: usize) -> usize {
    base + 4 * layer + 2
}
const fn self_value(base: usize, layer: usize) -> usize {
    base + 4 * layer + 3
}

pub(crate) fn params(words: &[u32]) -> Vec<u8> {
    let mut block = [0_u32; 8];
    for (slot, word) in block.iter_mut().zip(words) {
        *slot = *word;
    }
    block.iter().flat_map(|word| word.to_le_bytes()).collect()
}

pub(crate) fn narrow(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| invalid(format!("{value} is too large for a kernel word")))
}

/// A part of the weights arena the model keeps outside the session's set (the sealed arena the
/// engine reads in place), as a slot no set holds.
pub(crate) const EXTERNAL: usize = usize::MAX;

/// One pass's batch, and the sealed arena it reads the named planes from when the engine does not
/// own them.
pub(crate) struct Pass<'s> {
    pub(crate) batch: MetalBatch<'s>,
    pub(crate) arena: Option<&'s MetalBuffer>,
    /// **Where each seat of the pass has its per-layer buffers in the set**: `(seat, first slot)`,
    /// lent for the pass by the engine ([`WhisperEngine::lend`]).
    pub(crate) bases: Vec<(usize, usize)>,
}

impl Pass<'_> {
    /// The first slot of `seat`'s per-layer buffers in this pass's set.
    fn base(&self, seat: usize) -> Result<usize, MetalError> {
        self.bases
            .iter()
            .find(|(lent, _)| *lent == seat)
            .map(|(_, base)| *base)
            .ok_or_else(|| invalid("a seat whose buffers this pass was not lent"))
    }
}

/// Encodes one dispatch whose reads, then writes, then parameter block bind in that order.
pub(crate) fn run<'s, const R: usize, const W: usize>(
    pass: &mut Pass<'s>,
    pipeline: &'s MetalPipeline,
    reads: [Part; R],
    writes: [Part; W],
    words: &[u32],
    groups: [usize; 3],
    threads: [usize; 3],
) -> Result<(), MetalError> {
    let block = params(words);
    let arena = pass.arena;
    pass.batch.encode(move |set| {
        let (shared, exclusive) = set.slots(
            reads.map(|p| if p.slot == EXTERNAL { ARENA } else { p.slot }),
            writes.map(|p| p.slot),
        )?;
        let mut bindings = Vec::with_capacity(R + W + 1);
        for (buffer, part) in shared.into_iter().zip(reads) {
            let buffer = if part.slot == EXTERNAL {
                arena.ok_or_else(|| invalid("the plane's arena was not handed to the pass"))?
            } else {
                buffer
            };
            bindings.push(if part.length == 0 {
                MetalBinding::Read(buffer)
            } else {
                MetalBinding::ReadAt(MetalView::new(buffer, part.offset, part.length)?)
            });
        }
        for (buffer, part) in exclusive.into_iter().zip(writes) {
            bindings.push(if part.length == 0 {
                MetalBinding::Write(buffer)
            } else {
                MetalBinding::WriteAt(MetalViewMut::new(buffer, part.offset, part.length)?)
            });
        }
        bindings.push(MetalBinding::Inline(block));
        Ok(MetalDispatch::checked(pipeline, bindings, groups, threads))
    })
}

/// The shapes this engine runs.
/// The tile of `ws_sg_gemm` (`WSG_BM` tokens by `WSG_BN` weight rows, `WSG_THREADS` threads).
const SG_TILE_TOKENS: usize = 64;
const SG_TILE_ROWS: usize = 64;
const SG_THREADS: usize = 128;

/// **Which kernels serve the speech encoder and the vision tower's products and attention.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EncoderKernels {
    /// The matrix-unit kernels (`ws_nax_*`, `vt_nax_*`), hand-mapped to the M5 cooperative-tensor
    /// layout: only where the open-time probe finds that layout.
    MatrixUnits,
    /// The simdgroup-matrix kernels (`ws_sg_*`, `vt_sg_*`): any Apple7+ device, the choice where the
    /// layout is not the hand-mapped one (the M4).
    Simdgroup,
    /// The scalar f32-sum kernels: the reference the others are compared against (named by the
    /// tests alone).
    #[cfg_attr(not(test), allow(dead_code))]
    Scalar,
}

impl EncoderKernels {
    /// The matrix units where the device has the hand layout the open-time probe measures, else
    /// simdgroup matrices. The other kernels are named by `Pipelines::compile_with` (the tests).
    pub(crate) fn of(device: &MetalDevice) -> Result<Self, MetalError> {
        Ok(if crate::kernels::hand_layout_of(device)? {
            Self::MatrixUnits
        } else {
            Self::Simdgroup
        })
    }

    /// The threadgroups and threads of a half-input product of `tokens` by `rows`: 128 x 64 tiles of
    /// 256 threads on the matrix units and simdgroup matrices, 16 x 16 tiles for the scalar kernel.
    pub(crate) fn product_grid(self, tokens: usize, rows: usize) -> ([usize; 3], [usize; 3]) {
        match self {
            Self::Scalar => ([rows.div_ceil(16), tokens.div_ceil(16), 1], [16, 16, 1]),
            Self::MatrixUnits => ([rows.div_ceil(64), tokens.div_ceil(128), 1], [256, 1, 1]),
            Self::Simdgroup => (
                [
                    rows.div_ceil(SG_TILE_ROWS),
                    tokens.div_ceil(SG_TILE_TOKENS),
                    1,
                ],
                [SG_THREADS, 1, 1],
            ),
        }
    }

    /// The threadgroups and threads of an attention over `queries` rows of `heads` heads: 64-row
    /// query tiles of 128 threads, one query a threadgroup for the scalar kernel.
    pub(crate) fn attention_grid(self, heads: usize, queries: usize) -> ([usize; 3], [usize; 3]) {
        match self {
            Self::Scalar => ([heads, queries, 1], [128, 1, 1]),
            Self::MatrixUnits => ([heads, queries.div_ceil(64), 1], [128, 1, 1]),
            Self::Simdgroup => ([heads, queries.div_ceil(64), 1], [256, 1, 1]),
        }
    }
}

/// The refusal of a device whose kernel answered a known case wrong, said on stderr.
fn self_test_refusal(device: &MetalDevice, case: &str, detail: String) -> MetalError {
    let error = MetalError::MatrixUnitSelfTest {
        device: device.identity().name.clone(),
        case: case.to_owned(),
        detail,
    };
    eprintln!("tenta metal refuses this device: {error}");
    error
}

/// Exact multiples of 1/16 in [-0.5, 0.5): every product of two is a multiple of 1/256 and a sum
/// of a few hundred of them is exact in f32.
fn known_value(seed: usize) -> f32 {
    ((seed * 7 + 3) % 17) as f32 / 16.0 - 0.5
}

fn half_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| tenta_quant::f32_to_fp16(*v).to_le_bytes())
        .collect()
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn half_round(value: f32) -> f32 {
    tenta_quant::fp16_to_f32(tenta_quant::f32_to_fp16(value))
}

/// **The known answer of a half-input, f32-output product kernel** (`ws_sg_gemm_f32`,
/// `ws_plain_gemm_f32`): inputs whose sums are exact, a bias, edge tiles on every side and a depth
/// that is no whole chunk, against the host's sum; any difference refuses the device by name.
pub(crate) fn half_product_known_answer(
    device: &MetalDevice,
    pipeline: &MetalPipeline,
    kernels: EncoderKernels,
    case: &str,
) -> Result<(), MetalError> {
    for (tokens, rows, depth) in [(19_usize, 37_usize, 130_usize), (150, 70, 264)] {
        let a: Vec<f32> = (0..tokens * depth).map(known_value).collect();
        let w: Vec<f32> = (0..rows * depth)
            .map(|at| known_value(at / 3 + at))
            .collect();
        let bias: Vec<f32> = (0..rows).map(|at| at as f32 / 8.0).collect();
        let mut input = device.allocate(a.len() * 2)?;
        input.write(&half_bytes(&a))?;
        let mut weights = device.allocate(w.len() * 2)?;
        weights.write(&half_bytes(&w))?;
        let mut biases = device.allocate(bias.len() * 4)?;
        biases.write(&float_bytes(&bias))?;
        let mut out = device.allocate(tokens * rows * 4)?;
        let (groups, threads) = kernels.product_grid(tokens, rows);
        device.run(&[MetalDispatch::checked(
            pipeline,
            vec![
                MetalBinding::Read(&input),
                MetalBinding::Read(&weights),
                MetalBinding::Read(&biases),
                MetalBinding::Read(&weights),
                MetalBinding::Write(&mut out),
                MetalBinding::Inline(params(&[narrow(tokens)?, narrow(rows)?, narrow(depth)?, 1])),
            ],
            groups,
            threads,
        )])?;
        let got: Vec<f32> = out
            .as_bytes()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        for token in 0..tokens {
            for row in 0..rows {
                let want = (0..depth)
                    .map(|k| f64::from(a[token * depth + k]) * f64::from(w[row * depth + k]))
                    .sum::<f64>()
                    + f64::from(bias[row]);
                let at = got[token * rows + row];
                if f64::from(at) != want {
                    return Err(self_test_refusal(
                        device,
                        case,
                        format!(
                            "{tokens}x{rows}x{depth}: token {token} row {row} is {at}, the sum is {want}"
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

/// **The known answer of a bidirectional attention kernel** of head width `width` (`ws_sg_attention`
/// over f32 rows when `float_rows`; `vt_sg_attention`, `vt_plain_attention` over half rows with a
/// row stride): 70 queries (two query tiles, a partial one) over 150 keys (a partial key block) of
/// two heads, half output, against the host's softmax in f64 over the half-rounded inputs, within
/// 2e-3 (half output and half probabilities).
pub(crate) fn attention_known_answer(
    device: &MetalDevice,
    pipeline: &MetalPipeline,
    width: usize,
    float_rows: bool,
    kernels: EncoderKernels,
    case: &str,
) -> Result<(), MetalError> {
    let (queries, keys, heads) = (70_usize, 150_usize, 2_usize);
    let stride = heads * width;
    let q: Vec<f32> = (0..queries * stride)
        .map(|at| known_value(at) * 0.25)
        .collect();
    let k: Vec<f32> = (0..keys * stride)
        .map(|at| known_value(at * 5 + 1) * 0.25)
        .collect();
    let v: Vec<f32> = (0..keys * stride)
        .map(|at| known_value(at * 3 + 2))
        .collect();
    let rows = |values: &[f32]| -> Result<MetalBuffer, MetalError> {
        let bytes = if float_rows {
            float_bytes(values)
        } else {
            half_bytes(values)
        };
        let mut buffer = device.allocate(bytes.len())?;
        buffer.write(&bytes)?;
        Ok(buffer)
    };
    let (query, key, value) = (rows(&q)?, rows(&k)?, rows(&v)?);
    let mut attended = device.allocate(queries * stride * 2)?;
    let scale = 0.125_f32;
    let (groups, threads) = kernels.attention_grid(heads, queries);
    device.run(&[MetalDispatch::checked(
        pipeline,
        vec![
            MetalBinding::Read(&query),
            MetalBinding::Read(&key),
            MetalBinding::Read(&value),
            MetalBinding::Write(&mut attended),
            MetalBinding::Inline(params(&[
                narrow(queries)?,
                narrow(keys)?,
                narrow(heads)?,
                narrow(stride)?,
                scale.to_bits(),
            ])),
        ],
        groups,
        threads,
    )])?;
    let got: Vec<f32> = attended
        .as_bytes()
        .as_chunks::<2>()
        .0
        .iter()
        .map(|chunk| tenta_quant::fp16_to_f32(u16::from_le_bytes(*chunk)))
        .collect();
    for token in 0..queries {
        for head in 0..heads {
            let scores: Vec<f64> = (0..keys)
                .map(|position| {
                    (0..width)
                        .map(|d| {
                            f64::from(half_round(q[token * stride + head * width + d]))
                                * f64::from(half_round(k[position * stride + head * width + d]))
                        })
                        .sum::<f64>()
                        * f64::from(scale)
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..width {
                let want: f64 = (0..keys)
                    .map(|p| {
                        weights[p] / total * f64::from(half_round(v[p * stride + head * width + d]))
                    })
                    .sum();
                let at = f64::from(got[token * stride + head * width + d]);
                if (at - want).abs() > 2.0e-3 {
                    return Err(self_test_refusal(
                        device,
                        case,
                        format!(
                            "query {token} head {head} channel {d} is {at}, the softmax is {want}"
                        ),
                    ));
                }
            }
        }
    }
    Ok(())
}

fn check_dims(dims: WhisperDims) -> Result<(), MetalError> {
    if dims.heads * SPEECH_HEAD_WIDTH != dims.state
        || dims.audio_context != SPEECH_WINDOW_FRAMES / 2
        || dims.audio_context > MAX_KEYS
        || dims.text_context > MAX_KEYS
        || dims.text_context == 0
        || !dims.state.is_multiple_of(32)
        || dims.mel_bands == 0
    {
        return Err(invalid("a Whisper shape this engine does not run"));
    }
    Ok(())
}

impl Pipelines {
    /// The pipelines of this device: the matrix-unit encoder kernels where the device's cooperative
    /// tensors have the layout they are hand-mapped for, otherwise (an M4) the simdgroup-matrix
    /// kernels, which known-answer tests check at open: a device that answers wrong is refused by
    /// name, never run to wrong text. The tests name the simdgroup-matrix kernels and the scalar
    /// f32-sum encoder (the reference the others are compared against) through `compile_with`.
    fn compile(device: &MetalDevice) -> Result<Self, MetalError> {
        Self::compile_with(device, EncoderKernels::of(device)?)
    }

    /// [`Self::compile`] with the encoder's kernels named.
    pub(crate) fn compile_with(
        device: &MetalDevice,
        kernels: EncoderKernels,
    ) -> Result<Self, MetalError> {
        let combined = if kernels == EncoderKernels::MatrixUnits {
            format!("{WHISPER_SOURCE}\n{WHISPER_NAX_SOURCE}")
        } else {
            WHISPER_SOURCE.to_owned()
        };
        let library = device.compile(&combined)?;
        let names = match kernels {
            EncoderKernels::MatrixUnits => {
                Some(("ws_nax_gemm_f32", "ws_nax_gemm_h", "ws_nax_attention"))
            }
            EncoderKernels::Simdgroup => {
                Some(("ws_sg_gemm_f32", "ws_sg_gemm_h", "ws_sg_attention"))
            }
            EncoderKernels::Scalar => None,
        };
        let matrix = match names {
            Some((gemm_f32, gemm_h, attention)) => Some(MatrixPipelines {
                kernels,
                gemm_f32: device.pipeline(&library, gemm_f32)?,
                gemm_h: device.pipeline(&library, gemm_h)?,
                attention: device.pipeline(&library, attention)?,
            }),
            None => None,
        };
        let pipelines = Self {
            matrix,
            layer_norm_h: device.pipeline(&library, "ws_layer_norm_h")?,
            gemm_f16: device.pipeline(&library, "ws_gemm_f16")?,
            gemm_f32: device.pipeline(&library, "ws_gemm_f32")?,
            gemv_f16: device.pipeline(&library, "ws_gemv_f16")?,
            gemv_f16_qkv: device.pipeline(&library, "ws_gemv_f16_qkv")?,
            to_half2: device.pipeline(&library, "ws_to_half2")?,
            layer_norm: device.pipeline(&library, "ws_layer_norm")?,
            conv1d: device.pipeline(&library, "ws_conv1d")?,
            im2col: device.pipeline(&library, "ws_im2col")?,
            add: device.pipeline(&library, "ws_add")?,
            embed: device.pipeline(&library, "ws_embed")?,
            to_half: device.pipeline(&library, "ws_to_half")?,
            attention_f32: device.pipeline(&library, "ws_attention_f32")?,
            attention_f16: device.pipeline(&library, "ws_attention_f16")?,
        };
        if kernels != EncoderKernels::MatrixUnits {
            pipelines.known_answers(device)?;
        }
        if let (EncoderKernels::Simdgroup, Some(matrix)) = (kernels, &pipelines.matrix) {
            half_product_known_answer(
                device,
                &matrix.gemm_f32,
                kernels,
                "Whisper simdgroup product",
            )?;
            attention_known_answer(
                device,
                &matrix.attention,
                SPEECH_HEAD_WIDTH,
                true,
                kernels,
                "Whisper simdgroup attention",
            )?;
        }
        Ok(pipelines)
    }

    #[cfg(test)]
    pub(crate) fn has_no_matrix_units(&self) -> bool {
        self.matrix.is_none()
    }

    /// **The open-time known-answer test of the plain products**: the tiled f32 product and the
    /// decode step's one-SIMD-group-a-row product on inputs whose sums are exact (multiples of
    /// 1/16 in half, the sums far inside 24 bits), against the host's sum.
    fn known_answers(&self, device: &MetalDevice) -> Result<(), MetalError> {
        fn half(value: f32) -> u16 {
            if value == 0.0 {
                return 0;
            }
            let bits = value.to_bits();
            let sign = ((bits >> 16) & 0x8000) as u16;
            let exponent = ((bits >> 23) & 0xff) as i32 - 127 + 15;
            sign | ((exponent as u16) << 10) | ((bits >> 13) & 0x3ff) as u16
        }
        let refuse = |case: &str, detail: String| MetalError::MatrixUnitSelfTest {
            device: device.identity().name.clone(),
            case: format!("Whisper {case}"),
            detail,
        };
        let value = |seed: usize| ((seed * 7 + 3) % 17) as f32 / 16.0 - 0.5;
        // (rows, columns, depth): the tiled product with edge tiles, then a decode step's rows.
        for (case, (rows, columns, depth), step) in [
            ("tiled product", (19_usize, 37_usize, 130_usize), false),
            ("decode product", (5, 36, 128), true),
        ] {
            let a: Vec<f32> = (0..rows * depth).map(value).collect();
            let w: Vec<f32> = (0..columns * depth).map(|at| value(at / 3 + at)).collect();
            let bias: Vec<f32> = (0..columns).map(|at| at as f32 / 8.0).collect();
            let bytes = |values: &[f32]| -> Vec<u8> {
                values.iter().flat_map(|v| v.to_le_bytes()).collect()
            };
            let mut inputs = device.allocate(a.len() * 4)?;
            inputs.write(&bytes(&a))?;
            let mut weights = device.allocate(w.len() * 2)?;
            weights.write(
                &w.iter()
                    .flat_map(|v| half(*v).to_le_bytes())
                    .collect::<Vec<u8>>(),
            )?;
            let mut biases = device.allocate(bias.len() * 4)?;
            biases.write(&bytes(&bias))?;
            let mut out = device.allocate(rows * columns * 4)?;
            let (pipeline, groups, threads) = if step {
                (&self.gemv_f16, [columns.div_ceil(4), 1, 1], [128, 1, 1])
            } else {
                (
                    &self.gemm_f16,
                    [columns.div_ceil(16), rows.div_ceil(16), 1],
                    [16, 16, 1],
                )
            };
            device.run(&[MetalDispatch::checked(
                pipeline,
                vec![
                    MetalBinding::Read(&inputs),
                    MetalBinding::Read(&weights),
                    MetalBinding::Read(&biases),
                    MetalBinding::Read(&weights),
                    MetalBinding::Write(&mut out),
                    MetalBinding::Inline(params(&[
                        narrow(rows)?,
                        narrow(columns)?,
                        narrow(depth)?,
                        1,
                    ])),
                ],
                groups,
                threads,
            )])?;
            let got: Vec<f32> = out
                .as_bytes()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect();
            for row in 0..rows {
                for column in 0..columns {
                    let want = (0..depth)
                        .map(|k| f64::from(a[row * depth + k]) * f64::from(w[column * depth + k]))
                        .sum::<f64>()
                        + f64::from(bias[column]);
                    let at = got[row * columns + column];
                    if f64::from(at) != want {
                        return Err(refuse(
                            case,
                            format!("row {row} column {column} is {at}, the sum is {want}"),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

pub(crate) struct Pipelines {
    gemm_f16: MetalPipeline,
    gemm_f32: MetalPipeline,
    gemv_f16: MetalPipeline,
    gemv_f16_qkv: MetalPipeline,
    to_half2: MetalPipeline,
    layer_norm: MetalPipeline,
    conv1d: MetalPipeline,
    im2col: MetalPipeline,
    add: MetalPipeline,
    embed: MetalPipeline,
    to_half: MetalPipeline,
    attention_f32: MetalPipeline,
    attention_f16: MetalPipeline,
    /// The encoder's half-activation products and attention: on the matrix units where the device
    /// has the hand layout, else on simdgroup matrices; none under the scalar reference.
    matrix: Option<MatrixPipelines>,
    layer_norm_h: MetalPipeline,
}

/// The encoder's half-activation kernels (matrix-unit or simdgroup-matrix), all or none.
struct MatrixPipelines {
    /// Which kernels these are (their dispatch shapes).
    kernels: EncoderKernels,
    gemm_f32: MetalPipeline,
    gemm_h: MetalPipeline,
    attention: MetalPipeline,
}

/// **The Whisper engine and its one session** on a Metal device.
pub(crate) struct WhisperEngine {
    model: WhisperModel,
    /// The session's buffers, every one a pass reads whatever its seats (the first [`LAYERS`]
    /// slots); a pass lends its seats' own after them.
    set: Vec<MetalBuffer>,
    seats: Vec<SpeechSeat>,
    /// **Each seat's cross and self keys and values, every decoder layer's**: made the first time
    /// a pass needs them and given back when the seat is retired, so an id nobody uses holds none
    /// (the memory plan's S1a: no seat term at load).
    seat_sets: Vec<Option<Vec<MetalBuffer>>>,
    /// **Whether each seat's own buffers are charged to the pool's budget** (`OneBudget(P)`, ABI 50):
    /// a record of [`Self::seat_record_bytes`] taken at the window that makes the seat's buffers, after
    /// the device's room held them, and given back with the buffers (`release_seat`, `retire_seat`);
    /// the buffers are made inside it and kept across the seat's windows (`drop_cross`), so a seat is
    /// charged exactly while it holds its buffers.
    charged: Vec<bool>,
    /// The seats' bookkeeping (positions held, the shared window): the same pool the decoders
    /// answer the seat words from. Its key and value rows are one element wide; the caches the
    /// kernels read are this engine's own. Under `OneBudget(P)` it holds the budget the seats'
    /// records are charged to ([`crate::seats::SeatPool::hold_records_under`]).
    pool: crate::seats::SeatPool,
}

/// **The seats' bookkeeping pool of a speech engine**, under the plan's budget where it names one.
fn speech_pool(
    device: &MetalDevice,
    plan: crate::placement::SeatPlan,
) -> Result<crate::seats::SeatPool, MetalError> {
    let mut pool = crate::seats::SeatPool::new(device, 1, 1, plan)
        .map_err(|refusal| invalid(refusal.to_string()))?;
    if let Some(bytes) = plan.budget {
        let page = crate::platform::page_bytes().ok_or_else(|| invalid("no page size"))?;
        pool.hold_records_under(device.budget_ledger(), bytes, page)
            .map_err(|refusal| invalid(refusal.to_string()))?;
    }
    Ok(pool)
}

#[cfg(test)]
/// **The seat plan of a speech engine**: `seats` seats of the decoder's `window` positions over a
/// pool that holds them whole.
pub(crate) fn speech_seat_plan(seats: usize, window: usize) -> crate::placement::SeatPlan {
    crate::placement::SeatPlan {
        seats,
        window,
        pool_blocks: seats
            * window
                .div_ceil(crate::placement::METAL_BLOCK_POSITIONS as usize)
                .max(1),
        cache: crate::placement::CacheKind::Half,
        budget: None,
        account_cap: 0,
        owner: 0,
        recurrent_state_f32: false,
    }
}

/// What a seat holds: the decoder positions its self cache has, and whether an encoder window's
/// product is in its cross region.
#[derive(Clone, Copy, Debug, Default)]
struct SpeechSeat {
    positions: usize,
    encoded: bool,
}

/// What the kernels read and never write: the shape, the pipelines and the named planes.
struct WhisperModel {
    dims: WhisperDims,
    pipelines: Pipelines,
    planes: BTreeMap<String, Plane>,
    /// Whether the planes sit in a sealed arena handed to each pass (their offsets absolute in
    /// it) and not in the set's slot 0.
    resident: bool,
}

fn byte_len(count: usize, size: usize) -> Result<usize, MetalError> {
    count
        .checked_mul(size)
        .ok_or_else(|| invalid("a buffer length overflows"))
}

impl WhisperEngine {
    /// Builds the arena from `tensors` and checks every plane the model reads.
    #[cfg(test)]
    pub(crate) fn new(
        device: &MetalDevice,
        dims: WhisperDims,
        plan: crate::placement::SeatPlan,
        tensors: &[NamedTensor<'_>],
    ) -> Result<Self, MetalError> {
        check_dims(dims)?;
        let pipelines = Pipelines::compile(device)?;
        let mut planes = BTreeMap::new();
        let mut total = 0_usize;
        for tensor in tensors {
            total = total.next_multiple_of(16);
            let plane = Plane {
                offset: total,
                bytes: tensor.bytes.len(),
                kind: tensor.kind,
            };
            total = total
                .checked_add(tensor.bytes.len())
                .ok_or_else(|| invalid("the arena overflows"))?;
            if planes.insert(tensor.name.to_owned(), plane).is_some() {
                return Err(invalid(format!("tensor {} is named twice", tensor.name)));
            }
        }
        let mut arena = device.allocate_as(crate::device::HeldAs::Weights, total.max(16))?;
        {
            let bytes = arena.as_bytes_mut();
            for tensor in tensors {
                let plane = planes
                    .get(tensor.name)
                    .ok_or_else(|| invalid("a plane was lost"))?;
                bytes
                    .get_mut(plane.offset..plane.offset + plane.bytes)
                    .ok_or_else(|| invalid("a plane is outside the arena"))?
                    .copy_from_slice(tensor.bytes);
            }
        }
        let model = WhisperModel {
            dims,
            pipelines,
            planes,
            resident: false,
        };
        model.check_planes()?;
        let set = model.session_buffers(device, arena)?;
        Ok(Self {
            model,
            set,
            seats: vec![SpeechSeat::default(); plan.seats],
            seat_sets: (0..plan.seats).map(|_| None).collect(),
            charged: vec![false; plan.seats],
            pool: speech_pool(device, plan)?,
        })
    }

    /// **Builds the engine over a sealed resident arena** (`whisper-encoder-decoder`, ADR-0016
    /// amendment of 2026-10-27): every source of the metadata is a plane at its destination offset
    /// in the weights or constants span, read in place by the passes the arena is handed to. The
    /// mel filters are the host front end's, not a plane the kernels read.
    pub(crate) fn from_resident(
        device: &MetalDevice,
        metadata: &tenta_execution_artifact::ResidentMetadata,
        weights_base: usize,
        constants_base: usize,
        plan: crate::placement::SeatPlan,
    ) -> Result<Self, MetalError> {
        let speech = metadata
            .speech
            .as_ref()
            .ok_or_else(|| invalid("the metadata carries no speech block"))?;
        let count = |value: u32| usize::try_from(value).map_err(|_| invalid("a count"));
        let dims = WhisperDims {
            vocabulary: count(speech.vocabulary)?,
            audio_context: count(speech.audio_context)?,
            state: count(speech.audio_state)?,
            heads: count(speech.audio_heads)?,
            audio_layers: count(speech.audio_layers)?,
            text_context: count(speech.text_context)?,
            text_layers: count(speech.text_layers)?,
            mel_bands: count(speech.mel_bins)?,
        };
        if speech.audio_state != speech.text_state
            || speech.audio_heads != speech.text_heads
            || speech.weight_form != tenta_execution_artifact::WEIGHT_FORM_FP16
        {
            return Err(invalid("a Whisper shape this engine does not run"));
        }
        let mut planes = BTreeMap::new();
        for source in &metadata.sources {
            if source.name == tenta_execution_artifact::MEL_FILTERS_SOURCE {
                continue;
            }
            let base = match source.destination_span {
                0 => weights_base,
                1 => constants_base,
                _ => return Err(invalid("a source lies in no weights or constants span")),
            };
            let kind = match source.destination_encoding {
                0 => PlaneKind::F32,
                2 => PlaneKind::F16,
                _ => {
                    return Err(invalid(
                        "a Whisper plane is neither half nor single precision",
                    ));
                }
            };
            let offset = base
                .checked_add(
                    usize::try_from(source.destination_offset).map_err(|_| invalid("an offset"))?,
                )
                .ok_or_else(|| invalid("a plane offset overflows"))?;
            planes.insert(
                source.name.clone(),
                Plane {
                    offset,
                    bytes: usize::try_from(source.destination_length)
                        .map_err(|_| invalid("a length"))?,
                    kind,
                },
            );
        }
        check_dims(dims)?;
        let model = WhisperModel {
            dims,
            pipelines: Pipelines::compile(device)?,
            planes,
            resident: true,
        };
        model.check_planes()?;
        // Slot 0 stands for the arena in the set's indices; the sealed arena is bound beside it.
        let set = model.session_buffers(device, device.allocate(16)?)?;
        Ok(Self {
            model,
            set,
            seats: vec![SpeechSeat::default(); plan.seats],
            seat_sets: (0..plan.seats).map(|_| None).collect(),
            charged: vec![false; plan.seats],
            pool: speech_pool(device, plan)?,
        })
    }

    /// The bytes a seat holds for the cross region: keys and values of every decoder layer, half
    /// precision.
    pub(crate) const fn cross_bytes(&self) -> usize {
        self.model.dims.text_layers * 2 * self.model.dims.audio_context * self.model.dims.state * 2
    }

    /// The bytes a seat holds for its self cache: keys and values of every decoder layer over the
    /// decoder's whole context, half precision.
    pub(crate) const fn self_bytes(&self) -> usize {
        self.model.dims.text_layers * 2 * self.model.dims.text_context * self.model.dims.state * 2
    }

    /// The seats the engine was cut for.
    pub(crate) const fn seat_count(&self) -> usize {
        self.seats.len()
    }

    /// The seats' bookkeeping.
    pub(crate) const fn pool(&self) -> &crate::seats::SeatPool {
        &self.pool
    }

    /// The seats' bookkeeping, to change.
    pub(crate) const fn pool_mut(&mut self) -> &mut crate::seats::SeatPool {
        &mut self.pool
    }

    /// Whether the seat holds an encoder window's product.
    pub(crate) fn has_cross(&self, seat: usize) -> bool {
        self.seats.get(seat).is_some_and(|held| held.encoded)
    }

    /// The logits width.
    pub(crate) const fn vocabulary(&self) -> usize {
        self.model.dims.vocabulary
    }

    /// Gives back the self-cache positions above `positions`; the cross region stays.
    pub(crate) fn truncate(&mut self, seat: usize, positions: usize) {
        if let Some(held) = self.seats.get_mut(seat) {
            held.positions = held.positions.min(positions);
        }
    }

    /// **Lends `seats`' own buffers to the next pass**, after the session's: each made the first time
    /// it is needed. Answers where each seat's buffers start; [`Self::give_back`] takes them back.
    fn lend(
        &mut self,
        device: &MetalDevice,
        seats: &[usize],
    ) -> Result<Vec<(usize, usize)>, MetalError> {
        let mut bases = Vec::with_capacity(seats.len());
        for &seat in seats {
            if bases.iter().any(|(lent, _)| *lent == seat) {
                continue;
            }
            let own = match self.seat_sets.get_mut(seat).and_then(Option::take) {
                Some(own) => Ok(own),
                // a seat that holds a window holds its buffers: none means they were lost, and a
                // fresh set would read zeroed caches as its window
                None if self.seats.get(seat).is_some_and(|held| held.encoded) => {
                    Err(invalid("a seat whose window's buffers were lost"))
                }
                None => self.model.seat_buffers(device, self.pool.holding()),
            };
            match own {
                Ok(own) => {
                    bases.push((seat, self.set.len()));
                    self.set.extend(own);
                }
                Err(error) => {
                    // the seats lent so far go back before the refusal
                    self.give_back(&bases);
                    return Err(error);
                }
            }
        }
        Ok(bases)
    }

    /// Takes the seats' buffers a pass was lent ([`Self::lend`]) back.
    fn give_back(&mut self, bases: &[(usize, usize)]) {
        let per_seat = 4 * self.model.dims.text_layers;
        let mut lent = self.set.split_off(LAYERS.min(self.set.len())).into_iter();
        for &(seat, _) in bases {
            let own: Vec<MetalBuffer> = lent.by_ref().take(per_seat).collect();
            if own.len() == per_seat
                && let Some(slot) = self.seat_sets.get_mut(seat)
            {
                *slot = Some(own);
            }
        }
    }

    /// **The bytes a seat's own buffers are charged** under the pool's budget: every buffer
    /// [`WhisperModel::seat_buffers`] makes, each in whole pages of the budget.
    pub(crate) fn seat_record_bytes(&self) -> u64 {
        let page = self
            .pool
            .budget()
            .map_or(1, crate::seats::PoolBudget::granule);
        let d = self.model.dims;
        let cross = crate::seats::paged((d.audio_context * d.state * 2).max(16), page);
        let own = crate::seats::paged((d.text_context * d.state * 2).max(16), page);
        (2 * cross + 2 * own) * d.text_layers as u64
    }

    /// **Charges `seat`'s record** to the pool's budget, once (`OneBudget(P)`): `false`, with nothing
    /// taken, when it does not fit. Without a budget nothing is charged and the answer is `true`.
    fn charge(&mut self, seat: usize) -> bool {
        if self.pool.budget().is_none() || self.charged.get(seat).copied().unwrap_or(true) {
            return true;
        }
        if self.pool.hold_record(self.seat_record_bytes()).is_err() {
            return false;
        }
        self.charged[seat] = true;
        true
    }

    /// The shortfall a seat's record meets under the pool's budget (`BUSY`).
    fn no_room(&self) -> AppleRefusal {
        AppleRefusal::BudgetShort {
            asked: self.seat_record_bytes(),
            free: self.pool.budget().map_or(0, crate::seats::PoolBudget::free),
        }
    }

    /// **`release_seat`** (group 15): the seat's positions and cross region go back; under the pool's
    /// budget (`OneBudget(P)`) its buffers and their record too, since no id holds them. Without a
    /// budget the buffers stay for the seat's next request.
    pub(crate) fn release(&mut self, seat: usize) -> AppleResult<()> {
        self.drop_cross(seat);
        self.pool.release(seat)?;
        if self.pool.budget().is_some() {
            self.release_seat_buffers(seat)?;
        }
        Ok(())
    }

    /// **`acquire_seat`**: the lowest id nobody took; `Err(pool)` (the ABI's pool code,
    /// `EXHAUSTED_SEAT_IDS`) with nothing taken when there is none. **Nothing is charged here**: a seat's
    /// record is its key and value caches, charged at the window that makes them, after the device's room
    /// held them (the coordinator's decision of 2026-12-06: a record charged here was counted twice when the
    /// buffers were asked of a room that counts what the ledger backs); a budget that cannot give it is that
    /// window's `BUSY`.
    pub(crate) fn acquire(&mut self, device: &MetalDevice) -> Result<usize, u32> {
        // what refused maps took comes back first, where the device has it again (plan 3.5)
        self.pool.recover(|| crate::seats::device_can_give(device));
        let Some(seat) = self.pool.first_free() else {
            return Err(tenta_device::plugin::repr::SeatAcquireRepr::EXHAUSTED_SEAT_IDS);
        };
        self.pool.mark_live(seat);
        Ok(seat)
    }

    /// **Gives a retired seat's own buffers back** to the device, and its record to the budget.
    pub(crate) fn release_seat_buffers(&mut self, seat: usize) -> AppleResult<()> {
        if let Some(slot) = self.seat_sets.get_mut(seat) {
            *slot = None;
        }
        if self.charged.get(seat).copied().unwrap_or(false) {
            self.charged[seat] = false;
            self.pool.release_record(self.seat_record_bytes())?;
        }
        Ok(())
    }

    /// Tests: the pool's budget figures under `OneBudget(P)`.
    #[cfg(test)]
    pub(crate) fn budget_figures(&self) -> Option<crate::seats::BudgetFigures> {
        self.pool.budget_figures()
    }

    /// Tests: what the device allocated for the seats' own buffers.
    #[cfg(test)]
    pub(crate) fn allocated_seat_bytes(&self) -> u64 {
        self.seat_sets
            .iter()
            .flatten()
            .flatten()
            .map(|buffer| buffer.allocated_bytes() as u64)
            .sum()
    }

    /// Tests: the seats whose own buffers exist.
    #[cfg(test)]
    pub(crate) fn seats_with_buffers(&self) -> usize {
        self.seat_sets.iter().filter(|own| own.is_some()).count()
    }

    /// Forgets the seat's cross region and its decoder positions.
    pub(crate) fn drop_cross(&mut self, seat: usize) {
        if let Some(held) = self.seats.get_mut(seat) {
            *held = SpeechSeat::default();
        }
    }
}

impl WhisperModel {
    fn plane(&self, name: &str) -> Result<Plane, MetalError> {
        self.planes
            .get(name)
            .copied()
            .ok_or_else(|| invalid(format!("tensor {name} is missing")))
    }

    fn expect(&self, name: &str, kind: PlaneKind, elements: usize) -> Result<(), MetalError> {
        let plane = self.plane(name)?;
        let size = if kind == PlaneKind::F16 { 2 } else { 4 };
        if plane.kind != kind || plane.bytes != byte_len(elements, size)? {
            return Err(invalid(format!("tensor {name} has the wrong type or size")));
        }
        Ok(())
    }

    fn check_planes(&self) -> Result<(), MetalError> {
        use PlaneKind::{F16, F32};
        let d = self.dims;
        let s = d.state;
        self.expect("encoder.positional_embedding", F32, d.audio_context * s)?;
        self.expect("encoder.conv1.weight", F16, 3 * d.mel_bands * s)?;
        self.expect("encoder.conv1.bias", F32, s)?;
        self.expect("encoder.conv2.weight", F16, 3 * s * s)?;
        self.expect("encoder.conv2.bias", F32, s)?;
        self.expect("encoder.ln_post.weight", F32, s)?;
        self.expect("encoder.ln_post.bias", F32, s)?;
        self.expect("decoder.positional_embedding", F32, d.text_context * s)?;
        self.expect("decoder.token_embedding.weight", F16, d.vocabulary * s)?;
        self.expect("decoder.ln.weight", F32, s)?;
        self.expect("decoder.ln.bias", F32, s)?;
        for (side, layers) in [("encoder", d.audio_layers), ("decoder", d.text_layers)] {
            for l in 0..layers {
                let block = format!("{side}.blocks.{l}");
                for ln in ["attn_ln", "mlp_ln"] {
                    self.expect(&format!("{block}.{ln}.weight"), F32, s)?;
                    self.expect(&format!("{block}.{ln}.bias"), F32, s)?;
                }
                let mut attentions = vec!["attn"];
                if side == "decoder" {
                    attentions.push("cross_attn");
                    self.expect(&format!("{block}.cross_attn_ln.weight"), F32, s)?;
                    self.expect(&format!("{block}.cross_attn_ln.bias"), F32, s)?;
                }
                for attention in attentions {
                    for projection in ["query", "key", "value", "out"] {
                        self.expect(
                            &format!("{block}.{attention}.{projection}.weight"),
                            F16,
                            s * s,
                        )?;
                    }
                    for projection in ["query", "value", "out"] {
                        self.expect(&format!("{block}.{attention}.{projection}.bias"), F32, s)?;
                    }
                }
                self.expect(&format!("{block}.mlp.0.weight"), F16, 4 * s * s)?;
                self.expect(&format!("{block}.mlp.0.bias"), F32, 4 * s)?;
                self.expect(&format!("{block}.mlp.2.weight"), F16, 4 * s * s)?;
                self.expect(&format!("{block}.mlp.2.bias"), F32, s)?;
            }
        }
        Ok(())
    }

    fn session_buffers(
        &self,
        device: &MetalDevice,
        arena: MetalBuffer,
    ) -> Result<Vec<MetalBuffer>, MetalError> {
        let d = self.dims;
        let s = d.state;
        let rows = d.audio_context;
        let mut set = vec![arena];
        let mut push = |bytes: usize| -> Result<(), MetalError> {
            set.push(device.allocate(bytes.max(16))?);
            Ok(())
        };
        push(byte_len(d.mel_bands * SPEECH_WINDOW_FRAMES, 4)?)?; // MEL
        push(byte_len(s * SPEECH_WINDOW_FRAMES, 4)?)?; // CONV
        for _ in [X, X_NEXT, NORMED, QUERY, KEY, VALUE, CONTEXT] {
            push(byte_len(rows * s, 4)?)?;
        }
        push(byte_len(rows * 4 * s, 4)?)?; // HIDDEN
        push(byte_len(rows * s, 4)?)?; // ENCODED
        push(byte_len(d.text_context, 4)?)?; // TOKENS
        push(byte_len(MAX_ROWS * d.vocabulary, 4)?)?; // LOGITS
        push(byte_len(rows * s, 2)?)?; // NORMED_H
        push(byte_len(rows * s, 2)?)?; // CONTEXT_H
        push(byte_len(rows * 4 * s, 2)?)?; // HIDDEN_H
        Ok(set)
    }

    /// **One seat's own buffers**: per decoder layer its cross keys and values and its self keys
    /// and values, half precision.
    fn seat_buffers(
        &self,
        device: &MetalDevice,
        held: crate::device::HeldAs,
    ) -> Result<Vec<MetalBuffer>, MetalError> {
        let d = self.dims;
        let (s, rows) = (d.state, d.audio_context);
        let mut set = Vec::with_capacity(4 * d.text_layers);
        for _ in 0..d.text_layers {
            for bytes in [
                byte_len(rows * s, 2)?,           // cross keys
                byte_len(rows * s, 2)?,           // cross values
                byte_len(d.text_context * s, 2)?, // self keys
                byte_len(d.text_context * s, 2)?, // self values
            ] {
                set.push(device.allocate_as(held, bytes.max(16))?);
            }
        }
        Ok(set)
    }

    fn weight(&self, name: &str) -> Result<Part, MetalError> {
        let plane = self.plane(name)?;
        Ok(Part {
            slot: if self.resident { EXTERNAL } else { ARENA },
            offset: plane.offset,
            length: plane.bytes,
        })
    }

    /// `out = act(input . weight^T + bias) (+ residual)`.
    #[allow(clippy::too_many_arguments)]
    fn gemm<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        input: Part,
        weight: &str,
        bias: Option<&str>,
        gelu: bool,
        residual: Option<Part>,
        output: Part,
        rows: usize,
        columns: usize,
        depth: usize,
    ) -> Result<(), MetalError> {
        let plane = self.plane(weight)?;
        let pipeline = match plane.kind {
            PlaneKind::F16 => &self.pipelines.gemm_f16,
            PlaneKind::F32 => &self.pipelines.gemm_f32,
        };
        let weight = self.weight(weight)?;
        // A kernel binding the bias and residual slots reads them only when the flag says so; an
        // unused one is bound to the weight itself.
        let bias_part = match bias {
            Some(name) => self.weight(name)?,
            None => weight,
        };
        let residual_part = residual.unwrap_or(weight);
        let flags = u32::from(bias.is_some())
            | (u32::from(gelu) << 1)
            | (u32::from(residual.is_some()) << 2);
        // A decode step's few rows: one SIMD group a weight row.
        if plane.kind == PlaneKind::F16
            && rows <= 8
            && depth.is_multiple_of(128)
            && plane.offset.is_multiple_of(8)
        {
            return run(
                batch,
                &self.pipelines.gemv_f16,
                [input, weight, bias_part, residual_part],
                [output],
                &[narrow(rows)?, narrow(columns)?, narrow(depth)?, flags],
                [columns.div_ceil(4), 1, 1],
                [128, 1, 1],
            );
        }
        run(
            batch,
            pipeline,
            [input, weight, bias_part, residual_part],
            [output],
            &[narrow(rows)?, narrow(columns)?, narrow(depth)?, flags],
            [columns.div_ceil(16), rows.div_ceil(16), 1],
            [16, 16, 1],
        )
    }

    fn layer_norm<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        input: Part,
        prefix: &str,
        output: Part,
        rows: usize,
    ) -> Result<(), MetalError> {
        run(
            batch,
            &self.pipelines.layer_norm,
            [
                input,
                self.weight(&format!("{prefix}.weight"))?,
                self.weight(&format!("{prefix}.bias"))?,
            ],
            [output],
            &[narrow(self.dims.state)?, NORM_EPSILON.to_bits()],
            [rows, 1, 1],
            [256, 1, 1],
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn attention<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        half_cache: bool,
        query: Part,
        keys: Part,
        values: Part,
        output: Part,
        queries: usize,
        key_count: usize,
        causal_first: Option<usize>,
    ) -> Result<(), MetalError> {
        if key_count > MAX_KEYS || key_count == 0 {
            return Err(invalid(
                "an attention range outside what one threadgroup holds",
            ));
        }
        let scale = 1.0_f32 / (SPEECH_HEAD_WIDTH as f32).sqrt();
        let causal = match causal_first {
            Some(first) => narrow(first)?,
            None => u32::MAX,
        };
        run(
            batch,
            if half_cache {
                &self.pipelines.attention_f16
            } else {
                &self.pipelines.attention_f32
            },
            [query, keys, values],
            [output],
            &[
                narrow(queries)?,
                narrow(key_count)?,
                narrow(self.dims.heads)?,
                causal,
                scale.to_bits(),
            ],
            [queries, self.dims.heads, 1],
            [128, 1, 1],
        )
    }

    fn add<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        addend: Part,
        target: Part,
        elements: usize,
    ) -> Result<(), MetalError> {
        run(
            batch,
            &self.pipelines.add,
            [addend],
            [target],
            &[narrow(elements)?],
            [elements.div_ceil(256), 1, 1],
            [256, 1, 1],
        )
    }

    /// Two float rows of `elements` values to half in one dispatch.
    fn to_half_pair<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        sources: [Part; 2],
        targets: [Part; 2],
        elements: usize,
    ) -> Result<(), MetalError> {
        run(
            batch,
            &self.pipelines.to_half2,
            sources,
            targets,
            &[narrow(elements)?],
            [(2 * elements).div_ceil(256), 1, 1],
            [256, 1, 1],
        )
    }

    fn to_half<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        source: Part,
        target: Part,
        elements: usize,
    ) -> Result<(), MetalError> {
        run(
            batch,
            &self.pipelines.to_half,
            [source],
            [target],
            &[narrow(elements)?],
            [elements.div_ceil(256), 1, 1],
            [256, 1, 1],
        )
    }

    /// One residual attention block: `x_out = x + out(attention(norm(x)))`, for the encoder
    /// (bidirectional over `rows` positions) or the decoder's self attention.
    #[allow(clippy::too_many_arguments)]
    fn project_qkv<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        block: &str,
        attention: &str,
        normed: Part,
        rows: usize,
        key_target: Part,
        value_target: Part,
    ) -> Result<(), MetalError> {
        let s = self.dims.state;
        // A decode step's few rows: the three projections are one dispatch (each column the sum
        // the projection alone gives, see `ws_gemv_f16_qkv`).
        let names = ["query", "key", "value"].map(|name| format!("{block}.{attention}.{name}"));
        let planes = [
            self.plane(&format!("{}.weight", names[0]))?,
            self.plane(&format!("{}.weight", names[1]))?,
            self.plane(&format!("{}.weight", names[2]))?,
        ];
        if rows <= 8
            && s.is_multiple_of(128)
            && planes
                .iter()
                .all(|plane| plane.kind == PlaneKind::F16 && plane.offset.is_multiple_of(8))
        {
            let weights = [
                self.weight(&format!("{}.weight", names[0]))?,
                self.weight(&format!("{}.weight", names[1]))?,
                self.weight(&format!("{}.weight", names[2]))?,
            ];
            let query_bias = self.weight(&format!("{}.bias", names[0]))?;
            let value_bias = self.weight(&format!("{}.bias", names[2]))?;
            return run(
                batch,
                &self.pipelines.gemv_f16_qkv,
                [
                    normed, weights[0], weights[1], weights[2], query_bias, weights[1], value_bias,
                ],
                [whole(QUERY), key_target, value_target],
                &[narrow(rows)?, narrow(s)?, narrow(s)?, 1, 0, 1],
                [3 * s.div_ceil(4), 1, 1],
                [128, 1, 1],
            );
        }
        self.gemm(
            batch,
            normed,
            &format!("{block}.{attention}.query.weight"),
            Some(&format!("{block}.{attention}.query.bias")),
            false,
            None,
            whole(QUERY),
            rows,
            s,
            s,
        )?;
        self.gemm(
            batch,
            normed,
            &format!("{block}.{attention}.key.weight"),
            None,
            false,
            None,
            key_target,
            rows,
            s,
            s,
        )?;
        self.gemm(
            batch,
            normed,
            &format!("{block}.{attention}.value.weight"),
            Some(&format!("{block}.{attention}.value.bias")),
            false,
            None,
            value_target,
            rows,
            s,
            s,
        )
    }

    fn mlp<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        block: &str,
        from: Part,
        to: Part,
        rows: usize,
    ) -> Result<(), MetalError> {
        let s = self.dims.state;
        self.layer_norm(batch, from, &format!("{block}.mlp_ln"), whole(NORMED), rows)?;
        self.gemm(
            batch,
            whole(NORMED),
            &format!("{block}.mlp.0.weight"),
            Some(&format!("{block}.mlp.0.bias")),
            true,
            None,
            whole(HIDDEN),
            rows,
            4 * s,
            s,
        )?;
        self.gemm(
            batch,
            whole(HIDDEN),
            &format!("{block}.mlp.2.weight"),
            Some(&format!("{block}.mlp.2.bias")),
            false,
            Some(from),
            to,
            rows,
            s,
            4 * s,
        )
    }

    /// Whether the encoder can run its products and attention on the matrix units: the kernels
    /// exist, the widths are whole product chunks and every f16 plane it reads is 8-byte aligned.
    fn encoder_on_matrix_units(&self) -> bool {
        let d = self.dims;
        let planes = |names: &[String]| {
            names.iter().all(|name| {
                self.plane(name)
                    .is_ok_and(|plane| plane.offset.is_multiple_of(8))
            })
        };
        let mut names = vec!["encoder.conv2.weight".to_owned()];
        for layer in 0..d.audio_layers {
            let block = format!("encoder.blocks.{layer}");
            for weight in [
                "attn.query",
                "attn.key",
                "attn.value",
                "attn.out",
                "mlp.0",
                "mlp.2",
            ] {
                names.push(format!("{block}.{weight}.weight"));
            }
        }
        for layer in 0..d.text_layers {
            let block = format!("decoder.blocks.{layer}.cross_attn");
            names.push(format!("{block}.key.weight"));
            names.push(format!("{block}.value.weight"));
        }
        self.pipelines.matrix.is_some()
            && d.state.is_multiple_of(128)
            && (3 * d.state).is_multiple_of(128)
            && planes(&names)
    }

    /// `out = act(input . weight^T + bias) (+ residual)` on the matrix units: half input rows, the
    /// output float or half.
    #[allow(clippy::too_many_arguments)]
    fn gemm_h<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        input: Part,
        weight: &str,
        bias: Option<&str>,
        gelu: bool,
        residual: Option<Part>,
        (output, half_output): (Part, bool),
        rows: usize,
        columns: usize,
        depth: usize,
    ) -> Result<(), MetalError> {
        let matrix = self
            .pipelines
            .matrix
            .as_ref()
            .ok_or_else(|| invalid("the matrix-unit kernels are not compiled"))?;
        let weight = self.weight(weight)?;
        let bias_part = match bias {
            Some(name) => self.weight(name)?,
            None => weight,
        };
        let residual_part = residual.unwrap_or(weight);
        let flags = u32::from(bias.is_some())
            | (u32::from(gelu) << 1)
            | (u32::from(residual.is_some()) << 2);
        let (groups, threads) = matrix.kernels.product_grid(rows, columns);
        run(
            batch,
            if half_output {
                &matrix.gemm_h
            } else {
                &matrix.gemm_f32
            },
            [input, weight, bias_part, residual_part],
            [output],
            &[narrow(rows)?, narrow(columns)?, narrow(depth)?, flags],
            groups,
            threads,
        )
    }

    fn layer_norm_h<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        input: Part,
        prefix: &str,
        output: Part,
        rows: usize,
    ) -> Result<(), MetalError> {
        run(
            batch,
            &self.pipelines.layer_norm_h,
            [
                input,
                self.weight(&format!("{prefix}.weight"))?,
                self.weight(&format!("{prefix}.bias"))?,
            ],
            [output],
            &[narrow(self.dims.state)?, NORM_EPSILON.to_bits()],
            [rows, 1, 1],
            [256, 1, 1],
        )
    }

    /// The stem as im2col and products: conv2 always, conv1 too where its depth is whole chunks
    /// (else the direct kernel makes the channel-major rows conv2's im2col then reads).
    fn stem_on_matrix_units<'s>(&'s self, batch: &mut Pass<'s>) -> Result<(), MetalError> {
        let d = self.dims;
        let (s, rows) = (d.state, d.audio_context);
        let im2col = |batch: &mut Pass<'s>,
                      input: Part,
                      channels: usize,
                      lengths: (usize, usize),
                      stride: u32,
                      flags: u32|
         -> Result<(), MetalError> {
            run(
                batch,
                &self.pipelines.im2col,
                [input],
                [whole(HIDDEN_H)],
                &[
                    narrow(channels)?,
                    narrow(lengths.0)?,
                    narrow(lengths.1)?,
                    stride,
                    flags,
                ],
                [channels.div_ceil(32), lengths.1.div_ceil(8), 1],
                [32, 8, 1],
            )
        };
        let first_product = (3 * d.mel_bands).is_multiple_of(128)
            && self
                .plane("encoder.conv1.weight")
                .is_ok_and(|plane| plane.offset.is_multiple_of(8));
        if first_product {
            im2col(
                batch,
                whole(MEL),
                d.mel_bands,
                (SPEECH_WINDOW_FRAMES, SPEECH_WINDOW_FRAMES),
                1,
                0,
            )?;
            self.gemm_h(
                batch,
                whole(HIDDEN_H),
                "encoder.conv1.weight",
                Some("encoder.conv1.bias"),
                true,
                None,
                (whole(CONV), false),
                SPEECH_WINDOW_FRAMES,
                s,
                3 * d.mel_bands,
            )?;
        } else {
            run(
                batch,
                &self.pipelines.conv1d,
                [
                    whole(MEL),
                    self.weight("encoder.conv1.weight")?,
                    self.weight("encoder.conv1.bias")?,
                ],
                [whole(CONV)],
                &[
                    narrow(d.mel_bands)?,
                    narrow(s)?,
                    narrow(SPEECH_WINDOW_FRAMES)?,
                    narrow(SPEECH_WINDOW_FRAMES)?,
                    1,
                    0,
                ],
                [SPEECH_WINDOW_FRAMES.div_ceil(32), s.div_ceil(8), 1],
                [32, 8, 1],
            )?;
        }
        im2col(
            batch,
            whole(CONV),
            s,
            (SPEECH_WINDOW_FRAMES, rows),
            2,
            u32::from(first_product),
        )?;
        self.gemm_h(
            batch,
            whole(HIDDEN_H),
            "encoder.conv2.weight",
            Some("encoder.conv2.bias"),
            true,
            None,
            (whole(X), false),
            rows,
            s,
            3 * s,
        )
    }

    /// The encoder's blocks, the final norm and the cross keys and values, with half activations
    /// between the products and the attention on the matrix units.
    fn blocks_on_matrix_units<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        base: usize,
    ) -> Result<(), MetalError> {
        let d = self.dims;
        let (s, rows) = (d.state, d.audio_context);
        let matrix = self
            .pipelines
            .matrix
            .as_ref()
            .ok_or_else(|| invalid("the matrix-unit kernels are not compiled"))?;
        let scale = 1.0_f32 / (SPEECH_HEAD_WIDTH as f32).sqrt();
        let (attention_groups, attention_threads) = matrix.kernels.attention_grid(d.heads, rows);
        let (current, other) = (X, X_NEXT);
        for layer in 0..d.audio_layers {
            let block = format!("encoder.blocks.{layer}");
            self.layer_norm_h(
                batch,
                whole(current),
                &format!("{block}.attn_ln"),
                whole(NORMED_H),
                rows,
            )?;
            for (projection, bias, target) in [
                ("query", true, QUERY),
                ("key", false, KEY),
                ("value", true, VALUE),
            ] {
                self.gemm_h(
                    batch,
                    whole(NORMED_H),
                    &format!("{block}.attn.{projection}.weight"),
                    bias.then(|| format!("{block}.attn.{projection}.bias"))
                        .as_deref(),
                    false,
                    None,
                    (whole(target), false),
                    rows,
                    s,
                    s,
                )?;
            }
            run(
                batch,
                &matrix.attention,
                [whole(QUERY), whole(KEY), whole(VALUE)],
                [whole(CONTEXT_H)],
                &[
                    narrow(rows)?,
                    narrow(rows)?,
                    narrow(d.heads)?,
                    u32::MAX,
                    scale.to_bits(),
                ],
                attention_groups,
                attention_threads,
            )?;
            self.gemm_h(
                batch,
                whole(CONTEXT_H),
                &format!("{block}.attn.out.weight"),
                Some(&format!("{block}.attn.out.bias")),
                false,
                Some(whole(current)),
                (whole(other), false),
                rows,
                s,
                s,
            )?;
            self.layer_norm_h(
                batch,
                whole(other),
                &format!("{block}.mlp_ln"),
                whole(NORMED_H),
                rows,
            )?;
            self.gemm_h(
                batch,
                whole(NORMED_H),
                &format!("{block}.mlp.0.weight"),
                Some(&format!("{block}.mlp.0.bias")),
                true,
                None,
                (whole(HIDDEN_H), true),
                rows,
                4 * s,
                s,
            )?;
            self.gemm_h(
                batch,
                whole(HIDDEN_H),
                &format!("{block}.mlp.2.weight"),
                Some(&format!("{block}.mlp.2.bias")),
                false,
                Some(whole(other)),
                (whole(current), false),
                rows,
                s,
                4 * s,
            )?;
        }
        self.layer_norm_h(
            batch,
            whole(current),
            "encoder.ln_post",
            whole(NORMED_H),
            rows,
        )?;
        for layer in 0..d.text_layers {
            let block = format!("decoder.blocks.{layer}.cross_attn");
            self.gemm_h(
                batch,
                whole(NORMED_H),
                &format!("{block}.key.weight"),
                None,
                false,
                None,
                (whole(cross_key(base, layer)), true),
                rows,
                s,
                s,
            )?;
            self.gemm_h(
                batch,
                whole(NORMED_H),
                &format!("{block}.value.weight"),
                Some(&format!("{block}.value.bias")),
                false,
                None,
                (whole(cross_value(base, layer)), true),
                rows,
                s,
                s,
            )?;
        }
        Ok(())
    }

    /// The encoder over the window in the mel buffer, then the cross keys and values of every
    /// decoder layer.
    fn encoder_pass<'s>(&'s self, batch: &mut Pass<'s>, seat: usize) -> Result<(), MetalError> {
        let d = self.dims;
        let base = batch.base(seat)?;
        let s = d.state;
        let rows = d.audio_context;
        let convolution = |batch: &mut Pass<'s>,
                           input: Part,
                           name: &str,
                           output: Part,
                           channels: (usize, usize),
                           lengths: (usize, usize),
                           stride: u32,
                           flags: u32|
         -> Result<(), MetalError> {
            run(
                batch,
                &self.pipelines.conv1d,
                [
                    input,
                    self.weight(&format!("{name}.weight"))?,
                    self.weight(&format!("{name}.bias"))?,
                ],
                [output],
                &[
                    narrow(channels.0)?,
                    narrow(channels.1)?,
                    narrow(lengths.0)?,
                    narrow(lengths.1)?,
                    stride,
                    flags,
                ],
                [lengths.1.div_ceil(32), channels.1.div_ceil(8), 1],
                [32, 8, 1],
            )
        };
        let fast = self.encoder_on_matrix_units();
        if fast {
            self.stem_on_matrix_units(batch)?;
        } else {
            convolution(
                batch,
                whole(MEL),
                "encoder.conv1",
                whole(CONV),
                (d.mel_bands, s),
                (SPEECH_WINDOW_FRAMES, SPEECH_WINDOW_FRAMES),
                1,
                0,
            )?;
            convolution(
                batch,
                whole(CONV),
                "encoder.conv2",
                whole(X),
                (s, s),
                (SPEECH_WINDOW_FRAMES, rows),
                2,
                1,
            )?;
        }
        self.add(
            batch,
            self.weight("encoder.positional_embedding")?,
            whole(X),
            rows * s,
        )?;
        if fast {
            return self.blocks_on_matrix_units(batch, base);
        }
        let (mut current, mut other) = (X, X_NEXT);
        for layer in 0..d.audio_layers {
            let block = format!("encoder.blocks.{layer}");
            self.layer_norm(
                batch,
                whole(current),
                &format!("{block}.attn_ln"),
                whole(NORMED),
                rows,
            )?;
            self.project_qkv(
                batch,
                &block,
                "attn",
                whole(NORMED),
                rows,
                whole(KEY),
                whole(VALUE),
            )?;
            self.attention(
                batch,
                false,
                whole(QUERY),
                whole(KEY),
                whole(VALUE),
                whole(CONTEXT),
                rows,
                rows,
                None,
            )?;
            self.gemm(
                batch,
                whole(CONTEXT),
                &format!("{block}.attn.out.weight"),
                Some(&format!("{block}.attn.out.bias")),
                false,
                Some(whole(current)),
                whole(other),
                rows,
                s,
                s,
            )?;
            self.mlp(batch, &block, whole(other), whole(current), rows)?;
        }
        let _ = &mut other;
        self.layer_norm(
            batch,
            whole(current),
            "encoder.ln_post",
            whole(ENCODED),
            rows,
        )?;
        for layer in 0..d.text_layers {
            let block = format!("decoder.blocks.{layer}.cross_attn");
            self.gemm(
                batch,
                whole(ENCODED),
                &format!("{block}.key.weight"),
                None,
                false,
                None,
                whole(KEY),
                rows,
                s,
                s,
            )?;
            self.to_half(batch, whole(KEY), whole(cross_key(base, layer)), rows * s)?;
            self.gemm(
                batch,
                whole(ENCODED),
                &format!("{block}.value.weight"),
                Some(&format!("{block}.value.bias")),
                false,
                None,
                whole(VALUE),
                rows,
                s,
                s,
            )?;
            self.to_half(
                batch,
                whole(VALUE),
                whole(cross_value(base, layer)),
                rows * s,
            )?;
        }
        let _ = &mut current;
        Ok(())
    }

    /// The decoder over `count` tokens already in the token buffer, at positions `first..`, then the
    /// logits of each of `rows` (indices into the tokens).
    fn decoder_pass<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        seat: usize,
        first: usize,
        count: usize,
        rows: &[usize],
    ) -> Result<(), MetalError> {
        let d = self.dims;
        let base = batch.base(seat)?;
        let s = d.state;
        run(
            batch,
            &self.pipelines.embed,
            [
                self.weight("decoder.token_embedding.weight")?,
                self.weight("decoder.positional_embedding")?,
                whole(TOKENS),
            ],
            [whole(X)],
            &[narrow(s)?, narrow(first)?, narrow(d.vocabulary)?],
            [count, 1, 1],
            [256, 1, 1],
        )?;
        let (mut current, mut other) = (X, X_NEXT);
        for layer in 0..d.text_layers {
            let block = format!("decoder.blocks.{layer}");
            self.layer_norm(
                batch,
                whole(current),
                &format!("{block}.attn_ln"),
                whole(NORMED),
                count,
            )?;
            self.project_qkv(
                batch,
                &block,
                "attn",
                whole(NORMED),
                count,
                whole(KEY),
                whole(VALUE),
            )?;
            let at = Part {
                slot: 0,
                offset: first * s * 2,
                length: count * s * 2,
            };
            self.to_half_pair(
                batch,
                [whole(KEY), whole(VALUE)],
                [
                    Part {
                        slot: self_key(base, layer),
                        ..at
                    },
                    Part {
                        slot: self_value(base, layer),
                        ..at
                    },
                ],
                count * s,
            )?;
            self.attention(
                batch,
                true,
                whole(QUERY),
                whole(self_key(base, layer)),
                whole(self_value(base, layer)),
                whole(CONTEXT),
                count,
                first + count,
                Some(first),
            )?;
            self.gemm(
                batch,
                whole(CONTEXT),
                &format!("{block}.attn.out.weight"),
                Some(&format!("{block}.attn.out.bias")),
                false,
                Some(whole(current)),
                whole(other),
                count,
                s,
                s,
            )?;
            self.layer_norm(
                batch,
                whole(other),
                &format!("{block}.cross_attn_ln"),
                whole(NORMED),
                count,
            )?;
            self.gemm(
                batch,
                whole(NORMED),
                &format!("{block}.cross_attn.query.weight"),
                Some(&format!("{block}.cross_attn.query.bias")),
                false,
                None,
                whole(QUERY),
                count,
                s,
                s,
            )?;
            self.attention(
                batch,
                true,
                whole(QUERY),
                whole(cross_key(base, layer)),
                whole(cross_value(base, layer)),
                whole(CONTEXT),
                count,
                d.audio_context,
                None,
            )?;
            self.gemm(
                batch,
                whole(CONTEXT),
                &format!("{block}.cross_attn.out.weight"),
                Some(&format!("{block}.cross_attn.out.bias")),
                false,
                Some(whole(other)),
                whole(current),
                count,
                s,
                s,
            )?;
            self.mlp(batch, &block, whole(current), whole(other), count)?;
            std::mem::swap(&mut current, &mut other);
        }
        self.layer_norm(batch, whole(current), "decoder.ln", whole(NORMED), count)?;
        for (slot, row) in rows.iter().enumerate() {
            self.gemm(
                batch,
                Part {
                    slot: NORMED,
                    offset: row * s * 4,
                    length: s * 4,
                },
                "decoder.token_embedding.weight",
                None,
                false,
                None,
                Part {
                    slot: LOGITS,
                    offset: slot * d.vocabulary * 4,
                    length: d.vocabulary * 4,
                },
                1,
                d.vocabulary,
                s,
            )?;
        }
        Ok(())
    }

    /// **One decode step for each of several seats in one pass** (`steps`: seat, position, token;
    /// at most [`BATCH_SEATS`], distinct seats). The projections, norms and the logits product take
    /// the steps as rows of one product (`ws_gemv_f16` sums every row on its own, in the same order
    /// whatever the row count, so each row is the row that step alone gives); the cache writes and
    /// the two attentions are one dispatch a seat, since each seat's cache is its own buffer.
    fn decoder_pass_batch<'s>(
        &'s self,
        batch: &mut Pass<'s>,
        steps: &[(usize, usize, u32)],
    ) -> Result<(), MetalError> {
        let d = self.dims;
        let s = d.state;
        let count = steps.len();
        for (row, &(_, first, _)) in steps.iter().enumerate() {
            run(
                batch,
                &self.pipelines.embed,
                [
                    self.weight("decoder.token_embedding.weight")?,
                    self.weight("decoder.positional_embedding")?,
                    Part {
                        slot: TOKENS,
                        offset: row * 4,
                        length: 4,
                    },
                ],
                [Part {
                    slot: X,
                    offset: row * s * 4,
                    length: s * 4,
                }],
                &[narrow(s)?, narrow(first)?, narrow(d.vocabulary)?],
                [1, 1, 1],
                [256, 1, 1],
            )?;
        }
        let row_of = |slot: usize, row: usize| Part {
            slot,
            offset: row * s * 4,
            length: s * 4,
        };
        let (mut current, mut other) = (X, X_NEXT);
        for layer in 0..d.text_layers {
            let block = format!("decoder.blocks.{layer}");
            self.layer_norm(
                batch,
                whole(current),
                &format!("{block}.attn_ln"),
                whole(NORMED),
                count,
            )?;
            self.project_qkv(
                batch,
                &block,
                "attn",
                whole(NORMED),
                count,
                whole(KEY),
                whole(VALUE),
            )?;
            for (row, &(seat, first, _)) in steps.iter().enumerate() {
                let base = batch.base(seat)?;
                let at = |slot: usize| Part {
                    slot,
                    offset: first * s * 2,
                    length: s * 2,
                };
                self.to_half_pair(
                    batch,
                    [row_of(KEY, row), row_of(VALUE, row)],
                    [at(self_key(base, layer)), at(self_value(base, layer))],
                    s,
                )?;
                self.attention(
                    batch,
                    true,
                    row_of(QUERY, row),
                    whole(self_key(base, layer)),
                    whole(self_value(base, layer)),
                    row_of(CONTEXT, row),
                    1,
                    first + 1,
                    Some(first),
                )?;
            }
            self.gemm(
                batch,
                whole(CONTEXT),
                &format!("{block}.attn.out.weight"),
                Some(&format!("{block}.attn.out.bias")),
                false,
                Some(whole(current)),
                whole(other),
                count,
                s,
                s,
            )?;
            self.layer_norm(
                batch,
                whole(other),
                &format!("{block}.cross_attn_ln"),
                whole(NORMED),
                count,
            )?;
            self.gemm(
                batch,
                whole(NORMED),
                &format!("{block}.cross_attn.query.weight"),
                Some(&format!("{block}.cross_attn.query.bias")),
                false,
                None,
                whole(QUERY),
                count,
                s,
                s,
            )?;
            for (row, &(seat, _, _)) in steps.iter().enumerate() {
                let base = batch.base(seat)?;
                self.attention(
                    batch,
                    true,
                    row_of(QUERY, row),
                    whole(cross_key(base, layer)),
                    whole(cross_value(base, layer)),
                    row_of(CONTEXT, row),
                    1,
                    d.audio_context,
                    None,
                )?;
            }
            self.gemm(
                batch,
                whole(CONTEXT),
                &format!("{block}.cross_attn.out.weight"),
                Some(&format!("{block}.cross_attn.out.bias")),
                false,
                Some(whole(other)),
                whole(current),
                count,
                s,
                s,
            )?;
            self.mlp(batch, &block, whole(current), whole(other), count)?;
            std::mem::swap(&mut current, &mut other);
        }
        self.layer_norm(batch, whole(current), "decoder.ln", whole(NORMED), count)?;
        self.gemm(
            batch,
            whole(NORMED),
            "decoder.token_embedding.weight",
            None,
            false,
            None,
            whole(LOGITS),
            count,
            d.vocabulary,
            s,
        )
    }
}

impl WhisperEngine {
    /// The encoder's output after its final norm, read back to the host: the half rows the
    /// half-activation encoder leaves, or the scalar encoder's f32 rows.
    #[cfg(test)]
    pub(crate) fn encoded_for_test(&self, _device: &MetalDevice) -> Result<Vec<f32>, MetalError> {
        if self.model.encoder_on_matrix_units() {
            let bytes = self
                .set
                .get(NORMED_H)
                .ok_or_else(|| invalid("no encoded buffer"))?
                .as_bytes();
            return Ok(bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| tenta_quant::fp16_to_f32(u16::from_le_bytes(*b)))
                .collect());
        }
        let bytes = self
            .set
            .get(ENCODED)
            .ok_or_else(|| invalid("no encoded buffer"))?
            .as_bytes();
        Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// **Runs the encoder on one window** of `mel_bands x 3000` log-mel values (bin-major) and
    /// keeps its cross keys and values for every decoder layer. The decoder's positions restart.
    pub(crate) fn encode(
        &mut self,
        device: &MetalDevice,
        arena: Option<&MetalBuffer>,
        seat: usize,
        mel: &[f32],
    ) -> Result<(), MetalError> {
        let d = self.model.dims;
        if mel.len() != d.mel_bands * SPEECH_WINDOW_FRAMES {
            return Err(invalid("a window is not mel_bands x 3000 values"));
        }
        let bytes: Vec<u8> = mel.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.set
            .get_mut(MEL)
            .ok_or_else(|| invalid("no mel buffer"))?
            .write(&bytes)?;
        if seat >= self.seats.len() {
            return Err(invalid("a seat the engine was not cut for"));
        }
        self.seats[seat] = SpeechSeat::default();
        let bases = self.lend(device, &[seat])?;
        let ran = (|| {
            let model = &self.model;
            let mut pass = Pass {
                batch: device.batch(&mut self.set)?,
                arena,
                bases: bases.clone(),
            };
            model.encoder_pass(&mut pass, seat)?;
            pass.batch.finish()?;
            Ok(())
        })();
        self.give_back(&bases);
        ran?;
        self.seats[seat].encoded = true;
        Ok(())
    }

    /// **Feeds `tokens` at the next positions** and answers the logits row of each index in `rows`.
    pub(crate) fn decode(
        &mut self,
        device: &MetalDevice,
        arena: Option<&MetalBuffer>,
        seat: usize,
        tokens: &[u32],
        rows: &[usize],
    ) -> Result<Vec<Vec<f32>>, MetalError> {
        let d = self.model.dims;
        let held = *self
            .seats
            .get(seat)
            .ok_or_else(|| invalid("a seat the engine was not cut for"))?;
        if !held.encoded {
            return Err(invalid("the seat holds no cross region"));
        }
        if tokens.is_empty()
            || held.positions + tokens.len() > d.text_context
            || rows.len() > MAX_ROWS
            || rows.iter().any(|row| *row >= tokens.len())
            || tokens.iter().any(|token| *token as usize >= d.vocabulary)
        {
            return Err(invalid(
                "a decode outside the context, the vocabulary or the row bound",
            ));
        }
        let bytes: Vec<u8> = tokens.iter().flat_map(|t| t.to_le_bytes()).collect();
        self.set
            .get_mut(TOKENS)
            .ok_or_else(|| invalid("no token buffer"))?
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or_else(|| invalid("tokens past the buffer"))?
            .copy_from_slice(&bytes);
        let bases = self.lend(device, &[seat])?;
        let ran = (|| {
            let model = &self.model;
            let mut pass = Pass {
                batch: device.batch(&mut self.set)?,
                arena,
                bases: bases.clone(),
            };
            model.decoder_pass(&mut pass, seat, held.positions, tokens.len(), rows)?;
            pass.batch.finish()?;
            Ok(())
        })();
        self.give_back(&bases);
        ran?;
        self.seats[seat].positions += tokens.len();
        let logits = self
            .set
            .get(LOGITS)
            .ok_or_else(|| invalid("no logits buffer"))?
            .as_bytes();
        let width = d.vocabulary * 4;
        Ok((0..rows.len())
            .map(|slot| {
                logits
                    .get(slot * width..(slot + 1) * width)
                    .unwrap_or_default()
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|b| f32::from_le_bytes(*b))
                    .collect()
            })
            .collect())
    }
}

// ---- seat words (groups 15, 16 and 32) -------------------------------------------------------

use crate::refusal::{AppleRefusal, AppleResult};

impl WhisperEngine {
    /// **One seat's figures and its pool's** (groups 15 and 16): a seat that rewinds, its cache the
    /// self cache plus the cross region it holds room for.
    pub(crate) fn seat_figures(&self, seat: usize) -> AppleResult<crate::placement::SeatFigures> {
        self.pool.admit(seat)?;
        Ok(crate::placement::SeatFigures {
            held_positions: self.pool.held(seat) as u64,
            held_blocks: self.pool.held_blocks(seat) as u64,
            pool_blocks: self.pool.pool_blocks() as u64,
            free_blocks: self.pool.free_blocks() as u64,
            // under the pool's budget the records it charges; otherwise the buffers that exist
            cache_bytes: match self.pool.budget_records() {
                Some(records) => records,
                None => {
                    (self.seat_sets.iter().filter(|own| own.is_some()).count()
                        * (self.cross_bytes() + self.self_bytes())) as u64
                }
            },
            occupancy: self.pool.occupancy(seat),
            rewinds: true,
        })
    }

    /// **What a seat holds for a cross region** (ABI 31 group 32): one window of the model's mel
    /// bins, the cross positions it leaves and the bytes of every decoder layer's keys and values.
    pub(crate) fn cross_region(&self) -> tenta_device::plugin::repr::CrossRegionRepr {
        tenta_device::plugin::repr::CrossRegionRepr {
            struct_size: std::mem::size_of::<tenta_device::plugin::repr::CrossRegionRepr>(),
            needs_cross: 1,
            bins: self.model.dims.mel_bands as u32,
            frames: SPEECH_WINDOW_FRAMES as u32,
            cross_positions: self.model.dims.audio_context as u32,
            bytes: self.cross_bytes() as u64,
            flags: 0,
            row_width: 0,
        }
    }

    /// **Runs `tokens` at positions `first..` of `seat`** and answers the logits of the last one.
    /// Every refusal is decided before the seat moves: a seat that holds no cross region, a position
    /// past what it holds, an empty step, a step past the decoder's context.
    pub(crate) fn step_from(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        first: usize,
        tokens: &[u32],
    ) -> AppleResult<Vec<f32>> {
        self.pool.admit(seat)?;
        if !self.has_cross(seat) {
            return Err(AppleRefusal::NotComputed(
                "the seat holds no cross region: encode a feature window first".to_owned(),
            ));
        }
        let held = self.pool.held(seat);
        let capacity = self.model.dims.text_context;
        if first > held {
            return Err(AppleRefusal::NotComputed(format!(
                "a step from position {first} of a seat that holds {held}: the positions between \
                 were never written"
            )));
        }
        if tokens.is_empty() || first + tokens.len() > capacity {
            return Err(AppleRefusal::NotComputed(format!(
                "{} tokens from position {first} do not fit a seat of {capacity} positions",
                tokens.len()
            )));
        }
        self.pool.map_through(seat, first + tokens.len())?;
        self.pool.set_held(seat, first);
        self.truncate(seat, first);
        let rows = self
            .decode(device, Some(arena), seat, tokens, &[tokens.len() - 1])
            .inspect_err(|_| self.pool.set_held(seat, first))?;
        self.pool.set_held(seat, first + tokens.len());
        Ok(rows.into_iter().next().unwrap_or_default())
    }

    /// **A decode step for each of several seats**: `(seat, position, token)` per step, the logits
    /// rows one after the other. Distinct seats go through the decoder in passes of at most
    /// [`BATCH_SEATS`], each seat's row the row its step alone gives; a seat that appears twice makes
    /// the steps run one after another.
    pub(crate) fn step_batch(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        steps: &[(usize, usize, u32)],
    ) -> AppleResult<Vec<f32>> {
        let distinct = steps
            .iter()
            .enumerate()
            .all(|(index, step)| steps[..index].iter().all(|other| other.0 != step.0));
        let mut rows = Vec::with_capacity(steps.len() * self.model.dims.vocabulary);
        if !distinct {
            for &(seat, first, token) in steps {
                rows.extend(self.step_from(device, arena, seat, first, &[token])?);
            }
            return Ok(rows);
        }
        for group in steps.chunks(BATCH_SEATS) {
            if let [(seat, first, token)] = *group {
                rows.extend(self.step_from(device, arena, seat, first, &[token])?);
                continue;
            }
            let capacity = self.model.dims.text_context;
            for &(seat, first, _) in group {
                self.pool.admit(seat)?;
                if !self.has_cross(seat) {
                    return Err(AppleRefusal::NotComputed(
                        "the seat holds no cross region: encode a feature window first".to_owned(),
                    ));
                }
                let held = self.pool.held(seat);
                if first > held || first + 1 > capacity {
                    return Err(AppleRefusal::NotComputed(format!(
                        "a step from position {first} of a seat that holds {held} of {capacity}"
                    )));
                }
            }
            if group
                .iter()
                .any(|step| step.2 as usize >= self.model.dims.vocabulary)
            {
                return Err(AppleRefusal::NotComputed(
                    "a token outside the vocabulary".to_owned(),
                ));
            }
            let before: Vec<usize> = group.iter().map(|step| self.pool.held(step.0)).collect();
            for &(seat, first, _) in group {
                self.pool.map_through(seat, first + 1)?;
                self.pool.set_held(seat, first);
                self.truncate(seat, first);
            }
            let outcome = self.decode_batch(device, arena, group);
            match outcome {
                Ok(answers) => {
                    for &(seat, first, _) in group {
                        self.pool.set_held(seat, first + 1);
                    }
                    rows.extend(answers);
                }
                Err(error) => {
                    for (step, held) in group.iter().zip(before) {
                        self.pool.set_held(step.0, held.min(step.1));
                    }
                    return Err(error.into());
                }
            }
        }
        Ok(rows)
    }

    /// One batched pass over distinct seats; the logits rows in step order.
    fn decode_batch(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        group: &[(usize, usize, u32)],
    ) -> Result<Vec<f32>, MetalError> {
        let d = self.model.dims;
        let bytes: Vec<u8> = group.iter().flat_map(|s| s.2.to_le_bytes()).collect();
        self.set
            .get_mut(TOKENS)
            .ok_or_else(|| invalid("no token buffer"))?
            .as_bytes_mut()
            .get_mut(..bytes.len())
            .ok_or_else(|| invalid("tokens past the buffer"))?
            .copy_from_slice(&bytes);
        let seats: Vec<usize> = group.iter().map(|step| step.0).collect();
        let bases = self.lend(device, &seats)?;
        let ran = (|| {
            let model = &self.model;
            let mut pass = Pass {
                batch: device.batch(&mut self.set)?,
                arena: Some(arena),
                bases: bases.clone(),
            };
            model.decoder_pass_batch(&mut pass, group)?;
            pass.batch.finish()?;
            Ok(())
        })();
        self.give_back(&bases);
        ran?;
        for &(seat, _, _) in group {
            self.seats[seat].positions += 1;
        }
        let logits = self
            .set
            .get(LOGITS)
            .ok_or_else(|| invalid("no logits buffer"))?
            .as_bytes();
        Ok(logits
            .get(..group.len() * d.vocabulary * 4)
            .unwrap_or_default()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes(*b))
            .collect())
    }

    /// **Runs the encoder on `mel` into `seat`'s cross region.** Refused, before anything runs, for
    /// a seat holding a cross region or positions (`BUSY`), and for a window that is not the
    /// model's shape.
    pub(crate) fn encode_features(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        seat: usize,
        bins: usize,
        frames: usize,
        mel: &[f32],
    ) -> AppleResult<usize> {
        self.pool.admit(seat)?;
        if self.has_cross(seat) || self.pool.held(seat) != 0 {
            return Err(AppleRefusal::StillHeld(
                crate::refusal::AppleHandleKind::Model,
            ));
        }
        if bins != self.model.dims.mel_bands || frames != SPEECH_WINDOW_FRAMES {
            return Err(AppleRefusal::NotComputed(format!(
                "a window of {bins} bins x {frames} frames, and this model takes {} x \
                 {SPEECH_WINDOW_FRAMES}",
                self.model.dims.mel_bands
            )));
        }
        // **A seat is charged at the window that makes its buffers** (`OneBudget(P)`): the window is
        // the first thing its buffers are made for. The device's room is asked first, before the record
        // is charged (the room counts what the ledger backs, so a record charged first was counted
        // twice): buffers past what the device can give are refused before anything is taken, the budget
        // shrinking (plan 3.5); a budget that cannot give is a shortfall the host resolves. Both are
        // `BUSY`, with nothing taken.
        self.pool.recover(|| crate::seats::device_can_give(device));
        let free = || crate::seats::device_can_give(device);
        let record = self.seat_record_bytes();
        let fresh = self.seat_sets.get(seat).is_some_and(Option::is_none);
        if fresh
            && !self.charged.get(seat).copied().unwrap_or(false)
            && let Some(can_give) = self.pool.past_device(record, free)
        {
            return Err(self.pool.refuse_map(record, can_give));
        }
        if !self.charge(seat) {
            return Err(self.no_room());
        }
        self.pool.mark_live(seat);
        let encoded = self
            .encode(device, Some(arena), seat, mel)
            .map_err(AppleRefusal::from);
        if encoded.is_err() && fresh && self.seat_sets.get(seat).is_some_and(Option::is_none) {
            // **the buffers its record was charged for could not be made**: the record goes back,
            // and a map the device refused shrinks the budget (plan 3.5)
            self.release_seat_buffers(seat)?;
            return self.pool.backed(record, free, encoded.map(|()| 0));
        }
        encoded?;
        Ok(self.model.dims.audio_context)
    }
}
