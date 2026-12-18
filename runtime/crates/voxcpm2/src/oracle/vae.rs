// =============================================================================
// File: vae.rs
// Description: The oracle's AudioVAE: the causal decoder streamed a patch at a time over its left contexts (upstream's StreamingVAEDecoder), and the causal encoder of a whole reference recording to latent patches.
// Example: let samples = decoder.decode(&weights, &latents, frames);
// =============================================================================

//! Activations are frame-major (`frame × channels`). A causal convolution of kernel `k` and dilation `d` reads
//! `(k - 1) d` frames before its chunk, zeros before the first; a transposed convolution of kernel `2s` and
//! stride `s` reads one frame before, and its output `t` of a chunk is `b + Σ_i x[t / s]·w[i, ·, t % s] +
//! x[t / s - 1]·w[i, ·, t % s + s]` (`x[-1]` the kept frame), upstream's full output cut by `s` at each end.
//! A dense convolution runs as the threaded product over its gathered taps, a per-channel one directly.

use super::math::{linear_new, snake};
use crate::shape::VoxShape;
use crate::weights::{GgufTensors, WeightMatrix};
use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::stream_state::{DILATIONS, KERNEL};

/// A per-channel causal convolution (kernel 7).
struct Depthwise {
    channels: usize,
    dilation: usize,
    /// `channel × kernel`.
    weight: Vec<f32>,
    bias: Vec<f32>,
}

impl Depthwise {
    fn load(
        file: &mut GgufTensors,
        stem: &str,
        channels: usize,
        dilation: usize,
    ) -> Result<Self, TtsRefusal> {
        Ok(Self {
            channels,
            dilation,
            weight: file.weight_normed(stem, [channels, 1, KERNEL], false)?,
            bias: file.counted(&format!("{stem}.bias"), channels)?,
        })
    }

    const fn context(&self) -> usize {
        (KERNEL - 1) * self.dilation
    }

    /// Runs over `x` (`frames × channels`) behind `context` (`(k-1)d × channels`), which it then advances.
    fn run(&self, x: &[f32], context: &mut Vec<f32>) -> Vec<f32> {
        let channels = self.channels;
        let mut ext = std::mem::take(context);
        ext.extend_from_slice(x);
        let frames = x.len() / channels.max(1);
        let mut out = vec![0.0f32; x.len()];
        for (t, row) in out.chunks_exact_mut(channels).enumerate() {
            for (c, slot) in row.iter_mut().enumerate() {
                let mut sum = 0.0f32;
                for tap in 0..KERNEL {
                    let w = self.weight.get(c * KERNEL + tap).copied().unwrap_or(0.0);
                    let at = (t + tap * self.dilation) * channels + c;
                    sum += w * ext.get(at).copied().unwrap_or(0.0);
                }
                *slot = sum + self.bias.get(c).copied().unwrap_or(0.0);
            }
        }
        let keep = self.context() * channels;
        *context = ext.split_off(ext.len().saturating_sub(keep));
        let _ = frames;
        out
    }
}

/// A dense causal convolution (`out × in × kernel`, stride `stride`), as a product over gathered taps.
struct Dense {
    inputs: usize,
    kernel: usize,
    stride: usize,
    /// `out × (in · kernel)`, a row's taps input-major as PyTorch keeps them.
    weight: WeightMatrix,
    bias: Vec<f32>,
}

impl Dense {
    fn load(
        file: &mut GgufTensors,
        stem: &str,
        outputs: usize,
        inputs: usize,
        kernel: usize,
        stride: usize,
    ) -> Result<Self, TtsRefusal> {
        let weight = file.weight_normed(stem, [outputs, inputs, kernel], false)?;
        Ok(Self {
            inputs,
            kernel,
            stride,
            weight: WeightMatrix::of_f32(outputs, inputs * kernel, weight),
            bias: file.counted(&format!("{stem}.bias"), outputs)?,
        })
    }

    /// Runs over `ext` (`frames × in`, its left context included), a frame every `stride` from the first.
    fn run(&self, ext: &[f32]) -> Vec<f32> {
        let inputs = self.inputs;
        let frames = ext.len() / inputs.max(1);
        let outputs = (frames.saturating_sub(self.kernel)) / self.stride.max(1) + 1;
        let width = inputs * self.kernel;
        let mut gathered = vec![0.0f32; outputs * width];
        for (t, row) in gathered.chunks_exact_mut(width).enumerate() {
            for (i, taps) in row.chunks_exact_mut(self.kernel).enumerate() {
                for (tap, slot) in taps.iter_mut().enumerate() {
                    let at = (t * self.stride + tap) * inputs + i;
                    *slot = ext.get(at).copied().unwrap_or(0.0);
                }
            }
        }
        linear_new(&gathered, outputs, &self.weight, Some(&self.bias))
    }
}

/// A dense convolution of kernel 1.
struct Pointwise {
    weight: WeightMatrix,
    bias: Vec<f32>,
}

impl Pointwise {
    fn load(
        file: &mut GgufTensors,
        stem: &str,
        outputs: usize,
        inputs: usize,
    ) -> Result<Self, TtsRefusal> {
        let weight = file.weight_normed(stem, [outputs, inputs, 1], false)?;
        Ok(Self {
            weight: WeightMatrix::of_f32(outputs, inputs, weight),
            bias: file.counted(&format!("{stem}.bias"), outputs)?,
        })
    }

    fn run(&self, x: &[f32]) -> Vec<f32> {
        let frames = x.len() / self.weight.cols.max(1);
        linear_new(x, frames, &self.weight, Some(&self.bias))
    }
}

/// A Snake's per-channel `alpha`, applied in place.
fn snake_all(x: &mut [f32], alpha: &[f32]) {
    for row in x.chunks_exact_mut(alpha.len().max(1)) {
        for (value, a) in row.iter_mut().zip(alpha) {
            *value = snake(*value, *a);
        }
    }
}

/// A residual unit: `x + pointwise(snake(depthwise(snake(x))))`.
struct Residual {
    alpha_in: Vec<f32>,
    conv: Depthwise,
    alpha_mid: Vec<f32>,
    mix: Pointwise,
}

impl Residual {
    fn load(
        file: &mut GgufTensors,
        stem: &str,
        channels: usize,
        dilation: usize,
    ) -> Result<Self, TtsRefusal> {
        Ok(Self {
            alpha_in: file.counted(&format!("{stem}.0.alpha"), channels)?,
            conv: Depthwise::load(file, &format!("{stem}.1"), channels, dilation)?,
            alpha_mid: file.counted(&format!("{stem}.2.alpha"), channels)?,
            mix: Pointwise::load(file, &format!("{stem}.3"), channels, channels)?,
        })
    }

    fn run(&self, x: &mut [f32], context: &mut Vec<f32>) {
        let mut y = x.to_vec();
        snake_all(&mut y, &self.alpha_in);
        let mut y = self.conv.run(&y, context);
        snake_all(&mut y, &self.alpha_mid);
        let y = self.mix.run(&y);
        for (value, add) in x.iter_mut().zip(&y) {
            *value += add;
        }
    }
}

/// A decoder block: the sample-rate condition, Snake, the transposed convolution, three residual units.
struct UpBlock {
    inputs: usize,
    outputs: usize,
    stride: usize,
    scale: Vec<f32>,
    shift: Vec<f32>,
    alpha: Vec<f32>,
    /// One `out × in` matrix a tap, `2s` taps.
    taps: Vec<WeightMatrix>,
    bias: Vec<f32>,
    units: Vec<Residual>,
}

impl UpBlock {
    fn run(&self, x: &[f32], contexts: &mut [Vec<f32>]) -> Vec<f32> {
        let mut y = x.to_vec();
        for row in y.chunks_exact_mut(self.inputs.max(1)) {
            for ((value, scale), shift) in row.iter_mut().zip(&self.scale).zip(&self.shift) {
                *value = *value * scale + shift;
            }
        }
        snake_all(&mut y, &self.alpha);
        let frames = y.len() / self.inputs.max(1);
        let Some((upsample, units)) = contexts.split_first_mut() else {
            return Vec::new();
        };
        // the frame before each frame: the kept one, then the chunk's own
        let mut previous = std::mem::take(upsample);
        previous.extend_from_slice(
            y.get(..y.len().saturating_sub(self.inputs))
                .unwrap_or_default(),
        );
        *upsample = y
            .get(y.len().saturating_sub(self.inputs)..)
            .unwrap_or_default()
            .to_vec();
        let s = self.stride;
        let mut out = vec![0.0f32; frames * s * self.outputs];
        for phase in 0..s {
            let (Some(near), Some(far)) = (self.taps.get(phase), self.taps.get(phase + s)) else {
                continue;
            };
            let current = linear_new(&y, frames, near, None);
            let before = linear_new(&previous, frames, far, None);
            for frame in 0..frames {
                let t = frame * s + phase;
                let row = out
                    .get_mut(t * self.outputs..(t + 1) * self.outputs)
                    .unwrap_or_default();
                let a = current
                    .get(frame * self.outputs..(frame + 1) * self.outputs)
                    .unwrap_or_default();
                let b = before
                    .get(frame * self.outputs..(frame + 1) * self.outputs)
                    .unwrap_or_default();
                for (((slot, a), b), bias) in row.iter_mut().zip(a).zip(b).zip(&self.bias) {
                    *slot = (a + b) + bias;
                }
            }
        }
        for (unit, context) in self.units.iter().zip(units.iter_mut()) {
            unit.run(&mut out, context);
        }
        out
    }
}

/// **The decoder's weights.**
pub struct VaeDecoder {
    latent: usize,
    first: Depthwise,
    widen: Pointwise,
    blocks: Vec<UpBlock>,
    last_alpha: Vec<f32>,
    last: Dense,
    last_channels: usize,
}

/// **A seat's decoder state**: every causal convolution's left context, in the decoder's order.
#[derive(Clone, Debug)]
pub struct VaeDecoderState {
    contexts: Vec<Vec<f32>>,
}

impl VaeDecoder {
    /// Reads the decoder's weights (`vae.dec.*`), folding weight norm.
    ///
    /// # Errors
    ///
    /// A tensor absent or of another count.
    pub fn load(file: &mut GgufTensors, shape: &VoxShape) -> Result<Self, TtsRefusal> {
        let latent = shape.vae.latent_dim;
        let width = shape.vae.decoder_dim;
        let bucket = shape.sr_bucket();
        let buckets = shape.sr_boundaries.len() + 1;
        let first = Depthwise::load(file, "vae.dec.layer.0", latent, 1)?;
        let widen = Pointwise::load(file, "vae.dec.layer.1", width, latent)?;
        let mut blocks = Vec::new();
        let mut inputs = width;
        for (index, stride) in shape.vae.decoder_rates.iter().copied().enumerate() {
            let layer = index + 2;
            let outputs = inputs / 2;
            let stem = format!("vae.dec.layer.{layer}.block");
            let embed = |file: &mut GgufTensors, part: &str| -> Result<Vec<f32>, TtsRefusal> {
                let table =
                    file.counted(&format!("vae.dec.sr_cond.{layer}.{part}"), buckets * inputs)?;
                Ok(table
                    .get(bucket * inputs..(bucket + 1) * inputs)
                    .unwrap_or_default()
                    .to_vec())
            };
            let kernel = 2 * stride;
            let weight =
                file.weight_normed(&format!("{stem}.1"), [inputs, outputs, kernel], true)?;
            let taps = (0..kernel)
                .map(|tap| {
                    let mut matrix = vec![0.0f32; outputs * inputs];
                    for (o, row) in matrix.chunks_exact_mut(inputs).enumerate() {
                        for (i, slot) in row.iter_mut().enumerate() {
                            *slot = weight
                                .get((i * outputs + o) * kernel + tap)
                                .copied()
                                .unwrap_or(0.0);
                        }
                    }
                    WeightMatrix::of_f32(outputs, inputs, matrix)
                })
                .collect();
            let mut units = Vec::new();
            for (unit, dilation) in DILATIONS.iter().enumerate() {
                units.push(Residual::load(
                    file,
                    &format!("{stem}.{}", unit + 2),
                    outputs,
                    *dilation,
                )?);
            }
            blocks.push(UpBlock {
                inputs,
                outputs,
                stride,
                scale: embed(file, "scale_embed")?,
                shift: embed(file, "bias_embed")?,
                alpha: file.counted(&format!("{stem}.0.alpha"), inputs)?,
                taps,
                bias: file.counted(&format!("{stem}.1.bias"), outputs)?,
                units,
            });
            inputs = outputs;
        }
        let last_layer = shape.vae.decoder_rates.len() + 2;
        Ok(Self {
            latent,
            first,
            widen,
            blocks,
            last_alpha: file.counted(&format!("vae.dec.layer.{last_layer}.alpha"), inputs)?,
            last: Dense::load(
                file,
                &format!("vae.dec.layer.{}", last_layer + 1),
                1,
                inputs,
                KERNEL,
                1,
            )?,
            last_channels: inputs,
        })
    }

    /// A seat's state before its first patch: every context zeros.
    #[must_use]
    pub fn new_state(&self) -> VaeDecoderState {
        let mut contexts = vec![vec![0.0; self.first.context() * self.latent]];
        for block in &self.blocks {
            contexts.push(vec![0.0; block.inputs]);
            for unit in &block.units {
                contexts.push(vec![0.0; unit.conv.context() * block.outputs]);
            }
        }
        contexts.push(vec![0.0; (KERNEL - 1) * self.last_channels]);
        VaeDecoderState { contexts }
    }

    /// **One chunk of latents** (`frames × latent`, frame-major) to samples in `[-1, 1]`, advancing `state`.
    #[must_use]
    pub fn decode(&self, latents: &[f32], state: &mut VaeDecoderState) -> Vec<f32> {
        let contexts = &mut state.contexts;
        let Some((first, rest)) = contexts.split_first_mut() else {
            return Vec::new();
        };
        let x = self.first.run(latents, first);
        let mut x = self.widen.run(&x);
        let mut rest = rest;
        for block in &self.blocks {
            let (mine, others) = rest.split_at_mut((1 + block.units.len()).min(rest.len()));
            x = block.run(&x, mine);
            rest = others;
        }
        snake_all(&mut x, &self.last_alpha);
        let Some(last) = rest.first_mut() else {
            return Vec::new();
        };
        let mut ext = std::mem::take(last);
        ext.extend_from_slice(&x);
        let samples = self.last.run(&ext);
        *last = ext.split_off(ext.len().saturating_sub((KERNEL - 1) * self.last_channels));
        samples.into_iter().map(f32::tanh).collect()
    }
}

/// An encoder block: three residual units, Snake, the strided convolution.
struct DownBlock {
    units: Vec<Residual>,
    alpha: Vec<f32>,
    down: Dense,
    channels: usize,
}

/// **The encoder's weights.**
pub struct VaeEncoder {
    first: Dense,
    blocks: Vec<DownBlock>,
    mu: Dense,
    width: usize,
    latent: usize,
}

impl VaeEncoder {
    /// Reads the encoder's weights (`vae.enc.*`), folding weight norm.
    ///
    /// # Errors
    ///
    /// A tensor absent or of another count.
    pub fn load(file: &mut GgufTensors, shape: &VoxShape) -> Result<Self, TtsRefusal> {
        let mut channels = shape.vae_encoder_dim;
        let first = Dense::load(file, "vae.enc.conv0", channels, 1, KERNEL, 1)?;
        let mut blocks = Vec::new();
        for (index, stride) in shape.vae_encoder_rates.iter().copied().enumerate() {
            let stem = format!("vae.enc.blk.{index}");
            let mut units = Vec::new();
            for (unit, dilation) in DILATIONS.iter().enumerate() {
                units.push(Residual::load(
                    file,
                    &format!("{stem}.res.{unit}"),
                    channels,
                    *dilation,
                )?);
            }
            blocks.push(DownBlock {
                units,
                alpha: file.counted(&format!("{stem}.sub.3.alpha"), channels)?,
                down: Dense::load(
                    file,
                    &format!("{stem}.sub.4"),
                    channels * 2,
                    channels,
                    2 * stride,
                    stride,
                )?,
                channels,
            });
            channels *= 2;
        }
        let latent = shape.vae.latent_dim;
        Ok(Self {
            first,
            blocks,
            mu: Dense::load(file, "vae.enc.fc_mu", latent, channels, 3, 1)?,
            width: channels,
            latent,
        })
    }

    /// **A whole recording** (16 kHz, its length a multiple of the hop) to its latent frames (`frames × latent`).
    #[must_use]
    pub fn encode(&self, samples: &[f32]) -> Vec<f32> {
        let with_context = |x: &[f32], frames: usize, channels: usize| -> Vec<f32> {
            let mut ext = vec![0.0f32; frames * channels];
            ext.extend_from_slice(x);
            ext
        };
        let mut x = self.first.run(&with_context(samples, KERNEL - 1, 1));
        for block in &self.blocks {
            let channels = block.channels;
            for unit in &block.units {
                let mut context = vec![0.0f32; unit.conv.context() * channels];
                unit.run(&mut x, &mut context);
            }
            snake_all(&mut x, &block.alpha);
            // the strided convolution's left padding is its stride
            x = block
                .down
                .run(&with_context(&x, block.down.stride, channels));
        }
        let _ = self.latent;
        self.mu.run(&with_context(&x, 2, self.width))
    }
}
