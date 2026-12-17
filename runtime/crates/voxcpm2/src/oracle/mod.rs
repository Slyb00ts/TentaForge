// =============================================================================
// File: mod.rs
// Description: VoxCPM2's CPU oracle in f32 (ADR-0071): upstream's _inference loop over one seat, a patch at a time, the weights read in their own encoding a row at a time; the definition every backend is held to by a bound.
// Example: let mut seat = oracle.prefill(&prompt, &request)?; while let Some(patch) = oracle.step(&mut seat) { ... }
// =============================================================================

//! **The loop** (upstream's `VoxCPM2Model._inference`). The prompt's positions are embedded (a text token by
//! the base LM's table, a patch by the local encoder's `cls` output through `enc_to_lm`) and run through the
//! base LM; the outputs at audio positions go through FSQ, and those, beside the patches' embeddings, through
//! the fusion into the residual LM. Each patch then: `mu = [lm_to_dit(lm), res_to_dit(residual)]`; the flow
//! from the patch's noise over the DiT's pass pair (conditional, and unconditional with `mu` zero) mixed by
//! CFG-Zero\*; the patch decoded by the VAE; the stop head read from the same `lm`; if the request goes on, the
//! patch's embedding steps the base LM (whose output goes through FSQ) and, fused with that output, the
//! residual LM. A patch is frame-major (`frames × latent`) everywhere but inside the flow, which keeps
//! upstream's channel-major `(latent, frames)` for its noise and its CFG sums.

mod math;
mod stack;
mod vae;

use std::path::Path;

use math::{linear_new, silu};
use stack::{Mixing, Stack, StackCache};
use vae::{VaeDecoder, VaeDecoderState, VaeEncoder};

use crate::shape::VoxShape;
use crate::weights::{GgufTensors, WeightMatrix};
use tenta_tts::TtsRefusal;
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_tts::voxcpm2::layout::{Position, SpeechPrompt};
use tenta_tts::voxcpm2::tables::time_sinusoid;

/// A linear layer with its bias.
struct Linear {
    weight: WeightMatrix,
    bias: Option<Vec<f32>>,
}

impl Linear {
    fn load(
        file: &mut GgufTensors,
        stem: &str,
        rows: usize,
        cols: usize,
        bias: bool,
    ) -> Result<Self, TtsRefusal> {
        Ok(Self {
            weight: file.matrix(&format!("{stem}.weight"), rows, cols)?,
            bias: if bias {
                Some(file.floats(&format!("{stem}.bias"), &[rows])?)
            } else {
                None
            },
        })
    }

    fn run(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        linear_new(x, tokens, &self.weight, self.bias.as_deref())
    }
}

/// **The oracle**: every weight of a VoxCPM2 release.
pub struct Oracle {
    pub shape: VoxShape,
    embed: WeightMatrix,
    base_lm: Stack,
    residual_lm: Stack,
    encoder: Stack,
    dit: Stack,
    encoder_in: Linear,
    cls: Vec<f32>,
    enc_to_lm: Linear,
    lm_to_dit: Linear,
    res_to_dit: Linear,
    fusion: Linear,
    fsq_in: Linear,
    fsq_out: Linear,
    stop_proj: Linear,
    stop_head: Linear,
    dit_in: Linear,
    dit_cond: Linear,
    dit_out: Linear,
    time_mlp: [Linear; 2],
    /// `delta_time_mlp` of `dt = 0`, which every step adds (`mean_mode` off).
    delta_zero: Vec<f32>,
    decoder: VaeDecoder,
    vae_encoder: VaeEncoder,
}

/// **What a request asks of the flow.**
#[derive(Clone, Debug, PartialEq)]
pub struct FlowRequest {
    pub seed: u64,
    pub cfg: f32,
    pub steps: u32,
    pub min_patches: u32,
    pub max_patches: u32,
}

/// **One seat**: both LMs' caches, the hidden rows the next patch reads, the patch it follows, the VAE's state.
pub struct VoxSeat {
    base_cache: StackCache,
    residual_cache: StackCache,
    lm_hidden: Vec<f32>,
    residual_hidden: Vec<f32>,
    previous: Vec<f32>,
    decoder: VaeDecoderState,
    walk: Vec<EulerStep>,
    request: FlowRequest,
    patch: u32,
    done: bool,
}

/// **One patch's answer.**
#[derive(Clone, Debug, PartialEq)]
pub struct PatchOut {
    /// The patch's latents, frame-major.
    pub latents: Vec<f32>,
    /// Its samples at the output rate.
    pub samples: Vec<f32>,
    /// Whether the request ended with it.
    pub stop: bool,
    /// The stop head's two logits (go, stop) on the base LM row that conditioned it.
    pub stop_logits: Vec<f32>,
    /// The DiT's conditioning row it was drawn from (`[lm_to_dit(lm), res_to_dit(residual)]`).
    pub mu: Vec<f32>,
}

impl VoxSeat {
    /// The base LM row the next patch reads (after FSQ but at the first patch).
    #[must_use]
    pub fn lm_hidden(&self) -> &[f32] {
        &self.lm_hidden
    }

    /// The residual LM row the next patch reads.
    #[must_use]
    pub fn residual_hidden(&self) -> &[f32] {
        &self.residual_hidden
    }
}

impl Oracle {
    /// **Loads a `voxcpm2` GGUF.**
    ///
    /// # Errors
    ///
    /// A file that is not VoxCPM2 or whose tensors disagree with its keys.
    pub fn load(path: &Path) -> Result<Self, TtsRefusal> {
        let mut file = GgufTensors::open(path)?;
        let shape = VoxShape::of_gguf(file.header())?;
        let half = shape.base_lm.head_dim / 2;
        let factors = file.floats("tslm.rope_short_factors", &[half])?;
        let theta = shape.rope_theta;
        let lm = shape.base_lm.width;
        let local = shape.dit.width;
        let latent = shape.latent_width;
        let embed = file.matrix("tslm.token_embd.weight", shape.vocab, lm)?;
        let base_lm = Stack::load(&mut file, &shape.base_lm, theta, &factors)?;
        let residual_lm = Stack::load(&mut file, &shape.residual_lm, theta, &factors)?;
        let encoder = Stack::load(&mut file, &shape.encoder, theta, &factors)?;
        let dit = Stack::load(&mut file, &shape.dit, theta, &factors)?;
        let enc = shape.encoder.width;
        let time_mlp = [
            Linear::load(&mut file, "locdit.time_mlp.0", local, local, true)?,
            Linear::load(&mut file, "locdit.time_mlp.1", local, local, true)?,
        ];
        let dt_mlp = [
            Linear::load(&mut file, "locdit.dt_mlp.0", local, local, true)?,
            Linear::load(&mut file, "locdit.dt_mlp.1", local, local, true)?,
        ];
        let delta_zero = {
            let [first, second] = &dt_mlp;
            let hidden: Vec<f32> = first
                .run(&time_sinusoid(0.0, local), 1)
                .into_iter()
                .map(silu)
                .collect();
            second.run(&hidden, 1)
        };
        Ok(Self {
            embed,
            encoder_in: Linear::load(&mut file, "locenc.in_proj", enc, latent, true)?,
            cls: file.floats("locenc.cls_token", &[enc])?,
            enc_to_lm: Linear::load(&mut file, "proj.enc_to_lm", lm, enc, true)?,
            lm_to_dit: Linear::load(&mut file, "proj.lm_to_dit", local, lm, true)?,
            res_to_dit: Linear::load(&mut file, "proj.res_to_dit", local, lm, true)?,
            fusion: Linear::load(&mut file, "proj.fusion", lm, 2 * lm, true)?,
            fsq_in: Linear::load(&mut file, "fsq.in_proj", shape.fsq_latent, lm, true)?,
            fsq_out: Linear::load(&mut file, "fsq.out_proj", lm, shape.fsq_latent, true)?,
            stop_proj: Linear::load(&mut file, "stop.proj", lm, lm, true)?,
            stop_head: Linear::load(&mut file, "stop.head", 2, lm, false)?,
            dit_in: Linear::load(&mut file, "locdit.in_proj", local, latent, true)?,
            dit_cond: Linear::load(&mut file, "locdit.cond_proj", local, latent, true)?,
            dit_out: Linear::load(&mut file, "locdit.out_proj", latent, local, true)?,
            time_mlp,
            delta_zero,
            decoder: VaeDecoder::load(&mut file, &shape)?,
            vae_encoder: VaeEncoder::load(&mut file, &shape)?,
            base_lm,
            residual_lm,
            encoder,
            dit,
            shape,
        })
    }

    /// **The local encoder** over `patches` patches (frame-major each): their `cls` outputs through `enc_to_lm`.
    #[must_use]
    pub fn embed_patches(&self, latents: &[f32], patches: usize) -> Vec<f32> {
        let frames = self.shape.patch_frames;
        let enc = self.shape.encoder.width;
        let projected = self.encoder_in.run(latents, patches * frames);
        let mut tokens = Vec::with_capacity(patches * (frames + 1) * enc);
        for patch in projected.chunks_exact(frames * enc) {
            tokens.extend_from_slice(&self.cls);
            tokens.extend_from_slice(patch);
        }
        let hidden = self.encoder.forward(
            &tokens,
            patches * (frames + 1),
            Mixing::Segments { length: frames + 1 },
        );
        let cls: Vec<f32> = hidden
            .chunks_exact((frames + 1) * enc)
            .flat_map(|segment| segment.iter().take(enc).copied())
            .collect();
        self.enc_to_lm.run(&cls, patches)
    }

    /// A seat's VAE state alone, for a stream of patches decoded outside a request.
    #[must_use]
    pub fn new_decoder_state(&self) -> VaeDecoderState {
        self.decoder.new_state()
    }

    /// One patch (frame-major) through the streaming decoder.
    #[must_use]
    pub fn decode_patch(&self, latents: &[f32], state: &mut VaeDecoderState) -> Vec<f32> {
        self.decoder.decode(latents, state)
    }

    /// FSQ over `tokens` rows: `out(round(tanh(in(x)) · scale) / scale)`.
    fn fsq(&self, x: &[f32], tokens: usize) -> Vec<f32> {
        let scale = self.shape.fsq_scale;
        let latent: Vec<f32> = self
            .fsq_in
            .run(x, tokens)
            .into_iter()
            .map(|value| flow::fsq_round(value.tanh(), scale))
            .collect();
        self.fsq_out.run(&latent, tokens)
    }

    /// **The prompt's pass**: both LMs over every position; a seat ready for its first patch.
    ///
    /// # Errors
    ///
    /// An empty prompt, a token past the vocabulary, or a flow the request cannot walk.
    pub fn prefill(
        &self,
        prompt: &SpeechPrompt,
        request: &FlowRequest,
    ) -> Result<VoxSeat, TtsRefusal> {
        let shape = &self.shape;
        let lm = shape.base_lm.width;
        let width = shape.patch_values();
        let count = prompt.positions.len();
        if count == 0 || !(1..=flow::MAX_STEPS).contains(&request.steps) {
            return Err(TtsRefusal("an empty prompt or a flow of no steps".into()));
        }
        let patches = prompt.latents.len() / width.max(1);
        let patch_embeds = if patches > 0 {
            self.embed_patches(&prompt.latents, patches)
        } else {
            Vec::new()
        };
        let mut embeds = vec![0.0f32; count * lm];
        let mut audio = vec![false; count];
        for ((position, row), is_audio) in prompt
            .positions
            .iter()
            .zip(embeds.chunks_exact_mut(lm))
            .zip(audio.iter_mut())
        {
            match position {
                Position::Text(id) => {
                    if *id as usize >= shape.vocab {
                        return Err(TtsRefusal(format!("token {id} is past the vocabulary")));
                    }
                    self.embed.row_into(*id as usize, row);
                }
                Position::Audio(patch) => {
                    let at = *patch as usize * lm;
                    row.copy_from_slice(patch_embeds.get(at..at + lm).unwrap_or(&vec![0.0; lm]));
                    *is_audio = true;
                }
            }
        }
        let mut base_cache = self.base_lm.new_cache();
        let mut outputs = self.base_lm.forward(
            &embeds,
            count,
            Mixing::Causal {
                cache: &mut base_cache,
            },
        );
        for (row, is_audio) in outputs.chunks_exact_mut(lm).zip(&audio) {
            if *is_audio {
                let quantized = self.fsq(row, 1);
                row.copy_from_slice(&quantized);
            }
        }
        let mut fused_in = Vec::with_capacity(count * 2 * lm);
        for ((output, embed), is_audio) in outputs
            .chunks_exact(lm)
            .zip(embeds.chunks_exact(lm))
            .zip(&audio)
        {
            fused_in.extend_from_slice(output);
            if *is_audio {
                fused_in.extend_from_slice(embed);
            } else {
                fused_in.extend(std::iter::repeat_n(0.0, lm));
            }
        }
        let fused = self.fusion.run(&fused_in, count);
        let mut residual_cache = self.residual_lm.new_cache();
        let residual = self.residual_lm.forward(
            &fused,
            count,
            Mixing::Causal {
                cache: &mut residual_cache,
            },
        );
        let last = |rows: &[f32]| rows.get(rows.len() - lm..).unwrap_or_default().to_vec();
        Ok(VoxSeat {
            lm_hidden: last(&outputs),
            residual_hidden: last(&residual),
            base_cache,
            residual_cache,
            previous: prompt.previous_patch(width),
            decoder: self.decoder.new_state(),
            walk: flow::schedule(request.steps),
            request: request.clone(),
            patch: 0,
            done: false,
        })
    }

    /// **The DiT's pass pair**'s velocities (pub for the comparison against upstream's dumps) for one patch at `t` (channel-major, `latent × frames`):
    /// conditional and unconditional.
    pub fn velocities(&self, mu: &[f32], cond: &[f32], x: &[f32], t: f32) -> (Vec<f32>, Vec<f32>) {
        let shape = &self.shape;
        let local = shape.dit.width;
        let frames = shape.patch_frames;
        let latent = shape.latent_width;
        let frame_major = |channel_major: &[f32]| -> Vec<f32> {
            (0..frames * latent)
                .map(|e| {
                    channel_major
                        .get((e % latent) * frames + e / latent)
                        .copied()
                        .unwrap_or(0.0)
                })
                .collect()
        };
        let x_tokens = self.dit_in.run(&frame_major(x), frames);
        let cond_tokens = self.dit_cond.run(cond, frames);
        let time: Vec<f32> = self.time_mlp[0]
            .run(&time_sinusoid(t, local), 1)
            .into_iter()
            .map(silu)
            .collect();
        let time: Vec<f32> = self.time_mlp[1]
            .run(&time, 1)
            .iter()
            .zip(&self.delta_zero)
            .map(|(a, b)| a + b)
            .collect();
        let length = 2 + 1 + 2 * frames;
        let mut tokens = Vec::with_capacity(2 * length * local);
        for conditional in [true, false] {
            if conditional {
                tokens.extend_from_slice(mu);
            } else {
                tokens.extend(std::iter::repeat_n(0.0, 2 * local));
            }
            tokens.extend_from_slice(&time);
            tokens.extend_from_slice(&cond_tokens);
            tokens.extend_from_slice(&x_tokens);
        }
        let hidden = self
            .dit
            .forward(&tokens, 2 * length, Mixing::Segments { length });
        let outputs: Vec<Vec<f32>> = hidden
            .chunks_exact(length * local)
            .map(|segment| {
                let x_rows = segment.get((length - frames) * local..).unwrap_or_default();
                let v = self.dit_out.run(x_rows, frames);
                // back to channel-major
                (0..latent * frames)
                    .map(|e| {
                        v.get((e % frames) * latent + e / frames)
                            .copied()
                            .unwrap_or(0.0)
                    })
                    .collect()
            })
            .collect();
        let mut outputs = outputs.into_iter();
        (
            outputs.next().unwrap_or_default(),
            outputs.next().unwrap_or_default(),
        )
    }

    /// **The next patch of a seat**, or `None` once its request has ended.
    pub fn step(&self, seat: &mut VoxSeat) -> Option<PatchOut> {
        if seat.done {
            return None;
        }
        let shape = &self.shape;
        let frames = shape.patch_frames;
        let latent = shape.latent_width;
        let mut mu = self.lm_to_dit.run(&seat.lm_hidden, 1);
        mu.extend(self.res_to_dit.run(&seat.residual_hidden, 1));
        // the flow, channel-major as upstream's (b, latent, frames)
        let mut x = vec![0.0f32; latent * frames];
        flow::patch_noise(seat.request.seed, seat.patch, &mut x);
        let mut velocity = vec![0.0f32; latent * frames];
        for step in &seat.walk {
            if step.guided {
                let (conditional, unconditional) = self.velocities(&mu, &seat.previous, &x, step.t);
                flow::cfg_zero_star(
                    &conditional,
                    &unconditional,
                    seat.request.cfg,
                    &mut velocity,
                );
            } else {
                velocity.fill(0.0);
            }
            for (value, v) in x.iter_mut().zip(&velocity) {
                *value -= step.dt * v;
            }
        }
        let latents: Vec<f32> = (0..frames * latent)
            .map(|e| {
                x.get((e % latent) * frames + e / latent)
                    .copied()
                    .unwrap_or(0.0)
            })
            .collect();
        let samples = self.decoder.decode(&latents, &mut seat.decoder);
        let stop_hidden: Vec<f32> = self
            .stop_proj
            .run(&seat.lm_hidden, 1)
            .into_iter()
            .map(silu)
            .collect();
        let logits = self.stop_head.run(&stop_hidden, 1);
        let stop_logits = logits.clone();
        let chosen = matches!(logits.as_slice(), [go, stop] if stop > go);
        let stop = flow::stops(
            seat.patch,
            chosen,
            seat.request.min_patches,
            seat.request.max_patches,
        );
        if stop {
            seat.done = true;
        } else {
            let embed = self.embed_patches(&latents, 1);
            let stepped = self.base_lm.forward(
                &embed,
                1,
                Mixing::Causal {
                    cache: &mut seat.base_cache,
                },
            );
            seat.lm_hidden = self.fsq(&stepped, 1);
            let mut fused_in = seat.lm_hidden.clone();
            fused_in.extend_from_slice(&embed);
            let fused = self.fusion.run(&fused_in, 1);
            seat.residual_hidden = self.residual_lm.forward(
                &fused,
                1,
                Mixing::Causal {
                    cache: &mut seat.residual_cache,
                },
            );
            seat.previous = latents.clone();
            seat.patch += 1;
        }
        Some(PatchOut {
            latents,
            samples,
            stop,
            stop_logits,
            mu,
        })
    }

    /// **A reference recording** (16 kHz mono) to whole latent patches, frame-major: padded with zeros to whole
    /// patches on the right (a reference) or on the left (a continuation's prompt), as upstream's `_encode_wav`.
    #[must_use]
    pub fn encode_reference(&self, samples: &[f32], pad_left: bool) -> Vec<f32> {
        let unit = self.shape.reference_patch_samples().max(1);
        let pad = (unit - samples.len() % unit) % unit;
        let mut padded = Vec::with_capacity(samples.len() + pad);
        if pad_left {
            padded.extend(std::iter::repeat_n(0.0, pad));
        }
        padded.extend_from_slice(samples);
        if !pad_left {
            padded.extend(std::iter::repeat_n(0.0, pad));
        }
        self.vae_encoder.encode(&padded)
    }
}

#[cfg(test)]
mod reference_tests;
