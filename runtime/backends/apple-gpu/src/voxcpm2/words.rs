// =============================================================================
// File: voxcpm2/words.rs
// Description: VoxCPM2's engine answering group 51's words (ABI 87, ADR-0071): its facts, a prompt and a round of rows as the wire states them.
// Example: let info = engine.speech_info()?; engine.prefill_words(device, Some(arena), slot, &prefill)?;
// =============================================================================

//! **The wire's shapes on the engine.** The executor admits the handles and the call's shape; these words map what is left:
//! the facts the model answers, a prompt's positions and flow, and a round's rows (noise `(channel, frame)` on the wire,
//! frame-major on the device), each row answered on its own.

use super::{PlaneAt, PlaneForm, VoxDims, VoxEngine, VoxRequest, VoxRow, VoxStack};
use crate::device::{MetalBuffer, MetalDevice};
use crate::refusal::{AppleRefusal, AppleResult};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{
    SPEECH_POSITION_TEXT, SpeechPatchesInfoRepr, SpeechPrefill, SpeechPrefillAnswerRepr,
    SpeechPrefillRow, SpeechStepAnswerRepr, SpeechStepRow,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::{
    ResidentMetadata, VoxMetadata, VoxPlaneForm, VoxStackMetadata, vox_planes,
};
use tenta_tts::voxcpm2::flow::{self, EulerStep};
use tenta_tts::voxcpm2::layout::SpecialTokens;
use tenta_tts::voxcpm2::layout::{Position, SpeechPrompt};
use tenta_tts::voxcpm2::stream_state::VaeShape;
use tenta_tts::voxcpm2::{MOST_PATCHES, MOST_PROMPT};

/// A word of the metadata as a host count.
fn count(value: u32) -> AppleResult<usize> {
    usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange)
}

/// A stack's shape, its tensors under `stem`.
fn stack(stem: &str, stack: &VoxStackMetadata) -> AppleResult<VoxStack> {
    Ok(VoxStack {
        stem: stem.to_owned(),
        layers: count(stack.layers)?,
        width: count(stack.width)?,
        heads: count(stack.heads)?,
        kv_heads: count(stack.kv_heads)?,
        head_dim: count(stack.head_dim)?,
        ffn: count(stack.ffn)?,
        eps: f32::from_bits(stack.eps_bits),
        rope: stack.rope,
    })
}

/// **The model's shape as its resident metadata states it** (the profile's VoxCPM2 block, admitted at the load).
fn dims_of(vox: &VoxMetadata) -> AppleResult<VoxDims> {
    let counts = |values: &[u32]| -> AppleResult<Vec<usize>> {
        values.iter().map(|&value| count(value)).collect()
    };
    Ok(VoxDims {
        vocab: count(vox.vocab)?,
        base: stack("tslm", &vox.base_lm)?,
        residual: stack("ralm", &vox.residual_lm)?,
        encoder: stack("locenc", &vox.encoder)?,
        dit: stack("locdit", &vox.dit)?,
        latent: count(vox.latent_width)?,
        frames: count(vox.patch_frames)?,
        fsq: count(vox.fsq_latent)?,
        fsq_scale: f32::from_bits(vox.fsq_scale_bits),
        rope_theta: f32::from_bits(vox.rope_theta_bits),
        vae: VaeShape {
            latent_dim: count(vox.vae_latent_dim)?,
            decoder_dim: count(vox.vae_decoder_dim)?,
            decoder_rates: counts(&vox.vae_decoder_rates)?,
            depthwise: vox.vae_depthwise,
        },
        encoder_dim: count(vox.vae_encoder_dim)?,
        encoder_rates: counts(&vox.vae_encoder_rates)?,
        sr_bucket: vox.sr_bucket(),
        sr_buckets: vox.sr_boundaries.len() + 1,
        max_positions: count(vox.max_length)?,
        out_rate: vox.out_rate,
        reference_rate: vox.reference_rate,
        special: SpecialTokens {
            audio_start: vox.audio_start,
            ref_start: vox.ref_start,
            ref_end: vox.ref_end,
        },
        audio_end: vox.audio_end,
        cfg: f32::from_bits(vox.inference_cfg_bits),
    })
}

/// **Every plane by name**, its offset absolute in the sealed arena (`weights_base` the weights span's start).
fn planes_of(
    metadata: &ResidentMetadata,
    weights_base: usize,
) -> AppleResult<BTreeMap<String, PlaneAt>> {
    vox_planes(metadata)
        .map(|plane| {
            let form = match plane.form {
                VoxPlaneForm::Q8Step => PlaneForm::Q8Step {
                    shift: plane.group_shift,
                },
                VoxPlaneForm::Q8_0 => PlaneForm::Q8_0,
                VoxPlaneForm::F16 => PlaneForm::F16,
                VoxPlaneForm::F32 => PlaneForm::F32,
            };
            let host = |value: u64| usize::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
            let at = PlaneAt {
                offset: weights_base
                    .checked_add(host(plane.offset)?)
                    .ok_or(AppleRefusal::OutOfRange)?,
                bytes: host(plane.bytes)?,
                form,
                rows: host(plane.rows)?,
                cols: host(plane.cols)?,
            };
            Ok((plane.name.to_owned(), at))
        })
        .collect()
}

impl VoxEngine {
    /// **The engine of a served load** (schedule class 6): its shape and planes read off the resident metadata, its
    /// weights the sealed `arena` read in place (handed again to every call), its seats and pool `plan`'s.
    ///
    /// # Errors
    ///
    /// Metadata of another profile, a figure past this host, or [`Self::new`]'s.
    pub(crate) fn of_resident(
        device: &MetalDevice,
        metadata: &ResidentMetadata,
        weights_base: usize,
        arena: &MetalBuffer,
        plan: crate::placement::SeatPlan,
    ) -> AppleResult<Self> {
        let vox = metadata.vox.as_ref().ok_or(AppleRefusal::NoEngine(
            "a VoxCPM2 load carries no VoxCPM2 block",
        ))?;
        let dims = dims_of(vox)?;
        let planes = planes_of(metadata, weights_base)?;
        Self::new(device, dims, arena, &planes, plan)
    }

    /// **What the resident model is** (`get_speech_patches`): its rates, its patch, its bounds, its defaults, its
    /// markers and the bytes of a seat's stream state record.
    ///
    /// # Errors
    ///
    /// A figure past its word, or an answer out of the group's bounds.
    pub(crate) fn speech_info(&self) -> AppleResult<SpeechPatchesInfoRepr> {
        let dims = &self.dims;
        let narrow = |value: usize| u32::try_from(value).map_err(|_| AppleRefusal::OutOfRange);
        let hop: usize = dims.encoder_rates.iter().product();
        // the seat's window is the release's; one prompt call takes at most the prompt scratch's positions
        let positions = dims.max_positions;
        let prompt_positions = positions.min(MOST_PROMPT);
        let patches = u32::try_from(positions.saturating_sub(1))
            .unwrap_or(u32::MAX)
            .min(MOST_PATCHES);
        let info = SpeechPatchesInfoRepr {
            struct_size: std::mem::size_of::<SpeechPatchesInfoRepr>(),
            out_sample_rate: dims.out_rate,
            patch_samples: narrow(dims.patch_samples())?,
            patch_frames: narrow(dims.frames)?,
            latent_width: narrow(dims.latent)?,
            reference_sample_rate: dims.reference_rate,
            reference_patch_samples: narrow(dims.frames * hop)?,
            max_patches: patches,
            max_positions: narrow(positions)?,
            max_steps: flow::MAX_STEPS,
            default_steps: flow::DEFAULT_STEPS,
            default_cfg: dims.cfg,
            default_min_patches: flow::DEFAULT_MIN_PATCHES,
            text_vocab: narrow(dims.vocab)?,
            audio_start: dims.special.audio_start,
            audio_end: dims.audio_end,
            ref_start: dims.special.ref_start,
            ref_end: dims.special.ref_end,
            max_prompt_positions: narrow(prompt_positions)?,
            stream_state_bytes: self.seat_record_bytes(),
        };
        info.admit()
            .map_err(|_| AppleRefusal::NoEngine("the model's speech facts are out of bounds"))?;
        Ok(info)
    }

    /// **A call's prompts as the wire states them** (`prefill_speech`, ABI 88): each row's positions and flow mapped
    /// onto [`Self::prefill_rows`], each row answered with its own status (a `BUSY` recorded with its room, group 39).
    ///
    /// # Errors
    ///
    /// A device error after the rows began to run (`PARTIAL` to the caller).
    pub(crate) fn prefill_words(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[SpeechPrefillRow],
    ) -> AppleResult<Vec<SpeechPrefillAnswerRepr>> {
        let mapped: Vec<(usize, SpeechPrompt, VoxRequest)> = rows
            .iter()
            .map(|row| {
                let slot = usize::try_from(row.slot).unwrap_or(usize::MAX);
                (slot, prompt_of(&row.prompt), request_of(&row.prompt))
            })
            .collect();
        // a slot past the engine's seats is that row's refusal, before any promise
        let named: Vec<(usize, &SpeechPrompt, &VoxRequest)> = mapped
            .iter()
            .map(|(slot, prompt, request)| (*slot, prompt, request))
            .collect();
        let answers = self.prefill_rows(device, arena, &named)?;
        Ok(answers
            .iter()
            .map(|answer| SpeechPrefillAnswerRepr {
                status: match answer {
                    Ok(()) => Status::OK.0,
                    Err(refusal) => crate::reason::Refused::refused(refusal).0,
                },
                reserved: 0,
            })
            .collect())
    }

    /// **One round of rows as the wire states them** (`step_speech_rows`): each admitted row's samples written into its
    /// destination and answered with its stop flag; a row naming a seat that does not speak this patch, or with noise
    /// of another size, answers `INVALID` before any work; a row the engine refuses answers its own refusal (a `BUSY`
    /// recorded with its room, group 39).
    ///
    /// # Errors
    ///
    /// A device error after the rows began to run (`PARTIAL` to the caller), or a destination shorter than its patch.
    pub(crate) fn step_words(
        &mut self,
        device: &MetalDevice,
        arena: &MetalBuffer,
        rows: &[SpeechStepRow],
        destinations: &mut [&mut [f32]],
    ) -> AppleResult<Vec<SpeechStepAnswerRepr>> {
        let (latent, frames) = (self.dims.latent, self.dims.frames);
        let mut answers = vec![
            SpeechStepAnswerRepr {
                samples: 0,
                stop: 0,
                status: Status::INVALID.0,
            };
            rows.len()
        ];
        let mut chosen = Vec::with_capacity(rows.len());
        let mut noises = Vec::with_capacity(rows.len());
        for (index, row) in rows.iter().enumerate() {
            let Ok(seat) = usize::try_from(row.slot) else {
                continue;
            };
            if self.next_patch(seat) != Some(row.patch) || row.noise.len() != latent * frames {
                continue;
            }
            // (channel, frame) on the wire, frame-major on the device
            let frame_major: Vec<f32> = (0..latent * frames)
                .map(|e| row.noise[(e % latent) * frames + e / latent])
                .collect();
            chosen.push((index, seat));
            noises.push(frame_major);
        }
        if chosen.is_empty() {
            return Ok(answers);
        }
        let round: Vec<VoxRow<'_>> = chosen
            .iter()
            .zip(&noises)
            .map(|(&(_, seat), noise)| VoxRow { seat, noise })
            .collect();
        let patches = self.step(device, arena, &round)?;
        for ((index, _), patch) in chosen.into_iter().zip(patches) {
            match patch {
                Ok(patch) => {
                    let written = destinations
                        .get_mut(index)
                        .and_then(|destination| destination.get_mut(..patch.samples.len()))
                        .ok_or(AppleRefusal::OutOfRange)?;
                    written.copy_from_slice(&patch.samples);
                    answers[index] = SpeechStepAnswerRepr {
                        samples: patch.samples.len() as u64,
                        stop: u32::from(patch.stop),
                        status: Status::OK.0,
                    };
                }
                Err(refusal) => {
                    answers[index].status = crate::reason::Refused::refused(&refusal).0;
                }
            }
        }
        Ok(answers)
    }
}

/// A wire prompt's positions and latents as the engine reads them.
fn prompt_of(prefill: &SpeechPrefill) -> SpeechPrompt {
    SpeechPrompt {
        positions: prefill
            .positions
            .iter()
            .map(|position| {
                if position.kind == SPEECH_POSITION_TEXT {
                    Position::Text(position.value)
                } else {
                    Position::Audio(position.value)
                }
            })
            .collect(),
        latents: prefill.latents.clone(),
    }
}

/// A wire prompt's flow and constants as the engine reads them.
fn request_of(prefill: &SpeechPrefill) -> VoxRequest {
    VoxRequest {
        walk: prefill
            .flow
            .iter()
            .map(|step| EulerStep {
                t: step.t,
                dt: step.dt,
                guided: step.guided != 0,
            })
            .collect(),
        cfg: prefill.cfg,
        min_patches: prefill.min_patches,
        max_patches: prefill.max_patches,
    }
}
