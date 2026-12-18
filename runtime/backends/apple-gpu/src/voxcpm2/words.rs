// =============================================================================
// File: voxcpm2/words.rs
// Description: VoxCPM2's engine answering group 51's words (ABI 88, ADR-0071): its facts, a prompt and a round of rows as the wire states them.
// Example: let info = engine.speech_info()?; engine.prefill_words(device, Some(arena), slot, &prefill)?;
// =============================================================================

//! **The wire's shapes on the engine.** The executor admits the handles and the call's shape; these words map what is left:
//! the facts the model answers, a prompt's positions and flow, and a round's rows (noise `(channel, frame)` on the wire,
//! frame-major on the device), each row answered on its own.

use super::{VoxEngine, VoxRow, invalid};
use crate::device::{MetalBuffer, MetalDevice};
use crate::refusal::{AppleRefusal, AppleResult};
use std::collections::BTreeMap;
use tenta_device::plugin::repr::{
    SpeechPatchesInfoRepr, SpeechPrefillAnswerRepr, SpeechPrefillRow, SpeechStepAnswerRepr,
    SpeechStepRow,
};
use tenta_device::plugin::status::Status;
use tenta_execution_artifact::ResidentMetadata;
use tenta_tts::voxcpm2::MOST_PROMPT;
use tenta_voxcpm2::served::{PlaneAt, VoxRequest, planes_by_name};
use tenta_voxcpm2::shape::VoxShape;

/// **Every plane by name**, its offset absolute in the sealed arena (`weights_base` the weights span's start), so the
/// shared load's offsets are the arena's.
fn planes_of(
    metadata: &ResidentMetadata,
    weights_base: usize,
) -> AppleResult<BTreeMap<String, PlaneAt>> {
    let mut planes = planes_by_name(metadata).map_err(|refusal| invalid(refusal.0))?;
    for at in planes.values_mut() {
        at.offset = weights_base
            .checked_add(at.offset)
            .ok_or(AppleRefusal::OutOfRange)?;
    }
    Ok(planes)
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
        let dims = VoxShape::of_metadata(vox).map_err(|refusal| invalid(refusal.0))?;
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
        Ok(self
            .dims
            .speech_info(MOST_PROMPT, self.seat_record_bytes())
            .map_err(|refusal| invalid(refusal.0))?)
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
        let mapped: Vec<(usize, VoxRequest)> = rows
            .iter()
            .map(|row| {
                // a slot past the engine's seats is that row's refusal, before any promise
                let slot = usize::try_from(row.slot).unwrap_or(usize::MAX);
                (slot, VoxRequest::of_wire(&row.prompt))
            })
            .collect();
        let named: Vec<(usize, &VoxRequest)> = mapped
            .iter()
            .map(|(slot, request)| (*slot, request))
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
        let (latent, frames) = (self.dims.latent_width, self.dims.patch_frames);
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
                Ok(patch) if patch.no_number => {
                    answers[index] = SpeechStepAnswerRepr::NO_NUMBER;
                }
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
